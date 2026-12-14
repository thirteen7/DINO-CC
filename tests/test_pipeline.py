"""CPU regression tests for training and inference. No network or model assets required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

import infer
from src.captioner import generate_candidate_pool, load_visual_features, load_visual_image
from src.datasets import validate_pool
from src.evaluation import rerank_select
from src.train_scst import train_scst
from src.train_verifier import VerifierTrainDataset, sample_texts, select_val_hyperparams
from vendor.cider_reward.ciderD import CiderD


class CandidateTests(unittest.TestCase):
    def test_dubai_preprocessing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tile.tif'
            image = Image.fromarray(np.arange(50 * 50 * 3, dtype=np.uint8).reshape(50, 50, 3))
            image.save(path)
            expected = image.resize((256, 256), Image.Resampling.BILINEAR)
            np.testing.assert_array_equal(load_visual_image(path, 'dubai'), expected)
            np.testing.assert_array_equal(load_visual_image(path, 'whu'), image)
            expected.save(path)
            with self.assertRaises(ValueError):
                load_visual_image(path, 'dubai')

    def test_greedy_slot_includes_eos_and_retains_duplicates(self):
        model = Mock()
        ids = torch.tensor([[2, 0, 0], [3, 2, 0]])
        lp = torch.zeros(2, 3, 4)
        lp[0, 0, 2], lp[0, 1, 0] = -1., -2.
        lp[1, 0, 3], lp[1, 1, 2], lp[1, 2, 0] = -2., -3., -4.
        model.sample.return_value = ids, lp
        for beam_only in (True, False):
            beams = [[[2]] * 14 + [[3]] for _ in range(2)]
            scores = [[-float(i) for i in range(15)] for _ in range(2)]
            with patch('src.captioner.beam_sequences', return_value=(beams, scores)):
                pool = generate_candidate_pool(model, torch.zeros(2, 1), {'a': 4, 'b': 5},
                                               device='cpu', beam_only=beam_only)
            self.assertEqual(pool['candidates'][0][:14], ['a'] * 14)
            self.assertEqual([r[-1] for r in pool['candidates']], ['b', 'b'] if beam_only else ['a', 'b a'])
            self.assertEqual([r[-1] for r in pool['logps']], [-14., -14.] if beam_only else [-3., -9.])

    def test_pool_order_shape_and_finite_scores(self):
        rows = [{'name': 'one'}, {'name': 'two'}]
        pool = dict(names=['one', 'two'], candidates=[['a'] * 15] * 2, logps=[[0.] * 15] * 2)
        validate_pool(pool, rows, 'whu', 'val')
        with self.assertRaisesRegex(ValueError, 'slot 15'):
            validate_pool(dict(pool, greedy=['a', 'b']), rows, 'whu', 'val', post_rl=True)
        for change in [dict(names=['two', 'one']), dict(dataset='dubai'), dict(split='train'),
                       dict(candidates=[['a'] * 14] * 2), dict(logps=[[float('nan')] * 15] * 2)]:
            with self.assertRaises(ValueError):
                validate_pool({**pool, **change}, rows, 'whu', 'val')
        for scores in [np.zeros((1, 15)), np.full((2, 15), np.inf)]:
            with self.assertRaises(ValueError):
                rerank_select(pool['candidates'], np.zeros((2, 15)), scores, 1., 0.)

    def test_beam_cache_roundtrip(self):
        rows = [{'name': 'a'}, {'name': 'b'}]
        feats = torch.randn(2, 768, 49)
        pool = dict(candidates=[['a'] * 15] * 2, logps=[[0.] * 15] * 2)
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache' / 'vis_train.pt'
            args = ['infer.py', 'beam', 'levir', '--split', 'train', '--images', '.', '--visual', 'ce.pt',
                    '--save-features', str(cache), '--output', str(Path(tmp) / 'pool.json'), '--beam-only']
            with patch('sys.argv', args), patch('infer.load_split', return_value=rows), \
                    patch('infer.extract_visual_features', return_value=feats), patch('infer.load_captioner'), \
                    patch('infer.generate_candidate_pool', return_value=pool) as generate:
                infer.main()
                self.assertTrue(generate.call_args.kwargs['beam_only'])
            torch.testing.assert_close(load_visual_features(cache, rows), feats)
            with self.assertRaises(ValueError):
                load_visual_features(cache, rows[::-1])


class TrainingTests(unittest.TestCase):
    def test_fixed_cider_reward(self):
        refs = {'0': ['a house appears', 'a new house'], '1': ['a road disappears']}
        res = [{'image_id': k, 'caption': [v[0]]} for k, v in refs.items()]
        scorer = CiderD()
        expected = scorer.compute_score(refs, res)[1][0]
        self.assertGreater(expected, 0.)
        scorer.fit(refs)
        for n in (1, 5):
            scores = scorer.compute_score({'0': refs['0']}, res[:1] * n)[1]
            np.testing.assert_allclose(scores, [expected] * n)

    def test_degradation_cache(self):
        rows = [{'references': [['a', 'house', 'appears'], ['two', 'buildings', 'appear']]}]
        refs = [' '.join(t) for t in rows[0]['references']]
        samples = [sample_texts(refs, 42, ep, 0) for ep in range(1, 11)]
        texts = sorted(set(refs + ['unchanged'] + [d for _, d in samples]))
        index = {t: i for i, t in enumerate(texts)}
        ds = VerifierTrainDataset('levir', rows, np.zeros((1, 2)), {'candidates': [refs]},
                                  np.zeros((1, 2)), index, np.arange(len(texts))[:, None], ['unchanged'])
        for ds.epoch, (pos, degraded) in enumerate(samples, 1):
            batch = ds[0]
            self.assertEqual(batch['positive_id'].item(), index[pos])
            self.assertEqual(batch['degradation_text'].item(), index[degraded])
        del index[samples[-1][1]]
        with self.assertRaises(KeyError):
            ds[0]

    def test_strict_validation_gate(self):
        pool = dict(candidates=[['adapt', 'base']], logps=[[0., 0.]])
        scores = {0: np.array([[0., 1.]]), 1: np.array([[1., 0.]])}
        for gain, epoch in [(0., 0), (0.01, 1)]:
            def metrics(dataset, rows, caps, templates, full):
                return {'CIDEr': 12. + gain, 'BLEU4': 5.} if caps == ['adapt'] else {'CIDEr': 10., 'BLEU4': 6.}
            # The validation floor is 5. Both candidates qualify.
            with patch('src.train_verifier.compute_metrics', metrics), patch('src.train_verifier.ALPHAS', (1.,)):
                result = select_val_hyperparams('levir', [{}], pool, scores, set())
            self.assertEqual(result['epoch'], epoch)

    def test_checkpoint_weights(self):
        meta = dict(dataset='whu', alpha=0.5, gamma=0.15)
        self.assertEqual(infer.rerank_weights(meta, 'whu'), (0.5, 0.15))
        self.assertEqual(infer.rerank_weights(meta, 'whu', 0., 0.), (0., 0.))
        with self.assertRaises(ValueError):
            infer.rerank_weights(meta, 'levir')
        with self.assertRaises(ValueError):
            infer.rerank_weights({}, 'whu')

    def test_scst_first_epoch_fails_guard(self):
        rows = [{'name': 'one', 'references': [['a', 'building']]}]
        model = torch.nn.Linear(1, 1)
        def sample(feats, method, sample_n):
            return torch.zeros(sample_n, 1, dtype=torch.long), model.weight.expand(sample_n, 1, 1)
        model.sample = sample
        with TemporaryDirectory() as tmp, patch('src.train_scst.load_split', return_value=rows), \
                patch('src.train_scst.load_visual_features', return_value=torch.zeros(1, 1)), \
                patch('src.train_scst.load_captioner', return_value=model), \
                patch('src.train_scst.decode_greedy', return_value=['building building']):
            with self.assertRaisesRegex(RuntimeError, 'No SCST epoch'):
                train_scst('levir', None, None, None, None, None, None, Path(tmp), beta=0., epochs=1, device='cpu')
            self.assertFalse((Path(tmp) / 'generator.pt').exists())
            receipt = json.loads((Path(tmp) / 'val_selection_receipt.json').read_text())
            self.assertIsNone(receipt['best_epoch'])
