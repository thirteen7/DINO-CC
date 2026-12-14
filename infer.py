"""Unified inference, feature extraction, Beam-15 decoding, reranking, and paper-table replay CLI.

Examples:
    python infer.py replay all --full
    python infer.py extract-dino levir --split test --images /path/to/LEVIR_CC --dino /path/to/dinov3.pth --output cache/levir_test_dino.npy
    python infer.py beam levir --split test --images /path/to/LEVIR_CC --visual /path/to/RSCaMa.pth --generator weights/levir/generator.pt --output outputs/levir_test_beams.json
    python infer.py rerank levir --split test --dino cache/levir_test_dino.npy --beams outputs/levir_test_beams.json --verifier weights/levir/stage3_adapted.pt --output outputs/levir_test_rerank.json --full
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.captioner import extract_visual_features, generate_candidate_pool, load_captioner, load_visual_features
from src.clip_text import encode_texts, load_clip_text_encoder
from src.datasets import DATASETS, ROOT, load_config, load_split, load_vocab, read_json, validate_pool, write_json
from src.dino_backbone import extract_dino_features
from src.evaluation import compute_metrics, rerank_select
from src.train_verifier import score_pool
from src.verifier import load_verifier_checkpoint


def rerank_weights(metadata: dict, dataset: str, alpha=None, gamma=None):
    if metadata.get('dataset', dataset) != dataset:
        raise ValueError('Verifier checkpoint dataset does not match the requested dataset')
    alpha = metadata.get('alpha') if alpha is None else alpha
    gamma = metadata.get('gamma') if gamma is None else gamma
    if alpha is None or gamma is None:
        raise ValueError('Missing validation weights. Pass --alpha and --gamma from val_selection_receipt.json.')
    return float(alpha), float(gamma)


def replay_dataset(dataset: str, full: bool = False, output_dir: Path = None) -> dict:
    """Recompute paper Test captions & metrics from archived Beam-15 candidates and Stage 3 verifier scores."""
    cfg = load_config(dataset)
    templates = set(cfg['no_change_templates'])
    test_rows = load_split(dataset, 'test')
    pool = read_json(ROOT / 'data' / dataset / 'paper_test_candidates.json')
    validate_pool(pool, test_rows, dataset, 'test', post_rl=True)
    scores = np.load(ROOT / 'data' / dataset / 'paper_test_scores.npy')

    alpha = float(cfg['paper_endpoint']['alpha'])
    gamma = float(cfg['paper_endpoint']['gamma'])
    cands = pool['candidates']
    logps = np.asarray(pool['logps'], dtype=np.float64)
    picks = rerank_select(cands, logps, scores, alpha=alpha, gamma=gamma)
    captions = [cands[i][p] for i, p in enumerate(picks)]

    pred_bytes = json.dumps(captions, ensure_ascii=False).encode('utf-8')
    pred_sha = hashlib.sha256(pred_bytes).hexdigest()
    metrics = compute_metrics(dataset, test_rows, captions, templates, full=full)

    expected_sha = cfg['paper_endpoint'].get('prediction_sha256')
    if expected_sha and pred_sha != expected_sha:
        raise AssertionError(f'{dataset}: replayed prediction SHA256 mismatch ({pred_sha} != {expected_sha})')

    out = {
        'dataset': dataset,
        'count': len(captions),
        'alpha': alpha,
        'gamma': gamma,
        'prediction_sha256': pred_sha,
        'metrics': metrics,
    }
    if output_dir is not None:
        write_json(Path(output_dir) / f'{dataset}_replay_metrics.json', out)
        write_json(Path(output_dir) / f'{dataset}_replay_captions.json',
                   [{'name': r['name'], 'caption': c} for r, c in zip(test_rows, captions)])
    return out


def main():
    parser = argparse.ArgumentParser(description='DINO-CC inference, reranking, and paper-replay CLI.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_rep = sub.add_parser('replay', help='Recompute strict val-locked paper Test metrics from archived Beam-15 candidates and scores')
    p_rep.add_argument('dataset', choices=(*DATASETS, 'all'))
    p_rep.add_argument('--full', action='store_true', help='Include Java METEOR 1.5, ROUGE-L, and S_m*')
    p_rep.add_argument('--output', type=Path, default=ROOT / 'outputs/paper')

    p_dino = sub.add_parser('extract-dino', help='Extract frozen DINOv3-SAT493M 16x16x1024 features')
    p_dino.add_argument('dataset', choices=DATASETS)
    p_dino.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    p_dino.add_argument('--images', type=Path, required=True)
    p_dino.add_argument('--dino', type=Path, required=True)
    p_dino.add_argument('--dino-repo', type=Path, default=None)
    p_dino.add_argument('--batch-size', type=int, default=32)
    p_dino.add_argument('--output', type=Path, required=True)

    p_beam = sub.add_parser('beam', help='Generate top 14 beams and native greedy, or all 15 beams for CE')
    p_beam.add_argument('--beam-only', action='store_true', help='Keep all 15 beam slots for Stage 1 CE pools')
    p_beam.add_argument('--save-features', type=Path, help='Save named RSCaMa features for SCST (.pt)')
    p_beam.add_argument('dataset', choices=DATASETS)
    p_beam.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    p_beam.add_argument('--images', type=Path, default=None)
    p_beam.add_argument('--visual', type=Path, default=None, help='Frozen RSCaMa CE checkpoint for image encoding')
    p_beam.add_argument('--features', type=Path, default=None, help='Optional pre-cached RSCaMa visual features (.pt)')
    p_beam.add_argument('--generator', type=Path, default=None, help='SCST decoder checkpoint (defaults to archived paper weight)')
    p_beam.add_argument('--output', type=Path, required=True)

    p_rr = sub.add_parser('rerank', help='Score candidates with 2.98M DINO-CC verifier and rerank')
    p_rr.add_argument('dataset', choices=DATASETS)
    p_rr.add_argument('--split', choices=('val', 'test'), default='test')
    p_rr.add_argument('--dino', type=Path, required=True)
    p_rr.add_argument('--beams', type=Path, required=True)
    p_rr.add_argument('--verifier', type=Path, default=None, help='Defaults to archived Stage 3 adapted verifier')
    p_rr.add_argument('--visual-ce', type=Path, default=None, help='Optional CE checkpoint supplying frozen CLIP text weights')
    p_rr.add_argument('--alpha', type=float, default=None)
    p_rr.add_argument('--gamma', type=float, default=None)
    p_rr.add_argument('--full', action='store_true')
    p_rr.add_argument('--output', type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == 'replay':
        targets = DATASETS if args.dataset == 'all' else (args.dataset,)
        for ds in targets:
            res = replay_dataset(ds, full=args.full, output_dir=args.output)
            m = res['metrics']
            if args.full:
                print(f'[{ds.upper():5s}] B4={m["BLEU4"]:.2f} M={m["METEOR"]:.2f} R={m["ROUGE_L"]:.2f} '
                      f'C={m["CIDEr"]:.2f} Sm*={m["S_m_star"]:.2f} | chg={m["changed_CIDEr"]:.2f} '
                      f'unc={m["unchanged_CIDEr"]:.2f} | FN={m["FN"]} FP={m["FP"]} | sha={res["prediction_sha256"][:12]}')
            else:
                print(f'[{ds.upper():5s}] B4={m["BLEU4"]:.2f} C={m["CIDEr"]:.2f} | '
                      f'FN={m["FN"]} FP={m["FP"]} | sha={res["prediction_sha256"][:12]}')
    elif args.cmd == 'extract-dino':
        rows = load_split(args.dataset, args.split)
        extract_dino_features(rows, args.images, args.dino, args.output, repo_path=args.dino_repo, batch_size=args.batch_size)
        print(f'Saved DINOv3-SAT features to {args.output}')
    elif args.cmd == 'beam':
        rows = load_split(args.dataset, args.split)
        vocab = load_vocab(args.dataset)
        if args.features is not None:
            feats = load_visual_features(args.features, rows)
        else:
            if args.images is None or args.visual is None:
                raise ValueError('Provide either --features or both --images and --visual.')
            feats = extract_visual_features(rows, args.images, args.visual, dataset=args.dataset)
        names = [r['name'] for r in rows]
        if args.save_features is not None:
            args.save_features.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'features': feats, 'names': names}, args.save_features)
        gen_path = args.generator or (ROOT / 'weights' / args.dataset / 'generator.pt')
        model = load_captioner(vocab, gen_path)
        pool = generate_candidate_pool(model, feats, vocab, width=15, beam_only=args.beam_only)
        pool.update(names=names, dataset=args.dataset, split=args.split)
        validate_pool(pool, rows, args.dataset, args.split)
        write_json(args.output, pool)
        print(f'Saved Beam-15 pool ({len(rows)} pairs) to {args.output}')
    elif args.cmd == 'rerank':
        rows = load_split(args.dataset, args.split)
        pool = read_json(args.beams)
        validate_pool(pool, rows, args.dataset, args.split, post_rl=True)
        verifier_path = args.verifier or (ROOT / 'weights' / args.dataset / 'stage3_adapted.pt')
        verifier, metadata = load_verifier_checkpoint(verifier_path)
        alpha, gamma = rerank_weights(metadata, args.dataset, args.alpha, args.gamma)

        cands = pool['candidates']
        uniq = sorted({c for row in cands for c in row})
        t_map = {t: i for i, t in enumerate(uniq)}
        clip_enc = load_clip_text_encoder(args.visual_ce)
        embs = encode_texts(clip_enc, uniq)
        del clip_enc
        torch.cuda.empty_cache()

        dino = np.load(args.dino, mmap_mode='r')
        t0 = time.perf_counter()
        scores = score_pool(verifier, dino, cands, t_map, embs)
        dt = time.perf_counter() - t0

        picks = rerank_select(cands, np.asarray(pool['logps'], dtype=np.float64), scores, alpha, gamma)
        captions = [cands[i][p] for i, p in enumerate(picks)]
        templates = set(load_config(args.dataset)['no_change_templates'])
        metrics = compute_metrics(args.dataset, rows, captions, templates, full=args.full)
        out = {'dataset': args.dataset, 'split': args.split, 'alpha': alpha, 'gamma': gamma,
               'scoring_seconds': dt, 'metrics': metrics,
               'predictions': [{'name': r['name'], 'caption': c} for r, c in zip(rows, captions)]}
        write_json(args.output, out)
        print(f'Reranked {len(rows)} pairs in {dt:.2f}s | CIDEr={metrics["CIDEr"]:.2f} BLEU4={metrics["BLEU4"]:.2f}')


if __name__ == '__main__':
    main()
