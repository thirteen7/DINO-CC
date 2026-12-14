"""Stage 1 (Verify) and Stage 3 (Adapt, validation-gated e in {0..5}) training for the DINO-CC 2.98M verifier.

CRITICAL REPRODUCIBILITY RULE:
All epoch selection, BLEU-4 floor checks, and (alpha, gamma) reranking calibration
strictly use the VALIDATION split only. The Test split is never accessed during training.
"""

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vendor.cider_reward.ciderD import CiderD
from vendor.metrics.bleu.bleu import Bleu
from .clip_text import encode_texts, load_clip_text_encoder
from .datasets import (
    flip_direction,
    is_changed_example,
    is_unchanged_caption,
    load_config,
    load_split,
    read_json,
    synthesize_degeneration,
    validate_pool,
    write_json,
)
from .evaluation import compute_metrics, rerank_select
from .verifier import BiTemporalVerifier, verifier_loss

ALPHAS = (0.0, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0)
GAMMAS = (0.0, 0.05, 0.10, 0.15)


def compute_joint_targets(dataset: str, train_rows: list, train_pool: dict, bleu_weight: float = 0.5) -> np.ndarray:
    """Compute per-candidate joint listwise target r = raw CIDEr-D + w_b * 10 * sentence_BLEU4."""
    gts = {str(i): [' '.join(toks) for toks in row['references']] for i, row in enumerate(train_rows)}
    scorer = CiderD(df='corpus', sigma=6.0)
    scorer.fit(gts)

    n_img = len(train_rows)
    n_cand = len(train_pool['candidates'][0])
    targets = np.zeros((n_img, n_cand), dtype=np.float32)

    for slot in range(n_cand):
        res = [{'image_id': str(i), 'caption': [train_pool['candidates'][i][slot]]} for i in range(n_img)]
        _, cider_scores = scorer.compute_score(gts, res)
        for i in range(n_img):
            hyp = [[train_pool['candidates'][i][slot]]]
            ref = [gts[str(i)]]
            bleu4 = float(Bleu(4).compute_score(ref, hyp)[0][3])
            targets[i, slot] = float(cider_scores[i]) + bleu_weight * 10.0 * bleu4
    return targets


def sample_texts(refs: list, seed: int, epoch: int, idx: int):
    """Use exactly the same positive and degeneration in precomputation and training."""
    rng = random.Random(f'{seed}:{epoch}:{idx}')
    pos = rng.choice(refs)
    return pos, synthesize_degeneration(pos, rng)


class VerifierTrainDataset(Dataset):
    def __init__(self, dataset: str, rows: list, dino_feats: np.ndarray, pool: dict,
                 joint_targets: np.ndarray, text_to_idx: dict, text_embs: np.ndarray,
                 templates: list, seed: int = 42):
        self.dataset = dataset
        self.rows = rows
        self.dino = dino_feats
        self.pool = pool
        self.targets = joint_targets
        self.text_to_idx = text_to_idx
        self.text_embs = text_embs
        self.templates = templates
        self.template_set = set(templates)
        self.seed = seed
        self.epoch = 1

        self.changed = [is_changed_example(dataset, r, self.template_set) for r in rows]
        self.refs = [[' '.join(toks) for toks in r['references']] for r in rows]
        self.changed_caps = [c for i, caps in enumerate(self.refs) if self.changed[i] for c in caps]
        self.unchanged_caps = list(templates)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        pos, degen = sample_texts(self.refs[idx], self.seed, self.epoch, idx)
        rng = random.Random(f'state:{self.seed}:{self.epoch}:{idx}')
        is_chg = self.changed[idx]
        state_neg = rng.choice(self.unchanged_caps if is_chg else self.changed_caps)
        dir_neg = flip_direction(pos) if is_chg else None
        has_dir = float(dir_neg is not None and dir_neg in self.text_to_idx)
        dir_text = dir_neg if has_dir else state_neg

        degen_id = self.text_to_idx[degen]

        cand_ids = [self.text_to_idx[c] for c in self.pool['candidates'][idx]]
        ref_ids = [self.text_to_idx[r] for r in self.refs[idx][:5]]
        while len(ref_ids) < 5:
            ref_ids.append(ref_ids[-1])

        return {
            'visual': torch.from_numpy(np.array(self.dino[idx], copy=True)),
            'text': torch.from_numpy(np.stack([
                self.text_embs[self.text_to_idx[pos]],
                self.text_embs[self.text_to_idx[state_neg]],
                self.text_embs[self.text_to_idx[dir_text]],
            ]).copy()),
            'candidate_text': torch.from_numpy(self.text_embs[cand_ids].copy()),
            'degradation_text': torch.from_numpy(self.text_embs[degen_id].copy()),
            'joint_target': torch.from_numpy(self.targets[idx].copy()),
            'direction': torch.tensor(has_dir, dtype=torch.float32),
            'changed': torch.tensor(is_chg, dtype=torch.bool),
            'positive_id': torch.tensor(self.text_to_idx[pos], dtype=torch.long),
            'ref_ids': torch.tensor(ref_ids, dtype=torch.long),
        }


@torch.inference_mode()
def score_pool(model: BiTemporalVerifier, dino_feats: np.ndarray, candidates: list,
               text_to_idx: dict, text_embs: np.ndarray, batch_size: int = 32,
               chunk: int = 16, device: str = 'cuda') -> np.ndarray:
    model.eval()
    n = len(candidates)
    k = len(candidates[0])
    out = np.zeros((n, k), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        vis = torch.from_numpy(np.array(dino_feats[start:end], copy=True)).to(device)
        ids = [[text_to_idx[c] for c in candidates[i]] for i in range(start, end)]
        txt = torch.from_numpy(text_embs[np.asarray(ids)]).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(torch.device(device).type == 'cuda')):
            scores = model(vis, txt, chunk=chunk)
        out[start:end] = scores.float().cpu().numpy()
    return out


def select_val_hyperparams(dataset: str, val_rows: list, val_pool: dict, val_scores_by_epoch: dict,
                           templates: set, rule: str = 'J') -> dict:
    """Select (epoch, alpha, gamma) STRICTLY on the validation split with val Top-1 BLEU-4 guard."""
    val_cands = val_pool['candidates']
    val_logps = np.asarray(val_pool['logps'], dtype=np.float64)
    top1_caps = [row[0] for row in val_cands]
    top1_metrics = compute_metrics(dataset, val_rows, top1_caps, templates, full=False)
    bleu_floor = top1_metrics['BLEU4']

    best = None
    best_key = None
    for epoch, score_mat in sorted(val_scores_by_epoch.items()):
        for alpha in ALPHAS:
            for gamma in GAMMAS:
                picks = rerank_select(val_cands, val_logps, score_mat, alpha, gamma)
                caps = [val_cands[i][p] for i, p in enumerate(picks)]
                m = compute_metrics(dataset, val_rows, caps, templates, full=False)
                if m['BLEU4'] < bleu_floor:
                    continue
                obj = m['CIDEr'] + (2.0 * m['BLEU4'] if rule == 'J' else 0.0)
                # At equal J the unadapted model wins before any metric tie-breaker.
                key = (obj, epoch == 0, m['CIDEr'], m['BLEU4'], -epoch, -alpha, -gamma)
                if best_key is None or key > best_key:
                    best_key = key
                    best = {'epoch': int(epoch), 'alpha': float(alpha), 'gamma': float(gamma),
                            'val_metrics': m, 'val_top1_bleu4_floor': float(bleu_floor), 'rule': rule}
    if best is None:
        best = {'epoch': min(val_scores_by_epoch), 'alpha': 0.0, 'gamma': 0.0,
                'val_metrics': top1_metrics, 'val_top1_bleu4_floor': float(bleu_floor), 'rule': rule}
    return best


def train_verifier(dataset: str, train_dino: Path, val_dino: Path, train_pool_path: Path,
                   val_pool_path: Path, output_dir: Path, visual_ce_path: Path = None,
                   init_weights: Path = None, epochs: int = None, batch_size: int = None,
                   lr: float = None, seed: int = 42, is_adaptation: bool = False,
                   device: str = 'cuda') -> dict:
    """Train Stage 1 verifier or Stage 3 adapted verifier using STRICTLY Val-only selection."""
    cfg = load_config(dataset)
    templates = cfg['no_change_templates']
    template_set = set(templates)
    train_rows = load_split(dataset, 'train')
    val_rows = load_split(dataset, 'val')
    train_pool = read_json(train_pool_path)
    val_pool = read_json(val_pool_path)
    for split, rows, pool in (('train', train_rows, train_pool), ('val', val_rows, val_pool)):
        validate_pool(pool, rows, dataset, split, post_rl=is_adaptation)
    if is_adaptation and init_weights is None:
        raise ValueError('Stage 3 requires Stage 1 weights for the epoch 0 comparison')

    stage_cfg = cfg['stage3_adapt'] if is_adaptation else cfg['stage1_verifier']
    epochs = int(epochs or stage_cfg['epochs'])
    batch_size = int(batch_size or stage_cfg['batch_size'])
    lr = float(lr or stage_cfg['lr'])
    degen_weight = float(stage_cfg.get('degradation_weight', 0.4))
    temp = float(stage_cfg.get('temperature', 1.0))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Collect and encode all unique train + val texts with frozen CLIP text tower
    unique_texts = set(templates)
    for rows, pool in ((train_rows, train_pool), (val_rows, val_pool)):
        for r in rows:
            for toks in r['references']:
                cap = ' '.join(toks)
                unique_texts.add(cap)
                flipped = flip_direction(cap)
                if flipped:
                    unique_texts.add(flipped)
        for cands in pool['candidates']:
            unique_texts.update(cands)
    # Pre-synthesize deterministic epoch degeneration texts so all embeddings are cached
    for ep in range(1, epochs + 1):
        for idx, r in enumerate(train_rows):
            _, degen = sample_texts([' '.join(t) for t in r['references']], seed, ep, idx)
            unique_texts.add(degen)

    sorted_texts = sorted(unique_texts)
    text_to_idx = {t: i for i, t in enumerate(sorted_texts)}
    clip_encoder = load_clip_text_encoder(visual_ce_path, device=device)
    text_embs = encode_texts(clip_encoder, sorted_texts, batch_size=128, device=device)
    del clip_encoder
    torch.cuda.empty_cache()

    train_dino_arr = np.load(train_dino, mmap_mode='r')
    val_dino_arr = np.load(val_dino, mmap_mode='r')
    joint_targets = compute_joint_targets(dataset, train_rows, train_pool, bleu_weight=0.5)

    ds = VerifierTrainDataset(dataset, train_rows, train_dino_arr, train_pool, joint_targets,
                              text_to_idx, text_embs, templates, seed=seed)
    model = BiTemporalVerifier().to(device)
    if init_weights is not None:
        payload = torch.load(init_weights, map_location='cpu', weights_only=True)
        state = payload['model'] if isinstance(payload, dict) and 'model' in payload else payload
        model.load_state_dict(state, strict=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * math.ceil(len(ds) / batch_size))
    warmup_steps = max(1, math.ceil(len(ds) / batch_size)) if not is_adaptation else 0
    step = 0
    val_scores_by_epoch = {}

    # For Stage 3 (Adapt), evaluate unadapted Stage 1 init (e = 0) on val so adaptation is validation-gated
    if is_adaptation and init_weights is not None:
        val_scores_by_epoch[0] = score_pool(model, val_dino_arr, val_pool['candidates'], text_to_idx, text_embs, device=device)
        torch.save({'model': model.state_dict(), 'epoch': 0, 'dataset': dataset, 'adapted': False}, output_dir / 'epoch_00.pt')

    for ep in range(1, epochs + 1):
        ds.epoch = ep
        gen = torch.Generator().manual_seed(seed * 1000 + ep)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)
        model.train()
        running_loss = 0.0
        for batch in loader:
            step += 1
            if warmup_steps and step <= warmup_steps:
                cur_lr = lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr
            gpu_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(torch.device(device).type == 'cuda')):
                loss, _ = verifier_loss(model, gpu_batch, chunk=16, temperature=temp, degradation_weight=degen_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach()) * len(gpu_batch['changed'])

        torch.save({'model': model.state_dict(), 'epoch': ep, 'dataset': dataset}, output_dir / f'epoch_{ep:02d}.pt')
        val_scores = score_pool(model, val_dino_arr, val_pool['candidates'], text_to_idx, text_embs, device=device)
        val_scores_by_epoch[ep] = val_scores
        print(f'[{"adapt" if is_adaptation else "verifier"}:{dataset}] ep={ep:02d}/{epochs} '
              f'loss={running_loss / len(ds):.4f}', flush=True)

    # STRICTLY Val-only selection of best (epoch, alpha, gamma); Stage 3 adopts e>0 only when strictly improving over e=0
    selection = select_val_hyperparams(dataset, val_rows, val_pool, val_scores_by_epoch, template_set, rule='J')
    best_ep = selection['epoch']
    best_state = torch.load(output_dir / f'epoch_{best_ep:02d}.pt', map_location='cpu', weights_only=True)['model']
    best_path = output_dir / ('stage3_adapted.pt' if is_adaptation else 'stage1_verifier.pt')
    torch.save({
        'model': best_state,
        'epoch': best_ep,
        'adapted': bool(is_adaptation and best_ep > 0),
        'alpha': selection['alpha'],
        'gamma': selection['gamma'],
        'dataset': dataset,
        'selection_split': 'val',
    }, best_path)

    receipt = {'dataset': dataset, 'stage': 'stage3_adapt' if is_adaptation else 'stage1_verifier',
               'selection_split': 'val', 'val_selection': selection, 'best_weights': str(best_path)}

    # For Stage 1, calibrate bounded online reward strictly on Train split
    if not is_adaptation:
        model.load_state_dict(best_state, strict=True)
        train_scores = score_pool(model, train_dino_arr, train_pool['candidates'], text_to_idx, text_embs, device=device)
        mu = float(train_scores.mean())
        sigma = float(train_scores.std())
        calib = {'fit_split': 'train', 'images': len(train_rows), 'mu_train': mu, 'sigma_train': sigma,
                 'formula': 'tanh((s - mu_train) / sigma_train)', 'selected_epoch_on_val': best_ep}
        write_json(output_dir / 'reward_calibration.json', calib)
        receipt['reward_calibration'] = calib

    write_json(output_dir / 'val_selection_receipt.json', receipt)
    return receipt
