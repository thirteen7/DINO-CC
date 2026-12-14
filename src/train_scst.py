"""Stage 2 (Reward): Bounded Online Visual-Reward SCST with frozen 2.98M verifier and Val-only selection.

Composite reward:
    R(c) = R_CIDEr-D(c) + 0.45 * R_BLEU-4(c) + beta * tanh((s_phi(I_A, I_B, c) - mu_train) / sigma_train)

CRITICAL REPRODUCIBILITY RULE:
Best generator checkpoint is selected STRICTLY by maximum validation greedy CIDEr-D (with repetition guard).
The Test split is never accessed during training.
"""

import math
from pathlib import Path

import numpy as np
import torch

from vendor.cider_reward.ciderD import CiderD
from vendor.metrics.bleu.bleu import Bleu
from .captioner import ChangeCaptioner, decode_token_ids, load_captioner, load_visual_features
from .clip_text import encode_texts, load_clip_text_encoder
from .datasets import load_config, load_split, load_vocab, read_json, write_json
from .evaluation import adjacent_repetition_rate, compute_metrics
from .verifier import bounded_reward, load_verifier


def cosine_lr(step: int, total_steps: int, lr_max: float = 5e-5, lr_min: float = 5e-6) -> float:
    prog = min(1.0, max(0.0, (step - 1) / max(1, total_steps - 1)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


@torch.inference_mode()
def decode_greedy(model: ChangeCaptioner, features: torch.Tensor, vocab: dict,
                  batch_size: int = 32, device: str = 'cuda') -> list:
    model.eval()
    captions = []
    for start in range(0, len(features), batch_size):
        ids, _ = model.sample(features[start:start + batch_size].to(device), method='greedy', sample_n=1)
        captions.extend(decode_token_ids(ids.cpu().tolist(), vocab))
    return captions


def train_scst(dataset: str, ce_weights: Path, train_visual_feats: Path, val_visual_feats: Path,
               train_dino_feats: Path, verifier_weights: Path, calibration_json: Path,
               output_dir: Path, visual_ce_for_clip: Path = None, beta: float = 0.15,
               bleu_weight: float = 0.45, epochs: int = None, batch_size: int = 10,
               sample_n: int = 5, lr_max: float = 5e-5, lr_min: float = 5e-6,
               seed: int = None, device: str = 'cuda') -> dict:
    """Run online DINO-Reward SCST and select best generator strictly on validation CIDEr."""
    cfg = load_config(dataset)
    scst_cfg = cfg['stage2_scst']
    epochs = int(epochs or scst_cfg['epochs'])
    seed = int(seed if seed is not None else scst_cfg['seed'])
    templates = set(cfg['no_change_templates'])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    vocab = load_vocab(dataset)
    train_rows = load_split(dataset, 'train')
    val_rows = load_split(dataset, 'val')
    train_feats = load_visual_features(train_visual_feats, train_rows)
    val_feats = load_visual_features(val_visual_feats, val_rows)

    model = load_captioner(vocab, ce_weights, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_max)

    # Strictly frozen 3M verifier + CLIP text encoder for online reward
    verifier = None
    clip_text = None
    train_dino = None
    mu, sigma = 0.0, 1.0
    if beta > 0:
        verifier = load_verifier(verifier_weights, device=device).eval().requires_grad_(False)
        clip_text = load_clip_text_encoder(visual_ce_for_clip or ce_weights, device=device).eval().requires_grad_(False)
        train_dino = np.load(train_dino_feats, mmap_mode='r')
        calib = read_json(calibration_json)
        mu, sigma = float(calib['mu_train']), float(calib['sigma_train'])

    # Initialize corpus CIDEr-D scorer on Train references only
    gts = {str(i): [' '.join(toks) for toks in row['references']] for i, row in enumerate(train_rows)}
    cider_scorer = CiderD(df='corpus', sigma=6.0)
    cider_scorer.fit(gts)

    steps_per_epoch = math.ceil(len(train_rows) / batch_size)
    total_steps = epochs * steps_per_epoch
    global_step = 0
    history = []
    best_val_cider = -1.0
    best_epoch = None

    for ep in range(1, epochs + 1):
        order = torch.randperm(len(train_rows), generator=torch.Generator().manual_seed(seed * 100 + ep))
        model.train()
        ep_loss = 0.0
        for batch_indices in order.split(batch_size):
            global_step += 1
            cur_lr = cosine_lr(global_step, total_steps, lr_max=lr_max, lr_min=lr_min)
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr

            idx_list = batch_indices.tolist()
            feats = train_feats[batch_indices].to(device)
            bsz = len(idx_list)

            # Sampled rollout (with gradients) and greedy baseline (no gradients)
            sample_ids, sample_logps = model.sample(feats, method='sample', sample_n=sample_n)
            with torch.no_grad():
                model.eval()
                greedy_ids, _ = model.sample(feats, method='greedy', sample_n=1)
                model.train()

            sample_caps = decode_token_ids(sample_ids.cpu().tolist(), vocab)
            greedy_caps = decode_token_ids(greedy_ids.cpu().tolist(), vocab)

            # Language rewards: CIDEr-D + 0.45 * sentence BLEU-4
            sub_gts = {str(k): gts[str(idx_list[k])] for k in range(bsz)}
            samp_res = [{'image_id': str(k // sample_n), 'caption': [sample_caps[k]]} for k in range(bsz * sample_n)]
            gree_res = [{'image_id': str(k), 'caption': [greedy_caps[k]]} for k in range(bsz)]
            _, samp_cider = cider_scorer.compute_score(sub_gts, samp_res)
            _, gree_cider = cider_scorer.compute_score(sub_gts, gree_res)

            samp_bleu = np.array([
                Bleu(4).compute_score([sub_gts[str(k // sample_n)]], [[sample_caps[k]]])[0][3]
                for k in range(bsz * sample_n)
            ], dtype=np.float32)
            gree_bleu = np.array([
                Bleu(4).compute_score([sub_gts[str(k)]], [[greedy_caps[k]]])[0][3]
                for k in range(bsz)
            ], dtype=np.float32)

            r_sample = np.asarray(samp_cider, dtype=np.float32) + bleu_weight * samp_bleu
            r_greedy = np.asarray(gree_cider, dtype=np.float32) + bleu_weight * gree_bleu

            # Online frozen 3M DINO-SAT semantic reward
            if beta > 0:
                with torch.no_grad():
                    all_caps = sample_caps + greedy_caps
                    uniq = sorted(set(all_caps))
                    u_map = {t: i for i, t in enumerate(uniq)}
                    embs = encode_texts(clip_text, uniq, batch_size=128, device=device)
                    vis = torch.from_numpy(np.array(train_dino[idx_list], copy=True)).to(device)
                    ctx = verifier.encode(vis)
                    grouped = [
                        [u_map[sample_caps[i * sample_n + j]] for j in range(sample_n)] + [u_map[greedy_caps[i]]]
                        for i in range(bsz)
                    ]
                    txt = torch.from_numpy(embs[np.asarray(grouped)]).to(device)
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(torch.device(device).type == 'cuda')):
                        raw = verifier.score(ctx, txt, chunk=16)
                    safe = bounded_reward(raw, mu, sigma).cpu().numpy()
                    r_sample = r_sample + beta * safe[:, :sample_n].reshape(-1)
                    r_greedy = r_greedy + beta * safe[:, sample_n]

            advantage = torch.from_numpy(r_sample - np.repeat(r_greedy, sample_n)).to(device)
            # Token-level policy gradient loss over active tokens up to EOS
            nonzero = sample_ids.ne(0).float()
            mask = torch.cat((torch.ones((len(sample_ids), 1), device=device), nonzero[:, :-1]), dim=1)
            chosen_lp = sample_logps.gather(-1, sample_ids.unsqueeze(-1)).squeeze(-1)
            loss = -(chosen_lp * mask * advantage.unsqueeze(1)).sum() / mask.sum().clamp_min(1.0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 0.1)
            optimizer.step()
            ep_loss += float(loss.detach())

        # Save epoch checkpoint and evaluate STRICTLY on Validation split
        torch.save({'model': model.state_dict(), 'epoch': ep, 'beta': beta, 'seed': seed},
                   output_dir / f'epoch_{ep:02d}.pt')
        val_caps = decode_greedy(model, val_feats, vocab, device=device)
        val_metrics = compute_metrics(dataset, val_rows, val_caps, templates, full=False)
        rep = adjacent_repetition_rate(val_caps)
        history.append({'epoch': ep, 'loss': ep_loss / steps_per_epoch, 'val': val_metrics, 'val_repeat_rate': rep})
        print(f'[scst:{dataset} beta={beta}] ep={ep:02d}/{epochs} '
              f'val_CIDEr={val_metrics["CIDEr"]:.2f} val_BLEU4={val_metrics["BLEU4"]:.2f} rep={rep:.4f}', flush=True)

        if rep <= 0.01 and val_metrics['CIDEr'] > best_val_cider:
            best_val_cider = val_metrics['CIDEr']
            best_epoch = ep
        if rep > 0.01:
            print(f'[scst:{dataset}] Safety stop triggered at epoch {ep}: val_repeat_rate={rep:.4f} > 1%', flush=True)
            break

    if best_epoch is None:
        write_json(output_dir / 'val_selection_receipt.json', {
            'dataset': dataset, 'beta': beta, 'seed': seed, 'selection_split': 'val',
            'best_epoch': None, 'best_weights': None, 'history': history,
        })
        raise RuntimeError('No SCST epoch passed validation. No generator.pt was exported.')
    best_state = torch.load(output_dir / f'epoch_{best_epoch:02d}.pt', map_location='cpu', weights_only=True)['model']
    best_path = output_dir / 'generator.pt'
    torch.save({'model': best_state, 'epoch': best_epoch, 'beta': beta, 'seed': seed, 'selection_split': 'val'}, best_path)

    receipt = {'dataset': dataset, 'beta': beta, 'seed': seed, 'selection_split': 'val',
               'best_epoch': best_epoch, 'best_val_cider': best_val_cider,
               'best_weights': str(best_path), 'history': history}
    write_json(output_dir / 'val_selection_receipt.json', receipt)
    return receipt
