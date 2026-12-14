"""Offline & GPU integrity verifier for the DINO-CC paper archive.

Checks:
1. Optional download of the 9 released checkpoints from Hugging Face (--download).
2. SHA-256 checksums of all released weights and reward calibrations (weights/SHA256SUMS.json).
3. Strict PyTorch state_dict loading of all 9 released checkpoints (3 datasets x 3 stages)
   and exact trainable parameter count (2,975,842 for the Bi-Temporal Semantic Verifier).
4. Full replay of all 2,823 Test captions (LEVIR 1,929 + WHU 744 + Dubai 150) and metric
   parity against configs/<dataset>.json strict val-locked paper numbers.
"""

import argparse
import hashlib
from pathlib import Path

import torch

from infer import replay_dataset
from src.captioner import load_captioner
from src.datasets import DATASETS, ROOT, load_config, load_vocab, read_json
from src.verifier import PARAMETERS, load_verifier

DEFAULT_HF_REPO = 'logonod/DINO-CC'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_weights(repo_id: str = DEFAULT_HF_REPO):
    """Download the 9 released .pt checkpoints from Hugging Face Hub into weights/."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            'Downloading weights requires huggingface_hub: pip install huggingface_hub'
        ) from exc
    print(f'[INFO] Downloading DINO-CC checkpoints from https://huggingface.co/{repo_id} ...')
    snapshot_download(
        repo_id=repo_id,
        repo_type='model',
        allow_patterns=['weights/**/*.pt'],
        local_dir=str(ROOT),
    )
    print('[OK] Downloaded checkpoints into weights/.')


def verify_checksums():
    manifest = read_json(ROOT / 'weights/SHA256SUMS.json')
    missing = [rel for rel in manifest if not (ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f'Missing {len(missing)} weight file(s) (e.g., {missing[0]}).\n'
            f'Download checkpoints from Hugging Face first:\n'
            f'  python verify_archive.py --download --full\n'
            f'or:\n'
            f'  huggingface-cli download {DEFAULT_HF_REPO} --include "weights/**/*.pt" --local-dir .'
        )
    for rel, info in manifest.items():
        path = ROOT / rel
        actual = sha256(path)
        if actual != info['sha256']:
            raise AssertionError(f'SHA-256 mismatch for {rel}: {actual} != {info["sha256"]}')
    print(f'[OK] Verified SHA-256 checksums for {len(manifest)} weight/calibration files.')


def verify_weight_loading():
    for ds in DATASETS:
        vocab = load_vocab(ds)
        gen = load_captioner(vocab, ROOT / 'weights' / ds / 'generator.pt', device='cpu')
        assert sum(p.numel() for p in gen.parameters()) > 0
        for stage in ('stage1_verifier.pt', 'stage3_adapted.pt'):
            ver = load_verifier(ROOT / 'weights' / ds / stage, device='cpu')
            n_params = sum(p.numel() for p in ver.parameters())
            assert n_params == PARAMETERS, f'{ds}/{stage}: expected {PARAMETERS} params, got {n_params}'
    print(f'[OK] Strict-loaded all 9 released checkpoints (verifiers: exactly {PARAMETERS:,} params each).')


def verify_replay(full: bool = False):
    for ds in DATASETS:
        cfg = load_config(ds)
        expected = cfg['paper_endpoint']['reported_metrics']
        res = replay_dataset(ds, full=full)
        m = res['metrics']
        keys = ('BLEU1', 'BLEU2', 'BLEU3', 'BLEU4', 'CIDEr', 'FN', 'FP')
        if full:
            keys += ('METEOR', 'ROUGE_L', 'S_m_star')
        for k in keys:
            diff = abs(m[k] - expected[k])
            if diff > 0.02:
                raise AssertionError(f'{ds} {k}: replayed {m[k]:.4f} vs reported {expected[k]:.2f} (diff={diff:.4f})')
        print(f'[OK] Replay {ds.upper():5s} ({res["count"]} pairs): '
              + ' '.join(f'{k}={m[k]:.2f}' for k in keys)
              + f' | sha={res["prediction_sha256"][:12]}')


def main():
    parser = argparse.ArgumentParser(description='Verify DINO-CC paper archive integrity.')
    parser.add_argument('--download', action='store_true', help='Download weights from Hugging Face Hub before verifying')
    parser.add_argument('--hf-repo', default=DEFAULT_HF_REPO, help=f'Hugging Face model repo (default: {DEFAULT_HF_REPO})')
    parser.add_argument('--skip-weights', action='store_true', help='Skip .pt checksum/loading checks and replay Test metrics only')
    parser.add_argument('--full', action='store_true', help='Verify Java METEOR 1.5, ROUGE-L, and S_m* as well')
    args = parser.parse_args()
    if args.download:
        download_weights(args.hf_repo)
    if not args.skip_weights:
        verify_checksums()
        verify_weight_loading()
    verify_replay(full=args.full)
    print('ALL ARCHIVE VERIFICATION CHECKS PASSED.')


if __name__ == '__main__':
    main()
