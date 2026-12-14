"""Unified training CLI for DINO-CC (Verify -> Reward -> Adapt; strictly Val-only selection).

Examples:
    python train.py verifier levir --train-dino ... --val-dino ... --train-pool ... --val-pool ... --output runs/levir/stage1
    python train.py scst     levir --ce ... --train-feats ... --val-feats ... --train-dino ... --verifier ... --calib ... --output runs/levir/stage2
    python train.py adapt    levir --init ... --train-dino ... --val-dino ... --train-pool ... --val-pool ... --output runs/levir/stage3
"""

import argparse
from pathlib import Path

from src.datasets import DATASETS
from src.train_scst import train_scst
from src.train_verifier import train_verifier


def main():
    parser = argparse.ArgumentParser(description='Train DINO-CC stages (Verify -> Reward -> Adapt; Val-only selection).')
    sub = parser.add_subparsers(dest='stage', required=True)

    for name in ('verifier', 'adapt'):
        p = sub.add_parser(name, help=f'Train {"Stage 1 (Verify)" if name == "verifier" else "Stage 3 (Adapt, val-gated e=0..5)"} 2.98M verifier (Val-only selection)')
        p.add_argument('dataset', choices=DATASETS)
        p.add_argument('--train-dino', type=Path, required=True)
        p.add_argument('--val-dino', type=Path, required=True)
        p.add_argument('--train-pool', type=Path, required=True)
        p.add_argument('--val-pool', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--visual-ce', type=Path, default=None, help='Optional RSCaMa CE checkpoint supplying frozen CLIP text weights')
        p.add_argument('--init', type=Path, default=None, help='Initial verifier weights (required for Stage 3 adapt)')
        p.add_argument('--epochs', type=int, default=None)
        p.add_argument('--batch-size', type=int, default=None)
        p.add_argument('--lr', type=float, default=None)
        p.add_argument('--seed', type=int, default=42)

    p_scst = sub.add_parser('scst', help='Train Stage 2 (Reward) bounded online visual-reward SCST generator (Val-only selection)')
    p_scst.add_argument('dataset', choices=DATASETS)
    p_scst.add_argument('--ce', type=Path, required=True, help='Initial CE generator checkpoint')
    p_scst.add_argument('--train-feats', type=Path, required=True, help='Cached RSCaMa visual features for train')
    p_scst.add_argument('--val-feats', type=Path, required=True, help='Cached RSCaMa visual features for val')
    p_scst.add_argument('--train-dino', type=Path, required=True, help='Cached DINOv3-SAT features for train')
    p_scst.add_argument('--verifier', type=Path, required=True, help='Frozen Stage 1 3M verifier checkpoint')
    p_scst.add_argument('--calib', type=Path, required=True, help='Train-only reward_calibration.json')
    p_scst.add_argument('--visual-ce', type=Path, default=None, help='Optional CE checkpoint supplying frozen CLIP text weights')
    p_scst.add_argument('--output', type=Path, required=True)
    p_scst.add_argument('--beta', type=float, default=0.15)
    p_scst.add_argument('--epochs', type=int, default=None)
    p_scst.add_argument('--seed', type=int, default=None)

    args = parser.parse_args()
    if args.stage in ('verifier', 'adapt'):
        if args.stage == 'adapt' and args.init is None:
            raise ValueError('Stage 3 adaptation requires --init pointing to the Stage 1 verifier checkpoint.')
        train_verifier(
            dataset=args.dataset,
            train_dino=args.train_dino,
            val_dino=args.val_dino,
            train_pool_path=args.train_pool,
            val_pool_path=args.val_pool,
            output_dir=args.output,
            visual_ce_path=args.visual_ce,
            init_weights=args.init,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            is_adaptation=(args.stage == 'adapt'),
        )
    else:
        train_scst(
            dataset=args.dataset,
            ce_weights=args.ce,
            train_visual_feats=args.train_feats,
            val_visual_feats=args.val_feats,
            train_dino_feats=args.train_dino,
            verifier_weights=args.verifier,
            calibration_json=args.calib,
            output_dir=args.output,
            visual_ce_for_clip=args.visual_ce,
            beta=args.beta,
            epochs=args.epochs,
            seed=args.seed,
        )


if __name__ == '__main__':
    main()
