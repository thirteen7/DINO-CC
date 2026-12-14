"""Frozen DINOv3-ViT-L/16-SAT493M 16x16x1024 bi-temporal spatial patch extractor."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2

IMAGE_SIZE = 256
NUM_TOKENS = 256
FEATURE_WIDTH = 1024
SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)


def load_dinov3_sat(weights_path: Path, repo_path: Path = None, device: str = 'cuda'):
    """Load frozen DINOv3-ViT-L/16-SAT493M either from a local dinov3 repo or torch.hub."""
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f'DINOv3-SAT493M weights not found: {weights_path}')

    if repo_path is not None:
        sys.path.insert(0, str(Path(repo_path).resolve()))
        from dinov3.hub.backbones import Weights, dinov3_vitl16
        model = dinov3_vitl16(weights=Weights.SAT493M, pretrained=False)
    else:
        try:
            from dinov3.hub.backbones import Weights, dinov3_vitl16
            model = dinov3_vitl16(weights=Weights.SAT493M, pretrained=False)
        except ImportError:
            model = torch.hub.load('facebookresearch/dinov3', 'dinov3_vitl16', pretrained=False)

    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def extract_dino_features(rows: list, image_root: Path, weights_path: Path, output_npy: Path,
                          repo_path: Path = None, batch_size: int = 32, workers: int = 4, device: str = 'cuda'):
    """Extract [N, 2, 256, 1024] float16 DINOv3-SAT patch features for bi-temporal pairs."""
    image_root = Path(image_root)
    output_npy = Path(output_npy)
    output_npy.parent.mkdir(parents=True, exist_ok=True)

    transform = v2.Compose([
        v2.ToImage(),
        v2.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(SAT_MEAN, SAT_STD),
    ])

    def decode(rel_path: str):
        with Image.open(image_root / rel_path) as img:
            return transform(img.convert('RGB'))

    model = load_dinov3_sat(weights_path, repo_path=repo_path, device=device)
    flat_paths = [p for row in rows for p in row['media']]
    total_pairs = len(rows)
    features = np.empty((total_pairs * 2, NUM_TOKENS, FEATURE_WIDTH), dtype=np.float16)

    with ThreadPoolExecutor(max_workers=workers) as pool, torch.inference_mode():
        for start in range(0, len(flat_paths), batch_size):
            batch_paths = flat_paths[start:start + batch_size]
            tensor = torch.stack(list(pool.map(decode, batch_paths))).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(torch.device(device).type == 'cuda')):
                out = model.forward_features(tensor)['x_norm_patchtokens']
            features[start:start + len(batch_paths)] = out.to(torch.float16).cpu().numpy()

    features = features.reshape(total_pairs, 2, NUM_TOKENS, FEATURE_WIDTH)
    if not np.isfinite(features).all():
        raise FloatingPointError('Non-finite DINOv3-SAT features encountered.')
    np.save(output_npy, features, allow_pickle=False)
    return features
