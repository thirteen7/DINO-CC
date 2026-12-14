"""Frozen OpenAI CLIP ViT-B/32 token-sequence text encoder ([N, 32, 512] float16)."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TEXT_TOKENS = 32


class ClipTextEncoder(nn.Module):
    def __init__(self, state: dict):
        super().__init__()
        from clip.model import LayerNorm, Transformer

        self.token_embedding = nn.Embedding(49408, 512)
        self.positional_embedding = nn.Parameter(torch.empty(77, 512))
        mask = torch.full((77, 77), -torch.inf).triu_(1)
        self.transformer = Transformer(512, 12, 8, mask)
        self.ln_final = LayerNorm(512)
        self.text_projection = nn.Parameter(torch.empty(512, 512))
        self.load_state_dict(state, strict=True)

    def forward(self, tokens: torch.Tensor):
        features = self.token_embedding(tokens).to(torch.float16) + self.positional_embedding.to(torch.float16)
        features = self.transformer(features.transpose(0, 1)).transpose(0, 1)
        hidden = self.ln_final(features)
        eot = hidden[torch.arange(len(tokens), device=tokens.device), tokens.argmax(dim=1)] @ self.text_projection
        return hidden, eot


def load_clip_text_encoder(visual_ce_path: Path = None, device: str = 'cuda') -> ClipTextEncoder:
    """Load frozen CLIP ViT-B/32 text tower from an RSCaMa CE checkpoint or OpenAI CLIP."""
    import clip
    from clip.model import convert_weights

    if visual_ce_path is not None and Path(visual_ce_path).is_file():
        bundle = torch.load(visual_ce_path, map_location='cpu', weights_only=False)
        enc = bundle.get('encoder_dict', bundle)
        state = {
            name.removeprefix('clip_model.'): value
            for name, value in enc.items()
            if name.startswith('clip_model.')
            and not name.startswith('clip_model.visual.')
            and name != 'clip_model.logit_scale'
        }
        if state:
            model = ClipTextEncoder(state).eval().requires_grad_(False).to(device)
            convert_weights(model)
            return model

    clip_model, _ = clip.load('ViT-B/32', device='cpu', jit=False)
    state = {
        k: v for k, v in clip_model.state_dict().items()
        if not k.startswith('visual.') and k != 'logit_scale'
    }
    model = ClipTextEncoder(state).eval().requires_grad_(False).to(device)
    convert_weights(model)
    return model


@torch.inference_mode()
def encode_texts(model: ClipTextEncoder, texts: list, batch_size: int = 128, device: str = 'cuda') -> np.ndarray:
    """Encode captions into L2-normalized [N, 32, 512] float16 token sequences (EOT projected, padding zero)."""
    import clip

    output = np.zeros((len(texts), TEXT_TOKENS, 512), dtype=np.float16)
    positions = torch.arange(TEXT_TOKENS, device=device)
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        tokens = clip.tokenize(chunk, context_length=77, truncate=True).to(device)
        hidden, end = model(tokens)
        last = tokens.argmax(dim=1)
        at_end = last.clamp(max=TEXT_TOKENS - 1)
        seq = hidden[:, :TEXT_TOKENS].float().masked_fill(positions[None, :, None] > at_end[:, None, None], 0.0)
        seq[torch.arange(len(tokens), device=device), at_end] = end.float()
        seq = F.normalize(seq, dim=-1)
        output[start:start + len(tokens)] = seq.to(torch.float16).cpu().numpy()
    return output
