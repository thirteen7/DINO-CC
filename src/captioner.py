"""RSCaMa frozen visual encoder, transformer caption decoder, and Beam-15 decoding."""

from pathlib import Path
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from vendor.rscama.model_decoder import DecoderTransformer

MAX_TOKENS = 42


class ChangeCaptioner(nn.Module):
    def __init__(self, vocab: dict):
        super().__init__()
        self.vocab = vocab
        self.decoder = DecoderTransformer('transformer_decoder', 768, len(vocab), MAX_TOKENS, vocab, 8, 1, 0.1)
        self.register_buffer('output_ids', torch.tensor([3, 1] + list(range(4, len(vocab)))), persistent=False)

    def logits(self, features: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        old = torch.where(prefix >= 2, prefix + 2, prefix).clone()
        old[:, 0] = 2
        length = prefix.shape[1]
        causal = torch.triu(torch.full((length, length), float('-inf'), device=prefix.device), 1)
        d = self.decoder
        x = d.position_encoding(d.vocab_embedding(old.T))
        x = d.transformer(x, features.permute(2, 0, 1), tgt_mask=causal, tgt_key_padding_mask=old.eq(0))
        return d.wdc(d.dropout(x)).transpose(0, 1).index_select(-1, self.output_ids)

    def forward(self, features: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        if prefix.ndim == 3:
            prefix = prefix.reshape(-1, prefix.shape[-1])
        features = features.repeat_interleave(prefix.shape[0] // features.shape[0], 0)
        return self.logits(features, prefix).log_softmax(-1)

    def sample(self, features: torch.Tensor, method: str = 'greedy', sample_n: int = 1):
        features = features.repeat_interleave(sample_n, 0)
        prefix = torch.zeros(features.shape[0], 1, dtype=torch.long, device=features.device)
        active = torch.ones(features.shape[0], dtype=torch.bool, device=features.device)
        sequences, logps = [], []
        for _ in range(MAX_TOKENS):
            lp = self.logits(features, prefix)[:, -1].log_softmax(-1)
            token = lp.detach().argmax(1) if method == 'greedy' else torch.distributions.Categorical(logits=lp.detach()).sample()
            token = torch.where(active, token, torch.zeros_like(token))
            sequences.append(token)
            logps.append(lp * active[:, None])
            active = active & token.ne(0)
            prefix = torch.cat([prefix, token[:, None]], 1)
            if not active.any():
                break
        return (
            F.pad(torch.stack(sequences, 1), (0, MAX_TOKENS - len(sequences))),
            F.pad(torch.stack(logps, 1), (0, 0, 0, MAX_TOKENS - len(logps))),
        )


def load_captioner(vocab: dict, weights_path: Path, device: str = 'cuda') -> ChangeCaptioner:
    model = ChangeCaptioner(vocab)
    state = torch.load(weights_path, map_location='cpu', weights_only=False)
    if 'model' in state:
        model.load_state_dict(state['model'], strict=True)
    elif 'decoder_dict' in state:
        model.decoder.load_state_dict(state['decoder_dict'], strict=True)
    else:
        model.decoder.load_state_dict(state, strict=True)
    return model.to(device)


class VisualEncoder(nn.Module):
    def __init__(self, state: dict):
        super().__init__()
        from clip.model import VisionTransformer
        self.visual = VisionTransformer(input_resolution=224, patch_size=32, width=768,
                                        layers=12, heads=12, output_dim=512)
        prefix = 'clip_model.visual.'
        self.visual.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        v = self.visual
        x = v.conv1(image)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = v.ln_pre(x + v.positional_embedding.to(x.dtype))
        x = v.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        return x[:, 1:, :]


class FrozenVisualModel(nn.Module):
    def __init__(self, weights_path: Path, device: str = 'cuda'):
        super().__init__()
        from clip.clip import _transform
        from .cama_reference import install
        from vendor.rscama.model_encoder_attMamba import AttentiveEncoder

        if torch.device(device).type != 'cuda':
            raise ValueError('RSCaMa visual feature extraction requires CUDA.')
        install()
        state = torch.load(weights_path, map_location='cpu', weights_only=False)
        self.encoder = VisualEncoder(state['encoder_dict'])
        self.change_fusion = AttentiveEncoder(n_layers=3, feature_size=[7, 7, 768], heads=8, dropout=0.1)
        result = self.change_fusion.load_state_dict(state['encoder_trans_dict'], strict=False)
        if result.unexpected_keys or any(not k.endswith('.embeddings.weight') for k in result.missing_keys):
            raise ValueError(f'Incompatible visual checkpoint: {result}')
        self.preprocess = _transform(224)
        self.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        return self.change_fusion(self.encoder(before), self.encoder(after))


def load_visual_image(path: Path, dataset: str = None) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert('RGB')
    if dataset == 'dubai':
        # Protocol 1 uses bilinear expansion before CLIP's own 224px transform.
        if image.size != (50, 50):
            raise ValueError(f'Expected a native 50x50 Dubai-CC tile: {path}')
        image = image.resize((256, 256), Image.Resampling.BILINEAR)
    return image


@torch.inference_mode()
def extract_visual_features(rows: list, image_root: Path, visual_ce_path: Path,
                            batch_size: int = 16, device: str = 'cuda', dataset: str = None) -> torch.Tensor:
    image_root = Path(image_root)
    visual_model = FrozenVisualModel(visual_ce_path, device=device)
    chunks = []
    for start in range(0, len(rows), batch_size):
        sub = rows[start:start + batch_size]
        before, after = [
            torch.stack([visual_model.preprocess(load_visual_image(image_root / r['media'][t], dataset))
                         for r in sub]).to(device)
            for t in (0, 1)
        ]
        chunks.append(visual_model(before, after).cpu())
    return torch.cat(chunks, dim=0)


def load_visual_features(path: Path, rows: list) -> torch.Tensor:
    """Check named caches while retaining support for legacy bare tensors."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(payload, dict):
        if 'names' in payload and payload['names'] != [row['name'] for row in rows]:
            raise ValueError(f'Visual feature names or order do not match the split: {path}')
        payload = payload['features']
    if not isinstance(payload, torch.Tensor) or payload.shape != (len(rows), 768, 49):
        raise ValueError(f'Expected visual features of shape [{len(rows)}, 768, 49] in {path}')
    return payload


def decode_token_ids(sequences: list, vocab: dict) -> list:
    inv = {v: k for k, v in vocab.items()}
    # Compact output vocabulary maps 0->EOS, 1->UNK, >=2 -> vocab_id + 2
    captions = []
    for seq in sequences:
        words = []
        for idx in seq:
            if idx == 0:
                break
            orig = 1 if idx == 1 else idx + 2
            words.append(inv.get(orig, '<UNK>'))
        captions.append(' '.join(words))
    return captions


@torch.inference_mode()
def beam_sequences(model: ChangeCaptioner, features: torch.Tensor, width: int = 15, length_penalty: float = 0.0):
    batch = len(features)
    device = features.device
    prefixes = torch.zeros((batch, width, 1), device=device, dtype=torch.long)
    scores = torch.full((batch, width), -torch.inf, device=device)
    scores[:, 0] = 0.0
    ended = torch.zeros_like(scores, dtype=torch.bool)
    lengths = torch.zeros_like(scores, dtype=torch.long)
    repeated = features.repeat_interleave(width, 0)
    parent_batch = torch.arange(batch, device=device)[:, None]
    for _ in range(MAX_TOKENS):
        next_logp = model.logits(repeated, prefixes.flatten(0, 1))[:, -1].log_softmax(-1)
        next_logp = next_logp.reshape(batch, width, -1)
        next_logp = next_logp.masked_fill(ended[..., None], -torch.inf)
        next_logp[..., 0] = torch.where(ended, 0.0, next_logp[..., 0])
        vocab_size = next_logp.shape[-1]
        cumulative = scores[..., None] + next_logp
        cand_lengths = lengths + (~ended).long()
        ranked = cumulative / cand_lengths.clamp_min(1)[..., None].pow(length_penalty) if length_penalty else cumulative
        _, expansion = ranked.flatten(1).topk(width, dim=1)
        scores = cumulative.flatten(1).gather(1, expansion)
        parent = expansion.div(vocab_size, rounding_mode='floor')
        word = expansion % vocab_size
        prefixes = torch.cat((prefixes[parent_batch, parent], word[..., None]), dim=-1)
        lengths = cand_lengths[parent_batch, parent]
        ended = ended[parent_batch, parent] | word.eq(0)
        if bool(ended.all()):
            break
    beams = [
        [seq[:seq.index(0)] if 0 in seq else seq for seq in paths]
        for paths in prefixes[:, :, 1:].tolist()
    ]
    return beams, scores.tolist()


@torch.inference_mode()
def generate_candidate_pool(model: ChangeCaptioner, features: torch.Tensor, vocab: dict,
                            width: int = 15, batch_size: int = 8, device: str = 'cuda',
                            beam_only: bool = False) -> dict:
    """Keep the search width fixed. Post-RL pools reserve the last slot for native greedy."""
    model.eval()
    all_captions, all_logps, all_greedy = [], [], []
    for start in range(0, len(features), batch_size):
        feat = features[start:start + batch_size].to(device)
        beams, beam_scores = beam_sequences(model, feat, width=width)
        greedy_ids, greedy_lp = model.sample(feat, method='greedy', sample_n=1)
        greedy_caps = decode_token_ids(greedy_ids.cpu().tolist(), vocab)
        # sample() includes the first EOS and zeros all inactive/padded log-probabilities.
        greedy_scores = greedy_lp.gather(-1, greedy_ids.unsqueeze(-1)).squeeze(-1).sum(1).tolist()
        for row_beams, row_scores, g_cap, g_score in zip(beams, beam_scores, greedy_caps, greedy_scores):
            captions = decode_token_ids(row_beams, vocab)
            if not beam_only:
                captions[-1], row_scores[-1] = g_cap, g_score
            all_captions.append(captions)
            all_logps.append(row_scores)
            all_greedy.append(g_cap)
    return {'candidates': all_captions, 'logps': all_logps, 'greedy': all_greedy,
            'beam_only': beam_only}
