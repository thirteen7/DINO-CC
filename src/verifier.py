"""Difference-Gated Bi-Temporal Semantic Verifier (2.98M trainable parameters).

Takes frozen DINOv3-ViT-L/16-SAT493M 16x16x1024 spatial patch embeddings for (before, after)
and frozen OpenAI CLIP ViT-B/32 token-sequence embeddings for candidate captions.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 192
HEADS = 6
DROPOUT = 0.1
EPS = 1e-6
PARAMETERS = 2_975_842


def summarize(visual: torch.Tensor):
    """L2-normalize DINOv3 patch tokens and compute cosine-weighted temporal difference."""
    features = F.normalize(visual.float(), dim=-1, eps=EPS)
    before, after = features.unbind(1)
    delta = after - before
    distance = (1.0 - (before * after).sum(-1, keepdim=True)).clamp(0.0, 2.0)
    physical = (distance * delta).mean(1)
    scale = math.sqrt(before.shape[-1])
    return before * scale, after * scale, distance * delta * scale, physical, distance


class SpatialBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.merge = nn.Linear(WIDTH, WIDTH)
        self.mlp_norm = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, size, _ = tokens.shape
        q, k, v = (
            self.qkv(self.attention_norm(tokens))
            .reshape(batch, size, 3, HEADS, WIDTH // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        response = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, size, WIDTH)
        tokens = tokens + self.merge(response)
        return tokens + self.mlp(self.mlp_norm(tokens))


class VisualStream(nn.Module):
    def __init__(self, in_width: int):
        super().__init__()
        self.project = nn.Linear(in_width, WIDTH)
        self.position = nn.Parameter(torch.empty(256, WIDTH))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(SpatialBlock(), SpatialBlock(), nn.LayerNorm(WIDTH))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        tokens = self.project(features)
        return self.blocks(tokens + self.position.to(tokens.dtype))


class DifferencePool(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(WIDTH + 1, WIDTH // 2), nn.GELU(), nn.Linear(WIDTH // 2, 1))

    def forward(self, tokens: torch.Tensor, distance: torch.Tensor):
        weights = self.gate(torch.cat((tokens, (distance * 10.0).to(tokens.dtype)), dim=-1)).sigmoid()
        gated = tokens * weights * (1.0 + 10.0 * distance).to(tokens.dtype)
        return gated.mean(1), gated


class TextQuery(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(512, WIDTH)
        self.normalize = nn.LayerNorm(WIDTH)

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        return self.normalize(self.project(text * math.sqrt(512.0)))


class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key_value = nn.Linear(WIDTH, WIDTH * 2)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.post = nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))

    def heads(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.reshape(len(tokens), -1, HEADS, WIDTH // HEADS).transpose(1, 2)

    def memory(self, visual: torch.Tensor):
        key, value = self.key_value(visual).chunk(2, dim=-1)
        return self.heads(key), self.heads(value)

    def forward(self, text: torch.Tensor, context) -> torch.Tensor:
        batch, count, length, width = text.shape
        query = self.heads(self.query(text))
        response = F.scaled_dot_product_attention(query, *context)
        response = response.transpose(1, 2).reshape(batch, count, length, width)
        response = self.post(text + self.out(response))
        return response + self.ffn(response)


class BiTemporalVerifier(nn.Module):
    """Difference-Gated Bi-Temporal Semantic Verifier (2,975,842 trainable parameters)."""

    def __init__(self, dropout: float = DROPOUT):
        super().__init__()
        self.text = TextQuery()
        self.observed = VisualStream(3072)
        self.difference_pool = DifferencePool()
        self.before_stream = VisualStream(1024)
        self.cross = nn.ModuleList((CrossAttention(), CrossAttention()))
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 512))
        self.final = nn.Sequential(nn.LayerNorm(512 + WIDTH), nn.Linear(512 + WIDTH, 128), nn.GELU(), nn.Linear(128, 1))
        self.dropout = nn.Dropout(dropout)

    def encode(self, visual: torch.Tensor) -> dict:
        before, after, delta, _, distance = summarize(visual)
        observed = self.observed(torch.cat((before, after, delta), dim=-1))
        pooled, gated = self.difference_pool(observed, distance)
        memory = self.before_stream(before) + gated
        return {'memory': [layer.memory(memory) for layer in self.cross], 'joint': pooled}

    def score(self, context: dict, text: torch.Tensor, chunk: int = 16) -> torch.Tensor:
        scores = []
        for group in text.split(chunk, dim=1):
            mask = group.ne(0).any(-1)
            mixed = self.text(group)
            for layer, memory in zip(self.cross, context['memory']):
                mixed = layer(mixed, memory)
            pooled = (mixed * mask.unsqueeze(-1)).sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)
            vector = self.out(pooled)
            joint = context['joint'].unsqueeze(1).expand(-1, vector.shape[1], -1)
            hidden = self.final[:3](torch.cat((vector, joint), dim=-1))
            scores.append(self.final[3](self.dropout(hidden)).squeeze(-1).float())
        return torch.cat(scores, dim=1)

    def forward(self, visual: torch.Tensor, text: torch.Tensor, chunk: int = 16) -> torch.Tensor:
        return self.score(self.encode(visual), text, chunk)


def contrast_mask(batch: dict) -> torch.Tensor:
    duplicate = batch['ref_ids'][:, :, None].eq(batch['positive_id'][None, None]).any(1)
    no_change = ~batch['changed']
    diagonal = torch.eye(len(no_change), dtype=torch.bool, device=no_change.device)
    return (duplicate | (no_change[:, None] & no_change[None, :])) & ~diagonal


def verifier_loss(model: BiTemporalVerifier, batch: dict, chunk: int = 16,
                  temperature: float = 1.0, degradation_weight: float = 0.4):
    """5-term anti-hacking loss: state + 0.5*direction + 0.5*InfoNCE + list_KL + 0.4*degeneration."""
    context = model.encode(batch['visual'])
    within = model.score(context, batch['text'], chunk)
    valid = batch['direction']
    state_negative = F.softplus(within[:, 1] - within[:, 0]).mean()
    direction_negative = (F.softplus(within[:, 2] - within[:, 0]) * valid).sum() / valid.sum().clamp_min(1)

    positives = batch['text'][:, 0]
    cross_caption = positives.unsqueeze(0).expand(len(positives), -1, -1, -1)
    cross = model.score(context, cross_caption, chunk)
    masked = cross.masked_fill(contrast_mask(batch), -torch.inf)
    contrast = F.cross_entropy(masked, torch.arange(len(masked), device=masked.device))

    list_scores = model.score(context, batch['candidate_text'], chunk)
    target = F.softmax(batch['joint_target'].float() / temperature, dim=-1)
    list_loss = F.kl_div(list_scores.log_softmax(-1), target, reduction='batchmean')

    total = state_negative + 0.5 * direction_negative + 0.5 * contrast + list_loss
    components = {
        'same_image_state': state_negative.detach(),
        'same_image_direction': direction_negative.detach(),
        'cross_image': contrast.detach(),
        'list_kl': list_loss.detach(),
    }
    if degradation_weight > 0 and 'degradation_text' in batch:
        degraded = model.score(context, batch['degradation_text'][:, None], chunk)[:, 0]
        degradation_loss = F.softplus(degraded - within[:, 0]).mean()
        total = total + degradation_weight * degradation_loss
        components['degradation'] = degradation_loss.detach()
    return total, components


def bounded_reward(raw_scores: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    """Bounded online RL reward r_safe = tanh((s - mu) / sigma)."""
    return torch.tanh((raw_scores.float() - float(mu)) / max(float(sigma), 1e-6))


def load_verifier_checkpoint(weights_path, device='cuda'):
    model = BiTemporalVerifier()
    payload = torch.load(weights_path, map_location='cpu', weights_only=True)
    state = payload['model'] if isinstance(payload, dict) and 'model' in payload else payload
    model.load_state_dict(state, strict=True)
    metadata = {k: v for k, v in payload.items() if k != 'model'} if state is not payload else {}
    return model.to(device), metadata


def load_verifier(weights_path, device='cuda') -> BiTemporalVerifier:
    return load_verifier_checkpoint(weights_path, device)[0]
