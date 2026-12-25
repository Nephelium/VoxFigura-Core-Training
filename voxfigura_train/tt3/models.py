"""Self-contained neural building blocks for VoxFigura Core 2.3 training.

Includes ConformerBlock, ConvNeXtBlock1D, LayerWeightedSum, RelPosSelfAttention,
ConformerConvModule, normalize_waveform_for_wavlm, and _run_masked_bilstm.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

WAVLM_HOP_SAMPLES = 320


def normalize_waveform_for_wavlm(
    wav: torch.Tensor,
    valid_samples: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-mean unit-variance per-utterance waveform normalization over valid samples."""
    if valid_samples is None:
        mean = wav.mean(dim=-1, keepdim=True)
        var = wav.var(dim=-1, unbiased=False, keepdim=True)
        std = torch.sqrt(var + 1e-7)
        scale = torch.where(std > 1e-4, std, torch.ones_like(std))
        return (wav - mean) / scale

    bsz, max_len = wav.shape
    idx = torch.arange(max_len, device=wav.device).unsqueeze(0)
    mask = (idx < valid_samples.unsqueeze(1)).to(wav.dtype)
    denom = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (wav * mask).sum(dim=-1, keepdim=True) / denom
    diff = (wav - mean) * mask
    var = (diff * diff).sum(dim=-1, keepdim=True) / denom
    std = torch.sqrt(var + 1e-7)
    scale = torch.where(std > 1e-4, std, torch.ones_like(std))
    return ((wav - mean) / scale) * mask


class LayerWeightedSum(nn.Module):
    """Learnable softmax weighted fusion across transformer hidden layers."""

    def __init__(self, num_layers: int = 25) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(num_layers))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = F.layer_norm(hidden_states, (hidden_states.shape[-1],))
        w = torch.softmax(self.logits, dim=0).to(normed.dtype).view(1, -1, 1, 1)
        return (normed * w).sum(dim=1)


class ConvNeXtBlock1D(nn.Module):
    """1D ConvNeXt block (Liu et al., 2022)."""

    def __init__(self, dim: int = 192, expansion: int = 4, kernel_size: int = 31) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, dim * expansion)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(dim * expansion, dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return residual + h * self.gamma


class RelPosSelfAttention(nn.Module):
    """Multi-head self-attention with clipped relative position embeddings."""

    def __init__(self, dim: int = 192, heads: int = 4, max_rel_dist: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.max_rel_dist = max_rel_dist

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.rel_emb = nn.Embedding(2 * max_rel_dist + 1, self.head_dim)
        self.to_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.to_qkv(x).view(bsz, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dots = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        pos = torch.arange(seq_len, device=x.device)
        rel_idx = (pos[:, None] - pos[None, :]).clamp(-self.max_rel_dist, self.max_rel_dist) + self.max_rel_dist
        rel_k = self.rel_emb(rel_idx)
        pos_bias = torch.einsum("b h i d, i j d -> b h i j", q, rel_k) * self.scale
        dots = dots + pos_bias

        if valid_mask is not None:
            key_mask = valid_mask.bool().view(bsz, 1, 1, seq_len)
            dots = dots.masked_fill(~key_mask, torch.finfo(dots.dtype).min)

        attn = torch.softmax(dots, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.dropout(self.to_out(out))


class ConformerConvModule(nn.Module):
    def __init__(self, dim: int = 192, expansion: int = 2, kernel_size: int = 31, dropout: float = 0.1) -> None:
        super().__init__()
        inner = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, inner * 2, kernel_size=1)
        self.dw = nn.Conv1d(inner, inner, kernel_size=kernel_size, padding=kernel_size // 2, groups=inner)
        self.bn = nn.BatchNorm1d(inner)
        self.pw2 = nn.Conv1d(inner, dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        a, b = self.pw1(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(1).to(h.dtype)
        h = self.dw(h)
        h = self.bn(h)
        h = F.silu(h)
        h = self.pw2(h).transpose(1, 2)
        return self.drop(h)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int = 192,
        heads: int = 4,
        ff_mult: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = RelPosSelfAttention(dim=dim, heads=heads, dropout=dropout)
        self.conv = ConformerConvModule(dim=dim, kernel_size=conv_kernel_size, dropout=dropout)
        self.norm_ff2 = nn.LayerNorm(dim)
        self.ff2 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )
        self.post_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        x = x + self.attn(self.norm_attn(x), valid_mask=valid_mask)
        x = x + self.conv(x, valid_mask=valid_mask)
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        x = self.post_norm(x)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


def _run_masked_bilstm(
    lstm: nn.LSTM,
    x: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if valid_mask is None or bool(valid_mask.bool().all()):
        out, _ = lstm(x)
        return out
    lengths = valid_mask.long().sum(dim=1).clamp(min=1).cpu()
    packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    packed_out, _ = lstm(packed)
    out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
    return out
