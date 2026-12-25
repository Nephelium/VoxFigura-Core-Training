"""Step T3a (Core 2.0): Multi-Anatomy Dual-Head + 3D Acoustic FiLM Vox2Tract Teacher.

Upgrades Core 1.0.0 `Vox2TractM33Teacher` (warm-started from `vox2tract_m33_stage4_xl/best.pt`):
  1. `TorchAcoustic165Core2Frontend` (pure fp32 outside autocast):
     - Computes exact 165-d relative acoustics PLUS utterance-level `anat_cue_3 (B, 3)` active-speech
       spectral anatomy summary (zero speaker-ID leakage, zero EMA drift).
     - Supports per-sample random Fitch-Giedd dual-slope VTLN augmentation (`alpha_phx ~ U(0.84, 1.12)`,
       `alpha_oral ~ U(0.92, 1.06)`, break `1800 Hz`) on unmasked/non-DPDFNet batches.
  2. `Vox2TractCore2Teacher`:
     - Injects zero-initialized 3D `AcousticAnatomyFiLM` modulation at each of the 6 Conformer blocks.
     - Dual output heads: 50 Hz canonical `JD2` `control_head(33)` + `area_head(65)`, PLUS utterance-level
       4D static anatomy regression `anatomy_head(4)` (`pharynx_morph`, `oral_morph`, `palate_height_scale`,
       `palate_angle_delta_deg`).
  3. Anti-Collusion Data & Losses:
     - >=65% exact physical supervision (`35%` D1 nonuniform + `15%` D2 counterfactual + `15%` legacy JD2/trill)
       + `35%` Step D3 clean flywheel v2 (`has_anatomy_gt=False`).
     - Preserves 8-channel `loss_ja_var`, Pack C 4-arm quad loss, 65-tube area loss, masked 4D anatomy regression,
       and `Tract2AreaProxyM33` fp32 4-place obstruent constriction ranking hinge loss.
     - NEVER imports `verify_m33_native`, NEVER writes `core2_status.json`, NEVER uses `L_xspk`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
import os
from pathlib import Path
import queue
import random
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_BUNDLE = REPO_ROOT / "engine" / "model_bundle" / "src"
M42_DIR = ROOT / "__unused_m42__"
for p in (str(M42_DIR), str(ROOT), str(TT3_BUNDLE)):
    if Path(p).is_dir():
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

import tt3.models  # noqa: E402
from tt3.models import ConformerBlock, LayerWeightedSum, _run_masked_bilstm  # noqa: E402
from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from m33_contract import M33_INDEX as IDX, M33_NAMES, denormalize_m33, normalize_m33  # noqa: E402
from prep_core2_strict_cache import VTLN_DEFAULT_BREAK_HZ, _get_ac165_tables  # noqa: E402
from train_m33_inverter import (  # noqa: E402
    FrozenWavLM25,
    HOP,
    MAX_FRAMES,
    compute_m33_loss,
    prepare_physio_benchmark_cache,
    read_shard_clips,
)
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from wide_f0_frontend import compute_pitch_cues_torch, run_gate5_probe  # noqa: E402

if "verify_m33_native" in sys.modules:
    raise RuntimeError("Forbidden verify_m33_native imported in train_m33_inverter_core2.py!")

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
D1_DIR = CORPUS_ROOT / "shards_m33_nonuniform_v2"
D2_MANIFEST = CORPUS_ROOT / "shards_m33_counterfactual_v2" / "manifest_counterfactual.json"
DEFAULT_FLYWHEEL_V2 = CORPUS_ROOT / "shards_stage3_flywheel_v2" / "manifest_flywheel_v2.json"
SMOKE_FLYWHEEL_V2 = ROOT / "outputs" / "smoke_core2_d3" / "manifest_flywheel_v2.json"
OUTPUTS_DIR = ROOT / "outputs"
STAGE4_XL_BEST = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage4_xl" / "best.pt"
AREA_PROXY_CKPT = OUTPUTS_DIR / "checkpoints" / "tract2area_m33" / "best.pt"
DEFAULT_CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage4_core2"
DEFAULT_METRICS_PATH = OUTPUTS_DIR / "metrics" / "vox2tract_teacher_core2.jsonl"

# Anchor-independent physical anatomy dimensions:
# [pharynx_len_cm, oral_len_cm, palate_mean_height_cm, palate_mean_angle_deg] -> anatomy_meta cols [6, 7, 9, 10]
ANAT4_MIN = np.array([5.80, 7.65, 0.95, 36.5], dtype=np.float32)
ANAT4_MAX = np.array([9.50, 9.20, 1.48, 69.0], dtype=np.float32)
JD2_ANAT4 = np.array([7.90, 8.45, 1.10, 46.3], dtype=np.float32)


def normalize_anat4(phys4: np.ndarray | torch.Tensor) -> Any:
    if isinstance(phys4, torch.Tensor):
        lo = torch.as_tensor(ANAT4_MIN, device=phys4.device, dtype=torch.float32)
        hi = torch.as_tensor(ANAT4_MAX, device=phys4.device, dtype=torch.float32)
        clipped = torch.clamp(phys4.float(), lo, hi)
        return 2.0 * (clipped - lo) / (hi - lo) - 1.0
    arr = np.clip(np.asarray(phys4, dtype=np.float32), ANAT4_MIN, ANAT4_MAX)
    return (2.0 * (arr - ANAT4_MIN) / (ANAT4_MAX - ANAT4_MIN) - 1.0).astype(np.float32)


def denormalize_anat4(norm4: np.ndarray | torch.Tensor) -> Any:
    if isinstance(norm4, torch.Tensor):
        lo = torch.as_tensor(ANAT4_MIN, device=norm4.device, dtype=torch.float32)
        hi = torch.as_tensor(ANAT4_MAX, device=norm4.device, dtype=torch.float32)
        clipped = torch.clamp(norm4.float(), -1.0, 1.0)
        return 0.5 * (clipped + 1.0) * (hi - lo) + lo
    arr = np.clip(np.asarray(norm4, dtype=np.float32), -1.0, 1.0)
    return (0.5 * (arr + 1.0) * (ANAT4_MAX - ANAT4_MIN) + ANAT4_MIN).astype(np.float32)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        for attempt in range(24):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.05 * (1 + attempt // 6))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        torch.save(obj, str(tmp))
        for attempt in range(24):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.05 * (1 + attempt // 6))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class TorchAcoustic165Core2Frontend(nn.Module):
    """Exact fp32 165-dim acoustics + 3D active-speech spectral anatomy cue + optional Fitch-Giedd VTLN."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.n_fft = 1024
        self.win = 640
        self.hop = 320
        hann, _, _, _, _, _ = _get_ac165_tables(1.0, 1.0, VTLN_DEFAULT_BREAK_HZ)
        self.register_buffer("hann", torch.from_numpy(hann.copy()).to(device))
        self._table_cache: dict[tuple[float, float], tuple[torch.Tensor, ...]] = {}
        self._get_gpu_tables(1.0, 1.0)

    def _get_gpu_tables(self, ap_q: float, ao_q: float) -> tuple[torch.Tensor, ...]:
        key = (round(float(ap_q), 2), round(float(ao_q), 2))
        hit = self._table_cache.get(key)
        if hit is not None:
            return hit
        _, fb_t, m_low, m_mid, m_sng, m_hi = _get_ac165_tables(key[0], key[1], VTLN_DEFAULT_BREAK_HZ)
        entry = (
            torch.from_numpy(fb_t.copy()).to(self.device),
            torch.from_numpy(m_low.copy()).to(self.device),
            torch.from_numpy(m_mid.copy()).to(self.device),
            torch.from_numpy(m_sng.copy()).to(self.device),
            torch.from_numpy(m_hi.copy()).to(self.device),
        )
        self._table_cache[key] = entry
        return entry

    @torch.inference_mode()
    def forward(
        self,
        waves: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        vtln_pairs: list[tuple[float, float]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w32 = waves.float()
        B, L = w32.shape
        T = L // self.hop
        vm = valid_mask.bool() if valid_mask is not None else torch.ones((B, T), dtype=torch.bool, device=w32.device)
        v_cnt = vm.sum(dim=1).clamp_min(1)

        pad = self.win // 2  # 320
        if L <= pad + 160:
            x = F.pad(w32.unsqueeze(1), (pad, pad + 160), mode="replicate").squeeze(1)
        else:
            x = F.pad(w32.unsqueeze(1), (pad, pad + 160), mode="reflect").squeeze(1)
        for bi in range(B):
            li = int(v_cnt[bi].item()) * self.hop
            if li < L and li >= 162:
                x[bi, pad + li : pad + li + 160] = torch.flip(w32[bi, li - 161 : li - 1], dims=(0,))
            elif li < L and li >= 1:
                x[bi, pad + li : pad + li + 160] = w32[bi, li - 1]

        x_off = x[:, 160 : 160 + (T - 1) * self.hop + self.win]
        frames = x_off.unfold(dimension=1, size=self.win, step=self.hop)[:, :T, :]
        w_frames = frames * self.hann.view(1, 1, -1)
        spec = torch.abs(torch.fft.rfft(w_frames, n=self.n_fft, dim=-1)) ** 2  # (B, T, 513)

        if vtln_pairs is None or all(abs(ap - 1.0) < 1e-3 and abs(ao - 1.0) < 1e-3 for ap, ao in vtln_pairs):
            fb_t, m_low, m_mid, m_sng, m_hi = self._get_gpu_tables(1.0, 1.0)
            mel = torch.matmul(spec, fb_t)
            m_low_b = m_low.view(1, 1, -1)
            m_mid_b = m_mid.view(1, 1, -1)
            m_sng_b = m_sng.view(1, 1, -1)
            m_hi_b = m_hi.view(1, 1, -1)
        else:
            tables = [self._get_gpu_tables(ap, ao) for ap, ao in vtln_pairs]
            fb_b = torch.stack([t[0] for t in tables], dim=0)  # (B, 513, 80)
            mel = torch.bmm(spec, fb_b)
            m_low_b = torch.stack([t[1] for t in tables], dim=0).unsqueeze(1)
            m_mid_b = torch.stack([t[2] for t in tables], dim=0).unsqueeze(1)
            m_sng_b = torch.stack([t[3] for t in tables], dim=0).unsqueeze(1)
            m_hi_b = torch.stack([t[4] for t in tables], dim=0).unsqueeze(1)

        log_mel = (torch.log(mel.clamp_min(1e-10)) + 8.0) / 4.0  # (B, T, 80)
        delta = torch.zeros_like(log_mel)
        if T > 1:
            delta[:, 1:-1] = 0.5 * (log_mel[:, 2:] - log_mel[:, :-2])
            delta[:, 0] = log_mel[:, 1] - log_mel[:, 0]
            delta[:, -1] = log_mel[:, -1] - log_mel[:, -2]
            for bi in range(B):
                tl = int(v_cnt[bi].item()) - 1
                if 1 <= tl < T - 1:
                    delta[bi, tl] = log_mel[bi, tl] - log_mel[bi, tl - 1]
                elif tl == 0:
                    delta[bi, 0] = 0.0

        energy = torch.log(w_frames.pow(2).mean(dim=-1, keepdim=True) + 1e-10) / 4.0

        def _band(mask_b: torch.Tensor) -> torch.Tensor:
            denom = mask_b.sum(dim=-1, keepdim=True).clamp_min(1.0)
            return torch.log(((spec * mask_b).sum(dim=-1, keepdim=True) / denom) + 1e-10) / 4.0

        b_low, b_mid, b_sng, b_hi = _band(m_low_b), _band(m_mid_b), _band(m_sng_b), _band(m_hi_b)
        spec_cues = torch.cat([b_mid - b_low, b_sng - b_low, b_hi - b_low, b_hi - b_mid], dim=-1)

        vm_f = vm.unsqueeze(-1).float()
        denom_t = vm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mel_mean_utt = (log_mel * vm_f).sum(dim=1, keepdim=True) / denom_t
        rel_mel = (log_mel - mel_mean_utt) * vm_f

        e_flat = energy.squeeze(-1)
        e_masked = torch.where(vm, e_flat, torch.full_like(e_flat, -1e9))
        e_sorted, _ = torch.sort(e_masked, dim=1, descending=True)
        idx_95 = torch.clamp((v_cnt.float() * 0.05).long(), min=0, max=max(0, T - 1))
        e_ref = e_sorted.gather(1, idx_95.unsqueeze(1)).unsqueeze(-1)
        rel_energy = (energy - e_ref) * vm_f
        delta = delta * vm_f
        spec_cues = spec_cues * vm_f
        ac165 = torch.cat([rel_mel, delta, rel_energy, spec_cues], dim=-1)

        # Utterance-level voiced/vowel-core active 3D spectral anatomy cue (linear-detrended sub-band centroids)
        act_m = vm & (e_flat >= (e_ref.squeeze(-1) - 0.65))
        use_act = torch.where(act_m.sum(dim=1, keepdim=True) >= 4, act_m, vm).unsqueeze(-1).float()
        mu_act = (log_mel * use_act).sum(dim=1) / use_act.sum(dim=1).clamp_min(1.0)  # (B, 80)
        sub = mu_act[:, 4:72]
        idx_b = torch.linspace(-1.0, 1.0, sub.shape[1], device=w32.device, dtype=sub.dtype).view(1, -1)
        sub_c = sub - sub.mean(dim=-1, keepdim=True)
        slope = (sub_c * idx_b).sum(dim=-1, keepdim=True) / (idx_b * idx_b).sum(dim=-1, keepdim=True)
        all_idx = torch.linspace(-1.0, 1.0, 80, device=w32.device, dtype=sub.dtype).view(1, -1) * (80.0 / 68.0)
        mu_det = mu_act - (sub.mean(dim=-1, keepdim=True) + slope * all_idx)

        def _centroid(seg: torch.Tensor) -> torch.Tensor:
            ws = torch.softmax(seg * 4.0, dim=-1)
            pos = torch.linspace(-1.0, 1.0, seg.shape[-1], device=w32.device, dtype=seg.dtype).view(1, -1)
            return (ws * pos).sum(dim=-1, keepdim=True)

        anat_cue_3 = torch.cat([_centroid(mu_det[:, 6:28]), _centroid(mu_det[:, 24:50]), _centroid(mu_det[:, 44:66])], dim=-1)
        return ac165, anat_cue_3


def sample_vtln_augment_batch(
    batch_size: int,
    is_dpdf: torch.Tensor,
    rng: np.random.Generator,
    *,
    p_vtln: float = 0.35,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Sample per-sample Fitch-Giedd dual-slope VTLN warps on non-DPDFNet clips."""
    pairs: list[tuple[float, float]] = []
    warped = np.zeros(batch_size, dtype=bool)
    dp_np = is_dpdf.detach().cpu().numpy()
    for i in range(batch_size):
        if (not bool(dp_np[i])) and float(rng.random()) < p_vtln:
            ap = float(rng.uniform(0.84, 1.12))
            ao_lo = max(0.92, min(1.04, ap - 0.04))
            ao = float(rng.uniform(ao_lo, 1.06))
            ap_q = round(ap / 0.02) * 0.02
            ao_q = round(ao / 0.02) * 0.02
            pairs.append((ap_q, ao_q))
            warped[i] = abs(ap_q - 1.0) > 1e-3 or abs(ao_q - 1.0) > 1e-3
        else:
            pairs.append((1.0, 1.0))
    return pairs, warped


class MaskedGroupNorm(nn.GroupNorm):
    """GroupNorm sharing exact parameter keys (`weight`, `bias`) while ignoring padded frames when masked."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__(num_groups, num_channels, eps=eps, affine=affine)
        self._active_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vm = self._active_mask
        if vm is None or bool(vm.all()):
            return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        bsz, ch, seq_len = x.shape
        g = self.num_groups
        cpg = ch // g
        xg = x.float().view(bsz, g, cpg, seq_len)
        m = vm.view(bsz, 1, 1, seq_len).float()
        denom = (m.sum(dim=(2, 3), keepdim=True) * float(cpg)).clamp_min(1.0)
        mean = (xg * m).sum(dim=(2, 3), keepdim=True) / denom
        var = (((xg - mean) ** 2) * m).sum(dim=(2, 3), keepdim=True) / denom
        y = ((xg - mean) * torch.rsqrt(var + self.eps) * m).view(bsz, ch, seq_len).to(x.dtype)
        if self.affine:
            y = y * self.weight.view(1, ch, 1).to(y.dtype) + self.bias.view(1, ch, 1).to(y.dtype)
        return y * vm.view(bsz, 1, seq_len).to(y.dtype)


class AcousticAnatomyFiLM(nn.Module):
    """Zero-initialized 3D static spectral anatomy FiLM modulation."""

    def __init__(self, in_dim: int = 3, hidden: int = 320) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, hidden * 2),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x: torch.Tensor, anat_cue_3: torch.Tensor) -> torch.Tensor:
        gb = self.proj(anat_cue_3).unsqueeze(1)  # (B, 1, 2*hidden)
        gamma, beta = gb.chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class Vox2TractCore2Teacher(nn.Module):
    """Core 2.0 Teacher: WavLM-25L + 165d Acoustics + 4d Pitch + 3D Anatomy FiLM -> 33d + 65d + 4D Anatomy."""

    def __init__(self, *, hidden: int = 320, blocks: int = 6, heads: int = 8, conv_k: int = 31, dropout: float = 0.1) -> None:
        super().__init__()
        self.layer_sum = LayerWeightedSum(25)
        self.acoustic_proj = nn.Linear(165, hidden)
        self.pitch_proj = nn.Linear(4, 48)
        self.in_proj = nn.Linear(1024 + hidden + 48, hidden)
        self.blocks = nn.ModuleList([
            ConformerBlock(dim=hidden, heads=heads, ff_mult=4, conv_kernel_size=conv_k, dropout=dropout)
            for _ in range(blocks)
        ])
        for blk in self.blocks:
            blk.conv.bn = MaskedGroupNorm(8, blk.conv.dw.in_channels)
        self.anat_films = nn.ModuleList([AcousticAnatomyFiLM(in_dim=3, hidden=hidden) for _ in range(blocks)])
        self.bilstm = nn.LSTM(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.ctx_norm = nn.LayerNorm(hidden * 2)
        self.control_head = nn.Linear(hidden * 2, 33)
        self.area_head = nn.Linear(hidden * 2, 65)
        self.anatomy_head = nn.Sequential(
            nn.LayerNorm(hidden * 2 + 3),
            nn.Linear(hidden * 2 + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )

    def forward(
        self,
        wavlm25: torch.Tensor,
        acoustic165: torch.Tensor,
        pitch4: torch.Tensor,
        anat_cue_3: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.layer_sum(wavlm25)
        x = torch.cat([w, self.acoustic_proj(acoustic165), self.pitch_proj(pitch4)], dim=-1)
        x = self.in_proj(x)
        vm_f = valid_mask.unsqueeze(-1).to(x.dtype) if valid_mask is not None else None
        if vm_f is not None:
            x = x * vm_f
        try:
            for blk, a_film in zip(self.blocks, self.anat_films):
                if isinstance(blk.conv.bn, MaskedGroupNorm):
                    blk.conv.bn._active_mask = valid_mask
                x = blk(x, valid_mask=valid_mask)
                if isinstance(blk.conv.bn, MaskedGroupNorm):
                    blk.conv.bn._active_mask = None
                x = a_film(x, anat_cue_3)
                if vm_f is not None:
                    x = x * vm_f
        finally:
            for blk in self.blocks:
                if isinstance(blk.conv.bn, MaskedGroupNorm):
                    blk.conv.bn._active_mask = None
        seq = _run_masked_bilstm(self.bilstm, x, valid_mask)
        ctx = self.ctx_norm(torch.cat([x, seq], dim=-1))
        ctrl = self.control_head(ctx)
        areas = self.area_head(ctx)
        if valid_mask is not None:
            m = valid_mask.unsqueeze(-1).to(ctx.dtype)
            ctrl = ctrl * m
            areas = areas * m
            pooled = (ctx * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        else:
            pooled = ctx.mean(dim=1)
        anat4 = self.anatomy_head(torch.cat([pooled, anat_cue_3.to(pooled.dtype)], dim=-1))
        return ctrl, areas, anat4


def compute_place_ranking_loss_fp32(
    pred_ctrl: torch.Tensor,
    target_ctrl: torch.Tensor,
    ctrl_mask: torch.Tensor,
    valid_t: torch.Tensor,
    area_mask: torch.Tensor,
    area_proxy: Tract2AreaProxyM33,
) -> tuple[torch.Tensor, int]:
    """Fp32 outside-autocast 4-place obstruent constriction ranking hinge loss via frozen Tract2AreaProxyM33."""
    valid_obs_f = (area_mask & ctrl_mask[..., :20].all(dim=-1) & valid_t)
    if not bool(valid_obs_f.any()):
        return torch.zeros((), device=pred_ctrl.device, dtype=torch.float32), 0
    with torch.no_grad():
        az_gt, _ = area_proxy(target_ctrl[..., :20].float())  # (B, T, 6)
        place_gt = az_gt[..., 1:5].clamp_min(0.0)  # [min_labial, min_coronal, min_dorsal, min_pharynx]
        min_gt, z_star = place_gt.min(dim=-1)  # (B, T)
        active = valid_obs_f & (min_gt < 0.06)
    n_hits = int(active.sum().item())
    if n_hits == 0:
        return torch.zeros((), device=pred_ctrl.device, dtype=torch.float32), 0

    az_pred, _ = area_proxy(pred_ctrl[..., :20].float())
    place_pred = az_pred[..., 1:5].clamp_min(0.0)
    log_p = torch.log(place_pred + 0.01)

    act_log_p = log_p[active]  # (N, 4)
    act_gt = place_gt[active]  # (N, 4)
    act_zs = z_star[active]  # (N,)
    act_min_gt = min_gt[active].unsqueeze(-1)  # (N, 1)

    target_log = act_log_p.gather(1, act_zs.unsqueeze(1))  # (N, 1)
    pair_mask = act_gt > (act_min_gt + 0.15)
    hinge = F.relu(target_log - act_log_p + 0.35) * pair_mask.float()
    denom = pair_mask.float().sum().clamp_min(1.0)
    return hinge.sum() / denom, n_hits


def _read_d1_or_d2_shard(npz_path: Path, is_d2: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with np.load(npz_path, allow_pickle=False) as d:
        pcm = d["pcm"]
        scale = d["pcm_scale"].astype(np.float32)
        phys_all = d["m33"].astype(np.float32)
        f0_all = d["f0_hz"].astype(np.float32)
        vf0_all = d["valid_f0"].astype(bool)
        ar_all = np.log1p(np.maximum(d["areas65"].astype(np.float32), 0.0))
        anat_all = d["anatomy_meta"].astype(np.float32)
        aug_all = d["aug_mode"].astype(np.uint8) if "aug_mode" in d else np.zeros(len(pcm), dtype=np.uint8)
        n = len(pcm)
        for i in range(n):
            phys = phys_all[i]
            lbl = normalize_m33(phys)
            mask = np.ones_like(lbl, dtype=bool)
            mask[:, IDX["ASP_TILT"]] &= phys[:, IDX["ASP_G"]] > 1e-5
            out.append({
                "wav": (pcm[i].astype(np.float32) * scale[i]).copy(),
                "lbl": lbl,
                "mask": mask,
                "f0": f0_all[i].copy(),
                "vf0": vf0_all[i].copy(),
                "areas": ar_all[i].astype(np.float32),
                "has_area": True,
                "quad_gid": 0,
                "is_dpdfnet": bool(int(aug_all[i]) == 2),
                "has_anatomy_gt": True,
                "anat4_norm": normalize_anat4(anat_all[i, [6, 7, 9, 10]]),
                "anat_weight": 1.0,
                "src_group": "d2" if is_d2 else "d1",
            })
    return out


def _read_flywheel_v2_shard(entry: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with np.load(entry["path"], allow_pickle=False) as d:
        pcm = d["pcm"]
        scale = d["pcm_scale"].astype(np.float32)
        phys_all = d["m33"].astype(np.float32)
        mask_all = d["mask"].astype(bool)
        f0_all = d["f0_hz"].astype(np.float32)
        vf0_all = d["valid_f0"].astype(bool)
        ar_all = d["areas65_log1p"].astype(np.float32)
        has_ar = d["has_area"].astype(bool)
        is_dp = d["is_dpdfnet"].astype(bool)
        has_anat = d["has_anatomy_gt"].astype(bool) if "has_anatomy_gt" in d else np.zeros(len(pcm), dtype=bool)
        for i in range(len(pcm)):
            out.append({
                "wav": (pcm[i].astype(np.float32) * scale[i]).copy(),
                "lbl": normalize_m33(phys_all[i]),
                "mask": mask_all[i].copy(),
                "f0": f0_all[i].copy(),
                "vf0": vf0_all[i].copy(),
                "areas": ar_all[i].copy(),
                "has_area": bool(has_ar[i]),
                "quad_gid": 0,
                "is_dpdfnet": bool(is_dp[i]),
                "has_anatomy_gt": bool(has_anat[i]),
                "anat4_norm": np.zeros(4, dtype=np.float32),
                "anat_weight": 0.0,
                "src_group": "d3",
            })
    return out


class Core2T3HybridPrefetcher:
    """Anti-collusion hybrid prefetcher: 35% D1 + 15% D2 + 15% Legacy Physical + 35% D3 Flywheel v2."""

    def __init__(
        self,
        d1_shards: list[Path],
        d2_shards: list[Path],
        legacy_shards: list[dict[str, Any]],
        fly_shards: list[dict[str, Any]],
        *,
        batch_size: int = 32,
        workers: int = 6,
        seed: int = 20261213,
    ) -> None:
        self.d1_shards = list(d1_shards)
        self.d2_shards = list(d2_shards)
        self.by_leg_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in legacy_shards:
            self.by_leg_fam[s["source_family"]].append(s)
        leg_raw = {
            "m33_g2019_shim_50h": 0.34,
            "m36_g2019_primary": 0.38,
            "m36_matched_pair": 0.04,
            "m27_g2025_180h": 0.12,
            "m33_narrow_ipa_trill": 0.14,
        }
        self.leg_fams = [k for k in leg_raw if self.by_leg_fam.get(k)]
        ws_l = np.array([leg_raw[k] for k in self.leg_fams], dtype=np.float64)
        self.leg_probs = ws_l / ws_l.sum() if ws_l.sum() > 0 else np.array([])
        self.fly_shards = list(fly_shards)

        pool_defs = [
            ("d1", 0.35 if self.d1_shards else 0.0),
            ("d2", 0.15 if self.d2_shards else 0.0),
            ("leg", 0.15 if self.leg_fams else 0.0),
            ("d3", 0.35 if self.fly_shards else 0.0),
        ]
        self.pools = [k for k, w in pool_defs if w > 0.0]
        pw = np.array([w for _, w in pool_defs if w > 0.0], dtype=np.float64)
        self.pool_probs = pw / pw.sum()

        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.q: queue.Queue[dict[str, np.ndarray]] = queue.Queue(maxsize=24)
        self.stop_ev = threading.Event()
        self.threads = [threading.Thread(target=self._worker, args=(wi,), daemon=True) for wi in range(workers)]
        for t in self.threads:
            t.start()

    def _worker(self, wi: int) -> None:
        rng = np.random.default_rng(self.seed + wi * 9973)
        pool_bufs: dict[str, list[dict[str, Any]]] = {k: [] for k in self.pools}
        quad_buf: list[list[dict[str, Any]]] = []
        jd2_norm = normalize_anat4(JD2_ANAT4)
        pool_cap = max(self.batch_size * 4, 256)
        err_cnt = 0
        zero_streak = 0

        def _refill_pool(kind: str, min_need: int) -> None:
            nonlocal err_cnt
            attempts = 0
            while len(pool_bufs[kind]) < min_need and attempts < 16 and not self.stop_ev.is_set():
                attempts += 1
                try:
                    if kind == "d1":
                        sh = self.d1_shards[int(rng.integers(len(self.d1_shards)))]
                        clips = _read_d1_or_d2_shard(sh, is_d2=False)
                    elif kind == "d2":
                        sh = self.d2_shards[int(rng.integers(len(self.d2_shards)))]
                        clips = _read_d1_or_d2_shard(sh, is_d2=True)
                    elif kind == "d3":
                        sh = self.fly_shards[int(rng.integers(len(self.fly_shards)))]
                        clips = _read_flywheel_v2_shard(sh)
                    else:
                        fam = self.leg_fams[int(rng.choice(len(self.leg_fams), p=self.leg_probs))]
                        sh = self.by_leg_fam[fam][int(rng.integers(len(self.by_leg_fam[fam])))]
                        clips = read_shard_clips(sh, rng, max_clips=None)
                        for c in clips:
                            c["is_dpdfnet"] = False
                            c["has_anatomy_gt"] = True
                            c["anat4_norm"] = jd2_norm
                            c["anat_weight"] = 0.35
                            c["src_group"] = "leg"
                            c["quad_gid"] = 0
                        if sh.get("profile") == "pack_c_quad" and len(clips) >= 4 and len(quad_buf) < 32:
                            for q0 in range(0, (len(clips) // 4) * 4, 4):
                                quad_buf.append([dict(item) for item in clips[q0 : q0 + 4]])
                    if not clips:
                        continue
                    perm = rng.permutation(len(clips))
                    pool_bufs[kind].extend(clips[int(idx)] for idx in perm)
                    if len(pool_bufs[kind]) > pool_cap:
                        pool_bufs[kind] = pool_bufs[kind][:pool_cap]
                except Exception as exc:
                    err_cnt += 1
                    if err_cnt % 16 == 1:
                        print(f"[Core2Prefetcher w={wi}] refill {kind} err#{err_cnt}: {exc!r}", file=sys.stderr, flush=True)
                    continue

        while not self.stop_ev.is_set():
            batch_clips: list[dict[str, Any]] = []
            if quad_buf and float(rng.random()) < 0.30 and self.batch_size >= 8:
                q4 = quad_buf.pop(0)
                for c in q4:
                    c["quad_gid"] = 1
                batch_clips.extend(q4)

            need = self.batch_size - len(batch_clips)
            if need > 0:
                drawn = rng.choice(self.pools, size=need, p=self.pool_probs)
                for k in self.pools:
                    cnt = int(np.sum(drawn == k))
                    if cnt <= 0:
                        continue
                    _refill_pool(k, cnt)
                    take = min(cnt, len(pool_bufs[k]))
                    if take > 0:
                        batch_clips.extend(pool_bufs[k][:take])
                        del pool_bufs[k][:take]

            if len(batch_clips) < self.batch_size:
                for k in self.pools:
                    rem = self.batch_size - len(batch_clips)
                    if rem <= 0:
                        break
                    _refill_pool(k, rem)
                    take = min(rem, len(pool_bufs[k]))
                    if take > 0:
                        batch_clips.extend(pool_bufs[k][:take])
                        del pool_bufs[k][:take]

            if not batch_clips:
                zero_streak += 1
                if zero_streak >= 64:
                    raise RuntimeError(f"Core2Prefetcher worker {wi} failed 64 consecutive refills (err_cnt={err_cnt})")
                continue
            zero_streak = 0

            batch = _collate_t3_batch(batch_clips, rng, training=True)
            while not self.stop_ev.is_set():
                try:
                    self.q.put(batch, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> dict[str, np.ndarray]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


def _collate_t3_batch(clips: list[dict[str, Any]], rng: np.random.Generator, *, training: bool) -> dict[str, np.ndarray]:
    cropped = []
    for c in clips:
        T = len(c["lbl"])
        if T > MAX_FRAMES:
            s0 = int(rng.integers(0, T - MAX_FRAMES + 1)) if training else (T - MAX_FRAMES) // 2
            s1 = s0 + MAX_FRAMES
            cropped.append({
                "wav": c["wav"][s0 * HOP : s1 * HOP],
                "lbl": c["lbl"][s0:s1],
                "mask": c["mask"][s0:s1],
                "f0": c["f0"][s0:s1],
                "vf0": c["vf0"][s0:s1],
                "areas": c["areas"][s0:s1],
                "has_area": c["has_area"],
                "quad_gid": c.get("quad_gid", 0),
                "is_dpdfnet": c.get("is_dpdfnet", False),
                "has_anatomy_gt": c.get("has_anatomy_gt", False),
                "anat4_norm": c.get("anat4_norm", np.zeros(4, dtype=np.float32)),
                "anat_weight": c.get("anat_weight", 0.0),
            })
        else:
            cropped.append(c)

    B = len(cropped)
    T_max = max(len(c["lbl"]) for c in cropped)
    waves = np.zeros((B, T_max * HOP), dtype=np.float32)
    labels = np.zeros((B, T_max, 33), dtype=np.float32)
    mask = np.zeros((B, T_max, 33), dtype=bool)
    valid_t = np.zeros((B, T_max), dtype=bool)
    f0 = np.full((B, T_max), 125.0, dtype=np.float32)
    vf0 = np.zeros((B, T_max), dtype=bool)
    areas = np.zeros((B, T_max, 65), dtype=np.float32)
    area_mask = np.zeros((B, T_max), dtype=bool)
    quad_gid = np.zeros(B, dtype=np.int32)
    is_dpdf = np.zeros(B, dtype=bool)
    has_anat = np.zeros(B, dtype=bool)
    anat4 = np.zeros((B, 4), dtype=np.float32)
    anat_w = np.zeros(B, dtype=np.float32)

    for i, c in enumerate(cropped):
        t = len(c["lbl"])
        waves[i, : t * HOP] = c["wav"][: t * HOP]
        labels[i, :t] = c["lbl"]
        mask[i, :t] = c["mask"]
        valid_t[i, :t] = True
        f0[i, :t] = c["f0"]
        vf0[i, :t] = c["vf0"]
        if c["has_area"]:
            areas[i, :t] = c["areas"]
            area_mask[i, :t] = True
        quad_gid[i] = int(c.get("quad_gid", 0))
        is_dpdf[i] = bool(c.get("is_dpdfnet", False))
        has_anat[i] = bool(c.get("has_anatomy_gt", False))
        anat4[i] = c.get("anat4_norm", 0.0)
        anat_w[i] = float(c.get("anat_weight", 0.0))

    return {
        "waves": waves,
        "labels": labels,
        "mask": mask,
        "valid_t": valid_t,
        "f0": f0,
        "vf0": vf0,
        "areas": areas,
        "area_mask": area_mask,
        "quad_gid": quad_gid,
        "is_dpdfnet": is_dpdf,
        "has_anatomy_gt": has_anat,
        "anat4_norm": anat4,
        "anat_weight": anat_w,
    }


def _collect_d1_d2_split_shards(smoke: bool) -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    d1_train, d1_dev = [], []
    if D1_DIR.is_dir():
        for sd in sorted(D1_DIR.glob("shard-*")):
            mp, npz = sd / "meta.json", sd / "arrays.npz"
            if not mp.is_file() or not npz.is_file():
                continue
            try:
                sp = json.loads(mp.read_text(encoding="utf-8")).get("split", "")
            except Exception:
                continue
            if sp == "train":
                d1_train.append(npz)
            elif sp == "dev":
                d1_dev.append(npz)
            if smoke and len(d1_train) >= 16 and len(d1_dev) >= 4:
                break

    d2_train, d2_dev = [], []
    if D2_MANIFEST.is_file():
        dm = json.loads(D2_MANIFEST.read_text(encoding="utf-8"))
        for sh in dm.get("shards", []):
            p = Path(sh["path"])
            if not p.is_file():
                continue
            if sh.get("split") == "train":
                d2_train.append(p)
            elif sh.get("split") == "dev":
                d2_dev.append(p)
            if smoke and len(d2_train) >= 8 and len(d2_dev) >= 2:
                break
    return d1_train, d1_dev, d2_train, d2_dev


@torch.inference_mode()
def evaluate_core2_inverter(
    model: Vox2TractCore2Teacher,
    wavlm: FrozenWavLM25,
    ac_fe: TorchAcoustic165Core2Frontend,
    area_proxy: Tract2AreaProxyM33,
    dev_shards: list[dict[str, Any]],
    d1_dev_shards: list[Path],
    d2_dev_shards: list[Path],
    physio: dict[str, Any],
    device: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(9999)
    cnt = np.zeros(33, dtype=np.float64)
    s_y = np.zeros(33, dtype=np.float64)
    s_y2 = np.zeros(33, dtype=np.float64)
    s_err2 = np.zeros(33, dtype=np.float64)
    dev_losses: list[float] = []
    xtalk_deltas: list[float] = []
    place_correct = 0
    place_total = 0
    velar_total = 0
    velar_to_labial = 0

    for entry in dev_shards:
        clips = read_shard_clips(entry, rng, max_clips=12)
        if not clips:
            continue
        batch = _collate_t3_batch(clips, rng, training=False)
        w_t = torch.from_numpy(batch["waves"]).to(device)
        lbl_t = torch.from_numpy(batch["labels"]).to(device)
        msk_t = torch.from_numpy(batch["mask"]).to(device)
        vt_t = torch.from_numpy(batch["valid_t"]).to(device)
        f0_t = torch.from_numpy(batch["f0"]).to(device)
        vf0_t = torch.from_numpy(batch["vf0"]).to(device)
        ar_t = torch.from_numpy(batch["areas"]).to(device)
        am_t = torch.from_numpy(batch["area_mask"]).to(device)
        qg_t = torch.from_numpy(batch["quad_gid"]).to(device)

        ac, cue3 = ac_fe(w_t, vt_t)
        pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wl = wavlm.extract(w_t)
            p_ctrl, p_area, _ = model(wl, ac, pc, cue3, vt_t)
            loss, _ = compute_m33_loss(p_ctrl, p_area, lbl_t, msk_t, vt_t, ar_t, am_t, qg_t, training=False)
        dev_losses.append(float(loss))

        # Place accuracy & velar-to-labial collapse rate in fp32 outside autocast
        az_gt, _ = area_proxy(lbl_t[..., :20].float())
        az_pd, _ = area_proxy(p_ctrl[..., :20].float())
        pg, pp = az_gt[..., 1:5], az_pd[..., 1:5]
        mg, zs = pg.min(dim=-1)
        _, zp = pp.min(dim=-1)
        act = am_t & msk_t[..., :20].all(dim=-1) & vt_t & (mg < 0.06)
        if bool(act.any()):
            zs_a, zp_a = zs[act], zp[act]
            place_correct += int((zs_a == zp_a).sum().item())
            place_total += int(zs_a.numel())
            vel = (zs_a == 2)
            if bool(vel.any()):
                velar_total += int(vel.sum().item())
                velar_to_labial += int((zp_a[vel] == 0).sum().item())

        pred_np = p_ctrl.float().cpu().numpy().astype(np.float64)
        true_np = batch["labels"].astype(np.float64)
        m_np = batch["mask"]
        diff_np = np.where(m_np, true_np - pred_np, 0.0)
        y_m = np.where(m_np, true_np, 0.0)
        cnt += m_np.sum(axis=(0, 1))
        s_y += y_m.sum(axis=(0, 1))
        s_y2 += (y_m * y_m).sum(axis=(0, 1))
        s_err2 += (diff_np * diff_np).sum(axis=(0, 1))

        if entry.get("profile") == "pack_c_quad" and len(clips) >= 4:
            pred_phys = denormalize_m33(p_ctrl.float().cpu().numpy())
            true_phys = denormalize_m33(batch["labels"])
            for q0 in range(0, (len(clips) // 4) * 4, 4):
                vf = batch["vf0"][q0 + 1]
                if vf.sum() >= 10 and float(np.median(true_phys[q0 + 1, vf, IDX["SHIM"]])) >= 25.0:
                    xtalk_deltas.append(float(np.median(np.maximum(0.0, pred_phys[q0 + 1, vf, IDX["DP"]] - pred_phys[q0, vf, IDX["DP"]]))))

    # Multi-anatomy D1 + D2 dev evaluation: 4D anatomy MAE, R2, and place accuracy across skeletons
    anat_errs: list[np.ndarray] = []
    d12_place_ok = 0
    d12_place_tot = 0
    d12_vel_tot = 0
    d12_vel_lab = 0
    d12_cnt = np.zeros(33, dtype=np.float64)
    d12_sy = np.zeros(33, dtype=np.float64)
    d12_sy2 = np.zeros(33, dtype=np.float64)
    d12_serr2 = np.zeros(33, dtype=np.float64)

    d1_pick = d1_dev_shards[:: max(1, len(d1_dev_shards) // (4 if smoke else 24))][:(4 if smoke else 24)]
    d2_pick = d2_dev_shards[:: max(1, len(d2_dev_shards) // (2 if smoke else 12))][:(2 if smoke else 12)]
    for sh_p, is_d2_f in [(p, False) for p in d1_pick] + [(p, True) for p in d2_pick]:
        clips = _read_d1_or_d2_shard(sh_p, is_d2=is_d2_f)[:12]
        if not clips:
            continue
        batch = _collate_t3_batch(clips, rng, training=False)
        w_t = torch.from_numpy(batch["waves"]).to(device)
        lbl_t = torch.from_numpy(batch["labels"]).to(device)
        msk_t = torch.from_numpy(batch["mask"]).to(device)
        vt_t = torch.from_numpy(batch["valid_t"]).to(device)
        f0_t = torch.from_numpy(batch["f0"]).to(device)
        vf0_t = torch.from_numpy(batch["vf0"]).to(device)
        am_t = torch.from_numpy(batch["area_mask"]).to(device)
        ac, cue3 = ac_fe(w_t, vt_t)
        pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wl = wavlm.extract(w_t)
            p_ctrl, _, p_anat = model(wl, ac, pc, cue3, vt_t)
        err = np.abs(denormalize_anat4(p_anat.float().cpu().numpy()) - denormalize_anat4(batch["anat4_norm"]))
        anat_errs.append(err)

        az_gt, _ = area_proxy(lbl_t[..., :20].float())
        az_pd, _ = area_proxy(p_ctrl[..., :20].float())
        mg, zs = az_gt[..., 1:5].min(dim=-1)
        _, zp = az_pd[..., 1:5].min(dim=-1)
        act = am_t & msk_t[..., :20].all(dim=-1) & vt_t & (mg < 0.06)
        if bool(act.any()):
            zs_a, zp_a = zs[act], zp[act]
            d12_place_ok += int((zs_a == zp_a).sum().item())
            d12_place_tot += int(zs_a.numel())
            vel = (zs_a == 2)
            if bool(vel.any()):
                d12_vel_tot += int(vel.sum().item())
                d12_vel_lab += int((zp_a[vel] == 0).sum().item())

        pred_np = p_ctrl.float().cpu().numpy().astype(np.float64)
        true_np = batch["labels"].astype(np.float64)
        m_np = batch["mask"]
        diff_np = np.where(m_np, true_np - pred_np, 0.0)
        y_m = np.where(m_np, true_np, 0.0)
        d12_cnt += m_np.sum(axis=(0, 1))
        d12_sy += y_m.sum(axis=(0, 1))
        d12_sy2 += (y_m * y_m).sum(axis=(0, 1))
        d12_serr2 += (diff_np * diff_np).sum(axis=(0, 1))

    d12_var = d12_sy2 - (d12_sy * d12_sy) / np.maximum(1.0, d12_cnt)
    d12_r2_vals = [
        float(1.0 - d12_serr2[i] / d12_var[i])
        for i in range(33)
        if d12_var[i] > 1e-8 and d12_cnt[i] >= 10
    ]

    var = s_y2 - (s_y * s_y) / np.maximum(1.0, cnt)
    r2_by_dim = {
        name: round(float(1.0 - s_err2[i] / var[i]), 4) if (var[i] > 1e-8 and cnt[i] >= 10) else 0.0
        for i, name in enumerate(M33_NAMES)
    }

    def _infer_real_clip(wav: np.ndarray, f0_hz: np.ndarray, vf0: np.ndarray) -> np.ndarray:
        T_tot = min(len(f0_hz), len(wav) // HOP)
        if T_tot < 4:
            return np.zeros((0, 33), dtype=np.float32)
        outs = []
        for s0 in range(0, T_tot, MAX_FRAMES):
            s1 = min(T_tot, s0 + MAX_FRAMES)
            if s1 - s0 < 4:
                continue
            w_t = torch.from_numpy(wav[s0 * HOP : s1 * HOP][None, :]).to(device)
            f_t = torch.from_numpy(f0_hz[s0:s1][None, :]).to(device)
            v_t = torch.from_numpy(vf0[s0:s1][None, :]).to(device)
            vt = torch.ones((1, s1 - s0), dtype=torch.bool, device=device)
            ac, cue3 = ac_fe(w_t, vt)
            pc = compute_pitch_cues_torch(w_t, f_t, v_t)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wl = wavlm.extract(w_t)
                p_c, _, _ = model(wl, ac, pc, cue3, vt)
            outs.append(denormalize_m33(p_c[0].float().cpu().numpy()))
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 33), dtype=np.float32)

    ja_corrs, pred_stds, true_stds = [], [], []
    e_foff = physio["ema_foff"]
    for i in range(len(physio["ema_waves"])):
        pred = _infer_real_clip(physio["ema_waves"][i], physio["ema_f0"][i], physio["ema_vf"][i])
        f0_s, f1_s = int(e_foff[i]), int(e_foff[i + 1])
        T = min(len(pred), f1_s - f0_s)
        if T < 25:
            continue
        sm = physio["ema_smask"][f0_s : f0_s + T]
        if sm.sum() < 20:
            continue
        ja_p = pred[:T, IDX["JA"]][sm]
        jawy_mm = physio["ema8_mm"][f0_s : f0_s + T, 0][sm]
        if np.std(ja_p) > 1e-5 and np.std(jawy_mm) > 1e-5:
            r = float(np.corrcoef(ja_p, jawy_mm)[0, 1])
            if np.isfinite(r):
                ja_corrs.append(r)
                pred_stds.append(float(np.std(ja_p)))
                true_stds.append(float(np.std(jawy_mm)) / 2.5)

    anat_mat = np.concatenate(anat_errs, axis=0) if anat_errs else np.zeros((1, 4), dtype=np.float32)
    return {
        "dev_loss": round(float(np.mean(dev_losses)) if dev_losses else 0.0, 5),
        "r2_mean_33": round(float(np.mean(list(r2_by_dim.values()))), 4),
        "r2_tract20": round(float(np.mean([r2_by_dim[n] for n in M33_NAMES[:20]])), 4),
        "r2_source13": round(float(np.mean([r2_by_dim[n] for n in M33_NAMES[20:]])), 4),
        "d12_r2_mean_33": round(float(np.mean(d12_r2_vals)) if d12_r2_vals else 0.0, 4),
        "d12_obs_place_acc": round(float(d12_place_ok) / max(1, d12_place_tot), 4),
        "d12_velar_to_labial_rate": round(float(d12_vel_lab) / max(1, d12_vel_tot), 4),
        "shim40_dp_xtalk": round(float(np.median(xtalk_deltas)) if xtalk_deltas else 0.0, 5),
        "ema_ja_pcc": round(float(np.mean(ja_corrs)) if ja_corrs else 0.0, 4),
        "ema_ja_std_ratio": round(float(np.mean(pred_stds) / max(1e-5, float(np.mean(true_stds)))) if pred_stds else 0.0, 4),
        "obs_place_acc": round(float(place_correct) / max(1, place_total), 4),
        "velar_to_labial_rate": round(float(velar_to_labial) / max(1, velar_total), 4),
        "anat4_phx_mae": round(float(np.mean(anat_mat[:, 0])), 4),
        "anat4_oral_mae": round(float(np.mean(anat_mat[:, 1])), 4),
        "anat4_palh_mae": round(float(np.mean(anat_mat[:, 2])), 4),
        "anat4_pang_mae": round(float(np.mean(anat_mat[:, 3])), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--vtln-prob", type=float, default=0.0)
    ap.add_argument("--warmstart", type=Path, default=STAGE4_XL_BEST)
    ap.add_argument("--area-ckpt", type=Path, default=AREA_PROXY_CKPT)
    ap.add_argument("--flywheel-manifest", type=Path, default=DEFAULT_FLYWHEEL_V2)
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 20
        args.eval_every = 20
        args.batch_size = 8
        if Path(args.ckpt_dir) == DEFAULT_CKPT_DIR:
            args.ckpt_dir = OUTPUTS_DIR / "smoke_core2_t3a"
        if Path(args.metrics_path) == DEFAULT_METRICS_PATH:
            args.metrics_path = OUTPUTS_DIR / "smoke_core2_t3a" / "metrics.jsonl"
        if Path(args.flywheel_manifest) == DEFAULT_FLYWHEEL_V2 and (not DEFAULT_FLYWHEEL_V2.is_file()) and SMOKE_FLYWHEEL_V2.is_file():
            args.flywheel_manifest = SMOKE_FLYWHEEL_V2

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not Path(args.flywheel_manifest).is_file():
        raise FileNotFoundError(f"Missing Step D3 flywheel v2 manifest: {args.flywheel_manifest}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    leg_train = [s for s in manifest["shards"] if s["split"] == "train"]
    dev_all = [s for s in manifest["shards"] if s["split"] == "dev"]
    narrow_p = CORPUS_ROOT / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"
    if narrow_p.is_file():
        nman = json.loads(narrow_p.read_text(encoding="utf-8"))
        for s in nman.get("shards", []):
            se = dict(s)
            se.setdefault("source_family", "m33_narrow_ipa_trill")
            se.setdefault("format", "m33_arrays_npz_33d")
            se.setdefault("supervised_mask_33", [1] * 33)
            if se.get("split") == "train":
                leg_train.append(se)

    d1_train, d1_dev, d2_train, d2_dev = _collect_d1_d2_split_shards(args.smoke)
    fly_shards = json.loads(Path(args.flywheel_manifest).read_text(encoding="utf-8"))["shards"]

    by_fam_dev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in dev_all:
        by_fam_dev[s["source_family"]].append(s)
    fixed_dev_shards: list[dict[str, Any]] = []
    for fam, cap in (("m33_g2019_shim_50h", 20), ("m36_g2019_primary", 16), ("m36_matched_pair", 3), ("m27_g2025_180h", 8)):
        lst = sorted(by_fam_dev.get(fam, []), key=lambda x: x["path"])
        if lst:
            fixed_dev_shards.extend(lst[:: max(1, len(lst) // cap)][:cap])
    if args.smoke:
        fixed_dev_shards = fixed_dev_shards[:4]

    physio = prepare_physio_benchmark_cache()
    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Core2Frontend(device)
    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
    ck_a = torch.load(str(args.area_ckpt), map_location=device, weights_only=False)
    area_proxy.load_state_dict(ck_a.get("model", ck_a), strict=True)
    area_proxy.requires_grad_(False)

    model = Vox2TractCore2Teacher().to(device)
    if args.resume and Path(args.resume).is_file():
        ck_r = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ck_r.get("model", ck_r), strict=True)
        start_step = int(ck_r.get("step", 0))
    else:
        ck_w = torch.load(str(args.warmstart), map_location="cpu", weights_only=False)
        sd_w = ck_w.get("model_state", ck_w.get("model", ck_w))
        inc = model.load_state_dict(sd_w, strict=False)
        print(f"[T3a Teacher] Warm-started from {args.warmstart.name}: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}", flush=True)
        ck_r = None
        start_step = 0

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    if ck_r is not None and isinstance(ck_r, dict) and "optimizer" in ck_r:
        opt.load_state_dict(ck_r["optimizer"])
    rng_aug = np.random.default_rng(args.seed + 77)
    prefetcher = Core2T3HybridPrefetcher(
        d1_train, d2_train, leg_train, fly_shards, batch_size=args.batch_size, workers=2 if args.smoke else 6, seed=args.seed
    )

    best_score = float(ck_r.get("best_score", -1e9)) if isinstance(ck_r, dict) else -1e9
    best_name = str(ck_r.get("best_name", "")) if isinstance(ck_r, dict) else ""
    best_ev: dict[str, Any] = dict(ck_r.get("best_metrics", {})) if isinstance(ck_r, dict) else {}
    last_ev: dict[str, Any] = {}
    t0 = time.perf_counter()
    win: dict[str, list[float]] = defaultdict(list)

    try:
        for rel_step in range(1, args.steps + 1):
            step = start_step + rel_step
            model.train()
            warm = min(1.0, rel_step / 500.0)
            lr_now = 1e-5 + (args.lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * rel_step / max(1, args.steps))) * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            b = prefetcher.next_batch()
            waves = torch.from_numpy(b["waves"]).to(device, non_blocking=True)
            labels = torch.from_numpy(b["labels"]).to(device, non_blocking=True)
            mask = torch.from_numpy(b["mask"]).to(device, non_blocking=True)
            vt = torch.from_numpy(b["valid_t"]).to(device, non_blocking=True)
            f0 = torch.from_numpy(b["f0"]).to(device, non_blocking=True)
            vf0 = torch.from_numpy(b["vf0"]).to(device, non_blocking=True)
            areas = torch.from_numpy(b["areas"]).to(device, non_blocking=True)
            area_mask = torch.from_numpy(b["area_mask"]).to(device, non_blocking=True)
            quad_gid = torch.from_numpy(b["quad_gid"]).to(device, non_blocking=True)
            is_dpdf = torch.from_numpy(b["is_dpdfnet"]).to(device, non_blocking=True)
            has_anat = torch.from_numpy(b["has_anatomy_gt"]).to(device, non_blocking=True)
            anat4_gt = torch.from_numpy(b["anat4_norm"]).to(device, non_blocking=True)
            anat_w = torch.from_numpy(b["anat_weight"]).to(device, non_blocking=True)

            non_dp = ~is_dpdf
            if bool(non_dp.any()):
                w_aug = apply_input_channel_aug_torch(
                    waves[non_dp], p_gain=0.80, gain_db_range=(-24.0, 6.0),
                    p_noise=0.30, snr_db_range=(12.0, 28.0), p_clip=0.09, clip_drive_range=(1.18, 1.85), p_eq=0.10,
                )
                waves = waves.clone()
                waves[non_dp] = w_aug

            vtln_pairs, warped_np = sample_vtln_augment_batch(waves.shape[0], is_dpdf, rng_aug, p_vtln=args.vtln_prob)
            warped_t = torch.from_numpy(warped_np).to(device)
            # Pure fp32 acoustic frontend outside bfloat16 autocast
            ac165, cue3 = ac_fe(waves, vt, vtln_pairs=vtln_pairs)
            pc4 = compute_pitch_cues_torch(waves, f0, vf0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wl = wavlm.extract(waves)
                p_ctrl, p_area, p_anat = model(wl, ac165, pc4, cue3, vt)
                l_base, parts = compute_m33_loss(p_ctrl.float(), p_area.float(), labels, mask, vt, areas, area_mask, quad_gid, training=True)

            l_place, place_hits = compute_place_ranking_loss_fp32(p_ctrl, labels, mask, vt, area_mask, area_proxy)
            unwarped_anat = has_anat & (~warped_t)
            if bool(unwarped_anat.any()):
                w_a = anat_w[unwarped_anat].unsqueeze(-1)
                l_anat4 = (F.smooth_l1_loss(p_anat.float()[unwarped_anat], anat4_gt[unwarped_anat], beta=0.1, reduction="none") * w_a).sum() / (w_a.sum().clamp_min(1.0) * 4.0)
            else:
                l_anat4 = torch.zeros((), device=device, dtype=torch.float32)

            loss = l_base + 0.25 * l_place + 0.10 * l_anat4
            finite_step = bool(torch.isfinite(loss))
            if finite_step:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                win["loss"].append(float(loss.detach()))
                win["base"].append(float(l_base.detach()))
                win["ja_var"].append(parts["ja_var"])
                win["place"].append(float(l_place.detach()))
                win["anat4"].append(float(l_anat4.detach()))
                win["place_hits"].append(float(place_hits))
            else:
                opt.zero_grad(set_to_none=True)
                if rel_step < args.steps and (rel_step % (10 if args.smoke else 50) != 0):
                    continue

            if rel_step % (10 if args.smoke else 50) == 0 or rel_step == args.steps:
                row = {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": round(float(np.mean(win["loss"])) if win["loss"] else 0.0, 5),
                    "base_loss": round(float(np.mean(win["base"])) if win["base"] else 0.0, 5),
                    "ja_var": round(float(np.mean(win["ja_var"])) if win["ja_var"] else 0.0, 5),
                    "place_loss": round(float(np.mean(win["place"])) if win["place"] else 0.0, 5),
                    "anat4_loss": round(float(np.mean(win["anat4"])) if win["anat4"] else 0.0, 5),
                    "place_hits": round(float(np.mean(win["place_hits"])) if win["place_hits"] else 0.0, 1),
                    "time": time.time(),
                }
                if rel_step % args.eval_every == 0 or rel_step == args.steps:
                    ev = evaluate_core2_inverter(
                        model, wavlm, ac_fe, area_proxy, fixed_dev_shards, d1_dev, d2_dev, physio, device, smoke=args.smoke
                    )
                    last_ev = ev
                    row.update(ev)
                    score = (
                        ev["r2_mean_33"]
                        + 0.25 * ev["d12_r2_mean_33"]
                        + 0.20 * ev["obs_place_acc"]
                        + 0.25 * ev["d12_obs_place_acc"]
                        - 0.30 * ev["velar_to_labial_rate"]
                        - 0.50 * ev["d12_velar_to_labial_rate"]
                        - 0.15 * ev["anat4_phx_mae"]
                        - 0.15 * ev["anat4_oral_mae"]
                        - 0.20 * max(0.0, 0.80 - ev["ema_ja_std_ratio"])
                    )
                    if score > best_score or not (ckpt_dir / "best.pt").is_file():
                        best_score = score
                        best_name = f"vox2tract_teacher_core2_s{step}.pt"
                        best_ev = dict(ev)
                        _atomic_torch_save(ckpt_dir / "best.pt", {
                            "step": step,
                            "model": model.state_dict(),
                            "best_score": best_score,
                            "best_name": best_name,
                            "best_metrics": best_ev,
                            "metrics": ev,
                        })
                    _atomic_torch_save(ckpt_dir / "latest.pt", {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "best_score": best_score,
                        "best_name": best_name,
                        "best_metrics": best_ev,
                        "metrics": ev,
                    })
                _append_jsonl(args.metrics_path, row)
                elapsed = max(1e-3, time.perf_counter() - t0)
                sps = (rel_step * args.batch_size) / elapsed
                eta_min = ((args.steps - rel_step) / max(rel_step / elapsed, 1e-6)) / 60.0
                _atomic_write_json(ckpt_dir / "progress.json", {
                    "updated_at": time.time(),
                    "step_id": "T3a",
                    "script": "train_m33_inverter_core2.py",
                    "status": "completed" if rel_step == args.steps else "running",
                    "step": step,
                    "total_steps": start_step + args.steps,
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_min, 1),
                    "best_ckpt": best_name or "training",
                    "metrics": last_ev or row,
                })
                win.clear()
    finally:
        prefetcher.close()

    print(json.dumps({"step_id": "T3a", "best_ckpt": best_name, "best_metrics": best_ev or last_ev}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
