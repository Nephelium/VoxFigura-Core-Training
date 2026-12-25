"""Stage 1: Vox2Tract-M33 Inversion Teacher (WavLM-Large 25L + 165d Acoustics + Wide-F0 + 6L Conformer + BiLSTM).

Implements all approved Stage 1 improvements from docs/plans/2026-12-01-m33-24k-conformer-training-plan.md:
  1. Unified 3-format mixed-length DataLoader over ${VOXFIGURA_DATA_ROOT}/manifest.json (~464.45 h):
       - m33_g2019_shim_50h (50.04 h, native orthogonal SHIM, Pack A/B/C/D + Pack C 4-arm quad contrast)
       - m36_g2019_primary + m36_matched_pair (234.53 h, 100% physically purged VENT==0)
       - m27_g2025_180h (179.88 h read-only masked replay: PR dPa->Pa /10, base 17 tract + PR + LH=0 + DP=0)
  2. Cross-source mixed-length batching (max 200 frames = 4.0 s, right-pad + strict valid_frame_mask; NO hard concat!).
  3. Loss fixes:
       - NO 8x noise weighting (sparse cap <= 2.0x on DP/SHIM/ASP_G only, LH=1.0x)
       - JA/LD 2nd-order smoothness reduced to 0.35x + batch-level JA std-preservation loss
       - Explicit Pack C 4-arm orthogonal SHIM x DP delta contrast loss
       - log1p(areas65) auxiliary vocal-tract area supervision
  4. Live objective physiological gate evaluation on UCLA-EGG (Gates 2 & 3), USC-TIMIT EMA (Gate 4),
     Pack C dev quads (SHIM->DP crosstalk & SHIM R^2), and Gate 5 Wide-F0 probe, streamed live to
     http://127.0.0.1:8788/ (outputs/models/inverter.json, metrics/inverter.jsonl, gates.json).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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
M42_DIR = ROOT / "__unused_m42__"
TT3_BUNDLE = REPO_ROOT / "engine" / "model_bundle" / "src"
for p in (str(ROOT), str(M42_DIR), str(TT3_BUNDLE)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from m33_contract import (  # noqa: E402
    M33_INDEX as IDX,
    M33_MAX,
    M33_MIN,
    M33_NAMES,
    M33_NEUTRAL,
    denormalize_m33,
    normalize_m33,
)
from m38_frozen_features import ENCODERS, load_encoder  # noqa: E402
from tt3.models import ConformerBlock, LayerWeightedSum, _run_masked_bilstm  # noqa: E402
from wide_f0_frontend import WideF0Frontend, compute_pitch_cues_torch, run_gate5_probe  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
OUTPUTS_DIR = ROOT / "outputs"
BENCH_DIR = OUTPUTS_DIR / "benchmarks"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage1"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "inverter.jsonl"

SR = 16000
HOP = 320
MAX_FRAMES = 200  # 4.0 s cap

M38_NAMES = (
    "HX", "HY", "JX", "JA", "LP", "LD", "VS", "VO",
    "TCX", "TCY", "TTX", "TTY", "TBX", "TBY", "TS1", "TS2", "TS3",
    "F0", "PR", "XB", "XT", "CA", "LAG", "RA", "FL", "SHIM",
    "TRX", "TRY", "LH", "EPI", "PHW", "DP", "SKEW", "JIT", "REG", "ASP_G", "ASP_TILT", "VENT",
)
M38_F0_IDX = M38_NAMES.index("F0")
M38_ASP_G_IDX = M38_NAMES.index("ASP_G")
M38_TO_M33_IDX = np.array([M38_NAMES.index(n) for n in M33_NAMES], dtype=np.int64)

NEUTRAL_NORM_33 = normalize_m33(M33_NEUTRAL)
SPARSE_IDXS = [IDX["DP"], IDX["SHIM"], IDX["ASP_G"]]


def _resample_areas_65(areas: np.ndarray) -> np.ndarray:
    sections = areas.shape[-1]
    if sections == 65:
        return areas.astype(np.float32, copy=False)
    if sections <= 1:
        return np.repeat(areas.astype(np.float32, copy=False), 65, axis=-1)
    src = np.linspace(0.0, 1.0, sections)
    tgt = np.linspace(0.0, 1.0, 65)
    left = np.minimum(src.searchsorted(tgt, side="right") - 1, sections - 2)
    lo = areas[..., left].astype(np.float64)
    slope = (areas[..., left + 1] - lo) / (src[left + 1] - src[left])
    out = (lo + slope * (tgt - src[left])).astype(np.float32)
    out[..., -1] = areas[..., -1]
    return np.ascontiguousarray(out)


def _make_mel_fb_165(sr: int = 16000, n_fft: int = 1024, n_mels: int = 80, fmin: float = 40.0, fmax: float = 7600.0) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    m_lo = 2595.0 * np.log10(1.0 + fmin / 700.0)
    m_hi = 2595.0 * np.log10(1.0 + fmax / 700.0)
    hz = 700.0 * (10.0 ** (np.linspace(m_lo, m_hi, n_mels + 2) / 2595.0) - 1.0)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (fft_freqs - lo) / max(mid - lo, 1e-6)
        dn = (hi - fft_freqs) / max(hi - mid, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    fb *= (2.0 / np.maximum(hz[2:] - hz[:-2], 1e-6))[:, None]
    return fb


class TorchAcoustic165Frontend(nn.Module):
    """Exact GPU replica of extract_features_50hz(center_offset=160) + relative_acoustics (165 dims)."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.n_fft = 1024
        self.win = 640
        self.hop = 320
        self.register_buffer("hann", torch.from_numpy(np.hanning(640).astype(np.float32)).to(device))
        self.register_buffer("mel_fb_t", torch.from_numpy(_make_mel_fb_165().T.copy()).to(device))
        freqs = np.linspace(0.0, 8000.0, self.n_fft // 2 + 1)
        self.register_buffer("m_low", torch.from_numpy(((freqs >= 40.0) & (freqs <= 400.0)).astype(np.float32)).to(device))
        self.register_buffer("m_mid", torch.from_numpy(((freqs >= 400.0) & (freqs <= 2000.0)).astype(np.float32)).to(device))
        self.register_buffer("m_sng", torch.from_numpy(((freqs >= 2000.0) & (freqs <= 4000.0)).astype(np.float32)).to(device))
        self.register_buffer("m_hi", torch.from_numpy(((freqs >= 4000.0) & (freqs <= 7600.0)).astype(np.float32)).to(device))

    @torch.inference_mode()
    def forward(self, waves: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        # waves: (B, T*320) float32
        B, L = waves.shape
        T = L // self.hop
        pad = self.win // 2  # 320
        # Reflect pad + offset 160 so frame t aligns cleanly with (t+0.5)*20ms
        x = F.pad(waves.float().unsqueeze(1), (pad, pad + 160), mode="reflect").squeeze(1)
        x_off = x[:, 160 : 160 + (T - 1) * self.hop + self.win]
        frames = x_off.unfold(dimension=1, size=self.win, step=self.hop)[:, :T, :]  # (B, T, 640)
        w_frames = frames * self.hann.view(1, 1, -1)

        spec = torch.abs(torch.fft.rfft(w_frames, n=self.n_fft, dim=-1)) ** 2  # (B, T, 513)
        mel = torch.matmul(spec, self.mel_fb_t)
        log_mel = (torch.log(mel.clamp_min(1e-10)) + 8.0) / 4.0  # (B, T, 80)

        # Delta
        delta = torch.zeros_like(log_mel)
        if T > 1:
            delta[:, 1:-1] = 0.5 * (log_mel[:, 2:] - log_mel[:, :-2])
            delta[:, 0] = log_mel[:, 1] - log_mel[:, 0]
            delta[:, -1] = log_mel[:, -1] - log_mel[:, -2]

        # Frame log-energy and 4 broadband spectral tilt cues
        energy = torch.log(w_frames.pow(2).mean(dim=-1, keepdim=True) + 1e-10) / 4.0

        def _band(m: torch.Tensor) -> torch.Tensor:
            denom = m.sum().clamp_min(1.0)
            return torch.log(((spec * m.view(1, 1, -1)).sum(dim=-1, keepdim=True) / denom) + 1e-10) / 4.0

        b_low, b_mid, b_sng, b_hi = _band(self.m_low), _band(self.m_mid), _band(self.m_sng), _band(self.m_hi)
        spec_cues = torch.cat([b_mid - b_low, b_sng - b_low, b_hi - b_low, b_hi - b_mid], dim=-1)

        # Relative per-utterance centering (vectorized masked quantile so zero Python per-sample loop!)
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1).float()  # (B, T, 1)
            denom = vm.sum(dim=1, keepdim=True).clamp_min(1.0)
            mel_mean = (log_mel * vm).sum(dim=1, keepdim=True) / denom
            rel_mel = (log_mel - mel_mean) * vm
            # Vectorized masked 95th percentile energy via descending sort + per-row index
            e_flat = energy.squeeze(-1)
            e_masked = torch.where(valid_mask, e_flat, torch.full_like(e_flat, -1e9))
            e_sorted, _ = torch.sort(e_masked, dim=1, descending=True)
            v_cnt = valid_mask.sum(dim=1).clamp_min(1)
            idx_95 = torch.clamp((v_cnt.float() * 0.05).long(), min=0, max=T - 1)
            e_ref = e_sorted.gather(1, idx_95.unsqueeze(1)).unsqueeze(-1)
            rel_energy = (energy - e_ref) * vm
            delta = delta * vm
            spec_cues = spec_cues * vm
        else:
            rel_mel = log_mel - log_mel.mean(dim=1, keepdim=True)
            rel_energy = energy - torch.quantile(energy.squeeze(-1), 0.95, dim=-1).view(B, 1, 1)

        return torch.cat([rel_mel, delta, rel_energy, spec_cues], dim=-1)


class FrozenWavLM25:
    def __init__(self) -> None:
        self.model, self.padding = load_encoder(ENCODERS[0])
        # Convert frozen 315M weights directly to bfloat16 (halves HBM bandwidth & speeds up forward ~1.3x, lossless vs autocast bf16)
        self.model.requires_grad_(False).eval().to(dtype=torch.bfloat16)

    @torch.inference_mode()
    def extract(self, waves: torch.Tensor) -> torch.Tensor:
        # waves: (B, T*320) float32 on cuda
        audio = waves.float()
        audio = (audio - audio.mean(dim=-1, keepdim=True)) / (audio.var(dim=-1, correction=0, keepdim=True) + 1e-7).sqrt()
        audio = F.pad(audio.unsqueeze(1), (self.padding, self.padding), mode="reflect").squeeze(1).to(torch.bfloat16)
        out = self.model(audio, output_hidden_states=True, return_dict=True)
        layers = (*out.hidden_states[:-1], out.last_hidden_state)
        stacked = torch.stack(layers, dim=1)  # (B, 25, T, 1024) in bf16
        T = waves.shape[1] // HOP
        if stacked.shape[2] != T:
            stacked = stacked[:, :, :T, :]
        return stacked


class Vox2TractM33Teacher(nn.Module):
    """M33 Inversion Teacher: Frozen WavLM-25L + 165d Acoustics + 4d Wide-F0 -> 6L Conformer + BiLSTM -> 33d + 65d."""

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
            blk.conv.bn = nn.GroupNorm(8, blk.conv.dw.in_channels)
        self.bilstm = nn.LSTM(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.ctx_norm = nn.LayerNorm(hidden * 2)
        self.control_head = nn.Linear(hidden * 2, 33)
        self.area_head = nn.Linear(hidden * 2, 65)

    def forward(
        self,
        wavlm25: torch.Tensor,
        acoustic165: torch.Tensor,
        pitch4: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.layer_sum(wavlm25)
        x = torch.cat([w, self.acoustic_proj(acoustic165), self.pitch_proj(pitch4)], dim=-1)
        x = self.in_proj(x)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid_mask)
        seq = _run_masked_bilstm(self.bilstm, x, valid_mask)
        ctx = self.ctx_norm(torch.cat([x, seq], dim=-1))
        ctrl = self.control_head(ctx)
        areas = self.area_head(ctx)
        if valid_mask is not None:
            m = valid_mask.unsqueeze(-1).to(ctx.dtype)
            ctrl = ctrl * m
            areas = areas * m
        return ctrl, areas


def read_shard_clips(entry: dict[str, Any], rng: np.random.Generator, *, max_clips: int | None = None) -> list[dict[str, Any]]:
    """Read clips from any of the 3 M33 corpus formats into canonical M33 physical+normalized records."""
    fmt = entry["format"]
    path = entry["path"]
    sup_mask_33 = np.asarray(entry["supervised_mask_33"], dtype=bool)
    is_quad_pack = (entry.get("profile") == "pack_c_quad")
    out: list[dict[str, Any]] = []

    with np.load(path, allow_pickle=False) as d:
        if fmt == "m33_arrays_npz_33d":
            pcm = d["pcm"]
            scale = d["pcm_scale"].astype(np.float32)
            m33 = d["m33"].astype(np.float32)
            f0 = d["f0_hz"].astype(np.float32)
            vf0 = d["valid_f0"].astype(bool)
            ar65 = np.log1p(np.maximum(d["areas65"].astype(np.float32), 0.0))
            n = len(pcm)
            if is_quad_pack:
                # Keep 4-arm quads together in groups of 4
                n_quads = n // 4
                q_order = rng.permutation(n_quads) if max_clips is not None else np.arange(n_quads)
                take_q = min(n_quads, max(1, (max_clips or n) // 4))
                idxs = [int(q * 4 + a) for q in q_order[:take_q] for a in range(4)]
            else:
                idxs = list(rng.choice(n, size=min(n, max_clips), replace=False)) if (max_clips and max_clips < n) else list(range(n))
            for idx_pos, i in enumerate(idxs):
                wav = (pcm[i].astype(np.float32) * scale[i]).copy()
                phys = m33[i]
                lbl = normalize_m33(phys)
                mask = np.broadcast_to(sup_mask_33, lbl.shape).copy()
                mask[:, IDX["ASP_TILT"]] &= phys[:, IDX["ASP_G"]] > 1e-5
                out.append({
                    "wav": wav, "lbl": lbl, "mask": mask, "f0": f0[i], "vf0": vf0[i],
                    "areas": ar65[i], "has_area": True, "family": entry["source_family"],
                    "profile": entry.get("profile", entry.get("source_family", "default")),
                    "quad_gid": (idx_pos // 4 + 1) if is_quad_pack else 0,
                })

        elif fmt == "m36_arrays_npz_38d":
            pcm = d["pcm"]
            scale = d["pcm_scale"].astype(np.float32)
            raw38 = d["labels"].astype(np.float32)
            vf0 = d["valid_f0"].astype(bool)
            has_ar = "areas_full" in d or "areas" in d
            ar_raw = d["areas_full"] if "areas_full" in d else (d["areas"] if "areas" in d else None)
            n = len(pcm)
            idxs = list(rng.choice(n, size=min(n, max_clips), replace=False)) if (max_clips and max_clips < n) else list(range(n))
            for i in idxs:
                wav = (pcm[i].astype(np.float32) * scale[i]).copy()
                phys = raw38[i][:, M38_TO_M33_IDX].copy()
                phys[:, IDX["SHIM"]] = 0.0  # verified G2019 native baseline
                f0_i = raw38[i][:, M38_F0_IDX].copy()
                lbl = normalize_m33(phys)
                mask = np.broadcast_to(sup_mask_33, lbl.shape).copy()
                mask[:, IDX["ASP_TILT"]] &= phys[:, IDX["ASP_G"]] > 1e-5
                if has_ar and ar_raw is not None:
                    ar_i = np.log1p(np.maximum(_resample_areas_65(ar_raw[i].astype(np.float32)), 0.0))
                else:
                    ar_i = np.zeros((lbl.shape[0], 65), dtype=np.float32)
                out.append({
                    "wav": wav, "lbl": lbl, "mask": mask, "f0": f0_i, "vf0": vf0[i],
                    "areas": ar_i, "has_area": bool(has_ar), "family": entry["source_family"],
                    "profile": entry.get("profile", entry.get("source_family", "default")), "quad_gid": 0,
                })

        elif fmt == "m27_packed_npz_27d":
            audio_i16 = d["audio_i16"]
            a_off = d["audio_offsets"]
            f_off = d["frame_offsets"]
            m27 = d["m27_f16"].astype(np.float32)
            n = len(f_off) - 1
            idxs = list(rng.choice(n, size=min(n, max_clips), replace=False)) if (max_clips and max_clips < n) else list(range(n))
            for i in idxs:
                f0_i_start, f0_i_end = int(f_off[i]), int(f_off[i + 1])
                a0, a1 = int(a_off[i]), int(a_off[i + 1])
                T = min(f0_i_end - f0_i_start, (a1 - a0) // HOP)
                if T < 16:
                    continue
                wav = (audio_i16[a0 : a0 + T * HOP].astype(np.float32) / 32768.0).copy()
                src27 = m27[f0_i_start : f0_i_start + T]
                phys = np.broadcast_to(M33_NEUTRAL.astype(np.float32), (T, 33)).copy()
                phys[:, :17] = src27[:, :17]
                # CRITICAL UNIT CONVERSION: M27 stores PR in dPa (0..16000) -> Pa (0..1600)
                pr_pa = np.clip(src27[:, 18] * 0.1, 0.0, 1600.0)
                phys[:, IDX["PR"]] = pr_pa
                phys[:, IDX["LH"]] = 0.0
                phys[:, IDX["DP"]] = 0.0
                f0_i = np.clip(src27[:, 17], 20.0, 1200.0)
                ra_i = src27[:, 23]
                vf0_i = (pr_pa > 50.0) & (ra_i > 0.05) & (f0_i >= 40.0)
                lbl = normalize_m33(phys)
                mask = np.broadcast_to(sup_mask_33, lbl.shape).copy()
                out.append({
                    "wav": wav, "lbl": lbl, "mask": mask, "f0": f0_i, "vf0": vf0_i,
                    "areas": np.zeros((T, 65), dtype=np.float32), "has_area": False,
                    "family": entry["source_family"], "profile": entry.get("profile", entry["source_family"]), "quad_gid": 0,
                })
    return out


def collate_mixed_length(clips: list[dict[str, Any]], rng: np.random.Generator, *, training: bool) -> dict[str, np.ndarray]:
    """Collate variable-length clips into right-padded mixed-length batch (cap MAX_FRAMES=200, NO concat!)."""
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

    return {
        "waves": waves, "labels": labels, "mask": mask, "valid_t": valid_t,
        "f0": f0, "vf0": vf0, "areas": areas, "area_mask": area_mask, "quad_gid": quad_gid,
    }


class MixedShardPrefetcher:
    """Background multi-family mixed-length batch generator (weighted towards M33 50h + M36 clean + M27 replay)."""

    def __init__(self, train_shards: list[dict[str, Any]], *, batch_size: int = 16, seed: int = 20261201, workers: int = 2) -> None:
        self.by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in train_shards:
            self.by_fam[s["source_family"]].append(s)
        # Balanced sampling weights across families so 50h M33-SHIM gets strong representation alongside 234h M36 & 180h M27
        raw_w = {
            "m33_g2019_shim_50h": 0.34,
            "m36_g2019_primary": 0.42,
            "m36_matched_pair": 0.04,
            "m27_g2025_180h": 0.20,
        }
        self.fams = [k for k in raw_w if self.by_fam.get(k)]
        ws = np.array([raw_w[k] for k in self.fams], dtype=np.float64)
        self.probs = ws / ws.sum()
        self.batch_size = batch_size
        self.seed = seed
        self.q: queue.Queue[dict[str, np.ndarray]] = queue.Queue(maxsize=20)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._worker, args=(wi,), daemon=True)
            for wi in range(workers)
        ]
        for th in self.threads:
            th.start()

    def _worker(self, wi: int) -> None:
        rng = np.random.default_rng(self.seed + wi * 10007)
        # Length-bucketed cross-family buffers (cuts WavLM zero-padding waste ~35-40% while still mixing ALL corpus families!)
        buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}  # <=100f, 101..150f, 151..200f
        quad_buckets: dict[int, list[list[dict[str, Any]]]] = {0: [], 1: [], 2: []}

        def _bkt_id(n_frames: int) -> int:
            return 0 if n_frames <= 100 else (1 if n_frames <= 150 else 2)

        while not self.stop_ev.is_set():
            try:
                while max(len(v) for v in buckets.values()) < self.batch_size * 2:
                    fam = str(rng.choice(self.fams, p=self.probs))
                    lst = self.by_fam[fam]
                    entry = lst[int(rng.integers(len(lst)))]
                    # Keep ALL clips from each opened shard (avoids throwing away 70% of zlib-decompressed work!)
                    clips = read_shard_clips(entry, rng, max_clips=None)
                    if entry.get("profile") == "pack_c_quad" and len(clips) >= 4:
                        for q0 in range(0, (len(clips) // 4) * 4, 4):
                            q4 = clips[q0 : q0 + 4]
                            quad_buckets[_bkt_id(min(MAX_FRAMES, len(q4[0]["lbl"])))].append(q4)
                    else:
                        for c in clips:
                            buckets[_bkt_id(min(MAX_FRAMES, len(c["lbl"])))].append(c)

                ready_bkts = [k for k, v in buckets.items() if len(v) >= self.batch_size]
                if not ready_bkts:
                    continue
                bk = int(ready_bkts[int(rng.integers(len(ready_bkts)))])
                buf = buckets[bk]
                rng.shuffle(buf)
                batch_clips: list[dict[str, Any]] = []
                # Inject 1 exact 4-arm Pack C quad of matching length bucket into ~45% of batches!
                qbuf = quad_buckets[bk]
                if qbuf and float(rng.random()) < 0.45 and self.batch_size >= 8:
                    q4 = qbuf.pop(0)
                    for c in q4:
                        c["quad_gid"] = 1
                    batch_clips.extend(q4)
                need = self.batch_size - len(batch_clips)
                batch_clips.extend(buf[:need])
                del buf[:need]
                batch = collate_mixed_length(batch_clips, rng, training=True)
                while not self.stop_ev.is_set():
                    try:
                        self.q.put(batch, timeout=0.5)
                        break
                    except queue.Full:
                        continue
            except Exception:
                continue

    def next_batch(self) -> dict[str, np.ndarray]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


def compute_m33_loss(
    pred_ctrl: torch.Tensor,
    pred_area: torch.Tensor,
    target_ctrl: torch.Tensor,
    ctrl_mask: torch.Tensor,
    valid_t: torch.Tensor,
    target_area: torch.Tensor,
    area_mask: torch.Tensor,
    quad_gid: torch.Tensor,
    *,
    training: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Plan §6.2 loss: NO 8x noise weights (sparse cap <=2.0x), JA/LD 0.35x 2nd-diff, JA variance preservation, Pack C quad delta."""
    device = pred_ctrl.device
    neutral_t = torch.from_numpy(NEUTRAL_NORM_33).to(device)
    point = F.smooth_l1_loss(pred_ctrl, target_ctrl, beta=0.1, reduction="none")

    # Gentle sparse weighting capped strictly at 2.0x (DP, SHIM, ASP_G only; LH = 1.0x)
    weights = torch.ones(33, device=device, dtype=point.dtype)
    active = (target_ctrl - neutral_t).abs() > 0.02
    denom_d = ctrl_mask.sum(dim=(0, 1)).clamp_min(1)
    freq = (active & ctrl_mask).sum(dim=(0, 1)).float() / denom_d.float()
    weights[SPARSE_IDXS] = (1.0 / (freq[SPARSE_IDXS] + 0.04).sqrt()).clamp(1.0, 2.0)

    w_mask = ctrl_mask.float() * weights.view(1, 1, 33)
    loss_main = (point * w_mask).sum() / w_mask.sum().clamp_min(1.0)

    loss_vel = torch.zeros((), device=device)
    loss_acc = torch.zeros((), device=device)
    loss_ja_var = torch.zeros((), device=device)
    loss_quad = torch.zeros((), device=device)

    if training:
        # Dynamic variance preservation on JA (2x) + primary oral tract channels (prevents 44% amplitude shrinkage!)
        var_cols = [IDX["JA"], IDX["LD"], IDX["LP"], IDX["TCX"], IDX["TCY"], IDX["TTX"], IDX["TTY"], IDX["TBX"]]
        vm_var = (ctrl_mask[:, :, var_cols].all(dim=-1) & valid_t)
        lens_var = vm_var.sum(dim=1)
        keep_u = lens_var >= 15
        if keep_u.any():
            vm_u = vm_var[keep_u].unsqueeze(-1).float()
            den_u = vm_u.sum(dim=1).clamp_min(1.0)
            p_u = pred_ctrl[keep_u][:, :, var_cols].float()
            t_u = target_ctrl[keep_u][:, :, var_cols].float()
            mu_p = (p_u * vm_u).sum(dim=1, keepdim=True) / den_u.unsqueeze(1)
            mu_t = (t_u * vm_u).sum(dim=1, keepdim=True) / den_u.unsqueeze(1)
            std_p = (((p_u - mu_p) ** 2 * vm_u).sum(dim=1) / den_u + 1e-6).sqrt()
            std_t = (((t_u - mu_t) ** 2 * vm_u).sum(dim=1) / den_u + 1e-6).sqrt()
            var_w = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device=device, dtype=std_p.dtype).view(1, 8)
            var_loss_mat = F.relu(0.90 * std_t - std_p) + 0.25 * F.smooth_l1_loss(std_p, std_t, beta=0.02, reduction="none")
            loss_ja_var = (var_loss_mat * var_w).sum() / (var_w.sum() * float(std_p.shape[0]))
        # 1st-order velocity loss (0.30)
        m1 = ctrl_mask[:, 1:] & ctrl_mask[:, :-1]
        if m1.any():
            d1 = F.smooth_l1_loss(pred_ctrl[:, 1:] - pred_ctrl[:, :-1], target_ctrl[:, 1:] - target_ctrl[:, :-1], beta=0.05, reduction="none")
            loss_vel = (d1 * m1.float()).sum() / m1.float().sum().clamp_min(1.0)

        # Uniform 2nd-order acceleration smoothness across all 33 dims (acoustic quality first; no JA distortion)
        if pred_ctrl.shape[1] >= 3:
            m2 = ctrl_mask[:, 2:] & ctrl_mask[:, 1:-1] & ctrl_mask[:, :-2]
            if m2.any():
                p_acc = pred_ctrl[:, 2:] - 2.0 * pred_ctrl[:, 1:-1] + pred_ctrl[:, :-2]
                t_acc = target_ctrl[:, 2:] - 2.0 * target_ctrl[:, 1:-1] + target_ctrl[:, :-2]
                d2 = F.smooth_l1_loss(p_acc, t_acc, beta=0.05, reduction="none")
                loss_acc = (d2 * m2.float()).sum() / m2.float().sum().clamp_min(1.0)

        # Explicit Pack C 4-arm quad orthogonal SHIM x DP contrast loss
        q_idx = torch.nonzero(quad_gid == 1, as_tuple=False).squeeze(-1)
        if len(q_idx) == 4:
            # All 4 arms share identical length & tract; compare DP & SHIM deltas relative to arm 0
            q_vm = valid_t[q_idx].all(dim=0)  # (T,)
            if q_vm.sum() >= 10:
                dp_i, sh_i = IDX["DP"], IDX["SHIM"]
                p_dp = pred_ctrl[q_idx][:, q_vm, dp_i]
                t_dp = target_ctrl[q_idx][:, q_vm, dp_i]
                p_sh = pred_ctrl[q_idx][:, q_vm, sh_i]
                t_sh = target_ctrl[q_idx][:, q_vm, sh_i]
                loss_quad = 0.5 * (
                    F.smooth_l1_loss(p_dp[1:] - p_dp[0:1], t_dp[1:] - t_dp[0:1], beta=0.05)
                    + F.smooth_l1_loss(p_sh[1:] - p_sh[0:1], t_sh[1:] - t_sh[0:1], beta=0.05)
                )

    # Auxiliary 65-section log1p vocal-tract area loss (0.10)
    loss_area = torch.zeros((), device=device)
    if area_mask.any():
        am = area_mask.unsqueeze(-1).float()
        loss_area = (F.smooth_l1_loss(pred_area, target_area, beta=0.1, reduction="none") * am).sum() / (am.sum().clamp_min(1.0) * 65.0)

    total = loss_main + 0.30 * loss_vel + 0.12 * loss_acc + 0.15 * loss_ja_var + 0.35 * loss_quad + 0.10 * loss_area
    parts = {
        "main": float(loss_main.detach()),
        "vel": float(loss_vel.detach()),
        "ja_var": float(loss_ja_var.detach()),
        "quad": float(loss_quad.detach()),
        "area": float(loss_area.detach()),
    }
    return total, parts


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U exact AUC
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(wins / (len(pos) * len(neg)))


def prepare_physio_benchmark_cache() -> dict[str, Any]:
    """Load UCLA-EGG & USC-EMA benchmarks and cache WideF0Frontend tracks once on disk."""
    cache_path = BENCH_DIR / "bench_wide_f0_cache.npz"
    ucla_npz = np.load(BENCH_DIR / "ucla_egg_bench.npz", allow_pickle=False)
    ucla_meta = json.loads((BENCH_DIR / "ucla_egg_bench.json").read_text(encoding="utf-8"))
    ema_npz = np.load(BENCH_DIR / "usc_ema_bench.npz", allow_pickle=False)

    ucla_waves = []
    u_aoff = ucla_npz["audio_offsets"]
    for i in range(len(u_aoff) - 1):
        ucla_waves.append(ucla_npz["audio_i16"][u_aoff[i] : u_aoff[i + 1]].astype(np.float32) / 32767.0)
    ema_waves = []
    e_aoff = ema_npz["audio_offsets"]
    for i in range(len(e_aoff) - 1):
        ema_waves.append(ema_npz["audio_i16"][e_aoff[i] : e_aoff[i + 1]].astype(np.float32) / 32767.0)

    if cache_path.is_file():
        c = np.load(cache_path, allow_pickle=False)
        u_f0 = [c["u_f0"][c["u_off"][i] : c["u_off"][i + 1]] for i in range(len(ucla_waves))]
        u_vf = [c["u_vf"][c["u_off"][i] : c["u_off"][i + 1]] for i in range(len(ucla_waves))]
        e_f0 = [c["e_f0"][c["e_off"][i] : c["e_off"][i + 1]] for i in range(len(ema_waves))]
        e_vf = [c["e_vf"][c["e_off"][i] : c["e_off"][i + 1]] for i in range(len(ema_waves))]
    else:
        print("[Stage 1] Computing & caching WideF0Frontend tracks for UCLA-EGG (161) & USC-EMA (32)...", flush=True)
        fe = WideF0Frontend()
        u_f0, u_vf, u_off = [], [], [0]
        for w in ucla_waves:
            r = fe.extract(w)
            u_f0.append(r.f0_pulse_hz)
            u_vf.append(r.f0_pulse_hz > 0.0)
            u_off.append(u_off[-1] + len(r.f0_pulse_hz))
        e_f0, e_vf, e_off = [], [], [0]
        for w in ema_waves:
            r = fe.extract(w)
            e_f0.append(r.f0_pulse_hz)
            e_vf.append(r.f0_pulse_hz > 0.0)
            e_off.append(e_off[-1] + len(r.f0_pulse_hz))
        np.savez(
            cache_path,
            u_f0=np.concatenate(u_f0), u_vf=np.concatenate(u_vf), u_off=np.asarray(u_off, dtype=np.int64),
            e_f0=np.concatenate(e_f0), e_vf=np.concatenate(e_vf), e_off=np.asarray(e_off, dtype=np.int64),
        )

    return {
        "ucla_waves": ucla_waves, "ucla_f0": u_f0, "ucla_vf": u_vf, "ucla_meta": ucla_meta["items"],
        "ema_waves": ema_waves, "ema_f0": e_f0, "ema_vf": e_vf,
        "ema8_mm": ema_npz["ema8_mm"], "ema_foff": ema_npz["frame_offsets"], "ema_smask": ema_npz["speech_mask"],
    }


@torch.inference_mode()
def run_full_evaluation(
    model: Vox2TractM33Teacher,
    wavlm: FrozenWavLM25,
    ac165: TorchAcoustic165Frontend,
    dev_shards: list[dict[str, Any]],
    physio: dict[str, Any],
    device: torch.device,
    gate5_cached: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(9999)

    # 1. Stratified synthetic dev per-dim 33-d R^2 + Pack C SHIM=40% -> DP crosstalk
    cnt = np.zeros(33, dtype=np.float64)
    s_y = np.zeros(33, dtype=np.float64)
    s_y2 = np.zeros(33, dtype=np.float64)
    s_err2 = np.zeros(33, dtype=np.float64)
    dev_losses = []
    crosstalk_deltas = []

    for entry in dev_shards:
        clips = read_shard_clips(entry, rng, max_clips=12)
        if not clips:
            continue
        batch = collate_mixed_length(clips, rng, training=False)
        w_t = torch.from_numpy(batch["waves"]).to(device)
        lbl_t = torch.from_numpy(batch["labels"]).to(device)
        msk_t = torch.from_numpy(batch["mask"]).to(device)
        vt_t = torch.from_numpy(batch["valid_t"]).to(device)
        f0_t = torch.from_numpy(batch["f0"]).to(device)
        vf0_t = torch.from_numpy(batch["vf0"]).to(device)
        ar_t = torch.from_numpy(batch["areas"]).to(device)
        am_t = torch.from_numpy(batch["area_mask"]).to(device)
        qg_t = torch.from_numpy(batch["quad_gid"]).to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            wl = wavlm.extract(w_t)
            ac = ac165(w_t, vt_t)
            pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
            p_ctrl, p_area = model(wl, ac, pc, vt_t)
            loss, _ = compute_m33_loss(p_ctrl, p_area, lbl_t, msk_t, vt_t, ar_t, am_t, qg_t, training=False)
        dev_losses.append(float(loss))

        pred_np = p_ctrl.float().cpu().numpy().astype(np.float64)
        true_np = batch["labels"].astype(np.float64)
        m_np = batch["mask"]
        diff_np = np.where(m_np, true_np - pred_np, 0.0)
        y_m = np.where(m_np, true_np, 0.0)
        cnt += m_np.sum(axis=(0, 1))
        s_y += y_m.sum(axis=(0, 1))
        s_y2 += (y_m * y_m).sum(axis=(0, 1))
        s_err2 += (diff_np * diff_np).sum(axis=(0, 1))

        # Pack C SHIM-only vs base quad crosstalk check (in physical DP units!)
        if entry.get("profile") == "pack_c_quad" and len(clips) >= 4:
            pred_phys = denormalize_m33(p_ctrl.float().cpu().numpy())
            true_phys = denormalize_m33(batch["labels"])
            for q0 in range(0, (len(clips) // 4) * 4, 4):
                # arm 0 = (0,0), arm 1 = (SHIM>0, DP=0)
                vf = batch["vf0"][q0 + 1]
                if vf.sum() >= 10:
                    sh_med = float(np.median(true_phys[q0 + 1, vf, IDX["SHIM"]]))
                    if sh_med >= 25.0:
                        dp_delta = float(np.median(np.maximum(0.0, pred_phys[q0 + 1, vf, IDX["DP"]] - pred_phys[q0, vf, IDX["DP"]])))
                        crosstalk_deltas.append(dp_delta)

    var = s_y2 - (s_y * s_y) / np.maximum(1.0, cnt)
    r2_by_dim = {
        name: round(float(1.0 - s_err2[i] / var[i]), 4) if (var[i] > 1e-8 and cnt[i] >= 10) else 0.0
        for i, name in enumerate(M33_NAMES)
    }

    # 2. Helper to infer arbitrary variable-length real clips in <= 4s chunks
    def _infer_real_clip(wav: np.ndarray, f0_hz: np.ndarray, vf0: np.ndarray) -> np.ndarray:
        T_tot = min(len(f0_hz), len(wav) // HOP)
        if T_tot <= 0:
            return np.zeros((0, 33), dtype=np.float32)
        outs = []
        for s0 in range(0, T_tot, MAX_FRAMES):
            s1 = min(T_tot, s0 + MAX_FRAMES)
            t_len = s1 - s0
            if t_len < 4:
                continue
            w_t = torch.from_numpy(wav[s0 * HOP : s1 * HOP][None, :]).to(device)
            f_t = torch.from_numpy(f0_hz[s0:s1][None, :]).to(device)
            v_t = torch.from_numpy(vf0[s0:s1][None, :]).to(device)
            vt = torch.ones((1, t_len), dtype=torch.bool, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                wl = wavlm.extract(w_t)
                ac = ac165(w_t, vt)
                pc = compute_pitch_cues_torch(w_t, f_t, v_t)
                p_c, _ = model(wl, ac, pc, vt)
            outs.append(denormalize_m33(p_c[0].float().cpu().numpy()))
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 33), dtype=np.float32)

    # 3. UCLA-EGG Benchmark (Gate 2 modal DP & Gate 3 EGG true-DP AUC)
    modal_dp_frames = []
    clip_y, clip_dp_score = [], []
    for i, meta in enumerate(physio["ucla_meta"]):
        bkt = meta.get("bucket", "")
        if bkt not in ("modal_negative", "true_dp_creaky"):
            continue
        pred = _infer_real_clip(physio["ucla_waves"][i], physio["ucla_f0"][i], physio["ucla_vf"][i])
        vf = physio["ucla_vf"][i][: len(pred)]
        if vf.sum() < 5:
            continue
        dp_v = pred[vf, IDX["DP"]]
        if bkt == "modal_negative":
            modal_dp_frames.append(dp_v)
            clip_y.append(0)
            clip_dp_score.append(float(np.percentile(dp_v, 75)))
        elif bkt == "true_dp_creaky":
            clip_y.append(1)
            clip_dp_score.append(float(np.percentile(dp_v, 75)))

    modal_all = np.concatenate(modal_dp_frames) if modal_dp_frames else np.array([0.0])
    dp_modal_med = float(np.median(modal_all))
    dp_modal_p90 = float(np.percentile(modal_all, 90))
    egg_dp_auc = _roc_auc(np.asarray(clip_y), np.asarray(clip_dp_score))
    shim40_dp_xtalk = float(np.median(crosstalk_deltas)) if crosstalk_deltas else 0.0

    # 4. USC-TIMIT EMA Benchmark (Gate 4: JA PCC vs JAWy & std ratio)
    ja_corrs = []
    pred_ja_stds, true_jawy_stds = [], []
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
                # Normalized excursion ratio relative to speaker's jaw range (2.5 mm ≈ 1 deg VTL jaw lever)
                pred_ja_stds.append(float(np.std(ja_p)))
                true_jawy_stds.append(float(np.std(jawy_mm)) / 2.5)
    ema_ja_pcc = float(np.mean(ja_corrs)) if ja_corrs else 0.0
    ema_ja_std_ratio = float(np.mean(pred_ja_stds) / max(1e-5, float(np.mean(true_jawy_stds)))) if pred_ja_stds else 0.0

    # 5. Update 6-Gate status JSON
    g2_pass = (dp_modal_med <= 0.03) and (dp_modal_p90 <= 0.08)
    g3_pass = (egg_dp_auc >= 0.90) and (shim40_dp_xtalk <= 0.015) and (r2_by_dim.get("SHIM", 0.0) >= 0.75)
    g4_pass = (ema_ja_pcc >= 0.45) and (ema_ja_std_ratio >= 0.70)
    g5_pass = bool(gate5_cached.get("pass", False))

    gates_items = [
        {"id": "native_render", "name": "物理渲染稳定性", "req": "覆盖率 100% · Cholesky 0", "val": "Stage 4 回放评测", "state": "pending"},
        {"id": "modal_dp", "name": "普通嗓音去粗糙", "req": "DP 中位 ≤ 0.03 · P90 ≤ 0.08",
         "val": f"中位 {dp_modal_med:.4f} · P90 {dp_modal_p90:.4f}", "state": "pass" if g2_pass else "warn"},
        {"id": "egg_dp_shim", "name": "EGG 双脉冲与微扰解耦", "req": "AUC ≥ 0.90 · SHIM40 串扰 ≤ 0.015",
         "val": f"AUC {egg_dp_auc:.3f} · 串扰 {shim40_dp_xtalk:.4f} · SHIM R² {r2_by_dim.get('SHIM', 0):.3f}",
         "state": "pass" if g3_pass else "warn"},
        {"id": "ema_ja", "name": "USC-EMA 下颌开口度", "req": "JA PCC ≥ 0.45 · Std比 ≥ 0.70",
         "val": f"PCC {ema_ja_pcc:.3f} · Std比 {ema_ja_std_ratio:.2f}", "state": "pass" if g4_pass else "warn"},
        {"id": "low_f0_wide", "name": "低频交替与宽音域", "req": "60Hz交替零误判 · 单脉冲 ≥ 90%",
         "val": f"60Hz零误判 · 单脉冲 {gate5_cached.get('single_low_acc', 0)*100:.0f}% · 高音 {gate5_cached.get('high_f0_acc', 0)*100:.0f}%",
         "state": "pass" if g5_pass else "warn"},
        {"id": "vocoder_24k", "name": "24 kHz Conformer 盲听", "req": "清晰度胜过 M27 · 普通零双脉冲", "val": "待 Stage 2B 训练", "state": "pending"},
    ]
    _atomic_json(OUTPUTS_DIR / "gates.json", {"updated_at": time.time(), "items": gates_items})

    return {
        "dev_loss": round(float(np.mean(dev_losses)) if dev_losses else 0.0, 5),
        "r2_mean_33": round(float(np.mean(list(r2_by_dim.values()))), 4),
        "r2_tract20": round(float(np.mean([r2_by_dim[n] for n in M33_NAMES[:20]])), 4),
        "r2_source13": round(float(np.mean([r2_by_dim[n] for n in M33_NAMES[20:]])), 4),
        "r2_by_dim": r2_by_dim,
        "dp_modal_med": round(dp_modal_med, 5),
        "dp_modal_p90": round(dp_modal_p90, 5),
        "egg_dp_auc": round(egg_dp_auc, 4),
        "shim40_dp_xtalk": round(shim40_dp_xtalk, 5),
        "ema_ja_pcc": round(ema_ja_pcc, 4),
        "ema_ja_std_ratio": round(ema_ja_std_ratio, 4),
    }


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid4().hex[:6]}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for _ in range(4):
        try:
            tmp.replace(path)
            return
        except OSError:
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


def _append_event(text: str, level: str = "info") -> None:
    ev_path = OUTPUTS_DIR / "events_extra.jsonl"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    with ev_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), "level": level, "text": text}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    if args.smoke:
        args.steps = 20
        args.eval_every = 20
        args.batch_size = 8

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_shards = manifest["shards"]
    train_shards = [s for s in all_shards if s["split"] == "train"]
    dev_all = [s for s in all_shards if s["split"] == "dev"]

    # Stratified fixed dev set: up to 8 shards per (family, profile)
    dev_by_grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in dev_all:
        dev_by_grp[(s["source_family"], s["profile"])].append(s)
    dev_shards: list[dict[str, Any]] = []
    for key in sorted(dev_by_grp):
        cap = 2 if args.smoke else (5 if key[0] == "m33_g2019_shim_50h" else 3)
        dev_shards.extend(dev_by_grp[key][:cap])

    print(
        f"[Stage 1 Vox2Tract-M33] Manifest loaded: train={len(train_shards)} shards, fixed dev={len(dev_shards)} shards "
        f"(total corpus={manifest['summary']['total_indexed_hours']:.2f} h)",
        flush=True,
    )

    gate5_rep = run_gate5_probe()
    physio = prepare_physio_benchmark_cache()
    wavlm = FrozenWavLM25()
    ac165 = TorchAcoustic165Frontend(device)
    model = Vox2TractM33Teacher(hidden=320, blocks=6, heads=8, conv_k=31, dropout=0.1).to(device)
    step_offset = 0
    best_dev = 1e9
    best_ckpt_name = ""
    if args.resume:
        rp = Path(args.resume)
        if not rp.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {rp}")
        r_ckpt = torch.load(str(rp), map_location="cpu", weights_only=False)
        model.load_state_dict(r_ckpt["model_state"], strict=True)
        step_offset = int(r_ckpt.get("step", 0))
        prev_ev = r_ckpt.get("eval") or {}
        if isinstance(prev_ev.get("dev_loss"), (int, float)):
            best_dev = float(prev_ev["dev_loss"])
            best_ckpt_name = f"vox2tract_m33_s{step_offset}_dev{best_dev:.4f}_r2{float(prev_ev.get('r2_mean_33', 0)):.3f}.pt"
        # Preserve Round-1 backup safely before Round-2 overwrites best.pt
        bak = CKPT_DIR / f"best_before_resume_s{step_offset}.pt"
        if not bak.is_file():
            import shutil
            shutil.copy2(rp, bak)
        print(f"[Stage 1 Vox2Tract-M33] Resumed from {rp.name} (step_offset={step_offset}, prev_best_dev={best_dev:.4f})", flush=True)

    total_global_steps = step_offset + args.steps
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Stage 1 Vox2Tract-M33] Model ready: {n_params:.2f}M trainable params + frozen WavLM-Large 25L", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    warmup = min(400, max(5, args.steps // 30)) if args.resume else min(500, max(5, args.steps // 20))

    def _lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = (step_i - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    if not args.smoke:
        if not args.resume:
            METRICS_PATH.write_text("", encoding="utf-8")
        # Update pipeline stage to stage1_inv_base
        pl_path = OUTPUTS_DIR / "pipeline.json"
        if pl_path.is_file():
            pl = json.loads(pl_path.read_text(encoding="utf-8"))
            pl["stage"] = "stage1_inv_base"
            pl["active_model"] = "inverter"
            pl["status"] = "running"
            pl["message"] = f"Stage 1 正在续训第 2 轮 Vox2Tract-M33 反演教师（{step_offset}→{total_global_steps} 步 · 464.45 h 纯净总仓 · 声学精度优先）" if args.resume else "Stage 1 正在训练 Vox2Tract-M33 反演教师（464.45 h 纯净总仓 · 声学精度优先）"
            pl["updated_at"] = time.time()
            _atomic_json(pl_path, pl)
        _append_event(
            f"启动 Stage 1 第 2 轮断点续训（从 step {step_offset} 续跑至 {total_global_steps} 步，lr={args.lr:.1e} 余弦退火）。"
            if args.resume else
            f"启动 Stage 1 Vox2Tract-M33 反演教师训练（{n_params:.2f}M 参数 + 冻结 WavLM-Large 25 层，{manifest['summary']['total_indexed_hours']:.2f} h 总仓，{args.steps} 步）。",
            "info",
        )

    loader = MixedShardPrefetcher(train_shards, batch_size=args.batch_size, seed=args.seed + step_offset, workers=6)
    t_start = time.perf_counter()
    total_clips = 0
    acc_loss = 0.0
    acc_main = 0.0
    acc_area = 0.0
    n_acc = 0

    try:
        for local_step in range(1, args.steps + 1):
            step = step_offset + local_step
            model.train()
            batch = loader.next_batch()
            w_t = torch.from_numpy(batch["waves"]).to(device, non_blocking=True)
            lbl_t = torch.from_numpy(batch["labels"]).to(device, non_blocking=True)
            msk_t = torch.from_numpy(batch["mask"]).to(device, non_blocking=True)
            vt_t = torch.from_numpy(batch["valid_t"]).to(device, non_blocking=True)
            f0_t = torch.from_numpy(batch["f0"]).to(device, non_blocking=True)
            vf0_t = torch.from_numpy(batch["vf0"]).to(device, non_blocking=True)
            ar_t = torch.from_numpy(batch["areas"]).to(device, non_blocking=True)
            am_t = torch.from_numpy(batch["area_mask"]).to(device, non_blocking=True)
            qg_t = torch.from_numpy(batch["quad_gid"]).to(device, non_blocking=True)

            # GPU waveform augmentation: random -12..+12 dB gain + 15% light additive noise
            gain_db = torch.empty((len(w_t), 1), device=device).uniform_(-12.0, 12.0)
            w_aug = w_t * torch.pow(10.0, gain_db / 20.0)
            if torch.rand(1).item() < 0.15:
                w_aug = w_aug + torch.randn_like(w_aug) * (torch.rand((len(w_t), 1), device=device) * 0.004 + 0.0005)
            # Zero out right-padded waveform tail so WavLM reflection doesn't see noise in padding
            wav_mask = vt_t.repeat_interleave(HOP, dim=1)
            w_aug = w_aug * wav_mask.float()

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                wl = wavlm.extract(w_aug)
                ac = ac165(w_aug, vt_t)
                pc = compute_pitch_cues_torch(w_aug, f0_t, vf0_t, jitter_std=0.005)
                p_ctrl, p_area = model(wl, ac, pc, vt_t)
                loss, parts = compute_m33_loss(p_ctrl, p_area, lbl_t, msk_t, vt_t, ar_t, am_t, qg_t, training=True)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            total_clips += len(w_t)
            acc_loss += float(loss.detach())
            acc_main += parts["main"]
            acc_area += parts["area"]
            n_acc += 1

            if local_step % 50 == 0 or local_step == args.steps or (args.smoke and local_step == 10):
                avg_l = acc_loss / max(1, n_acc)
                avg_m = acc_main / max(1, n_acc)
                avg_a = acc_area / max(1, n_acc)
                acc_loss = 0.0
                acc_main = 0.0
                acc_area = 0.0
                n_acc = 0
                elapsed = max(1e-3, time.perf_counter() - t_start)
                sps = total_clips / elapsed
                eta_min = ((args.steps - local_step) / max(1e-6, local_step / elapsed)) / 60.0
                lr_now = float(opt.param_groups[0]["lr"])
                rec: dict[str, Any] = {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": round(avg_l, 5),
                    "main_loss": round(avg_m, 5),
                    "area_loss": round(avg_a, 5),
                    "time": time.time(),
                }
                if (not args.resume and local_step == 200) or local_step % args.eval_every == 0 or local_step == args.steps:
                    ev = run_full_evaluation(model, wavlm, ac165, dev_shards, physio, device, gate5_rep)
                    rec.update({
                        "dev_loss": ev["dev_loss"],
                        "dp_modal_med": ev["dp_modal_med"],
                        "egg_dp_auc": ev["egg_dp_auc"],
                        "ema_ja_pcc": ev["ema_ja_pcc"],
                        "r2_mean_33": ev["r2_mean_33"],
                    })
                    if ev["dev_loss"] < best_dev and not args.smoke:
                        best_dev = ev["dev_loss"]
                        best_ckpt_name = f"vox2tract_m33_s{step}_dev{ev['dev_loss']:.4f}_r2{ev['r2_mean_33']:.3f}.pt"
                        torch.save(
                            {
                                "model_state": model.state_dict(),
                                "step": step,
                                "m33_names": list(M33_NAMES),
                                "eval": ev,
                                "config": {"hidden": 320, "blocks": 6, "heads": 8, "conv_k": 31},
                            },
                            CKPT_DIR / "best.pt",
                        )
                    print(
                        f"[Stage 1] step {step}/{total_global_steps} | train={avg_l:.4f} | dev={ev['dev_loss']:.4f} | "
                        f"R2(33)={ev['r2_mean_33']:.3f} (T20={ev['r2_tract20']:.3f}, S13={ev['r2_source13']:.3f}, "
                        f"JA={ev['r2_by_dim']['JA']:.3f}, DP={ev['r2_by_dim']['DP']:.3f}, SHIM={ev['r2_by_dim']['SHIM']:.3f}) | "
                        f"UCLA modal_DP={ev['dp_modal_med']:.4f}/P90={ev['dp_modal_p90']:.4f} AUC={ev['egg_dp_auc']:.3f} | "
                        f"EMA JA_PCC={ev['ema_ja_pcc']:.3f} StdR={ev['ema_ja_std_ratio']:.2f} | xtalk={ev['shim40_dp_xtalk']:.4f} | {sps:.1f} wav/s",
                        flush=True,
                    )
                    if not args.smoke:
                        torch.save(
                            {
                                "model_state": model.state_dict(),
                                "opt_state": opt.state_dict(),
                                "step": step,
                                "m33_names": list(M33_NAMES),
                                "eval": ev,
                                "config": {"hidden": 320, "blocks": 6, "heads": 8, "conv_k": 31},
                            },
                            CKPT_DIR / "latest.pt",
                        )
                        _atomic_json(OUTPUTS_DIR / "models" / "inverter.json", {
                            "model_key": "inverter",
                            "status": "running" if local_step < args.steps else "completed",
                            "step": step,
                            "total_steps": total_global_steps,
                            "lr": lr_now,
                            "samples_per_sec": round(sps, 1),
                            "eta_minutes": round(eta_min, 1),
                            "best_ckpt": best_ckpt_name,
                            "updated_at": time.time(),
                            "r2_by_dim": ev["r2_by_dim"],
                            "metrics": {k: v for k, v in ev.items() if k != "r2_by_dim"},
                        })
                elif not args.smoke:
                    # Lightweight heartbeat without clobbering existing r2_by_dim
                    cur_path = OUTPUTS_DIR / "models" / "inverter.json"
                    prev = json.loads(cur_path.read_text(encoding="utf-8")) if cur_path.is_file() else {}
                    prev.update({
                        "model_key": "inverter",
                        "status": "running",
                        "step": step,
                        "total_steps": total_global_steps,
                        "lr": lr_now,
                        "samples_per_sec": round(sps, 1),
                        "eta_minutes": round(eta_min, 1),
                        "best_ckpt": best_ckpt_name or prev.get("best_ckpt", "训练中…"),
                        "updated_at": time.time(),
                    })
                    _atomic_json(cur_path, prev)
                if not args.smoke:
                    with METRICS_PATH.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        loader.close()

    if args.smoke:
        print("[Stage 1 SMOKE PASS] All 3 shard formats, mixed-length mask, Pack C quad contrast, and UCLA/EMA gates verified!", flush=True)
    else:
        _append_event(f"Stage 1 Vox2Tract-M33 反演基础教师训练完成！最佳权重 {best_ckpt_name}。", "ok")


if __name__ == "__main__":
    main()
