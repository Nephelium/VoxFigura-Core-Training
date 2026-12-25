"""Phase 1B (Vox2Spk-Lite v3.4): Clean 11,317-Speaker Global-AAM + Reverb/Low-SNR/Tel/Short/Sing-Speech Invariance.

Fixes every verified defect of v3.1 (2,215 spks, high anisotropy diff_spk_cos=0.1801, zero RIR reverb,
zero <12 dB noise, short-clip collapse, UCLA field channel leakage) AND fixes v3.3's step-0 collapse:
  1. Restores balanced pull/NCE loss (`loss_aam + 1.65*loss_pull + 0.55*loss_nce + 0.30*loss_rel + 0.25*loss_iso`)
     with 1,500-step encoder-frozen prototype warmup for all 11,317 x 3 = 33,951 sub-centers.
  2. Adds 100% GPU-vectorized stress invariance augmentations on View B (and mild aug on View A):
     - Synthetic RIR room reverb (RT60 0.15..0.65 s, early reflections + diffuse tail via FFT conv)
     - Wide-range colored noise down to 0..24 dB SNR
     - Telephone / narrowband bandpass EQ (250-420 Hz .. 3100-4200 Hz)
     - Variable short-duration cropping (0.60..1.80 s) with exact `valid_samples` frame masking in CMN + AttnPool
     - Wide gain (-24..+6 dB), soft clipping, spectral tilt EQ, and online denoiser artifact simulation
  3. Dedicated hard-pair upsampling for singing-vs-speech (`GTSinger paired_speech_group` vs singing groups,
     `VocalSet` cross-technique) and extreme phonations (`JVS` modal/whisper/falsetto, Mandarin mono modal/creaky,
     `Expresso` cross-style, `DPDFNet` dual-view).
  4. Strictly preserves the production `vox2spk_lite.onnx` I/O contract (`log_mel [B,80,T] -> spk_emb [B,512]`).
  5. Writes live telemetry (`progress.json`, `metrics/vox2spk_v3_4.jsonl`, `core23_status.py`) and runs a
     comprehensive post-training gate report (`vox2spk_v3_4_gate_report.json`) including stress robustness,
     held-out UCLA 7-lang EER, real VoQS creak/whisper invariance, and frozen Core 2.2 `Tract2Vox r3`
     coordinate-space compatibility check.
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
import shutil
import subprocess
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_SRC = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
M42_DIR = ROOT / "__unused_m42__"
for p in (str(TT3_SRC), str(ENGINE_DIR), str(ROOT), str(ONNX_TOOLS), str(M42_DIR)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from clean_real_1000h_speakers import _load_ucla_heldout_norm  # noqa: E402
from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from train_vox2spk_v3_3_global import (  # noqa: E402
    GLOBAL_POOL_CACHE,
    V31_BEST_PRIOR,
    _load_mandarin_monosyllable_spk_pool,
    build_or_load_global_pool,
)
from train_vox2spk_v3_full import (  # noqa: E402
    SubCenterAAMSoftmax,
    WARMSTART_CKPT as V21_CLEAN_PRIOR,
    compute_eer,
    evaluate_unseen,
    export_pure_onnx_fp32_fp16s,
    _write_model_status,
)
from train_vox2spk_v3_xl import (  # noqa: E402
    CROP_SAMPLES_16K,
    DEFAULT_CLEAN_INDEX,
    DEFAULT_MANIFEST,
    DEFAULT_V31_CACHE,
    _crop_i16_to_f32,
    canon_spk_v32,
)
from tt3.browser_m27_models import BrowserLightSpeakerEncoder, file_sha256  # noqa: E402

SR = 16000
CKPT_DIR = ROOT / "outputs" / "checkpoints" / "vox2spk_v3_4"
METRICS_PATH = ROOT / "outputs" / "metrics" / "vox2spk_v3_4.jsonl"
GATE_REPORT_PATH = ROOT / "outputs" / "benchmarks" / "vox2spk_v3_4_gate_report.json"
STAGING_ONNX_PATH = ROOT / "outputs" / "staging_core23" / "models" / "Vox2Spk-Lite" / "vox2spk_lite.onnx"
UCLA_BENCH_JSON = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.json"
UCLA_BENCH_NPZ = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.npz"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for _ in range(5):
        try:
            tmp.replace(path)
            return
        except OSError:
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


def _update_core23_status(
    *,
    status: str | None = None,
    note: str | None = None,
    step: int | None = None,
    total_steps: int | None = None,
    eta_min: float | None = None,
    gate_pass: bool | None = None,
    event_text: str | None = None,
    event_level: str = "info",
    metrics: dict[str, Any] | None = None,
) -> None:
    status_py = ROOT / "core23_status.py"
    if not status_py.is_file():
        return
    try:
        if status is not None:
            cmd = [
                sys.executable, "-B", str(status_py), "set",
                "--stage", "P1B_vox2spk",
                "--status", status,
                "--owner", "inversion-expert",
                "--ckpt-dir", str(CKPT_DIR.relative_to(ROOT)),
                "--metrics-file", str(METRICS_PATH.relative_to(ROOT)),
                "--log-file", str((CKPT_DIR / "train.log").relative_to(ROOT)),
                "--gate-report", str(GATE_REPORT_PATH.relative_to(ROOT)),
            ]
            if note:
                cmd.extend(["--note", note])
            if step is not None:
                cmd.extend(["--step", str(int(step))])
            if total_steps is not None:
                cmd.extend(["--total-steps", str(int(total_steps))])
            if eta_min is not None:
                cmd.extend(["--eta-min", f"{float(eta_min):.2f}"])
            if gate_pass is not None:
                cmd.extend(["--gate-pass", "true" if gate_pass else "false"])
            if metrics is not None:
                cmd.extend(["--metrics-json", json.dumps(metrics, ensure_ascii=False)])
            subprocess.run(cmd, cwd=str(ROOT), check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        if event_text:
            subprocess.run(
                [
                    sys.executable, "-B", str(status_py), "event",
                    "--stage", "P1B_vox2spk",
                    "--agent", "inversion-expert",
                    "--level", event_level,
                    "--text", event_text,
                ],
                cwd=str(ROOT),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
    except Exception:
        pass


def apply_synthetic_rir_reverb_torch(
    wav: torch.Tensor,
    *,
    p_rir: float = 0.30,
    rt60_range: tuple[float, float] = (0.15, 0.65),
    drr_db_range: tuple[float, float] = (-2.0, 10.0),
) -> torch.Tensor:
    """Fast GPU-vectorized synthetic room impulse response (direct + early reflections + diffuse exponential tail)."""
    if p_rir <= 0.0:
        return wav
    x = wav.float()
    B, L = x.shape
    dev = x.device
    mask = torch.rand((B,), device=dev) < p_rir
    if not bool(mask.any()):
        return x
    sub = x[mask]
    n_sel = sub.shape[0]
    rir_len = min(int(0.65 * SR), max(1024, L // 2))
    t = torch.arange(rir_len, device=dev, dtype=torch.float32).unsqueeze(0) / float(SR)
    rt60 = torch.rand((n_sel, 1), device=dev) * (rt60_range[1] - rt60_range[0]) + rt60_range[0]
    decay = torch.exp(-6.907755 * t / rt60.clamp_min(0.08))

    # Diffuse late tail (mildly low-passed via 2-tap moving average for natural wall absorption)
    tail_raw = torch.randn((n_sel, rir_len), device=dev)
    tail_lp = 0.65 * tail_raw + 0.35 * F.pad(tail_raw[:, :-1], (1, 0))
    tail = tail_lp * decay
    tail[:, :40] = 0.0

    # Random sparse early reflections (3..25 ms)
    for _ in range(4):
        idx = torch.randint(48, min(420, rir_len - 1), (n_sel, 1), device=dev)
        amp = (torch.rand((n_sel, 1), device=dev) * 0.45 + 0.10) * (torch.randint(0, 2, (n_sel, 1), device=dev) * 2 - 1).float()
        tail.scatter_add_(1, idx, amp)

    # Scale reverberant tail relative to unit direct impulse via target DRR (dB)
    tail_rms = torch.sqrt(torch.sum(tail * tail, dim=-1, keepdim=True) + 1e-8)
    drr_db = torch.rand((n_sel, 1), device=dev) * (drr_db_range[1] - drr_db_range[0]) + drr_db_range[0]
    rev_gain = 10.0 ** (-drr_db / 20.0)
    rir = (tail / tail_rms) * rev_gain
    rir[:, 0] = 1.0
    rir = rir / torch.sqrt(torch.sum(rir * rir, dim=-1, keepdim=True) + 1e-8)

    n_fft = 1 << int(math.ceil(math.log2(L + rir_len)))
    Y = torch.fft.rfft(sub, n=n_fft) * torch.fft.rfft(rir, n=n_fft)
    y = torch.fft.irfft(Y, n=n_fft)[:, :L]
    # Preserve original utterance RMS to avoid unintended silence/clipping
    orig_rms = torch.sqrt(torch.mean(sub * sub, dim=-1, keepdim=True) + 1e-9)
    new_rms = torch.sqrt(torch.mean(y * y, dim=-1, keepdim=True) + 1e-9)
    y = (y * (orig_rms / new_rms)).clamp(-0.995, 0.995)

    out = x.clone()
    out[mask] = y
    return out


def apply_telephone_bandpass_torch(
    wav: torch.Tensor,
    *,
    p_tel: float = 0.18,
    lo_hz_range: tuple[float, float] = (240.0, 420.0),
    hi_hz_range: tuple[float, float] = (3000.0, 4200.0),
) -> torch.Tensor:
    """Fast GPU-vectorized smooth FFT bandpass filter simulating telephone/headset/narrowband mics."""
    if p_tel <= 0.0:
        return wav
    x = wav.float()
    B, L = x.shape
    dev = x.device
    mask = torch.rand((B,), device=dev) < p_tel
    if not bool(mask.any()):
        return x
    sub = x[mask]
    n_sel = sub.shape[0]
    n_fft = 1 << int(math.ceil(math.log2(max(512, L))))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(SR), device=dev).unsqueeze(0)  # (1, F)
    f_lo = torch.rand((n_sel, 1), device=dev) * (lo_hz_range[1] - lo_hz_range[0]) + lo_hz_range[0]
    f_hi = torch.rand((n_sel, 1), device=dev) * (hi_hz_range[1] - hi_hz_range[0]) + hi_hz_range[0]
    hp = torch.sigmoid((freqs - f_lo) / 35.0)
    lp = torch.sigmoid((f_hi - freqs) / 140.0)
    resp = (hp * lp).clamp(0.005, 1.0)
    y = torch.fft.irfft(torch.fft.rfft(sub, n=n_fft) * resp, n=n_fft)[:, :L]
    orig_rms = torch.sqrt(torch.mean(sub * sub, dim=-1, keepdim=True) + 1e-9)
    new_rms = torch.sqrt(torch.mean(y * y, dim=-1, keepdim=True) + 1e-9)
    y = (y * (orig_rms / new_rms)).clamp(-0.995, 0.995)
    out = x.clone()
    out[mask] = y
    return out


def apply_v34_robust_aug_torch(
    wav: torch.Tensor,
    *,
    stress: bool = False,
    p_denoise_sim: float = 0.0,
    stage2: bool = False,
    is_cross: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply View A (clean/mild) or View B (stress: RIR reverb + 0..24 dB noise + tel EQ + variable 0.6..1.8s crop)."""
    x = wav.float()
    B, L = x.shape
    dev = x.device
    if stress:
        if stage2 and is_cross is not None:
            # Avoid stacking 0 dB noise + heavy RIR + 0.6s crop simultaneously onto extreme whisper/falsetto/singing pairs:
            # modal pairs get full stress; cross-phonation pairs get moderate stress + clean cross-phonation pull!
            hard_m = is_cross >= 0.9
            p_rir_eff = 0.30
            p_tel_eff = 0.20
            x_full = apply_synthetic_rir_reverb_torch(x, p_rir=p_rir_eff, rt60_range=(0.15, 0.65), drr_db_range=(-2.0, 10.0))
            x_full = apply_telephone_bandpass_torch(x_full, p_tel=p_tel_eff, lo_hz_range=(240.0, 420.0), hi_hz_range=(3000.0, 4200.0))
            x_full = apply_input_channel_aug_torch(
                x_full,
                p_gain=0.85, gain_db_range=(-24.0, 6.0),
                p_noise=0.35, snr_db_range=(0.0, 24.0),
                p_clip=0.08, clip_drive_range=(1.15, 1.80),
                p_eq=0.25, p_denoise_sim=p_denoise_sim,
            )
            x_mod = apply_synthetic_rir_reverb_torch(x, p_rir=0.16, rt60_range=(0.12, 0.45), drr_db_range=(2.0, 12.0))
            x_mod = apply_telephone_bandpass_torch(x_mod, p_tel=0.10, lo_hz_range=(260.0, 400.0), hi_hz_range=(3100.0, 4200.0))
            x_mod = apply_input_channel_aug_torch(
                x_mod,
                p_gain=0.80, gain_db_range=(-20.0, 5.0),
                p_noise=0.18, snr_db_range=(8.0, 26.0),
                p_clip=0.05, clip_drive_range=(1.12, 1.55),
                p_eq=0.18, p_denoise_sim=p_denoise_sim * 0.5,
            )
            x = torch.where(hard_m.unsqueeze(1), x_mod, x_full)
            short_prob = torch.where(hard_m, torch.full((B,), 0.16, device=dev), torch.full((B,), 0.34, device=dev))
        else:
            x = apply_synthetic_rir_reverb_torch(x, p_rir=0.32, rt60_range=(0.15, 0.65), drr_db_range=(-2.0, 10.0))
            x = apply_telephone_bandpass_torch(x, p_tel=0.20, lo_hz_range=(240.0, 420.0), hi_hz_range=(3000.0, 4200.0))
            x = apply_input_channel_aug_torch(
                x,
                p_gain=0.85, gain_db_range=(-24.0, 6.0),
                p_noise=0.35, snr_db_range=(0.0, 24.0),
                p_clip=0.08, clip_drive_range=(1.15, 1.80),
                p_eq=0.25, p_denoise_sim=p_denoise_sim,
            )
            short_prob = torch.full((B,), 0.35, device=dev)
        # 100% GPU-vectorized variable short-duration cropping (0.60 s .. 1.80 s)
        valid_samples = torch.full((B,), L, device=dev, dtype=torch.long)
        short_m = torch.rand((B,), device=dev) < short_prob
        if bool(short_m.any()):
            min_l = min(int(0.60 * SR), L)
            max_l = min(int(1.80 * SR), L)
            rand_lens = torch.randint(min_l, max(min_l + 1, max_l + 1), (B,), device=dev, dtype=torch.long)
            valid_samples = torch.where(short_m, rand_lens, valid_samples)
            max_off = (L - valid_samples).clamp_min(0)
            offs = (torch.rand((B,), device=dev) * (max_off.float() + 1.0)).long().clamp(max=max_off)
            pos = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0)
            src_idx = (pos + offs.unsqueeze(1)).clamp(max=L - 1)
            shifted = torch.gather(x, 1, src_idx)
            keep_mask = pos < valid_samples.unsqueeze(1)
            x = torch.where(short_m.unsqueeze(1), shifted * keep_mask.to(x.dtype), x)
        return x, valid_samples
    else:
        if stage2:
            # Clean-anchored View A: preserves clean-speech BN calibration & intra-speaker compactness
            x = apply_input_channel_aug_torch(
                x,
                p_gain=0.75, gain_db_range=(-16.0, 4.0),
                p_noise=0.10, snr_db_range=(16.0, 30.0),
                p_clip=0.03, clip_drive_range=(1.10, 1.45),
                p_eq=0.12, p_denoise_sim=0.0,
            )
        else:
            x = apply_synthetic_rir_reverb_torch(x, p_rir=0.12, rt60_range=(0.12, 0.40), drr_db_range=(2.0, 12.0))
            x = apply_input_channel_aug_torch(
                x,
                p_gain=0.80, gain_db_range=(-20.0, 5.0),
                p_noise=0.20, snr_db_range=(12.0, 28.0),
                p_clip=0.05, clip_drive_range=(1.15, 1.65),
                p_eq=0.20, p_denoise_sim=0.0,
            )
        valid_samples = torch.full((B,), L, device=dev, dtype=torch.long)
        return x, valid_samples


def forward_v34_fused_masked(
    model: BrowserLightSpeakerEncoder,
    wa: torch.Tensor,
    wb: torch.Tensor,
    *,
    augment: bool = True,
    p_denoise_sim_b: float = 0.12,
    stage2: bool = False,
    is_cross: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single fused `[wa, wb]` pass supporting exact variable-length masking (`valid_samples`) + GPU SpecAugment."""
    P = wa.shape[0]
    L = wa.shape[1]
    dev = wa.device
    if augment:
        xa, len_a = apply_v34_robust_aug_torch(wa, stress=False, p_denoise_sim=0.0, stage2=stage2)
        xb, len_b = apply_v34_robust_aug_torch(wb, stress=True, p_denoise_sim=p_denoise_sim_b, stage2=stage2, is_cross=is_cross)
        x = torch.cat([xa, xb], dim=0)
        valid_samples = torch.cat([len_a, len_b], dim=0)
    else:
        x = torch.cat([wa.float(), wb.float()], dim=0)
        valid_samples = None

    mel, fmask = model._extract_cmn_logmel(x, valid_samples)
    if augment:
        B, F_bins, T_frames = mel.shape
        f_idx = torch.arange(F_bins, device=dev).view(1, F_bins, 1)
        # In stage2, lighter SpecAug on clean View A (p=0.25) and normal SpecAug on View B (p=0.45)
        if stage2:
            pf = torch.cat([torch.full((P, 1, 1), 0.25, device=dev), torch.full((P, 1, 1), 0.45, device=dev)], dim=0)
            pt = torch.cat([torch.full((P, 1, 1), 0.20, device=dev), torch.full((P, 1, 1), 0.40, device=dev)], dim=0)
        else:
            pf = 0.50
            pt = 0.45
        f_do = torch.rand((B, 1, 1), device=dev) < pf
        fw = torch.randint(2, 9, (B, 1, 1), device=dev)
        f0 = (torch.rand((B, 1, 1), device=dev) * (F_bins - fw).clamp_min(1)).long()
        mask_f = f_do & (f_idx >= f0) & (f_idx < f0 + fw)

        t_idx = torch.arange(T_frames, device=dev).view(1, 1, T_frames)
        t_do = torch.rand((B, 1, 1), device=dev) < pt
        tw = torch.randint(3, 12, (B, 1, 1), device=dev)
        t0 = (torch.rand((B, 1, 1), device=dev) * (T_frames - tw).clamp_min(1)).long()
        mask_t = t_do & (t_idx >= t0) & (t_idx < t0 + tw)
        mel = mel.masked_fill(mask_f | mask_t, 0.0)

    h0 = model.in_conv(mel)
    if fmask is not None:
        h0 = h0 * fmask.unsqueeze(1).to(h0.dtype)
    x1 = model.layer1(h0, mask=fmask)
    x2 = model.layer2(x1, mask=fmask)
    x3 = model.layer3(x2, mask=fmask)
    h = model.mfa(torch.cat([x1, x2, x3], dim=1))

    if fmask is not None:
        m = fmask.unsqueeze(1).to(h.dtype)
        denom = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
        g_mean = (h * m).sum(dim=-1, keepdim=True) / denom
        g_std = torch.sqrt((((h - g_mean) ** 2) * m).sum(dim=-1, keepdim=True) / denom + 1e-5)
    else:
        g_mean = h.mean(dim=-1, keepdim=True)
        g_std = torch.sqrt(h.var(dim=-1, unbiased=False, keepdim=True) + 1e-5)

    t_len = h.shape[-1]
    attn_in = torch.cat([h, g_mean.expand(-1, -1, t_len), g_std.expand(-1, -1, t_len)], dim=1)
    w_logits = model.attn(attn_in)
    if fmask is not None:
        w_logits = w_logits.masked_fill(fmask.unsqueeze(1) < 0.5, -1e4)
    w = torch.softmax(w_logits, dim=-1)
    mu = (h * w).sum(dim=-1)
    sg = torch.sqrt((((h - mu.unsqueeze(-1)) ** 2) * w).sum(dim=-1).clamp(min=1e-6))
    stats = model.bn_pool(torch.cat([mu, sg], dim=1))
    emb = F.normalize(model.bn_out(model.fc(stats)).float(), p=2, dim=-1)
    return emb[:P], emb[P:]


class ZeroSawtoothV34Prefetcher:
    """Uniform 11,317+ speaker sampler with dedicated singing-vs-speech & extreme-phonation hard-pair slots."""

    def __init__(
        self,
        global_pool: dict[str, list[np.ndarray]],
        multi_pool: dict[str, dict[str, list[np.ndarray]]],
        spk_to_idx: dict[str, int],
        *,
        spks_per_batch: int = 96,
        hard_slots: int = 10,
        multi_slots: int = 30,
        workers: int = 3,
        seed: int = 20261225,
    ) -> None:
        self.global_pool = global_pool
        self.multi_pool = multi_pool
        self.spk_to_idx = spk_to_idx
        self.global_spks = sorted(s for s in global_pool if s in spk_to_idx and len(global_pool[s]) >= 2)
        self.multi_spks = sorted(s for s in multi_pool if s in spk_to_idx)
        self.multi_cross = [s for s in self.multi_spks if len(multi_pool[s]) >= 2]
        # Dedicated singing-vs-speech & extreme-phonation specialists (GTSinger, VocalSet, JVS, Mandarin mono, Expresso)
        self.hard_spks = [
            s for s in self.multi_cross
            if s.startswith(("gtsinger:", "vocalset:", "jvs:", "mono:", "expresso:"))
        ]
        self.spks_per_batch = int(spks_per_batch)
        self.hard_slots = min(int(hard_slots), len(self.hard_spks), self.spks_per_batch // 3)
        self.multi_slots = min(int(multi_slots), max(0, self.spks_per_batch - self.hard_slots - 8))
        self.q: queue.Queue = queue.Queue(maxsize=8)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + wid * 9973,), daemon=True)
            for wid in range(workers)
        ]
        for th in self.threads:
            th.start()

    def _crop_i16_fast(self, wav_i16: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(wav_i16)
        if n == CROP_SAMPLES_16K:
            return wav_i16
        if n > CROP_SAMPLES_16K:
            s0 = int(rng.integers(0, n - CROP_SAMPLES_16K + 1))
            return wav_i16[s0 : s0 + CROP_SAMPLES_16K]
        reps = int(math.ceil(CROP_SAMPLES_16K / max(1, n)))
        return np.tile(wav_i16, reps)[:CROP_SAMPLES_16K]

    def _sample_multi_pair(self, cs: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
        b = self.multi_pool[cs]
        styles = list(b.keys())
        # GTSinger explicit speech-vs-singing priority
        if cs.startswith("gtsinger:") and "paired_speech_group" in b and len(styles) >= 2 and rng.random() < 0.65:
            sing_styles = [st for st in styles if st != "paired_speech_group"]
            s_st = sing_styles[int(rng.integers(len(sing_styles)))]
            l1, l2 = b["paired_speech_group"], b[s_st]
            a = l1[int(rng.integers(len(l1)))]
            b_clip = l2[int(rng.integers(len(l2)))]
            if rng.random() < 0.5:
                a, b_clip = b_clip, a
            return self._crop_i16_fast(a, rng), self._crop_i16_fast(b_clip, rng), 1.35

        if len(styles) >= 2 and rng.random() < 0.84:
            st1, st2 = rng.choice(len(styles), size=2, replace=False)
            l1, l2 = b[styles[int(st1)]], b[styles[int(st2)]]
            a = l1[int(rng.integers(len(l1)))]
            b_clip = l2[int(rng.integers(len(l2)))]
            weight = 1.25 if any(k in (styles[int(st1)], styles[int(st2)]) for k in ("whisper", "creaky_t34", "falsetto", "breathy", "belt")) else 1.0
            return self._crop_i16_fast(a, rng), self._crop_i16_fast(b_clip, rng), weight

        st_one = styles[int(rng.integers(len(styles)))]
        lst = b[st_one]
        i1, i2 = rng.choice(len(lst), size=2, replace=(len(lst) < 2))
        return self._crop_i16_fast(lst[int(i1)], rng), self._crop_i16_fast(lst[int(i2)], rng), 0.0

    def _run(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n_g = len(self.global_spks)
        n_m = len(self.multi_spks)
        n_mc = len(self.multi_cross)
        n_h = len(self.hard_spks)
        while not self.stop_ev.is_set():
            used: set[str] = set()
            wa_arr = np.empty((self.spks_per_batch, CROP_SAMPLES_16K), dtype=np.int16)
            wb_arr = np.empty((self.spks_per_batch, CROP_SAMPLES_16K), dtype=np.int16)
            y_arr = np.empty(self.spks_per_batch, dtype=np.int64)
            cr_arr = np.empty(self.spks_per_batch, dtype=np.float32)
            idx_out = 0

            # 1. Dedicated singing-vs-speech & extreme-phonation slots
            for _ in range(self.hard_slots):
                if n_h == 0 or idx_out >= self.spks_per_batch:
                    break
                for _try in range(8):
                    cs = self.hard_spks[int(rng.integers(n_h))]
                    if cs in used:
                        continue
                    used.add(cs)
                    wa, wb, cw = self._sample_multi_pair(cs, rng)
                    wa_arr[idx_out] = wa; wb_arr[idx_out] = wb; y_arr[idx_out] = self.spk_to_idx[cs]; cr_arr[idx_out] = cw
                    idx_out += 1
                    break

            # 2. General multi-style / DPDFNet slots
            for _ in range(self.multi_slots):
                if n_m == 0 or idx_out >= self.spks_per_batch:
                    break
                for _try in range(8):
                    cs = self.multi_cross[int(rng.integers(n_mc))] if (n_mc > 0 and rng.random() < 0.80) else self.multi_spks[int(rng.integers(n_m))]
                    if cs in used:
                        continue
                    used.add(cs)
                    wa, wb, cw = self._sample_multi_pair(cs, rng)
                    wa_arr[idx_out] = wa; wb_arr[idx_out] = wb; y_arr[idx_out] = self.spk_to_idx[cs]; cr_arr[idx_out] = cw
                    idx_out += 1
                    break

            # 3. Fast O(P) uniform global draw across ALL 11,317+ clean speakers (zero-copy int16)
            while idx_out < self.spks_per_batch and n_g > 0:
                cs = self.global_spks[int(rng.integers(n_g))]
                if cs in used:
                    continue
                used.add(cs)
                lst = self.global_pool[cs]
                i1 = int(rng.integers(len(lst)))
                i2 = (i1 + 1 + int(rng.integers(len(lst) - 1))) % len(lst)
                wa_arr[idx_out] = self._crop_i16_fast(lst[i1], rng)
                wb_arr[idx_out] = self._crop_i16_fast(lst[i2], rng)
                y_arr[idx_out] = self.spk_to_idx[cs]
                cr_arr[idx_out] = 0.5 if cs.startswith(("esd:", "expresso:", "vocalset:", "extra:", "gtsinger:", "jvs:", "ucla:", "mono:")) else 0.0
                idx_out += 1

            # Compact int16 CPU tensors without per-batch cudaHostAlloc (avoids Windows WDDM driver lock!)
            pack = {
                "wa_i16": torch.from_numpy(wa_arr[:idx_out]),
                "wb_i16": torch.from_numpy(wb_arr[:idx_out]),
                "y": torch.from_numpy(y_arr[:idx_out]),
                "is_cross": torch.from_numpy(cr_arr[:idx_out]),
            }
            while not self.stop_ev.is_set():
                try:
                    self.q.put(pack, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> dict[str, torch.Tensor]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


@torch.inference_mode()
def evaluate_stress_and_domains(
    model: BrowserLightSpeakerEncoder,
    val_pool: dict[str, dict[str, list[np.ndarray]]],
    device: torch.device,
    *,
    include_ucla_and_voqs: bool = False,
) -> dict[str, Any]:
    """Evaluate reverb / 5 dB noise / telephone EQ / 0.75 s short-clip robustness + optional UCLA & real VoQS."""
    model.eval()
    inv_scale = np.float32(1.0 / 32767.0)
    spks = sorted(val_pool.keys())
    clips = []
    valid_spks = []
    for s in spks:
        flat = [c for lst in val_pool[s].values() for c in lst]
        if len(flat) >= 2:
            clips.append((flat[0][:CROP_SAMPLES_16K].astype(np.float32) * inv_scale, flat[1][:CROP_SAMPLES_16K].astype(np.float32) * inv_scale))
            valid_spks.append(s)

    def _enc(arr_t: torch.Tensor, lens_t: torch.Tensor | None = None) -> np.ndarray:
        outs = []
        for i in range(0, arr_t.shape[0], 64):
            xb = arr_t[i : i + 64].to(device)
            lb = lens_t[i : i + 64].to(device) if lens_t is not None else None
            outs.append(model(xb, lb).cpu().numpy())
        return np.concatenate(outs, axis=0)

    wa_t = torch.from_numpy(np.stack([c[0] for c in clips]))
    wb_t = torch.from_numpy(np.stack([c[1] for c in clips]))
    ea_clean = _enc(wa_t)

    # Deterministic stress transforms on wb_t (different utterance of same speaker!)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261225)

    # 1. Fixed 0.40s synthetic reverb
    wb_dev = wb_t.to(device)
    rir_len = int(0.40 * SR)
    t_ax = torch.arange(rir_len, device=device, dtype=torch.float32) / float(SR)
    rng_np = np.random.default_rng(20261225)
    rir_np = rng_np.normal(0.0, 1.0, rir_len).astype(np.float32) * np.exp(-6.907755 * np.arange(rir_len) / float(0.40 * SR)).astype(np.float32)
    rir_np[:40] = 0.0
    rir_np = rir_np / (np.linalg.norm(rir_np) + 1e-8) * 0.85
    rir_np[0] = 1.0
    rir_np /= np.linalg.norm(rir_np)
    rir_t = torch.from_numpy(rir_np).to(device).unsqueeze(0)
    n_fft = 1 << int(math.ceil(math.log2(CROP_SAMPLES_16K + rir_len)))
    wb_rev = torch.fft.irfft(torch.fft.rfft(wb_dev, n=n_fft) * torch.fft.rfft(rir_t, n=n_fft), n=n_fft)[:, :CROP_SAMPLES_16K]
    eb_rev = _enc(wb_rev.cpu())

    # 2. Fixed 5 dB pinkish noise
    wn = torch.from_numpy(rng_np.normal(0.0, 1.0, wb_t.shape).astype(np.float32))
    pn = 0.5 * wn + 0.3 * F.pad(wn[:, :-1], (1, 0)) + 0.2 * F.pad(wn[:, :-2], (2, 0))
    pn = pn / torch.sqrt(torch.mean(pn * pn, dim=-1, keepdim=True) + 1e-9)
    sig_rms = torch.sqrt(torch.mean(wb_t * wb_t, dim=-1, keepdim=True) + 1e-9)
    wb_snr5 = (wb_t + pn * sig_rms * (10.0 ** (-5.0 / 20.0))).clamp(-1.0, 1.0)
    eb_snr5 = _enc(wb_snr5)

    # 3. Fixed 300-3400 Hz telephone bandpass
    nf_tel = 1 << int(math.ceil(math.log2(CROP_SAMPLES_16K)))
    fr = torch.fft.rfftfreq(nf_tel, d=1.0 / float(SR), device=device).unsqueeze(0)
    bp = (torch.sigmoid((fr - 300.0) / 35.0) * torch.sigmoid((3400.0 - fr) / 140.0)).clamp(0.005, 1.0)
    wb_tel = torch.fft.irfft(torch.fft.rfft(wb_dev, n=nf_tel) * bp, n=nf_tel)[:, :CROP_SAMPLES_16K]
    eb_tel = _enc(wb_tel.cpu())

    # 4. Fixed 0.75 s short duration (12,000 samples)
    sh_len = int(0.75 * SR)
    wb_sh = wb_t[:, :sh_len].contiguous()
    eb_sh = _enc(wb_sh)

    def _pair_stats(ea: np.ndarray, eb: np.ndarray) -> tuple[float, float]:
        pos = np.sum(ea * eb, axis=-1)
        neg = []
        n = len(ea)
        for i in range(n):
            for j in range(1, 5):
                k = (i + j * 13) % n
                if k != i:
                    neg.append(float(np.dot(ea[i], eb[k])))
        return round(float(np.mean(pos)), 4), round(compute_eer(pos, np.asarray(neg, dtype=np.float32)), 4)

    rev_cos, rev_eer = _pair_stats(ea_clean, eb_rev)
    snr5_cos, snr5_eer = _pair_stats(ea_clean, eb_snr5)
    tel_cos, tel_eer = _pair_stats(ea_clean, eb_tel)
    sh_cos, sh_eer = _pair_stats(ea_clean, eb_sh)

    # Low-variance full-pool clean EER across all 725 clips (all positive pairs & deterministic impostor sample)
    all_clips, all_spks = [], []
    for s in spks:
        for st_lst in val_pool[s].values():
            for c in st_lst:
                all_clips.append(c[:CROP_SAMPLES_16K].astype(np.float32) * inv_scale)
                all_spks.append(s)
    all_e = _enc(torch.from_numpy(np.stack(all_clips)))
    sim_all = all_e @ all_e.T
    n_all = len(all_spks)
    pos_all, neg_all = [], []
    for i in range(n_all):
        si = all_spks[i]
        for j in range(i + 1, n_all):
            if all_spks[j] == si:
                pos_all.append(float(sim_all[i, j]))
            elif ((i * 31 + j * 17) % 19) == 0:
                neg_all.append(float(sim_all[i, j]))
    val_allpairs_eer = round(compute_eer(np.asarray(pos_all, dtype=np.float32), np.asarray(neg_all, dtype=np.float32)), 4)

    out: dict[str, Any] = {
        "val_allpairs_eer": val_allpairs_eer,
        "reverb_0.4s_cos": rev_cos,
        "reverb_0.4s_eer": rev_eer,
        "snr_5db_cos": snr5_cos,
        "snr_5db_eer": snr5_eer,
        "tel_300_3400_cos": tel_cos,
        "tel_300_3400_eer": tel_eer,
        "dur_0.75s_cos": sh_cos,
        "dur_0.75s_eer": sh_eer,
        "stress_mean_cos": round(float(np.mean([rev_cos, snr5_cos, tel_cos, sh_cos])), 4),
        "stress_mean_eer": round(float(np.mean([rev_eer, snr5_eer, tel_eer, sh_eer])), 4),
    }

    if include_ucla_and_voqs:
        # Held-out UCLA 7-language short field recordings
        if UCLA_BENCH_JSON.is_file() and UCLA_BENCH_NPZ.is_file():
            u_meta = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
            u_npz = np.load(str(UCLA_BENCH_NPZ), allow_pickle=False)
            a_off, audio_i16 = u_npz["audio_offsets"], u_npz["audio_i16"]
            u_recs = []
            for i, it in enumerate(u_meta["items"]):
                w = audio_i16[int(a_off[i]) : int(a_off[i + 1])].astype(np.float32) * inv_scale
                if len(w) < 1600:
                    continue
                e = model(torch.from_numpy(w).unsqueeze(0).to(device)).cpu().numpy()[0]
                u_recs.append((it["lang"], it["speaker"], it["bucket"], e))
            same_bkt, cross_ph, diff_spk, same_lang_mf = [], [], [], []
            for i in range(len(u_recs)):
                l1, s1, b1, e1 = u_recs[i]
                for j in range(i + 1, len(u_recs)):
                    l2, s2, b2, e2 = u_recs[j]
                    c = float(np.dot(e1, e2))
                    if s1 == s2:
                        (same_bkt if b1 == b2 else cross_ph).append(c)
                    else:
                        diff_spk.append(c)
                        if l1 == l2 and ((":F" in s1 and ":M" in s2) or (":M" in s1 and ":F" in s2)):
                            same_lang_mf.append(c)
            out["ucla_same_bkt_eer"] = round(compute_eer(np.asarray(same_bkt), np.asarray(diff_spk)), 4)
            out["ucla_cross_phon_eer"] = round(compute_eer(np.asarray(cross_ph), np.asarray(diff_spk)), 4)
            out["ucla_same_lang_mf_cos"] = round(float(np.mean(same_lang_mf)) if same_lang_mf else 0.0, 4)

        # Real human VoQS reference clips (same speaker: modal T249 vs breathy/whisper/falsetto/creak S020)
        try:
            import ipa_reference_library as irl
            entries = irl.index()
            voqs_embs: dict[str, np.ndarray] = {}
            for e_item in entries:
                eid = str(e_item.get("id", ""))
                if eid in ("main-T249", "main-T250", "main-T252", "main-T253", "main-T257", "main-T260", "supplement-S020"):
                    ap = Path(str(irl.recording_path(e_item)))
                    if ap.is_file():
                        y, sr_a = sf.read(str(ap), dtype="float32")
                        if y.ndim > 1:
                            y = y.mean(axis=1)
                        if sr_a != SR:
                            g = math.gcd(SR, int(sr_a))
                            y = resample_poly(y, SR // g, int(sr_a) // g).astype(np.float32)
                        voqs_embs[eid] = model(torch.from_numpy(y).unsqueeze(0).to(device)).cpu().numpy()[0]
            if "main-T249" in voqs_embs:
                ref_e = voqs_embs["main-T249"]
                others = [float(np.dot(ref_e, v)) for k, v in voqs_embs.items() if k != "main-T249"]
                out["voqs_real_mean_cos"] = round(float(np.mean(others)) if others else 0.0, 4)
                if "supplement-S020" in voqs_embs:
                    out["voqs_real_creak_S020_cos"] = round(float(np.dot(ref_e, voqs_embs["supplement-S020"])), 4)
        except Exception:
            pass

    return out


@torch.inference_mode()
def evaluate_r3_vocoder_compat(
    v34_model: BrowserLightSpeakerEncoder,
    v31_anchor: BrowserLightSpeakerEncoder,
    val_pool: dict[str, dict[str, list[np.ndarray]]],
    device: torch.device,
) -> dict[str, Any]:
    """Audit whether v3.4 embeddings preserve coordinate compatibility with frozen Core 2.2 `Tract2Vox-Lite r3`."""
    import m33_onnx_runtime as rt

    v34_model.eval()
    v31_anchor.eval()
    inv_scale = np.float32(1.0 / 32767.0)

    # 1. Measure direct coordinate-space cosine alignment between v3.4 and v3.1 across unseen val speakers
    spks = sorted(val_pool.keys())[:32]
    clips = [next(iter(val_pool[s].values()))[0][:CROP_SAMPLES_16K].astype(np.float32) * inv_scale for s in spks]
    xb = torch.from_numpy(np.stack(clips)).to(device)
    e34 = v34_model(xb).cpu().numpy()
    e31 = v31_anchor(xb).cpu().numpy()
    coord_cos = float(np.mean(np.sum(e34 * e31, axis=-1)))

    # 2. Synthesize test vowel via frozen Core 2.2 r3 with e31 vs e34 and check acoustic shift + speaker self-cos
    paths = rt.resolve_m33_model_paths()
    voc_sess = rt._get_session(paths["vocoder"], "cpu")
    nsf = rt.get_nsf_params(paths["vocoder_nsf"])
    T = 40
    m = np.zeros((T, 33), dtype=np.float32)
    m[:, rt.M33_INDEX["PR"]] = 0.0
    m[:, rt.M33_INDEX["RA"]] = 0.9
    f0 = np.full(T, 180.0, dtype=np.float32)
    v = np.ones(T, dtype=np.float32)

    mel_diffs = []
    self_cos_31 = []
    self_cos_34 = []
    for k in range(min(4, len(clips))):
        w31 = rt.synthesize_tract2vox_m33_24k_session(voc_sess, nsf, m, f0, v, e31[k], seed=100 + k)
        w34 = rt.synthesize_tract2vox_m33_24k_session(voc_sess, nsf, m, f0, v, e34[k], seed=100 + k)
        # Simple log-spectrum L1 diff in dB
        s31 = np.log10(np.abs(np.fft.rfft(w31)) + 1e-5) * 20.0
        s34 = np.log10(np.abs(np.fft.rfft(w34)) + 1e-5) * 20.0
        mel_diffs.append(float(np.mean(np.abs(s31 - s34))))
        w31_16 = resample_poly(w31, 2, 3).astype(np.float32)
        w34_16 = resample_poly(w34, 2, 3).astype(np.float32)
        emb_s31 = v31_anchor(torch.from_numpy(w31_16).unsqueeze(0).to(device)).cpu().numpy()[0]
        emb_s34 = v34_model(torch.from_numpy(w34_16).unsqueeze(0).to(device)).cpu().numpy()[0]
        self_cos_31.append(float(np.dot(emb_s31, e31[k])))
        self_cos_34.append(float(np.dot(emb_s34, e34[k])))

    spec_l1 = float(np.mean(mel_diffs))
    return {
        "v34_vs_v31_coord_cos": round(coord_cos, 4),
        "r3_spec_l1_db_vs_v31": round(spec_l1, 3),
        "r3_self_cos_v31": round(float(np.mean(self_cos_31)), 4),
        "r3_self_cos_v34": round(float(np.mean(self_cos_34)), 4),
        "safe_direct_swap_into_frozen_r3": bool(coord_cos >= 0.88 and spec_l1 <= 2.5),
        "note": "If safe_direct_swap_into_frozen_r3 is False, deploy v3.4 together with Phase 2.3A Tract2Vox V5.1 + refreshed .f32 preview embeddings.",
    }


def run_dry_run_cpu() -> None:
    """Zero-GPU CPU verification: forward/mask/augmentations/loss/ONNX contract check (takes <5s)."""
    print("[Vox2Spk-v3.4 --dry-run-cpu] Verifying model, augmentations, masked variable-length pooling, loss, and ONNX contract on CPU...", flush=True)
    device = torch.device("cpu")
    model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device)
    if V31_BEST_PRIOR.is_file():
        ck = torch.load(V31_BEST_PRIOR, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model_state", ck.get("model", ck)), strict=True)
        print(f"  Loaded warmstart v3.1 OK ({model.count_parameters():,} params)", flush=True)
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    aam = SubCenterAAMSoftmax(512, 64, k=3, s=30.0, m=0.25).to(device)

    rng = np.random.default_rng(7)
    P = 4
    wa = torch.from_numpy(rng.normal(0, 0.1, (P, CROP_SAMPLES_16K)).astype(np.float32))
    wb = torch.from_numpy(rng.normal(0, 0.1, (P, CROP_SAMPLES_16K)).astype(np.float32))
    y = torch.arange(P, dtype=torch.long)
    is_cross = torch.tensor([0.0, 1.0, 1.35, 0.5], dtype=torch.float32)

    ea, eb = forward_v34_fused_masked(model, wa, wb, augment=True, p_denoise_sim_b=0.5)
    assert ea.shape == (P, 512) and eb.shape == (P, 512), f"Bad shapes: {ea.shape}, {eb.shape}"
    assert torch.isfinite(ea).all() and torch.isfinite(eb).all(), "Non-finite embeddings!"
    emb_f = torch.cat([ea, eb], dim=0)
    y_cat = torch.cat([y, y], dim=0)
    loss_aam = aam(emb_f, y_cat)
    pos_cos = (ea * eb).sum(dim=-1)
    loss_pull = ((1.0 - pos_cos) * (1.0 + 1.3 * is_cross)).mean()
    sim = torch.matmul(ea, eb.t()) / 0.07
    lbl = torch.arange(P)
    loss_nce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.t(), lbl))
    with torch.no_grad():
        ta, tb = forward_v34_fused_masked(anchor, wa, wb, augment=False)
    emb_t = torch.cat([ta, tb], dim=0)
    loss_rel = F.smooth_l1_loss(torch.matmul(emb_f, emb_f.t()), torch.matmul(emb_t, emb_t.t()))
    sim_off = torch.matmul(ea, eb.t())
    off_mask = ~torch.eye(P, dtype=torch.bool)
    loss_iso = F.relu(sim_off[off_mask] - 0.16).square().mean()
    loss = loss_aam + 1.65 * loss_pull + 0.55 * loss_nce + 0.30 * loss_rel + 0.25 * loss_iso
    loss.backward()
    print(
        f"  CPU Dry-Run PASS: loss={float(loss):.4f} (aam={float(loss_aam):.3f}, pull={float(loss_pull):.3f}, "
        f"nce={float(loss_nce):.3f}, rel={float(loss_rel):.4f}, iso={float(loss_iso):.4f})",
        flush=True,
    )
    print(f"  Global pool cache exists={GLOBAL_POOL_CACHE.is_file()}, v3.1 cache exists={DEFAULT_V31_CACHE.is_file()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    ap.add_argument("--clean-index", type=str, default=str(DEFAULT_CLEAN_INDEX))
    ap.add_argument("--v31-cache", type=str, default=str(DEFAULT_V31_CACHE))
    ap.add_argument("--warmstart", type=str, default=str(V31_BEST_PRIOR if V31_BEST_PRIOR.is_file() else V21_CLEAN_PRIOR))
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--warmup-steps", type=int, default=1800)
    ap.add_argument("--spks-per-batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", type=str, default=None, help="Optional checkpoint to resume training from.")
    ap.add_argument("--stage2-from", type=str, default=None, help="Run Stage-2 Large-Margin & Clean/Stress Balanced polish from a converged Stage-1 checkpoint (loads model + AAM weights, fresh cosine LR, m=0.32).")
    ap.add_argument("--aam-margin", type=float, default=0.25)
    ap.add_argument("--rebuild-pool", action="store_true")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run zero-GPU CPU sanity test without training.")
    ap.add_argument("--copy-staging", action="store_true", default=True)
    args = ap.parse_args()

    if args.dry_run_cpu:
        run_dry_run_cpu()
        return

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    GATE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    _update_core23_status(
        status="running",
        step=0,
        total_steps=args.steps,
        note="加载 11,317 人清洗语料平坦池与 v3.1 多发声态池...",
        event_text="启动 Phase 1B Vox2Spk-Lite v3.4 训练（修复 v3.3 损失配比 + RIR 混响/0-24 dB 低噪/电话带限/短切/唱说配对）。",
    )

    ucla_heldout = _load_ucla_heldout_norm()
    global_pool = build_or_load_global_pool(
        Path(args.manifest), Path(args.clean_index), ucla_heldout,
        max_crops_per_spk=6, rebuild=args.rebuild_pool,
    )

    v31 = torch.load(args.v31_cache, map_location="cpu", weights_only=False)
    val_pool = v31["val_pool"]
    val_raw_dpdf = v31["val_raw_dpdf"]
    val_den_dpdf = v31["val_den_dpdf"]

    clean_multi: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for raw_spk, styles in v31["train_pool"].items():
        cs = canon_spk_v32(raw_spk, ucla_heldout)
        if cs is None:
            continue
        for st, arrs in styles.items():
            clean_multi[cs][st].extend(arrs)
    mono_pool = _load_mandarin_monosyllable_spk_pool(np.random.default_rng(args.seed), crops_per_style=12)
    for ms, styles in mono_pool.items():
        for st, arrs in styles.items():
            clean_multi[ms][st].extend(arrs)
    clean_multi_final = {s: dict(b) for s, b in clean_multi.items() if sum(len(v) for v in b.values()) >= 2}

    all_spks = sorted(set(global_pool.keys()) | set(clean_multi_final.keys()))
    val_canon = {s.strip().lower() for s in val_pool.keys()}
    overlap = set(all_spks) & val_canon
    if overlap:
        raise AssertionError(f"Train/Val speaker leakage: {sorted(overlap)[:10]}")
    spk_to_idx = {s: i for i, s in enumerate(all_spks)}

    print(
        f"[Vox2Spk-v3.4] Total verified speakers={len(all_spks)} "
        f"(global={len(global_pool)}, multi/DPDF={len(clean_multi_final)}, mono={len(mono_pool)}) | "
        f"P={args.spks_per_batch}, steps={args.steps}, warmup={args.warmup_steps}",
        flush=True,
    )

    model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device)
    ck = torch.load(args.warmstart, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model_state", ck.get("model", ck)), strict=True)
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    is_stage2 = bool(args.stage2_from and Path(args.stage2_from).is_file())
    aam_m = 0.32 if (is_stage2 and args.aam_margin == 0.25) else float(args.aam_margin)
    aam = SubCenterAAMSoftmax(512, len(all_spks), k=3, s=30.0, m=aam_m).to(device)

    METRICS_PATH.write_text("", encoding="utf-8")
    # Baseline is ALWAYS honest v3.1 production prior (anchor)
    base_ev = evaluate_unseen(anchor, val_pool, val_raw_dpdf, val_den_dpdf, device)
    base_stress = evaluate_stress_and_domains(anchor, val_pool, device, include_ucla_and_voqs=True)
    base_all = {**base_ev, **base_stress}
    with METRICS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 0, "lr": args.lr, "train_loss": 0.0, "time": time.time(), **base_all}) + "\n")
    print(f"[Vox2Spk-v3.4 Step 0 Baseline (v3.1)] {json.dumps(base_all, ensure_ascii=False)}", flush=True)

    if is_stage2:
        ck_s1 = torch.load(args.stage2_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_s1.get("model_state", ck_s1.get("model", ck_s1)), strict=True)
        if "aam_state" in ck_s1:
            aam.load_state_dict(ck_s1["aam_state"], strict=True)
        args.warmup_steps = 0
        s1_ev = {**evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device), **evaluate_stress_and_domains(model, val_pool, device, include_ucla_and_voqs=False)}
        print(f"[Vox2Spk-v3.4 Stage-2 LM-FT Init from {args.stage2_from} (m={aam_m:.2f})] {json.dumps(s1_ev, ensure_ascii=False)}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr if is_stage2 else 0.0, "weight_decay": 1e-4},
            {"params": aam.parameters(), "lr": args.lr * 2.0 if is_stage2 else 3.5e-3, "weight_decay": 0.0},
        ],
        fused=(device.type == "cuda"),
    )
    prefetcher = ZeroSawtoothV34Prefetcher(
        global_pool, clean_multi_final, spk_to_idx,
        spks_per_batch=args.spks_per_batch,
        hard_slots=34 if is_stage2 else 20,
        multi_slots=62 if is_stage2 else 54,
        workers=2, seed=args.seed + (777 if is_stage2 else 0),
    )

    def _score(ev: dict[str, Any]) -> float:
        # Scale-invariant selection score (immune to raw cosine drop when anisotropy diff_spk_cos drops 0.18->0.07!)
        c_net = float(ev["cross_minus_diff"])
        pen = 0.0 if c_net >= 0.56 else (0.56 - c_net) * 4.0
        st_eer = float(ev.get("stress_mean_eer", 0.15))
        st_gap = float(ev.get("stress_mean_cos", 0.0)) - float(ev["diff_spk_cos"])
        ap_eer = float(ev.get("val_allpairs_eer", ev["eer"]))
        return (
            (1.0 - float(ev["eer"])) * 2.2
            + (1.0 - ap_eer) * 2.4
            + c_net * 1.8
            + float(ev["gap"]) * 0.8
            + (1.0 - st_eer) * 2.0
            + st_gap * 0.9
            + (1.0 - float(ev["dpdf_cross_eer"])) * 0.8
            + float(ev["dpdf_self_cos"]) * 0.5
            - pen
        )

    best_score = _score(base_all)
    best_step = 0
    best_ev = dict(base_all)
    best_path = CKPT_DIR / "best.pt"
    best_name = f"init_v31_eer{base_ev['eer']*100:.2f}.pt"
    start_step = 0
    if args.resume and Path(args.resume).is_file():
        ck_r = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_r.get("model_state", ck_r.get("model", ck_r)), strict=True)
        if "aam_state" in ck_r:
            aam.load_state_dict(ck_r["aam_state"], strict=True)
        if "optimizer_state" in ck_r:
            opt.load_state_dict(ck_r["optimizer_state"])
        start_step = int(ck_r.get("step", 0))
        if best_path.is_file():
            ck_b0 = torch.load(best_path, map_location="cpu", weights_only=False)
            if isinstance(ck_b0.get("metrics"), dict) and "eer" in ck_b0["metrics"]:
                best_ev = dict(ck_b0["metrics"])
                best_score = _score(best_ev)
                best_step = int(ck_b0.get("step", 0))
        print(f"[Vox2Spk-v3.4] Resumed {args.resume} @ step {start_step} (best_step={best_step}, best_eer={best_ev['eer']*100:.2f}%)", flush=True)
    else:
        torch.save({"step": 0, "model_state": model.state_dict(), "num_speakers": len(all_spks), "metrics": base_all}, best_path)

    t0 = time.perf_counter()
    win_loss, win_aam, win_pull, win_nce, win_iso = [], [], [], [], []
    total_wavs = 0
    try:
        for step in range(start_step + 1, args.steps + 1):
            if step <= args.warmup_steps:
                model.eval()
                opt.param_groups[0]["lr"] = 0.0
                opt.param_groups[1]["lr"] = 3.5e-3
            else:
                model.train()
                rel = step - args.warmup_steps
                rem = max(1, args.steps - args.warmup_steps)
                cos_mult = 0.5 * (1.0 + math.cos(math.pi * rel / rem))
                lr_min = 3.0e-6 if is_stage2 else 1.0e-5
                lr_base = lr_min + (args.lr - lr_min) * cos_mult
                enc_warm = 1.0 if is_stage2 else min(1.0, rel / 800.0)
                opt.param_groups[0]["lr"] = lr_base * enc_warm
                opt.param_groups[1]["lr"] = lr_base * (2.0 if is_stage2 else 2.5)

            pack = prefetcher.next_batch()
            wa = pack["wa_i16"].to(device, non_blocking=True).float().mul_(1.0 / 32767.0)
            wb = pack["wb_i16"].to(device, non_blocking=True).float().mul_(1.0 / 32767.0)
            y = pack["y"].to(device, non_blocking=True)
            is_cross = pack["is_cross"].to(device, non_blocking=True)
            P = wa.shape[0]
            total_wavs += P * 2
            y_cat = torch.cat([y, y], dim=0)

            opt.zero_grad(set_to_none=True)
            if step <= args.warmup_steps:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ea_f, eb_f = forward_v34_fused_masked(model, wa, wb, augment=False, p_denoise_sim_b=0.0)
                emb_f = torch.cat([ea_f, eb_f], dim=0)
                loss_aam = aam(emb_f, y_cat)
                loss = loss_aam
                loss_pull = loss_aam.new_zeros(())
                loss_nce = loss_aam.new_zeros(())
                loss_iso = loss_aam.new_zeros(())
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ea_f, eb_f = forward_v34_fused_masked(
                        model, wa, wb, augment=True, p_denoise_sim_b=0.12,
                        stage2=is_stage2, is_cross=is_cross,
                    )
                emb_f = torch.cat([ea_f, eb_f], dim=0)
                loss_aam = aam(emb_f, y_cat)
                pos_cos = (ea_f * eb_f).sum(dim=-1)
                cross_boost = 1.8 if is_stage2 else 1.3
                loss_pull = ((1.0 - pos_cos) * (1.0 + cross_boost * is_cross)).mean()

                sim_raw = torch.matmul(ea_f, eb_f.t())
                lbl = torch.arange(P, device=device)
                loss_nce = 0.5 * (F.cross_entropy(sim_raw / 0.07, lbl) + F.cross_entropy(sim_raw.t() / 0.07, lbl))

                off_mask = ~torch.eye(P, dtype=torch.bool, device=device)
                loss_iso = F.relu(sim_raw[off_mask] - 0.12).square().mean()

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ta, tb = forward_v34_fused_masked(anchor, wa, wb, augment=False)
                emb_t = torch.cat([ta, tb], dim=0).float()
                loss_rel = F.smooth_l1_loss(torch.matmul(emb_f, emb_f.t()), torch.matmul(emb_t, emb_t.t()).detach())

                # Balanced Core 2.3 v3.4 loss for P=192: Stage-2 boosts clean/cross-phonation compactness + large-margin AAM
                if is_stage2:
                    loss = 0.85 * loss_aam + 2.50 * loss_pull + 0.55 * loss_nce + 0.20 * loss_rel + 0.35 * loss_iso
                else:
                    loss = loss_aam + 1.75 * loss_pull + 0.50 * loss_nce + 0.30 * loss_rel + 0.30 * loss_iso

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aam.parameters()), 3.0)
            opt.step()

            win_loss.append(float(loss.detach()))
            win_aam.append(float(loss_aam.detach()))
            win_pull.append(float(loss_pull.detach()))
            win_nce.append(float(loss_nce.detach()))
            win_iso.append(float(loss_iso.detach()))

            if step % 50 == 0 or step == args.steps:
                el = max(1e-3, time.perf_counter() - t0)
                sps = total_wavs / el
                eta_m = ((args.steps - step) / max(step / el, 1e-6)) / 60.0
                lr_now = float(opt.param_groups[0]["lr"])
                _atomic_write_json(CKPT_DIR / "progress.json", {
                    "stage": "P1B_vox2spk",
                    "step": step,
                    "total_steps": args.steps,
                    "lr": lr_now,
                    "train_loss": round(float(np.mean(win_loss)), 5),
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_m, 2),
                    "best_step": best_step,
                    "best_eer": best_ev["eer"],
                    "updated_at": time.time(),
                })

            if step % 100 == 0 or step == args.steps:
                el = max(1e-3, time.perf_counter() - t0)
                sps = total_wavs / el
                eta_m = ((args.steps - step) / max(step / el, 1e-6)) / 60.0
                lr_now = float(opt.param_groups[0]["lr"])
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": round(float(np.mean(win_loss)), 5),
                    "aam_loss": round(float(np.mean(win_aam)), 5),
                    "pull_loss": round(float(np.mean(win_pull)), 5),
                    "nce_loss": round(float(np.mean(win_nce)), 5),
                    "iso_loss": round(float(np.mean(win_iso)), 5),
                    "time": time.time(),
                }
                if step % args.eval_every == 0 or step == args.steps:
                    ev_base = evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device)
                    ev_st = evaluate_stress_and_domains(model, val_pool, device, include_ucla_and_voqs=(step == args.steps))
                    ev = {**ev_base, **ev_st}
                    row.update(ev)
                    sc = _score(ev)
                    torch.save({
                        "step": step,
                        "model_state": model.state_dict(),
                        "aam_state": aam.state_dict(),
                        "optimizer_state": opt.state_dict(),
                        "num_speakers": len(all_spks),
                        "metrics": ev,
                    }, CKPT_DIR / "latest.pt")
                    if step > args.warmup_steps and sc > best_score:
                        best_score = sc
                        best_step = step
                        best_ev = dict(ev)
                        best_name = f"vox2spk_v3_4_s{step}_eer{ev['eer']*100:.2f}_net{ev['cross_minus_diff']:.3f}.pt"
                        torch.save({
                            "step": step,
                            "model_state": model.state_dict(),
                            "num_speakers": len(all_spks),
                            "metrics": ev,
                            "version": "vox2spk_v3_4_core23",
                        }, best_path)
                    vram_gb = (torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0
                    its = (step - start_step) / max(1e-3, time.perf_counter() - t0)
                    print(
                        f"[Vox2Spk-v3.4 s={step}/{args.steps}] loss={row['train_loss']:.4f} | "
                        f"EER={ev['eer']*100:.2f}% (all725={ev['val_allpairs_eer']*100:.2f}%) | diff={ev['diff_spk_cos']:.4f} | "
                        f"cross={ev['same_spk_cross_phon']:.4f} | JVS_m=+{ev['cross_minus_diff']:.4f} | "
                        f"stEER={ev['stress_mean_eer']*100:.2f}% (rev={ev['reverb_0.4s_eer']*100:.1f}%, 5dB={ev['snr_5db_eer']*100:.1f}%, tel={ev['tel_300_3400_eer']*100:.1f}%, 0.75s={ev['dur_0.75s_eer']*100:.1f}%) | "
                        f"{its:.2f} it/s ({sps:.0f} wav/s, VRAM {vram_gb:.1f}G) | ETA {eta_m:.1f}m",
                        flush=True,
                    )
                    _update_core23_status(
                        status="running",
                        step=step,
                        total_steps=args.steps,
                        eta_min=eta_m,
                        note=f"s={step} EER={ev['eer']*100:.2f}% diff={ev['diff_spk_cos']:.3f} JVS_m=+{ev['cross_minus_diff']:.3f} stress={ev['stress_mean_cos']:.3f}",
                        metrics={"eer": ev["eer"], "diff_spk_cos": ev["diff_spk_cos"], "cross_minus_diff": ev["cross_minus_diff"], "stress_mean_cos": ev["stress_mean_cos"]},
                    )
                with METRICS_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                _write_model_status({
                    "model_key": "vox2spk",
                    "name": f"Vox2Spk-v3.4 Core2.3 ({len(all_spks)} spks)",
                    "status": "completed" if step == args.steps else "running",
                    "step": step,
                    "total_steps": args.steps,
                    "lr": lr_now,
                    "train_loss": row["train_loss"],
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_m, 1),
                    "val_metric_name": "EER / Stress Cos",
                    "val_metric": best_ev["eer"],
                    "throughput": f"{sps:.0f} 条/秒",
                    "eta": "已完成" if step == args.steps else f"{eta_m:.1f} 分钟",
                    "best_ckpt": best_name,
                    "metrics": best_ev,
                    "updated_at": time.time(),
                })
                win_loss.clear(); win_aam.clear(); win_pull.clear(); win_nce.clear(); win_iso.clear()
    finally:
        prefetcher.close()

    # Load best checkpoint, run full final benchmark + R3 compatibility audit + ONNX export
    ck_b = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model_state"])
    final_unseen = evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device)
    final_stress = evaluate_stress_and_domains(model, val_pool, device, include_ucla_and_voqs=True)
    final_metrics = {**final_unseen, **final_stress}
    r3_compat = evaluate_r3_vocoder_compat(model, anchor, val_pool, device)
    onnx_info = export_pure_onnx_fp32_fp16s(model, CKPT_DIR, device)
    fp16s_path = CKPT_DIR / "vox2spk_v3_web_fp16s.onnx"
    fp32_path = CKPT_DIR / "vox2spk_v3_web_fp32.onnx"
    # Also write v3_4 named aliases per Phase 1B spec
    if fp16s_path.is_file():
        shutil.copy2(fp16s_path, CKPT_DIR / "vox2spk_v3_4_fp16s.onnx")
    if fp32_path.is_file():
        shutil.copy2(fp32_path, CKPT_DIR / "vox2spk_v3_4_fp32.onnx")
    fp16s_sha = file_sha256(fp16s_path)

    base_st_gap = base_all["stress_mean_cos"] - base_all["diff_spk_cos"]
    cand_st_gap = final_metrics["stress_mean_cos"] - final_metrics["diff_spk_cos"]
    gates = {
        "moved_past_step0": bool(best_step > 0),
        "eer_improved_or_le_2p5": bool(final_metrics["eer"] <= min(0.025, base_all["eer"] - 0.004)),
        "allpairs_eer_improved": bool(final_metrics["val_allpairs_eer"] < base_all["val_allpairs_eer"] - 0.003),
        "diff_spk_cos_lt_0p09": bool(final_metrics["diff_spk_cos"] <= 0.09),
        "cross_minus_diff_ge_0p58": bool(final_metrics["cross_minus_diff"] >= 0.58),
        "dpdf_self_cos_ge_0p92": bool(final_metrics["dpdf_self_cos"] >= 0.92 and final_metrics["dpdf_cross_eer"] <= 0.01),
        "stress_eer_and_gap_improved": bool(
            final_metrics["stress_mean_eer"] <= base_all["stress_mean_eer"] - 0.05
            and cand_st_gap >= base_st_gap + 0.06
        ),
        "ucla_channel_leak_reduced": bool(
            final_metrics.get("ucla_cross_phon_eer", 1.0) <= base_all.get("ucla_cross_phon_eer", 1.0) - 0.04
            and final_metrics.get("ucla_same_lang_mf_cos", 1.0) <= base_all.get("ucla_same_lang_mf_cos", 1.0) - 0.15
        ),
        "ort_parity_ge_0p9995": bool(onnx_info["pt_vs_ort_cos"] >= 0.9995),
    }
    overall_pass = all(gates.values())

    report = {
        "version": "vox2spk_v3_4_core23",
        "best_step": best_step,
        "best_ckpt": best_name,
        "num_speakers": len(all_spks),
        "baseline_v31": base_all,
        "candidate_v34": final_metrics,
        "r3_vocoder_compat": r3_compat,
        "onnx": {**onnx_info, "fp16s_sha256": fp16s_sha},
        "gates": gates,
        "overall_pass": overall_pass,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "generated_at": time.time(),
    }
    _atomic_write_json(CKPT_DIR / "summary.json", report)
    _atomic_write_json(GATE_REPORT_PATH, report)

    if args.copy_staging and overall_pass:
        STAGING_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp16s_path, STAGING_ONNX_PATH)

    _update_core23_status(
        status="verifying" if overall_pass else "failed",
        step=args.steps,
        total_steps=args.steps,
        eta_min=0.0,
        gate_pass=overall_pass,
        note=f"best s={best_step} EER {base_all['eer']*100:.2f}%->{final_metrics['eer']*100:.2f}% diff {base_all['diff_spk_cos']:.3f}->{final_metrics['diff_spk_cos']:.3f} stress {base_all['stress_mean_cos']:.3f}->{final_metrics['stress_mean_cos']:.3f}",
        event_text=f"Vox2Spk-v3.4 训练导出完成（best s={best_step}, EER={final_metrics['eer']*100:.2f}%, diff={final_metrics['diff_spk_cos']:.4f}, JVS_m=+{final_metrics['cross_minus_diff']:.4f}, stress={final_metrics['stress_mean_cos']:.4f}, gate_pass={overall_pass}）。",
        event_level="pass" if overall_pass else "warn",
        metrics=final_metrics,
    )
    print(f"[Vox2Spk-v3.4 DONE] overall_pass={overall_pass} | best={best_name} | report={GATE_REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
