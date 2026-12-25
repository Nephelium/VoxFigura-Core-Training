"""Shared input-robustness utilities for VoxFigura M33 input-facing models.

Used by:
  - Stage 2A (Vox2Spk-v3.1 speaker encoder)
  - Stage 3 (Multi-speaker de-mechanized flywheel offline DPDFNet pairing)
  - Stage 4 (Vox2Tract-M33 teacher fine-tuning & browser student distillation)

NEVER applied to 24 kHz vocoder waveform targets or real GAN discriminator pools.

Implements the 3 automatic survival gates for offline DPDFNet denoising so that
erased single-syllable/whisper clips or severely distorted outputs are discarded
before entering training:
  1. Overall RMS retention: rms(den) / rms(clean) >= 0.35
  2. Active-frame survival: fraction of active clean frames collapsed below 15%
     of their clean RMS must be <= 0.15 (15%)
  3. Spectral integrity: peak/RMS-normalized log-Mel L1 MAE <= 6.5 dB
"""
from __future__ import annotations

from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
if ENGINE_DIR.is_dir() and str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


def _simple_log_mel_db(
    wav: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
    hop: int = 160,
    n_mels: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    x = x / max(rms, 1e-6)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = np.hanning(n_fft).astype(np.float32)
    frames = x[idx] * win[None, :]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=-1) + 1e-12)
    mag = np.abs(np.fft.rfft(frames, axis=-1)) + 1e-7  # (T, F)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    m_lo = 2595.0 * np.log10(1.0 + 60.0 / 700.0)
    m_hi = 2595.0 * np.log10(1.0 + (sr / 2.0 - 200.0) / 700.0)
    hz = 700.0 * (10.0 ** (np.linspace(m_lo, m_hi, n_mels + 2) / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        dn = (hi - freqs) / max(hi - mid, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    mel = mag @ fb.T
    # Floor at -50 dB below utterance peak so clean noise-floor suppression on silent bins does not falsely inflate MAE
    floor = max(float(np.percentile(mel, 98)) * 3.16e-3, 1e-6)
    return 20.0 * np.log10(np.maximum(mel, floor)), frame_rms


def verify_dpdfnet_survival(
    clean_wav: np.ndarray,
    den_wav: np.ndarray,
    sr: int = 16000,
    *,
    min_rms_ratio: float = 0.35,
    max_erased_active_frac: float = 0.15,
    max_mel_mae_db: float = 6.5,
) -> tuple[bool, dict[str, float]]:
    """Verify that DPDFNet did not erase speech or severely corrupt the active-speech spectrum."""
    c = np.asarray(clean_wav, dtype=np.float32).reshape(-1)
    d = np.asarray(den_wav, dtype=np.float32).reshape(-1)
    L = min(len(c), len(d))
    if L < int(0.35 * sr) or not np.all(np.isfinite(c)) or not np.all(np.isfinite(d)):
        return False, {"rms_ratio": 0.0, "erased_frac": 1.0, "mel_mae_db": 99.0}
    c = c[:L]
    d = d[:L]

    rms_c = float(np.sqrt(np.mean(c * c) + 1e-12))
    rms_d = float(np.sqrt(np.mean(d * d) + 1e-12))
    if rms_c < 1e-4:
        return False, {"rms_ratio": 0.0, "erased_frac": 1.0, "mel_mae_db": 99.0}
    rms_ratio = rms_d / rms_c

    # Frame-level energy check (20 ms frames)
    fl = max(1, int(round(0.02 * sr)))
    nf = L // fl
    cf = c[: nf * fl].reshape(nf, fl)
    df = d[: nf * fl].reshape(nf, fl)
    frm_c = np.sqrt(np.mean(cf * cf, axis=-1) + 1e-12)
    frm_d = np.sqrt(np.mean(df * df, axis=-1) + 1e-12)
    active = frm_c >= (0.25 * rms_c)
    if int(np.sum(active)) < 4:
        return False, {"rms_ratio": round(rms_ratio, 4), "erased_frac": 1.0, "mel_mae_db": 99.0}
    erased = active & (frm_d < 0.15 * frm_c)
    erased_frac = float(np.sum(erased)) / float(np.sum(active))

    mel_c, m_frm_c = _simple_log_mel_db(c, sr=sr)
    mel_d, _ = _simple_log_mel_db(d, sr=sr)
    m_active = m_frm_c >= (0.25 * float(np.sqrt(np.mean(m_frm_c * m_frm_c) + 1e-12)))
    if int(np.sum(m_active)) >= 4:
        mel_mae_db = float(np.mean(np.abs(mel_c[m_active] - mel_d[m_active])))
    else:
        mel_mae_db = float(np.mean(np.abs(mel_c - mel_d)))

    ok = (
        rms_ratio >= min_rms_ratio
        and erased_frac <= max_erased_active_frac
        and mel_mae_db <= max_mel_mae_db
    )
    return ok, {
        "rms_ratio": round(rms_ratio, 4),
        "erased_frac": round(erased_frac, 4),
        "mel_mae_db": round(mel_mae_db, 4),
    }


def add_colored_noise_np(wav: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add mild realistic room/mic colored noise (pinkish + white) at target SNR (dB)."""
    x = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    n_std = rms / (10.0 ** (float(snr_db) / 20.0))
    wn = rng.normal(0.0, 1.0, len(x)).astype(np.float32)
    alpha = float(rng.uniform(0.25, 0.72))
    # Fast vectorized AR(1) via scipy if available, fallback simple filter
    try:
        from scipy.signal import lfilter
        pn = lfilter([1.0 - alpha], [1.0, -alpha], wn).astype(np.float32)
    except Exception:
        pn = wn
    pn_rms = float(np.sqrt(np.mean(pn * pn) + 1e-10))
    return (x + (pn / pn_rms) * n_std).astype(np.float32)


def run_dpdfnet_with_gates(
    clean_wav: np.ndarray,
    sr: int = 16000,
    *,
    add_mild_noise: bool = False,
    snr_range: tuple[float, float] = (12.0, 24.0),
    seed: int = 0,
    min_rms_ratio: float = 0.35,
    max_erased_active_frac: float = 0.15,
    max_mel_mae_db: float = 6.5,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Run exact production DPDFNet and verify survival against the 3 gates."""
    from onnx_inference import denoise_channel_dpdfnet

    c = np.asarray(clean_wav, dtype=np.float32).reshape(-1)
    inp = c
    if add_mild_noise:
        lrng = np.random.default_rng(int(seed))
        snr_db = float(lrng.uniform(snr_range[0], snr_range[1]))
        inp = add_colored_noise_np(c, snr_db=snr_db, rng=lrng)
    try:
        den = denoise_channel_dpdfnet(inp, int(sr))
    except Exception as exc:
        return None, {"ok": False, "error": str(exc)}
    if den is None or len(den) < len(c) // 2 or not np.all(np.isfinite(den)):
        return None, {"ok": False, "error": "invalid_output"}
    if len(den) < len(c):
        den = np.pad(den, (0, len(c) - len(den)))
    else:
        den = den[: len(c)]
    ok, stats = verify_dpdfnet_survival(
        c,
        den,
        sr=sr,
        min_rms_ratio=min_rms_ratio,
        max_erased_active_frac=max_erased_active_frac,
        max_mel_mae_db=max_mel_mae_db,
    )
    stats["ok"] = ok
    return (den.astype(np.float32) if ok else None), stats


def apply_input_channel_aug_torch(
    wav: torch.Tensor,
    *,
    p_gain: float = 0.85,
    gain_db_range: tuple[float, float] = (-24.0, 6.0),
    p_noise: float = 0.25,
    snr_db_range: tuple[float, float] = (12.0, 28.0),
    p_clip: float = 0.09,
    clip_drive_range: tuple[float, float] = (1.18, 1.85),
    p_eq: float = 0.25,
    p_denoise_sim: float = 0.10,
) -> torch.Tensor:
    """GPU-vectorized realistic user recording perturbations for input-facing models.

    Covers:
      - Wide level dynamics (-24 dB quiet recordings up to +6 dB loud recordings)
      - Realistic mic/room noise (SNR 12..28 dB, pinkish + white)
      - Mild clipping distortion (8-10% probability, peak overdrive 1.18x..1.85x)
      - Mild mic spectral tilt EQ (pre-emphasis / de-emphasis alpha in [-0.20, +0.20])
      - Lightweight online spectral-denoiser artifact simulation (soft spectral gating + gentle high-band rolloff)
    """
    x = wav.float()
    import torch
    import torch.nn.functional as F
    B, L = x.shape
    dev = x.device

    # 1. Mild spectral tilt EQ (mic proximity / coloration)
    if p_eq > 0.0:
        m_eq = (torch.rand((B, 1), device=dev) < p_eq).float()
        alpha = (torch.rand((B, 1), device=dev) * 0.40 - 0.20) * m_eq
        x = x - alpha * F.pad(x[:, :-1], (1, 0))

    # 2. Mild room / mic noise (SNR 12..28 dB)
    if p_noise > 0.0:
        m_n = (torch.rand((B, 1), device=dev) < p_noise).float()
        snr_db = torch.rand((B, 1), device=dev) * (snr_db_range[1] - snr_db_range[0]) + snr_db_range[0]
        sig_rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-9)
        wn = torch.randn_like(x)
        # Fast 3-tap smooth blend for realistic pinkish mic noise
        pn = 0.5 * wn + 0.3 * F.pad(wn[:, :-1], (1, 0)) + 0.2 * F.pad(wn[:, :-2], (2, 0))
        pn = pn / torch.sqrt(torch.mean(pn * pn, dim=-1, keepdim=True) + 1e-9)
        n_scale = sig_rms * (10.0 ** (-snr_db / 20.0))
        x = x + m_n * n_scale * pn

    # 3. Mild clipping distortion (8-10% probability, peak-referenced overdrive)
    if p_clip > 0.0:
        m_clip = (torch.rand((B, 1), device=dev) < p_clip)
        if bool(m_clip.any()):
            pk = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
            drive = torch.rand((B, 1), device=dev) * (clip_drive_range[1] - clip_drive_range[0]) + clip_drive_range[0]
            # Normalize to peak=0.95, overdrive, clip at +-0.985, restore original peak scale
            x_over = torch.clamp((x / pk) * 0.95 * drive, -0.985, 0.985) * (pk / 0.95)
            x = torch.where(m_clip, x_over, x)

    # 4. Wide level dynamics (-24 dB .. +6 dB) with tiny mic self-noise floor for very quiet inputs
    if p_gain > 0.0:
        m_g = (torch.rand((B, 1), device=dev) < p_gain)
        g_db = torch.rand((B, 1), device=dev) * (gain_db_range[1] - gain_db_range[0]) + gain_db_range[0]
        g_lin = torch.where(m_g, 10.0 ** (g_db / 20.0), torch.ones_like(g_db))
        x = torch.clamp(x * g_lin, -0.995, 0.995)
        # Tiny ADC/mic self-noise floor (-64 dBFS) so quiet -24 dB inputs remain physically realistic
        x = x + (1e-4 * 6.3) * torch.randn_like(x) * m_g.float()

    # 5. Lightweight GPU-vectorized online denoiser artifact simulation (~10% prob, <0.15 ms)
    #    Simulates neural denoiser soft spectral suppression on quiet bins + gentle upper-band attenuation.
    if p_denoise_sim > 0.0 and L >= 512:
        m_den = (torch.rand((B,), device=dev) < p_denoise_sim)
        if bool(m_den.any()):
            x_sub = x[m_den]
            n_fft = 512
            hop = 160
            win = torch.hann_window(n_fft, device=dev, dtype=torch.float32)
            st = torch.stft(x_sub, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            mag = st.abs()
            # Soft Wiener-like spectral floor suppression (matches real denoiser over-suppression of quiet bins)
            ref_mag = mag.amax(dim=(1, 2), keepdim=True).clamp_min(1e-5)
            thr = ref_mag * (0.015 + 0.025 * torch.rand((x_sub.shape[0], 1, 1), device=dev))
            gain_tf = (mag * mag) / (mag * mag + thr * thr + 1e-10)
            # Gentle upper-band rolloff above ~5.5-7.2 kHz
            freqs = torch.linspace(0.0, 1.0, n_fft // 2 + 1, device=dev).view(1, -1, 1)
            cut = 0.72 + 0.20 * torch.rand((x_sub.shape[0], 1, 1), device=dev)
            roll = torch.clamp(1.0 - 0.35 * torch.relu(freqs - cut) / (1.0 - cut + 1e-4), 0.55, 1.0)
            st_den = st * (gain_tf * roll)
            x_den = torch.istft(st_den, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, length=L)
            x = x.clone()
            x[m_den] = x_den

    return x.clamp(-1.0, 1.0)
