"""Core 2.3 Singing High-F0, Cycle-Coherence, Glottal-Tilt, and Single-Factor ASP Decoupling Losses (24 kHz V5).

Adapted for VoxFigura M33 24 kHz (hop=480, 50 Hz control grid) V5-Hybrid-TD-FIR vocoder:
  1. GT-cleanliness-adaptive dual-band inter-harmonic valley suppression (2.0-4.5 kHz & 4.5-10.0 kHz)
     + relative-to-GT glottal tilt supervision (H1-H2, H1-A3).
  2. Low-frequency (<= 2 kHz) sub-sample lag pitch-cycle coherence one-sided loss.
  3. Non-F0 M33 micro-jitter augmentation (zero jitter on silence / unvoiced stop closures).
  4. Paired single-factor ASP_G decoupling loss (fixed CA/XB/XT/RA/SKEW/tract20, shared noise/RNG).
  5. Evaluation metrics for held-out singing validation and ASP_G single-slider crosstalk audit.

Zero modifications to frozen Core 2.2 runtime or external baselines.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from m33_contract import M33_INDEX as IDX

SR_24K = 24000
HOP_24K = 480


@lru_cache(maxsize=16)
def _hann_window(size: int, device_str: str, dtype: torch.dtype) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        return torch.hann_window(size, device=torch.device(device_str), dtype=dtype)


def _clean_audio(waveform: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
    clean = torch.where(sample_mask & torch.isfinite(waveform), waveform, torch.zeros_like(waveform))
    return clean.float()


def _visible_windows(sample_mask: torch.Tensor, size: int, step: int, n_frames: int) -> torch.Tensor:
    padded = F.pad(sample_mask, (size // 2, size // 2), value=False)
    vis = padded.unfold(-1, size, step).all(-1)
    return vis[:, :n_frames]


def _stft_mag(waveform: torch.Tensor, size: int, step: int, n_frames: int) -> torch.Tensor:
    win = _hann_window(size, str(waveform.device), waveform.dtype)
    sp = torch.stft(
        F.pad(waveform, (size // 2, size // 2)),
        n_fft=size,
        hop_length=step,
        win_length=size,
        window=win,
        center=False,
        return_complex=True,
    )
    mag = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12).clamp_min(1e-6)
    return mag.transpose(1, 2)[:, :n_frames, :]  # (B, T, F)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    w = weights.to(values.dtype)
    while w.ndim < values.ndim:
        w = w.unsqueeze(-1)
    safe = torch.where(w > 0, values, torch.zeros_like(values))
    denom = w.expand_as(values).sum()
    return (safe * w).sum() / denom.clamp_min(1.0) * (denom > 0.5).to(values.dtype)


def _peak_amplitudes(
    spectrum: torch.Tensor,
    frequency: torch.Tensor,
    fundamental: torch.Tensor,
    sample_rate: int,
    size: int,
) -> torch.Tensor:
    loc = frequency * (float(size) / float(sample_rate))
    centre = loc.round().long()
    offsets = torch.arange(-1, 2, device=spectrum.device)
    indices = (centre[..., None] + offsets).clamp(0, spectrum.shape[-1] - 1)
    bin_hz = float(sample_rate) / float(size)
    width = torch.maximum(torch.full_like(fundamental, bin_hz), fundamental * 0.10)
    width = torch.minimum(width, fundamental * 0.45)[..., None, None]
    near = ((indices.to(spectrum.dtype) * bin_hz - frequency[..., None]).abs() <= width) | (offsets == 0)
    flat_idx = indices.flatten(-2)
    selected = spectrum.gather(-1, flat_idx).reshape_as(indices)
    return torch.where(near, selected, torch.zeros_like(selected)).amax(-1).clamp_min(1e-6)


def _interpolated_amplitudes(
    spectrum: torch.Tensor,
    frequency: torch.Tensor,
    sample_rate: int,
    size: int,
) -> torch.Tensor:
    loc = (frequency * (float(size) / float(sample_rate))).clamp(0.0, float(spectrum.shape[-1] - 1))
    left = loc.floor().long()
    right = (left + 1).clamp_max(spectrum.shape[-1] - 1)
    frac = (loc - left.to(loc.dtype)).to(spectrum.dtype)
    return torch.lerp(spectrum.gather(-1, left), spectrum.gather(-1, right), frac)


def _band_mean(values: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    cnt = selected.sum(-1).clamp_min(1)
    return torch.where(selected, values, torch.zeros_like(values)).sum(-1) / cnt.to(values.dtype)


def _spectral_stats_24k(
    spectrum: torch.Tensor,
    fundamental: torch.Tensor,
    support: torch.Tensor,
    sample_rate: int,
    size: int,
) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    db = 20.0 / math.log(10.0)
    first_two = fundamental[..., None] * torch.arange(1, 3, device=spectrum.device, dtype=spectrum.dtype)
    h1, h2 = _peak_amplitudes(spectrum, first_two, fundamental, sample_rate, size).unbind(-1)
    freqs = torch.arange(spectrum.shape[-1], device=spectrum.device, dtype=spectrum.dtype) * (float(sample_rate) / float(size))
    sf_band = (freqs >= 2400.0) & (freqs <= 4500.0)
    a3 = torch.where(sf_band, spectrum, torch.zeros_like(spectrum)).amax(-1).clamp_min(1e-6)
    total_power = spectrum.square().sum(-1).clamp_min(1e-12)

    # 160 harmonics cover F0 down to 65 Hz all the way to 10.4 kHz
    harmonic = torch.arange(1, 161, device=spectrum.device, dtype=spectrum.dtype)
    peaks_hz = fundamental[..., None] * harmonic
    valleys_hz = fundamental[..., None] * (harmonic + 0.5)
    peaks = _peak_amplitudes(spectrum, peaks_hz, fundamental, sample_rate, size)
    valleys = _interpolated_amplitudes(spectrum, valleys_hz, sample_rate, size)

    nyq = 0.5 * float(sample_rate)
    valid_base = support & (total_power > 1e-9) & ((2.0 * fundamental) < nyq) & sf_band.any()
    stats: dict[str, torch.Tensor] = {
        "valid": valid_base,
        "h1_h2_db": torch.where(valid_base, db * (h1.log() - h2.log()), torch.zeros_like(h1)),
        "h1_a3_db": torch.where(valid_base, db * (h1.log() - a3.log()), torch.zeros_like(h1)),
    }
    band_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for name, lo_hz, hi_hz in (("2_4p5k", 2000.0, 4500.0), ("4p5_10k", 4500.0, 10000.0)):
        hi_lim = min(hi_hz, nyq - 250.0)
        sel = (peaks_hz >= lo_hz) & (valleys_hz <= hi_lim)
        v_band = support & sel.any(-1) & (total_power > 1e-9)
        pvr = db * _band_mean(peaks.log() - valleys.log(), sel)
        stats[f"pvr_{name}_db"] = torch.where(v_band, pvr, torch.zeros_like(pvr))
        stats[f"valid_{name}"] = v_band
        band_data.append((valleys, sel, v_band, pvr))
    return stats, band_data


def interharmonic_valley_and_tilt_loss_24k(
    pred_wav: torch.Tensor,
    target_wav: torch.Tensor,
    f0_hz: torch.Tensor,
    voiced: torch.Tensor,
    *,
    sample_rate: int = SR_24K,
    hop: int = HOP_24K,
    high_f0_boost: float = 0.5,
    frame_extra_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dual-band GT-cleanliness-adaptive inter-harmonic valley loss & relative glottal-tilt loss (VJP-safe).

    Returns:
        `(loss_valley, loss_tilt)` scalar FP32 tensors.
    """
    bsz, n_frames = f0_hz.shape
    f0_det = f0_hz.detach().float()
    active = (voiced.detach() > 0.5) & torch.isfinite(f0_det) & (f0_det >= 65.0) & (f0_det <= 1200.0)
    if frame_extra_mask is not None:
        active = active & (frame_extra_mask.detach() > 0.5)
    fundamental = torch.where(active, f0_det, torch.full_like(f0_det, 220.0))
    sample_mask = active.repeat_interleave(hop, dim=1)

    p_wav = _clean_audio(pred_wav, sample_mask)
    y_wav = _clean_audio(target_wav.detach(), sample_mask)

    f0_w = 1.0 + float(high_f0_boost) * ((fundamental - 280.0) / 140.0).clamp(0.0, 1.0)

    tilt_terms: list[torch.Tensor] = []
    valley_terms: list[torch.Tensor] = []
    for size in (1024, 2048):
        support = _visible_windows(sample_mask, size, hop, n_frames)
        if not bool(support.any()):
            continue
        p_spec = _stft_mag(p_wav, size, hop, n_frames)
        with torch.no_grad():
            y_spec = _stft_mag(y_wav, size, hop, n_frames)
            yp, ybands = _spectral_stats_24k(y_spec, fundamental, support, sample_rate, size)
        pp, pbands = _spectral_stats_24k(p_spec, fundamental, support, sample_rate, size)

        act_tilt = support & yp["valid"]
        if bool(act_tilt.any()):
            # Divide dB diff by 10.0 so loss sits cleanly in O(0.1..0.5) range
            diff_h12 = F.smooth_l1_loss(pp["h1_h2_db"] * 0.1, yp["h1_h2_db"] * 0.1, beta=0.3, reduction="none")
            diff_h1a3 = F.smooth_l1_loss(pp["h1_a3_db"] * 0.1, yp["h1_a3_db"] * 0.1, beta=0.3, reduction="none")
            tilt_terms.append(_weighted_mean(0.5 * (diff_h12 + diff_h1a3), act_tilt.float() * f0_w))

        b_losses: list[torch.Tensor] = []
        for (pv, sel, _pv_v, _), (yv, _, y_valid, gt_pvr) in zip(pbands, ybands):
            v_act = support & y_valid
            if not bool(v_act.any()):
                continue
            excess = _band_mean((pv.log() - yv.log()).clamp_min(0.0), sel)
            # GT-cleanliness adaptive weight (detached): strong modal/belt gets 1.0; breathy keeps >= 0.25
            w_gt = ((gt_pvr.detach() - 10.0) / 14.0).clamp(0.25, 1.0)
            b_losses.append(_weighted_mean(excess * w_gt, v_act.float() * f0_w))
        if b_losses:
            valley_terms.append(sum(b_losses) / float(len(b_losses)))

    zero = pred_wav.new_zeros((), dtype=torch.float32)
    loss_valley = (sum(valley_terms) / float(len(valley_terms))) if valley_terms else zero
    loss_tilt = (sum(tilt_terms) / float(len(tilt_terms))) if tilt_terms else zero
    return loss_valley, loss_tilt


def _lf_cycle_coherence_frames(
    waveform: torch.Tensor,
    f0_hz: torch.Tensor,
    voiced: torch.Tensor,
    *,
    sample_rate: int = SR_24K,
    hop: int = HOP_24K,
    size: int = 2048,
    frame_extra_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-frame <= 2 kHz pitch-cycle coherence via zero-padded per-frame FFT lowpass & sub-sample lag."""
    n_frames = f0_hz.shape[1]
    f0_det = f0_hz.detach().float()
    active = (voiced.detach() > 0.5) & torch.isfinite(f0_det) & (f0_det >= 65.0) & (f0_det <= 1200.0)
    if frame_extra_mask is not None:
        active = active & (frame_extra_mask.detach() > 0.5)
    fundamental = torch.where(active, f0_det, torch.full_like(f0_det, 220.0))
    sample_mask = active.repeat_interleave(hop, dim=1)
    clean = _clean_audio(waveform, sample_mask)

    supported = _visible_windows(sample_mask, size, hop, n_frames)
    blocks = F.pad(clean, (size // 2, size // 2)).unfold(-1, size, hop)[:, :n_frames, :]
    blocks = torch.where(supported[..., None], blocks, torch.zeros_like(blocks))

    spec = torch.fft.rfft(blocks, n=2 * size)
    freqs = torch.fft.rfftfreq(2 * size, 1.0 / float(sample_rate), device=waveform.device)
    signal = torch.fft.irfft(spec * (freqs <= 2000.0), n=2 * size)[..., :size]

    guard = min(96, size // 8)
    base = torch.arange(guard, size - guard, device=waveform.device, dtype=torch.float32)
    lag = float(sample_rate) / fundamental  # (B, T)
    positions = base.view(1, 1, -1) + lag[..., None]
    pairs = (positions < float(size - guard - 1)) & supported[..., None]
    left = positions.floor().long().clamp(0, size - 1)
    right = (left + 1).clamp_max(size - 1)
    frac = (positions - left.to(positions.dtype)).clamp(0.0, 1.0)
    shifted = torch.lerp(signal.gather(-1, left), signal.gather(-1, right), frac)

    a = signal[..., guard : size - guard]
    w = pairs.float()
    cnt = w.sum(-1).clamp_min(1.0)
    a = a - (a * w).sum(-1, keepdim=True) / cnt[..., None]
    b = shifted - (shifted * w).sum(-1, keepdim=True) / cnt[..., None]
    aa = (a.square() * w).sum(-1) / cnt
    bb = (b.square() * w).sum(-1) / cnt
    corr = (a * b * w).sum(-1) / cnt
    corr = corr / (aa.clamp_min(1e-10).sqrt() * bb.clamp_min(1e-10).sqrt())

    supported = supported & (pairs.sum(-1) >= lag.ceil().clamp_min(2).long())
    valid = supported & (aa > 1e-10) & (bb > 1e-10)
    return torch.where(valid, corr.clamp(-1.0, 1.0), torch.zeros_like(corr)), valid, supported


def lf_cycle_coherence_loss_24k(
    pred_wav: torch.Tensor,
    target_wav: torch.Tensor,
    f0_hz: torch.Tensor,
    voiced: torch.Tensor,
    *,
    sample_rate: int = SR_24K,
    hop: int = HOP_24K,
    frame_extra_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """One-sided <= 2 kHz pitch-cycle coherence loss: penalizes only when pred falls below GT."""
    p_coh, _, supported = _lf_cycle_coherence_frames(
        pred_wav, f0_hz, voiced, sample_rate=sample_rate, hop=hop, frame_extra_mask=frame_extra_mask
    )
    with torch.no_grad():
        y_coh, y_valid, _ = _lf_cycle_coherence_frames(
            target_wav.detach(), f0_hz, voiced, sample_rate=sample_rate, hop=hop, frame_extra_mask=frame_extra_mask
        )
    excess = (y_coh - p_coh).clamp_min(0.0)
    return _weighted_mean(F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=0.05, reduction="none"), supported & y_valid)


def apply_non_f0_m33_micro_jitter(
    m33_norm: torch.Tensor,
    *,
    std_min: float = 0.01,
    std_max: float = 0.02,
    freeze_mask: torch.Tensor | None = None,
    prob: float = 0.65,
) -> torch.Tensor:
    """Apply subtle Gaussian jitter in [-1, 1] encoded M33 space without touching F0/voiced/silence/closures.

    Args:
        m33_norm: `(B, T, 33)` float32 in `[-1, 1]`.
        freeze_mask: Optional `(B, T)` bool tensor where jitter MUST be zero (e.g., silence or stop closures).
    """
    if std_max <= 0.0 or prob <= 0.0:
        return m33_norm
    bsz, t_len, dim = m33_norm.shape
    device = m33_norm.device
    apply_b = (torch.rand((bsz, 1, 1), device=device) < float(prob)).float()
    sigma = torch.empty((bsz, 1, 1), device=device).uniform_(float(std_min), float(std_max)) * apply_b
    noise = torch.randn((bsz, t_len, dim), device=device, dtype=m33_norm.dtype) * sigma
    # Protect RA / PR sign transitions lightly: keep jitter strictly bounded and zero on frozen frames
    if freeze_mask is not None:
        noise = noise * (~freeze_mask).unsqueeze(-1).to(noise.dtype)
    return (m33_norm + noise).clamp(-1.0, 1.0)


def compute_paired_asp_decouple_loss(
    gen: Any,
    m_base: torch.Tensor,
    f0_base: torch.Tensor,
    v_base: torch.Tensor,
    spk_base: torch.Tensor,
    exc_log_mag_base: torch.Tensor,
    har_base: torch.Tensor,
    nlm_base: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Single-factor ASP_G decoupling loss sharing exact excitation/RNG state with clean base forward.

    Modifies ONLY `ASP_G` (and optionally `ASP_TILT`) while locking `CA/XB/XT/RA/SKEW/REG/tract20`:
      1. `noise_log_mag` (1.5-10 kHz) must rise monotonically relative to clean base, while keeping
         natural 6-12 kHz rolloff (no flat harsh white hiss).
      2. Harmonic `log_mag` below 3.5 kHz must stay anchored to `har_base.detach()` (prevents ASP_G
         from spuriously collapsing harmonic vowels or distorting formants).
    """
    bsz, t_len, _ = m_base.shape
    device = m_base.device
    pr_pa = 0.5 * (m_base[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
    asp_01 = 0.5 * (m_base[..., IDX["ASP_G"]].clamp(-1.0, 1.0) + 1.0)
    ca_phys = m_base[..., IDX["CA"]].clamp(-1.0, 1.0) * 0.25
    clean_v = (v_base > 0.5) & (pr_pa >= 180.0) & (asp_01 <= 0.12) & (ca_phys <= 0.04)
    if int(clean_v.sum().item()) < 8:
        return m_base.new_zeros((), dtype=torch.float32)

    m_cf = m_base.detach().clone()
    asp_targets = torch.tensor(
        [float(rng.uniform(0.35, 0.72)) for _ in range(bsz)],
        device=device,
        dtype=torch.float32,
    )
    asp_norm_tgt = (2.0 * asp_targets - 1.0).view(bsz, 1)
    m_cf[..., IDX["ASP_G"]] = torch.where(clean_v, asp_norm_tgt.expand(bsz, t_len), m_cf[..., IDX["ASP_G"]])

    # Share exact `exc_log_mag_base` so head-space response isolates neural ASP_G routing cleanly
    har_cf, _, _, _, _, nlm_cf, _ = gen.predict_heads(
        m_cf, f0_base.detach(), v_base.detach(), spk_base.detach(), exc_log_mag_base.detach()
    )
    clean_100 = F.pad(
        F.interpolate(clean_v.float().unsqueeze(1), scale_factor=2.0, mode="linear", align_corners=False),
        (0, 1),
        mode="replicate",
    )  # (B, 1, 2T+1)
    w_m = (clean_100 > 0.7).float()
    w_sum = w_m.sum()
    if float(w_sum.item()) < 2.0:
        return m_base.new_zeros((), dtype=torch.float32)

    # 1) Harmonic preservation (< 3.5 kHz, bins 1..150 @ 24k/1024): prevent ASP_G from collapsing voiced vowel body
    l_har_keep = (
        F.smooth_l1_loss(har_cf[:, 1:150, :], har_base.detach()[:, 1:150, :], beta=0.25, reduction="none") * w_m
    ).sum() / (w_sum.clamp_min(1.0) * 149.0)

    # 2) Monotonic noise-head response in 1.5-8 kHz (bins 64..341): delta rises smoothly with asp_targets
    target_lift = (0.9 + 1.8 * asp_targets).view(bsz, 1, 1)  # ~1.5..2.2 log units (~13..19 dB over clean modal floor)
    actual_lift = nlm_cf[:, 64:341, :] - nlm_base.detach()[:, 64:341, :]
    l_noi_rise = (F.relu(target_lift - actual_lift) * w_m).sum() / (w_sum.clamp_min(1.0) * 277.0)

    # 3) Natural warm HF rolloff guard: 8-12 kHz mean must not exceed 2-6 kHz mean + 0.35 log units
    mid_noi = nlm_cf[:, 85:256, :].mean(dim=1, keepdim=True)
    hi_noi = nlm_cf[:, 341:512, :].mean(dim=1, keepdim=True)
    l_noi_roll = (F.relu(hi_noi - (mid_noi + 0.35)) * w_m).sum() / w_sum.clamp_min(1.0)

    return 1.2 * l_har_keep + 0.6 * l_noi_rise + 0.5 * l_noi_roll


@torch.inference_mode()
def measure_singing_highf0_metrics_24k(
    pred_wav: torch.Tensor,
    gt_wav: torch.Tensor,
    f0_hz: torch.Tensor,
    voiced: torch.Tensor,
    *,
    sample_rate: int = SR_24K,
    hop: int = HOP_24K,
    hi_f0_thresh: float = 300.0,
) -> dict[str, float]:
    """Compute held-out singing acoustic diagnostics (full voiced + high-F0 >= 300 Hz slice)."""
    n_frames = f0_hz.shape[1]
    f0_f = f0_hz.float()
    active = (voiced > 0.5) & torch.isfinite(f0_f) & (f0_f >= 65.0) & (f0_f <= 1200.0)
    hi_mask = active & (f0_f >= float(hi_f0_thresh))
    fundamental = torch.where(active, f0_f, torch.full_like(f0_f, 220.0))
    sample_mask = active.repeat_interleave(hop, dim=1)
    support = _visible_windows(sample_mask, 2048, hop, n_frames)

    p_spec = _stft_mag(_clean_audio(pred_wav, sample_mask), 2048, hop, n_frames)
    y_spec = _stft_mag(_clean_audio(gt_wav, sample_mask), 2048, hop, n_frames)
    pp, _ = _spectral_stats_24k(p_spec, fundamental, support, sample_rate, 2048)
    yp, _ = _spectral_stats_24k(y_spec, fundamental, support, sample_rate, 2048)

    p_coh, p_cv, _ = _lf_cycle_coherence_frames(pred_wav, f0_hz, voiced, sample_rate=sample_rate, hop=hop)
    y_coh, y_cv, _ = _lf_cycle_coherence_frames(gt_wav, f0_hz, voiced, sample_rate=sample_rate, hop=hop)

    def _masked_mean(t: torch.Tensor, m: torch.Tensor) -> float:
        if not bool(m.any()):
            return float("nan")
        return float(t[m].mean().item())

    out: dict[str, float] = {}
    for prefix, sub_m in (("all", torch.ones_like(active)), ("hi300", hi_mask)):
        m24 = support & yp["valid_2_4p5k"] & sub_m
        m410 = support & yp["valid_4p5_10k"] & sub_m
        mtilt = support & yp["valid"] & sub_m
        mcoh = p_cv & y_cv & sub_m
        out[f"{prefix}_pvr_2_4p5k_pred"] = round(_masked_mean(pp["pvr_2_4p5k_db"], m24), 2)
        out[f"{prefix}_pvr_2_4p5k_gt"] = round(_masked_mean(yp["pvr_2_4p5k_db"], m24), 2)
        out[f"{prefix}_pvr_4p5_10k_pred"] = round(_masked_mean(pp["pvr_4p5_10k_db"], m410), 2)
        out[f"{prefix}_pvr_4p5_10k_gt"] = round(_masked_mean(yp["pvr_4p5_10k_db"], m410), 2)
        out[f"{prefix}_lf_coh_pred"] = round(_masked_mean(p_coh, mcoh), 4)
        out[f"{prefix}_lf_coh_gt"] = round(_masked_mean(y_coh, mcoh), 4)
        out[f"{prefix}_h1_h2_mae_db"] = round(_masked_mean((pp["h1_h2_db"] - yp["h1_h2_db"]).abs(), mtilt), 2)
        out[f"{prefix}_h1_a3_mae_db"] = round(_masked_mean((pp["h1_a3_db"] - yp["h1_a3_db"]).abs(), mtilt), 2)
    return out


if __name__ == "__main__":
    # Self-test numerical finiteness, zero-padding safety, and VJP backprop
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T = 2, 100
    L = T * HOP_24K
    t = torch.arange(L, device=dev, dtype=torch.float32) / float(SR_24K)
    f0 = torch.full((B, T), 440.0, device=dev)
    f0[1] = 220.0
    v = torch.ones((B, T), device=dev)
    v[:, :10] = 0.0
    v[:, 90:] = 0.0
    gt = torch.stack([
        0.5 * torch.sin(2 * math.pi * 440.0 * t) + 0.25 * torch.sin(2 * math.pi * 880.0 * t) + 0.1 * torch.sin(2 * math.pi * 2640.0 * t),
        0.5 * torch.sin(2 * math.pi * 220.0 * t) + 0.2 * torch.sin(2 * math.pi * 660.0 * t) + 0.1 * torch.sin(2 * math.pi * 3080.0 * t),
    ])
    pred = (gt + 0.03 * torch.randn_like(gt)).detach().requires_grad_(True)
    lv, lt = interharmonic_valley_and_tilt_loss_24k(pred, gt, f0, v)
    lc = lf_cycle_coherence_loss_24k(pred, gt, f0, v)
    tot = lv + lt + lc
    tot.backward()
    assert torch.isfinite(lv) and torch.isfinite(lt) and torch.isfinite(lc)
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and float(pred.grad.abs().sum()) > 0.0
    # Zero voiced frames must return finite 0 without NaN
    v_zero = torch.zeros_like(v)
    lv0, lt0 = interharmonic_valley_and_tilt_loss_24k(pred.detach().requires_grad_(True), gt, f0, v_zero)
    lc0 = lf_cycle_coherence_loss_24k(pred.detach().requires_grad_(True), gt, f0, v_zero)
    assert float(lv0) == 0.0 and float(lt0) == 0.0 and float(lc0) == 0.0
    m = measure_singing_highf0_metrics_24k(pred.detach(), gt, f0, v)
    print("core23_singing_losses self-test PASS:", {"lv": float(lv), "lt": float(lt), "lc": float(lc), **m})
