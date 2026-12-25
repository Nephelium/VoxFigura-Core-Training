"""Stage 2B Model: Tract2Vox-M33-24k (Conformer-Glottis-Vocos 24kHz) + Bandwidth-Masking GAN.

Architecture (confirmed by user):
  - Input: 33-dim M33 motor controls (50 Hz) + external wide-range F0_pulse (20..1200 Hz) + voiced + 512-d Vox2Spk-v3 emb
  - Excitation prior: 24 kHz Glottis-NSF v4+ (float64 cumulative phase, 1..16 Nyquist-masked harmonics,
    SKEW/REG harmonic tilt, explicit DP 0.5x & 1/3x subharmonic gate, per-cycle independent SHIM modulation,
    0..12 kHz dual-band ASP_G/ASP_TILT turbulence noise)
  - Backbone: 6-layer 50 Hz Conformer (dim=320, 8 heads, k=15, GroupNorm) with 6-stage Speaker FiLM
  - Waveform decoder: 24 kHz Complex STFT Vocos head + iSTFT (n_fft=1536, hop=480, Hann window)
    with residual excitation log-magnitude fusion and unconstrained unit-circle phase (no hard harmonic lock)
  - Losses & Discriminators:
      * 24 kHz full-band Multi-Scale Mel (0..12 kHz) + 24 kHz MPD + 24 kHz MR-STFT (for native >=22.05k corpora only)
      * 16 kHz bandwidth-masked Multi-Scale Mel (0..7.6 kHz) + 16 kHz MR-STFT (for 16k corpora only)
      * Differentiable 24k -> 16k bandlimited FFT resampler for cycle-consistency & 16k sub-discriminator
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_BUNDLE = REPO_ROOT / "engine" / "model_bundle" / "src"
for p in (str(ROOT), str(TT3_BUNDLE)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from m33_contract import F0_WIDE_MAX, F0_WIDE_MIN, M33_INDEX as IDX  # noqa: E402
from tt3.models import ConformerBlock  # noqa: E402

SR_24K = 24000
HOP_24K = 480        # 20 ms @ 24 kHz (50 Hz control frame rate)
HOP_STFT_24K = 240   # 10 ms @ 24 kHz (100 Hz Vocos synthesis hop -> eliminates 50 Hz buzz!)
N_FFT_24K = 1024     # 42.7 ms window @ 24 kHz (513 freq bins, 76.6% overlap-add matching Vocos)
SR_16K = 16000
HOP_16K = 320
LRELU_SLOPE = 0.1


def resample_24k_to_16k_torch(wav_24k: torch.Tensor) -> torch.Tensor:
    """Differentiable exact 3:2 bandlimited FFT downsampler (24 kHz -> 16 kHz, matched 7.5-8.0 kHz roll-off)."""
    B, L24 = wav_24k.shape
    L16 = (L24 * 2) // 3
    spec = torch.fft.rfft(wav_24k.float(), dim=-1)
    n_bins_16 = L16 // 2 + 1
    spec_16 = spec[:, :n_bins_16].clone()
    taper = max(8, n_bins_16 // 16)
    w = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, taper, device=wav_24k.device)))
    spec_16[:, -taper:] = spec_16[:, -taper:] * w.unsqueeze(0)
    wav_16k = torch.fft.irfft(spec_16, n=L16, dim=-1) * (float(L16) / float(L24))
    return wav_16k


def lowpass_16k_matched(wav_16k: torch.Tensor) -> torch.Tensor:
    """Apply the identical 7.5-8.0 kHz raised-cosine roll-off to real 16 kHz audio so mrd_16k never creates an 8 kHz notch/whistle."""
    B, L16 = wav_16k.shape
    spec_16 = torch.fft.rfft(wav_16k.float(), dim=-1)
    n_bins_16 = spec_16.shape[-1]
    taper = max(8, n_bins_16 // 16)
    w = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, taper, device=wav_16k.device)))
    spec_16 = spec_16.clone()
    spec_16[:, -taper:] = spec_16[:, -taper:] * w.unsqueeze(0)
    return torch.fft.irfft(spec_16, n=L16, dim=-1)


class SpeakerFiLM(nn.Module):
    """Speaker FiLM affine modulation (gamma, beta) injected into each Conformer layer."""

    def __init__(self, spk_dim: int = 512, hidden: int = 320) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(spk_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * 2),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x: torch.Tensor, spk_emb: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C), spk_emb: (B, 512)
        gb = self.proj(spk_emb).unsqueeze(1)  # (B, 1, 2C)
        gamma, beta = gb.chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


def _fill_unvoiced_f0_smooth(f0_hz: torch.Tensor, voiced: torch.Tensor) -> torch.Tensor:
    """Carry nearest voiced F0 smoothly across unvoiced gaps (eliminates 125 Hz syllable-end chirps!)."""
    f0 = f0_hz.float().clamp(F0_WIDE_MIN, F0_WIDE_MAX)
    v = voiced > 0.5
    B, T = f0.shape
    if T <= 1:
        return torch.where(v, f0, torch.full_like(f0, 120.0))
    idx = torch.arange(T, device=f0.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    # Forward nearest-voiced index
    fwd_idx = torch.where(v, idx, torch.full_like(idx, -1))
    fwd_idx = torch.cummax(fwd_idx, dim=1).values
    # Backward nearest-voiced index
    rev_v = torch.flip(v, dims=[1])
    rev_idx = torch.where(rev_v, idx, torch.full_like(idx, -1))
    rev_idx = torch.cummax(rev_idx, dim=1).values
    bwd_idx = (T - 1) - torch.flip(rev_idx, dims=[1])
    bwd_valid = torch.flip(rev_idx, dims=[1]) >= 0
    fwd_valid = fwd_idx >= 0
    # Gather forward & backward F0
    f0_fwd = torch.gather(f0, 1, fwd_idx.clamp(0, T - 1))
    f0_bwd = torch.gather(f0, 1, bwd_idx.clamp(0, T - 1))
    both = fwd_valid & bwd_valid
    # Smooth linear bridge between left & right voiced F0 across short gaps
    dist_l = (idx - fwd_idx).clamp(min=0).float()
    dist_r = (bwd_idx - idx).clamp(min=0).float()
    alpha = dist_l / (dist_l + dist_r + 1e-6)
    f0_bridge = (1.0 - alpha) * f0_fwd + alpha * f0_bwd
    filled = torch.where(
        v, f0,
        torch.where(both, f0_bridge, torch.where(fwd_valid, f0_fwd, torch.where(bwd_valid, f0_bwd, torch.full_like(f0, 120.0)))),
    )
    return filled.clamp(F0_WIDE_MIN, F0_WIDE_MAX)


class GlottisNSF24k(nn.Module):
    """24 kHz Glottis-NSF v4+ explicit physical excitation source for M33 controls."""

    def __init__(self, sr: int = SR_24K, hop: int = HOP_24K, n_harmonics: int = 64) -> None:
        super().__init__()
        self.sr = int(sr)
        self.hop = int(hop)
        self.n_harmonics = int(n_harmonics)
        harm_k = torch.arange(1, self.n_harmonics + 1, dtype=torch.float32).view(1, self.n_harmonics, 1)
        self.register_buffer("harm_k", harm_k, persistent=False)
        # Smooth cosine roll-off on top 12 harmonics (52..64) eliminates any sharp 64*125=8000 Hz cliff!
        taper = torch.ones(self.n_harmonics, dtype=torch.float32)
        if self.n_harmonics >= 16:
            k0 = self.n_harmonics - 12
            u = torch.linspace(0.0, math.pi, self.n_harmonics - k0, dtype=torch.float32)
            taper[k0:] = 0.5 * (1.0 + torch.cos(u))
        self.register_buffer("harm_taper", taper.view(1, self.n_harmonics, 1), persistent=False)
        self.harm_mix = nn.Conv1d(self.n_harmonics, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            # Smooth 1/k natural glottal roll-off across 1..64 harmonics (covers full 0..12 kHz even for deep male F0!)
            w = 1.0 / torch.arange(1, self.n_harmonics + 1, dtype=torch.float32)
            w = w / w.sum()
            self.harm_mix.weight.copy_(w.view(1, self.n_harmonics, 1))
        self.sub_gain = nn.Parameter(torch.tensor(0.35))
        self.asp_gain = nn.Parameter(torch.tensor(0.25))
        self.unv_gain = nn.Parameter(torch.tensor(0.08))

    @torch.amp.autocast("cuda", enabled=False)
    def forward(
        self,
        m33_norm: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize 24 kHz excitation waveform (B, T * 480) strictly in fp32 (zero bf16 truncation)."""
        m33_norm = m33_norm.float()
        f0_hz = f0_hz.float()
        voiced = voiced.float()
        B, T, _ = m33_norm.shape
        L = T * self.hop
        device = m33_norm.device

        # Denormalize key source controls from [-1, 1] to physical [0, 1] ranges
        pr_01 = ((m33_norm[..., IDX["PR"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        ra_01 = ((m33_norm[..., IDX["RA"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        dp_01 = ((m33_norm[..., IDX["DP"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        skew_m11 = m33_norm[..., IDX["SKEW"]].clamp(-1.0, 1.0)
        reg_01 = ((m33_norm[..., IDX["REG"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        asp_g = ((m33_norm[..., IDX["ASP_G"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        asp_tilt = m33_norm[..., IDX["ASP_TILT"]].clamp(-1.0, 1.0)
        shim_01 = ((m33_norm[..., IDX["SHIM"]] + 1.0) * 0.5).clamp(0.0, 1.0)

        v_gate = (voiced.float().clamp(0.0, 1.0) * ra_01 * (pr_01 > 0.02).float()).clamp(0.0, 1.0)
        f0_safe = _fill_unvoiced_f0_smooth(f0_hz, voiced)

        # Upsample 50 Hz -> 24 kHz smoothly
        def _up(t_bt: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t_bt.unsqueeze(1).float(), size=L, mode="linear", align_corners=False)

        f0_up = _up(f0_safe)             # (B, 1, L)
        v_up = _up(v_gate)               # (B, 1, L)
        pr_up = _up(pr_01)               # (B, 1, L)
        dp_up = _up(dp_01)               # (B, 1, L)
        skew_up = _up(skew_m11)          # (B, 1, L)
        reg_up = _up(reg_01)             # (B, 1, L)
        asp_g_up = _up(asp_g)            # (B, 1, L)
        asp_t_up = _up(asp_tilt)         # (B, 1, L)
        shim_up = _up(shim_01)           # (B, 1, L)

        # Float64 cumulative phase for zero phase drift across wide 20..1200 Hz F0
        step_cycles = (f0_up / float(self.sr)).to(torch.float64)
        cum_cycles = torch.cumsum(step_cycles, dim=-1)  # (B, 1, L)
        if self.training:
            rand_phi = torch.rand((B, 1, 1), device=device, dtype=torch.float64)
            cum_cycles = cum_cycles + rand_phi

        # 1..64 harmonics with Nyquist anti-aliasing, smooth top-12 cosine taper & SKEW/REG spectral tilt
        freqs = f0_up * self.harm_k.to(device=device, dtype=torch.float32)  # (B, H, L)
        nyq_mask = torch.clamp((0.48 * self.sr - freqs) / (0.04 * self.sr), 0.0, 1.0)
        tilt_slope = (0.045 + 0.07 * reg_up - 0.03 * skew_up).clamp(0.015, 0.16)  # (B, 1, L)
        tilt_w = torch.exp(-tilt_slope * (self.harm_k.to(device=device) - 1.0)) * self.harm_taper.to(device=device)

        frac_cycles = torch.remainder(cum_cycles, 1.0).float()  # (B, 1, L) exact zero-drift phase in [0, 1)
        harm_phase = (2.0 * math.pi) * (frac_cycles * self.harm_k.to(device=device, dtype=torch.float32))
        # Creaky impulse sharpness blend: modal voice (DP=0, F0>=75) stays 100% sin(); creaky/low-F0 blends sharp cos() impulses!
        creak_imp = (dp_up * 0.9 + ((75.0 - f0_up).clamp(0.0, 55.0) / 55.0) * 0.65).clamp(0.0, 0.70)
        harm_basis = (1.0 - creak_imp) * torch.sin(harm_phase) + creak_imp * torch.cos(harm_phase)
        harm_waves = harm_basis * nyq_mask * tilt_w
        exc_harm = self.harm_mix(harm_waves)  # (B, 1, L)

        # Explicit DP subharmonic modulation (0.5x & 1/3x F0, strictly 0 when DP == 0!)
        sub_g = self.sub_gain.clamp(0.08, 1.2)
        asp_g_scale = self.asp_gain.clamp(0.08, 1.2)
        unv_g = self.unv_gain.clamp(0.02, 0.5)
        p_half = (2.0 * math.pi) * torch.remainder(cum_cycles * 0.5, 1.0).float()
        p_third = (2.0 * math.pi) * torch.remainder(cum_cycles / 3.0, 1.0).float()
        sub_wave = (0.75 * torch.sin(p_half) + 0.25 * torch.sin(p_third)) * (dp_up * sub_g)
        # Also apply physical odd-even cycle amplitude alternation matching G2019 doublePulsing!
        odd_even_mod = 1.0 - 0.45 * dp_up * (0.5 * (1.0 - torch.cos(p_half)))

        # Per-cycle independent random SHIM amplitude modulation (exact physical parity with G2019-SHIM!)
        cycle_idx = torch.remainder(torch.floor(cum_cycles).long(), 4096)  # (B, 1, L)
        rand_table = torch.rand((B, 1, 4096), device=device, dtype=torch.float32) * 2.0 - 1.0
        cycle_rand = torch.gather(rand_table, dim=-1, index=cycle_idx)
        shim_mod = 1.0 + 0.22 * shim_up * cycle_rand

        voiced_exc = (exc_harm * odd_even_mod * shim_mod + sub_wave) * v_up * (0.3 + 0.7 * pr_up)

        # Dual-band 0..12 kHz ASP turbulence noise (dark low-mid vs bright >4 kHz controlled by ASP_TILT)
        w_noise = torch.randn((B, 1, L), device=device, dtype=torch.float32)
        hi_noise = w_noise - F.avg_pool1d(F.pad(w_noise, (2, 2), mode="reflect"), kernel_size=5, stride=1)
        lo_noise = w_noise - hi_noise
        bright_mix = ((asp_t_up + 1.0) * 0.5).clamp(0.0, 1.0)
        shaped_asp = (bright_mix * hi_noise + (1.0 - bright_mix) * lo_noise) * (asp_g_up * pr_up * asp_g_scale)
        unvoiced_noise = hi_noise * ((1.0 - v_up) * pr_up * unv_g)

        exc = (voiced_exc + shaped_asp + unvoiced_noise).squeeze(1)
        return exc.clamp(-1.5, 1.5)


def compute_v3_voicing_gate(
    m33_norm: torch.Tensor,
    voiced: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared V3.1 physical voicing gate (50 Hz) used by GlottisNSF24kV3, Vocos harmonic gate, and ONNX wrapper.

    Returns `(v_gate, creak_rescue, v_eff)` each `(B, T)` float32 in `[0, 1]`:
      - Pure whisper `W` & voiceless fricatives (`voiced=0, DP~0`): `v_eff = 0 -> v_gate = 0.0` (100% stochastic noise!).
      - Voiced breathy `V̤` (`voiced=1, RA in [-0.15, +0.30]`): smooth positive `ra_drive` preserves soft low F0/H2
        while giving `noise_mag_head` wide room for 1.5-12 kHz breath turbulence.
      - Irregular vocal fry `C / V̰ / V̰̣` (`DP >= 0.12, RA >= 0.12, PR > 0.08`): `creak_rescue` restores pulses
        when external F0 tracker drops `voiced=0`.
    """
    pr_01 = ((m33_norm[..., IDX["PR"]].float() + 1.0) * 0.5).clamp(0.0, 1.0)
    ra_raw = m33_norm[..., IDX["RA"]].float().clamp(-1.0, 1.0)
    dp_01 = ((m33_norm[..., IDX["DP"]].float() + 1.0) * 0.5).clamp(0.0, 1.0)
    v_in = voiced.float().clamp(0.0, 1.0)

    creak_rescue = (
        ((dp_01 - 0.10) / 0.16).clamp(0.0, 1.0)
        * ((ra_raw - 0.10) / 0.18).clamp(0.0, 1.0)
        * (pr_01 > 0.08).float()
    )
    v_eff = torch.maximum(v_in, creak_rescue)
    ra_drive = ((ra_raw + 0.25) / 1.25).clamp(0.0, 1.0)
    v_gate = (v_eff * ra_drive * (pr_01 > 0.02).float()).clamp(0.0, 1.0)
    return v_gate, creak_rescue, v_eff


class GlottisNSF24kV3(nn.Module):
    """V3.1-Phonation Dual-Stream 24 kHz physical excitation source for M33 controls.

    Fixes all V2-Clean VoQS excitation bottlenecks with zero collapsing global noise scalars:
      1. Smooth physical RA drive `clamp((RA + 0.25)/1.25, 0, 1)` paired with `v_eff` so pure whisper `W`
         (`voiced=0, DP=0`) has strictly `0` harmonic buzz while voiced breathy `V̤` (`RA ~ -0.06..+0.25`) keeps
         warm low harmonics alongside full-band stochastic breath noise.
      2. Soft irregular-creak voicing rescue when `DP >= 0.10` & `RA >= 0.10` & `PR > 0.08` indicate vocal fry
         even if external F0 tracker dropped `voiced=0` (keeps pure whisper `W` and voiceless fricatives strictly `0`).
      3. Smooth analytical 1/k^0.85 glottal roll-off + top-12 cosine taper (eliminates unconstrained 63rd
         harmonic 8 kHz spike!).
      4. Sharp zero-phase cosine glottal-closure impulse blend + strong odd-even DP modulation (up to 82%
         alternation -> broadband 0.5x/1.5x/2.5x subharmonics) + high-F0 1/3x creaky-falsetto modulation +
         per-cycle SHIM + smooth 100 Hz FL/creak micro-jitter.
      5. Returns SEPARATE `(exc_har, exc_noi)` 24 kHz streams so the physically gated Vocos head controls per-bin
         HNR(f, t) with true independent stochastic phase for breathy/whispery/whisper turbulence!
    """

    def __init__(
        self,
        sr: int = SR_24K,
        hop: int = HOP_24K,
        n_harmonics: int = 64,
        *,
        v3_clean: bool = False,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.hop = int(hop)
        self.n_harmonics = int(n_harmonics)
        self.v3_clean = bool(v3_clean)
        self.w_imp_decay = 0.055 if self.v3_clean else 0.022
        self.jit_fl = 0.015 if self.v3_clean else 0.025
        self.jit_dp = 0.032 if self.v3_clean else 0.055
        self.jit_rescue = 0.045 if self.v3_clean else 0.080
        self.jit_cap = 0.085 if self.v3_clean else 0.140
        harm_k = torch.arange(1, self.n_harmonics + 1, dtype=torch.float32).view(1, self.n_harmonics, 1)
        self.register_buffer("harm_k", harm_k, persistent=False)
        taper = torch.ones(self.n_harmonics, dtype=torch.float32)
        if self.n_harmonics >= 16:
            k0 = self.n_harmonics - 12
            u = torch.linspace(0.0, math.pi, self.n_harmonics - k0, dtype=torch.float32)
            taper[k0:] = 0.5 * (1.0 + torch.cos(u))
        self.register_buffer("harm_taper", taper.view(1, self.n_harmonics, 1), persistent=False)
        # Fixed smooth analytical glottal roll-off (zero unconstrained per-harmonic 8 kHz spikes)
        w_modal = 1.0 / torch.pow(torch.arange(1, self.n_harmonics + 1, dtype=torch.float32), 0.85)
        w_modal = w_modal / w_modal.sum()
        self.register_buffer("w_modal", w_modal.view(1, self.n_harmonics, 1), persistent=False)
        # Natural glottal-closure impulse roll-off: V3.2 uses exp(-0.055*(k-1)) to keep woody <4 kHz pulses without 6-12 kHz metallic buzz!
        w_imp = torch.exp(-self.w_imp_decay * (torch.arange(1, self.n_harmonics + 1, dtype=torch.float32) - 1.0))
        w_imp = w_imp / w_imp.sum()
        self.register_buffer("w_imp", w_imp.view(1, self.n_harmonics, 1), persistent=False)

    @torch.amp.autocast("cuda", enabled=False)
    def forward(
        self,
        m33_norm: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        *,
        jit_rand_100hz: torch.Tensor | None = None,
        shim_rand_table: torch.Tensor | None = None,
        w_noise: torch.Tensor | None = None,
        init_phase: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(exc_har, exc_noi)` each `(B, T * 480)` strictly in fp32."""
        m33_norm = m33_norm.float()
        f0_hz = f0_hz.float()
        voiced = voiced.float()
        B, T, _ = m33_norm.shape
        L = T * self.hop
        device = m33_norm.device

        pr_01 = ((m33_norm[..., IDX["PR"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        fl_01 = ((m33_norm[..., IDX["FL"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        dp_01 = ((m33_norm[..., IDX["DP"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        skew_m11 = m33_norm[..., IDX["SKEW"]].clamp(-1.0, 1.0)
        reg_01 = ((m33_norm[..., IDX["REG"]] + 1.0) * 0.5).clamp(0.0, 1.0)
        shim_01 = ((m33_norm[..., IDX["SHIM"]] + 1.0) * 0.5).clamp(0.0, 1.0)

        v_in = voiced.clamp(0.0, 1.0)
        v_gate, creak_rescue, _ = compute_v3_voicing_gate(m33_norm, voiced)

        f0_filled = _fill_unvoiced_f0_smooth(f0_hz, voiced)
        # If creak_rescue triggered on frames without a nearby low F0 (fallback 120 Hz), pull toward 42-58 Hz fry rate
        f0_fry_cap = (58.0 - 20.0 * dp_01).clamp(32.0, 62.0)
        is_rescued_only = (v_in < 0.5) & (creak_rescue > 0.05) & (f0_filled > 95.0)
        f0_safe = torch.where(is_rescued_only, f0_fry_cap, f0_filled)

        def _up(t_bt: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t_bt.unsqueeze(1).float(), size=L, mode="linear", align_corners=False)

        f0_up = _up(f0_safe)             # (B, 1, L)
        v_up = _up(v_gate)               # (B, 1, L)
        pr_up = _up(pr_01)               # (B, 1, L)
        fl_up = _up(fl_01)               # (B, 1, L)
        dp_up = _up(dp_01)               # (B, 1, L)
        skew_up = _up(skew_m11)          # (B, 1, L)
        reg_up = _up(reg_01)             # (B, 1, L)
        shim_up = _up(shim_01)           # (B, 1, L)
        rescue_up = _up(creak_rescue)    # (B, 1, L)

        # Smooth 100 Hz micro-jitter for organic creak / flutter (strictly 0 when FL & DP & rescue are low)
        if jit_rand_100hz is None:
            jit_rand_100hz = torch.randn((B, 1, T * 2), device=device, dtype=torch.float32)
        jit_up = F.interpolate(jit_rand_100hz.float(), size=L, mode="linear", align_corners=False).clamp(-2.0, 2.0)
        jit_depth = (
            self.jit_fl * (fl_up - 0.25).clamp(0.0, 0.75)
            + self.jit_dp * dp_up
            + self.jit_rescue * rescue_up
        ).clamp(0.0, self.jit_cap)
        f0_jit = (f0_up * (1.0 + jit_depth * jit_up)).clamp(F0_WIDE_MIN, F0_WIDE_MAX)

        step_cycles = (f0_jit / float(self.sr)).to(torch.float64)
        cum_cycles = torch.cumsum(step_cycles, dim=-1)  # (B, 1, L)
        if init_phase is not None:
            cum_cycles = cum_cycles + init_phase.to(device=device, dtype=torch.float64)
        elif self.training:
            rand_phi = torch.rand((B, 1, 1), device=device, dtype=torch.float64)
            cum_cycles = cum_cycles + rand_phi

        hk = self.harm_k.to(device=device, dtype=torch.float32)
        ht = self.harm_taper.to(device=device, dtype=torch.float32)
        freqs = f0_jit * hk  # (B, H, L)
        nyq_mask = torch.clamp((0.48 * self.sr - freqs) / (0.04 * self.sr), 0.0, 1.0)
        tilt_slope = (0.042 + 0.075 * reg_up - 0.028 * skew_up).clamp(0.015, 0.16)
        tilt_w = torch.exp(-tilt_slope * (hk - 1.0)) * ht

        frac_cycles = torch.remainder(cum_cycles, 1.0).float()
        harm_phase = (2.0 * math.pi) * (frac_cycles * hk)

        # Modal smooth harmonics vs sharp phase-locked glottal closure impulse (preserves 8x+ crest via Vocos iSTFT!)
        modal_harm = (torch.sin(harm_phase) * nyq_mask * tilt_w * self.w_modal.to(device=device)).sum(dim=1, keepdim=True)
        imp_harm = (torch.cos(harm_phase) * nyq_mask * ht * self.w_imp.to(device=device)).sum(dim=1, keepdim=True)
        creak_amt = (dp_up * 1.15 + ((78.0 - f0_jit).clamp(0.0, 58.0) / 58.0) * 0.85 + rescue_up * 0.70).clamp(0.0, 1.0)
        exc_core = (1.0 - creak_amt) * modal_harm + creak_amt * (imp_harm * 1.35)

        # Strong broadband odd-even DP alternation (creates full 0.5*F0, 1.5*F0, 2.5*F0... subharmonic series!)
        # + period-3 modulation for high-F0 creaky-falsetto (F̰ / F̰̣). Strictly 1.0 when DP == 0.
        p_half = (2.0 * math.pi) * torch.remainder(cum_cycles * 0.5, 1.0).float()
        p_third = (2.0 * math.pi) * torch.remainder(cum_cycles / 3.0, 1.0).float()
        odd_even_mod = 1.0 - 0.82 * dp_up * (0.5 * (1.0 - torch.cos(p_half)))
        hi_f0_gate = ((f0_jit - 160.0).clamp(0.0, 140.0) / 140.0)
        tri_mod = 1.0 - 0.42 * dp_up * hi_f0_gate * (0.5 * (1.0 - torch.cos(p_third)))
        sub_wave = (0.75 * torch.sin(p_half) + 0.25 * torch.sin(p_third)) * (0.16 * dp_up)

        # Per-cycle independent random SHIM amplitude modulation
        cycle_idx = torch.remainder(torch.floor(cum_cycles).long(), 4096)
        if shim_rand_table is None:
            shim_rand_table = torch.rand((B, 1, 4096), device=device, dtype=torch.float32) * 2.0 - 1.0
        cycle_rand = torch.gather(shim_rand_table.to(device=device, dtype=torch.float32), dim=-1, index=cycle_idx)
        shim_mod = (1.0 + 0.38 * shim_up * cycle_rand).clamp(0.35, 1.65)

        exc_har = ((exc_core * odd_even_mod * tri_mod * shim_mod + sub_wave) * v_up * (0.3 + 0.7 * pr_up)).squeeze(1)
        exc_har = exc_har.clamp(-1.5, 1.5)

        # Pure stochastic 24 kHz broadband noise stream (unit-scale, never collapses!)
        if w_noise is None:
            w_noise = torch.randn((B, L), device=device, dtype=torch.float32)
        exc_noi = (w_noise.float() * 0.25).clamp(-1.5, 1.5)
        return exc_har, exc_noi


class GlottisFiLM(nn.Module):
    """Direct 16-dim source+pitch FiLM modulator guaranteeing speaker-independent phonation control."""

    def __init__(self, in_dim: int = 16, hidden: int = 320, inner: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(in_dim, inner, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(inner, inner, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.proj_50 = nn.Conv1d(inner, hidden * 2, kernel_size=1)
        self.proj_100 = nn.Conv1d(inner, hidden * 2, kernel_size=1)
        nn.init.zeros_(self.proj_50.weight)
        nn.init.zeros_(self.proj_50.bias)
        nn.init.zeros_(self.proj_100.weight)
        nn.init.zeros_(self.proj_100.bias)

    def forward(self, src16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # src16: (B, T, 16)
        g = self.enc(src16.transpose(1, 2))  # (B, inner, T)
        gb50 = self.proj_50(g).transpose(1, 2)  # (B, T, 2C)
        g50, b50 = gb50.chunk(2, dim=-1)
        gb100 = self.proj_100(g)  # (B, 2C, T)
        # Smooth 50 Hz -> 100 Hz (2T+1 frames matching Vocos STFT grid)
        gb100_up = F.interpolate(gb100, size=src16.shape[1] * 2 + 1, mode="linear", align_corners=False).transpose(1, 2)
        g100, b100 = gb100_up.chunk(2, dim=-1)
        return g50, b50, g100, b100


class ConformerGlottisVocos24k(nn.Module):
    """Tract2Vox-M33-24k: 50 Hz 6L Conformer + Speaker FiLM + 24 kHz 64-Harmonic Glottis-NSF
    + 100 Hz (10 ms hop) Complex Source-Filter Vocos Head (V3-Phonation adds GlottisFiLM + Dual-Stream
    Stochastic Noise Head so breathy/whispery/whisper/creaky phonations get exact per-bin HNR & sharp impulses).
    """

    def __init__(
        self,
        *,
        hidden: int = 320,
        blocks: int = 6,
        heads: int = 8,
        conv_k: int = 15,
        spk_dim: int = 512,
        n_fft: int = N_FFT_24K,
        hop: int = HOP_24K,
        hop_stft: int = HOP_STFT_24K,
        dropout: float = 0.05,
        v3_phonation: bool = False,
        v3_clean: bool = False,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.n_fft = int(n_fft)
        self.hop = int(hop)              # 480 (50 Hz control rate)
        self.hop_stft = int(hop_stft)    # 240 (100 Hz Vocos iSTFT rate, 10 ms hop!)
        self.n_bins = self.n_fft // 2 + 1  # 513
        self.v3_phonation = bool(v3_phonation)
        self.v3_clean = bool(v3_clean and v3_phonation)

        self.glottis_nsf: nn.Module = (
            GlottisNSF24kV3(sr=SR_24K, hop=self.hop, n_harmonics=64, v3_clean=self.v3_clean)
            if self.v3_phonation
            else GlottisNSF24k(sr=SR_24K, hop=self.hop, n_harmonics=64)
        )
        self.register_buffer("stft_win", torch.hann_window(self.n_fft), persistent=True)

        # 33 M33 dims + 2 pitch dims (log_f0_wide, voiced)
        self.ctrl_in = nn.Sequential(
            nn.Linear(35, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        # Reserved zero-init 6-dim non-pulmonic / supraglottal hook:
        # [click_imp, eject_imp, implos_ing, false_fold, overtone_q, ingressive]
        self.extra_ctrl_proj = nn.Linear(6, hidden, bias=False)
        nn.init.zeros_(self.extra_ctrl_proj.weight)

        # 100 Hz -> 50 Hz stride-2 encoder for excitation log-magnitude context
        self.exc_down = nn.Sequential(
            nn.Conv1d(self.n_bins, hidden, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.pre_conv = nn.Conv1d(hidden * 2, hidden, kernel_size=5, padding=2)
        self.pre_norm = nn.LayerNorm(hidden)

        self.blocks = nn.ModuleList([
            ConformerBlock(dim=hidden, heads=heads, ff_mult=4, conv_kernel_size=conv_k, dropout=dropout)
            for _ in range(blocks)
        ])
        for blk in self.blocks:
            blk.conv.bn = nn.GroupNorm(8, blk.conv.dw.in_channels)
        self.films = nn.ModuleList([SpeakerFiLM(spk_dim=spk_dim, hidden=hidden) for _ in range(blocks)])
        self.final_norm = nn.LayerNorm(hidden)
        self.final_film = SpeakerFiLM(spk_dim=spk_dim, hidden=hidden)

        # 50 Hz -> 100 Hz (10 ms) smooth upsampler before Complex Source-Filter Vocos Head
        self.up_2x = nn.Sequential(
            nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.up_norm = nn.LayerNorm(hidden)

        # Complex Source-Filter Vocos Head (100 Hz, 513 bins):
        # Predicts vocal-tract log-magnitude filter + relative complex phase rotation (d_cos, d_sin)
        # + zero-init unconstrained free-phase residual (f_cos, f_sin) for plosives/transients.
        self.mag_head = nn.Linear(hidden, self.n_bins)
        self.delta_phase_head = nn.Linear(hidden, self.n_bins * 2)
        self.free_phase_head = nn.Linear(hidden, self.n_bins * 2)
        with torch.no_grad():
            # Initialize delta_phase = (1, 0) (zero phase shift -> starts 100% phase-coherent with GlottisNSF24k!)
            self.delta_phase_head.weight.mul_(0.05)
            self.delta_phase_head.bias[: self.n_bins].fill_(1.0)
            self.delta_phase_head.bias[self.n_bins :].zero_()
            # Initialize free_phase = (0, 0) so early training has ZERO random-phase metallic buzz!
            nn.init.zeros_(self.free_phase_head.weight)
            nn.init.zeros_(self.free_phase_head.bias)
        self.exc_mag_gate = nn.Parameter(torch.tensor(0.55))

        if self.v3_phonation:
            self.glottis_film: GlottisFiLM | None = GlottisFiLM(in_dim=16, hidden=hidden, inner=128)
            self.noise_mag_head: nn.Linear | None = nn.Linear(hidden, self.n_bins)
            with torch.no_grad():
                self.noise_mag_head.weight.mul_(0.05)
                # -1.5 -> ~0.22 linear mag at Step 0: active gradient from Step 1 so noise stream wakes up immediately!
                self.noise_mag_head.bias.fill_(-1.5)
        else:
            self.glottis_film = None
            self.noise_mag_head = None

    def forward(
        self,
        m33_norm: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        spk_emb: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        extra_ctrl: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Synthesize 24 kHz waveform (B, T * 480) via 100 Hz Complex Source-Filter Vocos iSTFT."""
        B, T, _ = m33_norm.shape
        L = T * self.hop

        # 1. Explicit 24 kHz 64-harmonic Glottis-NSF excitation & 100 Hz STFT (hop=240 = 10 ms)
        if self.v3_phonation:
            exc_wav, exc_noi = self.glottis_nsf(m33_norm, f0_hz, voiced)  # each (B, L)
            noi_spec = torch.stft(
                exc_noi.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_stft,
                win_length=self.n_fft,
                window=self.stft_win,
                center=True,
                return_complex=True,
            )  # (B, 513, 2T+1)
            noi_mag = torch.sqrt(noi_spec.real.square() + noi_spec.imag.square() + 1e-7)
            noi_u_cos = noi_spec.real / noi_mag
            noi_u_sin = noi_spec.imag / noi_mag
        else:
            exc_wav = self.glottis_nsf(m33_norm, f0_hz, voiced)  # (B, L)
            noi_u_cos = noi_u_sin = None

        exc_spec = torch.stft(
            exc_wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_stft,
            win_length=self.n_fft,
            window=self.stft_win,
            center=True,
            return_complex=True,
        )  # (B, 513, 2T+1)
        exc_mag = torch.sqrt(exc_spec.real.square() + exc_spec.imag.square() + 1e-7)
        exc_log_mag = torch.log(exc_mag.clamp_min(1e-5))  # (B, 513, 2T+1)
        # Exact continuous glottal unit phase vector!
        exc_u_cos = exc_spec.real / exc_mag
        exc_u_sin = exc_spec.imag / exc_mag

        # 2. 50 Hz Control + Pitch + Excitation fusion
        f0_eff = torch.where(voiced > 0.5, f0_hz.float().clamp(F0_WIDE_MIN, F0_WIDE_MAX), torch.full_like(f0_hz.float(), 125.0))
        log_f0 = 2.0 * (torch.log(f0_eff) - math.log(40.0)) / (math.log(600.0) - math.log(40.0)) - 1.0
        log_f0 = torch.where(voiced > 0.5, log_f0, torch.zeros_like(log_f0))
        ctrl_in = torch.cat([m33_norm.float(), log_f0.unsqueeze(-1), voiced.float().unsqueeze(-1)], dim=-1)

        h_ctrl = self.ctrl_in(ctrl_in)
        if extra_ctrl is not None:
            h_ctrl = h_ctrl + self.extra_ctrl_proj(extra_ctrl.float())
        h_exc = self.exc_down(exc_log_mag[:, :, : 2 * T]).transpose(1, 2)  # (B, T, C)
        h = torch.cat([h_ctrl, h_exc], dim=-1).transpose(1, 2)  # (B, 2C, T)
        h = self.pre_norm(self.pre_conv(h).transpose(1, 2))     # (B, T, C)

        spk = F.normalize(spk_emb.float(), p=2, dim=-1)
        for blk, film in zip(self.blocks, self.films):
            h = blk(h, valid_mask=valid_mask)
            h = film(h, spk)
        h = self.final_film(self.final_norm(h), spk)  # (B, T, C)

        g100 = b100 = None
        if self.v3_phonation and self.glottis_film is not None:
            src16 = torch.cat([m33_norm[..., 19:33].float(), log_f0.unsqueeze(-1), voiced.float().unsqueeze(-1)], dim=-1)
            g50, b50, g100, b100 = self.glottis_film(src16)
            h = h * (1.0 + g50) + b50

        # 3. Upsample 50 Hz -> 100 Hz (2T+1 STFT frames) & apply Complex Source-Filter multiplication!
        h_100 = self.up_2x(h.transpose(1, 2))  # (B, C, 2T)
        h_pad = F.pad(h_100, (0, 1), mode="replicate").transpose(1, 2)  # (B, 2T+1, C)
        h_pad = self.up_norm(h_pad)
        if g100 is not None and b100 is not None:
            h_pad = h_pad * (1.0 + g100) + b100

        log_mag_delta = self.mag_head(h_pad).transpose(1, 2)  # (B, 513, 2T+1)
        gate_eff = self.exc_mag_gate.clamp(0.15, 0.85) if self.v3_phonation else self.exc_mag_gate
        if self.v3_phonation:
            # Physically gate the harmonic stream by 100 Hz voicing gate so pure whisper W & voiceless
            # fricatives/stops silence S_har (-80 dB) and force noise_mag_head*U_noi to own 100% of turbulence!
            v_gate_50, _, _ = compute_v3_voicing_gate(m33_norm, voiced)
            v_gate_2t = F.interpolate(
                v_gate_50.unsqueeze(1), scale_factor=2.0, mode="linear", align_corners=False
            )
            v_gate_100 = F.pad(v_gate_2t, (0, 1), mode="replicate").clamp(0.0, 1.0)
            har_gate_log = torch.log(torch.sqrt(v_gate_100 + 1e-8).clamp_min(1e-4))
            log_mag = (log_mag_delta + gate_eff * exc_log_mag + har_gate_log).clamp(-11.5, 4.5)
        else:
            log_mag = (log_mag_delta + gate_eff * exc_log_mag).clamp(-11.5, 4.5)
        mag = torch.exp(log_mag)

        # Vocal-tract complex phase filter H_phase(w, t) multiplying exact continuous source phase E_phase(w, t)
        dp_raw = self.delta_phase_head(h_pad).transpose(1, 2)  # (B, 2*513, 2T+1)
        d_cos, d_sin = dp_raw.chunk(2, dim=1)
        d_norm = torch.sqrt(d_cos.square() + d_sin.square() + 1e-7)
        d_u_cos = d_cos / d_norm
        d_u_sin = d_sin / d_norm

        rot_cos = exc_u_cos * d_u_cos - exc_u_sin * d_u_sin
        rot_sin = exc_u_sin * d_u_cos + exc_u_cos * d_u_sin

        fp_raw = self.free_phase_head(h_pad).transpose(1, 2)
        f_cos, f_sin = fp_raw.chunk(2, dim=1)
        out_cos = rot_cos + f_cos
        out_sin = rot_sin + f_sin
        out_norm = torch.sqrt(out_cos.square() + out_sin.square() + 1e-7)

        real = mag * (out_cos / out_norm)
        imag = mag * (out_sin / out_norm)

        noise_log_mag = None
        if self.v3_phonation and self.noise_mag_head is not None and noi_u_cos is not None and noi_u_sin is not None:
            noise_log_mag = self.noise_mag_head(h_pad).transpose(1, 2).clamp(-11.5, 4.5)
            noise_mag = torch.exp(noise_log_mag)
            real = real + noise_mag * noi_u_cos
            imag = imag + noise_mag * noi_u_sin

        spec_out = torch.complex(real.float(), imag.float())

        wav_24k = torch.istft(
            spec_out,
            n_fft=self.n_fft,
            hop_length=self.hop_stft,
            win_length=self.n_fft,
            window=self.stft_win,
            center=True,
            length=L,
        ).clamp(-1.0, 1.0)
        if return_aux:
            aux: dict[str, torch.Tensor] = {"har_log_mag": log_mag.float()}
            if noise_log_mag is not None:
                aux["noise_log_mag"] = noise_log_mag.float()
            if self.v3_phonation:
                aux["v_gate_100"] = v_gate_100.float()
            return wav_24k, aux
        return wav_24k


def _build_slaney_mel_fb(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    m_lo = 2595.0 * np.log10(1.0 + f_min / 700.0)
    m_hi = 2595.0 * np.log10(1.0 + f_max / 700.0)
    hz = 700.0 * (10.0 ** (np.linspace(m_lo, m_hi, n_mels + 2) / 2595.0) - 1.0)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        dn = (hi - freqs) / max(hi - mid, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    fb *= (2.0 / np.maximum(hz[2:] - hz[:-2], 1e-6))[:, None]
    return fb


class MultiScaleMelLossBand(nn.Module):
    """Multi-scale log-Mel L1 loss configurable for 24 kHz full-band (0..12k) OR 16 kHz masked (0..7.6k)."""

    def __init__(self, sr: int, f_max: float, specs: Tuple[Tuple[int, int, int, int], ...]) -> None:
        super().__init__()
        self.specs = tuple(specs)
        for i, (n_fft, _, win_len, n_mels) in enumerate(self.specs):
            fb = _build_slaney_mel_fb(sr=sr, n_fft=n_fft, n_mels=n_mels, f_min=30.0, f_max=f_max)
            self.register_buffer(f"fb_{i}", torch.from_numpy(fb), persistent=True)
            self.register_buffer(f"win_{i}", torch.hann_window(win_len), persistent=True)

    def _log_mel(self, y: torch.Tensor, idx: int) -> torch.Tensor:
        n_fft, hop_len, win_len, _ = self.specs[idx]
        fb = getattr(self, f"fb_{idx}")
        win = getattr(self, f"win_{idx}")
        spec = torch.stft(
            y.float(), n_fft=n_fft, hop_length=hop_len, win_length=win_len,
            window=win, center=True, return_complex=True,
        )
        mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-9)
        return torch.log(torch.matmul(fb, mag).clamp_min(1e-5))

    def forward(self, y_fake: torch.Tensor, y_real: torch.Tensor) -> torch.Tensor:
        tot = y_fake.new_zeros((), dtype=torch.float32)
        for i in range(len(self.specs)):
            tot = tot + F.l1_loss(self._log_mel(y_fake, i), self._log_mel(y_real, i))
        return tot / float(len(self.specs))


class _PeriodDisc(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = int(period)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(256, 512, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(512, 512, (5, 1), 1, padding=(2, 0))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(512, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, C, T = x.shape
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            T = T + n_pad
        x = x.view(B, C, T // self.period, self.period)
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class MultiPeriodDiscriminator24k(nn.Module):
    def __init__(self, periods: Tuple[int, ...] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discs = nn.ModuleList([_PeriodDisc(p) for p in periods])

    def forward(self, y_real: torch.Tensor, y_fake: torch.Tensor):
        r_in, f_in = y_real.unsqueeze(1), y_fake.unsqueeze(1)
        ro, fo, rf, ff = [], [], [], []
        for d in self.discs:
            a, b = d(r_in)
            c, e = d(f_in)
            ro.append(a); rf.append(b); fo.append(c); ff.append(e)
        return ro, fo, rf, ff


class _SpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int) -> None:
        super().__init__()
        self.n_fft, self.hop, self.win = int(n_fft), int(hop), int(win)
        self.register_buffer("window", torch.hann_window(self.win), persistent=True)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (3, 9), (1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 64, (3, 9), (2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(64, 128, (3, 9), (2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(128, 256, (3, 9), (2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(256, 256, (3, 3), (1, 1), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(256, 1, (3, 3), padding=(1, 1)))

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        spec = torch.stft(
            y.float(), n_fft=self.n_fft, hop_length=self.hop, win_length=self.win,
            window=self.window, center=True, return_complex=True,
        )
        mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-7)
        x = torch.log(mag.clamp_min(1e-5)).transpose(1, 2).unsqueeze(1)
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class MultiResSTFTDiscriminator(nn.Module):
    def __init__(self, resolutions: Tuple[Tuple[int, int, int], ...]) -> None:
        super().__init__()
        self.discs = nn.ModuleList([_SpecDisc(nf, hp, wn) for nf, hp, wn in resolutions])

    def forward(self, y_real: torch.Tensor, y_fake: torch.Tensor):
        ro, fo, rf, ff = [], [], [], []
        for d in self.discs:
            a, b = d(y_real)
            c, e = d(y_fake)
            ro.append(a); rf.append(b); fo.append(c); ff.append(e)
        return ro, fo, rf, ff


def lsgan_d_loss(real_outs: Iterable[torch.Tensor], fake_outs: Iterable[torch.Tensor]) -> torch.Tensor:
    tot = None
    for dr, df in zip(real_outs, fake_outs):
        cur = torch.mean((1.0 - dr) ** 2) + torch.mean(df ** 2)
        tot = cur if tot is None else tot + cur
    return tot if tot is not None else torch.tensor(0.0)


def lsgan_g_loss(fake_outs: Iterable[torch.Tensor]) -> torch.Tensor:
    tot = None
    for df in fake_outs:
        cur = torch.mean((1.0 - df) ** 2)
        tot = cur if tot is None else tot + cur
    return tot if tot is not None else torch.tensor(0.0)


def feat_match_loss(rf_list: Sequence[Sequence[torch.Tensor]], ff_list: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
    tot = None
    for rfs, ffs in zip(rf_list, ff_list):
        for rf, ff in zip(rfs, ffs):
            cur = F.l1_loss(ff, rf.detach())
            tot = cur if tot is None else tot + cur
    return (tot * 2.0) if tot is not None else torch.tensor(0.0)


class MultiResLinearSTFTAndEnvLoss(nn.Module):
    """Per-bin Linear-STFT Log-Mag L1 (2048-pt inter-harmonic & subharmonic resolution + 256-pt pulse +
    8kHz whistle guard) + multi-scale (2ms & 4ms) rectified envelope & delta-contrast L1 (sharp creak/trill!).
    """

    def __init__(
        self,
        resolutions: Tuple[Tuple[int, int, int], ...] = (
            (2048, 480, 2048),
            (1024, 240, 1024),
            (512, 120, 512),
            (256, 64, 256),
        ),
    ) -> None:
        super().__init__()
        self.resolutions = tuple(resolutions)
        for i, (_, _, win_len) in enumerate(self.resolutions):
            self.register_buffer(f"win_{i}", torch.hann_window(win_len), persistent=True)

    def forward(self, y_fake: torch.Tensor, y_real: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        yf = y_fake.float()
        yr = y_real.float()
        lin_tot = yf.new_zeros(())
        for i, (n_fft, hop_len, win_len) in enumerate(self.resolutions):
            win = getattr(self, f"win_{i}")
            sf = torch.stft(yf, n_fft=n_fft, hop_length=hop_len, win_length=win_len, window=win, center=True, return_complex=True)
            sr = torch.stft(yr, n_fft=n_fft, hop_length=hop_len, win_length=win_len, window=win, center=True, return_complex=True)
            mf = torch.log(torch.sqrt(sf.real.square() + sf.imag.square() + 1e-8).clamp_min(1e-5))
            mr = torch.log(torch.sqrt(sr.real.square() + sr.imag.square() + 1e-8).clamp_min(1e-5))
            # Extra 1.5x focus on high-freq bins (>6 kHz) so single-bin whistles at 8 kHz cannot survive!
            n_bins = mf.shape[1]
            hi_start = n_bins // 2
            l_all = F.l1_loss(mf, mr)
            l_hi = F.l1_loss(mf[:, hi_start:, :], mr[:, hi_start:, :])
            lin_tot = lin_tot + l_all + 0.5 * l_hi
        lin_loss = lin_tot / float(len(self.resolutions))

        # Multi-scale 2 ms (48 smp) & 4 ms (96 smp) log-RMS envelopes + temporal delta-contrast L1!
        # Directly preserves 8x..15x peak-to-valley ratio of discrete creak impulses & trill bursts.
        env_tot = yf.new_zeros(())
        for k_sz, st in ((48, 24), (96, 24)):
            ef = torch.log(torch.sqrt(F.avg_pool1d(yf.square().unsqueeze(1), kernel_size=k_sz, stride=st).clamp_min(1e-8)))
            er = torch.log(torch.sqrt(F.avg_pool1d(yr.square().unsqueeze(1), kernel_size=k_sz, stride=st).clamp_min(1e-8)))
            l_e = F.l1_loss(ef, er)
            l_de = F.l1_loss(ef[:, :, 1:] - ef[:, :, :-1], er[:, :, 1:] - er[:, :, :-1])
            env_tot = env_tot + l_e + 0.65 * l_de
        env_loss = env_tot * 0.5
        return lin_loss, env_loss


class BandPeriodicityLoss(nn.Module):
    """Differentiable multi-band autocorrelation periodicity/aperiodicity match loss @ 24 kHz.

    Mel-L1 is completely blind to harmonic-vs-noise phase. Matching normalized autocorrelation lags
    (full-band 40..1000 Hz + high-pass >1.6 kHz) directly supervises exact frequency-dependent HNR
    for breathy (V̤), whispery (Ṿ), whisper (W), modal (V), and period-doubled creak (V̰ / C)!
    """

    def __init__(self, frame_len: int = 1200, hop_len: int = 480, max_lag: int = 600) -> None:
        super().__init__()
        self.frame_len = int(frame_len)  # 50 ms @ 24 kHz
        self.hop_len = int(hop_len)      # 20 ms @ 24 kHz
        self.max_lag = int(max_lag)      # 40 Hz floor @ 24 kHz
        self.n_fft = 2048
        self.register_buffer("win", torch.hann_window(self.frame_len), persistent=False)

    def _norm_ac(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # wav: (B, L) float32 -> (ac_lags (B, F, lags), frame_rms (B, F))
        x = wav.float()
        if x.shape[-1] < self.frame_len:
            x = F.pad(x, (0, self.frame_len - x.shape[-1]))
        frames = x.unfold(dimension=1, size=self.frame_len, step=self.hop_len)  # (B, F, N)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(frames.square().mean(dim=-1) + 1e-10)
        w_fr = frames * self.win.to(device=x.device, dtype=torch.float32).view(1, 1, -1)
        spec_p = torch.fft.rfft(w_fr, n=self.n_fft, dim=-1).abs().square()
        ac = torch.fft.irfft(spec_p, n=self.n_fft, dim=-1)[..., : self.max_lag]
        ac_norm = ac[..., 24:] / ac[..., :1].clamp_min(1e-5)  # lags 24..599 (40..1000 Hz)
        return ac_norm.clamp(-1.0, 1.0), rms

    def forward(self, y_fake: torch.Tensor, y_real: torch.Tensor) -> torch.Tensor:
        yf = y_fake.float()
        yr = y_real.float()
        # 1. Full-band autocorrelation (catches modal vs breathy vs creaky 2*T0 vs whisper)
        acf_f, _ = self._norm_ac(yf)
        acf_r, rms_r = self._norm_ac(yr)
        mask = (rms_r > 0.015).float()
        denom = mask.sum().clamp_min(1.0)
        l_full_prof = ((acf_f - acf_r).abs().mean(dim=-1) * mask).sum() / denom
        l_full_peak = ((acf_f.max(dim=-1).values - acf_r.max(dim=-1).values).abs() * mask).sum() / denom

        # 2. High-pass (>1.6 kHz pre-emphasized) autocorrelation (catches airy high-band turbulence vs buzz!)
        yf_hp = yf[:, 1:] - 0.90 * yf[:, :-1]
        yr_hp = yr[:, 1:] - 0.90 * yr[:, :-1]
        ach_f, _ = self._norm_ac(yf_hp)
        ach_r, rms_hr = self._norm_ac(yr_hp)
        mask_h = ((rms_r > 0.015) & (rms_hr > 0.004)).float()
        denom_h = mask_h.sum().clamp_min(1.0)
        # On high-band lags 24..360 (67..1000 Hz), breathy/whispery/whisper have low peak (~0.1..0.3) vs modal (~0.6..0.85)
        ach_f_s = ach_f[..., :336]
        ach_r_s = ach_r[..., :336]
        l_hp_prof = ((ach_f_s - ach_r_s).abs().mean(dim=-1) * mask_h).sum() / denom_h
        l_hp_peak = ((ach_f_s.max(dim=-1).values - ach_r_s.max(dim=-1).values).abs() * mask_h).sum() / denom_h
        return l_full_prof + 0.75 * l_full_peak + 1.5 * l_hp_prof + 1.5 * l_hp_peak


def highband_narrow_spike_loss(
    y_24k: torch.Tensor,
    win_1024: torch.Tensor,
    y_real_24k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-scale anti-whistle & Nyquist-edge smoothness loss across 6.5-12.0 kHz (bins 277..512).

    Catches BOTH:
      1. Narrow single-tone whistles (11-bin / 250 Hz local background),
      2. Medium 15-bin 8.0-8.5 kHz Lane-B boundary humps (35-bin / 820 Hz wide background),
      3. Lane B/C 7.5-12.0 kHz shelf jumps above 6.4-7.4 kHz,
      4. 11.8-12.0 kHz Nyquist edge spikes (bins 502..512 vs 486..501).
    """
    sp = torch.stft(y_24k.float(), n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
    lm = torch.log(torch.sqrt(sp.real.square() + sp.imag.square() + 1e-8).clamp_min(1e-5))  # (B, 513, T)
    hi = lm[:, 277:, :].transpose(1, 2)  # (B, T, 236) -> 6.5..12.0 kHz
    B, T, Fb = hi.shape
    hi_flat = hi.reshape(B * T, 1, Fb)
    bg_n = F.avg_pool1d(F.pad(hi_flat, (5, 5), mode="reflect"), kernel_size=11, stride=1)
    bg_w = F.avg_pool1d(F.pad(hi_flat, (17, 17), mode="reflect"), kernel_size=35, stride=1)
    prot_n = hi_flat - bg_n
    prot_w = hi_flat - bg_w

    # Nyquist edge guard (bins 502..512 vs local 486..501 ceiling) on ALL lanes
    nyq_ref = lm[:, 486:502, :].mean(dim=1, keepdim=True)
    nyq_ex = (lm[:, 502:, :] - nyq_ref - 0.25).clamp_min(0.0).square()
    loss_nyq = nyq_ex.mean() + 0.25 * nyq_ex.amax(dim=1).mean()

    if y_real_24k is not None:
        with torch.no_grad():
            spr = torch.stft(y_real_24k.float(), n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
            lmr = torch.log(torch.sqrt(spr.real.square() + spr.imag.square() + 1e-8).clamp_min(1e-5))
            hir = lmr[:, 277:, :].transpose(1, 2).reshape(B * T, 1, Fb)
            bgr_n = F.avg_pool1d(F.pad(hir, (5, 5), mode="reflect"), kernel_size=11, stride=1)
            bgr_w = F.avg_pool1d(F.pad(hir, (17, 17), mode="reflect"), kernel_size=35, stride=1)
            protr_n = (hir - bgr_n).clamp_min(0.0)
            protr_w = (hir - bgr_w).clamp_min(0.0)
        ex_n = (prot_n - protr_n - 0.22).clamp_min(0.0).square()
        ex_w = (prot_w - protr_w - 0.28).clamp_min(0.0).square()
        return (
            ex_n.mean() + 0.25 * ex_n.amax(dim=-1).mean()
            + ex_w.mean() + 0.25 * ex_w.amax(dim=-1).mean()
            + 0.5 * loss_nyq
        )

    pr_n = (prot_n - 0.28).clamp_min(0.0).square()
    pr_w = (prot_w - 0.35).clamp_min(0.0).square()
    # Lane B/C 7.5-12.0 kHz shelf guard: never jump > +3 dB above 6.4-7.4 kHz (bins 273..316)
    ref_7k = lm[:, 273:316, :].mean(dim=1, keepdim=True)
    shelf_ex = (lm[:, 320:, :] - ref_7k - 0.35).clamp_min(0.0).square()
    loss_shelf = shelf_ex.mean() + 0.25 * shelf_ex.amax(dim=1).mean()
    return (
        pr_n.mean() + 0.25 * pr_n.amax(dim=-1).mean()
        + pr_w.mean() + 0.25 * pr_w.amax(dim=-1).mean()
        + 0.8 * loss_shelf
        + 0.5 * loss_nyq
    )


if __name__ == "__main__":
    # Quick CPU/CUDA shape & param sanity check (0 VRAM impact when run on CPU)
    m = ConformerGlottisVocos24k()
    n_p = sum(p.numel() for p in m.parameters()) / 1e6
    B, T = 2, 64
    m33 = torch.zeros(B, T, 33)
    f0 = torch.full((B, T), 160.0)
    v = torch.ones(B, T)
    spk = F.normalize(torch.randn(B, 512), p=2, dim=-1)
    y24 = m(m33, f0, v, spk)
    y16 = resample_24k_to_16k_torch(y24)
    print(f"ConformerGlottisVocos24k params={n_p:.2f}M | y24={tuple(y24.shape)} | y16={tuple(y16.shape)}")
