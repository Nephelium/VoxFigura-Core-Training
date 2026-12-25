"""Route A (V5) High-Quality Trainer: Conformer-Hybrid-HNM-24k + ALL M27 Quality Secrets.

Architecture:
  - 6-layer Conformer-320 + 6-stage SpeakerFiLM + GlottisFiLM + 100 Hz Complex Source-Filter Harmonic Head
    (warm-started from converged 532.6 h `v3_3_whisper_clean`, full 0..12 kHz harmonic clarity!)
  - Pure Time-Domain Causal Minimum-Phase FIR Noise Filter (`n_fft=1024`, `fir_len=384` = 16 ms, exact
    overlap-save linear convolution + 10 ms raised-cosine crossfade): ZERO 42.7 ms STFT watery shimmer,
    ZERO 50/100 Hz electrical buzz, `-100 dB` pause silence, 513-bin razor-sharp whisper formants!
  - Warm woody creak excitation (`w_imp_decay=0.085`).

M27 Quality Secrets Integrated (training-only teachers/losses — 100% discarded at ONNX export!):
  1. Direct differentiable `WavLM-L24` (phonetic clarity / PESQ-STOI) + `WavLM-L6` (phonation texture) losses!
  2. Live Student (`Vox2Tract-Lite` XL) closed-loop M33 mixing (`--live-student-prob 0.50`) so the vocoder
     natively matches production Student inference (including real pause `PR` distribution)!
  3. Explicit silence anchors (`l_sil_wav`, `l_sil_nlm`, `l_sil_c`, `l_sil_ph`) + pause-clean pure-TD
     4-regime phonation supervision (`whisper / voiceless / breathy / whispery`) eliminating pause hiss!
  4. Direct cross-speaker VC supervision (`L_vc_spk + L_vc_l24 + L_vc_adv`) + expressive/opera/dubbing/rare-IPA
     shard balancing + 7,927-clip 24 kHz Rare-Phonation Pack + 1,396-clip 16 kHz Whisper Pack + 720 Lane C trills!
  5. Strict FP32/TF32 Generator + Coprime 24 kHz MRD `(512, 256, 128)` + 24 kHz MPD + 16 kHz MRD + EMA.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from math import gcd
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_BUNDLE = REPO_ROOT / "engine" / "model_bundle" / "src"
ENGINE_DIR = REPO_ROOT / "engine"
for p in (str(ROOT), str(TT3_BUNDLE), str(ENGINE_DIR)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN  # noqa: E402
from real_1000h_stream import StreamingVocoderXLPrefetcher, load_val_jvs_from_shards  # noqa: E402
from tract2vox_conformer_24k import (  # noqa: E402
    BandPeriodicityLoss,
    HOP_16K,
    HOP_24K,
    HOP_STFT_24K,
    MultiPeriodDiscriminator24k,
    MultiResLinearSTFTAndEnvLoss,
    MultiResSTFTDiscriminator,
    MultiScaleMelLossBand,
    N_FFT_24K,
    SR_16K,
    SR_24K,
    feat_match_loss,
    lowpass_16k_matched,
    lsgan_d_loss,
    lsgan_g_loss,
    resample_24k_to_16k_torch,
)
from tract2vox_hybrid_hnm_24k import (  # noqa: E402
    ConformerHybridHNM24k,
    load_warmstart_from_v3_vocos,
    td_minphase_fir_noise_filter_torch,
)
from train_m33_inverter import FrozenWavLM25, TorchAcoustic165Frontend, Vox2TractM33Teacher  # noqa: E402
from train_m33_stage4_final import append_jsonl, atomic_write_json  # noqa: E402
from train_m33_stage5_student import BrowserLightM33Student  # noqa: E402
from train_tract2vox_conformer_24k import (  # noqa: E402
    _build_voqs_morph_batch,
    _diff_acoustic_165,
    _diff_wavlm25,
    _extract_speaker_emb_torch,
    load_lane_c_physical_pool,
)
from tt3.browser_m27_models import BrowserLightSpeakerEncoder, load_lite_state_dict  # noqa: E402
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
REAL_MANIFEST = CORPUS_ROOT / "real_1000h_shards" / "manifest_real_1000h.json"
PHON_PACK = CORPUS_ROOT / "vocoder_phonation_pack_24k" / "phonation_pack_24k.pt"
OUTPUTS_DIR = ROOT / "outputs"
V3_WARMSTART = OUTPUTS_DIR / "checkpoints" / "tract2vox_m33_24k_v3_3_whisper_clean" / "latest.pt"
STUDENT_XL_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_student_xl" / "best.pt"
TEACHER_R2_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage4_r2_trill" / "best.pt"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "tract2vox_m33_24k_hybrid_v5"
SPK_V3_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2spk_v3_full" / "best.pt"
METRICS_JSONL = OUTPUTS_DIR / "metrics" / "vocoder24k_hifigan.jsonl"
MODEL_LIVE_JSON = OUTPUTS_DIR / "models" / "vocoder24k_hifigan.json"


def _compute_50hz_cb_db(wav_24k: np.ndarray, hop: int = HOP_24K) -> float:
    """Measure 50 Hz / 100 Hz / 200 Hz harmonic comb SNR over local noise floor (dB)."""
    w = np.asarray(wav_24k, dtype=np.float64)
    n_fft = 16384
    if len(w) < n_fft:
        w = np.pad(w, (0, n_fft - len(w)))
    spec = np.abs(np.fft.rfft(w[:n_fft] * np.hanning(n_fft))) ** 2 + 1e-18
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(SR_24K))
    df = freqs[1] - freqs[0]
    ratios = []
    for f0_c in (50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0):
        idx = int(round(f0_c / df))
        pk = float(np.max(spec[max(1, idx - 2) : min(len(spec), idx + 3)]))
        lo = spec[max(1, idx - 18) : max(2, idx - 4)]
        hi = spec[min(len(spec) - 1, idx + 5) : min(len(spec), idx + 19)]
        bg = float(np.median(np.concatenate([lo, hi]))) if (len(lo) + len(hi)) > 0 else pk
        ratios.append(10.0 * math.log10(max(pk / max(bg, 1e-18), 1e-6)))
    return float(max(0.0, np.median(ratios)))


def _build_pause_clean_td_phonation_supervision(
    ya_24: torch.Tensor,
    m_a: torch.Tensor,
    f0_a: torch.Tensor,
    v_a: torch.Tensor,
    spk_a: torch.Tensor,
    n_sup: int,
    rng: np.random.Generator,
    win_1024: torch.Tensor,
    m33_lo_t: torch.Tensor,
    m33_hi_t: torch.Tensor,
    fir_mp_w: torch.Tensor,
    fir_taper: torch.Tensor,
    fir_fade: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pause-clean, 100% pure time-domain 4-regime phonation supervision (whisper / voiceless / breathy / whispery).

    Key upgrades over V4.2:
      1. Uses exact `td_minphase_fir_noise_filter_torch` (pure time-domain linear convolution) so supervision
         targets themselves have ZERO STFT watery shimmer!
      2. Gates morph mask by BOTH `(PR > 150 Pa)` AND actual real speech frame RMS (`> -42 dB`) so silent pauses
         inside whisper/voiceless targets stay 100% dead quiet (`sil_mask_24k` returned for explicit silence anchor!).
    """
    bs_a, n_smp = ya_24.shape
    T = m_a.shape[1]
    n = max(1, min(int(n_sup), bs_a))
    # Prefer voiced clips (voiced_frac > 0.30) so phonation morph supervision never wastes a slot on already-whisper clips
    v_fracs = v_a.float().mean(dim=-1).detach().cpu().numpy()
    voiced_cands = np.flatnonzero(v_fracs > 0.30)
    if len(voiced_cands) >= n:
        sel = rng.choice(voiced_cands, size=n, replace=False)
    else:
        sel = rng.choice(bs_a, size=n, replace=False)
    sel_t = torch.as_tensor(sel, device=ya_24.device, dtype=torch.long)

    ya_sub = ya_24.index_select(0, sel_t).float()
    m_sub = m_a.index_select(0, sel_t).float()
    f0_sub = f0_a.index_select(0, sel_t).float()
    v_orig = v_a.index_select(0, sel_t).float()
    spk_sub = spk_a.index_select(0, sel_t).float()
    dev = ya_24.device

    regimes = ("whisper", "voiceless", "breathy", "whispery")
    pr_scale_arr = np.ones(n, dtype=np.float32)
    pr_max_arr = np.full(n, 1600.0, dtype=np.float32)
    src_val_arr = np.zeros((n, 13), dtype=np.float32)
    src_mask_arr = np.zeros((n, 13), dtype=np.float32)
    kill_voiced_arr = np.zeros(n, dtype=np.float32)
    is_voiceless_arr = np.zeros(n, dtype=np.float32)
    rel_db_arr = np.zeros(n, dtype=np.float32)
    tilt_arr = np.zeros(n, dtype=np.float32)
    har_keep_arr = np.zeros(n, dtype=np.float32)
    har_roll_arr = np.full(n, 2.0, dtype=np.float32)

    for bi in range(n):
        reg = regimes[bi % 4] if n >= 4 else str(rng.choice(regimes))
        if reg == "whisper":
            pr_scale_arr[bi] = float(rng.uniform(0.75, 1.05))
            pr_max_arr[bi] = 1150.0
            asp_g = float(rng.uniform(0.74, 0.96))
            asp_tilt = float(rng.uniform(-0.15, 0.20))
            src_val_arr[bi, 1] = float(rng.uniform(0.055, 0.095))
            src_val_arr[bi, 2] = float(rng.uniform(0.045, 0.085))
            src_val_arr[bi, 3] = float(rng.uniform(0.085, 0.145))
            src_val_arr[bi, 4] = float(rng.uniform(1.65, 2.10))
            src_val_arr[bi, 5] = float(rng.uniform(-0.18, 0.0))
            src_val_arr[bi, 7] = 0.0
            src_val_arr[bi, 8] = float(rng.uniform(-0.12, 0.12))
            src_val_arr[bi, 9] = float(rng.uniform(0.0, 0.10))
            src_val_arr[bi, 10] = asp_g
            src_val_arr[bi, 11] = asp_tilt
            src_val_arr[bi, 12] = 0.0
            src_mask_arr[bi, [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] = 1.0
            kill_voiced_arr[bi] = 1.0
            rel_db_arr[bi] = float(np.clip(-14.5 + 3.0 * (asp_g - 0.85), -17.0, -11.5))
            tilt_arr[bi] = asp_tilt
            har_keep_arr[bi] = 0.0
        elif reg == "voiceless":
            pr_scale_arr[bi] = float(rng.uniform(0.75, 1.05))
            pr_max_arr[bi] = 1150.0
            asp_g = float(rng.uniform(0.50, 0.78))
            asp_tilt = float(rng.uniform(-0.32, 0.05))
            src_val_arr[bi, 1] = float(rng.uniform(0.145, 0.235))
            src_val_arr[bi, 2] = float(rng.uniform(0.145, 0.235))
            src_val_arr[bi, 3] = float(rng.uniform(0.095, 0.170))
            src_val_arr[bi, 4] = float(rng.uniform(1.10, 1.35))
            src_val_arr[bi, 5] = float(rng.uniform(-0.35, -0.05))
            src_val_arr[bi, 7] = 0.0
            src_val_arr[bi, 8] = 0.0
            src_val_arr[bi, 9] = 0.0
            src_val_arr[bi, 10] = asp_g
            src_val_arr[bi, 11] = asp_tilt
            src_val_arr[bi, 12] = 0.0
            src_mask_arr[bi, [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] = 1.0
            kill_voiced_arr[bi] = 1.0
            is_voiceless_arr[bi] = 1.0
            rel_db_arr[bi] = float(np.clip(-18.5 + 3.0 * (asp_g - 0.62), -21.5, -15.5))
            tilt_arr[bi] = asp_tilt
            har_keep_arr[bi] = 0.0
        elif reg == "breathy":
            pr_scale_arr[bi] = float(rng.uniform(0.85, 1.05))
            pr_max_arr[bi] = 1280.0
            asp_g = float(rng.uniform(0.28, 0.52))
            asp_tilt = float(rng.uniform(-0.22, 0.06))
            src_val_arr[bi, 1] = float(rng.uniform(0.062, 0.095))
            src_val_arr[bi, 2] = float(rng.uniform(0.038, 0.068))
            src_val_arr[bi, 3] = float(rng.uniform(0.050, 0.090))
            src_val_arr[bi, 4] = float(rng.uniform(1.30, 1.65))
            src_val_arr[bi, 5] = float(rng.uniform(0.28, 0.48))
            src_val_arr[bi, 7] = 0.0
            src_val_arr[bi, 8] = float(rng.uniform(-0.25, -0.02))
            src_val_arr[bi, 9] = float(rng.uniform(0.01, 0.10))
            src_val_arr[bi, 10] = asp_g
            src_val_arr[bi, 11] = asp_tilt
            src_val_arr[bi, 12] = float(rng.uniform(0.5, 4.0))
            src_mask_arr[bi, [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] = 1.0
            rel_db_arr[bi] = float(np.clip(-13.0 + 3.5 * (asp_g - 0.38), -16.0, -10.0))
            tilt_arr[bi] = asp_tilt
            har_keep_arr[bi] = float(rng.uniform(0.55, 0.72))
            har_roll_arr[bi] = float(rng.uniform(1.55, 2.10))
        else:  # whispery
            pr_scale_arr[bi] = float(rng.uniform(0.90, 1.15))
            pr_max_arr[bi] = 1380.0
            asp_g = float(rng.uniform(0.46, 0.72))
            asp_tilt = float(rng.uniform(-0.15, 0.18))
            src_val_arr[bi, 1] = float(rng.uniform(0.072, 0.105))
            src_val_arr[bi, 2] = float(rng.uniform(0.042, 0.072))
            src_val_arr[bi, 3] = float(rng.uniform(0.068, 0.110))
            src_val_arr[bi, 4] = float(rng.uniform(1.45, 1.80))
            src_val_arr[bi, 5] = float(rng.uniform(0.12, 0.25))
            src_val_arr[bi, 7] = 0.0
            src_val_arr[bi, 8] = float(rng.uniform(-0.22, 0.02))
            src_val_arr[bi, 9] = float(rng.uniform(0.0, 0.08))
            src_val_arr[bi, 10] = asp_g
            src_val_arr[bi, 11] = asp_tilt
            src_val_arr[bi, 12] = float(rng.uniform(0.5, 3.0))
            src_mask_arr[bi, [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] = 1.0
            rel_db_arr[bi] = float(np.clip(-11.0 + 3.0 * (asp_g - 0.56), -14.0, -8.5))
            tilt_arr[bi] = asp_tilt
            har_keep_arr[bi] = float(rng.uniform(0.28, 0.44))
            har_roll_arr[bi] = float(rng.uniform(2.00, 2.60))

    with torch.no_grad():
        lo_s = m33_lo_t.view(1, 1, 33)
        hi_s = m33_hi_t.view(1, 1, 33)
        phys = 0.5 * (m_sub.clamp(-1.0, 1.0) + 1.0) * (hi_s - lo_s) + lo_s

        # Gate strictly by BOTH PR > 150 Pa AND true real speech frame energy (> -42 dB) so pauses NEVER get noise!
        fr_rms = ya_sub.view(n, T, HOP_24K).pow(2).mean(dim=-1).sqrt()
        e_gate = ((fr_rms - 0.005) / 0.010).clamp(0.0, 1.0)
        pr = phys[:, :, IDX["PR"]]
        v_act = (v_orig > 0.5).float()
        speech = ((pr - 150.0) / 180.0).clamp(0.0, 1.0) * e_gate
        w = v_act * speech

        pr_scale_t = torch.as_tensor(pr_scale_arr, device=dev, dtype=torch.float32).view(n, 1)
        pr_max_t = torch.as_tensor(pr_max_arr, device=dev, dtype=torch.float32).view(n, 1)
        src_val_t = torch.as_tensor(src_val_arr, device=dev, dtype=torch.float32).view(n, 1, 13)
        src_mask_t = torch.as_tensor(src_mask_arr, device=dev, dtype=torch.float32).view(n, 1, 13)
        kill_v_t = torch.as_tensor(kill_voiced_arr, device=dev, dtype=torch.float32).view(n, 1)

        src_orig = phys[:, :, 20:33]
        src_tgt = src_orig * (1.0 - src_mask_t) + src_val_t * src_mask_t
        src_tgt[:, :, 0] = (pr * pr_scale_t).clamp(min=0.0).minimum(pr_max_t)
        w_col = w.unsqueeze(-1)
        phys_out = phys.clone()
        phys_out[:, :, 20:33] = (1.0 - w_col) * src_orig + w_col * src_tgt
        m_ph = (2.0 * (phys_out.clamp(lo_s, hi_s) - lo_s) / (hi_s - lo_s) - 1.0).clamp(-1.0, 1.0)
        v_ph = v_orig * (1.0 - kill_v_t * w)

        # Extract smooth vocal-tract formant envelope from real 24 kHz audio
        S = torch.stft(ya_sub, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
        mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-10).clamp_min(1e-5)
        lm = torch.log(mag)
        ceps = torch.fft.irfft(lm, n=1024, dim=1)
        lifter = torch.zeros(1024, device=dev, dtype=torch.float32)
        lifter[:22] = 1.0
        ramp = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, 9, device=dev)))
        lifter[21:30] = ramp
        lifter[1024 - 29 :] = torch.flip(lifter[1:30], dims=[0])
        env_lm = torch.fft.rfft(ceps * lifter.view(1, 1024, 1), n=1024, dim=1).real

        freqs = torch.linspace(0.0, 12000.0, 513, device=dev, dtype=torch.float32).view(1, 513, 1)
        is_vl_t = torch.as_tensor(is_voiceless_arr, device=dev, dtype=torch.float32).view(n, 1, 1)
        tilt_t = torch.as_tensor(tilt_arr, device=dev, dtype=torch.float32).view(n, 1, 1)
        har_keep_t = torch.as_tensor(har_keep_arr, device=dev, dtype=torch.float32).view(n, 1)
        har_roll_t = torch.as_tensor(har_roll_arr, device=dev, dtype=torch.float32).view(n, 1, 1)

        # Warm vocal-tract shaping: suppress sub-350 Hz rumble & harsh 5-12 kHz hiss (clean natural whisper/voiceless!)
        lo_wh = -1.25 * torch.exp(-((freqs / 340.0) ** 2))
        lo_vl = -1.75 * torch.exp(-((freqs / 440.0) ** 2))
        lo_att = (1.0 - is_vl_t) * lo_wh + is_vl_t * lo_vl

        hi_wh = -1.15 * ((freqs - 3500.0).clamp_min(0.0) / 4800.0).pow(1.35)
        hi_vl = -1.65 * ((freqs - 3000.0).clamp_min(0.0) / 4600.0).pow(1.30)
        hi_roll = (1.0 - is_vl_t) * hi_wh + is_vl_t * hi_vl

        tilt_curve = 0.34 * tilt_t * ((freqs - 2600.0) / 4200.0).clamp(-1.0, 1.4)
        # Convert STFT log-envelope to unit-FIR log scale (-3.05) and silence pauses directly!
        e_100 = F.pad(F.interpolate(e_gate.unsqueeze(1), scale_factor=2.0, mode="linear", align_corners=False), (0, 1), mode="replicate")
        env_fir = (env_lm - 3.05 + lo_att + hi_roll + tilt_curve).clamp(-11.5, 2.0)
        env_fir = env_fir * e_100 + (-11.5) * (1.0 - e_100)

        # Pure time-domain causal minimum-phase FIR synthesis (ZERO STFT watery shimmer!)
        n_wb_ph = torch.randn((n, n_smp), device=dev, dtype=torch.float32)
        y_air_raw = td_minphase_fir_noise_filter_torch(
            env_fir, n_wb_ph, hop=HOP_STFT_24K, n_fft=N_FFT_24K, mp_w=fir_mp_w, taper=fir_taper, fade=fir_fade
        )

        f_hi_har = ((freqs - 900.0) / 3100.0).clamp(0.0, 2.4)
        S_har_soft = S * torch.exp(-har_roll_t * f_hi_har)
        y_har_soft = torch.istft(S_har_soft, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, length=n_smp)

        mask_smp = F.interpolate(w.unsqueeze(1), size=n_smp, mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
        mask_smp = F.avg_pool1d(mask_smp.unsqueeze(1), kernel_size=193, stride=1, padding=96).squeeze(1)

        m_sum = mask_smp.sum(dim=-1, keepdim=True).clamp_min(240.0)
        rms_real = torch.sqrt(((ya_sub * mask_smp).square().sum(dim=-1, keepdim=True) / m_sum).clamp_min(1e-8))
        rms_air = torch.sqrt(((y_air_raw * mask_smp).square().sum(dim=-1, keepdim=True) / m_sum).clamp_min(1e-8))
        rel_gain = torch.pow(10.0, torch.as_tensor(rel_db_arr, device=dev, dtype=torch.float32).view(n, 1) / 20.0)
        air_scale = (rms_real * rel_gain / rms_air).clamp(0.01, 20.0)
        y_air_scaled = (y_air_raw * air_scale).clamp(-0.98, 0.98)

        y_morphed = (har_keep_t * y_har_soft + y_air_scaled).clamp(-0.98, 0.98)
        # On true silent pauses (`fr_rms < 0.005`), force exact clean zero so pause hiss is strictly punished!
        sil_ph_50 = ((fr_rms < 0.005) & (v_orig < 0.5)).float()
        sil_ph_24k = sil_ph_50.unsqueeze(-1).expand(-1, -1, HOP_24K).reshape(n, n_smp)
        y_tgt = (mask_smp * y_morphed + (1.0 - mask_smp) * ya_sub) * (1.0 - sil_ph_24k)
        y_tgt = y_tgt.clamp(-0.99, 0.99)

    return y_tgt, m_ph, f0_sub, v_ph, spk_sub, sil_ph_24k


@torch.no_grad()
def audit_7_phonations_demo(
    gen_ema: ConformerHybridHNM24k,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Quantitative 7-phonation VoQS audit (incl. `cb_db` & `snr_db` pause cleanliness) on Chunjiang."""
    from m33_onnx_runtime import extract_vox2spk_v3_onnx, run_vox2tract_m33_onnx
    from m33_voice_morph import M33PresetMorphConfig, apply_m33_preset_phonation_morph, load_m33_builtin_presets

    demo_p = REPO_ROOT / "public" / "onboarding" / "demo_zh_spkA.mp3"
    if not demo_p.is_file():
        return {}
    y, sr = sf.read(str(demo_p), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    g16 = gcd(int(sr), 16000)
    w16 = resample_poly(y, 16000 // g16, int(sr) // g16).astype(np.float32)
    g24 = gcd(int(sr), SR_24K)
    w24 = resample_poly(y, SR_24K // g24, int(sr) // g24).astype(np.float32)

    m33_norm, _, f0_m33, v_m33 = run_vox2tract_m33_onnx(w16)
    spk = extract_vox2spk_v3_onnx(w16)
    presets = load_m33_builtin_presets()

    T_ref = min(len(m33_norm), len(w24) // HOP_24K)
    ref_fr = np.sqrt(np.mean(w24[: T_ref * HOP_24K].reshape(T_ref, HOP_24K) ** 2, axis=1) + 1e-12)
    act_mask = ref_fr > (0.08 * np.percentile(ref_fr, 95))

    gen_ema.eval()
    out: dict[str, dict[str, float]] = {}
    for pid in ("modal", "breathy", "whispery", "whisper", "voiceless", "creaky", "creak"):
        p = presets[pid]
        cfg = M33PresetMorphConfig(preset_id=pid, enable_f0_coupling=bool(p.get("default_f0_coupling", False)))
        res = apply_m33_preset_phonation_morph(m33_norm, f0_m33, v_m33, cfg, preset_dict=p)
        m_t = torch.from_numpy(res["m33_norm"][None]).to(device)
        f0_t = torch.from_numpy(res["f0_hz"][None]).to(device)
        v_t = torch.from_numpy(res["voiced"][None]).to(device)
        s_t = torch.from_numpy(spk[None]).to(device)
        torch.manual_seed(20261204)
        w = gen_ema(m_t, f0_t, v_t, s_t)[0].float().cpu().numpy()

        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(w * w) + 1e-12)) + 1e-12)
        Tw = min(T_ref, len(w) // HOP_24K)
        fr_r = np.sqrt(np.mean(w[: Tw * HOP_24K].reshape(Tw, HOP_24K) ** 2, axis=1) + 1e-12)
        am = act_mask[:Tw]
        act_db = 20.0 * math.log10(float(np.mean(fr_r[am])) + 1e-12) if am.any() else -99.0
        sil_db = 20.0 * math.log10(float(np.mean(fr_r[~am])) + 1e-12) if (~am).any() else -99.0
        snr_db = act_db - sil_db

        # Active frame periodicity & 4-8 kHz ratio
        ac_vals = []
        for t in np.flatnonzero(am):
            blk = w[t * HOP_24K : (t + 2) * HOP_24K]
            if len(blk) < 800:
                continue
            blk = blk - blk.mean()
            e = float(np.dot(blk, blk))
            if e < 1e-7:
                continue
            ac = np.correlate(blk, blk, mode="full")[len(blk) - 1 :]
            if len(ac) > 400:
                ac_vals.append(float(np.max(ac[60:400]) / e))
        spec = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2 + 1e-18
        freqs = np.fft.rfftfreq(len(w), 1.0 / SR_24K)
        hi_db = 10.0 * math.log10(float(spec[(freqs >= 4000) & (freqs <= 8000)].sum() / spec.sum()))
        cb_db = _compute_50hz_cb_db(w)
        out[pid] = {
            "rms_db": round(rms_db, 1),
            "snr_db": round(snr_db, 1),
            "ac_peak": round(float(np.median(ac_vals)) if ac_vals else 0.0, 3),
            "hi4_8k": round(hi_db, 1),
            "cb_db": round(cb_db, 1),
        }
    return out


@torch.inference_mode()
def evaluate_v5_val(
    gen_ema: ConformerHybridHNM24k,
    val_a: list[dict[str, Any]],
    val_a_by_spk: dict[str, list[int]],
    mel24_fn: MultiScaleMelLossBand,
    spk_model: BrowserLightSpeakerEncoder,
    wavlm: FrozenWavLM25,
    ac_fe: TorchAcoustic165Frontend,
    inv_model: Vox2TractM33Teacher,
    device: torch.device,
) -> dict[str, float]:
    """Full unseen-speaker validation: Mel24 + SpkCos + CycleM33 + WavLM-L24 + WavLM-L6 + Composite Score."""
    gen_ema.eval()
    inv_s = np.float32(1.0 / 32767.0)

    def _fit_1d(arr: np.ndarray, tgt: int) -> np.ndarray:
        a = arr[:tgt]
        return np.pad(a, (0, tgt - len(a))) if len(a) < tgt else a

    def _fit_2d(arr: np.ndarray, tgt: int) -> np.ndarray:
        a = arr[:tgt]
        return np.pad(a, ((0, tgt - len(a)), (0, 0))) if len(a) < tgt else a

    T_eval = 100
    eval_idxs = list(range(min(32, len(val_a))))
    mel_vals, spk_vals, cyc_vals, w24_vals, w6_vals = [], [], [], [], []
    for s in range(0, len(eval_idxs), 8):
        sub = eval_idxs[s : s + 8]
        y_real = torch.from_numpy(np.stack([_fit_1d(val_a[i]["wav_i16"], T_eval * HOP_24K).astype(np.float32) * inv_s for i in sub])).to(device)
        m33 = torch.from_numpy(np.stack([_fit_2d(val_a[i]["m33_f16"], T_eval).astype(np.float32) for i in sub])).to(device)
        f0 = torch.from_numpy(np.stack([_fit_1d(val_a[i]["f0_f16"], T_eval).astype(np.float32) for i in sub])).to(device)
        vf0 = torch.from_numpy(np.stack([_fit_1d(val_a[i]["vf0"], T_eval).astype(np.float32) for i in sub])).to(device)
        spk_arr = []
        for i in sub:
            peers = val_a_by_spk[val_a[i]["spk"]]
            other = peers[(peers.index(i) + 1) % len(peers)] if len(peers) >= 2 else i
            spk_arr.append(val_a[other]["spk_emb_f16"].astype(np.float32))
        spk = torch.from_numpy(np.stack(spk_arr)).to(device)

        torch.manual_seed(20261204)
        y_fake = gen_ema(m33, f0, vf0, spk).float()
        mel_vals.append(float(mel24_fn(y_fake, y_real)))

        y16_fake = resample_24k_to_16k_torch(y_fake)
        y16_real = resample_24k_to_16k_torch(y_real)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e_fake = _extract_speaker_emb_torch(spk_model, y16_fake)
        spk_vals.append(float((e_fake * F.normalize(spk, p=2, dim=-1)).sum(-1).mean()))

        w25_f = wavlm.extract(y16_fake)
        w25_r = wavlm.extract(y16_real)
        w24_cos = float(F.cosine_similarity(w25_f[:, 24].float(), w25_r[:, 24].float(), dim=-1).mean())
        w6_f = F.layer_norm(w25_f[:, 6].float(), (1024,)) * 0.25
        w6_r = F.layer_norm(w25_r[:, 6].float(), (1024,)) * 0.25
        w6_cos = float(F.cosine_similarity(w6_f, w6_r, dim=-1).mean())
        w24_vals.append(w24_cos)
        w6_vals.append(w6_cos)

        a165 = ac_fe(y16_fake)
        p4 = compute_pitch_cues_torch(y16_fake, f0, vf0 > 0.5)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            m33_rec, _ = inv_model(w25_f, a165, p4)
        cyc_vals.append(float(F.smooth_l1_loss(m33_rec.float(), m33, beta=0.1)))

    v_mel = float(np.mean(mel_vals))
    v_spk = float(np.mean(spk_vals))
    v_cyc = float(np.mean(cyc_vals))
    v_l24 = float(np.mean(w24_vals))
    v_l6 = float(np.mean(w6_vals))
    # Holistic M27-style composite validation score (lower is strictly better)
    v_score = v_mel - 0.50 * v_l24 - 0.35 * v_l6 - 0.15 * v_spk
    return {
        "val_mel_24k": round(v_mel, 5),
        "val_spk_cos": round(v_spk, 4),
        "val_cycle_m33": round(v_cyc, 5),
        "val_wavlm_l24": round(v_l24, 4),
        "val_wavlm_l6": round(v_l6, 4),
        "val_score": round(v_score, 5),
    }


def _save_ckpt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Route A (V5): Conformer-Hybrid-HNM-24k + M27 Secrets")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=10, help="Lane A 24k batch size")
    ap.add_argument("--batch-b", type=int, default=6, help="Lane B 16k batch size")
    ap.add_argument("--batch-c", type=int, default=4, help="Lane C physical M33 batch size")
    ap.add_argument("--gan-subbatch", type=int, default=8)
    ap.add_argument("--gan-start", type=int, default=300, help="Steps before full LSGAN activation")
    ap.add_argument("--lane-c-every", type=int, default=2)
    ap.add_argument("--w-every", type=int, default=2, help="Run differentiable WavLM-L6+L24 every N steps")
    ap.add_argument("--w-max-batch", type=int, default=8)
    ap.add_argument("--vc-every", type=int, default=2, help="Run direct cross-speaker VC supervision every N steps")
    ap.add_argument("--vc-pairs", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--phys-pool-clips", type=int, default=3600)
    ap.add_argument("--voqs-morph-prob", type=float, default=0.50)
    ap.add_argument("--live-student-prob", type=float, default=0.50, help="Fraction of real items using live Student XL M33")
    ap.add_argument("--phon-sup-batch", type=int, default=0)
    ap.add_argument("--phon-sup-weight", type=float, default=0.0, help="Default 0.0: 100% pure real-human audio targets (M27 De-Mechanization rule)")
    ap.add_argument("--lr", type=float, default=8.0e-5)
    ap.add_argument("--lr-min", type=float, default=8.0e-6)
    ap.add_argument("--noise-lr-mult", type=float, default=2.5, help="LR multiplier for TD-FIR noise_mag_head")
    ap.add_argument("--lr-warmup-steps", type=int, default=300)
    ap.add_argument("--warmstart", type=str, default=str(V3_WARMSTART))
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--ckpt-dir", type=str, default=str(CKPT_DIR))
    ap.add_argument("--phonation-pack", type=str, default=str(PHON_PACK))
    ap.add_argument("--no-dashboard", action="store_true", help="Do not touch live dashboard JSONL/JSON (for dry-runs)")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    METRICS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    MODEL_LIVE_JSON.parent.mkdir(parents=True, exist_ok=True)

    if not REAL_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing real 1000h manifest: {REAL_MANIFEST}")

    from collections import defaultdict
    val_a = load_val_jvs_from_shards(REAL_MANIFEST)
    val_a_by_spk: dict[str, list[int]] = defaultdict(list)
    for vi, vrec in enumerate(val_a):
        val_a_by_spk[vrec["spk"]].append(vi)
    val_a_by_spk = dict(val_a_by_spk)
    phys_pool, _ = load_lane_c_physical_pool(max_clips=args.phys_pool_clips)
    man_meta = json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
    print(
        f"[RouteA-V5 Hybrid] device={device} | XL={man_meta.get('total_train_hours', 0):.1f}h "
        f"(24k={man_meta.get('lane_a_24k_hours', 0):.1f}h, 16k={man_meta.get('lane_b_16k_hours', 0):.1f}h) "
        f"| Val JVS={len(val_a)} | PhysPool={len(phys_pool)}",
        flush=True,
    )

    # 1. Build Route A V5 Generator (strictly FP32/TF32) & Coprime 24 kHz Discriminators
    gen = ConformerHybridHNM24k().to(device)
    mpd_24k = MultiPeriodDiscriminator24k(periods=(2, 3, 5, 7, 11)).to(device)
    # Coprime 24 kHz MRD hops (512, 256, 128) — coprime with BOTH 480 (50 Hz) AND 240 (100 Hz)!
    mrd_24k = MultiResSTFTDiscriminator(resolutions=((2048, 512, 2048), (1024, 256, 1024), (512, 128, 512))).to(device)
    mrd_16k = MultiResSTFTDiscriminator(resolutions=((1024, 256, 1024), (512, 128, 512), (256, 64, 256))).to(device)

    mel_24k_fn = MultiScaleMelLossBand(
        sr=SR_24K, f_max=11500.0, specs=((2048, 480, 2048, 128), (1024, 240, 1024, 96), (512, 120, 512, 64))
    ).to(device)
    mel_16k_fn = MultiScaleMelLossBand(
        sr=SR_16K, f_max=7400.0, specs=((1024, 256, 1024, 80), (512, 128, 512, 64), (256, 64, 256, 48))
    ).to(device)
    lin_env_24k_fn = MultiResLinearSTFTAndEnvLoss().to(device)
    period_24k_fn = BandPeriodicityLoss().to(device)
    win_1024 = torch.hann_window(1024, device=device)

    # 2. Load frozen training-only evaluators/perceptual teachers (100% discarded at ONNX export!)
    def _extract_sd(raw_ck: dict[str, Any]) -> dict[str, Any]:
        for k in ("model_state", "model", "state_dict", "encoder"):
            if k in raw_ck and isinstance(raw_ck[k], dict):
                return raw_ck[k]
        return raw_ck

    spk_model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device).eval()
    spk_model.load_state_dict(_extract_sd(torch.load(SPK_V3_CKPT, map_location=device, weights_only=False)), strict=True)
    spk_model.requires_grad_(False)

    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Frontend(device)
    inv_model = Vox2TractM33Teacher().to(device).eval()
    inv_model.load_state_dict(_extract_sd(torch.load(TEACHER_R2_CKPT, map_location=device, weights_only=False)), strict=True)
    inv_model.requires_grad_(False)
    inv_model.bilstm.train()  # 0 dropout; enables cuDNN backward for Lane C differentiable cycle consistency

    student_model: BrowserLightM33Student | None = None
    if args.live_student_prob > 0.0 and STUDENT_XL_CKPT.is_file():
        student_model = BrowserLightM33Student(hidden=224, blocks=8, heads=4, conv_k=31).to(device).eval()
        student_model.load_state_dict(torch.load(STUDENT_XL_CKPT, map_location=device, weights_only=False)["model"], strict=True)
        for p in student_model.parameters():
            p.requires_grad_(False)
        print(f"[RouteA-V5 Hybrid] Loaded frozen Student XL for {int(args.live_student_prob*100)}% live closed-loop M33!", flush=True)

    # 3. Warm-start or Resume
    start_step = 0
    best_val_score = float("inf")
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"], strict=True)
        gen_ema = copy.deepcopy(gen).eval()
        if "gen_ema" in ck:
            gen_ema.load_state_dict(ck["gen_ema"], strict=True)
        if "mpd_24k" in ck:
            mpd_24k.load_state_dict(ck["mpd_24k"])
        if "mrd_24k" in ck:
            mrd_24k.load_state_dict(ck["mrd_24k"])
        if "mrd_16k" in ck:
            mrd_16k.load_state_dict(ck["mrd_16k"])
        start_step = int(ck.get("step", 0))
        best_val_score = float(ck.get("best_val_score", float("inf")))
        print(f"[RouteA-V5 Hybrid] Resumed from {args.resume} @ step {start_step} (best_score={best_val_score:.5f})", flush=True)
    else:
        if args.warmstart and Path(args.warmstart).is_file():
            ws = load_warmstart_from_v3_vocos(gen, args.warmstart, apply_parseval_noise_offset=True)
            wck = torch.load(args.warmstart, map_location=device, weights_only=False)
            if "mpd_24k" in wck:
                mpd_24k.load_state_dict(wck["mpd_24k"], strict=False)
            if "mrd_24k" in wck:
                mrd_24k.load_state_dict(wck["mrd_24k"], strict=False)
            if "mrd_16k" in wck:
                mrd_16k.load_state_dict(wck["mrd_16k"], strict=False)
            print(f"[RouteA-V5 Hybrid] Warm-started from {ws['src']} (step={ws['src_step']}, loaded={ws['loaded']}, offset={ws['parseval_offset']:.4f})", flush=True)
        gen_ema = copy.deepcopy(gen).eval()
        if (not args.no_dashboard) and METRICS_JSONL.is_file():
            METRICS_JSONL.write_text("", encoding="utf-8")

    for p in gen_ema.parameters():
        p.requires_grad_(False)

    # Differential LR: faster adaptation for TD-FIR noise_mag_head, steady refinement for converged Conformer-320 backbone
    noise_params, base_params = [], []
    for pname, p in gen.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("noise_mag_head."):
            noise_params.append(p)
        else:
            base_params.append(p)
    g_groups = [{"params": base_params, "lr": args.lr, "lr_mult": 1.0}]
    if noise_params:
        g_groups.append({"params": noise_params, "lr": args.lr * float(args.noise_lr_mult), "lr_mult": float(args.noise_lr_mult)})

    disc_params = list(mpd_24k.parameters()) + list(mrd_24k.parameters()) + list(mrd_16k.parameters())
    opt_g = torch.optim.AdamW(g_groups, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))
    opt_d = torch.optim.AdamW(disc_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))
    if args.resume and Path(args.resume).is_file():
        ck_opt = torch.load(args.resume, map_location=device, weights_only=False)
        if "opt_g" in ck_opt and "opt_d" in ck_opt:
            try:
                opt_g.load_state_dict(ck_opt["opt_g"])
                opt_d.load_state_dict(ck_opt["opt_d"])
            except Exception as exc:
                print(f"[RouteA-V5 Hybrid] Optimizer state skipped on resume: {exc}", flush=True)

    total_steps = start_step + int(args.steps)
    bs_a, bs_b, bs_c = int(args.batch_size), int(args.batch_b), int(args.batch_c)
    gan_a = min(bs_a, int(args.gan_subbatch))
    gan_b = min(bs_b, max(4, int(args.gan_subbatch) // 2))

    # M33 cycle consistency weights: exact M27 emphasis (1.8x glottis13, 1.2x tract20)
    cyc_w = torch.ones((1, 1, 33), device=device)
    cyc_w[:, :, :20] = 1.2
    cyc_w[:, :, 20:] = 1.8
    cyc_w[:, :, IDX["DP"]] = 2.6
    cyc_w[:, :, IDX["SHIM"]] = 2.2
    cyc_w[:, :, IDX["ASP_G"]] = 2.4
    cyc_w[:, :, IDX["RA"]] = 2.4
    cyc_w[:, :, IDX["REG"]] = 2.2
    m33_lo_t = torch.as_tensor(M33_MIN, device=device, dtype=torch.float32)
    m33_hi_t = torch.as_tensor(M33_MAX, device=device, dtype=torch.float32)

    n_params = sum(p.numel() for p in gen.parameters())
    print(
        f"[RouteA-V5 Hybrid] ConformerHybridHNM24k ({n_params/1e6:.2f}M) | steps {start_step}->{total_steps} "
        f"| crop=2.00s (100f) | bs(A/B/C/Ph)={bs_a}/{bs_b}/{bs_c}/{args.phon_sup_batch} "
        f"| WavLM-L6+L24(every {args.w_every}) | VC(every {args.vc_every}) | StudentLive={int(args.live_student_prob*100)}%",
        flush=True,
    )

    # Step-0 baseline evaluation & save initial latest.pt so Chunjiang watcher renders Step 0 baseline immediately!
    if start_step == 0:
        val0 = evaluate_v5_val(gen_ema, val_a, val_a_by_spk, mel_24k_fn, spk_model, wavlm, ac_fe, inv_model, device)
        voqs0 = audit_7_phonations_demo(gen_ema, device)
        best_val_score = val0["val_score"]
        print(
            f"[RouteA-V5 STEP-0 VAL] score={val0['val_score']:.5f} | mel24={val0['val_mel_24k']:.4f} "
            f"| L24={val0['val_wavlm_l24']:.4f} | L6={val0['val_wavlm_l6']:.4f} | spk={val0['val_spk_cos']:.4f} | cyc={val0['val_cycle_m33']:.4f}",
            flush=True,
        )
        print(f"[RouteA-V5 STEP-0 VoQS] {json.dumps(voqs0, ensure_ascii=False)}", flush=True)
        ck0 = {
            "step": 0,
            "arch_config": gen.get_arch_config(),
            "nsf_params": gen.glottis_nsf.get_nsf_params(),
            "best_val_score": best_val_score,
            "gen": gen.state_dict(),
            "gen_ema": gen_ema.state_dict(),
            "mpd_24k": mpd_24k.state_dict(),
            "mrd_24k": mrd_24k.state_dict(),
            "mrd_16k": mrd_16k.state_dict(),
            **val0,
            "voqs_audit": voqs0,
        }
        _save_ckpt(ckpt_dir / "latest.pt", ck0)
        _save_ckpt(ckpt_dir / "best.pt", ck0)
        if not args.no_dashboard:
            append_jsonl(METRICS_JSONL, {"step": 0, "lr": args.lr, **val0, "voqs_audit": voqs0, "time": time.time()})

    # Full 2.00s (100-frame) crops from Step 1 (crop_switch_step=0), M27-style expressive balancing enabled!
    prefetcher = StreamingVocoderXLPrefetcher(
        REAL_MANIFEST,
        phys_pool,
        start_step=start_step,
        total_steps=total_steps,
        crop_switch_step=0,
        gan_start=args.gan_start,
        lane_c_every=args.lane_c_every,
        bs_a=bs_a,
        bs_b=bs_b,
        bs_c=bs_c,
        pin_memory=(device.type == "cuda"),
        seed=args.seed + start_step + 7,
        phonation_pack_path=args.phonation_pack,
        phonation_ratio_a=0.33,
        phonation_ratio_b=0.33,
        expressive_balance=True,
    )

    t_start = time.perf_counter()
    acc = {k: torch.zeros((), device=device) for k in ("mel24", "mel16", "ph24", "w24", "w6", "vc_spk", "vc_l24", "sil", "env24", "cyc", "gang", "d")}
    cnt_mel = cnt_w = cnt_vc = cnt_gan = cnt_cyc = 0
    last_val: dict[str, Any] = {}
    last_voqs: dict[str, Any] = {}
    morph_rng = np.random.default_rng(args.seed + 919 + start_step)

    gen_params_list = [p for p in gen.parameters() if p.requires_grad]
    ema_params_list = [p for p in gen_ema.parameters()]
    assert len(gen_params_list) == len(ema_params_list), "EMA parameter list length mismatch"

    try:
        for step in range(start_step + 1, total_steps + 1):
            gen.train()
            mpd_24k.train()
            mrd_24k.train()
            mrd_16k.train()

            # Smooth warmup + Cosine LR schedule
            rel_step = step - start_step
            if start_step == 0 and args.lr_warmup_steps > 0 and rel_step <= args.lr_warmup_steps:
                w_mult = 0.15 + 0.85 * (float(rel_step) / float(args.lr_warmup_steps))
                lr_base = float(args.lr) * w_mult
            else:
                prog = float(max(0, rel_step - args.lr_warmup_steps)) / float(max(1, args.steps - args.lr_warmup_steps))
                lr_base = float(args.lr_min) + 0.5 * (float(args.lr) - float(args.lr_min)) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt_g.param_groups:
                pg["lr"] = lr_base * float(pg.get("lr_mult", 1.0))
            for pg in opt_d.param_groups:
                pg["lr"] = lr_base

            _, pack = prefetcher.next_batch()
            use_c = bool(pack["use_c"])
            use_gan = step >= args.gan_start

            ya_24 = pack["ya"].to(device, non_blocking=True)
            yb_16 = pack["yb"].to(device, non_blocking=True)
            m_all = pack["m_all"].to(device, non_blocking=True)
            f0_all = pack["f0_all"].to(device, non_blocking=True)
            v_all = pack["v_all"].to(device, non_blocking=True)
            spk_all = pack["spk_all"].to(device, non_blocking=True)

            # 1. Live Student XL closed-loop M33 replacement on 50% of real Lane A & Lane B items!
            ya_16_real = resample_24k_to_16k_torch(ya_24)
            if student_model is not None and args.live_student_prob > 0.0:
                with torch.no_grad():
                    real_n = bs_a + bs_b
                    need_stu = torch.rand(real_n, device=device) < float(args.live_student_prob)
                    if need_stu.any():
                        w16_real_ab = torch.cat([ya_16_real, yb_16], dim=0)
                        idx_s = torch.nonzero(need_stu, as_tuple=False).squeeze(-1)
                        w_sub = w16_real_ab.index_select(0, idx_s)
                        f0_sub = f0_all.index_select(0, idx_s)
                        v_sub = v_all.index_select(0, idx_s) > 0.5
                        a165_s = ac_fe(w_sub)
                        p4_s = compute_pitch_cues_torch(w_sub, f0_sub, v_sub)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            m_stu, _ = student_model(a165_s, p4_s)
                        m_all = m_all.clone()
                        m_all.index_copy_(0, idx_s, m_stu.float().clamp(-1.0, 1.0))

            # 2. Inject 12-regime VoQS counterfactual morphs into Lane C
            if use_c and args.voqs_morph_prob > 0.0:
                n_morph = max(1, min(bs_c, int(round(bs_c * float(args.voqs_morph_prob)))))
                mm, fm, vm, sm, _, _ = _build_voqs_morph_batch(
                    m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a], n_morph, morph_rng
                )
                c0 = bs_a + bs_b
                m_all = m_all.clone(); f0_all = f0_all.clone(); v_all = v_all.clone(); spk_all = spk_all.clone()
                m_all[c0 : c0 + n_morph] = mm
                f0_all[c0 : c0 + n_morph] = fm
                v_all[c0 : c0 + n_morph] = vm
                spk_all[c0 : c0 + n_morph] = sm

            # 3. Pause-clean Pure Time-Domain 4-Regime Phonation Supervision batch
            use_phon_sup = args.phon_sup_weight > 0.0 and args.phon_sup_batch > 0
            if use_phon_sup:
                y_ph_tgt, m_ph, f0_ph, v_ph, spk_ph, sil_ph_24k = _build_pause_clean_td_phonation_supervision(
                    ya_24, m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a],
                    args.phon_sup_batch, morph_rng, win_1024, m33_lo_t, m33_hi_t,
                    gen.fir_mp_w, gen.fir_taper, gen.fir_fade,
                )
                bs_ph = int(m_ph.shape[0])
                m_cat = torch.cat([m_all, m_ph], dim=0)
                f0_cat = torch.cat([f0_all, f0_ph], dim=0)
                v_cat = torch.cat([v_all, v_ph], dim=0)
                spk_cat = torch.cat([spk_all, spk_ph], dim=0)
            else:
                bs_ph = 0
                y_ph_tgt = sil_ph_24k = None
                m_cat, f0_cat, v_cat, spk_cat = m_all, f0_all, v_all, spk_all

            # 4. Single fused FP32/TF32 Generator forward
            y_cat_24, aux_cat = gen(m_cat, f0_cat, v_cat, spk_cat, return_aux=True)
            y_cat_24 = y_cat_24.float()
            nlm_cat = aux_cat["noise_log_mag"]
            if use_phon_sup:
                y_all_24, y_ph_fake = y_cat_24.split([m_all.shape[0], bs_ph], dim=0)
                nlm_all, nlm_ph = nlm_cat.split([m_all.shape[0], bs_ph], dim=0)
            else:
                y_all_24, y_ph_fake = y_cat_24, None
                nlm_all, nlm_ph = nlm_cat, None

            if use_c:
                ya_fake, yb_fake_24, yc_fake = y_all_24.split([bs_a, bs_b, bs_c], dim=0)
                nlm_a = nlm_all[:bs_a]
            else:
                ya_fake, yb_fake_24 = y_all_24.split([bs_a, bs_b], dim=0)
                yc_fake = None
                nlm_a = nlm_all[:bs_a]

            y_all_16 = resample_24k_to_16k_torch(y_all_24)
            if use_c:
                ya_fake_16, yb_fake_16, yc_fake_16 = y_all_16.split([bs_a, bs_b, bs_c], dim=0)
            else:
                ya_fake_16, yb_fake_16 = y_all_16.split([bs_a, bs_b], dim=0)
                yc_fake_16 = None

            # 5. Discriminator Step (Strictly FP32/TF32; Real pool = 100% real human audio!)
            if use_gan:
                for p in disc_params:
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                ya_24_d = ya_24[:gan_a]
                yb_16_d = lowpass_16k_matched(yb_16[:gan_b])
                fake_24_pool = torch.cat([ya_fake[:gan_a].detach(), yc_fake.detach()], dim=0) if yc_fake is not None else ya_fake[:gan_a].detach()
                r_mpd, f_mpd, _, _ = mpd_24k(ya_24_d, fake_24_pool)
                r_mrd24, f_mrd24, _, _ = mrd_24k(ya_24_d, fake_24_pool)
                r_mrd16, f_mrd16, _, _ = mrd_16k(yb_16_d, yb_fake_16[:gan_b].detach())
                loss_d = lsgan_d_loss(r_mpd, f_mpd) + lsgan_d_loss(r_mrd24, f_mrd24) + 0.7 * lsgan_d_loss(r_mrd16, f_mrd16)
                if torch.isfinite(loss_d):
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(disc_params, 5.0)
                    opt_d.step()
                    acc["d"] += loss_d.detach()

            # 6. Generator Step
            opt_g.zero_grad(set_to_none=True)
            loss_mel24 = mel_24k_fn(ya_fake, ya_24)
            loss_mel16 = mel_16k_fn(yb_fake_16, yb_16)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_all = _extract_speaker_emb_torch(spk_model, y_all_16)
            cos_all = (e_all * F.normalize(spk_all, p=2, dim=-1)).sum(-1)
            if use_c:
                cos_a, cos_b, cos_c = cos_all.split([bs_a, bs_b, bs_c], dim=0)
                v_mask_c = (v_all[bs_a + bs_b :].mean(dim=-1) > 0.15).float()
                loss_spk_c = ((1.0 - cos_c) * v_mask_c).sum() / v_mask_c.sum().clamp_min(1.0)
                # Gentle 0.35x speaker weight on Lane C (exact M27 trick protecting breathy/creaky glottis!)
                loss_spk = (1.0 - cos_a).mean() + 0.5 * (1.0 - cos_b).mean() + 0.35 * loss_spk_c
            else:
                cos_a, cos_b = cos_all.split([bs_a, bs_b], dim=0)
                loss_spk = (1.0 - cos_a).mean() + 0.5 * (1.0 - cos_b).mean()

            l_lin24, l_env24 = lin_env_24k_fn(ya_fake, ya_24)

            # Explicit zero-DC guard (full utterance + 40 ms local windows) preventing any sub-20 Hz drift
            dc_global = ya_fake.mean(dim=-1).abs().mean() + yb_fake_24.mean(dim=-1).abs().mean()
            dc_win = F.avg_pool1d(ya_fake.unsqueeze(1), kernel_size=960, stride=480).abs().mean()
            l_dc = 0.5 * dc_global + 0.5 * dc_win

            # Explicit Pause-Clean Silence Anchor on Real Audio (including Live-Student pause PR frames!)
            T_cur = m_all.shape[1]
            ya_fr_rms = ya_24.view(bs_a, T_cur, HOP_24K).pow(2).mean(dim=-1).sqrt()
            sil_a_50 = ((ya_fr_rms < 0.005) & (v_all[:bs_a] < 0.5)).float()
            sil_a_24k = sil_a_50.unsqueeze(-1).expand(-1, -1, HOP_24K).reshape(bs_a, T_cur * HOP_24K)
            sil_a_cnt = sil_a_24k.sum()
            l_sil_wav = ((ya_fake.abs() * sil_a_24k).sum() / sil_a_cnt.clamp_min(1.0)) * (sil_a_cnt > 32.0).float()

            sil_a_100 = F.pad(F.interpolate(sil_a_50.unsqueeze(1), scale_factor=2.0, mode="nearest"), (0, 1), mode="replicate")
            sil_100_cnt = sil_a_100.sum()
            # Push noise_log_mag below -9.5 (<-82 dB) during true silent pauses!
            l_sil_nlm = ((F.relu(nlm_a + 9.5) * sil_a_100).sum() / (sil_100_cnt.clamp_min(1.0) * 513.0)) * (sil_100_cnt > 1.0).float()

            # Unvoiced obstruent 2-8 kHz burst preservation on Lane A ([pʰ tʰ kʰ s ʃ ɕ ɬ])
            sp_fa = torch.stft(ya_fake, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
            with torch.no_grad():
                sp_ra = torch.stft(ya_24, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
                mr_a = torch.log(torch.sqrt(sp_ra.real.square() + sp_ra.imag.square() + 1e-8).clamp_min(1e-5))
                unv_50 = (v_all[:bs_a] < 0.5).float()
                unv_100 = F.pad(F.interpolate(unv_50.unsqueeze(1), scale_factor=2.0, mode="linear", align_corners=False), (0, 1), mode="replicate")
                obs_mask = ((unv_100 > 0.5) & (mr_a[:, 85:341, :].mean(dim=1, keepdim=True) > -5.5)).float()
                obs_cnt = obs_mask.sum()
                obs_active = (obs_cnt > 1.0).float()
            mf_a = torch.log(torch.sqrt(sp_fa.real.square() + sp_fa.imag.square() + 1e-8).clamp_min(1e-5))
            l_obs = (((mf_a[:, 64:384, :] - mr_a[:, 64:384, :]).abs() * obs_mask).sum() / (obs_cnt.clamp_min(1.0) * 320.0)) * obs_active

            loss_g = (
                45.0 * loss_mel24
                + 30.0 * loss_mel16
                + 2.5 * loss_spk
                + 4.0 * l_lin24
                + 1.0 * l_env24
                + 8.0 * l_dc
                + 2.0 * l_obs
                + 4.0 * l_sil_wav
                + 2.0 * l_sil_nlm
            )
            acc["sil"] += (l_sil_wav + l_sil_nlm).detach()

            # Pause-Clean Pure Time-Domain 4-Regime Phonation Supervision (auxiliary balanced weight)
            if use_phon_sup and y_ph_fake is not None and y_ph_tgt is not None:
                l_ph_mel = mel_24k_fn(y_ph_fake, y_ph_tgt)
                l_ph_per = period_24k_fn(y_ph_fake, y_ph_tgt)
                sil_ph_cnt = sil_ph_24k.sum()
                l_sil_ph = ((y_ph_fake.abs() * sil_ph_24k).sum() / sil_ph_cnt.clamp_min(1.0)) * (sil_ph_cnt > 32.0).float()
                loss_g = loss_g + float(args.phon_sup_weight) * (40.0 * l_ph_mel + 1.5 * l_ph_per) + 4.0 * l_sil_ph
                acc["ph24"] += l_ph_mel.detach()

            # M27 Secret: Direct Differentiable WavLM-L24 (Phonetic Clarity) + WavLM-L6 (Phonation Texture)!
            # Staggered on odd steps `(step + 1) % w_every == 0` so it alternates cleanly with even-step Lane C + VC!
            if args.w_every > 0 and ((step + 1) % args.w_every == 0):
                nw = min(bs_a, int(args.w_max_batch))
                w_real_sub = ya_16_real[:nw]
                w_fake_sub = ya_fake_16[:nw]
                ok_w = w_real_sub.pow(2).mean(dim=-1) > 1e-6
                if ok_w.any():
                    idx_w = torch.nonzero(ok_w, as_tuple=False).squeeze(-1)
                    with torch.no_grad():
                        w25_r = _diff_wavlm25(wavlm, w_real_sub.index_select(0, idx_w))
                        w6_r = F.layer_norm(w25_r[:, 6].float(), (1024,)) * 0.25
                        w24_r = w25_r[:, 24].float()
                    w25_f = _diff_wavlm25(wavlm, w_fake_sub.index_select(0, idx_w))
                    w6_f = F.layer_norm(w25_f[:, 6].float(), (1024,)) * 0.25
                    w24_f = w25_f[:, 24].float()
                    l_w6 = (1.0 - F.cosine_similarity(w6_f, w6_r, dim=-1)).mean()
                    l_w24 = (1.0 - F.cosine_similarity(w24_f, w24_r, dim=-1)).mean()
                    loss_g = loss_g + 6.0 * l_w6 + 6.0 * l_w24
                    acc["w6"] += l_w6.detach()
                    acc["w24"] += l_w24.detach()
                    cnt_w += 1

            # GAN + Feature Matching + Lane C Cycle + Direct Cross-Speaker VC Supervision
            if use_gan:
                for p in disc_params:
                    p.requires_grad_(False)
                ya_24_g = ya_24[:gan_a]
                yb_16_g = lowpass_16k_matched(yb_16[:gan_b])
                fake_24_g = torch.cat([ya_fake[:gan_a], yc_fake], dim=0) if yc_fake is not None else ya_fake[:gan_a]
                with torch.no_grad():
                    rf_mpd_a = [d(ya_24_g.unsqueeze(1))[1] for d in mpd_24k.discs]
                    rf_mrd_a = [d(ya_24_g)[1] for d in mrd_24k.discs]
                    rf_mrd16_b = [d(yb_16_g)[1] for d in mrd_16k.discs]
                f_mpd_g, ff_mpd_g = zip(*[d(fake_24_g.unsqueeze(1)) for d in mpd_24k.discs])
                f_mrd24_g, ff_mrd24_g = zip(*[d(fake_24_g) for d in mrd_24k.discs])
                f_mrd16_b, ff_mrd16_b = zip(*[d(yb_fake_16[:gan_b]) for d in mrd_16k.discs])

                l_adv_24 = lsgan_g_loss(f_mpd_g) + lsgan_g_loss(f_mrd24_g)
                ff_mpd_a = [[t[:gan_a] for t in sub] for sub in ff_mpd_g]
                ff_mrd_a = [[t[:gan_a] for t in sub] for sub in ff_mrd24_g]
                l_fm_a = feat_match_loss(rf_mpd_a, ff_mpd_a) + feat_match_loss(rf_mrd_a, ff_mrd_a)
                l_adv_b = lsgan_g_loss(f_mrd16_b)
                l_fm_b = feat_match_loss(rf_mrd16_b, ff_mrd16_b)

                loss_g = loss_g + l_adv_24 + 2.0 * l_fm_a + 0.7 * (l_adv_b + 2.0 * l_fm_b)
                acc["gang"] += (l_adv_24 + 0.7 * l_adv_b).detach()
                cnt_gan += 1

                # Lane C Differentiable Teacher Cycle-Consistency + Physical Silence Anchor
                if yc_fake_16 is not None and yc_fake is not None:
                    mc = m_all[bs_a + bs_b :]
                    f0c = f0_all[bs_a + bs_b :]
                    vc = v_all[bs_a + bs_b :]
                    w25_c = _diff_wavlm25(wavlm, yc_fake_16)
                    a165_c = _diff_acoustic_165(ac_fe, yc_fake_16)
                    p4_c = compute_pitch_cues_torch(yc_fake_16.detach(), f0c, vc > 0.5)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        m33_rec_c, _ = inv_model(w25_c, a165_c, p4_c)
                    l_cyc_c = (F.smooth_l1_loss(m33_rec_c.float(), mc, beta=0.1, reduction="none") * cyc_w).mean()

                    pr_c_pa = 0.5 * (mc[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    sil_c_50 = ((pr_c_pa < 60.0) & (vc < 0.5)).float()
                    sil_c_24k = sil_c_50.unsqueeze(-1).expand(-1, -1, HOP_24K).reshape(bs_c, T_cur * HOP_24K)
                    sc_cnt = sil_c_24k.sum()
                    l_sil_c = ((yc_fake.abs() * sil_c_24k).sum() / sc_cnt.clamp_min(1.0)) * (sc_cnt > 32.0).float()

                    loss_g = loss_g + 12.0 * l_cyc_c + 2.0 * l_sil_c
                    acc["cyc"] += l_cyc_c.detach()
                    cnt_cyc += 1

                # M27 Secret: Direct Cross-Speaker Voice Conversion (VC) Supervision!
                if args.vc_every > 0 and (step % args.vc_every == 0) and bs_a >= 4:
                    n_vc = min(int(args.vc_pairs), bs_a)
                    shift = (step % (bs_a - 1)) + 1
                    src_idx = torch.arange(n_vc, device=device)
                    tgt_idx = (src_idx + shift) % bs_a
                    with torch.no_grad():
                        m_vc = m_all.index_select(0, src_idx)
                        f0_src = f0_all.index_select(0, src_idx)
                        v_vc = v_all.index_select(0, src_idx)
                        f0_tgt = f0_all.index_select(0, tgt_idx)
                        v_tgt = v_all.index_select(0, tgt_idx)
                        spk_vc = spk_all.index_select(0, tgt_idx)
                        # Smoothly shift source F0 into target speaker's natural pitch register when both are voiced
                        f0_vc = f0_src.clone()
                        for vi in range(n_vc):
                            sv = f0_src[vi][v_vc[vi] > 0.5]
                            tv = f0_tgt[vi][v_tgt[vi] > 0.5]
                            if sv.numel() >= 8 and tv.numel() >= 8:
                                ratio = float(torch.median(tv) / torch.median(sv).clamp_min(40.0))
                                ratio = max(0.62, min(1.65, ratio))
                                f0_vc[vi] = (f0_src[vi] * ratio).clamp(20.0, 1200.0)
                        w24_vc_src = _diff_wavlm25(wavlm, ya_16_real.index_select(0, src_idx))[:, 24].float()

                    y_vc_24 = gen(m_vc, f0_vc, v_vc, spk_vc).float()
                    y_vc_16 = resample_24k_to_16k_torch(y_vc_24)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        e_vc = _extract_speaker_emb_torch(spk_model, y_vc_16)
                    v_vc_ok = (v_vc.mean(dim=-1) > 0.15).float()
                    cos_vc_spk = (e_vc * F.normalize(spk_vc, p=2, dim=-1)).sum(-1)
                    l_vc_spk = ((1.0 - cos_vc_spk) * v_vc_ok).sum() / v_vc_ok.sum().clamp_min(1.0)

                    w24_vc_hat = _diff_wavlm25(wavlm, y_vc_16)[:, 24].float()
                    l_vc_l24 = (1.0 - F.cosine_similarity(w24_vc_hat, w24_vc_src, dim=-1)).mean()

                    fp_vc = [d(y_vc_24.unsqueeze(1))[0] for d in mpd_24k.discs]
                    fs_vc = [d(y_vc_24)[0] for d in mrd_24k.discs]
                    l_vc_adv = lsgan_g_loss(fp_vc) + lsgan_g_loss(fs_vc)

                    loss_g = loss_g + 2.5 * l_vc_spk + 4.5 * l_vc_l24 + 0.35 * l_vc_adv
                    acc["vc_spk"] += l_vc_spk.detach()
                    acc["vc_l24"] += l_vc_l24.detach()
                    cnt_vc += 1

            if not torch.isfinite(loss_g):
                print(f"[RouteA-V5 Hybrid] Non-finite G loss at step {step}, skipping.", flush=True)
                continue

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen_params_list, 5.0)
            opt_g.step()

            with torch.no_grad():
                decay = 0.995 if rel_step < 2000 else 0.999
                torch._foreach_lerp_(ema_params_list, gen_params_list, 1.0 - decay)

            acc["mel24"] += loss_mel24.detach()
            acc["mel16"] += loss_mel16.detach()
            acc["env24"] += l_env24.detach()
            cnt_mel += 1

            if step % 50 == 0 or step == total_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                done_rel = step - start_step
                steps_per_sec = done_rel / elapsed
                eta_min = ((total_steps - step) / max(steps_per_sec, 1e-6)) / 60.0
                wavs_per_step = bs_a + bs_b + bs_ph + (bs_c / max(1, args.lane_c_every)) + (args.vc_pairs / max(1, args.vc_every) if use_gan else 0.0)
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_base,
                    "mel_24k": round(float(acc["mel24"] / max(1, cnt_mel)), 5),
                    "mel_16k": round(float(acc["mel16"] / max(1, cnt_mel)), 5),
                    "ph_mel_24k": round(float(acc["ph24"] / max(1, cnt_mel)), 5),
                    "env_24k": round(float(acc["env24"] / max(1, cnt_mel)), 5),
                    "sil_loss": round(float(acc["sil"] / max(1, cnt_mel)), 5),
                    "steps_per_sec": round(steps_per_sec, 3),
                    "samples_per_sec": round(steps_per_sec * wavs_per_step, 2),
                    "time": time.time(),
                }
                if cnt_w > 0:
                    row["w24_loss"] = round(float(acc["w24"] / cnt_w), 4)
                    row["w6_loss"] = round(float(acc["w6"] / cnt_w), 4)
                if cnt_vc > 0:
                    row["vc_spk"] = round(float(acc["vc_spk"] / cnt_vc), 4)
                    row["vc_l24"] = round(float(acc["vc_l24"] / cnt_vc), 4)
                if cnt_gan > 0:
                    row["gan_g"] = round(float(acc["gang"] / cnt_gan), 4)
                    row["gan_d"] = round(float(acc["d"] / cnt_gan), 4)
                if cnt_cyc > 0:
                    row["cycle_m33"] = round(float(acc["cyc"] / cnt_cyc), 4)
                if not args.no_dashboard:
                    append_jsonl(METRICS_JSONL, row)
                    atomic_write_json(
                        MODEL_LIVE_JSON,
                        {
                            "name": "RouteA-V5 Conformer-Hybrid-HNM-24k (复数谐波 + 纯时域最小相位FIR + WavLM-L6/L24 + 学生闭环)",
                            "stage": "vocoder24k_hifigan",
                            "status": "running",
                            "step": step,
                            "total_steps": total_steps,
                            "lr": lr_base,
                            "samples_per_sec": row["samples_per_sec"],
                            "eta_minutes": round(eta_min, 1),
                            "best_ckpt": str(ckpt_dir / "best.pt") if (ckpt_dir / "best.pt").is_file() else "",
                            "metrics": {k: v for k, v in row.items() if k not in ("step", "lr", "time")},
                            "last_val": last_val,
                            "voqs_audit": last_voqs,
                            "updated_at": time.time(),
                        },
                    )
                if step % 200 == 0 or step == start_step + 50 or step == total_steps:
                    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                    print(
                        f"[RouteA-V5] step {step}/{total_steps} | mel24={row['mel_24k']:.4f} mel16={row['mel_16k']:.4f} "
                        f"ph24={row['ph_mel_24k']:.4f} w24={row.get('w24_loss', 0):.3f} w6={row.get('w6_loss', 0):.3f} "
                        f"vc={row.get('vc_spk', 0):.3f} sil={row['sil_loss']:.4f} cyc={row.get('cycle_m33', 0):.4f} "
                        f"ganG={row.get('gan_g', 0):.2f} | {steps_per_sec:.2f} st/s | VRAM {vram_mb:.0f}MiB | ETA {eta_min:.1f}m",
                        flush=True,
                    )
                for k in acc:
                    acc[k].zero_()
                cnt_mel = cnt_w = cnt_vc = cnt_gan = cnt_cyc = 0

            if step % args.eval_every == 0 or step == total_steps:
                val_m = evaluate_v5_val(gen_ema, val_a, val_a_by_spk, mel_24k_fn, spk_model, wavlm, ac_fe, inv_model, device)
                voqs_m = audit_7_phonations_demo(gen_ema, device)
                last_val = val_m
                last_voqs = voqs_m
                is_best = val_m["val_score"] < best_val_score
                if is_best:
                    best_val_score = val_m["val_score"]

                print(
                    f"[RouteA-V5 EVAL] step {step}/{total_steps} | score={val_m['val_score']:.5f}({'BEST' if is_best else f'best={best_val_score:.5f}'}) "
                    f"| val_mel24={val_m['val_mel_24k']:.4f} | L24={val_m['val_wavlm_l24']:.4f} | L6={val_m['val_wavlm_l6']:.4f} "
                    f"| spk={val_m['val_spk_cos']:.4f} | cyc={val_m['val_cycle_m33']:.4f}",
                    flush=True,
                )
                print(f"[RouteA-V5 VoQS] {json.dumps(voqs_m, ensure_ascii=False)}", flush=True)
                if not args.no_dashboard:
                    append_jsonl(METRICS_JSONL, {"step": step, "lr": lr_base, **val_m, "voqs_audit": voqs_m, "time": time.time()})

                ck_payload = {
                    "step": step,
                    "arch_config": gen.get_arch_config(),
                    "nsf_params": gen.glottis_nsf.get_nsf_params(),
                    "best_val_score": best_val_score,
                    "gen": gen.state_dict(),
                    "gen_ema": gen_ema.state_dict(),
                    "mpd_24k": mpd_24k.state_dict(),
                    "mrd_24k": mrd_24k.state_dict(),
                    "mrd_16k": mrd_16k.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    **val_m,
                    "voqs_audit": voqs_m,
                }
                _save_ckpt(ckpt_dir / "latest.pt", ck_payload)
                if is_best:
                    _save_ckpt(ckpt_dir / "best.pt", ck_payload)
                if not args.no_dashboard:
                    atomic_write_json(
                        MODEL_LIVE_JSON,
                        {
                            "name": "RouteA-V5 Conformer-Hybrid-HNM-24k",
                            "stage": "vocoder24k_hifigan",
                            "status": "done" if step == total_steps else "running",
                            "step": step,
                            "total_steps": total_steps,
                            "lr": lr_base,
                            "best_val_score": best_val_score,
                            "last_val": val_m,
                            "voqs_audit": voqs_m,
                            "updated_at": time.time(),
                        },
                    )
    finally:
        prefetcher.close()


if __name__ == "__main__":
    main()
