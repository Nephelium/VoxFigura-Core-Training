"""Generate the unified 50-hour VoxFigura M33-SHIM incremental synthetic corpus.

Outputs under ${VOXFIGURA_DATA_ROOT}/shards_m33_shim_50h\\:
  - pack_a_shim_dp0/  (15.0 h): G2019 native SHIM in [5%, 80%] with strict DP = 0
  - pack_b_dp_mid/    (10.0 h): continuous mid-low DP in [0.05, 0.45] (+/- SHIM)
  - pack_c_quad/      (18.0 h): exact SHIM x DP 4-arm orthogonal quads in same split
  - pack_d_wide_lf/   ( 7.0 h): phonation-aware wide-F0 LF (20..46 Hz & 540..1160 Hz)

All clips are 2.0..4.5 s (100..225 frames @ 50 Hz), strictly validated against M33
bounds, written atomically with resumable shard checkpoints, and live-reported to
http://127.0.0.1:8788/ via progress.json & pipeline.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, resample_poly

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TT3_SRC = Path(__file__).resolve().parents[1]
if str(TT3_SRC) not in sys.path:
    sys.path.insert(0, str(TT3_SRC))

from m33_contract import (  # noqa: E402
    M33_INDEX as IDX,
    M33_MAX,
    M33_MIN,
    M33_NAMES,
    M33_NEUTRAL,
    M33_TO_VTL19,
    VTL19_TO_M33_IDX,
)
from verify_m33_native import DLL_PATH, M33NativeSynth, SR_48K, SR_24K, STEP_200HZ_SAMPLES, ensure_g2019_speaker  # noqa: E402

PACK_SEED_ID = {
    "pack_a_shim_dp0": 101,
    "pack_b_dp_mid": 202,
    "pack_c_quad": 303,
    "pack_d_wide_lf": 404,
}

STATE_BANK_PATH = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "states" / "states_jd2_r21.npz"
OUT_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/shards_m33_shim_50h")
SR_16K = 16000
HOP_16K = 320
CONTROL_HZ_50 = 50
CONTROL_HZ_200 = 200
PREROLL_200HZ = 16  # 80 ms preroll @ 200 Hz (>13x VTL's 6 ms smoothing constant)

DURATION_FRAME_CHOICES = (100, 125, 150, 175, 200, 225)  # 2.0s .. 4.5s @ 50 Hz
PACK_TARGETS_HOURS = {
    "pack_a_shim_dp0": 15.0,
    "pack_b_dp_mid": 10.0,
    "pack_c_quad": 18.0,
    "pack_d_wide_lf": 7.0,
}

# LF 16 kHz / 32 kHz noise shaping filters
_LF_DARK_B, _LF_DARK_A = butter(2, [350.0 / 8000.0, 2600.0 / 8000.0], btype="bandpass")
_LF_BRIGHT_B, _LF_BRIGHT_A = butter(2, [1800.0 / 8000.0, 7200.0 / 8000.0], btype="bandpass")
_LF_FRIC_B, _LF_FRIC_A = butter(2, 1700.0 / 8000.0, btype="highpass")
_LF_DC_B, _LF_DC_A = butter(2, 16.0 / 8000.0, btype="highpass")


def smooth_3rd_order(x: np.ndarray, tau_sec: float, fs: float = 200.0) -> np.ndarray:
    """Critically damped 3rd-order low-pass target approximation filter (zero-lag compensated)."""
    if tau_sec <= 1e-4 or len(x) < 4:
        return x.copy()
    a = math.exp(-1.0 / (tau_sec * fs))
    b = np.array([(1.0 - a) ** 3], dtype=np.float64)
    den = np.array([1.0, -3.0 * a, 3.0 * a * a, -(a ** 3)], dtype=np.float64)
    # Pad edges to avoid startup transient
    pad = min(len(x) - 1, int(round(4.0 * tau_sec * fs)) + 2)
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    y = lfilter(b, den, padded, axis=0)
    shift = int(round(2.5 * tau_sec * fs))
    start = pad + shift
    end = start + len(x)
    if end <= len(y):
        return y[start:end]
    return y[pad : pad + len(x)]


def smooth_m33_trajectory(raw_200: np.ndarray, f0_200: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = np.empty_like(raw_200)
    slow_cols = [IDX[n] for n in ("HX", "HY", "JX", "JA", "TCX", "TCY", "TRX", "TRY", "LH", "LP", "VO")]
    fast_tract = [IDX[n] for n in ("LD", "VS", "TTX", "TTY", "TBX", "TBY", "TS1", "TS2", "TS3")]
    fast_glot = [IDX[n] for n in ("PR", "XB", "XT", "CA", "RA")]
    qual_glot = [IDX[n] for n in ("LAG", "FL", "DP", "SKEW", "REG", "ASP_G", "ASP_TILT", "SHIM")]

    out[:, slow_cols] = smooth_3rd_order(raw_200[:, slow_cols], 0.024)
    out[:, fast_tract] = smooth_3rd_order(raw_200[:, fast_tract], 0.013)
    out[:, fast_glot] = smooth_3rd_order(raw_200[:, fast_glot], 0.006)
    out[:, qual_glot] = smooth_3rd_order(raw_200[:, qual_glot], 0.018)
    np.clip(out, M33_MIN, M33_MAX, out=out)

    log_f0 = np.log(np.maximum(f0_200, 15.0))[:, None]
    f0_sm = np.exp(smooth_3rd_order(log_f0, 0.016)[:, 0])
    return out, f0_sm


class M33StateBank:
    """Read-only loader for states_jd2_r21.npz + R21 auto-root lookup for valid TRX/TRY baselines."""

    def __init__(self, engine) -> None:
        self.engine = engine
        with np.load(STATE_BANK_PATH, allow_pickle=False) as d:
            self.vowels = np.asarray(d["vowels"], dtype=np.float64)
            self.closures = np.asarray(d["closures"], dtype=np.float64)
            self.fricatives = np.asarray(d["fricatives"], dtype=np.float64)
            self.laterals = np.asarray(d["laterals"], dtype=np.float64)
            self.approximants = np.asarray(d["approximants"], dtype=np.float64)
        self._cache: dict[tuple[str, int], np.ndarray] = {}
        # Pre-index wide-jaw low vowels (JA < -3.8 deg) for balanced jaw opening coverage
        self.low_vowel_idxs = np.flatnonzero(self.vowels[:, 3] < -3.6)
        if len(self.low_vowel_idxs) < 5:
            self.low_vowel_idxs = np.argsort(self.vowels[:, 3])[: max(10, len(self.vowels) // 4)]

    def get_tract19_m33order(self, pool_name: str, idx: int) -> np.ndarray:
        key = (pool_name, idx)
        if key not in self._cache:
            arr = getattr(self, pool_name)
            pose17 = arr[idx]
            tract19 = np.zeros(19, dtype=np.float64)
            tract19[M33_TO_VTL19[:17]] = pose17
            self.engine.set_manual_root(False)
            try:
                _, _, eff = self.engine.inversion_profile(tract19)
            finally:
                self.engine.set_manual_root(True)
            self._cache[key] = np.asarray(eff, dtype=np.float64)[VTL19_TO_M33_IDX]
        return self._cache[key].copy()


def sample_base_articulation(
    bank: M33StateBank,
    n_frames_50: int,
    rng: np.random.Generator,
    *,
    wide_jaw_boost: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample natural 200 Hz 20-dim tract sequence + (voiced, is_sil) masks."""
    n200 = n_frames_50 * 4
    tract20 = np.repeat(M33_NEUTRAL[:20][None, :], n200, axis=0)
    voiced = np.zeros(n200, dtype=bool)
    is_sil = np.zeros(n200, dtype=bool)
    span19 = M33_MAX[:19] - M33_MIN[:19]

    def ms2st(ms: float) -> int:
        return max(3, int(round(ms * 0.2)))

    # Initial brief silence
    cur = 0
    if rng.random() < 0.70:
        d = ms2st(rng.uniform(45.0, 140.0))
        v0 = bank.get_tract19_m33order("vowels", int(rng.integers(len(bank.vowels))))
        tract20[:d, :19] = v0
        is_sil[:d] = True
        cur = d

    # Continuous larynx height contour (LH in [-0.85, +0.85])
    lh_base = float(rng.uniform(-0.75, 0.75)) if rng.random() < 0.65 else float(rng.uniform(-0.15, 0.15))
    lh_slope = float(rng.uniform(-0.35, 0.35))
    lh_curve = np.clip(lh_base + lh_slope * np.linspace(-0.5, 0.5, n200), -0.92, 0.92)
    tract20[:, 19] = lh_curve

    # Independent tongue root bias (pharyngealization / ATR-RTR variation)
    trx_bias = float(rng.uniform(-0.65, 0.65)) if rng.random() < 0.45 else 0.0
    try_bias = float(rng.uniform(-0.55, 0.55)) if rng.random() < 0.45 else 0.0

    next_vowel = True
    while cur < n200 - ms2st(80.0):
        # Occasional short phrase pause
        if cur > ms2st(450.0) and rng.random() < 0.09:
            d = min(n200 - cur, ms2st(rng.uniform(80.0, 220.0)))
            tract20[cur : cur + d, :19] = tract20[max(0, cur - 1), :19]
            is_sil[cur : cur + d] = True
            cur += d
            next_vowel = True
            continue

        if next_vowel:
            d = min(n200 - cur, ms2st(rng.uniform(90.0, 290.0)))
            if wide_jaw_boost and rng.random() < 0.22:
                vi = int(rng.choice(bank.low_vowel_idxs))
            else:
                vi = int(rng.integers(len(bank.vowels)))
            pose = bank.get_tract19_m33order("vowels", vi)
            pose += rng.normal(0.0, 0.025 * span19)
            # Enforce anatomical jaw-tongue coupling for low vowels while preserving closed-jaw high vowels
            if pose[IDX["TCY"]] < -1.8 and pose[IDX["JA"]] > -3.2:
                pose[IDX["JA"]] = float(rng.uniform(-6.4, -4.1))
            elif wide_jaw_boost and rng.random() < 0.15:
                pose[IDX["JA"]] = float(np.clip(pose[IDX["JA"]] - rng.uniform(0.5, 1.6), -6.9, -0.5))
            pose[IDX["VO"]] = float(rng.uniform(0.25, 0.85)) if rng.random() < 0.16 else -0.1
            pose[IDX["TRX"]] += trx_bias
            pose[IDX["TRY"]] += try_bias
            tract20[cur : cur + d, :19] = np.clip(pose, M33_MIN[:19], M33_MAX[:19])
            voiced[cur : cur + d] = True
            cur += d
            next_vowel = bool(rng.random() < 0.32)
        else:
            r = rng.random()
            if r < 0.28:
                d = min(n200 - cur, ms2st(rng.uniform(60.0, 150.0)))
                pose = bank.get_tract19_m33order("approximants", int(rng.integers(len(bank.approximants))))
                v_flag = True
            elif r < 0.48:
                d = min(n200 - cur, ms2st(rng.uniform(65.0, 150.0)))
                pose = bank.get_tract19_m33order("laterals", int(rng.integers(len(bank.laterals))))
                v_flag = True
            elif r < 0.68:
                d = min(n200 - cur, ms2st(rng.uniform(65.0, 150.0)))
                pose = bank.get_tract19_m33order("closures", int(rng.integers(len(bank.closures))))
                pose[IDX["VO"]] = float(rng.uniform(0.40, 0.90))
                v_flag = True
            elif r < 0.86:
                d = min(n200 - cur, ms2st(rng.uniform(70.0, 165.0)))
                pose = bank.get_tract19_m33order("fricatives", int(rng.integers(len(bank.fricatives))))
                pose[IDX["VO"]] = -0.1
                v_flag = bool(rng.random() < 0.45)
            else:
                d = min(n200 - cur, ms2st(rng.uniform(45.0, 110.0)))
                pose = bank.get_tract19_m33order("closures", int(rng.integers(len(bank.closures))))
                pose[IDX["VO"]] = -0.1
                v_flag = bool(rng.random() < 0.40)
            pose += rng.normal(0.0, 0.015 * span19)
            pose[IDX["TRX"]] += 0.5 * trx_bias
            pose[IDX["TRY"]] += 0.5 * try_bias
            tract20[cur : cur + d, :19] = np.clip(pose, M33_MIN[:19], M33_MAX[:19])
            voiced[cur : cur + d] = v_flag
            cur += d
            next_vowel = True

    if cur < n200:
        tract20[cur:, :19] = tract20[max(0, cur - 1), :19]
        is_sil[cur:] = True

    return tract20, voiced & (~is_sil), is_sil


def sample_pitch_contour(n200: int, f0_lo: float, f0_hi: float, rng: np.random.Generator) -> np.ndarray:
    base = float(np.exp(rng.uniform(np.log(f0_lo), np.log(f0_hi))))
    n_knots = int(rng.integers(4, 9))
    t_k = np.linspace(0.0, 1.0, n_knots)
    st_k = rng.uniform(-4.5, 4.5, size=n_knots)
    # Gentle declination
    st_k += np.linspace(0.8, -1.2, n_knots)
    st = np.interp(np.linspace(0.0, 1.0, n200), t_k, st_k)
    f0 = base * (2.0 ** (st / 12.0))
    return np.clip(f0, f0_lo * 0.92, f0_hi * 1.08)


def fill_source_for_mode(
    m33: np.ndarray,
    voiced: np.ndarray,
    is_sil: np.ndarray,
    mode: str,
    rng: np.random.Generator,
    *,
    shim_val: float,
    dp_val: float,
) -> tuple[float, float]:
    """Populate 13 source dims according to phonation mode + explicit SHIM & DP values."""
    n200 = len(m33)
    # Base phonation presets
    if mode == "modal":
        pr = rng.uniform(620.0, 1180.0)
        xb = rng.uniform(0.025, 0.068)
        xt = np.clip(xb + rng.uniform(-0.015, 0.015), -0.05, 0.30)
        ca = rng.uniform(0.005, 0.045)
        lag = rng.uniform(0.95, 1.65)
        ra = rng.uniform(0.82, 1.00)
        fl = rng.uniform(5.0, 28.0)
        skew = rng.uniform(0.05, 0.28)
        reg = rng.uniform(0.05, 0.30)
        asp_g = rng.uniform(0.0, 0.08)
        asp_tilt = rng.uniform(-0.4, 0.4)
        f0_range = (75.0, 320.0)
    elif mode == "breathy":
        pr = rng.uniform(520.0, 1050.0)
        xb = rng.uniform(0.065, 0.140)
        xt = np.clip(xb + rng.uniform(-0.01, 0.03), -0.05, 0.30)
        ca = rng.uniform(0.06, 0.17)
        lag = rng.uniform(0.55, 1.25)
        ra = rng.uniform(0.55, 0.92)
        fl = rng.uniform(10.0, 38.0)
        skew = rng.uniform(-0.25, 0.08)
        reg = rng.uniform(0.25, 0.65)
        asp_g = rng.uniform(0.32, 0.92)
        asp_tilt = rng.uniform(-0.85, 0.65)
        f0_range = (85.0, 340.0)
    elif mode == "falsetto":
        pr = rng.uniform(550.0, 1200.0)
        xb = rng.uniform(0.045, 0.110)
        xt = np.clip(xb + rng.uniform(0.0, 0.03), -0.05, 0.30)
        ca = rng.uniform(0.03, 0.12)
        lag = rng.uniform(0.15, 0.85)
        ra = rng.uniform(0.45, 0.90)
        fl = rng.uniform(4.0, 24.0)
        skew = rng.uniform(-0.35, 0.05)
        reg = rng.uniform(0.62, 0.98)
        asp_g = rng.uniform(0.08, 0.45)
        asp_tilt = rng.uniform(-0.2, 0.85)
        f0_range = (240.0, 540.0)
    elif mode == "pressed":
        pr = rng.uniform(850.0, 1480.0)
        xb = rng.uniform(-0.015, 0.025)
        xt = np.clip(xb + rng.uniform(-0.012, 0.012), -0.05, 0.30)
        ca = rng.uniform(-0.06, 0.015)
        lag = rng.uniform(1.45, 2.55)
        ra = rng.uniform(0.88, 1.00)
        fl = rng.uniform(5.0, 30.0)
        skew = rng.uniform(0.20, 0.46)
        reg = rng.uniform(0.0, 0.22)
        asp_g = rng.uniform(0.0, 0.06)
        asp_tilt = rng.uniform(-0.3, 0.3)
        f0_range = (70.0, 290.0)
    else:  # creaky / transitional
        pr = rng.uniform(480.0, 1020.0)
        xb = rng.uniform(-0.01, 0.04)
        xt = np.clip(xb + rng.uniform(-0.012, 0.015), -0.05, 0.30)
        ca = rng.uniform(-0.03, 0.035)
        lag = rng.uniform(1.25, 2.40)
        ra = rng.uniform(0.75, 1.00)
        fl = rng.uniform(12.0, 52.0)
        skew = rng.uniform(0.10, 0.42)
        reg = rng.uniform(0.0, 0.25)
        asp_g = rng.uniform(0.0, 0.14)
        asp_tilt = rng.uniform(-0.5, 0.3)
        f0_range = (52.0, 240.0)

    # Apply gentle intra-utterance dynamics on PR & SHIM/DP; keep subglottal PR active on voiceless obstruents
    t = np.linspace(0.0, 1.0, n200)
    pr_env = pr * (1.0 + 0.14 * np.sin(2.0 * np.pi * rng.uniform(0.7, 2.2) * t + rng.uniform(0.0, 6.28)))
    voiceless_obs = (~voiced) & (~is_sil)
    m33[:, IDX["PR"]] = np.where(
        voiced,
        np.clip(pr_env, 260.0, 1550.0),
        np.where(voiceless_obs, np.clip(0.85 * pr_env, 420.0, 1250.0), 0.0),
    )
    m33[:, IDX["XB"]] = np.where(voiced, xb, np.where(voiceless_obs, 0.17, 0.14))
    m33[:, IDX["XT"]] = np.where(voiced, xt, np.where(voiceless_obs, 0.17, 0.14))
    m33[:, IDX["CA"]] = np.where(voiced, ca, np.where(voiceless_obs, 0.12, 0.08))
    m33[:, IDX["LAG"]] = lag
    m33[:, IDX["RA"]] = np.where(voiced, ra, 0.0)
    m33[:, IDX["FL"]] = fl
    m33[:, IDX["DP"]] = np.where(voiced, dp_val, 0.0)
    m33[:, IDX["SKEW"]] = skew
    m33[:, IDX["REG"]] = reg
    m33[:, IDX["ASP_G"]] = np.where(voiced, asp_g, 0.0)
    m33[:, IDX["ASP_TILT"]] = asp_tilt
    m33[:, IDX["SHIM"]] = np.where(voiced, shim_val, 0.0)
    return f0_range


def render_m33_wide_lf(
    engine,
    m33_200: np.ndarray,
    f0_200: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Phonation-aware M33 wide-range LF synthesizer (20..1200 Hz) with orthogonal DP, SHIM, SKEW, REG, ASP."""
    from tt3.wide_f0_synth import (
        SRC_SR_32K,
        STFT_HOP_16K,
        STFT_N_FFT_16K,
        STFT_WIN_16K,
        TRANSFER_N_48K,
        _render_lf_pulse,
    )
    from phonetic_core.vocal_tract.engine import dp

    n200 = len(m33_200)
    n50 = n200 // 4
    n_samp_16k = n50 * HOP_16K
    n_samp_32k = n_samp_16k * 2

    # 1. Adaptive keyframe R21 geometry + p2_transfer (matching wide_f0_synth.py: ~30 keyframes/3s -> 4x realtime!)
    mag_buf = np.empty(TRANSFER_N_48K, dtype=np.float64)
    pha_buf = np.empty(TRANSFER_N_48K, dtype=np.float64)
    n_bins = STFT_N_FFT_16K // 2 + 1

    tract20_50 = m33_200[2 : n50 * 4 : 4, :20]
    span20 = np.maximum(M33_MAX[:20] - M33_MIN[:20], 1e-3)
    key_idx: list[int] = [0]
    last_k = 0
    for fi in range(1, n50 - 1):
        delta = float(np.max(np.abs(tract20_50[fi] - tract20_50[last_k]) / span20))
        if (fi - last_k) >= 6 or delta >= 0.18:
            key_idx.append(fi)
            last_k = fi
    if key_idx[-1] != n50 - 1:
        key_idx.append(n50 - 1)
    k_arr = np.asarray(key_idx, dtype=np.int64)
    n_k = len(k_arr)

    log_mag_k = np.empty((n_k, n_bins), dtype=np.float64)
    cos_ph_k = np.empty((n_k, n_bins), dtype=np.float64)
    sin_ph_k = np.empty((n_k, n_bins), dtype=np.float64)
    ar_k = np.empty((n_k, 65), dtype=np.float64)

    for ki, fi in enumerate(key_idx):
        cur_t20 = tract20_50[fi]
        tube = engine.prepare_tube(cur_t20[M33_TO_VTL19], larynx_height=float(cur_t20[19]))
        ar = np.asarray(tube["areas"], dtype=np.float64)
        if len(ar) != 65:
            ar = np.interp(np.linspace(0.0, 1.0, 65), np.linspace(0.0, 1.0, len(ar)), ar)
        ar_k[ki] = ar
        rc = engine.geom.p2_transfer(TRANSFER_N_48K, dp(mag_buf), dp(pha_buf))
        if rc != 0 or not np.all(np.isfinite(mag_buf[:n_bins])):
            raise RuntimeError(f"p2_transfer failed: {rc}")
        mag = np.clip(mag_buf[:n_bins], 1e-4, 80.0)
        ph = pha_buf[:n_bins]
        log_mag_k[ki] = np.log(mag)
        cos_ph_k[ki] = np.cos(ph)
        sin_ph_k[ki] = np.sin(ph)

    all_t = np.arange(n50, dtype=np.float64)
    idx_hi = np.clip(np.searchsorted(k_arr, all_t, side="right"), 1, n_k - 1)
    idx_lo = idx_hi - 1
    span_t = np.maximum(1.0, (k_arr[idx_hi] - k_arr[idx_lo]).astype(np.float64))
    w = ((all_t - k_arr[idx_lo]) / span_t)[:, None]
    mag_50 = np.exp((1.0 - w) * log_mag_k[idx_lo] + w * log_mag_k[idx_hi])
    ph_50 = np.arctan2((1.0 - w) * sin_ph_k[idx_lo] + w * sin_ph_k[idx_hi], (1.0 - w) * cos_ph_k[idx_lo] + w * cos_ph_k[idx_hi])
    mag_50[:, 0] = 0.0
    mag_50[:, -1] *= 0.25
    H_50 = mag_50 * np.exp(1j * ph_50)
    areas_50 = ((1.0 - w) * ar_k[idx_lo] + w * ar_k[idx_hi]).astype(np.float32)
    min_oral_50 = np.min(areas_50[:, 18:], axis=1).astype(np.float64)

    # 2. Event-driven 32 kHz M33-calibrated LF glottal pulse train (strictly orthogonal DP vs SHIM)
    exc_32k = np.zeros(n_samp_32k, dtype=np.float64)
    open_env_32k = np.zeros(n_samp_32k, dtype=np.float64)
    pos = 0.0
    cycle_idx = 0
    step_32k = SRC_SR_32K / CONTROL_HZ_200

    while int(pos) < n_samp_32k - 8:
        i200 = min(n200 - 1, int(pos / step_32k))
        r = m33_200[i200]
        f0 = float(np.clip(f0_200[i200], 20.0, 1200.0))
        pr_pa = float(r[IDX["PR"]])
        xb, xt, ca = float(r[IDX["XB"]]), float(r[IDX["XT"]]), float(r[IDX["CA"]])
        lag, ra, fl = float(r[IDX["LAG"]]), float(r[IDX["RA"]]), float(r[IDX["FL"]])
        dp_val, skew, reg = float(r[IDX["DP"]]), float(r[IDX["SKEW"]]), float(r[IDX["REG"]])
        shim_pct = float(r[IDX["SHIM"]])

        pr_eff = max(0.0, pr_pa - 120.0) / 800.0
        ra_pos = max(0.0, ra)
        adduct = float(np.clip(1.25 - 4.2 * max(0.0, 0.5 * (xb + xt) - 0.04), 0.0, 1.0))
        amp = math.sqrt(pr_eff) * ra_pos * (0.25 + 0.75 * adduct)
        nom_period = SRC_SR_32K / f0
        if amp < 1e-3:
            pos += max(16.0, min(nom_period, 160.0))
            cycle_idx += 1
            continue

        # Explicit M33 mapping into LF parameters (Oq, asymmetry am, return phase ta_rel)
        lag_n = float(np.clip(lag / 3.1415, 0.0, 1.0))
        skew_n = float(np.clip(skew + 0.5, 0.0, 1.0))  # 0 (-0.5 soft) .. 1 (+0.5 bright)
        ca_n = float(np.clip((ca + 0.05) / 0.20, 0.0, 1.0))
        oq = float(np.clip(0.54 - 0.20 * lag_n - 0.14 * (skew_n - 0.5) + 0.24 * reg + 0.18 * ca_n, 0.24, 0.90))
        am = float(np.clip(0.64 + 0.14 * skew_n + 0.06 * lag_n - 0.10 * reg, 0.56, 0.85))
        ta_rel = float(np.clip(0.026 + 0.075 * (1.0 - skew_n) + 0.055 * reg + 0.035 * ca_n, 0.0045, 0.18))

        # Period flutter (FL) + strictly orthogonal DP (odd/even) vs SHIM (i.i.d. uniform)
        fl_01 = float(np.clip(fl / 100.0, 0.0, 1.0))
        period = float(np.clip(nom_period * (1.0 + float(rng.normal(0.0, fl_01 * 0.035))), 18.0, 2200.0))
        dp_mult = (1.0 - 0.5 * dp_val) if (cycle_idx % 2 == 1) else 1.0
        shim_mult = 1.0 + 0.2 * (shim_pct / 100.0) * float(rng.uniform(-1.0, 1.0))

        n_c = max(6, int(round(period)))
        pulse = _render_lf_pulse(n_c, oq, am, ta_rel)
        f0_comp = float(np.clip((120.0 / f0) ** 0.22, 0.68, 1.42))
        p_scaled = pulse * (amp * dp_mult * shim_mult * f0_comp)

        s0 = int(round(pos))
        s1 = min(n_samp_32k, s0 + n_c)
        if s1 > s0:
            exc_32k[s0:s1] += p_scaled[: s1 - s0]
            oe = min(s1, s0 + max(1, int(round(oq * n_c))))
            open_env_32k[s0:oe] = np.maximum(open_env_32k[s0:oe], amp)

        pos += period
        cycle_idx += 1

    exc_16k = resample_poly(exc_32k, 1, 2)[:n_samp_16k].astype(np.float64)
    open_16k = open_env_32k[::2][:n_samp_16k]

    # 3. Dual-band M33 aspiration noise driven by ASP_G & ASP_TILT + oral frication
    t_idx = np.linspace(0.0, n200 - 1, n_samp_16k)
    pr_16k = np.interp(t_idx, np.arange(n200), m33_200[:, IDX["PR"]])
    ca_16k = np.interp(t_idx, np.arange(n200), m33_200[:, IDX["CA"]])
    asp_g_16k = np.interp(t_idx, np.arange(n200), m33_200[:, IDX["ASP_G"]])
    asp_t_16k = np.interp(t_idx, np.arange(n200), m33_200[:, IDX["ASP_TILT"]])
    pr_flow = np.sqrt(np.maximum(0.0, pr_16k - 100.0) / 800.0)

    raw_n = rng.normal(0.0, 1.0, size=n_samp_16k)
    n_dark = lfilter(_LF_DARK_B, _LF_DARK_A, raw_n)
    n_bright = lfilter(_LF_BRIGHT_B, _LF_BRIGHT_A, raw_n)
    w_bright = 0.5 * (asp_t_16k + 1.0)
    shaped_n = (1.0 - w_bright) * n_dark + w_bright * n_bright
    asp_gain = pr_flow * (0.008 + 0.06 * np.clip(ca_16k * 2.0, 0.0, 0.8) + 0.22 * asp_g_16k) * (0.45 + 0.55 * open_16k)

    area_16k = np.interp(np.linspace(0.0, max(0, n50 - 1), n_samp_16k), np.arange(n50), min_oral_50)
    fric_gate = np.clip((0.25 - area_16k) / 0.22, 0.0, 1.0) * np.clip((area_16k - 0.002) / 0.015, 0.0, 1.0)
    fric_n = lfilter(_LF_FRIC_B, _LF_FRIC_A, rng.normal(0.0, 1.0, size=n_samp_16k)) * (pr_flow * fric_gate * 0.14)

    total_exc = exc_16k + shaped_n * asp_gain + fric_n

    # 4. Vectorized time-varying OLA filtering through R21 H(f)
    win = np.hanning(STFT_WIN_16K)
    n_hops = (n_samp_16k - STFT_WIN_16K) // STFT_HOP_16K + 1
    s_stride = total_exc.strides[0]
    frames_mat = np.lib.stride_tricks.as_strided(
        total_exc, shape=(n_hops, STFT_WIN_16K), strides=(STFT_HOP_16K * s_stride, s_stride)
    )
    fi_idx = np.minimum(n50 - 1, np.arange(n_hops) // 2)
    spec = np.fft.rfft(frames_mat * win[None, :], n=STFT_N_FFT_16K, axis=1) * H_50[fi_idx]
    yt_mat = np.fft.irfft(spec, n=STFT_N_FFT_16K, axis=1)[:, :STFT_WIN_16K] * win[None, :]
    win2 = win * win
    out = np.zeros(n_samp_16k, dtype=np.float64)
    wsum = np.zeros(n_samp_16k, dtype=np.float64)
    for hi in range(n_hops):
        s0 = hi * STFT_HOP_16K
        out[s0 : s0 + STFT_WIN_16K] += yt_mat[hi]
        wsum[s0 : s0 + STFT_WIN_16K] += win2
    out = out / np.maximum(wsum, 1e-6)
    out = lfilter(_LF_DC_B, _LF_DC_A, out)
    return out.astype(np.float32), areas_50


# ---------------------------------------------------------------------------
# Worker-local synth singleton
# ---------------------------------------------------------------------------
_W_SYNTH: M33NativeSynth | None = None
_W_BANK: M33StateBank | None = None


def _silence_native_worker_stdout() -> None:
    """Redirect child process OS/C stdout fd 1 to devnull so VTL2.4 C++ printf never slows pipes."""
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        if devnull_fd != 1:
            os.dup2(devnull_fd, 1)
        if os.name == "nt":
            import ctypes
            import msvcrt
            ctypes.windll.kernel32.SetStdHandle(-11, msvcrt.get_osfhandle(1))
        if devnull_fd not in (0, 1, 2):
            os.close(devnull_fd)
    except OSError:
        pass


def _init_worker() -> None:
    global _W_SYNTH, _W_BANK
    _silence_native_worker_stdout()
    _W_SYNTH = M33NativeSynth(DLL_PATH, section_count=65)
    _W_BANK = M33StateBank(_W_SYNTH.engine)


def precompute_tubes_50hz_interp(
    engine, m33_200: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lossless glottis27-style 50 Hz exact R21 geometry + steady-state cache + 200 Hz linear tube interpolation.

    Directly builds contiguous `(PREROLL + n200, ntube)` arrays for single-call C++ `vtlSynthesizeM33Batch`.
    For Pack C 4-arm quads, sharing these contiguous arrays across all 4 arms is 100% bit-exact lossless.
    """
    n200 = len(m33_200)
    n50 = n200 // 4
    anchors = list(range(0, n200, 4))
    if anchors[-1] != n200 - 1:
        anchors.append(n200 - 1)

    anchor_tubes: dict[int, dict[str, Any]] = {}
    prev_t20: np.ndarray | None = None
    prev_tube: dict[str, Any] | None = None
    for idx in anchors:
        cur_t20 = m33_200[idx, :20]
        if prev_t20 is not None and float(np.max(np.abs(cur_t20 - prev_t20))) < 1e-4:
            anchor_tubes[idx] = prev_tube
        else:
            prev_tube = engine.prepare_tube(cur_t20[M33_TO_VTL19], larynx_height=float(cur_t20[19]))
            prev_t20 = cur_t20
            anchor_tubes[idx] = prev_tube

    t_first = anchor_tubes[0]
    ntube = len(t_first["lengths"])
    total_steps = PREROLL_200HZ + n200
    len_seq = np.empty((total_steps, ntube), dtype=np.float64)
    area_seq = np.empty((total_steps, ntube), dtype=np.float64)
    art_seq = np.empty((total_steps, ntube), dtype=np.int32)
    ext_seq = np.empty((total_steps, 3), dtype=np.float64)

    len_seq[:PREROLL_200HZ] = t_first["lengths"]
    area_seq[:PREROLL_200HZ] = t_first["areas"]
    art_seq[:PREROLL_200HZ] = t_first["articulators"]
    ext_seq[:PREROLL_200HZ] = t_first["extras"]

    areas_50 = np.zeros((n50, 65), dtype=np.float32)
    ai = 0
    n_anc = len(anchors)
    for k in range(n200):
        while ai + 1 < n_anc and k > anchors[ai + 1]:
            ai += 1
        a0 = anchors[ai]
        a1 = anchors[ai + 1] if ai + 1 < n_anc else a0
        dst = PREROLL_200HZ + k
        if a0 == a1 or k == a0:
            tb = anchor_tubes[a0]
            len_seq[dst] = tb["lengths"]
            area_seq[dst] = tb["areas"]
            art_seq[dst] = tb["articulators"]
            ext_seq[dst] = tb["extras"]
        elif k == a1:
            tb = anchor_tubes[a1]
            len_seq[dst] = tb["lengths"]
            area_seq[dst] = tb["areas"]
            art_seq[dst] = tb["articulators"]
            ext_seq[dst] = tb["extras"]
        else:
            t0, t1 = anchor_tubes[a0], anchor_tubes[a1]
            if t0 is t1:
                len_seq[dst] = t0["lengths"]
                area_seq[dst] = t0["areas"]
                art_seq[dst] = t0["articulators"]
                ext_seq[dst] = t0["extras"]
            else:
                w = (k - a0) / (a1 - a0)
                len_seq[dst] = t0["lengths"] * (1.0 - w) + t1["lengths"] * w
                area_seq[dst] = t0["areas"] * (1.0 - w) + t1["areas"] * w
                art_seq[dst] = t0["articulators"] if w < 0.5 else t1["articulators"]
                ext_seq[dst] = t0["extras"] * (1.0 - w) + t1["extras"] * w
        if k % 4 == 2 and (k // 4) < n50:
            ar = area_seq[dst]
            if len(ar) != 65:
                ar = np.interp(np.linspace(0.0, 1.0, 65), np.linspace(0.0, 1.0, len(ar)), ar)
            areas_50[k // 4] = ar.astype(np.float32)
    return len_seq, area_seq, art_seq, ext_seq, areas_50


def render_g2019_with_areas(
    synth: M33NativeSynth,
    m33_200: np.ndarray,
    f0_200: np.ndarray,
    seed: int,
    *,
    precomputed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render 200 Hz trajectory via single-call AVX2 C++ `vtlSynthesizeM33Batch`, returning (wav_16k, areas65_50hz)."""
    n200 = len(m33_200)
    n50 = n200 // 4
    if precomputed is None:
        len_seq, area_seq, art_seq, ext_seq, areas_50 = precompute_tubes_50hz_interp(synth.engine, m33_200)
    else:
        len_seq, area_seq, art_seq, ext_seq, areas_50 = precomputed

    # Build preroll with smooth 60 ms pressure ramp
    pre_m33 = np.repeat(m33_200[[0]], PREROLL_200HZ, axis=0)
    n_ramp = min(12, PREROLL_200HZ)
    ramp = np.linspace(0.0, 1.0, n_ramp)
    pre_m33[:n_ramp, IDX["PR"]] *= ramp * ramp * (3.0 - 2.0 * ramp)
    pre_f0 = np.full(PREROLL_200HZ, float(f0_200[0]), dtype=np.float64)

    full_m33 = np.concatenate([pre_m33, m33_200], axis=0)
    full_f0 = np.clip(np.concatenate([pre_f0, f0_200], axis=0), 42.0, 585.0)
    total_steps = len(full_m33)
    ntube = len_seq.shape[1]

    from phonetic_core.vocal_tract.engine import dp, ip
    g10_seq = np.empty((total_steps, 10), dtype=np.float64)
    g10_seq[:, 0] = full_f0
    g10_seq[:, 1] = full_m33[:, IDX["PR"]] * 10.0
    g10_seq[:, 2] = full_m33[:, IDX["XB"]]
    g10_seq[:, 3] = full_m33[:, IDX["XT"]]
    g10_seq[:, 4] = full_m33[:, IDX["CA"]]
    g10_seq[:, 5] = full_m33[:, IDX["LAG"]]
    g10_seq[:, 6] = full_m33[:, IDX["RA"]]
    g10_seq[:, 7] = full_m33[:, IDX["DP"]]
    g10_seq[:, 8] = full_m33[:, IDX["SKEW"]]
    g10_seq[:, 9] = full_m33[:, IDX["FL"]]
    src_seq = np.ascontiguousarray(full_m33[:, [IDX["REG"], IDX["ASP_G"], IDX["ASP_TILT"], IDX["SHIM"]]], dtype=np.float64)

    wav_48k = np.empty(total_steps * STEP_200HZ_SAMPLES, dtype=np.float64)
    if getattr(synth, "has_batch_api", False):
        rc = synth.lib.vtlSynthesizeM33Batch(
            total_steps, STEP_200HZ_SAMPLES, ntube,
            dp(wav_48k), dp(len_seq), dp(area_seq), ip(art_seq), dp(ext_seq), dp(g10_seq), dp(src_seq), int(seed),
        )
        if rc != 0:
            raise RuntimeError(f"vtlSynthesizeM33Batch failed: {rc}")
    else:
        if synth.lib.vtlResetTractSynthesis() != 0:
            raise RuntimeError("vtlResetTractSynthesis failed")
        dummy = np.empty(1, dtype=np.float64)
        for idx in range(total_steps):
            rc = synth.lib.vtlSetM33SourceControls(
                float(src_seq[idx, 0]), float(src_seq[idx, 1]), float(src_seq[idx, 2]), float(src_seq[idx, 3]),
                int(seed), 1 if idx == 0 else 0,
            )
            if rc != 0:
                raise RuntimeError(f"vtlSetM33SourceControls failed: {rc}")
            e0, e1, e2 = float(ext_seq[idx, 0]), float(ext_seq[idx, 1]), float(ext_seq[idx, 2])
            if idx == 0:
                if synth.lib.vtlSynthesisAddTube(0, dp(dummy), dp(len_seq[idx]), dp(area_seq[idx]), ip(art_seq[idx]), e0, e1, e2, dp(g10_seq[idx])) != 0:
                    raise RuntimeError("vtlSynthesisAddTube(0) failed")
            s0 = idx * STEP_200HZ_SAMPLES
            if synth.lib.vtlSynthesisAddTube(STEP_200HZ_SAMPLES, dp(wav_48k[s0 : s0 + STEP_200HZ_SAMPLES]), dp(len_seq[idx]), dp(area_seq[idx]), ip(art_seq[idx]), e0, e1, e2, dp(g10_seq[idx])) != 0:
                raise RuntimeError(f"vtlSynthesisAddTube failed at {idx}")

    wav_16k = resample_poly(wav_48k, 1, 3).astype(np.float32)
    cut = PREROLL_200HZ * (SR_16K // CONTROL_HZ_200)
    core_16k = wav_16k[cut : cut + n50 * HOP_16K].copy()
    fade = np.linspace(0.0, 1.0, min(160, len(core_16k)), dtype=np.float32)
    core_16k[: len(fade)] *= fade * fade * (3.0 - 2.0 * fade)
    return core_16k, areas_50


def downsample_labels_50hz(m33_200: np.ndarray, f0_200: np.ndarray, voiced_200: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n50 = len(m33_200) // 4
    m33_50 = m33_200[: n50 * 4].reshape(n50, 4, 33).mean(axis=1).astype(np.float32)
    f0_50 = np.exp(np.log(np.maximum(f0_200[: n50 * 4], 15.0)).reshape(n50, 4).mean(axis=1)).astype(np.float32)
    vf0_50 = (voiced_200[: n50 * 4].reshape(n50, 4).mean(axis=1) >= 0.5) & (m33_50[:, IDX["PR"]] > 150.0) & (m33_50[:, IDX["RA"]] > 0.1)
    return m33_50, f0_50, vf0_50


def generate_one_shard(task: dict[str, Any]) -> dict[str, Any]:
    global _W_SYNTH, _W_BANK
    assert _W_SYNTH is not None and _W_BANK is not None

    pack = task["pack"]
    shard_idx = int(task["shard_idx"])
    clips_per_shard = int(task["clips"])
    frames_50 = int(task["frames"])
    split = str(task["split"])
    out_dir = Path(task["out_dir"])
    shard_dir = out_dir / f"shard-{shard_idx:06d}"
    npz_path = shard_dir / "arrays.npz"
    meta_path = shard_dir / "meta.json"
    if (not task.get("overwrite")) and npz_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["_cached"] = True
        return meta

    rng = np.random.default_rng([20261201, PACK_SEED_ID[pack], shard_idx])
    n_samples = frames_50 * HOP_16K

    pcm_arr = np.empty((clips_per_shard, n_samples), dtype=np.int16)
    scale_arr = np.empty(clips_per_shard, dtype=np.float32)
    m33_arr = np.empty((clips_per_shard, frames_50, 33), dtype=np.float32)
    f0_arr = np.empty((clips_per_shard, frames_50), dtype=np.float32)
    vf0_arr = np.empty((clips_per_shard, frames_50), dtype=bool)
    areas_arr = np.empty((clips_per_shard, frames_50, 65), dtype=np.float32)
    tags_list: list[str] = []

    rejections = 0
    written = 0

    def accept_clip(slot: int, wav: np.ndarray, m33_50: np.ndarray, f0_50: np.ndarray, vf0_50: np.ndarray, ar50: np.ndarray, tag: str) -> bool:
        if len(wav) != n_samples or not np.all(np.isfinite(wav)):
            return False
        rms = float(np.sqrt(np.mean(wav ** 2)))
        pk = float(np.max(np.abs(wav)))
        if rms < 0.003 or pk < 1e-4 or not np.isfinite(pk):
            return False
        if np.any((m33_50 < M33_MIN - 1e-4) | (m33_50 > M33_MAX + 1e-4)):
            return False
        scale = pk / 32767.0
        pcm_arr[slot] = np.clip(np.round(wav / scale), -32767, 32767).astype(np.int16)
        scale_arr[slot] = scale
        m33_arr[slot] = np.clip(m33_50, M33_MIN, M33_MAX)
        f0_arr[slot] = f0_50
        vf0_arr[slot] = vf0_50
        areas_arr[slot] = np.maximum(ar50, 0.0)
        tags_list.append(tag)
        return True

    if pack == "pack_c_quad":
        # Generate exact 4-arm SHIM x DP orthogonal quads (each quad occupies 4 consecutive slots)
        assert clips_per_shard % 4 == 0
        n_quads = clips_per_shard // 4
        for q in range(n_quads):
            last_err = None
            for attempt in range(20):
                try:
                    tract20, voiced, is_sil = sample_base_articulation(_W_BANK, frames_50, rng, wide_jaw_boost=True)
                    mode = str(rng.choice(["modal", "breathy", "falsetto", "pressed", "creaky"], p=[0.40, 0.18, 0.12, 0.15, 0.15]))
                    shim_hi = float(rng.uniform(18.0, 75.0))
                    dp_hi = float(rng.uniform(0.15, 0.65))
                    # Shared base source & pitch contour across all 4 arms
                    proto = np.empty((frames_50 * 4, 33), dtype=np.float64)
                    proto[:, :20] = tract20
                    f0_lo, f0_hi = fill_source_for_mode(proto, voiced, is_sil, mode, rng, shim_val=0.0, dp_val=0.0)
                    f0_raw = sample_pitch_contour(frames_50 * 4, f0_lo, f0_hi, rng)
                    quad_seed = int(rng.integers(100, 2**31 - 1))

                    quad_arms = [
                        (0.0, 0.0, f"quad{q}_0_0_{mode}"),
                        (shim_hi, 0.0, f"quad{q}_shim_0_{mode}"),
                        (0.0, dp_hi, f"quad{q}_0_dp_{mode}"),
                        (shim_hi, dp_hi, f"quad{q}_shim_dp_{mode}"),
                    ]
                    arm_bufs = []
                    ok = True
                    # Precompute exact smoothed 20-dim vocal tract tubes ONCE and reuse losslessly across all 4 quad arms!
                    proto_sm, f_sm = smooth_m33_trajectory(proto, f0_raw)
                    shared_tubes = precompute_tubes_50hz_interp(_W_SYNTH.engine, proto_sm)
                    for sv, dv, tag in quad_arms:
                        m_sm = proto_sm.copy()
                        if sv > 0.0:
                            s_col = smooth_3rd_order(np.where(voiced, sv, 0.0)[:, None], 0.018)[:, 0]
                            m_sm[:, IDX["SHIM"]] = np.clip(s_col, M33_MIN[IDX["SHIM"]], M33_MAX[IDX["SHIM"]])
                        else:
                            m_sm[:, IDX["SHIM"]] = 0.0
                        if dv > 0.0:
                            d_col = smooth_3rd_order(np.where(voiced, dv, 0.0)[:, None], 0.018)[:, 0]
                            m_sm[:, IDX["DP"]] = np.clip(d_col, M33_MIN[IDX["DP"]], M33_MAX[IDX["DP"]])
                        else:
                            m_sm[:, IDX["DP"]] = 0.0
                        wav, ar50 = render_g2019_with_areas(_W_SYNTH, m_sm, f_sm, quad_seed, precomputed=shared_tubes)
                        m50, f50, vf50 = downsample_labels_50hz(m_sm, f_sm, voiced)
                        if not np.all(np.isfinite(wav)) or float(np.sqrt(np.mean(wav ** 2))) < 0.003:
                            ok = False
                            break
                        arm_bufs.append((wav, m50, f50, vf50, ar50, tag))
                    if ok and len(arm_bufs) == 4:
                        for j, (wav, m50, f50, vf50, ar50, tag) in enumerate(arm_bufs):
                            assert accept_clip(q * 4 + j, wav, m50, f50, vf50, ar50, tag)
                        written += 4
                        break
                    rejections += 1
                except Exception as exc:
                    last_err = repr(exc)
                    rejections += 1
            else:
                raise RuntimeError(f"Failed to synthesize quad {q} in {pack} shard {shard_idx} (last_err={last_err})")
    else:
        while written < clips_per_shard:
            last_err = None
            for attempt in range(25):
                try:
                    tract20, voiced, is_sil = sample_base_articulation(_W_BANK, frames_50, rng, wide_jaw_boost=True)
                    raw = np.empty((frames_50 * 4, 33), dtype=np.float64)
                    raw[:, :20] = tract20
                    clip_seed = int(rng.integers(100, 2**31 - 1))

                    if pack == "pack_a_shim_dp0":
                        mode = str(rng.choice(["modal", "breathy", "falsetto", "pressed"], p=[0.52, 0.20, 0.14, 0.14]))
                        # Dense coverage of natural 5..30% shimmer plus stronger 30..80% shimmer, strict DP=0
                        shim_val = float(rng.uniform(5.0, 32.0)) if rng.random() < 0.65 else float(rng.uniform(32.0, 82.0))
                        f0_lo, f0_hi = fill_source_for_mode(raw, voiced, is_sil, mode, rng, shim_val=shim_val, dp_val=0.0)
                        f0_raw = sample_pitch_contour(frames_50 * 4, f0_lo, f0_hi, rng)
                        m_sm, f_sm = smooth_m33_trajectory(raw, f0_raw)
                        m_sm[:, IDX["DP"]] = 0.0
                        wav, ar50 = render_g2019_with_areas(_W_SYNTH, m_sm, f_sm, clip_seed)
                        tag = f"shim_dp0_{mode}"
                    elif pack == "pack_b_dp_mid":
                        mode = str(rng.choice(["modal", "creaky", "pressed", "breathy"], p=[0.42, 0.30, 0.16, 0.12]))
                        dp_val = float(rng.uniform(0.05, 0.45))
                        shim_val = 0.0 if rng.random() < 0.50 else float(rng.uniform(5.0, 35.0))
                        f0_lo, f0_hi = fill_source_for_mode(raw, voiced, is_sil, mode, rng, shim_val=shim_val, dp_val=dp_val)
                        # Optional gradual onset/offset DP contour in 40% of clips
                        if rng.random() < 0.40:
                            env = np.clip(np.sin(np.pi * np.linspace(0.0, 1.0, frames_50 * 4)), 0.0, 1.0)
                            raw[:, IDX["DP"]] *= env
                        f0_raw = sample_pitch_contour(frames_50 * 4, f0_lo, f0_hi, rng)
                        m_sm, f_sm = smooth_m33_trajectory(raw, f0_raw)
                        if shim_val == 0.0:
                            m_sm[:, IDX["SHIM"]] = 0.0
                        wav, ar50 = render_g2019_with_areas(_W_SYNTH, m_sm, f_sm, clip_seed)
                        tag = f"dp_mid_{mode}"
                    elif pack == "pack_d_wide_lf":
                        is_low = bool(rng.random() < 0.52)
                        if is_low:
                            mode = "creaky"
                            dp_val = 0.0 if rng.random() < 0.65 else float(rng.uniform(0.10, 0.50))
                            shim_val = float(rng.uniform(0.0, 55.0))
                            fill_source_for_mode(raw, voiced, is_sil, mode, rng, shim_val=shim_val, dp_val=dp_val)
                            f0_raw = sample_pitch_contour(frames_50 * 4, 22.0, 44.0, rng)
                            tag = "wide_lf_low_single" if dp_val == 0.0 else "wide_lf_low_dp"
                        else:
                            mode = "falsetto"
                            shim_val = float(rng.uniform(0.0, 22.0))
                            fill_source_for_mode(raw, voiced, is_sil, mode, rng, shim_val=shim_val, dp_val=0.0)
                            f0_raw = sample_pitch_contour(frames_50 * 4, 560.0, 1120.0, rng)
                            tag = "wide_lf_high_soprano"
                        m_sm, f_sm = smooth_m33_trajectory(raw, f0_raw)
                        if (not is_low) or dp_val == 0.0:
                            m_sm[:, IDX["DP"]] = 0.0
                        wav, ar50 = render_m33_wide_lf(_W_SYNTH.engine, m_sm, f_sm, rng)
                    else:
                        raise ValueError(f"Unknown pack: {pack}")

                    m50, f50, vf50 = downsample_labels_50hz(m_sm, f_sm, voiced)
                    if accept_clip(written, wav, m50, f50, vf50, ar50, tag):
                        written += 1
                        break
                    rejections += 1
                except Exception as exc:
                    last_err = repr(exc)
                    rejections += 1
            else:
                raise RuntimeError(f"Too many rejections in {pack} shard {shard_idx} (last_err={last_err})")

    # Atomic write
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / f".shard-{shard_idx:06d}-{uuid4().hex[:8]}.partial"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    tmp_npz = tmp_dir / "arrays.npz"
    # Uncompressed np.savez (matching glottis27_generator.py): eliminates zlib CPU overhead & speeds up training reads 3-4x
    np.savez(
        tmp_npz,
        pcm=pcm_arr,
        pcm_scale=scale_arr,
        m33=m33_arr,
        f0_hz=f0_arr,
        valid_f0=vf0_arr,
        areas65=areas_arr,
        tags=np.asarray(tags_list, dtype="<U32"),
    )
    with tmp_npz.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    hours = clips_per_shard * frames_50 * 0.02 / 3600.0
    meta = {
        "pack": pack,
        "index": shard_idx,
        "split": split,
        "renderer": "lf_m33" if pack == "pack_d_wide_lf" else "g2019_m33",
        "clips": clips_per_shard,
        "frames": frames_50,
        "hours": round(hours, 6),
        "rejections": rejections,
        "sha256": sha,
        "path": str(npz_path),
        "m33_names": list(M33_NAMES),
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if shard_dir.exists():
        import shutil
        shutil.rmtree(shard_dir)
    tmp_dir.replace(shard_dir)
    return meta


def plan_tasks(smoke: bool) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if smoke:
        for pack in PACK_TARGETS_HOURS:
            tasks.append({
                "pack": pack,
                "shard_idx": 0,
                "clips": 8,
                "frames": 125,  # 2.5 s
                "split": "dev",
                "out_dir": str(ROOT / "outputs" / "smoke_50h" / pack),
                "overwrite": True,
            })
        return tasks

    clips_per_shard = 32
    mean_hours_per_shard = clips_per_shard * (sum(DURATION_FRAME_CHOICES) / len(DURATION_FRAME_CHOICES)) * 0.02 / 3600.0
    per_pack: list[list[dict[str, Any]]] = []
    for pack, target_h in PACK_TARGETS_HOURS.items():
        n_shards = max(10, int(math.ceil(target_h / mean_hours_per_shard)))
        plist: list[dict[str, Any]] = []
        for idx in range(n_shards):
            mod = idx % 10
            split = "dev" if mod == 4 else "test" if mod == 9 else "train"
            frames = DURATION_FRAME_CHOICES[idx % len(DURATION_FRAME_CHOICES)]
            plist.append({
                "pack": pack,
                "shard_idx": idx,
                "clips": clips_per_shard,
                "frames": frames,
                "split": split,
                "out_dir": str(OUT_ROOT / pack),
            })
        per_pack.append(plist)
    # Round-robin interleave so all 4 packs advance concurrently in the monitor
    max_len = max(len(p) for p in per_pack)
    for i in range(max_len):
        for plist in per_pack:
            if i < len(plist):
                tasks.append(plist[i])
    return tasks


def write_live_status(
    pack_hours: dict[str, float],
    new_hours: float,
    total_done: int,
    total_tasks: int,
    start_t: float,
    smoke: bool,
    *,
    event_text: str | None = None,
) -> None:
    now = time.time()
    elapsed = max(1e-3, now - start_t)
    total_h = sum(pack_hours.values())
    target_h = sum(PACK_TARGETS_HOURS.values()) if not smoke else 0.022
    rate_h_per_hr = new_hours / (elapsed / 3600.0) if (elapsed > 5 and new_hours > 0) else 0.0
    eta_min = ((max(0.0, target_h - total_h) / rate_h_per_hr) * 60.0) if rate_h_per_hr > 0.01 else None
    if not smoke:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        prog = {
            "updated_at": now,
            "pack_a_hours": round(pack_hours.get("pack_a_shim_dp0", 0.0), 4),
            "pack_b_hours": round(pack_hours.get("pack_b_dp_mid", 0.0), 4),
            "pack_c_hours": round(pack_hours.get("pack_c_quad", 0.0), 4),
            "pack_d_hours": round(pack_hours.get("pack_d_wide_lf", 0.0), 4),
            "total_hours": round(total_h, 4),
            "target_hours": target_h,
            "shards_done": total_done,
            "shards_total": total_tasks,
            "rate_hours_per_hour": round(rate_h_per_hr, 2),
            "eta_minutes": round(eta_min, 1) if eta_min is not None else None,
        }
        def _safe_replace(tmp_p: Path, dst_p: Path) -> None:
            for _ in range(4):
                try:
                    tmp_p.replace(dst_p)
                    return
                except OSError:
                    time.sleep(0.05)
            tmp_p.unlink(missing_ok=True)

        tmp = OUT_ROOT / f".progress.{uuid4().hex[:6]}.tmp"
        tmp.write_text(json.dumps(prog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _safe_replace(tmp, OUT_ROOT / "progress.json")

        p_file = ROOT / "outputs" / "pipeline.json"
        try:
            pipe = json.loads(p_file.read_text(encoding="utf-8")) if p_file.is_file() else {}
        except OSError:
            return
        done_all = total_done >= total_tasks
        pipe["stage"] = "stage0_curation" if not done_all else "stage1_inv_base"
        pipe["status"] = "completed" if done_all else "running"
        pipe["updated_at"] = now
        eta_txt = f" · 速率 {prog['rate_hours_per_hour']:.1f} h/h · 预计余 {prog['eta_minutes']:.0f} min" if eta_min is not None and not done_all else ""
        pipe["message"] = (
            f"正在多核生成 50 小时 M33-SHIM 统一增量包：{total_h:.2f} / {target_h:.1f} h"
            f"（分片 {total_done}/{total_tasks}{eta_txt} · 包A {prog['pack_a_hours']:.2f}h · 包B {prog['pack_b_hours']:.2f}h"
            f" · 包C {prog['pack_c_hours']:.2f}h · 包D {prog['pack_d_hours']:.2f}h）"
            if not done_all
            else f"50 小时 M33-SHIM 增量合成全部完成（实产 {total_h:.2f} h，{total_done} 分片），双生理基准与增量语料均已就绪！"
        )
        if event_text:
            evs = pipe.setdefault("events", [])
            evs.append({"time": now, "level": "ok" if done_all else "info", "text": event_text})
        tmp2 = p_file.with_name(f".pipeline.{uuid4().hex[:6]}.tmp")
        tmp2.write_text(json.dumps(pipe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _safe_replace(tmp2, p_file)


def export_smoke_auditions(metas: list[dict[str, Any]]) -> None:
    audio_dir = ROOT / "outputs" / "audio" / "m33_smoke50h"
    audio_dir.mkdir(parents=True, exist_ok=True)
    aud_file = ROOT / "outputs" / "auditions.json"
    existing = json.loads(aud_file.read_text(encoding="utf-8")).get("items", []) if aud_file.is_file() else []
    existing = [it for it in existing if not str(it.get("id", "")).startswith("smoke50h_")]

    labels_zh = {
        "pack_a_shim_dp0": "包 A 冒烟 · G2019 原生 SHIM (DP=0)",
        "pack_b_dp_mid": "包 B 冒烟 · 中低 DP ∈ [0.05, 0.45] 连续过渡",
        "pack_c_quad": "包 C 冒烟 · SHIM × DP 四象限同句对照",
        "pack_d_wide_lf": "包 D 冒烟 · 发声态增强宽音域 LF (20–1200 Hz)",
    }

    for meta in metas:
        pack = meta["pack"]
        with np.load(meta["path"], allow_pickle=False) as d:
            pcm = d["pcm"].astype(np.float32) * d["pcm_scale"][:, None]
            m33 = d["m33"]
            f0 = d["f0_hz"]
            tags = d["tags"]

        tracks = []
        indices = [0, 1, 2, 3] if pack == "pack_c_quad" else [0, 1]
        pk = max(float(np.max(np.abs(pcm[i]))) for i in indices) + 1e-6
        gain = 0.85 / pk
        for i in indices:
            w24 = resample_poly(pcm[i] * gain, 3, 2).astype(np.float32)  # 16k -> 24k for consistent player
            i16 = np.clip(np.round(w24 * 32767.0), -32767, 32767).astype(np.int16)
            fname = f"{pack}_c{i}.wav"
            wavfile.write(audio_dir / fname, SR_24K, i16)
            tracks.append({"label": str(tags[i]), "url": f"/audio/m33_smoke50h/{fname}"})

        ref_idx = 3 if pack == "pack_c_quad" else 0
        existing.append({
            "id": f"smoke50h_{pack}",
            "title": labels_zh[pack],
            "group": "50h 增量包冒烟样本",
            "seconds": round(m33.shape[1] / 50.0, 2),
            "sr_label": "16k 合成 (同增益)",
            "tracks": tracks,
            "curves": {
                "frames": int(m33.shape[1]),
                "f0_hz": [round(float(v), 1) for v in f0[ref_idx]],
                "pr_pa": [round(float(v), 1) for v in m33[ref_idx, :, IDX["PR"]]],
                "ja_deg": [round(float(v), 2) for v in m33[ref_idx, :, IDX["JA"]]],
                "lh_cm": [round(float(v), 2) for v in m33[ref_idx, :, IDX["LH"]]],
                "dp": [round(float(v), 3) for v in m33[ref_idx, :, IDX["DP"]]],
                "shim_ratio": [round(float(v) / 100.0, 3) for v in m33[ref_idx, :, IDX["SHIM"]]],
                "reg": [round(float(v), 3) for v in m33[ref_idx, :, IDX["REG"]]],
                "asp_g": [round(float(v), 3) for v in m33[ref_idx, :, IDX["ASP_G"]]],
            },
        })
    aud_file.write_text(json.dumps({"updated_at": time.time(), "items": existing}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Generate 1 small shard per pack and verify.")
    parser.add_argument("--workers", type=int, default=20, help="Parallel CPU worker processes.")
    args = parser.parse_args()

    # Pre-initialize shared G2019 speaker file once before spawning worker processes
    ensure_g2019_speaker(ROOT / "outputs" / "native_m33" / "res_g2019")

    tasks = plan_tasks(args.smoke)
    total_tasks = len(tasks)
    t0 = time.perf_counter()
    pack_hours = {k: 0.0 for k in PACK_TARGETS_HOURS}
    results: list[dict[str, Any]] = []
    pending_tasks: list[dict[str, Any]] = []

    if args.smoke:
        pending_tasks = tasks
    else:
        # Clean up any interrupted .partial directories before resuming
        import shutil
        if OUT_ROOT.is_dir():
            for p_dir in OUT_ROOT.glob("*/*.partial"):
                if p_dir.is_dir():
                    shutil.rmtree(p_dir, ignore_errors=True)
        for t in tasks:
            sd = Path(t["out_dir"]) / f"shard-{int(t['shard_idx']):06d}"
            mp = sd / "meta.json"
            if (sd / "arrays.npz").is_file() and mp.is_file():
                meta = json.loads(mp.read_text(encoding="utf-8"))
                meta["_cached"] = True
                results.append(meta)
                pack_hours[meta["pack"]] += float(meta["hours"])
            else:
                pending_tasks.append(t)

    done = len(results)
    workers = min(args.workers, max(1, len(pending_tasks))) if args.smoke else max(1, min(args.workers, (os.cpu_count() or 8) - 2))
    start_ts = time.time()
    new_hours = 0.0
    last_flush = 0.0

    if not args.smoke:
        resumed_note = f"（续跑复用已有 {done} 分片 / {sum(pack_hours.values()):.2f} h）" if done > 0 else ""
        write_live_status(
            pack_hours, new_hours, done, total_tasks, start_ts, smoke=False,
            event_text=f"启动无损加速版 50h M33-SHIM 合成：{workers} 进程并行，待生成 {len(pending_tasks)}/{total_tasks} 分片{resumed_note}（50Hz 线性声管插值 + 包C四臂共享声管 + 包D自适应关键帧 + 无压缩 NPZ）。",
        )

    if pending_tasks:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futs = [pool.submit(generate_one_shard, t) for t in pending_tasks]
            for fut in as_completed(futs):
                meta = fut.result()
                results.append(meta)
                h = float(meta["hours"])
                pack_hours[meta["pack"]] += h
                if not meta.get("_cached"):
                    new_hours += h
                done += 1
                now_m = time.monotonic()
                if not args.smoke and (done == total_tasks or now_m - last_flush >= 1.5):
                    last_flush = now_m
                    ev = (
                        f"50 小时 M33-SHIM 增量合成全部完成：{sum(pack_hours.values()):.2f} h / {done} 分片。"
                        if done == total_tasks
                        else None
                    )
                    write_live_status(pack_hours, new_hours, done, total_tasks, start_ts, smoke=False, event_text=ev)

    if args.smoke:
        results.sort(key=lambda x: x["pack"])
        export_smoke_auditions(results)

    summary = {
        "mode": "smoke" if args.smoke else "full_50h",
        "workers": workers,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "shards": done,
        "hours_by_pack": {k: round(v, 4) for k, v in pack_hours.items()},
        "total_hours": round(sum(pack_hours.values()), 4),
        "total_rejections": sum(int(r.get("rejections", 0)) for r in results),
    }
    if not args.smoke:
        (OUT_ROOT / "generation-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
