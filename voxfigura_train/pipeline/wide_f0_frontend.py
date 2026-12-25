"""Shared external wide-range F0 frontend for VoxFigura M33 (20..1200 Hz).

Outputs 4 frame-synchronous channels at 50 Hz (hop 320 @ 16 kHz):
  - f0_pulse_hz  : true glottal closure pulse rate (Hz, drives G2019 / Glottis-NSF)
  - f0_rep_hz    : total waveform repetition rate (Hz, subharmonic diagnostic)
  - voiced_conf  : voicing confidence / periodicity in [0, 1]
  - pitch_regime : int8 code
      0 = unvoiced
      1 = normal_40_600
      2 = confirmed_low_single_pulse (< 46.875 Hz verified single pulse)
      3 = period_doubling (e.g., 60 Hz alternating pulses -> f0_pulse = 2 * f0_rep)
      4 = high_over_600 (verified > 600 Hz)
      5 = ambiguous (vetoed high/low frame; masked during supervision)

Also provides GPU-identical waveform pitch cues [log_f0_wide, voiced, ac_1T, ac_2T]
for Vox2Tract-M33 training and inference so synthetic and real audio share the exact
same mathematical cue contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.machinery import ModuleSpec
import json
import math
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
from types import ModuleType
from typing import Any

import numpy as np
from scipy.signal import correlate, find_peaks, lfilter
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m33_contract import F0_WIDE_MAX, F0_WIDE_MIN, normalize_f0_wide  # noqa: E402

SR_16K = 16000
HOP_16K = 320

REGIME_UNVOICED = 0
REGIME_NORMAL = 1
REGIME_LOW_SINGLE = 2
REGIME_PERIOD_DOUBLING = 3
REGIME_HIGH = 4
REGIME_AMBIGUOUS = 5

LEGACY_TT3_DIR = Path(__file__).resolve().parents[1] / "tt3"


def _load_swift_f0_cls():
    """Load SwiftF0Extractor read-only from engine bundle or legacy tt3."""
    repo_tt3 = ROOT.parents[1] / "engine" / "model_bundle" / "src"
    for cand in (repo_tt3, LEGACY_TT3_DIR.parent):
        if (cand / "tt3" / "pitch.py").is_file():
            name = "voxfigura_m33_pitch_pkg"
            if name not in sys.modules:
                pkg = ModuleType(name)
                pkg.__path__ = [str(cand / "tt3")]
                pkg.__spec__ = ModuleSpec(name, loader=None, is_package=True)
                sys.modules[name] = pkg
            mod = import_module(f"{name}.pitch")
            return mod.SwiftF0Extractor
    raise FileNotFoundError("Unable to locate tt3/pitch.py for SwiftF0Extractor")


def levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Fast 18th-order Levinson-Durbin LPC returning inverse filter a (len order+1, a[0]=1)."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    if e <= 1e-12:
        return a
    for k in range(1, order + 1):
        acc = float(r[k])
        if k > 1:
            acc += float(np.dot(a[1:k], r[k - 1 : 0 : -1]))
        refl = -acc / max(e, 1e-12)
        refl = max(-0.995, min(0.995, refl))
        prev = a[1:k].copy()
        a[k] = refl
        if k > 1:
            a[1:k] = prev + refl * prev[::-1]
        e *= max(1e-6, 1.0 - refl * refl)
    return a


def lp_residual(block: np.ndarray, order: int = 18) -> np.ndarray:
    """Whiten vocal tract resonances via pre-emphasis + 18th-order LPC inverse filtering."""
    x = np.asarray(block, dtype=np.float64)
    x = x - np.mean(x)
    # Pre-emphasis removes -6 dB/oct glottal lip slope so LPC focuses on formants
    x_pre = np.empty_like(x)
    x_pre[0] = x[0]
    x_pre[1:] = x[1:] - 0.95 * x[:-1]
    win = x_pre * np.hanning(len(x_pre))
    n_fft = 1 << int(math.ceil(math.log2(len(win) * 2)))
    spec = np.fft.rfft(win, n=n_fft)
    r = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft)[: order + 1]
    r[0] *= 1.0001  # tiny diagonal loading for numerical stability
    a = levinson_durbin(r, order)
    res = lfilter(a, [1.0], x_pre)
    # Trim initial LPC filter transient
    res[: order + 2] = 0.0
    return res


def analyze_subharmonic_vs_single_pulse(
    block: np.ndarray,
    lag_rep: int,
    sr: int = SR_16K,
) -> tuple[bool, float, float]:
    """Distinguish period-doubling (e.g. 60 Hz alternating pulses) from single-pulse low F0.

    Returns (is_period_doubling, even_odd_db, half_period_env_ratio).
    Uses:
      1. 18th-order LP residual spectrum even-vs-odd harmonic ratio around f_rep = sr / lag_rep.
         For alternating pulses (1, r), whitened even/odd power ratio = ((1+r)/(1-r))^2:
         r=0.0 -> 0.0 dB, r=0.2 -> +3.52 dB, r=0.5 -> +9.54 dB, r=0.9 -> +25.6 dB.
      2. Half-period [0.44*lag, 0.56*lag] phase-locked impulse check on smoothed |LP residual|.
    """
    f_rep = float(sr) / float(lag_rep)
    res = lp_residual(block, order=18)
    n = len(res)
    if n < 1200 or float(np.mean(res * res)) < 1e-12:
        return False, 0.0, 0.0

    # 1. Whitened LP-residual FFT even-vs-odd harmonic ratio (harmonics 1..min(28, 3500/f_rep))
    n_fft = 16384
    win = np.hanning(n)
    mag2 = np.abs(np.fft.rfft(res * win, n=n_fft)) ** 2
    df = sr / float(n_fft)
    max_k = min(28, int(3500.0 / max(f_rep, 10.0)))
    even_e = 0.0
    odd_e = 0.0
    n_pairs = 0
    # Use matched harmonic pairs (2m-1, 2m) so spectral tilt cancels cleanly
    for m in range(1, max_k // 2 + 1):
        k_odd = 2 * m - 1
        k_even = 2 * m
        f_o = k_odd * f_rep
        f_e = k_even * f_rep
        if f_e > 3500.0:
            break
        bw_bins = max(2, int(round(max(4.0, 0.12 * f_rep) / df)))
        io = int(round(f_o / df))
        ie = int(round(f_e / df))
        po = float(np.max(mag2[max(1, io - bw_bins) : min(len(mag2), io + bw_bins + 1)]))
        pe = float(np.max(mag2[max(1, ie - bw_bins) : min(len(mag2), ie + bw_bins + 1)]))
        odd_e += po
        even_e += pe
        n_pairs += 1
    even_odd_db = 10.0 * math.log10((even_e + 1e-15) / (odd_e + 1e-15)) if n_pairs >= 2 else 0.0

    # 2. Phase-locked half-period impulse check on smoothed |LP residual|
    abs_r = np.abs(res)
    sm_k = max(5, int(round(0.0012 * sr)))  # ~1.2 ms smoothing
    kernel = np.hanning(sm_k)
    kernel /= kernel.sum()
    env = np.convolve(abs_r, kernel, mode="same")
    # Subtract local baseline so broadband floor doesn't fake a secondary peak
    env_sub = np.maximum(0.0, env - np.percentile(env, 25))
    if float(np.max(env_sub)) <= 1e-12:
        return False, even_odd_db, 0.0

    # Fold envelope modulo lag_rep (phase-averaged cycle profile)
    n_cycles = (n - 40) // lag_rep
    half_ratio = 0.0
    if n_cycles >= 3:
        start = (n - n_cycles * lag_rep) // 2
        folded = env_sub[start : start + n_cycles * lag_rep].reshape(n_cycles, lag_rep)
        # Median across cycles rejects random noise bursts, keeps phase-locked pulses!
        prof = np.median(folded, axis=0)
        main_idx = int(np.argmax(prof))
        main_val = float(prof[main_idx])
        if main_val > 1e-12:
            # Circularly shift so primary closure sits at index 0
            prof_rot = np.roll(prof, -main_idx)
            lo_h = int(round(0.44 * lag_rep))
            hi_h = int(round(0.56 * lag_rep))
            mid_peak = float(np.max(prof_rot[lo_h : hi_h + 1]))
            # Compare against quiet baseline around quarter-periods [0.22..0.36] and [0.64..0.78]
            q1 = prof_rot[int(round(0.22 * lag_rep)) : int(round(0.36 * lag_rep))]
            q2 = prof_rot[int(round(0.64 * lag_rep)) : int(round(0.78 * lag_rep))]
            quiet = float(np.median(np.concatenate([q1, q2]))) if (len(q1) and len(q2)) else 0.0
            prom = max(0.0, mid_peak - quiet)
            half_ratio = prom / max(main_val - quiet, 1e-12)

    # Decision rule:
    # - True single-pulse (even pure sine or missing fundamental or LF 30Hz):
    #   even_odd_db <= ~1.5 dB AND half_ratio < 0.12 (pure sine has rectified |sin| double peak
    #   at half-period, so check even_odd_db carefully for pure sine! Wait: for pure sine at 30 Hz,
    #   there are NO even harmonics -> even_odd_db << -10 dB!!).
    # - Alternating 60 Hz pulse even at r=0.2 has even_odd_db >= +3.0 dB AND half_ratio >= 0.11!
    is_dp = bool(
        (even_odd_db >= 2.3 and half_ratio >= 0.10)
        or (even_odd_db >= 5.0 and half_ratio >= 0.06)
    )
    return is_dp, float(even_odd_db), float(half_ratio)


def _norm_autocorr_lags(block: np.ndarray, max_lag: int = 802) -> np.ndarray:
    x = np.asarray(block, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if n <= max_lag + 2:
        return np.zeros(max_lag + 1, dtype=np.float64)
    energy = np.r_[0.0, np.cumsum(x * x)]
    lags = np.arange(max_lag + 1)
    denom = np.sqrt(np.maximum(energy[n - lags] * (energy[-1] - energy[lags]), 0.0))
    corr = correlate(x, x, method="fft")[n - 1 : n + max_lag]
    return corr / np.maximum(denom, 1e-12)


def _veto_ambiguous_high(wave: np.ndarray, hz: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Veto >600 Hz estimates when a strong subharmonic divisor exists."""
    ambiguous = np.zeros_like(voiced, dtype=bool)
    for frame in np.flatnonzero(voiced & (hz > 600.0)):
        centre = frame * HOP_16K + HOP_16K // 2
        x = wave[max(0, centre - 1280) : centre + 1280].astype(np.float64)
        if len(x) < 640:
            ambiguous[frame] = True
            continue
        power = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), 8192))
        peaks = find_peaks(power)[0]
        if not len(peaks):
            ambiguous[frame] = True
            continue
        freqs = peaks * (SR_16K / 8192.0)
        f = float(hz[frame])
        carrier = np.abs(freqs - f) <= max(12.0, 0.025 * f)
        if not carrier.any():
            ambiguous[frame] = True
            continue
        strong = power[peaks] >= power[peaks[carrier]].max() * 0.126
        for order in range(2, 9):
            lower = f / order
            if np.any(strong & (np.abs(freqs - lower) < max(6.0, 0.02 * lower))):
                ambiguous[frame] = True
                break
    return ambiguous


@dataclass
class WideF0Result:
    f0_pulse_hz: np.ndarray    # (T,) float32
    f0_rep_hz: np.ndarray      # (T,) float32
    voiced_conf: np.ndarray    # (T,) float32 in [0, 1]
    pitch_regime: np.ndarray   # (T,) int8


class WideF0Frontend:
    """Unified external wide-range F0 extractor (20..1200 Hz) with LP-residual DP discrimination."""

    def __init__(self) -> None:
        cls = _load_swift_f0_cls()
        self.swift = cls(fmin=46.875, fmax=1200.0)

    def extract(self, wave_16k: np.ndarray) -> WideF0Result:
        wav = np.asarray(wave_16k, dtype=np.float32).reshape(-1)
        n_frames = len(wav) // HOP_16K
        if n_frames <= 0:
            empty_f = np.zeros(0, dtype=np.float32)
            return WideF0Result(empty_f, empty_f, empty_f, np.zeros(0, dtype=np.int8))
        wav = wav[: n_frames * HOP_16K]

        hz_sw, v_sw = self.swift.extract_50hz(wav)
        hz_sw = np.asarray(hz_sw, dtype=np.float32)[:n_frames]
        v_sw = np.asarray(v_sw, dtype=bool)[:n_frames]

        f0_pulse = np.where(v_sw, hz_sw, 0.0).astype(np.float32)
        f0_rep = f0_pulse.copy()
        voiced_conf = np.zeros(n_frames, dtype=np.float32)
        regime = np.where(v_sw, REGIME_NORMAL, REGIME_UNVOICED).astype(np.int8)

        # Compute baseline periodicity for Swift-voiced frames
        for t in np.flatnonzero(v_sw):
            f = float(hz_sw[t])
            if not np.isfinite(f) or f <= 0.0:
                continue
            lag = int(round(SR_16K / f))
            centre = t * HOP_16K + HOP_16K // 2
            s = max(0, centre - 320)
            blk = wav[s : s + 640].astype(np.float64)
            if lag >= 2 and len(blk) > lag + 16:
                a, b = blk[:-lag], blk[lag:]
                den = float(np.linalg.norm(a) * np.linalg.norm(b))
                voiced_conf[t] = float(max(0.0, min(1.0, np.dot(a, b) / den))) if den > 1e-12 else 0.0
            if f > 600.0:
                regime[t] = REGIME_HIGH

        # Veto ambiguous >600 Hz frames
        amb_hi = _veto_ambiguous_high(wav, f0_pulse, v_sw)
        if amb_hi.any():
            f0_pulse[amb_hi] = 0.0
            f0_rep[amb_hi] = 0.0
            voiced_conf[amb_hi] = 0.0
            regime[amb_hi] = REGIME_AMBIGUOUS

        # Rescue genuine high soprano F0 in (600..1200 Hz] where SwiftF0 drops off (>~920 Hz)
        hi_proposals = np.zeros(n_frames, dtype=np.float32)
        hi_conf = np.zeros(n_frames, dtype=np.float32)
        for t in np.flatnonzero((~v_sw) & (~amb_hi)):
            centre = t * HOP_16K + HOP_16K // 2
            blk = wav[max(0, centre - 640) : min(len(wav), centre + 640)].astype(np.float64)
            if len(blk) < 640 or float(np.mean(blk * blk)) < 1e-7:
                continue
            ac_hi = _norm_autocorr_lags(blk, max_lag=40)
            p_hi = find_peaks(ac_hi)[0]
            p_hi = p_hi[(p_hi >= 13) & (p_hi <= 27) & (ac_hi[p_hi] >= 0.86)]
            if len(p_hi):
                best_lag = int(p_hi[np.argmax(ac_hi[p_hi])])
                f_cand = SR_16K / float(best_lag)
                if 600.0 < f_cand <= F0_WIDE_MAX:
                    # Reject whispered narrowband formant resonance (white LP residual -> ac_res ~ 0.0 vs soprano ~ 0.9+)
                    res_hi = lp_residual(blk, order=18)
                    ac_res_hi = _norm_autocorr_lags(res_hi, max_lag=40)
                    if float(ac_res_hi[best_lag]) < 0.42:
                        continue
                    # Verify no stronger lower subharmonic divisor exists
                    tmp_hz = np.zeros(n_frames, dtype=np.float32)
                    tmp_v = np.zeros(n_frames, dtype=bool)
                    tmp_hz[t] = f_cand
                    tmp_v[t] = True
                    if not _veto_ambiguous_high(wav, tmp_hz, tmp_v)[t]:
                        hi_proposals[t] = float(f_cand)
                        hi_conf[t] = float(ac_hi[best_lag])
        if n_frames >= 3 and np.any(hi_proposals > 0):
            win3_h = np.lib.stride_tricks.sliding_window_view(hi_proposals, 3)
            coh_h = (win3_h.min(axis=1) > 0.0) & (win3_h.max(axis=1) <= win3_h.min(axis=1) * (2.0 ** (1.0 / 12.0)))
            cov_h = np.zeros(n_frames, dtype=bool)
            for off in range(3):
                cov_h[off : off + len(coh_h)] |= coh_h
            confirm_hi = cov_h & (hi_proposals > 0)
            if confirm_hi.any():
                f0_pulse[confirm_hi] = hi_proposals[confirm_hi]
                f0_rep[confirm_hi] = hi_proposals[confirm_hi]
                voiced_conf[confirm_hi] = hi_conf[confirm_hi]
                regime[confirm_hi] = REGIME_HIGH
                v_sw = v_sw | confirm_hi

        # Inspect Swift-unvoiced frames AND low-F0 voiced frames (< 95 Hz) with 200 ms LP-residual check
        low_proposals = np.zeros(n_frames, dtype=np.float32)
        low_conf = np.zeros(n_frames, dtype=np.float32)
        low_is_dp = np.zeros(n_frames, dtype=bool)
        dp_pulse_hz = np.zeros(n_frames, dtype=np.float32)

        for t in range(n_frames):
            # Skip already confident normal/high frames above 95 Hz
            if v_sw[t] and not amb_hi[t] and float(hz_sw[t]) >= 95.0:
                continue
            centre = t * HOP_16K + HOP_16K // 2
            blk = wav[max(0, centre - 1600) : min(len(wav), centre + 1600)].astype(np.float64)
            if len(blk) < 2400 or float(np.mean(blk * blk)) < 1e-8:
                continue
            ac = _norm_autocorr_lags(blk, max_lag=802)
            peaks = find_peaks(ac)[0]
            if not len(peaks):
                continue

            # Case A: Swift was unvoiced — search explicitly in low-F0 creaky band (lag 213..800 => 20..75 Hz)
            blk_rms = float(np.sqrt(np.mean(blk * blk) + 1e-12))
            if (not v_sw[t]) and blk_rms >= 0.005:
                # Reject pure whisper / fricatives with negligible <500 Hz voice-bar energy AND flat noisy LP residual
                spec_b = np.abs(np.fft.rfft((blk - blk.mean()) * np.hanning(len(blk)), 4096)) ** 2
                e_tot = float(spec_b.sum()) + 1e-12
                e_lo500 = float(spec_b[:129].sum())  # 0..500 Hz @ 16 kHz / 4096
                hi_formant_ac = float(ac[13:60].max()) if len(ac) > 60 else 0.0
                res_lo = lp_residual(blk, order=18)
                res_rms = float(np.sqrt(np.mean(res_lo * res_lo)) + 1e-12)
                res_crest = float(np.percentile(np.abs(res_lo), 99) / res_rms)
                if (e_lo500 / e_tot) < 0.03 and res_crest < 3.25:
                    continue

                # 1) Check 200 ms raw waveform autocorrelation in low-F0 band (must not be echo of narrowband >270 Hz formant)
                lag0 = 0
                ac0 = 0.0
                p_lo = peaks[(peaks >= 213) & (peaks <= 800)]
                if len(p_lo):
                    mx_lo = float(ac[p_lo].max())
                    if mx_lo >= 0.50 and mx_lo >= hi_formant_ac - 0.06:
                        c_lo = p_lo[ac[p_lo] >= max(0.50, mx_lo - 0.06)]
                        lag0 = int(c_lo[0])
                        ac0 = float(ac[lag0])
                # 2) For jittery creaky voice (e.g. 50-75 Hz), also check shorter 100 ms block where 5-7 cycles stay coherent
                if ac0 < 0.56:
                    blk100 = wav[max(0, centre - 800) : min(len(wav), centre + 800)].astype(np.float64)
                    if len(blk100) >= 1400:
                        ac100 = _norm_autocorr_lags(blk100, max_lag=560)
                        hi100_ac = float(ac100[13:60].max()) if len(ac100) > 60 else 0.0
                        p100 = find_peaks(ac100)[0]
                        p100 = p100[(p100 >= 213) & (p100 <= 560)]
                        if len(p100):
                            mx100 = float(ac100[p100].max())
                            if mx100 >= 0.50 and mx100 > ac0 and mx100 >= hi100_ac - 0.06:
                                c100 = p100[ac100[p100] >= max(0.50, mx100 - 0.05)]
                                lag0 = int(c100[0])
                                ac0 = float(ac100[lag0])
                # 3) Check LP-residual impulse envelope autocorrelation (rescues vocal-tract-damped creak pulses)
                if ac0 < 0.56 and res_crest >= 3.25:
                    k_env = np.hanning(32)
                    k_env /= k_env.sum()
                    env_lo = np.convolve(np.abs(res_lo), k_env, mode="same")
                    ac_env = _norm_autocorr_lags(env_lo, max_lag=802)
                    p_env = find_peaks(ac_env)[0]
                    p_env = p_env[(p_env >= 213) & (p_env <= 800)]
                    if len(p_env):
                        mx_env = float(ac_env[p_env].max())
                        if mx_env >= 0.48:
                            c_env = p_env[ac_env[p_env] >= max(0.48, mx_env - 0.06)]
                            lag0 = int(c_env[0])
                            ac0 = float(ac_env[lag0])

                if lag0 >= 213 and ac0 >= 0.48:
                    f_rep = SR_16K / float(lag0)
                    is_dp, _, _ = analyze_subharmonic_vs_single_pulse(blk, lag0, SR_16K)
                    if is_dp and lag0 >= 300:
                        low_is_dp[t] = True
                        dp_pulse_hz[t] = float(2.0 * f_rep)
                        low_proposals[t] = float(f_rep)
                        low_conf[t] = ac0
                    elif lag0 >= 341 or ac0 >= 0.50:
                        low_proposals[t] = float(f_rep)
                        low_conf[t] = ac0
            # Case B: Swift reported a low F0 (46.875..95 Hz); check if true repetition is half (period-doubling)
            elif v_sw[t] and not amb_hi[t] and float(hz_sw[t]) < 95.0:
                lag_2t = int(round(2.0 * SR_16K / float(hz_sw[t])))
                if lag_2t <= 780:
                    w_lo, w_hi = max(160, lag_2t - 18), min(800, lag_2t + 18)
                    sub_lag = w_lo + int(np.argmax(ac[w_lo : w_hi + 1]))
                    if ac[sub_lag] > ac[min(800, int(round(SR_16K / float(hz_sw[t]))))] + 0.05 and ac[sub_lag] >= 0.60:
                        is_dp, _, _ = analyze_subharmonic_vs_single_pulse(blk, sub_lag, SR_16K)
                        if is_dp:
                            f0_rep[t] = float(SR_16K / float(sub_lag))
                            regime[t] = REGIME_PERIOD_DOUBLING

        # Apply period-doubling rescue immediately when LP residual confirmed alternating pulses
        dp_rescue = low_is_dp & (dp_pulse_hz >= 40.0) & (dp_pulse_hz <= 200.0)
        if dp_rescue.any():
            f0_pulse[dp_rescue] = dp_pulse_hz[dp_rescue]
            f0_rep[dp_rescue] = low_proposals[dp_rescue]
            voiced_conf[dp_rescue] = low_conf[dp_rescue]
            regime[dp_rescue] = REGIME_PERIOD_DOUBLING

        # Apply 2-frame relaxed continuity rule (<= 3 semitones) for real irregular low-F0 creaky speech (< 75 Hz)
        single_cand = (low_proposals > 0.0) & (~low_is_dp) & (low_proposals <= 75.0)
        if n_frames >= 2 and single_cand.any():
            cont = np.where(v_sw & (~amb_hi), f0_pulse, np.where(single_cand, low_proposals, 0.0))
            win2 = np.lib.stride_tricks.sliding_window_view(cont, 2)
            coherent = (win2.min(axis=1) > 0.0) & (win2.max(axis=1) <= win2.min(axis=1) * (2.0 ** (3.0 / 12.0)))
            covered = np.zeros(n_frames, dtype=bool)
            for off in range(2):
                covered[off : off + len(coherent)] |= coherent
            confirm_low = covered & single_cand
            if confirm_low.any():
                f0_pulse[confirm_low] = low_proposals[confirm_low]
                f0_rep[confirm_low] = low_proposals[confirm_low]
                voiced_conf[confirm_low] = low_conf[confirm_low]
                regime[confirm_low] = REGIME_LOW_SINGLE

        return WideF0Result(
            f0_pulse_hz=f0_pulse,
            f0_rep_hz=f0_rep,
            voiced_conf=np.clip(voiced_conf, 0.0, 1.0).astype(np.float32),
            pitch_regime=regime,
        )


@torch.inference_mode()
def compute_pitch_cues_torch(
    waves: torch.Tensor,
    f0_pulse_hz: torch.Tensor,
    voiced: torch.Tensor,
    *,
    jitter_std: float = 0.0,
) -> torch.Tensor:
    """Compute exact 4-ch pitch/periodicity cues on GPU (or CPU) identically for synth & real audio.

    Inputs:
      waves       : (B, L) float32 at 16 kHz (L >= T * 320)
      f0_pulse_hz : (B, T) float32 in Hz (0 or arbitrary when unvoiced)
      voiced      : (B, T) bool or float32 (1 = voiced)
    Returns:
      cues : (B, T, 4) float32 = [log_f0_wide, voiced_flag, ac_1T, ac_2T]
        where ac_1T = normalized autocorrelation at lag T0 = sr / f0_pulse_hz
              ac_2T = normalized autocorrelation at lag 2*T0
        Notice: for random SHIM, ac_2T <= ac_1T; for period-doubling DP, ac_2T > ac_1T!
    """
    device = waves.device
    B, T = f0_pulse_hz.shape
    v_bool = voiced > 0.5 if voiced.dtype != torch.bool else voiced
    f0_eff = torch.where(v_bool & (f0_pulse_hz > 1.0), f0_pulse_hz, torch.full_like(f0_pulse_hz, 125.0))
    if jitter_std > 0.0:
        noise = 1.0 + torch.randn_like(f0_eff) * jitter_std
        f0_eff = (f0_eff * noise).clamp(F0_WIDE_MIN, F0_WIDE_MAX)
    else:
        f0_eff = f0_eff.clamp(F0_WIDE_MIN, F0_WIDE_MAX)

    log_min = math.log(40.0)
    log_max = math.log(600.0)
    log_f0 = 2.0 * (torch.log(f0_eff) - log_min) / (log_max - log_min) - 1.0
    log_f0 = torch.where(v_bool, log_f0, torch.zeros_like(log_f0))

    # Pad waves so centered 640-sample window + up to 2*T0 lag (<= 800 samples for f0>=40Hz, capped at 960)
    # fits cleanly in vectorized indexing without Python loops.
    max_lag = 960
    win = 480  # 30 ms correlation support
    pad_l = max_lag + win // 2
    pad_r = max_lag + win // 2 + HOP_16K
    w_pad = torch.nn.functional.pad(waves.float(), (pad_l, pad_r), mode="constant", value=0.0)

    # Frame centres in padded coordinates: (T,)
    centres = torch.arange(T, device=device, dtype=torch.long) * HOP_16K + (HOP_16K // 2) + pad_l
    rel = torch.arange(-win // 2, win // 2, device=device, dtype=torch.long)  # (win,)

    # Reference frame blocks: (B, T, win)
    idx_ref = centres.view(1, T, 1) + rel.view(1, 1, win)
    x0 = w_pad.gather(1, idx_ref.expand(B, T, win).reshape(B, -1)).view(B, T, win)
    x0 = x0 - x0.mean(dim=-1, keepdim=True)
    n0 = torch.linalg.vector_norm(x0, dim=-1).clamp_min(1e-7)

    lag1 = torch.round(float(SR_16K) / f0_eff).long().clamp(13, max_lag)
    lag2 = (lag1 * 2).clamp(26, max_lag)

    def _corr_at_lag(lag_bt: torch.Tensor) -> torch.Tensor:
        # Compare centered x0 with symmetric shifted block (x[n + lag] if within bounds)
        idx_s = centres.view(1, T, 1) + lag_bt.unsqueeze(-1) + rel.view(1, 1, win)
        x1 = w_pad.gather(1, idx_s.reshape(B, -1)).view(B, T, win)
        x1 = x1 - x1.mean(dim=-1, keepdim=True)
        n1 = torch.linalg.vector_norm(x1, dim=-1).clamp_min(1e-7)
        c = (x0 * x1).sum(dim=-1) / (n0 * n1)
        return c.clamp(-1.0, 1.0)

    ac1 = torch.where(v_bool, _corr_at_lag(lag1), torch.zeros_like(log_f0))
    # Only valid where 2*T0 <= max_lag (i.e. f0 >= 33.3 Hz); below that set ac2 = ac1
    valid_2t = v_bool & ((lag1 * 2) <= max_lag)
    ac2 = torch.where(valid_2t, _corr_at_lag(lag2), ac1)

    return torch.stack([log_f0, v_bool.float(), ac1, ac2], dim=-1)


def run_gate5_probe() -> dict[str, Any]:
    """Run Gate 5 low-F0 alternating vs single-pulse & wide-range verification."""
    fe = WideF0Frontend()
    sr = SR_16K
    t = np.arange(2 * sr, dtype=np.float64) / sr
    trim = slice(8, -8)

    # 1. Alternating 60 Hz pulse trains at weak/strong ratio = 0.9, 0.5, 0.2 (must NOT be misclassified as 30 Hz single pulse!)
    alt_results = {}
    alt_all_pass = True
    for ratio in (0.9, 0.5, 0.2):
        pulses = np.zeros(len(t), dtype=np.float64)
        idxs = np.rint(np.arange(0, len(t) - 1, sr / 60.0)).astype(int)
        pulses[idxs] = np.where(np.arange(len(idxs)) % 2, ratio, 1.0)
        sig = lfilter([1.0], [1.0, -1.84, 0.9], pulses)
        sig = (sig * (0.30 / max(np.max(np.abs(sig)), 1e-12))).astype(np.float32)
        res = fe.extract(sig)
        fp = res.f0_pulse_hz[trim]
        reg = res.pitch_regime[trim]
        sub40 = int(np.sum((fp > 0) & (fp < 40.0)))
        near60 = int(np.sum((fp >= 55.0) & (fp <= 65.0)))
        med_hz = float(np.median(fp[fp > 0])) if np.any(fp > 0) else 0.0
        dp_frames = int(np.sum(reg == REGIME_PERIOD_DOUBLING))
        ok = (sub40 == 0) and (near60 >= int(0.85 * len(fp)))
        alt_all_pass &= ok
        alt_results[f"alt_60hz_r{ratio}"] = {
            "frames": len(fp),
            "sub40_misclassified": sub40,
            "near60_frames": near60,
            "dp_regime_frames": dp_frames,
            "median_pulse_hz": round(med_hz, 2),
            "pass": ok,
        }

    # 2. True single-pulse low F0 (22..44 Hz harmonic pulse trains)
    single_hits = 0
    single_total = 0
    single_details = {}
    for hz in (22, 25, 30, 35, 39, 43):
        phase = 2.0 * np.pi * hz * t
        sig = sum(np.sin(k * phase) / k for k in range(1, 20))
        sig = (sig * (0.30 / max(np.max(np.abs(sig)), 1e-12))).astype(np.float32)
        res = fe.extract(sig)
        fp = res.f0_pulse_hz[trim]
        valid = fp > 0
        within_st = int(np.sum(np.abs(1200.0 * np.log2(np.maximum(fp, 1e-3) / hz)) < 100.0) if valid.any() else 0)
        single_hits += within_st
        single_total += len(fp)
        single_details[f"single_{hz}hz"] = {
            "frames": len(fp),
            "within_semitone": within_st,
            "median_hz": round(float(np.median(fp[valid])), 2) if valid.any() else None,
        }
    single_acc = single_hits / max(1, single_total)

    # 3. High F0 soprano (650, 800, 1000 Hz)
    high_hits = 0
    high_total = 0
    for hz in (650, 800, 1000):
        phase = 2.0 * np.pi * hz * t
        sig = sum(np.sin(k * phase) / k for k in range(1, 8))
        sig = (sig * (0.30 / max(np.max(np.abs(sig)), 1e-12))).astype(np.float32)
        res = fe.extract(sig)
        fp = res.f0_pulse_hz[trim]
        within_st = int(np.sum((fp > 0) & (np.abs(1200.0 * np.log2(np.maximum(fp, 1e-3) / hz)) < 100.0)))
        high_hits += within_st
        high_total += len(fp)
    high_acc = high_hits / max(1, high_total)

    # 4. Silence & white noise must have 0 voiced frames
    sil_v = int(np.sum(fe.extract(np.zeros(2 * sr, dtype=np.float32)).f0_pulse_hz > 0))
    wn_v = int(np.sum(fe.extract(np.random.default_rng(41).normal(0, 0.05, 2 * sr).astype(np.float32)).f0_pulse_hz > 0))

    passed = bool(alt_all_pass and single_acc >= 0.90 and high_acc >= 0.90 and sil_v == 0 and wn_v == 0)
    return {
        "pass": passed,
        "alt_60hz_all_pass": alt_all_pass,
        "alt_60hz": alt_results,
        "single_low_acc": round(single_acc, 4),
        "single_low": single_details,
        "high_f0_acc": round(high_acc, 4),
        "silence_voiced": sil_v,
        "white_noise_voiced": wn_v,
    }


if __name__ == "__main__":
    rep = run_gate5_probe()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
