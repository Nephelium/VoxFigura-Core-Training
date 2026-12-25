"""Generate the 8-hour VoxFigura M33 Narrow-IPA + Physiological Trill/Tap Physical Supplement Pack.

Directly samples from the hand-tuned pure-pulmonic JD2 IPA preset library (`public/vocal-tract/factory/JD2/ipa.json`,
221 presets excluding clicks/ejectives/implosives) and injects exact alias-free physiological trill oscillations
(18.0..23.5 Hz, strictly below the 25 Hz Nyquist limit of 50 Hz control trajectories!) ported from `engine/trills.py`:
  - Bilabial       [ʙ, ʙ̥]     -> LD oscillation
  - Linguolabial   [r̼, r̼̊]     -> TTY oscillation
  - Dental         [r̪, r̪̊]     -> TTY oscillation
  - Alveolar       [r, r̥]     -> TTY oscillation
  - Postalveolar   [r̠, r̠̊]     -> TTY oscillation
  - Uvular         [ʀ, ʀ̥]     -> VS oscillation + TCY/TS2 posture

Outputs 100% M33-compatible `.npz` shards + `manifest_narrow_trill.json` under:
  `${VOXFIGURA_DATA_ROOT}/shards_m33_narrow_trill_8h\\`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import re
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

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
for p in (str(ROOT), str(ENGINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_m33_shim_50h import (  # noqa: E402
    HOP_16K,
    PREROLL_200HZ,
    fill_source_for_mode,
    render_g2019_with_areas,
    sample_pitch_contour,
    smooth_m33_trajectory,
)
from m33_contract import (  # noqa: E402
    M33_INDEX as IDX,
    M33_MAX,
    M33_MIN,
    M33_NEUTRAL,
    M33_TO_VTL19,
    VTL19_TO_M33_IDX,
)
from trills import resolve_trill_place  # noqa: E402
from verify_m33_native import M33NativeSynth  # noqa: E402

# Physically calibrated VTL 2.4 JD2 open/close offsets verified 12/12 (mod 0.76..0.99, fft21 0.39..0.58):
#   - Voiced trills oscillate cleanly between complete occlusion (0.0001 cm2) and wide release (0.41..1.23 cm2).
#   - Voiceless trills open into aerodynamic fricative aperture (~0.18..0.41 cm2) for crisp 1-burst-per-cycle flutter.
CAL_TRILL_VOICED: dict[str, list[tuple[str, float, float]]] = {
    "bilabial":     [("LD",  +0.48, -0.32)],
    "linguolabial": [("TTY", -1.05, +0.20), ("LD", +0.28, -0.08)],
    "dental":       [("TTY", -0.58, +0.34)],
    "alveolar":     [("TTY", -0.60, +0.34)],
    "postalveolar": [("TTY", -0.75, +0.18)],
    "uvular":       [("VS",  -0.90,  0.00), ("TCY", -0.15, +0.62), ("TS2", -0.25, -0.25)],
}
CAL_TRILL_VOICELESS: dict[str, list[tuple[str, float, float]]] = {
    "bilabial":     [("LD",  +0.14, -0.35)],
    "linguolabial": [("TTY", -1.05, +0.20), ("LD", +0.25, -0.08)],
    "dental":       [("TTY", -0.26, +0.35)],
    "alveolar":     [("TTY", -0.22, +0.35)],
    "postalveolar": [("TTY", -0.34, +0.20)],
    "uvular":       [("VS",  -0.65,  0.00), ("TCY", +0.18, +0.65), ("TS2", -0.25, -0.25)],
}

JD2_IPA_JSON = REPO_ROOT / "public" / "vocal-tract" / "factory" / "JD2" / "ipa.json"
OUT_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/shards_m33_narrow_trill_8h")

_NON_PULMONIC_RE = re.compile(r"[ǀǁǂǃʘʼɓɗʄɠʛ]")
_VOWEL_BASES = set("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɚɝ")
_TAP_CHARS = set("ɾɽⱱ")
_VOICELESS_MARKERS = ("\u0325", "\u030a")  # ring below / ring above

DURATION_FRAME_CHOICES = (100, 125, 150, 175, 200)  # 2.0s .. 4.0s @ 50 Hz


class NarrowIpaTrillBank:
    """Loads all pure-pulmonic presets from `JD2/ipa.json` mapped into M33 20-dim tract order."""

    def __init__(self, json_path: Path = JD2_IPA_JSON) -> None:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        self.vowels: list[dict[str, Any]] = []
        self.trills: list[dict[str, Any]] = []
        self.taps: list[dict[str, Any]] = []
        self.consonants: list[dict[str, Any]] = []

        for item in raw.get("presets", []):
            name = str(item.get("name") or "").strip()
            params = item.get("params")
            if not name or not isinstance(params, list) or len(params) != 19:
                continue
            if _NON_PULMONIC_RE.search(name):
                continue  # Strict pure-pulmonic rule!
            arr19_vtl = np.asarray(params, dtype=np.float64)
            arr19_m33 = arr19_vtl[VTL19_TO_M33_IDX]
            lh = float(item.get("larynx_height", 0.0))
            pose20 = np.clip(np.concatenate([arr19_m33, [lh]]), M33_MIN[:20], M33_MAX[:20])
            src_info = item.get("source") or {}
            src_mode = str(src_info.get("mode", "modal")).lower()
            vib = float(src_info.get("vibration", 1.0))
            is_voiceless = (
                any(m in name for m in _VOICELESS_MARKERS)
                or vib < 0.25
                or src_mode in ("voiceless", "aspiration", "silent")
                or (name[0] in "ptkcqʔfθsʃʂçxχħhɬɕ" and "̬" not in name)
            )
            entry = {
                "name": name,
                "pose20": pose20,
                "voiced": not is_voiceless,
                "trill_place": resolve_trill_place(name),
            }
            if entry["trill_place"] is not None:
                self.trills.append(entry)
            elif any(ch in name for ch in _TAP_CHARS) or name == "ʀ̆":
                self.taps.append(entry)
            elif name[0] in _VOWEL_BASES and "̯" not in name:
                self.vowels.append(entry)
            else:
                self.consonants.append(entry)

        if not self.vowels or not self.trills or not self.consonants:
            raise RuntimeError(
                f"Incomplete JD2 IPA bank: v={len(self.vowels)}, tr={len(self.trills)}, "
                f"tap={len(self.taps)}, c={len(self.consonants)}"
            )


def _apply_trill_spans_200hz(
    m33_200: np.ndarray,
    trill_spans: list[tuple[int, int, str, float, bool]],
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply post-smoothing calibrated 18..23.5 Hz physiological trill modulation directly on 200 Hz M33."""
    out = m33_200.copy()
    is_trill_200 = np.zeros(len(out), dtype=bool)
    for i0, i1, place, rate_hz, is_voiced in trill_spans:
        i0 = max(0, i0)
        i1 = min(len(out), i1)
        table = CAL_TRILL_VOICED if is_voiced else CAL_TRILL_VOICELESS
        if i1 <= i0 + 4 or place not in table:
            continue
        is_trill_200[max(0, i0 - 4) : min(len(out), i1 + 4)] = True
        t_local = (np.arange(i1 - i0, dtype=np.float64) + 0.5) / 200.0
        dur = (i1 - i0) / 200.0
        rem = dur - t_local
        u = np.clip(np.minimum(t_local / 0.010, rem / 0.010), 0.0, 1.0)
        weight = u * u * (3.0 - 2.0 * u)
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi)) if rng is not None else 0.35
        closure = 0.5 - 0.5 * np.cos(2.0 * math.pi * rate_hz * t_local + phase0)
        for ctl, op, cl in table[place]:
            ic = IDX[ctl]
            delta = op + (cl - op) * closure
            out[i0:i1, ic] = np.clip(out[i0:i1, ic] + weight * delta, M33_MIN[ic], M33_MAX[ic])
    return out, is_trill_200


def _precompute_tubes_true200hz_trills(
    eng: Any,
    m33_200: np.ndarray,
    is_trill_200: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve exact 200 Hz VTL tubes on every 5 ms trill step (50 Hz interp elsewhere -> fast & crisp!)."""
    n200 = len(m33_200)
    n50 = n200 // 4
    total = PREROLL_200HZ + n200
    t0 = eng.prepare_tube(m33_200[0, M33_TO_VTL19])
    ntube = len(t0["lengths"])
    len_seq = np.empty((total, ntube), dtype=np.float64)
    area_seq = np.empty((total, ntube), dtype=np.float64)
    art_seq = np.empty((total, ntube), dtype=np.int32)
    ext_seq = np.empty((total, 3), dtype=np.float64)
    areas_50 = np.empty((n50, 65), dtype=np.float32)

    for k in range(PREROLL_200HZ):
        len_seq[k], area_seq[k], art_seq[k], ext_seq[k] = t0["lengths"], t0["areas"], t0["articulators"], t0["extras"]

    cache: dict[int, dict[str, Any]] = {0: t0}

    def get_t(idx: int) -> dict[str, Any]:
        if idx not in cache:
            cache[idx] = eng.prepare_tube(m33_200[idx, M33_TO_VTL19])
        return cache[idx]

    for k in range(n200):
        dst = PREROLL_200HZ + k
        if is_trill_200[k]:
            tk = get_t(k)
            len_seq[dst], area_seq[dst], art_seq[dst], ext_seq[dst] = tk["lengths"], tk["areas"], tk["articulators"], tk["extras"]
        else:
            a0 = (k // 4) * 4
            a1 = min(n200 - 1, a0 + 4)
            ta, tb = get_t(a0), get_t(a1)
            w = 0.0 if a1 == a0 else (k - a0) / (a1 - a0)
            len_seq[dst] = ta["lengths"] * (1.0 - w) + tb["lengths"] * w
            area_seq[dst] = ta["areas"] * (1.0 - w) + tb["areas"] * w
            art_seq[dst] = ta["articulators"] if w < 0.5 else tb["articulators"]
            ext_seq[dst] = ta["extras"] * (1.0 - w) + tb["extras"] * w
        if k % 4 == 1 and (k // 4) < n50:
            ar = area_seq[dst]
            if len(ar) != 65:
                ar = np.interp(np.linspace(0.0, 1.0, 65), np.linspace(0.0, 1.0, len(ar)), ar)
            areas_50[k // 4] = ar.astype(np.float32)
    return len_seq, area_seq, art_seq, ext_seq, areas_50


def _sample_narrow_ipa_sequence(
    bank: NarrowIpaTrillBank,
    frames_50: int,
    rng: np.random.Generator,
    *,
    trill_focus: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, str, float]], str]:
    n200 = frames_50 * 4
    tract20 = np.repeat(M33_NEUTRAL[:20][None, :], n200, axis=0)
    voiced = np.zeros(n200, dtype=bool)
    is_sil = np.zeros(n200, dtype=bool)
    trill_spans: list[tuple[int, int, str, float]] = []
    span20 = M33_MAX[:20] - M33_MIN[:20]

    def ms2st(ms: float) -> int:
        return max(4, int(round(ms * 0.2)))

    cur = 0
    if rng.random() < 0.65:
        d = ms2st(rng.uniform(45.0, 120.0))
        v0 = bank.vowels[int(rng.integers(len(bank.vowels)))]
        tract20[:d] = v0["pose20"]
        is_sil[:d] = True
        cur = d

    lh_bias = float(rng.uniform(-0.55, 0.55)) if rng.random() < 0.55 else 0.0
    next_vowel = True
    n_trills = 0

    while cur < n200 - ms2st(80.0):
        if cur > ms2st(480.0) and rng.random() < 0.08:
            d = min(n200 - cur, ms2st(rng.uniform(80.0, 190.0)))
            tract20[cur : cur + d] = tract20[max(0, cur - 1)]
            is_sil[cur : cur + d] = True
            cur += d
            next_vowel = True
            continue

        if next_vowel:
            d = min(n200 - cur, ms2st(rng.uniform(100.0, 260.0)))
            item = bank.vowels[int(rng.integers(len(bank.vowels)))]
            pose = item["pose20"] + rng.normal(0.0, 0.018 * span20)
            pose[19] = np.clip(pose[19] + lh_bias, M33_MIN[19], M33_MAX[19])
            tract20[cur : cur + d] = np.clip(pose, M33_MIN[:20], M33_MAX[:20])
            voiced[cur : cur + d] = True
            cur += d
            next_vowel = bool(rng.random() < 0.22)
        else:
            r = rng.random()
            if trill_focus and r < 0.62:
                # Trill segment (140..360 ms -> 3..8 full physiological trill taps!)
                d = min(n200 - cur, ms2st(rng.uniform(140.0, 360.0)))
                item = bank.trills[int(rng.integers(len(bank.trills)))]
                pose = item["pose20"] + rng.normal(0.0, 0.008 * span20)
                pose[19] = np.clip(pose[19] + lh_bias, M33_MIN[19], M33_MAX[19])
                tract20[cur : cur + d] = np.clip(pose, M33_MIN[:20], M33_MAX[:20])
                voiced[cur : cur + d] = bool(item["voiced"])
                # Strictly 18.0..23.5 Hz (< 25.0 Hz Nyquist for 50 Hz control track!)
                rate_hz = float(rng.uniform(18.0, 23.5))
                trill_spans.append((cur, cur + d, str(item["trill_place"]), rate_hz, bool(item["voiced"])))
                n_trills += 1
                cur += d
            elif trill_focus and bank.taps and r < 0.78:
                # Crisp ballistic tap/flap (30..55 ms!)
                d = min(n200 - cur, ms2st(rng.uniform(30.0, 55.0)))
                item = bank.taps[int(rng.integers(len(bank.taps)))]
                pose = item["pose20"] + rng.normal(0.0, 0.010 * span20)
                pose[19] = np.clip(pose[19] + lh_bias, M33_MIN[19], M33_MAX[19])
                tract20[cur : cur + d] = np.clip(pose, M33_MIN[:20], M33_MAX[:20])
                voiced[cur : cur + d] = bool(item["voiced"])
                cur += d
            else:
                # Full 221-preset narrow IPA consonant
                d = min(n200 - cur, ms2st(rng.uniform(60.0, 155.0)))
                item = bank.consonants[int(rng.integers(len(bank.consonants)))]
                pose = item["pose20"] + rng.normal(0.0, 0.014 * span20)
                pose[19] = np.clip(pose[19] + lh_bias, M33_MIN[19], M33_MAX[19])
                tract20[cur : cur + d] = np.clip(pose, M33_MIN[:20], M33_MAX[:20])
                voiced[cur : cur + d] = bool(item["voiced"])
                cur += d
            next_vowel = True

    if cur < n200:
        tract20[cur:] = tract20[max(0, cur - 1)]
        is_sil[cur:] = True

    tag = f"trill_{n_trills}" if trill_focus else "narrow_ipa"
    return tract20, voiced & (~is_sil), is_sil, trill_spans, tag


def _downsample_50hz_preserve_trill(
    m33_200: np.ndarray,
    f0_200: np.ndarray,
    voiced_200: np.ndarray,
    is_trill_200: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n50 = len(m33_200) // 4
    m33_mean = m33_200[: n50 * 4].reshape(n50, 4, 33).mean(axis=1)
    # Center-sample trill frames so 20 ms boxcar averaging does NOT attenuate 18..23.5 Hz trill amplitude!
    m33_center = m33_200[1 : n50 * 4 : 4]
    tr_mask_50 = is_trill_200[: n50 * 4].reshape(n50, 4).any(axis=1)
    m33_50 = np.where(tr_mask_50[:, None], m33_center, m33_mean).astype(np.float32)
    f0_50 = np.exp(np.log(np.maximum(f0_200[: n50 * 4], 15.0)).reshape(n50, 4).mean(axis=1)).astype(np.float32)
    vf0_50 = (
        (voiced_200[: n50 * 4].reshape(n50, 4).mean(axis=1) >= 0.5)
        & (m33_50[:, IDX["PR"]] > 150.0)
        & (m33_50[:, IDX["RA"]] > 0.1)
    )
    return m33_50, f0_50, vf0_50


_W_SYNTH: M33NativeSynth | None = None
_W_BANK: NarrowIpaTrillBank | None = None


def _init_worker() -> None:
    global _W_SYNTH, _W_BANK
    _W_SYNTH = M33NativeSynth()
    _W_BANK = NarrowIpaTrillBank()


def _generate_one_shard(task: dict[str, Any]) -> dict[str, Any]:
    global _W_SYNTH, _W_BANK
    assert _W_SYNTH is not None and _W_BANK is not None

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

    rng = np.random.default_rng([20261202, 777, shard_idx])
    n_samples = frames_50 * HOP_16K

    pcm_arr = np.empty((clips_per_shard, n_samples), dtype=np.int16)
    scale_arr = np.empty(clips_per_shard, dtype=np.float32)
    m33_arr = np.empty((clips_per_shard, frames_50, 33), dtype=np.float32)
    f0_arr = np.empty((clips_per_shard, frames_50), dtype=np.float32)
    vf0_arr = np.empty((clips_per_shard, frames_50), dtype=bool)
    areas_arr = np.empty((clips_per_shard, frames_50, 65), dtype=np.float32)
    tags_list: list[str] = []

    written = 0
    rejections = 0
    while written < clips_per_shard:
        trill_focus = (written % 2 == 0)  # Exact 50% Trill/Tap + 50% Narrow-221 IPA!
        last_err = None
        for _ in range(25):
            try:
                tract20, voiced, is_sil, trill_spans, tag = _sample_narrow_ipa_sequence(
                    _W_BANK, frames_50, rng, trill_focus=trill_focus
                )
                raw = np.empty((frames_50 * 4, 33), dtype=np.float64)
                raw[:, :20] = tract20
                mode = str(rng.choice(["modal", "breathy", "pressed", "falsetto", "creaky"], p=[0.48, 0.16, 0.14, 0.12, 0.10]))
                shim_val = 0.0 if rng.random() < 0.55 else float(rng.uniform(4.0, 28.0))
                dp_val = float(rng.uniform(0.15, 0.55)) if mode == "creaky" else 0.0
                f0_lo, f0_hi = fill_source_for_mode(raw, voiced, is_sil, mode, rng, shim_val=shim_val, dp_val=dp_val)
                # Ensure voiceless trills still have strong subglottal airflow so VTL radiates crisp burst flutter!
                for i0, i1, _, _, is_v in trill_spans:
                    if not is_v:
                        raw[i0:i1, IDX["PR"]] = float(rng.uniform(1150.0, 1450.0))
                        raw[i0:i1, IDX["ASP_G"]] = float(rng.uniform(0.18, 0.35))
                f0_raw = sample_pitch_contour(frames_50 * 4, f0_lo, f0_hi, rng)
                m_sm, f_sm = smooth_m33_trajectory(raw, f0_raw)
                if dp_val == 0.0:
                    m_sm[:, IDX["DP"]] = 0.0
                if shim_val == 0.0:
                    m_sm[:, IDX["SHIM"]] = 0.0

                # Post-smoothing calibrated physiological trill modulation + true 200 Hz VTL tube solve!
                m_sm, is_trill_200 = _apply_trill_spans_200hz(m_sm, trill_spans, rng=rng)
                clip_seed = int(rng.integers(100, 2**31 - 1))
                pre_tubes = _precompute_tubes_true200hz_trills(_W_SYNTH.engine, m_sm, is_trill_200) if bool(is_trill_200.any()) else None
                wav, ar50 = render_g2019_with_areas(_W_SYNTH, m_sm, f_sm, clip_seed, precomputed=pre_tubes)
                m50, f50, vf50 = _downsample_50hz_preserve_trill(m_sm, f_sm, voiced, is_trill_200)

                if len(wav) != n_samples or not np.all(np.isfinite(wav)):
                    rejections += 1
                    continue
                rms = float(np.sqrt(np.mean(wav ** 2)))
                pk = float(np.max(np.abs(wav)))
                if rms < 0.003 or pk < 1e-4 or not np.isfinite(pk):
                    rejections += 1
                    continue
                scale = pk / 32767.0
                pcm_arr[written] = np.clip(np.round(wav / scale), -32767, 32767).astype(np.int16)
                scale_arr[written] = scale
                m33_arr[written] = np.clip(m50, M33_MIN, M33_MAX)
                f0_arr[written] = f50
                vf0_arr[written] = vf50
                areas_arr[written] = np.maximum(ar50, 0.0)
                tags_list.append(f"{tag}_{mode}")
                written += 1
                break
            except Exception as exc:
                last_err = repr(exc)
                rejections += 1
        else:
            raise RuntimeError(f"Too many rejections in narrow_trill shard {shard_idx}: {last_err}")

    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = shard_dir / f".arrays-{uuid4().hex[:8]}.npz"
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
        "source_family": "m33_narrow_ipa_trill",
        "format": "m33_arrays_npz_33d",
        "supervised_mask_33": [1] * 33,
        "shard_idx": shard_idx,
        "split": split,
        "clips": clips_per_shard,
        "frames_50hz": frames_50,
        "hours": round(hours, 6),
        "rejections": rejections,
        "sha256": sha,
        "path": str(npz_path),
    }
    tmp_meta = shard_dir / f".meta-{uuid4().hex[:8]}.json"
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_npz, npz_path)
    os.replace(tmp_meta, meta_path)
    meta["_cached"] = False
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--clips-per-shard", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bank = NarrowIpaTrillBank()
    print(
        f"[Narrow-IPA + Trill Pack] Loaded JD2 pure-pulmonic bank: "
        f"vowels={len(bank.vowels)}, trills={len(bank.trills)}, taps={len(bank.taps)}, consonants={len(bank.consonants)}",
        flush=True,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    acc_h = 0.0
    idx = 0
    while acc_h < args.hours:
        frames = DURATION_FRAME_CHOICES[idx % len(DURATION_FRAME_CHOICES)]
        split = "dev" if (idx % 20 == 19) else "train"
        tasks.append({
            "shard_idx": idx,
            "clips": args.clips_per_shard,
            "frames": frames,
            "split": split,
            "out_dir": str(out_dir),
            "overwrite": bool(args.overwrite),
        })
        acc_h += args.clips_per_shard * frames * 0.02 / 3600.0
        idx += 1

    print(f"[Narrow-IPA + Trill Pack] Planning {len(tasks)} shards (~{acc_h:.2f} h) with {args.workers} CPU workers...", flush=True)
    metas: list[dict[str, Any]] = []
    done_h = 0.0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_generate_one_shard, t) for t in tasks]
        for fi, fut in enumerate(as_completed(futs), 1):
            m = fut.result()
            metas.append({k: v for k, v in m.items() if not k.startswith("_")})
            done_h += float(m["hours"])
            if fi % 20 == 0 or fi == len(tasks):
                el = (time.perf_counter() - t0) / 60.0
                print(
                    f"  [Narrow-IPA + Trill] {fi}/{len(tasks)} shards | {done_h:.2f} h | {el:.1f} min",
                    flush=True,
                )

    metas.sort(key=lambda x: x["shard_idx"])
    man = {
        "schema_version": "m33_narrow_ipa_trill_v1",
        "generated_at": time.time(),
        "total_hours": round(sum(m["hours"] for m in metas), 4),
        "train_hours": round(sum(m["hours"] for m in metas if m["split"] == "train"), 4),
        "dev_hours": round(sum(m["hours"] for m in metas if m["split"] == "dev"), 4),
        "trill_rate_hz_range": [18.0, 23.5],
        "ipa_presets_source": str(JD2_IPA_JSON),
        "shards": metas,
    }
    man_path = out_dir / "manifest_narrow_trill.json"
    tmp_m = man_path.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_m, man_path)
    print(
        f"[Narrow-IPA + Trill Pack DONE in {(time.perf_counter()-t0)/60:.1f} min] "
        f"{man['total_hours']:.2f} h ({len(metas)} shards) -> {man_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
