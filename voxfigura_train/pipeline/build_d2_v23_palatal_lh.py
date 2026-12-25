"""Core 2.3 `D2_v23` (CPU-Only): Multi-Anatomy VTL 2.4 Physical Counterfactual Pack (Palatal / Retroflex / Pharyngeal / Weak Fricative / Native LH).

Writes isolated shards under `${VOXFIGURA_DATA_ROOT}/shards_m33_counterfactual_v23\\`
(NEVER overwrites `shards_m33_counterfactual_v22` or `shards_m33_counterfactual_v2`).
Strictly ZERO GPU usage and ZERO `U+0348` fortis symbols.

Families (12 triads = 36 clips per shard; 102 shards = 3,672 clips = 2.04 hours):
  - Family 8 (`palatal_contrast_v23`, 5 triads/shard = 15 clips):
      Minimal-contrast VCV / #CV triads pitting true hard-palate dorsum articulations
      `[c, cʰ, ɟ, ɲ, ç, ʝ]` (`i50 in [29..34]`, tongue tip lowered `TTY <= -0.8`, coronal wide open)
      against coronal/alveolopalatal `[t, tʰ, d, n, tɕ, tɕʰ, tʃ, s, ɕ, ʃ, ʑ]` (`i50 in [37..45]`)
      and velar `[k, kʰ, ɡ, ŋ, kʲ, x, ɣ]` (`i50 in [21..28]`).
  - Family 9 (`retroflex_contrast_v23`, 2 triads/shard = 6 clips):
      Curled-tip retroflex `[ʈ, ʈʰ, ɖ, ʂ, ʐ]` (`TTY >= +0.85, TTX <= +3.8, i50 in [34..40]`)
      vs alveolar `[t, tʰ, d, s, z]` and palatal/alveolopalatal `[c, cʰ, ɟ, ɕ, ʑ]`.
  - Family 10 (`pharyngeal_weak_fric_v23`, 2 triads/shard = 6 clips):
      Pharyngeal `[ħ, ʕ]` (`TRX/TRY` retracted, `i50 in [8..16], min_a in [0.07..0.24] cm^2`) vs glottal `[h]`,
      and weak voiceless fricatives `[θ, x, h]` (dental vs velar vs glottal).
  - Family 11 (`native_lh_triad_v23`, 3 triads/shard = 9 clips):
      Bit-exact identical 19D vocal tract + 13D glottis + F0 + speaker + PRNG seed
      (`max_tract19_diff == 0.0`, `max_src13_diff == 0.0`), varying ONLY physical larynx height
      `LH in {-0.80, 0.00, +0.80}` across vowels & fluent VCV transitions.

Outputs BOTH `manifest.json` and `manifest_counterfactual.json` (identical atomic copies)
plus full `tract2area_proxy.onnx` physical constriction & spectral-shift audit.
"""
from __future__ import annotations

import argparse
import atexit
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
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
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
for p_str in (str(ROOT), str(ENGINE_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from build_d2_v22_f2b import (  # noqa: E402
    CONTROL_HZ_200,
    DLL_PATH,
    FRAMES_50,
    HOP_16K,
    JD2_SPEAKER_XML,
    N_200,
    SR_16K,
    STATE_BANK_PATH,
    CanonicalJD2StateBank,
    NonUniformM33Synth,
    _atomic_json,
    _clamp_posterior_wall_m33_19,
    _dp,
    _ip,
    _load_jd2_xml_shapes,
    _make_base_source,
    _restore_oral_stop_velic_seal,
    _sample_profile_for_shard,
    _silence_native_worker_stdout,
    _transfer_trajectory_19,
    precompute_morphed_tubes_and_render,
    smooth_xu_yi_qta_200hz,
)
from m33_contract import (  # noqa: E402
    M33_INDEX as IDX,
    M33_MAX,
    M33_MIN,
    M33_TO_VTL19,
    VTL19_TO_M33_IDX,
    normalize_m33,
)
from vox2align_m33_vocab import SIL_ID, normalize_ipa_to_id  # noqa: E402

if "verify_m33_native" in sys.modules:
    raise RuntimeError("verify_m33_native must NEVER be imported by build_d2_v23_palatal_lh.py")

OUT_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/shards_m33_counterfactual_v23")
SMOKE_OUT = ROOT / "outputs" / "smoke_core23_d2"
AREA_PROXY_ONNX = ENGINE_DIR / "model_bundle" / "models" / "IPA2Tract-Lite" / "tract2area_proxy.onnx"

SEED_BASE_V23 = 20261225
FAM_PALATAL = 8
FAM_RETROFLEX = 9
FAM_PHARYNGEAL_WEAK = 10
FAM_NATIVE_LH = 11

ALL_SYMS = (
    "a", "i", "u", "o", "e",
    "c", "cʰ", "ɟ", "ɲ", "ç", "ʝ",
    "t", "tʰ", "d", "n", "tɕ", "tɕʰ", "tʃ", "s", "ɕ", "ʃ", "z", "ʑ",
    "k", "kʰ", "ɡ", "ŋ", "kʲ", "x", "ɣ",
    "ʈ", "ʈʰ", "ɖ", "ʂ", "ʐ",
    "ħ", "ʕ", "θ", "h",
)
assert all("\u0348" not in s for s in ALL_SYMS), "U+0348 strictly forbidden in D2_v23!"
SYM_TO_ID: dict[str, int] = {"sil": int(SIL_ID)}
for _sym in ALL_SYMS:
    _vid = normalize_ipa_to_id(_sym)
    if _vid is None:
        raise RuntimeError(f"Missing required D2_v23 symbol in ALIGN_M33_VOCAB: {_sym}")
    SYM_TO_ID[_sym] = int(_vid)

VOWELS_4 = ("a", "i", "u", "o")
VOWELS_5 = ("a", "i", "u", "o", "e")
VOWEL_PROBS_4 = (0.42, 0.22, 0.18, 0.18)


def _encode_spans_and_ids_v23(segments_200: list[tuple[str, int, int]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    ids_50 = np.full(FRAMES_50, SYM_TO_ID["sil"], dtype=np.uint8)
    spans: list[dict[str, Any]] = []
    for sym, s200, e200 in segments_200:
        assert s200 % 4 == 0 and e200 % 4 == 0, f"Segment {sym} [{s200}:{e200}] not aligned to 50 Hz!"
        assert "\u0348" not in sym, f"U+0348 forbidden: {sym}"
        pid = SYM_TO_ID[sym]
        s50, e50 = s200 // 4, e200 // 4
        ids_50[s50:e50] = pid
        spans.append({"sym": sym, "id": pid, "start_50": s50, "end_50": e50})
    return ids_50, spans


# ---------------------------------------------------------------------------
# Physically Verified Canonical JD2 Pose Library (checked on jd2_geom!)
# ---------------------------------------------------------------------------
def _eval_jd2_tube(synth: NonUniformM33Synth, p19_m33: np.ndarray, lh: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    p_vtl = np.clip(p19_m33[M33_TO_VTL19], M33_MIN[:19][M33_TO_VTL19], M33_MAX[:19][M33_TO_VTL19])
    limited = np.empty(19, dtype=np.float64)
    lengths = np.empty(50, dtype=np.float64)
    areas = np.empty(50, dtype=np.float64)
    arts = np.empty(50, dtype=np.int32)
    extras = np.empty(3, dtype=np.float64)
    synth.jd2_geom.p3_manual_root(1)
    synth.jd2_geom.p4_larynx(float(np.clip(lh, -1.0, 1.0)))
    synth.jd2_geom.p2_update(_dp(p_vtl), 1.0, _dp(limited))
    synth.jd2_geom.p2_tube(_dp(lengths), _dp(areas), _ip(arts), _dp(extras))
    return limited[VTL19_TO_M33_IDX].copy(), np.maximum(0.0, areas.copy())


def _load_r21_retroflex_and_extra_pools() -> dict[str, list[np.ndarray]]:
    """Extract verified retroflex closures/fricatives & dental/velar fricatives from read-only states_jd2_r21.npz."""
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    with np.load(STATE_BANK_PATH, allow_pickle=False) as st:
        for kind, pk in (("closures", "closure_poa"), ("fricatives", "fricative_poa")):
            arr = np.asarray(st[kind], dtype=np.float64)
            poas = st[pk]
            for idx, p in enumerate(poas):
                ps = str(p)
                if ps in ("retroflex", "velar", "dental", "alveolar", "postalveolar", "alveolopalatal"):
                    t19 = np.zeros(19, dtype=np.float64)
                    t19[M33_TO_VTL19[:17]] = arr[idx]
                    m19 = np.clip(t19[VTL19_TO_M33_IDX], M33_MIN[:19], M33_MAX[:19])
                    m19[IDX["VO"]] = -0.10
                    out[f"{kind}:{ps}"].append(m19)
    return dict(out)


def _build_verified_pose_library(
    synth: NonUniformM33Synth,
    jd2_shapes: dict[str, np.ndarray],
    r21_pools: dict[str, list[np.ndarray]],
) -> dict[str, dict[str, np.ndarray]]:
    """Build vowel-coarticulated canonical JD2 poses verified on BOTH JD2 & active speaker."""
    assert synth.transfer is not None
    v_poses = {vs: jd2_shapes[vs].copy() for vs in VOWELS_5}
    for vp in v_poses.values():
        vp[IDX["VO"]] = -0.10

    def _phys_min(p_canon: np.ndarray, lo_i: int = 18, hi_i: int = 48) -> tuple[float, int, np.ndarray]:
        p_vtl = synth.transfer.apply(p_canon[M33_TO_VTL19])  # type: ignore[union-attr]
        tb = synth.prepare_tube(p_vtl, 0.0)
        a50 = np.maximum(0.0, tb["areas"])
        mi = lo_i + int(np.argmin(a50[lo_i:hi_i]))
        return float(a50[mi]), mi, a50

    lib: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

    for vs in VOWELS_4:
        ctx = "u" if vs in ("u", "o") else vs
        lp_v = float(v_poses[vs][IDX["LP"]])

        # 1. PALATAL STOP (`c / cʰ / ɟ / ɲ`): dead-center hard palate i50 in [30..34], tip lowered, cor >= 0.35!
        p_pal_stop = jd2_shapes["tb-velar-closure(i)"].copy()
        p_pal_stop[IDX["TCX"]] = 2.00
        p_pal_stop[IDX["TCY"]] = -0.60
        p_pal_stop[IDX["TBX"]] = 2.85
        p_pal_stop[IDX["TBY"]] = 2.25
        p_pal_stop[IDX["TTX"]] = 4.10
        p_pal_stop[IDX["TTY"]] = -1.20
        p_pal_stop[IDX["TS1"]] = 0.0
        p_pal_stop[IDX["TS2"]] = 0.0
        p_pal_stop[IDX["TS3"]] = 0.0
        p_pal_stop[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_pal_stop[IDX["LP"]] = 0.65 * lp_v + 0.35 * p_pal_stop[IDX["LP"]]
        # Tighten slightly on active speaker if needed while keeping i50 in [29..35]
        for dtby in (0.0, 0.25, 0.50, 0.75):
            cand = p_pal_stop.copy()
            cand[IDX["TBY"]] = float(np.clip(cand[IDX["TBY"]] + dtby, M33_MIN[IDX["TBY"]], M33_MAX[IDX["TBY"]]))
            m_jd2, a_jd2 = _eval_jd2_tube(synth, cand)
            ma_p, _mi_p, _ = _phys_min(m_jd2, 26, 37)
            mi_j = 18 + int(np.argmin(a_jd2[18:48]))
            if 29 <= mi_j <= 35 and float(a_jd2[mi_j]) <= 0.020 and ma_p <= 0.030:
                p_pal_stop = m_jd2
                break
        lib["palatal_stop"][vs] = p_pal_stop

        # 2. PALATAL FRICATIVE (`ç / ʝ`): i50 in [29..34], area ~0.09..0.15 cm^2, tip lowered well below alveolar ridge!
        p_pal_fric = jd2_shapes[f"tb-palatal-fricative({ctx})"].copy()
        p_pal_fric[IDX["TCX"]] = 1.75
        p_pal_fric[IDX["TCY"]] = -0.70
        p_pal_fric[IDX["TBX"]] = 2.75
        p_pal_fric[IDX["TBY"]] = 1.75
        p_pal_fric[IDX["TTX"]] = 4.00
        p_pal_fric[IDX["TTY"]] = -1.35
        p_pal_fric[IDX["TS1"]] = 0.12
        p_pal_fric[IDX["TS2"]] = 0.72
        p_pal_fric[IDX["TS3"]] = 0.55
        p_pal_fric[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_pal_fric[IDX["LP"]] = 0.65 * lp_v + 0.35 * p_pal_fric[IDX["LP"]]
        p_pal_fric, _ = _eval_jd2_tube(synth, p_pal_fric)
        lib["palatal_fric"][vs] = p_pal_fric

        # 3. VELAR STOP (`k / kʰ / ɡ / ŋ`): strictly posterior to palatal (`i50 in [22..28]`, TCX <= +0.55)
        p_vel_stop = jd2_shapes["tb-velar-closure(a)" if vs != "u" else "tb-velar-closure(u)"].copy()
        p_vel_stop[IDX["TCX"]] = 0.35 if vs != "i" else 0.70
        p_vel_stop[IDX["TCY"]] = 0.05
        p_vel_stop[IDX["TTX"]] = 3.85
        p_vel_stop[IDX["TTY"]] = -1.25
        p_vel_stop[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_vel_stop[IDX["LP"]] = lp_v
        for dtcy in (0.0, 0.25, 0.50, 0.75):
            cand = p_vel_stop.copy()
            cand[IDX["TCY"]] = float(np.clip(cand[IDX["TCY"]] + dtcy, M33_MIN[IDX["TCY"]], M33_MAX[IDX["TCY"]]))
            m_jd2, a_jd2 = _eval_jd2_tube(synth, cand)
            ma_p, _, _ = _phys_min(m_jd2, 20, 32)
            mi_j = 18 + int(np.argmin(a_jd2[18:48]))
            if 21 <= mi_j <= 29 and float(a_jd2[mi_j]) <= 0.020 and ma_p <= 0.030:
                p_vel_stop = m_jd2
                break
        lib["velar_stop"][vs] = p_vel_stop

        # 4. PALATALIZED VELAR (`kʲ`): advanced velar/pre-velar (`i50 in [27..30]`, higher TBY than plain k)
        p_kj = jd2_shapes["tb-velar-closure(i)"].copy()
        p_kj[IDX["TCX"]] = 1.35
        p_kj[IDX["TCY"]] = -0.25
        p_kj[IDX["TBY"]] = 1.55
        p_kj[IDX["TTY"]] = -0.85
        p_kj[IDX["VO"]] = -0.10
        for dtcy in (0.0, 0.25, 0.50):
            cand = p_kj.copy()
            cand[IDX["TCY"]] = float(np.clip(cand[IDX["TCY"]] + dtcy, M33_MIN[IDX["TCY"]], M33_MAX[IDX["TCY"]]))
            m_jd2, a_jd2 = _eval_jd2_tube(synth, cand)
            ma_p, _, _ = _phys_min(m_jd2, 23, 33)
            if float(np.min(a_jd2[23:33])) <= 0.025 and ma_p <= 0.035:
                p_kj = m_jd2
                break
        lib["velar_pal_stop"][vs] = p_kj

        # 5. VELAR FRICATIVE (`x / ɣ`): i50 in [22..28], area ~0.08..0.16 cm^2
        p_vel_fric = jd2_shapes[f"tb-uvular-fricative({ctx})"].copy()
        p_vel_fric[IDX["TCX"]] = 0.55 if vs != "i" else 0.95
        p_vel_fric[IDX["TCY"]] = -0.55
        p_vel_fric[IDX["TS2"]] = 0.50
        p_vel_fric[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_vel_fric[IDX["LP"]] = lp_v
        p_vel_fric, _ = _eval_jd2_tube(synth, p_vel_fric)
        lib["velar_fric"][vs] = p_vel_fric

        # 6. ALVEOLAR STOP (`t / tʰ / d / n`) & FRICATIVE (`s / z`): i50 in [41..45]
        p_alv_stop = jd2_shapes[f"tt-alveolar-closure({ctx})"].copy()
        p_alv_stop[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_alv_stop[IDX["LP"]] = lp_v
        for dtty in (0.0, 0.25, 0.50, 0.75):
            cand = p_alv_stop.copy()
            cand[IDX["TTY"]] = float(np.clip(cand[IDX["TTY"]] + dtty, M33_MIN[IDX["TTY"]], M33_MAX[IDX["TTY"]]))
            m_jd2, a_jd2 = _eval_jd2_tube(synth, cand)
            ma_p, _, _ = _phys_min(m_jd2, 38, 47)
            if float(np.min(a_jd2[38:47])) <= 0.015 and ma_p <= 0.025:
                p_alv_stop = m_jd2
                break
        lib["alveolar_stop"][vs] = p_alv_stop

        p_alv_fric = jd2_shapes[f"tt-alveolar-fricative({ctx})"].copy()
        p_alv_fric[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_alv_fric[IDX["LP"]] = lp_v
        p_alv_fric, _ = _eval_jd2_tube(synth, p_alv_fric)
        lib["alveolar_fric"][vs] = p_alv_fric

        # 7. POSTALVEOLAR / ALVEOLOPALATAL (`tʃ / ʃ` and `tɕ / tɕʰ / ɕ / ʑ`): i50 in [37..43]
        p_pa_stop = jd2_shapes[f"tt-postalveolar-closure({ctx})"].copy()
        p_pa_stop[IDX["VO"]] = -0.10
        for dtty in (0.0, 0.25, 0.50):
            cand = p_pa_stop.copy()
            cand[IDX["TTY"]] = float(np.clip(cand[IDX["TTY"]] + dtty, M33_MIN[IDX["TTY"]], M33_MAX[IDX["TTY"]]))
            m_jd2, a_jd2 = _eval_jd2_tube(synth, cand)
            ma_p, _, _ = _phys_min(m_jd2, 36, 45)
            if float(np.min(a_jd2[36:45])) <= 0.020 and ma_p <= 0.030:
                p_pa_stop = m_jd2
                break
        lib["postalv_stop"][vs] = p_pa_stop

        p_pa_fric = jd2_shapes[f"tt-postalveolar-fricative({ctx})"].copy()
        p_pa_fric[IDX["VO"]] = -0.10
        p_pa_fric, _ = _eval_jd2_tube(synth, p_pa_fric)
        lib["postalv_fric"][vs] = p_pa_fric

        # Alveolopalatal `ɕ / ʑ / tɕ`: high front tongue blade + coronal closure/constriction (i50 ~ 39-42)
        p_ap_fric = jd2_shapes["tt-postalveolar-fricative(i)"].copy()
        p_ap_fric[IDX["TCX"]] = 1.95
        p_ap_fric[IDX["TCY"]] = -0.90
        p_ap_fric[IDX["TTX"]] = 4.35
        p_ap_fric[IDX["TTY"]] = 0.25
        p_ap_fric[IDX["TBY"]] = 0.95
        p_ap_fric[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_ap_fric[IDX["LP"]] = 0.5 * lp_v + 0.5 * p_ap_fric[IDX["LP"]]
        p_ap_fric, _ = _eval_jd2_tube(synth, p_ap_fric)
        lib["alvpal_fric"][vs] = p_ap_fric

        p_ap_stop = p_ap_fric.copy()
        p_ap_stop[IDX["TTY"]] = 0.65
        p_ap_stop[IDX["TS2"]] = 0.0
        p_ap_stop[IDX["TS3"]] = 0.0
        for dtty in (0.0, 0.25, 0.50):
            cand = p_ap_stop.copy()
            cand[IDX["TTY"]] = float(np.clip(cand[IDX["TTY"]] + dtty, M33_MIN[IDX["TTY"]], M33_MAX[IDX["TTY"]]))
            m_jd2, a_jd2 = _eval_jd2_tube(synth, cand)
            ma_p, _, _ = _phys_min(m_jd2, 37, 45)
            if float(np.min(a_jd2[37:45])) <= 0.020 and ma_p <= 0.030:
                p_ap_stop = m_jd2
                break
        lib["alvpal_stop"][vs] = p_ap_stop

        # 8. DENTAL FRICATIVE (`θ`): i50 in [43..47]
        p_den_fric = jd2_shapes[f"tt-dental-fricative({ctx})"].copy()
        p_den_fric[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_den_fric[IDX["LP"]] = lp_v
        p_den_fric, _ = _eval_jd2_tube(synth, p_den_fric)
        lib["dental_fric"][vs] = p_den_fric

        # 9. RETROFLEX STOP (`ʈ / ʈʰ / ɖ`) & FRICATIVE (`ʂ / ʐ`): curled tip TTY >= +0.9, TTX ~ 3.4..3.7, i50 in [34..40]
        ret_stop_best = None
        for cand in r21_pools.get("closures:retroflex", []):
            c2 = cand.copy()
            c2[IDX["VO"]] = -0.10
            if vs in ("u", "o"):
                c2[IDX["LP"]] = lp_v
            m_jd2, a_jd2 = _eval_jd2_tube(synth, c2)
            mi_j = 18 + int(np.argmin(a_jd2[18:48]))
            if 34 <= mi_j <= 40 and m_jd2[IDX["TTY"]] >= 0.85 and float(a_jd2[mi_j]) <= 0.020:
                ma_p, _, _ = _phys_min(m_jd2, 33, 42)
                if ma_p <= 0.030:
                    ret_stop_best = m_jd2
                    break
        if ret_stop_best is None:
            ret_stop_best = p_pa_stop.copy()
            ret_stop_best[IDX["TTX"]] = 3.50
            ret_stop_best[IDX["TTY"]] = 1.30
            ret_stop_best, _ = _eval_jd2_tube(synth, ret_stop_best)
        lib["retroflex_stop"][vs] = ret_stop_best

        ret_fric_best = None
        for cand in r21_pools.get("fricatives:retroflex", []):
            c2 = cand.copy()
            c2[IDX["VO"]] = -0.10
            c2[IDX["TS2"]] = 0.65
            c2[IDX["TS3"]] = 0.45
            if vs in ("u", "o"):
                c2[IDX["LP"]] = lp_v
            m_jd2, a_jd2 = _eval_jd2_tube(synth, c2)
            mi_j = 18 + int(np.argmin(a_jd2[18:48]))
            if 34 <= mi_j <= 40 and m_jd2[IDX["TTY"]] >= 0.80 and 0.04 <= float(a_jd2[mi_j]) <= 0.22:
                ret_fric_best = m_jd2
                break
        if ret_fric_best is None:
            ret_fric_best = ret_stop_best.copy()
            ret_fric_best[IDX["TTY"]] = max(0.85, ret_fric_best[IDX["TTY"]] - 0.30)
            ret_fric_best[IDX["TS2"]] = 0.65
            ret_fric_best, _ = _eval_jd2_tube(synth, ret_fric_best)
        lib["retroflex_fric"][vs] = ret_fric_best

        # 10. PHARYNGEAL FRICATIVE (`ħ / ʕ`): retracted TRX/TRY & TCX, phr_idx in [9..15], min_a ~ 0.06..0.14 cm^2
        p_phr = jd2_shapes["a"].copy()
        p_phr[IDX["TCX"]] = -1.15
        p_phr[IDX["TCY"]] = -2.20
        p_phr[IDX["TRX"]] = -3.05
        p_phr[IDX["TRY"]] = -3.80
        p_phr[IDX["HY"]] = -4.20
        p_phr[IDX["TTX"]] = 3.35
        p_phr[IDX["TTY"]] = -1.25
        p_phr[IDX["VO"]] = -0.10
        if vs in ("u", "o"):
            p_phr[IDX["LP"]] = 0.5 * lp_v + 0.5 * p_phr[IDX["LP"]]
        p_phr, _ = _eval_jd2_tube(synth, p_phr)
        lib["pharyngeal_fric"][vs] = p_phr

    return dict(lib)


# ---------------------------------------------------------------------------
# Generic Articulation Renderer for Stops, Affricates, Nasals, Fricatives, LH
# ---------------------------------------------------------------------------
def _make_vcv_item(
    c_sym: str,
    manner: str,  # "stop_vl", "stop_asp", "stop_vd", "affr_vl", "affr_asp", "nasal", "fric_vl", "fric_vd", "glottal_h"
    c_pose: np.ndarray,
    v_sym: str,
    v_pose: np.ndarray,
    *,
    fric_pose: np.ndarray | None = None,
    cl_steps: int,
    vot_steps: int,
    fric_steps: int,
    pr_val: float,
    f0_base: float,
    lh_val: float,
    is_cv: bool,
    seed_clip: int,
    tag: str,
    synth: NonUniformM33Synth,
    bank: CanonicalJD2StateBank,
    rng: np.random.Generator,
) -> dict[str, Any]:
    c19_shared = np.repeat(v_pose[None, :], N_200, axis=0)
    sil = np.zeros(N_200, dtype=bool)
    cl_mask = np.zeros(N_200, dtype=bool)
    oral_stop = np.zeros(N_200, dtype=bool)

    c_pose_use = c_pose.copy()
    if manner == "nasal":
        c_pose_use[IDX["VO"]] = float(rng.uniform(0.65, 0.90))
    else:
        c_pose_use[IDX["VO"]] = -0.10

    is_stop_like = manner in ("stop_vl", "stop_asp", "stop_vd", "affr_vl", "affr_asp")
    is_affr = manner in ("affr_vl", "affr_asp")
    is_fric = manner in ("fric_vl", "fric_vd", "glottal_h")

    if manner == "glottal_h":
        seg_steps = fric_steps
    elif is_fric:
        seg_steps = fric_steps
    else:
        seg_steps = cl_steps

    if not is_cv:
        c1_s, c1_e = 96, 96 + seg_steps
        c2_s, c2_e = 288, 288 + seg_steps
        sil[:24] = True
        sil[192:216] = True
        sil[380:] = True
    else:
        c1_s, c1_e = 48, 48 + seg_steps
        c2_s, c2_e = 240, 240 + seg_steps
        sil[:c1_s] = True
        sil[176:c2_s] = True
        sil[368:] = True

    if manner != "glottal_h":
        if is_cv:
            c19_shared[c1_s - 10 : c1_e] = c_pose_use
            c19_shared[c2_s - 10 : c2_e] = c_pose_use
        else:
            c19_shared[c1_s:c1_e] = c_pose_use
            c19_shared[c2_s:c2_e] = c_pose_use

    if is_affr and fric_pose is not None:
        fp = fric_pose.copy()
        fp[IDX["VO"]] = -0.10
        c19_shared[c1_e : c1_e + fric_steps] = fp
        c19_shared[c2_e : c2_e + fric_steps] = fp

    if is_stop_like or manner == "nasal":
        cl_mask[c1_s:c1_e] = True
        cl_mask[c2_s:c2_e] = True
    if is_stop_like:
        oral_stop = cl_mask.copy()
        if is_cv:
            oral_stop[c1_s - 10 : c1_s] = True
            oral_stop[c2_s - 10 : c2_s] = True

    c19_canon, p19_phys = _transfer_trajectory_19(synth, bank, c19_shared, anchor_pose_seq=c19_shared)
    lh_col = np.full((N_200, 1), lh_val, dtype=np.float64)
    phys_lo = M33_MIN.copy()
    phys_hi = M33_MAX.copy()
    phys_lo[:19] = synth.tgt_min_m33_19
    phys_hi[:19] = synth.tgt_max_m33_19

    voiced_base = ~sil
    src, f0 = _make_base_source(voiced_base, sil, pr_val, f0_base, rng)
    if is_cv:
        for cs in (c1_s, c2_s):
            src[cs - 7 : cs, IDX["PR"] - 20] = np.linspace(0.0, pr_val, 7, endpoint=False)

    post_steps = 0
    if manner == "stop_vd":
        ra_vd = float(rng.uniform(0.45, 0.62))
        src[cl_mask, IDX["PR"] - 20] = pr_val
        src[cl_mask, IDX["RA"] - 20] = ra_vd
        src[cl_mask, IDX["XB"] - 20] = 0.02
        src[cl_mask, IDX["XT"] - 20] = 0.02
        src[cl_mask, IDX["CA"] - 20] = 0.022
        src[cl_mask, IDX["ASP_G"] - 20] = 0.0
    elif manner == "stop_vl":
        post_steps = 4
        rel = np.zeros(N_200, dtype=bool)
        rel[c1_e : c1_e + 4] = True
        rel[c2_e : c2_e + 4] = True
        src[cl_mask, IDX["PR"] - 20] = pr_val
        src[cl_mask, IDX["RA"] - 20] = 0.0
        src[cl_mask, IDX["XB"] - 20] = 0.16
        src[cl_mask, IDX["XT"] - 20] = 0.16
        src[cl_mask, IDX["CA"] - 20] = 0.11
        src[cl_mask, IDX["ASP_G"] - 20] = 0.0
        src[rel, IDX["PR"] - 20] = min(pr_val, 880.0)
        src[rel, IDX["RA"] - 20] = 0.0
        src[rel, IDX["XB"] - 20] = 0.14
        src[rel, IDX["XT"] - 20] = 0.14
        src[rel, IDX["CA"] - 20] = 0.08
        src[rel, IDX["ASP_G"] - 20] = float(rng.uniform(0.06, 0.13))
    elif manner == "stop_asp":
        post_steps = vot_steps
        vot = np.zeros(N_200, dtype=bool)
        vot[c1_e : c1_e + vot_steps] = True
        vot[c2_e : c2_e + vot_steps] = True
        src[cl_mask, IDX["PR"] - 20] = min(pr_val, 880.0)
        src[cl_mask, IDX["RA"] - 20] = 0.0
        src[cl_mask, IDX["XB"] - 20] = 0.17
        src[cl_mask, IDX["XT"] - 20] = 0.17
        src[cl_mask, IDX["CA"] - 20] = 0.12
        src[cl_mask, IDX["ASP_G"] - 20] = 0.0
        src[vot, IDX["PR"] - 20] = float(np.clip(pr_val * 1.05, 720.0, 885.0))
        src[vot, IDX["RA"] - 20] = 0.0
        src[vot, IDX["XB"] - 20] = 0.17
        src[vot, IDX["XT"] - 20] = 0.17
        src[vot, IDX["CA"] - 20] = 0.095
        ramp = np.linspace(float(rng.uniform(0.50, 0.70)), float(rng.uniform(0.28, 0.42)), vot_steps)
        src[c1_e : c1_e + vot_steps, IDX["ASP_G"] - 20] = ramp
        src[c2_e : c2_e + vot_steps, IDX["ASP_G"] - 20] = ramp
    elif manner in ("affr_vl", "affr_asp"):
        post_steps = fric_steps + (vot_steps if manner == "affr_asp" else 0)
        fr_m = np.zeros(N_200, dtype=bool)
        fr_m[c1_e : c1_e + fric_steps] = True
        fr_m[c2_e : c2_e + fric_steps] = True
        src[cl_mask, IDX["PR"] - 20] = min(pr_val, 880.0)
        src[cl_mask, IDX["RA"] - 20] = 0.0
        src[cl_mask, IDX["XB"] - 20] = 0.16
        src[cl_mask, IDX["XT"] - 20] = 0.16
        src[cl_mask, IDX["CA"] - 20] = 0.11
        src[fr_m, IDX["PR"] - 20] = min(pr_val, 880.0)
        src[fr_m, IDX["RA"] - 20] = 0.0
        src[fr_m, IDX["XB"] - 20] = 0.16
        src[fr_m, IDX["XT"] - 20] = 0.16
        src[fr_m, IDX["CA"] - 20] = 0.10
        src[fr_m, IDX["ASP_G"] - 20] = float(rng.uniform(0.18, 0.34))
        if manner == "affr_asp":
            a_m = np.zeros(N_200, dtype=bool)
            a_m[c1_e + fric_steps : c1_e + post_steps] = True
            a_m[c2_e + fric_steps : c2_e + post_steps] = True
            src[a_m, IDX["PR"] - 20] = float(np.clip(pr_val * 1.05, 760.0, 885.0))
            src[a_m, IDX["RA"] - 20] = 0.0
            src[a_m, IDX["XB"] - 20] = 0.17
            src[a_m, IDX["XT"] - 20] = 0.17
            src[a_m, IDX["CA"] - 20] = 0.095
            src[a_m, IDX["ASP_G"] - 20] = float(rng.uniform(0.38, 0.55))
    elif manner == "nasal":
        src[cl_mask, IDX["PR"] - 20] = pr_val * 0.90
        src[cl_mask, IDX["RA"] - 20] = 0.85
        src[cl_mask, IDX["CA"] - 20] = 0.008
        src[cl_mask, IDX["ASP_G"] - 20] = 0.015
    elif manner == "fric_vl":
        fm = np.zeros(N_200, dtype=bool)
        fm[c1_s:c1_e] = True
        fm[c2_s:c2_e] = True
        src[fm, IDX["PR"] - 20] = float(np.clip(pr_val, 650.0, 880.0))
        src[fm, IDX["RA"] - 20] = 0.0
        src[fm, IDX["XB"] - 20] = 0.16
        src[fm, IDX["XT"] - 20] = 0.16
        src[fm, IDX["CA"] - 20] = 0.105
        # Weak fricatives (θ, x, ħ) get moderate clean turbulence/aspiration
        src[fm, IDX["ASP_G"] - 20] = float(rng.uniform(0.18, 0.36) if c_sym in ("ħ", "x", "ç") else rng.uniform(0.08, 0.20))
    elif manner == "fric_vd":
        fm = np.zeros(N_200, dtype=bool)
        fm[c1_s:c1_e] = True
        fm[c2_s:c2_e] = True
        src[fm, IDX["PR"] - 20] = float(np.clip(pr_val, 680.0, 920.0))
        src[fm, IDX["RA"] - 20] = float(rng.uniform(0.55, 0.78))
        src[fm, IDX["XB"] - 20] = 0.04
        src[fm, IDX["XT"] - 20] = 0.04
        src[fm, IDX["CA"] - 20] = 0.032
        src[fm, IDX["ASP_G"] - 20] = float(rng.uniform(0.06, 0.16))
    elif manner == "glottal_h":
        fm = np.zeros(N_200, dtype=bool)
        fm[c1_s:c1_e] = True
        fm[c2_s:c2_e] = True
        src[fm, IDX["PR"] - 20] = float(np.clip(pr_val, 650.0, 880.0))
        src[fm, IDX["RA"] - 20] = 0.0
        src[fm, IDX["XB"] - 20] = 0.18
        src[fm, IDX["XT"] - 20] = 0.18
        src[fm, IDX["CA"] - 20] = 0.13
        src[fm, IDX["ASP_G"] - 20] = float(rng.uniform(0.45, 0.68))

    if not is_cv:
        segments = [
            ("sil", 0, 24),
            (v_sym, 24, c1_s),
            (c_sym, c1_s, c1_e + post_steps),
            (v_sym, c1_e + post_steps, 192),
            ("sil", 192, 216),
            (v_sym, 216, c2_s),
            (c_sym, c2_s, c2_e + post_steps),
            (v_sym, c2_e + post_steps, 380),
            ("sil", 380, 400),
        ]
    else:
        segments = [
            ("sil", 0, c1_s),
            (c_sym, c1_s, c1_e + post_steps),
            (v_sym, c1_e + post_steps, 176),
            ("sil", 176, c2_s),
            (c_sym, c2_s, c2_e + post_steps),
            (v_sym, c2_e + post_steps, 368),
            ("sil", 368, 400),
        ]

    return {
        "variant": tag,
        "canon_raw": np.concatenate([c19_canon, lh_col, src], axis=1),
        "phys_raw": np.concatenate([p19_phys, lh_col, src], axis=1),
        "phys_lo": phys_lo,
        "phys_hi": phys_hi,
        "f0_200": f0,
        "is_cl": cl_mask,
        "oral_stop": oral_stop,
        "segments": segments,
        "seed_clip": seed_clip,
        "check_closure": is_stop_like,
    }


def _make_lh_triad(
    synth: NonUniformM33Synth,
    bank: CanonicalJD2StateBank,
    jd2_shapes: dict[str, np.ndarray],
    pose_lib: dict[str, dict[str, np.ndarray]],
    spec: Any,
    triad_kind: int,  # 0=vowel, 1=VCV-alveolar, 2=VCV-palatal/velar
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build exact 3-member LH counterfactual triad (`LH in {-0.80, 0.00, +0.80}`), identical 19D tract + 13D glottis + F0."""
    v1 = str(rng.choice(VOWELS_5))
    v2 = str(rng.choice([v for v in VOWELS_5 if v != v1]))
    vp1 = jd2_shapes[v1].copy(); vp1[IDX["VO"]] = -0.10
    vp2 = jd2_shapes[v2].copy(); vp2[IDX["VO"]] = -0.10

    c19_shared = np.repeat(vp1[None, :], N_200, axis=0)
    sil = np.zeros(N_200, dtype=bool)
    cl_mask = np.zeros(N_200, dtype=bool)
    oral_stop = np.zeros(N_200, dtype=bool)
    sil[:20] = True
    sil[380:] = True

    if triad_kind == 0:
        # Smooth V1 -> V2 -> V1 vocalic sweep
        c19_shared[140:260] = vp2
        segments = [("sil", 0, 20), (v1, 20, 140), (v2, 140, 260), (v1, 260, 380), ("sil", 380, 400)]
        tag_base = f"lh_vv_{v1}{v2}"
    else:
        vs4 = v1 if v1 in VOWELS_4 else "a"
        c_sym, c_key = (("d", "alveolar_stop") if triad_kind == 1 else ("ɟ", "palatal_stop"))
        cp = pose_lib[c_key][vs4].copy(); cp[IDX["VO"]] = -0.10
        c19_shared[96:112] = cp
        c19_shared[288:304] = cp
        sil[192:216] = True
        cl_mask[96:112] = True
        cl_mask[288:304] = True
        oral_stop = cl_mask.copy()
        segments = [
            ("sil", 0, 20), (v1, 20, 96), (c_sym, 96, 112), (v1, 112, 192),
            ("sil", 192, 216), (v1, 216, 288), (c_sym, 288, 304), (v1, 304, 380), ("sil", 380, 400),
        ]
        tag_base = f"lh_vcv_{v1}{c_sym}"

    c19_canon, p19_phys = _transfer_trajectory_19(synth, bank, c19_shared, anchor_pose_seq=c19_shared)
    f0_base = float(np.clip(spec.resolved_f0_hz() * rng.uniform(0.90, 1.12), 75.0, 340.0))
    pr_val = float(rng.uniform(700.0, 900.0))
    src_shared, f0_shared = _make_base_source(~sil, sil, pr_val, f0_base, rng)
    if np.any(cl_mask):
        src_shared[cl_mask, IDX["RA"] - 20] = 0.52
        src_shared[cl_mask, IDX["CA"] - 20] = 0.022
    seed_clip = int(rng.integers(100, 2**31 - 1))
    phys_lo = M33_MIN.copy(); phys_hi = M33_MAX.copy()
    phys_lo[:19] = synth.tgt_min_m33_19; phys_hi[:19] = synth.tgt_max_m33_19

    lh_vals = (
        float(rng.uniform(-0.88, -0.70)),
        float(rng.uniform(-0.06, +0.06)),
        float(rng.uniform(+0.70, +0.88)),
    )
    items = []
    for k_lbl, lh_v in zip(("lo", "mid", "hi"), lh_vals):
        lh_col = np.full((N_200, 1), lh_v, dtype=np.float64)
        items.append({
            "variant": f"{tag_base}_{k_lbl}",
            "canon_raw": np.concatenate([c19_canon, lh_col, src_shared], axis=1),
            "phys_raw": np.concatenate([p19_phys, lh_col, src_shared], axis=1),
            "phys_lo": phys_lo,
            "phys_hi": phys_hi,
            "f0_200": f0_shared,
            "is_cl": cl_mask,
            "oral_stop": oral_stop,
            "segments": segments,
            "seed_clip": seed_clip,
            "check_closure": bool(np.any(oral_stop)),
        })
    return items


def _render_item_v23(synth: NonUniformM33Synth, bank: CanonicalJD2StateBank, item: dict[str, Any]) -> dict[str, Any]:
    canon_200, f0_sm = smooth_xu_yi_qta_200hz(
        item["canon_raw"], item["is_cl"], item["oral_stop"], item["f0_200"], lo_vec=M33_MIN, hi_vec=M33_MAX,
    )
    canon_200[:, :19] = _clamp_posterior_wall_m33_19(
        canon_200[:, :19], bank.jd2_posterior, M33_MIN[:19], M33_MAX[:19],
    )
    phys_200, _ = smooth_xu_yi_qta_200hz(
        item["phys_raw"], item["is_cl"], item["oral_stop"], item["f0_200"], lo_vec=item["phys_lo"], hi_vec=item["phys_hi"],
    )
    phys_200[:, :19] = _clamp_posterior_wall_m33_19(
        phys_200[:, :19], synth.posterior, synth.tgt_min_m33_19, synth.tgt_max_m33_19,
    )
    if np.any(item["oral_stop"]):
        canon_200[:, IDX["VO"]] = _restore_oral_stop_velic_seal(canon_200[:, IDX["VO"]], item["oral_stop"], -0.10)
        phys_200[:, IDX["VO"]] = _restore_oral_stop_velic_seal(
            phys_200[:, IDX["VO"]], item["oral_stop"], float(item["phys_lo"][IDX["VO"]])
        )

    wav, areas_phys_50, worst_cl = precompute_morphed_tubes_and_render(
        synth, phys_200, f0_sm, item["is_cl"], int(item["seed_clip"]),
    )
    ar_canon_50 = synth.compute_canonical_jd2_areas65(canon_200)

    m33_50 = np.clip(canon_200.reshape(FRAMES_50, 4, 33).mean(axis=1), M33_MIN, M33_MAX).astype(np.float32)
    phys20_50 = phys_200[:, :20].reshape(FRAMES_50, 4, 20).mean(axis=1).astype(np.float32)
    f0_50 = np.exp(np.log(np.maximum(f0_sm, 15.0)).reshape(FRAMES_50, 4).mean(axis=1)).astype(np.float32)
    cl_50 = item["is_cl"].reshape(FRAMES_50, 4).mean(axis=1) >= 0.5
    oral_50 = item["oral_stop"].reshape(FRAMES_50, 4).mean(axis=1) >= 0.5
    vf0_50 = (m33_50[:, IDX["PR"]] > 150.0) & (m33_50[:, IDX["RA"]] > 0.1)
    ids_50, spans = _encode_spans_and_ids_v23(item["segments"])
    return {
        "variant": item["variant"],
        "wav": wav,
        "m33": m33_50,
        "phys20": phys20_50,
        "f0": f0_50,
        "vf0": vf0_50,
        "cl_50": cl_50,
        "oral_50": oral_50,
        "ids_50": ids_50,
        "spans": spans,
        "areas_canon": np.maximum(ar_canon_50, 0.0).astype(np.float32),
        "areas_phys": areas_phys_50,
        "worst_cl": worst_cl if item["check_closure"] else None,
    }


_W_BANK: CanonicalJD2StateBank | None = None
_W_SYNTH: NonUniformM33Synth | None = None
_W_JD2_SHAPES: dict[str, np.ndarray] | None = None
_W_R21_POOLS: dict[str, list[np.ndarray]] | None = None


def _cleanup_worker() -> None:
    global _W_SYNTH
    if _W_SYNTH is not None:
        try:
            _W_SYNTH.close()
        except Exception:
            pass
        _W_SYNTH = None


def _init_worker(
    bank: CanonicalJD2StateBank,
    jd2_shapes: dict[str, np.ndarray],
    r21_pools: dict[str, list[np.ndarray]],
) -> None:
    global _W_SYNTH, _W_BANK, _W_JD2_SHAPES, _W_R21_POOLS
    if "verify_m33_native" in sys.modules:
        raise RuntimeError("verify_m33_native forbidden in D2_v23 worker!")
    _silence_native_worker_stdout()
    _W_BANK = bank
    _W_JD2_SHAPES = jd2_shapes
    _W_R21_POOLS = r21_pools
    _W_SYNTH = NonUniformM33Synth(DLL_PATH, section_count=65)
    atexit.register(_cleanup_worker)


def generate_one_shard_v23(task: dict[str, Any]) -> dict[str, Any]:
    global _W_SYNTH, _W_BANK, _W_JD2_SHAPES, _W_R21_POOLS
    assert _W_SYNTH is not None and _W_BANK is not None and _W_JD2_SHAPES is not None and _W_R21_POOLS is not None

    shard_idx = int(task["shard_idx"])
    out_dir = Path(task["out_dir"])
    smoke_mode = bool(task.get("smoke", False))
    n_samples = FRAMES_50 * HOP_16K

    spec, profile, split = _sample_profile_for_shard(shard_idx, forced_profile=task.get("forced_profile"))
    _W_SYNTH.load_speaker(spec, _W_BANK)
    pose_lib = _build_verified_pose_library(_W_SYNTH, _W_JD2_SHAPES, _W_R21_POOLS)

    rng = np.random.default_rng([SEED_BASE_V23, shard_idx, 773])
    anchor_id = 1.0 if spec.male_anchor == "M01" else 0.0
    anatomy_vec = np.array([
        float(spec.pharynx_morph), float(spec.oral_morph), float(spec.palate_height_scale),
        float(spec.palate_angle_delta_deg), float(spec.resolved_f0_hz()),
        float(_W_SYNTH.neutral_vtl_cm), float(_W_SYNTH.pharynx_len_cm), float(_W_SYNTH.oral_len_cm),
        anchor_id, float(_W_SYNTH.palate_mean_height_cm), float(_W_SYNTH.palate_mean_angle_deg),
    ], dtype=np.float32)

    # Plan triads: smoke = 4 triads (1 per family = 12 clips), full = 12 triads (5+2+2+3 = 36 clips)
    pal_extra_modes = (
        (("ç", "fric_vl", "palatal_fric", None), ("ɕ", "fric_vl", "alvpal_fric", None), ("x", "fric_vl", "velar_fric", None)),
        (("ç", "fric_vl", "palatal_fric", None), ("ʃ", "fric_vl", "postalv_fric", None), ("x", "fric_vl", "velar_fric", None)),
        (("ʝ", "fric_vd", "palatal_fric", None), ("ʑ", "fric_vd", "alvpal_fric", None), ("ɣ", "fric_vd", "velar_fric", None)),
        (("c", "stop_vl", "palatal_stop", None), ("tɕ", "affr_vl", "alvpal_stop", "alvpal_fric"), ("kʲ", "stop_vl", "velar_pal_stop", None)),
        (("cʰ", "stop_asp", "palatal_stop", None), ("tɕʰ", "affr_asp", "alvpal_stop", "alvpal_fric"), ("tʃ", "affr_vl", "postalv_stop", "postalv_fric")),
    )
    ret_stop_modes = (
        (("ʈ", "stop_vl", "retroflex_stop", None), ("t", "stop_vl", "alveolar_stop", None), ("c", "stop_vl", "palatal_stop", None)),
        (("ʈʰ", "stop_asp", "retroflex_stop", None), ("tʰ", "stop_asp", "alveolar_stop", None), ("cʰ", "stop_asp", "palatal_stop", None)),
        (("ɖ", "stop_vd", "retroflex_stop", None), ("d", "stop_vd", "alveolar_stop", None), ("ɟ", "stop_vd", "palatal_stop", None)),
    )
    ret_fric_modes = (
        (("ʂ", "fric_vl", "retroflex_fric", None), ("s", "fric_vl", "alveolar_fric", None), ("ɕ", "fric_vl", "alvpal_fric", None)),
        (("ʐ", "fric_vd", "retroflex_fric", None), ("z", "fric_vd", "alveolar_fric", None), ("ʑ", "fric_vd", "alvpal_fric", None)),
    )

    if smoke_mode:
        plan = [
            (FAM_PALATAL, pal_extra_modes[shard_idx % len(pal_extra_modes)]),
            (FAM_PALATAL, (("c", "stop_vl", "palatal_stop", None), ("t", "stop_vl", "alveolar_stop", None), ("k", "stop_vl", "velar_stop", None))),
            (FAM_RETROFLEX, ret_stop_modes[shard_idx % len(ret_stop_modes)]),
            (FAM_PHARYNGEAL_WEAK, (("ħ", "fric_vl", "pharyngeal_fric", None), ("ʕ", "fric_vd", "pharyngeal_fric", None), ("h", "glottal_h", "pharyngeal_fric", None))),
            (FAM_NATIVE_LH, 0),
        ]
    else:
        plan = [
            # Family 8 (5 triads = 15 clips): Palatal vs Coronal/Alveolopalatal vs Velar
            (FAM_PALATAL, (("c", "stop_vl", "palatal_stop", None), ("t", "stop_vl", "alveolar_stop", None), ("k", "stop_vl", "velar_stop", None))),
            (FAM_PALATAL, (("cʰ", "stop_asp", "palatal_stop", None), ("tʰ", "stop_asp", "alveolar_stop", None), ("kʰ", "stop_asp", "velar_stop", None))),
            (FAM_PALATAL, (("ɟ", "stop_vd", "palatal_stop", None), ("d", "stop_vd", "alveolar_stop", None), ("ɡ", "stop_vd", "velar_stop", None))),
            (FAM_PALATAL, (("ɲ", "nasal", "palatal_stop", None), ("n", "nasal", "alveolar_stop", None), ("ŋ", "nasal", "velar_stop", None))),
            (FAM_PALATAL, pal_extra_modes[shard_idx % len(pal_extra_modes)]),
            # Family 9 (2 triads = 6 clips): Retroflex vs Alveolar vs Palatal/Alveolopalatal
            (FAM_RETROFLEX, ret_stop_modes[shard_idx % len(ret_stop_modes)]),
            (FAM_RETROFLEX, ret_fric_modes[shard_idx % len(ret_fric_modes)]),
            # Family 10 (2 triads = 6 clips): Pharyngeal & Weak Voiceless Fricatives
            (FAM_PHARYNGEAL_WEAK, (("ħ", "fric_vl", "pharyngeal_fric", None), ("ʕ", "fric_vd", "pharyngeal_fric", None), ("h", "glottal_h", "pharyngeal_fric", None))),
            (FAM_PHARYNGEAL_WEAK, (("θ", "fric_vl", "dental_fric", None), ("x", "fric_vl", "velar_fric", None), ("h", "glottal_h", "velar_fric", None))),
            # Family 11 (3 triads = 9 clips): Native LH counterfactual triads
            (FAM_NATIVE_LH, 0),
            (FAM_NATIVE_LH, 1),
            (FAM_NATIVE_LH, 2),
        ]

    records: list[dict[str, Any]] = []
    pair_ids: list[int] = []
    fam_ids: list[int] = []
    tags: list[str] = []
    spans_meta: list[list[dict[str, Any]]] = []
    max_lh_tract19_diff = 0.0
    max_lh_src13_diff = 0.0
    max_dp = 0.0
    rejections = 0

    for t_i, (fam_id, spec_obj) in enumerate(plan):
        pair_gid = fam_id * 1_000_000 + shard_idx * 100 + t_i
        built_ok = False
        for _att in range(8):
            if fam_id == FAM_NATIVE_LH:
                triad_items = _make_lh_triad(_W_SYNTH, _W_BANK, _W_JD2_SHAPES, pose_lib, spec, int(spec_obj), rng)
            else:
                vs = str(rng.choice(VOWELS_4, p=VOWEL_PROBS_4))
                vp = _W_JD2_SHAPES[vs].copy()
                vp[IDX["VO"]] = -0.10
                cl_steps = int(rng.choice((12, 16)))
                vot_steps = int(rng.choice((12, 16)))
                fric_steps = int(rng.choice((16, 20)))
                f0_base = float(np.clip(spec.resolved_f0_hz() * rng.uniform(0.90, 1.12), 75.0, 340.0))
                pr_val = float(rng.uniform(700.0, 880.0))
                lh_val = float(rng.uniform(-0.22, 0.22))
                is_cv = float(rng.random()) < 0.20
                seed_clip = int(rng.integers(100, 2**31 - 1))
                triad_items = []
                for c_sym, manner, pose_key, fric_key in spec_obj:
                    fp = pose_lib[fric_key][vs] if fric_key is not None else None
                    tag = f"f{fam_id}_{'cv_' if is_cv else vs}{c_sym}{vs}"[:31]
                    triad_items.append(
                        _make_vcv_item(
                            c_sym, manner, pose_lib[pose_key][vs], vs, vp,
                            fric_pose=fp, cl_steps=cl_steps, vot_steps=vot_steps, fric_steps=fric_steps,
                            pr_val=pr_val, f0_base=f0_base, lh_val=lh_val, is_cv=is_cv,
                            seed_clip=seed_clip, tag=tag, synth=_W_SYNTH, bank=_W_BANK, rng=rng,
                        )
                    )

            rendered = [_render_item_v23(_W_SYNTH, _W_BANK, it) for it in triad_items]
            bad = False
            for rv in rendered:
                if len(rv["wav"]) != n_samples or not np.all(np.isfinite(rv["wav"])) or not np.all(np.isfinite(rv["m33"])):
                    bad = True
                    break
                if rv["worst_cl"] is not None and rv["worst_cl"] > 0.06:
                    bad = True
                    break
                if float(np.max(np.abs(rv["wav"]))) < 1e-4:
                    bad = True
                    break
                dp_m = float(np.max(np.abs(rv["m33"][:, IDX["DP"]])))
                max_dp = max(max_dp, dp_m)
                if dp_m > 1e-6:
                    bad = True
                    break
            if bad:
                rejections += 1
                continue

            if fam_id == FAM_NATIVE_LH:
                b19 = rendered[0]["m33"][:, :19]
                bs13 = rendered[0]["m33"][:, 20:]
                for rv in rendered[1:]:
                    max_lh_tract19_diff = max(max_lh_tract19_diff, float(np.max(np.abs(rv["m33"][:, :19] - b19))))
                    max_lh_src13_diff = max(max_lh_src13_diff, float(np.max(np.abs(rv["m33"][:, 20:] - bs13))))
                if max_lh_tract19_diff > 1e-6 or max_lh_src13_diff > 1e-6:
                    rejections += 1
                    continue

            for rv in rendered:
                records.append(rv)
                pair_ids.append(pair_gid)
                fam_ids.append(fam_id)
                tags.append(rv["variant"][:31])
                spans_meta.append(rv["spans"])
            built_ok = True
            break
        if not built_ok:
            raise RuntimeError(f"Failed generating D2_v23 triad {t_i} (fam={fam_id}) in shard {shard_idx}")

    n_clips = len(records)
    pcm_arr = np.empty((n_clips, n_samples), dtype=np.int16)
    scale_arr = np.empty(n_clips, dtype=np.float32)
    m33_arr = np.empty((n_clips, FRAMES_50, 33), dtype=np.float32)
    phys20_arr = np.empty((n_clips, FRAMES_50, 20), dtype=np.float32)
    f0_arr = np.empty((n_clips, FRAMES_50), dtype=np.float32)
    vf0_arr = np.empty((n_clips, FRAMES_50), dtype=bool)
    cl_arr = np.empty((n_clips, FRAMES_50), dtype=bool)
    oral_arr = np.empty((n_clips, FRAMES_50), dtype=bool)
    ids_arr = np.empty((n_clips, FRAMES_50), dtype=np.uint8)
    areas_canon_arr = np.empty((n_clips, FRAMES_50, 65), dtype=np.float32)
    areas_phys_arr = np.empty((n_clips, FRAMES_50, 65), dtype=np.float16)

    for i, rv in enumerate(records):
        pk = float(np.max(np.abs(rv["wav"])))
        sc = pk / 32767.0
        pcm_arr[i] = np.clip(np.round(rv["wav"] / sc), -32767, 32767).astype(np.int16)
        scale_arr[i] = sc
        m33_arr[i] = rv["m33"]
        phys20_arr[i] = rv["phys20"]
        f0_arr[i] = rv["f0"]
        vf0_arr[i] = rv["vf0"]
        cl_arr[i] = rv["cl_50"]
        oral_arr[i] = rv["oral_50"]
        ids_arr[i] = rv["ids_50"]
        areas_canon_arr[i] = rv["areas_canon"]
        areas_phys_arr[i] = rv["areas_phys"]

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / f".shard-{shard_idx:06d}-{uuid4().hex[:8]}.partial"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    final_dir = out_dir / f"shard-{shard_idx:06d}"
    try:
        tmp_npz = tmp_dir / "arrays.npz"
        np.savez(
            tmp_npz,
            pcm=pcm_arr,
            pcm_scale=scale_arr,
            aug_mode=np.zeros(n_clips, dtype=np.uint8),
            m33=m33_arr,
            m33_physical_tract20=phys20_arr,
            f0_hz=f0_arr,
            valid_f0=vf0_arr,
            is_closure=cl_arr,
            is_oral_stop=oral_arr,
            is_fortis_spillover=np.zeros((n_clips, FRAMES_50), dtype=bool),
            phone_ids_50=ids_arr,
            areas65=areas_canon_arr,
            areas65_physical=areas_phys_arr,
            anatomy_meta=np.repeat(anatomy_vec[None, :], n_clips, axis=0),
            pair_group_id=np.asarray(pair_ids, dtype=np.int64),
            family_id=np.asarray(fam_ids, dtype=np.uint8),
            tags=np.asarray(tags, dtype="<U32"),
        )
        with tmp_npz.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        hours = n_clips * FRAMES_50 * 0.02 / 3600.0
        meta = {
            "source_family": "m33_counterfactual_v23_palatal_lh",
            "format": "m33_counterfactual_v23_palatal_lh",
            "supervised_mask_33": [1] * 33,
            "index": shard_idx,
            "profile": profile,
            "male_anchor": spec.male_anchor,
            "split": split,
            "clips": n_clips,
            "frames": FRAMES_50,
            "hours": round(hours, 6),
            "rejections": rejections,
            "max_lh_tract19_diff": round(max_lh_tract19_diff, 8),
            "max_lh_src13_diff": round(max_lh_src13_diff, 8),
            "max_dp": round(max_dp, 7),
            "phone_spans": spans_meta,
            "sha256": sha,
            "path": str(final_dir / "arrays.npz"),
        }
        _atomic_json(tmp_dir / "meta.json", meta)
        if final_dir.exists():
            old_dir = out_dir / f".shard-{shard_idx:06d}-old-{uuid4().hex[:6]}"
            final_dir.replace(old_dir)
            shutil.rmtree(old_dir, ignore_errors=True)
        for attempt in range(4):
            try:
                tmp_dir.replace(final_dir)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(0.05)
        return meta
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _audit_d2_v23_with_area_proxy(results: list[dict[str, Any]]) -> dict[str, Any]:
    """CPU audit via `tract2area_proxy.onnx`: 0 NaN, 0 U+0348, exact place constriction zones & LH spectral shift."""
    sess = ort.InferenceSession(str(AREA_PROXY_ONNX), providers=["CPUExecutionProvider"])
    pal_ids = {SYM_TO_ID[s] for s in ("c", "cʰ", "ɟ", "ɲ", "ç", "ʝ")}
    ret_ids = {SYM_TO_ID[s] for s in ("ʈ", "ʈʰ", "ɖ", "ʂ", "ʐ")}
    vel_ids = {SYM_TO_ID[s] for s in ("k", "kʰ", "ɡ", "ŋ", "x", "ɣ")}
    cor_ids = {SYM_TO_ID[s] for s in ("t", "tʰ", "d", "n", "s", "z", "tɕ", "tɕʰ", "tʃ", "ɕ", "ʃ", "ʑ")}
    phr_ids = {SYM_TO_ID[s] for s in ("ħ", "ʕ")}
    fortis_ids = set(range(81, 87))

    pal_i50, ret_i50, ret_tty, vel_i50, cor_i50, phr_i50 = [], [], [], [], [], []
    lh_f34_deltas, lh_hi_deltas = [], []
    nan_hits = 0
    fortis_hits = 0
    fam_clips: dict[int, int] = defaultdict(int)
    sym_frames: dict[int, int] = defaultdict(int)

    freqs = np.fft.rfftfreq(512, 1.0 / float(SR_16K))
    m_hi = (freqs >= 1500.0) & (freqs <= 5500.0)
    m_f34 = (freqs >= 2200.0) & (freqs <= 5500.0)

    def _band_centroids(w: np.ndarray) -> tuple[float, float]:
        # voiced interior window covering pharyngeal F3/F4 formants
        seg = w[4000:26000]
        if len(seg) < 512:
            return 0.0, 0.0
        n_w = len(seg) // 512
        fr = seg[: n_w * 512].reshape(n_w, 512) * np.hanning(512)[None, :]
        pw = np.mean(np.abs(np.fft.rfft(fr, axis=-1)) ** 2, axis=0) + 1e-12
        c_hi = float(np.sum(freqs[m_hi] * pw[m_hi]) / np.sum(pw[m_hi]))
        c_f34 = float(np.sum(freqs[m_f34] * pw[m_f34]) / np.sum(pw[m_f34]))
        return c_hi, c_f34

    for meta in results[: min(len(results), 24)]:
        with np.load(meta["path"], allow_pickle=False) as z:
            pcm, sc, m33, ids, fams, gids = (
                z["pcm"], z["pcm_scale"], z["m33"], z["phone_ids_50"], z["family_id"], z["pair_group_id"]
            )
            if not (np.all(np.isfinite(m33)) and np.all(np.isfinite(sc))):
                nan_hits += 1
            for i in range(len(pcm)):
                fam_clips[int(fams[i])] += 1
                ph = ids[i]
                for pid in ph.tolist():
                    sym_frames[pid] += 1
                    if pid in fortis_ids:
                        fortis_hits += 1
            m20_n = normalize_m33(m33)[..., :20].astype(np.float32)
            _a6, a50_all = sess.run(None, {"tract20_norm": m20_n})

            # Group LH triads by pair_group_id to verify acoustic F3/F4 shift (LH=-0.8 -> LH=+0.8)
            lh_groups: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
            for i in range(len(pcm)):
                if int(fams[i]) == FAM_NATIVE_LH:
                    w = pcm[i].astype(np.float32) * float(sc[i])
                    c_hi, c_f34 = _band_centroids(w)
                    lh_groups[int(gids[i])].append((float(m33[i, 50, IDX["LH"]]), c_hi, c_f34))

                ph = ids[i]
                a50 = a50_all[i]
                s0 = 0
                for t in range(1, FRAMES_50 + 1):
                    if t == FRAMES_50 or ph[t] != ph[s0]:
                        pid = int(ph[s0])
                        if (t - s0) >= 2 and pid > SIL_ID:
                            mid = (s0 + t) // 2
                            if pid in pal_ids:
                                pal_i50.append(18 + int(np.argmin(a50[mid, 18:48])))
                            elif pid in ret_ids:
                                ret_i50.append(18 + int(np.argmin(a50[mid, 18:48])))
                                ret_tty.append(float(m33[i, mid, IDX["TTY"]]))
                            elif pid in vel_ids:
                                vel_i50.append(18 + int(np.argmin(a50[mid, 18:48])))
                            elif pid in cor_ids:
                                cor_i50.append(18 + int(np.argmin(a50[mid, 18:48])))
                            elif pid in phr_ids:
                                phr_i50.append(5 + int(np.argmin(a50[mid, 5:48])))
                        s0 = t

            for gid, pts in lh_groups.items():
                if len(pts) >= 2:
                    pts.sort(key=lambda x: x[0])
                    lh_hi_deltas.append(pts[-1][1] - pts[0][1])
                    lh_f34_deltas.append(pts[-1][2] - pts[0][2])

    def _zone_stats(arr: list[int], lo: int, hi: int) -> dict[str, Any]:
        if not arr:
            return {"n": 0}
        a = np.asarray(arr)
        return {
            "n": int(len(a)),
            "med_i50": round(float(np.median(a)), 1),
            "p10_p90": [round(float(np.percentile(a, 10)), 1), round(float(np.percentile(a, 90)), 1)],
            "in_zone_frac": round(float(np.mean((a >= lo) & (a <= hi))), 4),
        }

    return {
        "nan_hits": nan_hits,
        "fortis_id_hits": fortis_hits,
        "audited_shards": min(len(results), 24),
        "family_clips_sampled": {str(k): int(v) for k, v in sorted(fam_clips.items())},
        "palatal_28_35": _zone_stats(pal_i50, 28, 35),
        "retroflex_33_41": {
            **_zone_stats(ret_i50, 33, 41),
            "tty_med": round(float(np.median(ret_tty)), 2) if ret_tty else None,
        },
        "velar_20_29": _zone_stats(vel_i50, 20, 29),
        "coronal_36_46": _zone_stats(cor_i50, 36, 46),
        "pharyngeal_6_18": _zone_stats(phr_i50, 6, 18),
        "lh_hi_1500_5500_shift_hz_med": round(float(np.median(lh_hi_deltas)), 1) if lh_hi_deltas else None,
        "lh_hi_1500_5500_pos_frac": round(float(np.mean(np.asarray(lh_hi_deltas) > 0.0)), 4) if lh_hi_deltas else None,
        "lh_f34_2200_5500_shift_hz_med": round(float(np.median(lh_f34_deltas)), 1) if lh_f34_deltas else None,
        "lh_f34_2200_5500_pos_frac": round(float(np.mean(np.asarray(lh_f34_deltas) > 0.0)), 4) if lh_f34_deltas else None,
    }


def _try_load_valid_shard_v23(out_dir: Path, shard_idx: int, expected_clips: int) -> dict[str, Any] | None:
    sdir = out_dir / f"shard-{shard_idx:06d}"
    npz = sdir / "arrays.npz"
    mpath = sdir / "meta.json"
    if not (npz.is_file() and mpath.is_file() and npz.stat().st_size >= 4096):
        return None
    try:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        if (
            meta.get("format") == "m33_counterfactual_v23_palatal_lh"
            and int(meta.get("index", -1)) == shard_idx
            and int(meta.get("frames", 0)) == FRAMES_50
            and int(meta.get("clips", 0)) == expected_clips
        ):
            return meta
    except Exception:
        return None
    return None


def main() -> None:
    if "verify_m33_native" in sys.modules:
        raise RuntimeError("verify_m33_native forbidden!")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=int, default=102, help="Number of shards (102 = 90 train / 6 dev / 6 test)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = SMOKE_OUT if (args.smoke and Path(args.out_dir) == OUT_ROOT) else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in out_dir.iterdir():
        if entry.is_dir() and (entry.name.endswith(".partial") or "-old-" in entry.name):
            shutil.rmtree(entry, ignore_errors=True)

    bank = CanonicalJD2StateBank()
    jd2_shapes = _load_jd2_xml_shapes()
    r21_pools = _load_r21_retroflex_and_extra_pools()

    if args.smoke:
        tasks = [
            {"shard_idx": i, "out_dir": str(out_dir), "forced_profile": p, "smoke": True}
            for i, p in enumerate(("female", "male", "short_pharynx"))
        ]
        results: list[dict[str, Any]] = []
        pending = tasks
        expected_clips = 15
    else:
        n_shards = max(1, int(args.shards))
        expected_clips = 36
        tasks = [{"shard_idx": i, "out_dir": str(out_dir), "smoke": False} for i in range(n_shards)]
        results, pending = [], []
        for t in tasks:
            ex = _try_load_valid_shard_v23(out_dir, int(t["shard_idx"]), expected_clips)
            if ex is not None:
                results.append(ex)
            else:
                pending.append(t)

    workers = min(max(1, int(args.workers)), max(1, (os.cpu_count() or 8) - 2))
    t0 = time.perf_counter()
    if pending:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(bank, jd2_shapes, r21_pools),
        ) as pool:
            futs = [pool.submit(generate_one_shard_v23, t) for t in pending]
            for fut in as_completed(futs):
                results.append(fut.result())
                if len(results) % 15 == 0 or len(results) == len(tasks):
                    el = time.perf_counter() - t0
                    print(f"[D2_v23] {len(results)}/{len(tasks)} shards done in {el:.1f}s", flush=True)

    results.sort(key=lambda x: int(x["index"]))
    by_split_sum: dict[str, float] = {}
    tot_clips = 0
    tot_h = 0.0
    tot_rej = 0
    for m in results:
        tot_clips += int(m["clips"])
        tot_h += float(m["hours"])
        tot_rej += int(m["rejections"])
        sp = str(m["split"])
        by_split_sum[sp] = by_split_sum.get(sp, 0.0) + float(m["hours"])

    area_audit = _audit_d2_v23_with_area_proxy(results)
    if area_audit["nan_hits"] != 0 or area_audit["fortis_id_hits"] != 0:
        raise RuntimeError(f"D2_v23 integrity audit FAILED: {area_audit}")

    manifest = {
        "schema_version": "core23_counterfactual_palatal_lh_v1",
        "source_family": "m33_counterfactual_v23_palatal_lh",
        "format": "m33_counterfactual_v23_palatal_lh",
        "families": {
            str(FAM_PALATAL): "palatal_vs_coronal_velar_v23",
            str(FAM_RETROFLEX): "retroflex_vs_alveolar_v23",
            str(FAM_PHARYNGEAL_WEAK): "pharyngeal_and_weak_fricative_v23",
            str(FAM_NATIVE_LH): "native_lh_counterfactual_triads_v23",
        },
        "supervised_mask_33": [1] * 33,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_shards": len(results),
        "total_clips": tot_clips,
        "total_hours": round(tot_h, 4),
        "hours_by_split": {sp: round(v, 4) for sp, v in by_split_sum.items()},
        "max_lh_tract19_diff": max(float(m["max_lh_tract19_diff"]) for m in results),
        "max_lh_src13_diff": max(float(m["max_lh_src13_diff"]) for m in results),
        "max_dp": max(float(m["max_dp"]) for m in results),
        "area_proxy_audit": area_audit,
        "shards": results,
    }
    assert manifest["max_lh_tract19_diff"] == 0.0, f"LH tract19 leak: {manifest['max_lh_tract19_diff']}"
    assert manifest["max_lh_src13_diff"] == 0.0, f"LH src13 leak: {manifest['max_lh_src13_diff']}"
    assert manifest["max_dp"] == 0.0, f"DP non-zero: {manifest['max_dp']}"

    _atomic_json(out_dir / "manifest.json", manifest)
    _atomic_json(out_dir / "manifest_counterfactual.json", manifest)
    print(
        json.dumps(
            {
                "status": "ok",
                "smoke": bool(args.smoke),
                "out_dir": str(out_dir),
                "shards": len(results),
                "clips": tot_clips,
                "hours": round(tot_h, 4),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "rejections": tot_rej,
                "max_lh_tract19_diff": manifest["max_lh_tract19_diff"],
                "max_lh_src13_diff": manifest["max_lh_src13_diff"],
                "area_proxy_audit": area_audit,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
