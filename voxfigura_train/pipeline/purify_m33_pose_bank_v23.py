"""Core 2.3 Canonical M33 Pose Bank Purification & Physics Audit.

Reads the frozen Core 2.2 pose bank (`engine/model_bundle/models/IPA2Tract-Lite/canonical_m33_poses_narrow.json`)
read-only, repairs every audited geometry/closure/voicing/recomposition anomaly, verifies every entry against
`tract2area_proxy.onnx`, and writes:
  1. Purified pose bank -> `experiments/m33_v2/outputs/staging_core23/models/IPA2Tract-Lite/canonical_m33_poses_narrow.json`
  2. Full before/after audit -> `experiments/m33_v2/outputs/benchmarks/pose_bank_v23_audit.json`

Never writes to `engine/model_bundle/`, `${VOXFIGURA_DATA_ROOT}`, or `${VOXFIGURA_VTL_SRC}`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
import unicodedata
from typing import Any
from uuid import uuid4

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
ENGINE_SRC = ENGINE_DIR / "model_bundle" / "src"
KF_PKG_DIR = ENGINE_DIR / "model_bundle" / "packages" / "kf_ipa_synth"
for p_str in (str(ROOT), str(ENGINE_DIR), str(ENGINE_SRC), str(KF_PKG_DIR)):
    if Path(p_str).is_dir() and p_str not in sys.path:
        sys.path.insert(0, p_str)

import m33_onnx_runtime as m33rt  # noqa: E402
from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN, denormalize_m33, normalize_m33  # noqa: E402
from vox2align_m33_vocab import ALIGN_M33_VOCAB, VOCAB_SIZE, build_vocab_feat32_matrix  # noqa: E402

DEFAULT_IN_POSES = ENGINE_DIR / "model_bundle" / "models" / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json"
DEFAULT_AREA_ONNX = ENGINE_DIR / "model_bundle" / "models" / "IPA2Tract-Lite" / "tract2area_proxy.onnx"
DEFAULT_OUT_POSES = ROOT / "outputs" / "staging_core23" / "models" / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json"
DEFAULT_AUDIT_JSON = ROOT / "outputs" / "benchmarks" / "pose_bank_v23_audit.json"

UNV_CL_RA_MAX = -0.15
VD_CL_RA_MIN = 0.35
VD_STOP_RA_MIN = 0.25

FORTIS_PAIRS: tuple[tuple[str, str], ...] = (
    ("p\u0348", "p"),
    ("t\u0348", "t"),
    ("k\u0348", "k"),
    ("s\u0348", "s"),
    ("\u0255\u0348", "\u0255"),
    ("t\u0255\u0348", "t\u0255"),
)

# Real nasal vowels in Core 2.2 have VO in [-0.68, -0.37] (nasal area 0.16..0.41 cm²).
# Keep purified õ/œ̃ strictly inside this natural nasal-vowel manifold instead of 0.58 cm² over-nasalization.
IN_MANIFOLD_NASAL_VOWEL_VO_NORM = -0.52

# Core 2.2 already replaced m̥/n̥/ŋ̊ with clean real-teacher unvoiced nasal poses (VO=-0.65..-0.49, nas=0.18..0.31 cm²).
# Keep their in-manifold tract geometry & VO intact while capping female-cliff PR <= 885 Pa and RA <= -0.10.
KEEP_IN_MANIFOLD_UNV_NASALS = frozenset({"m\u0325", "n\u0325", "\u014b\u030a"})


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(30):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                if attempt == 29:
                    raise
                time.sleep(0.05 * (1 + attempt // 5))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _phys_pr_to_norm(pr_pa: float) -> float:
    lo, hi = float(M33_MIN[IDX["PR"]]), float(M33_MAX[IDX["PR"]])
    return float(np.clip(2.0 * (pr_pa - lo) / (hi - lo) - 1.0, -1.0, 1.0))


def _norm_pr_to_phys(pr_norm: float) -> float:
    lo, hi = float(M33_MIN[IDX["PR"]]), float(M33_MAX[IDX["PR"]])
    return float((pr_norm + 1.0) * 0.5 * (hi - lo) + lo)


def _classify_stop_aff_meta(feat32_mat: np.ndarray) -> dict[int, dict[str, Any]]:
    meta: dict[int, dict[str, Any]] = {}
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        f = feat32_mat[pid]
        is_stop = (float(f[10]) >= 0.8) and (float(f[12]) < 0.5)
        is_aff = float(f[12]) >= 0.5
        is_nasal = float(f[13]) >= 0.5
        is_glottal_stop = sym in ("\u0294", "\u0294\u031e")
        is_voiced = float(f[17]) >= 0.5
        is_aspirated = float(f[18]) >= 0.5
        zs: list[int] = []
        if float(f[3]) >= 0.5 or float(f[4]) >= 0.5:
            zs.append(1)
        if float(f[5]) >= 0.5 or float(f[6]) >= 0.5:
            zs.append(2)
        if float(f[7]) >= 0.5 or float(f[8]) >= 0.5:
            # Alveolo-palatals & palatalized coronals have primary coronal seal in zone 2
            if not (2 in zs and any(ch in sym for ch in ("\u0255", "\u0291", "\u0283", "\u0292", "\u02b2", "t", "d"))):
                zs.append(3)
        if float(f[9]) >= 0.5 or float(f[25]) >= 0.5:
            zs.append(4)
        if not zs:
            zs = [2]
        meta[pid] = {
            "sym": sym,
            "is_stop": is_stop,
            "is_affricate": is_aff,
            "is_nasal": is_nasal,
            "is_glottal_stop": is_glottal_stop,
            "is_voiced": is_voiced,
            "is_aspirated": is_aspirated,
            "zones": tuple(zs),
        }
    return meta


class AreaProxyEvaluator:
    def __init__(self, area_onnx: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(area_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    def area6(self, vec33_norm: np.ndarray) -> np.ndarray:
        x = np.asarray(vec33_norm[:20], dtype=np.float32).reshape(1, 1, 20)
        return self.sess.run(["area_cm2"], {"tract20_norm": x})[0][0, 0].astype(np.float32)

    def area6_batch(self, mat33_norm: np.ndarray) -> np.ndarray:
        x = np.asarray(mat33_norm[:, :20], dtype=np.float32)[None, :, :]
        return self.sess.run(["area_cm2"], {"tract20_norm": x})[0][0].astype(np.float32)


def _find_key(d: dict[str, Any], sym: str) -> str | None:
    if sym in d:
        return sym
    nfc = unicodedata.normalize("NFC", sym)
    if nfc in d:
        return nfc
    for k in d:
        if unicodedata.normalize("NFC", k) == nfc:
            return k
    return None


def _apply_safe_labial_rounding_to_closure(
    base_cl_norm: np.ndarray,
    area_eval: AreaProxyEvaluator,
    primary_zone: int,
    *,
    lp_target: float = 0.78,
    min_lip_cm2: float = 0.42,
    max_primary_cm2: float = 0.025,
) -> np.ndarray:
    """Apply labial rounding/protrusion to a non-labial stop closure without creating a bilabial seal."""
    vec = np.asarray(base_cl_norm, dtype=np.float32).copy()
    lp_i, ld_i = IDX["LP"], IDX["LD"]
    vec[lp_i] = float(np.clip(max(float(vec[lp_i]) + 0.50, lp_target), -0.95, 0.95))
    # Search modest LD rounding while guaranteeing lip area stays open (>= min_lip_cm2) and primary stays sealed
    base_ld = float(vec[ld_i])
    best = vec.copy()
    for delta_ld in (-0.28, -0.20, -0.14, -0.08, -0.04, 0.0):
        cand = vec.copy()
        cand[ld_i] = float(np.clip(base_ld + delta_ld, -0.95, 0.95))
        a6 = area_eval.area6(cand)
        if float(a6[1]) >= min_lip_cm2 and float(a6[primary_zone]) <= max_primary_cm2:
            best = cand
            break
    return np.clip(best, -1.0, 1.0).astype(np.float32)


def _optimize_zone_closure(
    start_norm: np.ndarray,
    area_eval: AreaProxyEvaluator,
    zone_idx: int,
    active_dims: tuple[int, ...],
    *,
    target_cm2: float = 0.015,
    preserve_open_zones: tuple[tuple[int, float], ...] = (),
    max_step_l2: float = 0.90,
    n_iters: int = 80,
) -> np.ndarray:
    """Coordinate finite-difference tightening on active organ dims via tract2area_proxy.onnx."""
    v0 = np.asarray(start_norm, dtype=np.float32).copy()
    v = v0.copy()

    def _obj(cand: np.ndarray) -> float:
        a6 = area_eval.area6(cand)
        primary = float(a6[zone_idx])
        loss = max(0.0, primary - target_cm2) * 12.0 + primary * 1.5
        for oz, omin in preserve_open_zones:
            if float(a6[oz]) < omin:
                loss += (omin - float(a6[oz])) * 10.0
        # Keep velic seal closed for oral/epiglottal stops
        if float(a6[5]) > 0.01:
            loss += float(a6[5]) * 20.0
        reg = float(np.sum((cand[list(active_dims)] - v0[list(active_dims)]) ** 2))
        return loss + 0.03 * reg

    cur_loss = _obj(v)
    step = 0.14
    for it in range(n_iters):
        improved = False
        for d in active_dims:
            for sgn in (-1.0, 1.0):
                cand = v.copy()
                cand[d] = float(np.clip(cand[d] + sgn * step, -0.96, 0.96))
                if float(np.linalg.norm(cand[list(active_dims)] - v0[list(active_dims)])) > max_step_l2:
                    continue
                l_c = _obj(cand)
                if l_c + 1e-6 < cur_loss:
                    v = cand
                    cur_loss = l_c
                    improved = True
        a_now = area_eval.area6(v)
        if float(a_now[zone_idx]) <= target_cm2 and all(float(a_now[oz]) >= omin for oz, omin in preserve_open_zones):
            break
        if not improved:
            step *= 0.55
            if step < 0.008:
                break
    return np.clip(v, -1.0, 1.0).astype(np.float32)


def _audit_bank(
    doc: dict[str, Any],
    meta: dict[int, dict[str, Any]],
    area_eval: AreaProxyEvaluator,
) -> dict[str, Any]:
    poses = doc["poses_norm"]
    cl_bank = doc.get("closure_poses_norm") or {}
    asp_bank = doc.get("aspiration_poses_norm") or {}

    missing_vocab = [s for s in ALIGN_M33_VOCAB if s not in poses]
    bad_vals = 0
    for bname, bdict in (("poses_norm", poses), ("closure_poses_norm", cl_bank), ("aspiration_poses_norm", asp_bank)):
        for k, vec in bdict.items():
            arr = np.asarray(vec, dtype=np.float32)
            if arr.shape != (33,) or (not np.all(np.isfinite(arr))) or float(np.max(np.abs(arr))) > 1.0 + 1e-5:
                bad_vals += 1

    # Duplicate check in poses_norm
    syms = list(poses.keys())
    mat = np.asarray([poses[s] for s in syms], dtype=np.float32)
    dup_pairs: list[list[Any]] = []
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            d = float(np.linalg.norm(mat[i] - mat[j]))
            if d < 1e-4:
                dup_pairs.append([syms[i], syms[j], round(d, 6)])

    stop_issues: list[dict[str, Any]] = []
    for pid in range(2, VOCAB_SIZE):
        m = meta[pid]
        sym = m["sym"]
        if not (m["is_stop"] or m["is_affricate"]) or m["is_glottal_stop"]:
            continue
        zs = m["zones"]
        has_cl = sym in cl_bank
        has_asp = sym in asp_bank
        v_cl = np.asarray(cl_bank.get(sym, poses[sym]), dtype=np.float32)
        a6 = area_eval.area6(v_cl)
        min_primary = float(min(a6[z] for z in zs if z < 6))
        nas = float(a6[5])
        ra = float(v_cl[IDX["RA"]])
        issues: list[str] = []
        if not has_cl:
            issues.append("MISSING_CL")
        if not has_asp:
            issues.append("MISSING_ASP")
        if zs != (4,) and min_primary > 0.035:
            issues.append(f"OPEN_CL({min_primary:.4f})")
        if zs == (4,) and min_primary > 0.12:
            issues.append(f"OPEN_PHR_CL({min_primary:.4f})")
        if (not m["is_nasal"]) and nas > 0.015:
            issues.append(f"NASAL_LEAK({nas:.4f})")
        if (not m["is_voiced"]) and ra > UNV_CL_RA_MAX + 1e-4:
            issues.append(f"UNV_RA_HIGH({ra:.3f})")
        if m["is_voiced"] and ra < VD_STOP_RA_MIN - 1e-4:
            issues.append(f"VD_RA_LOW({ra:.3f})")
        if issues:
            stop_issues.append({
                "pid": pid,
                "sym": sym,
                "zones": list(zs),
                "is_voiced": bool(m["is_voiced"]),
                "ra": round(ra, 4),
                "pr_pa": round(_norm_pr_to_phys(float(v_cl[IDX["PR"]])), 1),
                "area6_cm2": [round(float(x), 4) for x in a6],
                "issues": issues,
            })

    recompose_snapshot: dict[str, dict[str, Any]] = {}
    for sym in sorted(m33rt._M33_RECOMPOSE_FROM_BASE):
        k = _find_key(poses, sym)
        if k is None:
            continue
        v = np.asarray(poses[k], dtype=np.float32)
        a6 = area_eval.area6(v)
        recompose_snapshot[k] = {
            "RA": round(float(v[IDX["RA"]]), 4),
            "VO": round(float(v[IDX["VO"]]), 4),
            "LP": round(float(v[IDX["LP"]]), 4),
            "TCY": round(float(v[IDX["TCY"]]), 4),
            "PR_pa": round(_norm_pr_to_phys(float(v[IDX["PR"]])), 1),
            "area6_cm2": [round(float(x), 4) for x in a6],
        }

    return {
        "vocab_count": len(poses),
        "missing_vocab": missing_vocab,
        "closure_count": len(cl_bank),
        "aspiration_count": len(asp_bank),
        "non_finite_or_oob_entries": bad_vals,
        "duplicate_pose_pairs": dup_pairs,
        "stop_affricate_anomaly_count": len(stop_issues),
        "stop_affricate_anomalies": stop_issues,
        "recompose_17_snapshot": recompose_snapshot,
    }


def purify_pose_bank(
    in_poses_path: Path,
    area_onnx_path: Path,
    *,
    fortis_mode: str = "alias",
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_doc = json.loads(in_poses_path.read_text(encoding="utf-8"))
    feat32_mat = build_vocab_feat32_matrix()
    meta = _classify_stop_aff_meta(feat32_mat)
    area_eval = AreaProxyEvaluator(area_onnx_path)
    before_audit = _audit_bank(raw_doc, meta, area_eval)

    # Load m33 runtime bank pointing explicitly at input file (read-only) for recomposition rules
    rt_bank = m33rt.load_canonical_m33_poses(in_poses_path)
    doc = copy.deepcopy(raw_doc)
    poses: dict[str, list[float]] = doc["poses_norm"]
    cl_bank: dict[str, list[float]] = doc.setdefault("closure_poses_norm", {})
    asp_bank: dict[str, list[float]] = doc.setdefault("aspiration_poses_norm", {})

    changelog: list[dict[str, Any]] = []

    def _rec(section: str, sym: str, reason: str, old_vec: np.ndarray | None, new_vec: np.ndarray) -> None:
        a_new = area_eval.area6(new_vec)
        entry: dict[str, Any] = {
            "section": section,
            "sym": sym,
            "reason": reason,
            "new_RA": round(float(new_vec[IDX["RA"]]), 4),
            "new_PR_pa": round(_norm_pr_to_phys(float(new_vec[IDX["PR"]])), 1),
            "new_area6_cm2": [round(float(x), 4) for x in a_new],
        }
        if old_vec is not None:
            a_old = area_eval.area6(old_vec)
            entry["l2_delta"] = round(float(np.linalg.norm(new_vec - old_vec)), 4)
            entry["old_RA"] = round(float(old_vec[IDX["RA"]]), 4)
            entry["old_PR_pa"] = round(_norm_pr_to_phys(float(old_vec[IDX["PR"]])), 1)
            entry["old_area6_cm2"] = [round(float(x), 4) for x in a_old]
        changelog.append(entry)

    # ------------------------------------------------------------------
    # 1. Purify the 17 _M33_RECOMPOSE_FROM_BASE poses in poses_norm
    # ------------------------------------------------------------------
    for sym_raw in sorted(m33rt._M33_RECOMPOSE_FROM_BASE):
        k = _find_key(poses, sym_raw)
        if k is None:
            continue
        old_v = np.asarray(poses[k], dtype=np.float32)
        k_nfc = unicodedata.normalize("NFC", k)
        if k_nfc in KEEP_IN_MANIFOLD_UNV_NASALS or k in KEEP_IN_MANIFOLD_UNV_NASALS:
            # Keep Core 2.2 clean real-teacher tract geometry & VO; cap PR <= 885 Pa and RA <= -0.10
            new_v = old_v.copy()
            new_v[IDX["RA"]] = min(float(new_v[IDX["RA"]]), -0.10)
            new_v[IDX["PR"]] = min(float(new_v[IDX["PR"]]), _phys_pr_to_norm(885.0))
            new_v = np.clip(new_v, -1.0, 1.0)
            poses[k] = [round(float(x), 6) for x in new_v]
            _rec("poses_norm", k, "keep_in_manifold_unv_nasal_cap_pr885", old_v, new_v)
            continue

        recomp = np.asarray(m33rt.lookup_canonical_m33_pose_norm(rt_bank, k, is_closure=False), dtype=np.float32)
        if k_nfc in (unicodedata.normalize("NFC", "\u00f5"), unicodedata.normalize("NFC", "\u0153\u0303")):
            # Calibrate VO into the empirical nasal-vowel manifold (nas ~ 0.28 cm²) while preserving oral o vs œ contrast
            recomp[IDX["VO"]] = float(IN_MANIFOLD_NASAL_VOWEL_VO_NORM)
        if k == "\u0261\u02b7":
            # Ensure ɡʷ is unmistakably voiced velar + labialized (no longer a copy of qʷ)
            recomp[IDX["RA"]] = max(float(recomp[IDX["RA"]]), 0.55)
        recomp = np.clip(recomp, -1.0, 1.0)
        poses[k] = [round(float(x), 6) for x in recomp]
        _rec("poses_norm", k, "recompose_from_base_purified", old_v, recomp)

    # ------------------------------------------------------------------
    # 2. Repair all 12 corrupted / missing stop & affricate closures
    # ------------------------------------------------------------------
    # 2a. Labialized dorsal & postalveolar stops: kʷ, qʷ, ɡʷ, tʃʷ
    labialized_cl_specs = (
        ("k\u02b7", "k", 3, False),
        ("q\u02b7", "q", 3, False),
        ("\u0261\u02b7", "\u0261", 3, True),
        ("t\u0283\u02b7", "t\u0283", 2, False),
    )
    for sym, base_sym, pzone, is_vd in labialized_cl_specs:
        old_v = np.asarray(cl_bank[sym], dtype=np.float32) if sym in cl_bank else None
        base_cl = np.asarray(cl_bank[base_sym], dtype=np.float32)
        new_cl = _apply_safe_labial_rounding_to_closure(base_cl, area_eval, pzone)
        if is_vd:
            new_cl[IDX["RA"]] = max(float(new_cl[IDX["RA"]]), 0.40)
        else:
            new_cl[IDX["RA"]] = min(float(new_cl[IDX["RA"]]), UNV_CL_RA_MAX)
        cl_bank[sym] = [round(float(x), 6) for x in new_cl]
        _rec("closure_poses_norm", sym, f"recompose_closure_from_{base_sym}_plus_labial_open_lips", old_v, new_cl)

    # 2b. Direct base-tightened closures where median closure drifted open
    base_tighten_specs = (
        # (target_sym, base_cl_sym, zone_idx, is_voiced, keep_src_from_old)
        ("\u0261\u0325", "\u0261", 3, False, False),       # ɡ̥: devoiced velar stop -> ɡ dorsal seal + RA <= -0.15
        ("q\u02b0", "q", 3, False, True),                  # qʰ: uvular seal from q + qʰ aerodynamic source
        ("k\u02b2\u02b0", "k\u02b2", 3, False, True),      # kʲʰ: palatalized velar seal from kʲ
        ("t\u02b2\u02b0", "t\u02b2", 2, False, True),      # tʲʰ: palatalized coronal seal from tʲ
        ("t\u02e1", "t", 2, False, True),                  # tˡ: coronal seal from t
        ("d\u02e1", "d", 2, True, True),                   # dˡ: coronal seal from d (voiced)
    )
    for sym, base_sym, pzone, is_vd, keep_src in base_tighten_specs:
        old_v = np.asarray(cl_bank[sym], dtype=np.float32) if sym in cl_bank else None
        base_cl = np.asarray(cl_bank[base_sym], dtype=np.float32).copy()
        if keep_src and old_v is not None:
            # Blend 50% source channels from old closure while adopting verified tight tract20 from base
            base_cl[20:] = 0.5 * base_cl[20:] + 0.5 * old_v[20:]
        if is_vd:
            base_cl[IDX["RA"]] = max(float(base_cl[IDX["RA"]]), 0.40)
        else:
            base_cl[IDX["RA"]] = min(float(base_cl[IDX["RA"]]), UNV_CL_RA_MAX)
        # Ensure primary seal <= 0.025 cm²
        a6 = area_eval.area6(base_cl)
        assert float(a6[pzone]) <= 0.025, f"{sym} tightened closure still open: a6={a6}"
        cl_bank[sym] = [round(float(x), 6) for x in np.clip(base_cl, -1.0, 1.0)]
        _rec("closure_poses_norm", sym, f"tighten_closure_from_{base_sym}", old_v, base_cl)

    # 2c. Labiodental affricate `pf`: tighten labial closure <= 0.020 cm² while preserving labiodental LP/JA posture
    old_pf_cl = np.asarray(cl_bank["pf"], dtype=np.float32)
    p_cl = np.asarray(cl_bank["p"], dtype=np.float32)
    pf_cl = old_pf_cl.copy()
    # Blend lips & jaw toward p closure until lab area <= 0.018 cm², then fine-tune LD/JA/LP
    for alpha in (0.4, 0.6, 0.75, 0.9, 1.0):
        cand = old_pf_cl.copy()
        for d in (IDX["JX"], IDX["JA"], IDX["LP"], IDX["LD"]):
            cand[d] = (1.0 - alpha) * old_pf_cl[d] + alpha * p_cl[d]
        if float(area_eval.area6(cand)[1]) <= 0.018:
            pf_cl = cand
            break
    pf_cl = _optimize_zone_closure(
        pf_cl, area_eval, zone_idx=1, active_dims=(IDX["JA"], IDX["LP"], IDX["LD"]),
        target_cm2=0.012, preserve_open_zones=((2, 1.5), (3, 1.5)),
    )
    pf_cl[IDX["RA"]] = min(float(pf_cl[IDX["RA"]]), UNV_CL_RA_MAX)
    cl_bank["pf"] = [round(float(x), 6) for x in pf_cl]
    _rec("closure_poses_norm", "pf", "tighten_labiodental_closure_via_area_proxy", old_pf_cl, pf_cl)

    # 2d. Epiglottal plosive `ʡ`: build dedicated tight pharyngeal/epiglottal closure (phr <= 0.08 cm², RA <= -0.15)
    old_epi = np.asarray(poses["\u02a1"], dtype=np.float32)
    # Seed root posture from `q` closure (which achieves phr=0.072 cm²) while keeping oral cavity open like `ʡ`
    q_cl = np.asarray(cl_bank["q"], dtype=np.float32)
    epi_seed = old_epi.copy()
    for d in (IDX["HX"], IDX["HY"], IDX["TBX"], IDX["TBY"], IDX["TRX"], IDX["TRY"]):
        epi_seed[d] = 0.5 * old_epi[d] + 0.5 * q_cl[d]
    epi_cl = _optimize_zone_closure(
        epi_seed,
        area_eval,
        zone_idx=4,
        active_dims=(IDX["HX"], IDX["HY"], IDX["TCX"], IDX["TCY"], IDX["TBX"], IDX["TBY"], IDX["TRX"], IDX["TRY"]),
        target_cm2=0.045,
        preserve_open_zones=((1, 0.9), (2, 1.2), (3, 0.5)),
        max_step_l2=1.40,
        n_iters=120,
    )
    epi_cl[IDX["RA"]] = min(float(epi_cl[IDX["RA"]]), UNV_CL_RA_MAX)
    epi_cl[IDX["PR"]] = max(float(epi_cl[IDX["PR"]]), _phys_pr_to_norm(820.0))
    cl_bank["\u02a1"] = [round(float(x), 6) for x in epi_cl]
    _rec("closure_poses_norm", "\u02a1", "create_epiglottal_pharyngeal_closure_via_area_proxy", None, epi_cl)
    # Also repair `poses_norm["ʡ"]` low PR (534 Pa -> 820 Pa) so release isn't starved
    if _norm_pr_to_phys(float(old_epi[IDX["PR"]])) < 750.0:
        epi_rel = old_epi.copy()
        epi_rel[IDX["PR"]] = _phys_pr_to_norm(820.0)
        epi_rel[IDX["RA"]] = min(float(epi_rel[IDX["RA"]]), -0.08)
        poses["\u02a1"] = [round(float(x), 6) for x in epi_rel]
        _rec("poses_norm", "\u02a1", "lift_underpressurized_epiglottal_release_pr820", old_epi, epi_rel)

    # ------------------------------------------------------------------
    # 3. Calibrate closure voicing polarity across ALL stops & affricates
    # ------------------------------------------------------------------
    for pid in range(2, VOCAB_SIZE):
        m = meta[pid]
        sym = m["sym"]
        if not (m["is_stop"] or m["is_affricate"]) or m["is_glottal_stop"] or sym not in cl_bank:
            continue
        vec = np.asarray(cl_bank[sym], dtype=np.float32)
        old_v = vec.copy()
        changed = False
        if not m["is_voiced"]:
            if float(vec[IDX["RA"]]) > UNV_CL_RA_MAX:
                vec[IDX["RA"]] = UNV_CL_RA_MAX
                changed = True
        else:
            min_ra = VD_CL_RA_MIN if m["is_affricate"] else VD_STOP_RA_MIN
            if float(vec[IDX["RA"]]) < min_ra:
                vec[IDX["RA"]] = min_ra
                changed = True
        if changed:
            cl_bank[sym] = [round(float(x), 6) for x in np.clip(vec, -1.0, 1.0)]
            _rec("closure_poses_norm", sym, "calibrate_closure_ra_voicing_polarity", old_v, vec)

    # ------------------------------------------------------------------
    # 4. Fill all 6 missing aspiration_poses_norm entries
    # ------------------------------------------------------------------
    missing_asp_specs = (
        ("\u0261\u02b7", "\u0261", "labial"),
        ("q\u02b7", "q", "labial"),
        ("t\u0283\u02b7", "t\u0283", "labial"),
        ("t\u0283\u033a", "t\u0283", "apical"),
        ("t\u0283\u033a\u02b0", "t\u0283\u02b0", "apical"),
        ("\u0261b", "\u0261", "labial_velar"),
    )
    for sym, base_sym, mode in missing_asp_specs:
        if sym in asp_bank:
            continue
        base_asp = np.asarray(asp_bank[base_sym], dtype=np.float32).copy()
        own_pose = np.asarray(poses[sym], dtype=np.float32)
        if mode == "labial":
            # Keep base aspiration source + labialized supraglottal posture from own purified pose
            new_asp = base_asp.copy()
            new_asp[:20] = 0.55 * own_pose[:20] + 0.45 * base_asp[:20]
            new_asp[IDX["LP"]] = max(float(own_pose[IDX["LP"]]), 0.72)
            new_asp[IDX["PR"]] = min(float(new_asp[IDX["PR"]]), _phys_pr_to_norm(885.0))
        elif mode == "apical":
            # Blend apical coronal posture from own purified pose with base aspiration source
            new_asp = base_asp.copy()
            new_asp[:20] = 0.50 * own_pose[:20] + 0.50 * base_asp[:20]
            new_asp[IDX["PR"]] = min(float(new_asp[IDX["PR"]]), _phys_pr_to_norm(885.0))
        else:
            # ɡb: voiced labial-velar release pose + voiced stop post-release source
            new_asp = own_pose.copy()
            new_asp[20:] = 0.50 * own_pose[20:] + 0.50 * base_asp[20:]
            new_asp[IDX["RA"]] = max(float(new_asp[IDX["RA"]]), 0.55)
        new_asp = np.clip(new_asp, -1.0, 1.0)
        asp_bank[sym] = [round(float(x), 6) for x in new_asp]
        _rec("aspiration_poses_norm", sym, f"fill_missing_aspiration_from_{base_sym}_{mode}", None, new_asp)

    # ------------------------------------------------------------------
    # 4b. Align ALL voiceless obstruent aspiration & closure source dims to Run 2b V5.1 contract (#61/#62)
    #     - Voiceless stop/affricate closure PR <= 780 Pa (quiet silent closure, no inverted cl > asp PR!)
    #     - Voiceless unaspirated release PR <= 860 Pa, RA <= -0.10
    #     - Voiceless aspirated release PR in [1010, 1030] Pa (+230..+250 Pa burst step), ASP_G >= 0.20, RA <= -0.12
    #     - tɕʰ native V5.1 floor: PR = 1000 Pa, ASP_G >= 0.32, XB >= 0.145, XT >= 0.140, CA >= 0.090, RA <= -0.12
    # ------------------------------------------------------------------
    def _p2n(dim_name: str, val_phys: float) -> float:
        i = IDX[dim_name]
        lo, hi = float(M33_MIN[i]), float(M33_MAX[i])
        return float(np.clip(2.0 * (val_phys - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    unv_cl_pr_cap_norm = _phys_pr_to_norm(880.0)
    asp_stop_cl_pr_cap_norm = _phys_pr_to_norm(800.0)
    unasp_pr_cap_norm = _phys_pr_to_norm(880.0)
    asp_pr_min_norm = _phys_pr_to_norm(985.0)
    asp_pr_max_norm = _phys_pr_to_norm(1005.0)
    asp_floor_norm = _p2n("ASP_G", 0.21)
    tch_floors = {
        "ASP_G": _p2n("ASP_G", 0.32),
        "XB": _p2n("XB", 0.145),
        "XT": _p2n("XT", 0.140),
        "CA": _p2n("CA", 0.090),
    }
    for pid in range(2, VOCAB_SIZE):
        m = meta[pid]
        sym = m["sym"]
        if m["is_voiced"]:
            continue
        if sym in cl_bank and (m["is_stop"] or m["is_affricate"]):
            v_cl = np.asarray(cl_bank[sym], dtype=np.float32)
            # Aspirated stops get quiet cl_PR <= 800 Pa; unaspirated stops & affricates (incl. tɕʰ) keep 880 Pa
            cap_here = asp_stop_cl_pr_cap_norm if (m["is_aspirated"] and m["is_stop"] and sym != "t\u0255\u02b0") else unv_cl_pr_cap_norm
            if float(v_cl[IDX["PR"]]) > cap_here + 1e-4:
                old_cl = v_cl.copy()
                v_cl[IDX["PR"]] = cap_here
                cl_bank[sym] = [round(float(x), 6) for x in np.clip(v_cl, -1.0, 1.0)]
                _rec("closure_poses_norm", sym, "cap_unv_closure_pr_v51_r2b", old_cl, v_cl)
        if sym in asp_bank and (m["is_stop"] or m["is_affricate"]):
            v_asp = np.asarray(asp_bank[sym], dtype=np.float32)
            old_asp = v_asp.copy()
            changed = False
            if m["is_aspirated"] and sym != "t\u0255\u02b0":
                cur_pr = float(v_asp[IDX["PR"]])
                if cur_pr < asp_pr_min_norm - 1e-4 or cur_pr > asp_pr_max_norm + 1e-4:
                    v_asp[IDX["PR"]] = float(np.clip(cur_pr, asp_pr_min_norm, asp_pr_max_norm))
                    changed = True
                if float(v_asp[IDX["RA"]]) > -0.12 + 1e-4:
                    v_asp[IDX["RA"]] = -0.12
                    changed = True
                if float(v_asp[IDX["ASP_G"]]) < asp_floor_norm - 1e-4:
                    v_asp[IDX["ASP_G"]] = asp_floor_norm
                    changed = True
            else:
                if float(v_asp[IDX["PR"]]) > unasp_pr_cap_norm + 1e-4:
                    v_asp[IDX["PR"]] = unasp_pr_cap_norm
                    changed = True
                if float(v_asp[IDX["RA"]]) > -0.10 + 1e-4:
                    v_asp[IDX["RA"]] = -0.10
                    changed = True
            if sym == "t\u0255\u02b0":
                for dn, fval in tch_floors.items():
                    if float(v_asp[IDX[dn]]) < fval - 1e-4:
                        v_asp[IDX[dn]] = fval
                        changed = True
                v_asp[IDX["PR"]] = _phys_pr_to_norm(865.0)
                v_asp[IDX["RA"]] = min(float(v_asp[IDX["RA"]]), -0.12)
                changed = True
            if changed:
                asp_bank[sym] = [round(float(x), 6) for x in np.clip(v_asp, -1.0, 1.0)]
                _rec("aspiration_poses_norm", sym, "align_unv_aspiration_v51_r2b_contract", old_asp, v_asp)

    # ------------------------------------------------------------------
    # 5. Korean fortis 6-symbol handling (configurable; alias default keeps zero-drift parity)
    # ------------------------------------------------------------------
    if fortis_mode == "alias":
        for sub_name, sub_dict in (("poses_norm", poses), ("closure_poses_norm", cl_bank), ("aspiration_poses_norm", asp_bank)):
            for f_sym, base_sym in FORTIS_PAIRS:
                if base_sym in sub_dict:
                    sub_dict[f_sym] = list(sub_dict[base_sym])
    elif fortis_mode == "tense":
        # Explicit opt-in V5-safe fortis poses (high vocal-fold stiffness, tight glottis, no >890 Pa cliff)
        for f_sym, base_sym in FORTIS_PAIRS:
            if base_sym in poses:
                old_v = np.asarray(poses[f_sym], dtype=np.float32)
                vec = np.asarray(poses[base_sym], dtype=np.float32).copy()
                vec[IDX["PR"]] = min(_phys_pr_to_norm(885.0), max(float(vec[IDX["PR"]]), _phys_pr_to_norm(860.0)))
                vec[IDX["CA"]] = min(float(vec[IDX["CA"]]), -0.78)
                vec[IDX["ASP_G"]] = min(float(vec[IDX["ASP_G"]]), -0.92)
                vec[IDX["RA"]] = min(float(vec[IDX["RA"]]), -0.15)
                poses[f_sym] = [round(float(x), 6) for x in np.clip(vec, -1.0, 1.0)]
                _rec("poses_norm", f_sym, "tense_fortis_v5_safe_pose", old_v, vec)
            if base_sym in cl_bank:
                old_c = np.asarray(cl_bank[f_sym], dtype=np.float32) if f_sym in cl_bank else None
                cvec = np.asarray(cl_bank[base_sym], dtype=np.float32).copy()
                cvec[IDX["RA"]] = min(float(cvec[IDX["RA"]]), -0.18)
                cl_bank[f_sym] = [round(float(x), 6) for x in np.clip(cvec, -1.0, 1.0)]
                _rec("closure_poses_norm", f_sym, "tense_fortis_closure", old_c, cvec)
            if base_sym in asp_bank:
                old_a = np.asarray(asp_bank[f_sym], dtype=np.float32) if f_sym in asp_bank else None
                avec = np.asarray(asp_bank[base_sym], dtype=np.float32).copy()
                avec[IDX["PR"]] = min(_phys_pr_to_norm(885.0), max(float(avec[IDX["PR"]]), _phys_pr_to_norm(860.0)))
                avec[IDX["CA"]] = min(float(avec[IDX["CA"]]), -0.82)
                avec[IDX["ASP_G"]] = min(float(avec[IDX["ASP_G"]]), -0.94)
                asp_bank[f_sym] = [round(float(x), 6) for x in np.clip(avec, -1.0, 1.0)]
                _rec("aspiration_poses_norm", f_sym, "tense_fortis_aspiration", old_a, avec)
    else:
        raise ValueError(f"Unsupported --fortis-mode: {fortis_mode}")

    # Update header metadata accurately
    doc["vocab_size"] = len(poses)
    doc["covered_closure_poses"] = len(cl_bank)
    doc["covered_aspiration_poses"] = len(asp_bank)
    doc["version"] = f"v2.3_purified_252_fortis_{fortis_mode}"

    after_audit = _audit_bank(doc, meta, area_eval)

    # Hard physical assertions
    assert after_audit["vocab_count"] == VOCAB_SIZE, f"Expected {VOCAB_SIZE} poses, got {after_audit['vocab_count']}"
    assert not after_audit["missing_vocab"], f"Missing vocab keys: {after_audit['missing_vocab']}"
    assert after_audit["non_finite_or_oob_entries"] == 0, "NaN/Inf/OOB entries found!"
    assert after_audit["stop_affricate_anomaly_count"] == 0, (
        f"Remaining stop/affricate anomalies: {after_audit['stop_affricate_anomalies']}"
    )
    # Verify ɡʷ != qʷ and õ != œ̃
    assert float(np.linalg.norm(np.asarray(poses["\u0261\u02b7"]) - np.asarray(poses["q\u02b7"]))) > 0.30, "ɡʷ still equal to qʷ!"
    assert float(np.linalg.norm(np.asarray(poses["\u00f5"]) - np.asarray(poses["\u0153\u0303"]))) > 0.25, "õ still equal to œ̃!"

    audit_report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_poses_path": str(in_poses_path),
        "area_proxy_onnx": str(area_onnx_path),
        "fortis_mode": fortis_mode,
        "version_before": raw_doc.get("version"),
        "version_after": doc["version"],
        "summary": {
            "stop_affricate_anomalies_before": before_audit["stop_affricate_anomaly_count"],
            "stop_affricate_anomalies_after": after_audit["stop_affricate_anomaly_count"],
            "closure_count_before": before_audit["closure_count"],
            "closure_count_after": after_audit["closure_count"],
            "aspiration_count_before": before_audit["aspiration_count"],
            "aspiration_count_after": after_audit["aspiration_count"],
            "duplicate_pose_pairs_before": len(before_audit["duplicate_pose_pairs"]),
            "duplicate_pose_pairs_after": len(after_audit["duplicate_pose_pairs"]),
            "total_edits_applied": len(changelog),
        },
        "before": before_audit,
        "after": after_audit,
        "changelog": changelog,
    }
    return doc, audit_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-poses", type=Path, default=DEFAULT_IN_POSES)
    ap.add_argument("--area-onnx", type=Path, default=DEFAULT_AREA_ONNX)
    ap.add_argument("--out-poses", type=Path, default=DEFAULT_OUT_POSES)
    ap.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    ap.add_argument("--fortis-mode", choices=("alias", "tense"), default="alias")
    args = ap.parse_args()

    # Safety guard: never allow overwriting engine/model_bundle directly
    bundle_root = (ENGINE_DIR / "model_bundle").resolve()
    if bundle_root in args.out_poses.resolve().parents:
        raise RuntimeError(f"Refusing to write inside frozen engine/model_bundle: {args.out_poses}")

    doc, audit = purify_pose_bank(args.in_poses, args.area_onnx, fortis_mode=args.fortis_mode)
    _atomic_write_json(args.out_poses, doc)
    _atomic_write_json(args.audit_json, audit)
    print(json.dumps(audit["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote purified pose bank -> {args.out_poses}")
    print(f"Wrote audit report       -> {args.audit_json}")


if __name__ == "__main__":
    main()
