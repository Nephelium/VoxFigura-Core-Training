"""3-DOF Non-Uniform Vocal Tract Anatomy Sampler & Generalized Landmark Transfer for VTL 2.4.

Replaces naive isotropic scaling with MRI-grounded two-tube non-uniform anatomical morphing across
read-only VTL 2.4 speaker templates (`JD2`/`M01` male anchors <-> `W02` female anchor), plus
independent palatal arch & occlusal tilt perturbation:
  1. Pharynx morph (`pharynx_morph`, `[-0.25, 1.15]`): independently varies pharyngeal cavity depth,
     larynx/epiglottis geometry, subglottal length, tongue tonsil, correlated habitual F0, and
     hyoid/tongue-root vertical landmarks (`HX, HY, TRX, TRY`).
  2. Oral morph (`oral_morph`, `[-0.25, 1.15]`): independently varies palate & jaw rib grids, velum
     meshes, and anteroposterior/vertical oral shape coordinates (`JX..TBY, TS1..TS3`).
  3. Palatal arch & occlusal tilt (`palate_height_scale`, `palate_angle_delta_deg`): perturbs palatal
     dome height and inclination angle independently on palatal ribs (`palate_height > 0.05`).

Also provides `NonUniformAnatomicalTransfer` generalizing `engine/vowel_response.py::_AnatomicalTransfer`
to map canonical JD2 M33/VTL19 trajectories onto arbitrary morphed `.speaker` XMLs while keeping the
canonical normalized supervision space aligned across anatomies.
"""
from __future__ import annotations

import _ctypes
import copy
from dataclasses import dataclass
import ctypes as C
from pathlib import Path
import shutil
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from scipy.signal import find_peaks

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "engine" / "vtl_native" / "native"

MALE_ANCHORS: Tuple[str, ...] = ("JD2", "M01")
ALL_SPEAKERS: Tuple[str, ...] = ("JD2", "M01", "W02")
SPEAKER_BASE_F0_HZ: Dict[str, float] = {
    "JD2": 110.0,
    "M01": 121.0,
    "W02": 223.0,
}

# Morph & palate bounds verified against native VocalTractLabApi.dll
PHARYNX_MORPH_RANGE: Tuple[float, float] = (-0.25, 1.15)
ORAL_MORPH_RANGE: Tuple[float, float] = (-0.25, 1.15)
PALATE_HEIGHT_SCALE_RANGE: Tuple[float, float] = (0.88, 1.18)
PALATE_ANGLE_DELTA_RANGE: Tuple[float, float] = (-10.0, 12.0)

_PHARYNX_PARAMS = frozenset({"HX", "HY", "TRX", "TRY"})
_SPEAKER_XML_CACHE: Dict[Path, ET.Element] = {}


def _clone_speaker_root(path: Path) -> ET.Element:
    resolved = Path(path).resolve()
    cached = _SPEAKER_XML_CACHE.get(resolved)
    if cached is None:
        cached = ET.parse(resolved).getroot()
        _SPEAKER_XML_CACHE[resolved] = cached
    return copy.deepcopy(cached)


@dataclass(frozen=True)
class NonUniformAnatomySpec:
    """Three-DOF MRI-grounded non-uniform two-tube vocal tract anatomy specification."""

    male_anchor: str = "JD2"
    pharynx_morph: float = 0.0
    oral_morph: float = 0.0
    palate_height_scale: float = 1.0
    palate_angle_delta_deg: float = 0.0
    default_f0_hz: Optional[float] = None

    def resolved_f0_hz(self) -> float:
        if self.default_f0_hz is not None:
            return float(self.default_f0_hz)
        f0_m = SPEAKER_BASE_F0_HZ.get(self.male_anchor, 110.0)
        f0_f = SPEAKER_BASE_F0_HZ["W02"]
        f0 = f0_m + (f0_f - f0_m) * float(self.pharynx_morph)
        return round(float(np.clip(f0, 75.0, 290.0)), 2)


def sample_nonuniform_anatomy(
    rng: np.random.Generator,
    *,
    profile: str = "balanced",
) -> NonUniformAnatomySpec:
    """Sample a physiologically grounded 3-DOF non-uniform vocal tract anatomy."""
    prof = str(profile or "balanced").strip().lower()
    anchor = str(rng.choice(MALE_ANCHORS, p=[0.60, 0.40]))
    if prof == "female":
        phx = float(rng.uniform(0.75, 1.12))
        oral = float(rng.uniform(0.45, 1.08))
        pal_h = float(rng.uniform(0.94, 1.15))
        pal_a = float(rng.uniform(-4.0, 10.0))
    elif prof == "male":
        phx = float(rng.uniform(-0.20, 0.30))
        oral = float(rng.uniform(-0.18, 0.35))
        pal_h = float(rng.uniform(0.90, 1.12))
        pal_a = float(rng.uniform(-8.0, 8.0))
    elif prof == "short_pharynx":
        phx = float(rng.uniform(0.82, 1.15))
        oral = float(rng.uniform(0.25, 0.72))
        pal_h = float(rng.uniform(0.92, 1.14))
        pal_a = float(rng.uniform(-4.0, 10.0))
    elif prof == "continuum":
        # Direct uniform-box sampling to densely populate (0.30, 0.75) continuum & counter-correlated quadrants
        phx = float(rng.uniform(*PHARYNX_MORPH_RANGE))
        oral = float(rng.uniform(*ORAL_MORPH_RANGE))
        pal_h = float(rng.uniform(*PALATE_HEIGHT_SCALE_RANGE))
        pal_a = float(rng.uniform(*PALATE_ANGLE_DELTA_RANGE))
    else:
        bucket = float(rng.random())
        if bucket < 0.42:
            return sample_nonuniform_anatomy(rng, profile="female")
        if bucket < 0.80:
            return sample_nonuniform_anatomy(rng, profile="male")
        phx = float(rng.uniform(*PHARYNX_MORPH_RANGE))
        oral = float(rng.uniform(*ORAL_MORPH_RANGE))
        pal_h = float(rng.uniform(*PALATE_HEIGHT_SCALE_RANGE))
        pal_a = float(rng.uniform(*PALATE_ANGLE_DELTA_RANGE))

    return NonUniformAnatomySpec(
        male_anchor=anchor,
        pharynx_morph=round(float(np.clip(phx, *PHARYNX_MORPH_RANGE)), 4),
        oral_morph=round(float(np.clip(oral, *ORAL_MORPH_RANGE)), 4),
        palate_height_scale=round(float(np.clip(pal_h, *PALATE_HEIGHT_SCALE_RANGE)), 4),
        palate_angle_delta_deg=round(float(np.clip(pal_a, *PALATE_ANGLE_DELTA_RANGE)), 3),
    )


def _lerp(a: float, b: float, w: float) -> float:
    return float(a + (b - a) * w)


def _lerp_points_str(s0: str, s1: str, w: float) -> str:
    p0 = [float(x) for x in s0.strip().split()]
    p1 = [float(x) for x in s1.strip().split()]
    if len(p0) != len(p1):
        raise ValueError(f"Mismatched point mesh length: {len(p0)} vs {len(p1)}")
    vals = [_lerp(a, b, w) for a, b in zip(p0, p1)]
    return " ".join(f"{v:.4g}" for v in vals) + " "


def _lerp_attrs(
    em: Optional[ET.Element],
    ef: Optional[ET.Element],
    attrs: Sequence[str],
    w: float,
    *,
    floors: Optional[Dict[str, float]] = None,
) -> None:
    if em is None or ef is None:
        return
    for attr in attrs:
        v0, v1 = em.get(attr), ef.get(attr)
        if v0 is not None and v1 is not None:
            val = _lerp(float(v0), float(v1), w)
            if floors and attr in floors:
                val = max(floors[attr], val)
            em.set(attr, f"{val:.4f}")


def build_nonuniform_speaker_xml(
    spec: NonUniformAnatomySpec,
    out_path: Path,
    *,
    native_dir: Path = NATIVE_DIR,
    select_g2019: bool = False,
    manual_root: Optional[bool] = None,
    xml_declaration: bool = True,
) -> Path:
    """Materialize a morphed VTL `.speaker` XML from read-only base templates (`JD2`/`M01` <-> `W02`)."""
    if spec.male_anchor not in MALE_ANCHORS:
        raise ValueError(f"Unsupported male_anchor {spec.male_anchor!r}; expected one of {MALE_ANCHORS}")

    for name, val, (lo, hi) in (
        ("pharynx_morph", spec.pharynx_morph, PHARYNX_MORPH_RANGE),
        ("oral_morph", spec.oral_morph, ORAL_MORPH_RANGE),
        ("palate_height_scale", spec.palate_height_scale, PALATE_HEIGHT_SCALE_RANGE),
        ("palate_angle_delta_deg", spec.palate_angle_delta_deg, PALATE_ANGLE_DELTA_RANGE),
    ):
        if not np.isfinite(val) or val < lo - 1e-6 or val > hi + 1e-6:
            raise ValueError(f"{name}={val} out of allowed bounds [{lo}, {hi}]")

    src_path = Path(native_dir) / f"{spec.male_anchor}.speaker"
    w02_path = Path(native_dir) / "W02.speaker"
    if not src_path.is_file() or not w02_path.is_file():
        raise FileNotFoundError(f"Missing native speaker files in {native_dir}")

    root_m = _clone_speaker_root(src_path)
    root_f = _clone_speaker_root(w02_path)
    tree_m = ET.ElementTree(root_m)
    vtm_m = root_m.find(".//vocal_tract_model")
    vtm_f = root_f.find(".//vocal_tract_model")
    if vtm_m is None or vtm_f is None:
        raise RuntimeError("Missing <vocal_tract_model> in speaker XML")
    am, af = vtm_m.find("anatomy"), vtm_f.find("anatomy")
    if am is None or af is None:
        raise RuntimeError("Missing <anatomy> in speaker XML")

    w_phx = float(spec.pharynx_morph)
    w_oral = float(spec.oral_morph)
    pal_h_s = float(spec.palate_height_scale)
    pal_a_d = float(spec.palate_angle_delta_deg)

    # --- DOF 1: Pharyngeal cavity, larynx, subglottal length, tonsil & F0 ---
    _lerp_attrs(
        am.find("pharynx"),
        af.find("pharynx"),
        ("fulcrum_x", "fulcrum_y", "rotation_angle_deg", "top_rib_y", "upper_depth", "lower_depth", "back_side_width"),
        w_phx,
        floors={"upper_depth": 1.8, "lower_depth": 1.8, "back_side_width": 0.8},
    )
    lm, lf = am.find("larynx"), af.find("larynx")
    _lerp_attrs(
        lm,
        lf,
        ("upper_depth", "lower_depth", "epiglottis_width", "epiglottis_height", "epiglottis_depth", "epiglottis_angle_deg"),
        w_phx,
        floors={"upper_depth": 0.5, "lower_depth": 0.5, "epiglottis_width": 0.2, "epiglottis_height": 0.9, "epiglottis_depth": 0.8},
    )
    if lm is not None and lf is not None:
        # Clamp polygon point interpolation to [0, 1] to prevent vertex inversion at pharynx_morph > 1.0 or < 0.0
        w_larynx = float(np.clip(w_phx, 0.0, 1.0))
        for child_tag in ("narrow", "wide"):
            cm, cf = lm.find(child_tag), lf.find(child_tag)
            if cm is not None and cf is not None and cm.get("points") and cf.get("points"):
                cm.set("points", _lerp_points_str(cm.get("points", ""), cf.get("points", ""), w_larynx))

    _lerp_attrs(am.find("subglottal_cavity"), af.find("subglottal_cavity"), ("length",), w_phx, floors={"length": 11.0})
    _lerp_attrs(am.find("tongue/tonsil"), af.find("tongue/tonsil"), ("length", "height"), w_phx, floors={"length": 0.0, "height": 0.0})
    tm_root = am.find("tongue/root")
    if tm_root is not None:
        if manual_root is not None:
            tm_root.set("automatic_calc", "0" if manual_root else "1")
        elif spec.male_anchor != "JD2" or abs(w_phx) > 0.05:
            # Preserve exact automatic_calc="0" (matching W02 & M01) whenever morphed off pure JD2
            tm_root.set("automatic_calc", "0")

    vf = am.find("vocal_folds")
    if vf is not None:
        vf.set("default_f0", f"{spec.resolved_f0_hz():.4f}")

    # Interpolate Geometric glottis 2019 static_params by clamped w_phx so female/short-pharynx speakers have authentic fold geometry
    w_glot = float(np.clip(w_phx, 0.0, 1.0))
    g19_m = next((g for g in root_m.findall(".//glottis_model") if g.get("type") == "Geometric glottis 2019"), None)
    g19_f = next((g for g in root_f.findall(".//glottis_model") if g.get("type") == "Geometric glottis 2019"), None)
    if g19_m is not None and g19_f is not None:
        sp_m = g19_m.find("static_params")
        sp_f = g19_f.find("static_params")
        if sp_m is not None and sp_f is not None:
            f_vals = {str(p.get("name")): float(p.get("value", "0.0")) for p in sp_f.findall("param")}
            for pm_node in sp_m.findall("param"):
                pname = str(pm_node.get("name", ""))
                if pname in f_vals:
                    val = _lerp(float(pm_node.get("value", "0.0")), f_vals[pname], w_glot)
                    pm_node.set("value", f"{val:.6f}")

    if select_g2019:
        for gm in root_m.findall(".//glottis_model"):
            gm.set("selected", "1" if gm.get("type") == "Geometric glottis 2019" else "0")

    # --- DOF 2 & 3: Oral cavity (palate ribs, jaw fulcrum + ribs, velum mesh) + palatal arch DOF ---
    pm, pf = am.find("palate"), af.find("palate")
    if pm is not None and pf is not None:
        prev_pal_x = -1e9
        for rm, rf in zip(list(pm), list(pf)):
            for attr in ("x", "z", "teeth_height", "top_teeth_width", "bottom_teeth_width", "palate_height", "palate_angle_deg"):
                v0, v1 = rm.get(attr), rf.get(attr)
                if v0 is not None and v1 is not None:
                    val = _lerp(float(v0), float(v1), w_oral)
                    if attr == "x":
                        val = max(prev_pal_x, val)
                        prev_pal_x = val
                    elif attr == "teeth_height":
                        val = max(0.2, val)
                    elif attr in ("top_teeth_width", "bottom_teeth_width"):
                        val = max(0.1, val)
                    elif attr == "palate_height" and val > 0.05:
                        val = float(np.clip(val * pal_h_s, 0.05, 2.4))
                    elif attr == "palate_angle_deg" and val > 5.0:
                        val = float(np.clip(val + pal_a_d, 20.0, 88.0))
                    rm.set(attr, f"{val:.4f}")

    jm, jf = am.find("jaw"), af.find("jaw")
    _lerp_attrs(jm, jf, ("fulcrum_x", "fulcrum_y", "rest_pos_x", "rest_pos_y", "tooth_root_length"), w_oral)
    if jm is not None and jf is not None:
        prev_jaw_x = -1e9
        for rm, rf in zip(list(jm), list(jf)):
            for attr in ("x", "z", "teeth_height", "top_teeth_width", "bottom_teeth_width", "jaw_height", "jaw_angle_deg"):
                v0, v1 = rm.get(attr), rf.get(attr)
                if v0 is not None and v1 is not None:
                    val = _lerp(float(v0), float(v1), w_oral)
                    if attr == "x":
                        val = max(prev_jaw_x, val)
                        prev_jaw_x = val
                    elif attr == "teeth_height":
                        val = max(0.2, val)
                    elif attr in ("top_teeth_width", "bottom_teeth_width"):
                        val = max(0.1, val)
                    elif attr == "jaw_height":
                        val = max(0.0, val)
                    elif attr == "jaw_angle_deg":
                        val = float(np.clip(val, 0.001, 89.999))
                    rm.set(attr, f"{val:.4f}")

    vm, vf_el = am.find("velum"), af.find("velum")
    _lerp_attrs(vm, vf_el, ("uvula_width", "uvula_height", "uvula_depth"), w_oral, floors={"uvula_width": 0.3, "uvula_height": 0.4, "uvula_depth": 0.4})
    if vm is not None and vf_el is not None:
        for child_tag in ("low", "mid", "high"):
            cm, cf = vm.find(child_tag), vf_el.find(child_tag)
            if cm is not None and cf is not None and cm.get("points") and cf.get("points"):
                cm.set("points", _lerp_points_str(cm.get("points", ""), cf.get("points", ""), w_oral))

    # --- Interpolate param bounds + landmarks consistently along the two independent axes ---
    pm_map = {str(p.get("name")): p for p in am.findall("param")}
    pf_map = {str(p.get("name")): p for p in af.findall("param")}
    param_bounds: Dict[str, Tuple[float, float]] = {}
    for pname, pe in pm_map.items():
        w = w_phx if pname in _PHARYNX_PARAMS else w_oral
        if pname in pf_map:
            pe_f = pf_map[pname]
            lo = _lerp(float(pe.get("min", "0.0")), float(pe_f.get("min", "0.0")), w)
            hi = _lerp(float(pe.get("max", "0.0")), float(pe_f.get("max", "0.0")), w)
            neu = _lerp(float(pe.get("neutral", "0.0")), float(pe_f.get("neutral", "0.0")), w)
            if hi < lo + 0.05:
                hi = lo + 0.05
            neu = float(np.clip(neu, lo, hi))
            pe.set("min", f"{lo:.3f}")
            pe.set("max", f"{hi:.3f}")
            pe.set("neutral", f"{neu:.3f}")
            param_bounds[pname] = (lo, hi)
        else:
            param_bounds[pname] = (float(pe.get("min", "0.0")), float(pe.get("max", "0.0")))

    sm_map = {str(s.get("name")): s for s in vtm_m.findall("shapes/shape") if s.get("name")}
    sf_map = {str(s.get("name")): s for s in vtm_f.findall("shapes/shape") if s.get("name")}
    for sname, se in sm_map.items():
        if sname not in sf_map:
            continue
        fp = {str(p.get("name")): float(p.get("value", "0.0")) for p in sf_map[sname].findall("param")}
        for pe in se.findall("param"):
            pname = str(pe.get("name", ""))
            if pname in fp:
                w = w_phx if pname in _PHARYNX_PARAMS else w_oral
                val = _lerp(float(pe.get("value", "0.0")), fp[pname], w)
                if pname in param_bounds:
                    lo, hi = param_bounds[pname]
                    val = float(np.clip(val, lo, hi))
                pe.set("value", f"{val:.4f}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree_m.write(out_path, encoding="utf-8", xml_declaration=xml_declaration)
    return out_path


class NonUniformAnatomicalTransfer:
    """Map canonical tract frames from a source `.speaker` onto any target `.speaker` via shape landmarks."""

    def __init__(
        self,
        source_speaker_path: Path,
        target_speaker_path: Path,
        param_names: Optional[Sequence[str]] = None,
    ) -> None:
        src_tree = ET.parse(source_speaker_path)
        tgt_tree = ET.parse(target_speaker_path)

        def _read_params(tree: ET.ElementTree) -> List[Tuple[str, float, float, float]]:
            out = []
            for p in tree.findall(".//vocal_tract_model/anatomy/param"):
                out.append((
                    str(p.get("name")),
                    float(p.get("min")),
                    float(p.get("max")),
                    float(p.get("neutral")),
                ))
            return out

        def _read_shapes(tree: ET.ElementTree) -> Dict[str, Dict[str, float]]:
            return {
                str(s.get("name")): {
                    str(p.get("name")): float(p.get("value"))
                    for p in s.findall("param")
                }
                for s in tree.findall(".//vocal_tract_model/shapes/shape")
                if s.get("name")
            }

        src_params = _read_params(src_tree)
        tgt_params = _read_params(tgt_tree)
        src_map = {name: (lo, hi, neu) for name, lo, hi, neu in src_params}
        tgt_map = {name: (lo, hi, neu) for name, lo, hi, neu in tgt_params}

        self.names: Tuple[str, ...] = tuple(param_names) if param_names is not None else tuple(n for n, _, _, _ in src_params)
        self.src_min = np.array([src_map[n][0] for n in self.names], dtype=np.float64)
        self.src_max = np.array([src_map[n][1] for n in self.names], dtype=np.float64)
        self.tgt_min = np.array([tgt_map[n][0] for n in self.names], dtype=np.float64)
        self.tgt_max = np.array([tgt_map[n][1] for n in self.names], dtype=np.float64)
        # Match M10/r21 geometry_p2 extended tongue tip/blade forward range (7.5 / 6.5)
        for ext_name, ext_hi in (("TTX", 7.5), ("TBX", 6.5)):
            if ext_name in self.names:
                ei = self.names.index(ext_name)
                self.src_max[ei] = max(self.src_max[ei], ext_hi)
                self.tgt_max[ei] = max(self.tgt_max[ei], ext_hi)
        self.span_ratio = np.maximum(self.tgt_max - self.tgt_min, 1e-6) / np.maximum(self.src_max - self.src_min, 1e-6)

        src_shapes = _read_shapes(src_tree)
        tgt_shapes = _read_shapes(tgt_tree)
        self.keys: List[str] = sorted(src_shapes.keys() & tgt_shapes.keys())
        if not self.keys:
            raise ValueError("Source and target speaker files share no vocal tract landmark shapes")
        self.source = np.array([[src_shapes[k][n] for n in self.names] for k in self.keys], dtype=np.float64)
        self.target = np.array([[tgt_shapes[k][n] for n in self.names] for k in self.keys], dtype=np.float64)

    def apply(self, frame: np.ndarray, symbol: Optional[str] = None) -> np.ndarray:
        f = np.asarray(frame, dtype=np.float64).reshape(-1)
        if f.shape[0] != len(self.names):
            raise ValueError(f"Expected {len(self.names)} tract dims, got {f.shape[0]}")
        if symbol and symbol in self.keys:
            idx = self.keys.index(symbol)
        else:
            diff = (self.source - f) / np.maximum(self.src_max - self.src_min, 1e-6)
            if "TRX" in self.names and "TRY" in self.names:
                diff[:, self.names.index("TRX")] = 0.0
                diff[:, self.names.index("TRY")] = 0.0
            idx = int(np.argmin(np.linalg.norm(diff, axis=1)))
        mapped = self.target[idx] + (f - self.source[idx]) * self.span_ratio
        return np.clip(mapped, self.tgt_min, self.tgt_max).astype(np.float64)

    def apply_trajectory(self, frames: np.ndarray, symbols: Optional[Sequence[Optional[str]]] = None) -> np.ndarray:
        arr = np.asarray(frames, dtype=np.float64)
        out = np.empty_like(arr)
        for t in range(arr.shape[0]):
            sym = symbols[t] if symbols is not None else None
            out[t] = self.apply(arr[t], symbol=sym)
        return out


def verify_speaker_xml_with_vtl(
    speaker_xml_path: Path,
    *,
    native_dir: Path = NATIVE_DIR,
    vowels: Sequence[str] = ("i", "a", "u"),
) -> Dict[str, Any]:
    """Load `speaker_xml_path` in an isolated VTL 2.4 DLL instance and verify formants & audio synthesis."""
    vtl_root = str(REPO_ROOT / "engine" / "vtl_native")
    if vtl_root not in sys.path:
        sys.path.insert(0, vtl_root)
    from phonetic_core.vocal_tract.native_resources import resolve_libraries

    dll_src, _, _ = resolve_libraries(Path(native_dir))

    tmpdir = tempfile.TemporaryDirectory(prefix="vtl-nonuniform-", ignore_cleanup_errors=True)
    handle = None
    lib = None
    initialized = False
    try:
        dll_copy = Path(tmpdir.name) / dll_src.name
        shutil.copy2(dll_src, dll_copy)
        lib = C.CDLL(str(dll_copy))
        handle = lib._handle

        D = C.POINTER(C.c_double)
        I = C.POINTER(C.c_int)
        lib.vtlInitialize.argtypes, lib.vtlInitialize.restype = [C.c_char_p], C.c_int
        lib.vtlClose.argtypes, lib.vtlClose.restype = [], C.c_int
        lib.vtlGetConstants.argtypes, lib.vtlGetConstants.restype = [I, I, I, I], C.c_int
        lib.vtlGetGlottisParamInfo.argtypes, lib.vtlGetGlottisParamInfo.restype = [C.c_char_p, D, D, D], C.c_int
        lib.vtlGetTractParams.argtypes, lib.vtlGetTractParams.restype = [C.c_char_p, D], C.c_int
        lib.vtlTractToTube.argtypes, lib.vtlTractToTube.restype = [D, D, D, I, D, D, D], C.c_int
        lib.vtlGetTransferFunction.argtypes, lib.vtlGetTransferFunction.restype = [D, C.c_int, D, D], C.c_int
        lib.vtlResetTractSynthesis.argtypes, lib.vtlResetTractSynthesis.restype = [], C.c_int
        lib.vtlSynthesisAddTube.argtypes, lib.vtlSynthesisAddTube.restype = [
            C.c_int, D, D, D, I, C.c_double, C.c_double, C.c_double, D,
        ], C.c_int

        def _cstr(s: str) -> bytes:
            if sys.platform == "win32":
                try:
                    return s.encode("mbcs")
                except UnicodeEncodeError:
                    return s.encode("utf-8")
            return s.encode("utf-8")

        rc = lib.vtlInitialize(_cstr(str(speaker_xml_path)))
        if rc != 0:
            raise RuntimeError(f"vtlInitialize failed with error {rc}")
        initialized = True

        sr_c, n_sec_c, n_tr_c, n_gl_c = C.c_int(), C.c_int(), C.c_int(), C.c_int()
        rc = lib.vtlGetConstants(C.byref(sr_c), C.byref(n_sec_c), C.byref(n_tr_c), C.byref(n_gl_c))
        if rc != 0:
            raise RuntimeError(f"vtlGetConstants failed with error {rc}")
        sr = int(sr_c.value)
        n_sec = int(n_sec_c.value)
        n_tr = int(n_tr_c.value)
        n_gl = int(n_gl_c.value)

        g_names_buf = C.create_string_buffer(128 * n_gl)
        g_min = np.zeros(n_gl, dtype=np.float64)
        g_max = np.zeros(n_gl, dtype=np.float64)
        g_neu = np.zeros(n_gl, dtype=np.float64)
        rc = lib.vtlGetGlottisParamInfo(
            g_names_buf, g_min.ctypes.data_as(D), g_max.ctypes.data_as(D), g_neu.ctypes.data_as(D),
        )
        if rc != 0:
            raise RuntimeError(f"vtlGetGlottisParamInfo failed with error {rc}")

        n_bins = 4096
        mag = np.zeros(n_bins, dtype=np.float64)
        phase = np.zeros(n_bins, dtype=np.float64)
        freqs = np.arange(n_bins, dtype=np.float64) * (sr / float(n_bins))

        vowel_formants: Dict[str, List[float]] = {}
        vowel_lengths_cm: Dict[str, float] = {}
        a_tube_tuple = None

        for v in vowels:
            tp = np.zeros(n_tr, dtype=np.float64)
            rc = lib.vtlGetTractParams(v.encode("utf-8"), tp.ctypes.data_as(D))
            if rc != 0:
                raise RuntimeError(f"vtlGetTractParams({v!r}) failed with error {rc}")

            t_len = np.zeros(n_sec, dtype=np.float64)
            t_area = np.zeros(n_sec, dtype=np.float64)
            t_art = np.zeros(n_sec, dtype=np.int32)
            inc_c, tip_c, vel_c = C.c_double(0.0), C.c_double(0.0), C.c_double(0.0)
            rc = lib.vtlTractToTube(
                tp.ctypes.data_as(D),
                t_len.ctypes.data_as(D),
                t_area.ctypes.data_as(D),
                t_art.ctypes.data_as(I),
                C.byref(inc_c),
                C.byref(tip_c),
                C.byref(vel_c),
            )
            if rc != 0:
                raise RuntimeError(f"vtlTractToTube({v!r}) failed with error {rc}")
            extras = (float(inc_c.value), float(tip_c.value), float(vel_c.value))
            vowel_lengths_cm[v] = round(float(np.sum(t_len)), 3)
            if v == "a":
                a_tube_tuple = (t_len.copy(), t_area.copy(), t_art.copy(), extras)

            rc = lib.vtlGetTransferFunction(
                tp.ctypes.data_as(D),
                n_bins,
                mag.ctypes.data_as(D),
                phase.ctypes.data_as(D),
            )
            if rc != 0:
                raise RuntimeError(f"vtlGetTransferFunction({v!r}) failed with error {rc}")
            if not np.all(np.isfinite(mag)):
                raise RuntimeError(f"Non-finite transfer magnitude on vowel {v!r}")
            db = 20.0 * np.log10(np.maximum(mag, 1e-10))
            peaks = find_peaks(db[: n_bins // 2], prominence=3.0, distance=8)[0]
            valid_f = [float(freqs[p]) for p in peaks if 140.0 <= freqs[p] <= 5500.0]
            if len(valid_f) < 3:
                raise RuntimeError(f"Fewer than 3 formants detected on vowel {v!r}: {valid_f}")
            vowel_formants[v] = [round(x, 1) for x in valid_f[:3]]

        triangle_bark2 = None
        if all(k in vowel_formants for k in ("i", "a", "u")):
            def _bark(hz: float) -> float:
                return 26.81 * hz / (1960.0 + hz) - 0.53
            pts = {k: (_bark(vowel_formants[k][0]), _bark(vowel_formants[k][1])) for k in ("i", "a", "u")}
            x1, y1 = pts["i"]
            x2, y2 = pts["a"]
            x3, y3 = pts["u"]
            triangle_bark2 = round(0.5 * abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)), 4)

        tree = ET.parse(speaker_xml_path)
        vf_node = tree.find(".//vocal_tract_model/anatomy/vocal_folds")
        f0_hz = float(vf_node.get("default_f0", "120.0")) if vf_node is not None else 120.0
        g_vec = g_neu.copy()
        g_names = g_names_buf.value.decode().split()
        if "f0" in g_names:
            g_vec[g_names.index("f0")] = f0_hz
        elif len(g_vec) > 0:
            g_vec[0] = f0_hz
        if "pressure" in g_names:
            g_vec[g_names.index("pressure")] = 8000.0
        elif len(g_vec) > 1:
            g_vec[1] = 8000.0

        assert a_tube_tuple is not None
        t_len, t_area, t_art, extras = a_tube_tuple
        rc = lib.vtlResetTractSynthesis()
        if rc != 0:
            raise RuntimeError(f"vtlResetTractSynthesis failed: {rc}")
        hop = 240  # 5 ms @ 48 kHz
        pcm_chunks = []
        buf = np.zeros(hop, dtype=np.float64)
        zero_buf = np.zeros(1, dtype=np.float64)
        rc = lib.vtlSynthesisAddTube(
            0, zero_buf.ctypes.data_as(D),
            t_len.ctypes.data_as(D), t_area.ctypes.data_as(D), t_art.ctypes.data_as(I),
            C.c_double(extras[0]), C.c_double(extras[1]), C.c_double(extras[2]),
            g_vec.ctypes.data_as(D),
        )
        if rc != 0:
            raise RuntimeError(f"vtlSynthesisAddTube preroll failed: {rc}")
        for _ in range(24):
            rc = lib.vtlSynthesisAddTube(
                hop,
                buf.ctypes.data_as(D),
                t_len.ctypes.data_as(D),
                t_area.ctypes.data_as(D),
                t_art.ctypes.data_as(I),
                C.c_double(extras[0]),
                C.c_double(extras[1]),
                C.c_double(extras[2]),
                g_vec.ctypes.data_as(D),
            )
            if rc != 0:
                raise RuntimeError(f"vtlSynthesisAddTube failed: {rc}")
            pcm_chunks.append(buf.copy())
        pcm = np.concatenate(pcm_chunks)
        if not np.all(np.isfinite(pcm)):
            raise RuntimeError("Non-finite VTL PCM samples")
        rms = float(np.sqrt(np.mean(pcm * pcm)))

        return {
            "ok": True,
            "default_f0_hz": round(f0_hz, 2),
            "vowel_formants_hz": vowel_formants,
            "vowel_lengths_cm": vowel_lengths_cm,
            "triangle_bark2": triangle_bark2,
            "audio_rms": round(rms, 6),
        }
    finally:
        if initialized and lib is not None:
            try:
                lib.vtlClose()
            except Exception:
                pass
        if handle is not None:
            try:
                unload = _ctypes.FreeLibrary if sys.platform == "win32" else _ctypes.dlclose
                unload(handle)
            except Exception:
                pass
        tmpdir.cleanup()
