"""Generate Step D2_v22 F2b (Core 2.2): Zero-Fortis 3-Way Voicing + Aspiration Counterfactual Triads.

Outputs under ${VOXFIGURA_DATA_ROOT}/shards_m33_counterfactual_v22\\ (or
experiments/m33_v2/outputs/smoke_core22_d2/ under `--smoke`):
  - Family 7 (`stop_3way_aspiration_v22`): minimal-contrast triads `[b/d/ɡ, p/t/k, pʰ/tʰ/kʰ]`
    across all 3 places (labial, alveolar, velar), 4 vowels `{a, i, u, o}`, and both
    contexts (`75% VCV` + `25% #CV`), with 0 Korean `U+0348` symbols (`DP == 0.0`,
    `is_fortis_spillover == False`).
  - Within each triad, all 3 members share bit-for-bit identical 20D vocal tract trajectories
    (`max_tract20_nontarget_diff == 0.0`), 3-DOF non-uniform anatomy, and 50 Hz-aligned boundaries.
  - Self-contained native VTL 2.4 + AVX2 DLL harness: NEVER imports `verify_m33_native`,
    `generate_m33_nonuniform_anatomy`, or `generate_m33_counterfactual_pairs`.
"""
from __future__ import annotations

import _ctypes
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as C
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
import tempfile
import time
from typing import Any
from uuid import uuid4
import xml.etree.ElementTree as ET

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
for p_str in (str(ROOT), str(ENGINE_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from m33_contract import (  # noqa: E402
    M33_INDEX as IDX,
    M33_MAX,
    M33_MIN,
    M33_NAMES,
    M33_NEUTRAL,
    M33_TO_VTL19,
    VTL19_TO_M33_IDX,
)
from m33_qta_baseline import (  # noqa: E402
    M33_CLOSURE_TAU_SEC,
    M33_EXTRA_ANTICIPATION_SEC,
    M33_TAU_SEC,
    _run_grouped_qta_200hz,
    qta_3rd_order_1d,
)
from vox2align_m33_vocab import SIL_ID, normalize_ipa_to_id  # noqa: E402
from vtl_nonuniform_anatomy import (  # noqa: E402
    NATIVE_DIR,
    NonUniformAnatomicalTransfer,
    NonUniformAnatomySpec,
    build_nonuniform_speaker_xml,
    sample_nonuniform_anatomy,
)

if "verify_m33_native" in sys.modules:
    raise RuntimeError("verify_m33_native must NEVER be imported by build_d2_v22_f2b.py")

DLL_PATH = ROOT / "outputs" / "native_m33_avx2" / "VocalTractLabM33.dll"
if not DLL_PATH.is_file():
    DLL_PATH = ROOT / "outputs" / "native_m33" / "VocalTractLabM33.dll"

STATE_BANK_PATH = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "states" / "states_jd2_r21.npz"
JD2_SPEAKER_XML = NATIVE_DIR / "JD2.speaker"
OUT_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/shards_m33_counterfactual_v22")
SMOKE_OUT = ROOT / "outputs" / "smoke_core22_d2"

SR_48K = 48000
SR_16K = 16000
HOP_16K = 320
CONTROL_HZ_200 = 200
STEP_200HZ_SAMPLES = SR_48K // CONTROL_HZ_200  # 240
PREROLL_200HZ = 16  # 80 ms @ 200 Hz
FRAMES_50 = 100
N_200 = 400
SEED_BASE = 20261222
FAMILY_ID_F2B = 7

_CLOSURE_HANN_K = np.array([0.04, 0.12, 0.20, 0.28, 0.20, 0.12, 0.04], dtype=np.float64)
_VTL19_NAMES = (
    "HX", "HY", "JX", "JA", "LP", "LD", "VS", "VO",
    "TCX", "TCY", "TTX", "TTY", "TBX", "TBY",
    "TRX", "TRY", "TS1", "TS2", "TS3",
)

# Zero-fortis strict symbol whitelist (NO U+0348 permitted)
REQUIRED_SYMS = ("a", "i", "u", "o", "b", "p", "pʰ", "d", "t", "tʰ", "ɡ", "k", "kʰ")
assert all("\u0348" not in s for s in REQUIRED_SYMS), "U+0348 strictly forbidden in F2b!"
SYM_TO_ID: dict[str, int] = {}
for _s in REQUIRED_SYMS:
    _id = normalize_ipa_to_id(_s)
    if _id is None:
        raise RuntimeError(f"Missing required F2b IPA symbol in ALIGN_M33_VOCAB: {_s}")
    SYM_TO_ID[_s] = int(_id)
SYM_TO_ID["sil"] = int(SIL_ID)

PLACES: tuple[tuple[str, str, str, str], ...] = (
    ("labial", "b", "p", "pʰ"),
    ("alveolar", "d", "t", "tʰ"),
    ("velar", "ɡ", "k", "kʰ"),
)
VOWELS = ("a", "i", "u", "o")
VOWEL_PROBS = (0.50, 0.17, 0.17, 0.16)

D = C.POINTER(C.c_double)
I = C.POINTER(C.c_int)


def _dp(a: np.ndarray):
    return np.ascontiguousarray(a).ctypes.data_as(D)


def _ip(a: np.ndarray):
    return np.ascontiguousarray(a).ctypes.data_as(I)


def _encode_cpath(p: Path) -> bytes:
    s = str(p)
    if sys.platform == "win32":
        try:
            return s.encode("mbcs")
        except UnicodeEncodeError:
            return s.encode("utf-8")
    return s.encode("utf-8")


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                if attempt == 7:
                    raise
                time.sleep(0.05)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _silence_native_worker_stdout() -> None:
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        if devnull_fd != 1:
            os.dup2(devnull_fd, 1)
        if os.name == "nt":
            import msvcrt
            C.windll.kernel32.SetStdHandle(-11, msvcrt.get_osfhandle(1))
        if devnull_fd not in (0, 1, 2):
            os.close(devnull_fd)
    except OSError:
        pass


def _read_speaker_posterior_and_palate(root: ET.Element) -> tuple[dict[str, float], float, float]:
    anat = root.find("vocal_tract_model/anatomy")
    if anat is None:
        raise RuntimeError("Missing anatomy element in speaker XML")
    pharynx = anat.find("pharynx")
    tbody = anat.find("tongue/body")
    assert pharynx is not None and tbody is not None
    angle = math.radians(float(pharynx.get("rotation_angle_deg")))
    posterior = {
        "x": float(pharynx.get("fulcrum_x")),
        "y": float(pharynx.get("fulcrum_y")),
        "slope": float(math.cos(angle) / math.sin(angle)),
        "rx": float(tbody.get("radius_x")),
        "ry": float(tbody.get("radius_y")),
    }
    p_heights, p_angles = [], []
    palate = anat.find("palate")
    if palate is not None:
        for rib in list(palate):
            h = rib.get("palate_height")
            a = rib.get("palate_angle_deg")
            if h is not None and float(h) > 0.05:
                p_heights.append(float(h))
            if a is not None and float(a) > 5.0:
                p_angles.append(float(a))
    pal_h = float(np.mean(p_heights)) if p_heights else 1.10
    pal_a = float(np.mean(p_angles)) if p_angles else 46.1
    return posterior, pal_h, pal_a


def _clamp_posterior_wall_m33_19(
    m33_19: np.ndarray,
    wall: dict[str, float],
    lo19: np.ndarray,
    hi19: np.ndarray,
) -> np.ndarray:
    arr = np.clip(np.asarray(m33_19, dtype=np.float64), lo19, hi19)
    wx, wy, slope = wall["x"], wall["y"], wall["slope"]
    hypot_r = math.hypot(wall["rx"], slope * wall["ry"])
    tan_x = wx + (arr[..., IDX["TCY"]] - wy) * slope + hypot_r
    arr[..., IDX["TCX"]] = np.maximum(arr[..., IDX["TCX"]], tan_x)
    tr_b = wx + (arr[..., IDX["TRY"]] - wy) * slope
    arr[..., IDX["TRX"]] = np.maximum(arr[..., IDX["TRX"]], tr_b)
    return np.clip(arr, lo19, hi19)


def _restore_oral_stop_velic_seal(vo_col: np.ndarray, oral_stop_200: np.ndarray, vo_closed: float) -> np.ndarray:
    out = vo_col.copy()
    if not np.any(oral_stop_200):
        return out
    out[oral_stop_200] = vo_closed
    n = len(out)
    edges_on = np.flatnonzero(oral_stop_200[1:] & (~oral_stop_200[:-1])) + 1
    edges_off = np.flatnonzero((~oral_stop_200[1:]) & oral_stop_200[:-1]) + 1
    for e_on in edges_on:
        for k in range(1, 6):
            idx = e_on - k
            if idx >= 0 and not oral_stop_200[idx]:
                alpha = 0.5 * (1.0 - math.cos(math.pi * k / 6.0))
                out[idx] = (1.0 - alpha) * vo_closed + alpha * out[idx]
    for e_off in edges_off:
        for k in range(5):
            idx = e_off + k
            if idx < n and not oral_stop_200[idx]:
                alpha = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / 6.0))
                out[idx] = (1.0 - alpha) * vo_closed + alpha * out[idx]
    return out


def smooth_xu_yi_qta_200hz(
    raw_200: np.ndarray,
    is_closure_200: np.ndarray,
    oral_stop_200: np.ndarray,
    f0_200: np.ndarray,
    *,
    lo_vec: np.ndarray = M33_MIN,
    hi_vec: np.ndarray = M33_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(raw_200, dtype=np.float64)
    out200 = _run_grouped_qta_200hz(arr, M33_TAU_SEC, M33_EXTRA_ANTICIPATION_SEC)
    if np.any(is_closure_200):
        out200_fast = _run_grouped_qta_200hz(arr, M33_CLOSURE_TAU_SEC, M33_EXTRA_ANTICIPATION_SEC)
        cl_dil = binary_dilation(is_closure_200, iterations=2).astype(np.float64)
        w_cl = np.convolve(np.pad(cl_dil, (3, 3), mode="edge"), _CLOSURE_HANN_K, mode="valid")
        w_cl = np.clip(w_cl, 0.0, 1.0)[:, None]
        out200 = (1.0 - w_cl) * out200 + w_cl * out200_fast
    if np.any(oral_stop_200):
        out200[:, IDX["VO"]] = _restore_oral_stop_velic_seal(out200[:, IDX["VO"]], oral_stop_200, float(lo_vec[IDX["VO"]]))
    np.clip(out200, lo_vec, hi_vec, out=out200)

    lf0 = np.log(np.maximum(np.asarray(f0_200, dtype=np.float64), 20.0))
    shift = int(round(2.5 * 0.016 / 0.005))
    lf0_s = np.concatenate([lf0[shift:], np.full(shift, lf0[-1], dtype=np.float64)]) if 0 < shift < len(lf0) else lf0
    f0_sm = np.exp(qta_3rd_order_1d(lf0_s, 0.005, 0.016))
    return out200, np.clip(f0_sm, 44.0, 580.0)


def _load_jd2_xml_shapes() -> dict[str, np.ndarray]:
    tree = ET.parse(JD2_SPEAKER_XML)
    out: dict[str, np.ndarray] = {}
    for sh in tree.getroot().findall(".//shape"):
        name = sh.get("name")
        if not name:
            continue
        pm = {p.get("name"): float(p.get("value")) for p in sh.findall("param")}
        if all(nm in pm for nm in _VTL19_NAMES):
            v19 = np.array([pm[nm] for nm in _VTL19_NAMES], dtype=np.float64)
            out[name] = np.clip(v19[VTL19_TO_M33_IDX], M33_MIN[:19], M33_MAX[:19])
    return out


class CanonicalJD2StateBank:
    """Read-only JD2 R21 state lookup producing canonical M33 19-dim closures."""

    def __init__(self) -> None:
        if not STATE_BANK_PATH.is_file():
            raise FileNotFoundError(f"Missing read-only state bank: {STATE_BANK_PATH}")
        with np.load(STATE_BANK_PATH, allow_pickle=False) as d:
            closures = np.asarray(d["closures"], dtype=np.float64)

        jd2_tree = ET.parse(JD2_SPEAKER_XML)
        self.jd2_posterior, _, _ = _read_speaker_posterior_and_palate(jd2_tree.getroot())

        tmpdir = tempfile.TemporaryDirectory(prefix="vtl_f2b_bank_", ignore_cleanup_errors=True)
        geom = None
        opened = False
        try:
            geom_copy = Path(tmpdir.name) / "geometry_p2.dll"
            shutil.copy2(NATIVE_DIR / "geometry_p2.dll", geom_copy)
            geom = C.CDLL(str(geom_copy))
            geom.p0_open.argtypes, geom.p0_open.restype = [C.c_char_p], C.c_int
            geom.p0_close.argtypes, geom.p0_close.restype = [], None
            geom.p5_sections.argtypes, geom.p5_sections.restype = [C.c_int], C.c_int
            geom.p3_manual_root.argtypes, geom.p3_manual_root.restype = [C.c_int], C.c_int
            geom.p4_larynx.argtypes, geom.p4_larynx.restype = [C.c_double], C.c_int
            geom.p8_tongue_shape.argtypes, geom.p8_tongue_shape.restype = [C.c_double, C.c_double], C.c_int
            geom.p10_lip_shape.argtypes, geom.p10_lip_shape.restype = [C.c_double] * 4, C.c_int
            geom.p2_update.argtypes, geom.p2_update.restype = [D, C.c_double, D], C.c_int
            geom.p2_tube.argtypes, geom.p2_tube.restype = [D, D, I, D], C.c_int

            jd2_xml = Path(tmpdir.name) / "JD2.speaker"
            shutil.copy2(JD2_SPEAKER_XML, jd2_xml)
            if geom.p0_open(_encode_cpath(jd2_xml)) != 0:
                raise RuntimeError("Failed to open JD2.speaker in CanonicalJD2StateBank")
            opened = True
            geom.p5_sections(65)
            geom.p3_manual_root(0)
            geom.p8_tongue_shape(0.0, 0.0)
            geom.p10_lip_shape(0.0, 0.0, 0.0, 0.0)
            geom.p4_larynx(0.0)

            out19 = np.empty((len(closures), 19), dtype=np.float64)
            limited = np.empty(19, dtype=np.float64)
            lengths = np.empty(50, dtype=np.float64)
            areas = np.empty(50, dtype=np.float64)
            arts = np.empty(50, dtype=np.int32)
            extras = np.empty(3, dtype=np.float64)
            jd2_tight = np.zeros(len(closures), dtype=bool)

            for idx in range(len(closures)):
                t19 = np.zeros(19, dtype=np.float64)
                t19[M33_TO_VTL19[:17]] = closures[idx]
                if geom.p2_update(_dp(t19), 1.0, _dp(limited)) != 0:
                    raise RuntimeError(f"p2_update failed resolving closures[{idx}]")
                out19[idx] = limited[VTL19_TO_M33_IDX]
                if geom.p2_tube(_dp(lengths), _dp(areas), _ip(arts), _dp(extras)) == 0:
                    if float(np.min(areas[18:])) <= 0.025:
                        jd2_tight[idx] = True

            self.resolved_m33_19 = {"closures": out19}
            self.jd2_tight_closure_mask = jd2_tight
        finally:
            if opened and geom is not None:
                try:
                    geom.p0_close()
                except Exception:
                    pass
            if geom is not None:
                try:
                    _ctypes.FreeLibrary(geom._handle)
                except Exception:
                    pass
            tmpdir.cleanup()


class NonUniformM33Synth:
    """Worker-owned reusable VTL2.4 + AVX2 VocalTractLabM33 + canonical JD2 geometry harness."""

    def __init__(self, dll_path: Path = DLL_PATH, section_count: int = 65) -> None:
        if not dll_path.is_file():
            raise FileNotFoundError(f"Missing AVX2 M33 DLL: {dll_path}")
        self.section_count = int(section_count)
        self._tmp = tempfile.TemporaryDirectory(prefix="vtl_f2b_w_", ignore_cleanup_errors=True)
        tdir = Path(self._tmp.name)

        geom_copy = tdir / "geometry_p2.dll"
        jd2_geom_copy = tdir / "geometry_p2_jd2.dll"
        m33_copy = tdir / "VocalTractLabM33.dll"
        shutil.copy2(NATIVE_DIR / "geometry_p2.dll", geom_copy)
        shutil.copy2(NATIVE_DIR / "geometry_p2.dll", jd2_geom_copy)
        shutil.copy2(dll_path, m33_copy)

        self.geom = C.CDLL(str(geom_copy))
        self.jd2_geom = C.CDLL(str(jd2_geom_copy))
        self.lib = C.CDLL(str(m33_copy))
        self._bind_geom_apis(self.geom)
        self._bind_geom_apis(self.jd2_geom)
        self._bind_vtl_apis()

        jd2_copy_xml = tdir / "JD2_canon.speaker"
        shutil.copy2(JD2_SPEAKER_XML, jd2_copy_xml)
        if self.jd2_geom.p0_open(_encode_cpath(jd2_copy_xml)) != 0:
            raise RuntimeError("Failed to open canonical JD2 geometry_p2")
        self.jd2_geom_opened = True
        self.jd2_geom.p5_sections(self.section_count)
        self.jd2_geom.p3_manual_root(1)
        self.jd2_geom.p8_tongue_shape(0.0, 0.0)
        self.jd2_geom.p10_lip_shape(0.0, 0.0, 0.0, 0.0)

        self.speaker_opened = False
        self.vtl_opened = False
        self.ntube = 50
        self.vtl_sr = SR_48K
        self.current_spec: NonUniformAnatomySpec | None = None
        self.current_xml_path = tdir / "active.speaker"
        self.transfer: NonUniformAnatomicalTransfer | None = None
        self.tgt_min_vtl19 = np.zeros(19, dtype=np.float64)
        self.tgt_max_vtl19 = np.zeros(19, dtype=np.float64)
        self.tgt_min_m33_19 = np.zeros(19, dtype=np.float64)
        self.tgt_max_m33_19 = np.zeros(19, dtype=np.float64)
        self.posterior: dict[str, float] = {}
        self.vtl19_idx: dict[str, int] = {}
        self.phys_valid_closure_idxs: np.ndarray = np.array([], dtype=np.int64)
        self.neutral_vtl_cm = 16.35
        self.pharynx_len_cm = 7.90
        self.oral_len_cm = 8.45
        self.palate_mean_height_cm = 1.10
        self.palate_mean_angle_deg = 46.1
        self._x65 = np.linspace(0.0, 1.0, 65)
        self._x50 = np.linspace(0.0, 1.0, 50)

    def _bind_geom_apis(self, g) -> None:
        for name, args, rt in (
            ("p0_open", [C.c_char_p], C.c_int),
            ("p0_close", [], None),
            ("p5_sections", [C.c_int], C.c_int),
            ("p3_manual_root", [C.c_int], C.c_int),
            ("p4_larynx", [C.c_double], C.c_int),
            ("p8_tongue_shape", [C.c_double, C.c_double], C.c_int),
            ("p10_lip_shape", [C.c_double] * 4, C.c_int),
            ("p2_update", [D, C.c_double, D], C.c_int),
            ("p2_tube", [D, D, I, D], C.c_int),
        ):
            fn = getattr(g, name)
            fn.argtypes, fn.restype = args, rt

    def _bind_vtl_apis(self) -> None:
        v = self.lib
        for name, args, rt in (
            ("vtlInitialize", [C.c_char_p], C.c_int),
            ("vtlClose", [], C.c_int),
            ("vtlGetConstants", [I, I, I, I], C.c_int),
            ("vtlResetTractSynthesis", [], C.c_int),
            ("vtlSynthesisAddTube", [C.c_int, D, D, D, I, C.c_double, C.c_double, C.c_double, D], C.c_int),
            ("vtlSetM33SourceControls", [C.c_double, C.c_double, C.c_double, C.c_double, C.c_uint, C.c_int], C.c_int),
        ):
            fn = getattr(v, name)
            fn.argtypes, fn.restype = args, rt
        if hasattr(v, "vtlSynthesizeM33Batch"):
            v.vtlSynthesizeM33Batch.argtypes = [C.c_int, C.c_int, C.c_int, D, D, D, I, D, D, D, C.c_uint]
            v.vtlSynthesizeM33Batch.restype = C.c_int
            self.has_batch_api = True
        else:
            self.has_batch_api = False

    def close_active_speaker(self) -> None:
        if self.speaker_opened:
            try:
                self.geom.p0_close()
            except Exception:
                pass
            self.speaker_opened = False
        if self.vtl_opened:
            try:
                self.lib.vtlClose()
            except Exception:
                pass
            self.vtl_opened = False

    def close(self) -> None:
        self.close_active_speaker()
        if getattr(self, "jd2_geom_opened", False):
            try:
                self.jd2_geom.p0_close()
            except Exception:
                pass
            self.jd2_geom_opened = False
        for mod in (self.geom, self.jd2_geom, self.lib):
            try:
                _ctypes.FreeLibrary(mod._handle)
            except Exception:
                pass
        try:
            self._tmp.cleanup()
        except Exception:
            pass

    def validated_vtl19(self, tract19_vtl: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(tract19_vtl, dtype=np.float64), self.tgt_min_vtl19, self.tgt_max_vtl19)
        wall = self.posterior
        back_y = lambda y: wall["x"] + (y - wall["y"]) * wall["slope"]
        cx, cy = self.vtl19_idx["TCX"], self.vtl19_idx["TCY"]
        rx, ry = self.vtl19_idx["TRX"], self.vtl19_idx["TRY"]
        tangent = back_y(p[cy]) + math.hypot(wall["rx"], wall["slope"] * wall["ry"])
        if p[cx] < tangent:
            p[cx] = tangent
        rb = back_y(p[ry])
        if p[rx] < rb:
            p[rx] = rb
        return np.clip(p, self.tgt_min_vtl19, self.tgt_max_vtl19)

    def prepare_tube(self, tract19_vtl: np.ndarray, larynx_height: float) -> dict[str, np.ndarray]:
        p = self.validated_vtl19(tract19_vtl)
        lh = float(np.clip(larynx_height, -1.0, 1.0))
        if self.geom.p4_larynx(lh) != 0:
            raise RuntimeError("p4_larynx failed")
        limited = np.empty(19, dtype=np.float64)
        if self.geom.p2_update(_dp(p), 1.0, _dp(limited)) != 0:
            raise RuntimeError("p2_update failed")
        lengths = np.empty(self.ntube, dtype=np.float64)
        areas = np.empty(self.ntube, dtype=np.float64)
        arts = np.empty(self.ntube, dtype=np.int32)
        extras = np.empty(3, dtype=np.float64)
        if self.geom.p2_tube(_dp(lengths), _dp(areas), _ip(arts), _dp(extras)) != 0:
            raise RuntimeError("p2_tube failed")
        return {"lengths": lengths, "areas": areas, "articulators": arts, "extras": extras}

    def compute_canonical_jd2_areas65(self, canon_200: np.ndarray) -> np.ndarray:
        n50 = len(canon_200) // 4
        out65 = np.empty((n50, 65), dtype=np.float32)
        lengths = np.empty(50, dtype=np.float64)
        areas = np.empty(50, dtype=np.float64)
        arts = np.empty(50, dtype=np.int32)
        extras = np.empty(3, dtype=np.float64)
        limited = np.empty(19, dtype=np.float64)
        prev_t20: np.ndarray | None = None
        prev_ar65: np.ndarray | None = None
        for k50 in range(n50):
            cur_t20 = canon_200[k50 * 4 + 2, :20]
            if prev_t20 is not None and float(np.max(np.abs(cur_t20 - prev_t20))) < 1e-4:
                out65[k50] = prev_ar65  # type: ignore[assignment]
                continue
            p_vtl = np.clip(cur_t20[M33_TO_VTL19], M33_MIN[:19][M33_TO_VTL19], M33_MAX[:19][M33_TO_VTL19])
            if self.jd2_geom.p4_larynx(float(np.clip(cur_t20[19], -1.0, 1.0))) != 0:
                raise RuntimeError("jd2_geom p4_larynx failed")
            if self.jd2_geom.p2_update(_dp(p_vtl), 1.0, _dp(limited)) != 0:
                raise RuntimeError("jd2_geom p2_update failed")
            if self.jd2_geom.p2_tube(_dp(lengths), _dp(areas), _ip(arts), _dp(extras)) != 0:
                raise RuntimeError("jd2_geom p2_tube failed")
            ar65 = np.interp(self._x65, self._x50, np.maximum(0.0, areas)).astype(np.float32)
            out65[k50] = ar65
            prev_t20 = cur_t20
            prev_ar65 = ar65
        return out65

    def load_speaker(self, spec: NonUniformAnatomySpec, bank: CanonicalJD2StateBank) -> None:
        self.close_active_speaker()
        build_nonuniform_speaker_xml(spec, self.current_xml_path, select_g2019=True, manual_root=True, xml_declaration=False)
        self.current_spec = spec

        enc_path = _encode_cpath(self.current_xml_path)
        if self.geom.p0_open(enc_path) != 0:
            raise RuntimeError(f"p0_open failed for {spec}")
        self.speaker_opened = True
        self.geom.p5_sections(self.section_count)
        self.geom.p3_manual_root(1)
        self.geom.p8_tongue_shape(0.0, 0.0)
        self.geom.p10_lip_shape(0.0, 0.0, 0.0, 0.0)

        if self.lib.vtlInitialize(enc_path) != 0:
            raise RuntimeError(f"vtlInitialize failed for {spec}")
        self.vtl_opened = True

        sr_c, nsec_c, ntr_c, ngl_c = C.c_int(), C.c_int(), C.c_int(), C.c_int()
        if self.lib.vtlGetConstants(C.byref(sr_c), C.byref(nsec_c), C.byref(ntr_c), C.byref(ngl_c)) != 0:
            raise RuntimeError("vtlGetConstants failed")
        self.vtl_sr = int(sr_c.value)
        self.ntube = int(nsec_c.value)
        assert int(ntr_c.value) == 19

        sp_root = ET.parse(self.current_xml_path).getroot()
        self.posterior, self.palate_mean_height_cm, self.palate_mean_angle_deg = _read_speaker_posterior_and_palate(sp_root)

        self.transfer = NonUniformAnatomicalTransfer(JD2_SPEAKER_XML, self.current_xml_path)
        self.tgt_min_vtl19 = self.transfer.tgt_min.copy()
        self.tgt_max_vtl19 = self.transfer.tgt_max.copy()
        self.tgt_min_m33_19 = self.tgt_min_vtl19[VTL19_TO_M33_IDX]
        self.tgt_max_m33_19 = self.tgt_max_vtl19[VTL19_TO_M33_IDX]
        self.vtl19_idx = {n: i for i, n in enumerate(self.transfer.names)}

        neu_vtl19 = self.transfer.apply(M33_NEUTRAL[:19][M33_TO_VTL19])
        tb_neu = self.prepare_tube(neu_vtl19, 0.0)
        lens = tb_neu["lengths"]
        self.neutral_vtl_cm = float(np.sum(lens))
        self.pharynx_len_cm = float(np.sum(lens[:18]))
        self.oral_len_cm = float(np.sum(lens[18:]))

        cl_m33 = bank.resolved_m33_19["closures"]
        valid_cl = []
        for idx in range(len(cl_m33)):
            if not bool(bank.jd2_tight_closure_mask[idx]):
                continue
            p_vtl = self.transfer.apply(cl_m33[idx][M33_TO_VTL19])
            worst = max(float(np.min(self.prepare_tube(p_vtl, 0.0)["areas"][18:])),
                        float(np.min(self.prepare_tube(p_vtl, -0.6)["areas"][18:])))
            if worst <= 0.025:
                valid_cl.append(idx)
        self.phys_valid_closure_idxs = np.asarray(valid_cl, dtype=np.int64)


def precompute_morphed_tubes_and_render(
    synth: NonUniformM33Synth,
    m33_phys_200: np.ndarray,
    f0_200: np.ndarray,
    is_closure_200: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Compute exact 200 Hz VTL tubes across closures and render via AVX2 vtlSynthesizeM33Batch."""
    n200 = len(m33_phys_200)
    n50 = n200 // 4
    anchor_set = set(range(0, n200, 4))
    anchor_set.add(n200 - 1)
    if np.any(is_closure_200):
        cl_exact = binary_dilation(is_closure_200, iterations=2)
        anchor_set.update(int(i) for i in np.flatnonzero(cl_exact))
    anchors = sorted(anchor_set)

    anchor_tubes: dict[int, dict[str, np.ndarray]] = {}
    prev_t20: np.ndarray | None = None
    prev_tube: dict[str, np.ndarray] | None = None
    for idx in anchors:
        cur_t20 = m33_phys_200[idx, :20]
        if prev_t20 is not None and float(np.max(np.abs(cur_t20 - prev_t20))) < 1e-4:
            anchor_tubes[idx] = prev_tube  # type: ignore[assignment]
        else:
            prev_tube = synth.prepare_tube(cur_t20[M33_TO_VTL19], larynx_height=float(cur_t20[19]))
            prev_t20 = cur_t20
            anchor_tubes[idx] = prev_tube

    ntube = int(synth.ntube)
    total_steps = PREROLL_200HZ + n200
    len_seq = np.empty((total_steps, ntube), dtype=np.float64)
    area_seq = np.empty((total_steps, ntube), dtype=np.float64)
    art_seq = np.empty((total_steps, ntube), dtype=np.int32)
    ext_seq = np.empty((total_steps, 3), dtype=np.float64)

    t0_tb = anchor_tubes[0]
    len_seq[:PREROLL_200HZ] = t0_tb["lengths"]
    area_seq[:PREROLL_200HZ] = t0_tb["areas"]
    art_seq[:PREROLL_200HZ] = t0_tb["articulators"]
    ext_seq[:PREROLL_200HZ] = t0_tb["extras"]

    areas_phys_50 = np.zeros((n50, 65), dtype=np.float16)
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
            len_seq[dst], area_seq[dst], art_seq[dst], ext_seq[dst] = tb["lengths"], tb["areas"], tb["articulators"], tb["extras"]
        elif k == a1:
            tb = anchor_tubes[a1]
            len_seq[dst], area_seq[dst], art_seq[dst], ext_seq[dst] = tb["lengths"], tb["areas"], tb["articulators"], tb["extras"]
        else:
            t0_b, t1_b = anchor_tubes[a0], anchor_tubes[a1]
            if t0_b is t1_b:
                len_seq[dst], area_seq[dst], art_seq[dst], ext_seq[dst] = t0_b["lengths"], t0_b["areas"], t0_b["articulators"], t0_b["extras"]
            else:
                w = (k - a0) / (a1 - a0)
                len_seq[dst] = t0_b["lengths"] * (1.0 - w) + t1_b["lengths"] * w
                area_seq[dst] = t0_b["areas"] * (1.0 - w) + t1_b["areas"] * w
                art_seq[dst] = t0_b["articulators"] if w < 0.5 else t1_b["articulators"]
                ext_seq[dst] = t0_b["extras"] * (1.0 - w) + t1_b["extras"] * w
        if k % 4 == 2 and (k // 4) < n50:
            ar = np.maximum(0.0, area_seq[dst])
            areas_phys_50[k // 4] = (ar if len(ar) == 65 else np.interp(synth._x65, synth._x50, ar)).astype(np.float16)

    worst_cl_mid_area: float | None = None
    if np.any(is_closure_200):
        padded = np.concatenate(([False], is_closure_200, [False]))
        starts = np.flatnonzero(padded[1:] & (~padded[:-1]))
        ends = np.flatnonzero((~padded[1:]) & padded[:-1])
        mids = [(s + e) // 2 for s, e in zip(starts, ends) if (e - s) >= 4]
        if mids:
            worst_cl_mid_area = float(max(float(np.min(area_seq[PREROLL_200HZ + m, 18:])) for m in mids))

    pre_m33 = np.repeat(m33_phys_200[[0]], PREROLL_200HZ, axis=0)
    n_ramp = min(12, PREROLL_200HZ)
    ramp = np.linspace(0.0, 1.0, n_ramp)
    pre_m33[:n_ramp, IDX["PR"]] *= ramp * ramp * (3.0 - 2.0 * ramp)
    pre_f0 = np.full(PREROLL_200HZ, float(f0_200[0]), dtype=np.float64)

    full_m33 = np.concatenate([pre_m33, m33_phys_200], axis=0)
    full_f0 = np.clip(np.concatenate([pre_f0, f0_200], axis=0), 42.0, 585.0)

    # CRITICAL CONTRACT GUARD: M33 PR in Pa [0..1600]; native G2019 boundary expects dPa = Pa * 10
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
    if synth.has_batch_api:
        rc = synth.lib.vtlSynthesizeM33Batch(
            total_steps, STEP_200HZ_SAMPLES, ntube,
            _dp(wav_48k), _dp(len_seq), _dp(area_seq), _ip(art_seq), _dp(ext_seq), _dp(g10_seq), _dp(src_seq), int(seed),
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
                if synth.lib.vtlSynthesisAddTube(0, _dp(dummy), _dp(len_seq[idx]), _dp(area_seq[idx]), _ip(art_seq[idx]), e0, e1, e2, _dp(g10_seq[idx])) != 0:
                    raise RuntimeError("vtlSynthesisAddTube(0) failed")
            s0 = idx * STEP_200HZ_SAMPLES
            if synth.lib.vtlSynthesisAddTube(STEP_200HZ_SAMPLES, _dp(wav_48k[s0 : s0 + STEP_200HZ_SAMPLES]), _dp(len_seq[idx]), _dp(area_seq[idx]), _ip(art_seq[idx]), e0, e1, e2, _dp(g10_seq[idx])) != 0:
                raise RuntimeError(f"vtlSynthesisAddTube failed at {idx}")

    wav_16k = resample_poly(wav_48k, 1, 3).astype(np.float32)
    cut = PREROLL_200HZ * (SR_16K // CONTROL_HZ_200)
    core_16k = wav_16k[cut : cut + n50 * HOP_16K].copy()
    fade = np.linspace(0.0, 1.0, min(160, len(core_16k)), dtype=np.float32)
    core_16k[: len(fade)] *= fade * fade * (3.0 - 2.0 * fade)
    return core_16k, areas_phys_50, worst_cl_mid_area


_W_BANK: CanonicalJD2StateBank | None = None
_W_SYNTH: NonUniformM33Synth | None = None
_W_JD2_SHAPES: dict[str, np.ndarray] | None = None


def _cleanup_worker() -> None:
    global _W_SYNTH
    if _W_SYNTH is not None:
        try:
            _W_SYNTH.close()
        except Exception:
            pass
        _W_SYNTH = None


def _init_worker(bank: CanonicalJD2StateBank, jd2_shapes: dict[str, np.ndarray]) -> None:
    global _W_SYNTH, _W_BANK, _W_JD2_SHAPES
    if "verify_m33_native" in sys.modules:
        raise RuntimeError("verify_m33_native must NEVER be imported in F2b worker")
    _silence_native_worker_stdout()
    _W_BANK = bank
    _W_JD2_SHAPES = jd2_shapes
    _W_SYNTH = NonUniformM33Synth(DLL_PATH, section_count=65)
    atexit.register(_cleanup_worker)


def _sample_profile_for_shard(shard_idx: int, forced_profile: str | None = None) -> tuple[NonUniformAnatomySpec, str, str]:
    mod = shard_idx % 17
    split = "dev" if mod == 5 else "test" if mod == 13 else "train"
    rng = np.random.default_rng([SEED_BASE, shard_idx, 991])
    if forced_profile is not None:
        profile = forced_profile
    else:
        r = float(rng.random())
        if r < 0.40:
            profile = "female"
        elif r < 0.78:
            profile = "male"
        elif r < 0.90:
            profile = "short_pharynx"
        else:
            profile = "continuum"
    return sample_nonuniform_anatomy(rng, profile=profile), profile, split


def _find_coarticulated_closures(
    synth: NonUniformM33Synth,
    jd2_shapes: dict[str, np.ndarray],
) -> dict[tuple[str, str], np.ndarray]:
    """Build vowel-matched `(place, vowel_sym)` canonical JD2 closures tightened <= 0.020 cm^2 on active speaker."""
    assert synth.transfer is not None
    v_poses = {vs: jd2_shapes[vs].copy() for vs in VOWELS}
    for vp in v_poses.values():
        vp[IDX["VO"]] = -0.10

    def _worst_area_and_pos(p_canon: np.ndarray) -> tuple[float, int]:
        p_vtl = synth.transfer.apply(p_canon[M33_TO_VTL19])  # type: ignore[union-attr]
        tb0 = synth.prepare_tube(p_vtl, 0.0)
        tb_lh = synth.prepare_tube(p_vtl, -0.6)
        ar18 = tb0["areas"][18:]
        worst = max(float(np.min(ar18)), float(np.min(tb_lh["areas"][18:])))
        return worst, 18 + int(np.argmin(ar18))

    out: dict[tuple[str, str], np.ndarray] = {}
    shape_prefix = {
        "labial": "ll-labial-closure",
        "alveolar": "tt-alveolar-closure",
        "velar": "tb-velar-closure",
    }
    place_range = {
        "labial": (47, 64),
        "alveolar": (38, 46),
        "velar": (20, 35),
    }

    for place, _, _, _ in PLACES:
        pos_lo, pos_hi = place_range[place]
        for vs in VOWELS:
            ctx = "u" if vs in ("u", "o") else vs
            base_name = f"{shape_prefix[place]}({ctx})"
            p_base = jd2_shapes.get(base_name, jd2_shapes[f"{shape_prefix[place]}(a)"]).copy()
            p_base[IDX["VO"]] = -0.10
            if vs in ("u", "o"):
                p_base[IDX["LP"]] = v_poses[vs][IDX["LP"]]

            if place == "labial":
                sweeps = [("LD", d) for d in (0.0, -0.15, -0.30, -0.45, -0.60, -0.75)]
            elif place == "alveolar":
                sweeps = [(d1, d2) for d1, d2 in ((0.0, 0.0), (0.20, 0.0), (0.35, 0.0), (0.50, 0.0), (0.65, 0.0), (0.80, -0.10), (0.95, -0.15))]
            else:
                sweeps = [
                    (0.0, 0.0, 0.0), (0.2, 0.2, 0.0), (0.4, 0.4, 0.0), (0.6, 0.4, 0.0),
                    (0.8, 0.4, 0.0), (0.4, 0.6, 0.0), (0.8, 0.6, 0.0), (1.0, 0.5, -0.15),
                    (1.2, 0.6, -0.25), (1.4, 0.7, -0.35),
                ]

            best_cand = p_base.copy()
            best_worst = 999.0
            for sw in sweeps:
                cand = p_base.copy()
                if place == "labial":
                    _, dld = sw  # type: ignore[misc]
                    cand[IDX["LD"]] = float(np.clip(cand[IDX["LD"]] + float(dld), M33_MIN[IDX["LD"]], M33_MAX[IDX["LD"]]))
                elif place == "alveolar":
                    dtty, dttx = sw  # type: ignore[misc]
                    cand[IDX["TTY"]] = float(np.clip(cand[IDX["TTY"]] + float(dtty), M33_MIN[IDX["TTY"]], M33_MAX[IDX["TTY"]]))
                    cand[IDX["TTX"]] = float(np.clip(cand[IDX["TTX"]] + float(dttx), M33_MIN[IDX["TTX"]], M33_MAX[IDX["TTX"]]))
                else:
                    dtcy, dtby, dtcx = sw  # type: ignore[misc]
                    cand[IDX["TCY"]] = float(np.clip(cand[IDX["TCY"]] + float(dtcy), M33_MIN[IDX["TCY"]], M33_MAX[IDX["TCY"]]))
                    cand[IDX["TBY"]] = float(np.clip(cand[IDX["TBY"]] + float(dtby), M33_MIN[IDX["TBY"]], M33_MAX[IDX["TBY"]]))
                    cand[IDX["TCX"]] = float(np.clip(cand[IDX["TCX"]] + float(dtcx), M33_MIN[IDX["TCX"]], M33_MAX[IDX["TCX"]]))
                cand[IDX["VO"]] = -0.10
                worst, pos = _worst_area_and_pos(cand)
                if pos_lo <= pos <= pos_hi and worst < best_worst:
                    best_worst = worst
                    best_cand = cand
                if pos_lo <= pos <= pos_hi and worst <= 0.020:
                    best_cand = cand
                    break
            out[(place, vs)] = best_cand
    return out


def _transfer_trajectory_19(
    synth: NonUniformM33Synth,
    bank: CanonicalJD2StateBank,
    canon_19_seq: np.ndarray,
    anchor_pose_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map canonical JD2 trajectory to active speaker with shared Voronoi landmarks across triad members."""
    assert synth.transfer is not None
    n = len(canon_19_seq)
    c_out = _clamp_posterior_wall_m33_19(canon_19_seq, bank.jd2_posterior, M33_MIN[:19], M33_MAX[:19])
    p_out = np.empty_like(c_out)
    src_span = np.maximum(synth.transfer.src_max - synth.transfer.src_min, 1e-6)
    has_trx = "TRX" in synth.transfer.names and "TRY" in synth.transfer.names
    trx_i = synth.transfer.names.index("TRX") if has_trx else -1
    try_i = synth.transfer.names.index("TRY") if has_trx else -1
    vo_phys_closed = float(synth.tgt_min_vtl19[synth.vtl19_idx["VO"]])

    for k in range(n):
        ref_vtl19 = anchor_pose_seq[k][M33_TO_VTL19]
        diff = (synth.transfer.source - ref_vtl19) / src_span
        if has_trx:
            diff[:, trx_i] = 0.0
            diff[:, try_i] = 0.0
        lm_idx = int(np.argmin(np.linalg.norm(diff, axis=1)))
        mapped = synth.transfer.target[lm_idx] + (c_out[k, M33_TO_VTL19] - synth.transfer.source[lm_idx]) * synth.transfer.span_ratio
        mapped = synth.validated_vtl19(mapped)
        p_out[k] = mapped[VTL19_TO_M33_IDX]
        if c_out[k, IDX["VO"]] <= -0.05:
            p_out[k, IDX["VO"]] = vo_phys_closed
    return c_out, p_out


def _make_base_source(
    voiced_200: np.ndarray,
    sil_200: np.ndarray,
    pr_val: float,
    f0_base_hz: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, N_200)
    pr_env = pr_val * (1.0 + 0.08 * np.sin(2.0 * np.pi * 1.1 * t + float(rng.uniform(0, 6.28))))
    src = np.zeros((N_200, 13), dtype=np.float64)
    src[:, IDX["PR"] - 20] = np.where(sil_200, 0.0, np.clip(pr_env, 320.0, 1450.0))
    src[:, IDX["XB"] - 20] = np.where(voiced_200, 0.02, 0.16)
    src[:, IDX["XT"] - 20] = np.where(voiced_200, 0.02, 0.16)
    src[:, IDX["CA"] - 20] = np.where(voiced_200, 0.005, 0.11)
    src[:, IDX["LAG"] - 20] = 1.15
    src[:, IDX["RA"] - 20] = np.where(voiced_200, 0.90, 0.0)
    src[:, IDX["FL"] - 20] = 16.0
    src[:, IDX["DP"] - 20] = 0.0
    src[:, IDX["SKEW"] - 20] = np.where(voiced_200, 0.22, 0.10)
    src[:, IDX["REG"] - 20] = 0.05
    src[:, IDX["ASP_G"] - 20] = np.where(voiced_200, 0.015, 0.0)
    src[:, IDX["ASP_TILT"] - 20] = 0.0
    src[:, IDX["SHIM"] - 20] = 0.0

    st = np.linspace(1.2, -1.6, N_200) + 0.6 * np.sin(2.0 * np.pi * 1.4 * t + float(rng.uniform(0, 3.14)))
    f0 = np.clip(f0_base_hz * (2.0 ** (st / 12.0)), 65.0, 420.0)
    return src, f0


def _encode_spans_and_ids(segments_200: list[tuple[str, int, int]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    ids_50 = np.full(FRAMES_50, SYM_TO_ID["sil"], dtype=np.uint8)
    spans: list[dict[str, Any]] = []
    for sym, s200, e200 in segments_200:
        assert s200 % 4 == 0 and e200 % 4 == 0, f"Segment {sym} [{s200}:{e200}] not aligned to 50 Hz 4-step grid!"
        assert "\u0348" not in sym, f"U+0348 forbidden in F2b: {sym}"
        pid = SYM_TO_ID[sym]
        s50 = s200 // 4
        e50 = e200 // 4
        ids_50[s50:e50] = pid
        spans.append({"sym": sym, "id": pid, "start_50": s50, "end_50": e50})
    return ids_50, spans


def _build_f2b_triad(
    place_idx: int,
    is_cv: bool,
    synth: NonUniformM33Synth,
    bank: CanonicalJD2StateBank,
    jd2_shapes: dict[str, np.ndarray],
    closures: dict[tuple[str, str], np.ndarray],
    spec: NonUniformAnatomySpec,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    place, c_vd, c_vl, c_asp = PLACES[place_idx]
    v_sym = str(rng.choice(VOWELS, p=VOWEL_PROBS))
    v_pose = jd2_shapes[v_sym].copy()
    v_pose[IDX["VO"]] = -0.10
    c_pose = closures[(place, v_sym)].copy()
    c_pose[IDX["VO"]] = -0.10

    cl_steps = int(rng.choice((12, 16, 20)))  # 60, 80, 100 ms (3, 4, 5 frames @ 50 Hz)
    vot_steps = int(rng.choice((12, 16)))     # 60, 80 ms (3, 4 frames @ 50 Hz)
    f0_base = float(np.clip(spec.resolved_f0_hz() * rng.uniform(0.90, 1.12), 75.0, 340.0))
    pr_val = float(rng.uniform(680.0, 960.0))
    lh_base = float(rng.uniform(-0.25, 0.25))
    seed_clip = int(rng.integers(100, 2**31 - 1))

    c19_shared = np.repeat(v_pose[None, :], N_200, axis=0)
    sil = np.zeros(N_200, dtype=bool)
    cl_mask = np.zeros(N_200, dtype=bool)
    oral_stop = np.zeros(N_200, dtype=bool)

    if not is_cv:
        c1_s, c1_e = 96, 96 + cl_steps
        c2_s, c2_e = 288, 288 + cl_steps
        c19_shared[c1_s:c1_e] = c_pose
        c19_shared[c2_s:c2_e] = c_pose
        sil[:24] = True
        sil[192:216] = True
        sil[380:] = True
        cl_mask[c1_s:c1_e] = True
        cl_mask[c2_s:c2_e] = True
        oral_stop = cl_mask.copy()
        vow_spans = [(24, c1_s), (c1_e, 192), (216, c2_s), (c2_e, 380)]
        tok_starts_ends = [(24, 192, c1_s, c1_e), (216, 380, c2_s, c2_e)]
    else:
        c1_s, c1_e = 48, 48 + cl_steps
        c2_s, c2_e = 240, 240 + cl_steps
        # Expert 1 A1: silent pre-closure posture 50 ms before #C_cl, shared bit-for-bit across triad
        pre1_s, pre2_s = c1_s - 10, c2_s - 10
        c19_shared[pre1_s:c1_e] = c_pose
        c19_shared[pre2_s:c2_e] = c_pose
        sil[:c1_s] = True
        sil[176:c2_s] = True
        sil[368:] = True
        cl_mask[c1_s:c1_e] = True
        cl_mask[c2_s:c2_e] = True
        oral_stop = cl_mask.copy()
        oral_stop[pre1_s:c1_s] = True
        oral_stop[pre2_s:c2_s] = True
        vow_spans = [(c1_e, 176), (c2_e, 368)]
        tok_starts_ends = [(None, 176, c1_s, c1_e), (None, 368, c2_s, c2_e)]

    c19_canon, p19_phys = _transfer_trajectory_19(synth, bank, c19_shared, anchor_pose_seq=c19_shared)
    lh_col = np.full((N_200, 1), lh_base, dtype=np.float64)
    phys_lo = M33_MIN.copy()
    phys_hi = M33_MAX.copy()
    phys_lo[:19] = synth.tgt_min_m33_19
    phys_hi[:19] = synth.tgt_max_m33_19

    def _build_segments(c_sym: str, post_cl_steps: int) -> list[tuple[str, int, int]]:
        if not is_cv:
            return [
                ("sil", 0, 24),
                (v_sym, 24, c1_s),
                (c_sym, c1_s, c1_e + post_cl_steps),
                (v_sym, c1_e + post_cl_steps, 192),
                ("sil", 192, 216),
                (v_sym, 216, c2_s),
                (c_sym, c2_s, c2_e + post_cl_steps),
                (v_sym, c2_e + post_cl_steps, 380),
                ("sil", 380, 400),
            ]
        return [
            ("sil", 0, c1_s),
            (c_sym, c1_s, c1_e + post_cl_steps),
            (v_sym, c1_e + post_cl_steps, 176),
            ("sil", 176, c2_s),
            (c_sym, c2_s, c2_e + post_cl_steps),
            (v_sym, c2_e + post_cl_steps, 368),
            ("sil", 368, 400),
        ]

    def _apply_cv_pr_ramp(src: np.ndarray) -> None:
        if not is_cv:
            return
        # Linear intraoral pressure buildup 35 ms (7 steps) before release while glottis remains closed/silent
        for cs in (c1_s, c2_s):
            ramp_s = cs - 7
            src[ramp_s:cs, IDX["PR"] - 20] = np.linspace(0.0, pr_val, 7, endpoint=False)

    def _finalize(variant: str, src_13: np.ndarray, f0_200: np.ndarray, segments: list[tuple[str, int, int]]) -> dict[str, Any]:
        return {
            "variant": variant,
            "canon_raw": np.concatenate([c19_canon, lh_col, src_13], axis=1),
            "phys_raw": np.concatenate([p19_phys, lh_col, src_13], axis=1),
            "phys_lo": phys_lo,
            "phys_hi": phys_hi,
            "f0_200": f0_200,
            "is_cl": cl_mask,
            "oral_stop": oral_stop,
            "segments": segments,
            "seed_clip": seed_clip,
            "is_cv": is_cv,
            "place": place,
        }

    voiced_base = ~sil
    tag_pfx = "f2b_cv_" if is_cv else f"f2b_{v_sym}"

    # 1) Voiced stop (b/d/ɡ): 0 ms voiceless VOT; continuous voice bar through closure
    src_vd, f0_shared = _make_base_source(voiced_base, sil, pr_val, f0_base, rng)
    _apply_cv_pr_ramp(src_vd)
    ra_vd = float(rng.uniform(0.50, 0.64) if is_cv else rng.uniform(0.40, 0.54))
    src_vd[cl_mask, IDX["PR"] - 20] = pr_val
    src_vd[cl_mask, IDX["RA"] - 20] = ra_vd
    src_vd[cl_mask, IDX["XB"] - 20] = 0.02
    src_vd[cl_mask, IDX["XT"] - 20] = 0.02
    src_vd[cl_mask, IDX["CA"] - 20] = 0.022
    src_vd[cl_mask, IDX["ASP_G"] - 20] = 0.0

    # 2) Voiceless unaspirated stop (p/t/k): 20 ms (4 steps = 1 frame @ 50 Hz) gentle release
    src_vl, _ = _make_base_source(voiced_base, sil, pr_val, f0_base, rng)
    _apply_cv_pr_ramp(src_vl)
    rel_mask = np.zeros(N_200, dtype=bool)
    rel_mask[c1_e : c1_e + 4] = True
    rel_mask[c2_e : c2_e + 4] = True
    src_vl[cl_mask, IDX["PR"] - 20] = pr_val
    src_vl[cl_mask, IDX["RA"] - 20] = 0.0
    src_vl[cl_mask, IDX["XB"] - 20] = 0.16
    src_vl[cl_mask, IDX["XT"] - 20] = 0.16
    src_vl[cl_mask, IDX["CA"] - 20] = 0.11
    src_vl[cl_mask, IDX["ASP_G"] - 20] = 0.0
    src_vl[rel_mask, IDX["PR"] - 20] = pr_val
    src_vl[rel_mask, IDX["RA"] - 20] = 0.0
    src_vl[rel_mask, IDX["XB"] - 20] = 0.14
    src_vl[rel_mask, IDX["XT"] - 20] = 0.14
    src_vl[rel_mask, IDX["CA"] - 20] = 0.08
    src_vl[rel_mask, IDX["ASP_G"] - 20] = float(rng.uniform(0.06, 0.14))

    # 3) Voiceless aspirated stop (pʰ/tʰ/kʰ): 60-80 ms strong aspiration + local +0.8 st onset F0 perturbation
    src_asp, _ = _make_base_source(voiced_base, sil, pr_val, f0_base, rng)
    _apply_cv_pr_ramp(src_asp)
    vot_mask = np.zeros(N_200, dtype=bool)
    vot_mask[c1_e : c1_e + vot_steps] = True
    vot_mask[c2_e : c2_e + vot_steps] = True
    src_asp[cl_mask, IDX["PR"] - 20] = pr_val
    src_asp[cl_mask, IDX["RA"] - 20] = 0.0
    src_asp[cl_mask, IDX["XB"] - 20] = 0.17
    src_asp[cl_mask, IDX["XT"] - 20] = 0.17
    src_asp[cl_mask, IDX["CA"] - 20] = 0.12
    src_asp[cl_mask, IDX["ASP_G"] - 20] = 0.0

    xb_a = float(rng.uniform(0.16, 0.18))
    ca_a = float(rng.uniform(0.085, 0.105))
    asp_hi = float(rng.uniform(0.78, 0.92))
    asp_lo = float(rng.uniform(0.42, 0.52))
    asp_tilt = float(rng.uniform(-0.35, 0.10))
    asp_ramp = np.linspace(asp_hi, asp_lo, vot_steps)
    src_asp[vot_mask, IDX["PR"] - 20] = float(np.clip(pr_val * 1.15, 720.0, 1180.0))
    src_asp[vot_mask, IDX["RA"] - 20] = 0.0
    src_asp[vot_mask, IDX["XB"] - 20] = xb_a
    src_asp[vot_mask, IDX["XT"] - 20] = xb_a
    src_asp[vot_mask, IDX["CA"] - 20] = ca_a
    src_asp[vot_mask, IDX["ASP_TILT"] - 20] = asp_tilt
    src_asp[c1_e : c1_e + vot_steps, IDX["ASP_G"] - 20] = asp_ramp
    src_asp[c2_e : c2_e + vot_steps, IDX["ASP_G"] - 20] = asp_ramp

    f0_asp = f0_shared.copy()
    for ce in (c1_e, c2_e):
        on_s = ce + vot_steps
        for k in range(8):
            idx_t = on_s + k
            if idx_t < N_200 and not sil[idx_t]:
                f0_asp[idx_t] *= 2.0 ** ((0.8 * math.exp(-k / 3.5)) / 12.0)

    # Assert exact 20D tract identity before rendering (already identical by construction; keep strict)
    _ = tok_starts_ends, vow_spans
    return [
        _finalize(f"{tag_pfx}{c_vd}{v_sym}", src_vd, f0_shared, _build_segments(c_vd, 0)),
        _finalize(f"{tag_pfx}{c_vl}{v_sym}", src_vl, f0_shared, _build_segments(c_vl, 4)),
        _finalize(f"{tag_pfx}{c_asp}{v_sym}", src_asp, f0_asp, _build_segments(c_asp, vot_steps)),
    ]


def _render_variant(synth: NonUniformM33Synth, bank: CanonicalJD2StateBank, item: dict[str, Any]) -> dict[str, Any]:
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
        phys_200[:, IDX["VO"]] = _restore_oral_stop_velic_seal(phys_200[:, IDX["VO"]], item["oral_stop"], float(item["phys_lo"][IDX["VO"]]))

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
    ids_50, spans = _encode_spans_and_ids(item["segments"])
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
        "worst_cl": worst_cl,
        "is_cv": item["is_cv"],
    }


def generate_one_shard(task: dict[str, Any]) -> dict[str, Any]:
    global _W_SYNTH, _W_BANK, _W_JD2_SHAPES
    assert _W_SYNTH is not None and _W_BANK is not None and _W_JD2_SHAPES is not None

    shard_idx = int(task["shard_idx"])
    out_dir = Path(task["out_dir"])
    n_triads = int(task["triads"])
    smoke_mode = bool(task.get("smoke", False))
    n_samples = FRAMES_50 * HOP_16K

    spec, profile, split = _sample_profile_for_shard(shard_idx, forced_profile=task.get("forced_profile"))
    _W_SYNTH.load_speaker(spec, _W_BANK)
    closures = _find_coarticulated_closures(_W_SYNTH, _W_JD2_SHAPES)

    rng = np.random.default_rng([SEED_BASE, shard_idx, 509])
    anchor_id = 1.0 if spec.male_anchor == "M01" else 0.0
    anatomy_vec = np.array([
        float(spec.pharynx_morph), float(spec.oral_morph), float(spec.palate_height_scale),
        float(spec.palate_angle_delta_deg), float(spec.resolved_f0_hz()),
        float(_W_SYNTH.neutral_vtl_cm), float(_W_SYNTH.pharynx_len_cm), float(_W_SYNTH.oral_len_cm),
        anchor_id, float(_W_SYNTH.palate_mean_height_cm), float(_W_SYNTH.palate_mean_angle_deg),
    ], dtype=np.float32)

    records: list[dict[str, Any]] = []
    pair_ids: list[int] = []
    tags: list[str] = []
    spans_meta: list[list[dict[str, Any]]] = []
    max_tract20_nontarget_diff = 0.0
    max_dp = 0.0
    max_oral_stop_vo = -1.0
    rejections = 0

    for t_i in range(n_triads):
        place_idx = (shard_idx + t_i) % len(PLACES)
        pair_gid = 7_000_000 + shard_idx * 100 + t_i
        is_cv = (t_i == 2) if smoke_mode else (float(rng.random()) < 0.25)
        built_ok = False
        for _att in range(12):
            triad = _build_f2b_triad(place_idx, is_cv, _W_SYNTH, _W_BANK, _W_JD2_SHAPES, closures, spec, rng)
            rendered = [_render_variant(_W_SYNTH, _W_BANK, it) for it in triad]
            bad = False
            for rv in rendered:
                if len(rv["wav"]) != n_samples or not np.all(np.isfinite(rv["wav"])) or not np.all(np.isfinite(rv["m33"])):
                    bad = True
                    break
                if rv["worst_cl"] is not None and rv["worst_cl"] > 0.05:
                    bad = True
                    break
                if float(np.max(np.abs(rv["wav"]))) < 1e-4:
                    bad = True
                    break
                if np.any(rv["oral_50"]):
                    vo_m = float(np.max(rv["m33"][rv["oral_50"], IDX["VO"]]))
                    if vo_m > -0.095:
                        bad = True
                        break
                    max_oral_stop_vo = max(max_oral_stop_vo, vo_m)
                dp_m = float(np.max(np.abs(rv["m33"][:, IDX["DP"]])))
                max_dp = max(max_dp, dp_m)
                if dp_m > 1e-6:
                    bad = True
                    break
            if bad:
                rejections += 1
                continue

            base_t20 = rendered[0]["m33"][:, :20]
            base_p20 = rendered[0]["phys20"]
            for rv in rendered[1:]:
                max_tract20_nontarget_diff = max(
                    max_tract20_nontarget_diff,
                    float(np.max(np.abs(rv["m33"][:, :20] - base_t20))),
                    float(np.max(np.abs(rv["phys20"] - base_p20))),
                )
            if max_tract20_nontarget_diff > 1e-6:
                rejections += 1
                continue

            for rv in rendered:
                records.append(rv)
                pair_ids.append(pair_gid)
                tags.append(rv["variant"][:31])
                spans_meta.append(rv["spans"])
            built_ok = True
            break
        if not built_ok:
            raise RuntimeError(f"Failed generating F2b triad {t_i} (place={PLACES[place_idx][0]}, cv={is_cv}) in shard {shard_idx}")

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
            family_id=np.full(n_clips, FAMILY_ID_F2B, dtype=np.uint8),
            tags=np.asarray(tags, dtype="<U32"),
        )
        with tmp_npz.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        hours = n_clips * FRAMES_50 * 0.02 / 3600.0
        meta = {
            "source_family": "m33_counterfactual_v22_f2b",
            "format": "m33_counterfactual_v22_f2b",
            "supervised_mask_33": [1] * 33,
            "index": shard_idx,
            "profile": profile,
            "male_anchor": spec.male_anchor,
            "split": split,
            "clips": n_clips,
            "frames": FRAMES_50,
            "hours": round(hours, 6),
            "rejections": rejections,
            "max_tract20_nontarget_diff": round(max_tract20_nontarget_diff, 8),
            "max_dp": round(max_dp, 7),
            "max_oral_stop_vo": round(max_oral_stop_vo, 5),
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


def _cleanup_stale_partials(out_dir: Path) -> None:
    if not out_dir.is_dir():
        return
    for entry in out_dir.iterdir():
        if entry.is_dir() and (entry.name.endswith(".partial") or "-old-" in entry.name):
            shutil.rmtree(entry, ignore_errors=True)


def _try_load_valid_shard(out_dir: Path, shard_idx: int, expected_clips: int) -> dict[str, Any] | None:
    sdir = out_dir / f"shard-{shard_idx:06d}"
    npz = sdir / "arrays.npz"
    mpath = sdir / "meta.json"
    if not (npz.is_file() and mpath.is_file() and npz.stat().st_size >= 4096):
        return None
    try:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        if (
            meta.get("format") == "m33_counterfactual_v22_f2b"
            and int(meta.get("index", -1)) == shard_idx
            and int(meta.get("frames", 0)) == FRAMES_50
            and int(meta.get("clips", 0)) == expected_clips
        ):
            return meta
    except Exception:
        return None
    return None


def _write_f2b_progress(
    out_dir: Path,
    *,
    status: str,
    hours_done: float,
    hours_target: float,
    shards_done: int,
    shards_target: int,
    elapsed_sec: float,
    tot_rej: int,
    tot_clips: int,
) -> None:
    rate = (hours_done / max(elapsed_sec / 3600.0, 1e-6)) if elapsed_sec > 2.0 and hours_done > 0 else 0.0
    rem_h = max(0.0, hours_target - hours_done)
    eta_min = round(60.0 * rem_h / rate, 1) if rate > 1e-4 and shards_done < shards_target else (0.0 if status == "completed" else None)
    rej_rate = tot_rej / max(1, tot_clips + tot_rej)
    _atomic_json(
        out_dir / "progress.json",
        {
            "updated_at": round(time.time(), 3),
            "step_id": "D2_v22",
            "script": "build_d2_v22_f2b.py",
            "status": status,
            "done": int(shards_done),
            "total": int(shards_target),
            "shards_done": int(shards_done),
            "shards_target": int(shards_target),
            "hours_done": round(hours_done, 4),
            "hours_target": round(hours_target, 4),
            "rate_hours_per_hour": round(rate, 2),
            "eta_minutes": eta_min,
            "reject_rate": round(rej_rate, 5),
        },
    )


def _audit_generated_waveforms(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify vd vs vl waveform closure voicing separation, aspiration SNR, & #CV silence quietness."""
    vd_ids = {SYM_TO_ID[s] for s in ("b", "d", "ɡ")}
    vl_ids = {SYM_TO_ID[s] for s in ("p", "t", "k")}
    vow_ids = {SYM_TO_ID[s] for s in VOWELS}
    hann = np.hanning(320).astype(np.float32)
    freqs = np.fft.rfftfreq(640, 1.0 / float(SR_16K))
    m_low = (freqs >= 60.0) & (freqs <= 400.0)

    def _auc(pos: list[float], neg: list[float]) -> float | None:
        if not pos or not neg:
            return None
        pa, na = np.asarray(pos), np.asarray(neg)
        a = np.concatenate([pa, na])
        o = np.argsort(a)
        r = np.empty_like(o, dtype=np.float64)
        r[o] = np.arange(1, len(a) + 1)
        return round(float((r[: len(pa)].sum() - len(pa) * (len(pa) + 1) / 2) / (len(pa) * len(na))), 5)

    vd_min, vl_min, vd_cv_min, vl_cv_min = [], [], [], []
    sil_rms_db, asp_rel_db = [], []
    fortis_id_hits = 0

    for meta in results[: min(len(results), 24)]:
        with np.load(meta["path"]) as z:
            pcm, sc, ids, cl_m, tags = z["pcm"], z["pcm_scale"], z["phone_ids_50"], z["is_closure"], z["tags"]
            for i in range(len(pcm)):
                ph = ids[i]
                fortis_id_hits += int(np.any(ph >= 252))
                w = pcm[i].astype(np.float32) * float(sc[i])
                fr = w[: FRAMES_50 * HOP_16K].reshape(FRAMES_50, HOP_16K) * hann[None, :]
                sp = np.abs(np.fft.rfft(fr, n=640, axis=-1)) ** 2
                e_low_db = 10.0 * np.log10(sp[:, m_low].sum(axis=-1) + 1e-10)
                rms_db = 20.0 * np.log10(np.sqrt(np.mean(w[: FRAMES_50 * HOP_16K].reshape(FRAMES_50, HOP_16K) ** 2, axis=1) + 1e-12) + 1e-12)
                vm = np.isin(ph, list(vow_ids))
                vref = float(np.percentile(e_low_db[vm], 75)) if vm.any() else -30.0
                v_rms_ref = float(np.percentile(rms_db[vm], 75)) if vm.any() else -20.0
                rel_low = e_low_db - vref

                tag_s = str(tags[i])
                is_cv = "_cv_" in tag_s
                if is_cv and np.any(ph[:9] == SIL_ID):
                    sil_rms_db.append(float(np.max(rms_db[:9])))

                s0 = 0
                for ti in range(1, FRAMES_50 + 1):
                    if ti == FRAMES_50 or ph[ti] != ph[s0]:
                        pid = int(ph[s0])
                        cl_idx = np.flatnonzero(cl_m[i, s0:ti]) + s0
                        if len(cl_idx) >= 2 and (pid in vd_ids or pid in vl_ids):
                            val = float(np.percentile(rel_low[cl_idx], 25))
                            if pid in vd_ids:
                                vd_min.append(val)
                                if is_cv:
                                    vd_cv_min.append(val)
                            else:
                                vl_min.append(val)
                                if is_cv:
                                    vl_cv_min.append(val)
                        elif len(cl_idx) >= 2 and pid in {SYM_TO_ID[s] for s in ("pʰ", "tʰ", "kʰ")}:
                            vot_s = int(cl_idx[-1]) + 1
                            if vot_s < ti:
                                asp_rel_db.append(float(np.mean(rms_db[vot_s:ti]) - v_rms_ref))
                        s0 = ti

    return {
        "vd_vl_p25_auc_all": _auc(vd_min, vl_min),
        "vd_vl_p25_auc_cv": _auc(vd_cv_min, vl_cv_min),
        "vd_p25_med_db": round(float(np.median(vd_min)), 2) if vd_min else None,
        "vl_p25_med_db": round(float(np.median(vl_min)), 2) if vl_min else None,
        "cv_vd_p25_med_db": round(float(np.median(vd_cv_min)), 2) if vd_cv_min else None,
        "cv_vl_p25_med_db": round(float(np.median(vl_cv_min)), 2) if vl_cv_min else None,
        "cv_pre_sil_max_rms_db": round(float(np.max(sil_rms_db)), 2) if sil_rms_db else None,
        "asp_vot_rel_vow_db_med": round(float(np.median(asp_rel_db)), 2) if asp_rel_db else None,
    }


def main() -> None:
    if "verify_m33_native" in sys.modules:
        raise RuntimeError("verify_m33_native must NEVER be imported by build_d2_v22_f2b.py")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=int, default=102, help="Number of shards (102 = 90 train / 6 dev / 6 test)")
    ap.add_argument("--triads", type=int, default=9, help="Triads (x3 clips) per shard in full mode")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = SMOKE_OUT if (args.smoke and Path(args.out_dir) == OUT_ROOT) else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_partials(out_dir)
    bank = CanonicalJD2StateBank()
    jd2_shapes = _load_jd2_xml_shapes()

    if args.smoke:
        tasks = [
            {"shard_idx": i, "triads": 3, "out_dir": str(out_dir), "forced_profile": p, "smoke": True}
            for i, p in enumerate(("female", "male", "short_pharynx"))
        ]
        results: list[dict[str, Any]] = []
        pending = tasks
        expected_clips = 9
        hours_target = 3 * 9 * 2.0 / 3600.0
    else:
        n_shards = max(1, int(args.shards))
        triads = max(1, int(args.triads))
        expected_clips = triads * 3
        hours_target = n_shards * expected_clips * 2.0 / 3600.0
        tasks = [{"shard_idx": i, "triads": triads, "out_dir": str(out_dir), "smoke": False} for i in range(n_shards)]
        results = []
        pending = []
        for t in tasks:
            ex = _try_load_valid_shard(out_dir, int(t["shard_idx"]), expected_clips)
            if ex is not None:
                results.append(ex)
            else:
                pending.append(t)

    workers = min(max(1, int(args.workers)), max(1, (os.cpu_count() or 8) - 2))
    t0 = time.perf_counter()
    tot_h = sum(float(m["hours"]) for m in results)
    tot_rej = sum(int(m["rejections"]) for m in results)
    tot_clips_run = sum(int(m["clips"]) for m in results)
    last_prog_ts = 0.0
    _write_f2b_progress(
        out_dir, status="running", hours_done=tot_h, hours_target=hours_target,
        shards_done=len(results), shards_target=len(tasks), elapsed_sec=0.0,
        tot_rej=tot_rej, tot_clips=tot_clips_run,
    )

    if pending:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(bank, jd2_shapes))
        try:
            futs = [pool.submit(generate_one_shard, t) for t in pending]
            for fut in as_completed(futs):
                meta = fut.result()
                results.append(meta)
                tot_h += float(meta["hours"])
                tot_rej += int(meta["rejections"])
                tot_clips_run += int(meta["clips"])
                now_ts = time.monotonic()
                if (now_ts - last_prog_ts >= 2.0) or (len(results) == len(tasks)):
                    last_prog_ts = now_ts
                    _write_f2b_progress(
                        out_dir, status="running", hours_done=tot_h, hours_target=hours_target,
                        shards_done=len(results), shards_target=len(tasks), elapsed_sec=time.perf_counter() - t0,
                        tot_rej=tot_rej, tot_clips=tot_clips_run,
                    )
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            _write_f2b_progress(
                out_dir, status="error", hours_done=tot_h, hours_target=hours_target,
                shards_done=len(results), shards_target=len(tasks), elapsed_sec=time.perf_counter() - t0,
                tot_rej=tot_rej, tot_clips=tot_clips_run,
            )
            raise
        else:
            pool.shutdown(wait=True)

    results.sort(key=lambda x: int(x["index"]))
    by_split_sum: dict[str, float] = {}
    tot_clips = 0
    for m in results:
        tot_clips += int(m["clips"])
        sp = str(m["split"])
        by_split_sum[sp] = by_split_sum.get(sp, 0.0) + float(m["hours"])

    wf_audit = _audit_generated_waveforms(results)
    if args.smoke and (wf_audit["vd_vl_p25_auc_all"] is None or wf_audit["vd_vl_p25_auc_all"] < 0.99):
        raise RuntimeError(f"F2b smoke waveform AUC failed: {wf_audit}")

    manifest = {
        "schema_version": "core22_counterfactual_f2b_v1",
        "source_family": "m33_counterfactual_v22_f2b",
        "format": "m33_counterfactual_v22_f2b",
        "family_id": FAMILY_ID_F2B,
        "supervised_mask_33": [1] * 33,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_shards": len(results),
        "total_clips": tot_clips,
        "total_hours": round(tot_h, 4),
        "hours_by_split": {sp: round(v, 4) for sp, v in by_split_sum.items()},
        "max_tract20_nontarget_diff": max(float(m["max_tract20_nontarget_diff"]) for m in results),
        "max_dp": max(float(m["max_dp"]) for m in results),
        "max_oral_stop_vo": max(float(m["max_oral_stop_vo"]) for m in results),
        "waveform_audit": wf_audit,
        "shards": results,
    }
    assert manifest["max_tract20_nontarget_diff"] == 0.0, f"tract20 leakage: {manifest['max_tract20_nontarget_diff']}"
    assert manifest["max_dp"] == 0.0, f"DP non-zero: {manifest['max_dp']}"
    assert manifest["max_oral_stop_vo"] <= -0.095, f"VO leak: {manifest['max_oral_stop_vo']}"
    assert "verify_m33_native" not in sys.modules

    # Atomic manifest BEFORE completed progress.json per m33_monitor contract
    _atomic_json(out_dir / "manifest_counterfactual.json", manifest)
    _write_f2b_progress(
        out_dir, status="completed", hours_done=tot_h, hours_target=hours_target,
        shards_done=len(results), shards_target=len(tasks), elapsed_sec=time.perf_counter() - t0,
        tot_rej=tot_rej, tot_clips=tot_clips,
    )
    print(json.dumps({
        "status": "ok",
        "smoke": bool(args.smoke),
        "out_dir": str(out_dir),
        "shards": len(results),
        "clips": tot_clips,
        "hours": round(tot_h, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rejections": tot_rej,
        "reject_rate": round(tot_rej / max(1, tot_clips + tot_rej), 5),
        "max_tract20_nontarget_diff": manifest["max_tract20_nontarget_diff"],
        "max_dp": manifest["max_dp"],
        "max_oral_stop_vo": manifest["max_oral_stop_vo"],
        "waveform_audit": wf_audit,
    }, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
