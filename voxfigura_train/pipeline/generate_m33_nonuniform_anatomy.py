"""Generate Step D1 (Core 2.0): 3-DOF Non-Uniform Multi-Anatomy + Xu Yi 3rd-Order qTA VTL Corpus.

Outputs under ${VOXFIGURA_DATA_ROOT}/shards_m33_nonuniform_v2\\:
  Each shard represents one unique 3-DOF non-uniform vocal tract anatomy sampled from
  `vtl_nonuniform_anatomy.py` (`JD2`/`M01` <-> `W02` across independent pharynx morph,
  oral morph, palatal dome height scale, and palatal angle tilt), containing:
    - `pcm`: (N, S) int16 @ 16 kHz (90% clean `aug_mode=0` / 10% 3-gate DPDFNet `aug_mode=2`)
    - `pcm_scale`: (N,) float32 peak scale
    - `aug_mode`: (N,) uint8 (0=clean, 1=mild_noise, 2=dpdfnet_3gate)
    - `m33`: (N, T, 33) float32 @ 50 Hz (canonical JD2-aligned C^2 3rd-order qTA target)
    - `m33_physical_tract20`: (N, T, 20) float32 @ 50 Hz (target anatomy VTL-native coords)
    - `f0_hz`: (N, T) float32 @ 50 Hz (~76% anatomy-coupled, ~24% explicitly F0-decoupled)
    - `valid_f0`: (N, T) bool
    - `is_closure`: (N, T) bool (oral stops + nasals; oral stops filtered by m33[:, VO] <= 0.05)
    - `areas65`: (N, T, 65) float32 (canonical JD2 65-section areas aligned with Tract2Area-Proxy v2)
    - `areas65_physical`: (N, T, 65) float16 (physical morphed-speaker 65-section tube areas)
    - `anatomy_meta`: (N, 11) float32
        [pharynx_morph, oral_morph, palate_height_scale, palate_angle_delta_deg,
         resolved_f0_hz, neutral_vtl_cm, pharynx_len_cm, oral_len_cm,
         male_anchor_id, palate_mean_height_cm, palate_mean_angle_deg]
    - `tags`: (N,) <U48

All kinematics strictly obey Xu Yi's 3rd-order critically damped ZOH IIR qTA with C^2 symmetric
raised-cosine ballistic closure switching (`M33_CLOSURE_TAU_SEC`), velic-seal restoration on oral
stops (`VO == -0.10`), and 15 ms LP/VO anticipatory coarticulation lookahead.
"""
from __future__ import annotations

import _ctypes
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as C
import hashlib
import importlib.util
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
from scipy.signal import find_peaks, resample_poly

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
VTL_CORE_ROOT = ENGINE_DIR / "vtl_native"

for p_str in (str(ROOT), str(ENGINE_DIR), str(VTL_CORE_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from core2_telemetry import append_core2_event, update_core2_status  # noqa: E402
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
from verify_m33_native import DLL_PATH, SR_48K, STEP_200HZ_SAMPLES  # noqa: E402
from vtl_nonuniform_anatomy import (  # noqa: E402
    NATIVE_DIR,
    NonUniformAnatomicalTransfer,
    NonUniformAnatomySpec,
    build_nonuniform_speaker_xml,
    sample_nonuniform_anatomy,
)

STATE_BANK_PATH = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "states" / "states_jd2_r21.npz"
OUT_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/shards_m33_nonuniform_v2")
JD2_SPEAKER_XML = NATIVE_DIR / "JD2.speaker"

_BUNDLE_DPDF = ENGINE_DIR / "model_bundle" / "ptb" / "resources" / "neural" / "dpdfnet2_48khz_hr.onnx"
_EXT_DPDF = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "third_party" / "dpdfnet2_48khz_hr.onnx"
DPDFNET_ONNX_PATH = _BUNDLE_DPDF if _BUNDLE_DPDF.is_file() else _EXT_DPDF

_BUNDLE_PTB_NEURAL = ENGINE_DIR / "model_bundle" / "ptb" / "packages" / "phonetic_core" / "src" / "phonetic_core" / "acoustic" / "neural.py"
_EXT_PTB_NEURAL = Path(os.environ.get("VOXFIGURA_REPO_ROOT", ".")) / "engine" / "dpdf_audio.py"
PTB_NEURAL_PY = _BUNDLE_PTB_NEURAL if _BUNDLE_PTB_NEURAL.is_file() else _EXT_PTB_NEURAL

SR_16K = 16000
HOP_16K = 320
CONTROL_HZ_200 = 200
PREROLL_200HZ = 16  # 80 ms @ 200 Hz

DURATION_FRAME_CHOICES = (100, 125, 150, 175, 200, 225)  # 2.0s .. 4.5s @ 50 Hz
CLIPS_PER_SHARD = 36
SEED_BASE = 20261210

# Smooth C^2 unimodal raised-cosine closure collar kernel (sums to 1.0, zero 0.60 jump)
_CLOSURE_HANN_K = np.array([0.04, 0.12, 0.20, 0.28, 0.20, 0.12, 0.04], dtype=np.float64)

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
    p_heights = []
    p_angles = []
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
    """Vectorized posterior pharyngeal wall tangent & box enforcement on `(..., 19)` M33 order."""
    arr = np.clip(np.asarray(m33_19, dtype=np.float64), lo19, hi19)
    wx, wy, slope = wall["x"], wall["y"], wall["slope"]
    hypot_r = math.hypot(wall["rx"], slope * wall["ry"])
    tcy = arr[..., IDX["TCY"]]
    tan_x = wx + (tcy - wy) * slope + hypot_r
    arr[..., IDX["TCX"]] = np.maximum(arr[..., IDX["TCX"]], tan_x)
    tr_b = wx + (arr[..., IDX["TRY"]] - wy) * slope
    arr[..., IDX["TRX"]] = np.maximum(arr[..., IDX["TRX"]], tr_b)
    return np.clip(arr, lo19, hi19)


class CanonicalJD2StateBank:
    """Read-only JD2 R21 state lookup producing canonical M33 19-dim tract targets (pure NumPy after init)."""

    def __init__(self) -> None:
        if not STATE_BANK_PATH.is_file():
            raise FileNotFoundError(f"Missing read-only state bank: {STATE_BANK_PATH}")
        with np.load(STATE_BANK_PATH, allow_pickle=False) as d:
            vowels = np.asarray(d["vowels"], dtype=np.float64)
            closures = np.asarray(d["closures"], dtype=np.float64)
            fricatives = np.asarray(d["fricatives"], dtype=np.float64)
            laterals = np.asarray(d["laterals"], dtype=np.float64)
            approximants = np.asarray(d["approximants"], dtype=np.float64)

        self.low_vowel_idxs = np.flatnonzero(vowels[:, 3] < -3.6)
        if len(self.low_vowel_idxs) < 5:
            self.low_vowel_idxs = np.argsort(vowels[:, 3])[: max(10, len(vowels) // 4)]

        jd2_tree = ET.parse(JD2_SPEAKER_XML)
        self.jd2_posterior, _, _ = _read_speaker_posterior_and_palate(jd2_tree.getroot())

        # Resolve canonical JD2 TRX/TRY + closure screen via isolated geometry_p2.dll, then unload cleanly
        tmpdir = tempfile.TemporaryDirectory(prefix="vtl_jd2_bank_", ignore_cleanup_errors=True)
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

            self.resolved_m33_19: dict[str, np.ndarray] = {}
            limited = np.empty(19, dtype=np.float64)
            for pool_name, arr17 in (
                ("vowels", vowels),
                ("closures", closures),
                ("fricatives", fricatives),
                ("laterals", laterals),
                ("approximants", approximants),
            ):
                out19 = np.empty((len(arr17), 19), dtype=np.float64)
                for idx in range(len(arr17)):
                    t19 = np.zeros(19, dtype=np.float64)
                    t19[M33_TO_VTL19[:17]] = arr17[idx]
                    if geom.p2_update(_dp(t19), 1.0, _dp(limited)) != 0:
                        raise RuntimeError(f"p2_update failed resolving {pool_name}[{idx}]")
                    out19[idx] = limited[VTL19_TO_M33_IDX]
                self.resolved_m33_19[pool_name] = out19

            # Track which closures are already <= 0.025 cm^2 on JD2 so canonical closures match physical closures
            lengths = np.empty(50, dtype=np.float64)
            areas = np.empty(50, dtype=np.float64)
            arts = np.empty(50, dtype=np.int32)
            extras = np.empty(3, dtype=np.float64)
            cl_arr = self.resolved_m33_19["closures"]
            jd2_tight = np.zeros(len(cl_arr), dtype=bool)
            for idx in range(len(cl_arr)):
                t19 = cl_arr[idx][M33_TO_VTL19]
                if geom.p2_update(_dp(t19), 1.0, _dp(limited)) == 0:
                    if geom.p2_tube(_dp(lengths), _dp(areas), _ip(arts), _dp(extras)) == 0:
                        if float(np.min(areas[18:])) <= 0.025:
                            jd2_tight[idx] = True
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
    """Worker-owned reusable VTL2.4 + AVX2 VocalTractLabM33 + canonical JD2 area geometry harness."""

    def __init__(self, dll_path: Path = DLL_PATH, section_count: int = 65) -> None:
        if not dll_path.is_file():
            raise FileNotFoundError(f"Missing AVX2 M33 DLL: {dll_path}")
        self.section_count = int(section_count)
        self._tmp = tempfile.TemporaryDirectory(prefix="vtl_core2_d1_", ignore_cleanup_errors=True)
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

        # Open persistent canonical JD2 geometry instance ONCE (for canonical areas65 aligned to Tract2Area-Proxy)
        jd2_copy_xml = tdir / "JD2_canon.speaker"
        shutil.copy2(JD2_SPEAKER_XML, jd2_copy_xml)
        if self.jd2_geom.p0_open(_encode_cpath(jd2_copy_xml)) != 0:
            raise RuntimeError("Failed to open canonical JD2 geometry_p2 instance")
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
        self.vowel_formants: dict[str, list[float]] = {}
        self.neutral_vtl_cm = 16.35
        self.pharynx_len_cm = 7.90
        self.oral_len_cm = 8.45
        self.palate_mean_height_cm = 1.10
        self.palate_mean_angle_deg = 46.1

        # Precompute reusable canonical JD2 interpolation grid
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
            ("p2_transfer", [C.c_int, D, D], C.c_int),
        ):
            fn = getattr(g, name)
            fn.argtypes, fn.restype = args, rt

    def _bind_vtl_apis(self) -> None:
        v = self.lib
        for name, args, rt in (
            ("vtlInitialize", [C.c_char_p], C.c_int),
            ("vtlClose", [], C.c_int),
            ("vtlGetConstants", [I, I, I, I], C.c_int),
            ("vtlGetTractParams", [C.c_char_p, D], C.c_int),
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
        """Compute canonical JD2 65-section areas @ 50 Hz aligned with Tract2Area-Proxy v2."""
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
        build_nonuniform_speaker_xml(
            spec,
            self.current_xml_path,
            select_g2019=True,
            manual_root=True,
            xml_declaration=False,
        )
        self.current_spec = spec

        enc_path = _encode_cpath(self.current_xml_path)
        if self.geom.p0_open(enc_path) != 0:
            raise RuntimeError(f"p0_open failed for {spec}")
        self.speaker_opened = True
        if self.geom.p5_sections(self.section_count) != 0:
            raise RuntimeError("p5_sections failed")
        if self.geom.p3_manual_root(1) != 0:
            raise RuntimeError("p3_manual_root(1) failed")
        if self.geom.p8_tongue_shape(0.0, 0.0) != 0:
            raise RuntimeError("p8_tongue_shape failed")
        if self.geom.p10_lip_shape(0.0, 0.0, 0.0, 0.0) != 0:
            raise RuntimeError("p10_lip_shape failed")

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
        expected_vtl19 = [M33_NAMES[i] for i in M33_TO_VTL19]
        if list(self.transfer.names) != expected_vtl19:
            raise RuntimeError(f"Unexpected VTL19 param order: {self.transfer.names}")
        self.tgt_min_vtl19 = self.transfer.tgt_min.copy()
        self.tgt_max_vtl19 = self.transfer.tgt_max.copy()
        self.tgt_min_m33_19 = self.tgt_min_vtl19[VTL19_TO_M33_IDX]
        self.tgt_max_m33_19 = self.tgt_max_vtl19[VTL19_TO_M33_IDX]
        self.vtl19_idx = {n: i for i, n in enumerate(self.transfer.names)}

        # Measure true anatomical pharynx/oral lengths strictly on transferred M33_NEUTRAL with LH=0.0 (never vowel "a")
        neu_vtl19 = self.transfer.apply(M33_NEUTRAL[:19][M33_TO_VTL19])
        tb_neu = self.prepare_tube(neu_vtl19, 0.0)
        lens = tb_neu["lengths"]
        self.neutral_vtl_cm = float(np.sum(lens))
        self.pharynx_len_cm = float(np.sum(lens[:18]))  # VTL 2.4 splits 50 tubelets into 18 pharynx + 32 oral
        self.oral_len_cm = float(np.sum(lens[18:]))

        # Measure [i, a, u, e, o] formants for live acoustic vowel diagnostic
        n_bins = 4096
        mag = np.empty(n_bins, dtype=np.float64)
        pha = np.empty(n_bins, dtype=np.float64)
        freqs = np.arange(n_bins, dtype=np.float64) * (float(self.vtl_sr) / n_bins)
        self.vowel_formants = {}
        for v in ("i", "a", "u", "e", "o"):
            tp = np.empty(19, dtype=np.float64)
            if self.lib.vtlGetTractParams(v.encode("utf-8"), _dp(tp)) == 0:
                self.prepare_tube(tp, 0.0)
                if self.geom.p2_transfer(n_bins, _dp(mag), _dp(pha)) == 0 and np.all(np.isfinite(mag)):
                    db = 20.0 * np.log10(np.maximum(mag, 1e-10))
                    peaks = find_peaks(db[: n_bins // 2], prominence=3.0, distance=8)[0]
                    vals = [round(float(freqs[p]), 1) for p in peaks if 140.0 <= freqs[p] <= 5000.0][:3]
                    if len(vals) >= 2:
                        self.vowel_formants[v] = vals

        # Strictly pre-screen closures that seal in oral section [18:] at both neutral and lowered larynx
        cl_m33 = bank.resolved_m33_19["closures"]

        def _screen_closures(max_area_cm2: float, *, require_jd2: bool) -> list[int]:
            hits: list[int] = []
            for idx in range(len(cl_m33)):
                if require_jd2 and not bool(bank.jd2_tight_closure_mask[idx]):
                    continue
                p_vtl = self.transfer.apply(cl_m33[idx][M33_TO_VTL19])
                tb0 = self.prepare_tube(p_vtl, 0.0)
                tb_lh = self.prepare_tube(p_vtl, -0.8)
                worst = max(float(np.min(tb0["areas"][18:])), float(np.min(tb_lh["areas"][18:])))
                if worst <= max_area_cm2:
                    hits.append(idx)
            return hits

        valid_cl = _screen_closures(0.015, require_jd2=True)
        if len(valid_cl) < 15:
            valid_cl = _screen_closures(0.030, require_jd2=True)
        if not valid_cl:
            valid_cl = _screen_closures(0.045, require_jd2=False)
        self.phys_valid_closure_idxs = np.asarray(valid_cl, dtype=np.int64)


def build_dual_space_articulation(
    synth: NonUniformM33Synth,
    bank: CanonicalJD2StateBank,
    n_frames_50: int,
    rng: np.random.Generator,
    *,
    wide_jaw_boost: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample piecewise segment targets in BOTH canonical JD2 and transferred physical speaker space.

    Returns `(canon_raw_200, phys_raw_200, voiced_200, is_sil_200, oral_stop_200, nasal_200)`.
    """
    assert synth.transfer is not None
    n200 = n_frames_50 * 4
    canon_raw = np.repeat(M33_NEUTRAL[None, :], n200, axis=0)
    phys_neu_vtl19 = synth.transfer.apply(M33_NEUTRAL[:19][M33_TO_VTL19])
    phys_raw = np.repeat(M33_NEUTRAL[None, :], n200, axis=0)
    phys_raw[:, :19] = synth.validated_vtl19(phys_neu_vtl19)[VTL19_TO_M33_IDX][None, :]

    voiced = np.zeros(n200, dtype=bool)
    is_sil = np.zeros(n200, dtype=bool)
    oral_stop = np.zeros(n200, dtype=bool)
    nasal = np.zeros(n200, dtype=bool)
    span19 = M33_MAX[:19] - M33_MIN[:19]

    def ms2st(ms: float) -> int:
        return max(3, int(round(ms * 0.2)))

    lh_base = float(rng.uniform(-0.75, 0.75)) if rng.random() < 0.65 else float(rng.uniform(-0.15, 0.15))
    lh_slope = float(rng.uniform(-0.35, 0.35))
    lh_curve = np.clip(lh_base + lh_slope * np.linspace(-0.5, 0.5, n200), -0.88, 0.88)
    canon_raw[:, 19] = lh_curve
    phys_raw[:, 19] = lh_curve

    trx_bias = float(rng.uniform(-0.55, 0.55)) if rng.random() < 0.40 else 0.0
    try_bias = float(rng.uniform(-0.45, 0.45)) if rng.random() < 0.40 else 0.0

    def _transfer_pose(
        pose_jd2_m33_19: np.ndarray,
        base_pose_for_landmark: np.ndarray,
        vo_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        c_p = _clamp_posterior_wall_m33_19(pose_jd2_m33_19, bank.jd2_posterior, M33_MIN[:19], M33_MAX[:19])
        if vo_override is not None:
            c_p[IDX["VO"]] = vo_override

        # Select landmark index on clean unperturbed pose so wide_jaw_boost/noise never flips Voronoi cells
        ref_vtl19 = base_pose_for_landmark[M33_TO_VTL19]
        diff = (synth.transfer.source - ref_vtl19) / np.maximum(synth.transfer.src_max - synth.transfer.src_min, 1e-6)
        if "TRX" in synth.transfer.names and "TRY" in synth.transfer.names:
            diff[:, synth.transfer.names.index("TRX")] = 0.0
            diff[:, synth.transfer.names.index("TRY")] = 0.0
        lm_idx = int(np.argmin(np.linalg.norm(diff, axis=1)))
        mapped_vtl19 = synth.transfer.target[lm_idx] + (c_p[M33_TO_VTL19] - synth.transfer.source[lm_idx]) * synth.transfer.span_ratio
        mapped_vtl19 = synth.validated_vtl19(mapped_vtl19)
        p_m33_19 = mapped_vtl19[VTL19_TO_M33_IDX]
        if vo_override is not None and vo_override <= -0.05:
            p_m33_19[IDX["VO"]] = float(synth.tgt_min_vtl19[synth.vtl19_idx["VO"]])
        return c_p, p_m33_19

    n_vow = len(bank.resolved_m33_19["vowels"])
    n_app = len(bank.resolved_m33_19["approximants"])
    n_lat = len(bank.resolved_m33_19["laterals"])
    n_cl = len(bank.resolved_m33_19["closures"])
    n_fric = len(bank.resolved_m33_19["fricatives"])

    cur = 0
    if rng.random() < 0.65:
        d = ms2st(rng.uniform(45.0, 130.0))
        v0 = bank.resolved_m33_19["vowels"][int(rng.integers(n_vow))].copy()
        c0, p0 = _transfer_pose(v0, v0, vo_override=-0.1)
        canon_raw[:d, :19] = c0
        phys_raw[:d, :19] = p0
        is_sil[:d] = True
        cur = d

    next_vowel = True
    while cur < n200 - ms2st(85.0):
        if cur > ms2st(450.0) and rng.random() < 0.09:
            d = min(n200 - cur, ms2st(rng.uniform(80.0, 210.0)))
            canon_raw[cur : cur + d, :19] = canon_raw[max(0, cur - 1), :19]
            phys_raw[cur : cur + d, :19] = phys_raw[max(0, cur - 1), :19]
            is_sil[cur : cur + d] = True
            cur += d
            next_vowel = True
            continue

        if next_vowel:
            d = min(n200 - cur, ms2st(rng.uniform(90.0, 280.0)))
            if wide_jaw_boost and rng.random() < 0.22:
                vi = int(rng.choice(bank.low_vowel_idxs))
            else:
                vi = int(rng.integers(n_vow))
            base_pose = bank.resolved_m33_19["vowels"][vi].copy()
            pose = base_pose + rng.normal(0.0, 0.022 * span19)
            if pose[IDX["TCY"]] < -1.8 and pose[IDX["JA"]] > -3.2:
                pose[IDX["JA"]] = float(rng.uniform(-6.3, -4.0))
            elif wide_jaw_boost and rng.random() < 0.15:
                pose[IDX["JA"]] = float(np.clip(pose[IDX["JA"]] - rng.uniform(0.5, 1.5), -6.8, -0.5))
            vo_val = float(rng.uniform(0.25, 0.80)) if rng.random() < 0.16 else -0.1
            pose[IDX["TRX"]] += trx_bias
            pose[IDX["TRY"]] += try_bias
            c_p, p_p = _transfer_pose(pose, base_pose, vo_override=vo_val)
            canon_raw[cur : cur + d, :19] = c_p
            phys_raw[cur : cur + d, :19] = p_p
            voiced[cur : cur + d] = True
            cur += d
            next_vowel = bool(rng.random() < 0.30)
        else:
            r = rng.random()
            is_oral_cl = False
            is_nasal_cl = False
            if r < 0.24:
                d = min(n200 - cur, ms2st(rng.uniform(60.0, 145.0)))
                base_pose = bank.resolved_m33_19["approximants"][int(rng.integers(n_app))].copy()
                pose = base_pose + rng.normal(0.0, 0.015 * span19)
                vo_val = -0.1
                v_flag = True
            elif r < 0.42:
                d = min(n200 - cur, ms2st(rng.uniform(65.0, 145.0)))
                base_pose = bank.resolved_m33_19["laterals"][int(rng.integers(n_lat))].copy()
                pose = base_pose + rng.normal(0.0, 0.015 * span19)
                vo_val = -0.1
                v_flag = True
            elif r < 0.62:
                # Nasal closure: zero post-selection oral articulator noise so tight oral seal holds
                d = min(n200 - cur, ms2st(rng.uniform(65.0, 145.0)))
                pool = synth.phys_valid_closure_idxs
                ci = int(rng.choice(pool)) if len(pool) > 0 else int(rng.integers(n_cl))
                base_pose = bank.resolved_m33_19["closures"][ci].copy()
                pose = base_pose.copy()
                vo_val = float(rng.uniform(0.45, 0.90))
                v_flag = True
                is_nasal_cl = True
            elif r < 0.80:
                d = min(n200 - cur, ms2st(rng.uniform(70.0, 160.0)))
                base_pose = bank.resolved_m33_19["fricatives"][int(rng.integers(n_fric))].copy()
                pose = base_pose + rng.normal(0.0, 0.014 * span19)
                vo_val = -0.1
                v_flag = bool(rng.random() < 0.45)
            else:
                # Oral stop closure: >= 55 ms so ballistic tau (6-8.5 ms) guarantees tight seal <= 0.05 cm^2
                d = min(n200 - cur, ms2st(rng.uniform(55.0, 115.0)))
                pool = synth.phys_valid_closure_idxs
                ci = int(rng.choice(pool)) if len(pool) > 0 else int(rng.integers(n_cl))
                base_pose = bank.resolved_m33_19["closures"][ci].copy()
                pose = base_pose.copy()
                vo_val = -0.1
                v_flag = bool(rng.random() < 0.40)
                is_oral_cl = True

            if not (is_oral_cl or is_nasal_cl):
                pose[IDX["TRX"]] += 0.5 * trx_bias
                pose[IDX["TRY"]] += 0.5 * try_bias
            c_p, p_p = _transfer_pose(pose, base_pose, vo_override=vo_val)
            canon_raw[cur : cur + d, :19] = c_p
            phys_raw[cur : cur + d, :19] = p_p
            voiced[cur : cur + d] = v_flag
            if is_oral_cl:
                oral_stop[cur : cur + d] = True
            elif is_nasal_cl:
                nasal[cur : cur + d] = True
            cur += d
            next_vowel = True

    if cur < n200:
        canon_raw[cur:, :19] = canon_raw[max(0, cur - 1), :19]
        phys_raw[cur:, :19] = phys_raw[max(0, cur - 1), :19]
        is_sil[cur:] = True

    return canon_raw, phys_raw, voiced & (~is_sil), is_sil, oral_stop, nasal


def sample_anatomy_matched_f0(
    spec: NonUniformAnatomySpec,
    mode: str,
    n200: int,
    rng: np.random.Generator,
    *,
    decouple_f0: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Sample natural F0 contour matched to `spec.resolved_f0_hz()`, with continuous decoupling."""
    base_spk = spec.resolved_f0_hz()
    if decouple_f0:
        # Smooth inverse pitch probability without hard 175 Hz step; excludes falsetto/creaky
        p_high = float(np.clip(1.0 - (base_spk - 105.0) / 120.0, 0.12, 0.88))
        if float(rng.random()) < p_high:
            f0_lo, f0_hi = 180.0, 295.0
        else:
            f0_lo, f0_hi = 82.0, 155.0
    else:
        scale = float(np.clip(base_spk / 120.0, 0.72, 2.05))
        if mode == "falsetto":
            f0_lo, f0_hi = max(210.0, 230.0 * (0.75 + 0.35 * scale)), min(560.0, 390.0 * scale)
        elif mode == "creaky":
            f0_lo, f0_hi = max(50.0, 52.0 * (0.75 + 0.30 * scale)), min(260.0, 165.0 * scale)
        elif mode == "whispery":
            f0_lo = max(72.0, 0.78 * base_spk)
            f0_hi = min(340.0, 1.38 * base_spk)
        else:
            f0_lo = max(62.0, 0.70 * base_spk)
            f0_hi = min(380.0, 1.48 * base_spk)

    base = float(np.exp(rng.uniform(math.log(max(45.0, f0_lo)), math.log(max(f0_lo + 5.0, f0_hi)))))
    n_knots = int(rng.integers(4, 9))
    t_k = np.linspace(0.0, 1.0, n_knots)
    st_k = rng.uniform(-4.0, 4.0, size=n_knots) + np.linspace(0.7, -1.1, n_knots)
    st = np.interp(np.linspace(0.0, 1.0, n200), t_k, st_k)
    f0 = np.clip(base * (2.0 ** (st / 12.0)), 44.0, 580.0)
    return f0, f0_lo, f0_hi


def fill_source_dims(
    raw_canon: np.ndarray,
    raw_phys: np.ndarray,
    voiced: np.ndarray,
    is_sil: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> None:
    """Populate identical 13 G2019 source dims (`PR` in Pa) across canonical and physical buffers."""
    n200 = len(raw_canon)
    if mode == "modal":
        pr = rng.uniform(620.0, 1180.0)
        xb = rng.uniform(0.025, 0.068)
        xt = np.clip(xb + rng.uniform(-0.015, 0.015), -0.05, 0.30)
        ca = rng.uniform(0.005, 0.045)
        lag = rng.uniform(0.95, 1.65)
        ra = rng.uniform(0.82, 1.00)
        fl = rng.uniform(5.0, 28.0)
        dp_val = 0.0
        skew = rng.uniform(0.05, 0.28)
        reg = rng.uniform(0.05, 0.30)
        asp_g = rng.uniform(0.0, 0.08)
        asp_tilt = rng.uniform(-0.4, 0.4)
        shim_val = 0.0 if rng.random() < 0.72 else rng.uniform(5.0, 68.0)
    elif mode == "breathy":
        pr = rng.uniform(520.0, 1050.0)
        xb = rng.uniform(0.065, 0.140)
        xt = np.clip(xb + rng.uniform(-0.01, 0.03), -0.05, 0.30)
        ca = rng.uniform(0.06, 0.17)
        lag = rng.uniform(0.55, 1.25)
        ra = rng.uniform(0.45, 0.92)
        fl = rng.uniform(10.0, 38.0)
        dp_val = 0.0
        skew = rng.uniform(-0.25, 0.08)
        reg = rng.uniform(0.25, 0.65)
        asp_g = rng.uniform(0.32, 0.90)
        asp_tilt = rng.uniform(-0.85, 0.65)
        shim_val = 0.0 if rng.random() < 0.70 else rng.uniform(5.0, 60.0)
    elif mode == "whispery":
        pr = rng.uniform(550.0, 1080.0)
        xb = rng.uniform(0.085, 0.175)
        xt = np.clip(xb + rng.uniform(-0.01, 0.04), -0.05, 0.30)
        ca = rng.uniform(0.08, 0.20)
        lag = rng.uniform(0.45, 1.15)
        ra = rng.uniform(0.10, 0.42)
        fl = rng.uniform(12.0, 42.0)
        dp_val = 0.0
        skew = rng.uniform(-0.30, 0.05)
        reg = rng.uniform(0.35, 0.75)
        asp_g = rng.uniform(0.55, 0.95)
        asp_tilt = rng.uniform(-0.65, 0.70)
        shim_val = 0.0
    elif mode == "falsetto":
        pr = rng.uniform(550.0, 1180.0)
        xb = rng.uniform(0.045, 0.110)
        xt = np.clip(xb + rng.uniform(0.0, 0.03), -0.05, 0.30)
        ca = rng.uniform(0.03, 0.12)
        lag = rng.uniform(0.15, 0.85)
        ra = rng.uniform(0.45, 0.90)
        fl = rng.uniform(4.0, 24.0)
        dp_val = 0.0
        skew = rng.uniform(-0.35, 0.05)
        reg = rng.uniform(0.62, 0.96)
        asp_g = rng.uniform(0.08, 0.42)
        asp_tilt = rng.uniform(-0.2, 0.85)
        shim_val = rng.uniform(0.0, 14.0)
    elif mode == "pressed":
        pr = rng.uniform(850.0, 1460.0)
        xb = rng.uniform(-0.015, 0.025)
        xt = np.clip(xb + rng.uniform(-0.012, 0.012), -0.05, 0.30)
        ca = rng.uniform(-0.06, 0.015)
        lag = rng.uniform(1.45, 2.50)
        ra = rng.uniform(0.88, 1.00)
        fl = rng.uniform(5.0, 30.0)
        dp_val = 0.0 if rng.random() < 0.78 else rng.uniform(0.08, 0.38)
        skew = rng.uniform(0.20, 0.46)
        reg = rng.uniform(0.0, 0.22)
        asp_g = rng.uniform(0.0, 0.06)
        asp_tilt = rng.uniform(-0.3, 0.3)
        shim_val = 0.0 if dp_val > 0.0 or rng.random() < 0.72 else rng.uniform(6.0, 62.0)
    else:  # creaky (with occasional mid/high orthogonal SHIM x DP)
        pr = rng.uniform(480.0, 1020.0)
        xb = rng.uniform(-0.01, 0.04)
        xt = np.clip(xb + rng.uniform(-0.012, 0.015), -0.05, 0.30)
        ca = rng.uniform(-0.03, 0.035)
        lag = rng.uniform(1.25, 2.40)
        ra = rng.uniform(0.75, 1.00)
        fl = rng.uniform(12.0, 50.0)
        dp_val = rng.uniform(0.10, 0.65) if rng.random() < 0.80 else 0.0
        skew = rng.uniform(0.10, 0.42)
        reg = rng.uniform(0.0, 0.25)
        asp_g = rng.uniform(0.0, 0.14)
        asp_tilt = rng.uniform(-0.5, 0.3)
        shim_val = rng.uniform(0.0, 48.0)

    # Decouple mid-DP (0.08..0.45) cleanly onto 10% of modal clips with strict SHIM=0 (analogous to pack_b_dp_mid)
    if mode == "modal" and rng.random() < 0.10:
        dp_val = rng.uniform(0.08, 0.45)
        shim_val = 0.0

    t = np.linspace(0.0, 1.0, n200)
    pr_env = pr * (1.0 + 0.14 * np.sin(2.0 * np.pi * rng.uniform(0.7, 2.2) * t + rng.uniform(0.0, 6.28)))
    voiceless_obs = (~voiced) & (~is_sil)

    src_block = np.empty((n200, 13), dtype=np.float64)
    src_block[:, IDX["PR"] - 20] = np.where(
        voiced,
        np.clip(pr_env, 260.0, 1550.0),
        np.where(voiceless_obs, np.clip(0.85 * pr_env, 420.0, 1250.0), 0.0),
    )
    src_block[:, IDX["XB"] - 20] = np.where(voiced, xb, np.where(voiceless_obs, 0.17, 0.14))
    src_block[:, IDX["XT"] - 20] = np.where(voiced, xt, np.where(voiceless_obs, 0.17, 0.14))
    src_block[:, IDX["CA"] - 20] = np.where(voiced, ca, np.where(voiceless_obs, 0.12, 0.08))
    src_block[:, IDX["LAG"] - 20] = lag
    src_block[:, IDX["RA"] - 20] = np.where(voiced, ra, 0.0)
    src_block[:, IDX["FL"] - 20] = fl
    src_block[:, IDX["DP"] - 20] = np.where(voiced, dp_val, 0.0)
    src_block[:, IDX["SKEW"] - 20] = skew
    src_block[:, IDX["REG"] - 20] = reg
    src_block[:, IDX["ASP_G"] - 20] = np.where(voiced, asp_g, 0.0)
    src_block[:, IDX["ASP_TILT"] - 20] = asp_tilt
    src_block[:, IDX["SHIM"] - 20] = np.where(voiced, shim_val, 0.0)

    raw_canon[:, 20:] = src_block
    raw_phys[:, 20:] = src_block


def _restore_oral_stop_velic_seal(vo_col: np.ndarray, oral_stop_200: np.ndarray, vo_closed: float) -> np.ndarray:
    """Enforce zero velopharyngeal leakage during oral stop closures with 25 ms cosine ramp outside."""
    out = vo_col.copy()
    if not np.any(oral_stop_200):
        return out
    out[oral_stop_200] = vo_closed
    n = len(out)
    # Smooth 5-step (25 ms) cosine release ONLY on non-oral-stop frames bordering oral stops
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
    """Apply exact Xu Yi 3rd-order critically damped ZOH IIR qTA with symmetric C^2 closure ramp."""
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
    if shift > 0 and shift < len(lf0):
        lf0_s = np.concatenate([lf0[shift:], np.full(shift, lf0[-1], dtype=np.float64)])
    else:
        lf0_s = lf0
    f0_sm = np.exp(qta_3rd_order_1d(lf0_s, 0.005, 0.016))
    return out200, np.clip(f0_sm, 44.0, 580.0)


def precompute_morphed_tubes_and_render(
    synth: NonUniformM33Synth,
    m33_phys_200: np.ndarray,
    f0_200: np.ndarray,
    is_closure_200: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Compute physical 50-section tubes on active morphed speaker and render via AVX2 vtlSynthesizeM33Batch.

    Also verifies dynamic oral closure constriction at each closure midpoint using exact `area_seq[:, 18:]`.
    """
    n200 = len(m33_phys_200)
    n50 = n200 // 4
    anchor_set = set(range(0, n200, 4))
    anchor_set.add(n200 - 1)
    if np.any(is_closure_200):
        # Compute exact 200 Hz VTL tubes across closures & boundaries so linear interpolation never smears releases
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
            t0, t1 = anchor_tubes[a0], anchor_tubes[a1]
            if t0 is t1:
                len_seq[dst], area_seq[dst], art_seq[dst], ext_seq[dst] = t0["lengths"], t0["areas"], t0["articulators"], t0["extras"]
            else:
                w = (k - a0) / (a1 - a0)
                len_seq[dst] = t0["lengths"] * (1.0 - w) + t1["lengths"] * w
                area_seq[dst] = t0["areas"] * (1.0 - w) + t1["areas"] * w
                art_seq[dst] = t0["articulators"] if w < 0.5 else t1["articulators"]
                ext_seq[dst] = t0["extras"] * (1.0 - w) + t1["extras"] * w
        if k % 4 == 2 and (k // 4) < n50:
            ar = np.maximum(0.0, area_seq[dst])
            areas_phys_50[k // 4] = (ar if len(ar) == 65 else np.interp(synth._x65, synth._x50, ar)).astype(np.float16)

    # Check dynamic physical closure seal at midpoint of each closure span (tubelet index >= 18)
    worst_cl_mid_area: float | None = None
    if np.any(is_closure_200):
        padded = np.concatenate(([False], is_closure_200, [False]))
        starts = np.flatnonzero(padded[1:] & (~padded[:-1]))
        ends = np.flatnonzero((~padded[1:]) & padded[:-1])
        mids = [(s + e) // 2 for s, e in zip(starts, ends) if (e - s) >= 4]
        if mids:
            mid_mins = [float(np.min(area_seq[PREROLL_200HZ + m, 18:])) for m in mids]
            worst_cl_mid_area = float(max(mid_mins))

    pre_m33 = np.repeat(m33_phys_200[[0]], PREROLL_200HZ, axis=0)
    n_ramp = min(12, PREROLL_200HZ)
    ramp = np.linspace(0.0, 1.0, n_ramp)
    pre_m33[:n_ramp, IDX["PR"]] *= ramp * ramp * (3.0 - 2.0 * ramp)
    pre_f0 = np.full(PREROLL_200HZ, float(f0_200[0]), dtype=np.float64)

    full_m33 = np.concatenate([pre_m33, m33_phys_200], axis=0)
    full_f0 = np.clip(np.concatenate([pre_f0, f0_200], axis=0), 42.0, 585.0)

    # CRITICAL CONTRACT GUARD: UI/M33 contract pressure in Pa [0..1600]; native G2019 boundary expects dPa = Pa * 10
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


_W_SYNTH: NonUniformM33Synth | None = None
_W_BANK: CanonicalJD2StateBank | None = None
_W_DPDF_SESS = None
_W_DPDF_FN = None
_W_SURVIVAL_FN = None
_W_NOISE_FN = None


def _cleanup_worker() -> None:
    global _W_SYNTH, _W_DPDF_SESS
    if _W_SYNTH is not None:
        try:
            _W_SYNTH.close()
        except Exception:
            pass
        _W_SYNTH = None
    _W_DPDF_SESS = None


def _init_dpdfnet_direct() -> None:
    global _W_DPDF_SESS, _W_DPDF_FN, _W_SURVIVAL_FN, _W_NOISE_FN
    if not DPDFNET_ONNX_PATH.is_file():
        raise FileNotFoundError(f"Missing DPDFNet ONNX: {DPDFNET_ONNX_PATH}")
    if not PTB_NEURAL_PY.is_file():
        raise FileNotFoundError(f"Missing PTB acoustic neural.py: {PTB_NEURAL_PY}")
    import onnxruntime as ort
    from input_robustness import add_colored_noise_np, verify_dpdfnet_survival

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    _W_DPDF_SESS = ort.InferenceSession(str(DPDFNET_ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])

    spec = importlib.util.spec_from_file_location("_d1_ptb_neural", str(PTB_NEURAL_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _W_DPDF_FN = mod.dpdfnet
    _W_SURVIVAL_FN = verify_dpdfnet_survival
    _W_NOISE_FN = add_colored_noise_np


def _init_worker(bank: CanonicalJD2StateBank, enable_dpdf: bool) -> None:
    global _W_SYNTH, _W_BANK, _W_NOISE_FN
    _silence_native_worker_stdout()
    _W_BANK = bank
    _W_SYNTH = NonUniformM33Synth(DLL_PATH, section_count=65)
    from input_robustness import add_colored_noise_np
    _W_NOISE_FN = add_colored_noise_np
    if enable_dpdf:
        _init_dpdfnet_direct()
    atexit.register(_cleanup_worker)


def _sample_profile_for_shard(shard_idx: int, forced_profile: str | None = None) -> tuple[NonUniformAnatomySpec, str, str]:
    """Deterministic speaker-disjoint anatomy & split assignment matching Core 2.0 42/38/20 + continuum mix."""
    mod = shard_idx % 17
    split = "dev" if mod == 5 else "test" if mod == 13 else "train"
    rng = np.random.default_rng([SEED_BASE, shard_idx, 991])
    if forced_profile is not None:
        profile = forced_profile
    else:
        r = float(rng.random())
        if r < 0.36:
            profile = "female"
        elif r < 0.68:
            profile = "male"
        elif r < 0.84:
            profile = "short_pharynx"
        else:
            profile = "continuum"
    spec = sample_nonuniform_anatomy(rng, profile=profile)
    return spec, profile, split


def _peak_normalize_085(wav: np.ndarray) -> np.ndarray:
    pk = float(np.max(np.abs(wav)))
    if pk <= 1e-6:
        return wav
    return (wav * (0.85 / pk)).astype(np.float32)


def _bark_hz(hz: float) -> float:
    return 26.81 * hz / (1960.0 + hz) - 0.53


def _triangle_area_bark2(vf: dict[str, list[float]]) -> float | None:
    if not all(k in vf and len(vf[k]) >= 2 for k in ("i", "a", "u")):
        return None
    p1 = (_bark_hz(vf["i"][0]), _bark_hz(vf["i"][1]))
    p2 = (_bark_hz(vf["a"][0]), _bark_hz(vf["a"][1]))
    p3 = (_bark_hz(vf["u"][0]), _bark_hz(vf["u"][1]))
    return round(0.5 * abs(p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1])), 4)


def generate_one_shard(task: dict[str, Any]) -> dict[str, Any]:
    global _W_SYNTH, _W_BANK, _W_DPDF_SESS, _W_DPDF_FN, _W_SURVIVAL_FN, _W_NOISE_FN
    assert _W_SYNTH is not None and _W_BANK is not None

    shard_idx = int(task["shard_idx"])
    clips_per_shard = int(task["clips"])
    frames_50 = int(task["frames"])
    out_dir = Path(task["out_dir"])
    dpdf_prob = float(task.get("dpdf_prob", 0.10))
    noise_prob = float(task.get("noise_prob", 0.0))

    shard_dir = out_dir / f"shard-{shard_idx:06d}"
    npz_path = shard_dir / "arrays.npz"
    meta_path = shard_dir / "meta.json"
    if (not task.get("overwrite")) and npz_path.is_file() and meta_path.is_file() and npz_path.stat().st_size >= 4096:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("format") == "m33_nonuniform_v2"
                and int(meta.get("clips", -1)) == clips_per_shard
                and int(meta.get("frames", -1)) == frames_50
            ):
                meta["_cached"] = True
                return meta
        except (OSError, ValueError, TypeError):
            pass

    spec, profile, split = _sample_profile_for_shard(shard_idx, forced_profile=task.get("forced_profile"))
    _W_SYNTH.load_speaker(spec, _W_BANK)

    rng = np.random.default_rng([SEED_BASE, shard_idx, 773])
    n_samples = frames_50 * HOP_16K

    pcm_arr = np.empty((clips_per_shard, n_samples), dtype=np.int16)
    scale_arr = np.empty(clips_per_shard, dtype=np.float32)
    aug_arr = np.empty(clips_per_shard, dtype=np.uint8)
    m33_arr = np.empty((clips_per_shard, frames_50, 33), dtype=np.float32)
    phys20_arr = np.empty((clips_per_shard, frames_50, 20), dtype=np.float32)
    f0_arr = np.empty((clips_per_shard, frames_50), dtype=np.float32)
    vf0_arr = np.empty((clips_per_shard, frames_50), dtype=bool)
    closure_arr = np.empty((clips_per_shard, frames_50), dtype=bool)
    areas_canon_arr = np.empty((clips_per_shard, frames_50, 65), dtype=np.float32)
    areas_phys_arr = np.empty((clips_per_shard, frames_50, 65), dtype=np.float16)

    anchor_id = 1.0 if spec.male_anchor == "M01" else 0.0
    anatomy_vec = np.array(
        [
            float(spec.pharynx_morph),
            float(spec.oral_morph),
            float(spec.palate_height_scale),
            float(spec.palate_angle_delta_deg),
            float(spec.resolved_f0_hz()),
            float(_W_SYNTH.neutral_vtl_cm),
            float(_W_SYNTH.pharynx_len_cm),
            float(_W_SYNTH.oral_len_cm),
            anchor_id,
            float(_W_SYNTH.palate_mean_height_cm),
            float(_W_SYNTH.palate_mean_angle_deg),
        ],
        dtype=np.float32,
    )
    anatomy_arr = np.repeat(anatomy_vec[None, :], clips_per_shard, axis=0)
    tags_list: list[str] = []

    phys_lo = M33_MIN.copy()
    phys_hi = M33_MAX.copy()
    phys_lo[:19] = _W_SYNTH.tgt_min_m33_19
    phys_hi[:19] = _W_SYNTH.tgt_max_m33_19

    rejections = 0
    dpdf_fallbacks = 0
    written = 0
    rms_sum = 0.0
    closure_mid_areas: list[float] = []
    closure_pass_spans = 0
    closure_total_spans = 0
    max_second_diff_norm = 0.0
    span20 = np.maximum(M33_MAX[:20] - M33_MIN[:20], 1e-6)
    f0_clip_means: list[float] = []

    while written < clips_per_shard:
        last_err = None
        for _attempt in range(30):
            try:
                canon_raw, phys_raw, voiced, is_sil, oral_stop, nasal = build_dual_space_articulation(
                    _W_SYNTH, _W_BANK, frames_50, rng, wide_jaw_boost=True,
                )
                is_cl = oral_stop | nasal
                decouple_f0 = bool(rng.random() < 0.24)
                if decouple_f0:
                    mode = str(rng.choice(["modal", "breathy", "pressed"], p=[0.54, 0.24, 0.22]))
                else:
                    mode = str(rng.choice(
                        ["modal", "breathy", "whispery", "falsetto", "pressed", "creaky"],
                        p=[0.42, 0.16, 0.07, 0.10, 0.13, 0.12],
                    ))
                fill_source_dims(canon_raw, phys_raw, voiced, is_sil, mode, rng)
                f0_raw, _, _ = sample_anatomy_matched_f0(spec, mode, frames_50 * 4, rng, decouple_f0=decouple_f0)

                canon_200, f0_sm = smooth_xu_yi_qta_200hz(
                    canon_raw, is_cl, oral_stop, f0_raw, lo_vec=M33_MIN, hi_vec=M33_MAX,
                )
                canon_200[:, :19] = _clamp_posterior_wall_m33_19(
                    canon_200[:, :19], _W_BANK.jd2_posterior, M33_MIN[:19], M33_MAX[:19],
                )
                phys_200, _ = smooth_xu_yi_qta_200hz(
                    phys_raw, is_cl, oral_stop, f0_raw, lo_vec=phys_lo, hi_vec=phys_hi,
                )
                phys_200[:, :19] = _clamp_posterior_wall_m33_19(
                    phys_200[:, :19], _W_SYNTH.posterior, _W_SYNTH.tgt_min_m33_19, _W_SYNTH.tgt_max_m33_19,
                )

                clip_seed = int(rng.integers(100, 2**31 - 1))
                wav_clean, ar_phys50, worst_cl_mid = precompute_morphed_tubes_and_render(
                    _W_SYNTH, phys_200, f0_sm, is_cl, clip_seed,
                )
                if worst_cl_mid is not None:
                    closure_total_spans += 1
                    if worst_cl_mid > 0.05:
                        rejections += 1
                        continue
                    closure_pass_spans += 1
                    closure_mid_areas.append(worst_cl_mid)

                if len(wav_clean) != n_samples or not np.all(np.isfinite(wav_clean)):
                    rejections += 1
                    continue
                rms = float(np.sqrt(np.mean(wav_clean ** 2)))
                pk_c = float(np.max(np.abs(wav_clean)))
                rms_floor = 0.0012 if mode in ("breathy", "whispery") else 0.0025
                if rms < rms_floor or pk_c < 1e-4 or not np.isfinite(pk_c):
                    rejections += 1
                    continue

                n50 = frames_50
                m33_50 = canon_200[: n50 * 4].reshape(n50, 4, 33).mean(axis=1).astype(np.float32)
                phys20_50 = phys_200[: n50 * 4, :20].reshape(n50, 4, 20).mean(axis=1).astype(np.float32)
                f0_50 = np.exp(np.log(np.maximum(f0_sm[: n50 * 4], 15.0)).reshape(n50, 4).mean(axis=1)).astype(np.float32)
                vf0_50 = (voiced[: n50 * 4].reshape(n50, 4).mean(axis=1) >= 0.5) & (m33_50[:, IDX["PR"]] > 150.0) & (m33_50[:, IDX["RA"]] > 0.1)
                cl_50 = is_cl[: n50 * 4].reshape(n50, 4).mean(axis=1) >= 0.5

                # Canonical JD2 65-section areas aligned 1-to-1 with m33 & Tract2Area-Proxy v2
                ar_canon50 = _W_SYNTH.compute_canonical_jd2_areas65(canon_200)

                if (
                    np.any((m33_50 < M33_MIN - 1e-4) | (m33_50 > M33_MAX + 1e-4))
                    or not np.all(np.isfinite(ar_canon50))
                    or not np.all(np.isfinite(ar_phys50))
                ):
                    rejections += 1
                    continue

                r_aug = float(rng.random())
                wav_out = wav_clean
                aug_mode = 0
                if r_aug < dpdf_prob and _W_DPDF_SESS is not None and _W_DPDF_FN is not None and _W_SURVIVAL_FN is not None:
                    # Peak-normalize to 0.85 before DPDFNet (matching Stage 3 flywheel) so quiet clips don't drop
                    clean_norm = _peak_normalize_085(wav_clean)
                    d_rng = np.random.default_rng(clip_seed ^ 0x9E3779B9)
                    inp = clean_norm
                    if _W_NOISE_FN is not None and bool(d_rng.random() < 0.5):
                        inp = _W_NOISE_FN(clean_norm, snr_db=float(d_rng.uniform(12.0, 24.0)), rng=d_rng)
                    den = _W_DPDF_FN(inp, SR_16K, _W_DPDF_SESS)
                    if den is not None and len(den) >= n_samples // 2 and np.all(np.isfinite(den)):
                        den = np.pad(den, (0, n_samples - len(den))) if len(den) < n_samples else den[:n_samples]
                        ok_surv, _ = _W_SURVIVAL_FN(clean_norm, den, sr=SR_16K)
                        if ok_surv and float(np.max(np.abs(den))) > 1e-4:
                            wav_out = den.astype(np.float32)
                            aug_mode = 2
                        else:
                            dpdf_fallbacks += 1
                    else:
                        dpdf_fallbacks += 1
                elif r_aug < dpdf_prob + noise_prob and _W_NOISE_FN is not None:
                    wav_out = _W_NOISE_FN(wav_clean, snr_db=float(rng.uniform(12.0, 24.0)), rng=rng)
                    aug_mode = 1

                pk = float(np.max(np.abs(wav_out)))
                if pk < 1e-4 or not np.all(np.isfinite(wav_out)):
                    rejections += 1
                    continue

                scale = pk / 32767.0
                pcm_arr[written] = np.clip(np.round(wav_out / scale), -32767, 32767).astype(np.int16)
                scale_arr[written] = scale
                aug_arr[written] = aug_mode
                m33_arr[written] = np.clip(m33_50, M33_MIN, M33_MAX)
                phys20_arr[written] = phys20_50
                f0_arr[written] = f0_50
                vf0_arr[written] = vf0_50
                closure_arr[written] = cl_50
                areas_canon_arr[written] = np.maximum(ar_canon50, 0.0)
                areas_phys_arr[written] = ar_phys50
                tag = f"{profile}_{spec.male_anchor}_{mode}" + ("_decoupled" if decouple_f0 else "")
                tags_list.append(tag[:47])

                rms_sum += float(np.sqrt(np.mean(wav_out ** 2)))
                if np.any(vf0_50):
                    f0_clip_means.append(float(np.mean(f0_50[vf0_50])))
                if len(m33_50) >= 3:
                    d2n = float(np.max(np.abs(np.diff(m33_50[:, :20], n=2, axis=0)) / span20[None, :]))
                    if d2n > max_second_diff_norm:
                        max_second_diff_norm = d2n

                written += 1
                break
            except Exception as exc:
                last_err = repr(exc)
                rejections += 1
        else:
            raise RuntimeError(f"Too many rejections in shard {shard_idx} ({spec}): {last_err}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / f".shard-{shard_idx:06d}-{uuid4().hex[:8]}.partial"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    tmp_npz = tmp_dir / "arrays.npz"
    np.savez(
        tmp_npz,
        pcm=pcm_arr,
        pcm_scale=scale_arr,
        aug_mode=aug_arr,
        m33=m33_arr,
        m33_physical_tract20=phys20_arr,
        f0_hz=f0_arr,
        valid_f0=vf0_arr,
        is_closure=closure_arr,
        areas65=areas_canon_arr,
        areas65_physical=areas_phys_arr,
        anatomy_meta=anatomy_arr,
        tags=np.asarray(tags_list, dtype="<U48"),
    )
    with tmp_npz.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    hours = clips_per_shard * frames_50 * 0.02 / 3600.0
    med_cl_area = float(np.median(closure_mid_areas)) if closure_mid_areas else None
    meta = {
        "source_family": "m33_nonuniform_v2",
        "format": "m33_nonuniform_v2",
        "supervised_mask_33": [1] * 33,
        "pack": "nonuniform_v2",
        "index": shard_idx,
        "profile": profile,
        "male_anchor": spec.male_anchor,
        "split": split,
        "clips": clips_per_shard,
        "frames": frames_50,
        "hours": round(hours, 6),
        "rejections": rejections,
        "dpdf_fallbacks": dpdf_fallbacks,
        "mean_rms": round(rms_sum / max(1, clips_per_shard), 5),
        "mean_f0_hz": round(float(np.mean(f0_clip_means)), 2) if f0_clip_means else spec.resolved_f0_hz(),
        "closure_pass_spans": closure_pass_spans,
        "closure_total_spans": closure_total_spans,
        "median_closure_min_area_cm2": round(med_cl_area, 5) if med_cl_area is not None else None,
        "max_qta_2nd_diff_norm_tract20": round(max_second_diff_norm, 5),
        "anatomy": {
            "male_anchor_id": anchor_id,
            "pharynx_morph": spec.pharynx_morph,
            "oral_morph": spec.oral_morph,
            "palate_height_scale": spec.palate_height_scale,
            "palate_angle_delta_deg": spec.palate_angle_delta_deg,
            "resolved_f0_hz": spec.resolved_f0_hz(),
            "neutral_vtl_cm": round(_W_SYNTH.neutral_vtl_cm, 3),
            "pharynx_len_cm": round(_W_SYNTH.pharynx_len_cm, 3),
            "oral_len_cm": round(_W_SYNTH.oral_len_cm, 3),
            "palate_mean_height_cm": round(_W_SYNTH.palate_mean_height_cm, 3),
            "palate_mean_angle_deg": round(_W_SYNTH.palate_mean_angle_deg, 2),
        },
        "triangle_area_bark2": _triangle_area_bark2(_W_SYNTH.vowel_formants),
        "vowel_formants_hz": _W_SYNTH.vowel_formants,
        "sha256": sha,
        "path": str(npz_path),
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if shard_dir.exists():
        bak_dir = out_dir / f".shard-{shard_idx:06d}-old-{uuid4().hex[:6]}"
        shutil.move(str(shard_dir), str(bak_dir))
        shutil.rmtree(bak_dir, ignore_errors=True)
    for attempt in range(4):
        try:
            tmp_dir.replace(shard_dir)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(0.05)
    return meta


def plan_tasks(target_hours: float, smoke: bool, out_dir: Path, dpdf_prob: float, noise_prob: float) -> list[dict[str, Any]]:
    if smoke:
        # Balanced 9-speaker set spanning all profiles cleanly within <= 60 s
        smoke_profiles = [
            "female", "female", "female",
            "male", "male", "male",
            "short_pharynx", "short_pharynx", "continuum",
        ]
        return [
            {
                "shard_idx": i,
                "forced_profile": prof,
                "clips": 5,
                "frames": 100,  # 2.0 s -> 45 clips (90 s audio) across 9 unique anatomies
                "out_dir": str(out_dir),
                "dpdf_prob": dpdf_prob,
                "noise_prob": noise_prob,
                "overwrite": True,
            }
            for i, prof in enumerate(smoke_profiles)
        ]
    mean_h_per_shard = CLIPS_PER_SHARD * (sum(DURATION_FRAME_CHOICES) / len(DURATION_FRAME_CHOICES)) * 0.02 / 3600.0
    n_shards = max(10, int(math.ceil(target_hours / mean_h_per_shard)))
    return [
        {
            "shard_idx": i,
            "clips": CLIPS_PER_SHARD,
            "frames": DURATION_FRAME_CHOICES[i % len(DURATION_FRAME_CHOICES)],
            "out_dir": str(out_dir),
            "dpdf_prob": dpdf_prob,
            "noise_prob": noise_prob,
        }
        for i in range(n_shards)
    ]


def _atomic_json(path: Path, obj: dict[str, Any], *, strict: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(4):
        try:
            tmp.replace(path)
            return
        except OSError:
            if attempt == 3 and strict:
                raise
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


def _compute_live_vowel_and_anatomy(results: list[dict[str, Any]], now: float, rej_rate: float) -> dict[str, Any]:
    """Build exact schema expected by `experiments/m33_v2/m33_monitor.py::_load_vowels_and_anatomy`."""
    recent = results[-300:]
    points = []
    speakers = []
    fem_tri = []
    male_tri = []
    f0_by_prof: dict[str, list[float]] = {}
    prof_counts: dict[str, int] = {}
    qta_diffs: list[float] = []
    cl_pass_tot = 0
    cl_span_tot = 0
    cl_areas: list[float] = []

    for m in results:
        p = str(m.get("profile", "male"))
        prof_counts[p] = prof_counts.get(p, 0) + 1
        if is_num(m.get("max_qta_2nd_diff_norm_tract20")):
            qta_diffs.append(float(m["max_qta_2nd_diff_norm_tract20"]))
        cl_pass_tot += int(m.get("closure_pass_spans", 0))
        cl_span_tot += int(m.get("closure_total_spans", 0))
        if m.get("median_closure_min_area_cm2") is not None:
            cl_areas.append(float(m["median_closure_min_area_cm2"]))
        f0_v = m.get("mean_f0_hz") or (m.get("anatomy") or {}).get("resolved_f0_hz")
        if is_num(f0_v):
            f0_by_prof.setdefault(p, []).append(float(f0_v))

    for m in recent:
        anat = m.get("anatomy") or {}
        prof = str(m.get("profile", "male"))
        speakers.append({
            "pharynx_morph": anat.get("pharynx_morph", 0.0),
            "oral_morph": anat.get("oral_morph", 0.0),
            "palate_height_scale": anat.get("palate_height_scale", 1.0),
            "f0_hz": anat.get("resolved_f0_hz", 120.0),
            "neutral_vtl_cm": anat.get("neutral_vtl_cm", 16.35),
            "profile": prof,
        })
        tri = m.get("triangle_area_bark2")
        if is_num(tri):
            if prof in ("female", "short_pharynx") or float(anat.get("pharynx_morph", 0.0)) >= 0.70:
                fem_tri.append(float(tri))
            elif prof == "male":
                male_tri.append(float(tri))
        vf = m.get("vowel_formants_hz") or {}
        for sym in ("i", "a", "u", "e", "o"):
            arr = vf.get(sym)
            if isinstance(arr, list) and len(arr) >= 2:
                points.append({
                    "f1_hz": arr[0],
                    "f2_hz": arr[1],
                    "sym": sym,
                    "profile": prof,
                })

    f0_profiles = {
        k: {
            "count": len(vals),
            "median": round(float(np.median(vals)), 1),
            "p10": round(float(np.percentile(vals, 10)), 1),
            "p90": round(float(np.percentile(vals, 90)), 1),
            "mean_hz": round(float(np.mean(vals)), 1),
            "p10_hz": round(float(np.percentile(vals, 10)), 1),
            "p90_hz": round(float(np.percentile(vals, 90)), 1),
        }
        for k, vals in f0_by_prof.items() if vals
    }
    med_cl = round(float(np.median(cl_areas)), 5) if cl_areas else None
    cl_hit = round(float(cl_pass_tot) / max(1, cl_span_tot), 4) if cl_span_tot > 0 else 1.0

    return {
        "updated_at": round(now, 3),
        "points": points[-500:],
        "speakers": speakers[-400:],
        "stats": {
            "female_triangle_bark2": round(float(np.mean(fem_tri)), 2) if fem_tri else None,
            "male_triangle_bark2": round(float(np.mean(male_tri)), 2) if male_tri else None,
            "point_count": len(points),
        },
        "profile_counts": prof_counts,
        "f0_profiles": f0_profiles,
        "qta": {
            "order": 3,
            "jerk_p50": round(float(np.median(qta_diffs)), 4) if qta_diffs else None,
            "jerk_p95": round(float(np.percentile(qta_diffs, 95)), 4) if qta_diffs else None,
            "max_2nd_diff_norm_p95": round(float(np.percentile(qta_diffs, 95)), 4) if qta_diffs else None,
        },
        "stop_closure": {
            "threshold_cm2": 0.05,
            "pass_rate": cl_hit,
            "min_area_cm2_p50": med_cl,
            "median_min_area_cm2": med_cl,
            "hit_rate": cl_hit,
        },
        "gates": {
            "reject_rate": round(rej_rate, 5),
            "accept_rate": round(max(0.0, 1.0 - rej_rate), 5),
            "nonfinite_count": 0,
            "cholesky_failures": 0,
        },
    }


def is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def flush_live_telemetry(
    out_dir: Path,
    results: list[dict[str, Any]],
    total_hours: float,
    new_hours: float,
    target_hours: float,
    done: int,
    total_tasks: int,
    start_ts: float,
    smoke: bool,
) -> None:
    now = time.time()
    elapsed = max(1e-3, now - start_ts)
    rate_h_per_hr = new_hours / (elapsed / 3600.0) if (elapsed > 4.0 and new_hours > 0.0) else 0.0
    eta_min = ((max(0.0, target_hours - total_hours) / rate_h_per_hr) * 60.0) if rate_h_per_hr > 0.05 else None
    tot_rej = sum(int(m.get("rejections", 0)) for m in results)
    tot_clips = sum(int(m.get("clips", 0)) for m in results)
    rej_rate = float(tot_rej) / max(1, tot_clips + tot_rej)

    if not smoke:
        v_stats = _compute_live_vowel_and_anatomy(results, now, rej_rate)
        prog = {
            "updated_at": round(now, 3),
            "step_id": "D1",
            "total_hours": round(total_hours, 4),
            "target_hours": round(target_hours, 2),
            "shards_done": done,
            "shards_total": total_tasks,
            "speakers_done": done,
            "rate_hours_per_hour": round(rate_h_per_hr, 2),
            "eta_minutes": round(eta_min, 1) if eta_min is not None else None,
            "reject_rate": round(rej_rate, 5),
            "median_closure_min_area_cm2": v_stats["stop_closure"]["median_min_area_cm2"],
        }
        _atomic_json(out_dir / "progress.json", prog)
        _atomic_json(out_dir / "vowel_stats.json", v_stats)

        is_done = done >= total_tasks
        pct = min(100.0, 100.0 * total_hours / max(1e-6, target_hours))
        update_core2_status(
            current_stage="D1",
            stage_title=f"D1 · 3-DOF 非等比多解剖 + 许毅三阶临界阻尼 qTA 语料 ({target_hours:.0f} h)",
            current_activity=(
                f"Step D1 已完成（{total_hours:.2f} h / {done} 异构说话人分片）"
                if is_done
                else f"正在多核合成 Step D1：{total_hours:.2f} / {target_hours:.0f} h（{done}/{total_tasks} 说话人 · {rate_h_per_hr:.1f} h/h）"
            ),
            activity_state="done" if is_done else "running",
            stage_updates={
                "D1": {
                    "state": "done" if is_done else "now",
                    "pct": round(pct, 2),
                    "detail": f"{total_hours:.1f}/{target_hours:.0f}h · {done} spk",
                }
            },
            active_datagen={
                "step_id": "D1",
                "script": "generate_m33_nonuniform_anatomy.py",
                "status": "completed" if is_done else "running",
                "hours_done": round(total_hours, 4),
                "hours_target": round(target_hours, 2),
                "shards_done": done,
                "shards_target": total_tasks,
                "speakers_done": done,
                "rate_h_per_h": round(rate_h_per_hr, 2),
                "eta_minutes": round(eta_min, 1) if eta_min is not None else None,
                "reject_rate": round(rej_rate, 5),
                "out_dir": str(out_dir),
            },
            event_text=f"Step D1 完成：{total_hours:.2f} h / {done} 异构说话人分片" if is_done else None,
            event_level="ok" if is_done else "info",
        )


def write_final_manifest(out_dir: Path, results: list[dict[str, Any]]) -> None:
    by_profile: dict[str, int] = {}
    by_split_sum: dict[str, float] = {}
    total_h = 0.0
    total_clips = 0
    for m in results:
        h = float(m["hours"])
        total_h += h
        total_clips += int(m["clips"])
        prof = str(m.get("profile", "unknown"))
        by_profile[prof] = by_profile.get(prof, 0) + 1
        sp = str(m.get("split", "train"))
        by_split_sum[sp] = by_split_sum.get(sp, 0.0) + h
    by_split = {sp: round(val, 4) for sp, val in by_split_sum.items()}
    manifest = {
        "schema_version": "core2_nonuniform_v1",
        "source_family": "m33_nonuniform_v2",
        "format": "m33_nonuniform_v2",
        "supervised_mask_33": [1] * 33,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_shards": len(results),
        "total_clips": total_clips,
        "total_hours": round(total_h, 4),
        "shards_by_profile": by_profile,
        "hours_by_split": by_split,
        "shards": sorted(
            [
                {
                    "source_family": "m33_nonuniform_v2",
                    "format": "m33_nonuniform_v2",
                    "supervised_mask_33": [1] * 33,
                    "index": m["index"],
                    "split": m["split"],
                    "profile": m["profile"],
                    "male_anchor": m["male_anchor"],
                    "clips": m["clips"],
                    "frames": m["frames"],
                    "hours": m["hours"],
                    "sha256": m["sha256"],
                    "path": m["path"],
                    "anatomy": m["anatomy"],
                }
                for m in results
            ],
            key=lambda x: x["index"],
        ),
    }
    _atomic_json(out_dir / "manifest_nonuniform.json", manifest, strict=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-hours", type=float, default=160.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--dpdf-prob", type=float, default=0.10)
    parser.add_argument("--noise-prob", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.smoke and out_dir == OUT_ROOT:
        out_dir = ROOT / "outputs" / "smoke_core2_d1"

    # Fail-fast verify bank & direct DPDFNet availability once in main() before spawning workers
    bank = CanonicalJD2StateBank()
    enable_dpdf = args.dpdf_prob > 0.0
    if enable_dpdf and not DPDFNET_ONNX_PATH.is_file():
        raise FileNotFoundError(f"DPDFNet ONNX missing: {DPDFNET_ONNX_PATH}")

    tasks = plan_tasks(args.target_hours, args.smoke, out_dir, args.dpdf_prob, args.noise_prob)
    total_tasks = len(tasks)
    results: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    total_h = 0.0

    if not args.smoke and out_dir.is_dir():
        for p_dir in out_dir.glob("*.partial"):
            if p_dir.is_dir():
                shutil.rmtree(p_dir, ignore_errors=True)
        for p_dir in out_dir.glob(".shard-*-old-*"):
            if p_dir.is_dir():
                shutil.rmtree(p_dir, ignore_errors=True)
        for t in tasks:
            sd = out_dir / f"shard-{int(t['shard_idx']):06d}"
            npzp = sd / "arrays.npz"
            mp = sd / "meta.json"
            if npzp.is_file() and mp.is_file() and npzp.stat().st_size >= 4096:
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                    if (
                        meta.get("format") == "m33_nonuniform_v2"
                        and int(meta.get("clips", -1)) == int(t["clips"])
                        and int(meta.get("frames", -1)) == int(t["frames"])
                    ):
                        meta["_cached"] = True
                        results.append(meta)
                        total_h += float(meta["hours"])
                        continue
                except (OSError, ValueError, TypeError):
                    pass
            pending.append(t)
    else:
        pending = tasks

    done = len(results)
    max_w = max(1, min(args.workers, (os.cpu_count() or 8) - 2))
    workers = max(1, min(max_w, len(pending))) if pending else 1
    start_ts = time.time()
    new_h = 0.0
    last_flush = 0.0

    if not args.smoke:
        flush_live_telemetry(out_dir, results, total_h, new_h, args.target_hours, done, total_tasks, start_ts, smoke=False)
        append_core2_event(
            f"启动 Step D1 ({workers} 进程): 目标 {args.target_hours:.1f} h / {total_tasks} 说话人分片 (已缓存 {done} 分片 / {total_h:.2f} h)",
            stage="D1",
        )

    if pending:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(bank, enable_dpdf))
        try:
            futs = [pool.submit(generate_one_shard, t) for t in pending]
            for fut in as_completed(futs):
                meta = fut.result()
                results.append(meta)
                h = float(meta["hours"])
                total_h += h
                if not meta.get("_cached"):
                    new_h += h
                done += 1
                now_m = time.monotonic()
                if not args.smoke and (done == total_tasks or now_m - last_flush >= 2.0):
                    last_flush = now_m
                    flush_live_telemetry(out_dir, results, total_h, new_h, args.target_hours, done, total_tasks, start_ts, smoke=False)
        except Exception as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if not args.smoke:
                append_core2_event(f"Step D1 异常中止: {exc!r}", level="error", stage="D1")
            raise
        else:
            pool.shutdown(wait=True)

    write_final_manifest(out_dir, results)
    if not args.smoke:
        flush_live_telemetry(out_dir, results, total_h, new_h, args.target_hours, done, total_tasks, start_ts, smoke=False)

    summary = {
        "smoke": args.smoke,
        "out_dir": str(out_dir),
        "shards": len(results),
        "hours": round(total_h, 4),
        "elapsed_sec": round(time.time() - start_ts, 2),
        "rejections": sum(int(m.get("rejections", 0)) for m in results),
        "dpdf_fallbacks": sum(int(m.get("dpdf_fallbacks", 0)) for m in results),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
