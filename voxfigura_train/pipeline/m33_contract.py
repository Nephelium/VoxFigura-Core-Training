"""Canonical VoxFigura M33 (33 motor dims + external wide-range F0) contract and helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class M33DimSpec:
    index: int
    name: str
    group: str   # "tract20" | "source13"
    unit: str
    min_val: float
    max_val: float
    neutral: float
    label_zh: str


M33_SPECS: Tuple[M33DimSpec, ...] = (
    # --- 0..19: 20 native R21 supraglottal tract dims (base 17 + TRX, TRY, LH) ---
    M33DimSpec(0,  "HX",       "tract20",  "ratio",  0.0,    1.0,    0.50,  "舌骨前后"),
    M33DimSpec(1,  "HY",       "tract20",  "cm",    -6.0,   -3.5,   -4.75,  "舌骨高低"),
    M33DimSpec(2,  "JX",       "tract20",  "cm",    -0.5,    0.0,   -0.10,  "下颌前后"),
    M33DimSpec(3,  "JA",       "tract20",  "deg",   -7.0,    0.0,   -2.50,  "下颌开口"),
    M33DimSpec(4,  "LP",       "tract20",  "ratio", -1.0,    1.0,    0.00,  "唇前突"),
    M33DimSpec(5,  "LD",       "tract20",  "cm",    -2.0,    4.0,    0.90,  "唇开度"),
    M33DimSpec(6,  "VS",       "tract20",  "ratio",  0.0,    1.0,    0.40,  "软腭形态"),
    M33DimSpec(7,  "VO",       "tract20",  "ratio", -0.1,    1.5,   -0.10,  "腭咽开口"),
    M33DimSpec(8,  "TCX",      "tract20",  "cm",    -3.0,    4.0,    0.10,  "舌背前后"),
    M33DimSpec(9,  "TCY",      "tract20",  "cm",    -3.0,    1.0,   -1.40,  "舌背高低"),
    M33DimSpec(10, "TTX",      "tract20",  "cm",     1.5,    7.5,    4.20,  "舌尖前后"),
    M33DimSpec(11, "TTY",      "tract20",  "cm",    -3.0,    2.5,   -1.00,  "舌尖高低"),
    M33DimSpec(12, "TBX",      "tract20",  "cm",    -3.0,    6.5,    2.20,  "舌叶前后"),
    M33DimSpec(13, "TBY",      "tract20",  "cm",    -3.0,    5.0,    0.00,  "舌叶高低"),
    M33DimSpec(14, "TS1",      "tract20",  "ratio",  0.0,    1.0,    0.20,  "舌后侧缘"),
    M33DimSpec(15, "TS2",      "tract20",  "ratio",  0.0,    1.0,    0.00,  "舌中侧缘"),
    M33DimSpec(16, "TS3",      "tract20",  "ratio", -1.0,    1.0,    0.00,  "舌尖侧缘"),
    M33DimSpec(17, "TRX",      "tract20",  "cm",    -4.0,    2.0,   -1.80,  "舌根前后"),
    M33DimSpec(18, "TRY",      "tract20",  "cm",    -6.0,    0.0,   -2.40,  "舌根高低"),
    M33DimSpec(19, "LH",       "tract20",  "cm",    -1.0,    1.0,    0.00,  "独立喉高"),
    # --- 20..32: 13 native G2019 source dims (PR in Pa, orthogonal native SHIM) ---
    M33DimSpec(20, "PR",       "source13", "Pa",     0.0, 1600.0,  800.00,  "声门下压"),
    M33DimSpec(21, "XB",       "source13", "cm",   -0.05,   0.30,    0.05,  "下缘位移"),
    M33DimSpec(22, "XT",       "source13", "cm",   -0.05,   0.30,    0.05,  "上缘位移"),
    M33DimSpec(23, "CA",       "source13", "cm2",  -0.25,   0.25,    0.02,  "后声门裂"),
    M33DimSpec(24, "LAG",      "source13", "rad",    0.0, 3.1415,   1.222,  "相位滞后"),
    M33DimSpec(25, "RA",       "source13", "ratio", -1.0,    1.0,    1.00,  "相对振幅"),
    M33DimSpec(26, "FL",       "source13", "%",      0.0,  100.0,   20.00,  "低频微颤"),
    M33DimSpec(27, "DP",       "source13", "ratio",  0.0,    1.0,    0.00,  "双脉冲 DP"),
    M33DimSpec(28, "SKEW",     "source13", "ratio", -0.5,    0.5,    0.15,  "脉冲偏度"),
    M33DimSpec(29, "REG",      "source13", "ratio",  0.0,    1.0,    0.15,  "声区厚薄"),
    M33DimSpec(30, "ASP_G",    "source13", "ratio",  0.0,    1.0,    0.00,  "气声噪声"),
    M33DimSpec(31, "ASP_TILT", "source13", "ratio", -1.0,    1.0,    0.00,  "噪声谱倾"),
    M33DimSpec(32, "SHIM",     "source13", "%",      0.0,  100.0,    0.00,  "振幅微扰"),
)

assert len(M33_SPECS) == 33
M33_NAMES: Tuple[str, ...] = tuple(s.name for s in M33_SPECS)
M33_INDEX: Dict[str, int] = {s.name: s.index for s in M33_SPECS}
M33_MIN = np.array([s.min_val for s in M33_SPECS], dtype=np.float64)
M33_MAX = np.array([s.max_val for s in M33_SPECS], dtype=np.float64)
M33_NEUTRAL = np.array([s.neutral for s in M33_SPECS], dtype=np.float64)

# External wide-range F0 affine log scale: 40 Hz -> -1.0, 600 Hz -> +1.0, smooth in [20, 1200] Hz
F0_NATIVE_MIN = 40.0
F0_NATIVE_MAX = 600.0
F0_WIDE_MIN = 20.0
F0_WIDE_MAX = 1200.0
_LOG_F0_MIN = float(np.log(F0_NATIVE_MIN))
_LOG_F0_MAX = float(np.log(F0_NATIVE_MAX))

# Map M33 indices 0..18 directly into VTL 19-dim order (where TRX=14, TRY=15, TS1..3=16..18)
M33_TO_VTL19 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 18, 14, 15, 16], dtype=np.int64)
VTL19_TO_M33_IDX = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 14, 15], dtype=np.int64)


def normalize_m33(phys: np.ndarray) -> np.ndarray:
    raw = np.asarray(phys, dtype=np.float32)
    lo = M33_MIN.astype(np.float32)
    hi = M33_MAX.astype(np.float32)
    clipped = np.clip(raw, lo, hi)
    return (2.0 * (clipped - lo) / (hi - lo) - 1.0).astype(np.float32)


def denormalize_m33(norm: np.ndarray) -> np.ndarray:
    raw = np.clip(np.asarray(norm, dtype=np.float32), -1.0, 1.0)
    lo = M33_MIN.astype(np.float32)
    hi = M33_MAX.astype(np.float32)
    return (0.5 * (raw + 1.0) * (hi - lo) + lo).astype(np.float32)


def normalize_f0_wide(hz: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(hz, dtype=np.float32), F0_WIDE_MIN, F0_WIDE_MAX)
    return (2.0 * (np.log(arr) - _LOG_F0_MIN) / (_LOG_F0_MAX - _LOG_F0_MIN) - 1.0).astype(np.float32)


def denormalize_f0_wide(f0_norm: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(f0_norm, dtype=np.float32), -1.65, 1.65)
    return np.exp(0.5 * (arr + 1.0) * (_LOG_F0_MAX - _LOG_F0_MIN) + _LOG_F0_MIN).astype(np.float32)
