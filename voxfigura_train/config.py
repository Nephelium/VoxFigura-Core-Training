"""Unified environment-driven path configuration for VoxFigura-Core-Training.

Zero hardcoded drive letters or machine-specific directories. All paths resolve from
environment variables or relative repository defaults:
  - VOXFIGURA_DATA_ROOT : Root directory for synthetic shards, external corpora & training caches (default: ./data)
  - VOXFIGURA_OUT_ROOT  : Output root for checkpoints, metrics, benchmarks & staging (default: ./outputs)
  - VOXFIGURA_REPO_ROOT : Optional local checkout of the inference repo Nephelium/VoxFigura (default: unset)
  - VOXFIGURA_VTL_SRC   : Path to VTL 2.4 corresponding-source.zip or unpacked source root (default: ./data/vtl_src)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
TRAINING_REPO_ROOT = PACKAGE_ROOT.parent
PIPELINE_DIR = PACKAGE_ROOT / "pipeline"
CONTRACTS_DIR = PACKAGE_ROOT / "contracts"


def data_root() -> Path:
    raw = os.environ.get("VOXFIGURA_DATA_ROOT") or os.environ.get("M33_CORPUS_ROOT") or ""
    return Path(raw).expanduser() if raw.strip() else (TRAINING_REPO_ROOT / "data")


def out_root() -> Path:
    raw = os.environ.get("VOXFIGURA_OUT_ROOT") or ""
    return Path(raw).expanduser() if raw.strip() else (TRAINING_REPO_ROOT / "outputs")


def app_repo_root() -> Path:
    raw = (os.environ.get("VOXFIGURA_REPO_ROOT") or "").strip()
    if raw:
        return Path(raw).expanduser()
    sibling = TRAINING_REPO_ROOT.parent / "VoxFigura"
    return sibling if (sibling / "engine").is_dir() else TRAINING_REPO_ROOT


def vtl_source_root() -> Path:
    raw = os.environ.get("VOXFIGURA_VTL_SRC") or ""
    return Path(raw).expanduser() if raw.strip() else (data_root() / "vtl_src")


def external_corpora_root() -> Path:
    raw = os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT") or ""
    return Path(raw).expanduser() if raw.strip() else (data_root() / "external_corpora")


def extra_monosyllable_dir() -> Path | None:
    raw = (os.environ.get("VOXFIGURA_EXTRA_MONOSYLLABLE_DIR") or "").strip()
    return Path(raw).expanduser() if raw else None


def usc_timit_root() -> Path:
    raw = os.environ.get("VOXFIGURA_USC_TIMIT_DIR") or ""
    return Path(raw).expanduser() if raw.strip() else (external_corpora_root() / "USC-TIMIT")


def bootstrap_paths() -> None:
    """Ensure self-contained tt3, contracts (phonetics/qta), pipeline, and optional engine paths are importable."""
    candidates = [
        str(PACKAGE_ROOT),                        # provides `tt3.*`
        str(CONTRACTS_DIR),                       # provides `m33_qta_baseline`, `kf_ipa_synth`
        str(PIPELINE_DIR),                        # provides sibling Core 2.3 pipeline modules
        str(PIPELINE_DIR / "clean_narrow_corpus"),# provides `rules_clean`
    ]
    for p in reversed(candidates):
        if p not in sys.path:
            sys.path.insert(0, p)
    repo = app_repo_root()
    for extra in (repo / "engine", repo / "engine" / "vtl_native"):
        if extra.is_dir():
            s = str(extra)
            if s not in sys.path:
                sys.path.append(s)
