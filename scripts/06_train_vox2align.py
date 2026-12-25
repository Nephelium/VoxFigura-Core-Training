"""Stage 06: Train Vox2Align-Lite v2.3 (19.29M params, 252 narrow IPA classes + singing + noise-robust VAD)."""
from __future__ import annotations
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()

if __name__ == '__main__':
    runpy.run_module('voxfigura_train.pipeline.train_vox2align_core23', run_name='__main__')
