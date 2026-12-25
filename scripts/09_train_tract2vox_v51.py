"""Stage 09: Train Tract2Vox-Lite V5.1-Hybrid-TD-FIR (23.93M params, Route A+ decoupled ASP_G, 24 kHz)."""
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
    runpy.run_module('voxfigura_train.pipeline.train_tract2vox_core23_v51', run_name='__main__')
