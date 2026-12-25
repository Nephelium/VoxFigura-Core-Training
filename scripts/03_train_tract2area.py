"""Stage 03: Train Tract2Area-Proxy v2 (1.51M params, 20D -> 6 tightest areas + 50-tube area)."""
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
    runpy.run_module('voxfigura_train.pipeline.train_tract2area_m33', run_name='__main__')
