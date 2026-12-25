"""Stage 05: Train Vox2Spk-Lite v3.4 (4.60M params, 11,317-speaker cross-phonation & reverb-invariant encoder)."""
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
    runpy.run_module('voxfigura_train.pipeline.train_vox2spk_v3_4', run_name='__main__')
