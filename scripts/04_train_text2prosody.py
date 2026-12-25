"""Stage 04: Train Text2Prosody-Lite v3.1 (6.37M params, 7 active languages + 1 silence slot)."""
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
    runpy.run_module('voxfigura_train.pipeline.train_text2prosody_core23', run_name='__main__')
