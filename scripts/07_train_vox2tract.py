"""Stage 07: Train Vox2Tract Teacher v23 (WavLM-Large) and distill Vox2Tract-Lite v23 Student XL (12.04M params)."""
from __future__ import annotations
import argparse
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()

MODES = {
    'teacher': 'voxfigura_train.pipeline.train_vox2tract_teacher_v23',
    'student': 'voxfigura_train.pipeline.train_vox2tract_core23',
}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['teacher', 'student'], default='student')
    args, rest = ap.parse_known_args()
    sys.argv = [MODES[args.mode], *rest]
    runpy.run_module(MODES[args.mode], run_name='__main__')

if __name__ == '__main__':
    main()
