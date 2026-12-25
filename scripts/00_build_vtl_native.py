"""Stage 00: Build and verify the isolated VTL 2.4 G2019 M33 native library (GPL-3.0-or-later)."""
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
    'build': 'voxfigura_train.pipeline.build_m33_native',
    'verify': 'voxfigura_train.pipeline.verify_m33_native',
}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['build', 'verify'], default='build')
    args, rest = ap.parse_known_args()
    sys.argv = [MODES[args.mode], *rest]
    runpy.run_module(MODES[args.mode], run_name='__main__')

if __name__ == '__main__':
    main()
