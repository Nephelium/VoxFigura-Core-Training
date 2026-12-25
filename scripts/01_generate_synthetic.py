"""Stage 01: Generate zero-copyright physical VTL 2.4 synthetic training packs (SHIM 50h / Multi-Anatomy / Trill / D2_v22 / D2_v23)."""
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
    'shim50h': 'voxfigura_train.pipeline.generate_m33_shim_50h',
    'nonuniform': 'voxfigura_train.pipeline.generate_m33_nonuniform_anatomy',
    'trill': 'voxfigura_train.pipeline.generate_m33_narrow_trill_pack',
    'd2_v22': 'voxfigura_train.pipeline.build_d2_v22_f2b',
    'd2_v23': 'voxfigura_train.pipeline.build_d2_v23_palatal_lh',
}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['shim50h', 'nonuniform', 'trill', 'd2_v22', 'd2_v23'], default='shim50h')
    args, rest = ap.parse_known_args()
    sys.argv = [MODES[args.mode], *rest]
    runpy.run_module(MODES[args.mode], run_name='__main__')

if __name__ == '__main__':
    main()
