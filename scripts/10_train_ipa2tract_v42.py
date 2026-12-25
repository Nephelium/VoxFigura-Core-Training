"""Stage 10: Train IPA2Tract-Lite v4.1 -> v4.2 (11.11M params, 3rd-order qTA + 3-phase stop/affricate)."""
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
    'v41': 'voxfigura_train.pipeline.train_ipa2tract_core23',
    'v42': 'voxfigura_train.pipeline.train_ipa2tract_v42',
}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['v41', 'v42'], default='v42')
    args, rest = ap.parse_known_args()
    sys.argv = [MODES[args.mode], *rest]
    runpy.run_module(MODES[args.mode], run_name='__main__')

if __name__ == '__main__':
    main()
