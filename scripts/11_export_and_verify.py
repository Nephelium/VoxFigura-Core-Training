"""Stage 11: Export V5.1 ONNX, refresh staging speakers, verify Core 2.3 staging contracts, and atomically promote."""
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
    'export_vocoder': 'voxfigura_train.pipeline.export_vocoder_v5_v6_onnx',
    'refresh_speakers': 'voxfigura_train.pipeline.refresh_staging_speakers_v23',
    'verify_staging': 'voxfigura_train.pipeline.verify_core23_staging',
    'promote': 'voxfigura_train.pipeline.promote_core23_staging',
}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['export_vocoder', 'refresh_speakers', 'verify_staging', 'promote'], default='verify_staging')
    args, rest = ap.parse_known_args()
    sys.argv = [MODES[args.mode], *rest]
    runpy.run_module(MODES[args.mode], run_name='__main__')

if __name__ == '__main__':
    main()
