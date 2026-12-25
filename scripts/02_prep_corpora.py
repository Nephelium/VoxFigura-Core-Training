"""Stage 02: Clean external corpora, unify speaker IDs, and build strict alignment & prosody caches."""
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
    'narrow_clean': 'voxfigura_train.pipeline.clean_narrow_corpus.build_clean_corpus',
    'real_1000h': 'voxfigura_train.pipeline.prep_real_1000h_corpus',
    'clean_speakers': 'voxfigura_train.pipeline.clean_real_1000h_speakers',
    'align_strict': 'voxfigura_train.pipeline.prep_vox2align_m33_strict',
    'prosody_cache': 'voxfigura_train.pipeline.prep_core23_prosody_cache',
}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['narrow_clean', 'real_1000h', 'clean_speakers', 'align_strict', 'prosody_cache'], default='narrow_clean')
    args, rest = ap.parse_known_args()
    sys.argv = [MODES[args.mode], *rest]
    runpy.run_module(MODES[args.mode], run_name='__main__')

if __name__ == '__main__':
    main()
