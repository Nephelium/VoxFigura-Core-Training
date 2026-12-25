"""Stage 12: Run Core 2.3 blind E1 evaluation and dual collapse QA (inversion tract + neural synthesis)."""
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
    'e1': 'voxfigura_train.pipeline.eval_core23_e1',
    'qa_synth': 'voxfigura_train.pipeline.qa_core23_synth_collapse',
    'qa_tract': 'voxfigura_train.pipeline.qa_core23_tract_collapse',
}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['e1', 'qa_synth', 'qa_tract'], default='e1')
    args, rest = ap.parse_known_args()
    sys.argv = [MODES[args.mode], *rest]
    runpy.run_module(MODES[args.mode], run_name='__main__')

if __name__ == '__main__':
    main()
