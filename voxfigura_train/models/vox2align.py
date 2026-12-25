"""Vox2Align-Lite v2.3 (19.29M params, 252 narrow IPA classes + CC-PAL + noise-robust VAD)."""
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()
from voxfigura_train.pipeline.train_vox2align_m33 import Vox2AlignM33
__all__ = ["Vox2AlignM33", "Vox2AlignCore23", "CCPALRouterV23"]

def __getattr__(name: str):
    if name in ('Vox2AlignCore23', 'CCPALRouterV23'):
        from voxfigura_train.pipeline import train_vox2align_core23 as _mod
        return getattr(_mod, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
