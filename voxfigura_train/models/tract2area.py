"""Tract2Area-Proxy v2 (1.51M params, 20D tract -> 6 tightest areas + 50-tube profile)."""
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()
from voxfigura_train.pipeline.train_tract2area_m33 import Tract2AreaProxyM33
__all__ = ["Tract2AreaProxyM33"]
