"""Text2Prosody-Lite v3.1 (6.37M params, 7 active languages + 1 silence slot)."""
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()
from voxfigura_train.pipeline.train_text2prosody_core23 import Text2ProsodyM33, _ProsodyOnnxWrapper
__all__ = ["Text2ProsodyM33", "_ProsodyOnnxWrapper"]
