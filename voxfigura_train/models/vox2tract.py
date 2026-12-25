"""Vox2Tract-Lite v23 Student XL (12.04M params) & Teacher v23 (WavLM-Large distilled)."""
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()
from voxfigura_train.pipeline.train_m33_inverter import FrozenWavLM25, Vox2TractM33Teacher
from voxfigura_train.pipeline.train_m33_stage5_student import BrowserLightM33Student
__all__ = ["FrozenWavLM25", "Vox2TractM33Teacher", "BrowserLightM33Student"]
