"""IPA2Tract-Lite v4.2 (11.11M params, 3rd-order qTA + 3-phase stop/affricate + 4 v4.2 targeted losses).

Preserves the complete transitive dependency chain of `train_ipa2tract_v42.py` -> `train_ipa2tract_core23.py`
-> `train_ipa2tract_m33.py` (IPA2TractM33) + v4.2 targeted losses (l_unasp_aff_rel, l_plos_asp_open,
l_tch_3phase, l_x_fric_bal).
"""
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()
from voxfigura_train.pipeline.train_ipa2tract_m33 import IPA2TractM33, _IPA2TractOnnxWrapper
from voxfigura_train.pipeline.train_ipa2tract_m33_v4 import _phase_u8_to_float4
from voxfigura_train.pipeline import train_ipa2tract_core23, train_ipa2tract_v42
__all__ = ["IPA2TractM33", "_IPA2TractOnnxWrapper", "_phase_u8_to_float4", "train_ipa2tract_core23", "train_ipa2tract_v42"]
