"""Tract2Vox-Lite V5.1-Hybrid-TD-FIR (23.93M params, Route A+ decoupled ASP_G, zero V6 HiFiGAN)."""
from voxfigura_train.config import bootstrap_paths
bootstrap_paths()
from voxfigura_train.pipeline.tract2vox_hybrid_hnm_24k import (
    ConformerHybridHNM24k,
    GlottisNSF24kV5,
    HybridHNMOnnxWrapper,
    LinearUpsample2xBlock,
    load_warmstart_v51_from_v5,
    td_minphase_fir_noise_filter_np,
    td_minphase_fir_noise_filter_torch,
)
__all__ = [
    "ConformerHybridHNM24k", "GlottisNSF24kV5", "HybridHNMOnnxWrapper",
    "LinearUpsample2xBlock", "load_warmstart_v51_from_v5",
    "td_minphase_fir_noise_filter_np", "td_minphase_fir_noise_filter_torch",
]
