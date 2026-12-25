"""Zero-corpus CPU forward-pass smoke tests for all 7 Core 2.3 models + repo sanitization gate."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voxfigura_train.config import bootstrap_paths

bootstrap_paths()


class Core23SmokeAndSanitizationTests(unittest.TestCase):
    def test_repo_sanitization_and_py_compile(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "scripts" / "verify_sanitization.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Sanitization failed:\n{res.stdout}\n{res.stderr}")

    def test_all_seven_core23_models_cpu_forward(self) -> None:
        torch.manual_seed(42)

        # 1. Tract2Area-Proxy v2
        from voxfigura_train.models.tract2area import Tract2AreaProxyM33

        m_area = Tract2AreaProxyM33().eval()
        with torch.no_grad():
            a6, a50 = m_area(torch.zeros(2, 10, 20))
        self.assertEqual(tuple(a6.shape), (2, 10, 6))
        self.assertEqual(tuple(a50.shape), (2, 10, 50))

        # 2. Text2Prosody-Lite v3.1
        from voxfigura_train.models.text2prosody import Text2ProsodyM33
        from voxfigura_train.pipeline.prep_core23_prosody_cache import PHON_FEAT_DIM, POS_STRUCT_DIM

        m_pro = Text2ProsodyM33().eval()
        B, L = 1, 8
        with torch.no_grad():
            out_pro = m_pro(
                torch.zeros(B, L, PHON_FEAT_DIM),
                torch.zeros(B, L, POS_STRUCT_DIM),
                torch.zeros(B, L, dtype=torch.long),
                torch.zeros(B, L, dtype=torch.long),
                torch.zeros(B, L, dtype=torch.long),
                torch.zeros(B, L, dtype=torch.long),
                torch.ones(B, L),
            )
        self.assertIsInstance(out_pro, dict)
        self.assertEqual(tuple(out_pro["log_dur"].shape), (B, L))
        self.assertEqual(tuple(out_pro["f0_st3"].shape), (B, L, 3))

        # 3. Vox2Spk-Lite v3.4
        from voxfigura_train.models.vox2spk import BrowserLightSpeakerEncoder

        m_spk = BrowserLightSpeakerEncoder().eval()
        with torch.no_grad():
            emb = m_spk(torch.randn(1, 16000))
        self.assertEqual(tuple(emb.shape), (1, 512))
        self.assertTrue(torch.allclose(emb.norm(dim=-1), torch.ones(1), atol=1e-4))

        # 4. Vox2Align-Lite v2.3
        from voxfigura_train.models.vox2align import Vox2AlignM33

        m_aln = Vox2AlignM33().eval()
        with torch.no_grad():
            out_aln = m_aln(
                torch.zeros(1, 20, 165),
                torch.zeros(1, 20, 4),
                torch.zeros(1, dtype=torch.long),
                torch.ones(1, 20),
            )
        self.assertIsInstance(out_aln, dict)
        self.assertIn("phone_frame", out_aln)
        self.assertEqual(tuple(out_aln["phone_frame"].shape), (1, 20, 252))

        # 5. Vox2Tract-Lite v23 Student XL
        from voxfigura_train.models.vox2tract import BrowserLightM33Student

        m_v2t = BrowserLightM33Student().eval()
        with torch.no_grad():
            out_v2t = m_v2t(torch.zeros(1, 20, 165), torch.zeros(1, 20, 4), torch.ones(1, 20))
        self.assertEqual(tuple(out_v2t[0].shape), (1, 20, 33))
        self.assertEqual(tuple(out_v2t[1].shape), (1, 20, 65))

        # 6. Tract2Vox-Lite V5.1-Hybrid-TD-FIR (Route A+ structural ASP_G decoupling invariant!)
        from voxfigura_train.models.tract2vox_v51 import ConformerHybridHNM24k, HybridHNMOnnxWrapper

        m_t2v = ConformerHybridHNM24k(
            decouple_asp_noise=True,
            asp_tilt_in_harm=False,
            upsample_mode="linear_conv",
        ).eval()
        # noi_asp_proj is intentionally zero-initialized for zero-shock V5.0->V5.1 warm-start;
        # perturb it slightly here to verify the structural noise path is live while harmonics stay strictly isolated.
        with torch.no_grad():
            torch.nn.init.normal_(m_t2v.noi_asp_proj.weight, std=0.05)
        wrap_t2v = HybridHNMOnnxWrapper(m_t2v).eval()
        T = 16
        m33_a = torch.zeros(1, T, 33)
        m33_b = m33_a.clone()
        m33_a[..., 30] = -1.0  # ASP_G low
        m33_b[..., 30] = 0.8   # ASP_G high
        f0 = torch.full((1, T), 180.0)
        voiced = torch.ones(1, T)
        spk = torch.nn.functional.normalize(torch.randn(1, 512), dim=-1)
        exc = torch.zeros(1, 513, 2 * T + 1)
        with torch.no_grad():
            out_a = wrap_t2v(m33_a, f0, voiced, spk, exc)
            out_b = wrap_t2v(m33_b, f0, voiced, spk, exc)
        # Route A+ structural invariant: harmonic log_mag MUST be bit-exact invariant to ASP_G!
        self.assertEqual(float(torch.max(torch.abs(out_a[0] - out_b[0])).item()), 0.0)
        self.assertGreater(float(torch.max(torch.abs(out_a[5] - out_b[5])).item()), 0.0)

        # If staged clean V5.1 checkpoint is present locally, verify strict=True weight reload & decoupling too.
        v51_clean_pt = REPO_ROOT / "release_artifacts" / "pt-weights" / "tract2vox_lite_v5.1_hybrid_td_fir_clean.pt"
        if v51_clean_pt.is_file():
            ck = torch.load(str(v51_clean_pt), map_location="cpu", weights_only=False)
            m_real = ConformerHybridHNM24k.from_arch_config(ck.get("arch_config")).eval()
            m_real.load_state_dict(ck["state_dict"], strict=True)
            wrap_real = HybridHNMOnnxWrapper(m_real).eval()
            with torch.no_grad():
                ra = wrap_real(m33_a, f0, voiced, spk, exc)
                rb = wrap_real(m33_b, f0, voiced, spk, exc)
            self.assertEqual(float(torch.max(torch.abs(ra[0] - rb[0])).item()), 0.0)
            self.assertGreater(float(torch.max(torch.abs(ra[5] - rb[5])).item()), 0.0)

        # 7. IPA2Tract-Lite v4.2 (transitive chain + 4 targeted v4.2 loss helpers preserved)
        from voxfigura_train.models.ipa2tract_v4 import IPA2TractM33, train_ipa2tract_v42

        self.assertTrue(hasattr(train_ipa2tract_v42, "_build_v42_class_luts"))
        m_i2t = IPA2TractM33(cond_dim=108).eval()
        with torch.no_grad():
            y_i2t = m_i2t(torch.zeros(1, 20, 108), torch.zeros(1, 20, 33), torch.zeros(1, 20, 33), torch.ones(1, 20))
        y_main = y_i2t[0] if isinstance(y_i2t, tuple) else y_i2t
        self.assertEqual(tuple(y_main.shape), (1, 20, 33))


if __name__ == "__main__":
    unittest.main()
