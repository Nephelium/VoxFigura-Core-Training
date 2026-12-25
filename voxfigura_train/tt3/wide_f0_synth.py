"""Self-contained analytical Liljencrants-Fant (LF) glottal pulse generator & STFT constants."""
from __future__ import annotations

import numpy as np

TRANSFER_N_48K = 1536
STFT_N_FFT_16K = 512
STFT_HOP_16K = 160
STFT_WIN_16K = 320
SRC_SR_32K = 32000


def _render_lf_pulse(
    n_samp: int,
    oq: float,
    am: float,
    ta_rel: float,
) -> np.ndarray:
    """Render one zero-DC unit-peak analytical Liljencrants-Fant glottal flow derivative cycle."""
    if n_samp < 4:
        return np.zeros(max(1, n_samp), dtype=np.float64)
    u = np.arange(n_samp, dtype=np.float64) / float(n_samp)
    te = float(np.clip(oq, 0.22, 0.90))
    tp = te * float(np.clip(am, 0.56, 0.86))
    ta = float(np.clip(ta_rel, 0.005, min(0.22, (1.0 - te) * 0.85)))
    tc = min(1.0, te + max(ta * 3.8, (1.0 - te) * 0.92))

    eps = 1.0 / max(1e-4, ta)
    rem = max(1e-4, tc - te)
    exp_rem = np.exp(-min(40.0, eps * rem))

    sin_end = np.sin(np.pi * te / tp)
    if abs(sin_end) < 1e-3:
        sin_end = -1e-3
    alpha = float(np.clip(1.8 + 4.5 * (am - 0.65) - 6.0 * ta, -2.0, 5.5))
    scale_open = -1.0 / (np.exp(alpha * te) * sin_end)

    g = np.zeros(n_samp, dtype=np.float64)
    m_open = u < te
    uo = u[m_open]
    g[m_open] = scale_open * np.exp(alpha * uo) * np.sin(np.pi * uo / tp)

    m_ret = (u >= te) & (u < tc)
    if np.any(m_ret):
        ur = u[m_ret] - te
        denom = max(1e-6, 1.0 - exp_rem)
        g[m_ret] = -(np.exp(-np.minimum(40.0, eps * ur)) - exp_rem) / denom

    g -= np.mean(g)
    smooth_mix = float(np.clip((ta_rel - 0.055) / 0.10, 0.0, 1.0))
    if smooth_mix > 1e-3:
        sine_wave = np.zeros(n_samp, dtype=np.float64)
        m_s = u < te
        if np.any(m_s):
            sine_wave[m_s] = np.sin(2.0 * np.pi * u[m_s] / max(1e-4, te))
        sine_wave -= np.mean(sine_wave)
        s_pk = float(np.max(np.abs(sine_wave)) + 1e-8)
        g_pk = float(np.max(np.abs(g)) + 1e-8)
        g = (1.0 - 0.72 * smooth_mix) * (g / g_pk) + (0.72 * smooth_mix) * (sine_wave / s_pk)
    peak = float(np.max(np.abs(g)) + 1e-8)
    return g / peak
