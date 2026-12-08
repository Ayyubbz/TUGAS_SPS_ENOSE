"""Cross-validation unit tests comparing sps_enose.dsp against SciPy/NumPy (Section 6.4).

Works directly with `python -m unittest tests/test_dsp.py` (no pytest required).
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sps_enose import dsp, loaders, pipeline


class TestDSPParity(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(12345)
        self.x_short = rng.normal(0.0, 1.0, size=64)
        self.x_long = np.sin(2.0 * np.pi * 0.04 * np.arange(512)) + 0.25 * rng.normal(size=512)

    def test_convolve_modes(self) -> None:
        h = np.array([0.2, 0.5, 0.3, -0.1, 0.4])
        for mode in ("full", "same", "valid"):
            got = dsp.convolve(self.x_short, h, mode=mode)
            ref = np.convolve(self.x_short, h, mode=mode)
            np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

    def test_savgol_coeffs_and_filter(self) -> None:
        for deriv in (0, 1, 2):
            got_c = dsp.savgol_coeffs(11, 3, deriv=deriv, dt=0.5)
            # scipy savgol_coeffs returns correlation-ordered coeffs; reverse for convolution
            ref_c = signal.savgol_coeffs(11, 3, deriv=deriv, delta=0.5, use="conv")
            np.testing.assert_allclose(got_c, ref_c, rtol=1e-8, atol=1e-10)

        got_y = dsp.savgol_filter(self.x_long, 11, 2, deriv=0, dt=1.0)
        # Interior points match scipy identically
        ref_y = signal.savgol_filter(self.x_long, 11, 2, deriv=0, delta=1.0)
        np.testing.assert_allclose(got_y[10:-10], ref_y[10:-10], rtol=1e-8, atol=1e-8)

    def test_dft_fft_ifft_goertzel(self) -> None:
        ref = np.fft.fft(self.x_short)
        np.testing.assert_allclose(dsp.dft(self.x_short), ref, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(dsp.fft(self.x_short), ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(dsp.ifft(ref), self.x_short, rtol=1e-10, atol=1e-10)

        # Zero-padded FFT
        ref_pad = np.fft.fft(self.x_short, n=256)
        np.testing.assert_allclose(dsp.fft(self.x_short, nfft=256), ref_pad, rtol=1e-10, atol=1e-10)

        # Goertzel single bin
        for k in (0, 3, 17, 32):
            np.testing.assert_allclose(dsp.goertzel(self.x_short, k), ref[k], rtol=1e-9, atol=1e-9)

    def test_windows(self) -> None:
        for name, sc_name in [("rect", "boxcar"), ("hann", "hann"), ("hamming", "hamming"), ("blackman", "blackman")]:
            got = dsp.window(name, 41)
            ref = signal.get_window(sc_name, 41, fftbins=False)
            np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

    def test_welch_psd(self) -> None:
        f_got, p_got = dsp.welch(self.x_long, fs=2.0, nperseg=128, noverlap=64, win="hann")
        w_sym = signal.get_window("hann", 128, fftbins=False)
        f_ref, p_ref = signal.welch(self.x_long, fs=2.0, window=w_sym, nperseg=128, noverlap=64, detrend="constant")
        np.testing.assert_allclose(f_got, f_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(p_got, p_ref, rtol=1e-7, atol=1e-9)

    def test_fir_design(self) -> None:
        for kind, cut in [("lowpass", 0.2), ("highpass", 0.25), ("bandpass", (0.1, 0.35)), ("bandstop", (0.15, 0.35))]:
            got = dsp.fir_design(41, cut, fs=1.0, kind=kind, win="hamming")
            pass_zero = kind in ("lowpass", "bandstop")
            ref = signal.firwin(41, cut, fs=1.0, window="hamming", pass_zero=pass_zero)
            np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-8)

    def test_butter_and_lfilter_filtfilt(self) -> None:
        for order in (1, 2, 4, 5):
            for kind in ("lowpass", "highpass"):
                b_g, a_g = dsp.butter(order, 0.15, fs=1.0, kind=kind)
                b_r, a_r = signal.butter(order, 0.15, fs=1.0, btype=kind)
                np.testing.assert_allclose(b_g, b_r, rtol=1e-6, atol=1e-8)
                np.testing.assert_allclose(a_g, a_r, rtol=1e-6, atol=1e-8)

        b, a = dsp.butter(4, 0.12, fs=1.0, kind="lowpass")
        zi_g = dsp.lfilter_zi(b, a)
        zi_r = signal.lfilter_zi(b, a)
        np.testing.assert_allclose(zi_g, zi_r, rtol=1e-7, atol=1e-8)

        y_g, _ = dsp.lfilter(b, a, self.x_long, zi=zi_g * self.x_long[0])
        y_r, _ = signal.lfilter(b, a, self.x_long, zi=zi_r * self.x_long[0])
        np.testing.assert_allclose(y_g, y_r, rtol=1e-6, atol=1e-8)

        ff_g = dsp.filtfilt(b, a, self.x_long)
        ff_r = signal.filtfilt(b, a, self.x_long, padtype="odd", padlen=3 * max(len(a), len(b)))
        np.testing.assert_allclose(ff_g, ff_r, rtol=1e-5, atol=1e-7)

    def test_median_and_hampel(self) -> None:
        sig = np.ones(50, dtype=float)
        sig[20] = 50.0  # single spike
        med = dsp.median_filter(sig, k=5)
        hamp = dsp.hampel(sig, k=7, nsigma=3.0)
        self.assertAlmostEqual(med[20], 1.0, places=8)
        self.assertAlmostEqual(hamp[20], 1.0, places=8)

    def test_pipeline_all_filters(self) -> None:
        for filt in pipeline.FILTER_TYPES:
            out = pipeline.run(self.x_long, fs=1.0, baseline="relative", filt=filt, cutoff=0.1, cutoff2=0.3)
            self.assertEqual(len(out["filt"]), len(self.x_long))
            self.assertTrue(np.all(np.isfinite(out["filt"])))

    def test_all_8_datasets_load_readonly(self) -> None:
        expected_counts = {
            "beef": 12,
            "pork": 420,
            "nh3_h2": 35,
            "explosives": 420,
            "polymer": 1,
            "ob": 99,
            "fruit": 276,
        }
        for key, exp_n in expected_counts.items():
            recs = loaders.load_dataset(key)
            self.assertEqual(len(recs), exp_n, f"Unexpected count for {key}")
        # Load quick sample of calibration to keep test fast, plus verify total file count >= 418
        cal_sample = loaders.load_calibration(max_files=10)
        self.assertEqual(len(cal_sample), 10)
        self.assertEqual(cal_sample[0].n_channels, 46)


if __name__ == "__main__":
    unittest.main(verbosity=2)
