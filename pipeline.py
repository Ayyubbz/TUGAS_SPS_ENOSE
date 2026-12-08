"""End-to-end E-Nose signal processing pipeline (Bab 4 & Bab 6)."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np

from . import dsp


FILTER_TYPES = [
    "none",
    "moving_average",
    "gaussian",
    "savgol",
    "fir_lowpass",
    "fir_highpass",
    "fir_bandpass",
    "fir_bandstop",
    "butter_lowpass",
    "butter_highpass",
    "median",
    "hampel",
    "inverse_1st_order",
]


def build_filter_coeffs(
    filt: str,
    fs: float,
    size: int = 11,
    cutoff: float = 0.1,
    cutoff2: float = 0.3,
    order: int = 4,
    sigma: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (b, a) filter coefficients for linear filters, or trivial (1, 1) for non-linear."""
    f_l = (filt or "none").strip().lower()
    if f_l == "moving_average":
        return dsp.moving_average_kernel(max(1, int(size))), np.array([1.0])
    if f_l == "gaussian":
        return dsp.gaussian_kernel(max(0.2, float(sigma))), np.array([1.0])
    if f_l == "savgol":
        w = max(3, int(size))
        if w % 2 == 0:
            w += 1
        p = min(max(0, int(order)), w - 1)
        return dsp.savgol_coeffs(w, p, deriv=0, dt=1.0 / max(fs, 1e-9)), np.array([1.0])
    if f_l == "fir_lowpass":
        nt = max(3, int(size))
        return dsp.fir_design(nt, cutoff * (fs / 2.0) if cutoff <= 0.5 and fs != 1.0 else cutoff, fs=fs, kind="lowpass"), np.array([1.0])
    if f_l == "fir_highpass":
        nt = max(3, int(size))
        return dsp.fir_design(nt, cutoff, fs=fs, kind="highpass"), np.array([1.0])
    if f_l == "fir_bandpass":
        nt = max(3, int(size))
        return dsp.fir_design(nt, (cutoff, cutoff2), fs=fs, kind="bandpass"), np.array([1.0])
    if f_l == "fir_bandstop":
        nt = max(3, int(size))
        return dsp.fir_design(nt, (cutoff, cutoff2), fs=fs, kind="bandstop"), np.array([1.0])
    if f_l == "butter_lowpass":
        return dsp.butter(max(1, int(order)), cutoff, fs=fs, kind="lowpass")
    if f_l == "butter_highpass":
        return dsp.butter(max(1, int(order)), cutoff, fs=fs, kind="highpass")
    return np.array([1.0]), np.array([1.0])


def run(
    x: np.ndarray,
    fs: float = 1.0,
    baseline: str = "none",
    n_base: int = 10,
    filt: str = "none",
    size: int = 11,
    cutoff: float = 0.05,
    cutoff2: float = 0.25,
    order: int = 4,
    sigma: float = 3.0,
    nsigma: float = 3.0,
    zero_phase: bool = True,
    spec_win: str = "hann",
    nfft: int | None = None,
    cutoff_is_normalized: bool = False,
) -> Dict[str, Any]:
    """Run full E-Nose signal processing pipeline on 1D signal x.

    If `cutoff_is_normalized=True`, `cutoff` and `cutoff2` are fractions of Nyquist (0..1),
    otherwise they are in physical frequency units (Hz, or cycles/V for OB).
    """
    t0 = time.perf_counter()
    raw = np.asarray(x, dtype=float)
    fs_f = max(1e-9, float(fs))
    dt = 1.0 / fs_f

    # 1. Baseline manipulation
    base_sig = dsp.baseline_correct(raw, n_base=n_base, mode=baseline)

    # Resolve cutoff frequencies
    nyq = 0.5 * fs_f
    fc1 = float(cutoff) * nyq if cutoff_is_normalized else float(cutoff)
    fc2 = float(cutoff2) * nyq if cutoff_is_normalized else float(cutoff2)
    fc1 = float(np.clip(fc1, 1e-6 * fs_f, 0.495 * fs_f))
    fc2 = float(np.clip(fc2, 1e-6 * fs_f, 0.495 * fs_f))

    # 2. Filtering
    f_l = (filt or "none").strip().lower()
    b = np.array([1.0], dtype=float)
    a = np.array([1.0], dtype=float)

    if f_l == "none":
        filt_sig = base_sig.copy()
    elif f_l == "median":
        filt_sig = dsp.median_filter(base_sig, k=max(3, int(size)))
    elif f_l == "hampel":
        filt_sig = dsp.hampel(base_sig, k=max(3, int(size)), nsigma=float(nsigma))
    elif f_l == "savgol":
        w = max(3, int(size))
        if w % 2 == 0:
            w += 1
        p = min(max(0, int(order)), w - 1)
        b = dsp.savgol_coeffs(w, p, deriv=0, dt=dt)
        filt_sig = dsp.savgol_filter(base_sig, window_length=w, polyorder=p, deriv=0, dt=dt)
    elif f_l == "inverse_1st_order":
        tau = max(0.1, float(sigma))
        w = max(3, int(size))
        if w % 2 == 0:
            w += 1
        p = min(max(1, int(order)), w - 1)
        filt_sig = dsp.inverse_first_order(base_sig, tau=tau, dt=dt, sg_win=w, sg_poly=p)
    else:
        if f_l == "moving_average":
            b = dsp.moving_average_kernel(max(1, int(size)))
        elif f_l == "gaussian":
            b = dsp.gaussian_kernel(max(0.2, float(sigma)))
        elif f_l == "fir_lowpass":
            b = dsp.fir_design(max(3, int(size)), fc1, fs=fs_f, kind="lowpass", win="hamming")
        elif f_l == "fir_highpass":
            b = dsp.fir_design(max(3, int(size)), fc1, fs=fs_f, kind="highpass", win="hamming")
        elif f_l == "fir_bandpass":
            b = dsp.fir_design(max(3, int(size)), (fc1, fc2), fs=fs_f, kind="bandpass", win="hamming")
        elif f_l == "fir_bandstop":
            b = dsp.fir_design(max(3, int(size)), (fc1, fc2), fs=fs_f, kind="bandstop", win="hamming")
        elif f_l == "butter_lowpass":
            b, a = dsp.butter(max(1, int(order)), fc1, fs=fs_f, kind="lowpass")
        elif f_l == "butter_highpass":
            b, a = dsp.butter(max(1, int(order)), fc1, fs=fs_f, kind="highpass")
        else:
            raise ValueError(f"Unknown filter type: {filt}")

        if zero_phase and len(base_sig) >= 4:
            filt_sig = dsp.filtfilt(b, a, base_sig)
        else:
            zi = dsp.lfilter_zi(b, a)
            if len(zi) > 0:
                filt_sig, _ = dsp.lfilter(b, a, base_sig, zi=zi * base_sig[0])
            else:
                filt_sig = dsp.lfilter(b, a, base_sig)

    # 3. Spectrum before and after filter
    spec_f, _, spec_x_db = dsp.amplitude_spectrum(base_sig, fs=fs_f, win=spec_win, nfft=nfft)
    _, _, spec_y_db = dsp.amplitude_spectrum(filt_sig, fs=fs_f, win=spec_win, nfft=nfft)

    # 4. Filter frequency response (squared magnitude if zero-phase)
    resp_f, _, resp_db, _, resp_gd = dsp.freqz(b, a, n=256, fs=fs_f)
    if zero_phase and f_l not in ("none", "median", "hampel", "savgol", "inverse_1st_order"):
        resp_db = 2.0 * resp_db
        resp_gd = np.zeros_like(resp_gd)

    # 5. Features & SNR estimate
    feats = dsp.response_features(filt_sig, dt=dt)
    noise_est = base_sig - filt_sig
    p_sig = float(np.mean((filt_sig - np.mean(filt_sig)) ** 2))
    p_noise = float(np.mean(noise_est ** 2))
    snr_db = 10.0 * np.log10(p_sig / p_noise) if p_noise > 1e-15 and p_sig > 0 else float("inf")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    feats["snr_db"] = snr_db
    feats["taps_b"] = int(len(b))
    feats["taps_a"] = int(len(a))
    feats["compute_ms"] = elapsed_ms

    return {
        "raw": raw,
        "base": base_sig,
        "filt": filt_sig,
        "spec_f": spec_f,
        "spec_x_db": spec_x_db,
        "spec_y_db": spec_y_db,
        "resp_f": resp_f,
        "resp_db": resp_db,
        "resp_gd": resp_gd,
        "features": feats,
        "b": b,
        "a": a,
    }
