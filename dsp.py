"""Digital Signal Processing primitives implemented from first principles (Bab 1-5).

Matches the API and mathematical definitions in Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _odd_reflect_pad(x: np.ndarray, pad: int) -> np.ndarray:
    """Extend 1D signal with odd-symmetric reflection: x[-k] = 2*x[0] - x[k]."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if pad <= 0 or n < 2:
        return x.copy()
    pad = min(pad, n - 1)
    left = 2.0 * x[0] - x[pad:0:-1]
    right = 2.0 * x[-1] - x[-2:-pad - 2:-1]
    return np.concatenate([left, x, right])


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


# ---------------------------------------------------------------------------
# Bab 1: Baseline Manipulation & Data Anomaly Diagnostics
# ---------------------------------------------------------------------------

def baseline_correct(
    x: np.ndarray,
    n_base: int = 10,
    mode: str = "none",
) -> np.ndarray:
    """Apply baseline correction to a 1D sensor signal.

    Modes: 'none', 'difference' (y - y0), 'relative' / 'fractional' ((y - y0)/y0).
    """
    arr = np.asarray(x, dtype=float)
    mode_l = (mode or "none").strip().lower()
    if mode_l == "none" or len(arr) == 0:
        return arr.copy()
    nb = max(1, min(int(n_base), len(arr)))
    y0 = float(np.mean(arr[:nb]))
    if mode_l == "difference":
        return arr - y0
    if mode_l in ("relative", "fractional"):
        denom = y0 if abs(y0) > 1e-12 else 1.0
        return (arr - y0) / denom
    raise ValueError(f"Unknown baseline mode: {mode}")


def detect_data_issues(
    X: np.ndarray,
    time: Optional[np.ndarray] = None,
    fs: Optional[float] = None,
) -> Dict[str, object]:
    """Inspect a recording matrix (N, C) for SPS module Chapter 1 anomalies."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, c = X.shape
    sat_mask = X < -1000.0
    sat_frac = float(np.mean(sat_mask)) if X.size else 0.0
    sat_channels = int(np.sum(np.any(sat_mask, axis=0)))

    # Sample-and-hold repeat fraction on consecutive samples
    if n > 1:
        diffs = np.diff(X, axis=0)
        repeat_frac = float(np.mean(diffs == 0.0))
        # Impulsive dropout/spike estimate via 1st-diff MAD
        med_abs_diff = np.median(np.abs(diffs), axis=0)
        spike_count = 0
        for ch in range(c):
            mad = float(med_abs_diff[ch])
            if mad > 1e-12:
                spike_count += int(np.sum(np.abs(diffs[:, ch]) > 10.0 * 1.4826 * mad))
    else:
        repeat_frac = 0.0
        spike_count = 0

    # Non-uniform sampling check
    dt_cv = 0.0
    non_uniform = False
    if time is not None and len(time) > 2:
        dt = np.diff(np.asarray(time, dtype=float))
        mean_dt = float(np.mean(dt))
        if abs(mean_dt) > 1e-12:
            dt_cv = float(np.std(dt) / abs(mean_dt))
            non_uniform = dt_cv > 0.05

    # Coarse quantization check (few unique integer levels in small range)
    coarse_quant = False
    if n >= 10:
        span = float(np.max(X[:, 0]) - np.min(X[:, 0]))
        uniq = len(np.unique(np.round(X[:, 0], 6)))
        if span > 0 and uniq <= 15 and np.allclose(X[:, 0], np.round(X[:, 0]), atol=1e-6):
            coarse_quant = True

    return {
        "n_samples": n,
        "n_channels": c,
        "saturation_fraction": sat_frac,
        "saturation_exceeds_1pct": sat_frac > 0.01,
        "saturated_channels": sat_channels,
        "repeat_fraction": repeat_frac,
        "spike_events": spike_count,
        "dt_cv": dt_cv,
        "non_uniform_sampling": non_uniform,
        "coarse_quantization": coarse_quant,
    }


# ---------------------------------------------------------------------------
# Bab 2: Linear Convolution, Kernels, Savitzky-Golay, Cross-Corr, 1st-Order
# ---------------------------------------------------------------------------

def convolve(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """Direct discrete linear convolution using shift-and-add (Algorithm 1)."""
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    n, m = len(x), len(h)
    if n == 0 or m == 0:
        return np.array([], dtype=float)
    y = np.zeros(n + m - 1, dtype=float)
    for k in range(m):
        y[k:k + n] += h[k] * x
    mode_l = (mode or "full").lower()
    if mode_l == "full":
        return y
    if mode_l == "same":
        s = (m - 1) // 2
        return y[s:s + n]
    if mode_l == "valid":
        if n < m:
            return np.array([], dtype=float)
        return y[m - 1:n]
    raise ValueError(f"Unknown convolution mode: {mode}")


def moving_average_kernel(M: int) -> np.ndarray:
    """Boxcar moving average kernel of length M."""
    m = max(1, int(M))
    return np.full(m, 1.0 / m, dtype=float)


def gaussian_kernel(sigma: float, radius: Optional[int] = None) -> np.ndarray:
    """Normalized 1D Gaussian smoothing kernel."""
    sig = max(1e-6, float(sigma))
    rad = int(math.ceil(3.0 * sig)) if radius is None else max(1, int(radius))
    k = np.arange(-rad, rad + 1, dtype=float)
    h = np.exp(-0.5 * (k / sig) ** 2)
    return h / np.sum(h)


def savgol_coeffs(
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    dt: float = 1.0,
) -> np.ndarray:
    """Compute Savitzky-Golay FIR coefficients via Vandermonde least squares (Eq. 2.4).

    Returns coefficients ordered for direct convolution (reversed relative to A+).
    """
    w = int(window_length)
    if w < 3 or w % 2 == 0:
        raise ValueError("window_length must be an odd integer >= 3")
    p = int(polyorder)
    if p < 0 or p >= w:
        raise ValueError("polyorder must satisfy 0 <= polyorder < window_length")
    d = int(deriv)
    if d < 0 or d > p:
        return np.zeros(w, dtype=float)
    m = (w - 1) // 2
    k = np.arange(-m, m + 1, dtype=float)
    # Vandermonde matrix A[i, j] = k_i^j
    A = np.vstack([k ** j for j in range(p + 1)]).T
    # Solve (A^T A) c = e_d -> A_pinv = (A^T A)^{-1} A^T
    ata = A.T @ A
    rhs = np.zeros(p + 1, dtype=float)
    rhs[d] = math.factorial(d) / (float(dt) ** d)
    # Use linear solve on normal equations, fallback to lstsq if ill-conditioned
    try:
        weights = np.linalg.solve(ata, rhs)
    except np.linalg.LinAlgError:
        weights = np.linalg.lstsq(ata, rhs, rcond=None)[0]
    coeffs = A @ weights
    # Reverse for convolution: y[n] = sum h[k] x[n - k]
    return coeffs[::-1].copy()


def savgol_filter(
    x: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
    deriv: int = 0,
    dt: float = 1.0,
) -> np.ndarray:
    """Apply Savitzky-Golay filter with odd-symmetric boundary extension."""
    arr = np.asarray(x, dtype=float)
    if len(arr) < 3:
        return arr.copy()
    w = min(int(window_length), len(arr) if len(arr) % 2 == 1 else len(arr) - 1)
    if w < 3:
        return arr.copy()
    p = min(int(polyorder), w - 1)
    h = savgol_coeffs(w, p, deriv=deriv, dt=dt)
    m = (w - 1) // 2
    padded = _odd_reflect_pad(arr, m)
    conv = convolve(padded, h, mode="same")
    start = min(m, len(arr) - 1)
    return conv[start:start + len(arr)]


def central_difference(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Central difference derivative kernel [1, 0, -1] / (2 * dt)."""
    arr = np.asarray(x, dtype=float)
    if len(arr) < 3:
        return np.gradient(arr, dt) if len(arr) >= 2 else np.zeros_like(arr)
    h = np.array([1.0, 0.0, -1.0], dtype=float) / (2.0 * float(dt))
    padded = _odd_reflect_pad(arr, 1)
    out = convolve(padded, h, mode="same")
    return out[1:1 + len(arr)]


def xcorr(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Normalized cross-correlation r_xy[l] = sum x[n+l] y[n] / (||x|| ||y||)."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    raw = convolve(a, b[::-1], mode="full")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    r = raw / denom if denom > 1e-15 else np.zeros_like(raw)
    lags = np.arange(-(nb - 1), na, dtype=int)
    return lags, r


def first_order_impulse(tau: float, dt: float = 1.0, length: Optional[int] = None) -> np.ndarray:
    """Discrete 1st-order sensor impulse response h[n] proportional to exp(-n*dt/tau)."""
    tau = max(1e-6, float(tau))
    dt = max(1e-6, float(dt))
    if length is None:
        length = max(8, int(math.ceil(6.0 * tau / dt)))
    n = np.arange(length, dtype=float)
    h = np.exp(-n * dt / tau)
    return h / np.sum(h)


def inverse_first_order(
    x: np.ndarray,
    tau: float,
    dt: float = 1.0,
    sg_win: int = 9,
    sg_poly: int = 2,
) -> np.ndarray:
    """First-order dynamic compensation c_hat[n] = y[n] + tau * dy/dt (Eq. 2.5)."""
    arr = np.asarray(x, dtype=float)
    dydt = savgol_filter(arr, window_length=sg_win, polyorder=sg_poly, deriv=1, dt=dt)
    return arr + float(tau) * dydt


def detect_onsets(
    x: np.ndarray,
    dt: float = 1.0,
    sg_win: int = 9,
    sg_poly: int = 2,
    n_mad: float = 4.0,
    min_separation: int = 10,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Detect exposure onset indices using SG derivative > n_mad * MAD (Fig 2.2).

    Returns (onset_indices, sg_derivative, threshold).
    """
    arr = np.asarray(x, dtype=float)
    deriv = savgol_filter(arr, window_length=sg_win, polyorder=sg_poly, deriv=1, dt=dt)
    med = float(np.median(deriv))
    mad = float(np.median(np.abs(deriv - med)))
    thresh = float(n_mad) * (mad if mad > 1e-12 else float(np.std(deriv)) * 0.6745)
    above = np.where(deriv > thresh)[0]
    if len(above) == 0:
        return np.array([], dtype=int), deriv, thresh

    onsets: List[int] = []
    i = 0
    while i < len(above):
        idx = int(above[i])
        # Backtrack to nearest local minimum before steep rise
        j = idx
        steps = 0
        while j > 0 and arr[j - 1] <= arr[j] and steps < max(5, sg_win * 2):
            j -= 1
            steps += 1
        if not onsets or (j - onsets[-1]) >= min_separation:
            onsets.append(j)
        # Skip contiguous crossing block
        while i + 1 < len(above) and above[i + 1] - above[i] <= 2:
            i += 1
        i += 1
    return np.asarray(onsets, dtype=int), deriv, thresh


# ---------------------------------------------------------------------------
# Bab 3: DFT, Cooley-Tukey Radix-2 FFT, IFFT, Goertzel, Windows, Welch, STFT
# ---------------------------------------------------------------------------

def dft(x: np.ndarray) -> np.ndarray:
    """Direct O(N^2) Discrete Fourier Transform via matrix multiplication (Eq. 3.1)."""
    arr = np.asarray(x, dtype=np.complex128)
    n = len(arr)
    if n == 0:
        return arr
    k = np.arange(n)[:, None]
    idx = np.arange(n)[None, :]
    angles = -2.0 * np.pi * ((k * idx) % n) / n
    W = np.exp(1j * angles)
    return W @ arr


def fft(x: np.ndarray, nfft: Optional[int] = None) -> np.ndarray:
    """Iterative radix-2 Cooley-Tukey FFT (Algorithm 2). Zero-pads to next power of 2."""
    arr = np.asarray(x, dtype=np.complex128)
    n_in = len(arr)
    if n_in == 0:
        return arr
    target = n_in if nfft is None else int(nfft)
    n = _next_pow2(max(1, target))
    buf = np.zeros(n, dtype=np.complex128)
    copy_len = min(n_in, n)
    buf[:copy_len] = arr[:copy_len]

    bits = n.bit_length() - 1
    if bits > 0:
        # Bit-reversal permutation
        idx = np.arange(n)
        rev = np.zeros(n, dtype=int)
        for b in range(bits):
            rev = (rev << 1) | ((idx >> b) & 1)
        buf = buf[rev]

    size = 2
    while size <= n:
        half = size // 2
        k = np.arange(half)
        w = np.exp(-2j * np.pi * k / size)
        for start in range(0, n, size):
            top = buf[start:start + half].copy()
            bot = buf[start + half:start + size] * w
            buf[start:start + half] = top + bot
            buf[start + half:start + size] = top - bot
        size *= 2
    return buf


def ifft(X: np.ndarray) -> np.ndarray:
    """Inverse FFT computed via conjugate forward FFT."""
    arr = np.asarray(X, dtype=np.complex128)
    n = len(arr)
    if n == 0:
        return arr
    if (n & (n - 1)) == 0:
        return np.conj(fft(np.conj(arr))) / n
    # General N fallback via conjugate direct DFT
    k = np.arange(n)[:, None]
    idx = np.arange(n)[None, :]
    angles = 2.0 * np.pi * ((k * idx) % n) / n
    return (np.exp(1j * angles) @ arr) / n


def goertzel(x: np.ndarray, k: int) -> complex:
    """Goertzel algorithm for single DFT bin k (Eq. 3.5)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n == 0:
        return 0j
    omega = 2.0 * np.pi * float(k) / n
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for val in arr:
        s = val + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    s_end = coeff * s_prev - s_prev2  # one extra step with x[N] = 0
    w_nk = complex(math.cos(omega), -math.sin(omega))
    return complex(s_end) - w_nk * complex(s_prev)


def window(name: str, N: int) -> np.ndarray:
    """Generate spectral window of length N: rect, hann, hamming, blackman (Eqs. 3.6-3.8)."""
    n_len = max(1, int(N))
    if n_len == 1:
        return np.ones(1, dtype=float)
    key = (name or "hann").strip().lower()
    n = np.arange(n_len, dtype=float)
    denom = float(n_len - 1)
    if key in ("rect", "rectangular", "boxcar"):
        return np.ones(n_len, dtype=float)
    if key == "hann":
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)
    if key == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / denom)
    if key == "blackman":
        return (
            0.42
            - 0.5 * np.cos(2.0 * np.pi * n / denom)
            + 0.08 * np.cos(4.0 * np.pi * n / denom)
        )
    raise ValueError(f"Unknown window name: {name}")


def amplitude_spectrum(
    x: np.ndarray,
    fs: float = 1.0,
    win: str = "hann",
    nfft: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute one-sided amplitude spectrum (f, |X|, |X|_dB) with DC removal and windowing."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([]), np.array([]), np.array([])
    w = window(win, n)
    xw = (arr - np.mean(arr)) * w
    scale = float(np.sum(w))
    scale = scale if scale > 1e-12 else 1.0
    n_use = _next_pow2(n) if nfft is None else _next_pow2(max(n, int(nfft)))
    spec = fft(xw, nfft=n_use)
    half = n_use // 2 + 1
    mag = np.abs(spec[:half]) / scale
    if half > 2:
        mag[1:-1] *= 2.0
    freqs = np.arange(half, dtype=float) * (float(fs) / n_use)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return freqs, mag, mag_db


def periodogram(
    x: np.ndarray,
    fs: float = 1.0,
    win: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """One-sided power spectral density periodogram (Eq. 3.9)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([]), np.array([])
    w = window(win, n)
    xw = (arr - np.mean(arr)) * w
    # Exact N-point DFT/FFT: use radix-2 if N is power of 2, else direct DFT or rfft
    if (n & (n - 1)) == 0:
        X = fft(xw, nfft=n)
    else:
        X = dft(xw)
    half = n // 2 + 1
    ck = np.full(half, 2.0, dtype=float)
    ck[0] = 1.0
    if n % 2 == 0:
        ck[-1] = 1.0
    denom = float(fs) * float(np.sum(w ** 2))
    psd = ck * (np.abs(X[:half]) ** 2) / max(denom, 1e-15)
    freqs = np.arange(half, dtype=float) * (float(fs) / n)
    return freqs, psd


def welch(
    x: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 128,
    noverlap: Optional[int] = None,
    win: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """Welch averaged periodogram PSD estimator (Section 3.4)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([]), np.array([])
    seg = min(int(nperseg), n)
    nov = seg // 2 if noverlap is None else min(int(noverlap), seg - 1)
    step = max(1, seg - nov)
    w = window(win, seg)
    w_norm = float(fs) * float(np.sum(w ** 2))
    half = seg // 2 + 1
    ck = np.full(half, 2.0, dtype=float)
    ck[0] = 1.0
    if seg % 2 == 0:
        ck[-1] = 1.0

    acc = np.zeros(half, dtype=float)
    count = 0
    for start in range(0, n - seg + 1, step):
        chunk = arr[start:start + seg]
        xw = (chunk - np.mean(chunk)) * w
        X = fft(xw, nfft=seg) if (seg & (seg - 1)) == 0 else dft(xw)
        acc += ck * (np.abs(X[:half]) ** 2) / max(w_norm, 1e-15)
        count += 1
    if count == 0:
        return periodogram(arr, fs=fs, win=win)
    freqs = np.arange(half, dtype=float) * (float(fs) / seg)
    return freqs, acc / count


def stft(
    x: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 128,
    noverlap: Optional[int] = None,
    win: str = "hann",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-Time Fourier Transform (Eq. 3.10). Returns (times, freqs, S[freq, frame])."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    seg = min(int(nperseg), n)
    if seg < 2:
        return np.array([0.0]), np.array([0.0]), np.zeros((1, 1), dtype=np.complex128)
    nov = int(0.875 * seg) if noverlap is None else min(int(noverlap), seg - 1)
    hop = max(1, seg - nov)
    w = window(win, seg)
    half = seg // 2 + 1

    frames: List[np.ndarray] = []
    centers: List[float] = []
    for start in range(0, n - seg + 1, hop):
        chunk = (arr[start:start + seg] - np.mean(arr[start:start + seg])) * w
        X = fft(chunk, nfft=seg) if (seg & (seg - 1)) == 0 else dft(chunk)
        frames.append(X[:half])
        centers.append((start + seg / 2.0) / float(fs))
    if not frames:
        chunk = (arr - np.mean(arr)) * window(win, n)
        X = fft(chunk, nfft=n) if (n & (n - 1)) == 0 else dft(chunk)
        frames.append(X[:n // 2 + 1])
        centers.append(n / (2.0 * float(fs)))
        freqs = np.arange(n // 2 + 1, dtype=float) * (float(fs) / n)
    else:
        freqs = np.arange(half, dtype=float) * (float(fs) / seg)

    S = np.column_stack(frames)
    return np.asarray(centers, dtype=float), freqs, S


# ---------------------------------------------------------------------------
# Bab 4: Windowed FIR, Bilinear Butterworth IIR, DF-II-T, filtfilt, Non-linear
# ---------------------------------------------------------------------------

def fir_design(
    numtaps: int,
    cutoff: Union[float, Tuple[float, float]],
    fs: float = 1.0,
    kind: str = "lowpass",
    win: str = "hamming",
) -> np.ndarray:
    """Design linear-phase FIR filter via windowed-sinc (Section 4.2)."""
    ntaps = max(3, int(numtaps))
    kind_l = (kind or "lowpass").strip().lower()
    if kind_l in ("highpass", "bandstop") and ntaps % 2 == 0:
        ntaps += 1  # Odd numtaps (even order M) required for spectral inversion

    m = ntaps - 1
    n = np.arange(ntaps, dtype=float)
    center = m / 2.0
    w = window(win, ntaps)

    def _lp_raw(fc_hz: float) -> np.ndarray:
        fc_norm = np.clip(float(fc_hz) / float(fs), 1e-6, 0.4999)
        u = 2.0 * fc_norm * (n - center)
        # np.sinc(x) is sin(pi*x)/(pi*x), matching Eq. (4.2)
        return 2.0 * fc_norm * np.sinc(u) * w

    if kind_l == "lowpass":
        fc = cutoff[0] if isinstance(cutoff, (tuple, list)) else cutoff
        h = _lp_raw(float(fc))
        return h / np.sum(h)

    if kind_l == "highpass":
        fc = cutoff[0] if isinstance(cutoff, (tuple, list)) else cutoff
        h = -_lp_raw(float(fc))
        h[m // 2] += 1.0
        # Normalize gain at Nyquist
        alt = (-1.0) ** n
        gain = float(np.sum(h * alt))
        return h / (gain if abs(gain) > 1e-12 else 1.0)

    if kind_l in ("bandpass", "bandstop"):
        if not isinstance(cutoff, (tuple, list)) or len(cutoff) < 2:
            raise ValueError("bandpass/bandstop requires (f_low, f_high) cutoff")
        f1, f2 = sorted([float(cutoff[0]), float(cutoff[1])])
        h_bp = _lp_raw(f2) - _lp_raw(f1)
        if kind_l == "bandpass":
            f_mid = 0.5 * (f1 + f2)
            omega_mid = 2.0 * np.pi * f_mid / float(fs)
            gain_bp = float(np.abs(np.sum(h_bp * np.exp(-1j * omega_mid * n))))
            return h_bp / (gain_bp if gain_bp > 1e-12 else 1.0)
        # bandstop = delta - h_bp, normalized at DC
        h_bs = -h_bp
        h_bs[m // 2] += 1.0
        gain_dc = float(np.sum(h_bs))
        return h_bs / (gain_dc if abs(gain_dc) > 1e-12 else 1.0)

    raise ValueError(f"Unknown FIR kind: {kind}")


def butter(
    order: int,
    cutoff: float,
    fs: float = 1.0,
    kind: str = "lowpass",
) -> Tuple[np.ndarray, np.ndarray]:
    """Design digital IIR Butterworth filter via bilinear transform + prewarping (Eqs. 4.3-4.5)."""
    ord_n = max(1, int(order))
    kind_l = (kind or "lowpass").strip().lower()
    fc = float(np.clip(cutoff, 1e-6, 0.499 * float(fs)))
    fs_f = float(fs)
    fs2 = 2.0 * fs_f
    omega_d = 2.0 * np.pi * fc / fs_f
    wc = fs2 * math.tan(omega_d / 2.0)

    k = np.arange(1, ord_n + 1, dtype=float)
    proto = np.exp(1j * np.pi * (2.0 * k + ord_n - 1.0) / (2.0 * ord_n))

    if kind_l == "lowpass":
        p = wc * proto
        pd = (fs2 + p) / (fs2 - p)
        zd = np.full(ord_n, -1.0 + 0j)
        den = np.prod(fs2 - p)
        kd = float(np.real((wc ** ord_n) / den))
    elif kind_l == "highpass":
        p = wc / proto
        pd = (fs2 + p) / (fs2 - p)
        zd = np.full(ord_n, 1.0 + 0j)
        den = np.prod(fs2 - p)
        # H(s) = s^N / prod(s - p) -> bilinear factor (2*fs)^N / prod(2*fs - p)
        kd = float(np.real((fs2 ** ord_n) / den))
    else:
        raise ValueError(f"Unknown Butterworth kind: {kind}")

    b = np.real(np.poly(zd)) * kd
    a = np.real(np.poly(pd))
    # Normalize so a[0] == 1
    b = b / a[0]
    a = a / a[0]
    return b, a


def lfilter(
    b: np.ndarray,
    a: np.ndarray,
    x: np.ndarray,
    zi: Optional[np.ndarray] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Direct Form II Transposed IIR/FIR difference equation solver (Eqs. 4.6-4.8)."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    arr = np.asarray(x, dtype=float)
    if abs(a[0] - 1.0) > 1e-12:
        b = b / a[0]
        a = a / a[0]
    n_ord = max(len(b), len(a))
    bp = np.zeros(n_ord, dtype=float)
    ap = np.zeros(n_ord, dtype=float)
    bp[:len(b)] = b
    ap[:len(a)] = a

    if n_ord == 1:
        y = bp[0] * arr
        return (y, np.zeros(0, dtype=float)) if zi is not None else y

    z = np.zeros(n_ord - 1, dtype=float) if zi is None else np.asarray(zi, dtype=float).copy()
    y = np.empty(len(arr), dtype=float)
    for i, xi in enumerate(arr):
        yi = bp[0] * xi + z[0]
        for k in range(1, n_ord - 1):
            z[k - 1] = bp[k] * xi + z[k] - ap[k] * yi
        z[n_ord - 2] = bp[n_ord - 1] * xi - ap[n_ord - 1] * yi
        y[i] = yi

    if zi is not None:
        return y, z
    return y


def lfilter_zi(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Steady-state initial condition for step input (Gustafsson 1996, Section 4.5.1)."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    if abs(a[0] - 1.0) > 1e-12:
        b = b / a[0]
        a = a / a[0]
    n = max(len(b), len(a))
    if n <= 1:
        return np.zeros(0, dtype=float)
    bp = np.zeros(n, dtype=float)
    ap = np.zeros(n, dtype=float)
    bp[:len(b)] = b
    ap[:len(a)] = a

    m = n - 1
    # Companion matrix transpose I - A^T
    mat = np.eye(m, dtype=float)
    mat[:, 0] += ap[1:]
    for i in range(m - 1):
        mat[i, i + 1] -= 1.0
    rhs = bp[1:] - ap[1:] * bp[0]
    return np.linalg.solve(mat, rhs)


def filtfilt(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-phase forward-backward filter with odd reflection & steady-state zi."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n < 2:
        return arr.copy()
    ntaps = max(len(b), len(a))
    padlen = min(3 * ntaps, n - 1)
    ext = _odd_reflect_pad(arr, padlen)
    zi = lfilter_zi(b, a)
    if len(zi) > 0:
        y_fwd, _ = lfilter(b, a, ext, zi=zi * ext[0])
        y_rev, _ = lfilter(b, a, y_fwd[::-1], zi=zi * y_fwd[-1])
    else:
        y_fwd = lfilter(b, a, ext)
        y_rev = lfilter(b, a, y_fwd[::-1])
    y = y_rev[::-1]
    return y[padlen:padlen + n]


def freqz(
    b: np.ndarray,
    a: np.ndarray,
    n: int = 512,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Frequency response H(e^{jw}), magnitude (dB), unwrapped phase, and group delay (samples)."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    w = np.linspace(0.0, np.pi, int(n), endpoint=False)
    kb = np.arange(len(b))[:, None]
    ka = np.arange(len(a))[:, None]
    num = np.sum(b[:, None] * np.exp(-1j * kb * w[None, :]), axis=0)
    den = np.sum(a[:, None] * np.exp(-1j * ka * w[None, :]), axis=0)
    H = num / np.where(np.abs(den) > 1e-15, den, 1e-15)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-12))
    phase = np.unwrap(np.angle(H))
    dw = w[1] - w[0] if len(w) > 1 else 1.0
    gd = -np.gradient(phase, dw)
    freqs = w * float(fs) / (2.0 * np.pi)
    return freqs, H, mag_db, phase, gd


def median_filter(x: np.ndarray, k: int = 7) -> np.ndarray:
    """1D sliding median filter with edge clamping (Section 4.6)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    win = max(1, int(k))
    if win % 2 == 0:
        win += 1
    if n == 0 or win == 1:
        return arr.copy()
    half = win // 2
    padded = np.pad(arr, half, mode="edge")
    # Sliding window view using stride tricks (pure NumPy) + O(k) partition median
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)
    return np.partition(windows, half, axis=1)[:, half].copy()


def hampel(
    x: np.ndarray,
    k: int = 9,
    nsigma: float = 3.0,
    use_diff_mad: bool = False,
) -> np.ndarray:
    """Hampel outlier filter (Eq. 4.9). Optional 1st-diff MAD option per Bab 4 Latihan 3."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    win = max(3, int(k))
    if win % 2 == 0:
        win += 1
    if n < 3:
        return arr.copy()
    half = win // 2
    padded = np.pad(arr, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)
    med = np.partition(windows, half, axis=1)[:, half]
    if use_diff_mad and n > 2:
        diffs = np.diff(arr, prepend=arr[0])
        pad_d = np.pad(diffs, half, mode="edge")
        win_d = np.lib.stride_tricks.sliding_window_view(pad_d, win)
        med_d = np.partition(win_d, half, axis=1)[:, half]
        mad = np.partition(np.abs(win_d - med_d[:, None]), half, axis=1)[:, half]
    else:
        mad = np.partition(np.abs(windows - med[:, None]), half, axis=1)[:, half]
    sigma_hat = 1.4826 * mad
    out = arr.copy()
    mask = np.abs(arr - med) > float(nsigma) * sigma_hat
    out[mask] = med[mask]
    return out


# ---------------------------------------------------------------------------
# Bab 5: E-Nose Transient & Spectral Feature Extraction
# ---------------------------------------------------------------------------

def response_features(x: np.ndarray, dt: float = 1.0) -> Dict[str, float]:
    """Compute the 9 standard E-Nose transient & spectral features (Section 5.1)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    dt = max(1e-9, float(dt))
    if n == 0:
        return {
            "peak": 0.0, "t_peak": 0.0, "steady_state": 0.0, "area": 0.0,
            "max_slope": 0.0, "min_slope": 0.0, "rise_time_10_90": 0.0,
            "energy": 0.0, "spectral_centroid_bin": 0.0,
        }

    abs_arr = np.abs(arr)
    peak_idx = int(np.argmax(abs_arr))
    peak = float(arr[peak_idx])
    t_peak = float(peak_idx * dt)
    tail_n = max(1, int(math.ceil(0.10 * n)))
    steady_state = float(np.mean(arr[-tail_n:]))
    area = float(np.trapezoid(arr, dx=dt)) if hasattr(np, "trapezoid") else float(np.trapz(arr, dx=dt))

    grad = np.gradient(arr, dt) if n >= 2 else np.zeros(1, dtype=float)
    max_slope = float(np.max(grad))
    min_slope = float(np.min(grad))

    # 10-90% rise time up to peak_idx
    rise_time = 0.0
    if peak_idx > 0:
        seg = arr[:peak_idx + 1]
        v0 = float(seg[0])
        vp = float(seg[-1])
        amp = vp - v0
        if abs(amp) > 1e-12:
            norm_seg = (seg - v0) / amp
            i10 = np.where(norm_seg >= 0.10)[0]
            i90 = np.where(norm_seg >= 0.90)[0]
            if len(i10) > 0 and len(i90) > 0:
                rise_time = float(max(0, int(i90[0]) - int(i10[0])) * dt)

    energy = float(np.sum(arr ** 2))
    # Spectral centroid bin on zero-mean magnitude spectrum
    spec = np.abs(fft(arr - np.mean(arr)))
    half = len(spec) // 2 + 1
    mag = spec[:half]
    denom = float(np.sum(mag))
    centroid = float(np.sum(np.arange(half) * mag) / denom) if denom > 1e-12 else 0.0

    return {
        "peak": peak,
        "t_peak": t_peak,
        "steady_state": steady_state,
        "area": area,
        "max_slope": max_slope,
        "min_slope": min_slope,
        "rise_time_10_90": rise_time,
        "energy": energy,
        "spectral_centroid_bin": centroid,
    }


def extract_5_features(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Extract the 5 features per channel used in Section 5.1/5.3:
    [mean, max_change, min_change, area, max_slope].
    """
    arr = np.asarray(x, dtype=float)
    if len(arr) == 0:
        return np.zeros(5, dtype=float)
    grad = np.gradient(arr, dt) if len(arr) >= 2 else np.zeros(1, dtype=float)
    area = float(np.trapezoid(arr, dx=dt)) if hasattr(np, "trapezoid") else float(np.trapz(arr, dx=dt))
    return np.array([
        float(np.mean(arr)),
        float(np.max(arr)),
        float(np.min(arr)),
        area,
        float(np.max(grad)),
    ], dtype=float)
