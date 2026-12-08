"""Pattern recognition, PCA, validation, drift & project pipelines (Bab 5 & Bab 7).

Implemented cleanly in NumPy with zero scikit-learn dependency, enforcing
strict fold-internal z-score normalization to prevent data leakage.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import dsp
from .loaders import Recording, load_dataset


# ---------------------------------------------------------------------------
# Pure-NumPy ML & Validation Primitives
# ---------------------------------------------------------------------------

def standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd


def standardize_transform(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def pca_2d(X: np.ndarray, standardize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 2D PCA projection and explained variance ratios via SVD."""
    arr = np.asarray(X, dtype=float)
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        return np.zeros((arr.shape[0], 2)), np.zeros(2)
    if standardize:
        mu, sd = standardize_fit(arr)
        Z = standardize_transform(arr, mu, sd)
    else:
        Z = arr - np.mean(arr, axis=0)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    eigvals = (S ** 2) / max(1, arr.shape[0] - 1)
    total_var = float(np.sum(eigvals))
    ratios = eigvals[:2] / (total_var if total_var > 1e-15 else 1.0)
    if len(ratios) < 2:
        ratios = np.pad(ratios, (0, 2 - len(ratios)))
    coords = U[:, :min(2, U.shape[1])] * S[:min(2, len(S))]
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
    return coords, ratios[:2]


def knn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """Euclidean k-Nearest Neighbors classifier."""
    k_use = min(max(1, int(k)), len(X_train))
    # Squared Euclidean distance matrix: (N_test, N_train)
    tr_sq = np.sum(X_train ** 2, axis=1)[None, :]
    te_sq = np.sum(X_test ** 2, axis=1)[:, None]
    dists = np.maximum(0.0, te_sq + tr_sq - 2.0 * (X_test @ X_train.T))
    nn_idx = np.argsort(dists, axis=1)[:, :k_use]
    preds = []
    for row_idx in nn_idx:
        labels_k = y_train[row_idx]
        vals, counts = np.unique(labels_k, return_counts=True)
        preds.append(vals[int(np.argmax(counts))])
    return np.asarray(preds)


def lda_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    reg: float = 1e-3,
) -> np.ndarray:
    """Regularized Linear Discriminant Analysis (pooled within-class covariance)."""
    classes = np.unique(y_train)
    n_samples, n_features = X_train.shape
    Sw = np.zeros((n_features, n_features), dtype=float)
    means: List[np.ndarray] = []
    priors: List[float] = []

    for c in classes:
        Xc = X_train[y_train == c]
        mc = np.mean(Xc, axis=0)
        means.append(mc)
        priors.append(len(Xc) / max(1, n_samples))
        diff = Xc - mc
        Sw += diff.T @ diff

    denom = max(1, n_samples - len(classes))
    Sw = Sw / denom
    diag_mean = float(np.mean(np.diag(Sw))) if n_features > 0 else 1.0
    Sw_reg = Sw + float(reg) * max(diag_mean, 1e-6) * np.eye(n_features)
    Sw_inv = np.linalg.pinv(Sw_reg)

    scores = np.zeros((len(X_test), len(classes)), dtype=float)
    for idx, (mc, pi) in enumerate(zip(means, priors)):
        w = Sw_inv @ mc
        b = -0.5 * float(mc @ w) + np.log(max(pi, 1e-12))
        scores[:, idx] = X_test @ w + b
    return classes[np.argmax(scores, axis=1)]


def ridge_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Multi-output Ridge regression with intercept."""
    mu_x = np.mean(X_train, axis=0)
    mu_y = np.mean(y_train, axis=0)
    Xc = X_train - mu_x
    yc = y_train - mu_y
    n_feat = X_train.shape[1]
    A = Xc.T @ Xc + float(alpha) * np.eye(n_feat)
    W = np.linalg.solve(A, Xc.T @ yc)
    return (X_test - mu_x) @ W + mu_y


def r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    return r2, rmse


def silhouette_samples_np(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute per-sample silhouette coefficient (Eq. 5.1)."""
    arr = np.asarray(X, dtype=float)
    lbl = np.asarray(labels)
    n = len(arr)
    uniq = np.unique(lbl)
    if n < 2 or len(uniq) < 2:
        return np.zeros(n, dtype=float)

    sq = np.sum(arr ** 2, axis=1)
    dists = np.sqrt(np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (arr @ arr.T)))
    s = np.zeros(n, dtype=float)

    for i in range(n):
        same = lbl == lbl[i]
        same_idx = np.where(same)[0]
        if len(same_idx) <= 1:
            s[i] = 0.0
            continue
        a_i = float(np.sum(dists[i, same_idx]) / (len(same_idx) - 1))
        b_i = float("inf")
        for c in uniq:
            if c == lbl[i]:
                continue
            other_idx = np.where(lbl == c)[0]
            if len(other_idx) > 0:
                b_i = min(b_i, float(np.mean(dists[i, other_idx])))
        denom = max(a_i, b_i)
        s[i] = (b_i - a_i) / denom if denom > 1e-15 else 0.0
    return s


def stratified_kfold(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold splits."""
    rng = np.random.default_rng(seed)
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        for k, val in enumerate(idx):
            folds[k % n_splits].append(int(val))
    all_idx = np.arange(len(y))
    splits = []
    for f in folds:
        te = np.array(sorted(f), dtype=int)
        mask = np.ones(len(y), dtype=bool)
        mask[te] = False
        tr = all_idx[mask]
        splits.append((tr, te))
    return splits


def group_leave_one_out(groups: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Leave-one-group-out splits (prevents time-series leakage across cuts/replicates)."""
    all_idx = np.arange(len(groups))
    splits = []
    for g in np.unique(groups):
        te = np.where(groups == g)[0]
        tr = all_idx[groups != g]
        splits.append((tr, te))
    return splits


def random_kfold(n: int, n_splits: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_splits)
    all_idx = np.arange(n)
    splits = []
    for te in folds:
        mask = np.ones(n, dtype=bool)
        mask[te] = False
        splits.append((all_idx[mask], te))
    return splits


def evaluate_cv(
    X: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    model: str = "knn",
    k: int = 5,
    reg: float = 1e-2,
) -> Tuple[float, float, np.ndarray]:
    """Run CV with fold-internal z-score standardization. Returns (mean_acc%, std_acc%, fold_accs%)."""
    accs: List[float] = []
    for tr, te in splits:
        mu, sd = standardize_fit(X[tr])
        Xtr = standardize_transform(X[tr], mu, sd)
        Xte = standardize_transform(X[te], mu, sd)
        if model == "knn":
            yp = knn_predict(Xtr, y[tr], Xte, k=k)
        elif model == "lda":
            yp = lda_fit_predict(Xtr, y[tr], Xte, reg=reg)
        else:
            raise ValueError(f"Unknown classifier: {model}")
        accs.append(float(np.mean(yp == y[te]) * 100.0))
    arr = np.asarray(accs, dtype=float)
    return float(np.mean(arr)), float(np.std(arr)), arr


# ---------------------------------------------------------------------------
# Feature Extraction Across Recordings
# ---------------------------------------------------------------------------

def featurize_recording(
    rec: Recording,
    filter_mode: str = "savgol",
    baseline_mode: str = "relative",
    n_base: int = 10,
    max_channels: Optional[int] = None,
    dft_bins: int = 0,
) -> np.ndarray:
    """Extract feature vector for a single Recording."""
    c_lim = rec.n_channels if max_channels is None else min(rec.n_channels, max_channels)
    dt = 1.0 / max(rec.fs, 1e-9)
    feats: List[float] = []

    for ch in range(c_lim):
        sig = dsp.baseline_correct(rec.X[:, ch], n_base=n_base, mode=baseline_mode)
        if filter_mode == "savgol":
            sig = dsp.savgol_filter(sig, window_length=11, polyorder=2, deriv=0, dt=dt)
        elif filter_mode == "hampel+savgol":
            sig = dsp.hampel(sig, k=9, nsigma=3.0)
            sig = dsp.savgol_filter(sig, window_length=11, polyorder=2, deriv=0, dt=dt)
        elif filter_mode == "median+savgol":
            sig = dsp.median_filter(sig, k=7)
            sig = dsp.savgol_filter(sig, window_length=11, polyorder=2, deriv=0, dt=dt)
        elif filter_mode == "ma15":
            h = dsp.moving_average_kernel(min(15, max(1, len(sig))))
            sig = dsp.convolve(sig, h, mode="same")

        if dft_bins > 0:
            spec = np.abs(dsp.fft(sig - np.mean(sig)))
            k_use = min(dft_bins, len(spec) // 2 + 1)
            f_vec = spec[:k_use]
            if len(f_vec) < dft_bins:
                f_vec = np.pad(f_vec, (0, dft_bins - len(f_vec)))
            feats.extend(f_vec.tolist())
        else:
            feats.extend(dsp.extract_5_features(sig, dt=dt).tolist())

    return np.asarray(feats, dtype=float)


# ---------------------------------------------------------------------------
# Bab 5 & Bab 7 Dataset Study Runners
# ---------------------------------------------------------------------------

def run_pork_study(recs: Optional[List[Recording]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    recs = recs if recs is not None else load_dataset("pork", root=root)
    y = np.array([r.label for r in recs])
    groups = np.array([r.meta.get("replicate", 0) for r in recs])
    X_raw = np.vstack([featurize_recording(r, filter_mode="none", baseline_mode="relative", n_base=5, max_channels=8) for r in recs])
    X_sg = np.vstack([featurize_recording(r, filter_mode="savgol", baseline_mode="relative", n_base=5, max_channels=8) for r in recs])

    splits_strat = stratified_kfold(y, n_splits=5)
    knn_raw = evaluate_cv(X_raw, y, splits_strat, model="knn", k=5)
    knn_sg = evaluate_cv(X_sg, y, splits_strat, model="knn", k=5)
    lda_sg = evaluate_cv(X_sg, y, splits_strat, model="lda", reg=1e-2)

    # Replicate-grouped CV (Bab 5 Latihan 1)
    # Group into 5 blocks of 12 replicates so every fold is a valid multi-class split
    rep_blocks = (groups - 1) // 12
    splits_rep = group_leave_one_out(rep_blocks)
    lda_rep = evaluate_cv(X_sg, y, splits_rep, model="lda", reg=1e-2)

    pca_raw_coords, pca_raw_var = pca_2d(X_raw)
    pca_sg_coords, pca_sg_var = pca_2d(X_sg)
    return {
        "dataset": "pork",
        "labels": y,
        "pca_raw": (pca_raw_coords, pca_raw_var),
        "pca_filt": (pca_sg_coords, pca_sg_var),
        "metrics": {
            "k-NN (tanpa filter, 5-fold)": f"{knn_raw[0]:.1f} +/- {knn_raw[1]:.1f}%",
            "k-NN (SG 11,2, 5-fold)": f"{knn_sg[0]:.1f} +/- {knn_sg[1]:.1f}%",
            "LDA (SG 11,2, 5-fold)": f"{lda_sg[0]:.1f} +/- {lda_sg[1]:.1f}%",
            "LDA (SG, grouped by replicate block)": f"{lda_rep[0]:.1f} +/- {lda_rep[1]:.1f}%",
        },
    }


def run_explosives_study(recs: Optional[List[Recording]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    recs = recs if recs is not None else load_dataset("explosives", root=root)
    y = np.array([r.label for r in recs])
    # Use MOX1..MOX6 (channels 1..7)
    def _mox_feat(r: Recording, dft_bins: int = 0) -> np.ndarray:
        sub = Recording(r.dataset, r.name, r.label, r.fs, r.time, r.X[:, 1:], r.channels[1:], r.meta)
        return featurize_recording(sub, filter_mode="savgol", baseline_mode="difference", n_base=5, dft_bins=dft_bins)

    X_time = np.vstack([_mox_feat(r, dft_bins=0) for r in recs])
    X_dft32 = np.vstack([_mox_feat(r, dft_bins=32) for r in recs])
    splits = stratified_kfold(y, n_splits=5)
    knn_time = evaluate_cv(X_time, y, splits, model="knn", k=5)
    lda_time = evaluate_cv(X_time, y, splits, model="lda", reg=1e-2)
    knn_dft = evaluate_cv(X_dft32, y, splits, model="knn", k=5)

    pca_coords, pca_var = pca_2d(X_dft32)
    return {
        "dataset": "explosives",
        "labels": y,
        "pca_raw": pca_2d(X_time),
        "pca_filt": (pca_coords, pca_var),
        "metrics": {
            "k-NN (SG, fitur waktu, 5-fold)": f"{knn_time[0]:.1f} +/- {knn_time[1]:.1f}%",
            "LDA (SG, fitur waktu, 5-fold)": f"{lda_time[0]:.1f} +/- {lda_time[1]:.1f}%",
            "k-NN (32 bin DFT/kanal, 5-fold)": f"{knn_dft[0]:.1f} +/- {knn_dft[1]:.1f}%",
        },
    }


def run_beef_study(recs: Optional[List[Recording]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    recs = recs if recs is not None else load_dataset("beef", root=root)
    # Sample-level matrix: each minute is a sample with MA-15 smoothing (Tabel 5.1)
    X_list, y_list, grp_list = [], [], []
    h15 = dsp.moving_average_kernel(15)
    for cut_idx, r in enumerate(recs):
        X_smooth = np.column_stack([dsp.convolve(r.X[:, c], h15, mode="same") for c in range(r.n_channels)])
        X_list.append(X_smooth)
        y_list.append(r.meta["quality"])
        grp_list.append(np.full(r.n_samples, cut_idx, dtype=int))

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    g_all = np.concatenate(grp_list)

    # Subsample 5x for fast interactive evaluation while preserving exact cut structure
    step = 5
    X_sub, y_sub, g_sub = X_all[::step], y_all[::step], g_all[::step]
    splits_rand = random_kfold(len(y_sub), n_splits=5)
    splits_loco = group_leave_one_out(g_sub)

    knn_rand = evaluate_cv(X_sub, y_sub, splits_rand, model="knn", k=5)
    lda_rand = evaluate_cv(X_sub, y_sub, splits_rand, model="lda", reg=1e-2)
    knn_loco = evaluate_cv(X_sub, y_sub, splits_loco, model="knn", k=5)
    lda_loco = evaluate_cv(X_sub, y_sub, splits_loco, model="lda", reg=1e-2)

    pca_coords, pca_var = pca_2d(X_sub[::4])
    return {
        "dataset": "beef",
        "labels": np.array([f"Q{q}" for q in y_sub[::4]]),
        "pca_raw": (pca_coords, pca_var),
        "pca_filt": (pca_coords, pca_var),
        "metrics": {
            "k-NN (MA15, lipatan acak - BOCOOR)": f"{knn_rand[0]:.1f} +/- {knn_rand[1]:.1f}%",
            "LDA (MA15, lipatan acak - BOCOR)": f"{lda_rand[0]:.1f} +/- {lda_rand[1]:.1f}%",
            "k-NN (MA15, leave-one-cut-out JUJUR)": f"{knn_loco[0]:.1f} +/- {knn_loco[1]:.1f}%",
            "LDA (MA15, leave-one-cut-out JUJUR)": f"{lda_loco[0]:.1f} +/- {lda_loco[1]:.1f}%",
        },
    }


def run_nh3_h2_study(recs: Optional[List[Recording]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    recs = recs if recs is not None else load_dataset("nh3_h2", root=root)
    feats = []
    targets = []
    for r in recs:
        dt = 1.0
        row_f = []
        for ch in range(r.n_channels):
            sig = dsp.savgol_filter(r.X[:, ch], window_length=21, polyorder=2, deriv=0, dt=dt)
            sig = dsp.baseline_correct(sig, n_base=20, mode="difference")
            peak = float(np.max(np.abs(sig)))
            area = float(np.trapezoid(sig, dx=dt)) if hasattr(np, "trapezoid") else float(np.trapz(sig, dx=dt))
            row_f.extend([np.log1p(peak), area])
        feats.append(row_f)
        targets.append([r.meta["nh3_ppm"], r.meta["h2_ppm"]])

    X = np.asarray(feats, dtype=float)
    Y = np.asarray(targets, dtype=float)
    n = len(X)
    preds = np.zeros_like(Y)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        mu, sd = standardize_fit(X[mask])
        Xtr = standardize_transform(X[mask], mu, sd)
        Xte = standardize_transform(X[i:i + 1], mu, sd)
        preds[i] = ridge_fit_predict(Xtr, Y[mask], Xte, alpha=1.0)[0]

    r2_nh3, rmse_nh3 = r2_and_rmse(Y[:, 0], preds[:, 0])
    r2_h2, rmse_h2 = r2_and_rmse(Y[:, 1], preds[:, 1])
    return {
        "dataset": "nh3_h2",
        "y_true": Y,
        "y_pred": preds,
        "metrics": {
            "NH3 LOO Ridge R^2": f"{r2_nh3:.3f}",
            "NH3 LOO RMSE": f"{rmse_nh3:.1f} ppm",
            "H2 LOO Ridge R^2": f"{r2_h2:.3f}",
            "H2 LOO RMSE": f"{rmse_h2:.1f} ppm",
        },
    }


def run_calibration_drift_study(
    recs: Optional[List[Recording]] = None,
    root: Optional[str] = None,
    drop_saturated: bool = True,
) -> Dict[str, Any]:
    recs = recs if recs is not None else load_dataset("calibration", root=root)
    n_total = len(recs)
    valid_recs = [r for r in recs if not (drop_saturated and r.meta.get("is_saturated", False))]
    n_sat = n_total - len(valid_recs)

    feats = np.vstack([
        featurize_recording(r, filter_mode="hampel+savgol", baseline_mode="difference", n_base=20, max_channels=39)
        for r in valid_recs
    ])
    y_chem = np.array([r.label for r in valid_recs])
    batches = np.array([r.meta["batch"] for r in valid_recs])

    b1_mask = batches == "Dec-2021"
    b2_mask = batches == "Apr-2022"
    X_b1, y_b1 = feats[b1_mask], y_chem[b1_mask]
    X_b2, y_b2 = feats[b2_mask], y_chem[b2_mask]

    splits_b1 = stratified_kfold(y_b1, n_splits=5)
    knn_b1 = evaluate_cv(X_b1, y_b1, splits_b1, model="knn", k=5)
    lda_b1 = evaluate_cv(X_b1, y_b1, splits_b1, model="lda", reg=1e-2)

    # Train batch 1 -> test batch 2 (uncorrected)
    mu1, sd1 = standardize_fit(X_b1)
    yp_b2_raw = lda_fit_predict(
        standardize_transform(X_b1, mu1, sd1),
        y_b1,
        standardize_transform(X_b2, mu1, sd1),
        reg=1e-2,
    )
    acc_cross_raw = float(np.mean(yp_b2_raw == y_b2) * 100.0)

    # Reference-gas drift correction using tetrahydrofuran (Bab 5 Latihan 2)
    ref_chem = "tetrahydrofuran"
    ref1 = X_b1[y_b1 == ref_chem]
    ref2 = X_b2[y_b2 == ref_chem]
    acc_cross_corr = acc_cross_raw
    if len(ref1) > 0 and len(ref2) > 0:
        m1 = np.mean(ref1, axis=0)
        m2 = np.mean(ref2, axis=0)
        ratio = np.where(np.abs(m2) > 1e-9, m1 / m2, 1.0)
        ratio = np.clip(ratio, 0.1, 10.0)
        X_b2_corr = X_b2 * ratio
        yp_b2_corr = lda_fit_predict(
            standardize_transform(X_b1, mu1, sd1),
            y_b1,
            standardize_transform(X_b2_corr, mu1, sd1),
            reg=1e-2,
        )
        acc_cross_corr = float(np.mean(yp_b2_corr == y_b2) * 100.0)

    # Per-chemical silhouette score between Batch 1 and Batch 2
    mu_all, sd_all = standardize_fit(feats)
    feats_z = standardize_transform(feats, mu_all, sd_all)
    sil_per_chem: Dict[str, float] = {}
    for chem in sorted(np.unique(y_chem)):
        cmask = y_chem == chem
        if len(np.unique(batches[cmask])) >= 2:
            s_vals = silhouette_samples_np(feats_z[cmask], batches[cmask])
            sil_per_chem[chem] = float(np.mean(s_vals))

    pca_coords, pca_var = pca_2d(feats)
    return {
        "dataset": "calibration",
        "labels": y_chem,
        "batches": batches,
        "pca_filt": (pca_coords, pca_var),
        "silhouette_per_chemical": dict(sorted(sil_per_chem.items(), key=lambda kv: kv[1])),
        "metrics": {
            "Total / Valid / Saturated (>1%)": f"{n_total} / {len(valid_recs)} / {n_sat}",
            "Batch 1 k-NN (Hampel+SG, 5-fold)": f"{knn_b1[0]:.1f} +/- {knn_b1[1]:.1f}%",
            "Batch 1 LDA (Hampel+SG, 5-fold)": f"{lda_b1[0]:.1f} +/- {lda_b1[1]:.1f}%",
            "Lintas Batch (Dec21 -> Apr22, LDA mentah)": f"{acc_cross_raw:.1f}%",
            "Lintas Batch (Koreksi Tetrahydrofuran, LDA)": f"{acc_cross_corr:.1f}%",
        },
    }


def run_ob_study(recs: Optional[List[Recording]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    """Bab 5 Latihan 3 & Proyek P5: Staircase thermal modulation as signal along voltage axis."""
    recs = recs if recs is not None else load_dataset("ob", root=root)
    y = np.array([r.label for r in recs])
    X_raw = np.vstack([r.X.T.reshape(-1) for r in recs])  # 450 raw features
    X_deriv = np.vstack([
        np.column_stack([dsp.savgol_filter(r.X[:, c], window_length=5, polyorder=2, deriv=1, dt=0.2) for c in range(r.n_channels)]).T.reshape(-1)
        for r in recs
    ])
    X_dft = np.vstack([
        np.column_stack([np.abs(dsp.fft(r.X[:, c] - np.mean(r.X[:, c])))[:8] for c in range(r.n_channels)]).T.reshape(-1)
        for r in recs
    ])

    splits = stratified_kfold(y, n_splits=5)
    lda_raw = evaluate_cv(X_raw, y, splits, model="lda", reg=1e-2)
    lda_deriv = evaluate_cv(X_deriv, y, splits, model="lda", reg=1e-2)
    lda_dft = evaluate_cv(X_dft, y, splits, model="lda", reg=1e-2)

    return {
        "dataset": "ob",
        "labels": y,
        "pca_raw": pca_2d(X_raw),
        "pca_filt": pca_2d(X_deriv),
        "metrics": {
            "LDA Fitur Mentah (450 dim, 5-fold)": f"{lda_raw[0]:.1f} +/- {lda_raw[1]:.1f}%",
            "LDA Turunan SG thd Tegangan (5-fold)": f"{lda_deriv[0]:.1f} +/- {lda_deriv[1]:.1f}%",
            "LDA Deskriptor DFT Tegangan (5-fold)": f"{lda_dft[0]:.1f} +/- {lda_dft[1]:.1f}%",
        },
    }


def run_polymer_study(recs: Optional[List[Recording]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    """Bab 2/3 & Proyek P4: Onset detection & cycle segmentation on 31.7 h polymer array."""
    recs = recs if recs is not None else load_dataset("polymer", root=root)
    rec = recs[0]
    s0 = rec.X[:, 0]  # IDA1-S1
    dt = 1.0 / rec.fs
    onsets_4, deriv, thr_4 = dsp.detect_onsets(s0, dt=dt, sg_win=9, sg_poly=2, n_mad=4.0, min_separation=25)
    onsets_3, _, _ = dsp.detect_onsets(s0, dt=dt, sg_win=9, sg_poly=2, n_mad=3.0, min_separation=25)
    onsets_6, _, _ = dsp.detect_onsets(s0, dt=dt, sg_win=9, sg_poly=2, n_mad=6.0, min_separation=25)

    # Segment into 80-sample cycles and compute deltaR/R0 peak features across 56 channels
    cyc_len = 80
    n_cyc = rec.n_samples // cyc_len
    cyc_feats = []
    for c_idx in range(n_cyc):
        seg = rec.X[c_idx * cyc_len:(c_idx + 1) * cyc_len, :]
        r0 = np.mean(seg[:10, :], axis=0)
        r0 = np.where(np.abs(r0) > 1e-9, r0, 1.0)
        rel = (seg - r0) / r0
        cyc_feats.append(np.max(np.abs(rel), axis=0))
    X_cyc = np.asarray(cyc_feats, dtype=float)
    pca_coords, pca_var = pca_2d(X_cyc)
    return {
        "dataset": "polymer",
        "labels": np.array([f"Cycle_{i+1:02d}" for i in range(n_cyc)]),
        "pca_raw": (pca_coords, pca_var),
        "pca_filt": (pca_coords, pca_var),
        "onsets_4mad": onsets_4,
        "metrics": {
            "Jumlah siklus (80 sampel/siklus)": f"{n_cyc}",
            "Onset terdeteksi (IDA1-S1, 4x MAD)": f"{len(onsets_4)} (3x={len(onsets_3)}, 6x={len(onsets_6)})",
            "Ambang 4x MAD (dR/dt)": f"{thr_4:.3f} Ohm/s",
        },
    }


def run_fruit_fusion_study(recs: Optional[List[Recording]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    """Proyek P8: Session segmentation & Gas+NIR fusion for ripeness prediction."""
    recs = recs if recs is not None else load_dataset("fruit", root=root)
    # Group 4 sensor streams by (commodity, unit)
    by_unit: Dict[Tuple[str, str], Dict[str, Recording]] = {}
    for r in recs:
        key = (str(r.meta.get("commodity", "")), str(r.meta.get("unit", "")))
        by_unit.setdefault(key, {})[str(r.meta.get("sensor_type", ""))] = r

    X_gas, X_nir, y_rip = [], [], []
    for (comm, unit), streams in sorted(by_unit.items()):
        if not all(k in streams for k in ("MQ4", "MQ135", "TGS2602", "AS7263")):
            continue
        nir = streams["AS7263"]
        # Use session-level statistics for Gas & NIR fusion at dominant ripeness
        gas_vec = []
        for s_name in ("MQ4", "MQ135", "TGS2602"):
            v = streams[s_name].X[:, 0]
            gas_vec.extend([float(np.mean(v)), float(np.std(v)), float(np.max(v))])
        nir_vec = np.concatenate([np.mean(nir.X, axis=0), np.std(nir.X, axis=0)]).tolist()
        X_gas.append(gas_vec)
        X_nir.append(nir_vec)
        y_rip.append(str(nir.meta.get("dominant_ripeness", "Ripe")))

    Xg = np.asarray(X_gas, dtype=float)
    Xn = np.asarray(X_nir, dtype=float)
    X_fused = np.hstack([Xg, Xn])
    y = np.asarray(y_rip)

    splits = stratified_kfold(y, n_splits=5)
    lda_gas = evaluate_cv(Xg, y, splits, model="lda", reg=1e-2)
    lda_nir = evaluate_cv(Xn, y, splits, model="lda", reg=1e-2)
    lda_fus = evaluate_cv(X_fused, y, splits, model="lda", reg=1e-2)
    knn_fus = evaluate_cv(X_fused, y, splits, model="knn", k=5)

    return {
        "dataset": "fruit",
        "labels": y,
        "pca_raw": pca_2d(Xg),
        "pca_filt": pca_2d(X_fused),
        "metrics": {
            "Unit lengkap (Gas+NIR)": f"{len(y)} unit",
            "LDA Gas saja (MQ4, MQ135, TGS2602)": f"{lda_gas[0]:.1f} +/- {lda_gas[1]:.1f}%",
            "LDA NIR saja (6 kanal AS7263)": f"{lda_nir[0]:.1f} +/- {lda_nir[1]:.1f}%",
            "LDA Fusi Gas + NIR (5-fold)": f"{lda_fus[0]:.1f} +/- {lda_fus[1]:.1f}%",
            "k-NN Fusi Gas + NIR (5-fold)": f"{knn_fus[0]:.1f} +/- {knn_fus[1]:.1f}%",
        },
    }
