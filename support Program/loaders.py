"""Dataset loaders for the 8 public E-Nose datasets and Unified CSV format.

All dataset files under Datasets/ are opened strictly in read-only mode.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import h5py
import numpy as np
import openpyxl
import pandas as pd


DEFAULT_DATASETS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Datasets")
)

CALIBRATION_CHEM_MAP: Dict[str, str] = {
    "anqi": "ammonia",
    "ben": "benzene",
    "bingtong": "acetone",
    "jiaben": "toluene",
    "jiaquan": "formaldehyde",
    "silvyixi": "tetrachloroethylene",
    "siqingfunan": "tetrahydrofuran",
    "yibingcun": "isopropanol",
    "yichun": "ethanol",
    "yiquan": "acetaldehyde",
    "yisuan": "acetic acid",
    "yisuanyizhi": "ethyl acetate",
    "zhengdingan": "n-butylamine",
    "zhengjiwan": "n-hexane",
}

DATASET_CATALOG: Dict[str, Dict[str, str]] = {
    "beef": {
        "title": "1. Beef Cuts Spoilage (12 potongan daging)",
        "folder": "Dataset for electronic nose from various beef cuts",
        "sensors": "11 MOS (seri MQ)",
        "ts": "60 s (fs = 1/60 Hz)",
        "task": "Klasifikasi kualitas 1-4 per menit & regresi TVC (leave-one-cut-out)",
    },
    "pork": {
        "title": "2. Pork Adulteration (Pemalsuan daging babi)",
        "folder": "The dataset for pork adulteration from electronic nose system",
        "sensors": "8 MOS (MQ) + Suhu + RH",
        "ts": "2 s (fs = 0.5 Hz)",
        "task": "Klasifikasi 7 komposisi S000-S100 (60 ulangan/kelas)",
    },
    "nh3_h2": {
        "title": "3. NH3/H2 Gas Mixture (Campuran NH3 & H2)",
        "folder": "NH3H2 Gas mixture dataset for Electronic Nose system",
        "sensors": "10 kanal ternormalisasi",
        "ts": "1 sampel (fs = 1.0 Hz)",
        "task": "Regresi konsentrasi dua keluaran NH3 & H2 (0-350 ppm)",
    },
    "explosives": {
        "title": "4. Mixed Explosives (Bahan peledak campuran)",
        "folder": "Mixed explosives dataset",
        "sensors": "Suhu + 6 MOX (7 kanal)",
        "ts": "1 s (fs = 1.0 Hz)",
        "task": "Klasifikasi biner Explosives vs No_explosives",
    },
    "polymer": {
        "title": "5. Polymer Vapour Array (Larik sensor polimer)",
        "folder": "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation",
        "sensors": "56 komposit polimer-karbon (8 IDA x 7)",
        "ts": "30 s (fs = 1/30 Hz)",
        "task": "Deteksi onset, matched filter, STFT, klasifikasi 4 uap & regresi 9 konsentrasi",
    },
    "ob": {
        "title": "6. Staircase Thermal Modulation (OB)",
        "folder": "Staircase thermal modulation artificial OB dataset",
        "sensors": "30 MOS x 15 tegangan pemanas",
        "ts": "0.2 V/langkah (fs = 5.0 /V)",
        "task": "Klasifikasi 11 bau x 9 ulangan sepanjang sumbu tegangan",
    },
    "calibration": {
        "title": "7. Calibration Chemicals (Kalibrasi & Drift)",
        "folder": "Calibration chemicals selection for electronic noses based on Silhouette coefficient",
        "sensors": "39 kanal gas + 7 lingkungan",
        "ts": "1 s (fs = 1.0 Hz)",
        "task": "Klasifikasi 14 bahan kimia, deteksi spike/saturasi, drift antar-batch (Silhouette)",
    },
    "fruit": {
        "title": "8. Fruit & Vegetable Quality (Buah & Sayur)",
        "folder": "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables",
        "sensors": "MQ-4, MQ-135, TGS2602, AS7263 (6 kanal NIR)",
        "ts": "Tidak seragam (~67 s gas, ~1 hari NIR)",
        "task": "Segmentasi sesi, interpolasi ulang, fusi gas+NIR untuk kematangan",
    },
}


@dataclass
class Recording:
    """Unified representation of one E-Nose recording (Kode 1.1 / Tabel 1.1)."""

    dataset: str
    name: str
    label: str
    fs: float
    time: np.ndarray
    X: np.ndarray
    channels: List[str]
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1]) if self.X.ndim == 2 else 1


def _resolve_root(root: Optional[str]) -> str:
    return os.path.abspath(root) if root else DEFAULT_DATASETS_DIR


# ---------------------------------------------------------------------------
# 1. Beef Cuts
# ---------------------------------------------------------------------------

def load_beef(root: Optional[str] = None) -> List[Recording]:
    base = _resolve_root(root)
    path = os.path.join(
        base,
        DATASET_CATALOG["beef"]["folder"],
        "e-nose_dataset_12_beef_cuts.xlsx",
    )
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    recordings: List[Recording] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if len(rows) < 2:
                continue
            header = [str(c).strip() if c is not None else "" for c in rows[0]]
            sensor_cols = [i for i, h in enumerate(header) if h.startswith("MQ")]
            channels = [header[i] for i in sensor_cols]
            mins: List[float] = []
            tvcs: List[float] = []
            quals: List[int] = []
            data_rows: List[List[float]] = []

            for r in rows[1:]:
                if r is None or r[0] is None:
                    continue
                minute = float(r[0])
                tvc = float(r[1]) if r[1] is not None else np.nan
                raw_lbl = r[2]
                if isinstance(raw_lbl, (int, float)) and not np.isnan(raw_lbl):
                    q = int(raw_lbl)
                else:
                    q = 1 if tvc < 3.0 else (2 if tvc < 4.0 else (3 if tvc < 5.0 else 4))
                vals = [float(r[i]) if r[i] is not None else np.nan for i in sensor_cols]
                mins.append(minute)
                tvcs.append(tvc)
                quals.append(q)
                data_rows.append(vals)

            X = np.asarray(data_rows, dtype=float)
            time_s = (np.asarray(mins, dtype=float) - mins[0]) * 60.0
            cut_label = re.sub(r"^\d+\.", "", sheet_name).strip()
            recordings.append(
                Recording(
                    dataset="beef",
                    name=sheet_name,
                    label=cut_label,
                    fs=1.0 / 60.0,
                    time=time_s,
                    X=X,
                    channels=channels,
                    meta={
                        "tvc": np.asarray(tvcs, dtype=float),
                        "quality": np.asarray(quals, dtype=int),
                        "minutes": np.asarray(mins, dtype=float),
                        "cut_name": cut_label,
                    },
                )
            )
    finally:
        wb.close()
    return recordings


# ---------------------------------------------------------------------------
# 2. Pork Adulteration
# ---------------------------------------------------------------------------

def load_pork(root: Optional[str] = None) -> List[Recording]:
    base = _resolve_root(root)
    pork_dir = os.path.join(base, DATASET_CATALOG["pork"]["folder"], "Data_Pork_Adulteration")
    channels = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138", "Temp", "RH"]
    files = sorted(f for f in os.listdir(pork_dir) if f.lower().endswith(".csv"))
    recordings: List[Recording] = []
    fs = 0.5  # Ts = 2 s (120 s / 60 samples)

    for fn in files:
        fp = os.path.join(pork_dir, fn)
        arr = np.loadtxt(fp, delimiter=",", dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        stem = os.path.splitext(fn)[0]
        parts = stem.split("_")
        label = parts[0]
        rep = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        pork_pct = int(label[1:]) if label.startswith("S") and label[1:].isdigit() else 0
        time_s = np.arange(arr.shape[0], dtype=float) / fs
        recordings.append(
            Recording(
                dataset="pork",
                name=stem,
                label=label,
                fs=fs,
                time=time_s,
                X=arr,
                channels=channels[:arr.shape[1]],
                meta={"replicate": rep, "pork_pct": pork_pct, "n_gas_channels": 8},
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 3. NH3/H2 Gas Mixture
# ---------------------------------------------------------------------------

def load_nh3_h2(root: Optional[str] = None) -> List[Recording]:
    base = _resolve_root(root)
    fp = os.path.join(base, DATASET_CATALOG["nh3_h2"]["folder"], "Private Dataset mix NH3H2.csv")
    df = pd.read_csv(fp)
    feat_cols = [c for c in df.columns if c.lower().startswith("feature")]
    channels = [f"ch{i+1}" for i in range(len(feat_cols))]
    recordings: List[Recording] = []

    for lbl_id, grp in df.groupby("Label", sort=True):
        nh3 = float(grp["Gas A"].iloc[0])
        h2 = float(grp["Gas B"].iloc[0])
        X = grp[feat_cols].to_numpy(dtype=float)
        time_s = np.arange(X.shape[0], dtype=float)
        name = f"mix_{int(lbl_id):02d}_NH3_{int(nh3)}_H2_{int(h2)}"
        recordings.append(
            Recording(
                dataset="nh3_h2",
                name=name,
                label=f"NH3={int(nh3)}, H2={int(h2)} ppm",
                fs=1.0,
                time=time_s,
                X=X,
                channels=channels,
                meta={"mix_id": int(lbl_id), "nh3_ppm": nh3, "h2_ppm": h2},
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 4. Mixed Explosives
# ---------------------------------------------------------------------------

def load_explosives(root: Optional[str] = None) -> List[Recording]:
    base = _resolve_root(root)
    exp_dir = os.path.join(base, DATASET_CATALOG["explosives"]["folder"], "mixed_explosives_dataset")
    h5_path = os.path.join(exp_dir, "sensors_data_augmented.h5")
    lbl_path = os.path.join(exp_dir, "binary_labels_augmented.txt")

    with h5py.File(h5_path, "r") as h5:
        key = list(h5.keys())[0]
        arr = h5[key][:]  # shape (420, 7, 300)

    with open(lbl_path, "r", encoding="utf-8", errors="replace") as f:
        labels = [line.strip() for line in f if line.strip()]

    channels = ["Temp", "MOX1", "MOX2", "MOX3", "MOX4", "MOX5", "MOX6"]
    fs = 1.0
    recordings: List[Recording] = []
    n_rec = min(arr.shape[0], len(labels))
    for i in range(n_rec):
        X = arr[i].T.astype(float)  # (300, 7)
        lbl = labels[i]
        time_s = np.arange(X.shape[0], dtype=float) / fs
        recordings.append(
            Recording(
                dataset="explosives",
                name=f"expl_{i:03d}_{lbl}",
                label=lbl,
                fs=fs,
                time=time_s,
                X=X,
                channels=channels[:X.shape[1]],
                meta={"binary_label": 1 if lbl.lower() == "explosives" else 0},
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 5. Polymer Vapour Array
# ---------------------------------------------------------------------------

def load_polymer(root: Optional[str] = None) -> List[Recording]:
    base = _resolve_root(root)
    fp = os.path.join(
        base,
        DATASET_CATALOG["polymer"]["folder"],
        "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation.xlsx",
    )
    wb = openpyxl.load_workbook(fp, data_only=True, read_only=True)
    try:
        ws = wb["Raw Data"]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    ida_row = rows[0]
    sens_row = rows[1]
    channels: List[str] = []
    cur_ida = "IDA1"
    for ida_val, s_val in zip(ida_row, sens_row):
        if ida_val is not None:
            cur_ida = str(ida_val).replace("#", "").replace(" ", "")
        s_num = str(s_val).replace("Sensor", "S").replace(" ", "") if s_val else "S"
        channels.append(f"{cur_ida}-{s_num}")

    data_rows = []
    for r in rows[2:]:
        if r is None or all(v is None for v in r):
            continue
        data_rows.append([float(v) if v is not None else np.nan for v in r[:len(channels)]])

    X = np.asarray(data_rows, dtype=float)
    fs = 1.0 / 30.0  # Ts = 30 s
    time_s = np.arange(X.shape[0], dtype=float) / fs
    return [
        Recording(
            dataset="polymer",
            name="polymer_31.7h_47cycles",
            label="4_vapours_9_concentrations",
            fs=fs,
            time=time_s,
            X=X,
            channels=channels,
            meta={"cycle_samples": 80, "n_cycles": 47},
        )
    ]


# ---------------------------------------------------------------------------
# 6. Staircase Thermal Modulation (OB)
# ---------------------------------------------------------------------------

def load_ob(root: Optional[str] = None) -> List[Recording]:
    base = _resolve_root(root)
    ob_dir = os.path.join(base, DATASET_CATALOG["ob"]["folder"])
    X_all = pd.read_excel(os.path.join(ob_dir, "data.xlsx"), header=None).to_numpy(dtype=float)
    y_all = pd.read_excel(os.path.join(ob_dir, "label.xlsx"), header=None).iloc[:, 0].to_numpy(dtype=int)

    channels = [f"MOS{i+1:02d}" for i in range(30)]
    voltages = np.linspace(2.2, 5.0, 15)
    fs = 5.0  # dt = 0.2 V
    recordings: List[Recording] = []
    rep_counter: Dict[int, int] = {}

    for idx in range(X_all.shape[0]):
        odor = int(y_all[idx])
        rep_counter[odor] = rep_counter.get(odor, 0) + 1
        rep = rep_counter[odor]
        # 450 cols = 30 sensors x 15 voltages -> reshape (30, 15).T -> (15, 30)
        mat = X_all[idx].reshape(30, 15).T.copy()
        recordings.append(
            Recording(
                dataset="ob",
                name=f"odor_{odor:02d}_rep_{rep}",
                label=f"Odor_{odor:02d}",
                fs=fs,
                time=voltages.copy(),
                X=mat,
                channels=channels,
                meta={"odor_id": odor, "replicate": rep, "x_axis_unit": "V"},
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 7. Calibration Chemicals
# ---------------------------------------------------------------------------

def load_calibration(root: Optional[str] = None, max_files: Optional[int] = None) -> List[Recording]:
    base = _resolve_root(root)
    cal_root = os.path.join(base, DATASET_CATALOG["calibration"]["folder"], "data", "dataset")
    batches = [("jiaozhun", "Dec-2021"), ("jiaozhdf", "Apr-2022")]
    gas_cols = [f"G{i+1:02d}" for i in range(39)]
    env_cols = [f"Env{i+1}" for i in range(7)]
    channels = gas_cols + env_cols

    recordings: List[Recording] = []
    for folder, batch_label in batches:
        bdir = os.path.join(cal_root, folder)
        if not os.path.isdir(bdir):
            continue
        files = sorted(f for f in os.listdir(bdir) if f.lower().endswith(".txt"))
        for fn in files:
            if max_files is not None and len(recordings) >= max_files:
                return recordings
            fp = os.path.join(bdir, fn)
            try:
                # Fast C-engine read for cols [5..50]: 7 env + 39 gas channels
                df_c = pd.read_csv(
                    fp,
                    sep=r"\s+",
                    header=None,
                    usecols=list(range(5, 51)),
                    dtype=float,
                    engine="c",
                )
                arr = df_c.to_numpy(dtype=float)
                # Reorder to [G01..G39 (cols 7..45), Env1..Env7 (cols 0..6)]
                X = np.hstack([arr[:, 7:], arr[:, :7]])
            except Exception:
                rows_num: List[List[float]] = []
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        toks = line.strip().split()
                        if len(toks) < 51:
                            continue
                        try:
                            gas_vals = [float(x) for x in toks[12:51]]
                            env_vals = [float(x) for x in toks[5:12]]
                            rows_num.append(gas_vals + env_vals)
                        except ValueError:
                            continue
                if not rows_num:
                    continue
                X = np.asarray(rows_num, dtype=float)
            if X.size == 0:
                continue
            stem = os.path.splitext(fn)[0]
            parts = stem.split("-")
            pinyin = parts[1].lower() if len(parts) >= 2 else "unknown"
            chem = CALIBRATION_CHEM_MAP.get(pinyin, pinyin)
            conc_str = parts[2] if len(parts) >= 3 else ""
            conc_match = re.search(r"(\d+)", conc_str)
            conc_ppm = float(conc_match.group(1)) if conc_match else 0.0
            rep = int(parts[3]) if len(parts) >= 4 and parts[3].isdigit() else 1

            sat_frac = float(np.mean(X[:, :39] < -1000.0))
            time_s = np.arange(X.shape[0], dtype=float)
            recordings.append(
                Recording(
                    dataset="calibration",
                    name=f"{stem}_{chem}",
                    label=chem,
                    fs=1.0,
                    time=time_s,
                    X=X,
                    channels=channels,
                    meta={
                        "batch": batch_label,
                        "chemical_pinyin": pinyin,
                        "chemical": chem,
                        "concentration_ppm": conc_ppm,
                        "replicate": rep,
                        "n_gas_channels": 39,
                        "saturation_fraction": sat_frac,
                        "is_saturated": sat_frac > 0.01,
                    },
                )
            )
    return recordings


# ---------------------------------------------------------------------------
# 8. Fruit & Vegetable Quality
# ---------------------------------------------------------------------------

def load_fruit(root: Optional[str] = None) -> List[Recording]:
    base = _resolve_root(root)
    fr_root = os.path.join(base, DATASET_CATALOG["fruit"]["folder"], "Dataset")
    recordings: List[Recording] = []

    for cat in sorted(os.listdir(fr_root)):
        cat_dir = os.path.join(fr_root, cat)
        if not os.path.isdir(cat_dir):
            continue
        for commodity in sorted(os.listdir(cat_dir)):
            comm_dir = os.path.join(cat_dir, commodity)
            if not os.path.isdir(comm_dir):
                continue
            unit_fallback_label: Dict[str, str] = {}
            parsed_dfs: List[tuple[str, pd.DataFrame]] = []
            for fn in sorted(os.listdir(comm_dir)):
                if not fn.lower().endswith(".csv"):
                    continue
                fp = os.path.join(comm_dir, fn)
                sensor_type = fn.split("-")[0].upper()
                df = pd.read_csv(fp)
                if df.empty:
                    continue
                split_val = df["value"].astype(str).str.split(":", n=1, expand=True)
                df = df.copy()
                df["_unit"] = split_val[0].str.strip()
                df["_num_str"] = split_val[1].str.strip()
                df["_ts"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
                lbl_col = "label" if "label" in df.columns else ("level" if "level" in df.columns else None)
                if lbl_col is not None:
                    df["_lbl"] = df[lbl_col].astype(str)
                    for u_name, u_grp in df.groupby("_unit"):
                        unit_fallback_label[str(u_name)] = u_grp["_lbl"].mode().iloc[0]
                parsed_dfs.append((sensor_type, df))

            for sensor_type, df in parsed_dfs:
                for unit_name, grp in df.groupby("_unit", sort=True):
                    grp = grp.sort_values("_ts")
                    ts = grp["_ts"]
                    t0 = ts.iloc[0]
                    time_s = (ts - t0).dt.total_seconds().to_numpy(dtype=float)

                    if sensor_type == "AS7263":
                        mat = []
                        for s in grp["_num_str"]:
                            vals = [float(v) for v in s.split(",") if v.strip()]
                            mat.append(vals[:6])
                        X = np.asarray(mat, dtype=float)
                        channels = [f"NIR_{k+1}" for k in range(X.shape[1])]
                    else:
                        vals = grp["_num_str"].astype(float).to_numpy(dtype=float)
                        X = vals[:, None]
                        channels = [sensor_type]

                    dt = np.diff(time_s)
                    pos_dt = dt[dt > 0]
                    med_dt = float(np.median(pos_dt)) if len(pos_dt) else 67.0
                    fs_est = 1.0 / med_dt if med_dt > 0 else 1.0
                    if "_lbl" in grp.columns:
                        ripeness_seq = grp["_lbl"].tolist()
                        dominant_lbl = grp["_lbl"].mode().iloc[0]
                    else:
                        dominant_lbl = unit_fallback_label.get(str(unit_name), "Unknown")
                        ripeness_seq = [dominant_lbl] * len(grp)

                    recordings.append(
                        Recording(
                            dataset="fruit",
                            name=f"{commodity}_{unit_name}_{sensor_type}",
                            label=f"{commodity}:{dominant_lbl}",
                            fs=fs_est,
                            time=time_s,
                            X=X,
                            channels=channels,
                            meta={
                                "category": cat,
                                "commodity": commodity,
                                "unit": str(unit_name),
                                "sensor_type": sensor_type,
                                "ripeness_series": ripeness_seq,
                                "dominant_ripeness": dominant_lbl,
                                "timestamps_iso": grp["created_at"].astype(str).tolist(),
                            },
                        )
                    )
    return recordings


# ---------------------------------------------------------------------------
# Unified Dispatcher & Unified CSV I/O (Kode 1.1)
# ---------------------------------------------------------------------------

_LOADERS: Dict[str, Callable[..., List[Recording]]] = {
    "beef": load_beef,
    "pork": load_pork,
    "nh3_h2": load_nh3_h2,
    "explosives": load_explosives,
    "polymer": load_polymer,
    "ob": load_ob,
    "calibration": load_calibration,
    "fruit": load_fruit,
}


def load_dataset(key: str, root: Optional[str] = None) -> List[Recording]:
    k = key.strip().lower()
    if k not in _LOADERS:
        raise ValueError(f"Unknown dataset key '{key}'. Available: {list(_LOADERS)}")
    return _LOADERS[k](root=root)


def save_unified_csv(rec: Recording, path: str) -> None:
    """Save a Recording in Kode 1.1 Unified CSV format."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header_comment = (
        f"# dataset={rec.dataset}; name={rec.name}; "
        f"label={rec.label}; fs={rec.fs:.8g}\n"
    )
    cols = ["time_s"] + list(rec.channels)
    mat = np.column_stack([rec.time, rec.X])
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(header_comment)
        f.write(",".join(cols) + "\n")
        for row in mat:
            f.write(",".join(f"{v:.8g}" for v in row) + "\n")


def load_unified_csv(path: str) -> Recording:
    """Load a Unified CSV file (Kode 1.1)."""
    meta: Dict[str, str] = {"dataset": "custom", "name": os.path.basename(path), "label": "unknown"}
    fs = 1.0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
        if first_line.startswith("#"):
            body = first_line[1:].strip()
            for item in body.split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k == "fs":
                        try:
                            fs = float(v)
                        except ValueError:
                            fs = 1.0
                    else:
                        meta[k] = v
            col_line = f.readline().strip()
        else:
            col_line = first_line

    headers = [h.strip() for h in col_line.split(",")]
    data = np.loadtxt(path, delimiter=",", comments="#", skiprows=1 if not first_line.startswith("#") else 2)
    if data.ndim == 1:
        data = data[None, :]
    time_s = data[:, 0]
    X = data[:, 1:]
    channels = headers[1:] if len(headers) > 1 else [f"ch{i+1}" for i in range(X.shape[1])]
    if fs == 1.0 and len(time_s) > 1:
        dt = float(np.median(np.diff(time_s)))
        if dt > 0:
            fs = 1.0 / dt
    return Recording(
        dataset=meta["dataset"],
        name=meta["name"],
        label=meta["label"],
        fs=fs,
        time=time_s,
        X=X,
        channels=channels,
        meta={"source_file": path},
    )
