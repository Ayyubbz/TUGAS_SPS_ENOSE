"""Main launcher for E-Nose Signal Lab (Modul SPS Lanjut).

Usage:
  python run_enose_lab.py                  # Launch interactive GUI
  python run_enose_lab.py --dataset pork   # Launch GUI with specific dataset
  python run_enose_lab.py --summary        # Print summary & anomaly diagnostics for all 8 datasets
  python run_enose_lab.py --study pork     # Run Bab 5 analysis on one dataset in CLI
  python run_enose_lab.py --run-tests      # Run DSP & dataset loader verification tests
  python run_enose_lab.py --export-unified # Export sample_data/ Unified CSV files
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest

from sps_enose import dsp, loaders, ml


def print_summary() -> None:
    print("=== RINGKASAN 8 DATASET E-NOSE (BAB 1) ===")
    for key, info in loaders.DATASET_CATALOG.items():
        recs = loaders.load_dataset(key)
        med_n = int(sum(r.n_samples for r in recs) / max(1, len(recs)))
        n_ch = recs[0].n_channels if recs else 0
        sat_cnt = sum(1 for r in recs if r.meta.get("is_saturated", False))
        diag0 = dsp.detect_data_issues(recs[0].X, recs[0].time, recs[0].fs)
        print(
            f"- {key:<12} | rekaman={len(recs):>3} | N0={recs[0].n_samples:>4} (avg={med_n:>4}) | "
            f"C={n_ch:>2} | fs={recs[0].fs:.4g} Hz | sat>1%={sat_cnt} | "
            f"hold0={diag0['repeat_fraction']*100:.1f}% | dt_cv0={diag0['dt_cv']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="E-Nose Signal Lab — Modul SPS Lanjut")
    parser.add_argument("--dataset", default="explosives", choices=list(loaders.DATASET_CATALOG.keys()))
    parser.add_argument("--summary", action="store_true", help="Tampilkan ringkasan 8 dataset di terminal")
    parser.add_argument("--study", choices=list(loaders.DATASET_CATALOG.keys()), help="Jalankan studi Bab 5 di CLI")
    parser.add_argument("--run-tests", action="store_true", help="Jalankan uji unit DSP & loader")
    parser.add_argument("--export-unified", action="store_true", help="Ekspor sampel CSV terpadu ke sample_data/")
    args = parser.parse_args()

    if args.run_tests:
        suite = unittest.defaultTestLoader.discover(
            start_dir=os.path.join(os.path.dirname(__file__), "tests"),
            pattern="test_*.py",
        )
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)

    if args.export_unified:
        from scripts.export_unified import export_unified
        n = export_unified()
        print(f"Selesai mengekspor {n} berkas CSV terpadu ke sample_data/.")
        return

    if args.summary:
        print_summary()
        return

    if args.study:
        runners = {
            "pork": ml.run_pork_study,
            "explosives": ml.run_explosives_study,
            "beef": ml.run_beef_study,
            "nh3_h2": ml.run_nh3_h2_study,
            "calibration": ml.run_calibration_drift_study,
            "ob": ml.run_ob_study,
            "polymer": ml.run_polymer_study,
            "fruit": ml.run_fruit_fusion_study,
        }
        res = runners[args.study]()
        print(f"=== HASIL STUDI BAB 5: {args.study.upper()} ===")
        for k, v in res.get("metrics", {}).items():
            print(f"  {k}: {v}")
        return

    from sps_enose.gui import launch_gui
    launch_gui(initial_dataset=args.dataset)


if __name__ == "__main__":
    main()
