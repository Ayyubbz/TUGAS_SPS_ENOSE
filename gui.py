"""E-Nose Signal Lab GUI (Tkinter + Matplotlib) implementing all Modul SPS chapters."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np

from . import dsp, loaders, ml, pipeline


class ENoseLabApp(tk.Tk):
    """Main interactive GUI for managing, filtering, and analyzing all 8 E-Nose datasets."""

    def __init__(self, datasets_root: Optional[str] = None, initial_dataset: str = "explosives") -> None:
        super().__init__()
        self.title("E-Nose Signal Lab — Modul SPS Lanjut (8 Dataset Publik)")
        self.geometry("1420x880")
        self.minsize(1150, 720)

        self.datasets_root = datasets_root or loaders.DEFAULT_DATASETS_DIR
        self.dataset_cache: Dict[str, List[loaders.Recording]] = {}
        self.current_recs: List[loaders.Recording] = []
        self.filtered_recs: List[loaders.Recording] = []
        self.current_rec: Optional[loaders.Recording] = None

        self._debounce_job: Optional[str] = None
        self.status_var = tk.StringVar(value="Siap. Pilih dataset untuk mulai.")

        self._configure_style()
        self._build_top_bar(initial_dataset)
        self._build_tabs()
        self._build_status_bar()

        # Load initial dataset asynchronously
        self.after(100, lambda: self.load_selected_dataset(initial_dataset))

    # ------------------------------------------------------------------
    # Styling & Layout Skeleton
    # ------------------------------------------------------------------

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        for theme in ("clam", "vista", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("TNotebook.Tab", padding=(12, 6), font=("Segoe UI", 10, "bold"))
        style.configure("Header.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Mono.TLabel", font=("Consolas", 9))

    def _build_top_bar(self, initial_dataset: str) -> None:
        bar = ttk.Frame(self, padding=(10, 6))
        bar.pack(fill="x")

        ttk.Label(bar, text="Dataset:", style="Header.TLabel").pack(side="left", padx=(0, 6))
        self.ds_keys = list(loaders.DATASET_CATALOG.keys())
        ds_labels = [loaders.DATASET_CATALOG[k]["title"] for k in self.ds_keys]
        self.ds_combo_var = tk.StringVar()
        self.ds_combo = ttk.Combobox(
            bar, textvariable=self.ds_combo_var, values=ds_labels, state="readonly", width=48
        )
        init_idx = self.ds_keys.index(initial_dataset) if initial_dataset in self.ds_keys else 0
        self.ds_combo.current(init_idx)
        self.ds_combo.pack(side="left", padx=(0, 8))
        self.ds_combo.bind("<<ComboboxSelected>>", lambda _e: self.on_dataset_changed())

        ttk.Button(bar, text="Muat Ulang", command=lambda: self.on_dataset_changed(force=True)).pack(side="left", padx=3)
        ttk.Button(bar, text="Buka CSV Terpadu...", command=self.open_unified_csv_dialog).pack(side="left", padx=3)
        ttk.Button(bar, text="Ekspor CSV Terpadu (sample_data/)", command=self.export_dataset_unified).pack(side="left", padx=3)

        ttk.Label(bar, text="  [Mode Read-Only pada folder Datasets/]", foreground="#1b5e20").pack(side="right")

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        self.tab_manage = ttk.Frame(self.notebook)
        self.tab_lab = ttk.Frame(self.notebook)
        self.tab_adv = ttk.Frame(self.notebook)
        self.tab_ml = ttk.Frame(self.notebook)
        self.tab_proj = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_manage, text="1. Manajemen Dataset (Bab 1)")
        self.notebook.add(self.tab_lab, text="2. Signal Lab: Filter & Spektrum (Bab 2-4, 6)")
        self.notebook.add(self.tab_adv, text="3. Welch PSD, STFT, Onset & xcorr (Bab 2-3)")
        self.notebook.add(self.tab_ml, text="4. Fitur, PCA, Klasifikasi & Drift (Bab 5)")
        self.notebook.add(self.tab_proj, text="5. Proyek P1-P8 (Bab 7)")

        self._init_tab_manage()
        self._init_tab_lab()
        self._init_tab_adv()
        self._init_tab_ml()
        self._init_tab_proj()

    def _build_status_bar(self) -> None:
        sb = ttk.Frame(self, padding=(10, 3))
        sb.pack(fill="x")
        ttk.Label(sb, textvariable=self.status_var, relief="sunken", anchor="w", padding=(6, 2)).pack(fill="x")

    # ------------------------------------------------------------------
    # Dataset Loading & Filtering
    # ------------------------------------------------------------------

    def get_selected_ds_key(self) -> str:
        idx = self.ds_combo.current()
        return self.ds_keys[idx] if 0 <= idx < len(self.ds_keys) else "explosives"

    def on_dataset_changed(self, force: bool = False) -> None:
        key = self.get_selected_ds_key()
        if force and key in self.dataset_cache:
            del self.dataset_cache[key]
        self.load_selected_dataset(key)

    def load_selected_dataset(self, key: str) -> None:
        if key in self.dataset_cache:
            self._apply_loaded_dataset(key, self.dataset_cache[key])
            return

        self.status_var.set(f"Memuat dataset '{key}' dari {self.datasets_root} ...")
        self.update_idletasks()

        def _worker() -> None:
            try:
                recs = loaders.load_dataset(key, root=self.datasets_root)
                self.after(0, lambda: self._on_dataset_loaded(key, recs))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Gagal Memuat Dataset", str(exc)))
                self.after(0, lambda: self.status_var.set(f"Error memuat {key}: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_dataset_loaded(self, key: str, recs: List[loaders.Recording]) -> None:
        self.dataset_cache[key] = recs
        self._apply_loaded_dataset(key, recs)

    def _apply_loaded_dataset(self, key: str, recs: List[loaders.Recording]) -> None:
        self.current_recs = recs
        info = loaders.DATASET_CATALOG.get(key, {})
        # Populate label filter dropdown
        uniq_labels = sorted({r.label for r in recs})
        self.filter_label_combo["values"] = ["(Semua)"] + uniq_labels
        self.filter_label_var.set("(Semua)")
        self.filter_search_var.set("")
        self.apply_record_filter()

        # Dataset summary text
        med_n = int(np.median([r.n_samples for r in recs])) if recs else 0
        n_ch = recs[0].n_channels if recs else 0
        n_sat = sum(1 for r in recs if r.meta.get("is_saturated", False) or np.mean(r.X < -1000.0) > 0.01)
        summary = (
            f"Dataset: {info.get('title', key)}\n"
            f"Sensor: {info.get('sensors', '-')} | Ts: {info.get('ts', '-')}\n"
            f"Rekaman: {len(recs)} | Median N: {med_n} | Kanal: {n_ch} | Saturasi (>1%): {n_sat}\n"
            f"Tugas: {info.get('task', '-')}"
        )
        self.ds_summary_lbl.config(text=summary)

        # Sync ML study selector
        if key in self.ml_ds_keys:
            self.ml_ds_combo.current(self.ml_ds_keys.index(key))

        self.status_var.set(f"Dataset '{key}' termuat: {len(recs)} rekaman ({n_sat} jenuh >1%).")

    def apply_record_filter(self) -> None:
        q = self.filter_search_var.get().strip().lower()
        lbl_f = self.filter_label_var.get()
        hide_sat = self.hide_sat_var.get()

        out: List[loaders.Recording] = []
        for r in self.current_recs:
            if lbl_f and lbl_f != "(Semua)" and r.label != lbl_f:
                continue
            if q and q not in r.name.lower() and q not in r.label.lower():
                continue
            sat_frac = float(r.meta.get("saturation_fraction", np.mean(r.X < -1000.0)))
            if hide_sat and sat_frac > 0.01:
                continue
            out.append(r)

        self.filtered_recs = out
        # Update Treeview
        for item in self.rec_tree.get_children():
            self.rec_tree.delete(item)
        for idx, r in enumerate(out[:1000]):
            sat = float(r.meta.get("saturation_fraction", np.mean(r.X < -1000.0))) * 100.0
            hold = float(np.mean(np.diff(r.X, axis=0) == 0.0) * 100.0) if r.n_samples > 1 else 0.0
            status = "SATURASI!" if sat > 1.0 else ("Hold tinggi" if hold > 15.0 else "OK")
            self.rec_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(r.name, r.label, r.n_samples, r.n_channels, f"{r.fs:.4g}", f"{sat:.2f}%", f"{hold:.1f}%", status),
            )

        # Update recording selector in Tab 2 & Tab 3
        rec_names = [f"{i}: {r.name} [{r.label}]" for i, r in enumerate(out)]
        self.lab_rec_combo["values"] = rec_names
        self.adv_rec_combo["values"] = rec_names
        if out:
            self.lab_rec_combo.current(0)
            self.adv_rec_combo.current(0)
            self.select_recording(out[0])
            self.rec_tree.selection_set("0")

    def select_recording(self, rec: loaders.Recording) -> None:
        self.current_rec = rec
        self.lab_chan_combo["values"] = rec.channels
        self.adv_chan_combo["values"] = rec.channels
        default_ch = 1 if rec.dataset == "explosives" and rec.n_channels > 1 else 0
        self.lab_chan_combo.current(default_ch)
        self.adv_chan_combo.current(default_ch)
        self._update_manage_preview(rec)
        self.schedule_lab_update()
        self.update_adv_plot()

    def open_unified_csv_dialog(self) -> None:
        fp = filedialog.askopenfilename(
            title="Pilih Berkas CSV Terpadu (Kode 1.1)",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=os.path.dirname(self.datasets_root),
        )
        if not fp:
            return
        try:
            rec = loaders.load_unified_csv(fp)
            self.current_recs = [rec]
            self.apply_record_filter()
            self.notebook.select(self.tab_lab)
            self.status_var.set(f"CSV Terpadu dibuka: {os.path.basename(fp)} ({rec.n_samples}x{rec.n_channels}, fs={rec.fs})")
        except Exception as exc:
            messagebox.showerror("Error Membuka CSV", str(exc))

    def export_dataset_unified(self) -> None:
        if not self.filtered_recs:
            messagebox.showinfo("Info", "Tidak ada rekaman untuk diekspor.")
            return
        out_dir = filedialog.askdirectory(
            title="Pilih Folder Tujuan Ekspor CSV Terpadu",
            initialdir=os.path.dirname(self.datasets_root),
        )
        if not out_dir:
            return
        # Guard against ever writing inside Datasets/
        if os.path.abspath(out_dir).startswith(os.path.abspath(self.datasets_root)):
            messagebox.showerror("Ditolak", "Jangan mengekspor ke dalam folder Datasets/!")
            return
        count = 0
        for r in self.filtered_recs:
            safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in r.name)
            dest = os.path.join(out_dir, r.dataset, f"{safe_name}.csv")
            loaders.save_unified_csv(r, dest)
            count += 1
        messagebox.showinfo("Ekspor Selesai", f"Berhasil mengekspor {count} berkas CSV terpadu ke:\n{out_dir}")

    # ------------------------------------------------------------------
    # Tab 1: Dataset Management & Overview
    # ------------------------------------------------------------------

    def _init_tab_manage(self) -> None:
        paned = ttk.PanedWindow(self.tab_manage, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=6, pady=6)

        left = ttk.Frame(paned, padding=6)
        right = ttk.Frame(paned, padding=6)
        paned.add(left, weight=1)
        paned.add(right, weight=1)

        self.ds_summary_lbl = ttk.Label(left, text="Memuat...", justify="left", relief="groove", padding=8)
        self.ds_summary_lbl.pack(fill="x", pady=(0, 6))

        # Filter bar
        fbar = ttk.Frame(left)
        fbar.pack(fill="x", pady=(0, 6))
        ttk.Label(fbar, text="Cari:").pack(side="left")
        self.filter_search_var = tk.StringVar()
        self.filter_search_var.trace_add("write", lambda *_: self.apply_record_filter())
        ttk.Entry(fbar, textvariable=self.filter_search_var, width=18).pack(side="left", padx=(4, 8))

        ttk.Label(fbar, text="Label:").pack(side="left")
        self.filter_label_var = tk.StringVar(value="(Semua)")
        self.filter_label_combo = ttk.Combobox(fbar, textvariable=self.filter_label_var, state="readonly", width=18)
        self.filter_label_combo.pack(side="left", padx=(4, 8))
        self.filter_label_combo.bind("<<ComboboxSelected>>", lambda _e: self.apply_record_filter())

        self.hide_sat_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(fbar, text="Sembunyikan Saturasi (>1%)", variable=self.hide_sat_var, command=self.apply_record_filter).pack(side="left")

        # Treeview of recordings
        cols = ("name", "label", "N", "C", "fs", "sat", "hold", "status")
        self.rec_tree = ttk.Treeview(left, columns=cols, show="headings", height=22)
        widths = {"name": 170, "label": 110, "N": 55, "C": 40, "fs": 65, "sat": 60, "hold": 60, "status": 85}
        for c in cols:
            self.rec_tree.heading(c, text=c.upper())
            self.rec_tree.column(c, width=widths[c], anchor="w" if c in ("name", "label") else "center")
        ysb = ttk.Scrollbar(left, orient="vertical", command=self.rec_tree.yview)
        self.rec_tree.configure(yscrollcommand=ysb.set)
        self.rec_tree.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")
        self.rec_tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # Right: Overview plot + Raw table preview
        self.fig_manage = Figure(figsize=(6.5, 4.2), dpi=100)
        self.ax_manage = self.fig_manage.add_subplot(111)
        self.canvas_manage = FigureCanvasTkAgg(self.fig_manage, master=right)
        self.canvas_manage.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas_manage, right).update()

        ttk.Label(right, text="Diagnostik & Cuplikan Data Mentah (20 baris pertama):", style="Header.TLabel").pack(anchor="w", pady=(6, 2))
        self.manage_text = tk.Text(right, height=11, font=("Consolas", 9), wrap="none")
        self.manage_text.pack(fill="x")

    def _on_tree_select(self, _evt: Any) -> None:
        sel = self.rec_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.filtered_recs):
            rec = self.filtered_recs[idx]
            self.select_recording(rec)
            # Keep combos synchronized
            self.lab_rec_combo.current(idx)
            self.adv_rec_combo.current(idx)

    def _update_manage_preview(self, rec: loaders.Recording) -> None:
        self.ax_manage.clear()
        n_plot = min(6, rec.n_channels)
        x_axis = rec.time
        xlabel = "Tegangan pemanas (V)" if rec.dataset == "ob" else ("Waktu (jam)" if rec.time[-1] > 7200 else "Waktu (s)")
        if xlabel == "Waktu (jam)":
            x_axis = rec.time / 3600.0
        for ch in range(n_plot):
            y = rec.X[:, ch]
            ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
            scaled = (y - ymin) / (ymax - ymin) if ymax - ymin > 1e-12 else np.zeros_like(y)
            self.ax_manage.plot(x_axis, scaled, linewidth=1.1, label=rec.channels[ch])
        self.ax_manage.set_title(f"{rec.dataset}: {rec.name} ({rec.label}) — 6 kanal pertama [0, 1]")
        self.ax_manage.set_xlabel(xlabel)
        self.ax_manage.set_ylabel("min-max scaled")
        self.ax_manage.grid(True, alpha=0.3)
        self.ax_manage.legend(loc="upper right", fontsize=8, ncol=2)
        self.fig_manage.tight_layout()
        self.canvas_manage.draw_idle()

        diag = dsp.detect_data_issues(rec.X, rec.time, rec.fs)
        self.manage_text.delete("1.0", "end")
        self.manage_text.insert(
            "end",
            f"Diagnostik Bab 1 -> N={diag['n_samples']}, C={diag['n_channels']}, "
            f"Saturasi={diag['saturation_fraction']*100:.2f}%, "
            f"Sample-and-Hold={diag['repeat_fraction']*100:.1f}%, "
            f"SpikeEvents={diag['spike_events']}, "
            f"dt_CV={diag['dt_cv']:.3f} (NonUniform={diag['non_uniform_sampling']}), "
            f"CoarseQuant={diag['coarse_quantization']}\n"
        )
        hdr = ["time_s"] + rec.channels[:8]
        self.manage_text.insert("end", " | ".join(f"{h:>10}" for h in hdr) + "\n")
        for i in range(min(15, rec.n_samples)):
            vals = [f"{rec.time[i]:10.2f}"] + [f"{rec.X[i, c]:10.3f}" for c in range(min(8, rec.n_channels))]
            self.manage_text.insert("end", " | ".join(vals) + "\n")

    # ------------------------------------------------------------------
    # Tab 2: E-Nose Signal Lab (Figure 6.2)
    # ------------------------------------------------------------------

    def _init_tab_lab(self) -> None:
        paned = ttk.PanedWindow(self.tab_lab, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=6, pady=6)

        ctrl = ttk.Frame(paned, padding=8, width=340)
        plot_frame = ttk.Frame(paned, padding=4)
        paned.add(ctrl, weight=0)
        paned.add(plot_frame, weight=1)

        # Recording & channel
        ttk.Label(ctrl, text="Rekaman & Kanal", style="Header.TLabel").pack(anchor="w")
        self.lab_rec_var = tk.StringVar()
        self.lab_rec_combo = ttk.Combobox(ctrl, textvariable=self.lab_rec_var, state="readonly", width=36)
        self.lab_rec_combo.pack(fill="x", pady=2)
        self.lab_rec_combo.bind("<<ComboboxSelected>>", self._on_lab_rec_changed)

        self.lab_chan_var = tk.StringVar()
        self.lab_chan_combo = ttk.Combobox(ctrl, textvariable=self.lab_chan_var, state="readonly", width=36)
        self.lab_chan_combo.pack(fill="x", pady=(2, 8))
        self.lab_chan_combo.bind("<<ComboboxSelected>>", lambda _e: self.schedule_lab_update())

        # 1. Baseline manipulation
        b_lf = ttk.LabelFrame(ctrl, text="1. Manipulasi Baseline", padding=6)
        b_lf.pack(fill="x", pady=4)
        row_b = ttk.Frame(b_lf)
        row_b.pack(fill="x")
        self.lab_base_var = tk.StringVar(value="none")
        base_cb = ttk.Combobox(
            row_b, textvariable=self.lab_base_var,
            values=["none", "difference", "relative", "fractional"], state="readonly", width=16,
        )
        base_cb.pack(side="left", padx=(0, 6))
        base_cb.bind("<<ComboboxSelected>>", lambda _e: self.schedule_lab_update())
        ttk.Label(row_b, text="N_base:").pack(side="left")
        self.lab_nbase_var = tk.IntVar(value=10)
        sb_nb = ttk.Spinbox(row_b, from_=1, to=500, textvariable=self.lab_nbase_var, width=6, command=self.schedule_lab_update)
        sb_nb.pack(side="left", padx=4)

        # 2. Filter controls
        f_lf = ttk.LabelFrame(ctrl, text="2. Filter Digital (Bab 2 & 4)", padding=6)
        f_lf.pack(fill="x", pady=4)
        self.lab_filt_var = tk.StringVar(value="butter_lowpass")
        filt_cb = ttk.Combobox(f_lf, textvariable=self.lab_filt_var, values=pipeline.FILTER_TYPES, state="readonly")
        filt_cb.pack(fill="x", pady=(0, 4))
        filt_cb.bind("<<ComboboxSelected>>", lambda _e: self.schedule_lab_update())

        grid_f = ttk.Frame(f_lf)
        grid_f.pack(fill="x")

        ttk.Label(grid_f, text="Size/Taps:").grid(row=0, column=0, sticky="w", pady=2)
        self.lab_size_var = tk.IntVar(value=15)
        ttk.Spinbox(grid_f, from_=3, to=201, increment=2, textvariable=self.lab_size_var, width=8, command=self.schedule_lab_update).grid(row=0, column=1, sticky="w", padx=4)

        ttk.Label(grid_f, text="Order:").grid(row=0, column=2, sticky="w", pady=2)
        self.lab_order_var = tk.IntVar(value=4)
        ttk.Spinbox(grid_f, from_=1, to=10, textvariable=self.lab_order_var, width=6, command=self.schedule_lab_update).grid(row=0, column=3, sticky="w", padx=4)

        ttk.Label(grid_f, text="Cutoff1 (xNyq):").grid(row=1, column=0, sticky="w", pady=2)
        self.lab_cut1_var = tk.DoubleVar(value=0.10)
        sc1 = ttk.Scale(grid_f, from_=0.01, to=0.95, variable=self.lab_cut1_var, command=lambda _v: self.schedule_lab_update())
        sc1.grid(row=1, column=1, columnspan=2, sticky="ew", padx=4)
        self.lab_cut1_lbl = ttk.Label(grid_f, text="0.10", width=6)
        self.lab_cut1_lbl.grid(row=1, column=3, sticky="w")

        ttk.Label(grid_f, text="Cutoff2 (BP/BS):").grid(row=2, column=0, sticky="w", pady=2)
        self.lab_cut2_var = tk.DoubleVar(value=0.40)
        sc2 = ttk.Scale(grid_f, from_=0.02, to=0.98, variable=self.lab_cut2_var, command=lambda _v: self.schedule_lab_update())
        sc2.grid(row=2, column=1, columnspan=2, sticky="ew", padx=4)
        self.lab_cut2_lbl = ttk.Label(grid_f, text="0.40", width=6)
        self.lab_cut2_lbl.grid(row=2, column=3, sticky="w")

        ttk.Label(grid_f, text="Sigma/Tau/ns:").grid(row=3, column=0, sticky="w", pady=2)
        self.lab_sigma_var = tk.DoubleVar(value=3.0)
        ttk.Spinbox(grid_f, from_=0.5, to=100.0, increment=0.5, textvariable=self.lab_sigma_var, width=8, command=self.schedule_lab_update).grid(row=3, column=1, sticky="w", padx=4)

        self.lab_zp_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(grid_f, text="Zero-phase (filtfilt)", variable=self.lab_zp_var, command=self.schedule_lab_update).grid(row=3, column=2, columnspan=2, sticky="w")

        # 3. Spectrum Window
        s_lf = ttk.LabelFrame(ctrl, text="3. Jendela Spektrum & NFFT (Bab 3)", padding=6)
        s_lf.pack(fill="x", pady=4)
        row_s = ttk.Frame(s_lf)
        row_s.pack(fill="x")
        self.lab_win_var = tk.StringVar(value="hann")
        win_cb = ttk.Combobox(row_s, textvariable=self.lab_win_var, values=["rect", "hann", "hamming", "blackman"], state="readonly", width=13)
        win_cb.pack(side="left", padx=(0, 6))
        win_cb.bind("<<ComboboxSelected>>", lambda _e: self.schedule_lab_update())
        ttk.Label(row_s, text="NFFT:").pack(side="left")
        self.lab_nfft_var = tk.StringVar(value="auto")
        nfft_cb = ttk.Combobox(row_s, textvariable=self.lab_nfft_var, values=["auto", "256", "512", "1024", "2048", "4096"], state="readonly", width=8)
        nfft_cb.pack(side="left", padx=4)
        nfft_cb.bind("<<ComboboxSelected>>", lambda _e: self.schedule_lab_update())

        self.lab_show_gd_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(s_lf, text="Tampilkan Group Delay (sampel) di plot respons", variable=self.lab_show_gd_var, command=self.schedule_lab_update).pack(anchor="w", pady=(4, 0))

        # 4. Features display
        feat_lf = ttk.LabelFrame(ctrl, text="4. Fitur Sinyal Terfilter (Bab 5)", padding=6)
        feat_lf.pack(fill="both", expand=True, pady=4)
        self.lab_feat_text = tk.Text(feat_lf, height=13, width=36, font=("Consolas", 9))
        self.lab_feat_text.pack(fill="both", expand=True)

        ttk.Button(ctrl, text="Simpan Sinyal Terfilter ke CSV", command=self.export_filtered_signal).pack(fill="x", pady=(4, 0))

        # Matplotlib 3-panel layout matching Figure 6.2
        self.fig_lab = Figure(figsize=(9.0, 6.8), dpi=100)
        gs = self.fig_lab.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)
        self.ax_lab_time = self.fig_lab.add_subplot(gs[0, :])
        self.ax_lab_spec = self.fig_lab.add_subplot(gs[1, 0])
        self.ax_lab_resp = self.fig_lab.add_subplot(gs[1, 1])
        self.ax_lab_gd = self.ax_lab_resp.twinx()

        self.canvas_lab = FigureCanvasTkAgg(self.fig_lab, master=plot_frame)
        self.canvas_lab.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas_lab, plot_frame).update()

    def _on_lab_rec_changed(self, _evt: Any) -> None:
        idx = self.lab_rec_combo.current()
        if 0 <= idx < len(self.filtered_recs):
            self.select_recording(self.filtered_recs[idx])

    def schedule_lab_update(self) -> None:
        self.lab_cut1_lbl.config(text=f"{self.lab_cut1_var.get():.2f}")
        self.lab_cut2_lbl.config(text=f"{self.lab_cut2_var.get():.2f}")
        if self._debounce_job is not None:
            self.after_cancel(self._debounce_job)
        self._debounce_job = self.after(80, self.update_lab_plot)

    def update_lab_plot(self) -> None:
        self._debounce_job = None
        if self.current_rec is None:
            return
        ch = max(0, self.lab_chan_combo.current())
        if ch >= self.current_rec.n_channels:
            ch = 0
        x = self.current_rec.X[:, ch]
        fs = self.current_rec.fs

        nfft_str = self.lab_nfft_var.get()
        nfft_val = None if nfft_str == "auto" else int(nfft_str)
        sig_val = float(self.lab_sigma_var.get())

        res = pipeline.run(
            x,
            fs=fs,
            baseline=self.lab_base_var.get(),
            n_base=int(self.lab_nbase_var.get()),
            filt=self.lab_filt_var.get(),
            size=int(self.lab_size_var.get()),
            cutoff=float(self.lab_cut1_var.get()),
            cutoff2=float(self.lab_cut2_var.get()),
            order=int(self.lab_order_var.get()),
            sigma=sig_val,
            nsigma=sig_val,
            zero_phase=bool(self.lab_zp_var.get()),
            spec_win=self.lab_win_var.get(),
            nfft=nfft_val,
            cutoff_is_normalized=True,
        )

        # Time domain plot
        self.ax_lab_time.clear()
        self.ax_lab_time.plot(self.current_rec.time, res["base"], color="#9e9e9e", linewidth=1.0, label="after baseline")
        self.ax_lab_time.plot(self.current_rec.time, res["filt"], color="#1565c0", linewidth=1.5, label="filtered")
        self.ax_lab_time.set_title(f"Domain Waktu — {self.current_rec.name} | Kanal: {self.current_rec.channels[ch]} (fs={fs:.4g} Hz)")
        self.ax_lab_time.set_xlabel("Tegangan (V)" if self.current_rec.dataset == "ob" else "Waktu (s)")
        self.ax_lab_time.set_ylabel("Sinyal")
        self.ax_lab_time.grid(True, alpha=0.3)
        self.ax_lab_time.legend(loc="upper right", fontsize=8)

        # Spectrum before/after
        self.ax_lab_spec.clear()
        self.ax_lab_spec.plot(res["spec_f"], res["spec_x_db"], color="#9e9e9e", linewidth=1.0, label="before")
        self.ax_lab_spec.plot(res["spec_f"], res["spec_y_db"], color="#e65100", linewidth=1.3, label="after")
        self.ax_lab_spec.set_title(f"Spektrum Amplitudo (FFT, jendela {self.lab_win_var.get()})")
        self.ax_lab_spec.set_xlabel("Frekuensi (Hz)")
        self.ax_lab_spec.set_ylabel("|X| (dB)")
        self.ax_lab_spec.grid(True, alpha=0.3)
        self.ax_lab_spec.legend(loc="upper right", fontsize=8)

        # Filter magnitude response & optional group delay
        self.ax_lab_resp.clear()
        self.ax_lab_gd.clear()
        self.ax_lab_resp.plot(res["resp_f"], res["resp_db"], color="#1565c0", linewidth=1.4, label="|H(f)| (dB)")
        self.ax_lab_resp.set_title("Respons Magnitudo Filter" + (" & Group Delay" if self.lab_show_gd_var.get() else ""))
        self.ax_lab_resp.set_xlabel("Frekuensi (Hz)")
        self.ax_lab_resp.set_ylabel("dB", color="#1565c0")
        self.ax_lab_resp.set_ylim(-120, 10)
        self.ax_lab_resp.grid(True, alpha=0.3)
        if self.lab_show_gd_var.get():
            self.ax_lab_gd.set_visible(True)
            self.ax_lab_gd.plot(res["resp_f"], res["resp_gd"], color="#2e7d32", linestyle="--", linewidth=1.1, label="Group Delay")
            self.ax_lab_gd.set_ylabel("Group Delay (sampel)", color="#2e7d32")
        else:
            self.ax_lab_gd.set_visible(False)

        self.fig_lab.tight_layout()
        self.canvas_lab.draw_idle()

        # Update features table
        fdict = res["features"]
        lines = [
            f"{'peak':<22} {fdict['peak']:>10.4g}",
            f"{'t_peak (s)':<22} {fdict['t_peak']:>10.4g}",
            f"{'steady_state':<22} {fdict['steady_state']:>10.4g}",
            f"{'area':<22} {fdict['area']:>10.4g}",
            f"{'max_slope':<22} {fdict['max_slope']:>10.4g}",
            f"{'min_slope':<22} {fdict['min_slope']:>10.4g}",
            f"{'rise_time_10_90':<22} {fdict['rise_time_10_90']:>10.4g}",
            f"{'energy':<22} {fdict['energy']:>10.4g}",
            f"{'spectral_centroid':<22} {fdict['spectral_centroid_bin']:>10.3f}",
            f"{'SNR est (dB)':<22} {fdict['snr_db']:>10.3f}",
            f"{'filter taps b / a':<22} {fdict['taps_b']:>4d} / {fdict['taps_a']:<3d}",
            f"{'compute time (ms)':<22} {fdict['compute_ms']:>10.2f}",
        ]
        self.lab_feat_text.delete("1.0", "end")
        self.lab_feat_text.insert("end", "\n".join(lines))
        self._last_lab_result = res

    def export_filtered_signal(self) -> None:
        if self.current_rec is None or not hasattr(self, "_last_lab_result"):
            return
        fp = filedialog.asksaveasfilename(
            title="Simpan Sinyal Terfilter",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"{self.current_rec.name}_filtered.csv",
            initialdir=os.path.dirname(self.datasets_root),
        )
        if not fp:
            return
        if os.path.abspath(fp).startswith(os.path.abspath(self.datasets_root)):
            messagebox.showerror("Ditolak", "Jangan menyimpan ke dalam folder Datasets/!")
            return
        res = self._last_lab_result
        mat = np.column_stack([self.current_rec.time, res["raw"], res["base"], res["filt"]])
        np.savetxt(fp, mat, delimiter=",", header="time_s,raw,after_baseline,filtered", comments="")
        messagebox.showinfo("Tersimpan", f"Sinyal terfilter disimpan ke:\n{fp}")

    # ------------------------------------------------------------------
    # Tab 3: Welch PSD, STFT, Onset, Matched Filter, Inverse 1st-Order
    # ------------------------------------------------------------------

    def _init_tab_adv(self) -> None:
        top = ttk.Frame(self.tab_adv, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="Rekaman:").pack(side="left")
        self.adv_rec_var = tk.StringVar()
        self.adv_rec_combo = ttk.Combobox(top, textvariable=self.adv_rec_var, state="readonly", width=28)
        self.adv_rec_combo.pack(side="left", padx=4)
        self.adv_rec_combo.bind("<<ComboboxSelected>>", self._on_adv_rec_changed)

        ttk.Label(top, text="Kanal:").pack(side="left", padx=(6, 0))
        self.adv_chan_var = tk.StringVar()
        self.adv_chan_combo = ttk.Combobox(top, textvariable=self.adv_chan_var, state="readonly", width=14)
        self.adv_chan_combo.pack(side="left", padx=4)
        self.adv_chan_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_adv_plot())

        ttk.Label(top, text="Analisis:").pack(side="left", padx=(8, 0))
        self.adv_mode_var = tk.StringVar(value="Welch PSD (Bab 3.4)")
        adv_modes = [
            "Welch PSD (Bab 3.4)",
            "STFT Spektrogram (Bab 3.5)",
            "Deteksi Onset SG vs Beda Pusat (Bab 2.4)",
            "Matched Filter xcorr (Bab 2.5)",
            "Kompensasi Dinamik Orde-1 (Bab 2.6)",
        ]
        adv_cb = ttk.Combobox(top, textvariable=self.adv_mode_var, values=adv_modes, state="readonly", width=34)
        adv_cb.pack(side="left", padx=4)
        adv_cb.bind("<<ComboboxSelected>>", lambda _e: self.update_adv_plot())

        p2 = ttk.Frame(self.tab_adv, padding=(8, 2))
        p2.pack(fill="x")
        ttk.Label(p2, text="nperseg / L:").pack(side="left")
        self.adv_seg_var = tk.IntVar(value=128)
        ttk.Spinbox(p2, from_=16, to=1024, increment=16, textvariable=self.adv_seg_var, width=6, command=self.update_adv_plot).pack(side="left", padx=4)

        ttk.Label(p2, text="n_MAD (Onset):").pack(side="left", padx=(8, 0))
        self.adv_mad_var = tk.DoubleVar(value=4.0)
        ttk.Spinbox(p2, from_=1.0, to=12.0, increment=0.5, textvariable=self.adv_mad_var, width=5, command=self.update_adv_plot).pack(side="left", padx=4)

        ttk.Label(p2, text="Tau s (Orde-1):").pack(side="left", padx=(8, 0))
        self.adv_tau_var = tk.DoubleVar(value=6.0)
        ttk.Spinbox(p2, from_=0.5, to=120.0, increment=1.0, textvariable=self.adv_tau_var, width=6, command=self.update_adv_plot).pack(side="left", padx=4)

        ttk.Label(p2, text="Template [start:end] (xcorr):").pack(side="left", padx=(8, 0))
        self.adv_tpl_start = tk.IntVar(value=0)
        self.adv_tpl_end = tk.IntVar(value=80)
        ttk.Spinbox(p2, from_=0, to=5000, textvariable=self.adv_tpl_start, width=6, command=self.update_adv_plot).pack(side="left", padx=2)
        ttk.Spinbox(p2, from_=10, to=5000, textvariable=self.adv_tpl_end, width=6, command=self.update_adv_plot).pack(side="left", padx=2)

        ttk.Button(p2, text="Perbarui Plot", command=self.update_adv_plot).pack(side="left", padx=10)

        self.fig_adv = Figure(figsize=(10.5, 6.2), dpi=100)
        self.canvas_adv = FigureCanvasTkAgg(self.fig_adv, master=self.tab_adv)
        self.canvas_adv.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)
        NavigationToolbar2Tk(self.canvas_adv, self.tab_adv).update()

    def _on_adv_rec_changed(self, _evt: Any) -> None:
        idx = self.adv_rec_combo.current()
        if 0 <= idx < len(self.filtered_recs):
            self.select_recording(self.filtered_recs[idx])

    def update_adv_plot(self) -> None:
        if self.current_rec is None:
            return
        ch = max(0, self.adv_chan_combo.current())
        if ch >= self.current_rec.n_channels:
            ch = 0
        x = self.current_rec.X[:, ch]
        t = self.current_rec.time
        fs = self.current_rec.fs
        dt = 1.0 / max(fs, 1e-9)
        mode = self.adv_mode_var.get()

        self.fig_adv.clear()

        if mode.startswith("Welch"):
            ax1 = self.fig_adv.add_subplot(1, 2, 1)
            ax2 = self.fig_adv.add_subplot(1, 2, 2)
            seg = min(int(self.adv_seg_var.get()), len(x))
            f_p, p_per = dsp.periodogram(x, fs=fs, win="hann")
            f_w, p_wel = dsp.welch(x, fs=fs, nperseg=seg, noverlap=seg // 2, win="hann")
            ax1.semilogy(f_p, np.maximum(p_per, 1e-12), color="#b0bec5", linewidth=0.9, label="Periodogram")
            ax1.semilogy(f_w, np.maximum(p_wel, 1e-12), color="#1565c0", linewidth=1.6, label=f"Welch (L={seg})")
            ax1.set_title(f"PSD Periodogram vs Welch — {self.current_rec.channels[ch]}")
            ax1.set_xlabel("Frekuensi (Hz)")
            ax1.set_ylabel("PSD (unit^2/Hz)")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            n_zoom = min(50, len(x))
            ax2.step(np.arange(n_zoom), x[:n_zoom], where="post", color="#e65100")
            hold_pct = np.mean(np.diff(x) == 0.0) * 100.0 if len(x) > 1 else 0.0
            ax2.set_title(f"Pemeriksaan Sample-and-Hold ({hold_pct:.1f}% sampel berulang)")
            ax2.set_xlabel("Indeks sampel")
            ax2.set_ylabel("Nilai mentah")
            ax2.grid(True, alpha=0.3)

        elif mode.startswith("STFT"):
            ax = self.fig_adv.add_subplot(1, 1, 1)
            seg = min(int(self.adv_seg_var.get()), max(8, len(x)))
            nov = int(0.875 * seg)
            t_f, f_b, S = dsp.stft(x, fs=fs, nperseg=seg, noverlap=nov, win="hann")
            S_db = 20.0 * np.log10(np.maximum(np.abs(S), 1e-9))
            scale_t = 3600.0 if t[-1] > 7200 else 1.0
            scale_f = 3600.0 if t[-1] > 7200 else 1.0
            t_disp = t_f / scale_t
            f_disp = f_b * scale_f
            im = ax.pcolormesh(t_disp, f_disp, S_db, shading="auto", cmap="viridis")
            self.fig_adv.colorbar(im, ax=ax, label="|S| (dB)")
            ax.set_title(f"Magnitudo STFT (L={seg}, overlap 87.5%) — {self.current_rec.channels[ch]}")
            ax.set_xlabel("Waktu (jam)" if scale_t > 1 else "Waktu (s)")
            ax.set_ylabel("Frekuensi (siklus/jam)" if scale_f > 1 else "Frekuensi (Hz)")

        elif mode.startswith("Deteksi Onset"):
            ax1 = self.fig_adv.add_subplot(2, 1, 1)
            ax2 = self.fig_adv.add_subplot(2, 1, 2, sharex=ax1)
            n_mad = float(self.adv_mad_var.get())
            onsets, d_sg, thr = dsp.detect_onsets(x, dt=dt, sg_win=9, sg_poly=2, n_mad=n_mad, min_separation=15)
            d_cd = dsp.central_difference(x, dt=dt)

            ax1.plot(t, x, color="#1565c0", linewidth=1.2, label=self.current_rec.channels[ch])
            if len(onsets) > 0:
                ax1.scatter(t[onsets], x[onsets], facecolors="none", edgecolors="#d84315", s=55, linewidths=1.6, label=f"Onset terdeteksi ({len(onsets)})")
            ax1.set_title(f"Deteksi Awal Paparan (Ambang {n_mad}x MAD)")
            ax1.set_ylabel("Sinyal")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            ax2.plot(t, d_cd, color="#bdbdbd", linewidth=0.9, label="Beda pusat [1,0,-1]/2dt")
            ax2.plot(t, d_sg, color="#1565c0", linewidth=1.2, label="Turunan SG (9, 2)")
            ax2.axhline(thr, color="#d84315", linestyle="--", linewidth=1.1, label=f"Ambang {n_mad}x MAD")
            ax2.set_xlabel("Waktu (s)")
            ax2.set_ylabel("Turunan dx/dt")
            ax2.grid(True, alpha=0.3)
            ax2.legend()

        elif mode.startswith("Matched Filter"):
            ax1 = self.fig_adv.add_subplot(2, 1, 1)
            ax2 = self.fig_adv.add_subplot(2, 1, 2)
            s_i = max(0, min(len(x) - 5, int(self.adv_tpl_start.get())))
            e_i = max(s_i + 5, min(len(x), int(self.adv_tpl_end.get())))
            tpl = x[s_i:e_i] - np.mean(x[s_i:e_i])
            xc_sig = x - np.mean(x)
            lags, r = dsp.xcorr(xc_sig, tpl)
            valid_idx = (lags >= 0) & (lags < len(x))

            ax1.plot(np.arange(len(x)), x, color="#1565c0", linewidth=1.1, label="Sinyal penuh")
            ax1.axvspan(s_i, e_i, color="#ffca28", alpha=0.35, label=f"Templat [{s_i}:{e_i}]")
            ax1.set_title("Sinyal & Templat Siklus Referensi")
            ax1.set_ylabel("Sinyal")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            ax2.plot(lags[valid_idx], r[valid_idx], color="#2e7d32", linewidth=1.2)
            ax2.set_title("Korelasi Silang Ternormalisasi r_xy[lag] (Matched Filter)")
            ax2.set_xlabel("Lag (sampel)")
            ax2.set_ylabel("Normalised r_xy")
            ax2.grid(True, alpha=0.3)

        elif mode.startswith("Kompensasi"):
            ax1 = self.fig_adv.add_subplot(1, 2, 1)
            ax2 = self.fig_adv.add_subplot(1, 2, 2)
            tau = float(self.adv_tau_var.get())
            h = dsp.first_order_impulse(tau=tau, dt=dt)
            ax1.plot(np.arange(len(h)) * dt, h, color="#1565c0", linewidth=1.6)
            ax1.set_title(f"Model Respons Impuls Orde-1 (tau = {tau:.1f} s)")
            ax1.set_xlabel("Waktu (s)")
            ax1.set_ylabel("h[n]")
            ax1.grid(True, alpha=0.3)

            base_x = dsp.baseline_correct(x, n_base=min(10, len(x)), mode="difference")
            comp = dsp.inverse_first_order(base_x, tau=tau, dt=dt, sg_win=9, sg_poly=2)
            ax2.plot(t, base_x, color="#1565c0", linewidth=1.2, label="Terukur y = c * h")
            ax2.plot(t, comp, color="#d84315", linewidth=1.3, label=f"Terkompensasi c_hat = y + {tau:.1f}*dy/dt")
            ax2.set_title("Kompensasi Dinamik (Persamaan 2.5)")
            ax2.set_xlabel("Waktu (s)")
            ax2.set_ylabel("Respons")
            ax2.grid(True, alpha=0.3)
            ax2.legend()

        self.fig_adv.tight_layout()
        self.canvas_adv.draw_idle()

    # ------------------------------------------------------------------
    # Tab 4: Features, PCA, Classification/Regression & Drift (Bab 5)
    # ------------------------------------------------------------------

    def _init_tab_ml(self) -> None:
        top = ttk.Frame(self.tab_ml, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="Studi Bab 5:", style="Header.TLabel").pack(side="left", padx=(0, 6))
        self.ml_ds_keys = ["pork", "explosives", "beef", "nh3_h2", "calibration", "ob", "polymer", "fruit"]
        self.ml_ds_combo = ttk.Combobox(
            top,
            values=[loaders.DATASET_CATALOG[k]["title"] for k in self.ml_ds_keys],
            state="readonly",
            width=48,
        )
        self.ml_ds_combo.current(0)
        self.ml_ds_combo.pack(side="left", padx=4)

        self.ml_drop_sat_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Buang rekaman jenuh (>1%)", variable=self.ml_drop_sat_var).pack(side="left", padx=8)
        ttk.Button(top, text="Jalankan Analisis Bab 5", command=self.run_ml_study).pack(side="left", padx=6)

        body = ttk.PanedWindow(self.tab_ml, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(body, padding=6, width=380)
        right = ttk.Frame(body, padding=6)
        body.add(left, weight=0)
        body.add(right, weight=1)

        ttk.Label(left, text="Hasil Validasi Silang, Regresi & Drift:", style="Header.TLabel").pack(anchor="w", pady=(0, 4))
        self.ml_text = tk.Text(left, width=48, height=28, font=("Consolas", 10), wrap="word")
        self.ml_text.pack(fill="both", expand=True)

        self.fig_ml = Figure(figsize=(8.0, 5.8), dpi=100)
        self.canvas_ml = FigureCanvasTkAgg(self.fig_ml, master=right)
        self.canvas_ml.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas_ml, right).update()

    def run_ml_study(self) -> None:
        idx = self.ml_ds_combo.current()
        key = self.ml_ds_keys[idx] if 0 <= idx < len(self.ml_ds_keys) else "pork"
        drop_sat = bool(self.ml_drop_sat_var.get())
        self.status_var.set(f"Menjalankan analisis Bab 5 untuk '{key}'...")
        self.ml_text.delete("1.0", "end")
        self.ml_text.insert("end", f"Sedang memproses ekstraksi fitur, PCA, dan validasi silang untuk '{key}'...\n")
        self.update_idletasks()

        def _worker() -> None:
            try:
                recs = self.dataset_cache.get(key)
                if recs is None:
                    recs = loaders.load_dataset(key, root=self.datasets_root)
                    self.dataset_cache[key] = recs

                runners = {
                    "pork": lambda: ml.run_pork_study(recs),
                    "explosives": lambda: ml.run_explosives_study(recs),
                    "beef": lambda: ml.run_beef_study(recs),
                    "nh3_h2": lambda: ml.run_nh3_h2_study(recs),
                    "calibration": lambda: ml.run_calibration_drift_study(recs, drop_saturated=drop_sat),
                    "ob": lambda: ml.run_ob_study(recs),
                    "polymer": lambda: ml.run_polymer_study(recs),
                    "fruit": lambda: ml.run_fruit_fusion_study(recs),
                }
                res = runners[key]()
                self.after(0, lambda: self._display_ml_result(res))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Error Analisis ML", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _display_ml_result(self, res: Dict[str, Any]) -> None:
        key = res["dataset"]
        self.ml_text.delete("1.0", "end")
        self.ml_text.insert("end", f"=== HASIL ANALISIS BAB 5: {key.upper()} ===\n\n")
        for m_name, m_val in res.get("metrics", {}).items():
            self.ml_text.insert("end", f"- {m_name}:\n    {m_val}\n\n")

        if key == "beef":
            self.ml_text.insert(
                "end",
                "Catatan (Temuan Bab 5):\nLipatan acak membocorkan sampel berkorelasi dari potongan daging yang sama. "
                "Leave-one-cut-out adalah estimasi jujur untuk potongan baru.\n",
            )
        elif key == "calibration":
            self.ml_text.insert("end", "Koefisien Silhouette antar-batch (tinggi = drift besar):\n")
            for ch, sv in res.get("silhouette_per_chemical", {}).items():
                self.ml_text.insert("end", f"  {ch:<22} {sv:.3f}\n")

        self.fig_ml.clear()
        if key == "nh3_h2":
            ax = self.fig_ml.add_subplot(1, 1, 1)
            Y, P = res["y_true"], res["y_pred"]
            ax.scatter(Y[:, 0], P[:, 0], s=30, label="NH3 (ppm)", color="#1565c0")
            ax.scatter(Y[:, 1], P[:, 1], s=30, marker="x", label="H2 (ppm)", color="#d84315")
            lim = max(float(np.max(Y)), float(np.max(P))) * 1.05
            ax.plot([0, lim], [0, lim], "k--", linewidth=0.9)
            ax.set_title("Regresi Campuran NH3/H2 (Ridge Regression, Leave-One-Out)")
            ax.set_xlabel("Konsentrasi Sebenarnya (ppm)")
            ax.set_ylabel("Prediksi (ppm)")
            ax.grid(True, alpha=0.3)
            ax.legend()

        elif key == "calibration":
            ax1 = self.fig_ml.add_subplot(1, 2, 1)
            ax2 = self.fig_ml.add_subplot(1, 2, 2)
            coords, var = res["pca_filt"]
            batches = res["batches"]
            for b_name, marker in [("Dec-2021", "o"), ("Apr-2022", "^")]:
                m = batches == b_name
                ax1.scatter(coords[m, 0], coords[m, 1], s=18, alpha=0.75, marker=marker, label=b_name)
            ax1.set_title("PCA Lintas-Batch (Dec-2021 vs Apr-2022)")
            ax1.set_xlabel(f"PC1 ({var[0]*100:.1f}%)")
            ax1.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            sil = res["silhouette_per_chemical"]
            chems = list(sil.keys())
            vals = [sil[c] for c in chems]
            ax2.barh(chems, vals, color="#1976d2")
            ax2.set_title("Drift antar-batch (Silhouette per bahan kimia)")
            ax2.set_xlabel("Silhouette Score")
            ax2.grid(True, axis="x", alpha=0.3)

        else:
            ax1 = self.fig_ml.add_subplot(1, 2, 1)
            ax2 = self.fig_ml.add_subplot(1, 2, 2)
            lbls = res["labels"]
            c_raw, v_raw = res["pca_raw"]
            c_flt, v_flt = res["pca_filt"]
            uniq = sorted(np.unique(lbls))[:12]
            for u in uniq:
                m = lbls == u
                ax1.scatter(c_raw[m, 0], c_raw[m, 1], s=16, alpha=0.75, label=str(u))
                ax2.scatter(c_flt[m, 0], c_flt[m, 1], s=16, alpha=0.75, label=str(u))
            ax1.set_title("PCA Fitur Awal / Pembanding")
            ax1.set_xlabel(f"PC1 ({v_raw[0]*100:.1f}%)")
            ax1.set_ylabel(f"PC2 ({v_raw[1]*100:.1f}%)")
            ax1.grid(True, alpha=0.3)
            ax2.set_title("PCA Fitur Terfilter / Fusi")
            ax2.set_xlabel(f"PC1 ({v_flt[0]*100:.1f}%)")
            ax2.set_ylabel(f"PC2 ({v_flt[1]*100:.1f}%)")
            ax2.grid(True, alpha=0.3)
            if len(uniq) <= 11:
                ax2.legend(fontsize=7, loc="best")

        self.fig_ml.tight_layout()
        self.canvas_ml.draw_idle()
        self.status_var.set(f"Analisis Bab 5 selesai untuk '{key}'.")

    # ------------------------------------------------------------------
    # Tab 5: Bab 7 Capstone Projects Runner (P1-P8)
    # ------------------------------------------------------------------

    def _init_tab_proj(self) -> None:
        top = ttk.Frame(self.tab_proj, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Paket Proyek Terintegrasi Bab 7 (P1 - P8):", style="Header.TLabel").pack(side="left")
        ttk.Button(top, text="Jalankan Semua Proyek (P1 - P8)", command=self.run_all_projects).pack(side="left", padx=12)
        ttk.Button(top, text="Simpan Laporan Proyek (.txt)", command=self.save_project_report).pack(side="left", padx=4)

        self.proj_text = tk.Text(self.tab_proj, font=("Consolas", 10), wrap="word", padx=10, pady=10)
        self.proj_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.proj_text.insert(
            "end",
            "Tekan 'Jalankan Semua Proyek (P1 - P8)' untuk mengevaluasi seluruh 8 studi kasus Bab 7 secara otomatis:\n\n"
            "  P1. Penyaringan pembusukan daging (Beef) — MA15 & validasi jujur leave-one-cut-out\n"
            "  P2. Deteksi pemalsuan data terkuantisasi (Pork) — SG vs mentah & grouped replicate CV\n"
            "  P3. Keputusan cepat bahan peledak (Explosives) — Fitur waktu vs 32 bin DFT\n"
            "  P4. Siklus paparan larik polimer (Polymer) — Deteksi onset SG + segmentasi 47 siklus\n"
            "  P5. Modulasi termal sebagai sinyal (OB) — Fitur mentah vs turunan SG vs DFT tegangan\n"
            "  P6. Kompensasi drift (Calibration) — Deteksi saturasi, Silhouette & koreksi Tetrahydrofuran\n"
            "  P7. Regresi campuran gas (NH3/H2) — Ridge regression 2-keluaran validasi LOO\n"
            "  P8. Fusi gas dan NIR cuplikan tak seragam (Fruit) — Gas vs NIR vs Fusi Gas+NIR\n",
        )

    def run_all_projects(self) -> None:
        self.proj_text.delete("1.0", "end")
        self.proj_text.insert("end", "Menjalankan seluruh pipeline proyek P1-P8... Mohon tunggu.\n\n")
        self.status_var.set("Menjalankan seluruh proyek P1-P8...")
        self.update_idletasks()

        def _worker() -> None:
            specs = [
                ("P1. Beef Cuts Spoilage", "beef", ml.run_beef_study),
                ("P2. Pork Adulteration", "pork", ml.run_pork_study),
                ("P3. Mixed Explosives", "explosives", ml.run_explosives_study),
                ("P4. Polymer Vapour Array", "polymer", ml.run_polymer_study),
                ("P5. Staircase Thermal OB", "ob", ml.run_ob_study),
                ("P6. Calibration Drift", "calibration", ml.run_calibration_drift_study),
                ("P7. NH3/H2 Mixture Regression", "nh3_h2", ml.run_nh3_h2_study),
                ("P8. Fruit & Veg Gas+NIR Fusion", "fruit", ml.run_fruit_fusion_study),
            ]
            lines = ["=== LAPORAN OTOMATIS PROYEK SPS LANJUT (P1 - P8) ===\n"]
            for title, key, fn in specs:
                try:
                    recs = self.dataset_cache.get(key)
                    if recs is None:
                        recs = loaders.load_dataset(key, root=self.datasets_root)
                        self.dataset_cache[key] = recs
                    res = fn(recs)
                    lines.append(f"[{title}]")
                    for mk, mv in res.get("metrics", {}).items():
                        lines.append(f"  - {mk}: {mv}")
                    lines.append("")
                except Exception as exc:
                    lines.append(f"[{title}] ERROR: {exc}\n")
            report = "\n".join(lines)
            self.after(0, lambda: self._finish_all_projects(report))

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_all_projects(self, report: str) -> None:
        self.proj_text.delete("1.0", "end")
        self.proj_text.insert("end", report)
        self.status_var.set("Seluruh proyek P1-P8 selesai dijalankan.")

    def save_project_report(self) -> None:
        fp = filedialog.asksaveasfilename(
            title="Simpan Laporan Proyek P1-P8",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
            initialfile="laporan_proyek_sps_enose.txt",
            initialdir=os.path.dirname(self.datasets_root),
        )
        if not fp:
            return
        if os.path.abspath(fp).startswith(os.path.abspath(self.datasets_root)):
            messagebox.showerror("Ditolak", "Jangan menyimpan ke dalam folder Datasets/!")
            return
        with open(fp, "w", encoding="utf-8") as f:
            f.write(self.proj_text.get("1.0", "end"))
        messagebox.showinfo("Tersimpan", f"Laporan disimpan ke:\n{fp}")


def launch_gui(datasets_root: Optional[str] = None, initial_dataset: str = "explosives") -> None:
    app = ENoseLabApp(datasets_root=datasets_root, initial_dataset=initial_dataset)
    app.mainloop()
