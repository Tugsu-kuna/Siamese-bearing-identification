"""
src/visualize.py
Data Visualization Suite for Siamese Bearing Identification.

Generates Figures 01 to 06 in figures/:
  01_raw_waveforms.png                 - Full 4s envelope & 100 ms impact pulse (K001, KI01, KA01)
  02_frequency_spectra.png             - Welch PSD (0-32 kHz & 0-1,000 Hz harmonics)
  03_stft_spectrograms.png             - 128x128 STFT spectrograms with robust 45 dB dynamic range
  04_preprocessing_pipeline_steps.png  - 4-step pipeline using frozen fitting mean & std
  05_cross_bearing_comparison.png      - 3x3 cross-bearing matrix (Train, Val, Test)
  06_dataset_statistics.png            - Split counts, pixel distributions, and RMS across 12 bearings
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "siamese_bearing_mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import zoom
from scipy.signal import stft, welch
from scipy.stats import kurtosis

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.data_pipeline import (
    BEARING_SPLITS,
    N_FFT,
    N_OVERLAP,
    SAMPLING_RATE,
    SEGMENT_LEN,
    BearingDatasetContainer,
    compute_stft_map,
    read_paderborn_mat,
    segment_signal,
)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
COLOR_HEALTHY = "#1f77b4"
COLOR_INNER = "#d95f02"
COLOR_OUTER = "#2ca02c"


def compute_vibration_stats(signal: np.ndarray) -> Dict[str, float]:
    rms = float(np.sqrt(np.mean(signal ** 2)))
    peak = float(np.max(np.abs(signal)))
    crest_factor = float(peak / (rms + 1e-12))
    kurt = float(kurtosis(signal, fisher=False))
    return {"rms": rms, "peak": peak, "crest_factor": crest_factor, "kurtosis": kurt}


def find_bearing_file(
    data_dir: Path, split: str, bearing: str, file_idx: int = 1, condition: str = "N15_M07_F10"
) -> Path:
    """Strictly locate the MAT recording matching condition code and file index."""
    bearing_dir = data_dir / split / bearing
    matches = list(bearing_dir.glob(f"*{condition}*{bearing}_{file_idx}.mat"))
    if not matches:
        raise FileNotFoundError(
            f"No MAT file matching *{condition}*{bearing}_{file_idx}.mat in {bearing_dir}"
        )
    return matches[0]


def plot_time_domain_waveforms(data_dir: Path, out_path: Path, dpi: int = 300) -> None:
    print(f"Generating {out_path}...", flush=True)
    samples = [
        ("Healthy", "K001", "train", COLOR_HEALTHY),
        ("Inner Race Damage", "KI01", "train", COLOR_INNER),
        ("Outer Race Damage", "KA01", "train", COLOR_OUTER),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 8), sharey="row")
    fig.subplots_adjust(hspace=0.35, wspace=0.18)
    zoom_samples = int(0.1 * SAMPLING_RATE)

    for row_idx, (label, bearing, split, color) in enumerate(samples):
        sig = read_paderborn_mat(find_bearing_file(data_dir, split, bearing, file_idx=1))
        stats = compute_vibration_stats(sig)

        t_full = np.arange(len(sig)) / SAMPLING_RATE
        ax_full = axes[row_idx, 0]
        ax_full.plot(t_full, sig, color=color, linewidth=0.4, alpha=0.9)
        ax_full.set_ylabel(f"{bearing}\n({label})\nVibration", fontsize=10, fontweight="bold")
        ax_full.set_xlim(0, t_full[-1])
        ax_full.grid(True, linestyle="--", alpha=0.5)

        stat_text = (
            f"RMS: {stats['rms']:.3f}\n"
            f"Peak: {stats['peak']:.3f}\n"
            f"Crest: {stats['crest_factor']:.2f}\n"
            f"Kurtosis: {stats['kurtosis']:.2f}"
        )
        ax_full.text(
            0.98, 0.92, stat_text, transform=ax_full.transAxes, fontsize=8,
            va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=color, alpha=0.85),
        )

        sig_zoom = sig[:zoom_samples]
        t_zoom = (np.arange(len(sig_zoom)) / SAMPLING_RATE) * 1000.0
        ax_zoom = axes[row_idx, 1]
        ax_zoom.plot(t_zoom, sig_zoom, color=color, linewidth=0.8)
        ax_zoom.set_xlim(0, t_zoom[-1])
        ax_zoom.grid(True, linestyle="--", alpha=0.5)

        if row_idx == 0:
            ax_full.set_title("Full 4-Second Recording (N15_M07_F10)", fontsize=11, fontweight="bold", pad=8)
            ax_zoom.set_title("Zoomed View (0–100 ms Impact Dynamics)", fontsize=11, fontweight="bold", pad=8)
        if row_idx == 2:
            ax_full.set_xlabel("Time [s]", fontsize=10, fontweight="bold")
            ax_zoom.set_xlabel("Time [ms]", fontsize=10, fontweight="bold")

    fig.suptitle("Paderborn Bearing Vibration in Time Domain (Condition: N15_M07_F10)", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_frequency_spectra(data_dir: Path, out_path: Path, dpi: int = 300) -> None:
    print(f"Generating {out_path}...", flush=True)
    samples = [
        ("Healthy (K001)", "K001", "train", COLOR_HEALTHY),
        ("Inner Race (KI01)", "KI01", "train", COLOR_INNER),
        ("Outer Race (KA01)", "KA01", "train", COLOR_OUTER),
    ]
    fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(13, 8))
    fig.subplots_adjust(hspace=0.35)
    f_shaft = 1500.0 / 60.0

    for label, bearing, split, color in samples:
        sig = read_paderborn_mat(find_bearing_file(data_dir, split, bearing, file_idx=1))
        f, psd = welch(sig, fs=SAMPLING_RATE, window="hann", nperseg=8192, noverlap=4096)
        psd_db = 10.0 * np.log10(psd + 1e-12)
        ax_full.plot(f / 1000.0, psd_db, label=label, color=color, linewidth=1.1, alpha=0.85)
        mask_zoom = f <= 1000.0
        ax_zoom.plot(f[mask_zoom], psd_db[mask_zoom], label=label, color=color, linewidth=1.2, alpha=0.9)

    ax_full.set_title("Full Spectrum PSD (0 to 32 kHz Nyquist Range)", fontsize=11, fontweight="bold")
    ax_full.set_xlabel("Frequency [kHz]", fontsize=10, fontweight="bold")
    ax_full.set_ylabel("PSD [dB / Hz]", fontsize=10, fontweight="bold")
    ax_full.set_xlim(0, SAMPLING_RATE / 2000.0)
    ax_full.legend(loc="upper right", framealpha=0.9)
    ax_full.grid(True, linestyle="--", alpha=0.5)

    ax_zoom.set_title("Low-Frequency Spectrum Zoom (0 to 1,000 Hz) – Shaft Harmonics", fontsize=11, fontweight="bold")
    ax_zoom.set_xlabel("Frequency [Hz]", fontsize=10, fontweight="bold")
    ax_zoom.set_ylabel("PSD [dB / Hz]", fontsize=10, fontweight="bold")
    ax_zoom.set_xlim(0, 1000)
    ax_zoom.legend(loc="upper right", framealpha=0.9)
    ax_zoom.grid(True, linestyle="--", alpha=0.5)

    for h in range(1, 5):
        hf = h * f_shaft
        ax_zoom.axvline(hf, color="gray", linestyle=":", alpha=0.7)
        ax_zoom.text(hf, ax_zoom.get_ylim()[0] + 4, f"{h}×fr", rotation=90, fontsize=8, color="#555555", va="bottom")

    fig.suptitle("Frequency Domain Analysis: Welch Power Spectral Density (N15_M07_F10)", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_stft_spectrograms(data_dir: Path, out_path: Path, dpi: int = 300) -> None:
    print(f"Generating {out_path}...", flush=True)
    samples = [
        ("Healthy", "K001", "train"),
        ("Inner Race Damage", "KI01", "train"),
        ("Outer Race Damage", "KA01", "train"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    fig.subplots_adjust(wspace=0.15)

    maps = []
    for label, bearing, split in samples:
        sig = read_paderborn_mat(find_bearing_file(data_dir, split, bearing, file_idx=1))
        seg = segment_signal(sig, step=SEGMENT_LEN)[0]
        maps.append((label, bearing, compute_stft_map(seg)))

    all_vals = np.concatenate([m[2].flatten() for m in maps])
    vmax = float(np.percentile(all_vals, 99.8))
    vmin = float(max(np.percentile(all_vals, 1.0), vmax - 4.5))

    duration_ms = (SEGMENT_LEN / SAMPLING_RATE) * 1000.0
    freq_khz = (SAMPLING_RATE / 2.0) / 1000.0
    extent = [0, duration_ms, 0, freq_khz]

    for idx, (label, bearing, stft_map) in enumerate(maps):
        ax = axes[idx]
        im = ax.imshow(stft_map, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_title(f"{bearing}: {label}", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Time [ms]", fontsize=10, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Frequency [kHz]", fontsize=10, fontweight="bold")
        ax.grid(False)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"Log-Power $\log_{10}(|Z_{xx}|^2 + 10^{-12})$", fontsize=9, fontweight="bold")

    fig.suptitle("STFT Time-Frequency Log-Power Spectrograms (128 × 128 Resized Features)", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_transformation(
    data_dir: Path, out_path: Path, norm_mean: float, norm_std: float, bearing: str = "KI01", dpi: int = 300
) -> None:
    print(f"Generating {out_path}...", flush=True)
    sig = read_paderborn_mat(find_bearing_file(data_dir, "train", bearing, file_idx=1))
    seg = segment_signal(sig, step=SEGMENT_LEN)[0]
    seg_time_ms = (np.arange(len(seg)) / SAMPLING_RATE) * 1000.0

    _, _, zxx = stft(
        seg, fs=SAMPLING_RATE, window="hann", nperseg=N_FFT, noverlap=N_OVERLAP, nfft=N_FFT, padded=False, boundary=None
    )
    raw_log_map = np.log10(np.abs(zxx) ** 2 + 1e-12)
    resized_map = zoom(raw_log_map, (128 / raw_log_map.shape[0], 128 / raw_log_map.shape[1]), order=1).astype(np.float32)
    standardized_map = (resized_map - norm_mean) / norm_std

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    fig.subplots_adjust(wspace=0.28)

    axes[0].plot(seg_time_ms, seg, color=COLOR_INNER, linewidth=0.7)
    axes[0].set_title("Step 1: Raw Segment\n(8,192 samples, 128 ms, zero-mean)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Time [ms]", fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Vibration", fontsize=9, fontweight="bold")
    axes[0].set_xlim(0, seg_time_ms[-1])
    axes[0].grid(True, linestyle="--", alpha=0.5)

    vmax2 = float(np.percentile(raw_log_map, 99.8))
    vmin2 = float(max(np.percentile(raw_log_map, 1.0), vmax2 - 4.5))
    im2 = axes[1].imshow(raw_log_map, origin="lower", aspect="auto", cmap="magma", vmin=vmin2, vmax=vmax2)
    axes[1].set_title(f"Step 2: STFT Spectrogram\n({raw_log_map.shape[0]} freq × {raw_log_map.shape[1]} time)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Time Frame Index", fontsize=9, fontweight="bold")
    axes[1].set_ylabel("Frequency Bin Index", fontsize=9, fontweight="bold")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    im3 = axes[2].imshow(resized_map, origin="lower", aspect="auto", cmap="magma", vmin=vmin2, vmax=vmax2)
    axes[2].set_title("Step 3: Bilinear Resizing\n(Uniform 128 × 128 grid)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Time Pixel Index", fontsize=9, fontweight="bold")
    axes[2].set_ylabel("Frequency Pixel Index", fontsize=9, fontweight="bold")
    fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

    im4 = axes[3].imshow(standardized_map, origin="lower", aspect="auto", cmap="coolwarm", vmin=-3.0, vmax=3.0)
    axes[3].set_title(f"Step 4: Standardized Map\n(μ={norm_mean:.3f}, σ={norm_std:.3f})", fontsize=10, fontweight="bold")
    axes[3].set_xlabel("Time Pixel Index", fontsize=9, fontweight="bold")
    axes[3].set_ylabel("Frequency Pixel Index", fontsize=9, fontweight="bold")
    fig.colorbar(im4, ax=axes[3], fraction=0.046, pad=0.04)

    fig.suptitle(f"Feature Preprocessing Pipeline: Raw Signal to Siamese Input Map ({bearing} Inner Race)", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cross_bearing_comparison(data_dir: Path, out_path: Path, dpi: int = 300) -> None:
    print(f"Generating {out_path}...", flush=True)
    matrix_layout = [
        ("Healthy", [("train", "K001"), ("val", "K003"), ("test", "K004")]),
        ("Inner Race", [("train", "KI01"), ("val", "KI05"), ("test", "KI07")]),
        ("Outer Race", [("train", "KA01"), ("val", "KA05"), ("test", "KA07")]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.25, wspace=0.15)

    duration_ms = (SEGMENT_LEN / SAMPLING_RATE) * 1000.0
    freq_khz = (SAMPLING_RATE / 2.0) / 1000.0
    extent = [0, duration_ms, 0, freq_khz]

    computed = []
    for class_name, col_bearings in matrix_layout:
        row_items = []
        for split, bearing in col_bearings:
            sig = read_paderborn_mat(find_bearing_file(data_dir, split, bearing, file_idx=1))
            seg = segment_signal(sig, step=SEGMENT_LEN)[0]
            row_items.append((split, bearing, class_name, compute_stft_map(seg)))
        computed.append(row_items)

    all_vals = np.concatenate([m.flatten() for row in computed for _, _, _, m in row])
    vmax = float(np.percentile(all_vals, 99.8))
    vmin = float(max(np.percentile(all_vals, 1.0), vmax - 4.5))

    for row_idx, row_items in enumerate(computed):
        for col_idx, (split, bearing, class_name, stft_map) in enumerate(row_items):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(stft_map, origin="lower", aspect="auto", extent=extent, cmap="viridis", vmin=vmin, vmax=vmax)
            if row_idx == 0:
                ax.set_title(f"{split.capitalize()} Bearing: {bearing}", fontsize=11, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(f"{class_name}\nFrequency [kHz]", fontsize=10, fontweight="bold")
            if row_idx == 2:
                ax.set_xlabel("Time [ms]", fontsize=10, fontweight="bold")
            ax.grid(False)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"Log-Power $\log_{10}(|Z_{xx}|^2 + 10^{-12})$", fontsize=9, fontweight="bold")

    fig.suptitle("Cross-Bearing Domain Shift: 128 ms STFT Input Maps Across Bearing Units", fontsize=13, fontweight="bold", y=0.96)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_statistics(container: BearingDatasetContainer, data_dir: Path, out_path: Path, dpi: int = 300) -> None:
    print(f"Generating {out_path}...", flush=True)
    counts = container.counts_summary
    fig = plt.figure(figsize=(15.5, 5))
    gs = fig.add_gridspec(1, 3, wspace=0.32)

    ax_counts = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[0, 1])
    ax_rms = fig.add_subplot(gs[0, 2])

    split_counts = {
        "Fitting Pool\n(Train 6-20)": counts["fitting"]["segments"],
        "Reference Pool\n(Train 1-5)": counts["reference"]["segments"],
        "Validation\n(Val 1-20)": counts["validation"]["segments"],
        "Test Pool\n(Test 1-20)": counts["test"]["segments"],
    }
    bars = ax_counts.bar(split_counts.keys(), split_counts.values(), color=["#386cb0", "#7fc97f", "#beaed4", "#fdc086"], edgecolor="black", width=0.6)
    for bar in bars:
        h = bar.get_height()
        ax_counts.annotate(f"{h:,}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_counts.set_title(f"Extracted Segments (Total: {counts['total_segments']:,})", fontsize=11, fontweight="bold")
    ax_counts.set_ylabel("Segment Count", fontsize=10, fontweight="bold")
    ax_counts.set_ylim(0, max(split_counts.values()) * 1.18)
    ax_counts.tick_params(axis="x", labelsize=8)

    # Pixel distribution directly from fitting maps (sampled evenly across fitting pool)
    step = max(1, len(container.fit_segments) // 300)
    std_vals = np.concatenate([item["map"].flatten() for item in container.fit_segments[::step]])
    raw_vals = std_vals * container.std + container.mean
    ax_hist.hist(raw_vals, bins=55, density=True, alpha=0.55, color=COLOR_HEALTHY, label=f"Raw Log-STFT (μ={container.mean:.2f})", edgecolor="none")
    ax_hist.hist(std_vals, bins=55, density=True, alpha=0.55, color=COLOR_INNER, label="Standardized (μ=0, σ=1)", edgecolor="none")
    ax_hist.axvline(0.0, color="red", linestyle="--", alpha=0.7)
    ax_hist.set_title("Fitting Map Pixel Distribution", fontsize=11, fontweight="bold")
    ax_hist.set_xlabel("Pixel Value", fontsize=10, fontweight="bold")
    ax_hist.set_ylabel("Density", fontsize=10, fontweight="bold")
    ax_hist.legend(loc="upper left", fontsize=8, framealpha=0.9)

    # RMS across all 12 bearings for condition N15_M07_F10
    ordered_bearings = [
        ("K001", "Healthy", "train"), ("K002", "Healthy", "train"), ("K003", "Healthy", "val"), ("K004", "Healthy", "test"),
        ("KI01", "Inner_race", "train"), ("KI03", "Inner_race", "train"), ("KI05", "Inner_race", "val"), ("KI07", "Inner_race", "test"),
        ("KA01", "Outer_race", "train"), ("KA03", "Outer_race", "train"), ("KA05", "Outer_race", "val"), ("KA07", "Outer_race", "test"),
    ]
    cls_color_map = {"Healthy": COLOR_HEALTHY, "Inner_race": COLOR_INNER, "Outer_race": COLOR_OUTER}
    b_names, rms_vals, b_colors = [], [], []
    for b_code, cls_name, split in ordered_bearings:
        sig = read_paderborn_mat(find_bearing_file(data_dir, split, b_code, file_idx=1))
        b_names.append(b_code)
        rms_vals.append(float(np.sqrt(np.mean(sig ** 2))))
        b_colors.append(cls_color_map[cls_name])

    x_idx = np.arange(len(b_names))
    ax_rms.bar(x_idx, rms_vals, color=b_colors, width=0.6, edgecolor="black")
    ax_rms.set_xticks(x_idx)
    ax_rms.set_xticklabels(b_names, rotation=45, ha="right", fontsize=8.5)
    ax_rms.set_title("Vibration RMS Across 12 Bearings", fontsize=11, fontweight="bold")
    ax_rms.set_ylabel("RMS Amplitude", fontsize=10, fontweight="bold")
    ax_rms.legend(
        handles=[
            Patch(facecolor=COLOR_HEALTHY, edgecolor="black", label="Healthy"),
            Patch(facecolor=COLOR_INNER, edgecolor="black", label="Inner Race"),
            Patch(facecolor=COLOR_OUTER, edgecolor="black", label="Outer Race"),
        ],
        loc="upper right", fontsize=8, framealpha=0.9,
    )

    fig.suptitle("Paderborn Dataset Summary, Partition Counts & Feature Statistics (N15_M07_F10)", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def generate_all_visualizations(
    data_dir: str = "data", out_dir: str = "figures", dpi: int = 300, img_format: str = "png"
) -> List[Path]:
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    container = BearingDatasetContainer(data_dir=str(data_path), use_cache=True)
    container.load_and_preprocess()

    generated = [
        out_path / f"01_raw_waveforms.{img_format}",
        out_path / f"02_frequency_spectra.{img_format}",
        out_path / f"03_stft_spectrograms.{img_format}",
        out_path / f"04_preprocessing_pipeline_steps.{img_format}",
        out_path / f"05_cross_bearing_comparison.{img_format}",
        out_path / f"06_dataset_statistics.{img_format}",
    ]
    resolved_data_path = container.data_dir
    plot_time_domain_waveforms(resolved_data_path, generated[0], dpi=dpi)
    plot_frequency_spectra(resolved_data_path, generated[1], dpi=dpi)
    plot_stft_spectrograms(resolved_data_path, generated[2], dpi=dpi)
    plot_pipeline_transformation(resolved_data_path, generated[3], norm_mean=container.mean, norm_std=container.std, dpi=dpi)
    plot_cross_bearing_comparison(resolved_data_path, generated[4], dpi=dpi)
    plot_dataset_statistics(container, resolved_data_path, generated[5], dpi=dpi)
    print(f"Generated {len(generated)} figures in {out_path.resolve()}", flush=True)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Siamese Bearing Identification Data Visualization Suite")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--out-dir", type=str, default="figures", help="Output figures directory")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf", "svg"])
    parser.add_argument("--all", action="store_true", help="Generate all data figures (01-06)")
    args = parser.parse_args()

    generate_all_visualizations(
        data_dir=args.data_dir, out_dir=args.out_dir, dpi=args.dpi, img_format=args.format
    )


if __name__ == "__main__":
    main()
