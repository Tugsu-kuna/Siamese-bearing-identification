"""
src/evaluate.py
Multi-shot evaluation, variability analysis, raw prediction export, and figure generation.

Specification:
  - Use the first segment (seg_idx == 0) of each reference file.
  - Test 1, 5, 10 distinct reference files per class (from the 10 available per class).
  - Average embeddings by class; choose the nearest average (Euclidean distance).
  - Average distances across all segments per query file.
  - Repeat reference selection 10 times for each shot count across seeds 0, 1, 2.
  - Evaluate equal-budget Baseline classifier for seeds 0, 1, 2.
  - Export:
      * results/evaluation_summary.json
      * results/raw_query_predictions.csv
      * results/templates_and_references.json
  - Generate evaluation figures:
      * figures/07_training_curves.png
      * figures/08_fewshot_evaluation.png
      * figures/09_embedding_pca.png
"""

import argparse
import csv
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "siamese_bearing_mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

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

from src.data_pipeline import CLASSES, BearingDatasetContainer
from src.model import (
    BaselineClassifier,
    BearingEncoder,
    SiameseNetwork,
    count_parameters,
    get_file_size_kb,
)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def _precompute_siamese_embeddings(
    model: SiameseNetwork,
    ref_first: List[dict],
    val_segments: List[dict],
    test_segments: List[dict],
    device: torch.device,
) -> Tuple[Dict[int, List[dict]], Dict[str, Dict], Dict[str, float]]:
    """Encode reference first segments and query segments once per seed for fast repeated sampling."""
    model.eval()

    # Encode references grouped by class
    refs_by_class: Dict[int, List[dict]] = {0: [], 1: [], 2: []}
    with torch.no_grad():
        ref_x = torch.stack(
            [torch.from_numpy(x["map"]).unsqueeze(0).float() for x in ref_first], dim=0
        ).to(device)
        ref_embs = model.forward_one(ref_x).cpu().numpy()
        for item, emb in zip(ref_first, ref_embs):
            refs_by_class[item["class"]].append({
                "bearing": item["bearing"],
                "file_idx": item["file_idx"],
                "filename": item["filename"],
                "class": item["class"],
                "emb": emb,
            })

    # Encode validation and test files in batches while timing split inference
    encoded_splits: Dict[str, Dict] = {}
    encode_times: Dict[str, float] = {}
    for split_name, segs in (("val", val_segments), ("test", test_segments)):
        files_map: Dict[Tuple[str, int], List[dict]] = {}
        for item in segs:
            files_map.setdefault((item["bearing"], item["file_idx"]), []).append(item)

        t0 = time.time()
        all_maps = np.stack([item["map"] for item in segs], axis=0)
        embs_list = []
        with torch.no_grad():
            for start in range(0, len(all_maps), 128):
                batch_x = torch.from_numpy(all_maps[start : start + 128]).unsqueeze(1).float().to(device)
                embs_list.append(model.forward_one(batch_x).cpu().numpy())
        all_embs = np.concatenate(embs_list, axis=0)
        encode_times[split_name] = float(time.time() - t0)

        # Map back to sorted files
        emb_idx = 0
        file_entries: List[dict] = []
        raw_by_key: Dict[Tuple[str, int], List[np.ndarray]] = {}
        meta_by_key: Dict[Tuple[str, int], dict] = {}
        for item in segs:
            key = (item["bearing"], item["file_idx"])
            raw_by_key.setdefault(key, []).append(all_embs[emb_idx])
            meta_by_key[key] = item
            emb_idx += 1

        for key in sorted(raw_by_key.keys()):
            meta = meta_by_key[key]
            file_entries.append({
                "bearing": key[0],
                "file_idx": key[1],
                "filename": meta["filename"],
                "class": meta["class"],
                "embs": np.stack(raw_by_key[key], axis=0),  # (N_segs, 32)
            })
        encoded_splits[split_name] = {"files": file_entries}

    return refs_by_class, encoded_splits, encode_times


def _run_siamese_trial(
    refs_by_class: Dict[int, List[dict]],
    file_entries: List[dict],
    shots: int,
    rng: random.Random,
) -> Tuple[dict, List[dict], dict]:
    """Sample `shots` distinct reference files/class, average embeddings, and classify query files."""
    chosen_refs: Dict[str, List[dict]] = {}
    templates: Dict[int, np.ndarray] = {}
    templates_serializable: Dict[str, List[float]] = {}

    for c in range(len(CLASSES)):
        pool = refs_by_class[c]
        picked = rng.sample(pool, shots)
        picked_sorted = sorted(picked, key=lambda x: (x["bearing"], x["file_idx"]))
        chosen_refs[CLASSES[c]] = [
            {"bearing": r["bearing"], "file_idx": r["file_idx"], "filename": r["filename"]}
            for r in picked_sorted
        ]
        centroid = np.mean(np.stack([r["emb"] for r in picked_sorted], axis=0), axis=0)
        templates[c] = centroid
        templates_serializable[CLASSES[c]] = [float(v) for v in centroid.tolist()]

    y_true: List[int] = []
    y_pred: List[int] = []
    query_rows: List[dict] = []

    for f_entry in file_entries:
        embs = f_entry["embs"]  # (N_segs, 32)
        class_dists = [
            float(np.linalg.norm(embs - templates[c][None, :], axis=1).mean())
            for c in range(len(CLASSES))
        ]
        pred_idx = int(np.argmin(class_dists))
        true_idx = f_entry["class"]
        y_true.append(true_idx)
        y_pred.append(pred_idx)
        query_rows.append({
            "bearing": f_entry["bearing"],
            "file_idx": f_entry["file_idx"],
            "filename": f_entry["filename"],
            "true_class": CLASSES[true_idx],
            "pred_class": CLASSES[pred_idx],
            "correct": int(true_idx == pred_idx),
            "dist_Healthy": class_dists[0],
            "dist_Inner_race": class_dists[1],
            "dist_Outer_race": class_dists[2],
        })

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    per_cls_rec = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_recall": macro_rec,
        "per_class_recall": {CLASSES[i]: float(per_cls_rec[i]) for i in range(len(CLASSES))},
        "confusion_matrix": cm.tolist(),
    }
    template_record = {
        "reference_ids": chosen_refs,
        "templates": templates_serializable,
    }
    return metrics, query_rows, template_record


def _evaluate_baseline_split(
    model: BaselineClassifier,
    segs: List[dict],
    device: torch.device,
) -> Tuple[dict, List[dict], float]:
    model.eval()
    t0 = time.time()
    all_maps = np.stack([item["map"] for item in segs], axis=0)
    probs_list = []
    with torch.no_grad():
        for start in range(0, len(all_maps), 128):
            batch_x = torch.from_numpy(all_maps[start : start + 128]).unsqueeze(1).float().to(device)
            probs_list.append(torch.softmax(model(batch_x), dim=1).cpu().numpy())
    all_probs = np.concatenate(probs_list, axis=0)
    inf_time = float(time.time() - t0)

    probs_by_key: Dict[Tuple[str, int], List[np.ndarray]] = {}
    meta_by_key: Dict[Tuple[str, int], dict] = {}
    for idx, item in enumerate(segs):
        key = (item["bearing"], item["file_idx"])
        probs_by_key.setdefault(key, []).append(all_probs[idx])
        meta_by_key[key] = item

    y_true: List[int] = []
    y_pred: List[int] = []
    query_rows: List[dict] = []
    for key in sorted(probs_by_key.keys()):
        meta = meta_by_key[key]
        true_idx = meta["class"]
        avg_probs = np.mean(np.stack(probs_by_key[key], axis=0), axis=0)
        pred_idx = int(np.argmax(avg_probs))
        y_true.append(true_idx)
        y_pred.append(pred_idx)
        query_rows.append({
            "bearing": key[0],
            "file_idx": key[1],
            "filename": meta["filename"],
            "true_class": CLASSES[true_idx],
            "pred_class": CLASSES[pred_idx],
            "correct": int(true_idx == pred_idx),
            "prob_Healthy": float(avg_probs[0]),
            "prob_Inner_race": float(avg_probs[1]),
            "prob_Outer_race": float(avg_probs[2]),
        })

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    per_cls_rec = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_recall": macro_rec,
        "per_class_recall": {CLASSES[i]: float(per_cls_rec[i]) for i in range(len(CLASSES))},
        "confusion_matrix": cm.tolist(),
    }
    return metrics, query_rows, inf_time


def _aggregate_siamese_runs(runs: List[dict], seeds: List[int]) -> dict:
    """Aggregate 30 runs (3 seeds x 10 repeats) into mean, std, seed variability, and ref variability."""
    accs = [r["accuracy"] for r in runs]
    f1s = [r["macro_f1"] for r in runs]
    recs = [r["macro_recall"] for r in runs]
    cms = np.array([r["confusion_matrix"] for r in runs], dtype=np.float64)

    per_seed = {}
    seed_means_acc, seed_means_f1, seed_means_rec = [], [], []
    ref_stds_acc, ref_stds_f1, ref_stds_rec = [], [], []
    for s in seeds:
        s_runs = [r for r in runs if r["seed"] == s]
        s_acc = [r["accuracy"] for r in s_runs]
        s_f1 = [r["macro_f1"] for r in s_runs]
        s_rec = [r["macro_recall"] for r in s_runs]
        per_seed[str(s)] = {
            "accuracy_mean": float(np.mean(s_acc)),
            "accuracy_std": float(np.std(s_acc)),
            "macro_f1_mean": float(np.mean(s_f1)),
            "macro_f1_std": float(np.std(s_f1)),
            "macro_recall_mean": float(np.mean(s_rec)),
            "macro_recall_std": float(np.std(s_rec)),
        }
        seed_means_acc.append(float(np.mean(s_acc)))
        seed_means_f1.append(float(np.mean(s_f1)))
        seed_means_rec.append(float(np.mean(s_rec)))
        ref_stds_acc.append(float(np.std(s_acc)))
        ref_stds_f1.append(float(np.std(s_f1)))
        ref_stds_rec.append(float(np.std(s_rec)))

    per_class_recall = {
        cls_name: float(np.mean([r["per_class_recall"][cls_name] for r in runs]))
        for cls_name in CLASSES
    }

    return {
        "num_runs": len(runs),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "macro_recall_mean": float(np.mean(recs)),
        "macro_recall_std": float(np.std(recs)),
        "seed_variability": {
            "accuracy_std_across_seeds": float(np.std(seed_means_acc)),
            "macro_f1_std_across_seeds": float(np.std(seed_means_f1)),
            "macro_recall_std_across_seeds": float(np.std(seed_means_rec)),
        },
        "reference_variability": {
            "accuracy_mean_within_seed_std": float(np.mean(ref_stds_acc)),
            "macro_f1_mean_within_seed_std": float(np.mean(ref_stds_f1)),
            "macro_recall_mean_within_seed_std": float(np.mean(ref_stds_rec)),
        },
        "per_class_recall_mean": per_class_recall,
        "confusion_matrix_sum": np.sum(cms, axis=0).astype(int).tolist(),
        "confusion_matrix_mean": np.mean(cms, axis=0).tolist(),
        "per_seed": per_seed,
    }


def _aggregate_baseline_runs(runs: List[dict], seeds: List[int]) -> dict:
    accs = [r["accuracy"] for r in runs]
    f1s = [r["macro_f1"] for r in runs]
    recs = [r["macro_recall"] for r in runs]
    cms = np.array([r["confusion_matrix"] for r in runs], dtype=np.float64)
    per_seed = {str(s): runs[i] for i, s in enumerate(seeds)}
    per_class_recall = {
        cls_name: float(np.mean([r["per_class_recall"][cls_name] for r in runs]))
        for cls_name in CLASSES
    }
    return {
        "num_runs": len(runs),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "macro_recall_mean": float(np.mean(recs)),
        "macro_recall_std": float(np.std(recs)),
        "per_class_recall_mean": per_class_recall,
        "confusion_matrix_sum": np.sum(cms, axis=0).astype(int).tolist(),
        "confusion_matrix_mean": np.mean(cms, axis=0).tolist(),
        "per_seed": per_seed,
    }


def plot_training_curves(histories: List[dict], out_path: Path, dpi: int = 300) -> None:
    """Plot Siamese contrastive loss, Baseline cross-entropy loss, and Validation Macro-F1 across seeds."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.subplots_adjust(wspace=0.26)
    colors = ["#1f77b4", "#d95f02", "#2ca02c"]

    for idx, hist_data in enumerate(histories):
        s = hist_data["seed"]
        s_h = hist_data["siamese"]["history"]
        b_h = hist_data["baseline"]["history"]
        c = colors[idx % len(colors)]

        axes[0].plot(s_h["epoch"], s_h["train_loss"], marker="o", markersize=3.5, color=c, label=f"Seed {s}")
        axes[1].plot(b_h["epoch"], b_h["train_loss"], marker="s", markersize=3.5, color=c, label=f"Seed {s}")
        axes[2].plot(s_h["epoch"], s_h["val_macro_f1"], marker="o", markersize=3.5, color=c, label=f"Siamese S{s}")
        axes[2].plot(
            b_h["epoch"], b_h["val_macro_f1"], marker="^", markersize=3.5, linestyle="--", color=c, alpha=0.75,
            label=f"Baseline S{s}",
        )

    axes[0].set_title("Siamese Training Loss (Contrastive)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Contrastive Loss", fontsize=10, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_title("Baseline Training Loss (Cross-Entropy)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].set_title("Validation Macro-F1 (5 Fixed Refs/Class)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Epoch", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("Macro-F1", fontsize=10, fontweight="bold")
    axes[2].set_ylim(-0.02, 1.05)
    axes[2].legend(loc="best", fontsize=7.5, ncol=2)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Training Dynamics & Validation Progress Across Seeds 0, 1, 2", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_fewshot_evaluation(summary: dict, out_path: Path, dpi: int = 300) -> None:
    """Plot Val & Test Accuracy/Macro-F1 bar comparisons and Test confusion matrices."""
    fig = plt.figure(figsize=(16, 8.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)

    labels = ["Siamese\n1-shot", "Siamese\n5-shot", "Siamese\n10-shot", "Baseline\nClassifier"]
    x = np.arange(len(labels))
    width = 0.36

    # Top-left (2 cols): Accuracy comparison Val vs Test
    ax_acc = fig.add_subplot(gs[0, 0:2])
    val_accs = [
        summary["siamese"]["val"]["1_shot"]["accuracy_mean"] * 100,
        summary["siamese"]["val"]["5_shot"]["accuracy_mean"] * 100,
        summary["siamese"]["val"]["10_shot"]["accuracy_mean"] * 100,
        summary["baseline"]["val"]["accuracy_mean"] * 100,
    ]
    val_acc_stds = [
        summary["siamese"]["val"]["1_shot"]["accuracy_std"] * 100,
        summary["siamese"]["val"]["5_shot"]["accuracy_std"] * 100,
        summary["siamese"]["val"]["10_shot"]["accuracy_std"] * 100,
        summary["baseline"]["val"]["accuracy_std"] * 100,
    ]
    test_accs = [
        summary["siamese"]["test"]["1_shot"]["accuracy_mean"] * 100,
        summary["siamese"]["test"]["5_shot"]["accuracy_mean"] * 100,
        summary["siamese"]["test"]["10_shot"]["accuracy_mean"] * 100,
        summary["baseline"]["test"]["accuracy_mean"] * 100,
    ]
    test_acc_stds = [
        summary["siamese"]["test"]["1_shot"]["accuracy_std"] * 100,
        summary["siamese"]["test"]["5_shot"]["accuracy_std"] * 100,
        summary["siamese"]["test"]["10_shot"]["accuracy_std"] * 100,
        summary["baseline"]["test"]["accuracy_std"] * 100,
    ]

    b1 = ax_acc.bar(x - width / 2, val_accs, width, yerr=val_acc_stds, capsize=4, label="Validation (K003, KI05, KA05)", color="#386cb0", edgecolor="black")
    b2 = ax_acc.bar(x + width / 2, test_accs, width, yerr=test_acc_stds, capsize=4, label="Test (K004, KI07, KA07)", color="#fdc086", edgecolor="black")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_acc.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax_acc.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax_acc.set_ylim(0, 115)
    ax_acc.set_title("Accuracy Across Reference Shots (30 Runs = 3 Seeds × 10 Repeats)", fontsize=10.5, fontweight="bold")
    ax_acc.legend(loc="upper right", fontsize=8.5)
    ax_acc.grid(True, axis="y", linestyle="--", alpha=0.5)

    # Top-right (2 cols): Macro-F1 comparison Val vs Test
    ax_f1 = fig.add_subplot(gs[0, 2:4])
    val_f1s = [
        summary["siamese"]["val"]["1_shot"]["macro_f1_mean"],
        summary["siamese"]["val"]["5_shot"]["macro_f1_mean"],
        summary["siamese"]["val"]["10_shot"]["macro_f1_mean"],
        summary["baseline"]["val"]["macro_f1_mean"],
    ]
    val_f1_stds = [
        summary["siamese"]["val"]["1_shot"]["macro_f1_std"],
        summary["siamese"]["val"]["5_shot"]["macro_f1_std"],
        summary["siamese"]["val"]["10_shot"]["macro_f1_std"],
        summary["baseline"]["val"]["macro_f1_std"],
    ]
    test_f1s = [
        summary["siamese"]["test"]["1_shot"]["macro_f1_mean"],
        summary["siamese"]["test"]["5_shot"]["macro_f1_mean"],
        summary["siamese"]["test"]["10_shot"]["macro_f1_mean"],
        summary["baseline"]["test"]["macro_f1_mean"],
    ]
    test_f1_stds = [
        summary["siamese"]["test"]["1_shot"]["macro_f1_std"],
        summary["siamese"]["test"]["5_shot"]["macro_f1_std"],
        summary["siamese"]["test"]["10_shot"]["macro_f1_std"],
        summary["baseline"]["test"]["macro_f1_std"],
    ]

    b3 = ax_f1.bar(x - width / 2, val_f1s, width, yerr=val_f1_stds, capsize=4, label="Validation", color="#7fc97f", edgecolor="black")
    b4 = ax_f1.bar(x + width / 2, test_f1s, width, yerr=test_f1_stds, capsize=4, label="Test", color="#beaed4", edgecolor="black")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_f1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax_f1.set_ylabel("Macro-F1 Score", fontsize=10, fontweight="bold")
    ax_f1.set_ylim(0, 1.15)
    ax_f1.set_title("Macro-F1 Across Reference Shots (Mean ± Std)", fontsize=10.5, fontweight="bold")
    ax_f1.legend(loc="upper right", fontsize=8.5)
    ax_f1.grid(True, axis="y", linestyle="--", alpha=0.5)

    # Bottom row: 4 Test Confusion Matrices (mean counts across runs)
    cm_specs = [
        ("Test CM: Siamese 1-Shot\n(Mean over 30 runs)", np.array(summary["siamese"]["test"]["1_shot"]["confusion_matrix_mean"]), "Blues"),
        ("Test CM: Siamese 5-Shot\n(Mean over 30 runs)", np.array(summary["siamese"]["test"]["5_shot"]["confusion_matrix_mean"]), "Blues"),
        ("Test CM: Siamese 10-Shot\n(Mean over 30 runs)", np.array(summary["siamese"]["test"]["10_shot"]["confusion_matrix_mean"]), "Blues"),
        ("Test CM: Baseline\n(Mean over 3 seeds)", np.array(summary["baseline"]["test"]["confusion_matrix_mean"]), "Oranges"),
    ]
    short_names = ["Healthy", "Inner", "Outer"]
    for idx, (title, cm, cmap) in enumerate(cm_specs):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=20)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(short_names, fontsize=8.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(short_names, fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=9, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("True Class", fontsize=9, fontweight="bold")
        for r in range(3):
            for c in range(3):
                val = cm[r, c]
                ax.text(
                    c, r, f"{val:.1f}", ha="center", va="center",
                    color="white" if val > 10.0 else "black", fontsize=9.5, fontweight="bold",
                )
        ax.grid(False)

    fig.suptitle("Few-Shot Siamese Identification vs. Baseline Classifier on Held-Out Bearings", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_embedding_pca(
    container: BearingDatasetContainer,
    siamese_ckpt_path: Path,
    device: torch.device,
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Visualize 2D PCA of 32-D Siamese embeddings across Train, Val, and Test bearings."""
    ckpt = torch.load(siamese_ckpt_path, map_location=device)
    model = SiameseNetwork(encoder=BearingEncoder(embedding_dim=32)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Sample up to 60 segments per bearing per split for clear PCA visualization
    def collect_split(segs: List[dict], split_label: str) -> Tuple[np.ndarray, List[int], List[str]]:
        by_bearing: Dict[str, List[dict]] = {}
        for item in segs:
            by_bearing.setdefault(item["bearing"], []).append(item)
        selected = []
        for b in sorted(by_bearing.keys()):
            selected.extend(by_bearing[b][:40])
        x = torch.stack([torch.from_numpy(s["map"]).unsqueeze(0).float() for s in selected], dim=0).to(device)
        with torch.no_grad():
            embs = model.forward_one(x).cpu().numpy()
        cls_list = [s["class"] for s in selected]
        b_list = [s["bearing"] for s in selected]
        return embs, cls_list, b_list

    tr_e, tr_c, tr_b = collect_split(container.fit_segments, "Train")
    va_e, va_c, va_b = collect_split(container.val_segments, "Val")
    te_e, te_c, te_b = collect_split(container.test_segments, "Test")

    pca = PCA(n_components=2, random_state=0)
    tr_2d = pca.fit_transform(tr_e)
    va_2d = pca.transform(va_e)
    te_2d = pca.transform(te_e)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    cls_colors = ["#1f77b4", "#d95f02", "#2ca02c"]
    split_markers = [("Train", tr_2d, tr_c, tr_b, "o", 0.45), ("Val", va_2d, va_c, va_b, "^", 0.75), ("Test", te_2d, te_c, te_b, "s", 0.75)]

    # Left panel: colored by fault class, markers by split
    for s_name, pts, cls_list, _, marker, alpha in split_markers:
        cls_arr = np.array(cls_list)
        for c_idx, c_name in enumerate(CLASSES):
            mask = cls_arr == c_idx
            axes[0].scatter(
                pts[mask, 0], pts[mask, 1], c=cls_colors[c_idx], marker=marker, alpha=alpha, s=28,
                label=f"{s_name}: {c_name}",
            )
    axes[0].set_title("2D PCA of 32-D Siamese Embeddings (Seed 0)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=10, fontweight="bold")
    axes[0].legend(loc="best", fontsize=7.5, ncol=2)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Right panel: Bearing centroids annotated
    for s_name, pts, cls_list, b_list, marker, _ in split_markers:
        for b in sorted(set(b_list)):
            mask = np.array([x == b for x in b_list])
            c_idx = cls_list[int(np.where(mask)[0][0])]
            cx, cy = pts[mask, 0].mean(), pts[mask, 1].mean()
            axes[1].scatter(cx, cy, c=cls_colors[c_idx], marker=marker, s=140, edgecolor="black", zorder=4)
            axes[1].annotate(f"{b} ({s_name})", (cx, cy), xytext=(5, 5), textcoords="offset points", fontsize=8.5, fontweight="bold")
    axes[1].set_title("Per-Bearing Embedding Centroids (Cross-Bearing Shift)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=10, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Siamese Metric Space Geometry Across Training, Validation, and Test Bearings", fontsize=13, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Siamese (1, 5, 10-shot x 10 repeats) & Baseline across seeds")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seeds to evaluate")
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10], help="Reference files per class")
    parser.add_argument("--repeats", type=int, default=10, help="Reference selection repeats per seed and shot")
    parser.add_argument("--no-cache", action="store_true", help="Disable dataset cache")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    container = BearingDatasetContainer(data_dir=args.data_dir, use_cache=not args.no_cache)
    container.load_and_preprocess()
    ref_first = container.get_reference_first_segments()

    models_dir = Path("models")
    results_dir = Path("results")
    figures_dir = Path("figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    siamese_runs: Dict[str, Dict[str, List[dict]]] = {
        "val": {f"{k}_shot": [] for k in args.shots},
        "test": {f"{k}_shot": [] for k in args.shots},
    }
    baseline_runs: Dict[str, List[dict]] = {"val": [], "test": []}
    raw_csv_rows: List[dict] = []
    templates_export: Dict[str, dict] = {}

    siam_train_times, base_train_times = [], []
    siam_val_inf_times, siam_test_inf_times = [], []
    base_val_inf_times, base_test_inf_times = [], []
    siam_sizes_kb, base_sizes_kb = [], []
    siam_params, base_params = 0, 0
    histories: List[dict] = []

    for seed in args.seeds:
        siam_ckpt_path = models_dir / f"siamese_seed{seed}.pth"
        base_ckpt_path = models_dir / f"baseline_seed{seed}.pth"
        hist_path = results_dir / f"train_history_seed{seed}.json"

        assert siam_ckpt_path.exists(), f"Missing checkpoint: {siam_ckpt_path}"
        assert base_ckpt_path.exists(), f"Missing checkpoint: {base_ckpt_path}"

        if hist_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                h_data = json.load(f)
            histories.append(h_data)
            siam_train_times.append(h_data["siamese"]["training_time_sec"])
            base_train_times.append(h_data["baseline"]["training_time_sec"])

        # Load Siamese model
        siam_ckpt = torch.load(siam_ckpt_path, map_location=device)
        siam_model = SiameseNetwork(encoder=BearingEncoder(embedding_dim=32)).to(device)
        siam_model.load_state_dict(siam_ckpt["model_state_dict"])
        siam_params = count_parameters(siam_model)
        siam_sizes_kb.append(get_file_size_kb(siam_ckpt_path))

        refs_by_class, encoded_splits, encode_times = _precompute_siamese_embeddings(
            siam_model, ref_first, container.val_segments, container.test_segments, device
        )
        siam_val_inf_times.append(encode_times["val"])
        siam_test_inf_times.append(encode_times["test"])

        # Evaluate 1, 5, 10 shots x 10 repeats
        templates_export[f"seed_{seed}"] = {}
        for k_shots in args.shots:
            shot_key = f"{k_shots}_shot"
            templates_export[f"seed_{seed}"][shot_key] = {}
            for repeat in range(args.repeats):
                rng = random.Random(seed * 1000 + k_shots * 100 + repeat)
                # Use one shared RNG state per (seed, shots, repeat) so val and test use the same references
                rng_state = rng.getstate()

                for split_name in ("val", "test"):
                    split_rng = random.Random()
                    split_rng.setstate(rng_state)
                    metrics, q_rows, tmpl_rec = _run_siamese_trial(
                        refs_by_class, encoded_splits[split_name]["files"], k_shots, split_rng
                    )
                    metrics["seed"] = seed
                    metrics["shots"] = k_shots
                    metrics["repeat"] = repeat
                    siamese_runs[split_name][shot_key].append(metrics)

                    if split_name == "val":
                        templates_export[f"seed_{seed}"][shot_key][f"repeat_{repeat}"] = tmpl_rec

                    for qr in q_rows:
                        raw_csv_rows.append({
                            "split": split_name,
                            "model": "siamese",
                            "seed": seed,
                            "shots": k_shots,
                            "repeat": repeat,
                            "bearing": qr["bearing"],
                            "file_idx": qr["file_idx"],
                            "filename": qr["filename"],
                            "true_class": qr["true_class"],
                            "pred_class": qr["pred_class"],
                            "correct": qr["correct"],
                            "dist_Healthy": f"{qr['dist_Healthy']:.6f}",
                            "dist_Inner_race": f"{qr['dist_Inner_race']:.6f}",
                            "dist_Outer_race": f"{qr['dist_Outer_race']:.6f}",
                            "prob_Healthy": "",
                            "prob_Inner_race": "",
                            "prob_Outer_race": "",
                        })

        # Load and evaluate Baseline model
        base_ckpt = torch.load(base_ckpt_path, map_location=device)
        base_model = BaselineClassifier(encoder=BearingEncoder(embedding_dim=32), num_classes=3).to(device)
        base_model.load_state_dict(base_ckpt["model_state_dict"])
        base_params = count_parameters(base_model)
        base_sizes_kb.append(get_file_size_kb(base_ckpt_path))

        for split_name, segs in (("val", container.val_segments), ("test", container.test_segments)):
            b_metrics, b_rows, b_inf_t = _evaluate_baseline_split(base_model, segs, device)
            b_metrics["seed"] = seed
            baseline_runs[split_name].append(b_metrics)
            if split_name == "val":
                base_val_inf_times.append(b_inf_t)
            else:
                base_test_inf_times.append(b_inf_t)

            for qr in b_rows:
                raw_csv_rows.append({
                    "split": split_name,
                    "model": "baseline",
                    "seed": seed,
                    "shots": "NA",
                    "repeat": 0,
                    "bearing": qr["bearing"],
                    "file_idx": qr["file_idx"],
                    "filename": qr["filename"],
                    "true_class": qr["true_class"],
                    "pred_class": qr["pred_class"],
                    "correct": qr["correct"],
                    "dist_Healthy": "",
                    "dist_Inner_race": "",
                    "dist_Outer_race": "",
                    "prob_Healthy": f"{qr['prob_Healthy']:.6f}",
                    "prob_Inner_race": f"{qr['prob_Inner_race']:.6f}",
                    "prob_Outer_race": f"{qr['prob_Outer_race']:.6f}",
                })

    # Aggregate results
    summary = {
        "dataset": container.counts_summary,
        "siamese": {
            "val": {f"{k}_shot": _aggregate_siamese_runs(siamese_runs["val"][f"{k}_shot"], args.seeds) for k in args.shots},
            "test": {f"{k}_shot": _aggregate_siamese_runs(siamese_runs["test"][f"{k}_shot"], args.seeds) for k in args.shots},
            "num_parameters": siam_params,
            "checkpoint_sizes_kb": siam_sizes_kb,
            "mean_training_time_sec": float(np.mean(siam_train_times)) if siam_train_times else None,
            "mean_val_inference_time_sec": float(np.mean(siam_val_inf_times)),
            "mean_test_inference_time_sec": float(np.mean(siam_test_inf_times)),
        },
        "baseline": {
            "val": _aggregate_baseline_runs(baseline_runs["val"], args.seeds),
            "test": _aggregate_baseline_runs(baseline_runs["test"], args.seeds),
            "num_parameters": base_params,
            "checkpoint_sizes_kb": base_sizes_kb,
            "mean_training_time_sec": float(np.mean(base_train_times)) if base_train_times else None,
            "mean_val_inference_time_sec": float(np.mean(base_val_inf_times)),
            "mean_test_inference_time_sec": float(np.mean(base_test_inf_times)),
        },
    }

    # Export JSON summary
    summary_path = results_dir / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {summary_path}", flush=True)

    # Export templates and reference IDs
    tmpl_path = results_dir / "templates_and_references.json"
    with open(tmpl_path, "w", encoding="utf-8") as f:
        json.dump(templates_export, f, indent=2)
    print(f"Saved {tmpl_path}", flush=True)

    # Export raw query predictions & distances CSV
    csv_path = results_dir / "raw_query_predictions.csv"
    fieldnames = [
        "split", "model", "seed", "shots", "repeat", "bearing", "file_idx", "filename",
        "true_class", "pred_class", "correct",
        "dist_Healthy", "dist_Inner_race", "dist_Outer_race",
        "prob_Healthy", "prob_Inner_race", "prob_Outer_race",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_csv_rows)
    print(f"Saved {csv_path} ({len(raw_csv_rows)} rows)", flush=True)

    # Generate evaluation figures
    if histories:
        plot_training_curves(histories, figures_dir / "07_training_curves.png")
    plot_fewshot_evaluation(summary, figures_dir / "08_fewshot_evaluation.png")
    plot_embedding_pca(container, models_dir / f"siamese_seed{args.seeds[0]}.pth", device, figures_dir / "09_embedding_pca.png")

    # Print concise summary table
    print("\n=== EVALUATION SUMMARY (Mean +/- Std) ===", flush=True)
    for split_name in ("val", "test"):
        print(f"\n[{split_name.upper()} SPLIT]", flush=True)
        for k in args.shots:
            d = summary["siamese"][split_name][f"{k}_shot"]
            print(
                f"  Siamese {k:2d}-shot: Acc={d['accuracy_mean']*100:5.1f}% +/- {d['accuracy_std']*100:4.1f}% | "
                f"Macro-F1={d['macro_f1_mean']:.4f} +/- {d['macro_f1_std']:.4f} | "
                f"SeedStd={d['seed_variability']['macro_f1_std_across_seeds']:.4f} | "
                f"RefStd={d['reference_variability']['macro_f1_mean_within_seed_std']:.4f}",
                flush=True,
            )
        b = summary["baseline"][split_name]
        print(
            f"  Baseline       : Acc={b['accuracy_mean']*100:5.1f}% +/- {b['accuracy_std']*100:4.1f}% | "
            f"Macro-F1={b['macro_f1_mean']:.4f} +/- {b['macro_f1_std']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
