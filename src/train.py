"""
src/train.py
Training routine for Siamese Bearing Identification and Equal-Budget Baseline Classifier.

Specification:
  - Seeds: 0, 1, 2
  - Siamese Network:
      * Balanced pairs across training bearings (50% positive, 50% negative), fitting pool only.
      * Contrastive Loss (margin = 1.0), Adam (lr = 0.001), batch size = 32 pairs.
      * Up to 30 epochs with early stopping on validation macro-F1 (using 5 fixed ref files/class).
      * Save best validation macro-F1 checkpoint, verify weight update, loss decrease, and reload.
  - Baseline Classifier:
      * Same BearingEncoder backbone with 3-class linear head and Cross-Entropy loss.
      * Equal forward-pass budget per epoch (3,840 map views/epoch), Adam (lr = 0.001), batch size = 32.
      * Save best validation macro-F1 checkpoint and verify reload.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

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

from src.data_pipeline import BEARING_SPLITS, CLASSES, BearingDatasetContainer
from src.model import (
    BaselineClassifier,
    BearingEncoder,
    ContrastiveLoss,
    SiameseNetwork,
    count_parameters,
    get_file_size_kb,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BalancedPairDataset(Dataset):
    """
    Balanced pair generator from fitting segments only (train bearings, files 6-20):
      - Exactly 50% positive pairs (y=1, same class) balanced across classes and bearing pairs.
      - Exactly 50% negative pairs (y=0, different class) balanced across class and bearing pairs.
    """

    def __init__(self, fit_segments: List[dict], pairs_per_epoch: int = 1920, seed: int = 0):
        assert pairs_per_epoch % 2 == 0, "pairs_per_epoch must be even"
        self.pairs_per_epoch = pairs_per_epoch
        self.rng = random.Random(seed)

        train_bearings = {b for bs in BEARING_SPLITS["train"].values() for b in bs}
        self.class_bearing_segs: Dict[int, Dict[str, List[np.ndarray]]] = {0: {}, 1: {}, 2: {}}
        for item in fit_segments:
            assert item["bearing"] in train_bearings, f"Non-training bearing {item['bearing']} in fit_segments"
            assert item["file_idx"] >= 6, f"Reference file {item['file_idx']} leaked into fit_segments"
            c = item["class"]
            b = item["bearing"]
            self.class_bearing_segs[c].setdefault(b, []).append(item["map"])

        # Precompute ordered bearing-pair combinations for balanced sampling
        self.pos_bearing_pairs: List[Tuple[int, str, str]] = []
        for c in range(len(CLASSES)):
            bearings = sorted(self.class_bearing_segs[c].keys())
            for b1 in bearings:
                for b2 in bearings:
                    self.pos_bearing_pairs.append((c, b1, b2))

        self.neg_bearing_pairs: List[Tuple[int, str, int, str]] = []
        for c1 in range(len(CLASSES)):
            for c2 in range(c1 + 1, len(CLASSES)):
                for b1 in sorted(self.class_bearing_segs[c1].keys()):
                    for b2 in sorted(self.class_bearing_segs[c2].keys()):
                        self.neg_bearing_pairs.append((c1, b1, c2, b2))

        self.pairs: List[Tuple[np.ndarray, np.ndarray, int]] = []
        self.generate_pairs()

    def generate_pairs(self) -> None:
        self.pairs = []
        half = self.pairs_per_epoch // 2

        for i in range(half):
            c, b1, b2 = self.pos_bearing_pairs[i % len(self.pos_bearing_pairs)]
            s1 = self.rng.choice(self.class_bearing_segs[c][b1])
            s2 = self.rng.choice(self.class_bearing_segs[c][b2])
            self.pairs.append((s1, s2, 1))

        for i in range(half):
            c1, b1, c2, b2 = self.neg_bearing_pairs[i % len(self.neg_bearing_pairs)]
            if self.rng.random() < 0.5:
                s1 = self.rng.choice(self.class_bearing_segs[c1][b1])
                s2 = self.rng.choice(self.class_bearing_segs[c2][b2])
            else:
                s1 = self.rng.choice(self.class_bearing_segs[c2][b2])
                s2 = self.rng.choice(self.class_bearing_segs[c1][b1])
            self.pairs.append((s1, s2, 0))

        self.rng.shuffle(self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1, s2, target = self.pairs[idx]
        t1 = torch.from_numpy(s1).unsqueeze(0).float()
        t2 = torch.from_numpy(s2).unsqueeze(0).float()
        return t1, t2, torch.tensor(target, dtype=torch.float32)


class BalancedSingleDataset(Dataset):
    """Equal-budget balanced dataset for BaselineClassifier across the 6 training bearings."""

    def __init__(self, fit_segments: List[dict], samples_per_epoch: int = 3840, seed: int = 0):
        self.samples_per_epoch = samples_per_epoch
        self.rng = random.Random(seed + 1000)

        self.bearing_items: List[Tuple[int, str, List[np.ndarray]]] = []
        grouped: Dict[Tuple[int, str], List[np.ndarray]] = {}
        for item in fit_segments:
            key = (item["class"], item["bearing"])
            grouped.setdefault(key, []).append(item["map"])
        for (c, b), maps in sorted(grouped.items()):
            self.bearing_items.append((c, b, maps))

        self.samples: List[Tuple[np.ndarray, int]] = []
        self.generate_epoch_samples()

    def generate_epoch_samples(self) -> None:
        self.samples = []
        n_groups = len(self.bearing_items)
        for i in range(self.samples_per_epoch):
            c, _, maps = self.bearing_items[i % n_groups]
            self.samples.append((self.rng.choice(maps), c))
        self.rng.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        m, c = self.samples[idx]
        return torch.from_numpy(m).unsqueeze(0).float(), torch.tensor(c, dtype=torch.long)


def get_fixed_val_references(ref_first_segments: List[dict]) -> List[dict]:
    """
    Select 5 fixed distinct reference files per class covering both training bearings per class:
      - Files 1, 2, 3 from first bearing (K001, KI01, KA01)
      - Files 1, 2 from second bearing (K002, KI03, KA03)
    """
    selected = []
    for item in ref_first_segments:
        b = item["bearing"]
        f_idx = item["file_idx"]
        if b in ("K001", "KI01", "KA01") and f_idx in (1, 2, 3):
            selected.append(item)
        elif b in ("K002", "KI03", "KA03") and f_idx in (1, 2):
            selected.append(item)

    assert len(selected) == 15, f"Expected 15 fixed val references (5/class), got {len(selected)}"
    for c in range(len(CLASSES)):
        cnt = sum(1 for x in selected if x["class"] == c)
        assert cnt == 5, f"Expected 5 fixed val references for class {c}, got {cnt}"
    return selected


def evaluate_siamese_files(
    model: SiameseNetwork,
    ref_segments: List[dict],
    eval_segments: List[dict],
    device: torch.device,
) -> Tuple[float, float, float, np.ndarray, List[dict], Dict[int, List[float]]]:
    """
    Evaluate SiameseNetwork:
      1. Compute class-average embeddings from reference segments (first segment per ref file).
      2. For each query file, average Euclidean distances across all its segments to each class template.
      3. Predict nearest average class (minimum distance).
    """
    model.eval()
    ref_by_class: Dict[int, List[torch.Tensor]] = {0: [], 1: [], 2: []}
    with torch.no_grad():
        ref_x = torch.stack(
            [torch.from_numpy(item["map"]).unsqueeze(0).float() for item in ref_segments], dim=0
        ).to(device)
        ref_embs = model.forward_one(ref_x)
        for item, emb in zip(ref_segments, ref_embs):
            ref_by_class[item["class"]].append(emb)

    class_templates: Dict[int, torch.Tensor] = {}
    templates_json: Dict[int, List[float]] = {}
    for c in range(len(CLASSES)):
        centroid = torch.mean(torch.stack(ref_by_class[c], dim=0), dim=0)
        class_templates[c] = centroid
        templates_json[c] = [float(v) for v in centroid.cpu().tolist()]

    files_map: Dict[Tuple[str, int], List[dict]] = {}
    for item in eval_segments:
        files_map.setdefault((item["bearing"], item["file_idx"]), []).append(item)

    y_true: List[int] = []
    y_pred: List[int] = []
    raw_records: List[dict] = []

    with torch.no_grad():
        for (bearing, file_idx) in sorted(files_map.keys()):
            seg_list = files_map[(bearing, file_idx)]
            true_idx = seg_list[0]["class"]
            filename = seg_list[0]["filename"]

            batch_x = torch.stack(
                [torch.from_numpy(s["map"]).unsqueeze(0).float() for s in seg_list], dim=0
            ).to(device)
            embs = model.forward_one(batch_x)

            class_dists = []
            for c in range(len(CLASSES)):
                dists = torch.norm(embs - class_templates[c].unsqueeze(0), p=2, dim=1)
                class_dists.append(float(dists.mean().item()))

            pred_idx = int(np.argmin(class_dists))
            y_true.append(true_idx)
            y_pred.append(pred_idx)
            raw_records.append({
                "bearing": bearing,
                "file_idx": file_idx,
                "filename": filename,
                "true_idx": true_idx,
                "pred_idx": pred_idx,
                "true_class": CLASSES[true_idx],
                "pred_class": CLASSES[pred_idx],
                "correct": int(true_idx == pred_idx),
                "dist_Healthy": class_dists[0],
                "dist_Inner_race": class_dists[1],
                "dist_Outer_race": class_dists[2],
                "num_segments": len(seg_list),
            })

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return acc, macro_f1, macro_rec, cm, raw_records, templates_json


def evaluate_baseline_files(
    model: BaselineClassifier,
    eval_segments: List[dict],
    device: torch.device,
) -> Tuple[float, float, float, np.ndarray, List[dict]]:
    """Evaluate BaselineClassifier by averaging softmax probabilities across each query file's segments."""
    model.eval()
    files_map: Dict[Tuple[str, int], List[dict]] = {}
    for item in eval_segments:
        files_map.setdefault((item["bearing"], item["file_idx"]), []).append(item)

    y_true: List[int] = []
    y_pred: List[int] = []
    raw_records: List[dict] = []

    with torch.no_grad():
        for (bearing, file_idx) in sorted(files_map.keys()):
            seg_list = files_map[(bearing, file_idx)]
            true_idx = seg_list[0]["class"]
            filename = seg_list[0]["filename"]

            batch_x = torch.stack(
                [torch.from_numpy(s["map"]).unsqueeze(0).float() for s in seg_list], dim=0
            ).to(device)
            logits = model(batch_x)
            avg_probs = torch.softmax(logits, dim=1).mean(dim=0).cpu().numpy()
            pred_idx = int(np.argmax(avg_probs))

            y_true.append(true_idx)
            y_pred.append(pred_idx)
            raw_records.append({
                "bearing": bearing,
                "file_idx": file_idx,
                "filename": filename,
                "true_idx": true_idx,
                "pred_idx": pred_idx,
                "true_class": CLASSES[true_idx],
                "pred_class": CLASSES[pred_idx],
                "correct": int(true_idx == pred_idx),
                "prob_Healthy": float(avg_probs[0]),
                "prob_Inner_race": float(avg_probs[1]),
                "prob_Outer_race": float(avg_probs[2]),
                "num_segments": len(seg_list),
            })

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return acc, macro_f1, macro_rec, cm, raw_records


def _param_norm(model: nn.Module) -> float:
    return float(sum(p.detach().norm().item() for p in model.parameters()))


def augment_spectrogram(x: torch.Tensor) -> torch.Tensor:
    """Training-only domain randomization: time-roll, smooth frequency-band gain, and slight noise."""
    batch_size = x.shape[0]
    for i in range(batch_size):
        x[i] = torch.roll(x[i], shifts=random.randint(0, x.shape[-1] - 1), dims=-1)
    band_gain = torch.empty((batch_size, 1, 8, 1), device=x.device).uniform_(0.7, 1.3)
    band_gain = torch.nn.functional.interpolate(
        band_gain, size=(x.shape[2], 1), mode="bilinear", align_corners=False
    )
    return x * band_gain + 0.03 * torch.randn_like(x)


def train_siamese_seed(
    seed: int,
    container: BearingDatasetContainer,
    device: torch.device,
    save_path: Path,
    max_epochs: int = 30,
    min_epochs: int = 10,
    patience: int = 6,
    batch_size: int = 32,
    lr: float = 0.001,
    margin: float = 1.4,
    pairs_per_epoch: int = 1920,
) -> Dict:
    print(f"\n--- Training Siamese Network [seed={seed}] ---", flush=True)
    set_seed(seed)

    fixed_refs = get_fixed_val_references(container.get_reference_first_segments())
    fixed_ref_ids = [
        {"bearing": x["bearing"], "file_idx": x["file_idx"], "filename": x["filename"], "class": CLASSES[x["class"]]}
        for x in fixed_refs
    ]

    model = SiameseNetwork(encoder=BearingEncoder(embedding_dim=32)).to(device)
    criterion = ContrastiveLoss(margin=margin).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    init_norm = _param_norm(model)
    num_params = count_parameters(model)
    pair_dataset = BalancedPairDataset(container.fit_segments, pairs_per_epoch=pairs_per_epoch, seed=seed)
    dataloader = DataLoader(pair_dataset, batch_size=batch_size, shuffle=True)

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_macro_f1": [], "val_macro_recall": []}
    best_val_f1 = -1.0
    best_loss_at_best = float("inf")
    best_epoch = -1
    no_improve = 0
    t0 = time.time()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        model.train()
        pair_dataset.generate_pairs()
        epoch_loss = 0.0
        n_batches = 0

        for x1, x2, target in dataloader:
            x1, x2, target = x1.to(device), x2.to(device), target.to(device)
            optimizer.zero_grad()
            e1, e2 = model(x1, x2)
            loss = criterion(e1, e2, target)
            assert torch.isfinite(loss), f"Non-finite Siamese loss at seed={seed}, epoch={epoch}"
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        val_acc, val_f1, val_rec, _, _, _ = evaluate_siamese_files(
            model, fixed_refs, container.val_segments, device
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["val_macro_recall"].append(val_rec)

        is_best = (val_f1 > best_val_f1 + 1e-6) or (
            abs(val_f1 - best_val_f1) <= 1e-6 and avg_loss < best_loss_at_best - 1e-6
        )
        if is_best:
            best_val_f1 = val_f1
            best_loss_at_best = avg_loss
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "seed": seed,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
                "val_macro_recall": val_rec,
                "margin": margin,
                "embedding_dim": 32,
                "norm_mean": container.mean,
                "norm_std": container.std,
                "fixed_val_ref_ids": fixed_ref_ids,
                "num_parameters": num_params,
            }, save_path)
        else:
            no_improve += 1

        tag = " [BEST]" if is_best else ""
        print(
            f"  [Siamese seed={seed}] Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:5.1f}% | Val F1: {val_f1:.4f}{tag}",
            flush=True,
        )

        if epoch >= min_epochs and no_improve >= patience:
            print(f"  Early stopping triggered at epoch {epoch} (patience={patience})", flush=True)
            break

    train_time = float(time.time() - t0)

    # Reload verification
    ckpt = torch.load(save_path, map_location=device)
    reloaded = SiameseNetwork(encoder=BearingEncoder(embedding_dim=32)).to(device)
    reloaded.load_state_dict(ckpt["model_state_dict"])
    final_norm = _param_norm(reloaded)
    re_acc, re_f1, re_rec, _, _, _ = evaluate_siamese_files(
        reloaded, fixed_refs, container.val_segments, device
    )

    weights_changed = abs(final_norm - init_norm) > 1e-6
    loss_decreased = min(history["train_loss"]) < history["train_loss"][0]
    reload_matched = abs(re_f1 - best_val_f1) < 1e-5

    assert weights_changed, "Siamese weights did not change during training"
    assert reload_matched, f"Reload verification failed: {re_f1} vs {best_val_f1}"

    print(
        f"  Checks [Siamese seed={seed}]: weights_changed={weights_changed} "
        f"({init_norm:.2f}->{final_norm:.2f}), loss_decreased={loss_decreased}, "
        f"reload_matched={reload_matched} (F1={re_f1:.4f}), time={train_time:.1f}s",
        flush=True,
    )

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_val_acc": float(ckpt["val_acc"]),
        "best_val_recall": float(ckpt["val_macro_recall"]),
        "training_time_sec": train_time,
        "num_parameters": num_params,
        "checkpoint_size_kb": get_file_size_kb(save_path),
        "checks": {
            "init_weight_norm": init_norm,
            "final_weight_norm": final_norm,
            "weights_changed": weights_changed,
            "loss_decreased": loss_decreased,
            "reload_matched": reload_matched,
        },
        "history": history,
    }


def train_baseline_seed(
    seed: int,
    container: BearingDatasetContainer,
    device: torch.device,
    save_path: Path,
    max_epochs: int = 30,
    min_epochs: int = 10,
    patience: int = 6,
    batch_size: int = 32,
    lr: float = 0.001,
    samples_per_epoch: int = 3840,
) -> Dict:
    print(f"\n--- Training Baseline Classifier [seed={seed}] ---", flush=True)
    set_seed(seed)

    model = BaselineClassifier(encoder=BearingEncoder(embedding_dim=32), num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    init_norm = _param_norm(model)
    num_params = count_parameters(model)
    dataset = BalancedSingleDataset(container.fit_segments, samples_per_epoch=samples_per_epoch, seed=seed)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_macro_f1": [], "val_macro_recall": []}
    best_val_f1 = -1.0
    best_loss_at_best = float("inf")
    best_epoch = -1
    no_improve = 0
    t0 = time.time()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        model.train()
        dataset.generate_epoch_samples()
        epoch_loss = 0.0
        n_batches = 0

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            assert torch.isfinite(loss), f"Non-finite Baseline loss at seed={seed}, epoch={epoch}"
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        val_acc, val_f1, val_rec, _, _ = evaluate_baseline_files(
            model, container.val_segments, device
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["val_macro_recall"].append(val_rec)

        is_best = (val_f1 > best_val_f1 + 1e-6) or (
            abs(val_f1 - best_val_f1) <= 1e-6 and avg_loss < best_loss_at_best - 1e-6
        )
        if is_best:
            best_val_f1 = val_f1
            best_loss_at_best = avg_loss
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "seed": seed,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
                "val_macro_recall": val_rec,
                "num_classes": 3,
                "embedding_dim": 32,
                "norm_mean": container.mean,
                "norm_std": container.std,
                "num_parameters": num_params,
            }, save_path)
        else:
            no_improve += 1

        tag = " [BEST]" if is_best else ""
        print(
            f"  [Baseline seed={seed}] Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:5.1f}% | Val F1: {val_f1:.4f}{tag}",
            flush=True,
        )

        if epoch >= min_epochs and no_improve >= patience:
            print(f"  Early stopping triggered at epoch {epoch} (patience={patience})", flush=True)
            break

    train_time = float(time.time() - t0)

    # Reload verification
    ckpt = torch.load(save_path, map_location=device)
    reloaded = BaselineClassifier(encoder=BearingEncoder(embedding_dim=32), num_classes=3).to(device)
    reloaded.load_state_dict(ckpt["model_state_dict"])
    final_norm = _param_norm(reloaded)
    re_acc, re_f1, re_rec, _, _ = evaluate_baseline_files(
        reloaded, container.val_segments, device
    )

    weights_changed = abs(final_norm - init_norm) > 1e-6
    loss_decreased = min(history["train_loss"]) < history["train_loss"][0]
    reload_matched = abs(re_f1 - best_val_f1) < 1e-5

    assert weights_changed, "Baseline weights did not change during training"
    assert reload_matched, f"Reload verification failed: {re_f1} vs {best_val_f1}"

    print(
        f"  Checks [Baseline seed={seed}]: weights_changed={weights_changed} "
        f"({init_norm:.2f}->{final_norm:.2f}), loss_decreased={loss_decreased}, "
        f"reload_matched={reload_matched} (F1={re_f1:.4f}), time={train_time:.1f}s",
        flush=True,
    )

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_val_acc": float(ckpt["val_acc"]),
        "best_val_recall": float(ckpt["val_macro_recall"]),
        "training_time_sec": train_time,
        "num_parameters": num_params,
        "checkpoint_size_kb": get_file_size_kb(save_path),
        "checks": {
            "init_weight_norm": init_norm,
            "final_weight_norm": final_norm,
            "weights_changed": weights_changed,
            "loss_decreased": loss_decreased,
            "reload_matched": reload_matched,
        },
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Siamese Network and Baseline Classifier")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds to train")
    parser.add_argument("--max-epochs", type=int, default=30, help="Maximum epochs per model")
    parser.add_argument("--min-epochs", type=int, default=10, help="Minimum epochs before early stopping")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience on Val Macro-F1")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate")
    parser.add_argument("--margin", type=float, default=1.0, help="Contrastive loss margin")
    parser.add_argument("--pairs-per-epoch", type=int, default=1920, help="Siamese pairs per epoch (x2 map views)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip seeds whose checkpoints and history exist")
    parser.add_argument("--no-cache", action="store_true", help="Force recomputation of STFT dataset cache")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device} | CPU threads: {torch.get_num_threads()}", flush=True)

    container = BearingDatasetContainer(data_dir=args.data_dir, use_cache=not args.no_cache)
    container.load_and_preprocess()

    models_dir = Path("models")
    results_dir = Path("results")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    equal_budget_samples = args.pairs_per_epoch * 2  # 2 map forward passes per Siamese pair

    for seed in args.seeds:
        siam_ckpt = models_dir / f"siamese_seed{seed}.pth"
        base_ckpt = models_dir / f"baseline_seed{seed}.pth"
        hist_path = results_dir / f"train_history_seed{seed}.json"

        if args.skip_existing and siam_ckpt.exists() and base_ckpt.exists() and hist_path.exists():
            print(f"\nSkipping seed={seed} (checkpoints and history already exist).", flush=True)
            continue

        siam_res = train_siamese_seed(
            seed=seed,
            container=container,
            device=device,
            save_path=siam_ckpt,
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            margin=args.margin,
            pairs_per_epoch=args.pairs_per_epoch,
        )

        base_res = train_baseline_seed(
            seed=seed,
            container=container,
            device=device,
            save_path=base_ckpt,
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            samples_per_epoch=equal_budget_samples,
        )

        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "siamese": siam_res, "baseline": base_res}, f, indent=2)
        print(f"Saved training history for seed={seed} -> {hist_path}", flush=True)


if __name__ == "__main__":
    main()
