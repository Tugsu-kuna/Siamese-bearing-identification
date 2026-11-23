"""
src/train.py
Training routine for Project 2: Siamese Bearing Identification.

Trains:
  1. Siamese Network:
     - Pair-based learning with Contrastive Loss (margin=1.0)
     - Balanced pair generator across training bearings
     - Adam optimizer (lr=0.001), batch size 32, 30 epochs
     - Evaluates at each epoch on held-out validation set using 5 fixed reference files/class
     - Saves checkpoint with best validation macro-F1: models/best_siamese_model.pth
     - Reloads and verifies best model
  2. Baseline Classifier:
     - Same encoder backbone with 3 outputs and Cross-Entropy loss
     - Equal training budget (30 epochs, Adam lr=0.001, batch size 32)
     - Evaluates on validation set and saves best model: models/best_baseline_model.pth
     - Reloads and verifies best model
"""

import os
import sys
import time
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# [NEW] Force unbuffered/line-buffered stdout so real-time logs and progress show immediately
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, recall_score, confusion_matrix

# Adjust path
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.data_pipeline import BearingDatasetContainer, CLASSES, CLASS_TO_IDX, IDX_TO_CLASS
# [OLD] from src.model import BearingEncoder, SiameseNetwork, ContrastiveLoss, BaselineClassifier, count_parameters
# [NEW] Import EncoderClassifier and PrototypeClassificationHead to support training and applying classification head
from src.model import (
    BearingEncoder,
    SiameseNetwork,
    ContrastiveLoss,
    BaselineClassifier,
    EncoderClassifier,
    PrototypeClassificationHead,
    count_parameters
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BalancedPairDataset(Dataset):
    """
    Generates balanced pairs from the fitting segments pool:
      - 50% positive pairs (same class, matching target = 1)
      - 50% negative pairs (different class, non-matching target = 0)
      - Balanced across training bearings (K001, K002, KI01, KI03, KA01, KA03)
      - Reference and held-out files are strictly excluded.
    """
    def __init__(self, fit_segments: List[dict], pairs_per_epoch: int = 5120):
        self.pairs_per_epoch = pairs_per_epoch
        
        # Organize segments by class and by bearing
        self.class_bearing_segs: Dict[int, Dict[str, List[np.ndarray]]] = {0: {}, 1: {}, 2: {}}
        self.class_segs: Dict[int, List[np.ndarray]] = {0: [], 1: [], 2: []}
        
        for item in fit_segments:
            c = item["class"]
            b = item["bearing"]
            m = item["map"]  # (128, 128)
            if b not in self.class_bearing_segs[c]:
                self.class_bearing_segs[c][b] = []
            self.class_bearing_segs[c][b].append(m)
            self.class_segs[c].append(m)

        self.classes = [0, 1, 2]
        self.pairs: List[Tuple[np.ndarray, np.ndarray, int]] = []
        self.generate_pairs()

    def generate_pairs(self):
        """Pre-generate balanced pairs for one epoch."""
        self.pairs = []
        half = self.pairs_per_epoch // 2

        # 1. Positive pairs (target = 1)
        for _ in range(half):
            c = random.choice(self.classes)
            bearings = list(self.class_bearing_segs[c].keys())
            b1 = random.choice(bearings)
            b2 = random.choice(bearings)
            s1 = random.choice(self.class_bearing_segs[c][b1])
            s2 = random.choice(self.class_bearing_segs[c][b2])
            self.pairs.append((s1, s2, 1))

        # 2. Negative pairs (target = 0)
        for _ in range(half):
            c1, c2 = random.sample(self.classes, 2)
            b1 = random.choice(list(self.class_bearing_segs[c1].keys()))
            b2 = random.choice(list(self.class_bearing_segs[c2].keys()))
            s1 = random.choice(self.class_bearing_segs[c1][b1])
            s2 = random.choice(self.class_bearing_segs[c2][b2])
            self.pairs.append((s1, s2, 0))

        random.shuffle(self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        s1, s2, target = self.pairs[idx]
        t1 = torch.from_numpy(s1).unsqueeze(0).float()  # (1, 128, 128)
        t2 = torch.from_numpy(s2).unsqueeze(0).float()  # (1, 128, 128)
        return t1, t2, torch.tensor(target, dtype=torch.float32)


class FittingClassificationDataset(Dataset):
    """Dataset for training baseline classifier on fitting segments."""
    def __init__(self, fit_segments: List[dict]):
        self.items = fit_segments

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        x = torch.from_numpy(item["map"]).unsqueeze(0).float()
        y = torch.tensor(item["class"], dtype=torch.long)
        return x, y


def evaluate_siamese_on_val(
    model: SiameseNetwork,
    fixed_ref_segments: List[dict],
    val_segments: List[dict],
    device: torch.device
) -> Tuple[float, float, float, np.ndarray]:
    """
    Evaluate Siamese network on validation bearings using 5 fixed reference files per class:
      - Compute reference embeddings and class average templates
      - For each validation file, average Euclidean distances across its segments
      - Choose class with minimum average distance
      - Return accuracy, macro-F1, macro-recall, and confusion matrix
    """
    model.eval()

    # 1. Compute class templates from fixed reference files
    ref_by_class: Dict[int, List[torch.Tensor]] = {0: [], 1: [], 2: []}
    with torch.no_grad():
        for item in fixed_ref_segments:
            x = torch.from_numpy(item["map"]).unsqueeze(0).unsqueeze(0).float().to(device)
            emb = model.forward_one(x)
            ref_by_class[item["class"]].append(emb.squeeze(0))

    class_templates: Dict[int, torch.Tensor] = {}
    for c in [0, 1, 2]:
        stacked = torch.stack(ref_by_class[c], dim=0)
        # Average embeddings by class
        centroid = torch.mean(stacked, dim=0)
        class_templates[c] = centroid

    # 2. Group validation segments by file
    val_files: Dict[str, List[dict]] = {}
    for item in val_segments:
        key = f"{item['bearing']}_{item['file_idx']}"
        if key not in val_files:
            val_files[key] = []
        val_files[key].append(item)

    y_true = []
    y_pred = []

    with torch.no_grad():
        for file_key, seg_list in val_files.items():
            true_class = seg_list[0]["class"]
            # Stack all segments in this file
            batch_x = torch.stack([
                torch.from_numpy(s["map"]).unsqueeze(0).float() for s in seg_list
            ], dim=0).to(device)

            embs = model.forward_one(batch_x)  # (N_segs, 32)

            # Compute average distance from segments to each class template
            class_dists = []
            for c in [0, 1, 2]:
                template = class_templates[c].unsqueeze(0)  # (1, 32)
                # Euclidean distance
                dists = torch.norm(embs - template, p=2, dim=1)  # (N_segs,)
                avg_dist = dists.mean().item()
                class_dists.append(avg_dist)

            pred_class = int(np.argmin(class_dists))
            y_true.append(true_class)
            y_pred.append(pred_class)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return acc, macro_f1, macro_rec, cm


def evaluate_baseline_on_val(
    model: BaselineClassifier,
    val_segments: List[dict],
    device: torch.device
) -> Tuple[float, float, float, np.ndarray]:
    """Evaluate baseline classifier on validation files by averaging predicted logits."""
    model.eval()

    val_files: Dict[str, List[dict]] = {}
    for item in val_segments:
        key = f"{item['bearing']}_{item['file_idx']}"
        if key not in val_files:
            val_files[key] = []
        val_files[key].append(item)

    y_true = []
    y_pred = []

    with torch.no_grad():
        for file_key, seg_list in val_files.items():
            true_class = seg_list[0]["class"]
            batch_x = torch.stack([
                torch.from_numpy(s["map"]).unsqueeze(0).float() for s in seg_list
            ], dim=0).to(device)

            logits = model(batch_x)  # (N_segs, 3)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs.mean(dim=0).cpu().numpy()

            pred_class = int(np.argmax(avg_probs))
            y_true.append(true_class)
            y_pred.append(pred_class)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return acc, macro_f1, macro_rec, cm


def train_siamese(
    container: BearingDatasetContainer,
    device: torch.device,
    save_path: Path,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.001,
    margin: float = 1.0,
    pairs_per_epoch: int = 5120
) -> Dict:
    """Train the Siamese Neural Network using Contrastive Loss."""
    print("\n" + "=" * 60)
    print("Training Siamese Network (Twin Architecture)")
    print(f"Device: {device}")
    print(f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={lr}, margin={margin}")
    print("=" * 60)

    # 1. Prepare fixed 5 reference files per class (using first segment, seg_idx == 0)
    # References are files 1 to 5 from training bearings (K001, KI01, KA01)
    ref_first_segments = container.get_reference_first_segments()
    fixed_val_refs = [
        item for item in ref_first_segments
        if item["bearing"] in ["K001", "KI01", "KA01"] and 1 <= item["file_idx"] <= 5
    ]
    print(f"Fixed validation references count: {len(fixed_val_refs)} (Expected: 15, 5/class)")

    # 2. Instantiate model, loss, optimizer
    encoder = BearingEncoder(embedding_dim=32)
    model = SiameseNetwork(encoder=encoder).to(device)
    criterion = ContrastiveLoss(margin=margin).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Initial weights verification
    init_param_norm = sum(p.norm().item() for p in model.parameters())
    print(f"Initial model parameters norm: {init_param_norm:.4f}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    pair_dataset = BalancedPairDataset(container.fit_segments, pairs_per_epoch=pairs_per_epoch)
    dataloader = DataLoader(pair_dataset, batch_size=batch_size, shuffle=True)

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    best_epoch = -1
    start_time = time.time()

    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        pair_dataset.generate_pairs()  # Regenerate balanced pairs for new epoch
        epoch_loss = 0.0
        num_batches = 0

        for x1, x2, target in dataloader:
            x1, x2, target = x1.to(device), x2.to(device), target.to(device)

            optimizer.zero_grad()
            emb1, emb2 = model(x1, x2)
            loss = criterion(emb1, emb2, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches

        # Validation evaluation
        val_acc, val_f1, val_rec, cm = evaluate_siamese_on_val(
            model, fixed_val_refs, container.val_segments, device
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
                "margin": margin,
                "embedding_dim": 32
            }, save_path)

        flag = " [BEST -> Saved]" if is_best else ""
        print(f"Epoch [{epoch:02d}/{epochs:02d}] Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.1f}% | Val Macro-F1: {val_f1:.4f}{flag}")

    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f}s.")
    print(f"Best Validation Macro-F1: {best_val_f1:.4f} at epoch {best_epoch}")

    # Checkpoint Reload Verification
    print("\nVerifying checkpoint reload...")
    checkpoint = torch.load(save_path, map_location=device)
    reload_model = SiameseNetwork(encoder=BearingEncoder(embedding_dim=32)).to(device)
    reload_model.load_state_dict(checkpoint["model_state_dict"])
    re_acc, re_f1, _, _ = evaluate_siamese_on_val(
        reload_model, fixed_val_refs, container.val_segments, device
    )
    print(f"Reload verification: Val Acc: {re_acc*100:.1f}%, Val Macro-F1: {re_f1:.4f} (Matches best: {abs(re_f1 - best_val_f1) < 1e-5})")

    # [OLD]
    # return {
    #     "best_epoch": best_epoch,
    #     "best_val_f1": best_val_f1,
    #     "training_time": training_time,
    #     "history": history
    # }
    # [NEW] Return best_encoder so the classification head can be attached to it
    return {
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "training_time": training_time,
        "history": history,
        "best_encoder": reload_model.encoder
    }


def train_baseline(
    container: BearingDatasetContainer,
    device: torch.device,
    save_path: Path,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.001
) -> Dict:
    """Train the Baseline Classifier under equal budget."""
    print("\n" + "=" * 60)
    print("Training Baseline Classifier (Cross-Entropy)")
    print(f"Device: {device}")
    print(f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={lr}")
    print("=" * 60)

    encoder = BearingEncoder(embedding_dim=32)
    model = BaselineClassifier(encoder=encoder, num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    fit_dataset = FittingClassificationDataset(container.fit_segments)
    dataloader = DataLoader(fit_dataset, batch_size=batch_size, shuffle=True)

    print(f"Fitting segments count: {len(fit_dataset):,}")
    print(f"Baseline trainable parameters: {count_parameters(model):,}")

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    best_epoch = -1
    start_time = time.time()

    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches

        val_acc, val_f1, val_rec, cm = evaluate_baseline_on_val(
            model, container.val_segments, device
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
                "num_classes": 3
            }, save_path)

        flag = " [BEST -> Saved]" if is_best else ""
        print(f"Epoch [{epoch:02d}/{epochs:02d}] Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.1f}% | Val Macro-F1: {val_f1:.4f}{flag}")

    training_time = time.time() - start_time
    print(f"\nBaseline training completed in {training_time:.2f}s.")
    print(f"Best Baseline Validation Macro-F1: {best_val_f1:.4f} at epoch {best_epoch}")

    # Checkpoint Reload Verification
    checkpoint = torch.load(save_path, map_location=device)
    reload_model = BaselineClassifier(encoder=BearingEncoder(embedding_dim=32), num_classes=3).to(device)
    reload_model.load_state_dict(checkpoint["model_state_dict"])
    re_acc, re_f1, _, _ = evaluate_baseline_on_val(reload_model, container.val_segments, device)
    print(f"Baseline reload verification: Val Acc: {re_acc*100:.1f}%, Val Macro-F1: {re_f1:.4f}")

    # [OLD]
    # return {
    #     "best_epoch": best_epoch,
    #     "best_val_f1": best_val_f1,
    #     "training_time": training_time,
    #     "history": history
    # }
    # [NEW] Return best_encoder so the classification head can be attached to it
    return {
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "training_time": training_time,
        "history": history,
        "best_encoder": reload_model.encoder
    }


# [NEW] Helper evaluation function across any split (val or test)
def evaluate_model_on_split(
    model: nn.Module,
    segments: List[dict],
    device: torch.device
) -> Tuple[float, float, float, np.ndarray]:
    """Evaluate classifier on bearing recordings by averaging segment predictions per file."""
    model.eval()
    files: Dict[str, List[dict]] = {}
    for item in segments:
        key = f"{item['bearing']}_{item['file_idx']}"
        if key not in files:
            files[key] = []
        files[key].append(item)

    y_true = []
    y_pred = []

    with torch.no_grad():
        for file_key, seg_list in files.items():
            true_class = seg_list[0]["class"]
            batch_x = torch.stack([
                torch.from_numpy(s["map"]).unsqueeze(0).float() for s in seg_list
            ], dim=0).to(device)

            logits = model(batch_x)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs.mean(dim=0).cpu().numpy()

            pred_class = int(np.argmax(avg_probs))
            y_true.append(true_class)
            y_pred.append(pred_class)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return acc, macro_f1, macro_rec, cm


# [NEW] Helper evaluation for Siamese prototype head across any split
def evaluate_siamese_on_split(
    model: SiameseNetwork,
    fixed_ref_segments: List[dict],
    eval_segments: List[dict],
    device: torch.device
) -> Tuple[float, float, float, np.ndarray]:
    """Evaluate Siamese metric representations using class template matching."""
    return evaluate_siamese_on_val(model, fixed_ref_segments, eval_segments, device)


# [NEW] train_classification_head: Trains linear classification head on top of the pre-trained BearingEncoder
def train_classification_head(
    encoder: BearingEncoder,
    container: BearingDatasetContainer,
    device: torch.device,
    save_path: Path,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.001
) -> Dict:
    """
    Apply a 3-class linear classification head on top of the pre-trained BearingEncoder.
    The encoder weights are frozen so only the classification head learns from the representations.
    Evaluates generalization on held-out validation and test bearings.
    """
    print("\n" + "=" * 60)
    print("Applying and Training Classification Head on Pre-trained Encoder")
    print(f"Device: {device}")
    print(f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={lr}")
    print("=" * 60)

    model = EncoderClassifier(encoder=encoder, num_classes=3, freeze_encoder=True).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    fit_dataset = FittingClassificationDataset(container.fit_segments)
    dataloader = DataLoader(fit_dataset, batch_size=batch_size, shuffle=True)

    print(f"Classification head trainable parameters: {count_parameters(model):,}")

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    best_epoch = -1
    best_cm = None
    start_time = time.time()

    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches

        val_acc, val_f1, val_rec, cm = evaluate_model_on_split(
            model, container.val_segments, device
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_cm = cm
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
                "num_classes": 3
            }, save_path)

        flag = " [BEST -> Saved]" if is_best else ""
        print(f"Epoch [{epoch:02d}/{epochs:02d}] Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.1f}% | Val Macro-F1: {val_f1:.4f}{flag}")

    training_time = time.time() - start_time
    print(f"\nClassification Head training completed in {training_time:.2f}s.")
    print(f"Best Validation Macro-F1: {best_val_f1:.4f} at epoch {best_epoch}")

    # Evaluate on held-out Test Bearings
    checkpoint = torch.load(save_path, map_location=device)
    reload_model = EncoderClassifier(encoder=encoder, num_classes=3, freeze_encoder=True).to(device)
    reload_model.load_state_dict(checkpoint["model_state_dict"])
    test_acc, test_f1, test_rec, test_cm = evaluate_model_on_split(
        reload_model, container.test_segments, device
    )
    print(f"Test Bearings Evaluation: Test Acc: {test_acc*100:.1f}%, Test Macro-F1: {test_f1:.4f}")

    return {
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "val_cm": best_cm.tolist() if best_cm is not None else [],
        "test_acc": test_acc,
        "test_macro_f1": test_f1,
        "test_cm": test_cm.tolist(),
        "training_time": training_time,
        "history": history
    }


# [NEW] Plotting function to generate comparison figures with _diff suffix
def plot_training_and_evaluation_results(
    siamese_res: Dict,
    head_res: Dict,
    baseline_res: Dict,
    val_cms: Dict[str, np.ndarray],
    test_cms: Dict[str, np.ndarray],
    out_dir: Path = Path("figures"),
    suffix: str = "_diff"
):
    """Generate training curve comparison and confusion matrices for classification heads."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training Curves (07_training_curves_diff.png)
    has_history = (
        "history" in siamese_res and bool(siamese_res["history"].get("epoch")) and
        "history" in head_res and bool(head_res["history"].get("epoch")) and
        "history" in baseline_res and bool(baseline_res["history"].get("epoch"))
    )

    if has_history:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        fig.subplots_adjust(wspace=0.25)

        # Subplot A: Siamese Contrastive Loss
        ax1 = axes[0]
        ax1.plot(siamese_res["history"]["epoch"], siamese_res["history"]["train_loss"], "o-", color="#1f77b4", label="Contrastive Loss (margin=1.0)")
        ax1.set_title("Siamese Encoder Metric Learning", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Loss", fontsize=10, fontweight="bold")
        ax1.legend(loc="upper right", framealpha=0.9)
        ax1.grid(True, linestyle="--", alpha=0.5)

        # Subplot B: Classification Head vs Baseline Training Loss
        ax2 = axes[1]
        ax2.plot(head_res["history"]["epoch"], head_res["history"]["train_loss"], "s-", color="#2ca02c", label="Linear Head on Frozen Encoder")
        ax2.plot(baseline_res["history"]["epoch"], baseline_res["history"]["train_loss"], "^--", color="#d95f02", label="End-to-End Baseline")
        ax2.set_title("Classification Cross-Entropy Loss", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
        ax2.legend(loc="upper right", framealpha=0.9)
        ax2.grid(True, linestyle="--", alpha=0.5)

        # Subplot C: Validation Macro-F1 across Epochs
        ax3 = axes[2]
        ax3.plot(siamese_res["history"]["epoch"], siamese_res["history"]["val_macro_f1"], "o-", color="#1f77b4", label="Siamese Prototype Head")
        ax3.plot(head_res["history"]["epoch"], head_res["history"]["val_macro_f1"], "s-", color="#2ca02c", label="Linear Head on Frozen Encoder")
        ax3.plot(baseline_res["history"]["epoch"], baseline_res["history"]["val_macro_f1"], "^--", color="#d95f02", label="End-to-End Baseline")
        ax3.set_title("Held-Out Validation Macro-F1", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Epoch", fontsize=10, fontweight="bold")
        ax3.set_ylabel("Macro-F1 Score", fontsize=10, fontweight="bold")
        ax3.set_ylim(-0.05, 1.05)
        ax3.legend(loc="lower right", framealpha=0.9)
        ax3.grid(True, linestyle="--", alpha=0.5)
    else:
        # Fallback comparison bar chart for resume mode
        fig, ax = plt.subplots(figsize=(10, 5))
        models_labels = ["Siamese Prototype Head", "Linear Head on Encoder", "Baseline Classifier"]
        val_f1s = [
            siamese_res.get("best_val_f1", 0.0),
            head_res.get("best_val_f1", 0.0),
            baseline_res.get("best_val_f1", 0.0)
        ]
        test_f1s = [
            siamese_res.get("test_macro_f1", 0.0),
            head_res.get("test_macro_f1", 0.0),
            baseline_res.get("test_macro_f1", 0.0)
        ]
        x = np.arange(len(models_labels))
        w = 0.35
        ax.bar(x - w/2, val_f1s, width=w, label="Validation (Held-out)", color="#1f77b4")
        ax.bar(x + w/2, test_f1s, width=w, label="Test (Held-out)", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(models_labels, fontsize=10, fontweight="bold")
        ax.set_ylabel("Macro-F1 Score", fontsize=10, fontweight="bold")
        ax.set_title("Cross-Bearing Generalization Across Model Heads", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Training Progress & Validation Metrics Across Learning Paradigms", fontsize=13, fontweight="bold", y=0.98)
    p7 = out_dir / f"07_training_curves{suffix}.png"
    plt.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved training curves -> {p7}")

    # 2. Confusion Matrices (08_classification_head_evaluation_diff.png)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    fig.subplots_adjust(wspace=0.3)

    cm_items = [
        ("Siamese Prototype Head\n(Validation: K003, KI05, KA05)", val_cms["siamese"], "Blues"),
        ("Siamese Prototype Head\n(Test: K004, KI07, KA07)", test_cms["siamese"], "Blues"),
        ("Linear Classification Head\n(Test: K004, KI07, KA07)", test_cms["head"], "Greens"),
        ("Baseline Classifier\n(Test: K004, KI07, KA07)", test_cms["baseline"], "Oranges")
    ]

    for idx, (title, cm, cmap) in enumerate(cm_items):
        ax = axes[idx]
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
        tick_marks = np.arange(len(CLASSES))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(["H", "IR", "OR"], fontsize=9)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(["H", "IR", "OR"], fontsize=9)
        ax.set_xlabel("Predicted Class", fontsize=9, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("True Class", fontsize=9, fontweight="bold")

        # Annotate counts
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=10, fontweight="bold")
        ax.grid(False)

    fig.suptitle("Cross-Bearing Generalization: Confusion Matrices on Held-Out Validation & Test Bearings", fontsize=12, fontweight="bold", y=0.98)
    p8 = out_dir / f"08_classification_head_evaluation{suffix}.png"
    plt.savefig(p8, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved evaluation confusion matrices -> {p8}")


def main():
    parser = argparse.ArgumentParser(description="Siamese Bearing Identification Training Suite")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing train/val/test bearing data")
    parser.add_argument("--siamese-epochs", type=int, default=15, help="Number of epochs for Siamese training")
    parser.add_argument("--head-epochs", type=int, default=15, help="Number of epochs for classification head training")
    parser.add_argument("--baseline-epochs", type=int, default=15, help="Number of epochs for baseline classifier")
    parser.add_argument("--pairs-per-epoch", type=int, default=1536, help="Pairs sampled per epoch for Siamese training")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--margin", type=float, default=1.0, help="Contrastive loss margin")
    parser.add_argument("--diff", action="store_true", default=True, help="Generate figures with _diff suffix")
    # [NEW] Add --resume flag to resume evaluation and figure generation from existing checkpoints
    parser.add_argument("--resume", action="store_true", help="Resume from saved checkpoints in models/ and complete evaluation and figure generation")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution environment device: {device}")

    # [OLD] container = BearingDatasetContainer(raw_dir="data/raw")
    # [NEW] Load preprocessed dataset container with fallback to "data"
    container = BearingDatasetContainer(raw_dir=args.data_dir)
    container.load_and_preprocess()

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    siamese_save_path = models_dir / "best_siamese_model.pth"
    head_save_path = models_dir / "best_encoder_classifier.pth"
    baseline_save_path = models_dir / "best_baseline_model.pth"

    # [NEW] If --resume is specified and checkpoints exist, resume from saved models
    if args.resume and siamese_save_path.exists() and head_save_path.exists() and baseline_save_path.exists():
        print("\n" + "=" * 60)
        print("RESUMING FROM SAVED CHECKPOINTS (Models already trained)")
        print(f"  Siamese Checkpoint: {siamese_save_path}")
        print(f"  Classification Head Checkpoint: {head_save_path}")
        print(f"  Baseline Checkpoint: {baseline_save_path}")
        print("=" * 60)

        ckpt_siamese = torch.load(siamese_save_path, map_location=device)
        ckpt_head = torch.load(head_save_path, map_location=device)
        ckpt_base = torch.load(baseline_save_path, map_location=device)

        ref_first_segments = container.get_reference_first_segments()
        fixed_val_refs = [
            item for item in ref_first_segments
            if item["bearing"] in ["K001", "KI01", "KA01"] and 1 <= item["file_idx"] <= 5
        ]

        # Evaluate Siamese Prototype Head
        siamese_eval_model = SiameseNetwork(encoder=BearingEncoder(embedding_dim=32)).to(device)
        siamese_eval_model.load_state_dict(ckpt_siamese["model_state_dict"])
        s_val_acc, s_val_f1, _, s_val_cm = evaluate_siamese_on_val(
            siamese_eval_model, fixed_val_refs, container.val_segments, device
        )
        s_test_acc, s_test_f1, _, s_test_cm = evaluate_siamese_on_val(
            siamese_eval_model, fixed_val_refs, container.test_segments, device
        )
        print(f"Siamese Prototype Head -> Val Acc: {s_val_acc*100:.1f}%, Val F1: {s_val_f1:.4f} | Test Acc: {s_test_acc*100:.1f}%, Test F1: {s_test_f1:.4f}")

        # Evaluate Linear Classification Head
        head_eval_model = EncoderClassifier(encoder=siamese_eval_model.encoder, num_classes=3, freeze_encoder=True).to(device)
        head_eval_model.load_state_dict(ckpt_head["model_state_dict"])
        h_val_acc, h_val_f1, _, h_val_cm = evaluate_model_on_split(
            head_eval_model, container.val_segments, device
        )
        h_test_acc, h_test_f1, _, h_test_cm = evaluate_model_on_split(
            head_eval_model, container.test_segments, device
        )
        print(f"Linear Classification Head -> Val Acc: {h_val_acc*100:.1f}%, Val F1: {h_val_f1:.4f} | Test Acc: {h_test_acc*100:.1f}%, Test F1: {h_test_f1:.4f}")

        # Evaluate Baseline Classifier
        base_eval_model = BaselineClassifier(encoder=BearingEncoder(embedding_dim=32), num_classes=3).to(device)
        base_eval_model.load_state_dict(ckpt_base["model_state_dict"])
        b_val_acc, b_val_f1, _, b_val_cm = evaluate_baseline_on_val(
            base_eval_model, container.val_segments, device
        )
        b_test_acc, b_test_f1, _, b_test_cm = evaluate_baseline_on_val(
            base_eval_model, container.test_segments, device
        )
        print(f"Baseline Classifier -> Val Acc: {b_val_acc*100:.1f}%, Val F1: {b_val_f1:.4f} | Test Acc: {b_test_acc*100:.1f}%, Test F1: {b_test_f1:.4f}")

        val_cms = {"siamese": s_val_cm, "head": h_val_cm, "baseline": b_val_cm}
        test_cms = {"siamese": s_test_cm, "head": h_test_cm, "baseline": b_test_cm}
        suffix = "_diff" if args.diff else ""

        siamese_res = {"best_val_f1": s_val_f1, "test_macro_f1": s_test_f1, "best_epoch": ckpt_siamese.get("epoch", 1)}
        head_res = {"best_val_f1": h_val_f1, "test_macro_f1": h_test_f1, "best_epoch": ckpt_head.get("epoch", 1)}
        baseline_res = {"best_val_f1": b_val_f1, "test_macro_f1": b_test_f1, "best_epoch": ckpt_base.get("epoch", 1)}

        plot_training_and_evaluation_results(
            siamese_res=siamese_res,
            head_res=head_res,
            baseline_res=baseline_res,
            val_cms=val_cms,
            test_cms=test_cms,
            out_dir=Path("figures"),
            suffix=suffix
        )

        results_dir = Path("results")
        results_dir.mkdir(parents=True, exist_ok=True)
        summary_data = {
            "siamese_prototype_head": {
                "val_acc": s_val_acc,
                "val_macro_f1": s_val_f1,
                "test_acc": s_test_acc,
                "test_macro_f1": s_test_f1,
                "best_epoch": ckpt_siamese.get("epoch", 1)
            },
            "encoder_linear_head": {
                "val_acc": h_val_acc,
                "val_macro_f1": h_val_f1,
                "test_acc": h_test_acc,
                "test_macro_f1": h_test_f1,
                "best_epoch": ckpt_head.get("epoch", 1)
            },
            "baseline_classifier": {
                "val_acc": b_val_acc,
                "val_macro_f1": b_val_f1,
                "test_acc": b_test_acc,
                "test_macro_f1": b_test_f1,
                "best_epoch": ckpt_base.get("epoch", 1)
            }
        }
        with open(results_dir / "training_summary.json", "w") as f:
            json.dump(summary_data, f, indent=2)

        print("\n" + "=" * 60)
        print("EVALUATION & DIFF FIGURES GENERATED SUCCESSFULLY FROM RESUME!")
        print(f"Results summary saved to {results_dir / 'training_summary.json'}")
        print("=" * 60)
        return

    # [OLD]
    # siamese_res = train_siamese(
    #     container=container,
    #     device=device,
    #     save_path=siamese_save_path,
    #     epochs=30,
    #     batch_size=32,
    #     lr=0.001,
    #     margin=1.0,
    #     pairs_per_epoch=5120
    # )

    # Step 1: Train the Siamese Encoder
    siamese_res = train_siamese(
        container=container,
        device=device,
        save_path=siamese_save_path,
        epochs=args.siamese_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        margin=args.margin,
        pairs_per_epoch=args.pairs_per_epoch
    )

    trained_encoder = siamese_res["best_encoder"]

    # Step 2: Apply and train the Linear Classification Head on top of the trained encoder
    head_res = train_classification_head(
        encoder=trained_encoder,
        container=container,
        device=device,
        save_path=head_save_path,
        epochs=args.head_epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

    # Step 3: Evaluate Siamese Few-Shot Prototype Head on Test Bearings
    ref_first_segments = container.get_reference_first_segments()
    fixed_val_refs = [
        item for item in ref_first_segments
        if item["bearing"] in ["K001", "KI01", "KA01"] and 1 <= item["file_idx"] <= 5
    ]
    checkpoint_siamese = torch.load(siamese_save_path, map_location=device)
    siamese_eval_model = SiameseNetwork(encoder=BearingEncoder(embedding_dim=32)).to(device)
    siamese_eval_model.load_state_dict(checkpoint_siamese["model_state_dict"])

    siamese_val_acc, siamese_val_f1, _, siamese_val_cm = evaluate_siamese_on_val(
        siamese_eval_model, fixed_val_refs, container.val_segments, device
    )
    siamese_test_acc, siamese_test_f1, _, siamese_test_cm = evaluate_siamese_on_val(
        siamese_eval_model, fixed_val_refs, container.test_segments, device
    )
    print(f"\nSiamese Prototype Head on Test Bearings: Acc: {siamese_test_acc*100:.1f}%, Macro-F1: {siamese_test_f1:.4f}")

    # Step 4: Train Baseline Classifier for benchmark comparison
    # [OLD]
    # baseline_res = train_baseline(
    #     container=container,
    #     device=device,
    #     save_path=baseline_save_path,
    #     epochs=30,
    #     batch_size=32,
    #     lr=0.001
    # )
    baseline_res = train_baseline(
        container=container,
        device=device,
        save_path=baseline_save_path,
        epochs=args.baseline_epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

    # Evaluate Baseline on Test Bearings
    checkpoint_base = torch.load(baseline_save_path, map_location=device)
    base_eval_model = BaselineClassifier(encoder=BearingEncoder(embedding_dim=32), num_classes=3).to(device)
    base_eval_model.load_state_dict(checkpoint_base["model_state_dict"])
    base_val_acc, base_val_f1, _, base_val_cm = evaluate_baseline_on_val(
        base_eval_model, container.val_segments, device
    )
    base_test_acc, base_test_f1, _, base_test_cm = evaluate_baseline_on_val(
        base_eval_model, container.test_segments, device
    )
    print(f"Baseline Classifier on Test Bearings: Acc: {base_test_acc*100:.1f}%, Macro-F1: {base_test_f1:.4f}")

    # Step 5: Generate Comparison Figures with _diff suffix
    val_cms = {
        "siamese": siamese_val_cm,
        "head": np.array(head_res["val_cm"]),
        "baseline": base_val_cm
    }
    test_cms = {
        "siamese": siamese_test_cm,
        "head": np.array(head_res["test_cm"]),
        "baseline": base_test_cm
    }
    suffix = "_diff" if args.diff else ""
    plot_training_and_evaluation_results(
        siamese_res=siamese_res,
        head_res=head_res,
        baseline_res=baseline_res,
        val_cms=val_cms,
        test_cms=test_cms,
        out_dir=Path("figures"),
        suffix=suffix
    )

    # Step 6: Save results summary
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "siamese_prototype_head": {
            "val_acc": siamese_val_acc,
            "val_macro_f1": siamese_val_f1,
            "test_acc": siamese_test_acc,
            "test_macro_f1": siamese_test_f1,
            "training_time": siamese_res["training_time"],
            "best_epoch": siamese_res["best_epoch"]
        },
        "encoder_linear_head": {
            "val_macro_f1": head_res["best_val_f1"],
            "test_acc": head_res["test_acc"],
            "test_macro_f1": head_res["test_macro_f1"],
            "training_time": head_res["training_time"],
            "best_epoch": head_res["best_epoch"]
        },
        "baseline_classifier": {
            "val_acc": base_val_acc,
            "val_macro_f1": base_val_f1,
            "test_acc": base_test_acc,
            "test_macro_f1": base_test_f1,
            "training_time": baseline_res["training_time"],
            "best_epoch": baseline_res["best_epoch"]
        }
    }
    with open(results_dir / "training_summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    print("\n" + "=" * 60)
    print("ALL TRAINING, HEAD EVALUATION & DIFF FIGURES COMPLETE!")
    print(f"Results summary saved to {results_dir / 'training_summary.json'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
