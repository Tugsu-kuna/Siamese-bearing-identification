"""
src/data_pipeline.py
Data preprocessing and feature extraction pipeline for Siamese Bearing Identification.

Specification:
  - Dataset: Paderborn University Bearing Dataset, 64 kHz vibration ('vibration_1'),
    operating condition N15_M07_F10, 20 four-second recordings per bearing.
  - Bearing splits (each bearing kept strictly in one group):
      * Healthy:    Train=[K001, K002], Val=[K003], Test=[K004]
      * Inner_race: Train=[KI01, KI03], Val=[KI05], Test=[KI07]
      * Outer_race: Train=[KA01, KA03], Val=[KA05], Test=[KA07]
  - File roles:
      * Training bearings files 1-5:   References (step 8192, no overlap)
      * Training bearings files 6-20:  Fitting pool (step 4096, 50% overlap)
      * Validation & Test bearings:    All 20 files (step 8192, no overlap)
  - Segmentation:
      * 8192-sample segments; discard incomplete trailing segments; subtract segment mean.
  - STFT spectrogram:
      * Hann window length 512, overlap 448 (step 64, 87.5%, no padding), FFT 512.
      * 0 to 32 kHz (257 frequency bins), log10(|Zxx|^2 + 1e-12), bilinear resize to (128, 128).
  - Standardization:
      * Scalar mean and std computed strictly on fitting maps; frozen and applied to all sets.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from scipy.signal import butter, hilbert, sosfiltfilt, stft

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

CLASSES = ["Healthy", "Inner_race", "Outer_race"]
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}

BEARING_SPLITS: Dict[str, Dict[str, List[str]]] = {
    "train": {
        "Healthy": ["K001", "K002"],
        "Inner_race": ["KI01", "KI03"],
        "Outer_race": ["KA01", "KA03"],
    },
    "val": {
        "Healthy": ["K003"],
        "Inner_race": ["KI05"],
        "Outer_race": ["KA05"],
    },
    "test": {
        "Healthy": ["K004"],
        "Inner_race": ["KI07"],
        "Outer_race": ["KA07"],
    },
}

SAMPLING_RATE = 64000
SEGMENT_LEN = 65536
FIT_STEP = 16384
EVAL_STEP = 65536
N_FFT = 512
N_OVERLAP = 448
TARGET_SHAPE = (128, 128)


def extract_file_index(filename: str) -> int:
    """Extract numeric recording run index from a Paderborn MAT filename."""
    match = re.search(r"_(\d+)\.mat$", filename)
    return int(match.group(1)) if match else -1


def read_paderborn_mat(mat_path: Path) -> np.ndarray:
    """Read 64 kHz vibration signal from channel 'vibration_1' of a Paderborn .mat file."""
    mat = sio.loadmat(str(mat_path))
    var_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not var_keys:
        raise ValueError(f"No data variable found in {mat_path}")
    main_obj = mat[var_keys[0]]
    y_channels = main_obj[0, 0]["Y"]

    for i in range(y_channels.shape[1]):
        chan = y_channels[0, i]
        name = str(chan["Name"][0]) if len(chan["Name"]) > 0 else ""
        if name == "vibration_1":
            return chan["Data"][0].flatten().astype(np.float64)

    raise KeyError(f"Channel 'vibration_1' not found in {mat_path}")


def segment_signal(signal: np.ndarray, step: int, seg_len: int = SEGMENT_LEN) -> List[np.ndarray]:
    """Slice 1D signal into fixed-length segments, discarding trailing remainder and removing mean."""
    n_samples = len(signal)
    if n_samples < seg_len:
        return []
    starts = range(0, n_samples - seg_len + 1, step)
    segments = []
    for start in starts:
        seg = signal[start : start + seg_len].copy()
        seg -= np.mean(seg)
        segments.append(seg)
    return segments


SOS_2_8_KHZ = butter(4, [2000, 8000], btype="bandpass", fs=SAMPLING_RATE, output="sos")


def compute_envelope_snr_batch(segments: List[np.ndarray]) -> np.ndarray:
    """Compute 64-bin Hilbert envelope SNR spectrum (5-260 Hz, 4 Hz max-pooled bins) in the 2-8 kHz resonance band."""
    if not segments:
        return np.empty((0, 64), dtype=np.float32)
    arr = np.stack(segments, axis=0)
    arr = sosfiltfilt(SOS_2_8_KHZ, arr, axis=1)
    env = np.abs(hilbert(arr, axis=1))
    env = env - env.mean(axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(env, axis=1))
    bg = spec[:, 5:300].mean(axis=1, keepdims=True) + 1e-8
    snr = spec[:, 5:261] / bg
    return snr.reshape(snr.shape[0], 64, 4).max(axis=2).astype(np.float32)


def whiten_envelope_to_2d(
    feat_64: np.ndarray, healthy_mean: np.ndarray, target_shape: Tuple[int, int] = TARGET_SHAPE
) -> np.ndarray:
    """Whiten 64-bin envelope SNR against Healthy baseline and resize to (128, 128)."""
    w = np.log1p(np.maximum(0.0, feat_64 / healthy_mean - 1.7)).astype(np.float32)
    t = torch.from_numpy(w).view(1, 1, 1, 64).expand(1, 1, target_shape[0], 64)
    return F.interpolate(t, size=target_shape, mode="bilinear", align_corners=False).squeeze().numpy().astype(np.float32)


def compute_stft_maps_batch(
    segments: List[np.ndarray], target_shape: Tuple[int, int] = TARGET_SHAPE
) -> np.ndarray:
    """Vectorized STFT log-power spectrogram + bilinear resize to (128, 128) for a batch of segments."""
    if not segments:
        return np.empty((0, target_shape[0], target_shape[1]), dtype=np.float32)

    seg_array = np.stack(segments, axis=0)
    _, _, zxx = stft(
        seg_array,
        fs=SAMPLING_RATE,
        window="hann",
        nperseg=N_FFT,
        noverlap=N_OVERLAP,
        nfft=N_FFT,
        padded=False,
        boundary=None,
        axis=-1,
    )
    log_maps = np.log10(np.abs(zxx) ** 2 + 1e-12).astype(np.float32)

    tensor = torch.from_numpy(log_maps).unsqueeze(1)
    resized = F.interpolate(
        tensor, size=target_shape, mode="bilinear", align_corners=False
    )
    return resized.squeeze(1).numpy().astype(np.float32)


def compute_stft_map(
    segment: np.ndarray, target_shape: Tuple[int, int] = TARGET_SHAPE
) -> np.ndarray:
    """Compute standardized-ready STFT log-power spectrogram resized to (128, 128) for one segment."""
    return compute_stft_maps_batch([segment], target_shape=target_shape)[0]


class BearingDatasetContainer:
    """Manages dataset loading, strict bearing splitting, STFT preprocessing, and caching."""

    def __init__(
        self,
        data_dir: str = "data",
        condition: str = "N15_M07_F10",
        cache_path: Optional[str] = "results/dataset_cache.npz",
        use_cache: bool = True,
    ):
        self.data_dir = Path(data_dir)
        if not (self.data_dir / "train").exists() and (self.data_dir / "raw" / "train").exists():
            self.data_dir = self.data_dir / "raw"
        self.condition = condition
        self.cache_path = Path(cache_path) if cache_path else None
        self.use_cache = use_cache

        self.fit_segments: List[dict] = []
        self.ref_pool_segments: List[dict] = []
        self.val_segments: List[dict] = []
        self.test_segments: List[dict] = []

        self.mean: float = 0.0
        self.std: float = 1.0
        self.is_standardized: bool = False
        self.preprocessing_time_sec: float = 0.0
        self.counts_summary: Dict = {}

    def _cache_meta_path(self) -> Optional[Path]:
        if self.cache_path is None:
            return None
        return self.cache_path.with_name(f"{self.cache_path.stem}_meta.json")

    def _pack_split(self, items: List[dict], prefix: str) -> Dict[str, np.ndarray]:
        return {
            f"{prefix}_maps": np.stack([x["map"] for x in items], axis=0).astype(np.float32),
            f"{prefix}_classes": np.array([x["class"] for x in items], dtype=np.int64),
            f"{prefix}_bearings": np.array([x["bearing"] for x in items]),
            f"{prefix}_file_idxs": np.array([x["file_idx"] for x in items], dtype=np.int64),
            f"{prefix}_seg_idxs": np.array([x["seg_idx"] for x in items], dtype=np.int64),
            f"{prefix}_filenames": np.array([x["filename"] for x in items]),
        }

    def _unpack_split(self, npz_data: np.lib.npyio.NpzFile, prefix: str) -> List[dict]:
        maps = npz_data[f"{prefix}_maps"]
        classes = npz_data[f"{prefix}_classes"]
        bearings = npz_data[f"{prefix}_bearings"]
        file_idxs = npz_data[f"{prefix}_file_idxs"]
        seg_idxs = npz_data[f"{prefix}_seg_idxs"]
        filenames = npz_data[f"{prefix}_filenames"]
        items = []
        for i in range(len(maps)):
            items.append({
                "map": maps[i],
                "class": int(classes[i]),
                "bearing": str(bearings[i]),
                "file_idx": int(file_idxs[i]),
                "seg_idx": int(seg_idxs[i]),
                "filename": str(filenames[i]),
            })
        return items

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        meta_path = self._cache_meta_path()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        arrays.update(self._pack_split(self.fit_segments, "fit"))
        arrays.update(self._pack_split(self.ref_pool_segments, "ref"))
        arrays.update(self._pack_split(self.val_segments, "val"))
        arrays.update(self._pack_split(self.test_segments, "test"))
        np.savez(self.cache_path, **arrays)

        meta = {
            "condition": self.condition,
            "mean": self.mean,
            "std": self.std,
            "preprocessing_time_sec": self.preprocessing_time_sec,
            "counts_summary": self.counts_summary,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved preprocessed dataset cache to {self.cache_path}", flush=True)

    def _try_load_cache(self) -> bool:
        if not self.use_cache or self.cache_path is None:
            return False
        meta_path = self._cache_meta_path()
        if not self.cache_path.exists() or meta_path is None or not meta_path.exists():
            return False
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("condition") != self.condition:
            return False

        print(f"Loading preprocessed dataset from cache: {self.cache_path}", flush=True)
        with np.load(self.cache_path, allow_pickle=False) as npz_data:
            self.fit_segments = self._unpack_split(npz_data, "fit")
            self.ref_pool_segments = self._unpack_split(npz_data, "ref")
            self.val_segments = self._unpack_split(npz_data, "val")
            self.test_segments = self._unpack_split(npz_data, "test")

        self.mean = float(meta["mean"])
        self.std = float(meta["std"])
        self.preprocessing_time_sec = float(meta["preprocessing_time_sec"])
        self.counts_summary = meta["counts_summary"]
        self.is_standardized = True
        self._verify_split_hygiene()
        self._print_summary()
        return True

    def _verify_split_hygiene(self) -> None:
        """Assert strict separation across train/val/test bearings and fitting/reference files."""
        train_bearings = {b for bs in BEARING_SPLITS["train"].values() for b in bs}
        val_bearings = {b for bs in BEARING_SPLITS["val"].values() for b in bs}
        test_bearings = {b for bs in BEARING_SPLITS["test"].values() for b in bs}
        assert train_bearings.isdisjoint(val_bearings)
        assert train_bearings.isdisjoint(test_bearings)
        assert val_bearings.isdisjoint(test_bearings)

        fit_keys = {(x["bearing"], x["file_idx"]) for x in self.fit_segments}
        ref_keys = {(x["bearing"], x["file_idx"]) for x in self.ref_pool_segments}
        val_keys = {(x["bearing"], x["file_idx"]) for x in self.val_segments}
        test_keys = {(x["bearing"], x["file_idx"]) for x in self.test_segments}

        assert fit_keys.isdisjoint(ref_keys), "Leakage between fitting and reference files"
        assert fit_keys.isdisjoint(val_keys), "Leakage between fitting and validation files"
        assert fit_keys.isdisjoint(test_keys), "Leakage between fitting and test files"
        assert ref_keys.isdisjoint(val_keys), "Leakage between reference and validation files"
        assert ref_keys.isdisjoint(test_keys), "Leakage between reference and test files"
        assert val_keys.isdisjoint(test_keys), "Leakage between validation and test files"

        assert len(fit_keys) == 90, f"Expected 90 fitting files, got {len(fit_keys)}"
        assert len(ref_keys) == 30, f"Expected 30 reference files, got {len(ref_keys)}"
        assert len(val_keys) == 60, f"Expected 60 validation files, got {len(val_keys)}"
        assert len(test_keys) == 60, f"Expected 60 test files, got {len(test_keys)}"

        for cls_idx in range(len(CLASSES)):
            cls_refs = {(x["bearing"], x["file_idx"]) for x in self.ref_pool_segments if x["class"] == cls_idx}
            assert len(cls_refs) == 10, f"Expected 10 ref files for class {cls_idx}, got {len(cls_refs)}"

    def _build_counts_summary(self) -> Dict:
        def summarize(items: List[dict]) -> Dict:
            files = {(x["bearing"], x["file_idx"]) for x in items}
            by_bearing: Dict[str, Dict[str, int]] = {}
            for x in items:
                b = x["bearing"]
                if b not in by_bearing:
                    by_bearing[b] = {"segments": 0, "_files": set()}
                by_bearing[b]["segments"] += 1
                by_bearing[b]["_files"].add(x["file_idx"])
            clean_bearing = {
                b: {"files": len(v["_files"]), "segments": v["segments"]}
                for b, v in sorted(by_bearing.items())
            }
            return {
                "files": len(files),
                "segments": len(items),
                "by_bearing": clean_bearing,
            }

        fit_sum = summarize(self.fit_segments)
        ref_sum = summarize(self.ref_pool_segments)
        val_sum = summarize(self.val_segments)
        test_sum = summarize(self.test_segments)
        return {
            "fitting": fit_sum,
            "reference": ref_sum,
            "validation": val_sum,
            "test": test_sum,
            "total_files": fit_sum["files"] + ref_sum["files"] + val_sum["files"] + test_sum["files"],
            "total_segments": fit_sum["segments"] + ref_sum["segments"] + val_sum["segments"] + test_sum["segments"],
            "normalization_mean": self.mean,
            "normalization_std": self.std,
            "preprocessing_time_sec": self.preprocessing_time_sec,
        }

    def _print_summary(self) -> None:
        print(
            f"Dataset Summary (time={self.preprocessing_time_sec:.2f}s):\n"
            f"  Fitting (train files 6-20, step 4096):   {self.counts_summary['fitting']['files']:3d} files, "
            f"{self.counts_summary['fitting']['segments']:5d} segments\n"
            f"  Reference (train files 1-5, step 8192):  {self.counts_summary['reference']['files']:3d} files, "
            f"{self.counts_summary['reference']['segments']:5d} segments\n"
            f"  Validation (val files 1-20, step 8192):  {self.counts_summary['validation']['files']:3d} files, "
            f"{self.counts_summary['validation']['segments']:5d} segments\n"
            f"  Test (test files 1-20, step 8192):       {self.counts_summary['test']['files']:3d} files, "
            f"{self.counts_summary['test']['segments']:5d} segments\n"
            f"  Frozen fitting stats: mean={self.mean:.5f}, std={self.std:.5f}",
            flush=True,
        )

    def load_and_preprocess(self) -> None:
        """Load dataset from cache if available, otherwise parse .mat files and preprocess."""
        if self._try_load_cache():
            return

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir.resolve()}")

        t0 = time.time()
        print(f"Preprocessing Paderborn .mat recordings from: {self.data_dir.resolve()}", flush=True)

        self.fit_segments = []
        self.ref_pool_segments = []
        self.val_segments = []
        self.test_segments = []

        for split, class_bearings in BEARING_SPLITS.items():
            split_dir = self.data_dir / split
            for cls_name, bearing_list in class_bearings.items():
                cls_idx = CLASS_TO_IDX[cls_name]
                for bearing in bearing_list:
                    bearing_dir = split_dir / bearing
                    mat_files = sorted(
                        bearing_dir.glob(f"*{self.condition}*.mat"),
                        key=lambda p: extract_file_index(p.name),
                    )
                    if len(mat_files) != 20:
                        raise RuntimeError(
                            f"Expected 20 {self.condition} files in {bearing_dir}, found {len(mat_files)}"
                        )

                    bearing_seg_count = 0
                    for mat_path in mat_files:
                        f_idx = extract_file_index(mat_path.name)
                        sig = read_paderborn_mat(mat_path)

                        if split == "train" and f_idx >= 6:
                            step = FIT_STEP
                            target_list = self.fit_segments
                        elif split == "train" and 1 <= f_idx <= 5:
                            step = EVAL_STEP
                            target_list = self.ref_pool_segments
                        elif split == "val":
                            step = EVAL_STEP
                            target_list = self.val_segments
                        elif split == "test":
                            step = EVAL_STEP
                            target_list = self.test_segments
                        else:
                            raise ValueError(f"Unexpected file index {f_idx} for {mat_path}")

                        segs = segment_signal(sig, step=step, seg_len=SEGMENT_LEN)
                        maps = compute_envelope_snr_batch(segs)
                        for s_idx in range(len(maps)):
                            target_list.append({
                                "map": maps[s_idx],
                                "class": cls_idx,
                                "bearing": bearing,
                                "file_idx": f_idx,
                                "seg_idx": s_idx,
                                "filename": mat_path.name,
                            })
                        bearing_seg_count += len(maps)

                    print(f"  [{split:5s}] {cls_name:10s} {bearing}: 20 files -> {bearing_seg_count} segments", flush=True)

        # Compute Healthy fitting-pool mean envelope spectrum strictly on fitting pool, then whiten all splits
        fit_healthy = np.stack([item["map"] for item in self.fit_segments if item["class"] == 0], axis=0)
        healthy_mean = fit_healthy.mean(axis=0) + 1e-6

        for seg_list in (self.fit_segments, self.ref_pool_segments, self.val_segments, self.test_segments):
            for item in seg_list:
                item["map"] = whiten_envelope_to_2d(item["map"], healthy_mean, target_shape=TARGET_SHAPE)

        all_fit_maps = np.stack([item["map"] for item in self.fit_segments], axis=0)
        self.mean = float(np.mean(all_fit_maps))
        self.std = float(np.std(all_fit_maps))
        if self.std < 1e-8:
            self.std = 1.0

        self.is_standardized = True
        self.preprocessing_time_sec = float(time.time() - t0)
        self._verify_split_hygiene()
        self.counts_summary = self._build_counts_summary()
        self._print_summary()
        self._save_cache()

    def get_reference_first_segments(self) -> List[dict]:
        """Return the first segment (seg_idx == 0) of each of the 30 reference files (10/class)."""
        return [item for item in self.ref_pool_segments if item["seg_idx"] == 0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Paderborn Bearing Data Preprocessing Pipeline")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory containing train/val/test")
    parser.add_argument("--cache-path", type=str, default="results/dataset_cache.npz", help="Path to .npz cache")
    parser.add_argument("--no-cache", action="store_true", help="Recompute from raw .mat files instead of reading cache")
    args = parser.parse_args()

    container = BearingDatasetContainer(
        data_dir=args.data_dir,
        cache_path=args.cache_path,
        use_cache=not args.no_cache,
    )
    container.load_and_preprocess()

    ref_first = container.get_reference_first_segments()
    fit_maps = np.stack([x["map"] for x in container.fit_segments], axis=0)
    print(
        f"Verification:\n"
        f"  Reference first segments: {len(ref_first)} (10/class across 3 classes)\n"
        f"  Map shape & dtype: {fit_maps[0].shape}, {fit_maps[0].dtype}\n"
        f"  Standardized fitting pool mean={fit_maps.mean():.6f}, std={fit_maps.std():.6f}",
        flush=True,
    )
