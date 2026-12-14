# Siamese Bearing Fault Identification

Few-shot bearing fault identification using Siamese Neural Networks on the **Paderborn University Bearing Dataset** (`N15_M07_F10`, 64 kHz vibration).

---

## 1. Project Objective & Specification

The objective of this project is to classify known bearing health states (**Healthy**, **Inner_race**, **Outer_race**) on unseen physical bearings using a limited number of labeled reference recordings (1, 5, or 10 reference files per class) via metric learning.

### 1.1 Dataset & Bearing Partitioning
The 240 required `.mat` files are downloaded automatically on first run via [`download_data.py`](download_data.py) from the Zenodo Paderborn mirror into `data/raw/{train,val,test}/{bearing}` (requires `7z` or `unrar`):
* **Operating Condition**: `N15_M07_F10` (1,500 rpm rotational speed, 0.7 Nm load torque, 1,000 N radial force)
* **Channel & Sampling**: `vibration_1` at **64 kHz**, 20 four-second recordings per bearing (~256,000 samples/file)
* **Total Files Used**: **240** `.mat` recordings (`N15_M07_F10` across 12 bearings, 20 files each)

Each bearing is kept strictly in a single split to prevent data leakage across physical units:

| Class | Training Pool (Files 1–5: Ref, 6–20: Fit) | Validation (All 20 Files) | Test (All 20 Files) |
| :--- | :--- | :--- | :--- |
| **Healthy** | `K001`, `K002` | `K003` | `K004` |
| **Inner_race** | `KI01`, `KI03` | `KI05` | `KI07` |
| **Outer_race** | `KA01`, `KA03` | `KA05` | `KA07` |

### 1.2 Signal Preprocessing & Envelope Pipeline
Implemented in [`src/data_pipeline.py`](src/data_pipeline.py):
1. **Segmentation**: Fixed **65,536-sample** windows (~1.024 s, `df ≈ 0.98 Hz`) so bearing fault modulation frequencies (`25 Hz` shaft, `76.25 Hz` BPFO, `123.75 Hz` BPFI) are sharply resolved. Incomplete trailing segments are discarded and the per-segment mean is subtracted.
   * **Fitting Pool** (train bearings, files 6–20): step **16,384** (75% overlap) $\rightarrow$ **90 files, 1,086 segments**.
   * **Reference Pool** (train bearings, files 1–5): step **65,536** (no overlap) $\rightarrow$ **30 files, 93 segments** (only the first segment `seg_idx == 0` of each reference file is used at evaluation, yielding 10 reference items/class).
   * **Validation Pool** (val bearings, files 1–20): step **65,536** $\rightarrow$ **60 files, 181 segments**.
   * **Test Pool** (test bearings, files 1–20): step **65,536** $\rightarrow$ **60 files, 182 segments**.
   * **Total Extracted**: **240 files, 1,542 segments**.
2. **2–8 kHz Bandpass Hilbert Envelope & Healthy Whitening**: Each segment is bandpass-filtered (`2–8 kHz`, 4th-order Butterworth `sosfiltfilt`) to isolate bearing impact resonances, Hilbert-envelope transformed, and FFT-transformed (`5–260 Hz` SNR normalized by `5–300 Hz` mean, max-pooled into 64 `4 Hz` bins). Maps are whitened strictly against the fitting-pool `Healthy` mean spectrum (`log1p(max(0, snr / healthy_mean - 1.7))`) and bilinearly resized to $(128 \times 128)$.
3. **Frozen Statistics**: The `Healthy` whitening baseline (plus fitting-pool scalar $\mu = 0.06471$, $\sigma = 0.25573$) is computed **strictly on the fitting pool**, then frozen and applied to all splits. Reference, validation, and test files never enter training pairs.

### 1.3 Model Architectures & Training Protocol
Implemented in [`src/model.py`](src/model.py) and [`src/train.py`](src/train.py):
* **Encoder (`BearingEncoder`)**: Three $3\times 3$ convolutional blocks (`1 -> 16 -> 32 -> 64` channels, `BatchNorm2d`, `ReLU`, `MaxPool2d(2, 2)`), `AdaptiveAvgPool2d((1, 8))` to preserve modulation-frequency bins, `Linear(512, 32)`, and $L_2$ normalization to a unit-length 32-number embedding ($\|\mathbf{e}\|_2 = 1.0$).
* **Siamese Twin (`SiameseNetwork`)**: Calls the shared `BearingEncoder` twice on twin inputs $(x_1, x_2)$ with Contrastive Loss (margin $m = 1.4$):
  $$L(\mathbf{e}_1, \mathbf{e}_2, y) = \frac{1}{2} y D^2 + \frac{1}{2} (1 - y) \max(0, 1.4 - D)^2, \quad D = \|\mathbf{e}_1 - \mathbf{e}_2\|_2$$
* **Balanced Pair Sampling (`BalancedPairDataset`)**: 50% positive ($y=1$) and 50% negative ($y=0$) pairs per epoch (`1,920` pairs/epoch = 60 batches of 32 pairs = 3,840 map forward passes), balanced uniformly across fault classes and training bearing pairs.
* **Equal-Budget Baseline (`BaselineClassifier`)**: Identical `BearingEncoder` backbone with a 3-class linear head (`Linear(32, 3)`) trained with Cross-Entropy loss on the exact same per-epoch budget (`3,840` balanced fitting segments/epoch, batch size 32).
* **Optimization & Model Selection**: Adam ($\text{lr} = 0.001$, `weight_decay = 1e-4`), up to 30 epochs (minimum 10 epochs, early stopping patience 6) across random seeds `0, 1, 2`. Best checkpoint per seed is selected by validation macro-F1 (with lower training loss as tie-breaker) using 5 fixed reference files per class (files 1–3 of `K001/KI01/KA01` and files 1–2 of `K002/KI03/KA03`). Every seed verifies weight updates, finite decreasing loss, and exact checkpoint reload equivalence.

### 1.4 Testing Protocol
Implemented in [`src/evaluate.py`](src/evaluate.py):
* Evaluates **1, 5, and 10 distinct reference files per class** using the first segment (`seg_idx == 0`) of each chosen reference file.
* Averages embeddings by class to form 32-D class templates; classifies each query file by averaging Euclidean distances across all its segments to each template and choosing the nearest class.
* Repeats reference selection **10 times** for each shot count across **seeds 0, 1, 2** (30 runs per shot count per split).

---

## 2. Software Package Contents

```
siamese-bearing-fault/
├── data/                         # Local Paderborn .mat recordings (train/, val/, test/)
├── src/
│   ├── requirements.txt          # Python package dependencies
│   ├── data_pipeline.py          # Preprocessing, STFT extraction, split hygiene & caching
│   ├── model.py                  # BearingEncoder, SiameseNetwork, ContrastiveLoss, BaselineClassifier
│   ├── train.py                  # Multi-seed training & checkpoint reload verification
│   ├── evaluate.py               # 1/5/10-shot x 10-repeat evaluation, CSV/JSON exports, Figs 07-09
│   └── visualize.py              # Signal & domain-shift visualization suite (Figs 01-06)
├── models/                       # Trained checkpoints for seeds 0, 1, 2 (Siamese & Baseline)
├── results/                      # JSON summaries, raw query distances CSV, saved templates & cache
├── figures/                      # Publication figures 01 through 09
├── run_all.py                    # Single-command end-to-end software runner
└── README.md                     # Instructions, interpretation guide, results & error analysis
```

---

## 3. Setup & How to Run

### 3.1 Quick Start (Copy-Paste)
Clone, install dependencies, and run (trained weights in `models/` are included, and `run_all.py` automatically downloads the Paderborn `.mat` files via `download_data.py` if missing — requires `7z` or `unrar` for extraction):

**Linux / macOS:**
```bash
git clone https://github.com/Tugsu-kuna/Siamese-bearing-identification.git
cd Siamese-bearing-identification
python3 -m venv .venv && source .venv/bin/activate
pip install -r src/requirements.txt
python -u run_all.py --skip-training
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Tugsu-kuna/Siamese-bearing-identification.git
cd Siamese-bearing-identification
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r src/requirements.txt
python -u run_all.py --skip-training
```

*(Omit `--skip-training` if you want to retrain all 3 seeds from scratch instead of using the included weights.)*

### 3.2 Run the Complete Software Package
To verify the entire pipeline quickly using the included trained checkpoints (`models/siamese_seed*.pth`, `models/baseline_seed*.pth`):

```bash
python -u run_all.py --skip-training
```

To re-run everything **from raw `.mat` files and train all 3 seeds from scratch**:

```bash
python -u run_all.py --no-cache
```

### 3.3 Run Individual Modules
```bash
# 1. Preprocess raw .mat files and run split-hygiene verification
python -u src/data_pipeline.py --data-dir data --no-cache

# 2. Run model unit tests (shapes, unit-norm check, parameter counts)
python -u src/model.py

# 3. Train Siamese & Baseline models (e.g., single seed or all seeds 0 1 2)
python -u src/train.py --data-dir data --seeds 0 1 2

# 4. Run 1/5/10-shot x 10-repeat evaluation across seeds 0, 1, 2 and export outputs
python -u src/evaluate.py --data-dir data --seeds 0 1 2

# 5. Generate signal and domain-shift visualizations (Figures 01-06)
python -u src/visualize.py --data-dir data --all
```

---

## 4. How to Interpret the Outputs

| Output File | Contents & How to Read It |
| :--- | :--- |
| [`results/evaluation_summary.json`](results/evaluation_summary.json) | Master numerical report: dataset file/segment counts, per-shot (`1_shot`, `5_shot`, `10_shot`) Accuracy/Macro-F1/Macro-Recall (mean ± std across 30 runs), **seed variability** (`std` across seed means), **reference variability** (mean within-seed `std` across 10 repeats), per-class recall, confusion matrices (sum & mean), model parameter counts, checkpoint sizes (KB), and training/inference timings. |
| [`results/raw_query_predictions.csv`](results/raw_query_predictions.csv) | File-level predictions for all 11,160 query evaluations (`split`, `model`, `seed`, `shots`, `repeat`, `bearing`, `file_idx`, `filename`, `true_class`, `pred_class`, `correct`, `dist_Healthy`, `dist_Inner_race`, `dist_Outer_race`, `prob_*`). Lower Euclidean distance indicates closer similarity to that class template. |
| [`results/templates_and_references.json`](results/templates_and_references.json) | Stores the exact reference file IDs (`bearing`, `file_idx`, `filename`) and resulting 32-dimensional class centroid vectors (`Healthy`, `Inner_race`, `Outer_race`) for every `(seed, shots, repeat)` trial. |
| [`results/train_history_seed0.json`](results/train_history_seed0.json) (and `seed1`, `seed2`) | Per-epoch training loss, validation accuracy/macro-F1, early stopping epoch, and automated verification flags (`weights_changed`, `loss_decreased`, `reload_matched`). |
| `models/siamese_seed{0,1,2}.pth` & `baseline_seed{0,1,2}.pth` | Saved PyTorch state dictionaries at best validation macro-F1, bundled with normalization statistics (`norm_mean`, `norm_std`), `seed`, `epoch`, and reference IDs. |

---

## 5. Experimental Results

### 5.1 Model Size, Compute & Timings (NVIDIA GeForce RTX 3060 CUDA)

| Metric | Siamese Network (`SiameseNetwork`) | Baseline Classifier (`BaselineClassifier`) |
| :--- | :--- | :--- |
| **Trainable Parameters** | **39,824** | **39,923** |
| **Checkpoint Size** | **165.32 KB** | **165.22 KB** |
| **Preprocessing Time** | 6.39 s (raw `.mat` $\rightarrow$ cached `.npz`) | 6.39 s (shared) |
| **Mean Training Time (CUDA)** | 20.03 s / seed (11–18 epochs) | 24.01 s / seed (10–25 epochs) |
| **Validation Inference Time (60 files)** | 0.014 s | 0.014 s |
| **Test Inference Time (60 files)** | 0.072 s | 0.017 s |

### 5.2 Multi-Shot Performance & Variability (Seeds 0, 1, 2 × 10 Repeats)

#### Validation Split (`K003`, `KI05`, `KA05` — 60 files, 181 segments)

| Model / Shots | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Macro-Recall | Seed Variability (F1 Std) | Ref Variability (F1 Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Siamese 1-shot** | 99.8% ± 0.6% | 0.9978 ± 0.0057 | 0.9978 ± 0.0057 | 0.0016 | 0.0044 |
| **Siamese 5-shot** | 99.8% ± 0.5% | 0.9983 ± 0.0050 | 0.9983 ± 0.0050 | 0.0024 | 0.0025 |
| **Siamese 10-shot** | **100.0% ± 0.0%** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | **0.0000** | **0.0000** |
| **Baseline Classifier** | **100.0% ± 0.0%** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | **0.0000** | — |

#### Test Split (`K004`, `KI07`, `KA07` — 60 files, 182 segments)

| Model / Shots | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Macro-Recall | Seed Variability (F1 Std) | Ref Variability (F1 Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Siamese 1-shot** | 98.9% ± 1.7% | 0.9894 ± 0.0170 | 0.9894 ± 0.0169 | 0.0084 | 0.0133 |
| **Siamese 5-shot** | 99.4% ± 1.0% | 0.9939 ± 0.0101 | 0.9939 ± 0.0101 | 0.0055 | 0.0067 |
| **Siamese 10-shot** | **100.0% ± 0.0%** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | **0.0000** | **0.0000** |
| **Baseline Classifier** | 98.9% ± 0.8% | 0.9889 ± 0.0079 | 0.9889 ± 0.0079 | 0.0079 | — |

### 5.3 Confusion Matrices (Mean File Counts per Class, 20 Files/Class)

**Siamese 10-Shot (Test Split, Mean across 3 Seeds)** — Rows: True (`Healthy`, `Inner_race`, `Outer_race`), Cols: Predicted:

| True \ Pred | Healthy (`K004` / `KI07` / `KA07`) | Inner_race | Outer_race | Per-Class Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Healthy (`K004`)** | **20.00** | 0.00 | 0.00 | **100.0%** |
| **Inner_race (`KI07`)** | 0.00 | **20.00** | 0.00 | **100.0%** |
| **Outer_race (`KA07`)** | 0.00 | 0.00 | **20.00** | **100.0%** |

**Baseline Classifier (Test Split, Mean across 3 Seeds)**:

| True \ Pred | Healthy | Inner_race | Outer_race | Per-Class Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Healthy (`K004`)** | **19.33** | 0.67 | 0.00 | 96.7% |
| **Inner_race (`KI07`)** | 0.00 | **20.00** | 0.00 | **100.0%** |
| **Outer_race (`KA07`)** | 0.00 | 0.00 | **20.00** | **100.0%** |

---

## 6. Visualizations

### Signal & Preprocessing Analysis
![Raw Waveforms](figures/01_raw_waveforms.png)
![Frequency Spectra](figures/02_frequency_spectra.png)
![STFT Spectrograms](figures/03_stft_spectrograms.png)
![Preprocessing Pipeline Steps](figures/04_preprocessing_pipeline_steps.png)
![Cross-Bearing Comparison](figures/05_cross_bearing_comparison.png)
![Dataset Statistics](figures/06_dataset_statistics.png)

### Training, Evaluation & Metric Space Geometry
![Training Curves](figures/07_training_curves.png)
![Few-Shot Evaluation](figures/08_fewshot_evaluation.png)
![Embedding PCA](figures/09_embedding_pca.png)

---

## 7. Error Analysis & Discussion of Few Test Bearings

### 7.1 Overcoming Cross-Bearing Domain Shift
With a naive `8,192`-sample STFT + global scalar standardization + `AdaptiveAvgPool2d((1, 1))`, both models collapsed onto `Healthy` (`~30–33%` accuracy) because:
1. **Bearing-specific amplitude & resonance shifts** dominated the global mean/std and `GAP` embedding.
2. **8 ms STFT windows** (`N_FFT=512`) blurred the `123.75 Hz` BPFI (`8.08 ms`) and attenuated the `76.25 Hz` BPFO (`13.1 ms`) modulation peaks.
3. **Test-rig background harmonics** (`54 / 108 / 162 / 216 Hz`) appeared across both healthy and faulty bearings.

Switching to `65,536`-sample (`~1.024 s`) segments in the `2–8 kHz` structural resonance band, whitening Hilbert envelope spectra strictly against the fitting-pool `Healthy` baseline (`thresh=1.7`), preserving modulation-frequency bins via `AdaptiveAvgPool2d((1, 8))`, and training with `margin=1.4` + loss tie-breaking increased **10-shot accuracy to 100.0% on both Validation and Test** across all 3 seeds.

### 7.2 Shot Sensitivity & Impact of Having Few Test Bearings
* **Effect of Reference Shots (`1 -> 5 -> 10`)**: Increasing reference files per class reduces reference-selection variance on Test from `±1.7%` (1-shot) $\rightarrow$ `±1.0%` (5-shot) $\rightarrow$ `±0.0%` (10-shot), and pushes Test accuracy from `98.9%` $\rightarrow$ `99.4%` $\rightarrow$ `100.0%`.
* **Single Bearing per Class in Val/Test**: Both Validation (`K003, KI05, KA05`) and Test (`K004, KI07, KA07`) contain **only 1 physical bearing per fault class** (60 files per split). Because all 20 recordings from one bearing share the same damage severity and mounting transfer function, per-bearing predictions are strongly correlated—making bearing-invariant features (bandpass envelope + Healthy whitening) essential for reliable generalization.
