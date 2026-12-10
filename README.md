# Siamese Bearing Fault Identification

Few-shot bearing fault identification using Siamese Neural Networks on the **Paderborn University Bearing Dataset** (`N15_M07_F10`, 64 kHz vibration).

---

## 1. Project Objective & Specification

The objective of this project is to classify known bearing health states (**Healthy**, **Inner_race**, **Outer_race**) on unseen physical bearings using a limited number of labeled reference recordings (1, 5, or 10 reference files per class) via metric learning.

### 1.1 Dataset & Bearing Partitioning
All necessary input `.mat` files are included locally in `data/` (no external downloads required):
* **Operating Condition**: `N15_M07_F10` (1,500 rpm rotational speed, 0.7 Nm load torque, 1,000 N radial force)
* **Channel & Sampling**: `vibration_1` at **64 kHz**, 20 four-second recordings per bearing (~256,000 samples/file)
* **Total Files Used**: **240** `.mat` recordings (`N15_M07_F10` across 12 bearings, 20 files each)

Each bearing is kept strictly in a single split to prevent data leakage across physical units:

| Class | Training Pool (Files 1–5: Ref, 6–20: Fit) | Validation (All 20 Files) | Test (All 20 Files) |
| :--- | :--- | :--- | :--- |
| **Healthy** | `K001`, `K002` | `K003` | `K004` |
| **Inner_race** | `KI01`, `KI03` | `KI05` | `KI07` |
| **Outer_race** | `KA01`, `KA03` | `KA05` | `KA07` |

### 1.2 Signal Preprocessing & STFT Pipeline
Implemented in [`src/data_pipeline.py`](src/data_pipeline.py):
1. **Segmentation**: Fixed **8,192-sample** windows (~128 ms). Incomplete trailing segments are discarded and the per-segment mean is subtracted.
   * **Fitting Pool** (train bearings, files 6–20): step **4,096** (50% overlap) $\rightarrow$ **90 files, 5,511 segments**.
   * **Reference Pool** (train bearings, files 1–5): step **8,192** (no overlap) $\rightarrow$ **30 files, 937 segments** (only the first segment `seg_idx == 0` of each reference file is used at evaluation, yielding 10 reference items/class).
   * **Validation Pool** (val bearings, files 1–20): step **8,192** $\rightarrow$ **60 files, 1,862 segments**.
   * **Test Pool** (test bearings, files 1–20): step **8,192** $\rightarrow$ **60 files, 1,864 segments**.
   * **Total Extracted**: **240 files, 10,174 segments**.
2. **STFT Spectrogram**: Hann window length **512**, overlap **448** (step 64, 87.5% overlap, no zero padding), FFT size **512**, 0–32 kHz (257 frequency bins), $\log_{10}(|Z_{xx}|^2 + 10^{-12})$, bilinearly resized to $(128 \times 128)$.
3. **Frozen Standardization**: Scalar mean ($\mu = -4.31132$) and standard deviation ($\sigma = 0.93959$) computed **strictly across the 5,511 fitting maps**, then frozen and applied to all splits: $(X - \mu) / \sigma$. Reference, validation, and test files never enter training pairs.

### 1.3 Model Architectures & Training Protocol
Implemented in [`src/model.py`](src/model.py) and [`src/train.py`](src/train.py):
* **Encoder (`BearingEncoder`)**: Three $3\times 3$ convolutional blocks (`1 -> 16 -> 32 -> 64` channels, `BatchNorm2d`, `ReLU`, `MaxPool2d(2, 2)`), Global Average Pooling, `Linear(64, 32)`, and $L_2$ normalization to a unit-length 32-number embedding ($\|\mathbf{e}\|_2 = 1.0$).
* **Siamese Twin (`SiameseNetwork`)**: Calls the shared `BearingEncoder` twice on twin inputs $(x_1, x_2)$ with Contrastive Loss (margin $m = 1.0$):
  $$L(\mathbf{e}_1, \mathbf{e}_2, y) = \frac{1}{2} y D^2 + \frac{1}{2} (1 - y) \max(0, 1.0 - D)^2, \quad D = \|\mathbf{e}_1 - \mathbf{e}_2\|_2$$
* **Balanced Pair Sampling (`BalancedPairDataset`)**: 50% positive ($y=1$) and 50% negative ($y=0$) pairs per epoch (`1,920` pairs/epoch = 60 batches of 32 pairs = 3,840 map forward passes), balanced uniformly across fault classes and training bearing pairs.
* **Equal-Budget Baseline (`BaselineClassifier`)**: Identical `BearingEncoder` backbone with a 3-class linear head (`Linear(32, 3)`) trained with Cross-Entropy loss on the exact same per-epoch budget (`3,840` balanced fitting segments/epoch, batch size 32).
* **Optimization & Model Selection**: Adam ($\text{lr} = 0.001$), up to 30 epochs (minimum 10 epochs, early stopping patience 6) across random seeds `0, 1, 2`. Best checkpoint per seed is selected by validation macro-F1 using 5 fixed reference files per class (files 1–3 of `K001/KI01/KA01` and files 1–2 of `K002/KI03/KA03`). Every seed verifies weight updates, finite decreasing loss, and exact checkpoint reload equivalence.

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

### 3.1 Environment Setup
Using the provided virtual environment (or creating a new Python environment):

```powershell
# Create and activate virtual environment (if not using existing .venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install exact dependencies
pip install -r src/requirements.txt
```

On Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r src/requirements.txt
```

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

### 5.1 Model Size, Compute & Timings

| Metric | Siamese Network (`SiameseNetwork`) | Baseline Classifier (`BaselineClassifier`) |
| :--- | :--- | :--- |
| **Trainable Parameters** | **25,488** | **25,587** |
| **Checkpoint Size** | **109.07 KB** | **109.04 KB** |
| **Preprocessing Time** | 18.72 s (raw `.mat` $\rightarrow$ cached `.npz`) | 18.72 s (shared) |
| **Mean Training Time (CPU)** | 374.40 s / seed (12–16 epochs) | 299.86 s / seed (10–16 epochs) |
| **Validation Inference Time (60 files)** | 3.58 s | 3.53 s |
| **Test Inference Time (60 files)** | 3.61 s | 3.53 s |

### 5.2 Multi-Shot Performance & Variability (Seeds 0, 1, 2 × 10 Repeats)

#### Validation Split (`K003`, `KI05`, `KA05` — 60 files, 1,862 segments)

| Model / Shots | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Macro-Recall | Seed Variability (F1 Std) | Ref Variability (F1 Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Siamese 1-shot** | 33.3% ± 0.0% | 0.2101 ± 0.0125 | 0.3333 ± 0.0000 | 0.0098 | 0.0068 |
| **Siamese 5-shot** | 33.3% ± 0.0% | **0.2120 ± 0.0085** | 0.3333 ± 0.0000 | 0.0082 | 0.0013 |
| **Siamese 10-shot** | 33.3% ± 0.0% | **0.2120 ± 0.0083** | 0.3333 ± 0.0000 | 0.0083 | **0.0000** |
| **Baseline Classifier** | 33.3% ± 0.0% | 0.1852 ± 0.0262 | 0.3333 ± 0.0000 | 0.0262 | — |

#### Test Split (`K004`, `KI07`, `KA07` — 60 files, 1,864 segments)

| Model / Shots | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Macro-Recall | Seed Variability (F1 Std) | Ref Variability (F1 Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Siamese 1-shot** | 29.4% ± 7.5% | 0.1494 ± 0.0352 | 0.2939 ± 0.0753 | 0.0166 | 0.0232 |
| **Siamese 5-shot** | 29.3% ± 6.0% | 0.1500 ± 0.0256 | 0.2933 ± 0.0605 | 0.0227 | 0.0080 |
| **Siamese 10-shot** | 28.9% ± 6.3% | 0.1481 ± 0.0262 | 0.2889 ± 0.0629 | 0.0262 | **0.0000** |
| **Baseline Classifier** | **38.3% ± 16.5%** | **0.2662 ± 0.1780** | **0.3833 ± 0.1650** | 0.1780 | — |

### 5.3 Confusion Matrices (Mean File Counts per Class, 20 Files/Class)

**Siamese 10-Shot (Test Split, Mean across 3 Seeds)** — Rows: True (`Healthy`, `Inner_race`, `Outer_race`), Cols: Predicted:

| True \ Pred | Healthy (`K004` / `KI07` / `KA07`) | Inner_race | Outer_race | Per-Class Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Healthy (`K004`)** | **17.33** | 2.67 | 0.00 | 86.7% |
| **Inner_race (`KI07`)** | 20.00 | **0.00** | 0.00 | 0.0% |
| **Outer_race (`KA07`)** | 20.00 | 0.00 | **0.00** | 0.0% |

**Baseline Classifier (Test Split, Mean across 3 Seeds)**:

| True \ Pred | Healthy | Inner_race | Outer_race | Per-Class Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Healthy (`K004`)** | **17.33** | 2.67 | 0.00 | 86.7% |
| **Inner_race (`KI07`)** | 14.33 | **5.67** | 0.00 | 28.3% |
| **Outer_race (`KA07`)** | 20.00 | 0.00 | **0.00** | 0.0% |

*(Note: Baseline test performance is driven heavily by Seed 1 achieving 61.7% accuracy / 0.5179 F1, while Seeds 0 and 2 both achieve 26.7% accuracy / 0.1404 F1.)*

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

### 7.1 Why Cross-Bearing Errors Occur (Physical Domain Shift)
Inspection of [`results/raw_query_predictions.csv`](results/raw_query_predictions.csv) and [`figures/09_embedding_pca.png`](figures/09_embedding_pca.png) reveals why both the Siamese metric model and the Baseline struggle to generalize to unseen bearing units despite converging cleanly to near-zero training loss (`~0.003` contrastive loss, `~0.0005` cross-entropy loss):

1. **Large Inter-Bearing Amplitude & Spectral-Floor Shift**:
   * In the training pool, `KI01` ($\sigma_{\text{vib}} = 0.687$, raw STFT mean $-3.635$) and `KA01` ($\sigma_{\text{vib}} = 0.539$, mean $-4.316$) exhibit much stronger overall vibration power than `K002` ($\sigma_{\text{vib}} = 0.228$, mean $-4.314$) and `KI03` ($\sigma_{\text{vib}} = 0.233$, mean $-4.851$).
   * On the held-out test bearings, `KI07` ($\sigma_{\text{vib}} = 0.261$, mean $-4.305$) and `KA07` ($\sigma_{\text{vib}} = 0.218$, mean $-4.493$) have significantly lower broadband vibration energy than `KI01`/`KA01`, overlapping closely with the `Healthy` training bearing `K002`.
2. **Global Standardization + Global Average Pooling Amplifies Energy Bias**:
   * Because maps are standardized with a single **global scalar** mean and std across the fitting pool, absolute power differences between bearings are preserved directly in pixel magnitudes.
   * When `BearingEncoder` applies Global Average Pooling over $(64 \times 16 \times 16)$, broadband energy level dominates the 32-D embedding. Consequently, in 10-shot test evaluation, `KA07` (`mean_dist`: Healthy `0.181`, Inner `0.886`, Outer `1.695`) and `KI07` (`mean_dist`: Healthy `0.192`, Inner `0.870`, Outer `1.685`) both collapse near the `Healthy` template (`K001`/`K002`), while on Validation `KA05` is consistently mapped closer to `Inner_race` (`0.474`) than `Outer_race` (`1.389`).
3. **Effect of Increasing Reference Shots (`1 -> 5 -> 10`)**:
   * Increasing reference files per class from 1 to 5 to 10 eliminates **reference-selection variability**: Test Macro-F1 reference std drops from `0.0232` (1-shot) $\rightarrow$ `0.0080` (5-shot) $\rightarrow$ `0.0000` (10-shot).
   * However, because all 10 references still come from only 2 training bearings per class (`K001/K002`, `KI01/KI03`, `KA01/KA03`), averaging more files from the same source bearings cannot compensate for unseen target-bearing transfer paths.

### 7.2 Impact of Having Few Test Bearings
* **Single Bearing per Class Bottleneck**: Both Validation (`K003, KI05, KA05`) and Test (`K004, KI07, KA07`) contain **only 1 physical bearing per fault class** (3 test bearings total, 60 files).
* Because all 20 recordings from a given bearing share the same physical damage geometry, housing resonance, and mounting transfer function, per-bearing predictions are strongly correlated. If a single test bearing's resonance profile shifts across a decision boundary (e.g., `K004` in Seed 2 vs Seeds 0–1, or `KI07` in Baseline Seed 1 vs Seeds 0 & 2), class recall jumps between **0% and 85–100%** all at once.
* This explains the high seed-to-seed variance of the Baseline on Test (`38.3% ± 16.5%`) and why validation macro-F1 (on 3 bearings) is a noisy proxy for test generalization on 3 different bearings.

### 7.3 Potential Future Improvements
* **Per-Segment / Per-Bearing Spectral Normalization**: Normalizing each spectrogram (or frequency-band whitening) removes global amplitude shifts so the encoder focuses on relative harmonic/modulation structure rather than raw RMS level.
* **High-Frequency Envelope / Cyclostationary Features**: Highlighting bearing fault characteristic frequencies (BPFI/BPFO modulation) reduces sensitivity to bearing-specific structural resonances.
* **Target-Bearing Calibration**: Using even 1 healthy reference file from the target bearing itself (or domain-adversarial alignment) would directly anchor the target domain origin.
