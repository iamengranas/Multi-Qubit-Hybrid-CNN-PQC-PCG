# Multi-Qubit Hybrid Quantum Learning for Cardiovascular Disease Detection from Phonocardiograms

Experimental materials associated with the manuscript prepared for *Biomedical Signal Processing and Control*.

**Muhammad Anas, Saeid Nahavandi, and Jingxin Zhang**  
School of Engineering, Swinburne University of Technology, Melbourne, VIC 3122, Australia

## Overview

This repository accompanies the investigation of a hybrid one-dimensional convolutional neural network (1D-CNN) and four-qubit parameterized quantum circuit (PQC) for binary phonocardiogram (PCG) classification. The experiments investigate classical batch-size optimization (128 and 32), transfer of the optimized CNN backbone to a hybrid architecture, and comparison of classification, discrimination and calibration outcomes in a quantum-simulation environment. Normal and abnormal recordings are encoded as classes 0 and 1, respectively.

The archive includes experimental notebooks, model checkpoints, training histories, probability outputs, numerical reports and figure assets. Source files are retained with their original reported values, including results from different experimental runs. The manuscript and the experimental archive contain unresolved numerical and protocol differences; see the [cross-check](docs/manuscript_crosscheck.md) before interpreting or citing comparative results. This repository is a research artifact package, not a clinical decision tool or a demonstration of quantum hardware advantage.

## Dataset

The original recordings are from the [PhysioNet/Computing in Cardiology Challenge 2016, version 1.0.0](https://physionet.org/content/challenge-2016/1.0.0/). The manuscript and notebook report 3,240 recordings, 10,461 initial segments and 15,231 segments after augmentation (8,076 normal; 7,155 abnormal), with a 2 kHz sampling rate and 16,000-sample model inputs. The model notebook reports 10,965 training, 1,219 validation and 3,047 test segments.

The raw WAV recordings, exact processed/augmented WAV collection, accompanying label spreadsheet, original ordered test ground truth and split identifiers were not present in the supplied archives. They must be recovered from the original experiment before exact reruns or paired inference can be independently validated. See [data instructions](data/README.md) for the required files and provenance. The two supplied prediction arrays are included, but are not substitutes for labels or signal data.

## Repository contents

| Location | Description |
| --- | --- |
| `notebooks/` | Executed multi-qubit notebook and earlier exploratory notebook (historical setup commands disabled). |
| `models/` | Saved classical model, backbone weights and hybrid model weights. |
| `data/predictions/` | Original two-column softmax probability arrays; 3,047 rows each. |
| `results/histories/` | Epoch-level loss and accuracy histories. |
| `results/tables/`, `results/reports/` | Original numerical summaries, workbook and reports. |
| `results/figures/` | Original experimental figures; manuscript artwork is separately under `figures/manuscript/`. |
| `results/archive_variants/` | Nonidentical older versions from the nested results archive. |
| `results/audit/` | Recomputed arithmetic and artifact validation, not newly trained results. |
| `docs/` | Original execution records, source inventory, manuscript cross-check and data availability wording. |
| `scripts/` | Integrity and evaluation utilities for the retained artifacts. |

## Results and verification

The manuscript reports the following principal measurements. They are provided as *reported values*, not as independently reproduced metrics.

| Comparison | Accuracy (%) | ROC–AUC |
| --- | ---: | ---: |
| Classical CNN (batch 128, Table 1) | 91.47 | 0.9685 |
| Classical CNN (batch 32, Table 1) | 92.22 | 0.9712 |
| Classical CNN (paired comparison, Table 2) | 92.22 | 0.9697 |
| Hybrid CNN–PQC (Table 2) | 93.01 | 0.9767 |

The executed notebook records a batch-32 run with 91.11% accuracy; a final hybrid report records 92.55%. The ROC comparison notebook output records 0.9697 and 0.9767. Other files contain alternative values. Because the exact test labels and split mapping were not supplied, these values must not be merged or treated as one verified matched run. The full numerical reconciliation is recorded in [docs/manuscript_crosscheck.md](docs/manuscript_crosscheck.md).

## Inspect the released artifacts

From the repository root, create a fresh Python environment (Python 3.10 or 3.11 recommended):

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-audit.txt
python scripts/verify_release.py
```

The verification utility checks SHA-256 digests for all retained source assets, validates the saved probability arrays, recomputes the arithmetic of the manuscript confusion matrices and McNemar table, and summarizes the recorded training histories. An example output is provided under `results/audit/`.

### Recompute metrics from aligned labels

After obtaining the original labels and confirming that both probability arrays refer to the same test identifiers in precisely the same order:

```bash
python scripts/evaluate_saved_predictions.py --labels data/y_test.npy --confirm-alignment --output runs/recomputed_metrics.json
```

The script reports confusion matrices, accuracy, sensitivity, specificity, F1, ROC–AUC, average precision, Brier score, negative log-likelihood, ten-bin binary ECE and the exact two-sided paired McNemar test. It does not assume labels, recover them from predictions, or treat the stored aggregate summaries as ground truth.

### Training and preprocessing

Read [the execution notes](docs/reproduction.md) before running the historical notebooks. The training notebook was executed on a Kaggle GPU environment using TensorFlow, TensorFlow Quantum and Cirq. The historical preprocessing execution record describes segmentation and augmentation. Reproducing the final manuscript figures and all scores requires the original processed inputs, split identities, package versions and run-to-artifact mapping.

## Data availability

The original PCG recordings are accessible through PhysioNet. The experimental notebooks, available model weights, prediction probabilities, training histories, reports and figures are distributed in this repository. Exact processed signals and the ordered test labels are not included in the current archive. The [data availability wording](docs/data_availability_statement.md) should be updated with the verified public repository URL and reviewed against the finalized release before manuscript submission.

## Citation and reuse

See [CITATION.cff](CITATION.cff). Cite the associated manuscript and the original PhysioNet dataset when using these materials. The source dataset remains subject to its original access and reuse terms. No new software or third-party data license is granted by this archive; confirm the authors' intended reuse terms before public release.
