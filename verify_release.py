#!/usr/bin/env python3
"""Verify the retained experimental artifacts and report reproducibility checks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]


def metrics_from_matrix(matrix):
    (tn, fp), (fn, tp) = matrix
    n = tn + fp + fn + tp
    return {
        "matrix": matrix, "n": n, "normal_support": tn + fp,
        "abnormal_support": fn + tp, "accuracy": (tn + tp) / n,
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "precision": tp / (tp + fp), "f1_positive": 2 * tp / (2 * tp + fp + fn),
        "predicted_normal": tn + fn, "predicted_abnormal": fp + tp,
    }


def load_probabilities(filename):
    p = np.load(ROOT / "data/predictions" / filename, allow_pickle=False)
    if p.shape != (3047, 2) or not np.isfinite(p).all():
        raise ValueError(f"Unexpected dimensions or nonfinite values: {filename}")
    if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError(f"Invalid probability values: {filename}")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional destination JSON file.")
    args = parser.parse_args()
    with (ROOT / "docs/source_inventory.csv").open(newline="", encoding="utf-8") as f:
        inventory = list(csv.DictReader(f))
    errors = []
    for row in inventory:
        path = ROOT / row["repository_path"]
        if not path.is_file():
            errors.append(f"Missing: {row['repository_path']}")
        elif path.stat().st_size != int(row["bytes"]) or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            errors.append(f"Changed: {row['repository_path']}")
    if errors:
        raise SystemExit("\n".join(errors))
    pc = load_probabilities("y_pred_32_probs.npy")
    ph = load_probabilities("y_pred_hybrid_probs.npy")
    a, b, c, d = 2708, 68, 113, 158
    matrices = {
        "figure_3_classical_b128": [[1438, 164], [96, 1349]],
        "figure_5_and_10_classical_b32": [[1392, 225], [48, 1382]],
        "figure_10_hybrid": [[1482, 125], [101, 1339]],
    }
    histories = {}
    for path in sorted((ROOT / "results/histories").glob("*.csv")):
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        histories[path.name] = {
            "rows": len(rows),
            "max_validation_accuracy": max(float(r["val_accuracy"]) for r in rows),
            "minimum_validation_loss": min(float(r["val_loss"]) for r in rows),
        }
    record = {
        "source_artifacts_verified": len(inventory),
        "probabilities": {
            "shape_each": list(pc.shape), "class_order": ["Normal", "Abnormal"],
            "classical_predicted_counts": np.bincount(pc.argmax(axis=1), minlength=2).tolist(),
            "hybrid_predicted_counts": np.bincount(ph.argmax(axis=1), minlength=2).tolist(),
            "rowwise_disagreements": int(np.sum(pc.argmax(axis=1) != ph.argmax(axis=1))),
            "note": "Row alignment, ground-truth labels and split identities are not available; this is not a verified paired evaluation.",
        },
        "manuscript_matrix_arithmetic": {name: metrics_from_matrix(m) for name, m in matrices.items()},
        "manuscript_table_3_arithmetic": {
            "contingency": [[a, b], [c, d]], "n": a + b + c + d,
            "classical_accuracy": (a + b) / (a + b + c + d),
            "hybrid_accuracy": (a + c) / (a + b + c + d),
            "mcnemar_exact_two_sided_p": float(binomtest(b, b + c, .5).pvalue),
        },
        "training_histories": histories,
    }
    content = json.dumps(record, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    print(content, end="")


if __name__ == "__main__":
    main()
