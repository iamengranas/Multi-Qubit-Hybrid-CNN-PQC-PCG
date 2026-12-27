#!/usr/bin/env python3
"""Recompute binary metrics only when the original aligned test labels are supplied."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, roc_auc_score)
from verify_release import load_probabilities, metrics_from_matrix


def ece_binary(y, prob, n_bins=10):
    """Weighted absolute calibration gap over equal-width positive-probability bins."""
    idx = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    return float(sum(np.mean(idx == k) * abs(y[idx == k].mean() - prob[idx == k].mean())
                     for k in range(n_bins) if np.any(idx == k)))


def load_labels(path):
    y = np.load(path, allow_pickle=False)
    if y.shape == (3047, 2):
        if not np.isin(y, [0, 1]).all() or not np.all(y.sum(axis=1) == 1):
            raise ValueError("One-hot labels must consist of exactly one 1 per row.")
        y = y.argmax(axis=1)
    if y.shape != (3047,) or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Expected 3047 binary labels (0=normal, 1=abnormal), both classes present.")
    return y.astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Original y_test.npy from the same run")
    parser.add_argument("--confirm-alignment", action="store_true",
                        help="Confirm both probability arrays share this exact original test order.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.confirm_alignment:
        parser.error("Verify the exact test-sample identities and order before evaluating; then pass --confirm-alignment.")
    y = load_labels(args.labels)
    probs = {name: load_probabilities(file) for name, file in {
        "classical_batch32": "y_pred_32_probs.npy", "hybrid": "y_pred_hybrid_probs.npy"}.items()}
    report = {"labels": str(args.labels), "class_order": ["Normal", "Abnormal"],
              "decision_rule": "argmax of two-class softmax", "ece_bins": 10,
              "alignment": "confirmed by caller; not independently established by this script"}
    correct = {}
    for name, p in probs.items():
        pred = p.argmax(axis=1)
        cm = confusion_matrix(y, pred, labels=[0, 1]).tolist()
        d = metrics_from_matrix(cm)
        d.update({"roc_auc": float(roc_auc_score(y, p[:, 1])),
                  "average_precision": float(average_precision_score(y, p[:, 1])),
                  "brier": float(brier_score_loss(y, p[:, 1])),
                  "negative_log_likelihood": float(log_loss(y, p, labels=[0, 1])),
                  "ece_equal_width": ece_binary(y, p[:, 1]),
                  "weighted_f1": float(f1_score(y, pred, average="weighted")),
                  "macro_f1": float(f1_score(y, pred, average="macro"))})
        correct[name] = pred == y
        report[name] = d
    c, h = correct["classical_batch32"], correct["hybrid"]
    a, b, d, e = [int(x.sum()) for x in (c & h, c & ~h, ~c & h, ~c & ~h)]
    report["paired_mcnemar"] = {"contingency": [[a, b], [d, e]],
                                 "p_exact_two_sided": float(binomtest(b, b+d, .5).pvalue) if b+d else 1.0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Metrics written to {args.output}")


if __name__ == "__main__":
    main()
