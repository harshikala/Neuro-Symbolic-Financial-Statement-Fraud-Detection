"""
Evaluation module for the neuro-symbolic fraud detection pipeline.

Computes AUC-ROC, AUC-PR, F1, precision, recall, confusion matrix for
both neural (risk_score) and symbolic (symbolic_risk_score) predictions,
then saves a full report to outputs/evaluation_report.json.

Run from the project root:
    python src/evaluation/evaluator.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Allow running as a script from the project root
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from app_config import OUTPUTS_DIR
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────────


def _binary_metrics(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> dict:
    """F1, precision, recall, confusion matrix at a given threshold."""
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)},
    }


def _choose_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Pick the threshold that maximises F1 on the score distribution."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    f1s = np.where(
        (precisions + recalls) == 0,
        0,
        2 * precisions * recalls / (precisions + recalls),
    )
    best_idx = int(np.argmax(f1s[:-1]))  # thresholds is 1 shorter
    return float(thresholds[best_idx])


def _pr_curve_data(y_true: np.ndarray, y_scores: np.ndarray) -> dict:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    return {
        "precision": precisions.tolist(),
        "recall": recalls.tolist(),
        "thresholds": thresholds.tolist(),
        "auc_pr": float(auc(recalls, precisions)),
    }


def _roc_curve_data(y_true: np.ndarray, y_scores: np.ndarray) -> dict:
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
        "auc_roc": float(roc_auc_score(y_true, y_scores)),
    }


# ── main evaluation logic ─────────────────────────────────────────────────────


def evaluate(results_path: Path | None = None) -> dict:
    """Load pipeline_results.csv and compute all evaluation metrics."""
    if results_path is None:
        results_path = OUTPUTS_DIR / "pipeline_results.csv"

    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found at {results_path}.\n"
            "Run `python -m src.pipeline` first."
        )

    df = pd.read_csv(results_path)
    required = {"true_label", "risk_score", "symbolic_risk_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"pipeline_results.csv is missing columns: {missing}")

    y_true = df["true_label"].fillna(0).astype(int).to_numpy()
    neural_scores = df["risk_score"].fillna(0).to_numpy()
    symbolic_scores = df["symbolic_risk_score"].fillna(0).to_numpy()

    fraud_count = int(y_true.sum())
    total = len(y_true)
    logger.info("Evaluating on %d samples — %d fraud / %d normal", total, fraud_count, total - fraud_count)

    if fraud_count == 0:
        raise RuntimeError("No positive (fraud) labels found — cannot compute AUC.")

    # ── neural ─────────────────────────────────────────────────────────────
    neural_roc = _roc_curve_data(y_true, neural_scores)
    neural_pr = _pr_curve_data(y_true, neural_scores)
    neural_threshold = _choose_threshold(y_true, neural_scores)
    neural_binary = _binary_metrics(y_true, neural_scores, neural_threshold)

    # ── symbolic ───────────────────────────────────────────────────────────
    symbolic_roc = _roc_curve_data(y_true, symbolic_scores)
    symbolic_pr = _pr_curve_data(y_true, symbolic_scores)
    symbolic_threshold = _choose_threshold(y_true, symbolic_scores)
    symbolic_binary = _binary_metrics(y_true, symbolic_scores, symbolic_threshold)

    # ── combined (average of both scores) ──────────────────────────────────
    combined_scores = (neural_scores + symbolic_scores) / 2.0
    combined_roc = _roc_curve_data(y_true, combined_scores)
    combined_pr = _pr_curve_data(y_true, combined_scores)
    combined_threshold = _choose_threshold(y_true, combined_scores)
    combined_binary = _binary_metrics(y_true, combined_scores, combined_threshold)

    report = {
        "dataset": {
            "total_samples": total,
            "fraud_count": fraud_count,
            "normal_count": total - fraud_count,
            "fraud_rate_pct": round(fraud_count / total * 100, 3),
        },
        "neural": {
            "auc_roc": neural_roc["auc_roc"],
            "auc_pr": neural_pr["auc_pr"],
            **neural_binary,
            "roc_curve": neural_roc,
            "pr_curve": neural_pr,
        },
        "symbolic": {
            "auc_roc": symbolic_roc["auc_roc"],
            "auc_pr": symbolic_pr["auc_pr"],
            **symbolic_binary,
            "roc_curve": symbolic_roc,
            "pr_curve": symbolic_pr,
        },
        "combined_neuro_symbolic": {
            "auc_roc": combined_roc["auc_roc"],
            "auc_pr": combined_pr["auc_pr"],
            **combined_binary,
            "roc_curve": combined_roc,
            "pr_curve": combined_pr,
        },
    }

    return report


def print_metrics_table(report: dict) -> None:
    """Print a clean summary table to terminal."""
    line = "─" * 68
    print(f"\n{line}")
    print("  NEURO-SYMBOLIC FRAUD DETECTOR — EVALUATION REPORT")
    print(line)
    ds = report["dataset"]
    print(
        f"  Dataset : {ds['total_samples']:,} samples  |  "
        f"Fraud={ds['fraud_count']:,}  Normal={ds['normal_count']:,}  "
        f"({ds['fraud_rate_pct']:.2f}% fraud rate)"
    )
    print(line)
    header = f"  {'Metric':<28}{'Neural':>10}{'Symbolic':>12}{'Combined':>12}"
    print(header)
    print(line)

    def row(label, key, fmt=".4f"):
        n = report["neural"].get(key, float("nan"))
        s = report["symbolic"].get(key, float("nan"))
        c = report["combined_neuro_symbolic"].get(key, float("nan"))
        return f"  {label:<28}{n:{'>10.' + fmt[1:]}}{s:{'>12.' + fmt[1:]}}{c:{'>12.' + fmt[1:]}}"

    print(row("AUC-ROC", "auc_roc"))
    print(row("AUC-PR  (avg precision)", "auc_pr"))
    print(row("F1 Score", "f1"))
    print(row("Precision", "precision"))
    print(row("Recall", "recall"))
    print(line)

    for layer in ("neural", "symbolic", "combined_neuro_symbolic"):
        cm = report[layer]["confusion_matrix"]
        label = {"neural": "Neural", "symbolic": "Symbolic", "combined_neuro_symbolic": "Combined"}[layer]
        print(
            f"  {label} Confusion Matrix → "
            f"TP={cm['TP']}  TN={cm['TN']}  FP={cm['FP']}  FN={cm['FN']}"
        )

    print(line)
    auc_roc = report["neural"]["auc_roc"]
    if auc_roc >= 0.80:
        print(f"  ✓ Neural AUC-ROC = {auc_roc:.4f}  — meets ≥ 0.80 target")
    else:
        print(f"  ✗ Neural AUC-ROC = {auc_roc:.4f}  — below 0.80 target")
    print(f"{line}\n")


def save_report(report: dict) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "evaluation_report.json"

    # Curve data can be large — keep it but compact
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Evaluation report saved → %s", out_path)
    return out_path


def main() -> None:
    report = evaluate()
    print_metrics_table(report)
    save_report(report)


if __name__ == "__main__":
    main()