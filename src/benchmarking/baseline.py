import numpy as np
from pathlib import Path
import json

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from xgboost import XGBClassifier


DATA_DIR = Path("data/processed")
OUTPUT_PATH = Path("outputs/xgboost_results.json")


def load_data():
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    return X_train, y_train, X_test, y_test


def flatten(X):
    return X.reshape(X.shape[0], -1)


def main():
    print("\n=== XGBoost Baseline Training ===")

    X_train, y_train, X_test, y_test = load_data()

    # Flatten windows
    X_train = flatten(X_train)
    X_test = flatten(X_test)

    print(f"Train shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")

    # Handle imbalance
    scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False
    )

    model.fit(X_train, y_train)

    model.save_model("models/xgboost_baseline.json")

    # Predictions
    y_scores = model.predict_proba(X_test)[:, 1]

    threshold = 0.5
    y_pred = (y_scores >= threshold).astype(int)

    # Metrics
    auc_roc = roc_auc_score(y_test, y_scores)
    auc_pr = average_precision_score(y_test, y_scores)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    print("\n=== XGBoost Metrics ===")
    print(f"AUC-ROC:  {auc_roc:.4f}")
    print(f"AUC-PR:   {auc_pr:.4f}")
    print(f"Precision:{precision:.4f}")
    print(f"Recall:   {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # Save results
    results = {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm.tolist()
    }

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()