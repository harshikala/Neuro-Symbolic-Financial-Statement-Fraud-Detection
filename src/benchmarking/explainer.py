import numpy as np
import shap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt 
from xgboost import XGBClassifier

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/xgboost_baseline.json")
OUTPUT_DIR = Path("outputs")


def load_data():
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_test = np.load(DATA_DIR / "X_test.npy")

    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    return X_train, y_train, X_test


def main():
    print("\n=== SHAP Explainability ===")

    X_train, y_train, X_test = load_data()

    model = XGBClassifier()
    model.load_model("models/xgboost_baseline.json")

    explainer = shap.TreeExplainer(model)

    print("Computing SHAP values...")
    shap_values = explainer.shap_values(X_test[:1000])  # subset for speed

    # Global importance
    shap.summary_plot(shap_values, X_test[:1000], show=False)
    plt.savefig(OUTPUT_DIR / "shap_summary.png")
    print("Saved: outputs/shap_summary.png")

    # Local explanation (one fraud case)
    print("Generating local explanation...")
    shap.force_plot(
        explainer.expected_value,
        shap_values[0],
        X_test[0],
        matplotlib=True,
        show=False
    )
    plt.savefig(OUTPUT_DIR / "shap_force.png")
    print("Saved: outputs/shap_force.png")


if __name__ == "__main__":
    main()