import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from preprocess import load_splits
from load_data import CSV_DIR
from plot_data import PLOT_DIR
from decision_tree import BASE_PKL, run_baseline
from fine_tune import BEST_PKL, run_tuning


def eval_one(model, X_te, y_te, tag):
    pred = model.predict(X_te)
    print(f"\n--- {tag} ---")
    print(classification_report(y_te, pred, digits=4, zero_division=0))

    cm = confusion_matrix(y_te, pred)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix ({tag})")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"06_cm_{tag}.png"), dpi=120)
    plt.close()

    return {
        "model": tag,
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "precision": round(precision_score(y_te, pred, average="macro", zero_division=0), 4),
        "recall": round(recall_score(y_te, pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_te, pred, average="macro", zero_division=0), 4),
        "depth": model.get_depth(),
        "leaves": model.get_n_leaves(),
    }


def run_test():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    _, X_te, _, y_te = load_splits()

    base_model = joblib.load(BASE_PKL) if os.path.exists(BASE_PKL) else run_baseline()
    best_model = joblib.load(BEST_PKL) if os.path.exists(BEST_PKL) else run_tuning()

    rows = [
        eval_one(base_model, X_te, y_te, "baseline"),
        eval_one(best_model, X_te, y_te, "tuned"),
    ]
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(CSV_DIR, "06_comparison.csv"), index=False)
    print("\n=== Comparison ===")
    print(comp.to_string(index=False))


if __name__ == "__main__":
    run_test()