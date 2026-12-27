import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)

CSV_DIR = "result_csv"
MODEL_DIR = "model"
PLOT_DIR = "result_plot"
CLASS_NAMES = ["N (0)", "S (1)", "V (2)", "F (3)", "Q (4)"]


def test_model(model, test_df):
    X_test = test_df.drop(columns=["label"])
    y_test = test_df["label"]

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro F1-score: {macro_f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
    )
    report_df = pd.DataFrame(report).transpose()
    out_csv = os.path.join(CSV_DIR, "dt_evaluation.csv")
    report_df.to_csv(out_csv)
    print("Saved ->", out_csv)

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=CLASS_NAMES, cmap="Blues"
    )
    plt.title("Confusion Matrix - Decision Tree (ECG)")
    plt.tight_layout()

    out_plot = os.path.join(PLOT_DIR, "4_confusion_matrix.png")
    plt.savefig(out_plot, dpi=150)
    plt.close()
    print("Saved ->", out_plot)


if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    model = joblib.load(os.path.join(MODEL_DIR, "dt_model.pkl"))
    test_df = pd.read_csv(os.path.join(CSV_DIR, "test_data.csv"))
    test_model(model, test_df)