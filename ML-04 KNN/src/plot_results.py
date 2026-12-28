import os
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOT_DIR = os.path.join(BASE_DIR, "plot_result")
CLASS_NAMES = ["N (0)", "S (1)", "V (2)", "F (3)", "Q (4)"]


def plot_class_distribution(df):
    counts = df["label"].value_counts().sort_index()
    plt.figure(figsize=(7, 4))
    plt.bar(CLASS_NAMES, counts.values, color="steelblue")
    plt.title("ECG Heartbeat Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "1_class_distribution.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_sample_waveforms(df):
    feature_cols = [c for c in df.columns if c.startswith("x")]
    plt.figure(figsize=(10, 5))
    for label in sorted(df["label"].unique()):
        mean_wave = df[df["label"] == label][feature_cols].mean().values
        plt.plot(mean_wave, label=CLASS_NAMES[label])
    plt.title("Average ECG Waveform per Class")
    plt.xlabel("Time Step")
    plt.ylabel("Normalized Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "2_sample_waveforms.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_tuning(results_df):
    plt.figure(figsize=(8, 4))
    for w, group in results_df.groupby("weights"):
        plt.plot(group["k"], group["accuracy"], marker="o", label=w)
    plt.title("KNN Tuning: Accuracy vs K")
    plt.xlabel("K (n_neighbors)")
    plt.ylabel("Accuracy")
    plt.xticks(sorted(results_df["k"].unique()))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "3_knn_tuning.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_confusion_matrix(y_test, y_pred, best_k, best_w):
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=CLASS_NAMES, cmap="Blues"
    )
    plt.title(f"Confusion Matrix - KNN (k={best_k}, weights={best_w})")
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "4_confusion_matrix.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def generate_all_plots(df, results_df, y_test, y_pred, best_k, best_w):
    os.makedirs(PLOT_DIR, exist_ok=True)
    plot_class_distribution(df)
    plot_sample_waveforms(df)
    plot_tuning(results_df)
    plot_confusion_matrix(y_test, y_pred, best_k, best_w)