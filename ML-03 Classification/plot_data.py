import os
import pandas as pd
import matplotlib.pyplot as plt

CSV_DIR = "result_csv"
PLOT_DIR = "result_plot"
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


if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(CSV_DIR, "ecg_raw.csv"))
    plot_class_distribution(df)
    plot_sample_waveforms(df)