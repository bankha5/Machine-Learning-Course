import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_data import get_ecg_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
LABELS = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}


def make_plots():
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = get_ecg_data()

    counts = df["target"].value_counts().sort_index()
    names = [LABELS.get(int(k), str(k)) for k in counts.index]
    plt.figure(figsize=(7, 4))
    plt.bar(names, counts.values)
    plt.title("ECG Class Counts")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "02_class_counts.png"), dpi=120)
    plt.close()

    feats = [c for c in df.columns if c != "target"]
    means = df.groupby("target")[feats].mean()
    plt.figure(figsize=(9, 4))
    for k, row in means.iterrows():
        plt.plot(row.values, label=LABELS.get(int(k), str(k)))
    plt.title("Average ECG Signal by Class")
    plt.xlabel("Sample Point")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "02_avg_signal.png"), dpi=120)
    plt.close()


if __name__ == "__main__":
    make_plots()
    print("Saved plots in result_plot/")