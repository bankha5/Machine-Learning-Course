import os
import joblib

from load_data import load_all_data
from plot_data import plot_class_distribution, plot_sample_waveforms
from preprocess import split_data
from decision_tree import train_model, save_tree_plot
from dt_test import test_model
from fine_tune import run_fine_tune

CSV_DIR = "result_csv"
MODEL_DIR = "model"
PLOT_DIR = "result_plot"

if __name__ == "__main__":
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    print("\n--- [1/6] Loading Data ---")
    df = load_all_data()
    df.to_csv(os.path.join(CSV_DIR, "ecg_raw.csv"), index=False)

    print("\n--- [2/6] Plotting Raw Data ---")
    plot_class_distribution(df)
    plot_sample_waveforms(df)

    print("\n--- [3/6] Preprocessing & Splitting ---")
    train_df, test_df = split_data(df)
    train_df.to_csv(os.path.join(CSV_DIR, "train_data.csv"), index=False)
    test_df.to_csv(os.path.join(CSV_DIR, "test_data.csv"), index=False)

    print("\n--- [4/6] Training Decision Tree ---")
    model, feat_names = train_model(train_df)
    joblib.dump(model, os.path.join(MODEL_DIR, "dt_model.pkl"))
    save_tree_plot(model, feat_names)

    print("\n--- [5/6] Evaluating Model ---")
    test_model(model, test_df)

    print("\n--- [6/6] Fine-Tuning ---")
    run_fine_tune(train_df, test_df)

    print("\n=== All Steps Completed! ===")