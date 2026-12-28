import os
import pandas as pd

from load_data import load_all_data
from preprocess import scale_features
from k_mean import compute_elbow, run_clustering
from evaluation import evaluate_models
from tune_kmean import tune_scalers_and_k
from plot_result import plot_elbow, plot_pca_clusters, plot_tuning

OUT_DIR = "results"
FIG_DIR = "figures"


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    print("\n--- [Step 1/6] Loading Data ---")
    df_raw = load_all_data()
    df_raw.to_csv(os.path.join(OUT_DIR, "ecg_raw.csv"), index=False)

    print("\n--- [Step 2/6] Preprocessing Data ---")
    df_features = scale_features(df_raw)
    df_features.to_csv(os.path.join(OUT_DIR, "ecg_features.csv"), index=False)

    print("\n--- [Step 3/6] Running K-Means & PCA ---")
    X = df_features.drop(columns=["label"]).values
    elbow_df = compute_elbow(X)
    elbow_df.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    cluster_df = run_clustering(df_features)
    cluster_df.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    print("\n--- [Step 4/6] Evaluating Models ---")
    eval_df = evaluate_models(X, cluster_df)
    print(eval_df.to_string(index=False))
    eval_df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("\n--- [Step 5/6] Fine-Tuning Scaler and k ---")
    X_raw = df_raw.drop(columns=["label"]).values
    tuning_df = tune_scalers_and_k(X_raw)
    tuning_df.to_csv(os.path.join(OUT_DIR, "tuning_scaler_k.csv"), index=False)

    print("\n--- [Step 6/6] Plotting Figures ---")
    plot_elbow()
    plot_pca_clusters()
    plot_tuning()

    print("\n=== All Pipeline Steps Completed Successfully! ===")