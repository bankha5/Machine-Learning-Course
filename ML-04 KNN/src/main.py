import os
from src.prepare_data import prepare_data
from src.train_knn import train_and_evaluate
from src.plot_results import generate_all_plots

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
PLOT_DIR = os.path.join(BASE_DIR, "plot_result")
RESULT_DIR = os.path.join(BASE_DIR, "result")


def run_all():
    os.makedirs(EVAL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    print("\n--- [1/3] Preparing Data ---")
    df, X_train, X_test, y_train, y_test = prepare_data()

    print("\n--- [2/3] Training & Evaluating KNN ---")
    results_df, best_k, best_w, y_pred = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    print("\n--- [3/3] Plotting Results ---")
    generate_all_plots(df, results_df, y_test, y_pred, best_k, best_w)

    print("\n=== All Steps Completed! ===")


if __name__ == "__main__":
    run_all()