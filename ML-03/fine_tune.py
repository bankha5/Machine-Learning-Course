import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from preprocess import load_splits
from load_data import CSV_DIR
from plot_data import PLOT_DIR
from decision_tree import MODEL_DIR

BEST_PKL = os.path.join(MODEL_DIR, "dt_best.pkl")


def run_tuning():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    X_tr, _, y_tr, _ = load_splits()

    grid_params = {
    "criterion": ["gini", "entropy"],
    "max_depth": [6, 10, 15, None],
    "min_samples_leaf": [1, 10, 20],
}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid=grid_params,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_tr, y_tr)

    best_clf = search.best_estimator_
    print("Best params:", search.best_params_)
    print(f"Best CV Acc: {search.best_score_:.4f}")

    res_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    res_df.to_csv(os.path.join(CSV_DIR, "05_grid_results.csv"), index=False)

    top_imp = (
        pd.Series(best_clf.feature_importances_, index=X_tr.columns)
        .sort_values(ascending=False)
        .head(15)
        .iloc[::-1]
    )
    plt.figure(figsize=(8, 5))
    plt.barh(top_imp.index, top_imp.values)
    plt.title("Top 15 ECG Features (Tuned Tree)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_top_features.png"), dpi=120)
    plt.close()

    joblib.dump(best_clf, BEST_PKL)
    return best_clf


if __name__ == "__main__":
    run_tuning()