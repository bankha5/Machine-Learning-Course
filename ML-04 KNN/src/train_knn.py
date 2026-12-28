import os
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
RESULT_DIR = os.path.join(BASE_DIR, "result")
CLASS_NAMES = ["N (0)", "S (1)", "V (2)", "F (3)", "Q (4)"]


def train_and_evaluate(X_train, X_test, y_train, y_test):
    os.makedirs(EVAL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    k_values = [1, 3, 5, 7, 9]
    weights_list = ["uniform", "distance"]
    rows = []

    best_acc = -1
    best_k = 5
    best_w = "uniform"
    best_pred = None

    for w in weights_list:
        for k in k_values:
            print(f"Testing k={k}, weights={w}...")
            model = KNeighborsClassifier(
                n_neighbors=k,
                weights=w,
                metric="euclidean",
                n_jobs=-1,
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="macro")
            rows.append({
                "weights": w,
                "k": k,
                "accuracy": round(acc, 4),
                "macro_f1": round(f1, 4),
            })

            if acc > best_acc:
                best_acc = acc
                best_k = k
                best_w = w
                best_pred = y_pred

    results_df = pd.DataFrame(rows)
    tuning_path = os.path.join(EVAL_DIR, "knn_tuning.csv")
    results_df.to_csv(tuning_path, index=False)
    print("\nSaved ->", tuning_path)
    print(results_df.to_string(index=False))

    print(f"\nBest Model: k={best_k}, weights={best_w}, accuracy={best_acc:.4f}")
    print(classification_report(y_test, best_pred, target_names=CLASS_NAMES))

    report = classification_report(
        y_test, best_pred, target_names=CLASS_NAMES, output_dict=True
    )
    report_path = os.path.join(EVAL_DIR, "knn_metrics.csv")
    pd.DataFrame(report).transpose().to_csv(report_path)
    print("Saved ->", report_path)

    pred_df = pd.DataFrame({"y_true": y_test, "y_pred": best_pred})
    pred_path = os.path.join(RESULT_DIR, "test_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print("Saved ->", pred_path)

    return results_df, best_k, best_w, best_pred