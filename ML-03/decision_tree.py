import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
from preprocess import load_splits
from load_data import CSV_DIR

MODEL_DIR = "model"
BASE_PKL = os.path.join(MODEL_DIR, "dt_base.pkl")


def run_baseline():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)

    X_tr, X_te, y_tr, y_te = load_splits()
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_tr, y_tr)

    tr_acc = accuracy_score(y_tr, clf.predict(X_tr))
    te_pred = clf.predict(X_te)
    te_acc = accuracy_score(y_te, te_pred)
    te_f1 = f1_score(y_te, te_pred, average="macro", zero_division=0)

    print(f"Baseline -> Train Acc: {tr_acc:.4f} | Test Acc: {te_acc:.4f} | Test F1: {te_f1:.4f}")

    out = pd.DataFrame([{
        "model": "baseline",
        "train_acc": round(tr_acc, 4),
        "test_acc": round(te_acc, 4),
        "test_f1": round(te_f1, 4),
        "depth": clf.get_depth(),
        "leaves": clf.get_n_leaves(),
    }])
    out.to_csv(os.path.join(CSV_DIR, "04_baseline.csv"), index=False)
    joblib.dump(clf, BASE_PKL)
    return clf


if __name__ == "__main__":
    run_baseline()