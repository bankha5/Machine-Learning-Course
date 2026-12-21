import os
import pandas as pd
from sklearn.model_selection import train_test_split
from load_data import get_ecg_data, CSV_DIR

TRAIN_CSV = os.path.join(CSV_DIR, "train_data.csv")
TEST_CSV = os.path.join(CSV_DIR, "test_data.csv")


def build_splits():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = get_ecg_data().dropna().drop_duplicates()

    X = df.drop(columns=["target"])
    y = df["target"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pd.concat([X_tr, y_tr], axis=1).to_csv(TRAIN_CSV, index=False)
    pd.concat([X_te, y_te], axis=1).to_csv(TEST_CSV, index=False)
    return X_tr, X_te, y_tr, y_te


def load_splits():
    if not (os.path.exists(TRAIN_CSV) and os.path.exists(TEST_CSV)):
        return build_splits()
    tr = pd.read_csv(TRAIN_CSV)
    te = pd.read_csv(TEST_CSV)
    return (
        tr.drop(columns=["target"]),
        te.drop(columns=["target"]),
        tr["target"],
        te["target"],
    )


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = build_splits()
    print("Train:", X_tr.shape, "| Test:", X_te.shape)