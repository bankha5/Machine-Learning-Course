import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "result")


def prepare_data(test_size=0.2):
    os.makedirs(RESULT_DIR, exist_ok=True)
    tables = []

    for file_name in sorted(os.listdir(DATA_DIR)):
        if not file_name.lower().endswith(".csv"):
            continue
        file_path = os.path.join(DATA_DIR, file_name)
        temp_df = pd.read_csv(file_path, header=None)
        tables.append(temp_df)
        print("Loaded file:", file_name, "->", temp_df.shape)

    df = pd.concat(tables, ignore_index=True).dropna()
    n_features = df.shape[1] - 1
    df.columns = ["x" + str(i) for i in range(n_features)] + ["label"]
    df["label"] = df["label"].astype(int)

    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    df.to_csv(os.path.join(RESULT_DIR, "ecg_raw.csv"), index=False)

    print("Total shape:", df.shape)
    print(df["label"].value_counts().sort_index())
    print("Train shape:", X_train_scaled.shape)
    print("Test shape:", X_test_scaled.shape)

    return df, X_train_scaled, X_test_scaled, y_train.values, y_test.values