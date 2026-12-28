import os
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_DIR = "result_csv"


def split_data(df, test_size=0.2):
    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    train_df = X_train.copy()
    train_df["label"] = y_train.values

    test_df = X_test.copy()
    test_df["label"] = y_test.values
    return train_df, test_df


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(CSV_DIR, "ecg_raw.csv"))
    train_df, test_df = split_data(df)

    train_path = os.path.join(CSV_DIR, "train_data.csv")
    test_path = os.path.join(CSV_DIR, "test_data.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("Train shape:", train_df.shape, "-> Saved", train_path)
    print("Test shape:", test_df.shape, "-> Saved", test_path)