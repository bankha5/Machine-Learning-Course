import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")


def get_ecg_data():
    os.makedirs(CSV_DIR, exist_ok=True)
    files = []
    for name in ["mitbih_train.csv", "mitbih_test.csv"]:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            files.append(pd.read_csv(p, header=None))

    if not files:
        raise FileNotFoundError("Put mitbih_train.csv or mitbih_test.csv in data_/")

    df = pd.concat(files, ignore_index=True)
    df.columns = [f"x{i}" for i in range(df.shape[1] - 1)] + ["target"]
    df["target"] = df["target"].astype(int)
    return df


if __name__ == "__main__":
    data = get_ecg_data()
    print("Shape:", data.shape)
    print(data["target"].value_counts().sort_index())
    data.describe().T.to_csv(os.path.join(CSV_DIR, "01_summary.csv"))