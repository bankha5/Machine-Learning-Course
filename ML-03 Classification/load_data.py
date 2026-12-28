import os
import pandas as pd

DATA_DIR = "data"
OUT_DIR = "result_csv"

CLASS_INFO = {
    0: ["N", "Normal beat"],
    1: ["S", "Supraventricular premature beat"],
    2: ["V", "Premature ventricular contraction"],
    3: ["F", "Fusion of ventricular and normal beat"],
    4: ["Q", "Unclassifiable beat"],
}


def load_all_data():
    tables = []
    file_list = sorted(os.listdir(DATA_DIR))

    for file_name in file_list:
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
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_all_data()
    print("Total shape:", df.shape)
    print(df["label"].value_counts().sort_index())

    out_path = os.path.join(OUT_DIR, "ecg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)