import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

OUT_DIR = "results"


def scale_features(df):
    X = df.drop(columns=["label"])
    y = df["label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    df_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    df_scaled["label"] = y.values
    return df_scaled


if __name__ == "__main__":
    in_path = os.path.join(OUT_DIR, "ecg_raw.csv")
    df = pd.read_csv(in_path)
    print("Loaded raw data:", df.shape)

    df_features = scale_features(df)
    print("Scaled features shape:", df_features.shape)

    out_path = os.path.join(OUT_DIR, "ecg_features.csv")
    df_features.to_csv(out_path, index=False)
    print("Saved ->", out_path)