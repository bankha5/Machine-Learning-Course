import os
import numpy as np
import pandas as pd

DATA_DIR = "ECG-dataset"
OUT_DIR = "results"

# create class info standard heartbeat
CLASS_INFO = {
    0: ["N", "Normal beat"],
    1: ["S", "Supraventricular premature beat"],
    2: ["V", "Premature ventricular contraction"],
    3: ["F", "Fusion of ventricular and normal beat"],
    4: ["Q", "Unclassifiable beat"],
}

def load_one_file(path):
    # Read raw CSV without headers
    df = pd.read_csv(path, header=None)
    return df

def load_all_data():
    tables = [] # hold individual dataframes
    file_list = sorted(os.listdir(DATA_DIR))

    # 1.Load and collect all .csv files from the dataset folder
    for file_name in file_list:
        if not file_name.lower().endswith(".csv"):
            continue # skip non-CSV files
        
        file_path = os.path.join(DATA_DIR, file_name)
        temp_df = load_one_file(file_path)
        tables.append(temp_df)
        print("Loaded file:", file_name, "->", len(temp_df), "rows")

    # 2. stack all DataFrames vertically and delete incomplete rows 
    df = pd.concat(tables, ignore_index=True).dropna()

    # 3. Assign readable column name
    # Reduce the column count by 1 since the last column is the target label
    n_points = df.shape[1] - 1
    columns = ["x" + str(i) for i in range(n_points)] + ["label"]
    df.columns = columns

    # Convert label from float to clean integer
    df["label"] = df["label"].astype(int)

    return df

if __name__ == "__main__": # This part of the code runs only when this file is executed directly.
    os.makedirs(OUT_DIR, exist_ok=True) # Create 'results' folder if dont have

    df = load_all_data()
    print("Data shape:", df.shape)
    print(df["label"].value_counts().sort_index()) # Count and sort 

    out_path = os.path.join(OUT_DIR, "ecg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)