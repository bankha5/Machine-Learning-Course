import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

CSV_DIR = "result_csv"
PLOT_DIR = "result_plot"


def run_fine_tune(train_df, test_df):
    X_train = train_df.drop(columns=["label"])
    y_train = train_df["label"]
    X_test = test_df.drop(columns=["label"])
    y_test = test_df["label"]

    depths = [5, 10, 15, 20, None]
    criteria = ["gini", "entropy"]
    rows = []

    for crit in criteria:
        for d in depths:
            print(f"Testing criterion={crit}, max_depth={d}...")
            model = DecisionTreeClassifier(
                criterion=crit, max_depth=d, random_state=42
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="macro")
            rows.append({
                "criterion": crit,
                "max_depth": str(d),
                "accuracy": round(acc, 4),
                "macro_f1": round(f1, 4),
            })

    res_df = pd.DataFrame(rows)
    out_csv = os.path.join(CSV_DIR, "fine_tune_result.csv")
    res_df.to_csv(out_csv, index=False)
    print("\nSaved ->", out_csv)
    print(res_df.to_string(index=False))

    plt.figure(figsize=(8, 4))
    for crit, group in res_df.groupby("criterion"):
        plt.plot(group["max_depth"], group["accuracy"], marker="o", label=crit)

    plt.title("Fine-Tuning Decision Tree: Accuracy vs max_depth")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_plot = os.path.join(PLOT_DIR, "5_fine_tune.png")
    plt.savefig(out_plot, dpi=150)
    plt.close()
    print("Saved ->", out_plot)


if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    train_df = pd.read_csv(os.path.join(CSV_DIR, "train_data.csv"))
    test_df = pd.read_csv(os.path.join(CSV_DIR, "test_data.csv"))
    run_fine_tune(train_df, test_df)