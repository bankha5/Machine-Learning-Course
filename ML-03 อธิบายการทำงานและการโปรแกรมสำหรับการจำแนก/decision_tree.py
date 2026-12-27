import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

CSV_DIR = "result_csv"
MODEL_DIR = "model"
PLOT_DIR = "result_plot"
CLASS_NAMES = ["N (0)", "S (1)", "V (2)", "F (3)", "Q (4)"]


def train_model(train_df, criterion="gini", max_depth=10):
    X_train = train_df.drop(columns=["label"])
    y_train = train_df["label"]

    model = DecisionTreeClassifier(
        criterion=criterion, max_depth=max_depth, random_state=42
    )
    model.fit(X_train, y_train)
    return model, X_train.columns


def save_tree_plot(model, feature_names):
    plt.figure(figsize=(16, 8))
    plot_tree(
        model,
        max_depth=3,
        feature_names=feature_names,
        class_names=CLASS_NAMES,
        filled=True,
        fontsize=7,
    )
    plt.title("Decision Tree Structure (Top 3 Levels)")
    plt.tight_layout()

    out_path = os.path.join(PLOT_DIR, "3_decision_tree.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(CSV_DIR, "train_data.csv"))
    model, feat_names = train_model(train_df)

    model_path = os.path.join(MODEL_DIR, "dt_model.pkl")
    joblib.dump(model, model_path)
    print("Saved model ->", model_path)

    save_tree_plot(model, feat_names)