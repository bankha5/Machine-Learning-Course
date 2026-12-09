import os
import pandas as pd
import matplotlib.pyplot as plt

# กำหนดโฟลเดอร์เก็บไฟล์ผลลัพธ์และรูปภาพ
OUT_DIR = "results"
FIG_DIR = "figures"


def plot_elbow():
    # 1. วาดกราฟเส้นแสดงค่า Elbow Method (หาจุดหักศอกของจำนวนกลุ่ม k)
    df = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    plt.figure(figsize=(6, 4))
    plt.plot(df["k"], df["inertia"], marker="o")
    plt.title("Elbow Method for Optimal k (ECG)")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "1_elbow_method.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_pca_clusters():
    # 2. วาดกราฟเปรียบเทียบคลาสจริง vs กลุ่มที่ K-Means จัดให้ (k = 5) บนแกน PCA 2 มิติ
    df = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # กราฟซ้าย: คลาสคำตอบจริง (0-4)
    axes[0].scatter(df["pc1"], df["pc2"], c=df["label"], cmap="tab10", alpha=0.5, s=8)
    axes[0].set_title("True Heartbeat Classes (PCA)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")

    # กราฟขวา: กลุ่มที่โมเดล K-Means แบ่งให้
    axes[1].scatter(df["pc1"], df["pc2"], c=df["cluster_k5"], cmap="viridis", alpha=0.5, s=8)
    axes[1].set_title("K-Means Clusters, k = 5 (PCA)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "2_cluster_pca_k5.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_tuning():
    # 3. วาดกราฟเส้นเปรียบเทียบคะแนน Silhouette ของ Scaler ทั้ง 3 แบบ
    df = pd.read_csv(os.path.join(OUT_DIR, "tuning_scaler_k.csv"))

    plt.figure(figsize=(7, 5))
    for scaler_name, group in df.groupby("scaler"):
        plt.plot(group["k"], group["silhouette"], marker="o", label=scaler_name)

    plt.title("Fine-Tuning: Effect of Scaler and k (ECG)")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "3_tuning_scaler_k.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


if __name__ == "__main__":
    # สร้างโฟลเดอร์ figures ถ้ายังไม่มี แล้ววาดกราฟทั้ง 3 รูป
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_elbow()
    plot_pca_clusters()
    plot_tuning()
    print("All figures saved successfully!")