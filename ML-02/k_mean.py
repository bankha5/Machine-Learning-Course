import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# กำหนดโฟลเดอร์เก็บไฟล์ผลลัพธ์
OUT_DIR = "results"


def compute_elbow(X, k_min=2, k_max=8):
    # ทดลองรัน K-Means ตั้งแต่ k=2 ถึง k=8 เพื่อเก็บค่า Inertia สำหรับวาดกราฟ Elbow
    rows = []
    for k in range(k_min, k_max + 1):
        print(f"  Running Elbow for k = {k}...")
        km = KMeans(n_clusters=k, n_init=5, random_state=42)
        km.fit(X)
        rows.append({"k": k, "inertia": km.inertia_})
    return pd.DataFrame(rows)


def run_clustering(df):
    # แยกเฉพาะคุณลักษณะ (ไม่รวม label) มาฝึกโมเดลจัดกลุ่ม
    X = df.drop(columns=["label"]).values

    # ฝึกโมเดล K-Means แบบ 5 กลุ่ม (เทียบตามคลาสจริง 0-4) และแบบ 2 กลุ่ม
    print("  Training K-Means (k = 5)...")
    km5 = KMeans(n_clusters=5, n_init=10, random_state=42)
    cluster_k5 = km5.fit_predict(X)

    print("  Training K-Means (k = 2)...")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=42)
    cluster_k2 = km2.fit_predict(X)

    # ลดมิติข้อมูลจาก 187 คอลัมน์ เหลือ 2 แกนหลัก (PC1, PC2) ด้วย PCA เพื่อใช้วาดกราฟ
    print("  Running PCA (2D)...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    var_ratio = pca.explained_variance_ratio_.sum() * 100
    print(f"  PCA explained variance (PC1 + PC2): {var_ratio:.1f}%")

    # รวมผลลัพธ์ทั้งหมดเป็นตารางเดียว
    result_df = pd.DataFrame({
        "pc1": X_pca[:, 0],
        "pc2": X_pca[:, 1],
        "label": df["label"].values,
        "cluster_k5": cluster_k5,
        "cluster_k2": cluster_k2,
    })
    return result_df


if __name__ == "__main__":
    # 1. โหลดข้อมูลที่ปรับสเกลแล้วจากขั้นตอนที่ 2
    in_path = os.path.join(OUT_DIR, "ecg_features.csv")
    df = pd.read_csv(in_path)
    X = df.drop(columns=["label"]).values

    # 2. คำนวณและบันทึกค่า Elbow Method
    elbow_df = compute_elbow(X)
    elbow_path = os.path.join(OUT_DIR, "elbow_result.csv")
    elbow_df.to_csv(elbow_path, index=False)
    print("Saved ->", elbow_path)

    # 3. จัดกลุ่มข้อมูลด้วย K-Means และลดมิติ PCA
    cluster_df = run_clustering(df)
    cluster_path = os.path.join(OUT_DIR, "cluster_result.csv")
    cluster_df.to_csv(cluster_path, index=False)
    print("Saved ->", cluster_path)