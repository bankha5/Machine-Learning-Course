import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# กำหนดโฟลเดอร์เก็บไฟล์ผลลัพธ์
OUT_DIR = "results"


def purity_score(y_true, y_pred):
    # สร้างตารางไขว้เพื่อนับจำนวนข้อมูลคลาสหลักในแต่ละกลุ่ม แล้วหารด้วยจำนวนข้อมูลทั้งหมด
    contingency = pd.crosstab(y_true, y_pred)
    return np.sum(np.amax(contingency.values, axis=0)) / np.sum(contingency.values)


def evaluate_models(X, res_df):
    y_true = res_df["label"].values
    models = [
        ("K-Means, k = 5", "5 Heartbeat Classes", "cluster_k5"),
        ("K-Means, k = 2", "Normal vs Abnormal", "cluster_k2"),
    ]

    rows = []
    for model_name, compared_with, col_name in models:
        preds = res_df[col_name].values

        # คำนวณตัวชี้วัดแบบไม่ใช้ Label (สุ่ม 5,000 ตัวอย่างสำหรับ Silhouette เพื่อให้รันไว)
        sil = silhouette_score(X, preds, sample_size=min(5000, len(X)), random_state=42)
        db = davies_bouldin_score(X, preds)

        # คำนวณตัวชี้วัดแบบเทียบกับ Label จริง
        ari = adjusted_rand_score(y_true, preds)
        nmi = normalized_mutual_info_score(y_true, preds)
        pur = purity_score(y_true, preds)

        rows.append({
            "Model": model_name,
            "Compared with": compared_with,
            "Silhouette": round(sil, 3),
            "Davies-Bouldin": round(db, 3),
            "ARI": round(ari, 3),
            "NMI": round(nmi, 3),
            "Purity": round(pur, 3),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    # 1. โหลดข้อมูลฟีเจอร์และผลการจัดกลุ่มจากขั้นตอนก่อนหน้า
    feat_path = os.path.join(OUT_DIR, "ecg_features.csv")
    res_path = os.path.join(OUT_DIR, "cluster_result.csv")

    X = pd.read_csv(feat_path).drop(columns=["label"]).values
    res_df = pd.read_csv(res_path)

    # 2. คำนวณคะแนนประเมินผลทั้ง 5 ตัวชี้วัด
    eval_df = evaluate_models(X, res_df)

    # 3. แสดงตารางผลลัพธ์ใน Terminal และบันทึกเป็นไฟล์ CSV
    print("\n=== Clustering Performance (ECG) ===")
    print(eval_df.to_string(index=False))
    print("====================================\n")

    out_path = os.path.join(OUT_DIR, "evaluation.csv")
    eval_df.to_csv(out_path, index=False)
    print("Saved ->", out_path)