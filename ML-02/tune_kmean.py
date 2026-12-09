import os
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# กำหนดโฟลเดอร์เก็บไฟล์ผลลัพธ์
OUT_DIR = "results"


def tune_scalers_and_k(X, k_min=2, k_max=6):
    # กำหนดตัวปรับมาตราส่วน (Scaler) 3 รูปแบบที่ต้องการเปรียบเทียบ
    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
    }

    rows = []
    for scaler_name, scaler in scalers.items():
        print(f"  Testing scaler: {scaler_name}...")
        X_scaled = scaler.fit_transform(X)

        for k in range(k_min, k_max + 1):
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            preds = km.fit_predict(X_scaled)

            # คำนวณคะแนน Silhouette (สุ่ม 3,000 ตัวอย่างเพื่อให้รันไว)
            sil = silhouette_score(
                X_scaled, preds, sample_size=min(3000, len(X_scaled)), random_state=42
            )
            rows.append({
                "scaler": scaler_name,
                "k": k,
                "silhouette": round(sil, 4),
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    # 1. โหลดข้อมูลดิบจากขั้นตอนที่ 1 (เพื่อนำมาลองปรับสเกลใหม่ทีละแบบ)
    in_path = os.path.join(OUT_DIR, "ecg_raw.csv")
    df = pd.read_csv(in_path)
    X = df.drop(columns=["label"]).values

    # 2. ทดลองปรับจูนพารามิเตอร์ Scaler และค่า k
    print("Fine-tuning Scaler and k values...")
    tuning_df = tune_scalers_and_k(X)

    # 3. บันทึกตารางผลลัพธ์ลง results/tuning_scaler_k.csv
    out_path = os.path.join(OUT_DIR, "tuning_scaler_k.csv")
    tuning_df.to_csv(out_path, index=False)
    print("Saved ->", out_path)