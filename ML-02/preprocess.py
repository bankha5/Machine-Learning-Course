import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

# กำหนดโฟลเดอร์เก็บไฟล์ผลลัพธ์
OUT_DIR = "results"


def scale_features(df):
    # แยกคอลัมน์คุณลักษณะ (x0 - x186) ออกจากคอลัมน์คำตอบ (label)
    X = df.drop(columns=["label"])
    y = df["label"]

    # ปรับมาตราส่วนข้อมูลด้วย StandardScaler (ให้ค่าเฉลี่ย = 0, ส่วนเบี่ยงเบนมาตรฐาน = 1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # นำข้อมูลที่ปรับสเกลแล้วกลับมารวมเป็นตารางเดียวกับ label
    df_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    df_scaled["label"] = y.values
    return df_scaled


if __name__ == "__main__":
    # 1. โหลดข้อมูลดิบจากขั้นตอนที่ 1
    in_path = os.path.join(OUT_DIR, "ecg_raw.csv")
    df = pd.read_csv(in_path)
    print("Loaded raw data:", df.shape)

    # 2. ปรับมาตราส่วนข้อมูล
    df_features = scale_features(df)
    print("Scaled features shape:", df_features.shape)

    # 3. บันทึกไฟล์ลง results/ecg_features.csv
    out_path = os.path.join(OUT_DIR, "ecg_features.csv")
    df_features.to_csv(out_path, index=False)
    print("Saved ->", out_path)