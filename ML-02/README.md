# ML-02: Unsupervised Learning — K-Means Clustering (ECG Heartbeat)

การทดลองจัดกลุ่มข้อมูลสัญญาณคลื่นไฟฟ้าหัวใจ (MIT-BIH Arrhythmia Database) ด้วยอัลกอริทึม **K-Means Clustering** โดยไม่มีการใช้เฉลย (Unsupervised Learning)

## 1. Dataset Overview
* **จำนวนข้อมูลทั้งหมด:** 21,892 ตัวอย่าง (จังหวะการเต้นของหัวใจ)
* **จำนวนคุณลักษณะ (Features):** 187 จุดสัญญาณ (`x0` – `x186`)
* **จำนวนคลาสจริง (5 ประเภท):**
  * `0 (N)`: Normal beat — 18,118 ตัวอย่าง
  * `1 (S)`: Supraventricular premature beat — 556 ตัวอย่าง
  * `2 (V)`: Premature ventricular contraction — 1,448 ตัวอย่าง
  * `3 (F)`: Fusion of ventricular and normal beat — 162 ตัวอย่าง
  * `4 (Q)`: Unclassifiable beat — 1,608 ตัวอย่าง

## 2. Project Structure
* `load_data.py` — โหลดไฟล์ `.csv` จาก `ECG-Dataset/` จัดระเบียบคอลัมน์ และบันทึกเป็น `results/ecg_raw.csv`
* `preprocess.py` — ปรับมาตราส่วนข้อมูลด้วย `StandardScaler` และบันทึกเป็น `results/ecg_features.csv`
* `k_mean.py` — คำนวณค่า Elbow Method ($k=2..8$), ฝึกโมเดล K-Means ($k=5$ และ $k=2$) และลดมิติด้วย PCA (2D)
* `evaluation.py` — ประเมินประสิทธิภาพการจัดกลุ่มด้วยตัวชี้วัด 5 ตัว (Silhouette, Davies-Bouldin, ARI, NMI, Purity)
* `tune_kmean.py` — เปรียบเทียบผลของการปรับสเกล (`standard`, `minmax`, `robust`) ร่วมกับค่า $k=2..6$
* `plot_result.py` — สร้างกราฟผลลัพธ์ทั้งหมดลงในโฟลเดอร์ `figures/`
* `k_cluster_run.py` — ไฟล์หลักสำหรับรันทุกขั้นตอนต่อเนื่องตั้งแต่ต้นจนจบ

## 3. How to Run
```bash
# สร้างและเปิดใช้งาน Virtual Environment
python -m venv .venv
.\.venv\Scripts\activate

# ติดตั้งไลบรารีที่จำเป็น
pip install -r requirements.txt

# รันโปรเจกต์ทั้งหมดในคำสั่งเดียว
python k_cluster_run.py
