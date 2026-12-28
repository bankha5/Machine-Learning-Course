# ML-04-KNN

โปรเจกต์ **ECG Heartbeat Classification (KNN)** พัฒนาด้วยภาษา Python โดยใช้โมเดล **k-Nearest Neighbors (KNN)** เพื่อจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ออกเป็น 5 ประเภท ได้แก่ N, S, V, F และ Q ครอบคลุมตั้งแต่การโหลดและเตรียมข้อมูล การปรับมาตราส่วนข้อมูล การปรับจูนค่า `k` และ `weights` การประเมินผล และการสร้างกราฟ โดยบันทึกผลลัพธ์เป็นไฟล์ `.csv` และ `.png`

## ข้อมูลชุดทดลองและการตั้งค่า (Dataset and Experiment Setup)

| รายการตั้งค่า (Setting) | รายละเอียด (Value) |
| :--- | :--- |
| **ชุดข้อมูล (Dataset)** | [ECG Heartbeat Categorization Dataset (MIT-BIH)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **ข้อมูลดิบ (Raw data)** | 109,446 แถว × 188 คอลัมน์ (`mitbih_train.csv`: 87,554 แถว, `mitbih_test.csv`: 21,892 แถว) |
| **ค่าว่าง (Missing values)** | ตรวจสอบและลบออกด้วย `dropna()` |
| **การเตรียมข้อมูล (Preprocessing)** | รวมไฟล์ CSV ชุดฝึกและชุดทดสอบ กำหนดชื่อคอลัมน์เป็น `x0`–`x186` และ `label` พร้อมแปลง `label` เป็นชนิด `int` |
| **การปรับมาตราส่วน (Scaling)** | `StandardScaler` (fit เฉพาะชุด Train และ transform ทั้ง Train / Test) |
| **คุณลักษณะ (Features)** | ค่าแอมพลิจูดของสัญญาณคลื่นหัวใจจำนวน 187 จุดเวลา (`x0`–`x186`) |
| **คลาสเป้าหมาย (Class label)** | 5 ประเภทการเต้นของหัวใจ: `0 (N)` · `1 (S)` · `2 (V)` · `3 (F)` · `4 (Q)` |
| **แบ่งข้อมูล Train / Test** | อัตราส่วน 80 / 20 แบบ Stratified, `random_state=42` (ชุดฝึก 87,556 แถว / ชุดทดสอบ 21,890 แถว) |
| **อัลกอริทึม (Algorithm)** | `KNeighborsClassifier` (`metric='euclidean'`) |
| **การปรับจูน (Tuning)** | ทดลองค่า `k` (`1`, `3`, `5`, `7`, `9`) × `weights` (`uniform`, `distance`) รวม 10 ชุดพารามิเตอร์ |
| **ตัวชี้วัด (Metrics)** | Accuracy, Precision, Recall, F1-score (macro และ weighted), Confusion Matrix |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-04 KNN/
|-- KNN_main.py              # รันทุกขั้นตอนต่อเนื่องในครั้งเดียว
|-- src/
|   |-- main.py              # ควบคุมลำดับการทำงานทั้งหมด
|   |-- prepare_data.py      # โหลด รวม ลบค่าว่าง แบ่งข้อมูล และปรับสเกล (StandardScaler)
|   |-- train_knn.py         # ปรับจูนค่า K / weights ฝึกโมเดล และประเมินผล
|   `-- plot_results.py      # สร้างกราฟผลลัพธ์ทั้งหมด
|-- data/
|   |-- mitbih_train.csv     # ข้อมูลดิบ (ถูกกันไว้ด้วย .gitignore)
|   `-- mitbih_test.csv      # ข้อมูลดิบ (ถูกกันไว้ด้วย .gitignore)
|-- evaluation/              # ไฟล์ตารางผลประเมินและผลจูน (knn_metrics.csv, knn_tuning.csv)
|-- plot_result/             # ไฟล์กราฟผลลัพธ์ (.png)
|-- result/                  # ข้อมูลที่เตรียมแล้วและผลการทำนาย (test_predictions.csv)
|-- requirements.txt         # รายชื่อไลบรารี Python ที่ต้องติดตั้ง
|-- .gitignore               # กันไฟล์ข้อมูลดิบขนาดใหญ่และไฟล์ระบบ
`-- README.md
```

## ประสิทธิภาพการจำแนกประเภท (Classification Performance)

**สรุปผลโมเดลที่ดีที่สุด (`k=3`, `weights=distance`, `metric=euclidean`):**

| คลาส (Class) | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| N (0) - Normal beat | 0.9815 | 0.9929 | 0.9872 | 18,118 |
| S (1) - Supraventricular premature beat | 0.8848 | 0.7320 | 0.8012 | 556 |
| V (2) - Premature ventricular contraction | 0.9411 | 0.9060 | 0.9232 | 1,447 |
| F (3) - Fusion beat | 0.8380 | 0.7391 | 0.7855 | 161 |
| Q (4) - Unclassifiable beat | 0.9891 | 0.9633 | 0.9761 | 1,608 |
| **Accuracy** | - | - | **0.9765** | **21,890** |
| **Macro avg** | **0.9269** | **0.8667** | **0.8946** | **21,890** |
| **Weighted avg** | **0.9759** | **0.9765** | **0.9759** | **21,890** |

**สรุปผลเบื้องต้น:** โมเดล KNN ที่ดีที่สุด (`k=3`, `weights=distance`) ให้ความแม่นยำ **97.65%** และค่า **Macro F1 = 0.8946** บนชุดทดสอบ 21,890 แถว ซึ่งสูงกว่า Decision Tree ใน ML-03 (`96.23%`, Macro F1 = `0.8367`) อย่างชัดเจน

<table>
  <tr>
    <td align="center" width="50%">
      <img src="plot_result/4_confusion_matrix.png" alt="Confusion matrix" width="100%" />
      <br />
      <b>Confusion Matrix (k=3, weights=distance)</b><br />
      แสดงผลการทำนายเทียบกับคลาสจริงของชุดทดสอบทั้ง 21,890 แถว
    </td>
    <td align="center" width="50%">
      <img src="plot_result/3