# ML-03-classification

โปรเจกต์ **ECG Heartbeat Classification** พัฒนาด้วยภาษา Python โดยใช้โมเดล **Decision Tree** เพื่อจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ออกเป็น 5 ประเภท ได้แก่ N, S, V, F และ Q ครอบคลุมตั้งแต่การโหลดข้อมูล การสร้างกราฟสำรวจข้อมูล การเตรียมข้อมูล การฝึกโมเดล การปรับจูนพารามิเตอร์ และการทดสอบประเมินผล โดยบันทึกผลลัพธ์เป็นไฟล์ `.csv` และแสดงผลด้วยกราฟ `.png`

## ข้อมูลชุดทดลองและการตั้งค่า (Dataset and Experiment Setup)

| รายการตั้งค่า (Setting) | รายละเอียด (Value) |
| :--- | :--- |
| **ชุดข้อมูล (Dataset)** | [ECG Heartbeat Categorization Dataset (MIT-BIH)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **ข้อมูลดิบ (Raw data)** | 109,446 แถว × 188 คอลัมน์ (`mitbih_train.csv`: 87,554 แถว, `mitbih_test.csv`: 21,892 แถว) |
| **ค่าว่าง (Missing values)** | ตรวจสอบและลบออกด้วย `dropna()` |
| **การเตรียมข้อมูล (Preprocessing)** | รวมไฟล์ CSV ชุดฝึกและชุดทดสอบ กำหนดชื่อคอลัมน์เป็น `x0`–`x186` และ `label` พร้อมแปลง `label` เป็นชนิด `int` |
| **คุณลักษณะ (Features)** | ค่าแอมพลิจูดของสัญญาณคลื่นหัวใจจำนวน 187 จุดเวลา (`x0`–`x186`) |
| **คลาสเป้าหมาย (Class label)** | 5 ประเภทการเต้นของหัวใจ: `0 (N)` = 90,589 · `1 (S)` = 2,779 · `2 (V)` = 7,236 · `3 (F)` = 803 · `4 (Q)` = 8,039 |
| **แบ่งข้อมูล Train / Test** | อัตราส่วน 80 / 20 แบบ Stratified, `random_state=42` (ชุดฝึก 87,556 แถว / ชุดทดสอบ 21,890 แถว) |
| **อัลกอริทึม (Algorithm)** | `DecisionTreeClassifier`, `random_state=42` |
| **โมเดลที่ทดสอบ (Models)** | โมเดลพื้นฐาน (`criterion=gini`, `max_depth=10`) และโมเดลที่ปรับจูนแล้ว (`criterion`, `max_depth`) |
| **การปรับจูน (Tuning)** | ทดลองค่า `criterion` (`gini`, `entropy`) × `max_depth` (`5`, `10`, `15`, `20`, `None`) รวม 10 ชุดพารามิเตอร์ |
| **ตัวชี้วัด (Metrics)** | Accuracy, Precision, Recall, F1-score (macro และ weighted), Confusion Matrix |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-03/
├── run_proj.py        # รันทุกขั้นตอนต่อเนื่องในครั้งเดียว
├── load_data.py       # ขั้นที่ 1: โหลดไฟล์ CSV -> result_csv/ecg_raw.csv
├── plot_data.py       # ขั้นที่ 2: สร้างกราฟสำรวจข้อมูล -> result_plot/1_*.png, 2_*.png
├── preprocess.py      # ขั้นที่ 3: แบ่งข้อมูล -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py   # ขั้นที่ 4: ฝึกโมเดลพื้นฐาน -> model/dt_model.pkl, result_plot/3_decision_tree.png
├── dt_test.py         # ขั้นที่ 5: ทดสอบและประเมินผล -> result_csv/dt_evaluation.csv, result_plot/4_confusion_matrix.png
├── fine_tune.py       # ขั้นที่ 6: ปรับจูนพารามิเตอร์ -> result_csv/fine_tune_result.csv, result_plot/5_fine_tune.png
├── requirements.txt   # รายชื่อไลบรารี Python ที่ต้องติดตั้ง
├── data/              # ข้อมูลดิบ: mitbih_train.csv, mitbih_test.csv
├── result_csv/        # ไฟล์ตารางผลลัพธ์ (.csv)
├── result_plot/       # ไฟล์กราฟและแผนภาพ (.png)
└── model/             # ไฟล์โมเดลที่ฝึกเสร็จแล้ว (.pkl)
```

แต่ละไฟล์สามารถรันแยกเดี่ยวได้ โดยต้องแน่ใจว่าได้รันขั้นตอนก่อนหน้าเพื่อให้มีไฟล์ `.csv` หรือ `.pkl` ที่ต้องใช้เรียบร้อยแล้ว

## ประสิทธิภาพการจำแนกประเภท (Classification Performance)

| โมเดล (Model) | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Precision (weighted) | Recall (weighted) | F1 (weighted) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree พื้นฐาน (`gini`, `depth=10`) | 0.9600 | 0.86 | 0.73 | 0.78 | 0.95 | 0.96 | 0.95 |
| **Decision Tree ปรับจูนที่ดีที่สุด (`entropy`, `depth=15`)** | **0.9623** | - | - | **0.8367** | - | - | - |

| คลาส (โมเดลพื้นฐาน) | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| N (0) - Normal beat | *(ดูจาก `dt_evaluation.csv`)* | - | - |
| S (1) - Supraventricular premature beat | *(ดูจาก `dt_evaluation.csv`)* | - | - |
| V (2) - Premature ventricular contraction | *(ดูจาก `dt_evaluation.csv`)* | - | - |
| F (3) - Fusion beat | *(ดูจาก `dt_evaluation.csv`)* | - | - |
| Q (4) - Unclassifiable beat | *(ดูจาก `dt_evaluation.csv`)* | - | - |

**สรุปผลเบื้องต้น:** โมเดล Decision Tree พื้นฐานให้ความแม่นยำ **96.0%** (Macro F1 = 0.78) จากชุดทดสอบ 21,890 แถว และเมื่อปรับจูนเป็น `criterion=entropy` กับ `max_depth=15` ความแม่นยำเพิ่มขึ้นเป็น **96.23%** และค่า Macro F1 เพิ่มขึ้นเป็น **0.8367**

<table>
  <tr>
    <td align="center" width="50%">
      <img src="result_plot/4_confusion_matrix.png" alt="Confusion matrix" width="100%" />
      <br />
      <b>Confusion Matrix (โมเดลพื้นฐาน)</b><br />
      แสดงผลการทำนายเทียบกับคลาสจริงของชุดทดสอบทั้ง 21,890 แถว
    </td>
    <td align="center" width="50%">
      <img src="result_plot/3_decision_tree.png" alt="Decision tree structure" width="100%" />
      <br />
      <b>โครงสร้าง Decision Tree (3 ระดับบนสุด)</b><br />
      แสดงกฎการแตกกิ่งหลักที่โมเดลเรียนรู้จากสัญญาณคลื่นหัวใจ
    </td>
  </tr>
</table>

## การปรับจูนพารามิเตอร์ (Fine-Tuning Decision Tree Parameters)

| พารามิเตอร์ (Parameter) | ค่าที่ทดสอบ (Values tested) | ผลกระทบต่อโมเดล (Effect on result) |
| :--- | :--- | :--- |
| `max_depth` | `5`, `10`, `15`, `20`, `None` | มีผลมากที่สุด ต้นไม้ตื้น (`depth=5`) เกิด underfit (Accuracy `0.9252` เมื่อใช้ `entropy`) ส่วน `depth=15` ให้ผลดีที่สุด (`0.9623`) หากลึกกว่านี้ (`20`, `None`) ความแม่นยำจะลดลงเล็กน้อย |
| `criterion` | `gini`, `entropy` | `entropy` ให้ผลดีกว่า `gini` เมื่อไม่จำกัดความลึก (`depth=None`) โดยได้ Accuracy `0.9591` เทียบกับ `0.9568` และ Macro F1 `0.8199` เทียบกับ `0.8105` |

**ผลการทดลองปรับจูน (`fine_tune.py`):**

| Criterion | max_depth | Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: |
| gini | None | 0.9568 | 0.8105 |
| entropy | 5 | 0.9252 | 0.6563 |
| entropy | 10 | 0.9597 | 0.8206 |
| **entropy** | **15** | **0.9623** | **0.8367** |
| entropy | 20 | 0.9597 | 0.8227 |
| entropy | None | 0.9591 | 0.8199 |

**พารามิเตอร์ที่ดีที่สุด:** `criterion=entropy`, `max_depth=15` (Test accuracy = `0.9623`, Macro F1 = `0.8367`)

**ข้อสรุป:** การควบคุมความลึกของต้นไม้เป็นปัจจัยสำคัญที่สุดในการปรับจูน โดยความแม่นยำสูงสุดอยู่ที่ `max_depth=15` และลดลงเล็กน้อยเมื่อต้นไม้ลึกขึ้นเนื่องจากเกิด Overfitting

<table>
  <tr>
    <td align="center" width="50%">
      <img src="result_plot/5_fine_tune.png" alt="Fine tuning accuracy vs max depth" width="100%" />
      <br />
      <b>Accuracy เทียบกับ max_depth</b><br />
      เปรียบเทียบประสิทธิภาพระหว่าง `gini` และ `entropy` ในแต่ละระดับความลึก
    </td>
    <td align="center" width="50%">
      <img src="result_plot/2_sample_waveforms.png" alt="Average ECG waveforms" width="100%" />
      <br />
      <b>กราฟคลื่นไฟฟ้าหัวใจเฉลี่ยแต่ละคลาส</b><br />
      แสดงความแตกต่างของลักษณะสัญญาณทั้ง 5 ประเภท
    </td>
  </tr>
</table>

## เครื่องมือที่ใช้ (Tech Stack)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![joblib](https://img.shields.io/badge/joblib-2C5BB4?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้งบน Windows (Installation on Windows)

รันคำสั่ง PowerShell ต่อไปนี้ภายในโฟลเดอร์โปรเจกต์

**1. เตรียมสภาพแวดล้อม (Set Up)**
```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**2. ติดตั้งไลบรารี (Install)**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. เตรียมข้อมูล (Dataset)**

ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แตกไฟล์แล้วนำไปวางที่ตำแหน่งนี้:
```text
data/mitbih_train.csv
data/mitbih_test.csv
```
ไฟล์ CSV ดิบไม่ได้รวมอยู่ใน Repository นี้ (ถูกกันไว้ด้วย `.gitignore`) เนื่องจากมีขนาดใหญ่เกินข้อจำกัดของ GitHub (100 MB)

**4. รันโปรเจกต์ (Run)**
```powershell
.\.venv\Scripts\python.exe run_proj.py
```

หรือรันแยกทีละไฟล์ตามต้องการ เช่น:
```powershell
.\.venv\Scripts\python.exe fine_tune.py
.\.venv\Scripts\python.exe dt_test.py
```

## สรุป (Summary)

โมเดล Decision Tree สามารถจำแนกสัญญาณคลื่นไฟฟ้าหัวใจออกเป็น 5 ประเภท (`N`, `S`, `V`, `F`, `Q`) ได้ด้วยความแม่นยำ **96.23%** และค่า **Macro F1 = 0.8367** หลังการปรับจูน (`criterion=entropy`, `max_depth=15`) เนื่องจากชุดข้อมูลมีความไม่สมดุลของคลาส (คลาส `0` มีถึง 90,589 แถว ขณะที่คลาส `3` มีเพียง 803 แถว) จึงควรพิจารณาค่า Macro F1 ควบคู่กับ Accuracy และการจำกัดความลึกของต้นไม้ช่วยลดปัญหา Overfitting และทำให้โมเดลทำนายข้อมูลใหม่ได้ดีขึ้น

## เอกสารอ้างอิง (References)

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG Heartbeat Classification: A Deep Transferable Representation. *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), pp. 45–50.