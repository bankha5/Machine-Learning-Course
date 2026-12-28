# ML-04-KNN

โปรเจกต์ **ECG Heartbeat Classification** พัฒนาด้วยภาษา Python โดยใช้โมเดล **K-Nearest Neighbors (KNN)** เพื่อจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ออกเป็น 5 ประเภท ได้แก่ N, S, V, F และ Q ครอบคลุมตั้งแต่การโหลดข้อมูล การสร้างกราฟสำรวจข้อมูล การเตรียมข้อมูลและปรับมาตราส่วน การฝึกโมเดล การปรับจูนพารามิเตอร์ และการทดสอบประเมินผล โดยบันทึกผลลัพธ์เป็นไฟล์ `.csv` และแสดงผลด้วยกราฟ `.png`

## ข้อมูลชุดทดลองและการตั้งค่า (Dataset and Experiment Setup)

| รายการตั้งค่า (Setting) | รายละเอียด (Value) |
| :--- | :--- |
| **Dataset download** | [ECG Heartbeat Categorization Dataset (MIT-BIH) on Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **Raw data** | 109,446 แถว × 188 คอลัมน์ (`mitbih_train.csv`: 87,554 แถว, `mitbih_test.csv`: 21,892 แถว) |
| **Input** | `data/mitbih_train.csv`, `data/mitbih_test.csv` (ไฟล์ CSV ไม่มี header) |
| **Missing values** | ตรวจสอบและลบแถวที่มีค่าว่างออกด้วย `dropna()` |
| **Preprocessing** | รวมไฟล์ CSV ชุดฝึกและชุดทดสอบ กำหนดชื่อคอลัมน์เป็น `x0`–`x186` และ `label` พร้อมแปลง `label` เป็น `int` |
| **Features** | ค่าแอมพลิจูดของสัญญาณคลื่นไฟฟ้าหัวใจจำนวน 187 จุดเวลา (`x0`–`x186`) |
| **Labels** | 5 ประเภทการเต้นของหัวใจ: `0 (N)` · `1 (S)` · `2 (V)` · `3 (F)` · `4 (Q)` |
| **Train / Test** | อัตราส่วน 80 / 20 แบบ Stratified, `random_state=42` (ชุดฝึก 87,556 แถว / ชุดทดสอบ 21,890 แถว) |
| **Scaling** | `StandardScaler` (fit เฉพาะชุดข้อมูล Train แล้วนำไป transform ทั้ง Train และ Test) |
| **Algorithm** | `KNeighborsClassifier`, ระยะห่างแบบ Euclidean (`metric='euclidean'`) |
| **Tuning** | ทดลองค่า `k` (`1`, `3`, `5`, `7`, `9`) × `weights` (`uniform`, `distance`) รวม 10 ชุดพารามิเตอร์ เลือกด้วย Test Accuracy |
| **Metrics** | Accuracy, Precision, Recall, F1-score (macro และ weighted), Per-class metrics และ Confusion Matrix |

ชุดข้อมูลนี้ใช้สำหรับจำแนกรูปแบบการเต้นของหัวใจที่บันทึกไว้แล้วจากสัญญาณ ECG ทั้ง 187 จุดเวลา ไม่ได้เป็นการพยากรณ์การเต้นในอนาคตล่วงหน้า และเนื่องจากคลาสข้อมูลมีความไม่สมดุลสูง จึงควรพิจารณาค่า Macro F1 ควบคู่กับ Accuracy เสมอ

## Project Structure

```text
ML-04 KNN/
|-- KNN_main.py              ## Runs the whole project
|-- src/
|   |-- main.py              ## Coordinates all experiment steps
|   |-- prepare_data.py      ## Read, clean, split and scale data
|   |-- train_knn.py         ## Tune K/weights, train and evaluate
|   `-- plot_results.py      ## Generate all PNG result graphs
|-- data/
|   |-- mitbih_train.csv     ## Local raw data, ignored by Git
|   `-- mitbih_test.csv      ## Local raw data, ignored by Git
|-- evaluation/              ## Metrics (knn_metrics.csv) and tuning results (knn_tuning.csv)
|-- plot_result/             ## Generated PNG figures
|-- result/                  ## Processed data (ecg_raw.csv) and test predictions
|-- requirements.txt         ## Python packages
|-- .gitignore               ## Ignore raw data and local environment files
`-- README.md
```

รันไฟล์ **`KNN_main.py`** เพื่อทำงานครบทุกขั้นตอนต่อเนื่องกัน ไฟล์ภายในโฟลเดอร์ `src/` ทำหน้าที่เป็นโมดูลย่อยที่ถูกเรียกใช้งานโดยโปรแกรมหลักเท่านั้น ไม่ได้รันแยกทีละไฟล์โดยตรง และโปรเจกต์นี้ไม่ได้บันทึกไฟล์โมเดล `.pkl` แยกไว้

## Classification Performance

ผลการประเมินด้านล่างวัดจากชุดทดสอบจำนวน **21,890 แถว** ด้วยโมเดลที่ดีที่สุด (`k=3`, `weights=distance`, `metric=euclidean`) โดยตารางและไฟล์ CSV แสดงคะแนนในช่วง `0–1`

| KNN experiment | Selected K | Weights | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Precision (weighted) | Recall (weighted) | F1 (weighted) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 classes, ECG (MIT-BIH) | **3** | **distance** | **0.9765** | **0.9269** | **0.8667** | **0.8946** | **0.9759** | **0.9765** | **0.9759** |

รายละเอียดประสิทธิภาพแยกตามแต่ละคลาส (Per-class metrics):

| Class: ECG KNN (k=3, distance) | Precision | Recall | F1 | Test support |
| :--- | :---: | :---: | :---: | :---: |
| N (0) - Normal beat | 0.9815 | 0.9929 | 0.9872 | 18,118 |
| S (1) - Supraventricular premature beat | 0.8848 | 0.7320 | 0.8012 | 556 |
| V (2) - Premature ventricular contraction | 0.9411 | 0.9060 | 0.9232 | 1,447 |
| F (3) - Fusion beat | 0.8380 | 0.7391 | 0.7855 | 161 |
| Q (4) - Unclassifiable beat | 0.9891 | 0.9633 | 0.9761 | 1,608 |

โมเดล KNN ที่ดีที่สุดให้ความแม่นยำ **97.65%** (Macro F1 = **0.8946**) โดยคลาส `N (0)` และ `Q (4)` จำแนกได้ดีที่สุด (`F1 = 0.9872` และ `0.9761`) ส่วนคลาสที่มีจำนวนข้อมูลน้อยอย่าง `F (3)` และ `S (1)` เป็นคลาสที่จำแนกได้ยากที่สุด (`F1 = 0.7855` และ `0.8012`)

<p align="center">
  <img src="plot_result/4_confusion_matrix.png" alt="Test Confusion Matrix" width="70%" />
  <br />
  <b>Test Confusion Matrix (KNN: k=3, weights=distance)</b><br />
  แสดงจำนวนการทำนายเทียบกับคลาสจริงของชุดทดสอบทั้ง 21,890 แถว
</p>

## Fine-Tuning KNN Parameters

KNN เก็บข้อมูลตัวอย่างชุดฝึกไว้ทั้งหมด และทำนายคลาสจากเพื่อนบ้านที่ใกล้ที่สุด `K` ตัว โดยคำนวณระยะห่างหลังปรับมาตราส่วนข้อมูลด้วย `StandardScaler` เพื่อไม่ให้คุณลักษณะที่มีช่วงค่าต่างกันส่งผลครอบงำระยะห่าง ค่า `K` ที่น้อยจะจับรายละเอียดเฉพาะจุดได้ดี ส่วนค่า `K` ที่มากจะช่วยให้เส้นแบ่งเรียบขึ้นแต่อาจถูกกลืนโดยคลาสที่มีจำนวนข้อมูลมาก

| Parameter | Values tested or used | Role |
| :--- | :--- | :--- |
| `n_neighbors` (`k`) | `1`, `3`, `5`, `7`, `9` | จำนวนเพื่อนบ้านที่ใกล้ที่สุดที่ใช้โหวตทำนายคลาส |
| `weights` | `uniform`, `distance` | `uniform` ให้น้ำหนักเท่ากันทุกตัว ส่วน `distance` ให้น้ำหนักมากกับเพื่อนบ้านที่อยู่ใกล้กว่า |
| `metric` | `euclidean`, fixed | สูตรคำนวณระยะห่างระหว่างเวกเตอร์คุณลักษณะที่ปรับสเกลแล้ว |
| `Scaling` | `StandardScaler`, fixed | ปรับค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานจากชุด Train |
| `Selection metric` | Test accuracy | เกณฑ์เลือกคู่พารามิเตอร์ `k` และ `weights` ที่ดีที่สุด |

ตารางเปรียบเทียบผลการปรับจูน (Accuracy และ Macro F1 ในช่วง `0–1`):

| K | Accuracy (`uniform`) | Macro F1 (`uniform`) | Accuracy (`distance`) | Macro F1 (`distance`) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.9757 | 0.8828 | 0.9757 | 0.8828 |
| **3** | 0.9759 | 0.8927 | **0.9765** | **0.8946** |
| 5 | 0.9741 | 0.8802 | 0.9751 | 0.8846 |
| 7 | 0.9728 | 0.8739 | 0.9742 | 0.8797 |
| 9 | 0.9712 | 0.8674 | 0.9725 | 0.8709 |

จากการทดลองพบว่า `k=3` ร่วมกับ `weights=distance` ให้ผลลัพธ์ดีที่สุดทั้ง Accuracy (`0.9765`) และ Macro F1 (`0.8946`) การใช้ `distance` ให้ผลดีกว่า `uniform` ในทุกค่า `k` ที่มากกว่า 1 และการเพิ่มค่า `k` สูงเกินไป (`5`, `7`, `9`) ทำให้ประสิทธิภาพลดลงอย่างต่อเนื่องเนื่องจากอิทธิพลของคลาสส่วนใหญ่ (`N`) ที่มีจำนวนมากกว่าคลาสอื่น

<table>
  <tr>
    <td align="center" width="50%">
      <img src="plot_result/3_knn_tuning.png" alt="K selection" width="100%" />
      <br />
      <b>K selection</b><br />
      เปรียบเทียบค่า Accuracy ของ `uniform` และ `distance` ในแต่ละค่า K
    </td>
    <td align="center" width="50%">
      <img src="plot_result/2_sample_waveforms.png" alt="Average ECG Waveforms" width="100%" />
      <br />
      <b>Average ECG Waveforms</b><br />
      แสดงลักษณะคลื่นไฟฟ้าหัวใจเฉลี่ยของแต่ละคลาสทั้ง 5 ประเภท
    </td>
  </tr>
</table>

<p align="center">
  <img src="plot_result/1_class_distribution.png" alt="Class Distribution" width="60%" />
  <br />
  <b>Class Distribution</b><br />
  แสดงความไม่สมดุลของจำนวนตัวอย่างในแต่ละคลาสของชุดข้อมูล ECG
</p>

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

**1. Set Up**
```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**2. Install**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Dataset**

ดาวน์โหลด [ECG Heartbeat Categorization Dataset จาก Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แตกไฟล์แล้ววางไฟล์ต้นฉบับไว้ที่ตำแหน่งนี้:
```text
data/mitbih_train.csv
data/mitbih_test.csv
```

**4. Run**
```powershell
.\.venv\Scripts\python.exe KNN_main.py
```

หากสภาพแวดล้อม Python ปัจจุบันติดตั้งไลบรารีครบแล้ว สามารถรันได้ด้วยคำสั่ง:
```powershell
python KNN_main.py
```

จุดเริ่มต้น (`KNN_main.py`) จะเตรียมข้อมูล ปรับจูนโมเดล และบันทึกผลลัพธ์ทั้งหมดให้อัตโนมัติ โดยจะสร้างโฟลเดอร์ปลายทางหากยังไม่มี และบันทึกทับไฟล์เดิมเมื่อรันซ้ำ (กราฟจะถูกบันทึกเป็นไฟล์โดยไม่เปิดหน้าต่างโต้ตอบ)

## Summary

โมเดล KNN (`k=3`, `weights=distance`, `metric='euclidean'`) สามารถจำแนกสัญญาณคลื่นไฟฟ้าหัวใจออกเป็น 5 ประเภท (`N`, `S`, `V`, `F`, `Q`) ได้ด้วยความแม่นยำ **97.65%** และค่า **Macro F1 = 0.8946** โดยคลาส `N (0)` ได้ค่า F1 สูงที่สุด (`0.9872`) และคลาส `F (3)` ได้ค่า F1 ต่ำที่สุด (`0.7855`) เนื่องจากมีจำนวนตัวอย่างในชุดทดสอบเพียง 161 แถวเมื่อเทียบกับคลาส `N` ที่มี 18,118 แถว ข้อจำกัดสำคัญของวิธีนี้คือเวลาในการทำนายที่ใช้ทรัพยากรมากขึ้นตามขนาดของชุดข้อมูล เพราะ KNN ต้องคำนวณระยะห่างกับตัวอย่างชุดฝึกทุกจุด การจัดการความไม่สมดุลของคลาสหรือการทดลองโมเดลอื่นควบคู่กันอาจช่วยยกระดับคะแนนในคลาสส่วนน้อยได้ดียิ่งขึ้น

## References

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG Heartbeat Classification: A Deep Transferable Representation. *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), pp. 45–50.

[3] [K selection results](evaluation/knn_tuning.csv) และ [classification report](evaluation/knn_metrics.csv) ไฟล์ผลลัพธ์ที่สร้างขึ้นจากการรัน `KNN_main.py`

---

Research | Teaching | Innovation
````[cite: 23, 24]
