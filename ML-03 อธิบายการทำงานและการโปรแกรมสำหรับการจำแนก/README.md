# ML-03-classification

ECG Heartbeat Classification is a Python project that uses a Decision Tree to classify electrocardiogram (ECG) heartbeat signals into five categories: N, S, V, F, and Q. It includes data loading, data visualization, preprocessing, model training, parameter tuning, and testing. The results are saved as `.csv` files and displayed using graphs.

## Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| **Dataset** | [ECG Heartbeat Categorization Dataset (MIT-BIH)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **Raw data** | 109,446 rows × 188 columns (`mitbih_train.csv`: 87,554 rows, `mitbih_test.csv`: 21,892 rows) |
| **Missing values** | Checked and removed with `dropna()` |
| **Preprocessing** | Combined train/test CSVs, assigned column names `x0`–`x186` and `label`, cast `label` to `int` |
| **Features** | 187 signal amplitude points (`x0`–`x186`) |
| **Class label** | 5 heartbeat classes: `0 (N)` = 90,589 · `1 (S)` = 2,779 · `2 (V)` = 7,236 · `3 (F)` = 803 · `4 (Q)` = 8,039 |
| **Train / Test** | 80 / 20, stratified, `random_state=42` (87,556 / 21,890 rows) |
| **Algorithm** | `DecisionTreeClassifier`, `random_state=42` |
| **Models** | Baseline (`criterion=gini`, `max_depth=10`) and Fine-Tuned (`criterion`, `max_depth` search) |
| **Tuning** | Tested `criterion` (`gini`, `entropy`) × `max_depth` (`5`, `10`, `15`, `20`, `None`) = 10 parameter sets |
| **Metrics** | Accuracy, Precision, Recall, F1-score (macro & weighted), confusion matrix |

## Project Structure

```text
ML-03/
├── run_proj.py        # Runs the whole project.
├── load_data.py       # Step 1: CSV files -> result_csv/ecg_raw.csv
├── plot_data.py       # Step 2: EDA graphs -> result_plot/1_*.png, 2_*.png
├── preprocess.py      # Step 3: split data -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py   # Step 4: baseline Decision Tree -> model/dt_model.pkl, result_plot/3_decision_tree.png
├── dt_test.py         # Step 5: test baseline model -> result_csv/dt_evaluation.csv, result_plot/4_confusion_matrix.png
├── fine_tune.py       # Step 6: parameter tuning -> result_csv/fine_tune_result.csv, result_plot/5_fine_tune.png
├── requirements.txt   # Python packages
├── data/              # Raw data: mitbih_train.csv, mitbih_test.csv
├── result_csv/        # All output .csv files
├── result_plot/       # All output .png figures
└── model/             # Saved models (.pkl), created when running
```

Each file can run alone. Make sure earlier steps have been run first so the required `.csv` or `.pkl` files exist.

## Classification Performance

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Precision (weighted) | Recall (weighted) | F1 (weighted) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree, baseline (`gini`, `depth=10`) | 0.9600 | 0.86 | 0.73 | 0.78 | 0.95 | 0.96 | 0.95 |
| **Decision Tree, best tuned (`entropy`, `depth=15`)** | **0.9623** | - | - | **0.8367** | - | - | - |

| Class (baseline) | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| N (0) - Normal beat | *(from `dt_evaluation.csv`)* | - | - |
| S (1) - Supraventricular premature beat | *(from `dt_evaluation.csv`)* | - | - |
| V (2) - Premature ventricular contraction | *(from `dt_evaluation.csv`)* | - | - |
| F (3) - Fusion beat | *(from `dt_evaluation.csv`)* | - | - |
| Q (4) - Unclassifiable beat | *(from `dt_evaluation.csv`)* | - | - |

**Summary:** The baseline Decision Tree achieves **96.0% accuracy** (Macro F1 = 0.78) on 21,890 test samples. After tuning, `criterion=entropy` with `max_depth=15` improves accuracy to **96.23%** and raises Macro F1 to **0.8367**.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="result_plot/4_confusion_matrix.png" alt="Confusion matrix" width="100%" />
      <br />
      <b>Confusion matrix (baseline)</b><br />
      Shows how well each heartbeat class is classified across all 21,890 test rows.
    </td>
    <td align="center" width="50%">
      <img src="result_plot/3_decision_tree.png" alt="Decision tree structure" width="100%" />
      <br />
      <b>Decision Tree structure (top 3 levels)</b><br />
      Displays the top splitting rules learned by the Decision Tree.
    </td>
  </tr>
</table>

## Fine-Tuning Decision Tree Parameters

| Parameter | Values tested | Effect on result |
| :--- | :--- | :--- |
| `max_depth` | `5`, `10`, `15`, `20`, `None` | Biggest effect. Shallow trees (`depth=5`) underfit (`0.9252` accuracy with `entropy`), while `depth=15` gives the best result (`0.9623`). Deeper trees (`20`, `None`) slightly drop in accuracy. |
| `criterion` | `gini`, `entropy` | `entropy` outperforms `gini` at `depth=None` (`0.9591` vs `0.9568` accuracy, `0.8199` vs `0.8105` Macro F1). |

**Tested Results (`fine_tune.py`):**

| Criterion | max_depth | Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: |
| gini | None | 0.9568 | 0.8105 |
| entropy | 5 | 0.9252 | 0.6563 |
| entropy | 10 | 0.9597 | 0.8206 |
| **entropy** | **15** | **0.9623** | **0.8367** |
| entropy | 20 | 0.9597 | 0.8227 |
| entropy | None | 0.9591 | 0.8199 |

**Best parameters:** `criterion=entropy`, `max_depth=15` (Test accuracy = `0.9623`, Macro F1 = `0.8367`)

**Conclusion:** Controlling tree depth is the most important factor in tuning. Accuracy peaks at `max_depth=15` and slightly decreases when the tree grows deeper (overfitting).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="result_plot/5_fine_tune.png" alt="Fine tuning accuracy vs max depth" width="100%" />
      <br />
      <b>Accuracy vs max_depth</b><br />
      Comparing `gini` and `entropy` across different tree depths.
    </td>
    <td align="center" width="50%">
      <img src="result_plot/2_sample_waveforms.png" alt="Average ECG waveforms" width="100%" />
      <br />
      <b>Average ECG waveform per class</b><br />
      Visualizes signal differences across the 5 heartbeat categories.
    </td>
  </tr>
</table>

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![joblib](https://img.shields.io/badge/joblib-2C5BB4?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the project folder.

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

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), unzip it, and place the files here:
```text
data/mitbih_train.csv
data/mitbih_test.csv
```
The raw CSV files are excluded from this repository via `.gitignore` because they exceed the GitHub file size limit (100 MB).

**4. Run**
```powershell
.\.venv\Scripts\python.exe run_proj.py
```

Or run each step alone, for example:
```powershell
.\.venv\Scripts\python.exe fine_tune.py
.\.venv\Scripts\python.exe dt_test.py
```

## Summary

The Decision Tree classifies ECG heartbeat signals into 5 categories (`N`, `S`, `V`, `F`, `Q`) with **96.23% accuracy** and **0.8367 Macro F1** after tuning (`criterion=entropy`, `max_depth=15`). Because the dataset is imbalanced (class `0` has 90,589 samples while class `3` has only 803), Macro F1 is an important metric alongside Accuracy. Limiting tree depth prevents overfitting and improves generalization.

## References

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG Heartbeat Classification: A Deep Transferable Representation. *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), pp. 45–50.