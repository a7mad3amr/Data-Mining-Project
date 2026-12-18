<div align="center">

<!-- Header Banner -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,50:302b63,100:24243e&height=210§ion=header&text=Predicting%20Alcohol%20Involvement&fontSize=42&fontColor=ffffff&fontAlignY=38&desc=MSA%20University%20%E2%80%A2%20CSE383%20Data%20Mining%20%E2%80%A2%20Fall%202026&descAlignY=60&descSize=18" />

<br/>

<!-- Badges Row 1 -->
![Python](https://img.shields.io/badge/Python-3.13.5-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
[![Pandas](https://img.shields.io/badge/PANDAS-2.2.3-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/JUPYTER-NOTEBOOK-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)

<!-- Badges Row 2 -->
![Models](https://img.shields.io/badge/MODELS-BASELINE%20%7C%20LOGISTIC%20REG%20%7C%20DECISION%20TREE-6F42C1?style=for-the-badge)
![Validation](https://img.shields.io/badge/VALIDATION-5--FOLD%20STRATIFIED%20CV-2EA44F?style=for-the-badge)

</div>

> *"Fair, leakage-free evaluation on imbalanced fatal-crash data — comparing Logistic Regression, Decision Tree, and a majority-class baseline."*

**Team Members:** Ahmad Amr Ahmad Ismail Jabr (`@a7mad3amr`) • Mustafa Mahmoud Elsheny — ID: `243061` (`@mustafaelsheny-bit`)

---

## 1. Project Overview & Target Definition

The objective is to classify whether a fatal-crash record indicates alcohol involvement using NHTSA/FARS crash-level data.

- **Binary Target:** `ALCOHOL_INVOLVED = 1` if `DRUNK_DR >= 1`, else `0`.
- **Leakage Prevention:** `DRUNK_DR` is removed immediately after target derivation. Administrative IDs, coordinates, and redundant name fields are also dropped.
- **Class Distribution (Imbalanced):**
  - Class `0` (*No alcohol involvement*): **26,349 records (73.32%)**
  - Class `1` (*Alcohol involved*): **9,586 records (26.68%)**

| File | Dimensions | Description |
| :--- | :---: | :--- |
| `accident.csv` | `35,935 × 81` | Raw FARS accident dataset |
| `accident_cleaned.csv` | `35,935 × 28` | Cleaned modeling file (`27` predictors + `1` target) |

---

## 2. Evaluation Protocol & Preprocessing

All models are evaluated using the exact same preprocessing pipeline and data splits so that comparisons remain strictly fair:

- **Holdout Split:** Stratified 80/20 split (`random_state=42`). The test set (**7,187 rows**) is locked until final evaluation.
- **Cross-Validation:** 5-fold `StratifiedKFold` (`shuffle=True`, `random_state=42`) on the training set (**28,748 rows**).
- **Fold-Safe Preprocessing (`ColumnTransformer` inside `Pipeline`):**
  - **16 Categorical Columns:** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` (`MONTH`, `DAY_WEEK`, `STATE`, `RUR_URB`, `FUNC_SYS`, `ROUTE`, `RELJCT1`, `RELJCT2`, `TYP_INT`, `WRK_ZONE`, `REL_ROAD`, `LGT_COND`, `WEATHER`, `HARM_EV`, `MAN_COLL`, `SCH_BUS`).
  - **11 Numeric Columns:** `SimpleImputer(strategy="median")` + `StandardScaler()`.
- **Models Compared:**
  1. **Majority-class baseline:** `DummyClassifier(strategy="most_frequent")`
  2. **Logistic Regression:** `LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)`
  3. **Decision Tree:** `DecisionTreeClassifier(class_weight="balanced", max_depth=5, random_state=42)`

---

## 3. Overall Results Comparison

### Five-Fold Cross-Validation (Training Split — 28,748 rows)
*Reported as `mean ± std` across the 5 stratified folds.*

| Model | Accuracy | Precision | Recall | F1-Score | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `0.711 ± 0.012` | **`0.473 ± 0.013`** | `0.709 ± 0.014` | **`0.567 ± 0.009`** | **`0.380 ± 0.015`** |
| **Logistic Regression** | `0.699 ± 0.004` | `0.459 ± 0.004` | **`0.722 ± 0.012`** | `0.561 ± 0.006` | `0.370 ± 0.010` |
| **Majority Baseline** | **`0.733 ± 0.000`** | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.000 ± 0.000` |

### Final Held-Out Test Set (7,187 rows)

| Model | Accuracy | Precision | Recall | F1-Score | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `0.719` | **`0.481`** | `0.676` | **`0.562`** | **`0.375`** |
| **Logistic Regression** | `0.693` | `0.452` | **`0.714`** | `0.554` | `0.357` |
| **Majority Baseline** | **`0.733`** | `0.000` | `0.000` | `0.000` | `0.000` |

---

## 4. Detailed Model Breakdown (Test Set)

<details open>
<summary><b>Decision Tree (Best Overall Balance)</b></summary>

- **Test Summary:** Achieved the highest **F1-score (`0.562`)**, **MCC (`0.375`)**, and **Precision (`0.481`)** among all tested models, with `max_depth=5` keeping the tree bounded and interpretable.
- **Confusion Matrix** (`rows = true`, `columns = predicted`):
  | | Predicted: 0 (No Alcohol) | Predicted: 1 (Alcohol) |
  | :--- | :---: | :---: |
  | **Actual: 0** (`5,270`) | `3,871` (TN) | `1,399` (FP) |
  | **Actual: 1** (`1,917`) | `622` (FN) | `1,295` (TP) |
- **Per-Class Report:** Class `0` F1 = `0.79` (Precision `0.86`, Recall `0.73`) | Class `1` F1 = `0.56` (Precision `0.48`, Recall `0.68`).
</details>

<details open>
<summary><b>Logistic Regression (Highest Recall)</b></summary>

- **Test Summary:** Achieved the highest **Recall (`0.714`)**, detecting **73 more** alcohol-involved crashes than the Decision Tree (`1,368` vs. `1,295`), at the cost of **259 more** false alarms (`1,658` vs. `1,399`).
- **Confusion Matrix** (`rows = true`, `columns = predicted`):
  | | Predicted: 0 (No Alcohol) | Predicted: 1 (Alcohol) |
  | :--- | :---: | :---: |
  | **Actual: 0** (`5,270`) | `3,612` (TN) | `1,658` (FP) |
  | **Actual: 1** (`1,917`) | `549` (FN) | `1,368` (TP) |
- **Per-Class Report:** Class `0` F1 = `0.77` (Precision `0.87`, Recall `0.69`) | Class `1` F1 = `0.55` (Precision `0.45`, Recall `0.71`).
</details>

<details>
<summary><b>Majority-Class Baseline (Reference Only)</b></summary>

- **Test Summary:** Always predicts class `0`, yielding `0.733` accuracy while missing **all 1,917** positive cases (`Recall = 0.000`, `F1 = 0.000`, `MCC = 0.000`). Demonstrates why accuracy alone is misleading on imbalanced data.
- **Confusion Matrix:** `TN = 5,270`, `FP = 0`, `FN = 1,917`, `TP = 0`.
</details>

### Key Takeaway
- Choose **Decision Tree** when balanced precision/recall performance and lower false-alarm rates matter most (**highest F1 & MCC**).
- Choose **Logistic Regression** when minimizing missed alcohol-involved cases is the priority (**highest Recall**).

---

## 5. Repository Structure

```text
├── accident.csv                 # Raw NHTSA/FARS dataset (35,935 × 81)
├── accident_cleaned.csv         # Cleaned dataset generated by the notebook (35,935 × 28)
├── project_pipeline.ipynb       # Data cleaning, 5-fold CV, and test evaluation pipeline
├── Technical_Report.docx        # Full CSE383 Track S technical report
├── requirements.txt             # Python package requirements
├── .gitignore                   # Excludes local environments and cache files
└── README.md                    # Project overview and results