<div align="center">

<!-- Header Banner -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,50:302b63,100:24243e&height=210§ion=header&text=Predicting%20Alcohol%20Involvement&fontSize=42&fontColor=ffffff&fontAlignY=38&desc=MSA%20University%20%E2%80%A2%20CSE383%20Data%20Mining%20%E2%80%A2%20Fall%202026&descAlignY=60&descSize=18" />

<<<<<<< HEAD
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
=======
> **Faculty of Engineering, Modern Sciences and Arts University (MSA)**  
> Track S: supervised classification of alcohol involvement in fatal-crash records, using Logistic Regression and Decision Tree with a majority-class reference.

### Team Members

- **Ahmad Amr Ahmad Ismail Jabr** — Student ID: `241658` (`@a7mad3amr`)
- **Mustafa Mahmoud Elsheny** — Student ID: `243061` (`@mustafaelsheny-bit`)
>>>>>>> 5b2fc5d18441b15b704ad6ef490097c376ce4ed4

## Project overview

The target is `ALCOHOL_INVOLVED = 1` when `DRUNK_DR >= 1`, otherwise `0`. `DRUNK_DR` is removed from model features after target creation. All 35,935 crash records in the supplied 2020 FARS accident file are included; `ST_CASE` is unique per row and is excluded as a predictor. The raw file has 81 fields; the modeling file has 27 predictors plus the target.

The target is imbalanced: class 0 has 26,349 records (73.32%) and class 1 has 9,586 (26.68%). The dataset file's exact original download URL, acquisition date, and license were not retained. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md).

## Preprocessing and evaluation

- Stratified 80/20 train/test split with `random_state=42`; the 7,187-row test set is held until final evaluation.
- Five-fold `StratifiedKFold` with `shuffle=True` and `random_state=42` on training data only.
- Nineteen code-valued fields, including clock/calendar values, are treated as categories. Eight count-valued fields are numeric.
- The cleaning step uses paired 2020 FARS name labels to recode unknown/not-reported feature values, without blanket removal of 98/99 codes. It recorded 7,104 feature entries across 5,762 crash rows; details are in `unknown_code_audit.csv`.
- One-hot encoding, numeric median imputation, and scaling are fit inside each fold using a `ColumnTransformer` in a `Pipeline`.
- Classification thresholds are selected by maximizing MCC over training-only out-of-fold probabilities: 0.535 for Logistic Regression and 0.585 for Decision Tree. The test set is not used to select thresholds.

### Methods

1. Majority-class baseline: `DummyClassifier(strategy="most_frequent")`.
2. Logistic Regression: `class_weight="balanced"`, `max_iter=2000`, `random_state=42`.
3. Decision Tree: `class_weight="balanced"`, `max_depth=5`, `random_state=42`.

Balanced class weights increase the training penalty for minority-class mistakes. They do not rebalance the test set.

## Results

Five-fold CV metrics below use the default 0.5 threshold and are reported as mean ± standard deviation.

| Model | Accuracy | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.718 ± 0.006 | 0.481 ± 0.008 | 0.727 ± 0.012 | 0.579 ± 0.009 | 0.399 ± 0.014 |
| Decision Tree | 0.703 ± 0.008 | 0.463 ± 0.009 | 0.698 ± 0.012 | 0.556 ± 0.007 | 0.363 ± 0.011 |
| Majority baseline | 0.733 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

Held-out test metrics use the training-selected thresholds above. Precision, recall, F1, and MCC refer to positive class 1.

| Model | Threshold | Accuracy | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.535 | 0.729 | 0.494 | 0.686 | 0.574 | 0.394 |
| Decision Tree | 0.585 | 0.720 | 0.481 | 0.659 | 0.556 | 0.368 |
| Majority baseline | 0.500 | 0.733 | 0.000 | 0.000 | 0.000 | 0.000 |

Test confusion matrices (rows = true class, columns = predicted class):

| Model | TN | FP | FN | TP |
| :--- | ---: | ---: | ---: | ---: |
| Logistic Regression | 3,924 | 1,346 | 602 | 1,315 |
| Decision Tree | 3,908 | 1,362 | 653 | 1,264 |
| Majority baseline | 5,270 | 0 | 1,917 | 0 |

Logistic Regression has the best positive-class F1 and MCC on this test split. The baseline's 0.733 accuracy comes from predicting every case as negative and missing all positive cases, so accuracy alone is misleading here. These results apply only to this dataset and split; they do not prove causation or pre-crash prediction.

## Run the project

1. Use Python 3.13.5.
2. Install the pinned dependencies: `python -m pip install -r requirements.txt`.
3. Open `project_pipeline.ipynb` in VS Code and run every cell from top to bottom. The repository contains the project CSV files; any replacement `accident.csv` must be the 2020 file with paired FARS name-label fields.

## Evidence and artifacts

- `project_pipeline.ipynb`: cleaning, codebook-based recoding, cross-validation, training-only threshold selection, test metrics.
- `Technical_Report.docx`: full report in the MSA cover style.
- `EVIDENCE_MATRIX.md`: requirement-to-evidence mapping and milestone status.
- `CONTRIBUTION_LOG.md`: team contributions and team-confirmed demo, with unprovided individual details identified.
- `DATA_PROVENANCE.md`: dataset identity, official source references, and acquisition metadata limits.
- `environment.txt` and `requirements.txt`: recorded, pinned environment.
- `cv_results.csv`, `threshold_selection.csv`, `test_results.csv`, `unknown_code_audit.csv`: reproducible outputs from the notebook.
- `accident.csv`, `accident_cleaned.csv`: project data files.

See the [NHTSA FARS overview](https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars), [Crash API documentation](https://crashviewer.nhtsa.dot.gov/crashviewer/CrashAPI/), and [2020 FARS/CRSS Coding and Validation Manual](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813251).
