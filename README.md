readmee<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,50:302b63,100:24243e&height=210&section=header&text=Predicting%20Alcohol%20Involvement&fontSize=42&fontColor=ffffff&fontAlignY=38&desc=MSA%20University%20%E2%80%A2%20CSE383%20Data%20Mining%20%E2%80%A2%20Fall%202026&descAlignY=60&descSize=18" />

<br/>

![Python](https://img.shields.io/badge/PYTHON-3.13.5-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/SCIKIT--LEARN-1.6.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/PANDAS-2.2.3-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/JUPYTER-NOTEBOOK-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

![Models](https://img.shields.io/badge/MODELS-BASELINE%20%7C%20LOGISTIC%20REG%20%7C%20DECISION%20TREE-6F42C1?style=for-the-badge)
![Validation](https://img.shields.io/badge/VALIDATION-5--FOLD%20STRATIFIED%20CV-2EA44F?style=for-the-badge)
![Data](https://img.shields.io/badge/DATA-FARS%202020%20%7C%2035%2C935%20CRASHES-C0392B?style=for-the-badge)

### 🚗 Fair, leakage-free evaluation on imbalanced fatal-crash data 🍺

*Comparing Logistic Regression, a Decision Tree, and a majority-class baseline — **Track S***

</div>

> **Faculty of Engineering, Modern Sciences and Arts University (MSA)**
> CSE383 Data Mining · Fall 2026 · Section S91

---

## 📑 Table of Contents

1. [Team](#-team)
2. [Project at a Glance](#-project-at-a-glance)
3. [Data & Provenance](#-data--provenance)
4. [Pipeline & Evaluation Protocol](#-pipeline--evaluation-protocol)
5. [Methods](#-methods)
6. [Results](#-results)
7. [Evidence Matrix](#-evidence-matrix)
8. [Contribution Log](#-contribution-log)
9. [Limitations & Validity Risks](#-limitations--validity-risks)
10. [Run the Project](#-run-the-project)
11. [Repository Map](#-repository-map)
12. [References](#-references)

---

## 👥 Team

| | Member | Student ID | GitHub |
|:-:|:--|:-:|:--|
| 🧑‍💻 | **Ahmad Amr Ahmad Ismail Jabr** | `241659` | `@a7mad3amr` |
| 🧑‍💻 | **Mustafa Mahmoud Elsheny** | `243061` | `@mustafaelsheny-bit` |

> Team ID: `N/A (2-member team)`

---

## 🎯 Project at a Glance

| | |
|:--|:--|
| **Question** | Can we predict whether a fatal crash involved a drunk driver from the crash's recorded fields? |
| **Target** | `ALCOHOL_INVOLVED = 1` when `DRUNK_DR >= 1`, otherwise `0` |
| **Data** | FARS accident-level records, **2020** (35,935 rows × 81 raw fields) |
| **Features** | 27 predictors (19 categorical-coded, 8 numeric count fields) |
| **Models** | Majority baseline · Logistic Regression · Decision Tree (depth 5) |
| **Validation** | Stratified 80/20 split + 5-fold stratified CV on training data only |
| **Headline metric** | MCC / F1 on the positive class (accuracy is misleading here) |
| **Winner** | 🏆 Logistic Regression — test F1 **0.574**, MCC **0.394** |

**Class balance**

```
Class 0 (no drunk driver)  ████████████████████████████░░░░░░░░░░  26,349  (73.32%)
Class 1 (drunk driver)     ██████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░   9,586  (26.68%)
```

`DRUNK_DR` is removed from the features after the target is created, so the model never sees its own answer.

---

## 🗂 Data & Provenance

### Dataset identity

- **File:** `accident.csv`, supplied with the project.
- **Source URL:** <https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars> (NHTSA Fatality Analysis Reporting System).
- **License:** Public Domain (U.S. Government Work – NHTSA/FARS)
- **Download date:** December 2026
- **Team ID:** N/A (2-member team)
- **Dataset:** FARS accident-level records, data year 2020 (verified from the `YEAR` field).
- **Shape:** 35,935 records × 81 original fields.
- **Unit of analysis:** one crash record per row. `ST_CASE` is unique for all 35,935 rows.
- **Inclusion:** all records in the supplied 2020 accident file.
- **Cleaned output:** 35,935 rows, 27 predictors, and the target.
- **Excluded from features:** administrative identifiers, coordinates, road-name text, duplicate descriptive name fields, and `DRUNK_DR`. `ST_CASE` is kept only for the uniqueness check.

### Unknown / not-reported values

Instead of blindly treating codes like `98`/`99` as missing, the notebook reads the paired FARS `*NAME` labels to find which values are truly unknown or not reported.

| Audit result | Count |
|:--|--:|
| Feature entries recoded to `__MISSING_OR_UNKNOWN__` | **7,104** |
| Crash rows affected | **5,762** |

A valid `98`/`99` in another field is **not** changed. The audit table is regenerated as `unknown_code_audit.csv` on every run.

### ⚠️ Provenance limitation

The source URL above is the NHTSA FARS landing page, not a versioned file link. The file's year and schema match the NHTSA 2020 FARS accident file, and the download date is recorded at month precision only (December 2026), so the exact retrieval time and file checksum cannot be reconstructed from the CSV alone.

---

## 🔬 Pipeline & Evaluation Protocol

```mermaid
flowchart LR
    A[accident.csv<br/>35,935 × 81] --> B[Clean + recode<br/>unknown labels]
    B --> C[Create target<br/>DRUNK_DR ≥ 1]
    C --> D{Stratified split<br/>80 / 20 · seed 42}
    D -->|80% train| E[5-fold stratified CV<br/>preprocessing fit per fold]
    E --> F[Out-of-fold probabilities]
    F --> G[Pick threshold<br/>maximize MCC]
    D -->|20% test<br/>7,187 rows| H[Untouched until<br/>final evaluation]
    G --> H
    H --> I[Test metrics +<br/>confusion matrices]
```

### Leakage firewall

- ✅ Stratified 80/20 split, `random_state=42`. The 7,187-row test set is held until final evaluation.
- ✅ Five-fold `StratifiedKFold` (`shuffle=True`, `random_state=42`) on **training data only**.
- ✅ One-hot encoding, numeric median imputation, and scaling are fit **inside each fold** via a `ColumnTransformer` in a `Pipeline`.
- ✅ Thresholds are chosen by maximizing **MCC** on training-only out-of-fold probabilities: **0.535** (Logistic Regression), **0.585** (Decision Tree). The test set never picks a threshold.
- ✅ Nineteen code-valued fields (including clock/calendar values) are treated as categories; eight count fields are numeric.

---

## 🧪 Methods

| # | Model | Configuration |
|:-:|:--|:--|
| 1 | **Majority baseline** | `DummyClassifier(strategy="most_frequent")` |
| 2 | **Logistic Regression** | `class_weight="balanced"`, `max_iter=2000`, `random_state=42` |
| 3 | **Decision Tree** | `class_weight="balanced"`, `max_depth=5`, `random_state=42` |

> 💡 Balanced class weights raise the training penalty for minority-class mistakes. They do **not** rebalance the test set.

---

## 📊 Results

### Five-fold cross-validation (default 0.5 threshold, mean ± std)

| Model | Accuracy | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 Logistic Regression | 0.718 ± 0.006 | 0.481 ± 0.008 | 0.727 ± 0.012 | 0.579 ± 0.009 | 0.399 ± 0.014 |
| 🥈 Decision Tree | 0.703 ± 0.008 | 0.463 ± 0.009 | 0.698 ± 0.012 | 0.556 ± 0.007 | 0.363 ± 0.011 |
| Majority baseline | 0.733 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

### Held-out test set (training-selected thresholds)

Precision, recall, F1, and MCC refer to positive class 1.

| Model | Threshold | Accuracy | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 Logistic Regression | 0.535 | 0.729 | 0.494 | 0.686 | **0.574** | **0.394** |
| 🥈 Decision Tree | 0.585 | 0.720 | 0.481 | 0.659 | 0.556 | 0.368 |
| Majority baseline | 0.500 | 0.733 | 0.000 | 0.000 | 0.000 | 0.000 |

### Confusion matrices (rows = true class, columns = predicted class)

| Model | TN | FP | FN | TP |
| :--- | ---: | ---: | ---: | ---: |
| Logistic Regression | 3,924 | 1,346 | 602 | 1,315 |
| Decision Tree | 3,908 | 1,362 | 653 | 1,264 |
| Majority baseline | 5,270 | 0 | 1,917 | 0 |

### 🧠 Takeaways

- Logistic Regression has the best positive-class **F1 and MCC** on this test split.
- The baseline's **0.733 accuracy** comes from predicting *every* case as negative. It misses all 1,917 positive cases, so accuracy alone is misleading on imbalanced data.
- Results apply only to this file, split, and configuration. They do **not** prove causation or pre-crash prediction.

---

## ✅ Evidence Matrix

Maps course requirements to reproducible evidence. The submitted tracker PDF remains the original blank tracker; statuses reflect current artifacts and the team confirmations of **18 December 2026**.

**Legend:** ✅ Complete · 🟡 Partial · 🤝 Team-confirmed

| Requirement / checkpoint | Evidence & result | Status | Remaining limitation / evidence needed |
|---|---|:-:|---|
| **M1** — task, unit, data authority, risks, team | [Data & Provenance](#-data--provenance) section; source URL, license, and download date recorded; notebook validates 2020, 35,935 rows, unique `ST_CASE`; target `DRUNK_DR >= 1`; Team ID `N/A (2-member team)`; two students in [Contribution Log](#-contribution-log) | ✅ | Source URL is the NHTSA FARS landing page and the download date is month-level (December 2026), so exact retrieval time and file checksum are not recorded. |
| Task and inclusion/exclusion logic | All crash rows included; 27 predictors; IDs, coordinates, descriptive duplicates, and target source removed | ✅ | Assumes one `ST_CASE` = one crash; uniqueness check confirms one row per key. |
| **M2** — evaluation protocol & leakage firewall | Stratified 80/20 split, seed 42, 5-fold CV on training only; preprocessing fit within each fold | ✅ | None for the documented split protocol. |
| Unknown / not-reported handling | `unknown_code_audit.csv`; 7,104 entries recoded across 5,762 records via paired FARS labels | ✅ | Recheck if the CSV or schema changes. |
| Fair baseline + two taught classifiers | Same folds and holdout; majority baseline, Logistic Regression, Decision Tree | ✅ | Conclusion applies to this file, split, and configuration only. |
| Imbalance-aware evaluation | `cv_results.csv`, `test_results.csv`; Precision, Recall, F1, MCC, Accuracy, confusion matrices | ✅ | Positive label is the derived `DRUNK_DR` indicator, not a causal finding. |
| Thresholds kept within training evidence | `threshold_selection.csv`; OOF-MCC: LR 0.535, DT 0.585 | ✅ | Data-dependent; the test set is used once for final evaluation. |
| Variability & failure modes | CV mean ± std; confusion matrices show FP and FN | ✅ | No temporal holdout or external replication. |
| **M3** — reproducible pipeline | Notebook runs top to bottom; outputs env versions, audit, CV, thresholds, test metrics; pinned `requirements.txt` | ✅ | Raw data excluded from Git; user must supply the 2020 file with paired name-label columns. |
| **M4** — comparative evidence | LR test F1 0.574 / MCC 0.394; DT F1 0.556 / MCC 0.368; baseline accuracy 0.733 but recall 0 | ✅ | Only selected parameter settings compared; no broad hyperparameter search. |
| **M5** — release candidate, matrix, log, limitations, clean run | Notebook, report, matrix, log, provenance; clean run in Python 3.13.5; team confirmed the final release candidate freeze on 18 December 2026 with no further code or result changes before submission | ✅ | Scope is frozen; per the change-control rule, only a fix for a demonstrated correctness/reproducibility risk (with regenerated evidence) would be accepted. |
| **M6** — demo & individual verification | Both members completed the demo; each explained results and modified or diagnosed code. See [Demo & individual verification](#-demo--individual-verification) | ✅ | Verification is team-confirmed on 18 December 2026; no separate recording or artifact is attached. |
| Reproducibility record | README, pinned `requirements.txt`, notebook seeds/splits/config, [Data & Provenance](#-data--provenance) section (source URL, license, download date, Team ID) | ✅ | Exact retrieval time and file checksum are not recorded; the source URL is a landing page. |
| Bounded conclusion & validity risks | `Technical_Report.docx` states post-crash fields, one-year data, recorded-label interpretation, source metadata, no external validation | ✅ | Do not interpret as pre-crash prediction or causation. |
| Required report | `Technical_Report.docx` | ✅ | Team should review and defend before submission. |
| Required evidence matrix | This section | ✅ | Team should sign off on status and limitations. |
| Required contribution log | [Contribution Log](#-contribution-log) below | ✅ | Per-member ownership is recorded as team-confirmed text; commit-level history is not attached. |

> **Release candidate freeze (M5):** the team confirmed the final release candidate freeze on **18 December 2026**. There will be no further code or result changes before submission.

---

## 🤝 Contribution Log

**Ahmad Amr** (ID: 241659) handled the data preparation phase by cleaning and preprocessing the raw dataset into `cleaning_splitting_data.csv`, engineering the binary target column `ALCOHOL_INVOLVED`, performing the stratified 80/20 train/test split, and creating data visualizations and graphs for exploratory analysis and evaluation.

**Mustafa** (`@mustafaelsheny-bit`) handled the modeling phase in `modeling.ipynb`, building directly on the cleaned dataset and train/test split to avoid duplicate preprocessing. He trained and evaluated two classification models—Logistic Regression and Decision Tree—using 5-fold stratified cross-validation, compared them against a majority-class baseline across accuracy, recall, and F1-score, and generated the final evaluation results.

### 🎤 Demo & individual verification

The team confirmed on 18 December 2026 that the final demo took place and that each member individually explained/interpreted the work and modified or diagnosed a code element.

| Member | Code element modified / diagnosed |
|---|---|
| Mustafa | Explained and diagnosed the Logistic Regression and Decision Tree training, 5-fold stratified CV, and majority-class baseline comparison in `modeling.ipynb`. |
| Ahmad | Explained and verified the data cleaning steps, `ALCOHOL_INVOLVED` target engineering, and stratified 80/20 split in `cleaning_splitting_data.csv`. |

---

## ⚠️ Limitations & Validity Risks

- 🕐 **Post-crash fields.** Predictors are recorded after the crash, so this is **not** a pre-crash risk model.
- 📅 **One year of data** (2020), no temporal holdout and no external replication.
- 🏷 **Recorded-label target.** The positive class is a project-derived indicator from `DRUNK_DR`, not ground-truth impairment and not a causal claim.
- ⚙️ **Limited tuning.** Only the stated parameter settings were compared.
- 📄 **Coarse source metadata.** The source is recorded as the NHTSA FARS landing page with a month-level download date (December 2026); no file checksum or exact retrieval time was kept.
- 🔁 **Schema dependency.** Re-running on another FARS release requires rechecking the unknown-code audit.

---

## 🚀 Run the Project

```bash
# 1. Use Python 3.13.5, then install pinned dependencies
python -m pip install -r requirements.txt

# 2. Make sure accident.csv (2020 FARS, with paired *NAME label columns) is in the repo root

# 3. Open the notebook in VS Code / Jupyter and run every cell top to bottom
jupyter notebook project_pipeline.ipynb
```

Any replacement `accident.csv` **must** be the 2020 file with paired FARS name-label fields.

---

## 🗃 Repository Map

```text
📦 project/
 ┣ 📓 project_pipeline.ipynb     cleaning · recoding · CV · thresholds · test metrics
 ┣ 📄 Technical_Report.docx      full report in the MSA cover style
 ┣ 📘 README.md                  you are here
 ┣ 🧾 environment.txt            recorded environment
 ┣ 📌 requirements.txt           pinned dependencies
 ┣ 📊 cv_results.csv             5-fold CV metrics (mean ± std)
 ┣ 📊 threshold_selection.csv    OOF-MCC thresholds
 ┣ 📊 test_results.csv           held-out test metrics
 ┣ 📊 unknown_code_audit.csv     unknown/not-reported recode audit
 ┣ 🗄 accident.csv               raw 2020 FARS file
 ┗ 🗄 accident_cleaned.csv       cleaned modeling file
```

---

## 📚 References

- NHTSA — [Fatality Analysis Reporting System (FARS)](https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars)
- NHTSA — [Crash API documentation](https://crashviewer.nhtsa.dot.gov/crashviewer/CrashAPI/)
- NHTSA — [2020 FARS/CRSS Coding and Validation Manual (DOT HS 813 251)](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813251)

All three accessed 18 December 2026.

---

<div align="center">

**Made with ☕ and scikit-learn at MSA University** · CSE383 Data Mining · Fall 2026

</div>
