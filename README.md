# CSE383 Data Mining Project

This notebook cleans the FARS accident data and compares a majority-class baseline, Logistic Regression, and Decision Tree for predicting alcohol involvement.

## Run the notebook

1. Create and activate a Python environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Place `accident.csv` in this folder. Dataset CSV files are excluded from Git.
4. Open `project_pipeline.ipynb` in VS Code and select the same Python environment as the notebook kernel.
5. Run all cells from top to bottom.

The notebook uses a stratified 80/20 train/test split, five-fold stratified cross-validation on training data, and reports Accuracy, Precision, Recall, F1, MCC, and confusion matrices.