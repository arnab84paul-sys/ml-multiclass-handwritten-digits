# Multi-Class Classification of Handwritten Digits

M.Tech Machine Learning Assignment 2 implementing and comparing five supervised classification algorithms on the Optical Recognition of Handwritten Digits dataset.

## Author

- **Name:** Arnab Kumar Paul
- **BITS ID:** 2026CT05123
- **Programme:** M.Tech in Artificial Intelligence and Machine Learning
- **Assignment:** Machine Learning Assignment 2

## Problem Statement

The objective is to classify handwritten digits from 0 to 9 using 64 pixel-intensity features extracted from 8 x 8 grayscale images. Five mandatory classifiers are trained on the same stratified 80:20 split and compared using Accuracy, weighted one-vs-rest AUC, weighted Precision, weighted Recall, weighted F1 Score, and Matthews Correlation Coefficient (MCC).

## Dataset Description

- **Dataset:** Optical Recognition of Handwritten Digits
- **Prepared CSV:** `handwritten_digits_1797_multiclass.csv`
- **Instances:** 1,797
- **Predictors:** 64 numeric columns, `pixel_0` through `pixel_63`
- **Target:** `class`
- **Classes:** 10 labels, digits 0 through 9
- **Pixel range:** 0 to 16
- **Missing values:** 0 in the prepared dataset
- **Duplicate records:** 0
- **Class imbalance ratio:** 1.052, indicating an effectively balanced dataset

Each row represents one 8 x 8 image flattened in row-major order. The target column must be excluded from the predictor matrix.

## GitHub Repository

Repository link: [ml-multiclass-handwritten-digits](https://github.com/arnab84paul-sys/ml-multiclass-handwritten-digits)

> Verify that the repository is public or accessible to the evaluator and that the link works before submission.

## Repository Structure

```text
ml-multiclass-handwritten-digits/
|-- README.md
|-- requirements.txt
|-- Multi_Class_Classification_Digits.py
|-- handwritten_digits_1797_multiclass.csv
|-- test_data.csv
|-- model/
|   |-- logistic_regression.joblib
|   |-- decision_tree.joblib
|   |-- knn.joblib
|   |-- gaussian_naive_bayes.joblib
|   `-- random_forest_ensemble.joblib
`-- assignment_outputs/
    |-- model_comparison_metrics.csv
    |-- class_distribution.csv
    |-- data_audit.json
    |-- classification_report_*.csv
    `-- plots/
        |-- class_distribution.png
        |-- sample_digits.png
        |-- all_model_metrics_comparison.png
        `-- confusion_matrix_*.png
```

## Installation

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Execution

Keep the Python program and CSV in the repository root, then run:

```bash
python Multi_Class_Classification_Digits.py
```

The script performs the data audit, removes exact duplicates if any, creates a stratified 80:20 split with `random_state=42`, trains all five models, evaluates the untouched test partition, saves model pipelines, and creates the required tables and plots.

## Preprocessing

1. Check and remove exact duplicate records before splitting.
2. Retain a median imputer inside every pipeline for robustness.
3. No categorical predictor encoding is required because all 64 predictors are numeric.
4. Apply `StandardScaler` to Logistic Regression and kNN only.
5. Use an 80:20 train-test split with `stratify=y` and `random_state=42`.
6. Fit imputation and scaling only on training data through scikit-learn `Pipeline` objects.

## Model Configurations

- **Logistic Regression:** `max_iter=3000`, balanced class weights, standardized inputs.
- **Decision Tree:** Gini criterion, `min_samples_leaf=2`, balanced class weights.
- **kNN:** `n_neighbors=5`, distance weighting, standardized Euclidean inputs.
- **Gaussian Naive Bayes:** default Gaussian likelihood with median-imputed inputs.
- **Random Forest:** 400 trees, balanced class weights, parallel execution.

## Results

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9750 | 0.9991 | 0.9752 | 0.9750 | 0.9750 | 0.9722 |
| kNN | 0.9667 | 0.9950 | 0.9675 | 0.9667 | 0.9664 | 0.9631 |
| Random Forest (Ensemble) | 0.9667 | 0.9994 | 0.9674 | 0.9667 | 0.9664 | 0.9631 |
| Decision Tree | 0.8278 | 0.9148 | 0.8308 | 0.8278 | 0.8271 | 0.8091 |
| Gaussian Naive Bayes | 0.8111 | 0.9707 | 0.8480 | 0.8111 | 0.8151 | 0.7940 |

## Model Performance Observations

- **Logistic Regression:** Best overall result with 97.50% accuracy, 0.9750 weighted F1, and 0.9722 MCC. It provides the strongest balanced performance with relatively low complexity.
- **kNN:** Achieves 96.67% accuracy and 0.9664 weighted F1. Standardization and distance weighting produce strong local-neighborhood classification.
- **Random Forest:** Matches kNN accuracy and F1 and records the highest AUC, 0.9994. It captures nonlinear pixel interactions but uses more training time and storage.
- **Decision Tree:** Reaches 82.78% accuracy. The single tree is interpretable but generalizes less effectively than the ensemble.
- **Gaussian Naive Bayes:** Reaches 81.11% accuracy. Its independence and Gaussian assumptions are restrictive for spatially related pixel features.

## Overall Winner

**Logistic Regression** is selected as the overall winner because it has the highest Accuracy, Precision, Recall, weighted F1, and MCC. Random Forest has a slightly higher AUC, but Logistic Regression offers the strongest overall balance.

## Expected Outputs

After a successful run, verify the following:

- `assignment_outputs/test_data.csv` contains 360 test observations.
- Five `.joblib` model pipelines exist under `assignment_outputs/model/`.
- `model_comparison_metrics.csv`, class distribution, classification reports, confusion matrices, and comparison plots are generated.
- Console output identifies Logistic Regression as the winner.

## Reproducibility Check

1. Clone or download the repository into a clean folder.
2. Create and activate a new virtual environment.
3. Run `pip install -r requirements.txt`.
4. Execute `python Multi_Class_Classification_Digits.py`.
5. Confirm that the reported model metrics and generated artifacts match the values above.

## Notes for Final Submission

The assignment requires one PDF containing the GitHub repository link, README content, results, visualizations, observations, and an execution screenshot from the BITS Virtual Lab. Ensure the actual Virtual Lab screenshot and a working repository link are present before final upload.
