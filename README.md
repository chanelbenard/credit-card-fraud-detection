# Credit Card Fraud Detection

## Overview

A machine learning application designed to identify fraudulent credit card transactions using logistic regression and XGBoost classification models. The project evaluates model performance on highly imbalanced financial transaction data.

## Technologies

- Python
- Pandas
- NumPy
- scikit-learn
- XGBoost

## Key Features

- Data preprocessing and missing-value analysis
- Stratified training and testing data splits
- Preprocessing pipeline to prevent scaling-related data leakage
- Logistic regression baseline classification
- XGBoost classification
- Stratified cross-validation
- Hyperparameter tuning implementation
- Automated model performance reporting

## Model Performance

The models were evaluated on a held-out test dataset containing 56,962 transactions, including 98 fraudulent transactions.

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| Accuracy | 99.91% | 99.96% |
| Precision | 82.67% | 95.24% |
| Recall | 63.27% | 81.63% |
| F1 Score | 71.68% | 87.91% |
| Fraud cases detected | 62 | 80 |
| False positives | 13 | 4 |

XGBoost improved fraud detection recall by approximately 18.37 percentage points while reducing false positives compared with the logistic regression baseline.

## Technical Improvements

- Eliminated scaling-related data leakage by moving feature scaling into the logistic regression training pipeline.
- Retrained and evaluated both classification models.
- Reduced nested parallelism in the hyperparameter tuning implementation.
- Added dependency management and Git ignore configuration.

## Project Structure

| File | Purpose |
|---|---|
| src/01_preprocess.py | Dataset preparation |
| src/02_train.py | Model training and evaluation |
| src/03_cross_validation.py | Stratified cross-validation |
| src/04_hyperparameter_tuning.py | Model hyperparameter optimization |
| reports/ | Model evaluation reports |
| data/ | Local datasets |
| requirements.txt | Python dependencies |

## Running the Project

Install dependencies:

`python -m pip install -r requirements.txt`

Place the original creditcard.csv dataset inside the data directory.

Preprocess the dataset:

`python src/01_preprocess.py`

Train and evaluate the models:

`python src/02_train.py`

Run cross-validation:

`python src/03_cross_validation.py`

Optional hyperparameter tuning:

`python src/04_hyperparameter_tuning.py`

## Limitations and Future Improvements

- Highly imbalanced classification dataset
- Computationally expensive hyperparameter search
- Further classification threshold optimization
- Additional validation using independent transaction datasets

Hyperparameter tuning is implemented but has not been fully rerun following the latest preprocessing improvements. The reported performance metrics reflect the completed model training and held-out test evaluation.

## Project Background

Originally developed as part of my Bachelor of Science in Computer Science coursework at Western Governors University. This private repository documents my machine learning implementation and subsequent technical improvements.