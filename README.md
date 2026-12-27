# Cardiovascular Disease Prediction


## Overview & Results

This project uses a machine learning classification model to predict the likelihood of cardiovascular disease based on patient characteristics and health-related measurements. The objective is to build end-to-end machine learning workflow covering data analysis, data preprocessing, feature engineering, model training, prediction and model evaluation.

### Model Evaluation

As a result of experimentations inside [main notebook](notebooks/disease_prediction_full.ipynb) the final model is **XGBoost classifier** followed by preprocessing steps inside pipeline with the threshold of 0.4 . 

Data splitted into train, test and validation sets useing 70/15/15 rule and model evaluated on unseen test set.

### Performance on the validation set:

| Metric | Score |
|---|---:|
| Accuracy | 0.7190 |
| ROC-AUC | 0.7975 |
| Recall | 0.7748 |
| Precision | 0.6933 |

### Performance on test set:

| Metric | Score |
|---|---:|
| Accuracy | 0.7294 |
| ROC-AUC | 0.8000 |
| Recall | 0.7808 |
| Precision | 0.7044 |

## Dataset

This project uses a cardiovascular disease dataset containing patient health information and medical indicators.

The dataset includes features related to:

- Age
- Gender
- Height and weight
- Blood pressure
- Cholesterol levels
- Glucose levels
- Smoking habits
- Alcohol consumption
- Physical activity

The target variable represents the presence or absence of cardiovascular disease.

**Data source:** [Link](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)

**Size:** 70,000 rows, 12 features

## Feature engineering & preprocessing

Applied the following transformations:

- Inside [preprocessing module](src/preprocessing.py): duplicates removed, high-cardinality feature `age` given in days converted to years, medically accepted arterial pressure ranges applied to `ap_lo` and `ap_hi`, invalid `ap` values removed, ranges applied to `height` and `weight` values to remove impossible values. Although there was not missing values imputer, scaler and onehotencoder added to the pipeline.
- Inside [feature engineering module](src/features.py): engineered `BMI` by using the `height` and `weight`, `pulse_pressure` and `mean_ap` using `ap_hi` and `ap_lo`., based on medical conditions of `ap_hi`, `ap_lo` engineered `bp_category` and converted into ordinal values.


## Configuration
All project paths, reproducibility seeds, and model hyperparameters are centralized in [config file](src/config.py):

* **`RANDOM_SEED`:** Fixed seed (`42`) used across data splitting (`train_test_split`) and model initialization for full reproducibility.
* **Directory Paths:** Defines `DATA_PATH`, `MODEL_PATH`, and `MODEL_DIR` (`models/`) dynamically relative to the project root.
* **Model Parameters:** Stores baseline and tuned hyperparameters for training.

To reproduce the default pipeline, no edits to `src/config.py` are required—simply run the scripts below from the repository root.


## Installation

### Prerequisities
-   Python 3.13
-   pip package manager

Clone the repository:

```bash
git clone https://github.com/kamilnazarli/cardiovascular-disease-prediction
cd cardiovascular-disease-prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it and install dependencies:

```bash
# On macOS / Linux:
source .venv/bin/activate

# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# On Windows (CMD):
.\.venv\Scripts\activate.bat

pip install -r requirements.txt
```

