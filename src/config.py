
import os
from pathlib import Path

import numpy as np


# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(ROOT / "data" / "cardio_train.csv")
MODEL_DIR = Path(ROOT / "models")
MODEL_PATH = MODEL_DIR / "heart_risk_model.joblib"
# METADATA_PATH
# BASELINE_PATH

KAGGLE_DATASET = "sulianova/cardiovascular-disease-dataset"
TARGET = "cardio"  # target column name

# Raw data fields
RAW_FIELDS = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
              'cholesterol', 'gluc', 'smoke', 'alco', 'active']

# Data split
RANDOM_SEED = 42
TEST_SIZE = 0.3
VAL_SIZE_OF_TESTVAL = 0.5
THRESHOLD = 0.4

# model hyperparameters that will be used
XGB_PARAMS = {
    'colsample_bytree': np.float64(0.7243929286862649),
    'learning_rate': np.float64(0.10430316338775664),
    'max_depth': 5,
    'n_estimators': 221,
    'subsample': np.float64(0.8550229885420852),
    'random_state': RANDOM_SEED}

# prediction policy
