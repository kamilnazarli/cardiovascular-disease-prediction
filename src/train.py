"""
    Model training and cross-validation
"""

from src.config import (TARGET, XGB_PARAMS, MODEL_PATH,
                        RAW_FIELDS, BASELINE_PATH)
from src.preprocessing import (load_raw, ensure_dataset, split_raw,
                               clean_data, build_preprocessor, DATA_PATH)
from src.features import (engineer_features)

from src.data_pipeline import (prepare_data)

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
import joblib

from datetime import datetime

import json



def build_model_input(data):
    """Build model input by doing cleaning and feature engineering"""

    # cleaning the data
    cleaned_data = clean_data(data)

    # feature engineering
    engineered_clean_data = engineer_features(cleaned_data)

    return engineered_clean_data


def train_model():
    """Train the model based on the data"""

    print("Training the model...")

    # loading, cleaning, engineering the data
    X_train, y_train, _, _, _, _ = prepare_data()

    # preprocessing step inside the pipeline
    preprocessor = build_preprocessor(X_train)

    xgb_classifier = XGBClassifier(
        **XGB_PARAMS)

    xgb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', xgb_classifier)
    ])

    # training the pipeline
    xgb_pipeline.fit(X_train, y_train)

    # save baseline for training
    save_baseline(X_train, y_train)

    # saving the trained pipeline
    joblib.dump(xgb_pipeline, MODEL_PATH)

    print("Trained model saved.")

    return xgb_pipeline


def save_baseline(X, y):
    """To save feature ranges from training data"""

    baseline = {}

    # save created time and num of rows
    baseline["created_at"] = datetime.now().isoformat()
    baseline["n_train_rows"] = len(X)

    for field in RAW_FIELDS:
        field_info = {}
        
        field_info["max"] = float(X[field].max())
        field_info["min"] = float(X[field].min())
        field_info["mean"] = float(X[field].mean())
        field_info["std"] = float(X[field].std())

        # writing each info into baseline file
        baseline[field] = field_info

    with open(BASELINE_PATH, "w") as file:
        json.dump(baseline, file, indent=4)
    





if __name__ == "__main__":
    
    trained_model = train_model()



