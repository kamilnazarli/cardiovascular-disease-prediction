"""
    Model training and cross-validation
"""

from src.config import (TARGET, XGB_PARAMS, MODEL_PATH)
from src.preprocessing import (load_raw, ensure_dataset, split_raw,
                               clean_data, build_preprocessor, DATA_PATH)
from src.features import (engineer_features)

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
import joblib


def build_model_input(data):
    """Build model input by doing cleaning and feature engineering"""

    # cleaning the data
    cleaned_data = clean_data(data)

    # feature engineering
    engineered_clean_data = engineer_features(cleaned_data)

    return engineered_clean_data


def train_model():
    """Train the model based on the data"""

    # Ensuring the path
    ensured_path = ensure_dataset(DATA_PATH)


    # loading the initial dataset
    data = load_raw(ensured_path)

    # making the input relevant for the model
    engineered_clean_data = build_model_input(data)

    # Splitting the raw data
    train_df, val_df, test_df = split_raw(engineered_clean_data)

    # preprocessing step inside the pipeline
    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    preprocessor = build_preprocessor(X_train)

    xgb_classifier = XGBClassifier(**XGB_PARAMS)

    xgb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', xgb_classifier)
    ])

    # training the pipeline
    xgb_pipeline.fit(X_train, y_train)

    # saving the trained pipeline
    joblib.dump(xgb_pipeline, MODEL_PATH)



if __name__ == "__main__":
    train_model()



