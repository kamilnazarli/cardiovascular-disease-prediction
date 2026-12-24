"""Data preparation before modeling"""


from src.preprocessing import (load_raw, clean_data, split_raw)
from src.features import engineer_features
from src.config import (DATA_PATH, TARGET)



def build_model_input(data):
    """Build model input by doing cleaning and feature engineering"""

    # cleaning the data
    cleaned_data = clean_data(data)

    # feature engineering
    engineered_clean_data = engineer_features(cleaned_data)

    return engineered_clean_data


def prepare_data():
    """Preparing data for train, prediction and evaluation phases"""

    data = load_raw(DATA_PATH)

    cleaned_engineered_data = build_model_input(data)

    train_df, val_df, test_df = split_raw(cleaned_engineered_data)

    def split_(df):
        """Returning X and y from each dataframe"""
        X, y = df.drop(columns=[TARGET]), df[TARGET]

        return X, y

    X_train, y_train = split_(train_df)
    X_val, y_val = split_(val_df)
    X_test, y_test = split_(test_df)

    return X_train, y_train, X_val, y_val, X_test, y_test