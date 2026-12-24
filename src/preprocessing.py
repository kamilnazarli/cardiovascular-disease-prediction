"""
    Getting the data, cleaning, splitting and preprocessing it
"""

from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from src.config import (DATA_PATH, KAGGLE_DATASET, TARGET,
                        RANDOM_SEED, TEST_SIZE, VAL_SIZE_OF_TESTVAL)

import pandas as pd
import numpy as np


def ensure_dataset(path):

    """Return the path to cardio_train.csv, download it from kaggle if missing"""
    path = Path(path)
    if path.exists():
        return path

    try:
        import kagglehub
        folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        source = next(folder.glob("*.csv"))
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, path)
        return path
    
    except Exception as e:
        raise FileNotFoundError(f"Couldn't find or download the dataset: {e}")


def load_raw(path):
    """Read the raw file and drop useless columns like id"""

    print("Loading the data...")

    ensure_dataset(path)

    return pd.read_csv(path, sep=";").drop(columns=["id"])



def split_raw(df):
    """Split into train, validation, and test """

    print("Splitting the data...")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # splitting by 70/15/15 rule
    X_train, X_val_test, y_train, y_val_test = train_test_split(X, y,
                                                            test_size=TEST_SIZE,
                                                            stratify=y,
                                                            random_state=RANDOM_SEED)

    X_val, X_test, y_val, y_test = train_test_split(X_val_test, y_val_test,
                                                test_size=VAL_SIZE_OF_TESTVAL,
                                                stratify=y_val_test,
                                                random_state=RANDOM_SEED)

    def with_target(X_, y_):
        """To return all these splits as seperate dataframes"""
        out = X_.copy()
        out[TARGET] = y_

        return out

    return with_target(X_train, y_train), with_target(X_val, y_val), with_target(X_test, y_test)


def clean_data(df):

    """Applying cleaning rules"""    

    print("Cleaning the data...")

    # dropping duplicated rows
    df = df.drop_duplicates()

    # converting days to years to remove high cardinality
    df = df.copy()
    df["age"] = (df["age"].astype("float32") / 365.25).round(2)

    # arterial pressure ranges applied to X
    low_ap_mask = df["ap_lo"].between(40, 140)
    high_ap_mask = df["ap_hi"].between(60, 250)


    # invalid arterial pressure mask in df
    invalid_ap = ((df["ap_hi"] <= 0)
                | (df["ap_lo"] <= 0)
                | (df["ap_hi"] <= df["ap_lo"]))

    # weight and height ranges applied to df
    weight_mask = df["weight"].between(40, 200)
    height_mask = df["height"].between(140, 210)


    # accepted ap(arterial pressure)
    accepted_ap_mask = (high_ap_mask & low_ap_mask & ~invalid_ap)

    df_cleaned = df[weight_mask & height_mask & accepted_ap_mask]


    return df_cleaned


def build_preprocessor(X):
    """Buiding preprocessor based on given data"""

    numerical_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, numerical_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])

    return preprocessor