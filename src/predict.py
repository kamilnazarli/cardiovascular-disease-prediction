"""Making predictions based on given sample"""


import joblib
import pandas as pd

from src.config import (MODEL_PATH, RAW_FIELDS, THRESHOLD)

from src.data_pipeline import build_model_input


def load_model(path=MODEL_PATH):
    """Loading the existing model if the model is not given"""

    print("Loading the already trained model")

    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `python -m src.train` first"
        )

    return joblib.load(path)


def predict_sample(patient, model=None):
    """Predicting the given patient"""

    print("Making predictions")

    # Raising an error if we have missing fields in the given input
    missing_fields = [f for f in RAW_FIELDS if f not in patient]

    if missing_fields:
        raise ValueError(f"Missing field(s) in the input: {missing_fields}")


    model = model or load_model()
    row = pd.DataFrame([{f: patient[f] for f in RAW_FIELDS}])

    # making patient ready for model input
    X = build_model_input(row)

    proba = model.predict_proba(X)[:, 1]

    result = (proba >= THRESHOLD).astype(int)
    
    return "Sick" if result == 1 else "Healthy"


if __name__ == "__main__":


    # sample patient
    example = {
        "age": 23389,
        "gender": 1,
        "height": 170,
        "weight": 65,
        "ap_hi": 145,
        "ap_lo": 90,
        "cholesterol": 2,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1
    }

    print(f"Our patient is: {predict_sample(example)}")

