"""Making predictions based on given sample"""


import joblib
import json
import pandas as pd

from src.config import (MODEL_PATH, RAW_FIELDS, THRESHOLD,
                        NEGATIVE_THRESHOLD, POSITIVE_THRESHOLD, BASELINE_PATH)

from src.data_pipeline import build_model_input
from src.validation import check_out_range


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
    # print(f"Patient: {patient.model_dump()}")
    patient_dict = patient.model_dump()
    missing_fields = [f for f in RAW_FIELDS if f not in patient_dict]

    # validate each field to get warnings about feature ranges
    warnings = check_out_range(patient_dict, load_baseline(BASELINE_PATH))

    if missing_fields:
        raise ValueError(f"Missing field(s) in the input: {missing_fields}")

    model = model or load_model()

    row = pd.DataFrame([{f: patient_dict[f] for f in RAW_FIELDS}])

    # making patient ready for model input
    X = build_model_input(row)

    proba = float(model.predict_proba(X)[0, 1])

    return predict_with_policy(proba, warnings)


def predict_with_policy(
    probability,
    warnings,
    negative_threshold=NEGATIVE_THRESHOLD,
    positive_threshold=POSITIVE_THRESHOLD,
):
    if probability < negative_threshold:
        decision = "Negative"

    elif probability > positive_threshold:
        decision = "Positive"

    else:
        decision = "Review"

    confidence = max(probability, 1 - probability)

    if confidence >= 0.90:
        confidence_level = "High"
    elif confidence >= 0.70:
        confidence_level = "Medium"
    else:
        confidence_level = "Low"


    return {
        "probability": probability,
        "decision": decision,
        "confidence": confidence,
        "confidence_level": confidence_level,
        "warnings": warnings
    }


def load_baseline(baseline_path):
    """Load the data from existing baseline file"""

    with open(baseline_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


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

