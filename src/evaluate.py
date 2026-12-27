"""
    Model performance evaluation
"""


from src.config import (TARGET, THRESHOLD)
from src.data_pipeline import prepare_data
from src.preprocessing import build_preprocessor, split_raw
from src.predict import load_model

import time
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def evaluate_model(model=None):
    """Evaluate model's performance on unseen data"""

    print("Evaluating the model...")

    model = model or load_model()

    # making the input relevant for the model
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data()

    # Predictions
    start_inference = time.time()

    y_train_proba = model.predict_proba(X_train)[:, 1]
    y_train_pred = (y_train_proba >= THRESHOLD).astype(int)
    # y_train_pred = model.predict(X_train)

    y_val_proba = model.predict_proba(X_val)[:, 1]
    y_val_pred = (y_val_proba >= THRESHOLD).astype(int)
    # y_val_pred = model.predict(X_val)

    end_inference = time.time()

    # Inference time per sample
    inference_time = (
        end_inference - start_inference
    ) / (len(X_train) + len(X_val))

    # Accuracy
    train_accuracy = accuracy_score(y_train, y_train_pred)
    val_accuracy = accuracy_score(y_val, y_val_pred)

    # Precision
    precision = precision_score(
        y_val, y_val_pred, zero_division=0
    )

    # Recall
    recall = recall_score(
        y_val, y_val_pred, zero_division=0
    )

    # F1-score
    f1 = f1_score(
        y_val, y_val_pred, zero_division=0
    )

    # 8. ROC-AUC
    if hasattr(model, "predict_proba"):
        y_val_score = model.predict_proba(X_val)[:, 1]
        roc_auc = roc_auc_score(y_val, y_val_score)

    elif hasattr(model, "decision_function"):
        y_val_score = model.decision_function(X_val)
        roc_auc = roc_auc_score(y_val, y_val_score)

    else:
        roc_auc = np.nan

    # Store results
    result = {
        "Train Accuracy": train_accuracy,
        "Validation Accuracy": val_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc,
        "Inference Time/Sample": inference_time
    }

    # displaying the result for given model
    print(f"Model performance:\n{pd.Series(result)}")

    # Store fitted model
    # trained_models[name] = model

    # return model


if __name__ == "__main__":
    evaluate_model()