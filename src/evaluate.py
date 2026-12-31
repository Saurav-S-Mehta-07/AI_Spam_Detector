"""Independently evaluate the saved pipeline on the reproducible held-out split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from .predict import load_model
from .train import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    RANDOM_SEED,
    load_dataset,
    prepare_dataset,
)


def evaluate_saved_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Load the saved pipeline and evaluate it on the held-out test data."""
    pipeline = load_model(model_path)
    prepared = prepare_dataset(load_dataset(dataset_path))
    _, X_test, _, y_test = train_test_split(
        prepared["processed_message"],
        prepared["label"],
        test_size=0.20,
        random_state=random_seed,
        stratify=prepared["label"],
    )
    predictions = pipeline.predict(X_test)
    matrix = confusion_matrix(y_test, predictions, labels=["GENUINE", "SPAM"])
    report = classification_report(
        y_test,
        predictions,
        labels=["GENUINE", "SPAM"],
        target_names=["GENUINE", "SPAM"],
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, pos_label="SPAM", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, pos_label="SPAM", zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, pos_label="SPAM", zero_division=0)
        ),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "test_records": int(len(y_test)),
    }

