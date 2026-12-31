"""Load-or-train and run reusable SMS spam predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from .preprocessing import preprocess_text
from .train import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    train_and_save,
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when neither a model nor a usable dataset is available."""


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a saved complete pipeline or raise an actionable error."""
    path = Path(model_path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"Model not found: {path}. Train with src.train.train_and_save() "
            "or place a saved pipeline at models/spam_classifier.joblib."
        )
    loaded = joblib.load(path)
    if not isinstance(loaded, Pipeline):
        raise TypeError(f"Expected a sklearn Pipeline at {path}.")
    return loaded


def load_or_train_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> Pipeline:
    """Load the model; train once when missing and dataset is available."""
    path = Path(model_path)
    if path.is_file():
        return load_model(path)

    dataset = Path(dataset_path)
    if not dataset.is_file():
        raise ModelNotFoundError(
            f"Neither model ({path}) nor dataset ({dataset}) exists. "
            "Place the official SMSSpamCollection file at "
            "data/raw/SMSSpamCollection or provide a saved model."
        )
    pipeline, _, _ = train_and_save(
        dataset_path=dataset,
        model_path=path,
    )
    return pipeline


def validate_message(message: object) -> str:
    """Validate a live SMS message."""
    if not isinstance(message, str):
        raise TypeError("SMS message must be a string.")
    if not message.strip():
        raise ValueError("SMS message cannot be empty or whitespace-only.")
    return message


def predict_message(
    message: object,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Predict SPAM/GENUINE and return confidence when supported."""
    validated = validate_message(message)
    pipeline = model if model is not None else load_or_train_model(model_path)
    processed = preprocess_text(validated)
    prediction = str(pipeline.predict([processed])[0])

    confidence: float | None = None
    classifier = pipeline.named_steps.get("classifier")
    if classifier is not None and hasattr(classifier, "predict_proba"):
        probability = pipeline.predict_proba([processed])[0]
        classes = list(pipeline.classes_)
        confidence = float(probability[classes.index(prediction)])

    return {
        "prediction": prediction,
        "confidence": confidence,
        "confidence_supported": confidence is not None,
    }

