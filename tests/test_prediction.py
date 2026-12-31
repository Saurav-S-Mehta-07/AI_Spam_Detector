"""Tests for backend dataset, preprocessing, training, and prediction."""

from __future__ import annotations

import joblib
import pytest

from src.predict import (
    ModelNotFoundError,
    load_model,
    load_or_train_model,
    predict_message,
)
from src.preprocessing import preprocess_text
from src.train import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    load_dataset,
    train_and_save,
)


def test_dataset_loading() -> None:
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    assert len(dataset) == 5574
    assert set(dataset["raw_label"]) == {"ham", "spam"}


def test_preprocessing_preserves_spam_signals() -> None:
    text = "URGENT! Call +44 1234 567890 or code 12345 at https://bad.test now."
    processed = preprocess_text(text)
    assert "urgent" in processed
    assert "url_token" in processed
    assert "phone_token" in processed
    assert "number_token" in processed
    assert "https" not in processed


def test_preprocessing_email_currency_and_optional_stopwords() -> None:
    text = "The reward is $500. Email me at WIN@example.com"
    processed = preprocess_text(text, remove_stop_words=True)
    assert "$" in processed
    assert "email_token" in processed
    assert "number_token" in processed
    assert "the" not in processed.split()


def test_training_saving_and_loading(tmp_path) -> None:
    model_path = tmp_path / "model.joblib"
    report_dir = tmp_path / "reports"
    pipeline, comparison, metadata = train_and_save(
        dataset_path=DEFAULT_DATASET_PATH,
        model_path=model_path,
        report_dir=report_dir,
    )
    assert pipeline is not None
    assert set(comparison["model"]) == {
        "Multinomial Naive Bayes",
        "Logistic Regression",
        "Linear SVM",
    }
    assert model_path.is_file()
    assert (report_dir / "model_comparison.csv").is_file()
    assert (report_dir / "confusion_matrix.png").is_file()
    assert (report_dir / "classification_report.txt").is_file()
    assert metadata["selected_algorithm"] in set(comparison["model"])
    loaded = joblib.load(model_path)
    assert loaded.predict(["urgent free prize phone_token"]) is not None


def test_real_model_loads() -> None:
    model = load_model(DEFAULT_MODEL_PATH)
    assert model is not None


def test_spam_prediction() -> None:
    result = predict_message(
        "URGENT! You have won a cash prize. Call 09061701461 now.",
        model_path=DEFAULT_MODEL_PATH,
    )
    assert result["prediction"] == "SPAM"


def test_genuine_prediction() -> None:
    result = predict_message(
        "Hi, are we still meeting for lunch tomorrow?",
        model_path=DEFAULT_MODEL_PATH,
    )
    assert result["prediction"] == "GENUINE"


@pytest.mark.parametrize("message", ["", "   ", "\t\n"])
def test_empty_input(message: str) -> None:
    with pytest.raises(ValueError):
        predict_message(message, model_path=DEFAULT_MODEL_PATH)


@pytest.mark.parametrize("message", [None, 123, ["message"]])
def test_invalid_input(message: object) -> None:
    with pytest.raises(TypeError):
        predict_message(message, model_path=DEFAULT_MODEL_PATH)


def test_missing_model_handling(tmp_path) -> None:
    missing_model = tmp_path / "missing.joblib"
    missing_dataset = tmp_path / "missing-dataset"
    with pytest.raises(ModelNotFoundError):
        load_or_train_model(missing_model, missing_dataset)
    with pytest.raises(ModelNotFoundError):
        load_model(missing_model)

