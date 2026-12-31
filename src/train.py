"""Train, compare, select, save, and report SMS spam classifiers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .preprocessing import preprocess_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "spam_classifier.joblib"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
RANDOM_SEED = 42
LABELS = ["GENUINE", "SPAM"]


def load_dataset(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the official tab-separated UCI dataset."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Place the official "
            "SMSSpamCollection file at data/raw/SMSSpamCollection."
        )

    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="latin-1", newline="") as dataset_file:
        reader = csv.reader(dataset_file, delimiter="\t", quotechar=None)
        for line_number, row in enumerate(reader, start=1):
            if len(row) != 2:
                raise ValueError(
                    f"Invalid tab-separated row at line {line_number}: "
                    f"expected 2 fields, found {len(row)}."
                )
            rows.append((row[0], row[1]))

    dataset = pd.DataFrame(rows, columns=["raw_label", "message"])
    if dataset.empty:
        raise ValueError("Dataset is empty.")
    if dataset["raw_label"].isna().any() or dataset["message"].isna().any():
        raise ValueError("Dataset contains missing label or message values.")
    invalid_labels = set(dataset["raw_label"]) - {"ham", "spam"}
    if invalid_labels:
        raise ValueError(f"Unexpected labels found: {sorted(invalid_labels)}")
    return dataset


def prepare_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    """Map labels, clean text, remove conflicts and duplicate messages."""
    required = {"raw_label", "message"}
    if not required.issubset(dataset.columns):
        raise ValueError(f"Dataset must contain columns {sorted(required)}.")

    prepared = dataset.copy()
    prepared["message"] = prepared["message"].astype("string").str.strip()
    prepared["label"] = prepared["raw_label"].map({"ham": "GENUINE", "spam": "SPAM"})
    prepared = prepared[
        prepared["label"].notna()
        & prepared["message"].notna()
        & prepared["message"].ne("")
    ].copy()
    if prepared.empty:
        raise ValueError("No valid records remain after cleaning.")

    conflicting = (
        prepared.groupby("message")["label"].nunique().gt(1)
    )
    conflicting_messages = set(conflicting[conflicting].index)
    prepared = prepared[~prepared["message"].isin(conflicting_messages)]
    prepared = prepared.drop_duplicates(subset="message", keep="first").copy()
    prepared["processed_message"] = prepared["message"].apply(
        lambda message: preprocess_text(message)
    )
    prepared = prepared[prepared["processed_message"].ne("")].copy()
    if prepared.empty:
        raise ValueError("No usable messages remain after preprocessing.")
    return prepared


def create_pipelines(random_seed: int = RANDOM_SEED) -> dict[str, Pipeline]:
    """Create the three candidate TF-IDF pipelines."""
    vectorizer_options = {
        "ngram_range": (1, 2),
        "max_features": 5000,
        "sublinear_tf": True,
        "token_pattern": r"(?u)\b\w+\b|[$€£¥₹]",
    }
    return {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**vectorizer_options)),
            ("classifier", MultinomialNB()),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**vectorizer_options)),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=random_seed,
            )),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(**vectorizer_options)),
            ("classifier", LinearSVC(random_state=random_seed)),
        ]),
    }


def evaluate_predictions(
    y_true: pd.Series,
    predictions: Any,
) -> dict[str, float | int]:
    """Calculate the metrics used for model comparison."""
    matrix = confusion_matrix(y_true, predictions, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "spam_precision": float(
            precision_score(y_true, predictions, pos_label="SPAM", zero_division=0)
        ),
        "spam_recall": float(
            recall_score(y_true, predictions, pos_label="SPAM", zero_division=0)
        ),
        "spam_f1": float(
            f1_score(y_true, predictions, pos_label="SPAM", zero_division=0)
        ),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
    }


def select_best_model(comparison: pd.DataFrame) -> str:
    """Select by spam recall, then false positives, then spam F1."""
    ranked = comparison.sort_values(
        ["spam_recall", "false_positives", "spam_f1"],
        ascending=[False, True, False],
    )
    return str(ranked.iloc[0]["model"])


def save_reports(
    comparison: pd.DataFrame,
    selected_name: str,
    y_test: pd.Series,
    predictions: Any,
    report_dir: str | Path,
) -> None:
    """Write comparison CSV, confusion matrix image, and classification report."""
    directory = Path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(directory / "model_comparison.csv", index=False)

    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    figure, axis = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=axis,
    )
    axis.set_title(f"Confusion Matrix - {selected_name}")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    figure.tight_layout()
    figure.savefig(directory / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
    )
    (directory / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )


def train_and_save(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    random_seed: int = RANDOM_SEED,
) -> tuple[Pipeline, pd.DataFrame, dict[str, Any]]:
    """Train all candidates, select the best, save pipeline, and write reports."""
    dataset = load_dataset(dataset_path)
    prepared = prepare_dataset(dataset)
    if prepared["label"].nunique() != 2:
        raise ValueError("Training requires both GENUINE and SPAM labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        prepared["processed_message"],
        prepared["label"],
        test_size=0.20,
        random_state=random_seed,
        stratify=prepared["label"],
    )
    pipelines = create_pipelines(random_seed)
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    predictions: dict[str, Any] = {}
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        predictions[name] = pipeline.predict(X_test)
        rows.append({"model": name, **evaluate_predictions(y_test, predictions[name])})

    comparison = pd.DataFrame(rows)
    selected_name = select_best_model(comparison)
    selected_pipeline = fitted[selected_name]
    selected_predictions = predictions[selected_name]
    selected_metrics = evaluate_predictions(y_test, selected_predictions)

    save_reports(
        comparison,
        selected_name,
        y_test,
        selected_predictions,
        report_dir,
    )
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipeline, model_file)

    metadata = {
        "selected_algorithm": selected_name,
        "selected_metrics": selected_metrics,
        "random_seed": random_seed,
        "test_size": 0.20,
        "class_labels": LABELS,
        "training_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "dataset_records": int(len(prepared)),
        "class_distribution": prepared["label"].value_counts().to_dict(),
        "preprocessing": "src.preprocessing.preprocess_text",
    }
    metadata_path = model_file.with_name("model_metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return selected_pipeline, comparison, metadata


def class_distribution(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> pd.Series:
    """Return the raw class distribution from the official dataset."""
    dataset = load_dataset(dataset_path)
    return dataset["raw_label"].value_counts()

