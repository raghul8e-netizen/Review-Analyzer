"""Train and evaluate a multiclass Logistic Regression sentiment classifier."""

from pathlib import Path
import re
import sys

try:
    import joblib
    import pandas as pd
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
except ImportError as exc:
    print(
        f"Missing required library: {exc}. "
        "Please install dependencies first with: pip install -r requirements.txt"
    )
    sys.exit(1)


LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}
EXPECTED_COLUMNS = ("text", "label")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
WHITESPACE_PATTERN = re.compile(r"\s+")


def configure_console_encoding() -> None:
    """Ensure UTF-8 console output on Windows so text prints cleanly."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_dataset_splits(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load train, validation, and test CSV files from data/raw/."""
    splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "validation", "test"):
        csv_path = raw_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Required dataset file not found: {csv_path}. "
                "Run download_dataset.py first."
            )

        df = pd.read_csv(csv_path, encoding="utf-8")
        missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"File '{csv_path}' is missing required columns: {missing_cols}"
            )
        splits[split_name] = df
    return splits


def clean_text(text: str) -> str:
    """
    Perform light text preprocessing while preserving sentiment cues.

    Keeps negations (e.g., 'not', 'never', "don't"), punctuation emphasis,
    and hashtag words while removing URLs, @mentions, and extra whitespace.
    """
    cleaned = str(text).lower()
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = MENTION_PATTERN.sub(" ", cleaned)
    cleaned = HASHTAG_PATTERN.sub(r"\1", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def inspect_and_clean_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Inspect missing/invalid records, drop them, and preprocess text."""
    total_rows = len(df)
    missing_text = int(df["text"].isna().sum())
    missing_label = int(df["label"].isna().sum())

    cleaned_df = df.dropna(subset=["text", "label"]).copy()
    cleaned_df["label"] = pd.to_numeric(cleaned_df["label"], errors="coerce")
    cleaned_df = cleaned_df.dropna(subset=["label"])
    cleaned_df["label"] = cleaned_df["label"].astype(int)
    cleaned_df = cleaned_df[cleaned_df["label"].isin(LABEL_MAP.keys())]

    empty_raw_text = int((cleaned_df["text"].astype(str).str.strip() == "").sum())
    cleaned_df["clean_text"] = cleaned_df["text"].apply(clean_text)

    empty_after_clean = int((cleaned_df["clean_text"] == "").sum())
    cleaned_df = cleaned_df[cleaned_df["clean_text"] != ""].reset_index(drop=True)

    print(
        f"[{split_name}] Total: {total_rows} | "
        f"Missing text: {missing_text}, Missing label: {missing_label}, "
        f"Empty raw text: {empty_raw_text}, Empty after cleaning: {empty_after_clean} | "
        f"Remaining valid rows: {len(cleaned_df)}"
    )
    return cleaned_df


def evaluate_predictions(y_true: pd.Series, y_pred, split_name: str) -> dict[str, float]:
    """Compute and print standard multiclass classification metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    target_names = [f"{LABEL_MAP[i]} ({i})" for i in sorted(LABEL_MAP.keys())]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=target_names,
        zero_division=0,
    )

    print(f"\n=== {split_name} Evaluation Results ===")
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Precision (macro):  {precision_macro:.4f}")
    print(f"Recall (macro):     {recall_macro:.4f}")
    print(f"F1-score (macro):   {f1_macro:.4f}")
    print(f"F1-score (weighted):{f1_weighted:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted for [0:Neg, 1:Neu, 2:Pos]):")
    print(pd.DataFrame(cm, index=target_names, columns=target_names))
    print("\nClassification Report:")
    print(report)

    return {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


def tune_and_train_model(
    X_train_text: pd.Series,
    y_train: pd.Series,
    X_val_text: pd.Series,
    y_val: pd.Series,
) -> tuple[TfidfVectorizer, LogisticRegression, dict]:
    """
    Fit TF-IDF on training text only and tune Logistic Regression on validation data.

    Returns the best (vectorizer, model, best_config) selected by validation macro F1.
    """
    vectorizer_configs = [
        {"ngram_range": (1, 1), "max_features": 25000, "min_df": 2, "sublinear_tf": True},
        {"ngram_range": (1, 2), "max_features": 50000, "min_df": 2, "sublinear_tf": True},
    ]
    c_values = [0.5, 1.0, 2.0, 5.0]
    class_weights = [None, "balanced"]

    best_score = -1.0
    best_vectorizer = None
    best_model = None
    best_config = {}

    print("\n=== Tuning TF-IDF + Logistic Regression on Validation Set ===")
    for vec_params in vectorizer_configs:
        # Fit TF-IDF strictly on training data to prevent data leakage.
        vectorizer = TfidfVectorizer(**vec_params)
        X_train_vec = vectorizer.fit_transform(X_train_text)
        X_val_vec = vectorizer.transform(X_val_text)

        for c_val in c_values:
            for cw in class_weights:
                model = LogisticRegression(
                    C=c_val,
                    class_weight=cw,
                    max_iter=1000,
                    random_state=42,
                )
                model.fit(X_train_vec, y_train)
                val_preds = model.predict(X_val_vec)

                val_acc = accuracy_score(y_val, val_preds)
                val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)

                print(
                    f"ngram={vec_params['ngram_range']}, "
                    f"max_features={vec_params['max_features']}, "
                    f"C={c_val}, class_weight={cw} -> "
                    f"val_acc={val_acc:.4f}, val_f1_macro={val_f1:.4f}"
                )

                if val_f1 > best_score:
                    best_score = val_f1
                    best_vectorizer = vectorizer
                    best_model = model
                    best_config = {
                        **vec_params,
                        "C": c_val,
                        "class_weight": cw,
                        "val_acc": val_acc,
                        "val_f1_macro": val_f1,
                    }

    if best_vectorizer is None or best_model is None:
        raise RuntimeError("Model tuning failed to produce a valid model.")

    print(
        "\nSelected Best Configuration: "
        f"ngram_range={best_config['ngram_range']}, "
        f"max_features={best_config['max_features']}, "
        f"C={best_config['C']}, "
        f"class_weight={best_config['class_weight']} "
        f"(val_f1_macro={best_config['val_f1_macro']:.4f})"
    )
    return best_vectorizer, best_model, best_config


def save_artifacts(
    model_dir: Path,
    model: LogisticRegression,
    vectorizer: TfidfVectorizer,
) -> tuple[Path, Path]:
    """Persist trained model and TF-IDF vectorizer with joblib."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "sentiment_model.pkl"
    vectorizer_path = model_dir / "tfidf_vectorizer.pkl"

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    return model_path, vectorizer_path


def predict_sentiment(
    comments: list[str],
    model: LogisticRegression,
    vectorizer: TfidfVectorizer,
) -> list[dict[str, object]]:
    """Predict sentiment labels and probabilities for new raw comments."""
    cleaned = [clean_text(comment) for comment in comments]
    features = vectorizer.transform(cleaned)
    preds = model.predict(features)
    probs = model.predict_proba(features)

    results = []
    for comment, pred, prob_row in zip(comments, preds, probs):
        label_id = int(pred)
        results.append(
            {
                "comment": comment,
                "label_id": label_id,
                "label_name": LABEL_MAP[label_id],
                "confidence": float(prob_row[label_id]),
            }
        )
    return results


def main() -> None:
    """Run the full preprocessing, training, validation, testing, and saving pipeline."""
    configure_console_encoding()

    project_dir = Path(__file__).resolve().parent
    raw_dir = project_dir / "data" / "raw"
    model_dir = project_dir / "model"

    print("=== Step 1: Loading Raw Dataset Splits ===")
    try:
        raw_splits = load_dataset_splits(raw_dir)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error loading dataset files: {exc}")
        sys.exit(1)

    print("\n=== Step 2: Inspecting Missing Values and Cleaning Text ===")
    cleaned_splits = {
        name: inspect_and_clean_split(df, name) for name, df in raw_splits.items()
    }

    train_df = cleaned_splits["train"]
    val_df = cleaned_splits["validation"]
    test_df = cleaned_splits["test"]

    print("\n=== Step 3: Vectorization, Training, and Validation Tuning ===")
    try:
        best_vectorizer, best_model, _ = tune_and_train_model(
            train_df["clean_text"],
            train_df["label"],
            val_df["clean_text"],
            val_df["label"],
        )
    except Exception as exc:
        print(f"Error during model training/tuning: {exc}")
        sys.exit(1)

    # Show detailed metrics for the selected model on the validation split.
    val_features = best_vectorizer.transform(val_df["clean_text"])
    val_predictions = best_model.predict(val_features)
    evaluate_predictions(val_df["label"], val_predictions, "Validation Set (Best Model)")

    print("\n=== Step 4: Final Evaluation on Unseen Test Set ===")
    test_features = best_vectorizer.transform(test_df["clean_text"])
    test_predictions = best_model.predict(test_features)
    evaluate_predictions(test_df["label"], test_predictions, "Test Set (Final Model)")

    print("\n=== Step 5: Saving Model and TF-IDF Vectorizer ===")
    try:
        model_path, vectorizer_path = save_artifacts(
            model_dir, best_model, best_vectorizer
        )
    except OSError as exc:
        print(f"Error saving model artifacts: {exc}")
        sys.exit(1)

    print(f"Saved trained model to:     {model_path}")
    print(f"Saved TF-IDF vectorizer to: {vectorizer_path}")

    # Verify saved artifacts can be reloaded from disk cleanly.
    loaded_model = joblib.load(model_path)
    loaded_vectorizer = joblib.load(vectorizer_path)
    sample_check = predict_sentiment(
        [test_df["text"].iloc[0]], loaded_model, loaded_vectorizer
    )
    print(
        "\nReload verification passed on first test record -> "
        f"predicted={sample_check[0]['label_name']} ({sample_check[0]['label_id']}), "
        f"confidence={sample_check[0]['confidence']:.4f}"
    )


if __name__ == "__main__":
    main()
