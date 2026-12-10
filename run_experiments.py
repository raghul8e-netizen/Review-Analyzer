"""Run controlled sentiment classification experiments on train and validation splits only."""

from pathlib import Path
import re
import sys
import time

try:
    import joblib
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        f1_score,
        precision_recall_fscore_support,
    )
    from sklearn.pipeline import FeatureUnion, Pipeline
except ImportError as exc:
    print(f"Missing required library: {exc}")
    sys.exit(1)

from train import LABEL_MAP, clean_text as clean_text_baseline


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
WHITESPACE_PATTERN = re.compile(r"\s+")

# Ordered contraction expansions (longest/specific forms before general n't).
CONTRACTION_PATTERNS = [
    (re.compile(r"\bcan't\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bcannot\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\blet's\b", re.IGNORECASE), "let us"),
    (re.compile(r"\b(\w+)n't\b", re.IGNORECASE), r"\1 not"),
    (re.compile(r"\b(\w+)'re\b", re.IGNORECASE), r"\1 are"),
    (re.compile(r"\b(\w+)'ve\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\b(\w+)'ll\b", re.IGNORECASE), r"\1 will"),
    (re.compile(r"\b(\w+)'d\b", re.IGNORECASE), r"\1 would"),
    (re.compile(r"\bi'm\b", re.IGNORECASE), "i am"),
]

# Keep >=2-char words, repeated !/? punctuation cues, and common Unicode emojis/symbols.
SENTIMENT_TOKEN_PATTERN = r"(?u)\b\w\w+\b|[!?]+|[\U0001F300-\U0001FAFF\u2600-\u27BF]"


def configure_console_encoding() -> None:
    """Ensure UTF-8 output on Windows consoles."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text_v2(text: str) -> str:
    """
    Preprocess text by expanding contractions while preserving emojis and !/? cues.

    Normalizes curly apostrophes, removes URLs and @mentions, strips '#' from
    hashtags, expands negations/contractions, and collapses extra whitespace.
    """
    cleaned = str(text).replace("’", "'").replace("‘", "'").lower()
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = MENTION_PATTERN.sub(" ", cleaned)
    cleaned = HASHTAG_PATTERN.sub(r"\1", cleaned)
    for pattern, replacement in CONTRACTION_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    # Collapse extreme punctuation runs (e.g. "!!!!!" -> "!!") to reduce sparsity.
    cleaned = re.sub(r"([!?])\1{2,}", r"\1\1", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def load_train_and_val(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ONLY train.csv and validation.csv (never touch test.csv during experiments)."""
    train_df = pd.read_csv(raw_dir / "train.csv", encoding="utf-8").dropna(subset=["text", "label"])
    val_df = pd.read_csv(raw_dir / "validation.csv", encoding="utf-8").dropna(subset=["text", "label"])

    train_df["label"] = train_df["label"].astype(int)
    val_df["label"] = val_df["label"].astype(int)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def build_pipeline(
    feature_mode: str,
    token_pattern: str,
    class_weight,
    c_val: float = 2.0,
) -> Pipeline:
    """Construct a scikit-learn Pipeline for a given experiment configuration."""
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
        token_pattern=token_pattern,
    )

    if feature_mode == "word":
        features = word_vectorizer
    elif feature_mode == "word_char":
        char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=50000,
            min_df=3,
            sublinear_tf=True,
        )
        features = FeatureUnion(
            [
                ("word_tfidf", word_vectorizer),
                ("char_tfidf", char_vectorizer),
            ]
        )
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")

    classifier = LogisticRegression(
        C=c_val,
        class_weight=class_weight,
        max_iter=1000,
        random_state=42,
    )

    return Pipeline(
        [
            ("features", features),
            ("classifier", classifier),
        ]
    )


def run_single_experiment(
    exp_id: str,
    name: str,
    train_texts: pd.Series,
    y_train: pd.Series,
    val_texts: pd.Series,
    y_val: pd.Series,
    pipeline: Pipeline,
    experiments_dir: Path,
) -> dict:
    """Fit pipeline on train, evaluate on train & validation, and save artifact."""
    start_time = time.perf_counter()
    pipeline.fit(train_texts, y_train)
    fit_seconds = time.perf_counter() - start_time

    train_preds = pipeline.predict(train_texts)
    val_preds = pipeline.predict(val_texts)

    train_acc = accuracy_score(y_train, train_preds)
    train_f1 = f1_score(y_train, train_preds, average="macro", zero_division=0)
    val_acc = accuracy_score(y_val, val_preds)
    val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)

    precisions, recalls, f1s, _ = precision_recall_fscore_support(
        y_val, val_preds, labels=[0, 1, 2], zero_division=0
    )

    artifact_path = experiments_dir / f"{exp_id}.pkl"
    joblib.dump(pipeline, artifact_path)
    artifact_mb = artifact_path.stat().st_size / (1024 * 1024)

    target_names = [f"{LABEL_MAP[i]} ({i})" for i in (0, 1, 2)]
    print(f"\n=== {exp_id}: {name} ===")
    print(
        f"Train Acc: {train_acc:.4f} | Train Macro F1: {train_f1:.4f} | "
        f"Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f} | "
        f"Overfit Gap (Acc): {(train_acc - val_acc):.4f} | "
        f"Fit Time: {fit_seconds:.2f}s | Artifact: {artifact_mb:.2f} MB"
    )
    print(
        classification_report(
            y_val,
            val_preds,
            labels=[0, 1, 2],
            target_names=target_names,
            zero_division=0,
        )
    )

    return {
        "exp_id": exp_id,
        "name": name,
        "train_acc": round(train_acc, 4),
        "train_macro_f1": round(train_f1, 4),
        "val_acc": round(val_acc, 4),
        "val_macro_f1": round(val_f1, 4),
        "overfit_acc_gap": round(train_acc - val_acc, 4),
        "overfit_f1_gap": round(train_f1 - val_f1, 4),
        "neg_precision": round(float(precisions[0]), 4),
        "neg_recall": round(float(recalls[0]), 4),
        "neg_f1": round(float(f1s[0]), 4),
        "neu_precision": round(float(precisions[1]), 4),
        "neu_recall": round(float(recalls[1]), 4),
        "neu_f1": round(float(f1s[1]), 4),
        "pos_precision": round(float(precisions[2]), 4),
        "pos_recall": round(float(recalls[2]), 4),
        "pos_f1": round(float(f1s[2]), 4),
        "fit_seconds": round(fit_seconds, 2),
        "artifact_mb": round(artifact_mb, 2),
    }


def main() -> None:
    """Execute baseline and controlled experiments on train and validation sets."""
    configure_console_encoding()

    project_dir = Path(__file__).resolve().parent
    raw_dir = project_dir / "data" / "raw"
    experiments_dir = project_dir / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_train_and_val(raw_dir)
    print(f"Loaded train ({len(train_df)} rows) and validation ({len(val_df)} rows).")

    train_clean_v1 = train_df["text"].apply(clean_text_baseline)
    val_clean_v1 = val_df["text"].apply(clean_text_baseline)
    train_clean_v2 = train_df["text"].apply(clean_text_v2)
    val_clean_v2 = val_df["text"].apply(clean_text_v2)

    default_token_pattern = r"(?u)\b\w\w+\b"

    experiments = [
        (
            "exp0_baseline",
            "Baseline (v1 clean, word 1-2, class_weight=None, C=2.0)",
            train_clean_v1,
            val_clean_v1,
            build_pipeline("word", default_token_pattern, class_weight=None, c_val=2.0),
        ),
        (
            "exp1_class_weight_balanced",
            "Exp 1: Class Weighting (v1 clean, word 1-2, class_weight='balanced', C=2.0)",
            train_clean_v1,
            val_clean_v1,
            build_pipeline("word", default_token_pattern, class_weight="balanced", c_val=2.0),
        ),
        (
            "exp2a_preprocess_unweighted",
            "Exp 2a: Better Preprocessing (v2 clean + emoji/punct tokens, class_weight=None, C=2.0)",
            train_clean_v2,
            val_clean_v2,
            build_pipeline("word", SENTIMENT_TOKEN_PATTERN, class_weight=None, c_val=2.0),
        ),
        (
            "exp2b_preprocess_balanced",
            "Exp 2b: Better Preprocessing + Balanced (v2 clean + emoji/punct, class_weight='balanced', C=2.0)",
            train_clean_v2,
            val_clean_v2,
            build_pipeline("word", SENTIMENT_TOKEN_PATTERN, class_weight="balanced", c_val=2.0),
        ),
        (
            "exp3a_char_ngrams_unweighted",
            "Exp 3a: Word + Char N-grams (v1 clean, word 1-2 + char_wb 3-5, class_weight=None, C=2.0)",
            train_clean_v1,
            val_clean_v1,
            build_pipeline("word_char", default_token_pattern, class_weight=None, c_val=2.0),
        ),
        (
            "exp3b_combined_balanced_c2",
            "Exp 3b: Combined (v2 clean + word 1-2 + char_wb 3-5 + balanced, C=2.0)",
            train_clean_v2,
            val_clean_v2,
            build_pipeline("word_char", SENTIMENT_TOKEN_PATTERN, class_weight="balanced", c_val=2.0),
        ),
        (
            "exp3c_combined_balanced_c1",
            "Exp 3c: Combined Regularized (v2 clean + word 1-2 + char_wb 3-5 + balanced, C=1.0)",
            train_clean_v2,
            val_clean_v2,
            build_pipeline("word_char", SENTIMENT_TOKEN_PATTERN, class_weight="balanced", c_val=1.0),
        ),
    ]

    results = []
    for exp_id, name, tr_x, va_x, pipe in experiments:
        row = run_single_experiment(
            exp_id=exp_id,
            name=name,
            train_texts=tr_x,
            y_train=train_df["label"],
            val_texts=va_x,
            y_val=val_df["label"],
            pipeline=pipe,
            experiments_dir=experiments_dir,
        )
        results.append(row)

    results_df = pd.DataFrame(results)
    summary_csv = experiments_dir / "experiment_results.csv"
    results_df.to_csv(summary_csv, index=False, encoding="utf-8")

    print("\n=== Experiment Comparison Summary ===")
    cols = [
        "exp_id",
        "val_acc",
        "val_macro_f1",
        "neg_recall",
        "neg_f1",
        "neu_f1",
        "pos_f1",
        "overfit_f1_gap",
        "fit_seconds",
        "artifact_mb",
    ]
    print(results_df[cols].to_string(index=False))

    best_row = results_df.sort_values(
        by=["val_macro_f1", "neg_recall"], ascending=[False, False]
    ).iloc[0]
    print(
        f"\nBest Experiment (by Val Macro F1, tie-broken by Neg Recall): "
        f"{best_row['exp_id']} -> val_macro_f1={best_row['val_macro_f1']:.4f}, "
        f"val_acc={best_row['val_acc']:.4f}, neg_recall={best_row['neg_recall']:.4f}"
    )
    print(f"Saved results table to: {summary_csv}")


if __name__ == "__main__":
    main()
