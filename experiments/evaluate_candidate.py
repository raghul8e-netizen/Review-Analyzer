"""One-time held-out test evaluation and real-world comparison for exp3c."""

from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from run_experiments import clean_text_v2  # noqa: E402
from test_sentiments import TEST_CASES  # noqa: E402
from train import LABEL_MAP, clean_text as clean_text_v1  # noqa: E402


def configure_console_encoding() -> None:
    """Ensure UTF-8 output on Windows consoles."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_eval_block(name: str, y_true: pd.Series, y_pred) -> dict:
    """Print full held-out test metrics and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )

    target_names = [f"{LABEL_MAP[i]} ({i})" for i in (0, 1, 2)]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=target_names, zero_division=0
    )

    print(f"\n=== {name} ===")
    print(f"Test Accuracy:    {acc:.4f}")
    print(f"Test Macro F1:    {macro_f1:.4f}")
    print(f"Test Weighted F1: {weighted_f1:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(pd.DataFrame(cm, index=target_names, columns=target_names))
    print("\nClassification Report:")
    print(report)

    return {
        "model": name,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "neg_prec": round(float(prec[0]), 4),
        "neg_rec": round(float(rec[0]), 4),
        "neg_f1": round(float(f1s[0]), 4),
        "neu_prec": round(float(prec[1]), 4),
        "neu_rec": round(float(rec[1]), 4),
        "neu_f1": round(float(f1s[1]), 4),
        "pos_prec": round(float(prec[2]), 4),
        "pos_rec": round(float(rec[2]), 4),
        "pos_f1": round(float(f1s[2]), 4),
        "support_total": int(sum(sup)),
    }


def main() -> None:
    """Evaluate production baseline vs exp3c once on test.csv and real-world cases."""
    configure_console_encoding()

    raw_test_path = PROJECT_DIR / "data" / "raw" / "test.csv"
    test_df = pd.read_csv(raw_test_path, encoding="utf-8").dropna(subset=["text", "label"])
    test_df["label"] = test_df["label"].astype(int)

    # Load existing production model + vectorizer (read-only)
    prod_model = joblib.load(PROJECT_DIR / "model" / "sentiment_model.pkl")
    prod_vec = joblib.load(PROJECT_DIR / "model" / "tfidf_vectorizer.pkl")

    # Load experimental pipeline (read-only)
    exp_pipe = joblib.load(
        PROJECT_DIR / "experiments" / "exp3c_combined_balanced_c1.pkl"
    )

    # Evaluate both on the exact same test.csv rows
    X_test_v1 = prod_vec.transform(test_df["text"].apply(clean_text_v1))
    prod_test_preds = prod_model.predict(X_test_v1)

    X_test_v2 = test_df["text"].apply(clean_text_v2)
    exp_test_preds = exp_pipe.predict(X_test_v2)

    prod_metrics = print_eval_block(
        "Original Production Model (Word 1-2, unweighted, C=2.0)",
        test_df["label"],
        prod_test_preds,
    )
    exp_metrics = print_eval_block(
        "Candidate exp3c (v2 clean, Word 1-2 + Char 3-5, balanced, C=1.0)",
        test_df["label"],
        exp_test_preds,
    )

    comp_df = pd.DataFrame([prod_metrics, exp_metrics])
    print("\n=== Side-by-Side Test Comparison ===")
    print(comp_df.to_string(index=False))

    # Real-world test cases against exp3c (without modifying test_results.csv)
    exp_realworld_rows = []
    exp_classes = [int(c) for c in exp_pipe.classes_]
    for idx, case in enumerate(TEST_CASES, start=1):
        cleaned = clean_text_v2(case["comment"])
        pred_id = int(exp_pipe.predict([cleaned])[0])
        probs = exp_pipe.predict_proba([cleaned])[0]
        conf_pct = round(float(probs[exp_classes.index(pred_id)]) * 100.0, 2)
        pred_name = LABEL_MAP[pred_id]

        if case["expected"] == "Ambiguous":
            match = "N/A"
        else:
            match = "True" if pred_name == case["expected"] else "False"

        exp_realworld_rows.append(
            {
                "id": idx,
                "category": case["category"],
                "comment": case["comment"],
                "expected_sentiment": case["expected"],
                "predicted_sentiment": pred_name,
                "predicted_label_id": pred_id,
                "confidence_pct": conf_pct,
                "matches_expectation": match,
            }
        )

    rw_df = pd.DataFrame(exp_realworld_rows)
    rw_out = PROJECT_DIR / "experiments" / "exp3c_realworld_results.csv"
    rw_df.to_csv(rw_out, index=False, encoding="utf-8")

    # Compare against original real-world results (read-only from test_results.csv)
    orig_rw_df = pd.read_csv(PROJECT_DIR / "test_results.csv", encoding="utf-8")

    clear_exp = rw_df[rw_df["expected_sentiment"] != "Ambiguous"]
    matched_exp = int((clear_exp["matches_expectation"] == "True").sum())
    clear_orig = orig_rw_df[orig_rw_df["expected_sentiment"] != "Ambiguous"]
    matched_orig = int((clear_orig["matches_expectation"].astype(str) == "True").sum())

    print("\n=== Real-World Test Cases (exp3c vs Original) ===")
    print(
        f"Original Model Agreement: {matched_orig} / {len(clear_orig)} "
        f"({matched_orig / len(clear_orig) * 100:.2f}%)"
    )
    print(
        f"Candidate exp3c Agreement: {matched_exp} / {len(clear_exp)} "
        f"({matched_exp / len(clear_exp) * 100:.2f}%)"
    )

    print("\nDetailed Real-World Comparison:")
    for (_, er), (_, orow) in zip(rw_df.iterrows(), orig_rw_df.iterrows()):
        changed = " [CHANGED]" if er["predicted_sentiment"] != orow["predicted_sentiment"] else ""
        short = er["comment"][:50] + "..." if len(er["comment"]) > 50 else er["comment"]
        print(
            f"[{er['id']:02d}] {er['category']:<20} | Exp={er['expected_sentiment']:<9} | "
            f"Orig={orow['predicted_sentiment']:<8} ({float(orow['confidence_pct']):>5.1f}%) | "
            f"exp3c={er['predicted_sentiment']:<8} ({er['confidence_pct']:>5.1f}%) | "
            f"Match={er['matches_expectation']:<5}{changed} | {short}"
        )

    print("\nRemaining Misclassified Real-World Cases (exp3c):")
    for _, er in clear_exp[clear_exp["matches_expectation"] == "False"].iterrows():
        print(
            f"- [{er['id']:02d}] ({er['category']}) Expected={er['expected_sentiment']}, "
            f"Predicted={er['predicted_sentiment']} ({er['confidence_pct']:.2f}%): {er['comment']}"
        )

    print(f"\nSaved exp3c real-world results to: {rw_out}")


if __name__ == "__main__":
    main()
