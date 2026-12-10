"""Real-world sentiment test suite targeting the running Flask /predict API."""

import csv
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request


API_URL = "http://127.0.0.1:5000/predict"
OUTPUT_CSV = Path(__file__).resolve().parent / "test_results.csv"

TEST_CASES = [
    # 1. Clearly positive comments
    {
        "category": "Clearly Positive",
        "comment": "I absolutely love this product! Best purchase I have made all year.",
        "expected": "Positive",
    },
    {
        "category": "Clearly Positive",
        "comment": "Customer support resolved my issue within minutes. Truly impressive service!",
        "expected": "Positive",
    },
    {
        "category": "Clearly Positive",
        "comment": "The new update is fast, clean, and super easy to use.",
        "expected": "Positive",
    },
    # 2. Clearly negative comments
    {
        "category": "Clearly Negative",
        "comment": "This app crashes every single time I open it. Complete waste of money.",
        "expected": "Negative",
    },
    {
        "category": "Clearly Negative",
        "comment": "Terrible experience from start to finish. I will never order from here again.",
        "expected": "Negative",
    },
    {
        "category": "Clearly Negative",
        "comment": "The food arrived cold and the packaging was completely damaged.",
        "expected": "Negative",
    },
    # 3. Neutral comments
    {
        "category": "Neutral",
        "comment": "The package was delivered to the front desk at 2:15 PM.",
        "expected": "Neutral",
    },
    {
        "category": "Neutral",
        "comment": "The quarterly meeting has been moved from Tuesday to Thursday morning.",
        "expected": "Neutral",
    },
    {
        "category": "Neutral",
        "comment": "This device weighs 420 grams and includes a USB-C cable in the box.",
        "expected": "Neutral",
    },
    # 4. Sarcastic comments
    {
        "category": "Sarcastic",
        "comment": "Oh great, another two-hour flight delay. Just what I needed today!",
        "expected": "Negative",
    },
    {
        "category": "Sarcastic",
        "comment": "Wow, waiting 45 minutes on hold just to get disconnected is pure perfection.",
        "expected": "Negative",
    },
    {
        "category": "Sarcastic",
        "comment": "Thanks a lot for shipping my fragile mug in a paper envelope with zero bubble wrap.",
        "expected": "Negative",
    },
    # 5. Mixed-emotion comments (no single unambiguous label)
    {
        "category": "Mixed Emotion",
        "comment": "The camera quality is stunning, but the battery barely lasts half a day.",
        "expected": "Ambiguous",
    },
    {
        "category": "Mixed Emotion",
        "comment": "I enjoyed the storyline and acting, though the ending felt rushed and disappointing.",
        "expected": "Ambiguous",
    },
    # 6. Very short comments
    {
        "category": "Very Short",
        "comment": "Awesome!",
        "expected": "Positive",
    },
    {
        "category": "Very Short",
        "comment": "Awful.",
        "expected": "Negative",
    },
    {
        "category": "Very Short",
        "comment": "Okay.",
        "expected": "Neutral",
    },
    # 7. Long comments
    {
        "category": "Long",
        "comment": (
            "I have been using this software daily for the past six months for both work "
            "and personal projects. Overall, the interface is intuitive, syncing across "
            "devices is reliable, and the recent performance improvements made loading large "
            "files noticeably faster. I definitely recommend it to anyone looking for a "
            "dependable tool."
        ),
        "expected": "Positive",
    },
    {
        "category": "Long",
        "comment": (
            "After waiting nearly three weeks for delivery, the item finally arrived with "
            "missing parts and scratched surfaces. When I contacted the help center, I got "
            "passed between three different agents and still have not received a refund or "
            "replacement. This has been one of the most frustrating shopping experiences I "
            "have ever dealt with."
        ),
        "expected": "Negative",
    },
    # 8. Slang and informal English
    {
        "category": "Slang / Informal",
        "comment": "ngl this new album slaps, been on repeat all day fr",
        "expected": "Positive",
    },
    {
        "category": "Slang / Informal",
        "comment": "bruh this update is straight up trash, laggy af rn",
        "expected": "Negative",
    },
    # 9. Negation sentences
    {
        "category": "Negation",
        "comment": "I do not like the new design at all, and it is not helpful.",
        "expected": "Negative",
    },
    {
        "category": "Negation",
        "comment": "Not bad at all! Honestly, I didn't expect it to work this smoothly.",
        "expected": "Positive",
    },
    # 10. Comments containing punctuation and emojis
    {
        "category": "Punctuation & Emojis",
        "comment": "YESSS!! Finally got the job offer!! 🎉🥳❤️",
        "expected": "Positive",
    },
    {
        "category": "Punctuation & Emojis",
        "comment": "Seriously?! Still broken after the patch?! 😡👎💔",
        "expected": "Negative",
    },
]


def configure_console_encoding() -> None:
    """Ensure UTF-8 console output on Windows so emojis print cleanly."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def call_predict_api(comment: str, api_url: str = API_URL) -> dict:
    """Send a POST JSON request to the Flask /predict endpoint and return parsed JSON."""
    payload = json.dumps({"comment": comment}).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            raw_body = response.read().decode("utf-8")
            return json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} error from API: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Could not connect to Flask API at {api_url}. "
            f"Make sure app.py is running. Details: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise TimeoutError(f"Request to {api_url} timed out.") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from API: {exc}") from exc


def save_results_csv(rows: list[dict], output_path: Path) -> None:
    """Write test results to a CSV file."""
    fieldnames = [
        "id",
        "category",
        "comment",
        "expected_sentiment",
        "predicted_sentiment",
        "predicted_label_id",
        "confidence_pct",
        "matches_expectation",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict]) -> None:
    """Display results table, agreement rate, category breakdown, and misclassifications."""
    print("\n=== Real-World Sentiment Test Results ===")
    for row in rows:
        short_comment = (
            row["comment"][:55] + "..." if len(row["comment"]) > 55 else row["comment"]
        )
        print(
            f"[{row['id']:02d}] {row['category']:<20} | "
            f"Expected: {row['expected_sentiment']:<9} | "
            f"Predicted: {row['predicted_sentiment']:<8} ({row['confidence_pct']:>6.2f}%) | "
            f"Match: {row['matches_expectation']:<9} | {short_comment}"
        )

    clear_rows = [r for r in rows if r["expected_sentiment"] != "Ambiguous"]
    matched_rows = [r for r in clear_rows if r["matches_expectation"] == "True"]
    misclassified = [r for r in clear_rows if r["matches_expectation"] == "False"]

    agreement_pct = (len(matched_rows) / len(clear_rows) * 100.0) if clear_rows else 0.0
    print("\n=== Summary Metrics (Clearly Labelled Cases) ===")
    print(f"Total test cases:             {len(rows)}")
    print(f"Clearly labelled test cases:  {len(clear_rows)}")
    print(f"Matched expectations:         {len(matched_rows)} / {len(clear_rows)}")
    print(f"Overall agreement percentage: {agreement_pct:.2f}%")

    print("\n=== Agreement by Category ===")
    categories = []
    for r in rows:
        if r["category"] not in categories:
            categories.append(r["category"])

    for cat in categories:
        cat_rows = [r for r in rows if r["category"] == cat]
        cat_clear = [r for r in cat_rows if r["expected_sentiment"] != "Ambiguous"]
        if not cat_clear:
            preds = ", ".join(
                f"{r['predicted_sentiment']} ({r['confidence_pct']:.2f}%)" for r in cat_rows
            )
            print(f"  {cat:<22}: Ambiguous / Mixed -> {preds}")
        else:
            cat_ok = sum(1 for r in cat_clear if r["matches_expectation"] == "True")
            print(f"  {cat:<22}: {cat_ok}/{len(cat_clear)} matched")

    print("\n=== Misclassified Clearly Labelled Comments ===")
    if not misclassified:
        print("None!")
    else:
        for r in misclassified:
            print(
                f"- [{r['id']:02d}] ({r['category']}) Expected={r['expected_sentiment']}, "
                f"Predicted={r['predicted_sentiment']} ({r['confidence_pct']:.2f}%): "
                f"{r['comment']}"
            )


def main() -> None:
    """Run all test cases against the Flask API and save results to CSV."""
    configure_console_encoding()
    print(f"Running {len(TEST_CASES)} real-world sentiment test cases against {API_URL}...")

    results: list[dict] = []
    for idx, case in enumerate(TEST_CASES, start=1):
        try:
            api_resp = call_predict_api(case["comment"])
        except (ConnectionError, TimeoutError, RuntimeError) as exc:
            print(f"\nAPI Error on test case {idx}: {exc}")
            sys.exit(1)

        predicted = api_resp["sentiment"]
        label_id = api_resp["label_id"]
        confidence = float(api_resp["confidence"])

        if case["expected"] == "Ambiguous":
            match_status = "N/A"
        else:
            match_status = "True" if predicted == case["expected"] else "False"

        results.append(
            {
                "id": idx,
                "category": case["category"],
                "comment": case["comment"],
                "expected_sentiment": case["expected"],
                "predicted_sentiment": predicted,
                "predicted_label_id": label_id,
                "confidence_pct": round(confidence, 2),
                "matches_expectation": match_status,
            }
        )

    save_results_csv(results, OUTPUT_CSV)
    print_summary(results)
    print(f"\nSaved detailed test results to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
