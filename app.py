"""Flask web application for three-class Sentiment Analysis."""

from pathlib import Path
import sys

from flask import Flask, jsonify, render_template, request
import joblib

from train import LABEL_MAP, clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "tfidf_vectorizer.pkl"

app = Flask(__name__)


def load_artifacts(model_path: Path, vectorizer_path: Path):
    """Load the pre-trained Logistic Regression model and TF-IDF vectorizer."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run train.py first."
        )
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found at '{vectorizer_path}'. Run train.py first."
        )

    loaded_model = joblib.load(model_path)
    loaded_vectorizer = joblib.load(vectorizer_path)
    return loaded_model, loaded_vectorizer


try:
    sentiment_model, tfidf_vectorizer = load_artifacts(MODEL_PATH, VECTORIZER_PATH)
except Exception as exc:
    print(f"Startup Error: {exc}")
    sys.exit(1)


def predict_comment_sentiment(comment: str) -> dict:
    """Preprocess comment, vectorize with TF-IDF, and predict sentiment + confidence."""
    cleaned_comment = clean_text(comment)
    if not cleaned_comment:
        raise ValueError(
            "Comment has no analyzable text after removing URLs or @mentions."
        )

    features = tfidf_vectorizer.transform([cleaned_comment])
    predicted_label_id = int(sentiment_model.predict(features)[0])
    probabilities = sentiment_model.predict_proba(features)[0]

    classes_list = [int(cls) for cls in sentiment_model.classes_]
    label_index = classes_list.index(predicted_label_id)
    confidence_pct = round(float(probabilities[label_index]) * 100.0, 2)

    class_breakdown = {
        LABEL_MAP[cls_id]: round(float(prob) * 100.0, 2)
        for cls_id, prob in zip(classes_list, probabilities)
    }

    return {
        "label_id": predicted_label_id,
        "sentiment": LABEL_MAP[predicted_label_id],
        "confidence": confidence_pct,
        "probabilities": class_breakdown,
    }


@app.route("/", methods=["GET"])
def home():
    """Render the Sentiment Analyzer web dashboard."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Predict sentiment for a JSON payload containing {'comment': '<text>'}."""
    if not request.is_json:
        return (
            jsonify({"error": "Invalid request format. Expected JSON payload."}),
            400,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify({"error": "Malformed JSON body. Expected a JSON object."}),
            400,
        )

    comment = payload.get("comment")
    if not isinstance(comment, str):
        return (
            jsonify({"error": "Missing or invalid 'comment' field. Expected a string."}),
            400,
        )

    if not comment.strip():
        return (
            jsonify({"error": "Please enter a comment before clicking Analyze."}),
            400,
        )

    try:
        result = predict_comment_sentiment(comment)
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return (
            jsonify({"error": "An internal error occurred while analyzing the comment."}),
            500,
        )


if __name__ == "__main__":
    print("Starting Sentiment Analyzer on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
