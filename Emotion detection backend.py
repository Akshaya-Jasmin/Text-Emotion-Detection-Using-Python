
from flask import Flask, render_template, request, jsonify
from transformers import pipeline

app = Flask(__name__)

# Load the pre-trained emotion detection model
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

EMOTION_ORDER = [
    "anger", "disgust", "fear", "joy",
    "neutral", "sadness", "surprise"
]

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()
    sentence = data.get("text", "").strip()

    if not sentence:
        return jsonify({"error": "Please enter a sentence"}), 400

    try:
        result = emotion_classifier(sentence)[0]

        scores = {
            item["label"].lower(): item["score"] * 100
            for item in result
        }

        probabilities = {
            emotion: round(scores.get(emotion, 0), 2)
            for emotion in EMOTION_ORDER
        }

        predicted_emotion = max(
            probabilities,
            key=probabilities.get
        )

        confidence = probabilities[predicted_emotion]

        return jsonify({
            "original_text": sentence,
            "emotion": predicted_emotion.capitalize(),
            "confidence": confidence,
            "probabilities": probabilities
        })

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Unable to analyse the sentence."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
