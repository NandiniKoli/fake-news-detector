from flask import Flask, request, jsonify, render_template
import pickle
import re
import string
import time
import logging

app = Flask(__name__)

logging.basicConfig(
    filename="predictions.log",
    level=logging.INFO,
    format="%(asctime)s %(message)s"
)

# ─── Load Model & Vectorizer ────────────────────────────────
# Using the v3 model (trained with train_v3.py), which fixes the
# original dataset's political-news-only bias by blending in
# diverse-topic (tech/business/sports/health) real and fake
# examples, in addition to the v2 dateline/blog-artifact leakage fix.
MODEL_LOADED = False
try:
    model = pickle.load(open("model/model_v3.pkl", "rb"))
    tfidf = pickle.load(open("model/tfidf_v3.pkl", "rb"))
    MODEL_LOADED = True
except Exception as e:
    model = None
    tfidf = None
    logging.error(f"Failed to load model: {e}")


# ─── Text Cleaning (must match train_v2.py) ─────────────────
DATELINE_RE = re.compile(
    r'^[A-Za-z][A-Za-z\.\,\s/\-]{0,60}\(reuters\)\s*-\s*',
    re.IGNORECASE
)

BLOG_ARTIFACT_RE = re.compile(
    r'(featured image|image via|getty images|21st century wire|'
    r'pic\.twitter\.com/\S+|photo by [a-z\.\s]+)',
    re.IGNORECASE
)

def clean_text(text):
    text = DATELINE_RE.sub('', text)
    text = BLOG_ARTIFACT_RE.sub('', text)

    text = text.lower()
    text = re.sub(r'\breuters\b', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─── Home Route ─────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


# ─── Health Route ────────────────────────────────────────────
@app.route("/health")
def health():
    status = "ok" if MODEL_LOADED else "degraded"
    code = 200 if MODEL_LOADED else 503
    return jsonify({
        "status": status,
        "model_loaded": MODEL_LOADED
    }), code


# ─── Predict Route ──────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    start = time.time()

    if not MODEL_LOADED:
        return jsonify({"error": "Model unavailable"}), 503

    data = request.get_json()
    news_text = data.get("text", "")

    if not news_text.strip():
        return jsonify({"error": "No text provided"}), 400

    cleaned = clean_text(news_text)
    vec = tfidf.transform([cleaned])

    prediction = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = max(proba) * 100  # confidence in the predicted class, as %

    CONFIDENCE_THRESHOLD = 75.0
    if confidence < CONFIDENCE_THRESHOLD:
        result = "UNCERTAIN"
    else:
        result = "FAKE" if prediction == 1 else "REAL"

    latency_ms = round((time.time() - start) * 1000, 2)
    logging.info(f"latency_ms={latency_ms} result={result} confidence={confidence:.2f}")

    return jsonify({
        "result": result,
        "confidence": round(float(confidence), 2)
    })


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    app.run(host="0.0.0.0", port=port, debug=False)
