"""
OpinionPulse — Sentence-level polarity detection using BERT for course reviews.
Flask web application based on the FYP report (Muhammad Amzar 'Ayisy bin Mat Fauzi).
"""

from __future__ import annotations

import base64
import io
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from wordcloud import WordCloud
from werkzeug.utils import secure_filename

from sentiment.analyzer import SentimentAnalyzer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"csv"}
MAX_CSV_ROWS = 500

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.secret_key = os.environ.get("OPINIONPULSE_SECRET", "opinionpulse-dev-secret")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

analyzer = SentimentAnalyzer()

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "must", "shall", "can", "need", "dare", "ought", "used", "it", "its",
    "this", "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "our", "their",
    "with", "from", "by", "as", "into", "about", "than", "then", "so", "if",
    "not", "no", "yes", "very", "just", "also", "too", "only", "more", "most",
    "some", "any", "all", "each", "every", "both", "few", "many", "much",
    "such", "own", "same", "other", "another", "which", "who", "whom", "what",
    "when", "where", "why", "how", "there", "here", "up", "out", "off", "over",
    "under", "again", "further", "once", "during", "before", "after", "above",
    "below", "between", "through", "am", "im", "ive", "dont", "doesnt", "didnt",
    "wasnt", "werent", "isnt", "arent", "havent", "hasnt", "hadnt", "wont",
    "wouldnt", "couldnt", "shouldnt", "cant", "because", "while", "although",
}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def find_text_column(df: pd.DataFrame) -> str | None:
    preferred = [
        "review", "reviews", "text", "comment", "comments", "feedback",
        "content", "sentence", "message", "description", "opinion",
    ]
    lower_map = {c.lower().strip(): c for c in df.columns}
    for name in preferred:
        if name in lower_map:
            return lower_map[name]
    # Fall back to first object/string column
    for col in df.columns:
        if df[col].dtype == object:
            return col
    return df.columns[0] if len(df.columns) else None


def build_wordcloud_b64(texts: list[str]) -> str | None:
    joined = " ".join(texts)
    tokens = re.findall(r"[a-zA-Z']{3,}", joined.lower())
    tokens = [t for t in tokens if t not in STOPWORDS]
    if not tokens:
        return None
    freq = Counter(tokens)
    palette = ["#5B5C60", "#4D4E52", "#424347", "#696A6D", "#36373B"]
    wc = WordCloud(
        width=900,
        height=420,
        background_color="white",
        max_words=80,
        prefer_horizontal=0.85,
        color_func=lambda *args, **kwargs: palette[hash(args[0]) % len(palette)] if args else palette[0],
    ).generate_from_frequencies(freq)
    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_distribution_chart_b64(counts: dict[str, int]) -> str:
    labels = ["Positive", "Neutral", "Negative"]
    values = [counts.get(l, 0) for l in labels]
    colors = ["#36373B", "#696A6D", "#4D4E52"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="none")
    ax.set_ylabel("Frequency")
    ax.set_title("Sentiment Distribution")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(values + [1]) * 1.15)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values + [1]) * 0.02,
            str(val),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.route("/")
def home():
    return render_template("home.html", model_ready=analyzer.is_ready)


@app.route("/analyze-text", methods=["POST"])
def analyze_text():
    text = (request.form.get("text") or "").strip()
    if not text:
        flash("Please enter some text to analyze.", "error")
        return redirect(url_for("home"))

    result = analyzer.analyze(text)
    return render_template(
        "text_result.html",
        text=text,
        label=result["label"],
        score=result["score"],
        model_name=analyzer.model_name,
    )


@app.route("/analyze")
def analyze_page():
    return render_template("analyze.html", model_ready=analyzer.is_ready)


@app.route("/analyze-csv", methods=["POST"])
def analyze_csv():
    if "file" not in request.files:
        flash("No file selected.", "error")
        return redirect(url_for("analyze_page"))

    file = request.files["file"]
    if not file or file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("analyze_page"))

    if not allowed_file(file.filename):
        flash("Invalid file. Please upload a .csv file.", "error")
        return redirect(url_for("analyze_page"))

    filename = secure_filename(file.filename)
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)

    try:
        df = pd.read_csv(path)
    except Exception:
        flash("Could not read the CSV file. Check the format and try again.", "error")
        return redirect(url_for("analyze_page"))

    if df.empty:
        flash("The CSV file is empty.", "error")
        return redirect(url_for("analyze_page"))

    text_col = find_text_column(df)
    if text_col is None:
        flash("No text column found in the CSV.", "error")
        return redirect(url_for("analyze_page"))

    texts = (
        df[text_col]
        .dropna()
        .astype(str)
        .map(str.strip)
        .loc[lambda s: s.str.len() > 0]
        .tolist()
    )
    if not texts:
        flash("No review text found in the CSV.", "error")
        return redirect(url_for("analyze_page"))

    truncated = False
    if len(texts) > MAX_CSV_ROWS:
        texts = texts[:MAX_CSV_ROWS]
        truncated = True

    results = analyzer.analyze_batch(texts)
    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    rows = []
    for text, res in zip(texts, results):
        counts[res["label"]] = counts.get(res["label"], 0) + 1
        rows.append(
            {
                "text": text,
                "label": res["label"],
                "score": res["score"],
            }
        )

    total = len(rows) or 1
    percentages = {k: round(v / total * 100, 1) for k, v in counts.items()}
    wordcloud_b64 = build_wordcloud_b64(texts)
    chart_b64 = build_distribution_chart_b64(counts)

    return render_template(
        "results.html",
        rows=rows,
        counts=counts,
        percentages=percentages,
        total=len(rows),
        text_column=text_col,
        filename=filename,
        truncated=truncated,
        max_rows=MAX_CSV_ROWS,
        wordcloud_b64=wordcloud_b64,
        chart_b64=chart_b64,
        model_name=analyzer.model_name,
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.cli.command("warmup")
def warmup():
    """Download and load the BERT model ahead of time."""
    print(f"Loading model: {analyzer.model_name} ...")
    analyzer.ensure_loaded()
    print("Model ready.")


if __name__ == "__main__":
    print("Loading BERT sentiment model (first run may download weights)...")
    analyzer.ensure_loaded()
    print(f"Model ready: {analyzer.model_name}")
    port = int(os.environ.get("PORT", 5000))
    print(f"Open http://127.0.0.1:{port} in your browser.")
    app.run(host="0.0.0.0", port=port, debug=False)
