# OpinionPulse

Sentiment Analysis for Feedback or Reviews from any online courses.

Sentence-level polarity detection using BERT for course reviews. Web prototype based on the FYP report by **Muhammad Amzar 'Ayisy bin Mat Fauzi** (UPSI): analyze single review text or batch CSV uploads into **Positive / Neutral / Negative**, with word cloud and sentiment distribution charts.

## Features

| Feature | Description |
|---|---|
| **Analyze Text** | Enter a review sentence and get polarity + confidence |
| **Analyze CSV** | Upload a CSV of reviews for batch classification |
| **Word Cloud** | Frequent terms from uploaded reviews |
| **Sentiment Distribution** | Bar chart of Positive / Neutral / Negative |
| **About** | Project information |

## Stack

- Python 3.11 + Flask
- Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment-latest`)
- Pandas, WordCloud, Matplotlib

## Setup

```bash
cd opinionPulse
python -m pip install -r requirements.txt
```

First run downloads the BERT model weights (needs internet).

## Run

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Sample CSV

Use `sample_data/sample_reviews.csv`. Preferred text column names: `review`, `text`, `comment`, `feedback`.

## Pages

- `/` — Home (single-text analysis)
- `/analyze` — CSV upload
- `/about` — Project information
