"""BERT-based sentence-level polarity detection for OpinionPulse."""

from __future__ import annotations

import threading
from typing import Any

# Hugging Face model: 3-class polarity (negative / neutral / positive)
DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

LABEL_MAP = {
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
    "label_0": "Negative",
    "label_1": "Neutral",
    "label_2": "Positive",
}


class SentimentAnalyzer:
    """Lazy-loaded Hugging Face BERT/RoBERTa sentiment pipeline."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._pipeline = None
        self._lock = threading.Lock()
        self._error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._pipeline is not None

    @property
    def load_error(self) -> str | None:
        return self._error

    def ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        with self._lock:
            if self._pipeline is not None:
                return
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
                import torch

                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                device = 0 if torch.cuda.is_available() else -1
                self._pipeline = pipeline(
                    "sentiment-analysis",
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    truncation=True,
                    max_length=512,
                )
                self._error = None
            except Exception as exc:  # noqa: BLE001
                self._error = str(exc)
                raise RuntimeError(f"Failed to load sentiment model: {exc}") from exc

    def _normalize(self, raw: dict[str, Any]) -> dict[str, Any]:
        key = str(raw.get("label", "")).lower().replace(" ", "_")
        label = LABEL_MAP.get(key, LABEL_MAP.get(key.replace("-", "_"), "Neutral"))
        score = float(raw.get("score", 0.0))
        return {"label": label, "score": round(score * 100, 2)}

    def analyze(self, text: str) -> dict[str, Any]:
        self.ensure_loaded()
        assert self._pipeline is not None
        cleaned = (text or "").strip()
        if not cleaned:
            return {"label": "Neutral", "score": 0.0}
        raw = self._pipeline(cleaned[:2000])[0]
        return self._normalize(raw)

    def analyze_batch(self, texts: list[str], batch_size: int = 16) -> list[dict[str, Any]]:
        self.ensure_loaded()
        assert self._pipeline is not None
        cleaned = [(t or "").strip()[:2000] or " " for t in texts]
        outputs: list[dict[str, Any]] = []
        for i in range(0, len(cleaned), batch_size):
            chunk = cleaned[i : i + batch_size]
            raw_list = self._pipeline(chunk)
            for raw in raw_list:
                outputs.append(self._normalize(raw))
        return outputs
