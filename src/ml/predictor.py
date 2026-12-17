from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


CATEGORY_KEYWORDS = {
    "Artificial Intelligence": {
        "artificial intelligence",
        "intelligent agent",
        "knowledge representation",
        "expert system",
        "planning",
        "reasoning",
    },
    "Machine Learning": {
        "machine learning",
        "neural network",
        "training data",
        "regression",
        "classification",
        "gradient",
        "feature",
    },
    "Computer Vision": {
        "computer vision",
        "image",
        "object detection",
        "segmentation",
        "pixel",
        "visual",
        "convolution",
    },
    "Natural Language Processing": {
        "natural language",
        "language model",
        "token",
        "transformer",
        "text generation",
        "named entity",
        "linguistic",
    },
    "Robotics": {
        "robot",
        "robotics",
        "actuator",
        "sensor",
        "navigation",
        "manipulator",
        "motion planning",
    },
    "Cyber Security": {
        "cyber",
        "security",
        "malware",
        "encryption",
        "vulnerability",
        "intrusion",
        "authentication",
        "threat",
    },
    "Cloud Computing": {
        "cloud",
        "container",
        "virtual machine",
        "serverless",
        "distributed",
        "kubernetes",
        "scalability",
        "microservice",
    },
}


class DocumentClassifier:
    """Lazy TensorFlow inference with a transparent deterministic fallback."""

    def __init__(self, model_path: Path, labels_path: Path):
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self._model: Any = None
        self._labels: list[str] = []
        self._load_attempted = False
        self._lock = Lock()

    def _load(self) -> None:
        if self._load_attempted:
            return
        with self._lock:
            if self._load_attempted:
                return
            if not self.model_path.exists() or not self.labels_path.exists():
                self._load_attempted = True
                return
            try:
                import tensorflow as tf

                metadata = json.loads(self.labels_path.read_text(encoding="utf-8"))
                labels = metadata["labels"] if isinstance(metadata, dict) else metadata
                self._model = tf.keras.models.load_model(self.model_path)
                self._labels = list(labels)
                logger.info("Loaded TensorFlow classifier from %s", self.model_path)
            except Exception:
                logger.exception("TensorFlow model could not be loaded; using fallback")
            finally:
                self._load_attempted = True

    def predict(self, text: str) -> dict[str, Any]:
        cleaned = text.strip()[:50_000]
        self._load()
        if self._model is not None:
            probabilities = np.asarray(
                self._model.predict(np.asarray([cleaned], dtype=object), verbose=0)
            )[0]
            index = int(np.argmax(probabilities))
            return {
                "category": self._labels[index],
                "confidence": round(float(probabilities[index]), 4),
                "provider": "tensorflow",
            }
        return self._keyword_prediction(cleaned)

    @staticmethod
    def _keyword_prediction(text: str) -> dict[str, Any]:
        normalized = re.sub(r"\s+", " ", text.lower())
        scores = {
            category: sum(
                normalized.count(keyword) * (2 if " " in keyword else 1)
                for keyword in keywords
            )
            for category, keywords in CATEGORY_KEYWORDS.items()
        }
        category, score = max(scores.items(), key=lambda item: item[1])
        total = sum(scores.values())
        if score == 0:
            return {
                "category": "Unclassified",
                "confidence": 0.0,
                "provider": "keyword-fallback",
            }
        confidence = min(0.95, 0.45 + 0.5 * (score / max(total, 1)))
        return {
            "category": category,
            "confidence": round(confidence, 4),
            "provider": "keyword-fallback",
        }
