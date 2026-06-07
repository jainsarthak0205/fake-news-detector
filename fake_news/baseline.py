"""TF-IDF + logistic-regression baseline.

A classic strong baseline for text classification — fast to train and
hard to beat with a small neural model on a tiny dataset. Used both as
a yardstick for the LSTM and as a fallback model in the CLI.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass
class TfidfBaseline:
    pipeline: Pipeline

    @classmethod
    def build(
        cls,
        *,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        C: float = 4.0,
        random_state: int = 0,
    ) -> "TfidfBaseline":
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=ngram_range,
                        min_df=min_df,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=C, max_iter=2000, class_weight="balanced", random_state=random_state
                    ),
                ),
            ]
        )
        return cls(pipeline=pipe)

    def fit(self, texts: list[str], labels: list[int]) -> "TfidfBaseline":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.pipeline.predict(texts), dtype=int)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.pipeline.predict_proba(texts), dtype=float)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"pipeline": self.pipeline}, f)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TfidfBaseline":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        return cls(pipeline=payload["pipeline"])
