"""Bundled headline dataset for fake vs real news classification."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import resources


@dataclass
class NewsDataset:
    texts: list[str]
    labels: list[int]  # 0 = real, 1 = fake

    def __len__(self) -> int:
        return len(self.texts)

    @property
    def fake_count(self) -> int:
        return sum(self.labels)

    @property
    def real_count(self) -> int:
        return len(self.labels) - self.fake_count


_LABEL_TO_INT = {"real": 0, "fake": 1}


def load_bundled_corpus() -> NewsDataset:
    """Load the bundled headlines: ~50 real and ~50 obviously-fake examples."""
    texts: list[str] = []
    labels: list[int] = []
    with resources.files("fake_news.data").joinpath("headlines.tsv").open(
        "r", encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            label = row["label"].strip().lower()
            if label not in _LABEL_TO_INT:
                raise ValueError(f"unknown label {label!r}")
            labels.append(_LABEL_TO_INT[label])
            texts.append(row["headline"].strip())
    return NewsDataset(texts=texts, labels=labels)
