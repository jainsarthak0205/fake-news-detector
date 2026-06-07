"""Persistable LSTM-based predictor: bundles model state + tokenizer + config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .lstm import LSTMClassifier, LSTMConfig
from .tokenizer import WordTokenizer


@dataclass
class FakeNewsPredictor:
    model: LSTMClassifier
    tokenizer: WordTokenizer
    max_len: int = 32
    labels: tuple[str, str] = ("real", "fake")

    def predict(self, texts: str | list[str]) -> list[tuple[str, float]]:
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return []
        self.model.eval()
        ids, lengths = self.tokenizer.encode_batch(items, max_len=self.max_len)
        x = torch.tensor(ids, dtype=torch.long)
        lens = torch.tensor(lengths, dtype=torch.long)
        with torch.no_grad():
            probs = F.softmax(self.model(x, lens), dim=-1)
        out: list[tuple[str, float]] = []
        for row in probs:
            top = int(row.argmax())
            out.append((self.labels[top], float(row[top])))
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "config": self.model.config.__dict__,
                "tokenizer": {"itos": self.tokenizer.itos, "min_freq": self.tokenizer.min_freq},
                "max_len": self.max_len,
                "labels": list(self.labels),
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FakeNewsPredictor":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = LSTMConfig(**payload["config"])
        model = LSTMClassifier(config)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        itos = list(payload["tokenizer"]["itos"])
        tokenizer = WordTokenizer(
            stoi={w: i for i, w in enumerate(itos)},
            itos=itos,
            min_freq=int(payload["tokenizer"].get("min_freq", 1)),
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_len=int(payload.get("max_len", 32)),
            labels=tuple(payload.get("labels", ["real", "fake"])),
        )
