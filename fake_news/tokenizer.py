"""Whitespace word tokenizer with vocabulary + numericalization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PAD = "<pad>"
UNK = "<unk>"


@dataclass
class WordTokenizer:
    """Lowercased whitespace tokenizer with a learned vocabulary.

    Index 0 is always ``<pad>``; index 1 is always ``<unk>``.
    """

    stoi: dict[str, int] = field(default_factory=dict)
    itos: list[str] = field(default_factory=list)
    min_freq: int = 1

    @classmethod
    def from_texts(cls, texts: list[str], *, min_freq: int = 1) -> "WordTokenizer":
        from collections import Counter

        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(_tokenize(text))
        vocab = [PAD, UNK] + [w for w, c in counter.most_common() if c >= min_freq]
        itos = vocab
        stoi = {w: i for i, w in enumerate(itos)}
        return cls(stoi=stoi, itos=itos, min_freq=min_freq)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_idx(self) -> int:
        return 0

    @property
    def unk_idx(self) -> int:
        return 1

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(tok, self.unk_idx) for tok in _tokenize(text)]

    def encode_batch(self, texts: list[str], max_len: int) -> tuple[list[list[int]], list[int]]:
        """Encode and pad/truncate to ``max_len``. Returns ``(ids, lengths)``."""
        ids_out: list[list[int]] = []
        lengths: list[int] = []
        for text in texts:
            ids = self.encode(text)[:max_len]
            lengths.append(max(1, len(ids)))
            if len(ids) < max_len:
                ids = ids + [self.pad_idx] * (max_len - len(ids))
            ids_out.append(ids)
        return ids_out, lengths

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(
                {"itos": self.itos, "min_freq": self.min_freq}, f, ensure_ascii=False, indent=2
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        itos = list(payload["itos"])
        stoi = {w: i for i, w in enumerate(itos)}
        return cls(stoi=stoi, itos=itos, min_freq=int(payload.get("min_freq", 1)))


_WORD_RE = re.compile(r"[a-zA-Z0-9']+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())
