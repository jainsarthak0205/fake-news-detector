"""Bidirectional LSTM text classifier in pure PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LSTMConfig:
    vocab_size: int = 1000
    embed_dim: int = 64
    hidden_dim: int = 64
    n_layers: int = 1
    bidirectional: bool = True
    dropout: float = 0.3
    n_classes: int = 2
    pad_idx: int = 0


class LSTMClassifier(nn.Module):
    """Embed → LSTM → mean+max pool over time → linear head."""

    def __init__(self, config: LSTMConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size, config.embed_dim, padding_idx=config.pad_idx
        )
        self.lstm = nn.LSTM(
            input_size=config.embed_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.n_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.n_layers > 1 else 0.0,
        )
        head_in = config.hidden_dim * (2 if config.bidirectional else 1) * 2  # mean+max pool
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Linear(head_in, config.n_classes)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """``ids``: ``(B, T)``  ``lengths``: ``(B,)`` returns ``(B, n_classes)`` logits."""
        emb = self.embedding(ids)
        # Pack so the LSTM ignores pad tokens.
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        output, _ = self.lstm(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        # mean + max pool over real (non-padded) timesteps
        mask = (
            torch.arange(unpacked.size(1), device=unpacked.device)[None, :]
            < lengths[:, None].to(unpacked.device)
        ).unsqueeze(-1)
        masked = unpacked.masked_fill(~mask, 0.0)
        sums = masked.sum(dim=1)
        means = sums / lengths.to(sums.device).clamp_min(1).unsqueeze(-1)
        very_neg = torch.finfo(unpacked.dtype).min
        masked_for_max = unpacked.masked_fill(~mask, very_neg)
        maxes, _ = masked_for_max.max(dim=1)
        pooled = torch.cat([means, maxes], dim=-1)
        return self.head(self.dropout(F.relu(pooled)))
