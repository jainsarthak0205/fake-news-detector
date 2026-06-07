"""Training and evaluation for the LSTM classifier."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report

from .lstm import LSTMClassifier, LSTMConfig
from .tokenizer import WordTokenizer


@dataclass
class TrainResult:
    losses: list[float] = field(default_factory=list)
    train_accuracy: float = float("nan")
    test_accuracy: float = float("nan")
    report: str = ""


def _to_tensors(
    tokenizer: WordTokenizer, texts: list[str], labels: list[int], max_len: int
):
    ids, lengths = tokenizer.encode_batch(texts, max_len=max_len)
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def train_lstm(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    tokenizer: WordTokenizer,
    config: LSTMConfig,
    *,
    n_epochs: int = 15,
    lr: float = 5e-3,
    batch_size: int = 16,
    max_len: int = 32,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> tuple[LSTMClassifier, TrainResult]:
    torch.manual_seed(seed)
    device = torch.device(device)
    config.vocab_size = tokenizer.vocab_size
    config.pad_idx = tokenizer.pad_idx
    model = LSTMClassifier(config).to(device)

    x_tr, lens_tr, y_tr = _to_tensors(tokenizer, train_texts, train_labels, max_len)
    x_va, lens_va, y_va = _to_tensors(tokenizer, val_texts, val_labels, max_len)
    x_tr, lens_tr, y_tr = x_tr.to(device), lens_tr.to(device), y_tr.to(device)
    x_va, lens_va, y_va = x_va.to(device), lens_va.to(device), y_va.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    result = TrainResult()
    n = x_tr.size(0)
    t0 = time.time()

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, lb, yb = x_tr[idx], lens_tr[idx], y_tr[idx]
            logits = model(xb, lb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach()) * xb.size(0)
        avg = epoch_loss / n
        result.losses.append(avg)
        if verbose:
            print(f"  epoch {epoch:3d}  loss={avg:.4f}  ({time.time() - t0:.1f}s)")

    # final eval
    model.eval()
    with torch.no_grad():
        tr_preds = model(x_tr, lens_tr).argmax(dim=1).cpu().numpy()
        va_preds = model(x_va, lens_va).argmax(dim=1).cpu().numpy()
    result.train_accuracy = float(accuracy_score(train_labels, tr_preds))
    result.test_accuracy = float(accuracy_score(val_labels, va_preds))
    result.report = classification_report(
        val_labels, va_preds, target_names=["real", "fake"], digits=3, zero_division=0
    )
    if verbose:
        print(f"\ntrain accuracy: {result.train_accuracy:.3f}")
        print(f"test accuracy:  {result.test_accuracy:.3f}")
        print(result.report)
    return model, result


@torch.no_grad()
def evaluate_lstm(
    model: LSTMClassifier,
    tokenizer: WordTokenizer,
    texts: list[str],
    labels: list[int],
    *,
    max_len: int = 32,
    device: str | torch.device = "cpu",
) -> tuple[float, str]:
    device = torch.device(device)
    model.eval()
    x, lens, _ = _to_tensors(tokenizer, texts, labels, max_len)
    x = x.to(device)
    lens = lens.to(device)
    preds = model(x, lens).argmax(dim=1).cpu().numpy()
    acc = float(accuracy_score(labels, preds))
    report = classification_report(
        labels, preds, target_names=["real", "fake"], digits=3, zero_division=0
    )
    return acc, report
