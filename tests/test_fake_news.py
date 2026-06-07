"""Tests: tokenizer, dataset, baseline, LSTM forward/training, predictor, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from fake_news import (
    FakeNewsPredictor,
    LSTMClassifier,
    LSTMConfig,
    NewsDataset,
    TfidfBaseline,
    WordTokenizer,
    evaluate_lstm,
    load_bundled_corpus,
    train_lstm,
)
from fake_news.cli import main as cli_main


def test_dataset_loads_with_balanced_labels():
    data = load_bundled_corpus()
    assert isinstance(data, NewsDataset)
    assert len(data) > 80
    assert data.real_count > 20 and data.fake_count > 20
    assert abs(data.real_count - data.fake_count) < 5


def test_tokenizer_roundtrip_and_padding():
    tok = WordTokenizer.from_texts(["the quick brown fox", "fox jumps over the lazy dog"])
    assert tok.vocab_size >= 8
    ids = tok.encode("the lazy fox")
    assert tok.itos[ids[0]] == "the"
    # padding
    ids_batch, lengths = tok.encode_batch(["the fox", "lazy dog jumps"], max_len=5)
    assert len(ids_batch) == 2
    assert all(len(row) == 5 for row in ids_batch)
    assert lengths == [2, 3]
    # pad token at index 0
    assert ids_batch[0][3] == tok.pad_idx and ids_batch[0][4] == tok.pad_idx


def test_tokenizer_unk_for_oov_words():
    tok = WordTokenizer.from_texts(["alpha beta"])
    ids = tok.encode("alpha gamma")
    assert ids[0] != tok.unk_idx
    assert ids[1] == tok.unk_idx


def test_tokenizer_save_load(tmp_path: Path):
    tok = WordTokenizer.from_texts(["one two three", "two three four"])
    path = tok.save(tmp_path / "tok.json")
    other = WordTokenizer.load(path)
    assert other.itos == tok.itos
    assert other.encode("one two") == tok.encode("one two")


def test_baseline_beats_chance_on_bundled_data():
    data = load_bundled_corpus()
    from sklearn.model_selection import train_test_split

    X_tr, X_te, y_tr, y_te = train_test_split(
        data.texts, data.labels, test_size=0.3, random_state=0, stratify=data.labels
    )
    baseline = TfidfBaseline.build(random_state=0).fit(X_tr, y_tr)
    acc = float((baseline.predict(X_te) == y_te).mean())
    assert acc > 0.7


def test_lstm_forward_shapes():
    config = LSTMConfig(vocab_size=20, embed_dim=8, hidden_dim=8, n_layers=1, n_classes=2)
    model = LSTMClassifier(config)
    ids = torch.zeros((3, 5), dtype=torch.long)
    lengths = torch.tensor([5, 3, 1])
    logits = model(ids, lengths)
    assert logits.shape == (3, 2)


def test_lstm_handles_variable_lengths():
    config = LSTMConfig(vocab_size=20, embed_dim=8, hidden_dim=8, n_layers=1, n_classes=2)
    model = LSTMClassifier(config)
    ids = torch.randint(0, 20, (4, 10))
    lengths = torch.tensor([10, 7, 4, 1])
    logits = model(ids, lengths)
    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()


def test_lstm_training_lowers_loss_and_beats_chance():
    data = load_bundled_corpus()
    from sklearn.model_selection import train_test_split

    X_tr, X_te, y_tr, y_te = train_test_split(
        data.texts, data.labels, test_size=0.25, random_state=0, stratify=data.labels
    )
    tokenizer = WordTokenizer.from_texts(X_tr, min_freq=1)
    config = LSTMConfig(embed_dim=32, hidden_dim=32, n_layers=1)
    model, result = train_lstm(
        X_tr,
        y_tr,
        X_te,
        y_te,
        tokenizer,
        config,
        n_epochs=12,
        lr=5e-3,
        batch_size=16,
        max_len=24,
        seed=0,
    )
    assert result.losses[-1] < result.losses[0]
    # Should easily beat chance (0.5) on this dataset
    assert result.test_accuracy > 0.6


def test_predictor_save_load_roundtrip(tmp_path: Path):
    data = load_bundled_corpus()
    from sklearn.model_selection import train_test_split

    X_tr, X_te, y_tr, y_te = train_test_split(
        data.texts, data.labels, test_size=0.25, random_state=0, stratify=data.labels
    )
    tokenizer = WordTokenizer.from_texts(X_tr, min_freq=1)
    config = LSTMConfig(embed_dim=16, hidden_dim=16, n_layers=1)
    model, _ = train_lstm(
        X_tr, y_tr, X_te, y_te, tokenizer, config, n_epochs=4, lr=5e-3, max_len=16, seed=0
    )
    predictor = FakeNewsPredictor(model=model, tokenizer=tokenizer, max_len=16)
    path = predictor.save(tmp_path / "p.pt")
    reloaded = FakeNewsPredictor.load(path)

    txt = ["scientists confirm bigfoot is real", "federal reserve cuts interest rates"]
    a = predictor.predict(txt)
    b = reloaded.predict(txt)
    assert [label for label, _ in a] == [label for label, _ in b]


def test_evaluate_lstm_returns_accuracy_and_report():
    data = load_bundled_corpus()
    tokenizer = WordTokenizer.from_texts(data.texts, min_freq=1)
    config = LSTMConfig(embed_dim=8, hidden_dim=8, n_layers=1)
    model = LSTMClassifier(config)
    acc, report = evaluate_lstm(model, tokenizer, data.texts, data.labels, max_len=16)
    assert 0.0 <= acc <= 1.0
    assert "real" in report and "fake" in report


def test_cli_train_then_predict(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pt"
    rc = cli_main(
        [
            "train",
            "--out",
            str(model_path),
            "--epochs",
            "4",
            "--embed-dim",
            "16",
            "--hidden-dim",
            "16",
            "--max-len",
            "20",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    rc = cli_main(
        [
            "predict",
            "--model",
            str(model_path),
            "--json",
            "leaked memo reveals all houseplants are surveillance devices",
            "federal reserve raises interest rates by quarter point",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip().splitlines()
    payloads = [json.loads(line) for line in out]
    assert len(payloads) == 2
    for p in payloads:
        assert p["label"] in {"real", "fake"}
        assert 0.0 <= p["confidence"] <= 1.0
