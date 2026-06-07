"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

from .baseline import TfidfBaseline
from .dataset import load_bundled_corpus
from .lstm import LSTMConfig
from .predict import FakeNewsPredictor
from .tokenizer import WordTokenizer
from .training import train_lstm


def _train_test_split(texts, labels, *, test_size, seed):
    return train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )


def _cmd_compare(args: argparse.Namespace) -> int:
    data = load_bundled_corpus()
    print(f"corpus: {len(data)} headlines ({data.real_count} real, {data.fake_count} fake)")
    X_tr, X_te, y_tr, y_te = _train_test_split(
        data.texts, data.labels, test_size=args.test_size, seed=args.seed
    )

    # TF-IDF baseline
    print("\n=== TF-IDF + logistic baseline ===")
    baseline = TfidfBaseline.build(random_state=args.seed)
    baseline.fit(X_tr, y_tr)
    base_acc = float((baseline.predict(X_te) == y_te).mean())
    print(f"  test accuracy: {base_acc:.3f}")

    # LSTM
    print("\n=== Bidirectional LSTM ===")
    tokenizer = WordTokenizer.from_texts(X_tr, min_freq=1)
    config = LSTMConfig(
        embed_dim=args.embed_dim, hidden_dim=args.hidden_dim, n_layers=args.n_layers
    )
    _, result = train_lstm(
        X_tr,
        y_tr,
        X_te,
        y_te,
        tokenizer,
        config,
        n_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        max_len=args.max_len,
        seed=args.seed,
        verbose=False,
    )
    print(f"  train accuracy: {result.train_accuracy:.3f}")
    print(f"  test accuracy:  {result.test_accuracy:.3f}")
    print(result.report)

    print("\n=== Leaderboard ===")
    print(f"  TF-IDF + logistic   test_acc={base_acc:.3f}")
    print(f"  Bidirectional LSTM  test_acc={result.test_accuracy:.3f}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    data = load_bundled_corpus()
    X_tr, X_te, y_tr, y_te = _train_test_split(
        data.texts, data.labels, test_size=args.test_size, seed=args.seed
    )
    tokenizer = WordTokenizer.from_texts(X_tr, min_freq=1)
    config = LSTMConfig(
        embed_dim=args.embed_dim, hidden_dim=args.hidden_dim, n_layers=args.n_layers
    )
    model, result = train_lstm(
        X_tr,
        y_tr,
        X_te,
        y_te,
        tokenizer,
        config,
        n_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        max_len=args.max_len,
        seed=args.seed,
        verbose=True,
    )
    predictor = FakeNewsPredictor(model=model, tokenizer=tokenizer, max_len=args.max_len)
    out = Path(args.out)
    predictor.save(out)
    print(f"\nsaved LSTM predictor to {out}  (test_accuracy={result.test_accuracy:.3f})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    predictor = FakeNewsPredictor.load(args.model)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        print("provide one or more headlines (args or stdin)", file=sys.stderr)
        return 2
    for text, (label, conf) in zip(texts, predictor.predict(texts)):
        if args.json:
            print(json.dumps({"text": text, "label": label, "confidence": round(conf, 4)}))
        else:
            print(f"[{label:5s} {conf:.2%}]  {text}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fake-news-detector",
        description="Classify news headlines as real or fake with a bidirectional LSTM (and a TF-IDF baseline).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare", help="train both models and compare test accuracy")
    p_cmp.add_argument("--test-size", type=float, default=0.25)
    p_cmp.add_argument("--seed", type=int, default=0)
    # tuned for the bundled 100-headline dataset; bump these for larger corpora
    p_cmp.add_argument("--epochs", type=int, default=30)
    p_cmp.add_argument("--lr", type=float, default=1e-3)
    p_cmp.add_argument("--batch-size", type=int, default=8)
    p_cmp.add_argument("--max-len", type=int, default=32)
    p_cmp.add_argument("--embed-dim", type=int, default=16)
    p_cmp.add_argument("--hidden-dim", type=int, default=32)
    p_cmp.add_argument("--n-layers", type=int, default=1)
    p_cmp.set_defaults(func=_cmd_compare)

    p_tr = sub.add_parser("train", help="train and save the LSTM model")
    p_tr.add_argument("--out", default="lstm.pt")
    p_tr.add_argument("--test-size", type=float, default=0.25)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--epochs", type=int, default=30)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--max-len", type=int, default=32)
    p_tr.add_argument("--embed-dim", type=int, default=16)
    p_tr.add_argument("--hidden-dim", type=int, default=32)
    p_tr.add_argument("--n-layers", type=int, default=1)
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="classify one or more headlines")
    p_pr.add_argument("--model", default="lstm.pt")
    p_pr.add_argument("--json", action="store_true")
    p_pr.add_argument("text", nargs="*", help="headlines to classify (or pipe via stdin)")
    p_pr.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
