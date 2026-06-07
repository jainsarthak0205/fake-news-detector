"""Train and compare the TF-IDF baseline and the LSTM."""

from __future__ import annotations

from sklearn.model_selection import train_test_split

from fake_news import (
    LSTMConfig,
    TfidfBaseline,
    WordTokenizer,
    load_bundled_corpus,
    train_lstm,
)


def main() -> None:
    data = load_bundled_corpus()
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.texts, data.labels, test_size=0.25, random_state=0, stratify=data.labels
    )

    print("TF-IDF + logistic baseline...")
    baseline = TfidfBaseline.build(random_state=0).fit(X_tr, y_tr)
    base_acc = float((baseline.predict(X_te) == y_te).mean())
    print(f"  test accuracy: {base_acc:.3f}")

    print("\nBidirectional LSTM...")
    tokenizer = WordTokenizer.from_texts(X_tr, min_freq=1)
    config = LSTMConfig(embed_dim=64, hidden_dim=64, n_layers=1)
    _, result = train_lstm(
        X_tr, y_tr, X_te, y_te, tokenizer, config, n_epochs=20, lr=5e-3, batch_size=16, verbose=True
    )

    print("\n=== Leaderboard ===")
    print(f"  TF-IDF + logistic   test_acc={base_acc:.3f}")
    print(f"  Bidirectional LSTM  test_acc={result.test_accuracy:.3f}")


if __name__ == "__main__":
    main()
