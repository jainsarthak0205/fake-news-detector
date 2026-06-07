# fake-news-detector

A bidirectional LSTM (PyTorch) that classifies news headlines as **real**
or **fake**, side-by-side with a TF-IDF + logistic-regression baseline.
Ships with a bundled 100-headline dataset so it runs out of the box.

## What's interesting here

- A real **PyTorch LSTM with packed sequences**: variable-length inputs
  go in, the LSTM ignores pad tokens, and mean+max pooling collapses the
  time dimension before the linear head. Reads in ~50 lines.
- A **WordTokenizer** with `<pad>` and `<unk>`, built from training texts.
- A **TF-IDF + logistic baseline** for honest comparison — neural models
  are not always better on small text classification problems, and the
  CLI's `compare` subcommand shows both numbers.
- A **persistable predictor** (`FakeNewsPredictor`) that bundles model
  weights + tokenizer + config in one `.pt` file.

## Install

```bash
pip install -r requirements.txt        # torch + sklearn + numpy
pip install -r requirements-dev.txt    # + pytest
```

## Quick start

Compare both models on the bundled headlines:

```bash
python -m fake_news compare
```

```
corpus: 100 headlines (50 real, 50 fake)

=== TF-IDF + logistic baseline ===
  test accuracy: 0.960

=== Bidirectional LSTM ===
  train accuracy: 1.000
  test accuracy:  0.800

=== Leaderboard ===
  TF-IDF + logistic   test_acc=0.960
  Bidirectional LSTM  test_acc=0.800
```

**The baseline beats the LSTM, and it's not close.** This is the
single most important thing to internalize from this project: on small
text-classification problems with strong lexical signals, a TF-IDF +
logistic regression model is *extremely hard to beat*. The LSTM has
~10k learnable parameters; the training set has 75 headlines. There is
not enough data to learn good embeddings from scratch, so the model
overfits hard (train accuracy 1.0, test accuracy 0.8) while TF-IDF —
which doesn't have to learn how to represent words at all — sails to
0.96. The LSTM pulls ahead when you can feed it thousands or tens of
thousands of labeled examples, or when you initialize the embedding
layer with pretrained vectors. Both are exactly the kind of extension
the rest of the code is structured to support.

Train and save the LSTM:

```bash
python -m fake_news train --out lstm.pt --epochs 20
```

Classify a headline:

```bash
python -m fake_news predict --model lstm.pt \
  "leaked memo reveals all houseplants are surveillance devices"
# -> [fake  98.42%]  leaked memo reveals all houseplants are surveillance devices
```

Pipe headlines from stdin and emit JSON for downstream tooling:

```bash
cat headlines.txt | python -m fake_news predict --model lstm.pt --json
```

## Python API

```python
from fake_news import (
    LSTMConfig,
    WordTokenizer,
    FakeNewsPredictor,
    load_bundled_corpus,
    train_lstm,
)
from sklearn.model_selection import train_test_split

data = load_bundled_corpus()
X_tr, X_te, y_tr, y_te = train_test_split(
    data.texts, data.labels, test_size=0.25, random_state=0, stratify=data.labels
)

tokenizer = WordTokenizer.from_texts(X_tr, min_freq=1)
config = LSTMConfig(embed_dim=64, hidden_dim=64, n_layers=1)
model, result = train_lstm(X_tr, y_tr, X_te, y_te, tokenizer, config, n_epochs=20)
print("test accuracy:", result.test_accuracy)

predictor = FakeNewsPredictor(model=model, tokenizer=tokenizer)
predictor.save("lstm.pt")
print(predictor.predict(["scientists confirm bigfoot photographed driving car"]))
```

## Model details

```
Embedding(vocab, 64)
   ↓
BiLSTM(64, hidden=64, 1 layer)        ← packed_padded_sequence so pads are skipped
   ↓
mean-pool + max-pool over time         ← concat → 256-d vector
   ↓
ReLU + Dropout(0.3) + Linear(2)
```

Loss: cross-entropy. Optimizer: Adam (lr=1e-3, weight_decay=1e-4). Grad
clipping at 1.0. Defaults are tuned conservatively (`embed_dim=16`,
`hidden_dim=32`) to fight overfitting on the tiny bundled dataset.
Crank them up for larger corpora.

## Bundled dataset

[`fake_news/data/headlines.tsv`](fake_news/data/headlines.tsv) has 100
headlines (50 real, 50 fake), intentionally short and balanced. The
"real" headlines look like wire-service summaries — central-bank
announcements, court rulings, infrastructure bills. The "fake"
headlines are caricatures of clickbait — conspiracies, miracle cures,
bigfoot. It's intentionally easy: the point is to make sure the
pipeline works end to end, not to claim state-of-the-art accuracy on
the LIAR benchmark.

Swap in any larger labeled corpus by calling `train_lstm(...)` directly.

## Tests

```bash
pytest
```

11 tests covering:

- Dataset balance + tokenizer roundtrip + OOV handling + save/load
- TF-IDF baseline beats chance on the bundled data
- LSTM forward pass with mixed sequence lengths
- LSTM training: loss decreases, test accuracy clears chance
- Predictor save → load → predict returns the same labels
- `evaluate_lstm` returns a valid accuracy and a label-named report
- CLI: `train` + `predict --json` round-trip

## License

MIT — see [LICENSE](LICENSE).
