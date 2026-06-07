"""fake_news — LSTM and TF-IDF baselines for fake-news headline classification."""

from .dataset import load_bundled_corpus, NewsDataset
from .tokenizer import WordTokenizer
from .baseline import TfidfBaseline
from .lstm import LSTMClassifier, LSTMConfig
from .training import train_lstm, evaluate_lstm, TrainResult
from .predict import FakeNewsPredictor

__all__ = [
    "load_bundled_corpus",
    "NewsDataset",
    "WordTokenizer",
    "TfidfBaseline",
    "LSTMClassifier",
    "LSTMConfig",
    "train_lstm",
    "evaluate_lstm",
    "TrainResult",
    "FakeNewsPredictor",
]
__version__ = "0.1.0"
