"""Deep Learning: predict a patient's risk level from the EVOLUTION of the vitals.

An LSTM reads the last five measurements of (heart rate, systolic BP, SpO2)
and outputs a risk level. Unlike the ML model, which only looks at the
current state, the LSTM can recognise a deterioration pattern over time.

To show what the temporal information adds, the LSTM is compared with a
baseline (logistic regression) that only sees the LAST measurement.
"""
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from environment.entities import Vitals
from learning.data_generation import RISK_LEVELS, SEQUENCE_STEPS, load_sequences
from learning.evaluation import evaluate

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DL_MODEL_FILE = MODEL_DIR / "dl_model.pt"
MIN_HISTORY = 3        # fewer measurements than this: no temporal prediction
SEED = 7
TEST_SIZE = 0.25
EPOCHS = 150
HIDDEN_SIZE = 32
LEARNING_RATE = 0.01

_cache: dict = {}


class RiskLSTM(nn.Module):
    """LSTM over the time steps, then a linear layer giving one score per risk level."""

    def __init__(self, n_features: int = 3, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, len(RISK_LEVELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1])


def _normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    return torch.tensor((X - mean) / std, dtype=torch.float32)


def _fit_lstm(X_train: np.ndarray, y_train: np.ndarray, mean, std) -> RiskLSTM:
    """Full-batch training with Adam and cross-entropy loss."""
    torch.manual_seed(SEED)
    model = RiskLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    inputs = _normalize(X_train, mean, std)
    targets = torch.tensor([RISK_LEVELS.index(label) for label in y_train])
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def _lstm_predict(model: RiskLSTM, X: np.ndarray, mean, std) -> np.ndarray:
    """Probabilities, shape (n, 4)."""
    with torch.no_grad():
        return torch.softmax(model(_normalize(X, mean, std)), dim=1).numpy()


def train_and_evaluate() -> tuple[RiskLSTM, np.ndarray, np.ndarray, dict]:
    """Train the LSTM and the last-step baseline; return (model, mean, std, metrics)."""
    X, y = load_sequences()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    mean = X_train.reshape(-1, X.shape[2]).mean(axis=0)
    std = X_train.reshape(-1, X.shape[2]).std(axis=0)

    model = _fit_lstm(X_train, y_train, mean, std)
    lstm_pred = [RISK_LEVELS[i] for i in _lstm_predict(model, X_test, mean, std).argmax(axis=1)]

    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    baseline.fit(X_train[:, -1, :], y_train)
    results = {
        "LSTM (5 time steps)": evaluate(y_test, lstm_pred),
        "Baseline (last step)": evaluate(y_test, baseline.predict(X_test[:, -1, :])),
    }
    return model, mean, std, results


def train_and_save(path: Path = DL_MODEL_FILE) -> dict:
    """Train, save the LSTM with its normalization values, and return the metrics."""
    model, mean, std, results = train_and_evaluate()
    path.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean.tolist(), "std": std.tolist()}, path)
    _cache.update(model=model, mean=mean, std=std)
    return results


def _load() -> dict:
    """Load the saved LSTM, training it first if the file is missing."""
    if not _cache:
        if not DL_MODEL_FILE.exists():
            train_and_save()
        else:
            saved = torch.load(DL_MODEL_FILE, weights_only=True)
            model = RiskLSTM()
            model.load_state_dict(saved["state_dict"])
            model.eval()
            _cache.update(model=model, mean=np.array(saved["mean"]), std=np.array(saved["std"]))
    return _cache


def history_to_array(history: tuple[Vitals, ...]) -> np.ndarray:
    """Last SEQUENCE_STEPS measurements as an array (n_steps, 3).

    A shorter history is padded at the start by repeating its first measurement.
    """
    recent = list(history[-SEQUENCE_STEPS:])
    recent = [recent[0]] * (SEQUENCE_STEPS - len(recent)) + recent
    return np.array([[v.heart_rate, v.systolic_bp, v.spo2] for v in recent], dtype=float)


def predict(history: tuple[Vitals, ...]) -> tuple[str, float] | None:
    """Risk level and probability from the measurement history (None if too short)."""
    if len(history) < MIN_HISTORY:
        return None
    saved = _load()
    probabilities = _lstm_predict(saved["model"], history_to_array(history)[None], saved["mean"],
                                  saved["std"])[0]
    best = int(np.argmax(probabilities))
    return RISK_LEVELS[best], round(float(probabilities[best]), 2)
