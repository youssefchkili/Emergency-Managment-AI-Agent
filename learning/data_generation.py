"""Synthetic, reproducible datasets for risk prediction (no real patient data).

Two datasets are generated with a fixed random seed:

* **Tabular** (for Machine Learning): one row per patient with the current
  measurements and symptom flags. For each risk level the values are drawn
  from overlapping distributions, and 5% of the labels are shifted to a
  neighbouring level, so the task is realistic rather than trivial.

* **Sequences** (for Deep Learning): five successive measurements of heart
  rate, systolic blood pressure and SpO2 per patient. The FINAL values of the
  Medium, High and Critical classes overlap on purpose: what separates them is
  the TREND (stable, slowly worsening, quickly worsening). A model that only
  sees the last measurement cannot tell them apart; a recurrent model can.
"""
import csv
from pathlib import Path

import numpy as np

RISK_LEVELS = ("Low", "Medium", "High", "Critical")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TABULAR_FILE = DATA_DIR / "tabular.csv"
SEQUENCE_FILE = DATA_DIR / "sequences.csv"

TABULAR_FEATURES = ("age", "heart_rate", "systolic_bp", "spo2", "temperature",
                    "respiratory_rate", "chest_pain", "shortness_of_breath", "abdominal_pain")
SEQUENCE_STEPS = 5
SEQUENCE_SIGNALS = ("hr", "bp", "spo2")
LABEL_NOISE = 0.05

# Per risk level: (age range), (mean, std) of each vital, symptom probabilities.
TABULAR_PROFILES = {
    "Low":      dict(age=(18, 60), hr=(78, 8), bp=(125, 10), spo2=(98, 1.0), temp=(36.9, 0.3),
                     rr=(15, 2.0), chest=0.05, sob=0.05, abdo=0.30),
    "Medium":   dict(age=(20, 80), hr=(98, 8), bp=(112, 10), spo2=(95, 1.5), temp=(38.2, 0.5),
                     rr=(19, 2.0), chest=0.20, sob=0.20, abdo=0.30),
    "High":     dict(age=(35, 90), hr=(115, 9), bp=(97, 9), spo2=(91.5, 2.0), temp=(38.6, 0.6),
                     rr=(23, 2.5), chest=0.50, sob=0.50, abdo=0.15),
    "Critical": dict(age=(50, 95), hr=(132, 10), bp=(82, 8), spo2=(86.5, 2.5), temp=(39.0, 0.7),
                     rr=(28, 3.0), chest=0.60, sob=0.70, abdo=0.10),
}

# Per risk level: change per time step of (hr, bp, spo2), as (low, high) ranges.
SEQUENCE_TRENDS = {
    "Low":      ((-2.5, 1.0), (-1.0, 2.5), (-0.3, 0.4)),
    "Medium":   ((-1.5, 2.0), (-2.0, 1.5), (-0.5, 0.3)),
    "High":     ((1.5, 5.0), (-5.0, -1.5), (-1.4, -0.4)),
    "Critical": ((4.5, 9.0), (-9.0, -4.5), (-3.0, -1.2)),
}
SEQUENCE_NOISE = (3.0, 3.0, 0.8)  # measurement noise (std) of hr, bp, spo2
NORMAL_FINAL = ((70, 90), (115, 135), (96, 99))     # final values of Low patients
ABNORMAL_FINAL = ((105, 150), (70, 100), (80, 93))  # shared by Medium, High and Critical


def generate_tabular(n: int = 2000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y): X has one column per TABULAR_FEATURES, y holds risk names."""
    rng = np.random.default_rng(seed)
    labels = np.array([RISK_LEVELS[i % 4] for i in range(n)])
    rows = [_tabular_row(TABULAR_PROFILES[label], rng) for label in labels]
    return np.array(rows), _add_label_noise(labels, rng)


def _tabular_row(profile: dict, rng: np.random.Generator) -> list[float]:
    def normal(key, low, high):
        mean, std = profile[key]
        return float(np.clip(rng.normal(mean, std), low, high))

    return [
        float(rng.integers(*profile["age"])),
        round(normal("hr", 40, 200)),
        round(normal("bp", 50, 200)),
        round(normal("spo2", 70, 100)),
        round(normal("temp", 35.0, 42.0), 1),
        round(normal("rr", 8, 45)),
        float(rng.random() < profile["chest"]),
        float(rng.random() < profile["sob"]),
        float(rng.random() < profile["abdo"]),
    ]


def _add_label_noise(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Move a few labels to a neighbouring risk level."""
    noisy = labels.copy()
    for i in np.flatnonzero(rng.random(len(labels)) < LABEL_NOISE):
        level = RISK_LEVELS.index(labels[i])
        neighbour = level + (1 if level == 0 or (level < 3 and rng.random() < 0.5) else -1)
        noisy[i] = RISK_LEVELS[neighbour]
    return noisy


def generate_sequences(n: int = 1600, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y): X has shape (n, SEQUENCE_STEPS, 3) for (hr, bp, spo2)."""
    rng = np.random.default_rng(seed)
    labels = np.array([RISK_LEVELS[i % 4] for i in range(n)])
    sequences = np.stack([_sequence(label, rng) for label in labels])
    return sequences, _add_label_noise(labels, rng)


def _sequence(label: str, rng: np.random.Generator) -> np.ndarray:
    final_ranges = NORMAL_FINAL if label == "Low" else ABNORMAL_FINAL
    final = np.array([rng.uniform(*r) for r in final_ranges])
    slope = np.array([rng.uniform(*r) for r in SEQUENCE_TRENDS[label]])
    steps_before_end = np.arange(SEQUENCE_STEPS - 1, -1, -1)[:, None]  # 4, 3, 2, 1, 0
    values = final - slope * steps_before_end + rng.normal(0, SEQUENCE_NOISE, (SEQUENCE_STEPS, 3))
    values[:, 2] = np.clip(values[:, 2], 70, 100)
    return np.round(values, 1)


def save_datasets(directory: Path = DATA_DIR) -> None:
    """Write both datasets as CSV files (committed so everyone uses the same data)."""
    directory.mkdir(exist_ok=True)
    X, y = generate_tabular()
    _write_csv(directory / TABULAR_FILE.name, [*TABULAR_FEATURES, "risk"],
               [[*row, label] for row, label in zip(X.tolist(), y)])
    S, labels = generate_sequences()
    header = [f"{sig}_{t + 1}" for sig in SEQUENCE_SIGNALS for t in range(SEQUENCE_STEPS)]
    rows = [[*seq.T.reshape(-1).tolist(), label] for seq, label in zip(S, labels)]
    _write_csv(directory / SEQUENCE_FILE.name, [*header, "risk"], rows)


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def load_tabular(path: Path = TABULAR_FILE) -> tuple[np.ndarray, np.ndarray]:
    """Read the tabular CSV (generate it first if it does not exist)."""
    rows = _read_csv(path)
    return np.array([r[:-1] for r in rows], dtype=float), np.array([r[-1] for r in rows])


def load_sequences(path: Path = SEQUENCE_FILE) -> tuple[np.ndarray, np.ndarray]:
    """Read the sequence CSV into an array of shape (n, SEQUENCE_STEPS, 3)."""
    rows = _read_csv(path)
    flat = np.array([r[:-1] for r in rows], dtype=float)
    sequences = flat.reshape(len(rows), len(SEQUENCE_SIGNALS), SEQUENCE_STEPS).transpose(0, 2, 1)
    return sequences, np.array([r[-1] for r in rows])


def _read_csv(path: Path) -> list[list[str]]:
    if not path.exists():
        save_datasets(path.parent)
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.reader(file))[1:]
