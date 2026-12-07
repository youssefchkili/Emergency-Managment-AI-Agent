"""Machine Learning: predict a patient's risk level from the CURRENT measurements.

Several classic classifiers are trained on the tabular dataset and compared on
a held-out test set (25%, stratified). The best one (macro F1) is saved and
used by ``predict``.

Why these models: the data is small, tabular and mostly numeric.
* Decision Tree: readable rules, but tends to overfit.
* Random Forest: many trees averaged; robust to noise and non-linear limits.
* Logistic Regression: simple linear baseline with calibrated probabilities.
* k-NN: similarity-based; needs scaled features.
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from environment.entities import Patient
from learning.data_generation import load_tabular
from learning.evaluation import evaluate

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
ML_MODEL_FILE = MODEL_DIR / "ml_model.joblib"
SEED = 42
TEST_SIZE = 0.25

_cached_model = None


def candidate_models() -> dict:
    """The classifiers that are compared."""
    return {
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=150, random_state=SEED),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    }


def train_and_compare() -> tuple[object, str, dict]:
    """Train every candidate; return (best model, its name, metrics of all models)."""
    X, y = load_tabular()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    results, fitted = {}, {}
    for name, model in candidate_models().items():
        model.fit(X_train, y_train)
        results[name] = evaluate(y_test, model.predict(X_test))
        fitted[name] = model
    best_name = max(results, key=lambda n: results[n]["f1"])
    return fitted[best_name], best_name, results


def train_and_save(path: Path = ML_MODEL_FILE) -> tuple[str, dict]:
    """Train, keep the best model on disk, and return (best name, all metrics)."""
    model, name, results = train_and_compare()
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": name}, path)
    global _cached_model
    _cached_model = model
    return name, results


def load_model():
    """Load the saved model, training it first if the file is missing."""
    global _cached_model
    if _cached_model is None:
        if not ML_MODEL_FILE.exists():
            train_and_save()
        else:
            _cached_model = joblib.load(ML_MODEL_FILE)["model"]
    return _cached_model


def patient_features(patient: Patient) -> list[float]:
    """Feature vector of a patient, in the order of TABULAR_FEATURES."""
    v, symptoms = patient.vitals, set(patient.symptoms)
    return [patient.age, v.heart_rate, v.systolic_bp, v.spo2, v.temperature, v.respiratory_rate,
            float("ChestPain" in symptoms), float("ShortnessOfBreath" in symptoms),
            float("AbdominalPain" in symptoms)]


def predict(patient: Patient) -> tuple[str, float]:
    """Predicted risk level of a patient and the model's probability for it."""
    model = load_model()
    probabilities = model.predict_proba(np.array([patient_features(patient)]))[0]
    best = int(np.argmax(probabilities))
    return str(model.classes_[best]), round(float(probabilities[best]), 2)
