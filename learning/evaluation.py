"""Evaluation metrics shared by the ML and DL models."""
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from learning.data_generation import RISK_LEVELS


def evaluate(y_true, y_pred) -> dict:
    """Accuracy, macro precision / recall / F1 and the confusion matrix."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(RISK_LEVELS), average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(RISK_LEVELS)).tolist(),
    }


def format_metrics(name: str, metrics: dict) -> str:
    """One line with the main scores."""
    return (f"{name:<22} accuracy={metrics['accuracy']:.3f}  precision={metrics['precision']:.3f}  "
            f"recall={metrics['recall']:.3f}  F1={metrics['f1']:.3f}")


def format_confusion(metrics: dict) -> str:
    """Confusion matrix as a small table (rows = true level, columns = predicted)."""
    header = "true\\pred  " + " ".join(f"{level:>8}" for level in RISK_LEVELS)
    lines = [header]
    for level, row in zip(RISK_LEVELS, metrics["confusion"]):
        lines.append(f"{level:<10} " + " ".join(f"{count:>8}" for count in row))
    return "\n".join(lines)
