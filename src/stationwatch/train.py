"""Build a model from a Config, fit it on the training rows and score it."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import fingerprint, load_split


def build_model(cfg):
    if cfg.model == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cfg.C, max_iter=cfg.max_iter, random_state=cfg.seed),
        )
    return RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        min_samples_leaf=cfg.min_samples_leaf,
        random_state=cfg.seed,
    )


def score(model, x, y, threshold):
    """Average precision (what we choose on) and the counts at the threshold."""
    chance = model.predict_proba(x)[:, 1]
    warn = (chance >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, warn, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, chance)),
        "recall": float(recall_score(y, warn, zero_division=0)),
        "precision": float(precision_score(y, warn, zero_division=0)),
        "f1": float(f1_score(y, warn, zero_division=0)),
        "accuracy": float(accuracy_score(y, warn)),
        "missed_empty": int(fn),
        "false_alarms": int(fp),
    }


def train(cfg):
    """Fit on the training rows. Return the model, validation metrics and the
    fingerprint of the training rows."""
    parts = load_split(cfg.seed)
    x_train, y_train = parts["train"]
    model = build_model(cfg).fit(x_train, y_train)
    metrics = score(model, *parts["validation"], cfg.threshold)
    return (
        model,
        {f"val_{k}": v for k, v in metrics.items()},
        fingerprint(x_train, y_train),
    )


def baseline(cfg):
    """Always answer the most common label ("will not run empty"), scored on the
    same validation rows as the models."""
    parts = load_split(cfg.seed)
    model = DummyClassifier(strategy="most_frequent").fit(*parts["train"])
    metrics = score(model, *parts["validation"], cfg.threshold)
    return model, {f"val_{k}": v for k, v in metrics.items()}


def score_test(model, cfg):
    """Score the test rows. Call this once, for the chosen model only."""
    metrics = score(model, *load_split(cfg.seed)["test"], cfg.threshold)
    return {f"test_{k}": v for k, v in metrics.items()}
