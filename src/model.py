"""Обучение CatBoost, оценка качества и сохранение модели."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CATBOOST_PARAMS, MODEL_DIR, MODEL_PATH


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    **overrides,
) -> CatBoostClassifier:
    """Обучает CatBoost с фиксированным seed.

    Параметры специально небольшие: данных 303 строки, глубокая модель
    переобучилась бы. `overrides` нужен для экспериментов, по умолчанию
    используется конфигурация из дизайн-дока.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    params = {**CATBOOST_PARAMS, **overrides}
    model = CatBoostClassifier(**params)
    model.fit(X_train, y_train)
    return model


def predict_proba(model: CatBoostClassifier, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Вероятность класса «есть ССЗ» (положительный класс)."""
    return np.asarray(model.predict_proba(X))[:, 1]


def evaluate(model: CatBoostClassifier, X: pd.DataFrame, y: pd.Series) -> dict:
    """Считает метрики качества на отложенной выборке."""
    proba = predict_proba(model, X)
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "auc": float(roc_auc_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "log_loss": float(log_loss(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "threshold": 0.5,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "n_test": int(len(y)),
        "positive_rate_test": float(np.mean(y)),
    }


def save_model(model: CatBoostClassifier, path: Path | None = None) -> Path:
    """Сохраняет модель в models/ (каталог создаётся при необходимости)."""
    target = Path(path) if path is not None else MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(target))
    return target


def load_model(path: Path | None = None) -> CatBoostClassifier | None:
    """Загружает ранее обученную модель или возвращает None."""
    source = Path(path) if path is not None else MODEL_PATH
    if not source.exists():
        return None
    model = CatBoostClassifier()
    model.load_model(str(source))
    return model


def load_or_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    force: bool = False,
) -> CatBoostClassifier:
    """Загружает модель с диска, если она есть, иначе обучает заново."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not force:
        model = load_model()
        if model is not None:
            return model
    model = train_model(X_train, y_train)
    save_model(model)
    return model

def train_logreg(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    **overrides,
) -> object:
    """Логистическая регрессия как интерпретируемый baseline.

    Медианная импутация + стандартизация + L2-регрессия. Нужна, чтобы
    показать: CatBoost выигрывает в AUC немного, а не в разы, и вопрос
    «какой модели верить» — это вопрос объяснимости, а не только качества.
    """
    params = {"max_iter": 2000, "random_state": 42, **overrides}
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(**params),
    )
    pipeline.fit(X_train, y_train)
    return pipeline
