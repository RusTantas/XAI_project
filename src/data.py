"""Загрузка данных и фиксированное разбиение train/test.

Данные лежат в репозитории (data/heart_disease_cleveland.csv), поэтому
пайплайн не ходит в сеть и воспроизводится офлайн.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, FEATURES, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


@dataclass(frozen=True)
class Dataset:
    """Контейнер с данными, чтобы не тащить кортежи из 4 элементов."""

    X: pd.DataFrame
    y: pd.Series
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    @property
    def n_samples(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


def load_data(path: str | None = None) -> Dataset:
    """Читает CSV UCI Heart Disease (Cleveland) и делает бинарную цель.

    Целевая переменная `num` в UCI принимает значения 0–4 (степень сужения
    сосудов). Для клинического вопроса «есть ССЗ или нет» приводим к бинарной:
    0 — здоров, 1 — любая степень заболевания.
    """
    csv_path = path or DATA_PATH
    df = pd.read_csv(csv_path)

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"В файле {csv_path} нет признаков: {missing}")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"В файле {csv_path} нет целевой колонки {TARGET_COLUMN!r}")

    X = df[FEATURES].copy()
    y = (df[TARGET_COLUMN] > 0).astype(int).rename("disease")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return Dataset(X, y, X_train, X_test, y_train, y_test)


def describe_data(dataset: Dataset) -> dict:
    """Краткая сводка по данным — попадает в metrics.json и README."""
    return {
        "n_samples": int(dataset.n_samples),
        "n_features": int(dataset.n_features),
        "positive": int(dataset.y.sum()),
        "negative": int((1 - dataset.y).sum()),
        "n_train": int(len(dataset.X_train)),
        "n_test": int(len(dataset.X_test)),
        "missing": {
            col: int(dataset.X[col].isna().sum())
            for col in dataset.X.columns
            if dataset.X[col].isna().any()
        },
    }
