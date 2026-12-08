"""Единая конфигурация проекта: пути, seed, параметры модели, словари признаков."""

from __future__ import annotations

import math
from pathlib import Path

# --- Пути ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "heart_disease_cleveland.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "catboost_heart.cbm"
METRICS_PATH = RESULTS_DIR / "metrics.json"

# --- Воспроизводимость ---------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

CATBOOST_PARAMS: dict = {
    "iterations": 300,
    "learning_rate": 0.05,
    "depth": 4,
    "verbose": False,
    "random_seed": RANDOM_STATE,
    # Один поток — чтобы обучение было детерминированным на любой машине.
    "thread_count": 1,
    # Логи CatBoost не должны засорять корень репозитория.
    "train_dir": str(MODEL_DIR / "catboost_info"),
}

# --- Признаки ------------------------------------------------------------
FEATURES: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

TARGET_COLUMN = "num"

# Короткие подписи для графиков (чтобы не перегружать ось).
FEATURE_SHORT: dict[str, str] = {
    "age": "возраст",
    "sex": "пол",
    "cp": "тип боли",
    "trestbps": "АД покоя",
    "chol": "холестерин",
    "fbs": "сахар натощак",
    "restecg": "ЭКГ покоя",
    "thalach": "макс. ЧСС",
    "exang": "стенокардия",
    "oldpeak": "ST-депрессия",
    "slope": "наклон ST",
    "ca": "сосуды",
    "thal": "thal",
}

# Человекочитаемые названия для врача.
FEATURE_LABELS: dict[str, str] = {
    "age": "возраст",
    "sex": "пол",
    "cp": "тип боли в груди",
    "trestbps": "АД покоя, мм рт. ст.",
    "chol": "холестерин, мг/дл",
    "fbs": "сахар натощак > 120 мг/дл",
    "restecg": "ЭКГ покоя",
    "thalach": "макс. ЧСС, уд/мин",
    "exang": "стенокардия при нагрузке",
    "oldpeak": "депрессия ST, мм",
    "slope": "наклон ST",
    "ca": "поражённых сосудов (0–3)",
    "thal": "дефект перфузии",
}

# Расшифровка категориальных кодов UCI в клинические термины.
VALUE_LABELS: dict[str, dict[float, str]] = {
    "sex": {0.0: "женщина", 1.0: "мужчина"},
    "cp": {
        1.0: "типичная стенокардия",
        2.0: "атипичная стенокардия",
        3.0: "неангинозная боль",
        4.0: "бессимптомно",
    },
    "fbs": {0.0: "нет", 1.0: "есть"},
    "restecg": {
        0.0: "норма",
        1.0: "нарушение ST–T",
        2.0: "гипертрофия ЛЖ",
    },
    "exang": {0.0: "нет", 1.0: "есть"},
    "slope": {1.0: "восходящий", 2.0: "плоский", 3.0: "нисходящий"},
    "thal": {
        3.0: "норма",
        6.0: "фиксированный дефект",
        7.0: "обратимый дефект",
    },
}


def format_value(feature: str, value: float) -> str:
    """Превращает числовой код признака UCI в понятную врачу строку."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "пропуск"

    if feature in VALUE_LABELS:
        label = VALUE_LABELS[feature].get(float(value))
        if label is not None:
            return label

    if feature == "age":
        return f"{int(value)} лет"
    if feature == "trestbps":
        return f"{int(value)} мм рт. ст."
    if feature == "chol":
        return f"{int(value)} мг/дл"
    if feature == "thalach":
        return f"{int(value)} уд/мин"
    if feature == "oldpeak":
        return f"{value:.1f} мм"
    if feature == "ca":
        return f"{int(value)}"
    return f"{value:g}"


# Целевая переменная: num = 0 здоров, 1–4 — наличие ССЗ (UCI).
# В проекте приводим к бинарной: (num > 0).
