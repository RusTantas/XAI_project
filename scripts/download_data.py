"""Скачивает UCI Heart Disease (id 45) и сохраняет CSV в data/.

Нужен только для обновления данных; сам пайплайн читает закоммиченный CSV
и в сети не ходит.

Запуск:
    python scripts/download_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucimlrepo import fetch_ucirepo  # noqa: E402

from src.config import DATA_PATH, FEATURES, TARGET_COLUMN  # noqa: E402


def main() -> None:
    dataset = fetch_ucirepo(id=45)
    features = dataset.data.features
    targets = dataset.data.targets

    frame = features[FEATURES].copy()
    frame[TARGET_COLUMN] = targets[TARGET_COLUMN].to_numpy()

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DATA_PATH, index=False)
    print(f"Сохранено {len(frame)} строк, {frame.shape[1]} колонок: {DATA_PATH}")
    print("Пропуски:", frame.isna().sum()[frame.isna().sum() > 0].to_dict())


if __name__ == "__main__":
    main()
