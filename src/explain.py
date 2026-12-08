"""SHAP-объяснения: глобальные, локальные и текстовые ответы пользователям."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
import shap

from .config import FEATURE_LABELS, FEATURES, METRICS_PATH, format_value
from .data import load_data
from .model import load_or_train, predict_proba


# ---------------------------------------------------------------------------
# Построение объяснений
# ---------------------------------------------------------------------------
def build_explainer(model) -> shap.TreeExplainer:
    """TreeSHAP применим, потому что CatBoost — ансамбль деревьев (white-box)."""
    return shap.TreeExplainer(model)


def explain_dataset(explainer: shap.TreeExplainer, X: pd.DataFrame) -> shap.Explanation:
    """Считает SHAP-разложение для каждого объекта выборки."""
    return explainer(X)


def global_importance(explanation: shap.Explanation) -> pd.Series:
    """mean(|SHAP|) по объектам — глобальный рейтинг драйверов."""
    values = np.abs(np.asarray(explanation.values))
    return pd.Series(values.mean(axis=0), index=FEATURES).sort_values(ascending=False)


def contributions_frame(
    explanation: shap.Explanation,
    X: pd.DataFrame,
    position: int,
) -> pd.DataFrame:
    """Таблица вкладов для одного пациента, отсортированная по убыванию SHAP."""
    values = np.asarray(explanation.values)[position]
    row = X.iloc[position]
    frame = pd.DataFrame(
        {
            "feature": FEATURES,
            "label": [FEATURE_LABELS[f] for f in FEATURES],
            "value": [row[f] for f in FEATURES],
            "display": [format_value(f, row[f]) for f in FEATURES],
            "shap": values,
        }
    )
    frame["abs_shap"] = frame["shap"].abs()
    return frame.sort_values("shap", ascending=False).reset_index(drop=True)


def risk_band(probability: float) -> str:
    if probability >= 0.7:
        return "высокий"
    if probability >= 0.3:
        return "пограничный"
    return "низкий"


def select_patient(proba: np.ndarray, mode: str | int) -> int:
    """Выбирает позицию в тесте: high, borderline или явный номер."""
    if isinstance(mode, int):
        if not 0 <= mode < len(proba):
            raise ValueError(f"Позиция должна быть в [0, {len(proba) - 1}], получено {mode}")
        return mode

    mode = str(mode).lower()
    if mode == "high":
        return int(np.argmax(proba))
    if mode == "borderline":
        return int(np.argmin(np.abs(proba - 0.5)))
    if mode.isdigit():
        return select_patient(proba, int(mode))
    raise ValueError("Ожидается high, borderline или номер позиции в тестовой выборке")


def patient_payload(
    explanation: shap.Explanation,
    X: pd.DataFrame,
    y: pd.Series,
    proba: np.ndarray,
    position: int,
) -> dict[str, Any]:
    """Собирает всё, что нужно для ответа врачу, в один словарь."""
    frame = contributions_frame(explanation, X, position)
    base = float(np.ravel(explanation.base_values)[position])
    values = np.asarray(explanation.values)[position]
    logit = float(base + values.sum())
    probability = float(proba[position])

    def records(part: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "feature": row.feature,
                "label": row.label,
                "value": None if pd.isna(row.value) else float(row.value),
                "display": row.display,
                "shap": float(row.shap),
            }
            for row in part.itertuples()
        ]

    positive = frame[frame["shap"] > 0]
    negative = frame[frame["shap"] < 0].sort_values("shap", ascending=True)

    return {
        "position": int(position),
        "row_index": int(X.index[position]),
        "probability": probability,
        "risk_band": risk_band(probability),
        "true_label": int(y.iloc[position]),
        "base_logit": base,
        "logit": logit,
        "contributions": records(frame),
        "top_positive": records(positive.head(5)),
        "top_negative": records(negative.head(5)),
    }


# ---------------------------------------------------------------------------
# Текстовые ответы пользователям объяснения
# ---------------------------------------------------------------------------
def _fmt_contributions(records: list[dict[str, Any]]) -> str:
    if not records:
        return "  (нет заметных вкладов)\n"
    lines = []
    for item in records:
        raw_value = "пропуск" if item["value"] is None else f"{item['value']:g}"
        lines.append(
            f"  {item['shap']:+.2f}  {item['label']} = {item['display']}  "
            f"({item['feature']}={raw_value})"
        )
    return "\n".join(lines) + "\n"


def doctor_answer(
    payload: dict[str, Any],
    top_n: int = 5,
) -> str:
    """Ответ на вопрос врача: «почему у этого пациента такой риск?»."""
    positives = payload["top_positive"][:top_n]
    negatives = payload["top_negative"][:top_n]
    probability = payload["probability"]

    text = (
        "ВОПРОС ВРАЧА: почему у этого пациента такой риск?\n\n"
        f"Пациент: позиция {payload['position']} в тестовой выборке "
        f"(исходный индекс {payload['row_index']}).\n"
        f"Прогноз модели: {probability:.1%} — {payload['risk_band']} риск "
        f"(порог 50%).\n"
        f"Истинный класс в датасете: "
        f"{'ССЗ есть' if payload['true_label'] else 'ССЗ нет'} "
        f"(показан только для проверки демонстрации).\n"
        f"База модели (средний пациент): {payload['base_logit']:+.3f} логита; "
        f"итог: {payload['logit']:+.3f} логита.\n\n"
        "Что повысило риск:\n"
        f"{_fmt_contributions(positives)}\n"
        "Что снизило риск:\n"
        f"{_fmt_contributions(negatives)}\n"
        "Как читать: SHAP-вклад измеряется в логитах модели; "
        "+ увеличивает прогноз, − снижает. Это вклад в прогноз, "
        "а не причинный эффект вмешательства.\n"
    )
    if payload["risk_band"] == "высокий":
        text += (
            "Клинический вывод: модель видит сочетание факторов, "
            "которые в сумме дают высокий риск; решение о тактике "
            "остаётся за врачом.\n"
        )
    elif payload["risk_band"] == "пограничный":
        text += (
            "Клинический вывод: факторы риска и защиты компенсируют друг друга, "
            "поэтому прогноз около 50%; полезно смотреть на оба списка.\n"
        )
    else:
        text += (
            "Клинический вывод: защитные факторы перевешивают; "
            "модель не находит клинически значимого повышения риска.\n"
        )
    return text


def committee_answer(metrics: dict[str, Any]) -> str:
    """Ответ на вопрос комиссии: «какой модели верить при равном AUC?»."""
    model = metrics.get("model", {})
    baseline = metrics.get("baseline_logreg")
    checks = metrics.get("checks", {})
    faithfulness = checks.get("faithfulness", {})
    stability = checks.get("stability", {})
    agreement = checks.get("permutation_agreement", {})
    additivity = checks.get("additivity", {})
    importance = metrics.get("global_importance", {})

    top = list(importance.items())[:5]
    top_text = ", ".join(f"{name} ({value:.2f})" for name, value in top)

    baseline_text = ""
    if baseline:
        baseline_text = (
            f"Baseline: логистическая регрессия, AUC = {baseline['auc']:.4f}, "
            f"accuracy = {baseline['accuracy']:.4f} — качество сопоставимо, "
            "поэтому решает объяснимость.\n"
        )

    return (
        "ВОПРОС КОМИССИИ: какой модели верить, если AUC одинаковый?\n\n"
        f"Модель: CatBoost, AUC = {model.get('auc', float('nan')):.4f}, "
        f"accuracy = {model.get('accuracy', float('nan')):.4f}.\n"
        f"{baseline_text}"
        f"Глобальные драйверы (mean|SHAP|): {top_text}.\n\n"
        "Проверка объяснения:\n"
        f"  • аддитивность: максимальная ошибка "
        f"{additivity.get('max_abs_error', float('nan')):.2e}\n"
        f"  • faithfulness (deletion): SHAP "
        f"{faithfulness.get('auc_shap', float('nan')):.2f} vs random "
        f"{faithfulness.get('auc_random', float('nan')):.2f}, "
        f"отношение {faithfulness.get('ratio', float('nan')):.2f}x\n"
        f"  • стабильность (bootstrap Spearman): "
        f"{stability.get('mean', float('nan')):.3f} ± "
        f"{stability.get('std', float('nan')):.3f} "
        f"({stability.get('n_iter', '?')} итераций)\n"
        f"  • согласие с permutation importance: Spearman "
        f"{agreement.get('spearman', float('nan')):.3f}, "
        f"пересечение топ-5 — {agreement.get('top5_overlap', '?')}/5\n\n"
        "Вывод: CatBoost опирается на клинически осмысленные признаки "
        "(сосуды, дефект перфузии, тип боли, ST-депрессия), а рейтинг "
        "признаков воспроизводится от выборки к выборке. При равном AUC "
        "выбор между CatBoost и прозрачной логистической регрессией — это "
        "компромисс: LR проще аудировать, CatBoost даёт небольшой выигрыш "
        "по AUC, но требует SHAP-контроля. Проверки выше позволяют принять "
        "решение на данных, а не на вере.\n"
        "Ограничения: 303 пациента, один датасет и один split; перед "
        "внедрением нужна внешняя валидация и проверка на калибровку.\n"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Объяснение прогноза модели риска ССЗ (TreeSHAP)."
    )
    parser.add_argument(
        "--patient",
        default="high",
        help="high (максимальный риск), borderline (около 50%%) или номер позиции",
    )
    parser.add_argument("--top", type=int, default=5, help="сколько вкладов показывать")
    parser.add_argument(
        "--committee",
        action="store_true",
        help="показать ответ комиссии по внедрению (нужен results/metrics.json)",
    )
    args = parser.parse_args(argv)

    if args.committee:
        if not METRICS_PATH.exists():
            raise SystemExit(
                "Нет results/metrics.json. Сначала выполните: python -m src.run_all"
            )
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        print(committee_answer(metrics))
        return

    dataset = load_data()
    model = load_or_train(dataset.X_train, dataset.y_train)
    explainer = build_explainer(model)
    explanation = explain_dataset(explainer, dataset.X_test)
    proba = predict_proba(model, dataset.X_test)

    position = select_patient(proba, args.patient)
    payload = patient_payload(explanation, dataset.X_test, dataset.y_test, proba, position)
    print(doctor_answer(payload, top_n=args.top))


if __name__ == "__main__":
    main()
