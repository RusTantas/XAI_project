"""Полный воспроизводимый пайплайн: обучение -> SHAP -> проверки -> отчёт.

Запуск:
    python -m src.run_all

Скрипт создаёт:
    models/catboost_heart.cbm
    results/metrics.json
    figures/fig1..fig5.png
"""

from __future__ import annotations

import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

from .checks import check_all
from .config import (
    CATBOOST_PARAMS,
    FEATURES,
    FIG_DIR,
    METRICS_PATH,
    RANDOM_STATE,
    RESULTS_DIR,
)
from .data import describe_data, load_data
from .explain import (
    build_explainer,
    explain_dataset,
    global_importance,
    patient_payload,
    select_patient,
)
from .model import evaluate, predict_proba, save_model, train_logreg, train_model
from .report import (
    plot_deletion,
    plot_global_importance,
    plot_permutation_agreement,
    plot_stability,
    plot_waterfall,
)


def _package_version(name: str) -> str:
    try:
        return version(name)
    except Exception:  # pragma: no cover - зависит от окружения
        return "unknown"


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _print_summary(metrics: dict) -> None:
    data = metrics["data"]
    model = metrics["model"]
    checks = metrics["checks"]
    faithfulness = checks["faithfulness"]
    stability = checks["stability"]
    agreement = checks["permutation_agreement"]

    print("=" * 64)
    print("ДАННЫЕ")
    print(f"  пациентов: {data['n_samples']}, признаков: {data['n_features']}, "
          f"train/test: {data['n_train']}/{data['n_test']}")
    print(f"  классы: {data['positive']} ССЗ / {data['negative']} здоров")
    print("МОДЕЛЬ")
    print(f"  CatBoost: AUC = {model['auc']:.4f}, accuracy = {model['accuracy']:.4f}, "
          f"F1 = {model['f1']:.4f}")
    baseline = metrics.get("baseline_logreg")
    if baseline:
        print(f"  LogReg baseline: AUC = {baseline['auc']:.4f}, "
              f"accuracy = {baseline['accuracy']:.4f}")
    print("ГЛОБАЛЬНЫЕ ДРАЙВЕРЫ (mean|SHAP|)")
    for feature, value in list(metrics["global_importance"].items())[:5]:
        print(f"  {feature:>9}: {value:.3f}")
    print("ПРОВЕРКА ОБЪЯСНЕНИЙ")
    print(f"  аддитивность: max error = {checks['additivity']['max_abs_error']:.2e} "
          f"({'OK' if checks['additivity']['passed'] else 'FAIL'})")
    print(f"  deletion: SHAP {faithfulness['auc_shap']:.3f} vs random "
          f"{faithfulness['auc_random']:.3f} -> {faithfulness['ratio']:.2f}x")
    print(f"  стабильность: {stability['mean']:.3f} ± {stability['std']:.3f} "
          f"({'OK' if stability['passed'] else 'FAIL'})")
    print(f"  permutation: Spearman {agreement['spearman']:.3f}, "
          f"топ-5 совпало {agreement['top5_overlap']}/5")
    print("ПАЦИЕНТЫ")
    for name, payload in metrics["patients"].items():
        print(f"  {name:>10}: позиция {payload['position']}, "
              f"риск {payload['probability']:.1%}")
    print("=" * 64)
    print(f"Готово: {METRICS_PATH.relative_to(METRICS_PATH.parents[1])}")
    print(f"Графики: {FIG_DIR.name}/fig*.png")


def main() -> dict:
    """Запускает пайплайн целиком и возвращает metrics (удобно для ноутбука)."""
    np.random.seed(RANDOM_STATE)

    dataset = load_data()
    model = train_model(dataset.X_train, dataset.y_train)
    save_model(model)

    proba_test = predict_proba(model, dataset.X_test)
    metrics: dict = {
        "data": describe_data(dataset),
        "model": {
            **evaluate(model, dataset.X_test, dataset.y_test),
            "type": "CatBoostClassifier",
            "params": {
                key: value
                for key, value in CATBOOST_PARAMS.items()
                if key != "train_dir"
            },
            "features": FEATURES,
            "target": "num > 0 (наличие ССЗ)",
            "random_state": RANDOM_STATE,
        },
    }

    explainer = build_explainer(model)
    explanation = explain_dataset(explainer, dataset.X_test)
    importance = global_importance(explanation)
    metrics["global_importance"] = {
        feature: float(value) for feature, value in importance.items()
    }

    baseline = train_logreg(dataset.X_train, dataset.y_train)
    metrics["baseline_logreg"] = {
        **evaluate(baseline, dataset.X_test, dataset.y_test),
        "type": "LogisticRegression",
        "preprocessing": "median imputer + StandardScaler + L2",
        "note": "интерпретируемый baseline для сравнения с CatBoost",
    }

    positions = {
        "high": select_patient(proba_test, "high"),
        # Пациент №1 из дизайн-дока: позиция 0 в тесте, риск около 50%.
        "pilot": 0,
    }
    metrics["patients"] = {
        name: patient_payload(
            explanation,
            dataset.X_test,
            dataset.y_test,
            proba_test,
            position,
        )
        for name, position in positions.items()
    }

    metrics["checks"] = check_all(
        model,
        explanation,
        dataset.X_test,
        dataset.y_test,
        dataset.X_train,
        importance,
        n_bootstrap=50,
        n_random_orders=10,
        n_permutation_repeats=20,
        seed=RANDOM_STATE,
    )
    metrics["environment"] = {
        "python": platform.python_version(),
        "catboost": _package_version("catboost"),
        "shap": _package_version("shap"),
        "scikit-learn": _package_version("scikit-learn"),
        "pandas": _package_version("pandas"),
        "numpy": _package_version("numpy"),
        "scipy": _package_version("scipy"),
        "matplotlib": _package_version("matplotlib"),
    }

    # --- Графики ---------------------------------------------------------
    figures = {
        "global_importance": plot_global_importance(importance),
        "waterfall_high": plot_waterfall(
            explanation,
            dataset.X_test,
            positions["high"],
            title=f"Пациент с высоким риском (p={proba_test[positions['high']]:.1%})",
            name="fig2a_patient_high.png",
        ),
        "waterfall_pilot": plot_waterfall(
            explanation,
            dataset.X_test,
            positions["pilot"],
            title=(
                "Пациент №1 из дизайн-дока "
                f"(p={proba_test[positions['pilot']]:.1%})"
            ),
            name="fig2b_patient_pilot.png",
        ),
        "deletion": plot_deletion(metrics["checks"]["faithfulness"]),
        "permutation": plot_permutation_agreement(
            importance,
            pd.Series(
                metrics["checks"]["permutation_agreement"]["permutation_importance"]
            ),
            metrics["checks"]["permutation_agreement"]["spearman"],
        ),
        "stability": plot_stability(metrics["checks"]["stability"]),
    }
    metrics["figures"] = {
        key: str(path.relative_to(path.parents[1])) for key, path in figures.items()
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(_jsonable(metrics), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _print_summary(metrics)
    return metrics


if __name__ == "__main__":
    main()
