"""Проверка объяснений: аддитивность, faithfulness, стабильность, согласие.

Каждая проверка отвечает на свой вопрос:
- аддитивность — не врёт ли SHAP математически;
- deletion — действительно ли важные по SHAP признаки важны для модели;
- bootstrap — воспроизводится ли рейтинг признаков на новых выборках;
- permutation importance — согласуется ли SHAP с независимым методом.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import auc

from .config import FEATURES


def check_additivity(
    model,
    explanation: shap.Explanation,
    X: pd.DataFrame,
) -> dict:
    """Проверяет, что base_value + сумма SHAP = логит модели."""
    values = np.asarray(explanation.values)
    base = np.ravel(np.asarray(explanation.base_values))
    raw = np.ravel(np.asarray(model.predict(X, prediction_type="RawFormulaVal")))
    reconstructed = base + values.sum(axis=1)
    errors = np.abs(reconstructed - raw)
    return {
        "max_abs_error": float(errors.max()),
        "mean_abs_error": float(errors.mean()),
        "tolerance": 1e-5,
        "passed": bool(errors.max() < 1e-5),
    }


def _deletion_curve(
    model,
    X_values: np.ndarray,
    base_proba: np.ndarray,
    means: np.ndarray,
    order: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Кривая падения вероятности при удалении признаков в заданном порядке."""
    n_rows = X_values.shape[0]
    rows = np.arange(n_rows)[:, None]
    curve = []
    for step in range(1, n_steps + 1):
        modified = X_values.copy()
        cols = order[:, :step]
        modified[rows, cols] = means[cols]
        proba = np.asarray(model.predict_proba(modified))[:, 1]
        curve.append(float(np.mean(np.abs(base_proba - proba))))
    return np.asarray(curve)


def deletion_metric(
    model,
    explanation: shap.Explanation,
    X: pd.DataFrame,
    X_train: pd.DataFrame,
    *,
    n_steps: int = 10,
    n_random: int = 10,
    seed: int = 42,
) -> dict:
    """Faithfulness через deletion: SHAP-порядок vs случайный порядок.

    «Удаление» признака — замена на среднее по train (marginal baseline).
    Случайный порядок усредняется по `n_random` перестановкам, чтобы
    метрика не зависела от одной случайной реализации.
    """
    X_values = X.to_numpy(dtype=float)
    means = np.nanmean(X_train.to_numpy(dtype=float), axis=0)
    base_proba = np.asarray(model.predict_proba(X_values))[:, 1]
    shap_values = np.asarray(explanation.values)

    order = np.argsort(-np.abs(shap_values), axis=1)
    shap_curve = _deletion_curve(model, X_values, base_proba, means, order, n_steps)

    rng = np.random.default_rng(seed)
    random_curves = []
    for _ in range(n_random):
        random_order = np.argsort(rng.random(shap_values.shape), axis=1)
        random_curves.append(
            _deletion_curve(model, X_values, base_proba, means, random_order, n_steps)
        )
    random_curve = np.mean(np.vstack(random_curves), axis=0)

    steps = np.arange(1, n_steps + 1)
    auc_shap = float(auc(steps, shap_curve))
    auc_random = float(auc(steps, random_curve))
    return {
        "n_steps": int(n_steps),
        "n_random_orders": int(n_random),
        "seed": int(seed),
        "auc_shap": auc_shap,
        "auc_random": auc_random,
        "ratio": float(auc_shap / auc_random) if auc_random else float("inf"),
        "curve_shap": [float(v) for v in shap_curve],
        "curve_random": [float(v) for v in random_curve],
        "higher_is_better": True,
    }


def bootstrap_stability(
    model,
    X: pd.DataFrame,
    *,
    n_iter: int = 50,
    seed: int = 42,
    top_k: int = 5,
) -> dict:
    """Стабильность рейтинга признаков при bootstrap тестовой выборки."""
    explainer = shap.TreeExplainer(model)
    base_values = np.asarray(explainer(X).values)
    base_importance = np.abs(base_values).mean(axis=0)
    base_top = set(np.argsort(-base_importance)[:top_k])

    rng = np.random.default_rng(seed)
    correlations: list[float] = []
    jaccards: list[float] = []
    for _ in range(n_iter):
        idx = rng.integers(0, len(X), len(X))
        boot_values = np.asarray(explainer(X.iloc[idx]).values)
        boot_importance = np.abs(boot_values).mean(axis=0)
        rho = float(spearmanr(base_importance, boot_importance)[0])
        correlations.append(rho)

        boot_top = set(np.argsort(-boot_importance)[:top_k])
        union = base_top | boot_top
        jaccards.append(len(base_top & boot_top) / len(union) if union else 1.0)

    correlations_arr = np.asarray(correlations)
    return {
        "n_iter": int(n_iter),
        "seed": int(seed),
        "mean": float(correlations_arr.mean()),
        "std": float(correlations_arr.std()),
        "min": float(correlations_arr.min()),
        "max": float(correlations_arr.max()),
        "top_k": int(top_k),
        "top_k_jaccard_mean": float(np.mean(jaccards)),
        "threshold": 0.7,
        "passed": bool(correlations_arr.mean() > 0.7),
        "correlations": [float(v) for v in correlations_arr],
    }


def permutation_agreement(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    shap_importance: pd.Series,
    *,
    n_repeats: int = 20,
    seed: int = 42,
) -> dict:
    """Сравнивает SHAP-рейтинг с permutation importance (независимая проверка)."""
    result = permutation_importance(
        model,
        X,
        y,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    perm_importance = pd.Series(result.importances_mean, index=FEATURES)
    shap_aligned = shap_importance.reindex(FEATURES)

    rho = float(spearmanr(shap_aligned.to_numpy(), perm_importance.to_numpy())[0])
    shap_top = set(shap_aligned.sort_values(ascending=False).head(5).index)
    perm_top = set(perm_importance.sort_values(ascending=False).head(5).index)

    return {
        "n_repeats": int(n_repeats),
        "seed": int(seed),
        "spearman": rho,
        "threshold": 0.5,
        "passed": bool(rho > 0.5),
        "top5_overlap": int(len(shap_top & perm_top)),
        "top5_shap": sorted(shap_top),
        "top5_permutation": sorted(perm_top),
        "permutation_importance": {
            name: float(value) for name, value in perm_importance.items()
        },
    }


def check_all(
    model,
    explanation: shap.Explanation,
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    shap_importance: pd.Series,
    *,
    n_bootstrap: int = 50,
    n_random_orders: int = 10,
    n_permutation_repeats: int = 20,
    seed: int = 42,
) -> dict:
    """Запускает все проверки и возвращает словарь для metrics.json."""
    return {
        "additivity": check_additivity(model, explanation, X),
        "faithfulness": deletion_metric(
            model,
            explanation,
            X,
            X_train,
            n_random=n_random_orders,
            seed=seed,
        ),
        "stability": bootstrap_stability(model, X, n_iter=n_bootstrap, seed=seed),
        "permutation_agreement": permutation_agreement(
            model,
            X,
            y,
            shap_importance,
            n_repeats=n_permutation_repeats,
            seed=seed,
        ),
    }
