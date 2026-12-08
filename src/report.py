"""Графики для отчёта и защиты. Все функции сохраняют PNG и закрывают фигуры."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import FEATURE_SHORT, FEATURES, FIG_DIR, format_value

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": False,
    }
)

BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GRAY = "#718096"


def _path(name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return FIG_DIR / name


def plot_global_importance(importance: pd.Series, name: str = "fig1_global_importance.png") -> Path:
    """Горизонтальный bar chart mean(|SHAP|)."""
    ordered = importance.sort_values(ascending=True)
    labels = [FEATURE_SHORT.get(feature, feature) for feature in ordered.index]

    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.barh(labels, ordered.values, color=BLUE, height=0.72)
    for y, value in enumerate(ordered.values):
        ax.text(value + max(ordered.values) * 0.01, y, f"{value:.2f}", va="center", fontsize=8)

    ax.set_xlabel("mean(|SHAP|), логиты")
    ax.set_title("Глобальная важность признаков (тестовая выборка)")
    ax.set_xlim(0, max(ordered.values) * 1.12)
    fig.tight_layout()
    path = _path(name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_waterfall(
    explanation: shap.Explanation,
    X: pd.DataFrame,
    position: int,
    *,
    title: str,
    name: str,
) -> Path:
    """Waterfall-график для одного пациента с человекочитаемыми значениями."""
    values = np.asarray(explanation.values)[position]
    base = float(np.ravel(np.asarray(explanation.base_values))[position])
    row = X.iloc[position]
    display_values = np.array(
        [format_value(feature, float(row[feature])) for feature in FEATURES],
        dtype=object,
    )
    display_explanation = shap.Explanation(
        values=values,
        base_values=base,
        data=display_values,
        feature_names=[FEATURE_SHORT.get(feature, feature) for feature in FEATURES],
    )

    shap.plots.waterfall(display_explanation, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 5.8)

    plt.title(title, fontsize=11, pad=14)
    path = _path(name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_deletion(result: dict, name: str = "fig3_deletion.png") -> Path:
    """Кривые deletion: SHAP-порядок против случайного."""
    shap_curve = np.asarray(result["curve_shap"])
    random_curve = np.asarray(result["curve_random"])
    steps = np.arange(1, len(shap_curve) + 1)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(
        steps,
        shap_curve,
        marker="o",
        color=BLUE,
        label=f"SHAP-порядок (AUC={result['auc_shap']:.2f})",
    )
    ax.plot(
        steps,
        random_curve,
        marker="s",
        color=ORANGE,
        label=f"случайный порядок (AUC={result['auc_random']:.2f})",
    )
    ax.set_xlabel("Число удалённых признаков")
    ax.set_ylabel("Среднее |Δp|")
    ax.set_title(f"Deletion-метрика: SHAP важнее случайного порядка ({result['ratio']:.2f}x)")
    ax.set_xticks(steps)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = _path(name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_permutation_agreement(
    shap_importance: pd.Series,
    permutation_importance: pd.Series,
    spearman: float,
    name: str = "fig4_permutation_vs_shap.png",
) -> Path:
    """Парные бары: SHAP против permutation importance по каждому признаку."""
    shap_norm = shap_importance / shap_importance.max()
    perm_norm = permutation_importance / permutation_importance.max()
    order = shap_importance.sort_values(ascending=True).index

    y = np.arange(len(order))
    height = 0.38

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ax.barh(y + height / 2, shap_norm[order], height=height, color=BLUE, label="SHAP")
    ax.barh(y - height / 2, perm_norm[order], height=height, color=ORANGE, label="permutation")
    ax.set_yticks(y)
    ax.set_yticklabels([FEATURE_SHORT.get(feature, feature) for feature in order])
    ax.set_xlabel("Нормированная важность (1 = максимум метода)")
    ax.set_title(f"Согласие методов: Spearman = {spearman:.3f}")
    ax.set_xlim(0, 1.05)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    path = _path(name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_stability(stability: dict, name: str = "fig5_stability.png") -> Path:
    """Гистограмма bootstrap-корреляций рейтинга признаков."""
    correlations = np.asarray(stability["correlations"])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(correlations, bins=12, color=BLUE, alpha=0.85, edgecolor="white")
    ax.axvline(
        stability["mean"],
        color=ORANGE,
        linestyle="--",
        linewidth=1.8,
        label=f"среднее = {stability['mean']:.3f}",
    )
    ax.set_xlabel("Spearman ρ между рейтингами (bootstrap)")
    ax.set_ylabel("Число итераций")
    ax.set_title(f"Стабильность SHAP: {stability['mean']:.3f} ± {stability['std']:.3f}")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = _path(name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
