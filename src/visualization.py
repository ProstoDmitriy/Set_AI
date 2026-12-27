"""Графики оценки и воспроизводимая выборка примеров ошибок."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from config import CLASS_NAMES, SEED


def save_plots(
    target: Path,
    absolute: np.ndarray,
    normalized: np.ndarray,
    classes: pd.DataFrame,
    metrics: dict,
    predictions: pd.DataFrame,
    rows: list[tuple[Path, int]],
) -> None:
    """Сохраняет семь PNG с матрицами, метриками, уверенностью и примерами."""
    sns.set_theme(style="whitegrid", palette=["#087f70", "#297cc2", "#da8653"])
    for name, matrix, title, fmt in (
        ("confusion", absolute, "Матрица ошибок · количество", "d"),
        (
            "confusion_normalized",
            normalized,
            "Матрица ошибок · доля истинного класса",
            ".0%",
        ),
    ):
        fig, axis = plt.subplots(figsize=(10, 8), layout="constrained")
        sns.heatmap(
            matrix,
            annot=True,
            fmt=fmt,
            cmap="BuGn",
            ax=axis,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            vmin=0,
            vmax=1 if fmt == ".0%" else None,
        )
        axis.set(title=title, xlabel="Предсказанный класс", ylabel="Истинный класс")
        axis.tick_params(axis="x", rotation=45)
        fig.savefig(target / f"{name}.png", dpi=150)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    sns.barplot(data=classes, x="f1", y="class", color="#087f70", ax=axis)
    axis.bar_label(axis.containers[0], fmt="%.3f", padding=4)
    axis.set(
        title="F1 по классам EuroSATSpatial", xlabel="F1", ylabel="", xlim=(0, 1.08)
    )
    fig.savefig(target / "f1_by_class.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    compare = [
        {
            "Метрика": label,
            "Усреднение": group,
            "Значение": metrics[f"{metric}_{method}"],
        }
        for metric, label in (
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
        )
        for method, group in (("macro", "Макро"), ("weighted", "Взвешенное"))
    ]
    sns.barplot(
        data=pd.DataFrame(compare), x="Метрика", y="Значение", hue="Усреднение", ax=axis
    )
    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", padding=3)
    axis.set(title="Сравнение метрик", ylim=(0, 1.15))
    fig.savefig(target / "metric_comparison.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    correct = predictions["actual"] == predictions["predicted"]
    labeled = predictions.assign(Результат=np.where(correct, "Верно", "Ошибка"))
    sns.histplot(
        data=labeled,
        x="confidence",
        hue="Результат",
        binrange=(0, 1),
        bins=20,
        multiple="stack",
        ax=axis,
    )
    axis.set(
        title="Распределение максимальной вероятности Softmax",
        xlabel="Максимальная вероятность",
        ylabel="Снимков",
        xlim=(0, 1),
    )
    fig.savefig(target / "confidence.png", dpi=150)
    plt.close(fig)

    for name, mask, title in (
        ("examples_correct", correct, "Правильная классификация"),
        ("examples_errors", ~correct, "Ошибки классификации"),
    ):
        chosen = (
            predictions[mask]
            .sample(frac=1, random_state=SEED)
            .drop_duplicates("actual")
            .head(6)
        )
        fig, grid = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
        fig.suptitle(title)
        for axis in grid.flat:
            axis.axis("off")
        if chosen.empty:
            grid.flat[0].text(0.5, 0.5, "Примеров нет", ha="center", va="center")
        for axis, (index, row) in zip(grid.flat, chosen.iterrows()):
            with Image.open(rows[index][0]) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(
                f"{row.actual} → {row.predicted}\n{row.confidence:.1%}", fontsize=9
            )
        fig.savefig(target / f"{name}.png", dpi=150)
        plt.close(fig)
