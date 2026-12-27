"""Диаграммы обучения и срабатываний. Источники чисел — файлы эксперимента."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

from config import ASSETS, RESULTS
from src.alerts import analyze

INK, MUTED, GREEN, ORANGE = "#162e40", "#496576", "#087863", "#bf4a1f"
BLUE = "#2067a2"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#c7d7de",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )


def finish(fig, out: Path, source: str):
    fig.text(0.055, 0.035, source, fontsize=9, color=MUTED)
    fig.savefig(out, dpi=145, facecolor="white")
    plt.close(fig)


def fire_charts(folder: Path = RESULTS / "fire"):
    """Результаты на уровне целого фрагмента и иллюстрации расхождений."""
    setup()
    report = read(folder / "metrics.json")
    m = report["overall"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.subplots_adjust(left=0.105, right=0.955, bottom=0.23, top=0.73, wspace=0.34)
    fig.text(
        0.055, 0.895, "Какие сигналы совпали с ручной разметкой", size=18, weight="bold"
    )
    fig.text(
        0.055,
        0.819,
        f"Калифорния   /   {m['n']} фрагмента Sentinel-2   /   "
        f"Precision {m['precision']:.2%}     Recall {m['recall']:.2%}     F1 {m['f1']:.2%}",
        color=MUTED,
    )
    left.imshow(
        [[1, 0], [0, 1]], cmap=ListedColormap(["#fde9dc", "#d0eee6"]), aspect="auto"
    )
    left.set_xticks([0, 1], ["Нет сигнала", "Есть сигнал"])
    left.set_yticks([0, 1], ["Нет", "Есть"])
    left.set_ylabel("Признаки по разметке")
    left.set_xlabel("Решение алгоритма", labelpad=8)
    for i, (k, label) in enumerate(
        zip(
            ("tn", "fp", "fn", "tp"),
            ("Верный фон", "Ложная тревога", "Пропуск", "Обнаружено"),
            strict=True,
        )
    ):
        x, y = i % 2, i // 2
        left.text(
            x,
            y - 0.05,
            str(m[k]),
            size=23,
            weight="bold",
            ha="center",
            color=GREEN if x == y else ORANGE,
        )
        left.text(x, y + 0.21, label, size=10, ha="center")
    thresholds = report["thresholds"]
    xx = np.arange(len(thresholds))
    for shift, key, color, label in [
        (-0.18, "fp", ORANGE, "Ложные тревоги"),
        (0.18, "fn", BLUE, "Пропуски"),
    ]:
        bars = right.bar(
            xx + shift,
            [v[key] for v in thresholds.values()],
            width=0.34,
            color=color,
            label=label,
        )
        right.bar_label(bars, padding=3)
    right.set_xticks(xx, list(thresholds))
    right.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
        fontsize=9,
    )
    right.set_ylim(0, 30)
    right.set_xlabel("Минимум пикселей-кандидатов на фрагмент", labelpad=8, fontsize=10)
    right.set_ylabel("Фрагменты")
    right.set_axisbelow(True)
    right.grid(axis="y", alpha=0.2)
    finish(
        fig,
        folder / "scores.png",
        "Матрица для порога 2. Остальные пороги показаны для сравнения.  •  Mitra et al. (2026), CC BY 4.0.",
    )

    base = ASSETS / "fire"
    index = read(base / "index.json")
    fig, axes = plt.subplots(3, 3, figsize=(10, 9.3))
    fig.subplots_adjust(
        left=0.26, right=0.967, top=0.847, bottom=0.084, hspace=0.1, wspace=0.07
    )
    fig.text(0.045, 0.938, "Три наблюдения Sentinel-2", size=18, weight="bold")
    fig.text(
        0.045,
        0.895,
        "Одинаковый участок в каждой строке. Цветные пиксели показывают выделенную область.",
        color=MUTED,
    )
    for ax, title in zip(
        axes[0], ("Каналы SWIR и NIR", "Аналитик", "Алгоритм"), strict=True
    ):
        ax.set_title(title, fontsize=11, pad=8)
    for i, (key, title) in enumerate(
        [("tp", "Обнаружено"), ("fp", "Ложная тревога"), ("fn", "Пропуск")]
    ):
        item = index[key]
        path = base / (item["name"] + ".npz")
        _, image, _, result = analyze(path.name, path.read_bytes(), "archive")
        hand = np.asarray(Image.open(path.with_suffix(".png"))) == 1
        signal = result.mask == 1
        # Один и тот же квадрат 160 × 160 выбирается по разметке либо по сигналу.
        y, x = np.where(hand if hand.any() else signal)
        cx, cy = [int(np.clip(np.median(v), 80, 432)) for v in (x, y)]
        crop = np.s_[cy - 80 : cy + 80, cx - 80 : cx + 80]
        pixels = np.asarray(image)[crop]
        for ax, mask, col in zip(
            axes[i], (None, hand, signal), ("", "#16ffe3", "#ff3838"), strict=True
        ):
            ax.imshow(pixels, interpolation="nearest")
            if mask is not None:
                ax.imshow(
                    np.ma.masked_equal(mask[crop], False),
                    cmap=ListedColormap([col]),
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                    alpha=0.9,
                )
            ax.axis("off")
        ypos = 0.741 - 0.261 * i
        fig.text(
            0.045, ypos, title, size=12, weight="bold", color=GREEN if not i else ORANGE
        )
        fig.text(
            0.045,
            ypos - 0.053,
            item["fire"] + "\n" + item["date"],
            color=MUTED,
            linespacing=1.5,
        )
        fig.text(
            0.045,
            ypos - 0.09,
            f"Кандидатов на\nвсём снимке: {result.candidate_pixels}",
            fontsize=9,
        )
    finish(
        fig,
        folder / "examples.png",
        "Окна 160 × 160 пикселей.  •  Изменённые данные Copernicus Sentinel (2020, 2021), Mitra et al., CC BY 4.0.",
    )


def land_charts(folder: Path = RESULTS):
    """Показывает роль валидации при выборе версии модели."""
    setup()
    training = read(folder / "training.json")
    best = training["model"]["selected_epoch"]
    epochs = [r["epoch"] for r in training["history"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=0.09, right=0.95, top=0.76, bottom=0.23, wspace=0.3)
    fig.text(0.05, 0.88, "Выбор весов ResNet-18", size=18, weight="bold")
    for ax, key, label, color in zip(
        axes,
        ("train_loss", "val_f1_macro"),
        ("Потери на обучении", "Macro F1 на валидации"),
        (BLUE, GREEN),
        strict=True,
    ):
        values = [r[key] for r in training["history"]]
        ax.plot(epochs, values, "o-", lw=2, color=color)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xticks(epochs)
        ax.set_xlabel("Эпоха")
        ax.margins(0.11, 0.19)
        for i, v in zip(epochs, values, strict=True):
            ax.annotate(
                f"{v:.4f}",
                (i, v),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
    axes[1].axvline(best, color=ORANGE, ls="--", lw=1.3, zorder=-1)
    finish(
        fig,
        folder / "learning.png",
        f"Выбрана эпоха {best} по максимальному Macro F1 на валидации. Тестовые снимки в выборе не участвовали.",
    )


if __name__ == "__main__":
    fire_charts()
    land_charts()
