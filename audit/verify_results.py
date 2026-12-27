"""Пересчитывает метрики из CSV стандартной библиотекой Python."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    """Читает строки CSV по заголовкам."""
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_json(path: Path) -> dict:
    """Читает паспорт или отчёт JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def near(actual: float, expected: float, label: str, tolerance: float = 1e-10) -> None:
    """Останавливает проверку с указанием показателя при расхождении."""
    if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f"{label}: получено {actual}, ожидалось {expected}")


def ratio(numerator: float, denominator: float) -> float:
    """Возвращает отношение с нулём для отсутствующего класса."""
    return numerator / denominator if denominator else 0.0


def verify_mode(mode: str, passport: dict) -> dict[str, tuple[str, str]]:
    """Проверяет прогнозы, агрегаты, метрики классов и обе матрицы режима."""
    folder = ROOT / "results" / mode
    metrics = read_json(folder / "metrics.json")
    if (
        metrics["model_sha256"] != passport["sha256"]
        or metrics["classes"] != passport["classes"]
        or metrics["split_sha256"] != passport["split_sha256"]["test"]
        or metrics["mode"] != mode
    ):
        raise ValueError(f"Паспорт, разбиение или режим не совпадают: {mode}")
    classes = passport["classes"]
    predictions = {}
    for row in read_csv(folder / "predictions.csv"):
        name, actual, predicted = row["filename"], row["actual"], row["predicted"]
        if name in predictions or actual not in classes or predicted not in classes:
            raise ValueError(f"Повторное имя или неизвестный класс: {name}")
        scores = {key: float(row[key]) for key in classes}
        if any(not 0 <= score <= 1 for score in scores.values()):
            raise ValueError(f"Вероятность за пределами [0, 1]: {name}")
        near(sum(scores.values()), 1.0, f"Сумма вероятностей {name}", 1e-6)
        near(
            max(scores.values()), float(row["confidence"]), f"Уверенность {name}", 1e-6
        )
        near(max(scores.values()), scores[predicted], f"Победивший класс {name}", 1e-7)
        predictions[name] = (actual, predicted)

    matrix = Counter(predictions.values())
    total = len(predictions)
    correct = sum(actual == predicted for actual, predicted in predictions.values())
    near(total, metrics["samples"], "Размер")
    near(correct, metrics["correct"], "Правильные ответы")
    near(total - correct, metrics["incorrect"], "Ошибки")
    near(correct / total, metrics["accuracy"], "Accuracy")
    per_class = {row["class"]: row for row in read_csv(folder / "per_class.csv")}
    counts = {row["actual"]: row for row in read_csv(folder / "confusion.csv")}
    fractions = {
        row["actual"]: row for row in read_csv(folder / "confusion_normalized.csv")
    }
    values = {}
    for label in classes:
        true_count = sum(matrix[label, guess] for guess in classes)
        pred_count = sum(matrix[actual, label] for actual in classes)
        tp = matrix[label, label]
        precision = ratio(tp, pred_count)
        recall = ratio(tp, true_count)
        values[label] = {
            "support": true_count,
            "precision": precision,
            "recall": recall,
            "f1": ratio(2 * precision * recall, precision + recall),
        }
        for key, observed in values[label].items():
            near(observed, float(per_class[label][key]), f"{label} {key}")
        for guess in classes:
            pair = label, guess
            near(matrix[pair], int(counts[label][guess]), f"Матрица {pair}")
            near(
                ratio(matrix[pair], true_count),
                float(fractions[label][guess]),
                f"Нормализованная матрица {pair}",
            )

    for key in ("precision", "recall", "f1"):
        macro = sum(row[key] for row in values.values()) / len(classes)
        weighted = sum(row[key] * row["support"] for row in values.values()) / total
        near(macro, metrics[f"{key}_macro"], f"{key} macro")
        near(weighted, metrics[f"{key}_weighted"], f"{key} weighted")
    display = (
        f"{mode}: {total} снимков, {correct} верно, Accuracy {correct / total:.4%}"
    )
    print(display)
    return predictions


def main() -> None:
    """Проверяет, что быстрая оценка является подвыборкой полной."""
    passport = read_json(ROOT / "results" / "model_passport.json")
    full = verify_mode("full", passport)
    quick = verify_mode("quick", passport)
    if any(full.get(name) != labels for name, labels in quick.items()):
        raise ValueError("Метки быстрого режима отличаются от полной оценки.")
    if max(Counter(actual for actual, _ in quick.values()).values()) > 100:
        raise ValueError("В быстром режиме превышен предел в 100 снимков на класс.")
    print("Агрегаты, матрицы и подвыборка подтверждены по сохранённым прогнозам.")


if __name__ == "__main__":
    main()
