"""Форматы экспорта одиночных и пакетных результатов."""

import json
from collections import Counter

import pandas as pd

from config import CLASS_NAMES, CLASSES
from src.inference import FileOutcome, Prediction


def safe_cell(value: str) -> str:
    """Предотвращает интерпретацию имени файла как формулы Excel."""
    if value.startswith(("\t", "\n", "\r")) or value.lstrip().startswith(
        ("=", "+", "-", "@")
    ):
        return "'" + value
    return value


def excel_csv(frame: pd.DataFrame) -> bytes:
    """Сериализует таблицу с BOM и разделителем, привычным русскоязычному Excel."""
    return frame.to_csv(
        index=False, sep=";", decimal=",", lineterminator="\r\n"
    ).encode("utf-8-sig")


def report_row(prediction: Prediction) -> dict:
    """Возвращает поля прогноза, включая вероятности всех десяти классов."""
    return {
        "Файл": safe_cell(prediction.filename),
        "Дата и время UTC": prediction.timestamp,
        "Класс": prediction.class_name,
        "Код класса": prediction.class_id,
        "Вероятность": prediction.confidence,
        "Время, мс": prediction.elapsed_ms,
        "Модель": prediction.model_id,
        "SHA-256 модели": prediction.model_sha256,
        **prediction.probabilities,
    }


def single_json(prediction: Prediction) -> bytes:
    """Возвращает полный JSON-отчёт об одном снимке."""
    return json.dumps(prediction.to_dict(), ensure_ascii=False, indent=2).encode(
        "utf-8"
    )


def batch_tables(
    outcomes: list[FileOutcome],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Возвращает построчный отчёт, распределение и число успехов и ошибок."""
    counts = Counter(item.prediction.class_id for item in outcomes if item.prediction)
    rows = []
    for item in outcomes:
        row = (
            report_row(item.prediction)
            if item.prediction
            else {"Файл": safe_cell(item.filename)}
        )
        rows.append(
            {
                "Статус": "Готово" if item.prediction else "Ошибка",
                **row,
                "Сообщение": item.error,
            }
        )
    distribution = pd.DataFrame(
        [
            {"Класс": CLASSES[name][0], "Код класса": name, "Снимков": counts[name]}
            for name in CLASS_NAMES
        ]
    )
    success = sum(counts.values())
    summary = {
        "Всего": len(outcomes),
        "Успешно": success,
        "Ошибки": len(outcomes) - success,
    }
    return pd.DataFrame(rows), distribution, summary
