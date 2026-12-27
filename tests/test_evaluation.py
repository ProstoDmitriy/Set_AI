"""Проверка метрик, отсутствующих данных и быстрой выборки."""

import numpy as np
import pytest

from config import CLASS_NAMES
from src.dataset import records, sample
from src.evaluation import calculate_metrics, read_metrics


def test_metrics() -> None:
    stats, table = calculate_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert stats["accuracy"] == 0.75
    assert stats["correct"] == 3
    assert stats["incorrect"] == 1
    assert stats["precision_macro"] == pytest.approx((1 + 2 / 3) / 10)
    assert stats["recall_macro"] == pytest.approx((0.5 + 1) / 10)
    assert stats["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 10)
    assert stats["precision_weighted"] == pytest.approx(5 / 6)
    assert stats["recall_weighted"] == pytest.approx(0.75)
    assert tuple(table["class"]) == CLASS_NAMES
    assert table["support"].sum() == 4


def test_sample_reproducible(tmp_path) -> None:
    rows = [
        (tmp_path / f"{label}_{index}.jpg", label)
        for label in range(10)
        for index in range(105)
    ]
    first = sample(rows, 100)
    assert len(first) == len(set(first)) == 1000
    assert first == sample(rows, 100)
    assert sample(rows, None) == rows


def test_missing_data(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="src.dataset"):
        records("test", tmp_path)
    assert read_metrics(root=tmp_path) is None
