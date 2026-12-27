"""Дополнительный расчёт качества после исключения похожих по RGB фрагментов."""

import json

import pandas as pd

from config import CLASS_NAMES, RESULTS
from src.evaluation import calculate_metrics
from src.utils import write_json


def restricted():
    """Оставляет исходные веса и убирает из оценки близкие к train/val примеры."""
    checks = json.loads((RESULTS / "checks.json").read_text(encoding="utf-8"))
    similar = {
        row[name]
        for row in checks["near_pairs"]
        if row["cross_split"]
        for name in ("first", "second")
    }
    table = pd.read_csv(RESULTS / "full/predictions.csv")
    mask = table.filename.isin(similar)
    subset = table.loc[~mask]
    reference = subset.actual.map(CLASS_NAMES.index).to_numpy()
    predicted = subset.predicted.map(CLASS_NAMES.index).to_numpy()
    stats, _ = calculate_metrics(reference, predicted)
    info = json.loads((RESULTS / "full/metrics.json").read_text(encoding="utf-8"))
    result = {
        "model_sha256": info["model_sha256"],
        "rmse_limit": checks["rgb_rmse_limit"],
        "excluded": table[mask].actual.value_counts().to_dict(),
        "metrics": stats,
    }
    write_json(RESULTS / "sensitivity.json", result)
    print(result)


if __name__ == "__main__":
    restricted()
