"""Оценка обученной модели на заранее выделенной части EuroSATSpatial."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from config import BATCH_SIZE, CLASS_NAMES, RESULTS, SEED, WEIGHTS
from src.dataset import ARCHIVE_HASH, REVISION, SPLIT_HASHES, EuroSAT, records, sample
from src.inference import predict_tensor
from src.model import load_model
from src.utils import set_seed, write_json

MODES = {"quick": 100, "full": None}
TIMING = (
    "Среднее время на снимок в пакете: прямой проход, Softmax "
    "и перенос результата на CPU."
)


def calculate_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[dict, pd.DataFrame]:
    """Рассчитывает Accuracy, агрегаты и таблицу precision/recall/F1/support."""
    labels = list(range(len(CLASS_NAMES)))
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "correct": int(np.sum(y_true == y_pred)),
        "incorrect": int(np.sum(y_true != y_pred)),
        "samples": len(y_true),
    }
    for average in ("macro", "weighted"):
        scores = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average=average,
            zero_division=0,
        )
        for name, score in zip(("precision", "recall", "f1"), scores[:3], strict=True):
            metrics[f"{name}_{average}"] = float(score)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    table = pd.DataFrame(
        {
            "class": CLASS_NAMES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    return metrics, table


def evaluate(mode: str, target: Path, device: str = "auto") -> dict:
    """Оценивает только test, сохраняет метрики, прогнозы и семь графиков."""
    from src.visualization import save_plots

    set_seed()
    rows = sample(records("test"), MODES[mode])
    model, info = load_model(device=device)
    if (
        info.get("split_sha256") != SPLIT_HASHES
        or info.get("archive_sha256") != ARCHIVE_HASH
    ):
        raise ValueError(
            "Происхождение весов не соответствует закреплённому EuroSATSpatial."
        )
    loader = DataLoader(EuroSAT(rows), batch_size=BATCH_SIZE)
    y_true, all_scores = [], []
    elapsed = 0.0
    predict_tensor(model, torch.zeros(1, 3, info["input_size"], info["input_size"]))
    for inputs, labels in loader:
        start = perf_counter()
        probabilities = predict_tensor(model, inputs)
        elapsed += perf_counter() - start
        all_scores.append(probabilities.numpy())
        y_true.extend(labels.tolist())
    truth = np.asarray(y_true)
    scores = np.concatenate(all_scores)
    predicted = scores.argmax(axis=1)
    stats, classes = calculate_metrics(truth, predicted)
    stats.update(
        {
            "mode": mode,
            "seed": SEED,
            "split": "EuroSATSpatial test",
            "split_revision": REVISION,
            "split_sha256": SPLIT_HASHES["test"],
            "model_id": info["id"],
            "model_sha256": info["sha256"],
            "selected_epoch": info["selected_epoch"],
            "classes": list(CLASS_NAMES),
            "device": str(next(model.parameters()).device),
            "batch_size": BATCH_SIZE,
            "mean_inference_ms": 1000 * elapsed / len(rows),
            "timing_scope": TIMING,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    labels = list(range(len(CLASS_NAMES)))
    absolute = confusion_matrix(truth, predicted, labels=labels)
    normalized = confusion_matrix(truth, predicted, labels=labels, normalize="true")
    predictions = pd.DataFrame(scores, columns=CLASS_NAMES)
    predictions.insert(0, "confidence", scores.max(axis=1))
    predictions.insert(0, "predicted", [CLASS_NAMES[index] for index in predicted])
    predictions.insert(0, "actual", [CLASS_NAMES[index] for index in truth])
    predictions.insert(0, "filename", [path.name for path, _ in rows])
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as working_directory:
        staging = Path(working_directory)
        classes.to_csv(staging / "per_class.csv", index=False)
        predictions.to_csv(staging / "predictions.csv", index=False)
        for name, matrix in (
            ("confusion", absolute),
            ("confusion_normalized", normalized),
        ):
            pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
                staging / f"{name}.csv",
                index_label="actual",
            )
        pd.DataFrame([stats]).drop(columns="classes").to_csv(
            staging / "summary.csv", index=False
        )
        save_plots(staging, absolute, normalized, classes, stats, predictions, rows)
        write_json(staging / "metrics.json", stats)
        # При публикации метаданные становятся доступны после замены остальных файлов.
        metadata_path = target / "metrics.json"
        metadata_path.unlink(missing_ok=True)
        for path in staging.iterdir():
            if path.name != metadata_path.name:
                path.replace(target / path.name)
        (staging / metadata_path.name).replace(metadata_path)
    return stats


def read_metrics(
    mode: str = "full", root: Path = RESULTS, weights: Path = WEIGHTS
) -> dict | None:
    """Возвращает согласованные метрики или None при отсутствии результата."""
    try:
        stats = json.loads((root / mode / "metrics.json").read_text(encoding="utf-8"))
        if (
            stats.get("classes") != list(CLASS_NAMES)
            or stats.get("mode") != mode
            or stats.get("split_sha256") != SPLIT_HASHES["test"]
        ):
            return None
        displayed = (
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "samples",
            "correct",
            "incorrect",
            "mean_inference_ms",
        )
        if not all(
            isinstance(stats.get(key), (int, float)) and np.isfinite(stats[key])
            for key in displayed
        ):
            return None
        if not isinstance(stats.get("device"), str):
            return None
        passport = weights.with_suffix(".json")
        if weights.is_file() and passport.is_file():
            info = json.loads(passport.read_text(encoding="utf-8"))
            if info["sha256"] != stats["model_sha256"]:
                return None
        return stats
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.mode, args.output / args.mode, args.device),
            ensure_ascii=False,
            indent=2,
        )
    )
