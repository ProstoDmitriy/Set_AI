"""Оценка предупреждений на проверенных аналитиком фрагментах Sentinel-2."""

import argparse
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from config import ASSETS, DATA, RESULTS
from src.dataset import fetch
from src.fire import METHOD, detect_fire
from src.utils import write_json

ROOT = "California_S2_Active_Fire_Dataset_v1.0"
URL = f"https://zenodo.org/records/22713948/files/{ROOT}.zip"
ARCHIVE = DATA / "fire.zip"
SHA256 = "b12364f4172e13e0827a33a8fb485a2be78c0a76084b419a3933032514ac4868"
TEST_FIRES = {"CALDWELL", "Hopkins", "Slater", "Windy"}
CAPS = np.array([0.60, 0.50, 0.45], dtype=np.float32)


def read_png(archive: ZipFile, relative: str, mode: str):
    """Проверяет формат входа до чтения массива."""
    with Image.open(BytesIO(archive.read(f"{ROOT}/{relative}"))) as image:
        if image.format != "PNG" or image.mode != mode or image.size != (512, 512):
            raise ValueError(
                f"Формат изменился: {relative} ({image.mode}, {image.size})"
            )
        return np.asarray(image)


def decode_composite(pixels: np.ndarray) -> tuple:
    """Обратно масштабирует только фиксированный SWIR-композит Mitra et al.

    Значения выше потолков утрачены. Другие PNG и обычные RGB не подходят.
    """
    if pixels.dtype != np.uint8 or pixels.shape != (512, 512, 3):
        raise ValueError("Нужен исходный композит набора California S2.")
    bands = pixels.astype(np.float32) / 255.0 * CAPS
    return tuple(np.moveaxis(bands, -1, 0))


def binary_stats(truth, predicted) -> dict:
    """Считает матрицу на уровне фрагментов. Строки соответствуют разметке."""
    y = np.asarray(truth, dtype=bool)
    p = np.asarray(predicted, dtype=bool)
    if y.shape != p.shape or y.ndim != 1 or not y.size:
        raise ValueError("Две непустые последовательности должны совпадать по длине.")
    tn, fp, fn, tp = np.bincount(y.astype(int) * 2 + p, minlength=4).tolist()

    def ratio(a, b):
        return a / b if b else None

    return {
        "n": int(y.size),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tp + tn) / y.size,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
    }


def summarize(frame: pd.DataFrame) -> dict:
    """Отдельно учитывает отказы и показывает чувствительность к порогу."""
    eligible = frame.loc[frame["status"] != "unknown"]
    truth = eligible["manual_positive"]
    settings = {
        str(n): binary_stats(truth, eligible.candidate_pixels >= n) for n in (2, 10, 50)
    }
    by_fire = {
        name: binary_stats(rows.manual_positive, rows.candidate_pixels >= 2)
        for name, rows in eligible.groupby("fire")
    }
    return {
        "source": URL,
        "method": METHOD,
        "archive_sha256": SHA256,
        "unit": "512x512 chip",
        "reviewed": len(frame),
        "unknown": len(frame) - len(eligible),
        "default_min_pixels": 2,
        "overall": settings["2"],
        "by_fire": by_fire,
        "thresholds": settings,
        "unique_composites": int(frame["image_sha256"].nunique()),
    }


def read_table(archive: ZipFile, filename: str):
    raw = archive.read(f"{ROOT}/{filename}").decode("utf-8-sig")
    return list(csv.DictReader(StringIO(raw)))


def reviewed(archive: ZipFile):
    """Выбирает только фрагменты test с ручной маской, включая пустые."""
    parts = read_table(archive, "partitions.csv")
    test = {r["fire"] for r in parts if r["split"] == "test"}
    if (
        test != TEST_FIRES
        or len(parts) != len({r["fire"] for r in parts})
        or len(parts) != 25
    ):
        raise ValueError("Изменилось разделение событий.")
    rows = read_table(archive, "summary.csv")
    index = {r["file_name"]: r for r in rows}
    keys = sorted(
        Path(k).name
        for k in archive.namelist()
        if k.startswith(f"{ROOT}/analyst_review/hand_masks/") and k.endswith(".png")
    )
    if (
        len(index) != len(rows)
        or len(index) != 2148
        or len(keys) != 233
        or len(set(keys)) != 233
    ):
        raise ValueError("Не совпало число фрагментов или их имена.")
    if {index[k]["fire"] for k in keys} != test:
        raise ValueError("Разметка не соответствует тестовой части.")
    for name in keys:
        src = read_png(archive, f"images/{name}", "RGB")
        # Алгоритм видит только каналы. Разметку читаем ПОСЛЕ прогноза.
        result = detect_fire(*decode_composite(src))
        hand = read_png(archive, f"analyst_review/hand_masks/{name}", "L")
        coverage = read_png(archive, f"masks/{name}", "L") != 255
        if not np.isin(hand, [0, 1, 255]).all():
            raise ValueError(f"Неизвестный класс в ручной маске {name}")
        keep = coverage & (hand != 255)
        if not keep.any():
            raise ValueError(f"Нет разметки {name}")
        positive = int(((hand == 1) & keep).sum())
        # Основной прогноз соответствует реальному уведомлению по всему фрагменту.
        # Учитываем отдельно случаи сигнала лишь на исключённой области.
        yield {
            "file": name,
            "fire": index[name]["fire"],
            "date": index[name]["date"],
            "manual_positive": int(positive > 0),
            "manual_pixels": positive,
            "status": result.status,
            "candidate_pixels": result.candidate_pixels,
            "components": result.components,
            "valid_pixels": result.valid_pixels,
            "excluded_candidates": int(((result.mask == 1) & ~keep).sum()),
            "ignored_manual": int((hand == 255).sum()),
            "image_sha256": hashlib.sha256(src.tobytes()).hexdigest(),
        }


def export_examples(archive: ZipFile, frame: pd.DataFrame, output: Path):
    """Выбирает по одному примеру каждого исхода исключительно для показа."""
    output.mkdir(exist_ok=True, parents=True)
    index = {}
    for kind, manual, predicted in [
        ("tp", 1, "candidate"),
        ("tn", 0, "no_candidate"),
        ("fp", 0, "candidate"),
        ("fn", 1, "no_candidate"),
    ]:
        rows = frame[(frame.manual_positive == manual) & (frame.status == predicted)]
        if rows.empty:
            continue
        row = rows.sort_values(
            ["manual_pixels", "candidate_pixels"], ascending=False
        ).iloc[0]
        name = row["file"]
        src = read_png(archive, f"images/{name}", "RGB")
        bands = decode_composite(src)
        stem = Path(name).stem
        np.savez_compressed(
            output / f"{stem}.npz", b12=bands[0], b11=bands[1], b8a=bands[2]
        )
        (output / name).write_bytes(
            archive.read(f"{ROOT}/analyst_review/hand_masks/{name}")
        )
        index[kind] = {"name": stem, "date": row.date, "fire": row.fire, "source": URL}
    write_json(output / "index.json", index)
    (output / "LICENSE.txt").write_bytes(archive.read(f"{ROOT}/LICENSE.txt"))


def evaluate_fire(target: Path, examples: bool = False):
    """Загружает один проверенный архив и записывает воспроизводимые прогнозы."""
    fetch(URL, ARCHIVE, SHA256)
    with ZipFile(ARCHIVE) as archive:
        frame = pd.DataFrame(reviewed(archive))
        report = summarize(frame)
        target.mkdir(exist_ok=True, parents=True)
        frame.to_csv(target / "predictions.csv", index=False)
        write_json(target / "metrics.json", report)
        if examples:
            export_examples(archive, frame, ASSETS / "fire")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "fire")
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    print(evaluate_fire(args.out, args.examples))
