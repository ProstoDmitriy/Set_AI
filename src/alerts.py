"""Локальные предупреждения и журнал событий. Сетевой отправки нет."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

from src.fire import (
    MAX_BYTES,
    FireResult,
    detect_fire,
    false_color,
    georeference,
    load_geotiff,
    load_npz,
    overlay,
    png_bytes,
)

SCENARIOS = {"upload", "archive", "simulation"}


def notification(result: FireResult, name: str, origin: str = "upload") -> dict:
    """Разделяет предупреждение, отсутствие сигнала и отказ из-за качества."""
    if origin not in SCENARIOS:
        raise ValueError("Неизвестный источник снимка.")
    event = result.event(Path(name).name, synthetic=origin == "simulation")
    event["origin"] = origin
    event["alert"] = result.status == "candidate"
    event["total_pixels"] = int(result.mask.size)
    event["valid_fraction"] = result.valid_pixels / result.mask.size
    event["message"] = {
        "candidate": "Возможное активное горение. Сверьте снимок с независимым источником.",
        "unknown": "Нет пригодных пикселей. Требуется другой снимок.",
        "no_candidate": "На пригодной части снимка сигнал не найден. Пожар не исключён.",
    }[result.status]
    prefix = {"archive": "Архивный снимок. ", "simulation": "Симуляция. ", "upload": ""}
    event["message"] = prefix[origin] + event["message"]
    return event


def analyze(name: str, raw: bytes, origin: str = "upload"):
    """Рассчитывает маску и изображение для одного проверенного файла."""
    suffix = Path(name).suffix.lower()
    transform = crs = None
    if suffix == ".npz":
        bands = load_npz(raw)
    elif suffix in {".tif", ".tiff"}:
        bands, transform, crs = load_geotiff(raw)
    else:
        raise ValueError("Ожидается NPZ или GeoTIFF с B12, B11, B8A.")
    result = detect_fire(*bands)
    event = notification(result, name, origin)
    if transform is not None:
        event["candidate_centers_wgs84"] = georeference(result, transform, crs)
    image = false_color(*bands[:3])
    return event, image, overlay(image, result), result


def record(folder: Path, raw: bytes, event: dict, marked, result: FireResult) -> Path:
    """Сохраняет по одному событию на версию алгоритма, источник и содержимое."""
    from PIL import Image

    key = hashlib.sha256(raw).hexdigest()
    dest = folder / event["origin"] / event["method"] / key
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "event.json"
    if not file.exists():
        (dest / "overlay.png").write_bytes(png_bytes(marked))
        Image.fromarray(result.mask).save(dest / "mask.png")
        pending = file.with_suffix(".part")
        pending.write_text(
            json.dumps({**event, "sha256": key}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        pending.replace(file)
    return file


def scan(source: Path, output: Path, origin: str = "upload") -> list[dict]:
    """Проверяет папку за один проход. Отказ чтения не равнозначен фону."""
    if not source.is_dir():
        raise FileNotFoundError(f"Нет каталога {source}")
    events = {}
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".npz", ".tif", ".tiff"}:
            continue
        try:
            if path.stat().st_size > MAX_BYTES:
                raise ValueError("Файл превышает лимит 64 МиБ.")
            raw = path.read_bytes()
            event, _, marked, result = analyze(path.name, raw, origin)
            file = record(output, raw, event, marked, result)
            events[str(file)] = json.loads(file.read_text(encoding="utf-8"))
        except (ValueError, EOFError, OSError, BadZipFile) as exc:
            events[str(path)] = {
                "file": path.name,
                "status": "error",
                "alert": False,
                "message": f"Файл не обработан. {exc}",
                "origin": origin,
            }
    output.mkdir(parents=True, exist_ok=True)
    # Сводка относится только к текущей проверке, прежние события хранятся отдельно.
    for title, items in [
        ("scan", list(events.values())),
        ("warnings", [e for e in events.values() if e["alert"]]),
    ]:
        (output / f"{title}.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return list(events.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("events"))
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    items = scan(args.source, args.out, "archive" if args.archive else "upload")
    for item in items:
        print(item["file"], item["status"], item["message"])
    print(
        f"Обработано записей: {len(items)}. Предупреждений: {sum(e['alert'] for e in items)}."
    )
    if not items or any(item["status"] == "error" for item in items):
        raise SystemExit(1)
