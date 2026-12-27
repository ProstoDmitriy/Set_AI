"""Архив EuroSAT RGB и пространственное разбиение EuroSATSpatial."""

import argparse
import hashlib
import random
import re
from collections import Counter
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image
from torch.utils.data import Dataset

from config import CLASS_NAMES, DATA, SEED
from src.preprocessing import TRANSFORM
from src.utils import sha256_file

ZENODO = "https://zenodo.org/records/7711810"
REVISION = "68508cef507a0dca26a913adda91d5fc60b28d89"
HUB = f"https://huggingface.co/datasets/torchgeo/eurosat/resolve/{REVISION}"
ARCHIVE_HASH = "b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90"
SPLIT_HASHES = {
    "train": "2db7d455afb8dcbca898ea19a00f1f90c091734efdbba89e22aaf24056da243f",
    "val": "6c758477604b7057a0fd990d7f6327b63b99a6725aac11a6a9d0174a7fdd8f0b",
    "test": "de22dec83d350cac3b3e4ca8e285cb6733c81ab94bf5bcf9213a567993402452",
}
SPLIT_SIZES = {"train": 16200, "val": 5400, "test": 5400}
NAME_PATTERN = re.compile(r"([A-Za-z]+)_\d+\.jpg")


def fetch(url: str, path: Path, checksum: str) -> None:
    """Скачивает файл из заданного источника и публикует его после проверки SHA-256."""
    if path.is_file() and sha256_file(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary_path = Path(target.name)
    try:
        with urlopen(url, timeout=300) as source, temporary_path.open("wb") as target:
            copyfileobj(source, target, length=1024 * 1024)
        if sha256_file(temporary_path) != checksum:
            raise ValueError(f"Контрольная сумма не совпала: {path.name}")
        temporary_path.replace(path)
    except (URLError, OSError) as error:
        raise RuntimeError(
            f"Не удалось получить {path.name}. Проверьте соединение."
        ) from error
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare(data: Path = DATA) -> None:
    """Загружает закреплённые версии RGB и списков. Извлекает только нужные JPEG."""
    archive = data / "EuroSAT_RGB.zip"
    fetch(f"{ZENODO}/files/{archive.name}", archive, ARCHIVE_HASH)
    for part, digest in SPLIT_HASHES.items():
        name = f"eurosat-spatial-{part}.txt"
        fetch(f"{HUB}/{name}", data / name, digest)
    root = data / "EuroSAT_RGB"
    with ZipFile(archive) as source:
        names = set(source.namelist())
        for part in SPLIT_SIZES:
            for image_path, _ in records(part, data, require_images=False):
                member = f"EuroSAT_RGB/{image_path.parent.name}/{image_path.name}"
                if member not in names:
                    raise ValueError(f"В архиве EuroSAT отсутствует {image_path.name}")
                # При повторной подготовке восстанавливаем даже изменённые JPEG.
                if image_path.is_file() and image_path.read_bytes() == source.read(
                    member
                ):
                    continue
                image_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = image_path.with_suffix(".part")
                with source.open(member) as jpeg, temporary.open("wb") as output:
                    copyfileobj(jpeg, output)
                temporary.replace(image_path)
    if (
        tuple(sorted(path.name for path in root.iterdir() if path.is_dir()))
        != CLASS_NAMES
    ):
        raise ValueError("Папки EuroSAT не соответствуют порядку классов проекта.")


def records(
    part: str,
    data: Path = DATA,
    *,
    require_images: bool = True,
) -> list[tuple[Path, int]]:
    """Возвращает список путей и целевых индексов для закреплённой части."""
    if part not in SPLIT_SIZES:
        raise ValueError(f"Неизвестная часть EuroSAT: {part}")
    split = data / f"eurosat-spatial-{part}.txt"
    if not split.is_file():
        raise FileNotFoundError("Подготовьте EuroSAT командой python -m src.dataset.")
    if sha256_file(split) != SPLIT_HASHES[part]:
        raise ValueError(f"Не совпадает SHA-256 списка {split.name}.")
    names = split.read_text(encoding="utf-8").splitlines()
    if len(names) != SPLIT_SIZES[part] or len(set(names)) != len(names):
        raise ValueError(f"Некорректная длина списка {split.name}.")
    rows = []
    for name in names:
        match = NAME_PATTERN.fullmatch(name)
        if not match or match[1] not in CLASS_NAMES:
            raise ValueError(f"Недопустимая запись EuroSAT: {name}")
        path = data / "EuroSAT_RGB" / match[1] / name
        if require_images and not path.is_file():
            raise FileNotFoundError(f"Нет {name}. Запустите python -m src.dataset.")
        rows.append((path, CLASS_NAMES.index(match[1])))
    return rows


def audit(data: Path = DATA) -> dict:
    """Проверяет раздельность имён и точных RGB-пикселей между тремя частями."""
    seen_names: dict[str, str] = {}
    seen_pixels: dict[bytes, str] = {}
    counts = {}
    for part in SPLIT_SIZES:
        rows = records(part, data)
        counts[part] = dict(Counter(CLASS_NAMES[label] for _, label in rows))
        for path, _ in rows:
            with Image.open(path) as image:
                pixels = hashlib.sha256(image.convert("RGB").tobytes()).digest()
            if seen_names.setdefault(path.name, part) != part:
                raise ValueError(
                    f"Разбиения EuroSAT пересекаются по имени: {path.name}"
                )
            if seen_pixels.setdefault(pixels, part) != part:
                raise ValueError(
                    f"Разбиения EuroSAT пересекаются по пикселям: {path.name}"
                )
    return counts


def sample(
    rows: list[tuple[Path, int]], per_class: int | None
) -> list[tuple[Path, int]]:
    """Детерминированно выбирает до заданного числа снимков каждого класса."""
    if per_class is None:
        return rows
    rng = random.Random(SEED)
    chosen = []
    for label in range(len(CLASS_NAMES)):
        group = [row for row in rows if row[1] == label]
        chosen.extend(rng.sample(group, min(per_class, len(group))))
    rng.shuffle(chosen)
    return chosen


class EuroSAT(Dataset):
    """Адаптирует список пар путь и индекс к загрузчику PyTorch."""

    def __init__(self, rows: list[tuple[Path, int]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple:
        path, label = self.rows[index]
        with Image.open(path) as image:
            return TRANSFORM(image.convert("RGB")), label


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="проверить совпадения пикселей"
    )
    args = parser.parse_args()
    prepare()
    print(audit() if args.audit else "EuroSAT RGB и списки EuroSATSpatial готовы.")
