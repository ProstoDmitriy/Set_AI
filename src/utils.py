"""Запись результатов и воспроизводимые настройки PyTorch."""

import hashlib
import json
import os
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch

from config import SEED


def sha256_file(path: Path) -> str:
    """Возвращает SHA-256 файла, читая его порциями."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def set_seed(seed: int = SEED) -> None:
    """Фиксирует генераторы случайных чисел и запрашивает детерминизм PyTorch."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def write_json(path: Path, value: Any) -> None:
    """Сохраняет сериализуемое значение как читаемый JSON с кириллицей."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


T = TypeVar("T")


def chunks(values: list[T], size: int) -> Iterable[list[T]]:
    """Возвращает порции списка для ограничения памяти во время инференса."""
    for index in range(0, len(values), size):
        yield values[index : index + size]
