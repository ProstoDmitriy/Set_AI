"""Архитектура ResNet-18 и загрузка обученного проекта из safetensors."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torchvision.models import resnet18

from config import CLASS_NAMES, IMAGE_SIZE, MEAN, STD, WEIGHTS
from src.utils import sha256_file, write_json


class ModelUnavailable(RuntimeError):
    """Веса отсутствуют, повреждены или несовместимы."""


def select_device(device: str = "auto") -> torch.device:
    """Выбирает CUDA при её доступности или CPU. Принимает явный режим."""
    return (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )


def make_model() -> nn.Module:
    """Создаёт структуру ResNet-18 с десятью выходами для загрузки весов."""
    model = resnet18()
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def contract() -> dict:
    """Возвращает параметры, которые должны совпасть при обучении и загрузке."""
    return {
        "architecture": "ResNet-18",
        "classes": list(CLASS_NAMES),
        "input_size": IMAGE_SIZE,
        "mean": list(MEAN),
        "std": list(STD),
    }


def save_model(model: nn.Module, path: Path, training: dict) -> dict:
    """Записывает тензоры и метаданные обученной сети, возвращает паспорт модели."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    save_file(
        {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in model.state_dict().items()
        },
        str(temporary),
        metadata={"contract": json.dumps(contract())},
    )
    info = {**contract(), **training, "sha256": sha256_file(temporary)}
    temporary.replace(path)
    write_json(path.with_suffix(".json"), info)
    return info


@lru_cache(maxsize=2)
def _load(path: Path, digest: str, device: str, stat_key: tuple[int, int]) -> nn.Module:
    # stat_key обновляет кеш при замене файла с тем же паспортом.
    if sha256_file(path) != digest:
        raise ValueError("Контрольная сумма весов не совпала.")
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
    if json.loads(metadata.get("contract", "{}")) != contract():
        raise ValueError("Порядок классов или параметры входа не совпали.")
    model = make_model()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device).eval()


def load_model(path: Path = WEIGHTS, device: str = "auto") -> tuple[nn.Module, dict]:
    """Загружает проверенный локальный файл в eval и возвращает модель и паспорт."""
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise ModelUnavailable(
            "Веса отсутствуют. Запустите python -m src.train "
            "или используйте готовый комплект."
        )
    try:
        resolved = select_device(device)
        if resolved.type == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 2))
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if any(info.get(key) != value for key, value in contract().items()):
            raise ValueError("Параметры модели не совпали.")
        stat = path.stat()
        model = _load(
            path.resolve(),
            info["sha256"],
            str(resolved),
            (stat.st_mtime_ns, stat.st_size),
        )
        return model, info
    except (
        AttributeError,
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        SafetensorError,
    ) as error:
        raise ModelUnavailable(f"Не удалось загрузить модель. {error}") from error
