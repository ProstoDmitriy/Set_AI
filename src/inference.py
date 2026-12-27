"""Прогноз по изображениям и изоляция ошибок при пакетном анализе."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from time import perf_counter

import torch
from PIL import Image
from torch import nn

from config import BATCH_SIZE, CLASS_NAMES, CLASSES, MAX_FILES
from src.model import load_model
from src.preprocessing import ImageInputError, decode_image, preprocess
from src.utils import chunks


@dataclass(frozen=True)
class Prediction:
    """Хранит результат классификации файла с привязкой к версии весов."""

    filename: str
    timestamp: str
    class_id: str
    class_name: str
    confidence: float
    probabilities: dict[str, float]
    elapsed_ms: float
    model_id: str
    model_sha256: str

    def top(self, count: int = 3) -> list[tuple[str, float]]:
        """Возвращает классы с наибольшими вероятностями."""
        return sorted(self.probabilities.items(), key=lambda item: -item[1])[:count]

    def to_dict(self) -> dict:
        """Возвращает поля прогноза для сериализации."""
        return asdict(self)


@dataclass(frozen=True)
class FileOutcome:
    """Результат отдельного файла или сообщение о причине отказа."""

    filename: str
    prediction: Prediction | None = None
    error: str = ""


@torch.inference_mode()
def predict_tensor(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Выполняет прямой проход и возвращает CPU-тензор вероятностей N × 10."""
    device = next(model.parameters()).device
    logits = model(inputs.to(device))
    if logits.shape != (len(inputs), len(CLASS_NAMES)):
        raise RuntimeError("Число выходов модели не соответствует классам.")
    probabilities = torch.softmax(logits, dim=1).cpu()
    if not torch.isfinite(probabilities).all():
        raise RuntimeError("Модель вернула некорректные значения.")
    return probabilities


def classify_images(
    images: list[tuple[str, Image.Image]],
    model: nn.Module | None = None,
    info: dict | None = None,
) -> list[Prediction]:
    """Классифицирует пары имя/PIL пакетами, сохраняя порядок входа."""
    if not images:
        return []
    if model is None:
        model, info = load_model()
    if info is None:
        raise ValueError("Укажите паспорт переданной модели.")
    output = []
    for group in chunks(images, BATCH_SIZE):
        start = perf_counter()
        inputs = torch.stack([preprocess(image) for _, image in group])
        probabilities = predict_tensor(model, inputs).tolist()
        elapsed = (perf_counter() - start) * 1000 / len(group)
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        for (filename, _), scores in zip(group, probabilities, strict=True):
            best_index = max(range(len(scores)), key=scores.__getitem__)
            name = CLASS_NAMES[best_index]
            output.append(
                Prediction(
                    filename,
                    stamp,
                    name,
                    CLASSES[name][0],
                    scores[best_index],
                    dict(zip(CLASS_NAMES, scores, strict=True)),
                    elapsed,
                    info["id"],
                    info["sha256"],
                )
            )
    return output


def classify_image(image: Image.Image, filename: str = "снимок") -> Prediction:
    """Классифицирует один уже открытый PIL-снимок. Возвращает вероятности и класс."""
    return classify_images([(filename, image)])[0]


def classify_uploads(
    files: list[tuple[str, bytes]],
    progress: Callable[[int, int], None] | None = None,
) -> list[FileOutcome]:
    """Декодирует и классифицирует по четыре файла, сохраняя ошибки и порядок."""
    if len(files) > MAX_FILES:
        raise ValueError(f"За один запуск можно обработать до {MAX_FILES} файлов.")
    outcomes = []
    for group in chunks(files, 4):
        valid: list[tuple[str, Image.Image]] = []
        errors = {}
        for index, (name, data) in enumerate(group):
            try:
                valid.append((name, decode_image(data, name)))
            except ImageInputError as error:
                errors[index] = str(error)
        predictions = iter(classify_images(valid))
        for index, (name, _) in enumerate(group):
            if index in errors:
                outcomes.append(FileOutcome(name, error=errors[index]))
            else:
                outcomes.append(FileOutcome(name, prediction=next(predictions)))
            if progress:
                progress(len(outcomes), len(files))
    return outcomes
