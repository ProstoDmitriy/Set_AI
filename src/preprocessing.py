"""Проверка файлов в памяти и преобразование снимков во вход модели."""

from io import BytesIO
from pathlib import PurePath
from struct import error as StructError

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from config import FORMATS, IMAGE_SIZE, MAX_BYTES, MAX_PIXELS, MEAN, STD


class ImageInputError(ValueError):
    """Файл не удовлетворяет ограничениям формата или размера."""


TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


def as_rgb(image: Image.Image) -> Image.Image:
    """Исправляет ориентацию PIL-изображения и возвращает три канала RGB."""
    if image.width * image.height > MAX_PIXELS or not image.width or not image.height:
        raise ImageInputError("Допустимо до 12 миллионов пикселей.")
    if image.mode not in {"1", "L", "LA", "RGB", "RGBA", "P", "CMYK", "YCbCr"}:
        raise ImageInputError(
            "Нужен снимок с 8-битным представлением цвета или яркости."
        )
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in {"RGBA", "LA"} or "transparency" in oriented.info:
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return oriented.convert("RGB")


def decode_image(data: bytes, filename: str) -> Image.Image:
    """Проверяет размер, расширение, сигнатуру и целостность. Возвращает RGB."""
    extension = PurePath(filename).suffix.lower().lstrip(".")
    if extension not in FORMATS:
        raise ImageInputError("Поддерживаются PNG, JPEG, TIFF и WEBP.")
    if not 0 < len(data) <= MAX_BYTES:
        raise ImageInputError("Файл пуст или превышает 15 МБ.")
    try:
        with Image.open(BytesIO(data)) as probe:
            if probe.format != FORMATS[extension]:
                raise ImageInputError("Содержимое файла не соответствует расширению.")
            if probe.width * probe.height > MAX_PIXELS:
                raise ImageInputError("Допустимо до 12 миллионов пикселей.")
            if getattr(probe, "n_frames", 1) != 1:
                raise ImageInputError(
                    "Загрузите одно изображение из многокадрового файла."
                )
            probe.verify()
        with Image.open(BytesIO(data)) as image:
            return as_rgb(image)
    except ImageInputError:
        raise
    except (
        OSError,
        Image.DecompressionBombError,
        SyntaxError,
        RuntimeError,
        ValueError,
        EOFError,
        StructError,
        OverflowError,
    ) as error:
        raise ImageInputError("Не удалось декодировать изображение.") from error


def preprocess(image: Image.Image) -> torch.Tensor:
    """Преобразует PIL-изображение в нормализованный тензор формы 3 × 64 × 64."""
    return TRANSFORM(as_rgb(image))
