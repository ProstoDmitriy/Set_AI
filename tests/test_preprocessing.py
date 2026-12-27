"""Проверка подтверждения формата и нормализации каналов."""

from io import BytesIO

import pytest
import torch
from PIL import Image

from config import MEAN, STD
from src import preprocessing
from src.preprocessing import ImageInputError, decode_image, preprocess


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_channels(mode) -> None:
    image = Image.new(mode, (64, 80))
    assert preprocess(image).shape == (3, 64, 64)
    assert torch.isfinite(preprocess(image)).all()
    assert preprocess(image)[:, 0, 0].tolist() == pytest.approx(
        [-m / s for m, s in zip(MEAN, STD)]
    )


@pytest.mark.parametrize(
    "format_name, filename",
    [
        ("PNG", "image.png"),
        ("JPEG", "image.jpeg"),
        ("TIFF", "image.tif"),
        ("WEBP", "image.webp"),
    ],
)
def test_supported_format(format_name, filename) -> None:
    stream = BytesIO()
    Image.new("RGB", (14, 13)).save(stream, format=format_name)
    image = decode_image(stream.getvalue(), filename)
    assert image.size == (14, 13)
    assert image.mode == "RGB"


@pytest.mark.parametrize(
    "name, message",
    [
        ("photo.gif", "Поддерживаются"),
        ("photo.png", "декодировать"),
    ],
)
def test_invalid(name, message) -> None:
    with pytest.raises(ImageInputError, match=message):
        decode_image(b"bad input", name)


def test_signature_and_size(monkeypatch) -> None:
    stream = BytesIO()
    Image.new("RGB", (10, 10)).save(stream, format="JPEG")
    with pytest.raises(ImageInputError, match="расширению"):
        decode_image(stream.getvalue(), "x.png")
    monkeypatch.setattr(preprocessing, "MAX_PIXELS", 50)
    with pytest.raises(ImageInputError, match="пикселей"):
        decode_image(stream.getvalue(), "x.jpg")
    monkeypatch.setattr(preprocessing, "MAX_BYTES", 1)
    with pytest.raises(ImageInputError, match="15 МБ"):
        decode_image(stream.getvalue(), "x.jpg")


def test_multiframe_tiff_rejected() -> None:
    stream = BytesIO()
    image = Image.new("RGB", (5, 5))
    image.save(stream, format="TIFF", save_all=True, append_images=[image])
    with pytest.raises(ImageInputError, match="многокадрового"):
        decode_image(stream.getvalue(), "x.tiff")
