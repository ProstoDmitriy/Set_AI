"""Проверка конфигурации, порядка классов и формата локальных весов."""

import json

import pytest
import torch

from config import CLASS_NAMES, CLASSES, IMAGE_SIZE, SEED
from src.model import (
    ModelUnavailable,
    load_model,
    make_model,
    save_model,
    select_device,
)

EXPECTED = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)


def test_config() -> None:
    assert CLASS_NAMES == EXPECTED == tuple(sorted(CLASSES))
    assert IMAGE_SIZE == 64
    assert SEED == 42


def test_auto_device(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device().type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device().type == "cuda"


def test_model_roundtrip(tmp_path) -> None:
    path = tmp_path / "test.safetensors"
    save_model(make_model(), path, {"id": "test"})
    model, info = load_model(path, "cpu")
    assert model is load_model(path, "cpu")[0]
    assert info["classes"] == list(EXPECTED)
    assert not model.training
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 10)


def test_missing_weights(tmp_path) -> None:
    with pytest.raises(ModelUnavailable, match="отсутствуют"):
        load_model(tmp_path / "missing.safetensors", "cpu")


@pytest.mark.parametrize("mode", ["wrong_checksum", "wrong_labels"])
def test_rejects_inconsistent_model(tmp_path, mode) -> None:
    path = tmp_path / "test.safetensors"
    passport = save_model(make_model(), path, {"id": "test"})
    if mode == "wrong_checksum":
        passport["sha256"] = "0" * 64
    else:
        passport["classes"].reverse()
    path.with_suffix(".json").write_text(json.dumps(passport), encoding="utf-8")
    with pytest.raises(ModelUnavailable):
        load_model(path, "cpu")
