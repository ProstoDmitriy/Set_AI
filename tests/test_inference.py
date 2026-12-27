"""Одиночный, пакетный инференс и экспорт на контролируемой модели."""

import json
from io import BytesIO

import pytest
import torch
from PIL import Image
from torch import nn

from config import CLASS_NAMES, MAX_FILES
from src import inference
from src.reports import batch_tables, excel_csv, single_json


class FixtureModel(nn.Module):
    """Преобразует вход в известные логиты для проверки индексов Softmax."""

    def __init__(self, classes: int = 10) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.arange(classes, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        return self.logits.expand(len(inputs), -1)


@pytest.fixture
def model(monkeypatch):
    fixture = FixtureModel().eval()
    monkeypatch.setattr(
        inference, "load_model", lambda: (fixture, {"id": "fixture", "sha256": "abc"})
    )


@pytest.fixture
def encoded_image() -> bytes:
    image_data = BytesIO()
    Image.new("RGB", (10, 10)).save(image_data, format="PNG")
    return image_data.getvalue()


def test_single(model) -> None:
    result = inference.classify_image(Image.new("RGB", (64, 64)), "снимок.png")
    assert result.class_id == "SeaLake"
    assert tuple(result.probabilities) == CLASS_NAMES
    assert result.top()[1][0] == "River"
    torch_scores = torch.softmax(torch.arange(10, dtype=torch.float32), dim=0)
    assert result.confidence == pytest.approx(float(torch_scores[-1]))
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert result.timestamp.endswith("+00:00")


def test_batch_and_exports(model, encoded_image) -> None:
    steps = []
    batch = inference.classify_uploads(
        [
            ("=Файл.png", encoded_image),
            ("битый.png", b"bad"),
            ("река.png", encoded_image),
        ],
        lambda done, total: steps.append((done, total)),
    )
    assert [bool(item.prediction) for item in batch] == [True, False, True]
    assert steps == [(1, 3), (2, 3), (3, 3)]
    table, distribution, summary = batch_tables(batch)
    assert summary == {"Всего": 3, "Успешно": 2, "Ошибки": 1}
    assert distribution["Снимков"].sum() == 2
    assert excel_csv(table).startswith(b"\xef\xbb\xbf")
    assert "'=Файл.png" in excel_csv(table).decode("utf-8-sig")
    assert json.loads(single_json(batch[0].prediction))["model_id"] == "fixture"


def test_batch_limit() -> None:
    with pytest.raises(ValueError, match=str(MAX_FILES)):
        inference.classify_uploads([("x", b"")] * (MAX_FILES + 1))


def test_model_wrong_output_shape() -> None:
    with pytest.raises(RuntimeError, match="Число выходов"):
        inference.predict_tensor(FixtureModel(9), torch.zeros(1, 3, 64, 64))
