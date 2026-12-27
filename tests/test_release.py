"""Проверка комплекта с обученными весами на реальных файлах."""

import json

import pandas as pd
import pytest

from config import ASSETS, CLASS_NAMES, RESULTS, WEIGHTS
from src.inference import classify_images
from src.model import load_model
from src.preprocessing import decode_image

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="Нужен комплект с весами")


def test_ten_classes_from_jpeg():
    samples = json.loads((ASSETS / "demo.json").read_text(encoding="utf-8"))
    model, passport = load_model(device="cpu")
    assert passport == json.loads((RESULTS / "model_passport.json").read_text())
    assert not model.training
    photos = [ASSETS / samples[cls] for cls in CLASS_NAMES]
    predictions = classify_images(
        [(p.name, decode_image(p.read_bytes(), p.name)) for p in photos],
        model,
        passport,
    )
    assert len(predictions) == 10
    for p in predictions:
        assert sum(p.probabilities.values()) == pytest.approx(1, abs=1e-5)
        assert tuple(p.probabilities) == CLASS_NAMES
        assert p.class_id == p.top(1)[0][0]


def test_results_match_weights():
    info = json.loads(WEIGHTS.with_suffix(".json").read_text())
    for name in ("full", "quick"):
        metadata = json.loads((RESULTS / name / "metrics.json").read_text())
        assert metadata["model_sha256"] == info["sha256"]
    report = json.loads((RESULTS / "backbone.json").read_text())
    assert report["model_sha256"] == info["sha256"]
    assert report["equal_frozen_tensors"] > 0
    assert report["layer4_changed"] and report["outputs"] == 10


def test_reload_from_disk():
    samples = pd.read_csv(RESULTS / "full/predictions.csv").set_index("filename")
    image_files = sorted((ASSETS / "demo").glob("*.jpg"))
    images = [(p.name, decode_image(p.read_bytes(), p.name)) for p in image_files]
    model, info = load_model(device="cpu")
    batch = classify_images(images, model, info)
    from src.model import _load

    _load.cache_clear()
    reloaded, new_info = load_model(device="cpu")
    assert model is not reloaded
    repeated = classify_images(images, reloaded, new_info)
    for old, new in zip(batch, repeated, strict=True):
        assert old.probabilities == new.probabilities
        if new.filename in samples.index:
            assert new.class_id == samples.loc[new.filename, "predicted"]
