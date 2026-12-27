"""Интеграционные проверки предупреждений, форматов и отчётов."""

import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from config import ASSETS, RESULTS
from src.alerts import analyze, scan
from src.fire import demo_data
from src.fire_eval import binary_stats, summarize


def packed(a, b, c):
    buf = BytesIO()
    np.savez_compressed(buf, b12=a, b11=b, b8a=c)
    return buf.getvalue()


def test_alert_scan(tmp_path):
    a, b, c, _ = demo_data()
    folder = tmp_path / "events"
    warning = packed(a, b, c)
    (tmp_path / "one.npz").write_bytes(warning)
    (tmp_path / "two.npz").write_bytes(warning)
    (tmp_path / "bad.npz").write_bytes(b"bad")
    (tmp_path / "empty.npz").write_bytes(packed(a, b, c * 0))
    (tmp_path / "ordinary.npz").write_bytes(packed(b, b, b))
    first = scan(tmp_path, folder)
    assert first == scan(tmp_path, folder)
    assert {e["status"] for e in first} == {
        "error",
        "candidate",
        "unknown",
        "no_candidate",
    }
    assert len(list(folder.rglob("event.json"))) == 3
    alerts = json.loads((folder / "warnings.json").read_text())
    assert len(alerts) == 1 and alerts[0]["alert"]
    assert not alerts[0]["confirmed_fire"]


def test_reject_photo():
    with pytest.raises(ValueError):
        analyze("photo.jpg", b"no SWIR")


def test_geotiff():
    transform = from_origin(10, 52, 0.0002, 0.0002)
    a, b, c, _ = demo_data()
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=128,
            height=128,
            count=3,
            dtype="uint16",
            transform=transform,
            crs="EPSG:4326",
        ) as writer:
            writer.scales = (0.0001,) * 3
            writer.write(np.rint(np.stack([a, b, c]) * 10000).astype("uint16"))
        event, _, _, result = analyze("hot.tif", memory.read())
    assert event["alert"] and result.candidate_pixels == 216
    assert event["candidate_centers_wgs84"] == [
        {"longitude": 10.0147, "latitude": 51.9892}
    ]


def test_fire_metrics():
    report = binary_stats([1, 0, 0, 1, 1], [1, 1, 0, 0, 0])
    assert report["precision"] == 0.5
    assert report["recall"] == 1 / 3
    assert report["f1"] == 0.4
    assert report["tn"] == report["fp"] == report["tp"] == 1
    assert report["fn"] == 2


def test_manual_evaluation():
    frame = pd.read_csv(RESULTS / "fire/predictions.csv")
    assert frame.file.is_unique and len(frame) == 233
    assert summarize(frame) == json.loads((RESULTS / "fire/metrics.json").read_text())
    assert (frame.status.eq("candidate") == (frame.candidate_pixels >= 2)).all()


def test_archived_observations():
    frame = pd.read_csv(RESULTS / "fire/predictions.csv").set_index("file")
    for path in (ASSETS / "fire").glob("*.npz"):
        row = frame.loc[path.stem + ".png"]
        event, _, _, result = analyze(path.name, path.read_bytes(), "archive")
        assert (
            result.status == row.status
            and result.candidate_pixels == row.candidate_pixels
        )
        assert event["origin"] == "archive" and not event["synthetic"]
    assert len(list((ASSETS / "fire").glob("*.npz"))) >= 2
