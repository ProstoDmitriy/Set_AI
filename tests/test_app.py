"""Автоматическая проверка запуска и основных экранов Streamlit."""

import pytest
from streamlit.testing.v1 import AppTest

from config import ROOT
from src import evaluation


@pytest.mark.parametrize(
    "page, title",
    [
        ("home", "Классификация"),
        ("single", "Анализ спутникового снимка"),
        ("batch", "Пакетный анализ"),
        ("fire", "Пожарный мониторинг"),
        ("quality", "Качество модели"),
        ("classes", "Справочник классов"),
        ("about", "О проекте SatEco AI"),
    ],
)
def test_pages(page, title) -> None:
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20)
    app.query_params["section"] = page
    app.run()
    assert not app.exception
    assert any(title in element.proto.body for element in app.get("html"))


def test_missing_assessment(monkeypatch) -> None:
    monkeypatch.setattr(evaluation, "read_metrics", lambda *args: None)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20)
    app.query_params["section"] = "quality"
    app.run()
    assert not app.exception
    assert "Фактические результаты" in app.info[0].value


def test_warning_history():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30)
    app.query_params["section"] = "fire"
    app.run()
    assert not app.exception and app.error and "Возможное" in app.error[0].value
    app.run()
    assert len(app.session_state["alert_history"]) == 1
    app.selectbox[0].select("tn").run()
    assert not app.exception and not app.error
    assert len(app.session_state["alert_history"]) == 1


def test_real_inference_in_app():
    from config import WEIGHTS

    if not WEIGHTS.is_file():
        pytest.skip("Нужен файл весов")
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30)
    app.query_params["section"] = "single"
    app.run()
    radio = next(x for x in app.radio if "Пример EuroSAT" in x.options)
    radio.set_value("Пример EuroSAT").run()
    next(x for x in app.button if "Классифицировать" in x.label).click().run()
    assert not app.exception and not app.error
    assert any("Softmax" in m.label for m in app.metric)
