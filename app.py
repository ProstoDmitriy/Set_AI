"""Русскоязычный интерфейс SatEco AI на Streamlit."""

import base64
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from textwrap import dedent
from typing import TypeVar

import altair as alt
import pandas as pd
import streamlit as st

from config import (
    ASSETS,
    CLASS_NAMES,
    CLASSES,
    FORMATS,
    LOW_CONFIDENCE,
    MAX_FILES,
    RESULTS,
)
from src.evaluation import read_metrics
from src.inference import Prediction, classify_image, classify_uploads
from src.model import ModelUnavailable
from src.preprocessing import decode_image
from src.reports import batch_tables, excel_csv, single_json

T = TypeVar("T")

PAGES = {
    "home": ("Главная", "space_dashboard"),
    "single": ("Анализ снимка", "satellite_alt"),
    "batch": ("Пакетный анализ", "stacks"),
    "fire": ("Пожарный мониторинг", "local_fire_department"),
    "quality": ("Качество модели", "monitoring"),
    "classes": ("Справочник классов", "grid_view"),
    "about": ("О проекте", "info"),
}
LIMITS = (
    "Модель обучена на RGB-фрагментах Sentinel-2 размером 64 × 64 пикселя "
    "с исходным разрешением 10 м на пиксель. Другой масштаб, сенсор, облачность, "
    "спектральные каналы и смешанный покров могут изменить результат."
)


@st.cache_data(show_spinner=False)
def data_uri(path: Path, media_type: str) -> str:
    """Кодирует локальный статический ресурс для работы без внешних запросов."""
    return f"data:{media_type};base64," + base64.b64encode(path.read_bytes()).decode(
        "ascii"
    )


def navigate(section: str) -> None:
    """Переключает экран и сохраняет его в ссылке."""
    if section == "home":
        st.query_params.pop("section", None)
    else:
        st.query_params["section"] = section


def setup(section: str) -> None:
    """Добавляет оформление, общую шапку и доступную с клавиатуры навигацию."""
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    css = css.replace("FONT_DATA", data_uri(ASSETS / "Manrope.ttf", "font/ttf"))
    css = css.replace("HERO_DATA", data_uri(ASSETS / "hero.jpg", "image/jpeg"))
    st.html(f"<style>{css}</style>")
    logo = data_uri(ASSETS / "logo.svg", "image/svg+xml")
    with st.sidebar:
        st.html(
            dedent(f"""
            <div class="brand"><img src="{logo}" alt="">
              <div><strong>SatEco <span>AI</span></strong>
              <small>Геоаналитика</small></div>
            </div>
            <div class="nav-label">РАЗДЕЛЫ</div>
        """)
        )
        for key, (label, icon) in PAGES.items():
            st.button(
                label,
                key=f"nav_{key}",
                icon=f":material/{icon}:",
                width="stretch",
                type="primary" if section == key else "secondary",
                on_click=navigate,
                args=(key,),
            )
        st.html("""
            <div class="side-note"><strong>НИЯУ МИФИ</strong>
            <small>Проектная практика · Игнатов Д. А.</small></div>
        """)
    st.html("""
        <div class="topbar"><small>ЭКОЛОГИЧЕСКИЙ МОНИТОРИНГ</small>
        <div class="top-right"><span class="signal"></span>
        Sentinel-2 · EuroSAT RGB</div></div>
    """)


def heading(title: str, description: str) -> None:
    """Отображает заголовок и назначение активного экрана."""
    st.html(f'<div class="page-lead"><h1>{title}</h1><p>{description}</p></div>')


def home() -> None:
    """Показывает основное назначение, измеренные метрики и ссылки на разделы."""
    with st.container(key="hero"):
        st.html("""
          <div class="hero-copy">
            <span class="hero-tag"><span class="signal"></span>SATECO AI</span>
            <h1>Классификация<br>спутниковых <span>снимков</span></h1>
            <p>Определяйте тип земной поверхности на снимках Sentinel‑2
            с помощью ResNet‑18, обученной на EuroSAT RGB.</p>
          </div>
        """)
        st.button(
            "Начать анализ",
            type="primary",
            icon=":material/arrow_forward:",
            icon_position="right",
            on_click=navigate,
            args=("single",),
        )
        st.html('<span class="hero-source">ДЕЛЬТА РЕЙНА И МААСА · NASA GIBS</span>')

    st.button(
        "Проверить возможные очаги пожаров",
        icon=":material/local_fire_department:",
        on_click=navigate,
        args=("fire",),
    )

    stats = read_metrics()
    st.html(
        '<div class="section-head"><h2>Качество модели</h2>'
        "<span>Пространственная выборка EuroSATSpatial</span></div>"
    )
    if stats:
        cards = (
            (
                f"{stats['accuracy']:.1%}".replace(".", ","),
                "Accuracy",
                "Доля верных ответов",
            ),
            (
                f"{stats['f1_macro']:.1%}".replace(".", ","),
                "Macro F1",
                "Среднее F1 по классам",
            ),
            (str(len(CLASS_NAMES)), "Классов поверхности", "От посевов до водоёмов"),
            (
                f"{stats['samples']:,}".replace(",", " "),
                "Тестовых снимков",
                "Отдельная часть EuroSAT",
            ),
        )
        tiles = "".join(
            f'<div class="home-metric"><b>{value}</b>'
            f"<small>{label}</small><span>{description}</span></div>"
            for value, label, description in cards
        )
        st.html(f'<div class="score-grid">{tiles}</div>')
    else:
        st.info("Результаты полной оценки пока недоступны.")

    st.html('<div class="section-head"><h2>Возможности</h2></div>')
    features = (
        (
            "single",
            "◈",
            "Одиночный анализ",
            "Класс снимка и вероятности десяти категорий.",
        ),
        ("batch", "▤", "Пакетный анализ", "До двадцати снимков за запуск и отчёт CSV."),
        (
            "quality",
            "▥",
            "Аналитика качества",
            "Матрицы ошибок, метрики и реальные примеры.",
        ),
    )
    for column, (key, icon, label, description) in zip(
        st.columns(3), features, strict=True
    ):
        with column, st.container(key=f"action_{key}"):
            st.html(
                f'<div class="feature">'
                f'<span class="feature-icon">{icon}</span><div><strong>{label}</strong>'
                f"<small>{description}</small></div></div>"
            )
            st.button(
                "Открыть",
                key=f"action_link_{key}",
                type="tertiary",
                icon=":material/arrow_forward:",
                icon_position="right",
                on_click=navigate,
                args=(key,),
            )


@st.cache_data(show_spinner=False)
def demo_index() -> dict[str, str]:
    """Возвращает локальный индекс исходных снимков EuroSAT."""
    index = ASSETS / "demo.json"
    if not index.is_file():
        return {}
    return {
        key: value
        for key, value in json.loads(index.read_text(encoding="utf-8")).items()
        if (ASSETS / value).is_file()
    }


def safe_analysis(function: Callable[..., T], *args: object) -> T | None:
    """Показывает ожидаемые ошибки пользователю и возвращает результат анализа."""
    try:
        return function(*args)
    except (ModelUnavailable, ValueError) as error:
        st.error(str(error))
    except RuntimeError:
        st.error("Вычисление прервано. Проверьте доступную память и повторите анализ.")
    return None


def show_prediction(result: Prediction) -> None:
    """Показывает прогноз, три лидирующих класса и отчёт."""
    st.subheader(result.class_name)
    st.caption(f"{result.class_id} · {result.model_id}")
    first, second = st.columns(2)
    first.metric("Вероятность Softmax", f"{result.confidence:.1%}".replace(".", ","))
    second.metric("Обработка", f"{result.elapsed_ms:.1f} мс".replace(".", ","))
    if result.confidence < LOW_CONFIDENCE:
        st.warning(
            f"Низкая уверенность модели. "
            f"Максимальная вероятность ниже {LOW_CONFIDENCE:.0%}."
        )
    st.caption(
        "Softmax показывает относительное предпочтение модели. "
        "Это некалиброванная оценка."
    )
    st.markdown("**Три наиболее вероятных класса**")
    top = pd.DataFrame(
        [{"Класс": CLASSES[key][0], "Вероятность": p} for key, p in result.top()]
    )
    st.dataframe(
        top,
        hide_index=True,
        column_config={"Вероятность": st.column_config.NumberColumn(format="percent")},
    )
    st.markdown("**Вероятности всех классов**")
    scores = pd.DataFrame(
        [
            {"Категория": CLASSES[key][0], "Код": key, "Вероятность": score}
            for key, score in result.top(len(CLASS_NAMES))
        ]
    )
    probabilities_chart = alt.Chart(scores).mark_bar(color="#79f5c2", cornerRadiusEnd=3)
    probabilities_chart = probabilities_chart.encode(
        x=alt.X(
            "Вероятность:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")
        ),
        y=alt.Y("Категория:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
        tooltip=["Категория:N", "Код:N", alt.Tooltip("Вероятность:Q", format=".2%")],
    ).properties(height=285)
    st.altair_chart(probabilities_chart)
    st.download_button(
        "Скачать отчёт JSON",
        single_json(result),
        "sateco-analysis.json",
        "application/json",
        on_click="ignore",
        icon=":material/download:",
    )


def single() -> None:
    """Принимает один снимок или пример, запускает локальное предсказание."""
    heading(
        "Анализ спутникового снимка",
        "Загрузите RGB-фрагмент или выберите пример из EuroSAT.",
    )
    left, right = st.columns((1, 1.15), gap="large")
    with left:
        source = st.radio(
            "Источник изображения",
            ("Загрузить файл", "Пример EuroSAT"),
            horizontal=True,
        )
        if source == "Загрузить файл":
            uploaded = st.file_uploader("Спутниковый снимок", type=list(FORMATS))
            if not uploaded:
                st.caption("PNG, JPG, JPEG, TIFF или WEBP · до 15 МБ и 12 Мп.")
                return
            name, payload = uploaded.name, uploaded.getvalue()
        else:
            index = demo_index()
            if not index:
                st.info("Локальные примеры EuroSAT недоступны.")
                return
            name = st.selectbox(
                "Известный класс примера",
                list(index),
                format_func=lambda key: CLASSES[key][0],
            )
            path = ASSETS / index[name]
            name, payload = path.name, path.read_bytes()
        image = safe_analysis(decode_image, payload, name)
        if image is None:
            return
        identity = (source, name, hashlib.sha256(payload).hexdigest())
        with st.container(key="preview_image"):
            st.image(
                image,
                width=320,
                caption=f"{name} · {image.width} × {image.height} пикселей",
            )
        if st.button(
            "Классифицировать снимок", type="primary", icon=":material/play_arrow:"
        ):
            with st.spinner("Модель обрабатывает снимок…", show_time=True):
                result = safe_analysis(classify_image, image, name)
            st.session_state["single_result"] = (identity, result)
        st.caption(LIMITS)
    with right:
        stored = st.session_state.get("single_result")
        if stored and stored[0] == identity and stored[1]:
            show_prediction(stored[1])


def batch() -> None:
    """Обрабатывает группу снимков и показывает фильтруемые результаты и CSV."""
    heading(
        "Пакетный анализ", f"Классифицируйте до {MAX_FILES} снимков за один запуск."
    )
    uploaded = st.file_uploader(
        "Спутниковые снимки",
        type=list(FORMATS),
        accept_multiple_files=True,
        key="batch_files",
    )
    if not uploaded:
        return
    if len(uploaded) > MAX_FILES:
        st.error(f"Выбрано {len(uploaded)} файлов. Допустимый максимум — {MAX_FILES}.")
        return
    signature = tuple(item.file_id for item in uploaded)
    if st.button(
        "Запустить пакетный анализ", type="primary", icon=":material/play_arrow:"
    ):
        indicator = st.progress(0.0, text="Подготовка изображений…")

        def progress(done: int, total: int) -> None:
            indicator.progress(done / total, text=f"Обработано {done} из {total}")

        outcomes = safe_analysis(
            classify_uploads,
            [(item.name, item.getvalue()) for item in uploaded],
            progress,
        )
        if outcomes is None:
            indicator.empty()
        st.session_state["batch_result"] = (signature, outcomes)
    stored = st.session_state.get("batch_result")
    if not stored or stored[0] != signature or stored[1] is None:
        return
    table, distribution, summary = batch_tables(stored[1])
    for column, (label, count) in zip(st.columns(3), summary.items(), strict=True):
        column.metric(label, count)
    status, chosen_class, sort_by = st.columns(3)
    status_value = status.selectbox("Статус", ("Все", "Готово", "Ошибка"))
    class_values = [
        "Все",
        *sorted(table.get("Класс", pd.Series(dtype=str)).dropna().unique()),
    ]
    class_value = chosen_class.selectbox("Класс", class_values)
    sorting = sort_by.selectbox(
        "Сортировка", ("Файл", "Вероятность") if summary["Успешно"] else ("Файл",)
    )
    display = table if status_value == "Все" else table[table["Статус"] == status_value]
    if class_value != "Все":
        display = display[display["Класс"] == class_value]
    visible = ["Файл", "Класс", "Статус", "Вероятность", "Время, мс", "Сообщение"]
    st.dataframe(
        display.sort_values(sorting, ascending=sorting != "Вероятность"),
        column_order=[name for name in visible if name in table],
        hide_index=True,
        column_config={"Вероятность": st.column_config.NumberColumn(format="percent")},
    )
    st.download_button(
        "Скачать полный CSV",
        excel_csv(table),
        "sateco-batch.csv",
        "text/csv",
        on_click="ignore",
        icon=":material/download:",
    )
    if summary["Успешно"]:
        st.subheader("Распределение по классам")
        st.bar_chart(
            distribution, x="Класс", y="Снимков", horizontal=True, color="#79f5c2"
        )
    summary_table = pd.concat(
        [
            pd.DataFrame(
                [{"Категория": key, "Снимков": value} for key, value in summary.items()]
            ),
            distribution.rename(columns={"Класс": "Категория"})[
                ["Категория", "Снимков"]
            ],
        ],
        ignore_index=True,
    )
    with st.expander("Сводная таблица"):
        st.dataframe(summary_table, hide_index=True)
        st.download_button(
            "Скачать сводку CSV",
            excel_csv(summary_table),
            "sateco-summary.csv",
            "text/csv",
            on_click="ignore",
        )


def chart(path: Path, description: str) -> None:
    """Показывает сохранённый график или статус конкретного файла."""
    if path.is_file():
        st.image(path, caption=description)
    else:
        st.info(f"График пока недоступен. {description}")


def quality() -> None:
    """Отображает сохранённые результаты полной или быстрой оценки."""
    heading(
        "Качество модели",
        "Оценка на тестовой части EuroSATSpatial с разделением по долготе.",
    )
    modes = {"Полная оценка": "full", "Быстрая оценка": "quick"}
    mode = modes[st.radio("Режим оценки", list(modes), horizontal=True)]
    stats = read_metrics(mode)
    if stats is None:
        st.info(
            "Фактические результаты для выбранного режима недоступны. "
            f"Запустите `python -m src.evaluation --mode {mode}`."
        )
        return
    indicators = (
        ("Accuracy", "accuracy"),
        ("Precision Macro", "precision_macro"),
        ("Recall Macro", "recall_macro"),
        ("F1 Macro", "f1_macro"),
    )
    for column, (name, field) in zip(st.columns(4), indicators, strict=True):
        column.metric(name, f"{stats[field]:.2%}".replace(".", ","))
    st.caption(
        f"Снимков: {stats['samples']} · верно: {stats['correct']} · "
        f"ошибок: {stats['incorrect']} · "
        f"среднее время инференса: {stats['mean_inference_ms']:.2f} мс/снимок "
        f"({stats['device']})"
    )
    directory = RESULTS / mode
    matrices, measures, examples = st.tabs(
        ("Матрицы ошибок", "Метрики по классам", "Примеры")
    )
    with matrices:
        left, right = st.columns(2)
        with left:
            chart(directory / "confusion.png", "Количество предсказаний")
        with right:
            chart(
                directory / "confusion_normalized.png", "Проценты по истинному классу"
            )
    with measures:
        if (directory / "per_class.csv").is_file():
            table = pd.read_csv(directory / "per_class.csv").rename(
                columns={"class": "Класс", "support": "Снимков"},
            )
            st.dataframe(
                table,
                hide_index=True,
                column_config={
                    key: st.column_config.NumberColumn(format="%.3f")
                    for key in ("precision", "recall", "f1")
                },
            )
        else:
            st.info("Таблица метрик по классам отсутствует.")
        chart(directory / "metric_comparison.png", "Макро- и взвешенные показатели")
        chart(directory / "f1_by_class.png", "F1 по каждому классу")
        chart(
            directory / "confidence.png", "Уверенность для верных и ошибочных прогнозов"
        )
    with examples:
        chart(
            directory / "examples_errors.png",
            "Истинная категория → предсказанная категория",
        )
        chart(directory / "examples_correct.png", "Примеры правильных прогнозов")
    st.caption(LIMITS)


def classes() -> None:
    """Открывает справочник из десяти типов поверхности с примерами EuroSAT."""
    heading(
        "Справочник классов",
        "Описание каждого типа поверхности и возможное применение.",
    )
    index = demo_index()
    for start in range(0, len(CLASS_NAMES), 2):
        pair = CLASS_NAMES[start : start + 2]
        for column, name in zip(st.columns(len(pair)), pair, strict=True):
            title, description, application = CLASSES[name]
            with column, st.container(border=True):
                st.subheader(title)
                st.caption(name)
                if name in index:
                    st.image(ASSETS / index[name], width=128, caption="EuroSAT RGB")
                st.write(description)
                st.caption(application)


def about() -> None:
    """Описывает проект, его источники и ограничения."""
    heading("О проекте SatEco AI", "Проектная практика магистратуры НИЯУ МИФИ.")
    package = os.environ.get("SATECO_PACKAGE")
    if package and Path(package).is_file():
        st.download_button(
            "Скачать ZIP для аудита",
            data=Path(package).read_bytes,
            file_name="SatEco_AI.zip",
            mime="application/zip",
            icon=":material/download:",
            type="primary",
            on_click="ignore",
        )
    st.markdown("""
**Автор** — Игнатов Д. А.  
**Организация** — Национальный исследовательский ядерный университет «МИФИ».

### Цель
Автоматически определять тип земной поверхности по RGB-снимкам Sentinel‑2
и искать признаки активного горения по B12, B11 и B8A отдельным пороговым методом.

### Принцип работы
Приложение проверяет файл, преобразует изображение в RGB, приводит его
к 64 × 64 пикселям и нормализует каналы. ResNet‑18 выдаёт десять логитов,
из которых Softmax рассчитывает вероятности. Модель адаптирована к EuroSAT
с исходной инициализацией ImageNet.

### Технологии
Python, PyTorch, Torchvision, Streamlit, Pillow, Scikit-learn, NumPy, Pandas,
Matplotlib, Seaborn, Jupyter, Pytest и Git. Списки разбиения получены
из Hugging Face Hub.

### Источники
[EuroSAT RGB и статья авторов](https://github.com/phelber/EuroSAT) ·
[Архив Zenodo](https://zenodo.org/records/7711810) ·
[EuroSATSpatial][torchgeo] · [ResNet-18][torchvision] ·
[Фоновый снимок NASA GIBS](https://earthdata.nasa.gov/data/projects/gibs)

[torchgeo]: https://torchgeo.readthedocs.io/en/stable/api/datasets.html#torchgeo.datasets.EuroSATSpatial
[torchvision]: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

### Ограничения и развитие
""")
    st.write(LIMITS)
    st.write(
        "Развитие проекта включает проверку на другом регионе и периоде, "
        "калибровку вероятностей "
        "и оценку пожарных предупреждений на новых событиях. "
        "Снимки обрабатываются на сервере приложения."
    )


def fire_monitor() -> None:
    """Показывает независимый спектральный анализ и локальное уведомление."""
    from io import BytesIO
    from zipfile import BadZipFile

    import numpy as np

    from src.alerts import analyze
    from src.fire import demo_data, png_bytes

    heading("Пожарный мониторинг", "Спектральный анализ Sentinel-2 L2A · 20 м")
    st.caption(
        "Экспериментальный скрининг. Проверьте сигнал независимо. "
        "Снимки из архива не отражают текущую обстановку."
    )
    source = st.radio(
        "Источник",
        ["Архив Sentinel-2", "Мультиспектральный файл", "Учебная симуляция"],
        horizontal=True,
    )
    if source == "Архив Sentinel-2":
        base = ASSETS / "fire"
        index = json.loads((base / "index.json").read_text(encoding="utf-8"))
        kind = st.selectbox(
            "Наблюдение",
            list(index),
            format_func=lambda key: (
                f"{index[key]['fire']} · {index[key]['date']} · {index[key]['name'][-4:]}"
            ),
        )
        name = index[kind]["name"] + ".npz"
        raw = (base / name).read_bytes()
        origin = "archive"
        st.caption(
            "Калифорния. Данные Mitra и соавторов, CC BY 4.0. Каналы восстановлены из 8-битного SWIR-композита."
        )
    elif source == "Учебная симуляция":
        a, b, c, _ = demo_data()
        buf = BytesIO()
        np.savez_compressed(buf, b12=a, b11=b, b8a=c)
        raw, name, origin = buf.getvalue(), "simulation.npz", "simulation"
    else:
        st.markdown(
            "Нужны совмещённые каналы **B12, B11, B8A**. Загрузите NPZ с массивами "
            "b12, b11, b8a в физических единицах или GeoTIFF с каналами в этом порядке. "
            "Проверьте масштаб и маску облачности. Обычные фотографии не подходят."
        )
        uploaded = st.file_uploader(
            "NPZ или GeoTIFF", type=["npz", "tif", "tiff"], key="fire_file"
        )
        if uploaded is None:
            return
        name, raw, origin = uploaded.name, uploaded.getvalue(), "upload"
    try:
        event, image, marked, result = analyze(name, raw, origin)
    except (ValueError, EOFError, OSError, BadZipFile) as error:
        st.error(str(error))
        return
    if event["alert"]:
        st.error(event["message"], icon=":material/local_fire_department:")
    elif result.status == "unknown":
        st.warning(event["message"])
    else:
        st.info(event["message"])
    if origin == "archive":
        reference = "есть признаки" if kind in {"tp", "fn"} else "признаков нет"
        st.write(f"Разметка аналитика — {reference}.")
    if 0 < event["valid_fraction"] < 0.9:
        st.warning(
            f"Пригодно только {event['valid_fraction']:.1%} пикселей. Проверьте покрытие."
        )
    # Повторный рендер страницы не должен создавать ещё одну тревогу.
    journal = st.session_state.setdefault("alert_history", {})
    if event["alert"]:
        key = origin + hashlib.sha256(raw).hexdigest()
        journal.setdefault(key, event)
        event = journal[key]
    with st.expander(f"Предупреждения в этой сессии · {len(journal)}"):
        if journal:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            k: item[k]
                            for k in (
                                "analysis_utc",
                                "origin",
                                "file",
                                "candidate_pixels",
                            )
                        }
                        for item in journal.values()
                    ]
                )
            )
            st.download_button(
                "Скачать журнал JSON",
                json.dumps(list(journal.values()), ensure_ascii=False, indent=2),
                "warnings.json",
                "application/json",
            )
            if st.button("Очистить журнал этой сессии"):
                journal.clear()
                st.info("Журнал очищен. Новый анализ снова запишет предупреждение.")
        else:
            st.caption("Предупреждений пока нет.")
    a, b, c = st.columns(3)
    a.metric("Подозрительные пиксели", result.candidate_pixels)
    b.metric("Связные области", result.components)
    c.metric("Пригодные пиксели", result.valid_pixels)
    a, b = st.columns(2)
    a.image(image, caption="SWIR-композит в условных цветах", use_container_width=True)
    b.image(marked, caption="Красный — возможный очаг", use_container_width=True)
    if "candidate_centers_wgs84" in event:
        st.write("Приблизительные центры областей (WGS84):")
        st.dataframe(event["candidate_centers_wgs84"])
    st.download_button(
        "Скачать снимок с маской", png_bytes(marked), "fire_overlay.png", "image/png"
    )
    st.download_button(
        "Скачать событие для передачи по сети",
        json.dumps(event, ensure_ascii=False, indent=2),
        "fire_event.json",
        "application/json",
    )
    st.caption(
        "Предупреждения видны только в текущей сессии. Отправки за её пределы нет."
    )
    with st.expander("Как проверяли предупреждения"):
        st.image(str(RESULTS / "fire" / "scores.png"), use_container_width=True)
        st.image(str(RESULTS / "fire" / "examples.png"), use_container_width=True)
        st.caption(
            "Сравнение с ручной разметкой фрагментов четырёх пожаров, без полевой проверки."
        )
    st.markdown(
        "[Методические основы](https://doi.org/10.1016/j.dib.2026.113357) · [Независимая сверка с NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/)"
    )


def main() -> None:
    """Запускает один из семи разделов приложения."""
    st.set_page_config(
        page_title="SatEco AI",
        page_icon=str(ASSETS / "logo.svg"),
        layout="wide",
        initial_sidebar_state="auto",
    )
    section = st.query_params.get("section", "home")
    if section not in PAGES:
        section = "home"
    setup(section)
    pages = {
        "home": home,
        "single": single,
        "batch": batch,
        "fire": fire_monitor,
        "quality": quality,
        "classes": classes,
        "about": about,
    }
    pages[section]()
    st.html('<div class="sat-foot">SatEco AI · Проектная практика НИЯУ МИФИ</div>')


if __name__ == "__main__":
    main()
