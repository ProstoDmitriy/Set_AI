"""Спектральный поиск возможных активных очагов Sentinel-2 (не нейросеть)."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import ndimage

MAX_PIXELS = 4_000_000
MAX_BYTES = 64 * 1024 * 1024
METHOD = "sateco-swir-candidate-v1"
SOURCE = "https://doi.org/10.1016/j.dib.2026.113357"


@dataclass(frozen=True)
class FireResult:
    """Маска и показатели скрининга; 255 — недействительные пиксели."""

    mask: np.ndarray
    components: int
    candidate_pixels: int
    valid_pixels: int
    status: str

    def event(self, filename: str, *, synthetic: bool = False) -> dict:
        """Формирует локальное уведомление, не отправляет его автоматически."""
        return {
            "file": filename,
            "analysis_utc": datetime.now(UTC).isoformat(),
            "status": self.status,
            "method": METHOD,
            "candidate_pixels": self.candidate_pixels,
            "valid_pixels": self.valid_pixels,
            "components": self.components,
            "synthetic": synthetic,
            "confirmed_fire": False,
            "message": (
                "Возможная термическая аномалия; требуется проверка."
                if self.status == "candidate"
                else "Недостаточно данных."
                if self.status == "unknown"
                else "Признаки по выбранному правилу не найдены; пожар не исключён."
            ),
        }


def detect_fire(b12, b11, b8a, valid_mask=None) -> FireResult:
    """Ищет кандидатов по B12 и контрасту B12/B8A; значения L2A, не DN."""
    arrays = [np.asarray(a) for a in (b12, b11, b8a)]
    if not all(
        a.ndim == 2
        and a.shape == arrays[0].shape
        and np.issubdtype(a.dtype, np.number)
        and not np.iscomplexobj(a)
        for a in arrays
    ):
        raise ValueError("Три числовых двумерных канала должны совпадать по размеру.")
    if not 0 < arrays[0].size <= MAX_PIXELS:
        raise ValueError("Допустимо до 4 миллионов пикселей.")
    swir2, swir1, nir = (a.astype(np.float32, copy=False) for a in arrays)
    # Отражательная способность уже должна быть физически масштабирована.
    # Значения > 1 возможны у горячих целей; большой DN здесь недопустим.
    for a in (swir2, swir1, nir):
        if np.any(np.isfinite(a) & (np.abs(a) > 10)):
            raise ValueError(
                "Вход похож на DN/8-битный RGB. Нужны масштабированные L2A значения."
            )
    valid = np.isfinite(swir2) & np.isfinite(swir1) & np.isfinite(nir)
    valid &= (swir2 > 0) & (swir1 > 0) & (nir > 0)
    if valid_mask is not None:
        quality = np.asarray(valid_mask)
        if quality.shape != valid.shape or quality.dtype != np.bool_:
            raise ValueError("valid_mask должен быть булевой маской размера снимка.")
        valid &= quality
    # Правило из исследования Mitra et al.: сильные и слабые кандидаты.
    # Не делим на ноль: исключаем некорректные данные.
    ratio = np.divide(
        swir2,
        np.maximum(nir, 1e-6),
        out=np.zeros_like(swir2),
        where=valid,
    )
    ratio[valid & (nir <= 1e-6)] = np.inf
    high = valid & (swir2 >= 0.35) & (ratio >= 4)
    weak = valid & (swir2 >= 0.25) & (ratio >= 2)
    grown = high.copy()
    for _ in range(2):
        grown |= (
            ndimage.binary_dilation(
                grown, structure=ndimage.generate_binary_structure(2, 1)
            )
            & weak
        )
    # Адаптированный фильтр: удаляем изолированные однопиксельные кандидаты.
    # Это не точное воспроизведение rasterio.sieve из публикации.
    labels, _ = ndimage.label(grown, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= 2
    keep[0] = False
    grown = keep[labels]
    _, components = ndimage.label(grown, structure=np.ones((3, 3), dtype=bool))
    mask = np.where(valid, grown.astype(np.uint8), 255).astype(np.uint8)
    pixels = int(grown.sum())
    n_valid = int(valid.sum())
    status = "candidate" if pixels else "no_candidate" if n_valid else "unknown"
    return FireResult(mask, int(components), pixels, n_valid, status)


def load_npz(data: bytes):
    """Безопасно читает именованные массивы физического сигнала из NPZ."""
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("NPZ должен быть не более 64 МБ.")
    names = {"b12.npy", "b11.npy", "b8a.npy", "valid_mask.npy"}
    with ZipFile(BytesIO(data)) as archive:
        members = archive.infolist()
        member_names = {m.filename for m in members}
        if len(member_names) != len(members) or not member_names.issubset(names):
            raise ValueError("NPZ содержит неизвестные или повторяющиеся поля.")
        if not {"b12.npy", "b11.npy", "b8a.npy"}.issubset(member_names):
            raise ValueError("Требуются b12, b11, b8a.")
        if sum(m.file_size for m in members) > 100 * 1024 * 1024:
            raise ValueError("NPZ слишком велик после распаковки.")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        for name in ("b12", "b11", "b8a"):
            if not np.issubdtype(archive[name].dtype, np.floating):
                raise ValueError("NPZ должен содержать float-массивы L2A, не целые DN.")
        return tuple(archive[name] for name in ("b12", "b11", "b8a")) + (
            archive.get("valid_mask", None),
        )


def false_color(b12, b11, b8a) -> Image.Image:
    """Строит SWIR-композит в условных цветах, не настоящий RGB."""
    channels = [
        np.clip(np.nan_to_num(a) / limit, 0, 1)
        for a, limit in zip((b12, b11, b8a), (0.60, 0.50, 0.45), strict=True)
    ]
    return Image.fromarray((np.stack(channels, axis=-1) * 255).astype(np.uint8))


def overlay(image: Image.Image, result: FireResult) -> Image.Image:
    """Подсвечивает кандидатов красным, не изменяя исходное изображение."""
    if image.size != (result.mask.shape[1], result.mask.shape[0]):
        raise ValueError(
            "Снимок и маска должны быть на одной сетке и в одном масштабе."
        )
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    positive = result.mask == 1
    rgb[positive] = 0.35 * rgb[positive] + 0.65 * np.array([255, 25, 30])
    return Image.fromarray(rgb.astype(np.uint8))


def demo_data():
    """Искусственное поле для проверки алгоритма, не реальный пожар."""
    b12 = np.full((128, 128), 0.13, dtype=np.float32)
    b11 = np.full_like(b12, 0.17)
    b8a = np.full_like(b12, 0.35)
    b12[50:58, 60:87], b8a[50:58, 60:87] = 0.58, 0.08
    return b12, b11, b8a, None


def png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def event_bytes(result: FireResult, name: str, synthetic: bool = False) -> bytes:
    return json.dumps(
        result.event(name, synthetic=synthetic), ensure_ascii=False, indent=2
    ).encode("utf-8")


def load_geotiff(data: bytes):
    """Читает трёхканальный GeoTIFF B12/B11/B8A с одной сеткой и явным масштабом."""
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("GeoTIFF должен быть не более 64 МБ.")
    try:
        from rasterio.errors import RasterioError
        from rasterio.io import MemoryFile
    except ImportError as error:
        raise ValueError(
            "Для GeoTIFF установите rasterio; NPZ работает без неё."
        ) from error
    try:
        with MemoryFile(data) as memory, memory.open() as dataset:
            if dataset.driver != "GTiff" or dataset.count != 3:
                raise ValueError(
                    "Нужен GeoTIFF из трёх каналов B12, B11, B8A в таком порядке."
                )
            if not 0 < dataset.width * dataset.height <= MAX_PIXELS:
                raise ValueError("Допустимо до 4 миллионов пикселей.")
            if dataset.crs is None:
                raise ValueError("GeoTIFF должен содержать систему координат.")
            bands = dataset.read(masked=True)
            valid = ~np.ma.getmaskarray(bands).any(axis=0)
            converted = []
            for i, band in enumerate(bands):
                scale, offset = dataset.scales[i], dataset.offsets[i]
                if not np.isfinite(scale) or scale <= 0 or not np.isfinite(offset):
                    raise ValueError("Недопустимый масштаб канала.")
                if np.issubdtype(band.dtype, np.integer) and scale == 1 and offset == 0:
                    raise ValueError(
                        "У целочисленного GeoTIFF нет явного scale/offset; подготовьте L2A."
                    )
                converted.append(
                    band.astype(np.float32).filled(np.nan) * scale + offset
                )
            valid &= np.all(np.isfinite(converted), axis=0)
            return (*converted, valid), dataset.transform, dataset.crs
    except RasterioError as error:
        raise ValueError("Не удалось прочитать GeoTIFF.") from error


def georeference(result: FireResult, transform, crs) -> list:
    """Возвращает центроиды подозрительных областей WGS84, не точные границы пламени."""
    from rasterio.warp import transform as project

    labels, count = ndimage.label(
        result.mask == 1, structure=np.ones((3, 3), dtype=bool)
    )
    if not count:
        return []
    centers = ndimage.center_of_mass(
        result.mask == 1, labels, list(range(1, count + 1))
    )
    # Преобразуем центры пикселей, а не их верхние левые углы.
    points = [transform * (col + 0.5, row + 0.5) for row, col in centers]
    lon, lat = project(
        crs, "EPSG:4326", [xy[0] for xy in points], [xy[1] for xy in points]
    )
    return [
        {"latitude": round(y, 6), "longitude": round(x, 6)}
        for x, y in zip(lon, lat, strict=True)
        if np.isfinite(x) and np.isfinite(y)
    ]
