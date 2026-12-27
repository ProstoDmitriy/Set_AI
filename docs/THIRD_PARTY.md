# Источники и лицензии

| Компонент | Происхождение и условия |
| --- | --- |
| EuroSAT RGB и изображения в примерах | Patrick Helber, Benjamin Bischke, Andreas Dengel, Damian Borth. Запись Zenodo указывает MIT. Уведомление сохранено рядом с изображениями. [Запись](https://zenodo.org/records/7711810) · [Лицензия](../assets/EUROSAT-LICENSE.txt) · [Статья](https://arxiv.org/abs/1709.00029) |
| EuroSATSpatial | TorchGeo, разделение по долготе. В коде закреплена ревизия списка и контрольные суммы. Карточка набора указывает MIT. [Данные](https://huggingface.co/datasets/torchgeo/eurosat) · [TorchGeo](https://github.com/torchgeo/torchgeo) |
| Архитектура ResNet и Torchvision | Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. Реализация Torchvision — BSD‑3‑Clause. [Статья](https://arxiv.org/abs/1512.03385) · [Лицензия реализации](https://github.com/pytorch/vision/blob/v0.22.1/LICENSE) |
| Начальные веса ResNet-18 ImageNet-1K V1 | Официальный файл PyTorch закреплён SHA‑256 и загружается при обучении. Условия для весов могут зависеть от исходного датасета. Лицензию кода Torchvision нельзя автоматически переносить на веса. [Модель](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Условия предварительных моделей](https://github.com/pytorch/vision#pre-trained-model-license) · [ImageNet](https://www.image-net.org/download.php) |
| Фон главной | Снимок района Нидерландов, NASA GIBS, VIIRS Suomi NPP Corrected Reflectance True Color, 11 мая 2024. Использован с атрибуцией NASA Earthdata. [NASA GIBS](https://earthdata.nasa.gov/data/projects/gibs) · [Правила NASA](https://www.nasa.gov/nasa-brand-center/images-and-media/) |
| Шрифт Manrope | Google Fonts, SIL Open Font License 1.1. Лицензия включена. [Исходный шрифт](https://github.com/google/fonts/tree/main/ofl/manrope) · [Лицензия](../assets/MANROPE-LICENSE.txt) |

## Библиотеки

- BSD‑3‑Clause используют PyTorch, Torchvision, NumPy, pandas и Scikit-learn. [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [Torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) · [NumPy](https://numpy.org/doc/stable/license.html) · [pandas](https://github.com/pandas-dev/pandas/blob/main/LICENSE) · [Scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING)
- Streamlit и Safetensors используют Apache‑2.0. Pytest распространяется по MIT, Seaborn — BSD‑3‑Clause, JupyterLab — BSD‑3‑Clause. [Streamlit](https://github.com/streamlit/streamlit/blob/develop/LICENSE) · [Safetensors](https://github.com/huggingface/safetensors/blob/main/LICENSE) · [Pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) · [Seaborn](https://github.com/mwaskom/seaborn/blob/master/LICENSE.md) · [JupyterLab](https://github.com/jupyterlab/jupyterlab/blob/main/LICENSE)
- Altair распространяется по BSD-3-Clause. [Altair](https://github.com/vega/altair/blob/main/LICENSE)
- Matplotlib использует собственную лицензию на основе PSF. Pillow использует HPND. Python использует PSF License, Git — GPLv2. [Matplotlib](https://matplotlib.org/stable/project/license.html) · [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) · [Python](https://docs.python.org/3/license.html) · [Git](https://git-scm.com/about/free-and-open-source)

## Пожарный мониторинг

Shreyan Mitra, Mohammadreza Narimani, Parastoo Farajpoor (2026). [California Sentinel-2 Active-Fire Segmentation Dataset, v1.0.0](https://doi.org/10.5281/zenodo.22713948). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Копия условий](../assets/fire/LICENSE.txt). [Статья](https://doi.org/10.1016/j.dib.2026.113357). [Методика и код авторов](https://github.com/MohammadrezaNarimaniUCDavis/California_Sentinel2_Active_Fire_Dataset/tree/05898fb002f14dd1ab70df4f20eec23c1fb43968), MIT.

Contains modified Copernicus Sentinel data (2020, 2021). В комплект включены четыре примера с ручными масками и производными массивами NPZ. Исходные каналы приближённо восстановлены из PNG с фиксированным масштабом. Проиллюстрированы окна наблюдений, добавлены отметки и подписи. Периметры в исходном наборе — NIFC WFIGS. Отдельно рассчитанные прогнозы и метрики относятся к алгоритму SatEco AI.

Для численных операций используются [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) и [Rasterio](https://github.com/rasterio/rasterio/blob/main/LICENSE.txt). Веса ResNet-18 включены для воспроизведения учебного эксперимента. Лицензия на материалы датасетов отдельно от прав на собственный код и модель.
