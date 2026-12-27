"""Проверки данных EuroSAT, простой ориентир и сверка весов ImageNet."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KDTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CLASS_NAMES, DATA, RESULTS, SEED, WEIGHTS
from src.dataset import SPLIT_SIZES, fetch, records
from src.evaluation import calculate_metrics
from src.model import load_model
from src.train import IMAGENET_HASH, IMAGENET_URL
from src.utils import sha256_file, write_json


def rgb(path: Path) -> np.ndarray:
    """Читает все пиксели, чтобы выявить ошибки декодирования."""
    with Image.open(path) as image:
        if image.size != (64, 64) or image.mode != "RGB":
            raise ValueError(f"Неожиданный формат изображения {path.name}")
        return np.asarray(image, dtype=np.float32)


def screen_images() -> dict:
    """Сравнивает одноимённо ориентированные снимки без сдвига и поворота."""
    descriptors, labels, paths, parts = [], [], [], []
    for part in SPLIT_SIZES:
        for path, label in records(part):
            # Средние по 16 блокам дают нижнюю границу RMSE всего снимка.
            blocks = rgb(path).reshape(4, 16, 4, 16, 3).mean(axis=(1, 3))
            descriptors.append(blocks.ravel())
            labels.append(label)
            paths.append(path)
            parts.append(part)
    x = np.asarray(descriptors, dtype=np.float64)
    tree = KDTree(x)
    limit = 2.0
    pairs = []
    for i, vector in enumerate(x):
        for j in tree.query_radius(vector[None], r=limit * np.sqrt(x.shape[1]) + 1e-6)[
            0
        ]:
            if j <= i:
                continue
            rmse = float(np.sqrt(np.mean((rgb(paths[i]) - rgb(paths[j])) ** 2)))
            if rmse <= limit:
                pairs.append(
                    {
                        "first": paths[i].name,
                        "second": paths[j].name,
                        "rmse": rmse,
                        "cross_split": parts[i] != parts[j],
                    }
                )
    # Ориентир использует только средний цвет снимка. Нормализацию и
    # коэффициенты подбираем по train, затем один раз оцениваем на test.
    colors = x.reshape(len(x), 16, 3).mean(axis=1)
    y = np.asarray(labels)
    train = np.asarray(parts) == "train"
    test = np.asarray(parts) == "test"
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)
    )
    clf.fit(colors[train], y[train])
    stats, table = calculate_metrics(y[test], clf.predict(colors[test]))
    table.to_csv(RESULTS / "baseline_classes.csv", index=False)
    return {
        "images": len(paths),
        "unique_names": len({p.name for p in paths}),
        "rgb_rmse_limit": limit,
        "near_pairs_total": len(pairs),
        "near_pairs": [p for p in pairs if p["cross_split"]],
        "near_cross_split": sum(p["cross_split"] for p in pairs),
        "baseline_mean_rgb": stats,
        "classes": list(CLASS_NAMES),
    }


def check_backbone(path: Path = WEIGHTS, source: Path | None = None) -> dict:
    """Сверяет значения весов и состояния BatchNorm, включая все буферы."""
    import torch

    if source is None:
        source = DATA / "resnet18-imagenet.pth"
        fetch(IMAGENET_URL, source, IMAGENET_HASH)
    if sha256_file(source) != IMAGENET_HASH:
        raise ValueError("Нарушена целостность исходного файла ImageNet.")
    model, passport = load_model(path, "cpu")
    if passport["source_weights_sha256"] != IMAGENET_HASH:
        raise ValueError("Исходные веса в паспорте отличаются от ожидаемых.")
    reference = torch.load(source, map_location="cpu", weights_only=True)
    state = model.state_dict()
    # В ранних весах Torchvision отсутствуют счётчики num_batches_tracked.
    frozen = [key for key in state if not key.startswith(("layer4.", "fc."))]
    shared = [key for key in frozen if key in reference]
    missing = [key for key in frozen if key not in reference]
    if not shared or any(not key.endswith("num_batches_tracked") for key in missing):
        raise ValueError("Исходный набор тензоров неполон.")
    if not all(torch.equal(state[key], reference[key]) for key in shared):
        raise ValueError("Замороженные веса изменились.")
    if torch.equal(state["layer4.0.conv1.weight"], reference["layer4.0.conv1.weight"]):
        raise ValueError("Не обнаружены изменения в последнем блоке.")
    return {
        "source_sha256": IMAGENET_HASH,
        "model_sha256": passport["sha256"],
        "equal_frozen_tensors": len(shared),
        "missing_counters": len(missing),
        "layer4_changed": True,
        "outputs": model.fc.out_features,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--backbone", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.images:
        report = screen_images()
        write_json(RESULTS / "checks.json", report)
        print(report["images"], report["near_cross_split"], report["baseline_mean_rgb"])
    if args.backbone:
        report = check_backbone()
        write_json(RESULTS / "backbone.json", report)
        print(report)
