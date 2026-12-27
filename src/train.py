"""Адаптация ResNet-18 к EuroSAT RGB с контрольной выборкой EuroSATSpatial."""

import argparse
from copy import deepcopy

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18

from config import CLASS_NAMES, DATA, RESULTS, SEED, WEIGHTS
from src.dataset import (
    ARCHIVE_HASH,
    REVISION,
    SPLIT_HASHES,
    EuroSAT,
    audit,
    fetch,
    records,
)
from src.model import save_model, select_device
from src.utils import set_seed, write_json

IMAGENET_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
IMAGENET_HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def encode(backbone: nn.Module, part: str, device: torch.device) -> TensorDataset:
    """Кеширует карты замороженных слоёв до layer3 и истинные индексы класса."""
    loader = DataLoader(EuroSAT(records(part)), batch_size=128)
    maps, labels = [], []
    with torch.no_grad():
        for batch, target in loader:
            maps.append(backbone(batch.to(device)).cpu().half())
            labels.append(target)
    return TensorDataset(torch.cat(maps), torch.cat(labels))


def train(epochs: int, device_name: str) -> None:
    """Обучает layer4 и классификатор. Выбирает веса по macro-F1 на val."""
    if epochs < 1:
        raise ValueError("Требуется хотя бы одна эпоха.")
    set_seed()
    device = select_device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    counts = audit()
    print("Разбиения проверены по именам и декодированным пикселям.", flush=True)
    path = DATA / "resnet18-imagenet.pth"
    fetch(IMAGENET_URL, path, IMAGENET_HASH)
    model = resnet18()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.to(device).eval()
    backbone = nn.Sequential(*list(model.children())[:-3]).eval()
    head = nn.Sequential(model.layer4, model.avgpool, nn.Flatten(1), model.fc)
    training = encode(backbone, "train", device)
    validation = encode(backbone, "val", device)
    print("Карты признаков train и val подготовлены.", flush=True)
    train_batches = DataLoader(
        training,
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_batches = DataLoader(validation, batch_size=128)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 0.00035},
            {"params": model.fc.parameters(), "lr": 0.001},
        ],
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()
    best_f1, best_epoch, best_state = -1.0, 0, {}
    history = []
    for epoch in range(1, epochs + 1):
        head.train()
        loss_sum = 0.0
        for inputs, labels in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(
                head(inputs.to(device, dtype=torch.float32)), labels.to(device)
            )
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        head.eval()
        predictions = []
        with torch.inference_mode():
            for inputs, _ in val_batches:
                predictions.extend(
                    head(inputs.to(device, dtype=torch.float32)).argmax(1).tolist()
                )
        score = float(
            f1_score(
                validation.tensors[1].numpy(),
                predictions,
                average="macro",
                labels=range(len(CLASS_NAMES)),
                zero_division=0,
            )
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(training),
                "val_f1_macro": score,
            }
        )
        print(f"Эпоха {epoch}/{epochs}. Macro-F1 на val: {score:.4f}", flush=True)
        if score > best_f1:
            best_f1, best_epoch = score, epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    info = save_model(
        model,
        WEIGHTS,
        {
            "id": "sateco-resnet18-eurosat-spatial",
            "seed": SEED,
            "epochs": epochs,
            "selected_epoch": best_epoch,
            "selection_metric": "validation macro F1",
            "val_f1_macro": best_f1,
            "split_revision": REVISION,
            "split_sha256": SPLIT_HASHES,
            "archive_sha256": ARCHIVE_HASH,
            "source_weights_sha256": IMAGENET_HASH,
            "training_device": str(device),
            "torch": str(torch.__version__),
        },
    )
    RESULTS.mkdir(exist_ok=True)
    write_json(
        RESULTS / "training.json",
        {
            "model": info,
            "history": history,
            "split_counts": counts,
            "cross_split_identical_names": 0,
            "cross_split_identical_rgb_arrays": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    train(args.epochs, args.device)
