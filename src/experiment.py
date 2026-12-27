"""Повторное обучение в отдельной папке без замены проверенного комплекта."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from config import ROOT


def experiment(parent: Path, device: str) -> Path:
    """Создаёт независимую копию кода и записывает путь к результатам."""
    parent.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="train_", dir=parent)).resolve()
    print(f"Рабочая папка нового эксперимента: {job}", flush=True)
    shutil.copy2(ROOT / "config.py", job)
    shutil.copytree(
        ROOT / "src", job / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(
        ROOT / "audit", job / "audit", ignore=shutil.ignore_patterns("__pycache__")
    )

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=job, check=True)

    run("-m", "src.dataset", "--audit")
    run("-m", "src.train", "--epochs", "6", "--device", device)
    shutil.copy2(job / "weights/sateco.json", job / "results/model_passport.json")
    run("-m", "src.checks", "--backbone")
    for mode in ("full", "quick"):
        run("-m", "src.evaluation", "--mode", mode, "--device", device)
    run("audit/verify_results.py")
    run("-c", "from src.figures import land_charts; land_charts()")
    print("Оценка завершена. Веса и отчёты:", job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    experiment(args.out, args.device)
