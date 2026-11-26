"""Train a separate YOLO26n model for fire and smoke on the PC."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "Home-Fire"
BASE_MODEL = ROOT / "models" / "yolo26n.pt"
OUTPUT_MODEL = ROOT / "models" / "fire_smoke.pt"
CLASSES = {0: "fire", 1: "smoke"}


def prepare_dataset(dataset: Path, config: Path) -> None:
    """Use the original splits and labels directly, without copying images."""
    for split in ("train", "val"):
        for name in ("images", "labels"):
            directory = dataset / split / name
            if not directory.is_dir() or not any(directory.iterdir()):
                raise FileNotFoundError(f"Missing or empty dataset directory: {directory}")
    source = dataset / "source.json"
    if source.is_file():
        names = json.loads(source.read_text(encoding="utf-8-sig"))["source_class_names"]
        if names != {str(key): value for key, value in CLASSES.items()}:
            raise ValueError("Home-fire labels must use 0=fire, 1=smoke")
    config.write_text(
        f"path: {json.dumps(dataset.resolve().as_posix())}\n"
        "train: train/images\nval: val/images\nnames:\n  0: fire\n  1: smoke\n",
        encoding="utf-8",
    )


def train_fire(
    epochs: int = 35, device: str | None = None, *, dataset: Path = DATASET,
    runs: Path = ROOT / "runs" / "fire", output: Path = OUTPUT_MODEL,
) -> Path:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"Missing {BASE_MODEL}. Run pc/prepare_models.py first.")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(3)
    device = device if device is not None else ("0" if torch.cuda.is_available() else "cpu")
    run = runs / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True, exist_ok=False)
    config = run / "data.yaml"
    prepare_dataset(dataset, config)
    print(f"Training fire/smoke for {epochs} epochs on {device}; logs: {run}", flush=True)
    model = YOLO(str(BASE_MODEL))
    model.train(
        data=str(config), epochs=epochs, imgsz=640, batch=1, device=device,
        workers=0, amp=False, cache=False, seed=42, patience=10,
        project=str(run.parent), name=run.name, exist_ok=True, plots=False,
    )
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError(f"Training did not produce a best checkpoint: {best}")
    trained = YOLO(str(best))
    if trained.names != CLASSES:
        raise ValueError(f"Unexpected model classes: {trained.names}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    try:
        shutil.copyfile(best, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Ready: {output}. Copy this file to models/ on the Pi.", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs (default: 35)")
    parser.add_argument("--device", default=None, help="Optional override: cpu or 0 (GPU is selected automatically)")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    train_fire(args.epochs, args.device)


if __name__ == "__main__":
    main()
