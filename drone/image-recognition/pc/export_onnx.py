"""PC only: export all three prepared .pt models with python pc/export_onnx.py."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def publish_model(candidate: Path, output: Path) -> None:
    """Publish atomically with the destination directory's inherited permissions.

    Moving a file out of TemporaryDirectory retains its private Windows ACL.
    Create a regular file in models/ instead of carrying that ACL to the output.
    """
    staging = output.with_name(f".{output.stem}-{uuid4().hex}.tmp.onnx")
    try:
        with candidate.open("rb") as source, staging.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)


def _session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def export_yolo(weights: Path, output: Path) -> None:
    import onnx
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}. Prepare/train the .pt models on the PC first.")
    with TemporaryDirectory(dir=output.parent, prefix="onnx-export-") as temporary:
        local_weights = Path(temporary) / weights.name
        shutil.copyfile(weights, local_weights)
        model = YOLO(str(local_weights))
        candidate = Path(model.export(
            format="onnx", device="cpu", opset=17, simplify=False,
            dynamic=True, imgsz=640, batch=1,
        ))
        session = _session(candidate)
        values = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
        if values.ndim != 3 or values.shape[0] != 1 or not np.isfinite(values).all():
            raise ValueError(f"Unexpected YOLO output: {values.shape}")
        if values.shape[1] == 4 + len(model.names):
            output_format = "raw"
        elif values.shape[2] == 6:
            output_format = "end2end"
        else:
            raise ValueError(f"Unsupported YOLO output: {values.shape}")
        del session
        graph = onnx.load(str(candidate))
        metadata = {entry.key: entry.value for entry in graph.metadata_props}
        metadata["drone_output_format"] = output_format
        onnx.helper.set_model_props(graph, metadata)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(candidate))
        publish_model(candidate, output)
    print(f"Ready: {output.name} ({output.stat().st_size / 1_000_000:.1f} MB)", flush=True)


def export_posture(weights: Path, output: Path) -> None:
    import onnx
    import torch

    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}. Run pc/prepare_models.py first.")
    metadata = {"metadata.json": b""}
    model = torch.jit.load(str(weights), map_location="cpu", _extra_files=metadata).eval()
    config = json.loads(metadata["metadata.json"])
    example = torch.rand(1, 3, config["image_size"], config["image_size"])
    with TemporaryDirectory(dir=output.parent, prefix="onnx-export-") as temporary:
        candidate = Path(temporary) / output.name
        with torch.inference_mode():
            torch.onnx.export(model, example, str(candidate), opset_version=17,
                              input_names=["images"], output_names=["similarities"], dynamo=False)
            expected = model(example).numpy()
        graph = onnx.load(str(candidate))
        onnx.helper.set_model_props(graph, {"posture": json.dumps(config)})
        graph.ir_version = min(graph.ir_version, 10)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(candidate))
        session = _session(candidate)
        actual = session.run(None, {"images": example.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        del session
        publish_model(candidate, output)
    print(f"Ready: {output.name} ({output.stat().st_size / 1_000_000:.1f} MB)", flush=True)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    import torch

    torch.set_num_threads(3)
    for name in ("yolo26n", "fire_smoke"):
        export_yolo(MODEL_DIR / f"{name}.pt", MODEL_DIR / f"{name}.onnx")
    export_posture(MODEL_DIR / "posture.pt", MODEL_DIR / "posture.onnx")


if __name__ == "__main__":
    main()
