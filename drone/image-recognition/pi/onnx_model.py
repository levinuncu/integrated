"""Shared CPU-only ONNX Runtime session setup."""

from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def create_session(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run pc/export_onnx.py on the PC and copy the .onnx files to models/ on the Pi."
        )
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
