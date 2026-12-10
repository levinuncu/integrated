"""Use local dataset frames to exercise the analysis client without a running drone."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
from time import time_ns

import cv2
import numpy as np

from main import AnalysisError, describe_scene


DRONE = Path(__file__).resolve().parents[2] / "drone"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_RGB = (
    DRONE / "image-recognition" / "datasets" / "Home-Fire" / "test" / "images"
    / "test_104.jpg"
)
DEFAULT_THERMAL = DRONE / "data" / "thermal" / "frames.csv"

sys.path.extend([
    str(DRONE / "image-recognition" / "pi"),
    str(DRONE / "camera-pipeline"),
])

from camera import CameraFrame
from detector import Detector, create_record
from heat_sources import HeatSourceConfig, detect_heat_sources
from thermal_video import ThermalVideo


def load_api_key():
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    try:
        with ENV_FILE.open(encoding="utf-8-sig") as source:
            for line in source:
                name, separator, value = line.partition("=")
                if separator and name.strip().removeprefix("export ") == "OPENROUTER_API_KEY":
                    tokens = shlex.split(value, comments=True)
                    key = tokens[0].strip() if tokens else ""
    except FileNotFoundError:
        pass
    return key


def encode_jpeg(bgr):
    success, jpeg = cv2.imencode(".jpg", bgr)
    if not success:
        raise ValueError("Das Testbild konnte nicht als JPEG kodiert werden.")
    return jpeg.tobytes()


def dataset_inputs(rgb_path, thermal_path):
    rgb_image = cv2.imread(str(rgb_path))
    if rgb_image is None:
        raise ValueError(f"RGB-Testbild fehlt oder ist nicht lesbar: {rgb_path}")

    with thermal_path.open(encoding="utf-8") as source:
        temperatures = np.fromstring(source.readline().strip(), dtype=np.float32, sep=",")
    if temperatures.size != 32 * 24:
        raise ValueError("Die erste CSV-Zeile muss genau 768 Temperaturwerte enthalten.")
    temperatures = temperatures.reshape(24, 32)
    analysis = detect_heat_sources(temperatures, HeatSourceConfig())
    height, width = temperatures.shape
    rgb_record = create_record(Detector().detect(rgb_image), 1, time_ns())
    thermal_record = {
        "frame_id": 2,
        "thermal": {"width": width, "height": height, **analysis},
    }
    thermal_frame = CameraFrame(
        "thermal", 2, time_ns(), width, height, tuple(temperatures.ravel()),
    )
    rendered = np.frombuffer(ThermalVideo().render(thermal_frame), dtype=np.uint8)
    thermal_image = cv2.cvtColor(rendered.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    thermal_image = cv2.resize(thermal_image, (320, 240), interpolation=cv2.INTER_NEAREST)

    rgb_label = f"Frame 1 / RGB / {rgb_path.name}"
    thermal_label = f"Frame 2 / Wärmebild / {thermal_path.name}, Zeile 1"
    return (
        {rgb_label: rgb_record, thermal_label: thermal_record},
        {"RGB - Frame 1": encode_jpeg(rgb_image), "Wärmebild - Frame 2": encode_jpeg(thermal_image)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--thermal", type=Path)
    parser.add_argument("--same-scene", action="store_true", help="Die beiden angegebenen Aufnahmen zeigen dieselbe Szene.")
    parser.add_argument("--send", action="store_true", help="Sendet die Testdaten an OpenRouter.")
    args = parser.parse_args()
    if args.same_scene and (args.rgb is None or args.thermal is None):
        parser.error("--same-scene benötigt ein Bild mit --rgb und die zugehörigen Daten mit --thermal.")

    try:
        if args.send:
            api_key = load_api_key()
            if not api_key:
                parser.error("--send benötigt OPENROUTER_API_KEY in base_station/.env oder in der Umgebung.")
        records, images = dataset_inputs(args.rgb or DEFAULT_RGB, args.thermal or DEFAULT_THERMAL)
        print(json.dumps(records, ensure_ascii=False, indent=2))
        if args.send:
            if args.same_scene:
                context = "Die Panels zeigen dieselbe Szene. Die Bildsensoren sind räumlich nicht kalibriert."
            else:
                context = (
                    "Die Panels zeigen zwei unabhängige Testaufnahmen. Gib zwei getrennte "
                    "Kurzbefunde aus. Ordne die Temperaturwerte ausschließlich Frame 2 zu."
                )
            report, _ = describe_scene(api_key, records, images, context)
            print(report)
    except (AnalysisError, OSError, ValueError) as error:
        parser.exit(1, f"Test fehlgeschlagen: {error}\n")


if __name__ == "__main__":
    main()
