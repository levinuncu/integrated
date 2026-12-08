"""Test camera sources with the same interface as the physical cameras."""

import csv
from math import isfinite
from pathlib import Path
from time import monotonic_ns
from camera import Camera, CapturedData


class FakeRgbCamera(Camera):
    def __init__(self, width: int = 640, height: int = 360) -> None:
        super().__init__(camera_id="rgb", width=width, height=height)
        self._color_step = 0

    def _read_measurement(self) -> CapturedData:
        red = (self._color_step * 7) % 256
        self._color_step += 1
        pixel = bytes((red, 128, 255))
        image_bytes = pixel * (self.width * self.height)

        return CapturedData(data=image_bytes, timestamp_ns=monotonic_ns())


class FakeThermalCamera(Camera):
    def __init__(self, frames_path: Path | None = None, *, add_hotspots: bool = True) -> None:
        super().__init__(camera_id="thermal", width=32, height=24)
        self._frames = self._load_frames(frames_path) if frames_path else [
            tuple(22.5 + 0.05 * abs(x - 16) for _ in range(self.height) for x in range(self.width))
        ]
        self._add_hotspots = add_hotspots
        self._index = 0

    def _load_frames(self, path: Path) -> list[tuple[float, ...]]:
        frames = []
        with path.open(newline="", encoding="utf-8") as file:
            for line, row in enumerate(csv.reader(file), start=1):
                if len(row) != self.width * self.height:
                    raise ValueError(f"{path}:{line} must contain 768 temperatures")
                frames.append(tuple(map(float, row)))
        if not frames:
            raise ValueError(f"No thermal frames in {path}")
        return frames

    def _add_hotspot(
        self, temperatures: list[float], x: int, y: int, radius_x: int, radius_y: int, peak_c: float,
    ) -> None:
        for row in range(max(0, y - radius_y), min(self.height, y + radius_y + 1)):
            for col in range(max(0, x - radius_x), min(self.width, x + radius_x + 1)):
                falloff = 1 - ((col - x) / radius_x) ** 2 - ((row - y) / radius_y) ** 2
                index = row * self.width + col
                base_c = temperatures[index]
                if falloff > 0 and isfinite(base_c):
                    temperatures[index] = base_c + max(0, peak_c - base_c) * falloff

    def _read_measurement(self) -> CapturedData:
        temperatures = list(self._frames[self._index % len(self._frames)])
        if self._add_hotspots:
            scene = self._index // 16 % 4
            if scene == 0:
                self._add_hotspot(temperatures, 8, 13, 4, 6, 48)
                self._add_hotspot(temperatures, 24, 7, 5, 5, 138)
            elif scene == 2:
                self._add_hotspot(temperatures, 0, 17, 4, 5, 95)
            elif scene == 3:
                self._add_hotspot(temperatures, 19, 16, 1, 1, 110)
        self._index += 1
        return CapturedData(data=tuple(temperatures), timestamp_ns=monotonic_ns())
