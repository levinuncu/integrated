"""Render sensor temperatures as RGB video without changing the AI measurements."""

from dataclasses import dataclass
from math import isfinite

from camera import CameraFrame


@dataclass(frozen=True)
class ThermalVideo:
    min_c: float = 0
    max_c: float = 100

    def __post_init__(self) -> None:
        if not isfinite(self.min_c) or not isfinite(self.max_c) or self.min_c >= self.max_c:
            raise ValueError("Thermal video temperature range must be finite and increasing")

    def render(self, frame: CameraFrame) -> bytes:
        if not isinstance(frame.data, tuple):
            raise TypeError("Thermal camera must produce temperature tuples")
        if len(frame.data) != frame.width * frame.height:
            raise ValueError("Thermal data must contain one temperature per pixel")

        pixels = bytearray()
        for temperature in frame.data:
            if not isfinite(temperature):
                pixels.extend((255, 0, 255))
                continue
            # Fixed palette: room temperatures stay blue/cyan, red marks hotter areas.
            value = max(0.0, min(1.0, (temperature - self.min_c) / (self.max_c - self.min_c)))
            colors = ((0, 0, 0), (0, 0, 255), (0, 255, 255),
                      (255, 255, 0), (255, 0, 0), (255, 255, 255))
            position = value * (len(colors) - 1)
            index = min(int(position), len(colors) - 2)
            fraction = position - index
            pixels.extend(
                round(colors[index][channel] * (1 - fraction)
                      + colors[index + 1][channel] * fraction)
                for channel in range(3)
            )
        return bytes(pixels)
