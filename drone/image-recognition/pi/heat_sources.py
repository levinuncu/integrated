"""Detect thermal anomalies on the native sensor grid."""

import argparse
import os
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class HeatSourceConfig:
    delta_c: float = 5.0
    absolute_c: float = 55.0
    min_area: int = 3
    very_hot_c: float = 80.0

    def __post_init__(self) -> None:
        if not isfinite(self.delta_c) or self.delta_c <= 0 or self.min_area < 1:
            raise ValueError("Heat delta and minimum region size must be positive")
        if not -40 <= self.absolute_c <= self.very_hot_c <= 300:
            raise ValueError("Heat thresholds must satisfy -40 <= absolute <= very hot <= 300")


def add_heat_source_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = HeatSourceConfig()
    group = parser.add_argument_group("heat source detection")
    group.add_argument("--heat-delta-c", type=float, default=os.getenv("HEAT_DELTA_C", str(defaults.delta_c)),
                       help="Temperature above the frame median in Celsius (default: 5)")
    group.add_argument("--heat-absolute-c", type=float, default=os.getenv("HEAT_ABSOLUTE_C", str(defaults.absolute_c)),
                       help="Absolute candidate threshold in Celsius (default: 55)")
    group.add_argument("--heat-min-area", type=int, default=os.getenv("HEAT_MIN_AREA", str(defaults.min_area)),
                       help="Minimum component size in pixels (default: 3)")
    group.add_argument("--heat-very-hot-c", type=float, default=os.getenv("HEAT_VERY_HOT_C", str(defaults.very_hot_c)),
                       help="Keep smaller components with a pixel at or above this temperature (default: 80 C)")


def heat_source_config(args: argparse.Namespace) -> HeatSourceConfig:
    return HeatSourceConfig(args.heat_delta_c, args.heat_absolute_c, args.heat_min_area, args.heat_very_hot_c)


def valid_temperatures(temperatures: np.ndarray) -> np.ndarray:
    return np.isfinite(temperatures) & (temperatures >= -40) & (temperatures <= 300)


def detect_heat_sources(temperatures: np.ndarray, config: HeatSourceConfig) -> dict:
    valid = valid_temperatures(temperatures)
    values = temperatures[valid]
    if not values.size:
        return {"frame_stats": None, "heat_sources": []}

    mean = float(values.mean(dtype=np.float64))
    median = float(np.median(values))
    stats = {
        "mean_c": mean,
        "median_c": median,
        "min_c": float(values.min()),
        "max_c": float(values.max()),
        "std_c": float(values.std(dtype=np.float64)),
    }

    hot = valid & ((temperatures > median + config.delta_c) | (temperatures >= config.absolute_c))
    count, labels, components, centroids = cv2.connectedComponentsWithStats(
        hot.astype(np.uint8), connectivity=8,
    )
    sources = []
    for label in range(1, count):  # Label zero is the background.
        x, y, width, height, area = map(int, components[label])
        bounds = np.s_[y:y + height, x:x + width]
        region = temperatures[bounds][labels[bounds] == label]
        maximum = float(region.max())
        if area < config.min_area and maximum < config.very_hot_c:
            continue
        region_mean = float(region.mean(dtype=np.float64))
        sources.append({
            "bbox": {"x": x, "y": y, "width": width, "height": height},
            "centroid": {"x": float(centroids[label, 0]), "y": float(centroids[label, 1])},
            "area_px": area,
            "mean_c": region_mean,
            "max_c": maximum,
            "delta_to_frame_mean_c": region_mean - mean,
            "delta_to_frame_median_c": region_mean - median,
        })
    sources.sort(key=lambda source: (source["bbox"]["x"], source["bbox"]["y"]))
    return {"frame_stats": stats, "heat_sources": sources}
