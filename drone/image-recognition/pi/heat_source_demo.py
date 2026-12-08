"""Preview thermal anomalies from the mock camera. Press Q or Esc to close."""

import argparse
import os
import sys
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from heat_sources import (
    add_heat_source_arguments, detect_heat_sources, heat_source_config, valid_temperatures,
)


def draw_preview(temperatures: np.ndarray, analysis: dict, source_name: str) -> np.ndarray:
    height, width = temperatures.shape
    scale, margin, header = 20, 16, 54
    image_width, image_height = width * scale, height * scale
    bottom = header + image_height
    sources = analysis["heat_sources"]
    stats = analysis["frame_stats"]
    rows = sources[:8]
    preview = np.full((bottom + 140 + 27 * max(2, len(rows)), image_width + 2 * margin, 3), 249, dtype=np.uint8)
    dark, muted, accent = (35, 29, 24), (105, 99, 95), (157, 241, 81)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(label, x, y, size=.5, color=dark, weight=1):
        cv2.putText(preview, label, (x, y), font, size, color, weight, cv2.LINE_AA)

    valid = valid_temperatures(temperatures)
    normalized = np.zeros(temperatures.shape, dtype=np.uint8)
    if stats is not None:
        low = stats["median_c"] - 3
        high = max(low + 18, stats["max_c"])
        scaled = np.clip((temperatures[valid] - low) / (high - low), 0, 1)
        normalized[valid] = np.round(255 * np.sqrt(scaled)).astype(np.uint8)
    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    heatmap[~valid] = (48, 48, 48)
    pixels = cv2.resize(heatmap, (image_width, image_height), interpolation=cv2.INTER_NEAREST)
    pixels[::scale, :] //= 2
    pixels[:, ::scale] //= 2
    preview[header:bottom, margin:margin + image_width] = pixels

    text("Thermal frame", margin, 35, .68, weight=2)
    text(f"{width} x {height} px  |  {source_name}", margin + 340, 34, .48, muted)
    for index, source in enumerate(sources, start=1):
        box = source["bbox"]
        left, top = margin + box["x"] * scale, header + box["y"] * scale
        right = left + box["width"] * scale - 1
        lower = top + box["height"] * scale - 1
        cv2.rectangle(preview, (left, top), (right, lower), accent, 2)
        label = f"HS {index}  |  Avg {source['mean_c']:.1f}  Max {source['max_c']:.1f} C"
        size = cv2.getTextSize(label, font, .43, 1)[0][0] + 12
        x = min(left, margin + image_width - size)
        y = top - 23 if top - 23 >= header else min(lower + 2, bottom - 23)
        cv2.rectangle(preview, (x, y), (x + size, y + 22), accent, -1)
        text(label, x + 6, y + 15, .43)

    mean = f"{stats['mean_c']:.1f} C" if stats is not None else "Unavailable"
    text("Frame mean", margin, bottom + 25, .48, muted)
    text(mean, margin, bottom + 55, .82, weight=2)
    text("Heat sources", margin + 310, bottom + 25, .48, muted)
    text(str(len(sources)), margin + 310, bottom + 55, .82, weight=2)
    columns = (margin, margin + 170, margin + 320, margin + 460)
    for heading, x in zip(("Source", "Mean", "Maximum", "Delta to frame"), columns):
        text(heading, x, bottom + 84, .48, weight=1)
    for index, source in enumerate(rows, start=1):
        y = bottom + 90 + index * 27
        cv2.line(preview, (margin, y - 19), (margin + image_width, y - 19), (225, 225, 225), 1)
        values = (f"HS {index}", f"{source['mean_c']:.1f} C", f"{source['max_c']:.1f} C",
                  f"{source['delta_to_frame_mean_c']:+.1f} C")
        for value, x in zip(values, columns):
            text(value, x, y, .46)
    if len(sources) > len(rows):
        text(f"Showing {len(rows)} of {len(sources)} sources in the table", margin, preview.shape[0] - 12, .43, muted)
    return preview


def main() -> None:
    drone_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=float, default=os.getenv("THERMAL_MOCK_FPS", "8"),
                        help="Mock frames per second (default: 8)")
    parser.add_argument("--no-hotspots", action="store_true", help="Play the background frames as recorded")
    add_heat_source_arguments(parser)
    args = parser.parse_args()
    if not isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    try:
        config = heat_source_config(args)
    except ValueError as error:
        parser.error(str(error))

    default_frames = drone_dir / "data" / "thermal" / "frames.csv"
    frames = default_frames if default_frames.is_file() else None
    sys.path.insert(0, str(drone_dir / "camera-pipeline"))
    from fake_cameras import FakeThermalCamera

    camera = FakeThermalCamera(frames, add_hotspots=not args.no_hotspots)
    source_name = "Synthetic mock"
    if frames:
        source_name = "Dataset playback" if args.no_hotspots else "Dataset + mock hotspots"
    window = "Heat source demo - Q / Esc to quit"
    cv2.setNumThreads(1)
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        next_frame_at = 0.0
        while True:
            now = perf_counter()
            if now >= next_frame_at:
                next_frame_at = now + 1 / args.fps
                frame = camera.capture()
                temperatures = np.asarray(frame.data, dtype=np.float32).reshape(frame.height, frame.width)
                preview = draw_preview(temperatures, detect_heat_sources(temperatures, config), source_name)
                cv2.imshow(window, preview)
            if cv2.waitKey(10) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, ValueError, cv2.error) as error:
        raise SystemExit(str(error)) from error
