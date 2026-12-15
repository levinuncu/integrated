"""Check temperature colors independently of camera hardware and GStreamer."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera import CameraFrame
from thermal_video import ThermalVideo


class ThermalVideoTests(unittest.TestCase):
    def render(self, temperatures, renderer=None):
        frame = CameraFrame("thermal", 1, 0, len(temperatures), 1, tuple(temperatures))
        before = frame.data
        result = (renderer or ThermalVideo()).render(frame)
        self.assertEqual(frame.data, before)
        return list(zip(*[iter(result)] * 3))

    def test_room_temperature_stays_cool_and_hot_temperatures_are_distinct(self):
        colors = self.render([0, 20, 40, 60, 80, 100])
        self.assertEqual(colors, [(0, 0, 0), (0, 0, 255), (0, 255, 255),
                                  (255, 255, 0), (255, 0, 0), (255, 255, 255)])
        room = self.render([23])[0]
        self.assertEqual(room[0], 0)
        self.assertGreater(room[2], room[1])

    def test_clipping_invalid_pixels_and_configured_range(self):
        self.assertEqual(self.render([-10, 110, float("nan"), float("inf")]),
                         [(0, 0, 0), (255, 255, 255), (255, 0, 255), (255, 0, 255)])
        self.assertEqual(self.render([40], ThermalVideo(20, 120)), [(0, 0, 255)])


if __name__ == "__main__":
    unittest.main()
