"""Local analysis API checks; no video service or external model required."""

import json
import sys
import unittest
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as analysis
from PIL import Image


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        analysis.STARTED_AT = None
        analysis.update_status("idle", 0, "Bereit.")
        self.server = analysis.ThreadingHTTPServer(("127.0.0.1", 0), analysis.Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, path, *, post=False):
        request = Request(self.url + path, method="POST" if post else "GET",
                          headers={"X-Analysis-Request": "1"})
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    def test_progress_available_during_analysis_and_concurrent_request_rejected(self):
        entered, release = Event(), Event()
        results = []

        def analyze(_key):
            analysis.update_status("running", 4, "Modell wartet …")
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Test worker timed out")
            return {"report": "Testbericht"}

        with patch.object(analysis, "analyze", side_effect=analyze):
            worker = Thread(target=lambda: results.append(self.request("/api/analyze", post=True)))
            worker.start()
            try:
                self.assertTrue(entered.wait(3))
                code, status = self.request("/api/analyze/status")
                self.assertEqual(code, 200)
                self.assertEqual((status["state"], status["step"]), ("running", 4))
                self.assertIn("elapsed_seconds", status)
                self.assertEqual(self.request("/api/analyze", post=True)[0], 409)
            finally:
                release.set()
                worker.join(5)
        self.assertEqual(results, [(200, {"report": "Testbericht"})])
        self.assertEqual(self.request("/api/analyze/status")[1]["state"], "done")

    def test_failure_is_visible_and_releases_analysis_lock(self):
        with patch.dict(analysis.os.environ, {"OPENROUTER_API_KEY": ""}):
            for _ in range(2):
                code, error = self.request("/api/analyze", post=True)
                self.assertEqual(code, 503)
                self.assertIn("OPENROUTER_API_KEY", error["error"])
                status = self.request("/api/analyze/status")[1]
                self.assertEqual(status["state"], "error")
                self.assertEqual(status["message"], error["error"])

    def test_real_image_preparation_and_model_response(self):
        output = BytesIO()
        Image.new("RGB", (32, 24), "blue").save(output, format="JPEG")
        response = BytesIO(json.dumps({"choices": [{"message": {"content": " Lagebild "}}]}).encode())
        records = [{"timestamp_ns": analysis.time_ns() - 5 * analysis.SECOND_NS, "frame_id": 42}]
        with (patch.dict(analysis.os.environ, {"OPENROUTER_API_KEY": "test"}),
              patch.object(analysis, "recent_records", return_value=records),
              patch.object(analysis, "snapshot", return_value=output.getvalue()),
              patch.object(analysis, "urlopen", return_value=response)):
            code, result = self.request("/api/analyze", post=True)
        self.assertEqual(code, 200)
        self.assertEqual(result["report"], "Lagebild")
        self.assertEqual(result["image_sources"], ["RGB", "Wärmebild"])
        self.assertTrue(result["image_preview"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
