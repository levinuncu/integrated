"""On-demand analysis of recent detections and MediaMTX recordings."""

import base64
import json
import logging
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic, time_ns
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont, ImageOps


MODEL = "openrouter/free"
MODEL_URL = "https://openrouter.ai/api/v1/chat/completions"
RECORDS = Path("/records/records.jsonl")
SECOND_NS = 1_000_000_000
WINDOW_SECONDS = 15
RECORDING_DELAY_SECONDS = 3
MAX_RECORDS = 8
ANALYSIS_LOCK = Lock()
STATUS_LOCK = Lock()
LOGGER = logging.getLogger("analysis")
STATUS = {"state": "idle", "step": 0, "total_steps": 5, "message": "Bereit."}
STARTED_AT = None
OPENROUTER_ERRORS = {
    400: "OpenRouter hat das Anfrageformat oder die Bilddaten abgelehnt.",
    401: "OpenRouter hat den API-Schlüssel abgelehnt.",
    402: "OpenRouter meldet ein Guthaben- oder Budgetproblem für Konto oder API-Schlüssel.",
    403: "OpenRouter meldet eine fehlende Berechtigung oder eine Konto- oder Inhaltsrichtlinie.",
    404: "OpenRouter findet keinen passenden Endpunkt für diese Bildanfrage. Prüfe auch die Routing-Einstellungen des Kontos.",
    408: "OpenRouter hat die Anfrage wegen Zeitüberschreitung beendet.",
    413: "Die Bildanfrage ist für OpenRouter zu groß.",
    429: "OpenRouter begrenzt gerade die Anfragen für kostenlose Modelle.",
    502: "Der Modellanbieter hat keine gültige Antwort geliefert.",
    503: "Bei OpenRouter ist momentan kein passender Anbieter verfügbar.",
}


class AnalysisError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def update_status(state, step, message):
    with STATUS_LOCK:
        STATUS.update(state=state, step=step, message=message)
    LOGGER.info("%s [%s/5] %s", state, step, message)


def analysis_status():
    with STATUS_LOCK:
        result = dict(STATUS)
        if STARTED_AT is not None and result["state"] == "running":
            result["elapsed_seconds"] = round(monotonic() - STARTED_AT, 1)
        return result


def openrouter_error(code, *, from_response_body=False):
    message = OPENROUTER_ERRORS.get(code, "OpenRouter konnte die Anfrage nicht verarbeiten.")
    status = 429 if code == 429 else 502
    label = "OpenRouter-Code" if from_response_body else "HTTP"
    return AnalysisError(status, f"{message} ({label} {code})")


def recent_records(end_ns, start_ns=None, offset_ms=0):
    if start_ns is None:
        start_ns = end_ns - WINDOW_SECONDS * SECOND_NS
    offset_ns = offset_ms * 1_000_000
    try:
        with RECORDS.open(encoding="utf-8") as source:
            records = [json.loads(line) for line in source if line.strip()]
    except FileNotFoundError:
        records = []
    records = sorted(
        (record for record in records
         if start_ns <= record["timestamp_ns"] + offset_ns < end_ns),
        key=lambda record: record["timestamp_ns"],
    )
    if len(records) <= MAX_RECORDS:
        return records
    return [
        records[index * (len(records) - 1) // (MAX_RECORDS - 1)]
        for index in range(MAX_RECORDS)
    ]


def timestamp(timestamp_ns):
    return datetime.fromtimestamp(timestamp_ns / SECOND_NS, timezone.utc).isoformat(
        timespec="milliseconds"
    )


def snapshot(path, start, duration=3):
    query = urlencode({"path": path, "start": start, "duration": duration})
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error",
            "-i", f"http://media-server:9996/get?{query}",
            "-map", "0:v:0", "-frames:v", "1",
            "-vf", "scale='min(960,iw)':-2",
            "-c:v", "mjpeg", "-f", "image2pipe", "pipe:1",
        ],
        capture_output=True,
        timeout=8,
    )
    if result.returncode == 0 and result.stdout:
        return result.stdout
    LOGGER.warning("Snapshot %s unavailable: %s", path,
                   result.stderr.decode("utf-8", errors="replace")[-1500:])
    return None


def combined_view(images):
    panel_width, panel_height = 768, 480
    header_height, gap = 38, 12
    columns = min(2, len(images))
    rows = (len(images) + columns - 1) // columns
    width = columns * panel_width + (columns - 1) * gap
    row_height = header_height + panel_height
    view = Image.new("RGB", (width, rows * (row_height + gap) - gap), "#161c24")
    draw = ImageDraw.Draw(view)
    font = ImageFont.load_default(size=20)
    for index, (label, jpeg) in enumerate(images.items()):
        row, column = divmod(index, columns)
        left, top = column * (panel_width + gap), row * (row_height + gap)
        draw.text((left + 12, top + 8), label, fill="white", font=font)
        with Image.open(BytesIO(jpeg)) as source:
            panel = ImageOps.contain(source.convert("RGB"), (panel_width, panel_height))
        view.paste(panel, (
            left + (panel_width - panel.width) // 2,
            top + header_height + (panel_height - panel.height) // 2,
        ))
    with BytesIO() as output:
        view.save(output, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def describe_scene(api_key, records, images, context):
    preview = combined_view(images)
    prompt = (
        "Schreibe auf Deutsch ein kurzes Lagebild für die Feuerwehr. Erkläre zuerst in "
        "ein bis zwei Sätzen, was in der Szene erkennbar passiert. Betrachte RGB, "
        "Wärmebild und AI Records gemeinsam, soweit sie dieselbe Szene betreffen. "
        "Nenne sichtbare Personen, Flammen und Rauch sowie gemeldete Wärmequellen, "
        "wenn sie für das Lagebild relevant sind. Nenne Belege je Quelle und Frame-ID, "
        "Abweichungen und unklare Punkte. Unterscheide sichtbare Beobachtungen von "
        "Detektionen und Schlussfolgerungen. Zähle Personen aus mehreren Frames nicht "
        "zusammen. Im Wärmebild kennzeichnet Magenta ungültige Messpixel. "
        "Beschreibe thermische Auffälligkeiten ausschließlich anhand der "
        "strukturierten Messdaten. Bei leerer Liste thermal.heat_sources lautet "
        "der Befund ‚kein Hotspot detektiert‘. Gib thermal.frame_stats.max_c in °C "
        "an, wenn vorhanden. Leite aus fehlenden Detektionen keine Entwarnung ab. Beschränke "
        "dich auf Beobachtungen und offene Fragen. Verwende die Abschnitte "
        "Lagebild, Belege und Unsicherheiten. "
        f"Kontext zur Aufnahme: {context} "
        f"Sichtbare Panels zeilenweise von links nach rechts: {', '.join(images)}.\n"
        "AI Records:\n" + json.dumps(records, ensure_ascii=False)
    )
    report = request_report(api_key, prompt, {"Ansicht für das Lagebild": preview})
    return report, preview


def analyze(api_key, window):
    update_status("running", 1, "API-Konfiguration und AI Records prüfen …")
    if not api_key:
        raise AnalysisError(503, "Auf der Basisstation fehlt OPENROUTER_API_KEY.")

    start_ns = window["start_ms"] * 1_000_000
    end_ns = window["end_ms"] * 1_000_000
    records = recent_records(end_ns, start_ns, window["offset_ms"])
    if not records and not window["path"]:
        raise AnalysisError(404, "Im Analysezeitraum sind keine AI Records vorhanden.")

    duration_ns = end_ns - start_ns
    if window["path"]:
        count = min(3, (duration_ns + 60 * SECOND_NS - 1) // (60 * SECOND_NS))
        points = [start_ns + duration_ns * (2 * i + 1) // (2 * count) for i in range(count)]
    else:
        points = [records[len(records) // 2]["timestamp_ns"]]

    images = {}
    available_sources = set()
    for step, (path, label) in enumerate((("drone", "RGB"), ("thermal", "Wärmebild")), start=2):
        update_status("running", step, f"{label} aus der Aufnahme laden …")
        with ThreadPoolExecutor(max_workers=3) as executor:
            snapshots = [
                executor.submit(snapshot, path, timestamp(point),
                                min(3, (end_ns - point) / SECOND_NS))
                for point in points
            ]
            for point, future in zip(points, snapshots):
                try:
                    image = future.result()
                except subprocess.TimeoutExpired:
                    LOGGER.warning("Snapshot %s timed out after 8 seconds", path)
                    continue
                if image:
                    available_sources.add(path)
                    panel = f"{label} · ca. {timestamp(point)}" if window["path"] else label
                    images[panel] = image

    if not images or (window["path"] and window["path"] not in available_sources):
        raise AnalysisError(404, "Zum Analysezeitraum ist kein Videobild verfügbar.")

    context = (
        f"Zeitfenster der Basisstation: {timestamp(start_ns)} bis {timestamp(end_ns)}. "
        f"Bildstichproben ab ca. {', '.join(timestamp(point) for point in points)}. "
        "Bilder und AI Records sind Stichproben. "
        f"Zur Zuordnung werden {window['offset_ms']} ms zur Drohnenzeit addiert. "
        "Zeitliche Zuordnung zu den Records ist näherungsweise. RGB und Wärmebild "
        "sind räumlich nicht kalibriert. Eine Wärmequelle darf nur bei klarer "
        "Szenenübereinstimmung einem sichtbaren Objekt zugeordnet werden."
    )
    if len(images) < 2 * len(points):
        context += " Einige Kamerabilder fehlen. Kennzeichne den Befund als eingeschränkt."
    if not records:
        context += " Für den Clip liegen keine AI Records vor."
    update_status("running", 4, "Bildansicht vorbereiten …")
    report, preview = describe_scene(api_key, records, images, context)
    return {
        "report": report,
        "image_preview": preview,
        "image_sources": list(images),
        "image_requested_at": timestamp(points[0]),
        "record_count": len(records),
        "window": window,
    }


def request_report(api_key, prompt, images):
    update_status("running", 4, "OpenRouter wertet die Szene aus (bis zu 35 Sekunden) …")
    content = [{"type": "text", "text": prompt}]
    for label, image in images.items():
        content.extend([
            {"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": image}},
        ])

    request = Request(
        MODEL_URL,
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1200,
            "reasoning": {"enabled": False},
        }).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=35) as response:
            payload = json.load(response)
    except HTTPError as error:
        error.close()
        raise openrouter_error(error.code) from error
    except (URLError, TimeoutError) as error:
        raise AnalysisError(502, "Die Verbindung zu OpenRouter ist fehlgeschlagen.") from error
    except ValueError as error:
        raise AnalysisError(502, "OpenRouter hat keine gültige JSON-Antwort geliefert.") from error

    try:
        choice = next(iter(payload.get("choices") or []), {})
        provider_error = payload.get("error") or choice.get("error")
        if provider_error:
            code = provider_error.get("code")
            if type(code) is int:
                raise openrouter_error(code, from_response_body=True)
            raise AnalysisError(502, "OpenRouter meldet einen Fehler bei der Modellauswertung.")
        report = choice["message"]["content"]
    except (AttributeError, KeyError, TypeError) as error:
        raise AnalysisError(502, "OpenRouter hat keinen verwertbaren Analysebericht geliefert.") from error
    if not isinstance(report, str) or not report.strip():
        if choice.get("finish_reason") == "length":
            raise AnalysisError(502, "Das Modell hat das Ausgabelimit erreicht, bevor es einen Bericht erzeugt hat.")
        raise AnalysisError(502, "OpenRouter hat keinen Analysebericht geliefert.")
    return report.strip()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/analyze/status":
            self.reply(200, analysis_status())
        else:
            self.reply(404, {"error": "Unbekannter Endpunkt."})

    def do_POST(self):
        global STARTED_AT
        if self.path != "/api/analyze":
            self.reply(404, {"error": "Unbekannter Endpunkt."})
            return
        if self.headers.get("X-Analysis-Request") != "1":
            self.reply(403, {"error": "Ungültige Analyseanfrage."})
            return
        now_ms = time_ns() // 1_000_000
        end_ms = now_ms - RECORDING_DELAY_SECONDS * 1000
        window = {"start_ms": end_ms - WINDOW_SECONDS * 1000, "end_ms": end_ms,
                  "offset_ms": 0, "path": None}
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 2048:
                raise ValueError
            if length:
                selection = json.loads(self.rfile.read(length))
                start, end, offset = (selection[key] for key in ("start_ms", "end_ms", "offset_ms"))
                path = selection["path"]
                if (any(type(value) is not int for value in (start, end, offset))
                        or not 0 <= start < end <= now_ms or end - start > 600_000
                        or path not in ("drone", "thermal")):
                    raise ValueError
                window = {"start_ms": start, "end_ms": end, "offset_ms": offset, "path": path}
        except (ValueError, KeyError, TypeError):
            self.reply(400, {"error": "Ungültiger Aufnahmezeitraum."})
            return
        if not ANALYSIS_LOCK.acquire(blocking=False):
            self.reply(409, {"error": "Eine Auswertung läuft bereits."})
            return
        with STATUS_LOCK:
            STARTED_AT = monotonic()
            STATUS.update(state="running", step=0, message="Analyse gestartet …",
                          window=window, request_id=self.headers.get("X-Analysis-Id"))
        try:
            result = analyze(os.getenv("OPENROUTER_API_KEY", "").strip(), window)
        except AnalysisError as error:
            update_status("error", analysis_status()["step"], str(error))
            self.reply(error.status, {"error": str(error), "window": window})
        except Exception:
            LOGGER.exception("Local analysis failed")
            update_status("error", analysis_status()["step"], "Die Basisstation konnte die Analysedaten nicht lesen.")
            self.reply(500, {"error": "Die Basisstation konnte die Analysedaten nicht lesen."})
        else:
            update_status("done", 5, "Analyse abgeschlossen.")
            LOGGER.info("Analysis completed in %.1f seconds", monotonic() - STARTED_AT)
            self.reply(200, result)
        finally:
            ANALYSIS_LOCK.release()

    def reply(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    LOGGER.info("Analysis service listening on port 8000")
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
