"""Hold a single simulated drone mission and expose its command and status API."""

import json
import math
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import compare_digest
from threading import Lock


class MissionConflict(Exception):
    pass


def identifier(body, key):
    value = body.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 100:
        raise ValueError(f"{key} must be a non-empty string of at most 100 characters.")
    return value


def goal_from(body):
    goal = body.get("goal")
    if not isinstance(goal, dict):
        raise ValueError("goal must contain map_id, x and y.")
    map_id = identifier(goal, "map_id")
    coordinates = []
    for axis in ("x", "y"):
        value = goal.get(axis)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"goal.{axis} must be a finite number.")
        coordinates.append(value)
    x, y = coordinates
    return {"map_id": map_id, "x": x, "y": y}


class MissionStore:
    TRANSITIONS = {
        "started": ("start_requested", "flying"),
        "arrived": ("flying", "arrived"),
        "returning": ("return_requested", "returning"),
        "home": ("returning", "home"),
    }

    def __init__(self):
        self._lock = Lock()
        self._mission = None
        self._seen_ids = set()
        self._applied_events = set()

    def current(self):
        with self._lock:
            return self._mission

    def start(self, mission_id, goal):
        with self._lock:
            mission = self._mission
            if mission_id in self._seen_ids:
                if mission and mission["mission_id"] == mission_id and mission["goal"] == goal:
                    return mission
                raise MissionConflict("This mission ID has already been used.")
            if mission and mission["state"] != "home":
                raise MissionConflict("A mission is already active.")

            self._seen_ids.add(mission_id)
            self._applied_events.clear()
            return self._set_state("start_requested", mission_id=mission_id, goal=goal)

    def request_return(self, mission_id):
        with self._lock:
            mission = self._require_mission(mission_id)
            if mission["state"] in ("return_requested", "returning", "home"):
                return mission
            if mission["state"] != "arrived":
                raise MissionConflict("The drone has not reported arrival.")
            return self._set_state("return_requested")

    def report(self, mission_id, event):
        if event not in self.TRANSITIONS:
            raise ValueError("Unknown drone event.")
        previous, next_state = self.TRANSITIONS[event]
        with self._lock:
            mission = self._require_mission(mission_id)
            if event in self._applied_events:
                return mission
            if mission["state"] != previous:
                raise MissionConflict("This event is out of order.")
            self._applied_events.add(event)
            return self._set_state(next_state)

    def _require_mission(self, mission_id):
        if not self._mission or self._mission["mission_id"] != mission_id:
            raise MissionConflict("The mission ID does not match the current mission.")
        return self._mission

    def _set_state(self, state, **fields):
        self._mission = {**(self._mission or {}), **fields, "state": state}
        return self._mission


class MissionApi(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self._authorized():
            return
        if self.path != "/mission":
            self._reply(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint."})
            return
        self._reply(HTTPStatus.OK, {"mission": self.server.missions.current()})

    def do_POST(self):
        if not self._authorized():
            return
        if self.path not in ("/mission/start", "/mission/return", "/mission/events"):
            self._reply(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint."})
            return
        try:
            self.connection.settimeout(5)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Expected a JSON body of up to 4096 bytes.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")

            mission_id = identifier(body, "mission_id")
            missions = self.server.missions
            if self.path == "/mission/start":
                mission = missions.start(mission_id, goal_from(body))
            elif self.path == "/mission/return":
                mission = missions.request_return(mission_id)
            else:
                mission = missions.report(mission_id, identifier(body, "event"))
        except MissionConflict as error:
            self._reply(HTTPStatus.CONFLICT, {"error": str(error)})
        except (ValueError, OverflowError, TimeoutError) as error:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        else:
            self._reply(HTTPStatus.OK, {"mission": mission})

    def _authorized(self):
        authorization = self.headers.get("Authorization", "").encode("utf-8")
        if compare_digest(authorization, self.server.authorization):
            return True
        self._reply(HTTPStatus.UNAUTHORIZED, {"error": "Invalid demo token."})
        return False

    def _reply(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    token = os.environ.get("MISSION_DEMO_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set MISSION_DEMO_TOKEN to run the mission demo.")
    port = int(os.environ.get("MISSION_DEMO_PORT", "8010"))
    with ThreadingHTTPServer(("0.0.0.0", port), MissionApi) as server:
        server.missions = MissionStore()
        server.authorization = f"Bearer {token}".encode("utf-8")
        server.serve_forever()


if __name__ == "__main__":
    main()
