"""Operator API and command handoff to the drone's outbound HTTP connection."""

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import compare_digest
from threading import Lock
from time import monotonic
from uuid import uuid4


LINK_TIMEOUT = 5
COMMAND_TIMEOUT = 8
ACTIVE_STATES = {"start_accepted", "arrived", "return_accepted"}
MISSION_STATES = ACTIVE_STATES | {"home", "failed"}


class Conflict(Exception):
    pass


class MissionControl:
    def __init__(self):
        self.lock = Lock()
        self.session = None
        self.last_contact = None
        self.snapshot = {}
        self.pending = None
        self.notice = None
        self.uncertain = False

    def _link_online(self):
        return self.last_contact is not None and monotonic() - self.last_contact < LINK_TIMEOUT

    def _expire_command(self):
        if self.pending and monotonic() >= self.pending["expires_at"]:
            self.notice = "Die Drohne hat den Befehl nicht bestätigt. Der Status wird abgeglichen."
            command = self.pending["command"]
            mission = self.snapshot.get("mission")
            if self.pending["sent"] and command["type"] == "start":
                self.uncertain |= not mission or mission["mission_id"] != command["mission_id"]
            self.pending = None

    def _status(self):
        link_online = self._link_online()
        navigation_online = link_online and self.snapshot.get("navigation_online", False)
        mission = self.snapshot.get("mission")
        idle = not mission or mission["state"] not in ACTIVE_STATES
        ready = navigation_online and self.snapshot.get("room") and self.snapshot.get("ready_for_start") and idle
        return {
            "room": self.snapshot.get("room"),
            "mission": mission,
            "link_online": link_online,
            "navigation_online": navigation_online,
            "can_start": bool(ready and not self.pending and not self.uncertain),
            "can_return": bool(navigation_online and not self.pending and mission
                               and mission["state"] == "arrived"),
            "can_confirm": bool(ready and not self.pending and self.uncertain),
            "pending": self.pending["command"]["type"] if self.pending else None,
            "notice": self.notice,
        }

    def status(self):
        with self.lock:
            self._expire_command()
            return self._status()

    def sync(self, body):
        session = body.get("session")
        if not isinstance(session, str) or not session:
            raise ValueError("Sitzungskennung der Drohne fehlt.")
        online = body.get("navigation_online")
        ready = body.get("ready_for_start")
        room = body.get("room")
        mission = body.get("mission")
        if type(online) is not bool or type(ready) is not bool or (online and room is None):
            raise ValueError("Ungültiger Navigationsstatus.")
        if room is not None and (not isinstance(room, dict) or not isinstance(room.get("room_id"), str)
                                 or not isinstance(room.get("size"), dict)):
            raise ValueError("Ungültige Raumdaten.")
        if mission is not None and (not isinstance(mission, dict) or not isinstance(mission.get("mission_id"), str)
                                    or not isinstance(mission.get("state"), str)
                                    or mission["state"] not in MISSION_STATES):
            raise ValueError("Ungültiger Missionsstatus.")

        with self.lock:
            if self._link_online() and session != self.session:
                raise Conflict("Eine Drohne ist bereits verbunden.")
            if self.pending and session != self.session:
                self.uncertain |= self.pending["sent"] and self.pending["command"]["type"] == "start"
                self.pending = None
                self.notice = "Die Drohnenverbindung wurde neu aufgebaut."
            same_session = session == self.session
            self.session = session
            self.last_contact = monotonic()

            old_mission = self.snapshot.get("mission")
            if online:
                if mission is None and old_mission and old_mission["state"] in ACTIVE_STATES:
                    self.uncertain = True
                    self.notice = "Die Navigation kennt die laufende Mission nicht mehr."
                if mission is not None and mission["state"] in ACTIVE_STATES:
                    self.uncertain = False
                self.snapshot = {"navigation_online": online, "ready_for_start": ready, "room": room, "mission": mission}
            else:
                self.snapshot = {**self.snapshot, "navigation_online": False}
                if same_session and mission is not None:
                    self.snapshot.update(mission=mission, room=body.get("room"))

            result = body.get("result")
            if self.pending and isinstance(result, dict):
                command = self.pending["command"]
                if result.get("request_id") == command["request_id"]:
                    self.notice = result.get("error")
                    if result.get("uncertain") and command["type"] == "start":
                        self.uncertain = not mission or mission["mission_id"] != command["mission_id"]
                    self.pending = None
            self._expire_command()
            if not self.pending or self.pending["sent"] or not self.snapshot.get("navigation_online"):
                return {"command": None}

            command = self.pending["command"]
            if command["type"] == "start":
                valid = (not self.uncertain and self.snapshot.get("ready_for_start")
                         and (not mission or mission["state"] not in ACTIVE_STATES) and self.snapshot.get("room")
                         and command["room_id"] == self.snapshot["room"]["room_id"])
            else:
                valid = (mission and mission["state"] == "arrived"
                         and command["mission_id"] == mission["mission_id"])
            if not valid:
                self.notice = "Der Raum oder der Missionsstatus hat sich geändert."
                self.pending = None
                return {"command": None}
            self.pending["sent"] = True
            return {"command": command}

    def command(self, action, body):
        with self.lock:
            self._expire_command()
            status = self._status()
            if action == "confirm":
                if not status["can_confirm"]:
                    raise Conflict("Der Status kann gerade nicht freigegeben werden.")
                self.uncertain = False
                self.notice = None
                return self._status()

            command = {"v": 1, "type": action, "request_id": str(uuid4())}
            if action == "start":
                if not status["can_start"]:
                    raise Conflict("Die Navigation ist gerade nicht startbereit.")
                room = status["room"]
                if not room or body.get("room_id") != room["room_id"]:
                    raise Conflict("Der Raum hat sich geändert. Bitte einen neuen Pin setzen.")
                goal = body.get("goal")
                if not isinstance(goal, dict):
                    raise ValueError("Zielkoordinaten fehlen.")
                position = {axis: goal.get(axis) for axis in "xyz"}
                if not all(type(value) in (float, int) and 0 <= value <= room["size"][axis]
                           for axis, value in position.items()):
                    raise ValueError("Das Ziel liegt außerhalb der Raumgrenzen.")
                command.update(mission_id=str(uuid4()), room_id=room["room_id"], goal=position)
            else:
                if not status["can_return"] or body.get("mission_id") != status["mission"]["mission_id"]:
                    raise Conflict("Die aktuelle Mission hat das Ziel noch nicht erreicht.")
                command.update(mission_id=body["mission_id"])
            self.notice = None
            self.pending = {"command": command, "expires_at": monotonic() + COMMAND_TIMEOUT, "sent": False}
            return self._status()


class MissionApi(BaseHTTPRequestHandler):
    OPERATOR_COMMANDS = {
        "/api/navigation/start": "start",
        "/api/navigation/return": "return_home",
        "/api/navigation/confirm": "confirm",
    }

    def do_GET(self):
        if self.path != "/api/navigation/status":
            self.reply(404, {"error": "Unbekannter Endpunkt."})
        elif self.authorized(self.server.operator_key):
            self.reply(200, self.server.control.status())

    def do_POST(self):
        is_link = self.path == "/link"
        if not is_link and self.path not in self.OPERATOR_COMMANDS:
            self.reply(404, {"error": "Unbekannter Endpunkt."})
            return
        if not self.authorized(self.server.link_key if is_link else self.server.operator_key):
            return
        try:
            self.connection.settimeout(4)
            max_size = 64 * 1024 if is_link else 4096
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= max_size:
                raise ValueError("Ungültige Nachrichtenlänge.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("JSON-Objekt erwartet.")
            if is_link:
                result = self.server.control.sync(body)
            else:
                result = self.server.control.command(self.OPERATOR_COMMANDS[self.path], body)
        except Conflict as error:
            self.reply(409, {"error": str(error)})
        except (ValueError, KeyError, TypeError, TimeoutError) as error:
            self.reply(400, {"error": str(error)})
        else:
            self.reply(200, result)

    def authorized(self, key):
        auth = self.headers.get("Authorization", "").encode()
        if compare_digest(auth, key):
            return True
        self.reply(401, {"error": "Zugangsschlüssel fehlt oder ist ungültig."})
        return False

    def reply(self, status, result):
        payload = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_request(self, code="-", size="-"):
        if self.path not in ("/link", "/api/navigation/status") or str(code) != "200":
            super().log_request(code, size)


def main():
    operator = os.environ.get("MISSION_OPERATOR_TOKEN", "").strip()
    link = os.environ.get("MISSION_LINK_TOKEN", "").strip()
    if not operator or not link or operator == link:
        raise SystemExit("Set distinct MISSION_OPERATOR_TOKEN and MISSION_LINK_TOKEN values.")
    port = int(os.environ.get("MISSION_CONTROL_PORT", "8011"))
    with ThreadingHTTPServer(("0.0.0.0", port), MissionApi) as server:
        server.operator_key = f"Bearer {operator}".encode()
        server.link_key = f"Bearer {link}".encode()
        server.control = MissionControl()
        server.serve_forever()


if __name__ == "__main__":
    main()
