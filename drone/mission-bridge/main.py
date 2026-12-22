"""Relay operator commands and navigation state between HTTP and the local Unix socket."""

import asyncio
import json
import logging
import math
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


MAX_LINE = 16 * 1024
REQUEST_TIMEOUT = 3
ACTIVE_STATES = {"start_accepted", "arrived", "return_accepted"}
MISSION_STATES = ACTIVE_STATES | {"home", "failed"}


class CommandUnavailable(Exception):
    pass


def identifier(message, name):
    value = message.get(name)
    if not isinstance(value, str) or not value.strip() or len(value) > 100:
        raise ValueError(f"Invalid {name}.")
    return value


def coordinates(message):
    if not isinstance(message, dict):
        raise ValueError("Expected x, y and z.")
    position = {axis: message.get(axis) for axis in "xyz"}
    if not all(type(value) in (float, int) and math.isfinite(value) for value in position.values()):
        raise ValueError("Expected finite x, y and z.")
    return position


def parse_room(message):
    room_id = identifier(message, "room_id")
    size = coordinates(message.get("size"))
    if min(size.values()) <= 0 or not isinstance(message.get("beacons"), list):
        raise ValueError("Invalid room dimensions or beacons.")
    beacons = []
    beacon_ids = set()
    for beacon in message["beacons"]:
        point = coordinates(beacon)
        name = identifier(beacon, "id")
        if name in beacon_ids or not all(0 <= point[axis] <= size[axis] for axis in "xyz"):
            raise ValueError("Beacon ID is repeated or its position is outside the room.")
        beacon_ids.add(name)
        beacons.append({"id": name, **point})
    return {"room_id": room_id, "size": size, "beacons": beacons}


def error_message(message):
    error = message.get("error")
    if not isinstance(error, dict):
        raise ValueError("Missing navigation error.")
    code = identifier(error, "code")
    detail = error.get("message")
    if not isinstance(detail, str) or not detail.strip():
        raise ValueError("Missing navigation error message.")
    return {"code": code, "message": detail[:500]}


async def read_message(reader):
    line = await reader.readline()
    if not line:
        raise ConnectionError("Navigation closed the socket.")
    if len(line) > MAX_LINE or not line.endswith(b"\n"):
        raise ValueError("Invalid navigation message length.")
    message = json.loads(line.decode("utf-8"))
    if not isinstance(message, dict) or type(message.get("v")) is not int or message["v"] != 1:
        raise ValueError("Expected a navigation protocol v1 message.")
    return message


class Navigation:
    def __init__(self, path):
        self.path = path
        self.room = None
        self.mission = None
        self.online = False
        self.ready = False
        self.writer = None
        self.request_lock = asyncio.Lock()
        self.outstanding = None

    def snapshot(self):
        return {
            "room": self.room,
            "mission": self.mission,
            "navigation_online": self.online,
            "ready_for_start": self.online and self.ready,
        }

    async def maintain(self):
        while True:
            listener = None
            writer = None
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(self.path, limit=MAX_LINE), REQUEST_TIMEOUT
                )
                self.writer = writer
                first = await asyncio.wait_for(read_message(reader), REQUEST_TIMEOUT)
                if first.get("type") != "room":
                    raise ValueError("Expected room as the first navigation message.")
                self.room = parse_room(first)
                listener = asyncio.create_task(self.listen(reader))
                while True:
                    await self.exchange({"v": 1, "type": "get_status", "request_id": str(uuid4())})
                    done, _ = await asyncio.wait({listener}, timeout=1.5)
                    if done:
                        await listener
            except (OSError, ValueError, OverflowError, asyncio.TimeoutError) as error:
                logging.warning("Navigation unavailable: %s", error or "response timed out")
            finally:
                self.online = False
                self.ready = False
                self.writer = None
                if listener:
                    listener.cancel()
                    await asyncio.gather(listener, return_exceptions=True)
                if writer:
                    writer.close()
            await asyncio.sleep(1)

    async def listen(self, reader):
        try:
            while True:
                message = await read_message(reader)
                kind = message.get("type")
                if kind == "room":
                    room = parse_room(message)
                    if room != self.room:
                        self.room = room
                        self.online = False
                        self.ready = False
                elif kind == "event":
                    self.apply_event(message)
                elif self.outstanding:
                    command, reply = self.outstanding
                    if message.get("request_id") == command["request_id"] and not reply.done():
                        self.apply_reply(command, message)
                        reply.set_result(message)
        finally:
            self.online = False
            self.ready = False
            if self.outstanding:
                _, reply = self.outstanding
                if not reply.done():
                    reply.set_exception(ConnectionError("Navigation connection was interrupted."))

    def apply_reply(self, command, message):
        kind = message.get("type")
        if command["type"] == "get_status":
            if kind != "status" or "mission" not in message or type(message.get("ready_for_start")) is not bool:
                raise ValueError("Invalid navigation status response.")
            mission = message["mission"]
            if mission is not None:
                if not isinstance(mission, dict):
                    raise ValueError("Invalid mission in navigation status.")
                state = identifier(mission, "state")
                if state not in MISSION_STATES:
                    raise ValueError("Invalid state in navigation status.")
                mission = {
                    "mission_id": identifier(mission, "mission_id"),
                    "room_id": identifier(mission, "room_id"),
                    "goal": coordinates(mission.get("goal")),
                    "state": state,
                    **({"error": error_message(mission)} if state == "failed" else {}),
                }
            self.mission = mission
            self.ready = message["ready_for_start"]
            self.online = True
            return

        if message.get("mission_id") != command["mission_id"] or kind not in ("ack", "error"):
            raise ValueError("Invalid navigation command reply.")
        if kind == "error":
            error_message(message)
        elif command["type"] == "start":
            self.mission = {key: command[key] for key in ("mission_id", "room_id", "goal")}
            self.mission["state"] = "start_accepted"
            self.ready = False
        else:
            self.mission = {**self.mission, "state": "return_accepted"}

    def apply_event(self, message):
        if not self.mission or message.get("mission_id") != self.mission["mission_id"]:
            return
        event = message.get("event")
        state = self.mission["state"]
        if event == "arrived" and state == "start_accepted":
            self.mission = {**self.mission, "state": "arrived"}
        elif event == "home" and state == "return_accepted":
            self.mission = {**self.mission, "state": "home"}
            self.ready = True
        elif event == "failed" and state in ACTIVE_STATES:
            self.mission = {**self.mission, "state": "failed", "error": error_message(message)}
            self.ready = False

    async def exchange(self, command):
        async with self.request_lock:
            writer = self.writer
            action = command["type"]
            if action != "get_status":
                if not self.online or writer is None or writer.is_closing():
                    raise CommandUnavailable("Die Navigation ist nicht verbunden.")
                if action == "start":
                    if not self.ready or command["room_id"] != self.room["room_id"] or (
                        self.mission and self.mission["state"] in ACTIVE_STATES
                    ):
                        raise CommandUnavailable("Der Raum oder die Startbereitschaft hat sich geändert.")
                elif not self.mission or self.mission["mission_id"] != command["mission_id"] or (
                    self.mission["state"] != "arrived"
                ):
                    raise CommandUnavailable("Die Navigation meldet keine Ankunft für diese Mission.")
            if writer is None or writer.is_closing():
                raise ConnectionError("Navigation socket is offline.")
            reply = asyncio.get_running_loop().create_future()
            self.outstanding = (command, reply)
            try:
                writer.write(json.dumps(command, allow_nan=False).encode() + b"\n")
                await asyncio.wait_for(writer.drain(), REQUEST_TIMEOUT)
                return await asyncio.wait_for(reply, REQUEST_TIMEOUT)
            except (OSError, asyncio.TimeoutError):
                self.online = False
                writer.close()
                raise
            finally:
                self.outstanding = None
                reply.cancel()

    async def execute(self, command):
        result = {"request_id": command["request_id"]}
        try:
            reply = await self.exchange(command)
        except CommandUnavailable as error:
            return {**result, "error": str(error)}
        except (OSError, asyncio.TimeoutError):
            return {**result, "uncertain": True, "error": "Navigation hat den Befehl nicht bestätigt."}
        if reply["type"] == "error":
            return {**result, "error": reply["error"]["message"]}
        return result


def sync(base_url, token, snapshot):
    request = Request(f"{base_url}/link", data=json.dumps(snapshot, allow_nan=False).encode(),
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
        return json.load(response)["command"]


async def relay(navigation, url, token):
    session = str(uuid4())
    result = None
    while True:
        try:
            snapshot = {**navigation.snapshot(), "session": session, "result": result}
            command = await asyncio.to_thread(sync, url, token, snapshot)
            result = await navigation.execute(command) if command else None
        except HTTPError as error:
            logging.warning("Base station returned HTTP %s", error.code)
            error.close()
        except (OSError, ValueError, KeyError) as error:
            logging.warning("Cannot reach base station: %s", error)
        await asyncio.sleep(0.5)


async def run(path, url, token):
    navigation = Navigation(path)
    await asyncio.gather(navigation.maintain(), relay(navigation, url, token))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    token = os.environ.get("MISSION_LINK_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set MISSION_LINK_TOKEN to run the navigation bridge.")
    path = os.environ.get("NAVIGATION_SOCKET", "/run/integrated-sensors/navigation.sock")
    url = os.environ.get("MISSION_CONTROL_URL", "http://host.docker.internal:8011")
    asyncio.run(run(path, url.rstrip("/"), token))
