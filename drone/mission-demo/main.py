"""Poll for mission commands and simulate the drone's acknowledgements."""

import json
import logging
import os
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base_url, token, path, body=None):
    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    with urlopen(Request(f"{base_url}{path}", data=data, headers=headers), timeout=3) as response:
        return json.load(response)["mission"]


def run(base_url, token):
    current_step = None
    entered_at = monotonic()
    events = {
        "start_requested": ("started", 0),
        "flying": ("arrived", 3),
        "return_requested": ("returning", 0),
        "returning": ("home", 3),
    }
    while True:
        try:
            mission = request(base_url, token, "/mission")
            if mission is None:
                current_step = None
            else:
                step = (mission["mission_id"], mission["state"])
                if step != current_step:
                    current_step = step
                    entered_at = monotonic()
                    logging.info("Simulation: %s (%s)", mission["state"], mission["mission_id"])
                    if mission["state"] == "start_requested":
                        logging.info("Simulation target: %s", mission["goal"])
                if mission["state"] in events:
                    event, delay = events[mission["state"]]
                    if monotonic() - entered_at >= delay:
                        request(base_url, token, "/mission/events", {
                            "mission_id": mission["mission_id"],
                            "event": event,
                        })
        except HTTPError as error:
            # A command may have advanced while this request was in flight.
            if error.code != 409:
                logging.warning("Mission API returned HTTP %s", error.code)
            error.close()
        except (OSError, ValueError, KeyError) as error:
            logging.warning("Cannot read mission status: %s", error)
        sleep(0.5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    demo_token = os.environ.get("MISSION_DEMO_TOKEN", "").strip()
    if not demo_token:
        raise SystemExit("Set MISSION_DEMO_TOKEN to run the mission demo.")
    url = os.environ.get("MISSION_DEMO_URL", "http://host.docker.internal:8010")
    run(url.rstrip("/"), demo_token)
