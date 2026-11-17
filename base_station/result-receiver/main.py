
"""Receive detection results and keep a persistent 10-minute buffer."""

import os
import signal
from pathlib import Path
from threading import Event

import zmq

from record_buffer import RecordBuffer


class ResultReceiver:
    def __init__(
        self,
        port: int = 5005,
        keep_seconds: int = 600,
    ) -> None:
        self._port = port
        self._stop_requested = Event()
        self._records = RecordBuffer(
            directory=Path("/records"),
            keep_records=12000,
            keep_seconds=keep_seconds,
        )

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._request_stop)
        signal.signal(signal.SIGTERM, self._request_stop)

        context = zmq.Context()
        server = context.socket(zmq.REP)

        server.setsockopt(zmq.RCVTIMEO, 500)
        server.setsockopt(zmq.LINGER, 0)
        server.bind(f"tcp://0.0.0.0:{self._port}")

        print(
            f"Receiving detection results on port {self._port}",
            flush=True,
        )

        try:
            while not self._stop_requested.is_set():
                try:
                    record = server.recv_json()
                except zmq.Again:
                    self._records.prune()
                    continue
                except ValueError:
                    server.send_json({"accepted": False})
                    continue

                response = self._store_record(record)
                server.send_json(response)

        finally:
            server.close(linger=0)
            context.term()

    def _store_record(self, record: dict) -> dict:
        if not isinstance(record, dict):
            return {"accepted": False}

        record_id = record.get("record_id")

        if (
            not isinstance(record_id, str)
            or not record_id
            or not isinstance(record.get("timestamp_ns"), int)
        ):
            return {
                "accepted": False,
                "record_id": record_id,
            }

        if self._records.contains_id(record_id):
            return {
                "accepted": True,
                "record_id": record_id,
            }

        try:
            saved = self._records.append(record)
        except OSError as error:
            print(f"Cannot save result: {error}", flush=True)
            saved = False

        if saved:
            print(
                f"Stored frame #{record.get('frame_id')}, "
                f"persons={record.get('person_count')}",
                flush=True,
            )

        return {
            "accepted": saved,
            "record_id": record_id,
        }

    def _request_stop(self, *_args) -> None:
        self._stop_requested.set()


def main() -> None:
    ResultReceiver(
        port=int(os.getenv("RESULT_PORT", "5005")),
        keep_seconds=int(os.getenv("RESULT_KEEP_SECONDS", "600")),
    ).run()


if __name__ == "__main__":
    main()
