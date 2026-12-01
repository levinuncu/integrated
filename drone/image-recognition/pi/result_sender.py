
"""Reliably send stored detection results to the base station."""

import logging
from threading import Event, Thread

import zmq

from record_buffer import RecordBuffer


logger = logging.getLogger(__name__)


class ResultSender:
    def __init__(self, records: RecordBuffer, address: str) -> None:
        self._records = records
        self._address = address
        self._stop_requested = Event()
        self._thread = Thread(
            target=self._run,
            name="result-sender",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop_requested.set()
        self._thread.join(timeout=3)

    def _run(self) -> None:
        acknowledged_ids: set[str] = set()

        context = zmq.Context()

        try:
            while not self._stop_requested.is_set():
                records = self._records.snapshot()

                current_ids = {
                    self._record_id(record)
                    for record in records
                }
                acknowledged_ids.intersection_update(current_ids)

                for record in records:
                    if self._stop_requested.is_set():
                        break

                    record_id = self._record_id(record)

                    if record_id in acknowledged_ids:
                        continue

                    payload = {**record, "record_id": record_id}

                    try:
                        accepted = self._send(context, payload)
                    except zmq.ZMQError as error:
                        logger.warning(
                            "Base station unavailable: %s",
                            error,
                        )
                        self._stop_requested.wait(2)
                        break

                    if not accepted:
                        logger.warning(
                            "Base station did not acknowledge %s",
                            record_id,
                        )
                        self._stop_requested.wait(2)
                        break

                    acknowledged_ids.add(record_id)

                self._stop_requested.wait(0.5)

        finally:
            context.term()

    def _send(self, context: zmq.Context, record: dict) -> bool:
        # A new REQ socket allows a clean retry after a timeout.
        socket = context.socket(zmq.REQ)

        try:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDTIMEO, 1000)
            socket.setsockopt(zmq.RCVTIMEO, 2000)

            socket.connect(self._address)
            socket.send_json(record)

            response = socket.recv_json()

            return (
                response.get("accepted") is True
                and response.get("record_id") == record["record_id"]
            )

        finally:
            socket.close(linger=0)

    @staticmethod
    def _record_id(record: dict) -> str:
        return str(
            record.get("record_id")
            or f"{record['timestamp_ns']}:{record['frame_id']}"
        )
