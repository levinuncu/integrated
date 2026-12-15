
"""Receive AI results, store them and broadcast live detections."""

import asyncio
import json
import os
import signal
from pathlib import Path
from time import time_ns

import websockets
import zmq
import zmq.asyncio

from record_buffer import RecordBuffer


class ResultReceiver:
    def __init__(
        self,
        port: int = 5005,
        websocket_port: int = 8765,
        keep_seconds: int = 600,
    ) -> None:
        self._port = port
        self._websocket_port = websocket_port
        self._stop_requested = asyncio.Event()
        self._clients = set()

        self._records = RecordBuffer(
            directory=Path("/records"),
            keep_records=12000,
            keep_seconds=keep_seconds,
        )

    async def run(self) -> None:
        self._register_stop_signals()

        context = zmq.asyncio.Context()
        receiver = context.socket(zmq.REP)

        receiver.setsockopt(zmq.LINGER, 0)
        receiver.bind(f"tcp://0.0.0.0:{self._port}")

        try:
            async with websockets.serve(
                self._handle_browser,
                "0.0.0.0",
                self._websocket_port,
            ):
                print(
                    f"ZeroMQ listening on :{self._port}, "
                    f"WebSocket on :{self._websocket_port}",
                    flush=True,
                )

                await self._receive_results(receiver)

        finally:
            receiver.close(linger=0)
            context.term()

    async def _receive_results(self, receiver: zmq.asyncio.Socket) -> None:
        while not self._stop_requested.is_set():
            if not await receiver.poll(timeout=500):
                self._records.prune()
                continue

            try:
                record = await receiver.recv_json()
            except (ValueError, TypeError):
                await receiver.send_json({"accepted": False})
                continue

            response, is_new = self._store_record(record)

            # Acknowledge after the record has been persisted.
            await receiver.send_json(response)

            if is_new and self._is_recent(record):
                self._broadcast(record)

    def _store_record(self, record: object) -> tuple[dict, bool]:
        if not isinstance(record, dict):
            return {"accepted": False}, False

        record_id = record.get("record_id")
        timestamp_ns = record.get("timestamp_ns")

        if (
            not isinstance(record_id, str)
            or not record_id
            or type(timestamp_ns) is not int
        ):
            return {"accepted": False, "record_id": record_id}, False

        if self._records.contains_id(record_id):
            return {"accepted": True, "record_id": record_id}, False

        # Base station clock at arrival. The recordings page uses it to
        # estimate the clock difference between drone and base station.
        record["received_at_ns"] = time_ns()

        try:
            saved = self._records.append(record)
        except (OSError, ValueError, TypeError) as error:
            print(f"Failed to save result: {error}", flush=True)
            saved = False

        if saved:
            print(
                f"Stored frame #{record.get('frame_id')}, "
                f"persons={record.get('person_count')}",
                flush=True,
            )

        return {"accepted": saved, "record_id": record_id}, saved

    async def _handle_browser(self, websocket) -> None:
        self._clients.add(websocket)

        try:
            await websocket.wait_closed()
        finally:
            self._clients.discard(websocket)

    def _broadcast(self, record: dict) -> None:
        if self._clients:
            websockets.broadcast(
                self._clients,
                json.dumps(record, allow_nan=False),
            )

    @staticmethod
    def _is_recent(record: dict) -> bool:
        # Old results recovered after a WLAN outage belong in storage,
        # but should not appear as current detections.
        age_ns = time_ns() - record["timestamp_ns"]
        return -5_000_000_000 <= age_ns <= 5_000_000_000

    def _register_stop_signals(self) -> None:
        loop = asyncio.get_running_loop()

        for stop_signal in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(
                stop_signal,
                self._stop_requested.set,
            )


def main() -> None:
    receiver = ResultReceiver(
        port=int(os.getenv("RESULT_PORT", "5005")),
        websocket_port=int(os.getenv("RESULT_WEBSOCKET_PORT", "8765")),
        keep_seconds=int(os.getenv("RESULT_KEEP_SECONDS", "600")),
    )

    asyncio.run(receiver.run())


if __name__ == "__main__":
    main()
