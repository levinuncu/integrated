
"""Receive the drone's RTP video stream and forward it to MediaMTX."""

import os
import signal
from threading import Event

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst


class VideoReceiver:
    def __init__(
        self,
        port: int = 5004,
        relay_host: str = "media-server",
        relay_port: int = 5006,
    ) -> None:
        Gst.init(None)

        self._port = port
        self._relay_host = relay_host
        self._relay_port = relay_port
        self._stop_requested = Event()

        self._pipeline = Gst.Pipeline.new("base-video-receiver")
        self._build_pipeline()

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._request_stop)
        signal.signal(signal.SIGTERM, self._request_stop)

        try:
            result = self._pipeline.set_state(Gst.State.PLAYING)

            if result == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError("Cannot start the RTP receiver")

            print(
                f"Receiving RTP on port {self._port}, "
                f"forwarding to {self._relay_host}:{self._relay_port}",
                flush=True,
            )

            bus = self._pipeline.get_bus()

            while not self._stop_requested.is_set():
                message = bus.timed_pop_filtered(
                    Gst.SECOND,
                    Gst.MessageType.ERROR | Gst.MessageType.EOS,
                )

                if message is None:
                    continue

                if message.type == Gst.MessageType.ERROR:
                    error, details = message.parse_error()
                    raise RuntimeError(
                        f"GStreamer: {error.message} ({details})"
                    )

                if message.type == Gst.MessageType.EOS:
                    break

        finally:
            self._pipeline.set_state(Gst.State.NULL)

    def _request_stop(self, *_args) -> None:
        self._stop_requested.set()

    def _build_pipeline(self) -> None:
        source = self._add("udpsrc", "drone-rtp-input")
        source.set_property("address", "0.0.0.0")
        source.set_property("port", self._port)
        source.set_property("reuse", False)
        source.set_property(
            "caps",
            Gst.Caps.from_string(
                "application/x-rtp,"
                "media=(string)video,"
                "clock-rate=(int)90000,"
                "encoding-name=(string)H264,"
                "payload=(int)96"
            ),
        )

        jitter = self._add("rtpjitterbuffer", "wifi-jitter-buffer")
        jitter.set_property("latency", 100)

        depayloader = self._add("rtph264depay", "rtp-depacketizer")
        parser = self._add("h264parse", "video-parser")

        queue = self._add("queue", "relay-queue")
        queue.set_property("leaky", 2)
        queue.set_property("max-size-buffers", 8)
        queue.set_property("max-size-bytes", 0)
        queue.set_property("max-size-time", 0)

        payloader = self._add("rtph264pay", "mediamtx-rtp-payloader")
        payloader.set_property("pt", 96)
        payloader.set_property("config-interval", -1)
        payloader.set_property("mtu", 1200)

        sink = self._add("udpsink", "mediamtx-udp-relay")
        sink.set_property("host", self._relay_host)
        sink.set_property("port", self._relay_port)
        sink.set_property("sync", False)
        sink.set_property("async", False)

        self._link(
            source,
            jitter,
            depayloader,
            parser,
            queue,
            payloader,
            sink,
        )

    def _add(self, factory: str, name: str) -> Gst.Element:
        element = Gst.ElementFactory.make(factory, name)

        if element is None:
            raise RuntimeError(f"Missing GStreamer plugin: {factory}")

        self._pipeline.add(element)
        return element

    @staticmethod
    def _link(*elements: Gst.Element) -> None:
        for source, destination in zip(elements, elements[1:]):
            if not source.link(destination):
                raise RuntimeError(
                    f"Cannot link "
                    f"{source.get_name()} -> {destination.get_name()}"
                )


def main() -> None:
    VideoReceiver(
        port=int(os.getenv("PORT", "5004")),
        relay_host=os.getenv("VIDEO_RELAY_HOST", "media-server"),
        relay_port=int(os.getenv("VIDEO_RELAY_PORT", "5006")),
    ).run()


if __name__ == "__main__":
    main()
