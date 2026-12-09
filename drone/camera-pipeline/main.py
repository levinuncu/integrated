import os

from math import isfinite
from pathlib import Path

from cameras import RgbCamera, ThermalCamera
from pipeline import Pipeline
from frame_publisher import FramePublisher
from stream_destination import StreamDestination
from rolling_recording import RollingRecording
from thermal_video import ThermalVideo


def main() -> None:
    thermal_frame_rate = float(os.getenv("THERMAL_FPS", "8"))
    if not isfinite(thermal_frame_rate) or thermal_frame_rate <= 0:
        raise ValueError("THERMAL_FPS must be finite and positive")
    thermal_camera = ThermalCamera(refresh_rate = int(thermal_frame_rate / 2))

    video_width = int(os.getenv("VIDEO_WIDTH", "1280"))
    video_height = int(os.getenv("VIDEO_HEIGHT", "720"))
    video_frame_rate = int(os.getenv("VIDEO_FPS", "30"))
    ai_frame_rate = int(os.getenv("AI_FPS", "4"))
    video_bitrate_kbps = int(os.getenv("VIDEO_BITRATE_KBPS", "5000"))
    if min(video_width, video_height, video_frame_rate, video_bitrate_kbps) <= 0:
        raise ValueError("Video dimensions, FPS and bitrate must be positive")
    if video_width % 32 or video_height % 2:
        raise ValueError("Video width must be a multiple of 32 and height must be even")
    if not 0 < ai_frame_rate <= video_frame_rate:
        raise ValueError("AI_FPS must be positive and cannot exceed VIDEO_FPS")
    rgb_camera = RgbCamera(
        width=video_width, height=video_height, frame_rate=video_frame_rate,
    )

    receiver_host = os.getenv("VIDEO_RECEIVER_HOST", "").strip()
    destination = (
        StreamDestination(
            host=receiver_host,
            port=int(os.getenv("VIDEO_RECEIVER_PORT", "5004")),
        )
        if receiver_host
        else None
    )
    thermal_receiver_host = os.getenv("THERMAL_RECEIVER_HOST", receiver_host).strip()
    thermal_destination = (
        StreamDestination(
            host=thermal_receiver_host,
            port=int(os.getenv("THERMAL_RECEIVER_PORT", "5007")),
        )
        if thermal_receiver_host
        else None
    )

    publish_address = os.getenv("AI_PUBLISH_ADDRESS", "tcp://0.0.0.0:5555").strip()
    frame_publisher = FramePublisher(publish_address) if publish_address else None

    pipeline = Pipeline(
        rgb_camera=rgb_camera,
        thermal_camera=thermal_camera,
        rgb_frame_rate=video_frame_rate,
        thermal_frame_rate=thermal_frame_rate,
        ai_frame_rate=ai_frame_rate,
        video_bitrate_kbps=video_bitrate_kbps,
        stream_destination=destination,
        thermal_stream_destination=thermal_destination,
        thermal_bitrate_kbps=int(os.getenv("THERMAL_BITRATE_KBPS", "512")),
        thermal_video=ThermalVideo(
            min_c=float(os.getenv("THERMAL_VIDEO_MIN_C", "0")),
            max_c=float(os.getenv("THERMAL_VIDEO_MAX_C", "100")),
        ),
        frame_publisher=frame_publisher,
        recording=RollingRecording(
            directory=Path("/recordings"),
            name="rgb",
            segment_seconds=int(os.getenv("RECORD_SEGMENT_SECONDS", "10")),
            keep_seconds=int(os.getenv("RECORD_KEEP_SECONDS", "600")),
        ),
    )

    requested_frames = int(os.getenv("DRONE_FRAME_COUNT", "0"))
    print(
        f"Video: {video_width}x{video_height} at {video_frame_rate} FPS, "
        f"H.264 {video_bitrate_kbps} kbit/s; AI: 640x360 at up to {ai_frame_rate} FPS",
        flush=True,
    )
    print(f"Thermal video: 320x240 at up to {thermal_frame_rate:g} FPS", flush=True)
    pipeline.run(number_of_frames=requested_frames or None)


if __name__ == "__main__":
    main()
