from time import monotonic, monotonic_ns, sleep

from camera import Camera, CapturedData

class RgbCamera(Camera):
    def __init__(
        self, width: int = 640, height: int = 360, frame_rate: int = 30,
    ) -> None:
        super().__init__(camera_id="rgb", width=width, height=height)
        if frame_rate <= 0:
            raise ValueError("Camera frame rate must be positive")

        from picamera2 import Picamera2

        self._camera = Picamera2()

        configuration = self._camera.create_video_configuration(
            main={
                "size": (width, height),
                "format": "BGR888",
            },
            controls={"FrameRate": frame_rate},
        )

        self._camera.configure(configuration)
        self._camera.start()

    def _read_measurement(self) -> CapturedData:
        with self._camera.captured_request() as request:
            image = request.make_array("main")
            timestamp_ns = monotonic_ns()

        return CapturedData(
            data=image.tobytes(),
            timestamp_ns=timestamp_ns,
        )

    def close(self) -> None:
        self._camera.stop()
        self._camera.close()


class ThermalCamera(Camera):
    """M5Stack Unit Thermal2 (ESP32-C3 + MLX90640) am I2C-Bus des Raspberry Pi.

    Protokoll nach der M5Stack-Bibliothek M5Unit-THERMAL2 (MIT, (c) 2022 M5Stack).
    Pro Messung liefert die Unit nur ein Subpage (384 von 768 Pixeln, im
    Schachbrettmuster). Die beiden Subpages werden zu einem 32x24-Bild
    zusammengefuegt.
    """

    I2C_ADDRESS = 0x32
    DEVICE_ID = (0x90, 0x64)

    REG_STATUS = 0x00
    REG_CONFIG = 0x08
    REG_REFRESH_CONTROL = 0x6E
    REG_OVERVIEW = 0x70

    # 0=0.5Hz 1=1Hz 2=2Hz 3=4Hz 4=8Hz 5=16Hz 6=32Hz 7=64Hz (je Subpage)
    REFRESH_RATE_8_HZ = 4

    PIXELS_PER_SUBPAGE = 384
    READ_CHUNK_BYTES = 128

    def __init__(self, bus: int = 1, refresh_rate: int = REFRESH_RATE_8_HZ) -> None:
        super().__init__(camera_id="thermal", width=32, height=24)

        from smbus2 import SMBus, i2c_msg

        self._i2c_msg = i2c_msg
        self._bus = SMBus(bus)
        self._temperatures = [0.0] * (self.width * self.height)
        self._seen_subpages: set[int] = set()

        try:
            registers = self._wait_for_device()
            self._configure(registers, refresh_rate)
        except Exception:
            self._bus.close()
            raise

    def _wait_for_device(self) -> bytes:
        # Die Unit braucht nach dem Einschalten > 100 ms zum Starten.
        last_error: Exception | None = None
        for _ in range(50):
            try:
                registers = self._read_register(self.REG_STATUS, 0x38)
                if (registers[4], registers[5]) == self.DEVICE_ID:
                    return registers
            except OSError as error:
                last_error = error
            sleep(0.02)

        raise RuntimeError(
            f"M5Stack Thermal2 not found on I2C address 0x{self.I2C_ADDRESS:02X}"
        ) from last_error

    def _configure(self, registers: bytes, refresh_rate: int) -> None:
        config = bytearray(registers[self.REG_CONFIG:self.REG_CONFIG + 16])
        config[2] |= 0x04               # function_ctrl, wie in der M5-Bibliothek
        config[3] = refresh_rate & 0x07  # refresh_rate
        self._write(bytes([self.REG_CONFIG]) + bytes(config))

    def _read_measurement(self) -> CapturedData:
        deadline = monotonic() + 2.0

        # Erst zurueckgeben, wenn beide Subpages mindestens einmal gelesen wurden.
        while True:
            if monotonic() > deadline:
                raise RuntimeError("Timeout while reading M5Stack Thermal2 frame")

            if not self._read_subpage():
                sleep(0.005)
                continue

            if len(self._seen_subpages) == 2:
                return CapturedData(
                    data=tuple(self._temperatures),
                    timestamp_ns=monotonic_ns(),
                )

    def _read_subpage(self) -> bool:
        refresh_control = self._read_register(self.REG_REFRESH_CONTROL, 2)
        if not refresh_control[0] & 0x01:
            return False
        subpage = 1 if refresh_control[1] else 0

        overview = self._read_register(self.REG_OVERVIEW, 16, repeated_start=False)
        lowest_raw = int.from_bytes(overview[8:10], "little")
        highest_raw = int.from_bytes(overview[12:14], "little")

        # Pixeldaten folgen direkt auf das Overview-Register (ohne neue Adresse).
        raw = bytearray()
        for _ in range(self.PIXELS_PER_SUBPAGE * 2 // self.READ_CHUNK_BYTES):
            message = self._i2c_msg.read(self.I2C_ADDRESS, self.READ_CHUNK_BYTES)
            self._bus.i2c_rdwr(message)
            raw.extend(bytes(message))

        # Messung quittieren, damit die Unit das naechste Subpage bereitstellt.
        self._write(bytes([self.REG_REFRESH_CONTROL, 0x00]))

        if lowest_raw >= highest_raw:
            return False

        for index in range(self.PIXELS_PER_SUBPAGE):
            value = int.from_bytes(raw[index * 2:index * 2 + 2], "little")
            y = index >> 4
            x = ((index & 15) << 1) + int((y & 1) != subpage)
            self._temperatures[y * self.width + x] = value / 128 - 64.0

        self._seen_subpages.add(subpage)
        return True

    def _read_register(
        self, register: int, length: int, repeated_start: bool = True
    ) -> bytes:
        write = self._i2c_msg.write(self.I2C_ADDRESS, [register])
        read = self._i2c_msg.read(self.I2C_ADDRESS, length)
        if repeated_start:
            self._bus.i2c_rdwr(write, read)
        else:
            self._bus.i2c_rdwr(write)
            self._bus.i2c_rdwr(read)
        return bytes(read)

    def _write(self, data: bytes) -> None:
        self._bus.i2c_rdwr(self._i2c_msg.write(self.I2C_ADDRESS, list(data)))

    def close(self) -> None:
        self._bus.close()