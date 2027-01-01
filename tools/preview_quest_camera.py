"""Show live Quest3ss passthrough RGB on the PC without recording."""

import argparse
import asyncio
import io
import json
import struct
import time
from dataclasses import dataclass

from PIL import Image


# QuestCameraBinaryTcpStreamer.BuildHeader writes a little-endian QCAM header.
# Unused camera calibration and pose fields occupy bytes 32 through 127.
QCAM = struct.Struct("<4sHHQ8xii96xii")
DPT2_PREFIX = struct.Struct(">4s7i")
MAX_MESSAGE = 64 * 1024 * 1024


@dataclass
class CameraFrame:
    number: int
    size: tuple[int, int]
    jpeg: bytes
    depth_size: tuple[int, int] | None

    def image(self) -> Image.Image:
        with Image.open(io.BytesIO(self.jpeg), formats=("JPEG",)) as image:
            if image.size != self.size:
                raise ValueError("JPEG dimensions differ from the QCAM header")
            image.thumbnail((960, 720))
            return image.convert("RGB")


def parse_frame(payload: bytes) -> CameraFrame:
    if len(payload) < QCAM.size:
        raise ValueError("Incomplete QCAM header")
    magic, version, header_len, number, width, height, jpg_len, flags = QCAM.unpack_from(payload)
    if (magic, version, header_len) != (b"QCAM", 1, QCAM.size):
        raise ValueError("Unsupported QCAM header")
    if min(width, height) <= 0 or width * height > 16_777_216:
        raise ValueError("Invalid QCAM image dimensions")
    end = header_len + jpg_len
    if jpg_len <= 0 or end > len(payload):
        raise ValueError("Invalid QCAM JPEG length")

    depth_size = None
    if flags & 1:
        if len(payload) - end < 200:
            raise ValueError("Incomplete DPT2 header")
        magic, length, dw, dh, _, _, fmt, nbytes = DPT2_PREFIX.unpack_from(payload, end)
        if ((magic, length) != (b"DPT2", 200) or min(dw, dh) <= 0 or fmt not in (1, 2, 3)
                or nbytes != dw * dh * 2 or end + length + nbytes != len(payload)):
            raise ValueError("Invalid DPT2 header or payload length")
        depth_size = (dw, dh)
    elif end != len(payload):
        raise ValueError("Unexpected bytes after QCAM JPEG")
    return CameraFrame(number, (width, height), payload[header_len:end], depth_size)


class CameraReceiver:
    """Keep only the newest JPEG; the display and server share one event loop."""

    def __init__(self):
        self.writer = None
        self.latest = None
        self.last_frame_time = 0.0
        self.status = "Waiting for the Quest camera connection"

    async def receive(self, reader, writer):
        if self.writer is not None:
            writer.close()
            return
        self.writer = writer
        self.status = "Connected. Enable Sensor on the Quest left panel."
        print(self.status, flush=True)
        end_status = "Camera disconnected. Waiting for the next connection."
        accept_frames = True
        try:
            while True:
                length, kind = struct.unpack(">II", await reader.readexactly(8))
                if not 4 <= length <= MAX_MESSAGE or kind not in (1, 2):
                    raise ValueError("Invalid Quest message header")
                if kind == 2 and length > 8192:
                    raise ValueError("Oversized Quest control message")
                payload = await reader.readexactly(length - 4)
                if kind == 1:
                    if accept_frames:
                        self.latest = parse_frame(payload)
                        self.last_frame_time = time.monotonic()
                else:
                    command = json.loads(payload)
                    if isinstance(command, dict) and command.get("cmd") == "sensor_toggle":
                        accept_frames = command.get("active") is True
                        self.latest = None
                        self.status = ("Sensor on. Waiting for camera frames." if accept_frames
                                       else "Sensor off")
                await asyncio.sleep(0)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except (OSError, ValueError) as exc:
            end_status = f"Camera stream closed ({exc}). Waiting for reconnection."
        finally:
            self.latest = None
            self.writer = None
            self.status = end_status
            print(end_status, flush=True)
            writer.close()


async def preview(bind, port):
    import tkinter as tk
    from PIL import ImageTk

    camera = CameraReceiver()
    server = await asyncio.start_server(camera.receive, bind, port)
    print(f"Quest camera preview listening on {bind}:{port}. Close window or press Ctrl+C to stop.", flush=True)
    async with server:
        window = tk.Tk()
        window.title("Quest camera preview")
        window.minsize(420, 120)
        picture = tk.Label(window)
        picture.pack(fill="both", expand=True)
        status = tk.Label(window, anchor="w", padx=10, pady=5)
        status.pack(fill="x")
        closed = asyncio.Event()
        window.protocol("WM_DELETE_WINDOW", closed.set)
        window.bind("<Escape>", lambda event: closed.set())
        shown = None
        photo = None
        caption = ""
        try:
            while not closed.is_set():
                window.update()
                frame = camera.latest
                if frame is None or time.monotonic() - camera.last_frame_time > 2.0:
                    if shown is not None:
                        picture.configure(image="")
                        shown = photo = None
                    caption = camera.status if frame is None else "No new camera frames for 2 seconds"
                elif frame is not shown:
                    shown = frame
                    try:
                        photo = ImageTk.PhotoImage(frame.image(), master=window)
                        picture.configure(image=photo)
                        depth = "no depth packet"
                        if frame.depth_size:
                            depth = f"DPT2 packet {frame.depth_size[0]} x {frame.depth_size[1]}"
                        caption = f"Frame {frame.number}   RGB {frame.size[0]} x {frame.size[1]}   {depth}"
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        picture.configure(image="")
                        photo = None
                        caption = f"Unreadable JPEG ({exc})"
                status.configure(text=caption)
                await asyncio.sleep(0.03)
        finally:
            server.close()
            if camera.writer is not None:
                camera.writer.close()
            window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True, help="PC Wi-Fi IPv4 address")
    parser.add_argument("--port", type=int, default=5001, help="Quest camera TCP port (default 5001)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in the range 1..65535")
    try:
        asyncio.run(preview(args.bind, args.port))
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(1, f"Camera preview could not start: {exc}\n")


if __name__ == "__main__":
    main()
