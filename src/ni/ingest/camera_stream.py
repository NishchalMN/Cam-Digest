"""
Single camera stream handler.

Architecture:
  1. ffprobe → detect resolution (so we know exact byte count per frame)
  2. FFmpeg subprocess → decodes RTSP stream, outputs raw BGR frames to stdout pipe
  3. Reader thread → tight loop reading from pipe into FrameBuffer

The reader thread MUST drain the pipe continuously. If it falls behind,
FFmpeg's stdout buffer fills up (64KB default on Linux), FFmpeg blocks,
and the stream gets delayed or drops.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from datetime import datetime
from enum import Enum, auto

import numpy as np

from ni.config import CameraConfig, StreamConfig
from ni.ingest.frame_buffer import Frame, FrameBuffer

logger = logging.getLogger(__name__)


class StreamState(Enum):
    STOPPED = auto()
    STARTING = auto()
    RUNNING = auto()
    RECONNECTING = auto()
    FAILED = auto()


class CameraStream:
    """
    Manages an FFmpeg subprocess that decodes one camera's RTSP stream
    and feeds frames into a ring buffer.
    """

    def __init__(
        self,
        camera: CameraConfig,
        stream_config: StreamConfig,
        buffer: FrameBuffer | None = None,
    ):
        self.camera = camera
        self.config = stream_config
        self.buffer = buffer or FrameBuffer(maxlen=stream_config.buffer_size)

        self._process: subprocess.Popen | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._state = StreamState.STOPPED
        self._reconnect_count = 0

        # Resolution — detected via ffprobe or from config
        self._width: int | None = camera.resolution[0] if camera.resolution else None
        self._height: int | None = camera.resolution[1] if camera.resolution else None
        self._frame_size: int | None = None  # width * height * 3 (BGR24)

    @property
    def state(self) -> StreamState:
        return self._state

    def start(self) -> None:
        """Start the stream. Probes resolution if needed, then launches FFmpeg."""
        if self._state == StreamState.RUNNING:
            logger.warning(f"[{self.camera.id}] Already running")
            return

        self._stop_event.clear()
        self._state = StreamState.STARTING

        # Detect resolution if not configured
        if self._width is None or self._height is None:
            self._probe_resolution()

        if self._width is None:
            logger.error(f"[{self.camera.id}] Could not detect resolution. Cannot start.")
            self._state = StreamState.FAILED
            return

        self._frame_size = self._width * self._height * 3
        logger.info(
            f"[{self.camera.id}] Resolution: {self._width}x{self._height}, "
            f"frame size: {self._frame_size} bytes"
        )

        self._launch_ffmpeg()

    def stop(self) -> None:
        """Stop the stream gracefully."""
        logger.info(f"[{self.camera.id}] Stopping stream")
        self._stop_event.set()
        self._kill_ffmpeg()
        if self._reader_thread and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=5)
        self._state = StreamState.STOPPED

    def _probe_resolution(self) -> None:
        """
        Use ffprobe to detect the stream's resolution.

        Why ffprobe and not just hardcode?
        - Cameras can change resolution (auto-quality on cheap cameras)
        - User might not know their camera's resolution
        - Wrong resolution = wrong byte count = garbled frames
        """
        logger.info(f"[{self.camera.id}] Probing resolution for {self.camera.url}")

        ffprobe_path = shutil.which("ffprobe")
        if not ffprobe_path:
            logger.error("ffprobe not found in PATH. Install FFmpeg.")
            return

        cmd = [ffprobe_path, "-v", "quiet"]

        # -rtsp_transport is only valid for rtsp:// URLs; file paths reject it
        if self.camera.url.lower().startswith("rtsp://"):
            cmd += ["-rtsp_transport", self.config.transport]

        cmd += [
            "-print_format",
            "json",
            "-show_streams",
            "-select_streams",
            "v:0",  # first video stream only
            self.camera.url,
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            probe = json.loads(result.stdout)
            stream = probe["streams"][0]
            self._width = int(stream["width"])
            self._height = int(stream["height"])
        except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"[{self.camera.id}] ffprobe failed: {e}")

    def _build_ffmpeg_cmd(self) -> list[str]:
        """
        Build the FFmpeg command for this camera.

        Each flag is intentional — see docs/phase0_stream_ingestion.md for full breakdown.
        """
        ffmpeg_path = shutil.which("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg not found in PATH")

        target_fps = self.camera.target_fps or self.config.target_fps
        cmd = [ffmpeg_path]

        # Hardware acceleration (GPU decode)
        if self.config.hwaccel:
            cmd += ["-hwaccel", "cuda"]

        is_rtsp = self.camera.url.lower().startswith("rtsp://")

        # -rtsp_transport is only valid for rtsp:// URLs; file paths reject it.
        if is_rtsp:
            cmd += ["-rtsp_transport", self.config.transport]
        else:
            # Local files are otherwise decoded as fast as possible. -re throttles
            # input to real time so demos behave like camera streams.
            cmd += ["-re"]

        cmd += ["-i", self.camera.url]

        # Frame decimation + output as raw BGR pixels to stdout
        cmd += [
            "-vf",
            f"fps={target_fps}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-an",  # no audio
            "-sn",  # no subtitles
            "-",  # output to stdout
        ]

        return cmd

    def _launch_ffmpeg(self) -> None:
        """Launch FFmpeg subprocess and start the reader thread."""
        cmd = self._build_ffmpeg_cmd()
        logger.info(f"[{self.camera.id}] Launching FFmpeg: {' '.join(cmd)}")

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=self._frame_size * 2,  # buffer 2 frames in the pipe
            )
        except OSError as e:
            logger.error(f"[{self.camera.id}] Failed to launch FFmpeg: {e}")
            self._state = StreamState.FAILED
            return

        self._state = StreamState.RUNNING
        self._reconnect_count = 0

        # Start reader thread — this drains stdout into the ring buffer
        self._reader_thread = threading.Thread(
            target=self._read_frames,
            name=f"reader-{self.camera.id}",
            daemon=True,
        )
        self._reader_thread.start()

    def _read_frames(self) -> None:
        """
        Reader thread: continuously reads raw frames from FFmpeg's stdout.

        This MUST run in a tight loop. If we fall behind, FFmpeg's pipe buffer
        fills up → FFmpeg blocks → stream gets delayed.
        """
        frame_number = 0

        while not self._stop_event.is_set():
            if self._process is None or self._process.poll() is not None:
                # FFmpeg exited — attempt reconnect
                self._handle_disconnect()
                break

            # Read exactly one frame's worth of bytes
            raw = self._process.stdout.read(self._frame_size)

            if len(raw) != self._frame_size:
                if self._stop_event.is_set():
                    break
                logger.warning(
                    f"[{self.camera.id}] Incomplete frame: got {len(raw)}/{self._frame_size} bytes"
                )
                self._handle_disconnect()
                break

            # Reshape raw bytes into BGR numpy array
            frame_data = np.frombuffer(raw, dtype=np.uint8).reshape(self._height, self._width, 3)

            frame = Frame(
                data=frame_data,
                timestamp=time.monotonic(),
                camera_id=self.camera.id,
                frame_number=frame_number,
                captured_at=datetime.utcnow(),
            )
            self.buffer.put(frame)
            frame_number += 1

    def _handle_disconnect(self) -> None:
        """Handle FFmpeg process exit — attempt reconnection with backoff."""
        self._kill_ffmpeg()

        max_attempts = self.config.max_reconnect_attempts
        if max_attempts != -1 and self._reconnect_count >= max_attempts:
            logger.error(f"[{self.camera.id}] Max reconnect attempts reached. Giving up.")
            self._state = StreamState.FAILED
            return

        self._state = StreamState.RECONNECTING
        self._reconnect_count += 1
        delay = self.config.reconnect_delay

        logger.warning(
            f"[{self.camera.id}] Stream disconnected. "
            f"Reconnecting in {delay}s (attempt {self._reconnect_count})"
        )

        # Wait for reconnect delay (but check stop_event periodically)
        if self._stop_event.wait(timeout=delay):
            return  # stop was requested during wait

        logger.info(f"[{self.camera.id}] Attempting reconnect...")
        self._launch_ffmpeg()

    def _kill_ffmpeg(self) -> None:
        """Terminate FFmpeg subprocess if running."""
        if self._process:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            finally:
                self._process = None
