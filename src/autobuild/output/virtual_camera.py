"""
Virtual camera output for video conferencing integration.

Creates a virtual webcam that can be used in video conferencing apps
like Zoom, Teams, Google Meet, etc.
"""

import platform
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import cv2
import numpy as np


class VirtualCameraBackend(Enum):
    """Available virtual camera backends."""

    PYVIRTUALCAM = "pyvirtualcam"  # Cross-platform (OBS VirtualCam)
    V4L2LOOPBACK = "v4l2loopback"  # Linux only
    OBS = "obs"  # OBS Virtual Camera


@dataclass
class VirtualCameraConfig:
    """Virtual camera configuration."""

    width: int = 1280
    height: int = 720
    fps: int = 30
    device: Optional[str] = None  # Device name/path
    backend: VirtualCameraBackend = VirtualCameraBackend.PYVIRTUALCAM
    pixel_format: str = "BGR"  # BGR, RGB, YUYV, NV12


class BaseVirtualCamera(ABC):
    """Abstract base class for virtual camera implementations."""

    @abstractmethod
    def start(self) -> bool:
        """Start the virtual camera.

        Returns:
            True if started successfully
        """
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stop the virtual camera."""
        pass

    @abstractmethod
    def send_frame(self, frame: np.ndarray) -> None:
        """Send a frame to the virtual camera.

        Args:
            frame: BGR image as numpy array
        """
        pass

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Check if camera is running."""
        pass


class PyVirtualCamCamera(BaseVirtualCamera):
    """Virtual camera using pyvirtualcam library."""

    def __init__(self, config: VirtualCameraConfig):
        """Initialize pyvirtualcam backend.

        Args:
            config: Camera configuration
        """
        self.config = config
        self._cam = None
        self._running = False

    def start(self) -> bool:
        """Start the virtual camera."""
        try:
            import pyvirtualcam

            # Determine format
            fmt = pyvirtualcam.PixelFormat.BGR
            if self.config.pixel_format == "RGB":
                fmt = pyvirtualcam.PixelFormat.RGB
            elif self.config.pixel_format == "YUYV":
                fmt = pyvirtualcam.PixelFormat.YUYV
            elif self.config.pixel_format == "NV12":
                fmt = pyvirtualcam.PixelFormat.NV12

            self._cam = pyvirtualcam.Camera(
                width=self.config.width,
                height=self.config.height,
                fps=self.config.fps,
                fmt=fmt,
                device=self.config.device,
            )

            self._running = True
            print(f"Virtual camera started: {self._cam.device}")
            return True

        except Exception as e:
            print(f"Failed to start virtual camera: {e}")
            return False

    def stop(self) -> None:
        """Stop the virtual camera."""
        if self._cam:
            self._cam.close()
            self._cam = None
        self._running = False

    def send_frame(self, frame: np.ndarray) -> None:
        """Send frame to virtual camera."""
        if not self._running or self._cam is None:
            return

        # Ensure correct size
        if frame.shape[:2] != (self.config.height, self.config.width):
            frame = cv2.resize(frame, (self.config.width, self.config.height))

        # Convert color if needed
        if self.config.pixel_format == "RGB" and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        self._cam.send(frame)
        self._cam.sleep_until_next_frame()

    @property
    def is_running(self) -> bool:
        return self._running


class V4L2LoopbackCamera(BaseVirtualCamera):
    """Virtual camera using v4l2loopback (Linux only)."""

    def __init__(self, config: VirtualCameraConfig):
        """Initialize v4l2loopback backend.

        Args:
            config: Camera configuration
        """
        self.config = config
        self._device = config.device or "/dev/video10"
        self._writer = None
        self._running = False

    def start(self) -> bool:
        """Start the virtual camera."""
        if platform.system() != "Linux":
            print("v4l2loopback is only available on Linux")
            return False

        try:
            import subprocess

            # Check if v4l2loopback is loaded
            result = subprocess.run(
                ["lsmod"], capture_output=True, text=True
            )
            if "v4l2loopback" not in result.stdout:
                print("v4l2loopback kernel module not loaded")
                print("Run: sudo modprobe v4l2loopback devices=1 video_nr=10 card_label='AutoBuild'")
                return False

            # Open device with ffmpeg/v4l2
            self._writer = cv2.VideoWriter(
                self._device,
                cv2.VideoWriter_fourcc(*"MJPG"),
                self.config.fps,
                (self.config.width, self.config.height),
            )

            if not self._writer.isOpened():
                print(f"Failed to open {self._device}")
                return False

            self._running = True
            print(f"Virtual camera started: {self._device}")
            return True

        except Exception as e:
            print(f"Failed to start v4l2loopback camera: {e}")
            return False

    def stop(self) -> None:
        """Stop the virtual camera."""
        if self._writer:
            self._writer.release()
            self._writer = None
        self._running = False

    def send_frame(self, frame: np.ndarray) -> None:
        """Send frame to virtual camera."""
        if not self._running or self._writer is None:
            return

        # Ensure correct size
        if frame.shape[:2] != (self.config.height, self.config.width):
            frame = cv2.resize(frame, (self.config.width, self.config.height))

        self._writer.write(frame)

    @property
    def is_running(self) -> bool:
        return self._running


class VirtualCamera:
    """
    Unified virtual camera interface.

    Creates a virtual webcam device that appears in video conferencing
    applications, allowing the avatar to be used as the camera source.
    """

    def __init__(self, config: Optional[VirtualCameraConfig] = None):
        """Initialize virtual camera.

        Args:
            config: Camera configuration
        """
        self.config = config or VirtualCameraConfig()
        self._camera: Optional[BaseVirtualCamera] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._frame_callback: Optional[Callable[[], np.ndarray]] = None
        self._last_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()

        self._init_camera()

    def _init_camera(self) -> None:
        """Initialize the appropriate camera backend."""
        if self.config.backend == VirtualCameraBackend.PYVIRTUALCAM:
            self._camera = PyVirtualCamCamera(self.config)
        elif self.config.backend == VirtualCameraBackend.V4L2LOOPBACK:
            self._camera = V4L2LoopbackCamera(self.config)
        else:
            # Default to pyvirtualcam
            self._camera = PyVirtualCamCamera(self.config)

    def start(self) -> bool:
        """Start the virtual camera.

        Returns:
            True if started successfully
        """
        if self._camera is None:
            return False

        success = self._camera.start()
        if success and self._frame_callback:
            self._start_stream_thread()

        return success

    def stop(self) -> None:
        """Stop the virtual camera."""
        self._stop_event.set()

        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._camera:
            self._camera.stop()

    def _start_stream_thread(self) -> None:
        """Start the frame streaming thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()

    def _stream_loop(self) -> None:
        """Main streaming loop."""
        frame_interval = 1.0 / self.config.fps

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            # Get frame from callback
            if self._frame_callback:
                try:
                    frame = self._frame_callback()
                    if frame is not None:
                        with self._lock:
                            self._last_frame = frame
                        self.send_frame(frame)
                except Exception as e:
                    print(f"Frame callback error: {e}")

            # Frame rate limiting
            elapsed = time.perf_counter() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def send_frame(self, frame: np.ndarray) -> None:
        """Send a frame to the virtual camera.

        Args:
            frame: BGR image as numpy array
        """
        if self._camera:
            self._camera.send_frame(frame)

    def set_frame_callback(self, callback: Callable[[], np.ndarray]) -> None:
        """Set callback function to get frames.

        The callback will be called at the configured FPS rate.

        Args:
            callback: Function that returns a BGR image
        """
        self._frame_callback = callback

    @property
    def is_running(self) -> bool:
        """Check if camera is running."""
        return self._camera is not None and self._camera.is_running

    @property
    def device_name(self) -> Optional[str]:
        """Get the virtual camera device name."""
        if hasattr(self._camera, "_cam") and self._camera._cam:
            return self._camera._cam.device
        return self.config.device

    @staticmethod
    def list_available_devices() -> list[str]:
        """List available virtual camera devices.

        Returns:
            List of device names/paths
        """
        devices = []

        # Try pyvirtualcam
        try:
            import pyvirtualcam

            # pyvirtualcam auto-detects available backends
            devices.append("pyvirtualcam (auto)")
        except ImportError:
            pass

        # Check v4l2 devices on Linux
        if platform.system() == "Linux":
            import os

            for i in range(20):
                device = f"/dev/video{i}"
                if os.path.exists(device):
                    devices.append(device)

        return devices

    @staticmethod
    def get_setup_instructions() -> str:
        """Get platform-specific setup instructions.

        Returns:
            Setup instructions as string
        """
        system = platform.system()

        if system == "Windows":
            return """
Windows Virtual Camera Setup:

1. Install OBS Studio: https://obsproject.com
2. Start OBS and go to Tools > VirtualCam
3. Click "Start Virtual Camera"
4. The virtual camera will appear as "OBS Virtual Camera" in apps

Alternative: Install pyvirtualcam's Windows backend:
pip install pyvirtualcam
"""

        elif system == "Darwin":  # macOS
            return """
macOS Virtual Camera Setup:

1. Install OBS Studio: https://obsproject.com
2. Start OBS and click "Start Virtual Camera"
3. The virtual camera will appear in apps

Note: macOS requires camera permissions for apps using the virtual camera.
"""

        elif system == "Linux":
            return """
Linux Virtual Camera Setup:

1. Install v4l2loopback:
   sudo apt install v4l2loopback-dkms v4l2loopback-utils

2. Load the kernel module:
   sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="AutoBuild"

3. To load automatically at boot, add to /etc/modules-load.d/v4l2loopback.conf:
   v4l2loopback

4. Configure in /etc/modprobe.d/v4l2loopback.conf:
   options v4l2loopback devices=1 video_nr=10 card_label="AutoBuild" exclusive_caps=1
"""

        return "Unknown platform"


def create_test_pattern(width: int, height: int, frame_number: int) -> np.ndarray:
    """Create a test pattern frame for debugging.

    Args:
        width: Frame width
        height: Frame height
        frame_number: Current frame number (for animation)

    Returns:
        BGR test pattern image
    """
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Color bars
    bar_width = width // 8
    colors = [
        (255, 255, 255),  # White
        (0, 255, 255),  # Yellow
        (255, 255, 0),  # Cyan
        (0, 255, 0),  # Green
        (255, 0, 255),  # Magenta
        (0, 0, 255),  # Red
        (255, 0, 0),  # Blue
        (0, 0, 0),  # Black
    ]

    for i, color in enumerate(colors):
        frame[:, i * bar_width : (i + 1) * bar_width] = color

    # Add moving circle to show animation
    cx = int((width / 2) + (width / 4) * np.sin(frame_number * 0.1))
    cy = height // 2
    cv2.circle(frame, (cx, cy), 30, (0, 0, 0), -1)
    cv2.circle(frame, (cx, cy), 25, (255, 255, 255), -1)

    # Add frame counter
    cv2.putText(
        frame,
        f"Frame: {frame_number}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2,
    )

    return frame
