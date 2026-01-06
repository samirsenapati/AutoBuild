"""
Preview window for real-time avatar visualization.

Provides a local preview window showing the avatar output
before sending to virtual camera.
"""

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass
class PreviewConfig:
    """Preview window configuration."""

    window_name: str = "AutoBuild Preview"
    width: int = 1280
    height: int = 720
    show_fps: bool = True
    show_stats: bool = True
    always_on_top: bool = False
    resizable: bool = True


class PreviewWindow:
    """
    Preview window for avatar output visualization.

    Displays the processed avatar frames in a local window
    for monitoring and debugging.
    """

    def __init__(self, config: Optional[PreviewConfig] = None):
        """Initialize preview window.

        Args:
            config: Window configuration
        """
        self.config = config or PreviewConfig()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._frame_callback: Optional[Callable[[], np.ndarray]] = None
        self._current_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._fps = 0.0
        self._frame_times: list[float] = []
        self._key_callbacks: dict[int, Callable[[], None]] = {}

        # Stats overlay
        self._stats: dict[str, str] = {}

    def start(self) -> None:
        """Start the preview window."""
        if self._running:
            return

        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._window_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the preview window."""
        self._stop_event.set()
        self._running = False

        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        cv2.destroyWindow(self.config.window_name)

    def _window_loop(self) -> None:
        """Main window loop."""
        # Create window
        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL if self.config.resizable else cv2.WINDOW_AUTOSIZE)

        if self.config.resizable:
            cv2.resizeWindow(self.config.window_name, self.config.width, self.config.height)

        if self.config.always_on_top:
            cv2.setWindowProperty(
                self.config.window_name,
                cv2.WND_PROP_TOPMOST,
                1,
            )

        while not self._stop_event.is_set():
            frame = None

            # Get frame from callback or buffer
            if self._frame_callback:
                try:
                    frame = self._frame_callback()
                except Exception as e:
                    print(f"Frame callback error: {e}")

            if frame is None:
                with self._lock:
                    if self._current_frame is not None:
                        frame = self._current_frame.copy()

            if frame is None:
                # Show placeholder
                frame = self._create_placeholder()

            # Update FPS calculation
            self._update_fps()

            # Add overlays
            if self.config.show_fps or self.config.show_stats:
                frame = self._add_overlays(frame)

            # Display
            cv2.imshow(self.config.window_name, frame)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:  # q or ESC
                self._stop_event.set()
                break

            # Call registered key callbacks
            if key in self._key_callbacks:
                try:
                    self._key_callbacks[key]()
                except Exception as e:
                    print(f"Key callback error: {e}")

        cv2.destroyWindow(self.config.window_name)

    def _create_placeholder(self) -> np.ndarray:
        """Create placeholder frame when no input available."""
        frame = np.zeros((self.config.height, self.config.width, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)

        text = "Waiting for input..."
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2

        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        x = (self.config.width - text_w) // 2
        y = (self.config.height + text_h) // 2

        cv2.putText(frame, text, (x, y), font, font_scale, (100, 100, 100), thickness)

        return frame

    def _update_fps(self) -> None:
        """Update FPS calculation."""
        now = time.perf_counter()
        self._frame_times.append(now)

        # Keep only last 30 frame times
        if len(self._frame_times) > 30:
            self._frame_times = self._frame_times[-30:]

        if len(self._frame_times) >= 2:
            time_span = self._frame_times[-1] - self._frame_times[0]
            if time_span > 0:
                self._fps = (len(self._frame_times) - 1) / time_span

    def _add_overlays(self, frame: np.ndarray) -> np.ndarray:
        """Add FPS and stats overlays to frame."""
        result = frame.copy()

        y = 30
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        bg_color = (0, 0, 0)
        text_color = (255, 255, 255)

        # FPS overlay
        if self.config.show_fps:
            text = f"FPS: {self._fps:.1f}"
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

            # Draw background
            cv2.rectangle(result, (8, y - text_h - 4), (text_w + 12, y + 4), bg_color, -1)
            cv2.putText(result, text, (10, y), font, font_scale, text_color, thickness)
            y += 30

        # Stats overlay
        if self.config.show_stats:
            for key, value in self._stats.items():
                text = f"{key}: {value}"
                (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

                cv2.rectangle(result, (8, y - text_h - 4), (text_w + 12, y + 4), bg_color, -1)
                cv2.putText(result, text, (10, y), font, font_scale, text_color, thickness)
                y += 25

        return result

    def update_frame(self, frame: np.ndarray) -> None:
        """Update the displayed frame.

        Args:
            frame: BGR image to display
        """
        with self._lock:
            self._current_frame = frame.copy()

    def set_frame_callback(self, callback: Callable[[], np.ndarray]) -> None:
        """Set callback function to get frames.

        Args:
            callback: Function that returns a BGR image
        """
        self._frame_callback = callback

    def update_stats(self, stats: dict[str, str]) -> None:
        """Update stats overlay.

        Args:
            stats: Dictionary of stat name to value
        """
        self._stats = stats

    def add_key_callback(self, key: int, callback: Callable[[], None]) -> None:
        """Register a keyboard callback.

        Args:
            key: Key code (e.g., ord('s'))
            callback: Function to call when key is pressed
        """
        self._key_callbacks[key] = callback

    def remove_key_callback(self, key: int) -> None:
        """Remove a keyboard callback.

        Args:
            key: Key code to remove
        """
        if key in self._key_callbacks:
            del self._key_callbacks[key]

    @property
    def is_running(self) -> bool:
        """Check if preview window is running."""
        return self._running

    def wait_for_close(self) -> None:
        """Block until the preview window is closed."""
        if self._thread:
            self._thread.join()


class MultiPreview:
    """
    Multiple preview windows for debugging.

    Shows source, landmarks, and avatar output in separate windows.
    """

    def __init__(self):
        """Initialize multi-preview."""
        self._windows: dict[str, PreviewWindow] = {}

    def add_window(
        self,
        name: str,
        width: int = 640,
        height: int = 480,
        show_fps: bool = True,
    ) -> PreviewWindow:
        """Add a new preview window.

        Args:
            name: Window name
            width: Window width
            height: Window height
            show_fps: Whether to show FPS

        Returns:
            Created preview window
        """
        config = PreviewConfig(
            window_name=name,
            width=width,
            height=height,
            show_fps=show_fps,
        )
        window = PreviewWindow(config)
        self._windows[name] = window
        return window

    def start_all(self) -> None:
        """Start all preview windows."""
        for window in self._windows.values():
            window.start()

    def stop_all(self) -> None:
        """Stop all preview windows."""
        for window in self._windows.values():
            window.stop()

    def update(self, name: str, frame: np.ndarray) -> None:
        """Update a specific window.

        Args:
            name: Window name
            frame: Frame to display
        """
        if name in self._windows:
            self._windows[name].update_frame(frame)

    def get_window(self, name: str) -> Optional[PreviewWindow]:
        """Get a window by name.

        Args:
            name: Window name

        Returns:
            Preview window or None
        """
        return self._windows.get(name)
