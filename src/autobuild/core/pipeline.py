"""
Main avatar pipeline orchestrating all components.

Coordinates face detection, landmark extraction, expression encoding,
and expression transfer for real-time avatar animation.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from autobuild.core.expression import ExpressionEncoder, ExpressionParams, ExpressionType
from autobuild.core.face_detection import DetectorBackend, FaceBox, FaceDetector
from autobuild.core.landmarks import FaceLandmarks, LandmarkBackend, LandmarkExtractor
from autobuild.core.transfer import ExpressionTransfer, TransferBackend, TransferResult


class PipelineState(Enum):
    """Pipeline execution state."""

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"


@dataclass
class PipelineStats:
    """Pipeline performance statistics."""

    fps: float = 0.0
    latency_ms: float = 0.0
    detection_time_ms: float = 0.0
    landmark_time_ms: float = 0.0
    expression_time_ms: float = 0.0
    transfer_time_ms: float = 0.0
    frames_processed: int = 0
    frames_dropped: int = 0

    def to_dict(self) -> dict:
        return {
            "fps": round(self.fps, 1),
            "latency_ms": round(self.latency_ms, 1),
            "detection_time_ms": round(self.detection_time_ms, 2),
            "landmark_time_ms": round(self.landmark_time_ms, 2),
            "expression_time_ms": round(self.expression_time_ms, 2),
            "transfer_time_ms": round(self.transfer_time_ms, 2),
            "frames_processed": self.frames_processed,
            "frames_dropped": self.frames_dropped,
        }


@dataclass
class PipelineConfig:
    """Pipeline configuration."""

    # Detection settings
    detector_backend: DetectorBackend = DetectorBackend.MEDIAPIPE
    landmark_backend: LandmarkBackend = LandmarkBackend.MEDIAPIPE
    transfer_backend: TransferBackend = TransferBackend.LIVE_PORTRAIT

    # Performance settings
    device: str = "cuda"
    target_fps: int = 30
    max_latency_ms: float = 100.0

    # Processing settings
    face_expand_ratio: float = 1.3
    output_size: tuple[int, int] = (512, 512)
    smooth_factor: float = 0.3

    # Camera settings
    camera_id: int = 0
    camera_resolution: tuple[int, int] = (1280, 720)

    # Debug settings
    show_debug_overlay: bool = False
    show_landmarks: bool = False


@dataclass
class FrameData:
    """Data for a single frame in the pipeline."""

    frame: np.ndarray
    timestamp: float
    face_box: Optional[FaceBox] = None
    landmarks: Optional[FaceLandmarks] = None
    expression: Optional[ExpressionParams] = None
    avatar_frame: Optional[np.ndarray] = None
    stats: PipelineStats = field(default_factory=PipelineStats)


class AvatarPipeline:
    """
    Main pipeline for real-time avatar animation.

    Orchestrates:
    1. Face detection from webcam
    2. Facial landmark extraction
    3. Expression parameter encoding
    4. Expression transfer to avatar
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize the avatar pipeline.

        Args:
            config: Pipeline configuration
        """
        self.config = config or PipelineConfig()
        self.state = PipelineState.IDLE

        # Initialize components
        self._face_detector: Optional[FaceDetector] = None
        self._landmark_extractor: Optional[LandmarkExtractor] = None
        self._expression_encoder: Optional[ExpressionEncoder] = None
        self._transfer: Optional[ExpressionTransfer] = None

        # Avatar state
        self._avatar_image: Optional[np.ndarray] = None
        self._avatar_set = False

        # Camera
        self._camera: Optional[cv2.VideoCapture] = None

        # Threading
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Frame buffer and callbacks
        self._frame_buffer: deque[FrameData] = deque(maxlen=5)
        self._callbacks: list[Callable[[FrameData], None]] = []

        # Statistics
        self._stats = PipelineStats()
        self._frame_times: deque[float] = deque(maxlen=30)

    def initialize(self) -> None:
        """Initialize all pipeline components."""
        print("Initializing face detector...")
        self._face_detector = FaceDetector(
            backend=self.config.detector_backend,
            confidence_threshold=0.5,
        )

        print("Initializing landmark extractor...")
        self._landmark_extractor = LandmarkExtractor(
            backend=self.config.landmark_backend,
            device=self.config.device,
        )

        print("Initializing expression encoder...")
        self._expression_encoder = ExpressionEncoder(
            expression_type=ExpressionType.BLENDSHAPES,
            smooth_factor=self.config.smooth_factor,
        )

        print("Initializing expression transfer...")
        self._transfer = ExpressionTransfer(
            backend=self.config.transfer_backend,
            device=self.config.device,
            output_size=self.config.output_size,
        )

        # Warm up models
        print("Warming up models...")
        self._transfer.warmup()

        print("Pipeline initialized successfully!")

    def set_avatar(self, avatar: np.ndarray | str | Path) -> None:
        """Set the avatar image for expression transfer.

        Args:
            avatar: Avatar image as numpy array, file path, or Path object
        """
        if isinstance(avatar, (str, Path)):
            avatar_image = cv2.imread(str(avatar))
            if avatar_image is None:
                raise FileNotFoundError(f"Could not load avatar from {avatar}")
        else:
            avatar_image = avatar

        self._avatar_image = avatar_image

        if self._transfer:
            self._transfer.set_avatar(avatar_image)
            self._avatar_set = True
            print(f"Avatar set: {avatar_image.shape}")

    def open_camera(self, device_id: Optional[int] = None) -> bool:
        """Open the camera for capture.

        Args:
            device_id: Camera device ID (default from config)

        Returns:
            True if camera opened successfully
        """
        device = device_id if device_id is not None else self.config.camera_id

        self._camera = cv2.VideoCapture(device)
        if not self._camera.isOpened():
            print(f"Failed to open camera {device}")
            return False

        # Set camera properties
        self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_resolution[0])
        self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_resolution[1])
        self._camera.set(cv2.CAP_PROP_FPS, self.config.target_fps)
        self._camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency

        actual_w = int(self._camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera opened: {actual_w}x{actual_h}")

        return True

    def close_camera(self) -> None:
        """Close the camera."""
        if self._camera:
            self._camera.release()
            self._camera = None

    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> FrameData:
        """Process a single frame through the pipeline.

        Args:
            frame: Input BGR frame
            timestamp: Optional frame timestamp

        Returns:
            Processed frame data
        """
        if timestamp is None:
            timestamp = time.perf_counter()

        frame_data = FrameData(frame=frame, timestamp=timestamp)
        stats = frame_data.stats

        total_start = time.perf_counter()

        # Face detection
        detect_start = time.perf_counter()
        face = self._face_detector.detect_single(frame)
        stats.detection_time_ms = (time.perf_counter() - detect_start) * 1000

        if face is None:
            stats.frames_dropped += 1
            return frame_data

        frame_data.face_box = face

        # Crop face region
        face_crop = self._face_detector.crop_face(
            frame,
            face,
            expand=self.config.face_expand_ratio,
            target_size=self.config.output_size,
        )

        # Landmark extraction
        landmark_start = time.perf_counter()
        landmarks = self._landmark_extractor.extract(face_crop)
        stats.landmark_time_ms = (time.perf_counter() - landmark_start) * 1000

        if landmarks is None:
            stats.frames_dropped += 1
            return frame_data

        frame_data.landmarks = landmarks

        # Expression encoding
        expr_start = time.perf_counter()
        expression = self._expression_encoder.encode(landmarks, timestamp)
        stats.expression_time_ms = (time.perf_counter() - expr_start) * 1000
        frame_data.expression = expression

        # Expression transfer (if avatar is set)
        if self._avatar_set and self._transfer:
            transfer_start = time.perf_counter()
            result = self._transfer.transfer(face_crop, landmarks.points)
            stats.transfer_time_ms = (time.perf_counter() - transfer_start) * 1000
            frame_data.avatar_frame = result.image

        # Calculate total latency
        stats.latency_ms = (time.perf_counter() - total_start) * 1000
        stats.frames_processed = 1

        return frame_data

    def _run_loop(self) -> None:
        """Main processing loop (runs in separate thread)."""
        frame_interval = 1.0 / self.config.target_fps

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            if self._camera is None or not self._camera.isOpened():
                time.sleep(0.1)
                continue

            # Capture frame
            ret, frame = self._camera.read()
            if not ret:
                continue

            timestamp = time.perf_counter()

            # Process frame
            try:
                frame_data = self.process_frame(frame, timestamp)
            except Exception as e:
                print(f"Error processing frame: {e}")
                continue

            # Update statistics
            self._frame_times.append(timestamp)
            if len(self._frame_times) > 1:
                time_span = self._frame_times[-1] - self._frame_times[0]
                self._stats.fps = len(self._frame_times) / max(time_span, 0.001)

            self._stats.latency_ms = frame_data.stats.latency_ms
            self._stats.detection_time_ms = frame_data.stats.detection_time_ms
            self._stats.landmark_time_ms = frame_data.stats.landmark_time_ms
            self._stats.expression_time_ms = frame_data.stats.expression_time_ms
            self._stats.transfer_time_ms = frame_data.stats.transfer_time_ms
            self._stats.frames_processed += 1

            # Add to buffer
            with self._lock:
                self._frame_buffer.append(frame_data)

            # Call registered callbacks
            for callback in self._callbacks:
                try:
                    callback(frame_data)
                except Exception as e:
                    print(f"Callback error: {e}")

            # Frame rate limiting
            elapsed = time.perf_counter() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Start the processing pipeline."""
        if self.state == PipelineState.RUNNING:
            return

        if self._camera is None:
            if not self.open_camera():
                raise RuntimeError("Failed to open camera")

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self.state = PipelineState.RUNNING
        print("Pipeline started")

    def stop(self) -> None:
        """Stop the processing pipeline."""
        if self.state != PipelineState.RUNNING:
            return

        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        self.state = PipelineState.IDLE
        print("Pipeline stopped")

    def pause(self) -> None:
        """Pause the pipeline."""
        if self.state == PipelineState.RUNNING:
            self.state = PipelineState.PAUSED

    def resume(self) -> None:
        """Resume the pipeline."""
        if self.state == PipelineState.PAUSED:
            self.state = PipelineState.RUNNING

    def get_latest_frame(self) -> Optional[FrameData]:
        """Get the most recent processed frame.

        Returns:
            Latest frame data or None if buffer is empty
        """
        with self._lock:
            if self._frame_buffer:
                return self._frame_buffer[-1]
        return None

    def get_stats(self) -> PipelineStats:
        """Get current pipeline statistics.

        Returns:
            Pipeline performance statistics
        """
        return self._stats

    def add_callback(self, callback: Callable[[FrameData], None]) -> None:
        """Register a callback for processed frames.

        Args:
            callback: Function to call with each processed frame
        """
        self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[FrameData], None]) -> None:
        """Remove a registered callback.

        Args:
            callback: Callback to remove
        """
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def create_debug_overlay(self, frame_data: FrameData) -> np.ndarray:
        """Create a debug visualization of the frame.

        Args:
            frame_data: Processed frame data

        Returns:
            Frame with debug overlay
        """
        frame = frame_data.frame.copy()

        # Draw face bounding box
        if frame_data.face_box:
            box = frame_data.face_box
            cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{box.confidence:.2f}",
                (box.x1, box.y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        # Draw landmarks
        if frame_data.landmarks and self.config.show_landmarks:
            if frame_data.face_box:
                # Need to offset landmarks to match original frame
                pass
            for point in frame_data.landmarks.get_2d()[:68].astype(int):
                cv2.circle(frame, tuple(point), 2, (0, 0, 255), -1)

        # Draw stats
        stats = frame_data.stats
        y = 30
        stats_text = [
            f"FPS: {self._stats.fps:.1f}",
            f"Latency: {stats.latency_ms:.1f}ms",
            f"Detect: {stats.detection_time_ms:.1f}ms",
            f"Landmark: {stats.landmark_time_ms:.1f}ms",
            f"Transfer: {stats.transfer_time_ms:.1f}ms",
        ]
        for text in stats_text:
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            y += 25

        # Draw expression params
        if frame_data.expression and frame_data.expression.head_pose is not None:
            pose = frame_data.expression.head_pose
            cv2.putText(
                frame,
                f"Pose: P={np.degrees(pose[0]):.1f} Y={np.degrees(pose[1]):.1f} R={np.degrees(pose[2]):.1f}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )

        return frame

    def create_output_frame(
        self,
        frame_data: FrameData,
        show_source: bool = True,
        layout: str = "side_by_side",
    ) -> np.ndarray:
        """Create final output frame with avatar.

        Args:
            frame_data: Processed frame data
            show_source: Whether to show source frame
            layout: 'side_by_side', 'avatar_only', 'source_only'

        Returns:
            Combined output frame
        """
        source = frame_data.frame
        avatar = frame_data.avatar_frame

        if layout == "avatar_only" and avatar is not None:
            return avatar
        elif layout == "source_only":
            return source
        elif layout == "side_by_side" and avatar is not None:
            # Resize source to match avatar
            h, w = avatar.shape[:2]
            source_resized = cv2.resize(source, (w, h))

            # Combine side by side
            combined = np.hstack([source_resized, avatar])
            return combined
        else:
            return source

    def cleanup(self) -> None:
        """Clean up all resources."""
        self.stop()
        self.close_camera()
        self._callbacks.clear()
        self._frame_buffer.clear()

    def __enter__(self) -> "AvatarPipeline":
        """Context manager entry."""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.cleanup()
