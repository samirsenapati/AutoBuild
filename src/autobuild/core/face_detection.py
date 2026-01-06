"""
Face detection module with multiple backend support.

Supports:
- MediaPipe (default, fastest)
- InsightFace (most accurate)
- OpenCV Haar Cascades (fallback)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np


class DetectorBackend(Enum):
    """Available face detection backends."""

    MEDIAPIPE = "mediapipe"
    INSIGHTFACE = "insightface"
    OPENCV = "opencv"


@dataclass
class FaceBox:
    """Detected face bounding box with confidence score."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_numpy(self) -> np.ndarray:
        """Convert to numpy array [x1, y1, x2, y2, confidence]."""
        return np.array([self.x1, self.y1, self.x2, self.y2, self.confidence])

    def expand(self, factor: float = 1.2) -> "FaceBox":
        """Expand bounding box by a factor around the center."""
        cx, cy = self.center
        new_w = int(self.width * factor)
        new_h = int(self.height * factor)
        return FaceBox(
            x1=cx - new_w // 2,
            y1=cy - new_h // 2,
            x2=cx + new_w // 2,
            y2=cy + new_h // 2,
            confidence=self.confidence,
        )

    def clip(self, width: int, height: int) -> "FaceBox":
        """Clip bounding box to image dimensions."""
        return FaceBox(
            x1=max(0, self.x1),
            y1=max(0, self.y1),
            x2=min(width, self.x2),
            y2=min(height, self.y2),
            confidence=self.confidence,
        )


class BaseFaceDetector(ABC):
    """Abstract base class for face detectors."""

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[FaceBox]:
        """Detect faces in an image.

        Args:
            image: BGR image as numpy array (H, W, 3)

        Returns:
            List of detected face bounding boxes
        """
        pass

    @abstractmethod
    def detect_single(self, image: np.ndarray) -> Optional[FaceBox]:
        """Detect the primary face in an image.

        Args:
            image: BGR image as numpy array (H, W, 3)

        Returns:
            The largest/most confident face, or None if no face detected
        """
        pass


class MediaPipeFaceDetector(BaseFaceDetector):
    """Face detector using MediaPipe."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        model_selection: int = 1,
    ):
        """Initialize MediaPipe face detector.

        Args:
            min_detection_confidence: Minimum confidence for detection (0.0-1.0)
            model_selection: 0 for short-range (2m), 1 for full-range (5m)
        """
        import mediapipe as mp

        self.mp_face_detection = mp.solutions.face_detection
        self.detector = self.mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence,
            model_selection=model_selection,
        )

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        """Detect all faces in image."""
        h, w = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_image)

        faces = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w)
                y2 = int((bbox.ymin + bbox.height) * h)

                faces.append(
                    FaceBox(
                        x1=max(0, x1),
                        y1=max(0, y1),
                        x2=min(w, x2),
                        y2=min(h, y2),
                        confidence=detection.score[0],
                    )
                )

        return faces

    def detect_single(self, image: np.ndarray) -> Optional[FaceBox]:
        """Detect the primary (largest) face."""
        faces = self.detect(image)
        if not faces:
            return None
        return max(faces, key=lambda f: f.area)


class InsightFaceDetector(BaseFaceDetector):
    """Face detector using InsightFace (RetinaFace)."""

    def __init__(
        self,
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.5,
    ):
        """Initialize InsightFace detector.

        Args:
            det_size: Detection input size
            det_thresh: Detection confidence threshold
        """
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=0, det_size=det_size, det_thresh=det_thresh)

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        """Detect all faces in image."""
        faces = self.app.get(image)
        return [
            FaceBox(
                x1=int(face.bbox[0]),
                y1=int(face.bbox[1]),
                x2=int(face.bbox[2]),
                y2=int(face.bbox[3]),
                confidence=float(face.det_score),
            )
            for face in faces
        ]

    def detect_single(self, image: np.ndarray) -> Optional[FaceBox]:
        """Detect the primary (largest) face."""
        faces = self.detect(image)
        if not faces:
            return None
        return max(faces, key=lambda f: f.area)


class OpenCVFaceDetector(BaseFaceDetector):
    """Face detector using OpenCV DNN (fallback)."""

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
    ):
        """Initialize OpenCV DNN face detector.

        Uses the default OpenCV face detector if no model paths provided.
        """
        self.confidence_threshold = confidence_threshold

        if model_path and config_path:
            self.net = cv2.dnn.readNetFromCaffe(config_path, model_path)
        else:
            # Use Haar cascade as ultimate fallback
            self.cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.net = None

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        """Detect all faces in image."""
        if self.net:
            return self._detect_dnn(image)
        return self._detect_cascade(image)

    def _detect_dnn(self, image: np.ndarray) -> list[FaceBox]:
        """Detect using DNN model."""
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                faces.append(
                    FaceBox(
                        x1=max(0, x1),
                        y1=max(0, y1),
                        x2=min(w, x2),
                        y2=min(h, y2),
                        confidence=float(confidence),
                    )
                )
        return faces

    def _detect_cascade(self, image: np.ndarray) -> list[FaceBox]:
        """Detect using Haar cascade (fallback)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        faces = []
        for x, y, w, h in detections:
            faces.append(
                FaceBox(
                    x1=x,
                    y1=y,
                    x2=x + w,
                    y2=y + h,
                    confidence=1.0,  # Cascade doesn't provide confidence
                )
            )
        return faces

    def detect_single(self, image: np.ndarray) -> Optional[FaceBox]:
        """Detect the primary (largest) face."""
        faces = self.detect(image)
        if not faces:
            return None
        return max(faces, key=lambda f: f.area)


class FaceDetector:
    """Unified face detector with automatic backend selection and fallback."""

    def __init__(
        self,
        backend: DetectorBackend = DetectorBackend.MEDIAPIPE,
        confidence_threshold: float = 0.5,
        enable_fallback: bool = True,
    ):
        """Initialize face detector.

        Args:
            backend: Detection backend to use
            confidence_threshold: Minimum detection confidence
            enable_fallback: Whether to try other backends if primary fails
        """
        self.backend = backend
        self.confidence_threshold = confidence_threshold
        self.enable_fallback = enable_fallback
        self._detector: Optional[BaseFaceDetector] = None
        self._fallback_detector: Optional[BaseFaceDetector] = None

        self._init_detector()

    def _init_detector(self) -> None:
        """Initialize the primary detector with fallback."""
        try:
            if self.backend == DetectorBackend.MEDIAPIPE:
                self._detector = MediaPipeFaceDetector(
                    min_detection_confidence=self.confidence_threshold
                )
            elif self.backend == DetectorBackend.INSIGHTFACE:
                self._detector = InsightFaceDetector(det_thresh=self.confidence_threshold)
            elif self.backend == DetectorBackend.OPENCV:
                self._detector = OpenCVFaceDetector(
                    confidence_threshold=self.confidence_threshold
                )
        except Exception as e:
            print(f"Warning: Failed to initialize {self.backend.value}: {e}")
            if self.enable_fallback:
                self._detector = OpenCVFaceDetector(
                    confidence_threshold=self.confidence_threshold
                )

        # Always have OpenCV as fallback
        if self.enable_fallback and self.backend != DetectorBackend.OPENCV:
            try:
                self._fallback_detector = OpenCVFaceDetector(
                    confidence_threshold=self.confidence_threshold
                )
            except Exception:
                pass

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        """Detect all faces in image.

        Args:
            image: BGR image as numpy array

        Returns:
            List of detected face bounding boxes
        """
        if self._detector is None:
            return []

        faces = self._detector.detect(image)
        if not faces and self._fallback_detector:
            faces = self._fallback_detector.detect(image)

        return faces

    def detect_single(self, image: np.ndarray) -> Optional[FaceBox]:
        """Detect the primary face in image.

        Args:
            image: BGR image as numpy array

        Returns:
            The primary face bounding box, or None if no face detected
        """
        if self._detector is None:
            return None

        face = self._detector.detect_single(image)
        if face is None and self._fallback_detector:
            face = self._fallback_detector.detect_single(image)

        return face

    def crop_face(
        self,
        image: np.ndarray,
        face: FaceBox,
        expand: float = 1.3,
        target_size: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """Crop and optionally resize a face region.

        Args:
            image: Source image
            face: Face bounding box
            expand: Expansion factor around face
            target_size: Optional (width, height) to resize to

        Returns:
            Cropped face image
        """
        h, w = image.shape[:2]
        expanded = face.expand(expand).clip(w, h)
        cropped = image[expanded.y1 : expanded.y2, expanded.x1 : expanded.x2]

        if target_size:
            cropped = cv2.resize(cropped, target_size, interpolation=cv2.INTER_LANCZOS4)

        return cropped
