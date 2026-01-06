"""
Facial landmark extraction module.

Extracts 68/478 facial landmarks for expression analysis and transfer.

Supports:
- MediaPipe Face Mesh (478 landmarks, fastest)
- Face Alignment (68 landmarks, most compatible)
- dlib (68 landmarks, fallback)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from autobuild.core.face_detection import FaceBox


class LandmarkBackend(Enum):
    """Available landmark detection backends."""

    MEDIAPIPE = "mediapipe"
    FACE_ALIGNMENT = "face_alignment"
    DLIB = "dlib"


@dataclass
class FaceLandmarks:
    """Facial landmarks with metadata."""

    points: np.ndarray  # Shape: (N, 2) or (N, 3) for 3D
    confidence: float
    face_box: Optional[FaceBox] = None

    @property
    def num_points(self) -> int:
        return len(self.points)

    @property
    def is_3d(self) -> bool:
        return self.points.shape[1] == 3

    def get_2d(self) -> np.ndarray:
        """Get 2D projection of landmarks."""
        return self.points[:, :2]

    def get_region(self, region: str) -> np.ndarray:
        """Get landmarks for specific facial region.

        Regions (for 68-point model):
        - jaw: 0-16
        - right_eyebrow: 17-21
        - left_eyebrow: 22-26
        - nose: 27-35
        - right_eye: 36-41
        - left_eye: 42-47
        - mouth: 48-67
        """
        regions_68 = {
            "jaw": (0, 17),
            "right_eyebrow": (17, 22),
            "left_eyebrow": (22, 27),
            "nose": (27, 36),
            "right_eye": (36, 42),
            "left_eye": (42, 48),
            "mouth": (48, 68),
        }

        if self.num_points == 68:
            if region in regions_68:
                start, end = regions_68[region]
                return self.points[start:end]
        elif self.num_points == 478:
            # MediaPipe face mesh indices (approximate mappings)
            return self._get_mediapipe_region(region)

        raise ValueError(f"Unknown region: {region}")

    def _get_mediapipe_region(self, region: str) -> np.ndarray:
        """Get MediaPipe face mesh region landmarks."""
        # Key MediaPipe landmark indices for each region
        mediapipe_regions = {
            "jaw": [
                10,
                338,
                297,
                332,
                284,
                251,
                389,
                356,
                454,
                323,
                361,
                288,
                397,
                365,
                379,
                378,
                400,
            ],
            "right_eyebrow": [70, 63, 105, 66, 107],
            "left_eyebrow": [336, 296, 334, 293, 300],
            "nose": [1, 2, 98, 327, 4, 5, 195, 197],
            "right_eye": [33, 160, 158, 133, 153, 144],
            "left_eye": [362, 385, 387, 263, 373, 380],
            "mouth": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13],
        }

        if region in mediapipe_regions:
            indices = mediapipe_regions[region]
            return self.points[indices]
        raise ValueError(f"Unknown region: {region}")

    def normalize(self, image_width: int, image_height: int) -> "FaceLandmarks":
        """Normalize landmarks to [0, 1] range."""
        normalized = self.points.copy().astype(np.float32)
        normalized[:, 0] /= image_width
        normalized[:, 1] /= image_height
        if self.is_3d:
            # Normalize Z using average of width/height
            normalized[:, 2] /= (image_width + image_height) / 2
        return FaceLandmarks(
            points=normalized,
            confidence=self.confidence,
            face_box=self.face_box,
        )

    def denormalize(self, image_width: int, image_height: int) -> "FaceLandmarks":
        """Denormalize landmarks from [0, 1] to pixel coordinates."""
        denormalized = self.points.copy()
        denormalized[:, 0] *= image_width
        denormalized[:, 1] *= image_height
        if self.is_3d:
            denormalized[:, 2] *= (image_width + image_height) / 2
        return FaceLandmarks(
            points=denormalized.astype(np.int32),
            confidence=self.confidence,
            face_box=self.face_box,
        )


class BaseLandmarkExtractor(ABC):
    """Abstract base class for landmark extractors."""

    @abstractmethod
    def extract(
        self,
        image: np.ndarray,
        face_box: Optional[FaceBox] = None,
    ) -> Optional[FaceLandmarks]:
        """Extract landmarks from an image.

        Args:
            image: BGR image as numpy array
            face_box: Optional face bounding box to crop to

        Returns:
            Extracted landmarks or None if face not found
        """
        pass

    @abstractmethod
    def extract_batch(
        self,
        images: list[np.ndarray],
        face_boxes: Optional[list[FaceBox]] = None,
    ) -> list[Optional[FaceLandmarks]]:
        """Extract landmarks from multiple images.

        Args:
            images: List of BGR images
            face_boxes: Optional list of face bounding boxes

        Returns:
            List of extracted landmarks (None for failed detections)
        """
        pass


class MediaPipeLandmarkExtractor(BaseLandmarkExtractor):
    """Landmark extractor using MediaPipe Face Mesh (478 landmarks)."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        refine_landmarks: bool = True,
    ):
        """Initialize MediaPipe Face Mesh.

        Args:
            static_image_mode: If True, process each image independently
            max_num_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
            refine_landmarks: Whether to refine eye and lip landmarks
        """
        import mediapipe as mp

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            refine_landmarks=refine_landmarks,
        )

    def extract(
        self,
        image: np.ndarray,
        face_box: Optional[FaceBox] = None,
    ) -> Optional[FaceLandmarks]:
        """Extract 478 landmarks using MediaPipe Face Mesh."""
        h, w = image.shape[:2]

        # Optionally crop to face region
        if face_box:
            crop = image[face_box.y1 : face_box.y2, face_box.x1 : face_box.x2]
            offset_x, offset_y = face_box.x1, face_box.y1
            crop_h, crop_w = crop.shape[:2]
        else:
            crop = image
            offset_x, offset_y = 0, 0
            crop_h, crop_w = h, w

        rgb_image = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]

        # Convert to numpy array with 3D coordinates
        points = np.array(
            [
                [
                    lm.x * crop_w + offset_x,
                    lm.y * crop_h + offset_y,
                    lm.z * crop_w,  # Z is relative to face width
                ]
                for lm in face_landmarks.landmark
            ],
            dtype=np.float32,
        )

        return FaceLandmarks(
            points=points,
            confidence=1.0,  # MediaPipe doesn't provide per-landmark confidence
            face_box=face_box,
        )

    def extract_batch(
        self,
        images: list[np.ndarray],
        face_boxes: Optional[list[FaceBox]] = None,
    ) -> list[Optional[FaceLandmarks]]:
        """Extract landmarks from multiple images."""
        if face_boxes is None:
            face_boxes = [None] * len(images)

        return [self.extract(img, box) for img, box in zip(images, face_boxes)]


class FaceAlignmentExtractor(BaseLandmarkExtractor):
    """Landmark extractor using face_alignment library (68 landmarks)."""

    def __init__(
        self,
        device: str = "cuda",
        flip_input: bool = False,
        face_detector: str = "sfd",
    ):
        """Initialize face_alignment extractor.

        Args:
            device: 'cuda' or 'cpu'
            flip_input: Whether to flip input horizontally
            face_detector: Face detector to use ('sfd', 'blazeface', 'dlib')
        """
        import face_alignment

        self.fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D,
            device=device,
            flip_input=flip_input,
            face_detector=face_detector,
        )

    def extract(
        self,
        image: np.ndarray,
        face_box: Optional[FaceBox] = None,
    ) -> Optional[FaceLandmarks]:
        """Extract 68 landmarks using face_alignment."""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if face_box:
            detected_faces = [[face_box.x1, face_box.y1, face_box.x2, face_box.y2]]
            preds = self.fa.get_landmarks(rgb_image, detected_faces=detected_faces)
        else:
            preds = self.fa.get_landmarks(rgb_image)

        if preds is None or len(preds) == 0:
            return None

        return FaceLandmarks(
            points=preds[0].astype(np.float32),
            confidence=1.0,
            face_box=face_box,
        )

    def extract_batch(
        self,
        images: list[np.ndarray],
        face_boxes: Optional[list[FaceBox]] = None,
    ) -> list[Optional[FaceLandmarks]]:
        """Extract landmarks from multiple images."""
        if face_boxes is None:
            face_boxes = [None] * len(images)

        return [self.extract(img, box) for img, box in zip(images, face_boxes)]


class DlibLandmarkExtractor(BaseLandmarkExtractor):
    """Landmark extractor using dlib (68 landmarks)."""

    def __init__(self, predictor_path: Optional[str] = None):
        """Initialize dlib landmark extractor.

        Args:
            predictor_path: Path to shape_predictor_68_face_landmarks.dat
        """
        import dlib

        self.detector = dlib.get_frontal_face_detector()

        if predictor_path:
            self.predictor = dlib.shape_predictor(predictor_path)
        else:
            # Try to find the model in common locations
            import os

            common_paths = [
                "models/shape_predictor_68_face_landmarks.dat",
                os.path.expanduser("~/.autobuild/models/shape_predictor_68_face_landmarks.dat"),
            ]
            for path in common_paths:
                if os.path.exists(path):
                    self.predictor = dlib.shape_predictor(path)
                    break
            else:
                raise FileNotFoundError(
                    "dlib shape predictor not found. "
                    "Download from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
                )

    def extract(
        self,
        image: np.ndarray,
        face_box: Optional[FaceBox] = None,
    ) -> Optional[FaceLandmarks]:
        """Extract 68 landmarks using dlib."""
        import dlib

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if face_box:
            rect = dlib.rectangle(face_box.x1, face_box.y1, face_box.x2, face_box.y2)
        else:
            faces = self.detector(gray, 1)
            if len(faces) == 0:
                return None
            rect = faces[0]

        shape = self.predictor(gray, rect)
        points = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=np.float32)

        return FaceLandmarks(
            points=points,
            confidence=1.0,
            face_box=face_box,
        )

    def extract_batch(
        self,
        images: list[np.ndarray],
        face_boxes: Optional[list[FaceBox]] = None,
    ) -> list[Optional[FaceLandmarks]]:
        """Extract landmarks from multiple images."""
        if face_boxes is None:
            face_boxes = [None] * len(images)

        return [self.extract(img, box) for img, box in zip(images, face_boxes)]


class LandmarkExtractor:
    """Unified landmark extractor with automatic backend selection."""

    def __init__(
        self,
        backend: LandmarkBackend = LandmarkBackend.MEDIAPIPE,
        device: str = "cuda",
        enable_fallback: bool = True,
    ):
        """Initialize landmark extractor.

        Args:
            backend: Extraction backend to use
            device: 'cuda' or 'cpu' for neural network backends
            enable_fallback: Whether to try other backends if primary fails
        """
        self.backend = backend
        self.device = device
        self.enable_fallback = enable_fallback
        self._extractor: Optional[BaseLandmarkExtractor] = None

        self._init_extractor()

    def _init_extractor(self) -> None:
        """Initialize the extractor with fallback handling."""
        try:
            if self.backend == LandmarkBackend.MEDIAPIPE:
                self._extractor = MediaPipeLandmarkExtractor()
            elif self.backend == LandmarkBackend.FACE_ALIGNMENT:
                self._extractor = FaceAlignmentExtractor(device=self.device)
            elif self.backend == LandmarkBackend.DLIB:
                self._extractor = DlibLandmarkExtractor()
        except Exception as e:
            print(f"Warning: Failed to initialize {self.backend.value}: {e}")
            if self.enable_fallback:
                try:
                    self._extractor = MediaPipeLandmarkExtractor()
                except Exception:
                    pass

    def extract(
        self,
        image: np.ndarray,
        face_box: Optional[FaceBox] = None,
    ) -> Optional[FaceLandmarks]:
        """Extract facial landmarks from image.

        Args:
            image: BGR image as numpy array
            face_box: Optional face bounding box

        Returns:
            Extracted landmarks or None if extraction failed
        """
        if self._extractor is None:
            return None
        return self._extractor.extract(image, face_box)

    def extract_batch(
        self,
        images: list[np.ndarray],
        face_boxes: Optional[list[FaceBox]] = None,
    ) -> list[Optional[FaceLandmarks]]:
        """Extract landmarks from multiple images.

        Args:
            images: List of BGR images
            face_boxes: Optional list of face bounding boxes

        Returns:
            List of extracted landmarks
        """
        if self._extractor is None:
            return [None] * len(images)
        return self._extractor.extract_batch(images, face_boxes)

    def visualize(
        self,
        image: np.ndarray,
        landmarks: FaceLandmarks,
        color: tuple[int, int, int] = (0, 255, 0),
        radius: int = 2,
        draw_connections: bool = True,
    ) -> np.ndarray:
        """Draw landmarks on image for visualization.

        Args:
            image: BGR image
            landmarks: Extracted landmarks
            color: Point color (BGR)
            radius: Point radius
            draw_connections: Whether to draw landmark connections

        Returns:
            Image with landmarks drawn
        """
        vis_image = image.copy()
        points_2d = landmarks.get_2d().astype(np.int32)

        for point in points_2d:
            cv2.circle(vis_image, tuple(point), radius, color, -1)

        if draw_connections and landmarks.num_points == 68:
            # Draw connections for 68-point model
            connections = [
                list(range(0, 17)),  # Jaw
                list(range(17, 22)),  # Right eyebrow
                list(range(22, 27)),  # Left eyebrow
                list(range(27, 31)),  # Nose bridge
                list(range(31, 36)),  # Nose tip
                list(range(36, 42)) + [36],  # Right eye
                list(range(42, 48)) + [42],  # Left eye
                list(range(48, 60)) + [48],  # Outer lip
                list(range(60, 68)) + [60],  # Inner lip
            ]

            for conn in connections:
                for i in range(len(conn) - 1):
                    pt1 = tuple(points_2d[conn[i]])
                    pt2 = tuple(points_2d[conn[i + 1]])
                    cv2.line(vis_image, pt1, pt2, color, 1)

        return vis_image
