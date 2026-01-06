"""
Expression parameter extraction and encoding module.

Extracts facial expression parameters (blendshapes, action units) from landmarks
for driving avatar animation.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from autobuild.core.landmarks import FaceLandmarks


class ExpressionType(Enum):
    """Types of expression encoding."""

    BLENDSHAPES = "blendshapes"  # ARKit-style blendshapes (52 params)
    ACTION_UNITS = "action_units"  # FACS Action Units
    LATENT = "latent"  # Learned latent representation


@dataclass
class ExpressionParams:
    """Facial expression parameters."""

    values: np.ndarray  # Expression parameter values
    expression_type: ExpressionType
    head_pose: Optional[np.ndarray] = None  # [pitch, yaw, roll] in radians
    eye_gaze: Optional[np.ndarray] = None  # [left_x, left_y, right_x, right_y]
    timestamp: float = 0.0

    # Blendshape names (ARKit compatible)
    BLENDSHAPE_NAMES: list[str] = field(
        default_factory=lambda: [
            "browDownLeft",
            "browDownRight",
            "browInnerUp",
            "browOuterUpLeft",
            "browOuterUpRight",
            "cheekPuff",
            "cheekSquintLeft",
            "cheekSquintRight",
            "eyeBlinkLeft",
            "eyeBlinkRight",
            "eyeLookDownLeft",
            "eyeLookDownRight",
            "eyeLookInLeft",
            "eyeLookInRight",
            "eyeLookOutLeft",
            "eyeLookOutRight",
            "eyeLookUpLeft",
            "eyeLookUpRight",
            "eyeSquintLeft",
            "eyeSquintRight",
            "eyeWideLeft",
            "eyeWideRight",
            "jawForward",
            "jawLeft",
            "jawOpen",
            "jawRight",
            "mouthClose",
            "mouthDimpleLeft",
            "mouthDimpleRight",
            "mouthFrownLeft",
            "mouthFrownRight",
            "mouthFunnel",
            "mouthLeft",
            "mouthLowerDownLeft",
            "mouthLowerDownRight",
            "mouthPressLeft",
            "mouthPressRight",
            "mouthPucker",
            "mouthRight",
            "mouthRollLower",
            "mouthRollUpper",
            "mouthShrugLower",
            "mouthShrugUpper",
            "mouthSmileLeft",
            "mouthSmileRight",
            "mouthStretchLeft",
            "mouthStretchRight",
            "mouthUpperUpLeft",
            "mouthUpperUpRight",
            "noseSneerLeft",
            "noseSneerRight",
            "tongueOut",
        ]
    )

    @property
    def num_params(self) -> int:
        return len(self.values)

    def get_param(self, name: str) -> float:
        """Get expression parameter by name."""
        if self.expression_type == ExpressionType.BLENDSHAPES:
            try:
                idx = self.BLENDSHAPE_NAMES.index(name)
                return float(self.values[idx])
            except ValueError:
                raise KeyError(f"Unknown blendshape: {name}")
        raise NotImplementedError(f"get_param not implemented for {self.expression_type}")

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary of named parameters."""
        if self.expression_type == ExpressionType.BLENDSHAPES:
            return dict(zip(self.BLENDSHAPE_NAMES, self.values.tolist()))
        return {f"param_{i}": float(v) for i, v in enumerate(self.values)}

    def blend(self, other: "ExpressionParams", alpha: float = 0.5) -> "ExpressionParams":
        """Blend two expression parameter sets."""
        if self.expression_type != other.expression_type:
            raise ValueError("Cannot blend different expression types")

        blended_values = self.values * (1 - alpha) + other.values * alpha

        blended_pose = None
        if self.head_pose is not None and other.head_pose is not None:
            blended_pose = self.head_pose * (1 - alpha) + other.head_pose * alpha

        blended_gaze = None
        if self.eye_gaze is not None and other.eye_gaze is not None:
            blended_gaze = self.eye_gaze * (1 - alpha) + other.eye_gaze * alpha

        return ExpressionParams(
            values=blended_values,
            expression_type=self.expression_type,
            head_pose=blended_pose,
            eye_gaze=blended_gaze,
            timestamp=other.timestamp,
        )


class ExpressionEncoder:
    """
    Encodes facial landmarks into expression parameters.

    Uses geometric analysis of landmark positions to estimate:
    - 52 ARKit-compatible blendshapes
    - Head pose (pitch, yaw, roll)
    - Eye gaze direction
    """

    def __init__(
        self,
        expression_type: ExpressionType = ExpressionType.BLENDSHAPES,
        smooth_factor: float = 0.3,
    ):
        """Initialize expression encoder.

        Args:
            expression_type: Type of expression encoding to use
            smooth_factor: Temporal smoothing factor (0 = no smoothing, 1 = full smoothing)
        """
        self.expression_type = expression_type
        self.smooth_factor = smooth_factor
        self._prev_params: Optional[ExpressionParams] = None

        # Landmark indices for 68-point model
        self._indices_68 = {
            "jaw": list(range(0, 17)),
            "right_eyebrow": list(range(17, 22)),
            "left_eyebrow": list(range(22, 27)),
            "nose_bridge": list(range(27, 31)),
            "nose_tip": list(range(31, 36)),
            "right_eye": list(range(36, 42)),
            "left_eye": list(range(42, 48)),
            "outer_lip": list(range(48, 60)),
            "inner_lip": list(range(60, 68)),
        }

        # Reference distances for normalization (computed from neutral face)
        self._ref_eye_height: Optional[float] = None
        self._ref_mouth_width: Optional[float] = None

    def encode(
        self,
        landmarks: FaceLandmarks,
        timestamp: float = 0.0,
    ) -> ExpressionParams:
        """Encode landmarks into expression parameters.

        Args:
            landmarks: Facial landmarks
            timestamp: Frame timestamp

        Returns:
            Encoded expression parameters
        """
        if self.expression_type == ExpressionType.BLENDSHAPES:
            params = self._encode_blendshapes(landmarks, timestamp)
        else:
            raise NotImplementedError(f"Encoding for {self.expression_type} not implemented")

        # Apply temporal smoothing
        if self._prev_params is not None and self.smooth_factor > 0:
            params = self._prev_params.blend(params, 1 - self.smooth_factor)

        self._prev_params = params
        return params

    def _encode_blendshapes(
        self,
        landmarks: FaceLandmarks,
        timestamp: float,
    ) -> ExpressionParams:
        """Encode landmarks into ARKit-compatible blendshapes."""
        points = landmarks.get_2d()
        num_landmarks = landmarks.num_points

        # Initialize blendshape values
        blendshapes = np.zeros(52, dtype=np.float32)

        # Compute head pose
        head_pose = self._estimate_head_pose(landmarks)

        if num_landmarks == 68:
            blendshapes = self._compute_blendshapes_68(points)
        elif num_landmarks == 478:
            blendshapes = self._compute_blendshapes_478(points)

        # Estimate eye gaze
        eye_gaze = self._estimate_eye_gaze(landmarks)

        return ExpressionParams(
            values=blendshapes,
            expression_type=ExpressionType.BLENDSHAPES,
            head_pose=head_pose,
            eye_gaze=eye_gaze,
            timestamp=timestamp,
        )

    def _compute_blendshapes_68(self, points: np.ndarray) -> np.ndarray:
        """Compute blendshapes from 68-point landmarks."""
        blendshapes = np.zeros(52, dtype=np.float32)

        # Get key landmark groups
        right_eye = points[36:42]
        left_eye = points[42:48]
        outer_lip = points[48:60]
        inner_lip = points[60:68]
        right_brow = points[17:22]
        left_brow = points[22:27]
        nose = points[27:36]
        jaw = points[0:17]

        # Compute reference distances if not set
        if self._ref_eye_height is None:
            self._ref_eye_height = self._compute_eye_aspect_ratio(right_eye) * 20
        if self._ref_mouth_width is None:
            self._ref_mouth_width = np.linalg.norm(outer_lip[0] - outer_lip[6])

        # Eye blinks (indices 8, 9)
        right_ear = self._compute_eye_aspect_ratio(right_eye)
        left_ear = self._compute_eye_aspect_ratio(left_eye)
        blendshapes[8] = np.clip(1.0 - right_ear / 0.25, 0, 1)  # eyeBlinkLeft
        blendshapes[9] = np.clip(1.0 - left_ear / 0.25, 0, 1)  # eyeBlinkRight

        # Eye wide (indices 20, 21)
        blendshapes[20] = np.clip((right_ear - 0.25) / 0.15, 0, 1)  # eyeWideLeft
        blendshapes[21] = np.clip((left_ear - 0.25) / 0.15, 0, 1)  # eyeWideRight

        # Mouth open (index 24)
        mouth_height = np.linalg.norm(inner_lip[2] - inner_lip[6])
        mouth_width = np.linalg.norm(outer_lip[0] - outer_lip[6])
        mouth_open_ratio = mouth_height / max(mouth_width, 1e-6)
        blendshapes[24] = np.clip(mouth_open_ratio / 0.5, 0, 1)  # jawOpen

        # Mouth smile (indices 43, 44)
        left_corner = outer_lip[0]
        right_corner = outer_lip[6]
        mouth_center = (inner_lip[2] + inner_lip[6]) / 2
        left_smile = left_corner[1] - mouth_center[1]
        right_smile = right_corner[1] - mouth_center[1]
        blendshapes[43] = np.clip(-left_smile / 10, 0, 1)  # mouthSmileLeft
        blendshapes[44] = np.clip(-right_smile / 10, 0, 1)  # mouthSmileRight

        # Mouth frown (indices 29, 30)
        blendshapes[29] = np.clip(left_smile / 10, 0, 1)  # mouthFrownLeft
        blendshapes[30] = np.clip(right_smile / 10, 0, 1)  # mouthFrownRight

        # Mouth pucker (index 37)
        lip_horizontal = np.linalg.norm(outer_lip[0] - outer_lip[6])
        blendshapes[37] = np.clip(1.0 - lip_horizontal / self._ref_mouth_width, 0, 1)  # mouthPucker

        # Mouth funnel (index 31)
        lip_roundness = mouth_height / max(lip_horizontal, 1e-6)
        blendshapes[31] = np.clip(lip_roundness - 0.3, 0, 1)  # mouthFunnel

        # Eyebrow movements
        # Average eyebrow height relative to eye
        right_brow_height = np.mean(right_brow[:, 1]) - np.mean(right_eye[:, 1])
        left_brow_height = np.mean(left_brow[:, 1]) - np.mean(left_eye[:, 1])

        # Brow down (indices 0, 1)
        blendshapes[0] = np.clip(right_brow_height / 15, 0, 1)  # browDownLeft
        blendshapes[1] = np.clip(left_brow_height / 15, 0, 1)  # browDownRight

        # Brow inner up (index 2)
        inner_brow_raise = -(right_brow[0][1] + left_brow[4][1]) / 2
        blendshapes[2] = np.clip(inner_brow_raise / 10, 0, 1)  # browInnerUp

        # Cheek puff (index 5) - approximate from jaw width
        jaw_width = np.linalg.norm(jaw[3] - jaw[13])
        ref_jaw_width = np.linalg.norm(jaw[0] - jaw[16])
        blendshapes[5] = np.clip((jaw_width / ref_jaw_width - 0.8) / 0.2, 0, 1)  # cheekPuff

        return blendshapes

    def _compute_blendshapes_478(self, points: np.ndarray) -> np.ndarray:
        """Compute blendshapes from 478-point MediaPipe landmarks."""
        blendshapes = np.zeros(52, dtype=np.float32)

        # MediaPipe key landmark indices
        # Right eye: 33, 160, 158, 133, 153, 144
        right_eye = points[[33, 160, 158, 133, 153, 144]]
        # Left eye: 362, 385, 387, 263, 373, 380
        left_eye = points[[362, 385, 387, 263, 373, 380]]
        # Lips outer: 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409
        outer_lip = points[[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409]]
        # Lips inner: 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415
        inner_lip = points[[78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415]]

        # Compute reference distances
        if self._ref_eye_height is None:
            self._ref_eye_height = self._compute_eye_aspect_ratio(right_eye) * 20
        if self._ref_mouth_width is None:
            self._ref_mouth_width = np.linalg.norm(outer_lip[0] - outer_lip[6])

        # Eye blinks
        right_ear = self._compute_eye_aspect_ratio(right_eye)
        left_ear = self._compute_eye_aspect_ratio(left_eye)
        blendshapes[8] = np.clip(1.0 - right_ear / 0.25, 0, 1)
        blendshapes[9] = np.clip(1.0 - left_ear / 0.25, 0, 1)

        # Mouth measurements
        mouth_height = np.linalg.norm(inner_lip[3] - inner_lip[9])
        mouth_width = np.linalg.norm(outer_lip[0] - outer_lip[6])
        blendshapes[24] = np.clip(mouth_height / max(mouth_width, 1e-6) / 0.5, 0, 1)

        # Smile detection
        left_corner_y = outer_lip[0][1]
        right_corner_y = outer_lip[6][1]
        mouth_center_y = (inner_lip[3][1] + inner_lip[9][1]) / 2
        blendshapes[43] = np.clip(-(left_corner_y - mouth_center_y) / 10, 0, 1)
        blendshapes[44] = np.clip(-(right_corner_y - mouth_center_y) / 10, 0, 1)

        return blendshapes

    def _compute_eye_aspect_ratio(self, eye_points: np.ndarray) -> float:
        """Compute Eye Aspect Ratio (EAR) for blink detection."""
        # Vertical distances
        v1 = np.linalg.norm(eye_points[1] - eye_points[5])
        v2 = np.linalg.norm(eye_points[2] - eye_points[4])
        # Horizontal distance
        h = np.linalg.norm(eye_points[0] - eye_points[3])

        ear = (v1 + v2) / (2.0 * max(h, 1e-6))
        return float(ear)

    def _estimate_head_pose(self, landmarks: FaceLandmarks) -> np.ndarray:
        """Estimate head pose (pitch, yaw, roll) from landmarks."""
        points = landmarks.get_2d()

        if landmarks.num_points == 68:
            # Use nose tip and face contour for pose estimation
            nose_tip = points[30]
            left_face = points[0]
            right_face = points[16]
            top_face = points[27]
            bottom_face = points[8]
        elif landmarks.num_points == 478:
            # MediaPipe indices
            nose_tip = points[1]
            left_face = points[234]
            right_face = points[454]
            top_face = points[10]
            bottom_face = points[152]
        else:
            return np.zeros(3, dtype=np.float32)

        # Simple geometric pose estimation
        # Yaw: horizontal asymmetry
        left_dist = np.linalg.norm(nose_tip - left_face)
        right_dist = np.linalg.norm(nose_tip - right_face)
        yaw = np.arctan2(right_dist - left_dist, (left_dist + right_dist) / 2)

        # Pitch: vertical position of nose relative to face
        face_height = np.linalg.norm(top_face - bottom_face)
        nose_relative = (nose_tip[1] - top_face[1]) / max(face_height, 1e-6)
        pitch = (nose_relative - 0.5) * np.pi / 4

        # Roll: tilt of face
        face_vector = right_face - left_face
        roll = np.arctan2(face_vector[1], face_vector[0])

        return np.array([pitch, yaw, roll], dtype=np.float32)

    def _estimate_eye_gaze(self, landmarks: FaceLandmarks) -> np.ndarray:
        """Estimate eye gaze direction from landmarks."""
        points = landmarks.get_2d()

        if landmarks.num_points == 68:
            # Right eye center
            right_eye = points[36:42]
            right_center = np.mean(right_eye, axis=0)
            # Left eye center
            left_eye = points[42:48]
            left_center = np.mean(left_eye, axis=0)
            # Iris positions (approximate as eye center)
            right_iris = right_center
            left_iris = left_center
        elif landmarks.num_points == 478:
            # MediaPipe provides iris landmarks
            right_iris = points[468]  # Right iris center
            left_iris = points[473]  # Left iris center
            right_center = np.mean(points[[33, 133]], axis=0)
            left_center = np.mean(points[[362, 263]], axis=0)
        else:
            return np.zeros(4, dtype=np.float32)

        # Normalize gaze relative to eye bounds
        right_gaze = (right_iris - right_center) / 10
        left_gaze = (left_iris - left_center) / 10

        return np.array(
            [right_gaze[0], right_gaze[1], left_gaze[0], left_gaze[1]], dtype=np.float32
        )

    def reset(self) -> None:
        """Reset encoder state (clears smoothing buffer)."""
        self._prev_params = None
        self._ref_eye_height = None
        self._ref_mouth_width = None
