"""Tests for face detection module."""

import numpy as np
import pytest


class TestFaceBox:
    """Tests for FaceBox dataclass."""

    def test_face_box_properties(self):
        """Test FaceBox property calculations."""
        from autobuild.core.face_detection import FaceBox

        box = FaceBox(x1=100, y1=100, x2=200, y2=250, confidence=0.95)

        assert box.width == 100
        assert box.height == 150
        assert box.center == (150, 175)
        assert box.area == 15000

    def test_face_box_expand(self):
        """Test FaceBox expansion."""
        from autobuild.core.face_detection import FaceBox

        box = FaceBox(x1=100, y1=100, x2=200, y2=200, confidence=0.9)
        expanded = box.expand(factor=1.5)

        # Center should remain the same
        assert expanded.center == box.center
        # Size should be 1.5x
        assert expanded.width == int(box.width * 1.5)
        assert expanded.height == int(box.height * 1.5)

    def test_face_box_clip(self):
        """Test FaceBox clipping to image bounds."""
        from autobuild.core.face_detection import FaceBox

        box = FaceBox(x1=-50, y1=-50, x2=1500, y2=1000, confidence=0.8)
        clipped = box.clip(width=1280, height=720)

        assert clipped.x1 == 0
        assert clipped.y1 == 0
        assert clipped.x2 == 1280
        assert clipped.y2 == 720


class TestFaceDetector:
    """Tests for FaceDetector."""

    def test_detector_initialization(self):
        """Test detector initializes correctly."""
        from autobuild.core.face_detection import FaceDetector, DetectorBackend

        detector = FaceDetector(backend=DetectorBackend.OPENCV)
        assert detector is not None

    def test_detect_returns_list(self):
        """Test detect returns a list."""
        from autobuild.core.face_detection import FaceDetector, DetectorBackend

        detector = FaceDetector(backend=DetectorBackend.OPENCV)
        # Create a blank image
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = detector.detect(image)

        assert isinstance(faces, list)

    def test_detect_single_returns_optional(self):
        """Test detect_single returns FaceBox or None."""
        from autobuild.core.face_detection import FaceDetector, DetectorBackend

        detector = FaceDetector(backend=DetectorBackend.OPENCV)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        face = detector.detect_single(image)

        # Should be None for blank image
        assert face is None


class TestLandmarks:
    """Tests for landmark extraction."""

    def test_landmarks_dataclass(self):
        """Test FaceLandmarks dataclass."""
        from autobuild.core.landmarks import FaceLandmarks

        points = np.random.rand(68, 2).astype(np.float32)
        landmarks = FaceLandmarks(points=points, confidence=0.9)

        assert landmarks.num_points == 68
        assert not landmarks.is_3d

    def test_landmarks_3d(self):
        """Test 3D landmarks."""
        from autobuild.core.landmarks import FaceLandmarks

        points = np.random.rand(478, 3).astype(np.float32)
        landmarks = FaceLandmarks(points=points, confidence=0.95)

        assert landmarks.num_points == 478
        assert landmarks.is_3d

    def test_landmarks_normalize(self):
        """Test landmark normalization."""
        from autobuild.core.landmarks import FaceLandmarks

        points = np.array([[100, 200], [640, 360]], dtype=np.float32)
        landmarks = FaceLandmarks(points=points, confidence=0.9)

        normalized = landmarks.normalize(image_width=640, image_height=480)

        assert normalized.points[0, 0] == pytest.approx(100 / 640)
        assert normalized.points[0, 1] == pytest.approx(200 / 480)


class TestExpressionEncoder:
    """Tests for expression encoding."""

    def test_encoder_initialization(self):
        """Test encoder initializes correctly."""
        from autobuild.core.expression import ExpressionEncoder, ExpressionType

        encoder = ExpressionEncoder(expression_type=ExpressionType.BLENDSHAPES)
        assert encoder is not None

    def test_expression_params_blend(self):
        """Test expression parameter blending."""
        from autobuild.core.expression import ExpressionParams, ExpressionType

        params1 = ExpressionParams(
            values=np.zeros(52),
            expression_type=ExpressionType.BLENDSHAPES,
        )
        params2 = ExpressionParams(
            values=np.ones(52),
            expression_type=ExpressionType.BLENDSHAPES,
        )

        blended = params1.blend(params2, alpha=0.5)

        assert np.allclose(blended.values, 0.5)
