"""Core ML pipeline components for face detection, landmarks, and expression transfer."""

from autobuild.core.face_detection import FaceDetector
from autobuild.core.landmarks import LandmarkExtractor
from autobuild.core.expression import ExpressionEncoder
from autobuild.core.pipeline import AvatarPipeline

__all__ = [
    "FaceDetector",
    "LandmarkExtractor",
    "ExpressionEncoder",
    "AvatarPipeline",
]
