"""
AutoBuild - Real-time Photorealistic AI Avatar System

A system that drives a synthetic human face on video calls using your facial expressions.
"""

__version__ = "0.1.0"
__author__ = "AutoBuild Team"

from autobuild.core.pipeline import AvatarPipeline
from autobuild.core.face_detection import FaceDetector
from autobuild.core.landmarks import LandmarkExtractor
from autobuild.core.expression import ExpressionEncoder
from autobuild.avatar.generator import AvatarGenerator
from autobuild.rendering.renderer import Renderer

__all__ = [
    "AvatarPipeline",
    "FaceDetector",
    "LandmarkExtractor",
    "ExpressionEncoder",
    "AvatarGenerator",
    "Renderer",
]
