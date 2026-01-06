"""
Real-time rendering pipeline.

Handles frame compositing, effects, and output formatting
for the avatar system.
"""

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import cv2
import numpy as np


class RenderBackend(Enum):
    """Available rendering backends."""

    OPENCV = "opencv"  # CPU-based OpenCV
    CUDA = "cuda"  # CUDA-accelerated
    TENSORRT = "tensorrt"  # TensorRT-optimized


@dataclass
class RenderConfig:
    """Rendering configuration."""

    backend: RenderBackend = RenderBackend.OPENCV
    output_size: tuple[int, int] = (1280, 720)
    target_fps: int = 30
    enable_antialiasing: bool = True
    enable_color_correction: bool = True
    background_blur: float = 0.0  # 0-1, blur strength for background
    vignette_strength: float = 0.0  # 0-1
    color_grading: Optional[str] = None  # LUT name or None


@dataclass
class RenderStats:
    """Rendering performance statistics."""

    render_time_ms: float = 0.0
    composite_time_ms: float = 0.0
    effect_time_ms: float = 0.0
    total_time_ms: float = 0.0


class Renderer:
    """
    Real-time renderer for avatar compositing.

    Handles:
    - Frame resizing and formatting
    - Background replacement/blur
    - Color correction and grading
    - Visual effects (vignette, etc.)
    - Output encoding
    """

    def __init__(self, config: Optional[RenderConfig] = None):
        """Initialize renderer.

        Args:
            config: Rendering configuration
        """
        self.config = config or RenderConfig()
        self._lut: Optional[np.ndarray] = None
        self._vignette_mask: Optional[np.ndarray] = None
        self._stats = RenderStats()

        # Post-processing pipeline
        self._post_processors: list[Callable[[np.ndarray], np.ndarray]] = []

        self._init_effects()

    def _init_effects(self) -> None:
        """Initialize effect resources."""
        # Create vignette mask
        if self.config.vignette_strength > 0:
            self._create_vignette_mask()

        # Load color grading LUT
        if self.config.color_grading:
            self._load_lut(self.config.color_grading)

    def _create_vignette_mask(self) -> None:
        """Create vignette effect mask."""
        h, w = self.config.output_size[1], self.config.output_size[0]
        y, x = np.ogrid[:h, :w]

        center_x, center_y = w / 2, h / 2
        max_dist = np.sqrt(center_x**2 + center_y**2)

        dist = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
        dist = dist / max_dist

        # Smooth vignette falloff
        mask = 1 - (dist**2) * self.config.vignette_strength
        mask = np.clip(mask, 0, 1)

        self._vignette_mask = np.stack([mask] * 3, axis=-1).astype(np.float32)

    def _load_lut(self, lut_name: str) -> None:
        """Load color grading LUT.

        Args:
            lut_name: Name of LUT file or preset
        """
        # Placeholder for LUT loading
        # In production, this would load .cube or .3dl files
        pass

    def render(
        self,
        avatar_frame: np.ndarray,
        source_frame: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Render final output frame.

        Args:
            avatar_frame: Generated avatar frame
            source_frame: Optional original webcam frame
            mask: Optional segmentation mask

        Returns:
            Rendered output frame
        """
        total_start = time.perf_counter()

        # Resize to output size
        render_start = time.perf_counter()
        output = self._resize_frame(avatar_frame)
        self._stats.render_time_ms = (time.perf_counter() - render_start) * 1000

        # Composite with background if provided
        composite_start = time.perf_counter()
        if source_frame is not None and mask is not None:
            output = self._composite(output, source_frame, mask)
        self._stats.composite_time_ms = (time.perf_counter() - composite_start) * 1000

        # Apply effects
        effect_start = time.perf_counter()
        output = self._apply_effects(output)
        self._stats.effect_time_ms = (time.perf_counter() - effect_start) * 1000

        # Run custom post-processors
        for processor in self._post_processors:
            output = processor(output)

        self._stats.total_time_ms = (time.perf_counter() - total_start) * 1000

        return output

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame to output size."""
        h, w = frame.shape[:2]
        target_w, target_h = self.config.output_size

        if (w, h) == (target_w, target_h):
            return frame

        # Use high-quality interpolation
        if self.config.enable_antialiasing:
            interpolation = cv2.INTER_LANCZOS4
        else:
            interpolation = cv2.INTER_LINEAR

        return cv2.resize(frame, (target_w, target_h), interpolation=interpolation)

    def _composite(
        self,
        avatar: np.ndarray,
        background: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Composite avatar over background.

        Args:
            avatar: Avatar frame
            background: Background frame
            mask: Segmentation mask (0-1 or 0-255)

        Returns:
            Composited frame
        """
        # Ensure same size
        target_size = (self.config.output_size[0], self.config.output_size[1])
        if background.shape[:2][::-1] != target_size:
            background = cv2.resize(background, target_size)
        if mask.shape[:2][::-1] != target_size:
            mask = cv2.resize(mask, target_size)

        # Normalize mask
        if mask.max() > 1:
            mask = mask.astype(np.float32) / 255.0

        # Ensure 3-channel mask
        if len(mask.shape) == 2:
            mask = np.stack([mask] * 3, axis=-1)

        # Apply background blur if configured
        if self.config.background_blur > 0:
            blur_size = int(self.config.background_blur * 99) | 1  # Ensure odd
            background = cv2.GaussianBlur(background, (blur_size, blur_size), 0)

        # Alpha blend
        avatar_float = avatar.astype(np.float32)
        bg_float = background.astype(np.float32)

        result = avatar_float * mask + bg_float * (1 - mask)

        return result.astype(np.uint8)

    def _apply_effects(self, frame: np.ndarray) -> np.ndarray:
        """Apply visual effects to frame."""
        result = frame.astype(np.float32)

        # Apply vignette
        if self._vignette_mask is not None:
            # Resize mask if needed
            if self._vignette_mask.shape[:2] != result.shape[:2]:
                self._create_vignette_mask()
            result = result * self._vignette_mask

        # Apply color correction
        if self.config.enable_color_correction:
            result = self._apply_color_correction(result)

        # Apply LUT color grading
        if self._lut is not None:
            result = self._apply_lut(result)

        return np.clip(result, 0, 255).astype(np.uint8)

    def _apply_color_correction(self, frame: np.ndarray) -> np.ndarray:
        """Apply automatic color correction."""
        # Simple auto-levels
        result = frame.copy()

        for i in range(3):
            channel = result[:, :, i]
            min_val = np.percentile(channel, 1)
            max_val = np.percentile(channel, 99)

            if max_val > min_val:
                result[:, :, i] = (channel - min_val) * 255 / (max_val - min_val)

        return np.clip(result, 0, 255)

    def _apply_lut(self, frame: np.ndarray) -> np.ndarray:
        """Apply color grading LUT."""
        if self._lut is None:
            return frame

        # LUT application would go here
        # This requires proper 3D LUT interpolation
        return frame

    def add_post_processor(
        self,
        processor: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        """Add a custom post-processing function.

        Args:
            processor: Function that takes and returns a frame
        """
        self._post_processors.append(processor)

    def remove_post_processor(
        self,
        processor: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        """Remove a custom post-processor.

        Args:
            processor: Processor to remove
        """
        if processor in self._post_processors:
            self._post_processors.remove(processor)

    def get_stats(self) -> RenderStats:
        """Get rendering statistics.

        Returns:
            Rendering performance stats
        """
        return self._stats

    def create_side_by_side(
        self,
        left: np.ndarray,
        right: np.ndarray,
        separator_width: int = 2,
        separator_color: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """Create side-by-side comparison view.

        Args:
            left: Left frame
            right: Right frame
            separator_width: Width of separator line
            separator_color: Color of separator (BGR)

        Returns:
            Combined frame
        """
        # Ensure same height
        h = max(left.shape[0], right.shape[0])
        if left.shape[0] != h:
            scale = h / left.shape[0]
            new_w = int(left.shape[1] * scale)
            left = cv2.resize(left, (new_w, h))
        if right.shape[0] != h:
            scale = h / right.shape[0]
            new_w = int(right.shape[1] * scale)
            right = cv2.resize(right, (new_w, h))

        # Create separator
        separator = np.zeros((h, separator_width, 3), dtype=np.uint8)
        separator[:] = separator_color

        # Combine
        return np.hstack([left, separator, right])

    def create_picture_in_picture(
        self,
        main: np.ndarray,
        pip: np.ndarray,
        position: str = "bottom-right",
        pip_scale: float = 0.25,
        padding: int = 20,
        border_width: int = 2,
        border_color: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """Create picture-in-picture view.

        Args:
            main: Main frame
            pip: Picture-in-picture frame
            position: 'top-left', 'top-right', 'bottom-left', 'bottom-right'
            pip_scale: Scale of PIP relative to main
            padding: Padding from edges
            border_width: Width of PIP border
            border_color: Color of border (BGR)

        Returns:
            Frame with PIP overlay
        """
        result = main.copy()
        main_h, main_w = main.shape[:2]

        # Calculate PIP size
        pip_w = int(main_w * pip_scale)
        pip_h = int(main_h * pip_scale)
        pip_resized = cv2.resize(pip, (pip_w, pip_h))

        # Calculate position
        if "left" in position:
            x = padding
        else:
            x = main_w - pip_w - padding

        if "top" in position:
            y = padding
        else:
            y = main_h - pip_h - padding

        # Draw border
        if border_width > 0:
            cv2.rectangle(
                result,
                (x - border_width, y - border_width),
                (x + pip_w + border_width, y + pip_h + border_width),
                border_color,
                border_width,
            )

        # Overlay PIP
        result[y : y + pip_h, x : x + pip_w] = pip_resized

        return result

    def add_watermark(
        self,
        frame: np.ndarray,
        text: str = "AutoBuild",
        position: str = "bottom-right",
        font_scale: float = 0.5,
        color: tuple[int, int, int] = (255, 255, 255),
        opacity: float = 0.5,
    ) -> np.ndarray:
        """Add text watermark to frame.

        Args:
            frame: Input frame
            text: Watermark text
            position: Text position
            font_scale: Font size scale
            color: Text color (BGR)
            opacity: Text opacity (0-1)

        Returns:
            Frame with watermark
        """
        result = frame.copy()
        h, w = frame.shape[:2]

        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1

        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # Calculate position
        padding = 10
        if "left" in position:
            x = padding
        else:
            x = w - text_w - padding

        if "top" in position:
            y = text_h + padding
        else:
            y = h - padding

        # Create overlay for opacity
        overlay = result.copy()
        cv2.putText(overlay, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

        # Blend with opacity
        cv2.addWeighted(overlay, opacity, result, 1 - opacity, 0, result)

        return result
