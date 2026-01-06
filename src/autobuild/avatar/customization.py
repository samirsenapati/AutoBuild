"""
Avatar customization tools.

Provides tools for customizing avatar appearance including:
- Facial feature adjustment
- Hair/eye color changes
- Accessory overlays
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from autobuild.avatar.generator import GeneratedAvatar


class AvatarStyle(Enum):
    """Avatar style presets."""

    REALISTIC = "realistic"
    ARTISTIC = "artistic"
    CARTOON = "cartoon"
    ANIME = "anime"


@dataclass
class CustomizationParams:
    """Parameters for avatar customization."""

    # Color adjustments
    skin_tone: float = 0.0  # -1 to 1
    hair_color: Optional[tuple[int, int, int]] = None  # BGR
    eye_color: Optional[tuple[int, int, int]] = None  # BGR

    # Feature adjustments
    face_width: float = 0.0  # -1 to 1
    eye_size: float = 0.0  # -1 to 1
    nose_size: float = 0.0  # -1 to 1
    mouth_size: float = 0.0  # -1 to 1

    # Style adjustments
    smoothness: float = 0.0  # 0 to 1
    sharpness: float = 0.0  # 0 to 1
    contrast: float = 0.0  # -1 to 1
    brightness: float = 0.0  # -1 to 1
    saturation: float = 0.0  # -1 to 1

    # Accessories
    glasses: Optional[str] = None  # 'round', 'square', 'aviator'
    hat: Optional[str] = None
    background: Optional[tuple[int, int, int]] = None  # BGR background color


class AvatarCustomizer:
    """
    Customizes avatar appearance through image processing.

    Provides non-destructive adjustments to generated avatars.
    """

    def __init__(self):
        """Initialize avatar customizer."""
        self._accessory_cache: dict[str, np.ndarray] = {}

    def apply(
        self,
        avatar: GeneratedAvatar,
        params: CustomizationParams,
    ) -> GeneratedAvatar:
        """Apply customization parameters to an avatar.

        Args:
            avatar: Avatar to customize
            params: Customization parameters

        Returns:
            Customized avatar
        """
        image = avatar.image.copy()

        # Apply color adjustments
        image = self._apply_color_adjustments(image, params)

        # Apply style adjustments
        image = self._apply_style_adjustments(image, params)

        # Apply feature adjustments (requires face landmarks)
        if any([params.face_width, params.eye_size, params.nose_size, params.mouth_size]):
            image = self._apply_feature_adjustments(image, params)

        # Apply background
        if params.background:
            image = self._apply_background(image, params.background)

        # Apply accessories
        if params.glasses:
            image = self._apply_glasses(image, params.glasses)

        return GeneratedAvatar(
            image=image,
            latent=avatar.latent,
            seed=avatar.seed,
            config=avatar.config,
        )

    def _apply_color_adjustments(
        self,
        image: np.ndarray,
        params: CustomizationParams,
    ) -> np.ndarray:
        """Apply color-based adjustments."""
        result = image.astype(np.float32)

        # Brightness adjustment
        if params.brightness != 0:
            result += params.brightness * 50
            result = np.clip(result, 0, 255)

        # Contrast adjustment
        if params.contrast != 0:
            factor = 1 + params.contrast
            result = (result - 127.5) * factor + 127.5
            result = np.clip(result, 0, 255)

        # Saturation adjustment
        if params.saturation != 0:
            hsv = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] *= 1 + params.saturation
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
            result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

        # Skin tone adjustment
        if params.skin_tone != 0:
            result = self._adjust_skin_tone(result, params.skin_tone)

        return result.astype(np.uint8)

    def _adjust_skin_tone(self, image: np.ndarray, adjustment: float) -> np.ndarray:
        """Adjust skin tone (warmth/coolness)."""
        result = image.copy()

        # Simple skin tone adjustment via color channel manipulation
        if adjustment > 0:
            # Warmer (more red/yellow)
            result[:, :, 2] += adjustment * 20  # Red
            result[:, :, 1] += adjustment * 10  # Green
        else:
            # Cooler (less red)
            result[:, :, 2] += adjustment * 20  # Reduce red
            result[:, :, 0] -= adjustment * 10  # Add blue

        return np.clip(result, 0, 255)

    def _apply_style_adjustments(
        self,
        image: np.ndarray,
        params: CustomizationParams,
    ) -> np.ndarray:
        """Apply style-based adjustments."""
        result = image.copy()

        # Smoothness (bilateral filter)
        if params.smoothness > 0:
            d = int(5 + params.smoothness * 10)
            sigma = 50 + params.smoothness * 100
            result = cv2.bilateralFilter(result, d, sigma, sigma)

        # Sharpness (unsharp mask)
        if params.sharpness > 0:
            blurred = cv2.GaussianBlur(result, (5, 5), 0)
            result = cv2.addWeighted(result, 1 + params.sharpness, blurred, -params.sharpness, 0)

        return result

    def _apply_feature_adjustments(
        self,
        image: np.ndarray,
        params: CustomizationParams,
    ) -> np.ndarray:
        """Apply facial feature adjustments (simplified)."""
        h, w = image.shape[:2]
        result = image.copy()

        # Face width adjustment via horizontal scaling
        if params.face_width != 0:
            scale = 1 + params.face_width * 0.2
            center_x = w // 2

            # Create mapping for horizontal distortion
            map_x = np.zeros((h, w), dtype=np.float32)
            map_y = np.zeros((h, w), dtype=np.float32)

            for y in range(h):
                for x in range(w):
                    # Distance from center, normalized
                    dx = (x - center_x) / center_x
                    # Apply scaling based on distance from center
                    new_dx = dx * scale
                    new_x = center_x + new_dx * center_x
                    map_x[y, x] = new_x
                    map_y[y, x] = y

            result = cv2.remap(
                result, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
            )

        return result

    def _apply_background(
        self,
        image: np.ndarray,
        background_color: tuple[int, int, int],
    ) -> np.ndarray:
        """Replace background with solid color."""
        # Simple background replacement using edge detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

        # Dilate mask to include edges
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        mask = mask.astype(np.float32) / 255.0

        # Create background
        background = np.zeros_like(image)
        background[:] = background_color

        # Blend
        mask_3d = np.stack([mask] * 3, axis=-1)
        result = image * mask_3d + background * (1 - mask_3d)

        return result.astype(np.uint8)

    def _apply_glasses(self, image: np.ndarray, style: str) -> np.ndarray:
        """Overlay glasses on the avatar."""
        # Simplified glasses overlay
        h, w = image.shape[:2]
        result = image.copy()

        # Approximate eye positions (center of face, upper third)
        eye_y = int(h * 0.35)
        left_eye_x = int(w * 0.35)
        right_eye_x = int(w * 0.65)

        # Draw simple glasses shapes
        if style == "round":
            radius = int(w * 0.08)
            cv2.circle(result, (left_eye_x, eye_y), radius, (20, 20, 20), 2)
            cv2.circle(result, (right_eye_x, eye_y), radius, (20, 20, 20), 2)
            cv2.line(result, (left_eye_x + radius, eye_y), (right_eye_x - radius, eye_y), (20, 20, 20), 2)
        elif style == "square":
            size = int(w * 0.08)
            cv2.rectangle(
                result,
                (left_eye_x - size, eye_y - size // 2),
                (left_eye_x + size, eye_y + size // 2),
                (20, 20, 20),
                2,
            )
            cv2.rectangle(
                result,
                (right_eye_x - size, eye_y - size // 2),
                (right_eye_x + size, eye_y + size // 2),
                (20, 20, 20),
                2,
            )
            cv2.line(result, (left_eye_x + size, eye_y), (right_eye_x - size, eye_y), (20, 20, 20), 2)
        elif style == "aviator":
            # Teardrop shape
            for cx in [left_eye_x, right_eye_x]:
                pts = np.array(
                    [
                        [cx - 30, eye_y - 15],
                        [cx + 30, eye_y - 15],
                        [cx + 25, eye_y + 20],
                        [cx, eye_y + 30],
                        [cx - 25, eye_y + 20],
                    ],
                    np.int32,
                )
                cv2.polylines(result, [pts], True, (20, 20, 20), 2)
            cv2.line(result, (left_eye_x + 30, eye_y), (right_eye_x - 30, eye_y), (20, 20, 20), 2)

        return result

    def create_expression_variants(
        self,
        avatar: GeneratedAvatar,
        expressions: list[str],
    ) -> dict[str, GeneratedAvatar]:
        """Create avatar variants with different expressions.

        This is a placeholder - actual expression variants would require
        the expression transfer model.

        Args:
            avatar: Base avatar
            expressions: List of expression names

        Returns:
            Dictionary mapping expression names to avatars
        """
        variants = {}
        for expr in expressions:
            # For now, just return copies
            variants[expr] = GeneratedAvatar(
                image=avatar.image.copy(),
                latent=avatar.latent,
                seed=avatar.seed,
                config=avatar.config,
            )
        return variants

    def adjust_for_lighting(
        self,
        avatar: GeneratedAvatar,
        ambient_color: tuple[int, int, int] = (255, 255, 255),
        intensity: float = 1.0,
    ) -> GeneratedAvatar:
        """Adjust avatar to match ambient lighting conditions.

        Args:
            avatar: Avatar to adjust
            ambient_color: Ambient light color (BGR)
            intensity: Light intensity multiplier

        Returns:
            Adjusted avatar
        """
        image = avatar.image.astype(np.float32)

        # Normalize ambient color
        ambient = np.array(ambient_color, dtype=np.float32) / 255.0

        # Apply color cast
        for i in range(3):
            image[:, :, i] *= ambient[i] * intensity

        image = np.clip(image, 0, 255).astype(np.uint8)

        return GeneratedAvatar(
            image=image,
            latent=avatar.latent,
            seed=avatar.seed,
            config=avatar.config,
        )
