"""
Configuration management for AutoBuild.

Handles loading, saving, and managing application settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class CameraSettings:
    """Camera configuration."""

    device_id: int = 0
    resolution: tuple[int, int] = (1280, 720)
    fps: int = 30


@dataclass
class RenderingSettings:
    """Rendering configuration."""

    backend: str = "pytorch"  # pytorch, tensorrt, onnx
    target_fps: int = 30
    max_latency_ms: float = 100.0
    output_size: tuple[int, int] = (1280, 720)


@dataclass
class AvatarSettings:
    """Avatar configuration."""

    default_avatar: Optional[str] = None
    style: str = "realistic"
    generator_backend: str = "stylegan3"


@dataclass
class TransferSettings:
    """Expression transfer configuration."""

    backend: str = "live_portrait"  # live_portrait, fomm
    smooth_factor: float = 0.3


@dataclass
class VirtualCameraSettings:
    """Virtual camera configuration."""

    enabled: bool = True
    backend: str = "pyvirtualcam"
    device: Optional[str] = None


@dataclass
class Settings:
    """Complete application settings."""

    camera: CameraSettings = field(default_factory=CameraSettings)
    rendering: RenderingSettings = field(default_factory=RenderingSettings)
    avatar: AvatarSettings = field(default_factory=AvatarSettings)
    transfer: TransferSettings = field(default_factory=TransferSettings)
    virtual_camera: VirtualCameraSettings = field(default_factory=VirtualCameraSettings)

    # Paths
    models_dir: str = str(Path.home() / ".autobuild" / "models")
    avatars_dir: str = str(Path.home() / ".autobuild" / "avatars")
    cache_dir: str = str(Path.home() / ".autobuild" / "cache")

    def to_dict(self) -> dict[str, Any]:
        """Convert settings to dictionary."""
        return {
            "camera": {
                "device_id": self.camera.device_id,
                "resolution": list(self.camera.resolution),
                "fps": self.camera.fps,
            },
            "rendering": {
                "backend": self.rendering.backend,
                "target_fps": self.rendering.target_fps,
                "max_latency_ms": self.rendering.max_latency_ms,
                "output_size": list(self.rendering.output_size),
            },
            "avatar": {
                "default_avatar": self.avatar.default_avatar,
                "style": self.avatar.style,
                "generator_backend": self.avatar.generator_backend,
            },
            "transfer": {
                "backend": self.transfer.backend,
                "smooth_factor": self.transfer.smooth_factor,
            },
            "virtual_camera": {
                "enabled": self.virtual_camera.enabled,
                "backend": self.virtual_camera.backend,
                "device": self.virtual_camera.device,
            },
            "paths": {
                "models_dir": self.models_dir,
                "avatars_dir": self.avatars_dir,
                "cache_dir": self.cache_dir,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        """Create settings from dictionary."""
        settings = cls()

        if "camera" in data:
            cam = data["camera"]
            settings.camera = CameraSettings(
                device_id=cam.get("device_id", 0),
                resolution=tuple(cam.get("resolution", [1280, 720])),
                fps=cam.get("fps", 30),
            )

        if "rendering" in data:
            render = data["rendering"]
            settings.rendering = RenderingSettings(
                backend=render.get("backend", "pytorch"),
                target_fps=render.get("target_fps", 30),
                max_latency_ms=render.get("max_latency_ms", 100.0),
                output_size=tuple(render.get("output_size", [1280, 720])),
            )

        if "avatar" in data:
            av = data["avatar"]
            settings.avatar = AvatarSettings(
                default_avatar=av.get("default_avatar"),
                style=av.get("style", "realistic"),
                generator_backend=av.get("generator_backend", "stylegan3"),
            )

        if "transfer" in data:
            trans = data["transfer"]
            settings.transfer = TransferSettings(
                backend=trans.get("backend", "live_portrait"),
                smooth_factor=trans.get("smooth_factor", 0.3),
            )

        if "virtual_camera" in data:
            vcam = data["virtual_camera"]
            settings.virtual_camera = VirtualCameraSettings(
                enabled=vcam.get("enabled", True),
                backend=vcam.get("backend", "pyvirtualcam"),
                device=vcam.get("device"),
            )

        if "paths" in data:
            paths = data["paths"]
            settings.models_dir = paths.get("models_dir", settings.models_dir)
            settings.avatars_dir = paths.get("avatars_dir", settings.avatars_dir)
            settings.cache_dir = paths.get("cache_dir", settings.cache_dir)

        return settings


def get_config_path() -> Path:
    """Get the configuration file path."""
    config_dir = Path.home() / ".autobuild"
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir / "settings.yaml"


def load_config(path: Optional[str] = None) -> Settings:
    """Load configuration from file.

    Args:
        path: Optional config file path (uses default if None)

    Returns:
        Loaded settings
    """
    config_path = Path(path) if path else get_config_path()

    if not config_path.exists():
        return Settings()

    try:
        with open(config_path, "r") as f:
            data = yaml.safe_load(f) or {}
        return Settings.from_dict(data)
    except Exception as e:
        print(f"Warning: Failed to load config from {config_path}: {e}")
        return Settings()


def save_config(settings: Settings, path: Optional[str] = None) -> None:
    """Save configuration to file.

    Args:
        settings: Settings to save
        path: Optional config file path (uses default if None)
    """
    config_path = Path(path) if path else get_config_path()
    config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, "w") as f:
        yaml.safe_dump(settings.to_dict(), f, default_flow_style=False)


def create_default_config() -> None:
    """Create default configuration file if it doesn't exist."""
    config_path = get_config_path()

    if config_path.exists():
        return

    settings = Settings()
    save_config(settings)
    print(f"Created default config at {config_path}")
