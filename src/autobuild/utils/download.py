"""
Model download utilities.

Downloads and manages pre-trained models for the avatar system.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests
from tqdm import tqdm


@dataclass
class ModelInfo:
    """Information about a downloadable model."""

    name: str
    url: str
    filename: str
    size_mb: float
    sha256: Optional[str] = None
    description: str = ""


# Available models for download
AVAILABLE_MODELS = {
    "face_detection_mediapipe": ModelInfo(
        name="MediaPipe Face Detection",
        url="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        filename="blaze_face_short_range.tflite",
        size_mb=0.2,
        description="Fast face detection model for short-range (2m)",
    ),
    "face_mesh_mediapipe": ModelInfo(
        name="MediaPipe Face Mesh",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        filename="face_landmarker.task",
        size_mb=5.0,
        description="478-point face mesh for landmark extraction",
    ),
    "shape_predictor_68": ModelInfo(
        name="dlib 68-point Shape Predictor",
        url="http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
        filename="shape_predictor_68_face_landmarks.dat.bz2",
        size_mb=99.0,
        description="dlib facial landmark predictor (68 points)",
    ),
}


class ModelDownloader:
    """Downloads and manages pre-trained models."""

    def __init__(self, cache_dir: Optional[str] = None):
        """Initialize model downloader.

        Args:
            cache_dir: Directory to store downloaded models
        """
        self.cache_dir = Path(cache_dir or Path.home() / ".autobuild" / "models")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def download(
        self,
        model_name: str,
        force: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Path:
        """Download a model.

        Args:
            model_name: Name of the model to download
            force: Force re-download even if exists
            progress_callback: Optional callback(downloaded, total)

        Returns:
            Path to the downloaded model
        """
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(f"Unknown model: {model_name}")

        model_info = AVAILABLE_MODELS[model_name]
        output_path = self.cache_dir / model_info.filename

        # Check if already downloaded
        if output_path.exists() and not force:
            if self._verify_checksum(output_path, model_info.sha256):
                print(f"Model {model_name} already downloaded: {output_path}")
                return output_path
            else:
                print(f"Checksum mismatch, re-downloading {model_name}")

        # Download
        print(f"Downloading {model_info.name} ({model_info.size_mb:.1f} MB)...")
        self._download_file(model_info.url, output_path, progress_callback)

        # Verify
        if model_info.sha256 and not self._verify_checksum(output_path, model_info.sha256):
            os.unlink(output_path)
            raise RuntimeError(f"Downloaded file checksum mismatch for {model_name}")

        # Handle compressed files
        if output_path.suffix == ".bz2":
            output_path = self._decompress_bz2(output_path)

        return output_path

    def _download_file(
        self,
        url: str,
        output_path: Path,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Download a file with progress bar."""
        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))

        with open(output_path, "wb") as f:
            with tqdm(total=total_size, unit="B", unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
                        if progress_callback:
                            progress_callback(pbar.n, total_size)

    def _verify_checksum(self, path: Path, expected_sha256: Optional[str]) -> bool:
        """Verify file checksum."""
        if expected_sha256 is None:
            return True

        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)

        return sha256.hexdigest() == expected_sha256

    def _decompress_bz2(self, path: Path) -> Path:
        """Decompress a .bz2 file."""
        import bz2

        output_path = path.with_suffix("")
        print(f"Decompressing {path.name}...")

        with bz2.open(path, "rb") as f_in:
            with open(output_path, "wb") as f_out:
                f_out.write(f_in.read())

        os.unlink(path)
        return output_path

    def list_downloaded(self) -> list[str]:
        """List downloaded models.

        Returns:
            List of downloaded model names
        """
        downloaded = []
        for name, info in AVAILABLE_MODELS.items():
            path = self.cache_dir / info.filename
            if path.exists() or path.with_suffix("").exists():
                downloaded.append(name)
        return downloaded

    def list_available(self) -> list[ModelInfo]:
        """List all available models.

        Returns:
            List of available model info
        """
        return list(AVAILABLE_MODELS.values())

    def get_model_path(self, model_name: str) -> Optional[Path]:
        """Get path to a downloaded model.

        Args:
            model_name: Name of the model

        Returns:
            Path to model or None if not downloaded
        """
        if model_name not in AVAILABLE_MODELS:
            return None

        info = AVAILABLE_MODELS[model_name]
        path = self.cache_dir / info.filename

        # Check for decompressed version
        if not path.exists() and path.with_suffix("").exists():
            path = path.with_suffix("")

        return path if path.exists() else None

    def clear_cache(self) -> None:
        """Clear all downloaded models."""
        import shutil

        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True)


def download_models(models: Optional[list[str]] = None, force: bool = False) -> None:
    """Download required models.

    Args:
        models: List of model names to download (None for all)
        force: Force re-download
    """
    downloader = ModelDownloader()

    if models is None:
        models = list(AVAILABLE_MODELS.keys())

    for model_name in models:
        try:
            downloader.download(model_name, force=force)
        except Exception as e:
            print(f"Failed to download {model_name}: {e}")


if __name__ == "__main__":
    # Download all models when run as script
    download_models()
