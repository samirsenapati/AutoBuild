"""
Avatar generation using StyleGAN3 or Stable Diffusion.

Generates high-quality synthetic face images for use as avatars.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np


class GeneratorBackend(Enum):
    """Available avatar generation backends."""

    STYLEGAN3 = "stylegan3"
    STABLE_DIFFUSION = "stable_diffusion"
    PRESET = "preset"  # Use preset avatars


class AvatarStyle(Enum):
    """Avatar style presets."""

    REALISTIC = "realistic"
    ARTISTIC = "artistic"
    CARTOON = "cartoon"
    ANIME = "anime"


@dataclass
class AvatarConfig:
    """Configuration for avatar generation."""

    style: AvatarStyle = AvatarStyle.REALISTIC
    gender: Optional[str] = None  # 'male', 'female', or None for random
    age: Optional[str] = None  # 'young', 'middle', 'old'
    ethnicity: Optional[str] = None
    seed: Optional[int] = None
    output_size: tuple[int, int] = (512, 512)


@dataclass
class GeneratedAvatar:
    """Generated avatar with metadata."""

    image: np.ndarray  # BGR image
    latent: Optional[np.ndarray] = None  # Latent vector (for interpolation)
    seed: int = 0
    config: Optional[AvatarConfig] = None


class BaseAvatarGenerator(ABC):
    """Abstract base class for avatar generators."""

    @abstractmethod
    def generate(self, config: Optional[AvatarConfig] = None) -> GeneratedAvatar:
        """Generate a new avatar.

        Args:
            config: Generation configuration

        Returns:
            Generated avatar
        """
        pass

    @abstractmethod
    def generate_variations(
        self,
        avatar: GeneratedAvatar,
        num_variations: int = 4,
        variation_strength: float = 0.3,
    ) -> list[GeneratedAvatar]:
        """Generate variations of an existing avatar.

        Args:
            avatar: Base avatar
            num_variations: Number of variations to generate
            variation_strength: How different variations should be (0-1)

        Returns:
            List of avatar variations
        """
        pass


class StyleGAN3Generator(BaseAvatarGenerator):
    """Avatar generation using StyleGAN3."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
    ):
        """Initialize StyleGAN3 generator.

        Args:
            model_path: Path to StyleGAN3 model weights
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.model_path = model_path or self._get_default_model_path()
        self._model = None
        self._initialized = False

    def _get_default_model_path(self) -> str:
        """Get default model path."""
        return str(Path.home() / ".autobuild" / "models" / "stylegan3-ffhq.pkl")

    def _init_model(self) -> None:
        """Initialize the StyleGAN3 model."""
        if self._initialized:
            return

        import torch

        self._device = torch.device(self.device if torch.cuda.is_available() else "cpu")

        # Create a simplified generator for demonstration
        # In production, this would load actual StyleGAN3 weights
        self._model = self._create_placeholder_generator()
        self._initialized = True

    def _create_placeholder_generator(self):
        """Create placeholder generator (replace with actual StyleGAN3)."""
        import torch
        import torch.nn as nn

        class PlaceholderGenerator(nn.Module):
            """Simplified face generator for demonstration."""

            def __init__(self, latent_dim: int = 512, output_size: int = 512):
                super().__init__()
                self.latent_dim = latent_dim
                self.output_size = output_size

                # Mapping network
                self.mapping = nn.Sequential(
                    nn.Linear(latent_dim, 512),
                    nn.LeakyReLU(0.2),
                    nn.Linear(512, 512),
                    nn.LeakyReLU(0.2),
                    nn.Linear(512, 512),
                )

                # Synthesis network (simplified)
                self.synthesis = nn.Sequential(
                    nn.Linear(512, 4 * 4 * 512),
                    nn.LeakyReLU(0.2),
                )

                self.decoder = nn.Sequential(
                    nn.ConvTranspose2d(512, 256, 4, 2, 1),
                    nn.LeakyReLU(0.2),
                    nn.ConvTranspose2d(256, 128, 4, 2, 1),
                    nn.LeakyReLU(0.2),
                    nn.ConvTranspose2d(128, 64, 4, 2, 1),
                    nn.LeakyReLU(0.2),
                    nn.ConvTranspose2d(64, 32, 4, 2, 1),
                    nn.LeakyReLU(0.2),
                    nn.ConvTranspose2d(32, 16, 4, 2, 1),
                    nn.LeakyReLU(0.2),
                    nn.ConvTranspose2d(16, 8, 4, 2, 1),
                    nn.LeakyReLU(0.2),
                    nn.ConvTranspose2d(8, 3, 4, 2, 1),
                    nn.Tanh(),
                )

            def forward(self, z):
                w = self.mapping(z)
                x = self.synthesis(w).view(-1, 512, 4, 4)
                return self.decoder(x)

        model = PlaceholderGenerator().to(self._device)
        model.eval()
        return model

    def generate(self, config: Optional[AvatarConfig] = None) -> GeneratedAvatar:
        """Generate a new avatar using StyleGAN3."""
        import cv2
        import torch

        self._init_model()
        config = config or AvatarConfig()

        # Set seed
        seed = config.seed if config.seed is not None else np.random.randint(0, 2**31)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Generate latent vector
        latent_dim = 512
        z = torch.randn(1, latent_dim, device=self._device)

        # Apply style-based modifications
        if config.style == AvatarStyle.CARTOON:
            z = z * 1.2  # Increase saturation
        elif config.style == AvatarStyle.ANIME:
            z = z * 1.5

        # Generate image
        with torch.no_grad():
            image = self._model(z)

        # Convert to numpy BGR
        image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
        image = (image * 0.5 + 0.5) * 255
        image = image.clip(0, 255).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Resize if needed
        if image.shape[:2] != config.output_size:
            image = cv2.resize(image, config.output_size, interpolation=cv2.INTER_LANCZOS4)

        return GeneratedAvatar(
            image=image,
            latent=z.cpu().numpy(),
            seed=seed,
            config=config,
        )

    def generate_variations(
        self,
        avatar: GeneratedAvatar,
        num_variations: int = 4,
        variation_strength: float = 0.3,
    ) -> list[GeneratedAvatar]:
        """Generate variations of an avatar by interpolating latents."""
        import torch

        self._init_model()

        if avatar.latent is None:
            raise ValueError("Avatar must have latent vector for variations")

        base_latent = torch.from_numpy(avatar.latent).to(self._device)
        variations = []

        for i in range(num_variations):
            # Add random noise for variation
            noise = torch.randn_like(base_latent) * variation_strength
            varied_latent = base_latent + noise

            with torch.no_grad():
                image = self._model(varied_latent)

            image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
            image = (image * 0.5 + 0.5) * 255
            image = image.clip(0, 255).astype(np.uint8)

            import cv2

            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if avatar.config and image.shape[:2] != avatar.config.output_size:
                image = cv2.resize(
                    image, avatar.config.output_size, interpolation=cv2.INTER_LANCZOS4
                )

            variations.append(
                GeneratedAvatar(
                    image=image,
                    latent=varied_latent.cpu().numpy(),
                    seed=avatar.seed + i + 1,
                    config=avatar.config,
                )
            )

        return variations


class StableDiffusionGenerator(BaseAvatarGenerator):
    """Avatar generation using Stable Diffusion."""

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-2-1",
        device: str = "cuda",
    ):
        """Initialize Stable Diffusion generator.

        Args:
            model_id: HuggingFace model ID
            device: 'cuda' or 'cpu'
        """
        self.model_id = model_id
        self.device = device
        self._pipe = None
        self._initialized = False

    def _init_pipeline(self) -> None:
        """Initialize the diffusion pipeline."""
        if self._initialized:
            return

        try:
            import torch
            from diffusers import StableDiffusionPipeline

            self._pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )
            self._pipe = self._pipe.to(self.device)

            # Enable memory optimizations
            if self.device == "cuda":
                self._pipe.enable_attention_slicing()
        except ImportError:
            print("diffusers not installed. Using placeholder generator.")
            self._pipe = None

        self._initialized = True

    def _get_prompt_for_config(self, config: AvatarConfig) -> str:
        """Generate prompt from avatar config."""
        parts = ["portrait photo of a person"]

        if config.gender:
            parts[0] = f"portrait photo of a {config.gender}"

        if config.age:
            age_map = {"young": "young adult", "middle": "middle-aged", "old": "elderly"}
            parts[0] = f"portrait photo of a {age_map.get(config.age, config.age)} person"

        style_map = {
            AvatarStyle.REALISTIC: "photorealistic, detailed, 8k uhd",
            AvatarStyle.ARTISTIC: "artistic style, oil painting, impressionist",
            AvatarStyle.CARTOON: "cartoon style, pixar, 3d render",
            AvatarStyle.ANIME: "anime style, studio ghibli, detailed anime portrait",
        }

        parts.append(style_map.get(config.style, ""))
        parts.append("looking at camera, centered, professional lighting")

        return ", ".join(parts)

    def generate(self, config: Optional[AvatarConfig] = None) -> GeneratedAvatar:
        """Generate avatar using Stable Diffusion."""
        import cv2

        self._init_pipeline()
        config = config or AvatarConfig()

        seed = config.seed if config.seed is not None else np.random.randint(0, 2**31)

        if self._pipe is None:
            # Fallback: generate random colored image
            print("Using placeholder image (Stable Diffusion not available)")
            image = np.random.randint(0, 255, (*config.output_size, 3), dtype=np.uint8)
            return GeneratedAvatar(image=image, seed=seed, config=config)

        import torch

        prompt = self._get_prompt_for_config(config)
        negative_prompt = "ugly, blurry, bad anatomy, bad proportions, extra limbs"

        generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self._pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=generator,
            num_inference_steps=30,
            guidance_scale=7.5,
            width=config.output_size[0],
            height=config.output_size[1],
        )

        image = np.array(result.images[0])
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        return GeneratedAvatar(
            image=image,
            seed=seed,
            config=config,
        )

    def generate_variations(
        self,
        avatar: GeneratedAvatar,
        num_variations: int = 4,
        variation_strength: float = 0.3,
    ) -> list[GeneratedAvatar]:
        """Generate variations using img2img."""
        variations = []
        base_seed = avatar.seed

        for i in range(num_variations):
            new_config = AvatarConfig(
                style=avatar.config.style if avatar.config else AvatarStyle.REALISTIC,
                seed=base_seed + i + 1,
                output_size=avatar.config.output_size if avatar.config else (512, 512),
            )
            variations.append(self.generate(new_config))

        return variations


class PresetAvatarGenerator(BaseAvatarGenerator):
    """Load preset avatar images from disk."""

    def __init__(self, preset_dir: Optional[str] = None):
        """Initialize preset avatar generator.

        Args:
            preset_dir: Directory containing preset avatar images
        """
        self.preset_dir = Path(preset_dir or Path.home() / ".autobuild" / "avatars")
        self._avatars: list[Path] = []
        self._load_presets()

    def _load_presets(self) -> None:
        """Load available preset avatars."""
        if self.preset_dir.exists():
            self._avatars = list(self.preset_dir.glob("*.png")) + list(
                self.preset_dir.glob("*.jpg")
            )

    def generate(self, config: Optional[AvatarConfig] = None) -> GeneratedAvatar:
        """Load a preset avatar."""
        import cv2

        config = config or AvatarConfig()
        seed = config.seed if config.seed is not None else np.random.randint(0, 2**31)

        if not self._avatars:
            # Generate a placeholder colored avatar
            image = np.zeros((*config.output_size, 3), dtype=np.uint8)
            # Draw a simple face placeholder
            h, w = config.output_size
            cv2.ellipse(image, (w // 2, h // 2), (w // 3, h // 2 - 50), 0, 0, 360, (200, 180, 160), -1)
            cv2.circle(image, (w // 3, h // 3), 20, (80, 80, 80), -1)  # Left eye
            cv2.circle(image, (2 * w // 3, h // 3), 20, (80, 80, 80), -1)  # Right eye
            cv2.ellipse(image, (w // 2, 2 * h // 3), (50, 20), 0, 0, 180, (150, 100, 100), 3)  # Mouth
            return GeneratedAvatar(image=image, seed=seed, config=config)

        # Select random preset
        np.random.seed(seed)
        avatar_path = np.random.choice(self._avatars)
        image = cv2.imread(str(avatar_path))

        if image is None:
            raise FileNotFoundError(f"Could not load avatar: {avatar_path}")

        if image.shape[:2] != config.output_size:
            image = cv2.resize(image, config.output_size, interpolation=cv2.INTER_LANCZOS4)

        return GeneratedAvatar(
            image=image,
            seed=seed,
            config=config,
        )

    def generate_variations(
        self,
        avatar: GeneratedAvatar,
        num_variations: int = 4,
        variation_strength: float = 0.3,
    ) -> list[GeneratedAvatar]:
        """Generate color/brightness variations of preset avatar."""
        import cv2

        variations = []
        base_image = avatar.image

        for i in range(num_variations):
            # Apply random color adjustments
            varied = base_image.copy().astype(np.float32)

            # Random brightness
            brightness = 1.0 + (np.random.random() - 0.5) * variation_strength
            varied *= brightness

            # Random hue shift (simple version)
            hue_shift = (np.random.random() - 0.5) * variation_strength * 30
            hsv = cv2.cvtColor(varied.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0].astype(np.float32) + hue_shift) % 180
            varied = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

            variations.append(
                GeneratedAvatar(
                    image=varied,
                    seed=avatar.seed + i + 1,
                    config=avatar.config,
                )
            )

        return variations


class AvatarGenerator:
    """Unified avatar generator interface."""

    def __init__(
        self,
        backend: GeneratorBackend = GeneratorBackend.STYLEGAN3,
        device: str = "cuda",
        model_path: Optional[str] = None,
    ):
        """Initialize avatar generator.

        Args:
            backend: Generation backend to use
            device: 'cuda' or 'cpu'
            model_path: Optional custom model path
        """
        self.backend = backend
        self.device = device
        self._generator: Optional[BaseAvatarGenerator] = None

        self._init_generator(model_path)

    def _init_generator(self, model_path: Optional[str]) -> None:
        """Initialize the generator backend."""
        try:
            if self.backend == GeneratorBackend.STYLEGAN3:
                self._generator = StyleGAN3Generator(
                    model_path=model_path,
                    device=self.device,
                )
            elif self.backend == GeneratorBackend.STABLE_DIFFUSION:
                self._generator = StableDiffusionGenerator(device=self.device)
            elif self.backend == GeneratorBackend.PRESET:
                self._generator = PresetAvatarGenerator(preset_dir=model_path)
        except Exception as e:
            print(f"Warning: Failed to initialize {self.backend.value}: {e}")
            self._generator = PresetAvatarGenerator()

    def generate(
        self,
        style: AvatarStyle = AvatarStyle.REALISTIC,
        seed: Optional[int] = None,
        output_size: tuple[int, int] = (512, 512),
        **kwargs,
    ) -> GeneratedAvatar:
        """Generate a new avatar.

        Args:
            style: Avatar style preset
            seed: Random seed for reproducibility
            output_size: Output image size
            **kwargs: Additional config options

        Returns:
            Generated avatar
        """
        if self._generator is None:
            raise RuntimeError("Generator not initialized")

        config = AvatarConfig(
            style=style,
            seed=seed,
            output_size=output_size,
            **kwargs,
        )

        return self._generator.generate(config)

    def generate_variations(
        self,
        avatar: GeneratedAvatar,
        num_variations: int = 4,
        variation_strength: float = 0.3,
    ) -> list[GeneratedAvatar]:
        """Generate variations of an avatar.

        Args:
            avatar: Base avatar
            num_variations: Number of variations
            variation_strength: How different variations should be

        Returns:
            List of avatar variations
        """
        if self._generator is None:
            raise RuntimeError("Generator not initialized")

        return self._generator.generate_variations(avatar, num_variations, variation_strength)

    def save_avatar(self, avatar: GeneratedAvatar, path: str | Path) -> None:
        """Save avatar to disk.

        Args:
            avatar: Avatar to save
            path: Output path
        """
        import cv2

        cv2.imwrite(str(path), avatar.image)

    def load_avatar(self, path: str | Path) -> GeneratedAvatar:
        """Load avatar from disk.

        Args:
            path: Path to avatar image

        Returns:
            Loaded avatar
        """
        import cv2

        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Could not load avatar: {path}")

        return GeneratedAvatar(image=image)
