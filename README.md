# AutoBuild - Real-Time AI Avatar System

A real-time photorealistic AI avatar system that drives a synthetic human face on video calls using your facial expressions.

## Features

- **Avatar Creation**: Generate high-quality synthetic faces using StyleGAN3 or Stable Diffusion
- **Expression Transfer**: Real-time facial landmark extraction and expression mapping
- **Low Latency**: Target 30fps minimum, <100ms latency
- **Virtual Camera**: Seamless integration with video conferencing apps

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        AutoBuild Pipeline                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │  Webcam  │───▶│ Face Detect  │───▶│ Landmark Extraction  │   │
│  └──────────┘    └──────────────┘    └──────────┬───────────┘   │
│                                                  │               │
│  ┌──────────────────────────────────────────────▼───────────┐   │
│  │              Expression Transfer Engine                   │   │
│  │         (LivePortrait / First Order Motion Model)         │   │
│  └──────────────────────────────────────────────┬───────────┘   │
│                                                  │               │
│  ┌──────────┐    ┌──────────────┐    ┌──────────▼───────────┐   │
│  │  Avatar  │───▶│   Renderer   │───▶│   Virtual Camera     │   │
│  │  Model   │    │  (TensorRT)  │    │      Output          │   │
│  └──────────┘    └──────────────┘    └──────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
autobuild/
├── core/                   # Core ML pipeline
│   ├── face_detection/     # Face detection and tracking
│   ├── landmarks/          # Facial landmark extraction
│   ├── expression/         # Expression parameter extraction
│   └── transfer/           # Expression transfer models
├── avatar/                 # Avatar generation
│   ├── generators/         # StyleGAN3, Stable Diffusion
│   └── customization/      # Avatar customization tools
├── rendering/              # Real-time rendering
│   ├── tensorrt/           # TensorRT optimizations
│   └── pipeline/           # Rendering pipeline
├── output/                 # Output drivers
│   ├── virtual_camera/     # Virtual camera drivers
│   └── preview/            # Preview window
├── models/                 # Pre-trained models (downloaded)
├── config/                 # Configuration files
└── utils/                  # Utility functions
```

## Requirements

- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- PyTorch 2.0+
- Webcam

## Installation

```bash
# Clone the repository
git clone https://github.com/samirsenapati/AutoBuild.git
cd AutoBuild

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -e ".[dev]"

# Download pre-trained models
python -m autobuild.utils.download_models
```

## Quick Start

```bash
# Run with default settings
autobuild run

# Run with custom avatar
autobuild run --avatar path/to/avatar.png

# List available avatars
autobuild avatars list

# Create new avatar
autobuild avatars create --style realistic
```

## Configuration

Edit `config/settings.yaml` to customize:

```yaml
camera:
  device_id: 0
  resolution: [1280, 720]
  fps: 30

rendering:
  backend: tensorrt  # or pytorch, onnx
  target_fps: 30
  max_latency_ms: 100

avatar:
  default: "default_avatar"
  style: realistic
```

## Development Phases

| Phase | Focus | Status |
|-------|-------|--------|
| 1 | Desktop prototype (Windows + webcam) | 🚧 In Progress |
| 2 | Quality + performance tuning | ⏳ Planned |
| 3 | Mac support (CoreML) | ⏳ Planned |
| 4 | Mobile (iOS, then Android) | ⏳ Planned |

## License

MIT License - see [LICENSE](LICENSE) for details.
