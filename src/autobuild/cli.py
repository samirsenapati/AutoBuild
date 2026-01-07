"""
Command-line interface for AutoBuild.

Provides commands for running the avatar system, managing avatars,
and configuring settings.
"""

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="AutoBuild")
def main():
    """AutoBuild - Real-time AI Avatar System

    Drive a synthetic human face on video calls using your facial expressions.
    """
    pass


@main.command()
@click.option("--avatar", "-a", type=click.Path(exists=True), help="Path to avatar image")
@click.option("--camera", "-c", type=int, default=0, help="Camera device ID")
@click.option("--output-size", type=(int, int), default=(1280, 720), help="Output resolution")
@click.option("--fps", type=int, default=30, help="Target FPS")
@click.option("--backend", type=click.Choice(["tensorrt", "pytorch", "onnx"]), default="pytorch")
@click.option("--preview/--no-preview", default=True, help="Show preview window")
@click.option("--virtual-cam/--no-virtual-cam", default=True, help="Enable virtual camera")
@click.option("--debug/--no-debug", default=False, help="Enable debug overlay")
def run(
    avatar: Optional[str],
    camera: int,
    output_size: tuple[int, int],
    fps: int,
    backend: str,
    preview: bool,
    virtual_cam: bool,
    debug: bool,
):
    """Run the avatar system with webcam input."""
    from autobuild.core.pipeline import AvatarPipeline, PipelineConfig
    from autobuild.core.face_detection import DetectorBackend
    from autobuild.core.landmarks import LandmarkBackend
    from autobuild.core.transfer import TransferBackend
    from autobuild.output.preview import PreviewWindow, PreviewConfig
    from autobuild.output.virtual_camera import VirtualCamera, VirtualCameraConfig
    from autobuild.avatar.generator import AvatarGenerator

    console.print(Panel.fit(
        "[bold blue]AutoBuild[/bold blue] - Real-time AI Avatar System",
        subtitle="Press 'q' or ESC to quit"
    ))

    # Configure pipeline
    config = PipelineConfig(
        detector_backend=DetectorBackend.MEDIAPIPE,
        landmark_backend=LandmarkBackend.MEDIAPIPE,
        transfer_backend=TransferBackend.LIVE_PORTRAIT,
        device="cuda" if backend != "pytorch" else "cpu",
        target_fps=fps,
        output_size=output_size,
        camera_id=camera,
        show_debug_overlay=debug,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Initializing pipeline...", total=None)

        # Initialize pipeline
        pipeline = AvatarPipeline(config)
        pipeline.initialize()

        progress.update(task, description="Loading avatar...")

        # Load or generate avatar
        if avatar:
            import cv2
            avatar_img = cv2.imread(avatar)
            if avatar_img is None:
                console.print(f"[red]Error: Could not load avatar from {avatar}[/red]")
                return
        else:
            # Generate default avatar
            console.print("[yellow]No avatar specified, generating default...[/yellow]")
            generator = AvatarGenerator()
            generated = generator.generate(seed=42)
            avatar_img = generated.image

        pipeline.set_avatar(avatar_img)

        progress.update(task, description="Opening camera...")

        if not pipeline.open_camera(camera):
            console.print(f"[red]Error: Could not open camera {camera}[/red]")
            return

        progress.update(task, description="Ready!")

    # Setup preview window
    preview_window = None
    if preview:
        preview_config = PreviewConfig(
            window_name="AutoBuild Preview",
            width=output_size[0],
            height=output_size[1],
            show_fps=True,
            show_stats=debug,
        )
        preview_window = PreviewWindow(preview_config)

        def get_preview_frame():
            frame_data = pipeline.get_latest_frame()
            if frame_data and frame_data.avatar_frame is not None:
                if debug:
                    return pipeline.create_debug_overlay(frame_data)
                return pipeline.create_output_frame(frame_data, layout="side_by_side")
            return None

        preview_window.set_frame_callback(get_preview_frame)
        preview_window.start()

    # Setup virtual camera
    vcam = None
    if virtual_cam:
        try:
            vcam_config = VirtualCameraConfig(
                width=output_size[0],
                height=output_size[1],
                fps=fps,
            )
            vcam = VirtualCamera(vcam_config)

            def get_vcam_frame():
                frame_data = pipeline.get_latest_frame()
                if frame_data and frame_data.avatar_frame is not None:
                    return frame_data.avatar_frame
                return None

            vcam.set_frame_callback(get_vcam_frame)

            if vcam.start():
                console.print(f"[green]Virtual camera started: {vcam.device_name}[/green]")
            else:
                console.print("[yellow]Warning: Could not start virtual camera[/yellow]")
                console.print(VirtualCamera.get_setup_instructions())
        except Exception as e:
            console.print(f"[yellow]Virtual camera not available: {e}[/yellow]")

    # Start pipeline
    pipeline.start()
    console.print("[green]Pipeline started! Your avatar is live.[/green]")

    try:
        # Wait for preview window to close
        if preview_window:
            preview_window.wait_for_close()
        else:
            # Wait for Ctrl+C
            console.print("Press Ctrl+C to stop...")
            import time
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        console.print("\n[yellow]Shutting down...[/yellow]")
        pipeline.stop()
        if preview_window:
            preview_window.stop()
        if vcam:
            vcam.stop()
        pipeline.cleanup()
        console.print("[green]Goodbye![/green]")


@main.group()
def avatars():
    """Manage avatars - create, list, and customize."""
    pass


@avatars.command()
@click.option("--style", type=click.Choice(["realistic", "artistic", "cartoon", "anime"]), default="realistic")
@click.option("--seed", type=int, help="Random seed for reproducibility")
@click.option("--output", "-o", type=click.Path(), help="Output file path")
@click.option("--num", "-n", type=int, default=1, help="Number of avatars to generate")
def create(style: str, seed: Optional[int], output: Optional[str], num: int):
    """Create a new avatar."""
    from autobuild.avatar.generator import AvatarGenerator, AvatarStyle, GeneratorBackend

    console.print(f"[blue]Generating {num} {style} avatar(s)...[/blue]")

    # Map string to enum
    style_map = {
        "realistic": AvatarStyle.REALISTIC,
        "artistic": AvatarStyle.ARTISTIC,
        "cartoon": AvatarStyle.CARTOON,
        "anime": AvatarStyle.ANIME,
    }

    generator = AvatarGenerator(backend=GeneratorBackend.STYLEGAN3)

    with Progress(console=console) as progress:
        task = progress.add_task("Generating...", total=num)

        for i in range(num):
            current_seed = (seed + i) if seed else None
            avatar = generator.generate(
                style=style_map[style],
                seed=current_seed,
            )

            if output:
                output_path = Path(output)
                if num > 1:
                    # Add index to filename
                    stem = output_path.stem
                    suffix = output_path.suffix or ".png"
                    save_path = output_path.parent / f"{stem}_{i+1}{suffix}"
                else:
                    save_path = output_path
            else:
                save_dir = Path.home() / ".autobuild" / "avatars"
                save_dir.mkdir(parents=True, exist_ok=True)
                save_path = save_dir / f"avatar_{avatar.seed}.png"

            generator.save_avatar(avatar, save_path)
            console.print(f"  [green]Saved: {save_path}[/green]")

            progress.update(task, advance=1)


@avatars.command(name="list")
def list_avatars():
    """List available avatars."""
    avatar_dir = Path.home() / ".autobuild" / "avatars"

    if not avatar_dir.exists():
        console.print("[yellow]No avatars found. Use 'autobuild avatars create' to generate some.[/yellow]")
        return

    avatars = list(avatar_dir.glob("*.png")) + list(avatar_dir.glob("*.jpg"))

    if not avatars:
        console.print("[yellow]No avatars found.[/yellow]")
        return

    table = Table(title="Available Avatars")
    table.add_column("Name", style="cyan")
    table.add_column("Path", style="dim")
    table.add_column("Size", justify="right")

    for avatar_path in sorted(avatars):
        import os
        size = os.path.getsize(avatar_path)
        size_str = f"{size / 1024:.1f} KB"
        table.add_row(avatar_path.stem, str(avatar_path), size_str)

    console.print(table)


@avatars.command()
@click.argument("avatar_path", type=click.Path(exists=True))
@click.option("--brightness", type=float, default=0.0, help="Brightness adjustment (-1 to 1)")
@click.option("--contrast", type=float, default=0.0, help="Contrast adjustment (-1 to 1)")
@click.option("--saturation", type=float, default=0.0, help="Saturation adjustment (-1 to 1)")
@click.option("--output", "-o", type=click.Path(), help="Output file path")
def customize(avatar_path: str, brightness: float, contrast: float, saturation: float, output: Optional[str]):
    """Customize an existing avatar."""
    import cv2
    from autobuild.avatar.generator import GeneratedAvatar
    from autobuild.avatar.customization import AvatarCustomizer, CustomizationParams

    # Load avatar
    image = cv2.imread(avatar_path)
    if image is None:
        console.print(f"[red]Error: Could not load {avatar_path}[/red]")
        return

    avatar = GeneratedAvatar(image=image)
    customizer = AvatarCustomizer()

    params = CustomizationParams(
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
    )

    result = customizer.apply(avatar, params)

    # Save
    output_path = output or avatar_path.replace(".", "_customized.")
    cv2.imwrite(output_path, result.image)
    console.print(f"[green]Saved customized avatar: {output_path}[/green]")


@main.command()
def setup():
    """Setup virtual camera and check dependencies."""
    console.print(Panel.fit("[bold]AutoBuild Setup[/bold]"))

    # Check Python version
    console.print(f"\n[bold]Python:[/bold] {sys.version}")

    # Check dependencies
    console.print("\n[bold]Dependencies:[/bold]")

    dependencies = [
        ("torch", "PyTorch"),
        ("cv2", "OpenCV"),
        ("mediapipe", "MediaPipe"),
        ("pyvirtualcam", "PyVirtualCam"),
        ("numpy", "NumPy"),
    ]

    for module, name in dependencies:
        try:
            __import__(module)
            console.print(f"  [green]✓[/green] {name}")
        except ImportError:
            console.print(f"  [red]✗[/red] {name} (not installed)")

    # Check CUDA
    console.print("\n[bold]GPU Support:[/bold]")
    try:
        import torch
        if torch.cuda.is_available():
            console.print(f"  [green]✓[/green] CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            console.print("  [yellow]![/yellow] CUDA not available (CPU mode)")
    except ImportError:
        console.print("  [red]✗[/red] PyTorch not installed")

    # Virtual camera setup
    console.print("\n[bold]Virtual Camera:[/bold]")
    from autobuild.output.virtual_camera import VirtualCamera
    devices = VirtualCamera.list_available_devices()
    if devices:
        for device in devices:
            console.print(f"  [green]✓[/green] {device}")
    else:
        console.print("  [yellow]![/yellow] No virtual camera found")
        console.print(VirtualCamera.get_setup_instructions())


@main.command()
def benchmark():
    """Run performance benchmarks."""
    import time
    import numpy as np

    console.print(Panel.fit("[bold]AutoBuild Benchmarks[/bold]"))

    from autobuild.core.face_detection import FaceDetector, DetectorBackend
    from autobuild.core.landmarks import LandmarkExtractor, LandmarkBackend

    # Create test image
    test_image = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    results = []

    # Benchmark face detection
    console.print("\n[bold]Face Detection:[/bold]")
    for backend in [DetectorBackend.MEDIAPIPE, DetectorBackend.OPENCV]:
        try:
            detector = FaceDetector(backend=backend)

            # Warmup
            for _ in range(5):
                detector.detect(test_image)

            # Benchmark
            start = time.perf_counter()
            for _ in range(100):
                detector.detect(test_image)
            elapsed = (time.perf_counter() - start) / 100 * 1000

            console.print(f"  {backend.value}: {elapsed:.2f} ms/frame ({1000/elapsed:.1f} FPS)")
            results.append((f"Face Detection ({backend.value})", elapsed))
        except Exception as e:
            console.print(f"  {backend.value}: [red]Error - {e}[/red]")

    # Benchmark landmark extraction
    console.print("\n[bold]Landmark Extraction:[/bold]")
    try:
        extractor = LandmarkExtractor(backend=LandmarkBackend.MEDIAPIPE)

        # Warmup
        for _ in range(5):
            extractor.extract(test_image)

        # Benchmark
        start = time.perf_counter()
        for _ in range(100):
            extractor.extract(test_image)
        elapsed = (time.perf_counter() - start) / 100 * 1000

        console.print(f"  MediaPipe: {elapsed:.2f} ms/frame ({1000/elapsed:.1f} FPS)")
        results.append(("Landmark Extraction", elapsed))
    except Exception as e:
        console.print(f"  [red]Error - {e}[/red]")

    # Summary
    console.print("\n[bold]Summary:[/bold]")
    total_latency = sum(r[1] for r in results)
    console.print(f"  Total pipeline latency: {total_latency:.2f} ms")
    console.print(f"  Maximum theoretical FPS: {1000/total_latency:.1f}")


@main.command()
@click.option("--host", default="0.0.0.0", help="Host to bind to")
@click.option("--port", "-p", type=int, default=8000, help="Port to run on")
@click.option("--dev/--no-dev", default=False, help="Run in development mode")
def dashboard(host: str, port: int, dev: bool):
    """Launch the web dashboard UI."""
    console.print(Panel.fit(
        "[bold blue]AutoBuild Dashboard[/bold blue]\n"
        f"Running on http://{host}:{port}",
        subtitle="Press Ctrl+C to stop"
    ))

    if dev:
        console.print("[yellow]Development mode: Run 'npm run dev' in dashboard/ for hot reload[/yellow]")

    try:
        import uvicorn
        from autobuild.api import app

        uvicorn.run(app, host=host, port=port, log_level="info")
    except ImportError:
        console.print("[red]Error: uvicorn not installed. Run: pip install uvicorn[/red]")
    except Exception as e:
        console.print(f"[red]Error starting dashboard: {e}[/red]")


if __name__ == "__main__":
    main()
