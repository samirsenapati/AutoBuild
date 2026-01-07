"""
FastAPI backend for AutoBuild dashboard.

Provides REST API and WebSocket streaming for the avatar system.
"""

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# Global state
pipeline = None
avatar_generator = None
current_settings = {}
connected_clients: list[WebSocket] = []


class SettingsUpdate(BaseModel):
    """Settings update request."""
    camera_id: Optional[int] = None
    target_fps: Optional[int] = None
    output_width: Optional[int] = None
    output_height: Optional[int] = None
    smooth_factor: Optional[float] = None
    show_landmarks: Optional[bool] = None
    transfer_backend: Optional[str] = None


class AvatarGenerateRequest(BaseModel):
    """Avatar generation request."""
    style: str = "realistic"
    seed: Optional[int] = None


class AvatarUploadRequest(BaseModel):
    """Avatar upload request (base64 image)."""
    image_data: str
    name: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    print("Starting AutoBuild Dashboard API...")
    yield
    # Shutdown
    print("Shutting down...")
    if pipeline:
        pipeline.stop()
        pipeline.cleanup()


app = FastAPI(
    title="AutoBuild Dashboard API",
    description="Real-time AI Avatar System API",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": time.time()}


@app.get("/api/status")
async def get_status():
    """Get current pipeline status."""
    global pipeline

    if pipeline is None:
        return {
            "running": False,
            "avatar_set": False,
            "camera_open": False,
            "stats": None,
        }

    stats = pipeline.get_stats()
    return {
        "running": pipeline.state.value == "running",
        "avatar_set": pipeline._avatar_set,
        "camera_open": pipeline._camera is not None and pipeline._camera.isOpened(),
        "stats": stats.to_dict() if stats else None,
    }


@app.post("/api/pipeline/start")
async def start_pipeline():
    """Start the avatar pipeline."""
    global pipeline

    try:
        if pipeline is None:
            from autobuild.core.pipeline import AvatarPipeline, PipelineConfig

            config = PipelineConfig(
                camera_id=current_settings.get("camera_id", 0),
                target_fps=current_settings.get("target_fps", 30),
                output_size=(
                    current_settings.get("output_width", 1280),
                    current_settings.get("output_height", 720),
                ),
            )
            pipeline = AvatarPipeline(config)
            pipeline.initialize()

        if not pipeline._camera or not pipeline._camera.isOpened():
            pipeline.open_camera()

        pipeline.start()
        return {"success": True, "message": "Pipeline started"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/pipeline/stop")
async def stop_pipeline():
    """Stop the avatar pipeline."""
    global pipeline

    if pipeline:
        pipeline.stop()
        return {"success": True, "message": "Pipeline stopped"}

    return {"success": False, "message": "Pipeline not running"}


@app.get("/api/settings")
async def get_settings():
    """Get current settings."""
    return {
        "camera_id": current_settings.get("camera_id", 0),
        "target_fps": current_settings.get("target_fps", 30),
        "output_width": current_settings.get("output_width", 1280),
        "output_height": current_settings.get("output_height", 720),
        "smooth_factor": current_settings.get("smooth_factor", 0.3),
        "show_landmarks": current_settings.get("show_landmarks", False),
        "transfer_backend": current_settings.get("transfer_backend", "live_portrait"),
    }


@app.post("/api/settings")
async def update_settings(settings: SettingsUpdate):
    """Update settings."""
    global current_settings

    if settings.camera_id is not None:
        current_settings["camera_id"] = settings.camera_id
    if settings.target_fps is not None:
        current_settings["target_fps"] = settings.target_fps
    if settings.output_width is not None:
        current_settings["output_width"] = settings.output_width
    if settings.output_height is not None:
        current_settings["output_height"] = settings.output_height
    if settings.smooth_factor is not None:
        current_settings["smooth_factor"] = settings.smooth_factor
    if settings.show_landmarks is not None:
        current_settings["show_landmarks"] = settings.show_landmarks
    if settings.transfer_backend is not None:
        current_settings["transfer_backend"] = settings.transfer_backend

    return {"success": True, "settings": current_settings}


@app.get("/api/avatars")
async def list_avatars():
    """List available avatars."""
    avatars_dir = Path.home() / ".autobuild" / "avatars"
    avatars_dir.mkdir(parents=True, exist_ok=True)

    avatars = []
    for path in sorted(avatars_dir.glob("*.png")) + sorted(avatars_dir.glob("*.jpg")):
        avatars.append({
            "name": path.stem,
            "path": str(path),
            "filename": path.name,
        })

    return {"avatars": avatars}


@app.get("/api/avatars/{name}/image")
async def get_avatar_image(name: str):
    """Get avatar image file."""
    avatars_dir = Path.home() / ".autobuild" / "avatars"

    for ext in [".png", ".jpg", ".jpeg"]:
        path = avatars_dir / f"{name}{ext}"
        if path.exists():
            return FileResponse(path)

    raise HTTPException(status_code=404, detail="Avatar not found")


@app.post("/api/avatars/generate")
async def generate_avatar(request: AvatarGenerateRequest):
    """Generate a new avatar."""
    global avatar_generator

    try:
        from autobuild.avatar.generator import AvatarGenerator, AvatarStyle, GeneratorBackend

        if avatar_generator is None:
            avatar_generator = AvatarGenerator(backend=GeneratorBackend.PRESET)

        style_map = {
            "realistic": AvatarStyle.REALISTIC,
            "artistic": AvatarStyle.ARTISTIC,
            "cartoon": AvatarStyle.CARTOON,
            "anime": AvatarStyle.ANIME,
        }

        avatar = avatar_generator.generate(
            style=style_map.get(request.style, AvatarStyle.REALISTIC),
            seed=request.seed,
        )

        # Save avatar
        avatars_dir = Path.home() / ".autobuild" / "avatars"
        avatars_dir.mkdir(parents=True, exist_ok=True)

        filename = f"generated_{avatar.seed}.png"
        save_path = avatars_dir / filename

        cv2.imwrite(str(save_path), avatar.image)

        return {
            "success": True,
            "name": f"generated_{avatar.seed}",
            "path": str(save_path),
            "seed": avatar.seed,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/avatars/select/{name}")
async def select_avatar(name: str):
    """Select an avatar for use."""
    global pipeline

    avatars_dir = Path.home() / ".autobuild" / "avatars"

    avatar_path = None
    for ext in [".png", ".jpg", ".jpeg"]:
        path = avatars_dir / f"{name}{ext}"
        if path.exists():
            avatar_path = path
            break

    if avatar_path is None:
        raise HTTPException(status_code=404, detail="Avatar not found")

    try:
        avatar_image = cv2.imread(str(avatar_path))
        if avatar_image is None:
            raise HTTPException(status_code=500, detail="Failed to load avatar image")

        if pipeline:
            pipeline.set_avatar(avatar_image)

        return {"success": True, "message": f"Avatar {name} selected"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/avatars/upload")
async def upload_avatar(request: AvatarUploadRequest):
    """Upload a custom avatar image."""
    try:
        # Decode base64 image
        image_data = base64.b64decode(request.image_data.split(",")[-1])
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image data")

        # Save avatar
        avatars_dir = Path.home() / ".autobuild" / "avatars"
        avatars_dir.mkdir(parents=True, exist_ok=True)

        # Sanitize filename
        safe_name = "".join(c for c in request.name if c.isalnum() or c in "._-")
        if not safe_name:
            safe_name = f"uploaded_{int(time.time())}"

        save_path = avatars_dir / f"{safe_name}.png"
        cv2.imwrite(str(save_path), image)

        return {
            "success": True,
            "name": safe_name,
            "path": str(save_path),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cameras")
async def list_cameras():
    """List available cameras."""
    cameras = []

    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cameras.append({
                "id": i,
                "name": f"Camera {i}",
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            })
            cap.release()

    return {"cameras": cameras}


@app.websocket("/ws/video")
async def video_websocket(websocket: WebSocket):
    """WebSocket endpoint for video streaming."""
    await websocket.accept()
    connected_clients.append(websocket)

    try:
        while True:
            if pipeline and pipeline.state.value == "running":
                frame_data = pipeline.get_latest_frame()

                if frame_data:
                    # Prepare frames
                    source_frame = frame_data.frame
                    avatar_frame = frame_data.avatar_frame

                    # Encode frames as JPEG
                    frames_data = {}

                    if source_frame is not None:
                        _, buffer = cv2.imencode(".jpg", source_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        frames_data["source"] = base64.b64encode(buffer).decode("utf-8")

                    if avatar_frame is not None:
                        _, buffer = cv2.imencode(".jpg", avatar_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        frames_data["avatar"] = base64.b64encode(buffer).decode("utf-8")

                    # Add stats
                    stats = pipeline.get_stats()
                    frames_data["stats"] = {
                        "fps": round(stats.fps, 1),
                        "latency_ms": round(stats.latency_ms, 1),
                        "frames_processed": stats.frames_processed,
                    }

                    # Add expression data if available
                    if frame_data.expression:
                        frames_data["expression"] = {
                            "head_pose": frame_data.expression.head_pose.tolist() if frame_data.expression.head_pose is not None else None,
                            "eye_gaze": frame_data.expression.eye_gaze.tolist() if frame_data.expression.eye_gaze is not None else None,
                        }

                    await websocket.send_json(frames_data)

            await asyncio.sleep(1 / 30)  # 30 FPS

    except WebSocketDisconnect:
        connected_clients.remove(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        if websocket in connected_clients:
            connected_clients.remove(websocket)


# Serve React build in production
dashboard_build_path = Path(__file__).parent / "dashboard" / "build"
if dashboard_build_path.exists():
    app.mount("/", StaticFiles(directory=str(dashboard_build_path), html=True), name="dashboard")


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the API server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
