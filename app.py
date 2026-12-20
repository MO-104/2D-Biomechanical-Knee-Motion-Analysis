"""FastAPI backend server and CLI entrypoint for the 2D Biomechanical Knee Motion Analysis System."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any, Dict, List, Optional
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from engine.pipeline import KneeAnalysisEngine
from engine.video_processor import SUPPORTED_EXTENSIONS


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _resolve_storage_dir() -> Path:
    env_dir = os.environ.get("KNEE_STORAGE_DIR", "").strip()
    candidate = Path(env_dir) if env_dir else (BASE_DIR / "analysis_storage")
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "knee_analysis_storage"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


STORAGE_DIR = _resolve_storage_dir()
UPLOADS_DIR = STORAGE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "150"))

engine = KneeAnalysisEngine(storage_root=STORAGE_DIR / "sessions")
ANALYSIS_JOBS: Dict[str, Dict[str, Any]] = {}

app = FastAPI(
    title="2D Biomechanical Knee Motion Analysis System",
    description="Frame-by-frame optical physical marker tracking and sagittal knee joint kinematics engine.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ManualCalibrationRequest(BaseModel):
    frame_index: int = Field(default=0, ge=0)
    markers: Dict[str, List[float]]
    cutoff_hz: float = Field(default=6.0, ge=1.0, le=25.0)


class SampleAnalyzeRequest(BaseModel):
    filename: str
    detector_mode: str = "auto"
    cutoff_hz: float = Field(default=6.0, ge=1.0, le=25.0)


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Dashboard frontend not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> dict:
    return {"status": "ok", "active_sessions": len(engine.sessions)}


@app.get("/api/sample-videos")
def list_workspace_videos() -> dict:
    """List video files (.mp4, .avi, .mov) available directly in the project directory."""
    videos = []
    for p in sorted(BASE_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            videos.append(
                {
                    "filename": p.name,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "format": p.suffix.lower().lstrip(".").upper(),
                }
            )
    return {"videos": videos}


@app.post("/api/analyze/upload")
async def analyze_uploaded_video(
    file: UploadFile = File(...),
    detector_mode: str = Form("auto"),
    cutoff_hz: float = Form(6.0),
    async_job: bool = Query(False),
) -> dict:
    """Accept an uploaded MP4, AVI, or MOV video and run complete biomechanical analysis."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file has no filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Please upload MP4, AVI, or MOV.",
        )

    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename).name}"
    saved_path = UPLOADS_DIR / safe_name
    max_bytes = int(MAX_UPLOAD_MB * 1024 * 1024)
    written = 0
    try:
        with saved_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    out_f.close()
                    saved_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded video exceeds {MAX_UPLOAD_MB:.0f} MB limit.",
                    )
                out_f.write(chunk)
    finally:
        await file.close()

    orig_filename = Path(file.filename).name
    clamped_cutoff = max(1.0, min(25.0, float(cutoff_hz)))

    if async_job:
        job_id = uuid.uuid4().hex[:12]
        ANALYSIS_JOBS[job_id] = {"job_id": job_id, "status": "processing"}

        def _worker() -> None:
            try:
                sess = engine.analyze_video(
                    video_path=saved_path,
                    detector_mode=detector_mode,
                    cutoff_hz=clamped_cutoff,
                )
                sess.video_metadata.filename = orig_filename
                ANALYSIS_JOBS[job_id] = {
                    "job_id": job_id,
                    "status": "completed",
                    "result": sess.to_api_payload(),
                }
            except Exception as exc:
                ANALYSIS_JOBS[job_id] = {
                    "job_id": job_id,
                    "status": "failed",
                    "detail": f"Video analysis failed: {exc}",
                }

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "processing"}

    try:
        session = await run_in_threadpool(
            engine.analyze_video,
            video_path=saved_path,
            detector_mode=detector_mode,
            cutoff_hz=clamped_cutoff,
        )
        # Keep original uploaded filename in metadata for clean user display & reports
        session.video_metadata.filename = orig_filename
        return session.to_api_payload()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Video analysis failed: {exc}") from exc


@app.get("/api/jobs/{job_id}")
def get_analysis_job_status(job_id: str) -> dict:
    job = ANALYSIS_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Analysis job '{job_id}' not found.")
    return job


@app.post("/api/analyze/sample")
def analyze_workspace_sample(req: SampleAnalyzeRequest) -> dict:
    """Analyze an existing MP4/AVI/MOV video located in the workspace root."""
    candidate = (BASE_DIR / Path(req.filename).name).resolve()
    if candidate.parent != BASE_DIR or not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Video '{req.filename}' not found in workspace.")
    try:
        session = engine.analyze_video(
            video_path=candidate,
            detector_mode=req.detector_mode,
            cutoff_hz=req.cutoff_hz,
        )
        return session.to_api_payload()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Video analysis failed: {exc}") from exc


@app.post("/api/sessions/{session_id}/calibrate")
def recalibrate_session_manually(session_id: str, req: ManualCalibrationRequest) -> dict:
    """
    Re-initialize marker tracking from user-clicked HIP, KNEE, and ANKLE coordinates
    on the chosen frame (Interactive Manual Calibration Mode).
    """
    try:
        existing = engine.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    for required in ("HIP", "KNEE", "ANKLE"):
        coords = req.markers.get(required)
        if not coords or len(coords) != 2:
            raise HTTPException(
                status_code=400,
                detail=f"Manual calibration requires [x, y] coordinates for {required}.",
            )

    manual_pts = {
        m: (float(req.markers[m][0]), float(req.markers[m][1]))
        for m in ("HIP", "KNEE", "ANKLE")
    }
    try:
        updated = engine.analyze_video(
            video_path=existing.source_video_path,
            detector_mode="auto",
            manual_calibration=manual_pts,
            calibration_frame_index=req.frame_index,
            cutoff_hz=req.cutoff_hz,
            session_id=session_id,
        )
        updated.video_metadata.filename = existing.video_metadata.filename
        return updated.to_api_payload()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Manual calibration tracking failed: {exc}") from exc


@app.get("/api/sessions/{session_id}")
def get_session_data(session_id: str) -> dict:
    try:
        return engine.get_session(session_id).to_api_payload()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/sessions/{session_id}/preview.mp4")
def stream_preview_video(session_id: str) -> FileResponse:
    try:
        session = engine.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(
        session.preview_video_path,
        media_type="video/mp4",
        filename=f"{session_id}_preview.mp4",
    )


@app.get("/api/sessions/{session_id}/frame/{frame_index}.jpg")
def get_calibration_frame(session_id: str, frame_index: int) -> FileResponse:
    try:
        jpg_path = engine.get_frame_jpeg(session_id, frame_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(jpg_path, media_type="image/jpeg")


@app.get("/api/sessions/{session_id}/export/{kind}")
def download_export(session_id: str, kind: str) -> FileResponse:
    media_types = {
        "csv": "text/csv",
        "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pdf": "application/pdf",
        "video": "video/mp4",
    }
    if kind not in media_types:
        raise HTTPException(status_code=400, detail=f"Unsupported export kind '{kind}'.")
    try:
        out_path = engine.generate_export(session_id, kind)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Export generation failed: {exc}") from exc

    return FileResponse(
        out_path,
        media_type=media_types[kind],
        filename=out_path.name,
    )


def main() -> None:
    raw_host = os.environ.get("HOST", "127.0.0.1").strip()
    default_host = "::" if raw_host == "[::]" else raw_host
    default_port = int(os.environ.get("PORT", "8000"))
    parser = argparse.ArgumentParser(description="Run 2D Biomechanical Knee Motion Analysis Server")
    parser.add_argument("--host", default=default_host, help=f"Bind host (default: {default_host})")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port})")
    args = parser.parse_args()
    print(f"\n[KneeBiomechLab] Starting 2D Knee Motion Analysis System at http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
