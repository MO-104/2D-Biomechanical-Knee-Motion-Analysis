"""End-to-end session analysis pipeline orchestrating video ingestion, marker tracking,
biomechanical calculations, cycle detection, visualization, and report generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2

from .biomechanics import compute_frame_kinematics, summarize_biomechanics
from .marker_tracking import PhysicalMarkerTracker
from .models import MARKER_METADATA, FrameRecord, RepetitionRecord, VideoMetadata
from .repetition_detector import detect_cycles_and_phases
from .report_exporter import export_csv, export_excel, export_pdf_report
from .video_processor import (
    create_browser_preview_mp4,
    export_annotated_video,
    inspect_and_extract_timestamps,
    read_single_frame,
    validate_video_file,
)
from .visualization import build_plotly_dashboard_figures


@dataclass
class AnalysisSession:
    """In-memory and disk-backed state for an analyzed biomechanical video session."""

    session_id: str
    source_video_path: Path
    preview_video_path: Path
    first_frame_jpg_path: Path
    session_dir: Path
    video_metadata: VideoMetadata
    timestamps_s: List[float]
    tracking_metadata: Dict[str, Any]
    frame_records: List[FrameRecord]
    repetitions: List[RepetitionRecord]
    summary: Dict[str, Any]
    figures: Dict[str, Any]
    processing_time_s: float
    export_cache: Dict[str, Path] = field(default_factory=dict)

    def to_api_payload(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "processing_time_s": round(self.processing_time_s, 3),
            "video": self.video_metadata.to_dict(),
            "preview_video_url": f"/api/sessions/{self.session_id}/preview.mp4",
            "first_frame_url": f"/api/sessions/{self.session_id}/frame/0.jpg",
            "marker_metadata": MARKER_METADATA,
            "tracking": self.tracking_metadata,
            "summary": self.summary,
            "repetitions": [r.to_dict() for r in self.repetitions],
            "frames": [r.to_dict() for r in self.frame_records],
            "figures": self.figures,
            "exports": {
                "csv": f"/api/sessions/{self.session_id}/export/csv",
                "excel": f"/api/sessions/{self.session_id}/export/excel",
                "pdf": f"/api/sessions/{self.session_id}/export/pdf",
                "annotated_video": f"/api/sessions/{self.session_id}/export/video",
            },
            "limitations_notice": (
                "2D Sagittal-Plane Analysis Limitation: Measurements are derived from planar skin/garment-mounted "
                "markers captured by a single camera and may be influenced by camera perspective, out-of-plane rotation, "
                "marker placement, and soft-tissue movement. Not a clinical 3D diagnostic motion capture system."
            ),
        }


class KneeAnalysisEngine:
    """Manages analysis sessions, manual recalibration, and multi-format exports."""

    def __init__(self, storage_root: str | Path) -> None:
        self.storage_root = Path(storage_root)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.sessions: Dict[str, AnalysisSession] = {}

    def analyze_video(
        self,
        video_path: str | Path,
        detector_mode: str = "auto",
        manual_calibration: Optional[Dict[str, Tuple[float, float]]] = None,
        calibration_frame_index: int = 0,
        cutoff_hz: float = 6.0,
        session_id: Optional[str] = None,
    ) -> AnalysisSession:
        """Run complete frame-by-frame tracking and biomechanical analysis on a video."""
        t0 = time.perf_counter()
        src_path = validate_video_file(video_path)

        sid = session_id or uuid.uuid4().hex[:12]
        sdir = self.storage_root / sid
        sdir.mkdir(parents=True, exist_ok=True)

        # Reuse metadata/preview if recalibrating an existing session
        existing = self.sessions.get(sid)
        if existing is not None and existing.source_video_path == src_path:
            video_meta = existing.video_metadata
            timestamps_s = existing.timestamps_s
            preview_mp4 = existing.preview_video_path
            frame0_jpg = existing.first_frame_jpg_path
        else:
            video_meta, timestamps_s = inspect_and_extract_timestamps(src_path)
            preview_mp4 = sdir / "preview_browser.mp4"
            create_browser_preview_mp4(src_path, preview_mp4)
            frame0_jpg = sdir / "frame_0000.jpg"
            f0 = read_single_frame(src_path, 0)
            cv2.imwrite(str(frame0_jpg), f0, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

        tracker = PhysicalMarkerTracker(mode=detector_mode)
        observations, tracking_meta = tracker.track_video(
            video_path=str(src_path),
            timestamps_s=timestamps_s,
            manual_calibration=manual_calibration,
            calibration_frame_index=calibration_frame_index,
        )

        frame_records = compute_frame_kinematics(
            observations_per_frame=observations,
            timestamps_s=timestamps_s,
            reference_thigh_px=tracking_meta.get("reference_thigh_length_px"),
            reference_shank_px=tracking_meta.get("reference_shank_length_px"),
            cutoff_hz=cutoff_hz,
        )

        repetitions = detect_cycles_and_phases(frame_records, video_meta.fps)
        summary = summarize_biomechanics(frame_records, repetitions, video_meta.fps)
        figures = build_plotly_dashboard_figures(frame_records, repetitions)

        elapsed = time.perf_counter() - t0
        session = AnalysisSession(
            session_id=sid,
            source_video_path=src_path,
            preview_video_path=preview_mp4,
            first_frame_jpg_path=frame0_jpg,
            session_dir=sdir,
            video_metadata=video_meta,
            timestamps_s=timestamps_s,
            tracking_metadata=tracking_meta,
            frame_records=frame_records,
            repetitions=repetitions,
            summary=summary,
            figures=figures,
            processing_time_s=elapsed,
            export_cache={},
        )
        self.sessions[sid] = session
        return session

    def get_session(self, session_id: str) -> AnalysisSession:
        if session_id not in self.sessions:
            raise KeyError(f"Analysis session '{session_id}' not found.")
        return self.sessions[session_id]

    def get_frame_jpeg(self, session_id: str, frame_index: int) -> Path:
        session = self.get_session(session_id)
        idx = max(0, min(session.video_metadata.total_frames - 1, int(frame_index)))
        out_jpg = session.session_dir / f"cal_frame_{idx:04d}.jpg"
        if not out_jpg.exists():
            frame = read_single_frame(session.source_video_path, idx)
            cv2.imwrite(str(out_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        return out_jpg

    def generate_export(self, session_id: str, kind: str) -> Path:
        """Generate (or serve cached) CSV, Excel, PDF, or Annotated Video export."""
        session = self.get_session(session_id)
        if kind in session.export_cache and session.export_cache[kind].exists():
            return session.export_cache[kind]

        stem = Path(session.video_metadata.filename).stem
        if kind == "csv":
            out = session.session_dir / f"{stem}_knee_kinematics.csv"
            export_csv(session.frame_records, out)
        elif kind == "excel":
            out = session.session_dir / f"{stem}_knee_biomechanics.xlsx"
            export_excel(
                session.frame_records,
                session.repetitions,
                session.summary,
                session.video_metadata,
                session.tracking_metadata,
                out,
            )
        elif kind == "pdf":
            out = session.session_dir / f"{stem}_biomechanical_report.pdf"
            export_pdf_report(
                session.frame_records,
                session.repetitions,
                session.summary,
                session.video_metadata,
                session.tracking_metadata,
                out,
            )
        elif kind == "video":
            out = session.session_dir / f"{stem}_annotated_analysis.mp4"
            export_annotated_video(
                session.source_video_path,
                out,
                session.frame_records,
                session.video_metadata.fps,
            )
        else:
            raise ValueError(f"Unknown export format: {kind}")

        session.export_cache[kind] = out
        return out
