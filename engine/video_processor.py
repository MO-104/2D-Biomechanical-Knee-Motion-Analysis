"""Video ingestion, timestamp extraction, browser transcoding, and annotated video rendering."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Callable, Iterator, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from .models import MARKER_METADATA, FrameRecord, VideoMetadata

# Prevent OpenCV from spawning dozens of threads on multi-core container hosts with small RAM/vCPU quotas
try:
    cv2.setNumThreads(int(os.environ.get("OPENCV_NUM_THREADS", "2")))
except Exception:
    pass

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov"}


def validate_video_file(video_path: str | Path) -> Path:
    """Validate that the file exists and has a supported video extension."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{ext}'. Supported formats: MP4, AVI, MOV."
        )
    return path


def inspect_and_extract_timestamps(
    video_path: str | Path,
) -> Tuple[VideoMetadata, List[float]]:
    """
    Scan the video frame-by-frame to read native FPS, resolution, exact frame count,
    and per-frame presentation timestamps (seconds) in original frame order.
    """
    path = validate_video_file(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video file: {path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    codec_fourcc = "".join(
        chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)
    ).strip("\x00 ") or "unknown"

    raw_pts_ms: List[float] = []
    actual_width, actual_height = width, height

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        raw_pts_ms.append(pts_ms)
        if actual_width == 0 or actual_height == 0:
            actual_height, actual_width = frame.shape[:2]

    cap.release()

    total_frames = len(raw_pts_ms)
    if total_frames == 0:
        raise RuntimeError(f"Video contains 0 decodable frames: {path}")

    # Determine whether container timestamps are valid and usable
    pts_sec = [ms / 1000.0 for ms in raw_pts_ms]
    timestamp_source = "container_pts"

    # Handle containers that reset POS_MSEC to 0 on the final frame at EOF
    if total_frames >= 3 and pts_sec[-1] <= 0.0 and pts_sec[-2] > 0.0:
        step = (
            (pts_sec[-2] - pts_sec[-3])
            if pts_sec[-2] > pts_sec[-3]
            else (1.0 / raw_fps if raw_fps > 0 else 1.0 / 30.0)
        )
        pts_sec[-1] = pts_sec[-2] + step

    # Normalize start offset to t = 0.0s while preserving exact frame intervals
    t0 = pts_sec[0]
    pts_norm = [t - t0 for t in pts_sec]

    # Validate strict monotonicity of container timestamps
    strictly_increasing_count = sum(
        1 for i in range(1, total_frames) if pts_norm[i] > pts_norm[i - 1] + 1e-6
    )
    has_valid_pts = total_frames == 1 or (
        strictly_increasing_count >= max(1, int(0.92 * (total_frames - 1)))
        and pts_norm[-1] > 0.0
    )

    if has_valid_pts:
        # Repair any isolated duplicate container PTS ticks via tiny monotonic interpolation
        cleaned_ts = list(pts_norm)
        cleaned_ts[0] = 0.0
        fallback_dt = (
            cleaned_ts[-1] / max(1, total_frames - 1)
            if cleaned_ts[-1] > 0
            else (1.0 / raw_fps if raw_fps > 0 else 0.0)
        )
        for i in range(1, total_frames):
            if cleaned_ts[i] <= cleaned_ts[i - 1] + 1e-6:
                # Look ahead for next strictly greater timestamp
                next_idx = None
                for j in range(i + 1, min(total_frames, i + 6)):
                    if cleaned_ts[j] > cleaned_ts[i - 1] + 1e-6:
                        next_idx = j
                        break
                if next_idx is not None:
                    span = cleaned_ts[next_idx] - cleaned_ts[i - 1]
                    cleaned_ts[i] = cleaned_ts[i - 1] + span / (next_idx - i + 1)
                else:
                    cleaned_ts[i] = cleaned_ts[i - 1] + max(1e-4, fallback_dt)
        timestamps_s = cleaned_ts
    else:
        if raw_fps <= 0.0 or math.isnan(raw_fps):
            raise RuntimeError(
                "Unable to determine video FPS or valid container timestamps from video."
            )
        timestamp_source = "nominal_fps"
        timestamps_s = [i / raw_fps for i in range(total_frames)]

    # Determine effective FPS from actual video metadata / timestamps
    if raw_fps > 1.0 and not math.isnan(raw_fps):
        fps = raw_fps
    elif total_frames > 1 and timestamps_s[-1] > 0:
        fps = (total_frames - 1) / timestamps_s[-1]
    else:
        raise RuntimeError("Could not obtain valid FPS from the uploaded video.")

    duration_s = timestamps_s[-1] if timestamps_s else 0.0

    metadata = VideoMetadata(
        filename=path.name,
        format_ext=path.suffix.lower().lstrip(".").upper(),
        width=actual_width,
        height=actual_height,
        fps=fps,
        total_frames=total_frames,
        duration_s=duration_s,
        codec_fourcc=codec_fourcc,
        timestamp_source=timestamp_source,
    )
    return metadata, timestamps_s


def iter_video_frames(video_path: str | Path) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, frame_bgr) in strict original sequential order."""
    path = validate_video_file(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


def read_single_frame(video_path: str | Path, frame_index: int = 0) -> np.ndarray:
    """Read a specific frame by index accurately."""
    path = validate_video_file(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if not ret or frame is None:
            # Sequential fallback for containers without random seek support
            cap.release()
            cap = cv2.VideoCapture(str(path))
            for i in range(frame_index + 1):
                ret, frame = cap.read()
                if not ret or frame is None:
                    raise IndexError(f"Frame {frame_index} could not be read.")
        return frame
    finally:
        cap.release()


def create_browser_preview_mp4(
    source_video_path: str | Path,
    output_mp4_path: str | Path,
) -> Path:
    """
    Transcode/remux uploaded MP4/AVI/MOV into a browser-compatible H.264 MP4
    with frequent keyframes (-g 12) and faststart for frame-accurate HTML5 seeking.
    """
    src = validate_video_file(source_video_path)
    dst = Path(output_mp4_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
    # Ensure even dimensions required by yuv420p H.264
    vf_filter = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src),
        "-vf",
        vf_filter,
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "ultrafast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "12",
        "-keyint_min",
        "1",
        "-an",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(
            f"FFmpeg preview transcode failed: {proc.stderr[-600:] if proc.stderr else 'unknown error'}"
        )
    return dst


def draw_frame_overlay(
    frame_bgr: np.ndarray,
    record: FrameRecord,
    trajectory_history: Optional[dict] = None,
) -> np.ndarray:
    """
    Render biomechanical tracking markers, skeletal segments, knee joint angle arc,
    coordinates, confidence values, and status warnings onto a video frame.
    """
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.65, min(1.6, min(w, h) / 900.0))
    line_thick = max(2, int(round(3.5 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Optional subtle trajectory trail
    if trajectory_history:
        for m_name, pts in trajectory_history.items():
            if len(pts) >= 2:
                color = MARKER_METADATA[m_name]["color_bgr"]
                for k in range(1, len(pts)):
                    if pts[k - 1] is not None and pts[k] is not None:
                        alpha_idx = k / len(pts)
                        t_thick = max(1, int(round(2 * scale * alpha_idx)))
                        cv2.line(canvas, pts[k - 1], pts[k], color, t_thick, cv2.LINE_AA)

    hip = record.markers["HIP"]
    knee = record.markers["KNEE"]
    ankle = record.markers["ANKLE"]

    def pt_int(obs) -> Optional[Tuple[int, int]]:
        if obs.x is None or obs.y is None:
            return None
        return (int(round(obs.x)), int(round(obs.y)))

    p_hip = pt_int(hip)
    p_knee = pt_int(knee)
    p_ankle = pt_int(ankle)

    # Draw skeletal connecting lines: HIP -> KNEE and KNEE -> ANKLE
    if p_hip is not None and p_knee is not None:
        cv2.line(canvas, p_hip, p_knee, (235, 215, 0), line_thick + 2, cv2.LINE_AA)
        cv2.line(canvas, p_hip, p_knee, (255, 245, 180), max(1, line_thick - 1), cv2.LINE_AA)
    if p_knee is not None and p_ankle is not None:
        cv2.line(canvas, p_knee, p_ankle, (160, 220, 20), line_thick + 2, cv2.LINE_AA)
        cv2.line(canvas, p_knee, p_ankle, (210, 255, 170), max(1, line_thick - 1), cv2.LINE_AA)

    # Draw knee included angle arc & flexion angle callout near KNEE
    if (
        record.is_valid_geometry
        and p_hip is not None
        and p_knee is not None
        and p_ankle is not None
        and record.flexion_angle_deg is not None
        and record.included_angle_deg is not None
    ):
        v1 = np.array([hip.x - knee.x, hip.y - knee.y], dtype=float)
        v2 = np.array([ankle.x - knee.x, ankle.y - knee.y], dtype=float)
        ang1 = math.degrees(math.atan2(v1[1], v1[0]))
        ang2 = math.degrees(math.atan2(v2[1], v2[0]))
        diff = (ang2 - ang1 + 180.0) % 360.0 - 180.0
        start_a = ang1
        end_a = ang1 + diff
        arc_r = int(round(48 * scale))

        overlay_arc = canvas.copy()
        cv2.ellipse(
            overlay_arc,
            p_knee,
            (arc_r, arc_r),
            0.0,
            start_a,
            end_a,
            (255, 229, 0),
            -1,
            cv2.LINE_AA,
        )
        cv2.addWeighted(overlay_arc, 0.24, canvas, 0.76, 0, canvas)
        cv2.ellipse(
            canvas,
            p_knee,
            (arc_r, arc_r),
            0.0,
            start_a,
            end_a,
            (255, 229, 0),
            max(2, int(round(2.5 * scale))),
            cv2.LINE_AA,
        )

        # Angle label badge placed offset below/left of KNEE label pill so labels never collide
        box_w = int(218 * scale)
        box_h = int(54 * scale)
        badge_x = min(w - box_w - 14, max(14, p_knee[0] - box_w - int(24 * scale) if p_knee[0] > box_w + 40 else p_knee[0] + int(26 * scale)))
        badge_y = min(h - int(130 * scale), max(int(48 * scale), p_knee[1] + int(34 * scale)))
        txt_flex = f"Flexion: {record.flexion_angle_deg:.1f} deg"
        txt_inc = f"Included: {record.included_angle_deg:.1f} deg"
        sub = canvas.copy()
        cv2.rectangle(
            sub,
            (badge_x - 8, badge_y - int(24 * scale)),
            (badge_x + box_w, badge_y + box_h - int(24 * scale)),
            (18, 24, 34),
            -1,
        )
        cv2.addWeighted(sub, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(
            canvas,
            (badge_x - 8, badge_y - int(24 * scale)),
            (badge_x + box_w, badge_y + box_h - int(24 * scale)),
            (255, 229, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            txt_flex,
            (badge_x, badge_y),
            font,
            0.58 * scale,
            (255, 235, 60),
            max(1, int(round(1.8 * scale))),
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            txt_inc,
            (badge_x, badge_y + int(22 * scale)),
            font,
            0.48 * scale,
            (200, 215, 230),
            max(1, int(round(1.3 * scale))),
            cv2.LINE_AA,
        )

    # Draw each marker point, confidence ring, and label
    for m_name in ("HIP", "KNEE", "ANKLE"):
        obs = record.markers[m_name]
        meta = MARKER_METADATA[m_name]
        p = pt_int(obs)
        if p is None:
            continue
        color = meta["color_bgr"]
        r_dot = max(6, int(round(9 * scale)))
        r_ring = max(12, int(round(17 * scale)))

        if obs.status == "PARTIAL_OCCLUSION":
            ring_color = (0, 165, 255)  # Orange warning ring
        else:
            ring_color = color

        cv2.circle(canvas, p, r_ring, (15, 20, 28), max(2, int(round(3 * scale))), cv2.LINE_AA)
        cv2.circle(canvas, p, r_ring, ring_color, max(2, int(round(2 * scale))), cv2.LINE_AA)
        cv2.circle(canvas, p, r_dot, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, p, max(4, r_dot - 2), color, -1, cv2.LINE_AA)

        # Crosshair ticks
        cv2.line(canvas, (p[0] - r_ring - 4, p[1]), (p[0] - r_dot - 2, p[1]), ring_color, 1, cv2.LINE_AA)
        cv2.line(canvas, (p[0] + r_dot + 2, p[1]), (p[0] + r_ring + 4, p[1]), ring_color, 1, cv2.LINE_AA)

        # Label pill
        lbl = f"#{meta['id']} {m_name} ({obs.x:.0f}, {obs.y:.0f}) {obs.confidence*100:.0f}%"
        lx = max(12, min(w - int(290 * scale), p[0] - int(140 * scale) if p[0] > w * 0.68 else p[0] + r_ring + 10))
        ly = max(int(35 * scale), min(h - 20, p[1] - 8))
        (tw, th), _ = cv2.getTextSize(lbl, font, 0.46 * scale, 1)
        pill = canvas.copy()
        cv2.rectangle(pill, (lx - 6, ly - th - 6), (lx + tw + 8, ly + 6), (14, 19, 27), -1)
        cv2.addWeighted(pill, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (lx - 6, ly - th - 6), (lx + tw + 8, ly + 6), ring_color, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            lbl,
            (lx, ly),
            font,
            0.46 * scale,
            (240, 248, 255),
            max(1, int(round(1.3 * scale))),
            cv2.LINE_AA,
        )

    # Bottom HUD bar (keeps upper frame 100% clear during high knee raises)
    hud_h = int(round(78 * scale))
    hud_y0 = h - hud_h
    hud = canvas.copy()
    cv2.rectangle(hud, (0, hud_y0), (w, h), (12, 16, 23), -1)
    cv2.addWeighted(hud, 0.86, canvas, 0.14, 0, canvas)
    cv2.line(canvas, (0, hud_y0), (w, hud_y0), (200, 185, 0), 2)

    vel_str = (
        f"{record.angular_velocity_deg_s:+.1f} deg/s"
        if record.angular_velocity_deg_s is not None
        else "N/A"
    )
    flex_str = (
        f"{record.flexion_angle_deg:.1f} deg"
        if record.flexion_angle_deg is not None
        else "INVALID"
    )
    line1 = (
        f"FRAME {record.frame_index:04d}  |  TIME {record.timestamp_s:.3f} s  |  "
        f"CONFIDENCE {record.mean_confidence()*100:.1f}%  |  PHASE: {record.phase.upper()}"
    )
    line2 = (
        f"KNEE FLEXION: {flex_str}  |  ANGULAR VEL: {vel_str}  |  "
        f"2D SAGITTAL BIOMECHANICAL ANALYSIS"
    )
    cv2.putText(
        canvas,
        line1,
        (int(16 * scale), hud_y0 + int(28 * scale)),
        font,
        0.50 * scale,
        (255, 229, 0),
        max(1, int(round(1.5 * scale))),
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        line2,
        (int(16 * scale), hud_y0 + int(56 * scale)),
        font,
        0.48 * scale,
        (225, 235, 245),
        max(1, int(round(1.3 * scale))),
        cv2.LINE_AA,
    )

    # Warning banner stacked cleanly just above bottom HUD when markers are occluded/unreliable
    if record.warnings:
        warn_txt = "WARNING: " + " | ".join(record.warnings[:2])
        warn_h = int(round(34 * scale))
        wy0 = hud_y0 - warn_h - 2
        wb = canvas.copy()
        cv2.rectangle(wb, (0, wy0), (w, hud_y0 - 2), (20, 35, 140), -1)
        cv2.addWeighted(wb, 0.84, canvas, 0.16, 0, canvas)
        cv2.putText(
            canvas,
            warn_txt,
            (int(16 * scale), wy0 + int(23 * scale)),
            font,
            0.46 * scale,
            (110, 210, 255),
            max(1, int(round(1.4 * scale))),
            cv2.LINE_AA,
        )

    return canvas


def export_annotated_video(
    source_video_path: str | Path,
    output_mp4_path: str | Path,
    frame_records: List[FrameRecord],
    fps: float,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """
    Export full H.264 annotated MP4 video with tracked markers, skeletal lines,
    live knee angle arc, coordinates, and biomechanical telemetry overlay.
    """
    src = validate_video_file(source_video_path)
    dst = Path(output_mp4_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    first_frame = read_single_frame(src, 0)
    h, w = first_frame.shape[:2]
    # H.264 yuv420p requires even width and height
    out_w = w - (w % 2)
    out_h = h - (h % 2)

    writer = imageio_ffmpeg.write_frames(
        str(dst),
        size=(out_w, out_h),
        fps=float(fps),
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        ffmpeg_log_level="error",
        output_params=["-threads", "2", "-crf", "21", "-preset", "ultrafast", "-movflags", "+faststart"],
    )
    writer.send(None)

    history = {"HIP": [], "KNEE": [], "ANKLE": []}
    total = len(frame_records)
    try:
        for idx, frame_bgr in iter_video_frames(src):
            if idx >= total:
                break
            rec = frame_records[idx]
            for m_name in ("HIP", "KNEE", "ANKLE"):
                obs = rec.markers[m_name]
                pt = (int(round(obs.x)), int(round(obs.y))) if obs.x is not None and obs.y is not None else None
                history[m_name].append(pt)
                if len(history[m_name]) > 24:
                    history[m_name].pop(0)

            annotated = draw_frame_overlay(frame_bgr, rec, trajectory_history=history)
            if annotated.shape[1] != out_w or annotated.shape[0] != out_h:
                annotated = annotated[:out_h, :out_w]
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            writer.send(np.ascontiguousarray(rgb))
            if progress_cb and idx % 20 == 0:
                progress_cb(idx + 1, total)
    finally:
        writer.close()

    return dst
