"""Comprehensive scientific unit tests and end-to-end integration tests on real video."""

from __future__ import annotations

import io
import math
from pathlib import Path
import sys
import tempfile

import cv2
from fastapi.testclient import TestClient
import imageio_ffmpeg
import numpy as np
import openpyxl
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app
from engine.biomechanics import (
    compute_frame_kinematics,
    compute_included_and_flexion_angle,
    summarize_biomechanics,
)
from engine.models import MarkerObservation
from engine.repetition_detector import detect_cycles_and_phases


def _make_obs(hx, hy, kx, ky, ax, ay, status="TRACKED", conf=0.95):
    return {
        "HIP": MarkerObservation("HIP", hx, hy, conf if hx is not None else 0.0, status if hx is not None else "LOST"),
        "KNEE": MarkerObservation("KNEE", kx, ky, conf if kx is not None else 0.0, status if kx is not None else "LOST"),
        "ANKLE": MarkerObservation("ANKLE", ax, ay, conf if ax is not None else 0.0, status if ax is not None else "LOST"),
    }


def test_exact_vector_knee_angles():
    # 1. Full knee extension: Hip(500, 200), Knee(500, 600), Ankle(500, 1000) -> Included 180°, Flexion 0°
    res_0 = compute_included_and_flexion_angle((500.0, 200.0), (500.0, 600.0), (500.0, 1000.0))
    assert res_0 is not None
    inc_0, flex_0, l1, l2 = res_0
    assert math.isclose(inc_0, 180.0, abs_tol=1e-5)
    assert math.isclose(flex_0, 0.0, abs_tol=1e-5)
    assert math.isclose(l1, 400.0, abs_tol=1e-5)
    assert math.isclose(l2, 400.0, abs_tol=1e-5)

    # 2. 90-degree knee flexion: Thigh horizontal Hip(100, 500)->Knee(500, 500), Shank vertical Ankle(500, 900)
    res_90 = compute_included_and_flexion_angle((100.0, 500.0), (500.0, 500.0), (500.0, 900.0))
    assert res_90 is not None
    inc_90, flex_90, _, _ = res_90
    assert math.isclose(inc_90, 90.0, abs_tol=1e-5)
    assert math.isclose(flex_90, 90.0, abs_tol=1e-5)

    # 3. 45-degree knee flexion (Included = 135°)
    L = 300.0
    ang_rad = math.radians(45.0)
    # Thigh straight down from (0,0) to (0,L); shank deflected by 45° from straight-down extension
    ankle_45 = (L * math.sin(ang_rad), L + L * math.cos(ang_rad))
    res_45 = compute_included_and_flexion_angle((0.0, 0.0), (0.0, L), ankle_45)
    assert res_45 is not None
    inc_45, flex_45, _, _ = res_45
    assert math.isclose(inc_45, 135.0, abs_tol=1e-4)
    assert math.isclose(flex_45, 45.0, abs_tol=1e-4)

    # 4. 120-degree deep knee flexion (Included = 60°)
    ang_120 = math.radians(120.0)
    ankle_120 = (L * math.sin(ang_120), L + L * math.cos(ang_120))
    res_120 = compute_included_and_flexion_angle((0.0, 0.0), (0.0, L), ankle_120)
    assert res_120 is not None
    assert math.isclose(res_120[0], 60.0, abs_tol=1e-4)
    assert math.isclose(res_120[1], 120.0, abs_tol=1e-4)

    # 5. Invalid/degenerate marker geometry (overlapping knee & ankle -> zero segment length)
    res_bad = compute_included_and_flexion_angle((100.0, 100.0), (100.0, 400.0), (102.0, 401.0))
    assert res_bad is None


def test_missing_markers_never_invented():
    ts = [i / 60.0 for i in range(40)]
    obs = []
    for i in range(40):
        if 15 <= i <= 19:
            # Simulate lost HIP marker
            obs.append(_make_obs(None, None, 500.0, 600.0, 500.0, 1000.0))
        else:
            theta = math.radians(40.0 * math.sin(math.pi * i / 39.0))
            ax = 500.0 - 400.0 * math.sin(theta)
            ay = 600.0 + 400.0 * math.cos(theta)
            obs.append(_make_obs(500.0, 200.0, 500.0, 600.0, ax, ay))

    records = compute_frame_kinematics(obs, ts)
    for i in range(15, 20):
        assert records[i].markers["HIP"].x is None
        assert records[i].markers["HIP"].y is None
        assert records[i].is_valid_geometry is False
        assert records[i].flexion_angle_deg is None
        assert records[i].included_angle_deg is None
        assert any("HIP" in w for w in records[i].warnings)


def test_velocity_sign_and_incomplete_cycle_exclusion():
    # Build 1 complete cycle (0s..2s: 0° -> 90° -> 0°) + 1 incomplete half-raise (2.2s..3.0s: 0° -> 82° cut off!)
    fps = 60.0
    n = 181  # 3.0 seconds
    # Non-uniform jittered timestamps (simulating VFR container PTS)
    rng = np.random.default_rng(42)
    ts = np.cumsum(np.concatenate([[0.0], (1.0 / fps) + rng.uniform(-0.0005, 0.0005, n - 1)])).tolist()

    obs = []
    for t in ts:
        if t <= 2.0:
            deg = 45.0 * (1.0 - math.cos(math.pi * t / 1.0))  # 0 -> 90 at t=1.0 -> 0 at t=2.0
        elif t <= 2.2:
            deg = 0.0
        else:
            # Rises from 0° to 82° at t=3.0s and video ends mid-air!
            deg = 82.0 * math.sin(0.5 * math.pi * (t - 2.2) / 0.8)
        rad = math.radians(deg)
        ax = 500.0 - 400.0 * math.sin(rad)
        ay = 600.0 + 400.0 * math.cos(rad)
        obs.append(_make_obs(500.0, 200.0, 500.0, 600.0, ax, ay))

    records = compute_frame_kinematics(obs, ts)
    # Check velocity sign: positive during flexion (t ~ 0.5s, idx 30), negative during extension (t ~ 1.5s, idx 90)
    assert records[30].angular_velocity_deg_s > 100.0
    assert records[90].angular_velocity_deg_s < -100.0

    reps = detect_cycles_and_phases(records, fps)
    # Strictly 1 completed cycle; the incomplete 2nd raise MUST be excluded!
    assert len(reps) == 1
    assert math.isclose(reps[0].max_flexion_deg, 90.0, abs_tol=1.2)
    assert math.isclose(reps[0].rom_deg, 90.0, abs_tol=1.5)


def test_synthetic_video_upload_calibration_and_all_exports():
    """Self-contained E2E upload, OpenCV+FFmpeg transcoding, auto-tracking, manual calibration, and 4-format export test."""
    w, h, fps, n_frames = 540, 780, 30.0, 75
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "synthetic_leg_cycle.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(vid_path),
            size=(w, h),
            fps=fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            ffmpeg_log_level="error",
            output_params=["-crf", "18", "-preset", "ultrafast"],
        )
        writer.send(None)
        hx, hy = 250, 140
        kx, ky = 270, 410
        l_shank = 250.0
        for i in range(n_frames):
            t = i / fps
            # Complete 0° -> 85° -> 0° flexion cycle over 2.0s + 0.5s rest
            flex_deg = 42.5 * (1.0 - math.cos(2.0 * math.pi * t / 2.0)) if t <= 2.0 else 0.0
            thigh_ang = math.atan2(ky - hy, kx - hx)
            shank_ang = thigh_ang + math.radians(flex_deg)
            ax = int(round(kx + l_shank * math.cos(shank_ang)))
            ay = int(round(ky + l_shank * math.sin(shank_ang)))

            frame = np.full((h, w, 3), 42, dtype=np.uint8)
            for mx, my in ((hx, hy), (kx, ky), (ax, ay)):
                cv2.rectangle(frame, (mx - 30, my - 30), (mx + 30, my + 30), (238, 238, 238), -1)
                cv2.circle(frame, (mx, my), 11, (18, 18, 18), -1, cv2.LINE_AA)
            writer.send(frame)
        writer.close()

        client = TestClient(app)
        with vid_path.open("rb") as f_up:
            r_up = client.post(
                "/api/analyze/upload",
                files={"file": ("synthetic_leg_cycle.mp4", f_up, "video/mp4")},
                data={"detector_mode": "auto", "cutoff_hz": "6.0"},
            )
        assert r_up.status_code == 200, r_up.text
        data = r_up.json()
        sid = data["session_id"]
        assert data["video"]["total_frames"] == n_frames
        assert data["tracking"]["auto_detection_succeeded"] is True
        assert data["summary"]["has_valid_data"] is True
        assert data["summary"]["duration"]["completed_cycles"] == 1
        assert 80.0 <= data["summary"]["rom"]["max_flexion_deg"] <= 90.0

        # HTTP Byte-Range streaming check
        assert client.get(f"/api/sessions/{sid}/preview.mp4", headers={"Range": "bytes=0-511"}).status_code == 206

        # Manual 3-point calibration check
        m0 = data["frames"][0]["markers"]
        r_cal = client.post(
            f"/api/sessions/{sid}/calibrate",
            json={
                "frame_index": 0,
                "markers": {
                    "HIP": [m0["HIP"]["x"], m0["HIP"]["y"]],
                    "KNEE": [m0["KNEE"]["x"], m0["KNEE"]["y"]],
                    "ANKLE": [m0["ANKLE"]["x"], m0["ANKLE"]["y"]],
                },
                "cutoff_hz": 6.0,
            },
        )
        assert r_cal.status_code == 200
        assert r_cal.json()["tracking"]["initialization_method"] == "manual_calibration"

        # All 4 export formats check
        assert len(pd.read_csv(io.BytesIO(client.get(f"/api/sessions/{sid}/export/csv").content))) == n_frames
        wb = openpyxl.load_workbook(io.BytesIO(client.get(f"/api/sessions/{sid}/export/excel").content))
        assert "Frame Measurements" in wb.sheetnames
        assert client.get(f"/api/sessions/{sid}/export/pdf").content[:5] == b"%PDF-"
        assert len(client.get(f"/api/sessions/{sid}/export/video").content) > 15_000


@pytest.mark.skipif(
    not (ROOT_DIR / "20261216_164627_1.mp4").exists(),
    reason="Local reference video is excluded from public repository for subject privacy.",
)
def test_end_to_end_real_video_api_and_all_exports():
    real_video = ROOT_DIR / "20261216_164627_1.mp4"
    assert real_video.exists()

    client = TestClient(app)

    # 1. Sample discovery
    r_list = client.get("/api/sample-videos")
    assert r_list.status_code == 200
    names = [v["filename"] for v in r_list.json()["videos"]]
    assert "20261216_164627_1.mp4" in names

    # 2. Full automatic analysis on real video
    r_an = client.post(
        "/api/analyze/sample",
        json={"filename": "20261216_164627_1.mp4", "detector_mode": "auto", "cutoff_hz": 6.0},
    )
    assert r_an.status_code == 200
    payload = r_an.json()
    sid = payload["session_id"]

    assert payload["video"]["total_frames"] == 273
    assert payload["video"]["fps"] > 59.0
    assert payload["tracking"]["auto_detection_succeeded"] is True
    assert len(payload["frames"]) == 273
    assert payload["summary"]["has_valid_data"] is True
    assert payload["summary"]["duration"]["completed_cycles"] == 2
    assert 85.0 <= payload["summary"]["rom"]["max_flexion_deg"] <= 105.0
    assert set(payload["figures"].keys()) == {"angle", "velocity", "acceleration", "trajectory", "repetitions"}

    # 3. Verify HTTP Byte-Range support on preview MP4 (required for HTML5 <video> frame seeking)
    r_range = client.get(f"/api/sessions/{sid}/preview.mp4", headers={"Range": "bytes=0-1023"})
    assert r_range.status_code == 206
    assert len(r_range.content) == 1024

    # 4. Verify CSV Export
    r_csv = client.get(f"/api/sessions/{sid}/export/csv")
    assert r_csv.status_code == 200
    df_csv = pd.read_csv(io.BytesIO(r_csv.content))
    assert len(df_csv) == 273
    assert "knee_flexion_deg" in df_csv.columns
    assert "angular_velocity_deg_s" in df_csv.columns

    # 5. Verify Excel Export
    r_xlsx = client.get(f"/api/sessions/{sid}/export/excel")
    assert r_xlsx.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(r_xlsx.content))
    assert set(wb.sheetnames) == {"Executive Summary", "Repetition Analysis", "Frame Measurements"}

    # 6. Verify PDF Report Export
    r_pdf = client.get(f"/api/sessions/{sid}/export/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content[:5] == b"%PDF-"
    assert len(r_pdf.content) > 40_000

    # 7. Verify Annotated Video Export
    r_vid = client.get(f"/api/sessions/{sid}/export/video")
    assert r_vid.status_code == 200
    assert len(r_vid.content) > 100_000

    # 8. Verify Interactive Manual 3-Point Calibration endpoint using Frame 0 coordinates
    f0_markers = payload["frames"][0]["markers"]
    r_cal = client.post(
        f"/api/sessions/{sid}/calibrate",
        json={
            "frame_index": 0,
            "markers": {
                "HIP": [f0_markers["HIP"]["x"], f0_markers["HIP"]["y"]],
                "KNEE": [f0_markers["KNEE"]["x"], f0_markers["KNEE"]["y"]],
                "ANKLE": [f0_markers["ANKLE"]["x"], f0_markers["ANKLE"]["y"]],
            },
            "cutoff_hz": 6.0,
        },
    )
    assert r_cal.status_code == 200
    cal_payload = r_cal.json()
    assert cal_payload["tracking"]["initialization_method"] == "manual_calibration"
    assert cal_payload["summary"]["duration"]["completed_cycles"] == 2
