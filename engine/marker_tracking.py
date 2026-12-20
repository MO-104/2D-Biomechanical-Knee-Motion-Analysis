"""Multi-cue physical marker tracking with optical flow, local appearance re-detection,
Kalman state coasting across temporary occlusions, and kinematic bone-length gating.
Never invents coordinates when a marker is genuinely occluded/lost."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .marker_detection import (
    DetectedBlob,
    auto_detect_initial_markers,
    detect_bright_reflective_candidates,
    detect_colored_sticker_candidates,
    detect_fiducial_dark_candidates,
)
from .models import MARKER_NAMES, MarkerObservation
from .video_processor import iter_video_frames, read_single_frame


@dataclass
class MarkerReferenceModel:
    """Learned visual and geometric signature of one physical marker from initialization."""

    name: str
    modality: str               # "fiducial_dark", "colored_sticker", "bright_reflective", "generic_template"
    init_x: float
    init_y: float
    radius_px: float
    core_intensity: float
    ring_intensity: float
    template_gray: np.ndarray   # Normalized grayscale core+ring patch (odd square)
    color_hsv: Tuple[float, float, float]


class ConstantVelocityKalman2D:
    """2D constant-velocity Kalman filter using actual per-frame dt for search-gate coasting."""

    def __init__(self, x0: float, y0: float) -> None:
        self.state = np.array([x0, y0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([9.0, 9.0, 2500.0, 2500.0]).astype(np.float64)
        self.q_accel = 1800.0  # px/s^2 process noise scale
        self.r_meas = 6.0      # px^2 measurement variance

    def predict(self, dt: float, coasting: bool = False) -> Tuple[float, float]:
        dt = max(1e-4, min(0.25, float(dt)))
        damp = 0.82 if coasting else 0.96
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, damp, 0.0],
                [0.0, 0.0, 0.0, damp],
            ],
            dtype=np.float64,
        )
        q = self.q_accel ** 2
        Q = q * np.array(
            [
                [0.25 * dt**4, 0.0, 0.5 * dt**3, 0.0],
                [0.0, 0.25 * dt**4, 0.0, 0.5 * dt**3],
                [0.5 * dt**3, 0.0, dt**2, 0.0],
                [0.0, 0.5 * dt**3, 0.0, dt**2],
            ],
            dtype=np.float64,
        )
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q
        return float(self.state[0]), float(self.state[1])

    def update(self, mx: float, my: float, meas_std: float = 2.5) -> Tuple[float, float]:
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([meas_std**2, meas_std**2])
        z = np.array([mx, my], dtype=np.float64)
        y = z - (H @ self.state)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + (K @ y)
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ H) @ self.P
        return float(self.state[0]), float(self.state[1])

    def apply_patch_displacement(self, dx: float, dy: float, dt: float) -> Tuple[float, float]:
        """Nudge internal coasting position using rigid surrounding tape-patch optical flow."""
        self.state[0] += dx
        self.state[1] += dy
        if dt > 1e-4:
            self.state[2] = 0.5 * self.state[2] + 0.5 * (dx / dt)
            self.state[3] = 0.5 * self.state[3] + 0.5 * (dy / dt)
        return float(self.state[0]), float(self.state[1])


def _extract_square_patch(gray: np.ndarray, cx: float, cy: float, half_size: int) -> np.ndarray:
    """Extract border-padded square patch centered at integer-rounded (cx, cy) without copying full frame."""
    h, w = gray.shape[:2]
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = ix - half_size, ix + half_size + 1
    y0, y1 = iy - half_size, iy + half_size + 1
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        return gray[y0:y1, x0:x1].copy()
    sx0, sx1 = max(0, x0), min(w, x1)
    sy0, sy1 = max(0, y0), min(h, y1)
    if sx0 >= sx1 or sy0 >= sy1:
        return np.zeros((2 * half_size + 1, 2 * half_size + 1), dtype=gray.dtype)
    sub = gray[sy0:sy1, sx0:sx1]
    return cv2.copyMakeBorder(
        sub,
        max(0, -y0),
        max(0, y1 - h),
        max(0, -x0),
        max(0, x1 - w),
        cv2.BORDER_REPLICATE,
    )


def _build_reference_model(
    name: str,
    x: float,
    y: float,
    frame_bgr: np.ndarray,
    blob: Optional[DetectedBlob] = None,
    forced_modality: Optional[str] = None,
) -> MarkerReferenceModel:
    """Create a MarkerReferenceModel at (x, y) from an initial/calibration frame."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, w = gray.shape

    ix = max(0, min(w - 1, int(round(x))))
    iy = max(0, min(h - 1, int(round(y))))

    if blob is not None:
        radius = max(7.0, min(28.0, blob.radius_px))
        modality = forced_modality or blob.modality
        core_int = blob.core_intensity
        ring_int = blob.ring_intensity
    else:
        # Infer local marker properties around user-clicked calibration coordinate
        radius = max(9.0, min(22.0, min(w, h) * 0.013))
        core_patch = blur[max(0, iy - 4) : min(h, iy + 5), max(0, ix - 4) : min(w, ix + 5)]
        core_int = float(np.percentile(core_patch, 25)) if core_patch.size else float(blur[iy, ix])
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rp = radius * 2.0
        px = np.clip(np.round(x + rp * np.cos(angles)).astype(int), 0, w - 1)
        py = np.clip(np.round(y + rp * np.sin(angles)).astype(int), 0, h - 1)
        ring_int = float(np.median(blur[py, px]))
        sat_val = float(hsv[iy, ix, 1])

        if forced_modality:
            modality = forced_modality
        elif ring_int - core_int > 42.0 and ring_int > 115.0:
            modality = "fiducial_dark"
        elif core_int - ring_int > 45.0 and core_int > 170.0:
            modality = "bright_reflective"
        elif sat_val > 110.0:
            modality = "colored_sticker"
        else:
            modality = "generic_template"

    half_t = max(12, min(24, int(round(radius * 1.45))))
    tmpl = _extract_square_patch(blur, x, y, half_t)
    color_hsv = tuple(float(v) for v in hsv[iy, ix])

    return MarkerReferenceModel(
        name=name,
        modality=modality,
        init_x=float(x),
        init_y=float(y),
        radius_px=float(radius),
        core_intensity=float(core_int),
        ring_intensity=float(ring_int),
        template_gray=tmpl,
        color_hsv=color_hsv,
    )


def _fb_optical_flow_displacement(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pts_prev: np.ndarray,
    max_fb_err: float = 2.2,
) -> Tuple[Optional[Tuple[float, float]], int, float]:
    """
    Track a set of 2D points from prev_gray -> curr_gray inside a bounded local ROI
    (avoiding full-HD pyramid builds) with forward-backward consistency check.
    """
    if pts_prev.size == 0:
        return None, 0, 99.0

    pts2d = pts_prev.reshape(-1, 2).astype(np.float32)
    h, w = prev_gray.shape[:2]
    margin = 165
    x0 = max(0, int(np.floor(np.min(pts2d[:, 0]))) - margin)
    y0 = max(0, int(np.floor(np.min(pts2d[:, 1]))) - margin)
    x1 = min(w, int(np.ceil(np.max(pts2d[:, 0]))) + margin)
    y1 = min(h, int(np.ceil(np.max(pts2d[:, 1]))) + margin)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None, 0, 99.0

    prev_roi = prev_gray[y0:y1, x0:x1]
    curr_roi = curr_gray[y0:y1, x0:x1]
    offset = np.array([[x0, y0]], dtype=np.float32)
    p0 = (pts2d - offset).reshape(-1, 1, 2)

    lk_params = dict(
        winSize=(25, 25),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.02),
    )
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_roi, curr_roi, p0, None, **lk_params)
    if p1 is None or st1 is None:
        return None, 0, 99.0
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_roi, prev_roi, p1, None, **lk_params)
    if p0_back is None or st2 is None:
        return None, 0, 99.0

    fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    valid = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err <= max_fb_err)
    n_valid = int(np.sum(valid))
    if n_valid < 3:
        return None, n_valid, 99.0

    disp = (p1.reshape(-1, 2)[valid] - p0.reshape(-1, 2)[valid])
    med_dx = float(np.median(disp[:, 0]))
    med_dy = float(np.median(disp[:, 1]))
    mad = float(np.median(np.hypot(disp[:, 0] - med_dx, disp[:, 1] - med_dy)))
    return (med_dx, med_dy), n_valid, mad


def _sample_core_points(cx: float, cy: float, r: float, w: int, h: int) -> np.ndarray:
    """Generate 13 points covering the marker core and inner rim."""
    pts = [[cx, cy]]
    for rad_scale, n_ang in ((0.42, 6), (0.82, 6)):
        rr = max(2.5, r * rad_scale)
        for a in np.linspace(0, 2 * np.pi, n_ang, endpoint=False):
            px = cx + rr * math.cos(a)
            py = cy + rr * math.sin(a)
            if 2 <= px <= w - 3 and 2 <= py <= h - 3:
                pts.append([px, py])
    return np.array(pts, dtype=np.float32)


def _sample_rigid_patch_points(
    prev_gray: np.ndarray,
    cx: float,
    cy: float,
    ref: MarkerReferenceModel,
) -> np.ndarray:
    """
    Sample surrounding rigid white-tape / neighborhood anchor points outside the dot core.
    For HIP fiducial markers, avoids points far above the dot where a loose shirt/hoodie hem moves.
    """
    h, w = prev_gray.shape
    pts = []
    for rad in (ref.radius_px * 1.65, ref.radius_px * 2.45, ref.radius_px * 3.25):
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            dx = rad * math.cos(a)
            dy = rad * math.sin(a)
            # For HIP, upper hem occlusion enters from dy < 0; bias anchors to lateral & lower tape patch
            if ref.name == "HIP" and dy < -0.55 * ref.radius_px:
                continue
            px, py = cx + dx, cy + dy
            ix, iy = int(round(px)), int(round(py))
            if 4 <= ix <= w - 5 and 4 <= iy <= h - 5:
                if ref.modality == "fiducial_dark":
                    if prev_gray[iy, ix] >= 122:
                        pts.append([px, py])
                else:
                    pts.append([px, py])
    return np.array(pts, dtype=np.float32) if pts else np.empty((0, 2), dtype=np.float32)


def _detect_candidates_in_roi(
    frame_bgr: np.ndarray,
    cx: float,
    cy: float,
    roi_radius: int,
    modality: str,
) -> List[DetectedBlob]:
    """Run physical marker detection inside a cropped local ROI and return full-frame coordinates."""
    h, w = frame_bgr.shape[:2]
    pad_extra = 42  # Margin so box filters at ROI edges have valid context
    R = roi_radius + pad_extra
    x0 = max(0, int(round(cx)) - R)
    y0 = max(0, int(round(cy)) - R)
    x1 = min(w, int(round(cx)) + R)
    y1 = min(h, int(round(cy)) + R)
    if x1 - x0 < 30 or y1 - y0 < 30:
        return []

    crop = frame_bgr[y0:y1, x0:x1]
    blobs: List[DetectedBlob] = []

    if modality == "fiducial_dark":
        strict_blobs = detect_fiducial_dark_candidates(crop, relaxed=False)
        relaxed_blobs = detect_fiducial_dark_candidates(crop, relaxed=True)
        blobs.extend(strict_blobs)
        # Add relaxed blobs that don't duplicate a strict blob (with slight confidence discount)
        for rb in relaxed_blobs:
            if all(math.hypot(rb.x - sb.x, rb.y - sb.y) > 10.0 for sb in strict_blobs):
                rb.score *= 0.84
                blobs.append(rb)
    elif modality == "colored_sticker":
        blobs.extend(detect_colored_sticker_candidates(crop))
    elif modality == "bright_reflective":
        blobs.extend(detect_bright_reflective_candidates(crop))
    else:
        blobs.extend(detect_fiducial_dark_candidates(crop, relaxed=True))
        blobs.extend(detect_colored_sticker_candidates(crop))
        blobs.extend(detect_bright_reflective_candidates(crop))

    out: List[DetectedBlob] = []
    for b in blobs:
        gx = b.x + x0
        gy = b.y + y0
        if math.hypot(gx - cx, gy - cy) <= roi_radius:
            b.x = gx
            b.y = gy
            out.append(b)
    return out


def _verify_physical_marker_presence(
    frame_bgr: np.ndarray,
    gray_blur: np.ndarray,
    cx: float,
    cy: float,
    ref: MarkerReferenceModel,
) -> Tuple[bool, float, Tuple[float, float]]:
    """
    Verify whether the physical marker core is genuinely visible at (cx, cy)
    (preventing false tracking onto an occluding colored graphic, hoodie fold, or background)
    and return (is_present, contrast_ratio_0_to_1, refined_xy).
    """
    h, w = gray_blur.shape
    r_core = max(5, int(round(ref.radius_px * 0.95)))
    x0 = max(0, int(round(cx)) - r_core)
    x1 = min(w, int(round(cx)) + r_core + 1)
    y0 = max(0, int(round(cy)) - r_core)
    y1 = min(h, int(round(cy)) + r_core + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return False, 0.0, (cx, cy)

    patch = gray_blur[y0:y1, x0:x1].astype(np.float32)

    rp1 = max(ref.radius_px + 5.0, 1.5 * ref.radius_px)
    rp2 = max(ref.radius_px + 11.0, 2.2 * ref.radius_px)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    px1 = np.clip(np.round(cx + rp1 * np.cos(ang)).astype(int), 0, w - 1)
    py1 = np.clip(np.round(cy + rp1 * np.sin(ang)).astype(int), 0, h - 1)
    px2 = np.clip(np.round(cx + rp2 * np.cos(ang)).astype(int), 0, w - 1)
    py2 = np.clip(np.round(cy + rp2 * np.sin(ang)).astype(int), 0, h - 1)

    if ref.modality == "fiducial_dark":
        # Check darkest 20% of core and enforce neutral dark ink (rejecting green/colored garment prints)
        core_p20 = float(np.percentile(patch, 20))
        max_allowed_core = max(92.0, ref.core_intensity + 34.0)
        ring_vals = np.maximum(gray_blur[py1, px1], gray_blur[py2, px2]).astype(np.float32)
        ring_med = float(np.median(ring_vals))
        diff = ring_med - core_p20
        if core_p20 > max_allowed_core or diff < 46.0 or ring_med < 115.0:
            return False, 0.0, (cx, cy)

        # Verify neutral chroma on the darkest core pixels (black ink vs colored shirt print)
        bgr_patch = frame_bgr[y0:y1, x0:x1]
        lab_patch = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        darkest_mask = patch <= (core_p20 + 12.0)
        if np.any(darkest_mask):
            core_chroma = float(
                np.median(
                    np.hypot(
                        lab_patch[:, :, 1][darkest_mask] - 128.0,
                        lab_patch[:, :, 2][darkest_mask] - 128.0,
                    )
                )
            )
            if core_chroma > 14.5:
                return False, 0.0, (cx, cy)

        # Refine toward visible dark core pixels
        yy, xx = np.mgrid[y0:y1, x0:x1]
        w_map = np.clip(ring_med - patch - 28.0, 0.0, None) ** 2
        w_sum = float(np.sum(w_map))
        if w_sum > 1e-4:
            rx = float(np.sum(w_map * xx) / w_sum)
            ry = float(np.sum(w_map * yy) / w_sum)
        else:
            rx, ry = cx, cy
        ref_diff = max(55.0, ref.ring_intensity - ref.core_intensity)
        vis_ratio = min(1.0, diff / (ref_diff * 0.90))
        return True, vis_ratio, (rx, ry)

    elif ref.modality == "bright_reflective":
        core_p80 = float(np.percentile(patch, 80))
        ring_med = float(np.median(gray_blur[py1, px1]))
        diff = core_p80 - ring_med
        if core_p80 < 145.0 or diff < 34.0:
            return False, 0.0, (cx, cy)
        ref_diff = max(55.0, ref.core_intensity - ref.ring_intensity)
        return True, min(1.0, diff / (ref_diff * 0.9)), (cx, cy)

    else:
        # Template NCC verification for colored stickers / generic markers
        half_t = ref.template_gray.shape[0] // 2
        curr_t = _extract_square_patch(gray_blur, cx, cy, half_t)
        if curr_t.shape != ref.template_gray.shape:
            return False, 0.0, (cx, cy)
        res = cv2.matchTemplate(curr_t, ref.template_gray, cv2.TM_CCOEFF_NORMED)
        ncc = float(res[0, 0])
        if ncc < 0.42:
            return False, 0.0, (cx, cy)
        return True, min(1.0, max(0.0, ncc)), (cx, cy)


def _template_match_near(
    gray_blur: np.ndarray,
    pred_x: float,
    pred_y: float,
    ref: MarkerReferenceModel,
    search_rad: int = 34,
) -> Tuple[float, float, float]:
    """Search for reference template around (pred_x, pred_y) using normalized cross-correlation."""
    h, w = gray_blur.shape
    half_t = ref.template_gray.shape[0] // 2
    R = search_rad + half_t
    x0 = max(0, int(round(pred_x)) - R)
    y0 = max(0, int(round(pred_y)) - R)
    x1 = min(w, int(round(pred_x)) + R + 1)
    y1 = min(h, int(round(pred_y)) + R + 1)
    roi = gray_blur[y0:y1, x0:x1]
    if roi.shape[0] <= ref.template_gray.shape[0] or roi.shape[1] <= ref.template_gray.shape[1]:
        return pred_x, pred_y, 0.0

    res = cv2.matchTemplate(roi, ref.template_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    mx = float(x0 + max_loc[0] + half_t)
    my = float(y0 + max_loc[1] + half_t)
    return mx, my, float(max_val)


class PhysicalMarkerTracker:
    """
    Stateful multi-cue tracker for HIP, KNEE, and ANKLE physical markers across video frames.
    Supports automatic detection initialization AND manual 3-point calibration initialization.
    """

    def __init__(self, mode: str = "auto") -> None:
        self.mode = mode

    def track_video(
        self,
        video_path: str,
        timestamps_s: List[float],
        manual_calibration: Optional[Dict[str, Tuple[float, float]]] = None,
        calibration_frame_index: int = 0,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[List[Dict[str, MarkerObservation]], Dict[str, object]]:
        """
        Track HIP, KNEE, and ANKLE across every frame in sequential order.
        If manual_calibration is provided, initializes directly from user-clicked points.
        Otherwise auto-detects markers on Frame 0 (or earliest clean initial frame and
        tracks bidirectionally so no frame is skipped).
        """
        total_frames = len(timestamps_s)
        init_frame_idx = 0
        init_refs: Dict[str, MarkerReferenceModel] = {}
        init_method = "auto_detection"
        init_confidence = 0.0

        if manual_calibration is not None:
            init_method = "manual_calibration"
            init_frame_idx = max(0, min(total_frames - 1, int(calibration_frame_index)))
            f_cal = read_single_frame(video_path, init_frame_idx)
            # Check if a clean physical blob sits within 12px of each user click to snap sub-pixel center
            fid_cands = detect_fiducial_dark_candidates(f_cal, relaxed=True)
            col_cands = detect_colored_sticker_candidates(f_cal)
            ref_cands = detect_bright_reflective_candidates(f_cal)
            all_cands = fid_cands + col_cands + ref_cands

            for m_name in MARKER_NAMES:
                ux, uy = float(manual_calibration[m_name][0]), float(manual_calibration[m_name][1])
                nearest_blob = None
                best_d = 13.0
                for b in all_cands:
                    d = math.hypot(b.x - ux, b.y - uy)
                    if d < best_d:
                        best_d = d
                        nearest_blob = b
                if nearest_blob is not None:
                    sx, sy = nearest_blob.x, nearest_blob.y
                else:
                    sx, sy = ux, uy
                init_refs[m_name] = _build_reference_model(m_name, sx, sy, f_cal, blob=nearest_blob)
            init_confidence = 0.95
        else:
            # Try Frame 0 first, then scan up to first 24 frames if Frame 0 is occluded/blurred
            detected_triplet = None
            detected_mod = "none"
            scan_limit = min(total_frames, 25)
            for probe_idx in range(scan_limit):
                f_probe = read_single_frame(video_path, probe_idx)
                triplet, conf, mod = auto_detect_initial_markers(f_probe, mode=self.mode)
                if triplet is not None and conf >= 0.60:
                    detected_triplet = triplet
                    init_confidence = conf
                    detected_mod = mod
                    init_frame_idx = probe_idx
                    for m_name in MARKER_NAMES:
                        b = triplet[m_name]
                        init_refs[m_name] = _build_reference_model(
                            m_name, b.x, b.y, f_probe, blob=b, forced_modality=detected_mod
                        )
                    break

            if detected_triplet is None:
                # Auto-detection failed cleanly -> do NOT invent coordinates!
                empty_obs: List[Dict[str, MarkerObservation]] = []
                for _ in range(total_frames):
                    empty_obs.append(
                        {
                            m: MarkerObservation(
                                name=m,
                                x=None,
                                y=None,
                                confidence=0.0,
                                status="LOST",
                                detection_method="lost",
                            )
                            for m in MARKER_NAMES
                        }
                    )
                meta_out = {
                    "auto_detection_succeeded": False,
                    "requires_manual_calibration": True,
                    "initialization_method": "failed_auto_detection",
                    "initialization_frame": 0,
                    "detected_modality": "none",
                    "message": (
                        "Automatic 3-marker detection did not find a high-confidence "
                        "HIP-KNEE-ANKLE triplet. Use Interactive Manual Calibration Mode "
                        "to click the 3 markers on Frame 0."
                    ),
                }
                return empty_obs, meta_out

        # Reference anatomical segment lengths from initialization frame
        l_thigh_ref = math.hypot(
            init_refs["KNEE"].init_x - init_refs["HIP"].init_x,
            init_refs["KNEE"].init_y - init_refs["HIP"].init_y,
        )
        l_shank_ref = math.hypot(
            init_refs["ANKLE"].init_x - init_refs["KNEE"].init_x,
            init_refs["ANKLE"].init_y - init_refs["KNEE"].init_y,
        )

        # Load frames sequentially if init_frame_idx > 0 (only stores early prefix for backward pass),
        # while streaming the forward pass across the full video cleanly in memory-efficient manner.
        all_observations: List[Optional[Dict[str, MarkerObservation]]] = [None] * total_frames

        prefix_frames: List[np.ndarray] = []
        forward_state = self._create_tracker_state(init_refs)
        prev_gray_fwd: Optional[np.ndarray] = None

        for idx, frame_bgr in iter_video_frames(video_path):
            if idx < init_frame_idx:
                prefix_frames.append(frame_bgr)
                continue
            elif idx == init_frame_idx:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                prev_gray_fwd = cv2.GaussianBlur(gray, (3, 3), 0)
                all_observations[idx] = {
                    m: MarkerObservation(
                        name=m,
                        x=init_refs[m].init_x,
                        y=init_refs[m].init_y,
                        confidence=round(min(0.99, max(0.85, init_confidence)), 4),
                        status="TRACKED",
                        radius_px=init_refs[m].radius_px,
                        detection_method="manual_init" if manual_calibration else "fiducial_blob",
                    )
                    for m in MARKER_NAMES
                }
            else:
                dt = max(1e-4, timestamps_s[idx] - timestamps_s[idx - 1])
                obs_t, prev_gray_fwd = self._track_single_step(
                    frame_bgr=frame_bgr,
                    prev_gray=prev_gray_fwd,
                    dt=dt,
                    refs=init_refs,
                    state=forward_state,
                    l_thigh_ref=l_thigh_ref,
                    l_shank_ref=l_shank_ref,
                )
                all_observations[idx] = obs_t

            if progress_cb and idx % 20 == 0:
                progress_cb(idx + 1, total_frames)

        # If initialized on frame > 0, run backward pass from init_frame_idx - 1 down to 0
        if init_frame_idx > 0 and prefix_frames:
            f_init = read_single_frame(video_path, init_frame_idx)
            prev_gray_bwd = cv2.GaussianBlur(cv2.cvtColor(f_init, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            backward_state = self._create_tracker_state(init_refs)
            for idx in range(init_frame_idx - 1, -1, -1):
                dt = max(1e-4, timestamps_s[idx + 1] - timestamps_s[idx])
                obs_t, prev_gray_bwd = self._track_single_step(
                    frame_bgr=prefix_frames[idx],
                    prev_gray=prev_gray_bwd,
                    dt=dt,
                    refs=init_refs,
                    state=backward_state,
                    l_thigh_ref=l_thigh_ref,
                    l_shank_ref=l_shank_ref,
                )
                all_observations[idx] = obs_t
            prefix_frames.clear()

        final_obs: List[Dict[str, MarkerObservation]] = [
            obs for obs in all_observations if obs is not None
        ]

        # Summarize tracking health across all frames
        tracked_counts = {
            m: sum(1 for r in final_obs if r[m].status == "TRACKED") for m in MARKER_NAMES
        }
        partial_counts = {
            m: sum(1 for r in final_obs if r[m].status == "PARTIAL_OCCLUSION")
            for m in MARKER_NAMES
        }
        lost_counts = {
            m: sum(1 for r in final_obs if r[m].status == "LOST") for m in MARKER_NAMES
        }

        tracking_meta = {
            "auto_detection_succeeded": True,
            "requires_manual_calibration": False,
            "initialization_method": init_method,
            "initialization_frame": init_frame_idx,
            "detected_modality": init_refs["KNEE"].modality,
            "reference_thigh_length_px": round(l_thigh_ref, 2),
            "reference_shank_length_px": round(l_shank_ref, 2),
            "tracked_counts": tracked_counts,
            "partial_occlusion_counts": partial_counts,
            "lost_counts": lost_counts,
        }
        return final_obs, tracking_meta

    @staticmethod
    def _create_tracker_state(refs: Dict[str, MarkerReferenceModel]) -> Dict[str, dict]:
        state = {}
        for m in MARKER_NAMES:
            r = refs[m]
            state[m] = {
                "kf": ConstantVelocityKalman2D(r.init_x, r.init_y),
                "last_vis_x": r.init_x,
                "last_vis_y": r.init_y,
                "coast_x": r.init_x,
                "coast_y": r.init_y,
                "missed_frames": 0,
                "degraded_frames": 0,
            }
        return state

    def _track_single_step(
        self,
        frame_bgr: np.ndarray,
        prev_gray: np.ndarray,
        dt: float,
        refs: Dict[str, MarkerReferenceModel],
        state: Dict[str, dict],
        l_thigh_ref: float,
        l_shank_ref: float,
    ) -> Tuple[Dict[str, MarkerObservation], np.ndarray]:
        """Advance KNEE, ANKLE, and HIP by one frame using multi-cue fusion and kinematic bone constraints."""
        h, w = frame_bgr.shape[:2]
        raw_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.GaussianBlur(raw_gray, (3, 3), 0)
        blur5 = cv2.GaussianBlur(raw_gray, (5, 5), 0)

        # Track KNEE first (central joint pivot), then ANKLE and HIP with bone-length priors from KNEE!
        # If KNEE itself was occluded, HIP and ANKLE still track independently via optical flow + ROI.
        order = ("KNEE", "ANKLE", "HIP")
        frame_obs: Dict[str, MarkerObservation] = {}

        for m_name in order:
            ref = refs[m_name]
            st = state[m_name]
            missed = int(st["missed_frames"])
            is_coasting = missed > 0

            # 1. Kalman prediction
            kf_x, kf_y = st["kf"].predict(dt, coasting=is_coasting)
            anchor_x = float(st["coast_x"])
            anchor_y = float(st["coast_y"])

            # 2. Optical flow cues (core points if visible in prev frame + rigid surrounding patch points)
            lk_core_xy: Optional[Tuple[float, float]] = None
            lk_core_n = 0
            if not is_coasting:
                core_pts = _sample_core_points(anchor_x, anchor_y, ref.radius_px, w, h)
                core_disp, lk_core_n, core_mad = _fb_optical_flow_displacement(
                    prev_gray, curr_gray, core_pts, max_fb_err=2.4
                )
                if core_disp is not None and core_mad < 4.5:
                    lk_core_xy = (anchor_x + core_disp[0], anchor_y + core_disp[1])

            patch_pts = _sample_rigid_patch_points(prev_gray, anchor_x, anchor_y, ref)
            patch_disp, lk_patch_n, patch_mad = _fb_optical_flow_displacement(
                prev_gray, curr_gray, patch_pts, max_fb_err=2.2
            )
            lk_patch_xy: Optional[Tuple[float, float]] = None
            if patch_disp is not None and lk_patch_n >= 4 and patch_mad < 5.0:
                lk_patch_xy = (anchor_x + patch_disp[0], anchor_y + patch_disp[1])

            # Choose primary search center
            if lk_core_xy is not None:
                pred_x, pred_y = lk_core_xy
            elif lk_patch_xy is not None:
                pred_x, pred_y = 0.75 * lk_patch_xy[0] + 0.25 * kf_x, 0.75 * lk_patch_xy[1] + 0.25 * kf_y
            else:
                pred_x, pred_y = kf_x, kf_y

            pred_x = max(4.0, min(w - 5.0, pred_x))
            pred_y = max(4.0, min(h - 5.0, pred_y))

            # Kinematic bone-length constraint relative to already-localized KNEE
            knee_obs = frame_obs.get("KNEE")
            ref_bone_len: Optional[float] = None
            if m_name in ("HIP", "ANKLE") and knee_obs is not None and knee_obs.x is not None:
                ref_bone_len = l_thigh_ref if m_name == "HIP" else l_shank_ref

            def bone_plausible(px: float, py: float, strict: bool = True) -> Tuple[bool, float]:
                if ref_bone_len is None or knee_obs is None or knee_obs.x is None:
                    return True, 1.0
                d_bone = math.hypot(px - knee_obs.x, py - knee_obs.y)
                ratio = d_bone / max(1.0, ref_bone_len)
                lo, hi = (0.58, 1.34) if strict else (0.50, 1.42)
                if ratio < lo or ratio > hi:
                    return False, 0.0
                # Anatomical ordering: HIP cannot drop far below KNEE; ANKLE cannot rise above KNEE in standing leg raise
                if m_name == "HIP" and py > knee_obs.y + 0.35 * ref_bone_len:
                    return False, 0.0
                if m_name == "ANKLE" and py < knee_obs.y - 0.15 * ref_bone_len:
                    return False, 0.0
                score_b = max(0.2, 1.0 - abs(ratio - 1.0) / 0.55)
                return True, score_b

            # 3. Local ROI physical blob re-detection (expands during missed OR non-high-confidence frames)
            degraded = int(st.get("degraded_frames", 0))
            roi_rad = int(min(220, 95 + 20 * min(7, missed + degraded)))
            roi_blobs = _detect_candidates_in_roi(frame_bgr, pred_x, pred_y, roi_rad, ref.modality)
            # For HIP (quasi-stationary pelvic pivot subject to upper garment hem occlusion), also scan near initial hip zone during recovery
            if m_name == "HIP" and ((missed + degraded) >= 2 or math.hypot(pred_x - ref.init_x, pred_y - ref.init_y) > 115.0):
                anchor_blobs = _detect_candidates_in_roi(frame_bgr, ref.init_x, ref.init_y, 175, ref.modality)
                for ab in anchor_blobs:
                    if all(math.hypot(ab.x - eb.x, ab.y - eb.y) > 8.0 for eb in roi_blobs):
                        roi_blobs.append(ab)

            best_blob: Optional[DetectedBlob] = None
            best_total_score = -1.0
            sigma_dist = (52.0 + 22.0 * min(6, missed + degraded)) if m_name == "HIP" else (38.0 + 14.0 * min(5, missed))

            for b in roi_blobs:
                ok_bone, bone_sc = bone_plausible(b.x, b.y, strict=True)
                if not ok_bone:
                    continue
                dist_pred = math.hypot(b.x - pred_x, b.y - pred_y)
                prox_sc = math.exp(-(dist_pred ** 2) / (2.0 * sigma_dist ** 2))
                # For HIP recovering from upper-garment occlusion, allow strong circular fiducial re-lock
                if m_name == "HIP" and degraded > 0 and b.score >= 0.86 and b.circularity >= 0.72:
                    prox_sc = max(prox_sc, 0.72)
                r_ratio = max(b.radius_px, ref.radius_px) / max(1.0, min(b.radius_px, ref.radius_px))
                if r_ratio > 2.6:
                    continue
                size_sc = max(0.2, 1.0 - (r_ratio - 1.0) / 2.0)

                w_b, w_p = (0.54, 0.24) if m_name == "HIP" else (0.44, 0.34)
                total_sc = w_b * b.score + w_p * prox_sc + 0.12 * bone_sc + 0.10 * size_sc
                if total_sc > best_total_score:
                    best_total_score = total_sc
                    best_blob = b

            # 4. Fuse cues or verify partial visibility vs genuine occlusion
            if best_blob is not None and best_total_score >= 0.48:
                # Blend high-precision blob sub-pixel center with optical flow core when strictly aligned
                if lk_core_xy is not None and math.hypot(best_blob.x - lk_core_xy[0], best_blob.y - lk_core_xy[1]) < 4.0:
                    meas_x = 0.80 * best_blob.x + 0.20 * lk_core_xy[0]
                    meas_y = 0.80 * best_blob.y + 0.20 * lk_core_xy[1]
                    method = "optical_flow_fused"
                else:
                    meas_x, meas_y = best_blob.x, best_blob.y
                    method = "fiducial_blob"

                st["kf"].update(meas_x, meas_y, meas_std=1.8)
                st["last_vis_x"], st["last_vis_y"] = meas_x, meas_y
                st["coast_x"], st["coast_y"] = meas_x, meas_y
                st["missed_frames"] = 0

                conf = min(0.99, max(0.68, 0.55 * best_blob.score + 0.45 * best_total_score))
                status = "TRACKED" if conf >= 0.72 and best_blob.circularity >= 0.52 else "PARTIAL_OCCLUSION"
                if status == "PARTIAL_OCCLUSION":
                    conf = min(conf, 0.67)
                    st["degraded_frames"] = degraded + 1
                elif best_blob.score >= 0.84 and best_blob.circularity >= 0.68:
                    st["degraded_frames"] = 0
                else:
                    st["degraded_frames"] = max(1, degraded)

                frame_obs[m_name] = MarkerObservation(
                    name=m_name,
                    x=meas_x,
                    y=meas_y,
                    confidence=conf,
                    status=status,
                    radius_px=best_blob.radius_px,
                    detection_method=method,
                )
                continue

            # No clean blob passed -> check Optical Flow + Template NCC WITH strict physical presence check!
            cand_xy: Optional[Tuple[float, float]] = None
            cand_method = "optical_flow_fused"
            ncc_val = 0.0

            tx, ty, ncc_val = _template_match_near(blur5, pred_x, pred_y, ref, search_rad=30)
            if lk_core_xy is not None and lk_core_n >= 5:
                if ncc_val >= 0.50 and math.hypot(tx - lk_core_xy[0], ty - lk_core_xy[1]) < 10.0:
                    cand_xy = (0.65 * lk_core_xy[0] + 0.35 * tx, 0.65 * lk_core_xy[1] + 0.35 * ty)
                else:
                    cand_xy = lk_core_xy
            elif ncc_val >= 0.54:
                cand_xy = (tx, ty)
                cand_method = "template_patch"
            elif lk_patch_xy is not None:
                cand_xy = lk_patch_xy
                cand_method = "template_patch"

            if cand_xy is not None:
                ok_b, bone_sc = bone_plausible(cand_xy[0], cand_xy[1], strict=False)
                is_phys_present, vis_ratio, refined_xy = _verify_physical_marker_presence(
                    frame_bgr, blur5, cand_xy[0], cand_xy[1], ref
                )
                ok_b_ref, _ = bone_plausible(refined_xy[0], refined_xy[1], strict=False)
                if ok_b and ok_b_ref and is_phys_present and vis_ratio >= 0.48:
                    mx, my = refined_xy
                    st["kf"].update(mx, my, meas_std=3.8)
                    st["last_vis_x"], st["last_vis_y"] = mx, my
                    st["coast_x"], st["coast_y"] = mx, my
                    st["missed_frames"] = 0
                    st["degraded_frames"] = degraded + 1

                    conf = round(min(0.68, max(0.42, 0.38 + 0.30 * vis_ratio * bone_sc)), 4)
                    frame_obs[m_name] = MarkerObservation(
                        name=m_name,
                        x=mx,
                        y=my,
                        confidence=conf,
                        status="PARTIAL_OCCLUSION",
                        radius_px=ref.radius_px,
                        detection_method=cand_method,
                    )
                    continue

            # 5. Marker is genuinely occluded / lost on this frame:
            # Update internal coasting anchor ONLY for re-acquisition when marker re-emerges;
            # output x=None, y=None, status="LOST" so NO fake coordinates are ever reported!
            st["missed_frames"] = missed + 1
            if lk_patch_xy is not None and patch_disp is not None:
                cx_coast, cy_coast = st["kf"].apply_patch_displacement(patch_disp[0], patch_disp[1], dt)
            else:
                cx_coast, cy_coast = kf_x, kf_y

            # Keep internal coasting anchor tethered to anatomical region relative to KNEE so search window stays ready
            if ref_bone_len is not None and knee_obs is not None and knee_obs.x is not None:
                d_c = math.hypot(cx_coast - knee_obs.x, cy_coast - knee_obs.y)
                if d_c > 1.30 * ref_bone_len or d_c < 0.55 * ref_bone_len:
                    # Clamp radial distance of internal search gate only (not reported as data!)
                    ang_c = math.atan2(cy_coast - knee_obs.y, cx_coast - knee_obs.x)
                    target_r = min(1.22 * ref_bone_len, max(0.65 * ref_bone_len, d_c))
                    cx_coast = knee_obs.x + target_r * math.cos(ang_c)
                    cy_coast = knee_obs.y + target_r * math.sin(ang_c)

            st["coast_x"] = max(8.0, min(w - 9.0, cx_coast))
            st["coast_y"] = max(8.0, min(h - 9.0, cy_coast))

            frame_obs[m_name] = MarkerObservation(
                name=m_name,
                x=None,
                y=None,
                confidence=0.0,
                status="LOST",
                radius_px=None,
                detection_method="lost",
            )

        return frame_obs, curr_gray
