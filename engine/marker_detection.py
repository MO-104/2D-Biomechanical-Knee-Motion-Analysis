"""Automatic physical marker detection (Dark-on-White Fiducials, Colored Stickers, Reflective Markers)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DetectedBlob:
    """Candidate physical marker blob detected in a frame or local ROI."""

    x: float
    y: float
    radius_px: float
    area_px: float
    circularity: float
    solidity: float
    score: float
    modality: str           # "fiducial_dark", "colored_sticker", "bright_reflective"
    core_intensity: float
    ring_intensity: float
    hue_deg: float = 0.0
    sat_val: float = 0.0


_ANGLES_36 = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
_COS_36 = np.cos(_ANGLES_36)
_SIN_36 = np.sin(_ANGLES_36)


def _refine_subpixel_centroid(
    gray_blur: np.ndarray,
    cx: float,
    cy: float,
    radius_px: float,
    dark_core: bool = True,
    ring_level: float = 180.0,
) -> Tuple[float, float]:
    """Compute contrast-weighted sub-pixel centroid inside a tight circular window."""
    h, w = gray_blur.shape
    r_win = max(4, int(math.ceil(radius_px * 1.25)))
    x0 = max(0, int(round(cx)) - r_win)
    x1 = min(w, int(round(cx)) + r_win + 1)
    y0 = max(0, int(round(cy)) - r_win)
    y1 = min(h, int(round(cy)) + r_win + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return cx, cy

    patch = gray_blur[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    disk_mask = dist2 <= (radius_px * 1.25) ** 2

    if dark_core:
        weights = np.clip(ring_level - patch, 0.0, None) ** 2
    else:
        weights = np.clip(patch - ring_level, 0.0, None) ** 2

    weights = weights * disk_mask
    total_w = float(np.sum(weights))
    if total_w <= 1e-6:
        return cx, cy

    rx = float(np.sum(weights * xx) / total_w)
    ry = float(np.sum(weights * yy) / total_w)
    if math.hypot(rx - cx, ry - cy) > max(3.5, radius_px * 0.55):
        return cx, cy
    return rx, ry


def detect_fiducial_dark_candidates(
    frame_bgr: np.ndarray,
    relaxed: bool = False,
) -> List[DetectedBlob]:
    """
    Detect dark circular/elliptical fiducial markers mounted on bright white patches.
    Uses multi-scale center-surround filtering and dual-radius 360-degree annular
    perimeter verification to reject stripes, rug intersections, and upholstery buttons.
    """
    h, w = frame_bgr.shape[:2]
    res_scale = max(0.5, min(2.2, min(w, h) / 1080.0))

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    # Multi-scale inner/outer box filters so both small and large markers clear concentric rings
    k_in1 = max(15, int(round(19 * res_scale)) | 1)
    k_out1 = max(35, int(round(47 * res_scale)) | 1)
    k_in2 = max(25, int(round(33 * res_scale)) | 1)
    k_out2 = max(55, int(round(71 * res_scale)) | 1)

    def ring_stats(arr: np.ndarray, kin: int, kout: int) -> np.ndarray:
        m_in = cv2.boxFilter(arr, -1, (kin, kin))
        m_out = cv2.boxFilter(arr, -1, (kout, kout))
        return (m_out * (kout * kout) - m_in * (kin * kin)) / float(kout * kout - kin * kin)

    ring1 = ring_stats(blur, k_in1, k_out1)
    ring2 = ring_stats(blur, k_in2, k_out2)
    ring_bright = np.maximum(ring1, ring2)

    sat1 = ring_stats(sat, k_in1, k_out1)
    sat2 = ring_stats(sat, k_in2, k_out2)
    ring_sat = np.minimum(sat1, sat2)

    contrast = ring_bright - blur

    max_core = 118.0 if relaxed else 105.0
    min_ring = 115.0 if relaxed else 124.0
    min_diff = 42.0 if relaxed else 52.0
    max_sat = 78.0 if relaxed else 68.0

    mask = (
        (blur < max_core)
        & (chroma < (20.0 if relaxed else 16.0))
        & (ring_bright > min_ring)
        & (contrast > min_diff)
        & (ring_sat < max_sat)
    ).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = (38.0 if relaxed else 75.0) * (res_scale ** 2)
    max_area = 4200.0 * (res_scale ** 2)
    max_dim = int(round(78 * res_scale))
    min_dim = max(5, int(round((5 if relaxed else 7) * res_scale)))

    candidates: List[DetectedBlob] = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > max_dim or bh > max_dim or bw < min_dim or bh < min_dim:
            continue
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > (3.2 if relaxed else 2.4):
            continue

        hull = cv2.convexHull(c)
        solidity = area / max(1.0, float(cv2.contourArea(hull)))
        if solidity < (0.58 if relaxed else 0.72):
            continue

        perim = float(cv2.arcLength(c, True))
        circularity = 4.0 * math.pi * area / (perim * perim + 1e-6)
        if circularity < (0.30 if relaxed else 0.44):
            continue

        M = cv2.moments(c)
        if M["m00"] <= 0:
            continue
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
        r_eq = math.sqrt(area / math.pi)

        # Dual-radius 360-degree annular perimeter test:
        # Taking max intensity across r1 and r2 clears thin concentric printed rings
        # while still rejecting continuous lines/stripes that stay dark across both radii.
        r_p1 = max(r_eq + 5.0, 1.45 * r_eq)
        r_p2 = max(r_eq + 11.0, 2.15 * r_eq)

        px1 = np.clip(np.round(cx + r_p1 * _COS_36).astype(int), 0, w - 1)
        py1 = np.clip(np.round(cy + r_p1 * _SIN_36).astype(int), 0, h - 1)
        px2 = np.clip(np.round(cx + r_p2 * _COS_36).astype(int), 0, w - 1)
        py2 = np.clip(np.round(cy + r_p2 * _SIN_36).astype(int), 0, h - 1)

        vals_best = np.maximum(blur[py1, px1], blur[py2, px2])
        sats_best = np.minimum(sat[py1, px1], sat[py2, px2])

        # Core intensity = minimum / 15th percentile inside tight core disk
        iy = max(0, min(h - 1, int(round(cy))))
        ix = max(0, min(w - 1, int(round(cx))))
        core_patch = blur[max(0, iy - 3) : min(h, iy + 4), max(0, ix - 3) : min(w, ix + 4)]
        core_val = float(np.percentile(core_patch, 25)) if core_patch.size else float(blur[iy, ix])

        white_angles = (vals_best > core_val + (32.0 if relaxed else 42.0)) & (
            vals_best > (108.0 if relaxed else 118.0)
        ) & (sats_best < (95.0 if relaxed else 82.0))
        white_frac = float(np.mean(white_angles))

        if white_frac < (0.52 if relaxed else 0.75):
            continue

        median_ring = float(np.median(vals_best))
        p20_ring = float(np.percentile(vals_best, 20))
        if median_ring - core_val < (40.0 if relaxed else 55.0):
            continue
        if not relaxed and (p20_ring - core_val < 36.0):
            continue

        rx, ry = _refine_subpixel_centroid(
            blur, cx, cy, r_eq, dark_core=True, ring_level=median_ring
        )

        contrast_norm = min(1.0, (median_ring - core_val) / 125.0)
        circ_norm = min(1.0, circularity / 0.86)
        score = float(
            0.34 * contrast_norm
            + 0.30 * white_frac
            + 0.20 * circ_norm
            + 0.16 * min(1.0, solidity / 0.92)
        )

        candidates.append(
            DetectedBlob(
                x=rx,
                y=ry,
                radius_px=r_eq,
                area_px=area,
                circularity=circularity,
                solidity=solidity,
                score=min(0.995, score),
                modality="fiducial_dark",
                core_intensity=core_val,
                ring_intensity=median_ring,
            )
        )

    candidates.sort(key=lambda b: b.score, reverse=True)
    return candidates


def detect_bright_reflective_candidates(frame_bgr: np.ndarray) -> List[DetectedBlob]:
    """Detect bright retroreflective / white circular markers on darker clothing/skin."""
    h, w = frame_bgr.shape[:2]
    res_scale = max(0.5, min(2.2, min(w, h) / 1080.0))
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

    kin = max(17, int(round(23 * res_scale)) | 1)
    kout = max(41, int(round(55 * res_scale)) | 1)
    m_in = cv2.boxFilter(blur, -1, (kin, kin))
    m_out = cv2.boxFilter(blur, -1, (kout, kout))
    ring = (m_out * (kout * kout) - m_in * (kin * kin)) / float(kout * kout - kin * kin)

    diff = blur - ring
    mask = ((blur > 185.0) & (diff > 55.0) & (ring < 145.0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 60.0 * (res_scale ** 2)
    max_area = 3600.0 * (res_scale ** 2)

    out: List[DetectedBlob] = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        perim = float(cv2.arcLength(c, True))
        circ = 4.0 * math.pi * area / (perim * perim + 1e-6)
        if circ < 0.58:
            continue
        hull = cv2.convexHull(c)
        solidity = area / max(1.0, float(cv2.contourArea(hull)))
        if solidity < 0.78:
            continue
        M = cv2.moments(c)
        if M["m00"] <= 0:
            continue
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
        r_eq = math.sqrt(area / math.pi)
        iy, ix = int(round(cy)), int(round(cx))
        core_val = float(blur[max(0, min(h - 1, iy)), max(0, min(w - 1, ix))])
        ring_val = float(ring[max(0, min(h - 1, iy)), max(0, min(w - 1, ix))])
        rx, ry = _refine_subpixel_centroid(blur, cx, cy, r_eq, dark_core=False, ring_level=ring_val)
        score = min(0.98, 0.45 * min(1.0, (core_val - ring_val) / 110.0) + 0.35 * min(1.0, circ / 0.88) + 0.20 * solidity)
        out.append(
            DetectedBlob(
                x=rx,
                y=ry,
                radius_px=r_eq,
                area_px=area,
                circularity=circ,
                solidity=solidity,
                score=score,
                modality="bright_reflective",
                core_intensity=core_val,
                ring_intensity=ring_val,
            )
        )
    out.sort(key=lambda b: b.score, reverse=True)
    return out


def detect_colored_sticker_candidates(frame_bgr: np.ndarray) -> List[DetectedBlob]:
    """Detect high-saturation colored circular sticker markers (green, red, yellow, orange, pink, cyan)."""
    h, w = frame_bgr.shape[:2]
    res_scale = max(0.5, min(2.2, min(w, h) / 1080.0))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    val = cv2.GaussianBlur(hsv[:, :, 2], (5, 5), 0)

    mask = ((sat > 115) & (val > 75)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 65.0 * (res_scale ** 2)
    max_area = 3600.0 * (res_scale ** 2)

    out: List[DetectedBlob] = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        perim = float(cv2.arcLength(c, True))
        circ = 4.0 * math.pi * area / (perim * perim + 1e-6)
        if circ < 0.58:
            continue
        hull = cv2.convexHull(c)
        solidity = area / max(1.0, float(cv2.contourArea(hull)))
        if solidity < 0.78:
            continue
        M = cv2.moments(c)
        if M["m00"] <= 0:
            continue
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
        r_eq = math.sqrt(area / math.pi)

        r_p = max(r_eq + 8.0, 1.9 * r_eq)
        px = np.clip(np.round(cx + r_p * _COS_36).astype(int), 0, w - 1)
        py = np.clip(np.round(cy + r_p * _SIN_36).astype(int), 0, h - 1)
        iy, ix = max(0, min(h - 1, int(round(cy)))), max(0, min(w - 1, int(round(cx))))

        core_ab = lab[iy, ix, 1:3]
        ring_ab = np.median(lab[py, px, 1:3], axis=0)
        chroma_contrast = float(np.linalg.norm(core_ab - ring_ab))
        if chroma_contrast < 24.0:
            continue

        score = min(
            0.97,
            0.40 * min(1.0, chroma_contrast / 60.0)
            + 0.35 * min(1.0, circ / 0.88)
            + 0.25 * solidity,
        )
        out.append(
            DetectedBlob(
                x=cx,
                y=cy,
                radius_px=r_eq,
                area_px=area,
                circularity=circ,
                solidity=solidity,
                score=score,
                modality="colored_sticker",
                core_intensity=float(val[iy, ix]),
                ring_intensity=float(np.median(val[py, px])),
                hue_deg=float(hsv[iy, ix, 0]) * 2.0,
                sat_val=float(sat[iy, ix]),
            )
        )
    out.sort(key=lambda b: b.score, reverse=True)
    return out


def solve_anatomical_triplet(
    candidates: List[DetectedBlob],
    image_shape: Tuple[int, int],
) -> Optional[Tuple[Dict[str, DetectedBlob], float]]:
    """
    Find the highest-scoring anatomically valid (HIP, KNEE, ANKLE) marker triplet
    from a list of candidate physical markers in a frame.
    """
    h, w = image_shape[:2]
    if len(candidates) < 3:
        return None

    # Keep top 18 candidates to avoid combinatorial blow-up on noisy backgrounds
    pool = sorted(candidates, key=lambda c: c.score, reverse=True)[:18]
    pool.sort(key=lambda c: c.y)

    best_score = -1.0
    best_triplet: Optional[Dict[str, DetectedBlob]] = None

    n = len(pool)
    for i in range(n - 2):
        hip = pool[i]
        for j in range(i + 1, n - 1):
            knee = pool[j]
            if knee.y - hip.y < 0.10 * h:
                continue
            for k in range(j + 1, n):
                ankle = pool[k]
                if ankle.y - knee.y < 0.10 * h:
                    continue
                total_vspan = ankle.y - hip.y
                if total_vspan < 0.28 * h:
                    continue

                l_thigh = math.hypot(knee.x - hip.x, knee.y - hip.y)
                l_shank = math.hypot(ankle.x - knee.x, ankle.y - knee.y)
                if l_thigh < 0.12 * h or l_shank < 0.12 * h:
                    continue

                ratio = l_shank / l_thigh
                if ratio < 0.45 or ratio > 1.85:
                    continue

                # Included angle at knee
                v1x, v1y = hip.x - knee.x, hip.y - knee.y
                v2x, v2y = ankle.x - knee.x, ankle.y - knee.y
                cos_ang = (v1x * v2x + v1y * v2y) / max(1e-6, l_thigh * l_shank)
                cos_ang = max(-1.0, min(1.0, cos_ang))
                inc_deg = math.degrees(math.acos(cos_ang))
                flex_deg = 180.0 - inc_deg
                if flex_deg < 0.0 or flex_deg > 148.0:
                    continue

                # Size consistency across the 3 markers
                radii = [hip.radius_px, knee.radius_px, ankle.radius_px]
                r_ratio = max(radii) / max(1.0, min(radii))
                if r_ratio > 2.9:
                    continue

                size_sim = max(0.0, 1.0 - (r_ratio - 1.0) / 2.2)
                anat_sim = max(0.0, 1.0 - abs(ratio - 0.92) / 0.85)
                mean_det = (hip.score + knee.score + ankle.score) / 3.0

                # Prefer markers located away from extreme 1.5% image borders on initial frame
                margin_ok = all(
                    0.02 * w <= m.x <= 0.98 * w and 0.02 * h <= m.y <= 0.98 * h
                    for m in (hip, knee, ankle)
                )
                border_bonus = 0.05 if margin_ok else -0.08

                triplet_score = (
                    0.65 * mean_det + 0.18 * anat_sim + 0.12 * size_sim + border_bonus
                )
                if triplet_score > best_score:
                    best_score = triplet_score
                    best_triplet = {"HIP": hip, "KNEE": knee, "ANKLE": ankle}

    if best_triplet is None or best_score < 0.56:
        return None
    return best_triplet, float(min(0.99, best_score))


def auto_detect_initial_markers(
    frame_bgr: np.ndarray,
    mode: str = "auto",
) -> Tuple[Optional[Dict[str, DetectedBlob]], float, str]:
    """
    Automatically detect HIP, KNEE, and ANKLE physical markers in an initial video frame.
    Returns (markers_dict_or_None, overall_confidence, detected_modality).
    """
    shape = frame_bgr.shape[:2]
    families: List[Tuple[str, List[DetectedBlob]]] = []

    if mode in ("auto", "fiducial_dark"):
        families.append(("fiducial_dark", detect_fiducial_dark_candidates(frame_bgr, relaxed=False)))
    if mode in ("auto", "colored_sticker"):
        families.append(("colored_sticker", detect_colored_sticker_candidates(frame_bgr)))
    if mode in ("auto", "bright_reflective"):
        families.append(("bright_reflective", detect_bright_reflective_candidates(frame_bgr)))

    best_result: Optional[Dict[str, DetectedBlob]] = None
    best_conf = 0.0
    best_mod = "none"

    for mod_name, cands in families:
        solved = solve_anatomical_triplet(cands, shape)
        if solved is not None:
            triplet, conf = solved
            if conf > best_conf:
                best_result = triplet
                best_conf = conf
                best_mod = mod_name

    # Relaxed fiducial pass if strict pass fell just short
    if best_result is None and mode in ("auto", "fiducial_dark"):
        relaxed_cands = detect_fiducial_dark_candidates(frame_bgr, relaxed=True)
        solved = solve_anatomical_triplet(relaxed_cands, shape)
        if solved is not None:
            best_result, best_conf = solved
            best_mod = "fiducial_dark"

    return best_result, best_conf, best_mod
