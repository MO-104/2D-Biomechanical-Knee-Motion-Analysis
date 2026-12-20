"""Biomechanical kinematics engine: exact vector angles, zero-phase filtering on contiguous
valid segments, non-uniform timestamp differentiation, ROM, and objective vs heuristic quality metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, savgol_filter, sosfiltfilt

from .models import MARKER_NAMES, FrameRecord, MarkerObservation, RepetitionRecord


MIN_SEGMENT_LENGTH_PX = 15.0
RELIABLE_CONFIDENCE_THRESHOLD = 0.65


def compute_included_and_flexion_angle(
    hip_xy: Tuple[float, float],
    knee_xy: Tuple[float, float],
    ankle_xy: Tuple[float, float],
) -> Optional[Tuple[float, float, float, float]]:
    """
    Calculate the exact 2D sagittal knee joint angle from marker coordinates.

    Vector1 = Hip -> Knee = (K_x - H_x, K_y - H_y)
    Vector2 = Ankle -> Knee = (K_x - A_x, K_y - A_y)
    Included Angle = arccos((Vector1 . Vector2) / (|Vector1| * |Vector2|)) in degrees.
    Knee Flexion = 180.0 - Included Angle (0 deg = full extension, 90 deg = 90 deg flexion).

    Returns (included_deg, flexion_deg, thigh_len_px, shank_len_px) or None if geometry is invalid.
    """
    hx, hy = hip_xy
    kx, ky = knee_xy
    ax, ay = ankle_xy

    # Vector1: Hip -> Knee; Vector2: Ankle -> Knee
    v1x, v1y = kx - hx, ky - hy
    v2x, v2y = kx - ax, ky - ay

    len1 = math.hypot(v1x, v1y)
    len2 = math.hypot(v2x, v2y)

    if len1 < MIN_SEGMENT_LENGTH_PX or len2 < MIN_SEGMENT_LENGTH_PX:
        return None

    dot = v1x * v2x + v1y * v2y
    cos_theta = dot / (len1 * len2)
    cos_theta = max(-1.0, min(1.0, cos_theta))

    included_deg = math.degrees(math.acos(cos_theta))
    flexion_deg = 180.0 - included_deg
    return included_deg, flexion_deg, len1, len2


def _find_contiguous_valid_runs(valid_mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of [start, end_exclusive) index ranges where valid_mask is True."""
    runs: List[Tuple[int, int]] = []
    n = len(valid_mask)
    i = 0
    while i < n:
        if valid_mask[i]:
            j = i + 1
            while j < n and valid_mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _smooth_contiguous_angle_segment(
    angles: np.ndarray,
    timestamps: np.ndarray,
    cutoff_hz: float = 6.0,
) -> np.ndarray:
    """
    Apply zero-phase biomechanical low-pass smoothing to a contiguous valid angle sequence
    without inventing values across missing data gaps.
    Uses 4th-order dual-pass Butterworth (sosfiltfilt) at cutoff_hz (~6 Hz standard for
    human lower-limb kinematics) when segment length permits, else Savitzky-Golay.
    """
    n = len(angles)
    if n < 5:
        return angles.copy()

    dt_med = float(np.median(np.diff(timestamps)))
    fs = 1.0 / dt_med if dt_med > 1e-5 else 30.0
    nyq = 0.5 * fs

    # Use zero-phase Butterworth filter when sampling rate exceeds 2.5x cutoff and segment >= 18 frames
    if nyq > cutoff_hz * 1.35 and n >= 18:
        sos = butter(2, cutoff_hz / nyq, btype="low", output="sos")
        padlen = min(n - 2, max(6, int(round(fs * 0.18))))
        try:
            return sosfiltfilt(sos, angles, padlen=padlen)
        except ValueError:
            pass

    # Fallback: adaptive Savitzky-Golay polynomial filter
    win = max(5, int(round(fs * 0.15)) | 1)
    if win >= n:
        win = (n - 1) if (n % 2 == 0) else n
    if win < 5:
        return angles.copy()
    poly = min(3, win - 2)
    return savgol_filter(angles, window_length=win, polyorder=poly, mode="interp")


def _differentiate_nonuniform(values: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """
    Compute d(values)/dt using actual per-frame timestamps (2nd-order non-uniform differences),
    guarding against zero or near-zero dt.
    """
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    # Ensure strictly positive monotonic timestamps for gradient stability
    safe_t = timestamps.astype(np.float64).copy()
    for i in range(1, n):
        if safe_t[i] <= safe_t[i - 1] + 1e-6:
            safe_t[i] = safe_t[i - 1] + 1e-4

    return np.gradient(values.astype(np.float64), safe_t)


def compute_frame_kinematics(
    observations_per_frame: List[Dict[str, MarkerObservation]],
    timestamps_s: List[float],
    reference_thigh_px: Optional[float] = None,
    reference_shank_px: Optional[float] = None,
    cutoff_hz: float = 6.0,
) -> List[FrameRecord]:
    """
    Build FrameRecord objects for every frame with exact raw angles, smoothed angles,
    signed angular velocity (deg/s), angular acceleration (deg/s^2), and reliability flags.
    Missing markers are NEVER replaced with invented coordinates.
    """
    n_frames = len(observations_per_frame)
    records: List[FrameRecord] = []

    raw_flex = np.full(n_frames, np.nan, dtype=np.float64)
    raw_inc = np.full(n_frames, np.nan, dtype=np.float64)

    for idx in range(n_frames):
        t_curr = float(timestamps_s[idx])
        dt = (t_curr - float(timestamps_s[idx - 1])) if idx > 0 else (
            (float(timestamps_s[1]) - t_curr) if n_frames > 1 else 0.0
        )
        obs_map = observations_per_frame[idx]
        warnings: List[str] = []

        # Check lost or partially occluded markers
        lost_markers = [m for m in MARKER_NAMES if obs_map[m].status == "LOST" or obs_map[m].x is None]
        partial_markers = [m for m in MARKER_NAMES if obs_map[m].status == "PARTIAL_OCCLUSION"]

        if lost_markers:
            warnings.append(f"Marker lost/occluded: {', '.join(lost_markers)}")
        if partial_markers:
            warnings.append(f"Partial occlusion / reduced visibility: {', '.join(partial_markers)}")

        rec = FrameRecord(
            frame_index=idx,
            timestamp_s=t_curr,
            dt_s=max(0.0, dt),
            markers=obs_map,
            warnings=warnings,
        )

        if not lost_markers:
            hip = obs_map["HIP"]
            knee = obs_map["KNEE"]
            ankle = obs_map["ANKLE"]
            geom = compute_included_and_flexion_angle(
                (float(hip.x), float(hip.y)),
                (float(knee.x), float(knee.y)),
                (float(ankle.x), float(ankle.y)),
            )
            if geom is None:
                rec.warnings.append("Invalid marker geometry (collinear/degenerate segment length)")
            else:
                inc_deg, flex_deg, l_thigh, l_shank = geom
                # Sanity check against extreme impossible anatomical jump
                geom_plausible = True
                if reference_thigh_px and reference_thigh_px > 0:
                    if not (0.45 * reference_thigh_px <= l_thigh <= 1.50 * reference_thigh_px):
                        geom_plausible = False
                        rec.warnings.append("Unreliable thigh segment foreshortening/distortion")
                if reference_shank_px and reference_shank_px > 0:
                    if not (0.45 * reference_shank_px <= l_shank <= 1.50 * reference_shank_px):
                        geom_plausible = False
                        rec.warnings.append("Unreliable shank segment foreshortening/distortion")

                rec.thigh_length_px = l_thigh
                rec.shank_length_px = l_shank

                if geom_plausible:
                    rec.is_valid_geometry = True
                    rec.included_angle_raw_deg = inc_deg
                    rec.flexion_angle_raw_deg = flex_deg
                    raw_inc[idx] = inc_deg
                    raw_flex[idx] = flex_deg
                    rec.is_reliable = (
                        not partial_markers
                        and rec.min_confidence() >= RELIABLE_CONFIDENCE_THRESHOLD
                    )

        records.append(rec)

    # Smooth contiguous valid angle runs and differentiate wrt actual timestamps
    valid_mask = ~np.isnan(raw_flex)
    ts_arr = np.array(timestamps_s, dtype=np.float64)
    runs = _find_contiguous_valid_runs(valid_mask)

    for start, end in runs:
        seg_flex_raw = raw_flex[start:end]
        seg_ts = ts_arr[start:end]
        seg_flex_smooth = _smooth_contiguous_angle_segment(seg_flex_raw, seg_ts, cutoff_hz=cutoff_hz)
        seg_flex_smooth = np.clip(seg_flex_smooth, 0.0, 180.0)
        seg_inc_smooth = 180.0 - seg_flex_smooth

        # First derivative: Angular Velocity (deg/s) — positive = flexion, negative = extension
        seg_vel = _differentiate_nonuniform(seg_flex_smooth, seg_ts)
        # Light derivative stabilization before second derivative so finite-diff boundary spikes don't distort acceleration
        if len(seg_vel) >= 7:
            seg_vel_for_acc = _smooth_contiguous_angle_segment(seg_vel, seg_ts, cutoff_hz=cutoff_hz * 1.15)
        else:
            seg_vel_for_acc = seg_vel
        seg_acc = _differentiate_nonuniform(seg_vel_for_acc, seg_ts)

        for offset, f_idx in enumerate(range(start, end)):
            records[f_idx].flexion_angle_deg = float(seg_flex_smooth[offset])
            records[f_idx].included_angle_deg = float(seg_inc_smooth[offset])
            if end - start >= 2:
                records[f_idx].angular_velocity_deg_s = float(seg_vel[offset])
            if end - start >= 3:
                records[f_idx].angular_acceleration_deg_s2 = float(seg_acc[offset])

    return records


def _compute_sparc_smoothness(vel: np.ndarray, fs: float) -> Optional[float]:
    """
    Compute Spectral Arc Length (SPARC, Balasubramanian et al., 2015) on speed profile |omega(t)|.
    More negative values = jerkier movement; closer to -1.5..-2.5 = smooth physiological motion.
    """
    if len(vel) < 12 or fs <= 1.0:
        return None
    speed = np.abs(vel)
    peak = float(np.max(speed))
    if peak < 1e-3:
        return None
    nfft = int(2 ** (math.ceil(math.log2(len(speed))) + 2))
    spec = np.abs(np.fft.rfft(speed, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    if spec[0] <= 1e-9:
        return None
    norm_spec = spec / float(spec[0])

    # Frequency cutoff up to 10 Hz where normalized spectrum stays above amplitude threshold 0.05
    fc_max = min(10.0, 0.5 * fs)
    mask_f = freqs <= fc_max
    freqs_sub = freqs[mask_f]
    spec_sub = norm_spec[mask_f]
    above = np.where(spec_sub >= 0.05)[0]
    if len(above) < 2:
        return None
    end_i = int(above[-1]) + 1
    f_sel = freqs_sub[:end_i]
    s_sel = spec_sub[:end_i]
    if len(f_sel) < 2 or f_sel[-1] <= 1e-6:
        return None

    df_norm = np.diff(f_sel) / float(f_sel[-1])
    ds = np.diff(s_sel)
    arc_len = -float(np.sum(np.sqrt(df_norm ** 2 + ds ** 2)))
    return arc_len


def summarize_biomechanics(
    records: List[FrameRecord],
    repetitions: List[RepetitionRecord],
    fps: float,
) -> Dict[str, Any]:
    """
    Compute complete summary statistics for ROM, Angular Velocity, Angular Acceleration,
    Movement Duration, and Movement Quality (explicitly separating objective metrics
    from heuristic composite quality indices).
    """
    n_total = len(records)
    valid_recs = [r for r in records if r.is_valid_geometry and r.flexion_angle_deg is not None]
    reliable_recs = [r for r in valid_recs if r.is_reliable]

    total_video_duration_s = (
        records[-1].timestamp_s - records[0].timestamp_s if n_total >= 2 else 0.0
    )

    if not valid_recs:
        return {
            "has_valid_data": False,
            "rom": {},
            "velocity": {},
            "acceleration": {},
            "duration": {"total_video_duration_s": round(total_video_duration_s, 3), "completed_cycles": 0},
            "quality": {
                "objective": {
                    "valid_frame_coverage_pct": 0.0,
                    "reliable_frame_pct": 0.0,
                    "lost_frame_count": n_total,
                },
                "heuristic": {},
            },
        }

    flex_vals = np.array([float(r.flexion_angle_deg) for r in valid_recs], dtype=np.float64)
    inc_vals = np.array([float(r.included_angle_deg) for r in valid_recs], dtype=np.float64)

    vel_recs = [r for r in valid_recs if r.angular_velocity_deg_s is not None]
    vel_vals = np.array([float(r.angular_velocity_deg_s) for r in vel_recs], dtype=np.float64)

    acc_recs = [r for r in valid_recs if r.angular_acceleration_deg_s2 is not None]
    acc_vals = np.array([float(r.angular_acceleration_deg_s2) for r in acc_recs], dtype=np.float64)

    max_idx_local = int(np.argmax(flex_vals))
    min_idx_local = int(np.argmin(flex_vals))
    max_flex = float(flex_vals[max_idx_local])
    min_flex = float(flex_vals[min_idx_local])
    rom_deg = max_flex - min_flex

    peak_rec = valid_recs[max_idx_local]
    time_to_max_flexion_s = float(peak_rec.timestamp_s - valid_recs[0].timestamp_s)

    # Active movement phase durations (using velocity threshold |omega| >= 8 deg/s)
    ACTIVE_VEL_THRESH = 8.0
    flexion_phase_s = 0.0
    extension_phase_s = 0.0
    for r in vel_recs:
        w = float(r.angular_velocity_deg_s)
        if w >= ACTIVE_VEL_THRESH:
            flexion_phase_s += r.dt_s
        elif w <= -ACTIVE_VEL_THRESH:
            extension_phase_s += r.dt_s

    active_movement_duration_s = flexion_phase_s + extension_phase_s

    # Velocity statistics (preserving sign: + flexion, - extension, plus absolute speed)
    if vel_vals.size > 0:
        max_vel = float(np.max(vel_vals))            # Peak flexion angular velocity (+ deg/s)
        min_vel = float(np.min(vel_vals))            # Peak extension angular velocity (- deg/s)
        mean_signed_vel = float(np.mean(vel_vals))   # Net signed mean angular velocity
        mean_abs_speed = float(np.mean(np.abs(vel_vals)))
        active_speeds = np.abs(vel_vals)[np.abs(vel_vals) >= ACTIVE_VEL_THRESH]
        mean_active_speed = float(np.mean(active_speeds)) if active_speeds.size > 0 else mean_abs_speed
    else:
        max_vel = min_vel = mean_signed_vel = mean_abs_speed = mean_active_speed = 0.0

    # Acceleration statistics
    if acc_vals.size > 0:
        max_acc = float(np.max(acc_vals))
        min_acc = float(np.min(acc_vals))
        mean_signed_acc = float(np.mean(acc_vals))
        mean_abs_acc = float(np.mean(np.abs(acc_vals)))
    else:
        max_acc = min_acc = mean_signed_acc = mean_abs_acc = 0.0

    # Objective Movement Quality Indicators
    sparc_val = _compute_sparc_smoothness(vel_vals, fps) if vel_vals.size >= 12 else None

    # RMS Angular Jerk (deg/s^3) across contiguous runs
    ts_valid = np.array([r.timestamp_s for r in acc_recs], dtype=np.float64)
    if acc_vals.size >= 5:
        jerk_vals = _differentiate_nonuniform(acc_vals, ts_valid)
        rms_jerk = float(np.sqrt(np.mean(jerk_vals ** 2)))
    else:
        rms_jerk = None

    # Repetition-to-repetition objective variation & symmetry
    n_reps = len(repetitions)
    if n_reps >= 2:
        rep_roms = np.array([rep.rom_deg for rep in repetitions], dtype=np.float64)
        rep_maxs = np.array([rep.max_flexion_deg for rep in repetitions], dtype=np.float64)
        rep_pvels = np.array([rep.peak_flexion_velocity_deg_s for rep in repetitions], dtype=np.float64)
        rom_sd_deg = float(np.std(rep_roms, ddof=1))
        rom_cv_pct = float((rom_sd_deg / max(1e-3, float(np.mean(rep_roms)))) * 100.0)
        vel_consistency_cv_pct = float(
            (np.std(rep_pvels, ddof=1) / max(1e-3, float(np.mean(rep_pvels)))) * 100.0
        )
        max_flex_sd_deg = float(np.std(rep_maxs, ddof=1))
    else:
        rom_sd_deg = None
        rom_cv_pct = None
        vel_consistency_cv_pct = None
        max_flex_sd_deg = None

    if n_reps >= 1:
        sym_ratios = [rep.symmetry_ratio for rep in repetitions if rep.symmetry_ratio is not None]
        mean_cycle_symmetry = float(np.mean(sym_ratios)) if sym_ratios else None
    elif extension_phase_s > 0.05:
        mean_cycle_symmetry = float(flexion_phase_s / extension_phase_s)
    else:
        mean_cycle_symmetry = None

    # Tracking stability objective measurements
    coverage_pct = (len(valid_recs) / max(1, n_total)) * 100.0
    reliable_pct = (len(reliable_recs) / max(1, n_total)) * 100.0
    mean_conf_pct = float(np.mean([r.mean_confidence() * 100.0 for r in records]))
    marker_mean_conf = {
        m: round(float(np.mean([r.markers[m].confidence * 100.0 for r in records])), 1)
        for m in MARKER_NAMES
    }

    thigh_lens = np.array([r.thigh_length_px for r in valid_recs if r.thigh_length_px is not None])
    shank_lens = np.array([r.shank_length_px for r in valid_recs if r.shank_length_px is not None])
    thigh_cv_pct = float(np.std(thigh_lens) / np.mean(thigh_lens) * 100.0) if thigh_lens.size >= 2 else 0.0
    shank_cv_pct = float(np.std(shank_lens) / np.mean(shank_lens) * 100.0) if shank_lens.size >= 2 else 0.0

    # Heuristic Quality Scores (0-100, explicitly labeled as heuristic derived indices)
    if sparc_val is not None:
        # Typical smooth single/multi-rep limb movement has SPARC around -1.6 to -3.2; jerky < -6.0
        smoothness_score = float(np.clip(100.0 - max(0.0, (-sparc_val - 1.65)) * 14.5, 10.0, 99.0))
    else:
        smoothness_score = None

    rom_consistency_score = (
        float(np.clip(100.0 - rom_cv_pct * 2.0, 0.0, 100.0)) if rom_cv_pct is not None else None
    )
    vel_consistency_score = (
        float(np.clip(100.0 - vel_consistency_cv_pct * 1.5, 0.0, 100.0))
        if vel_consistency_cv_pct is not None
        else None
    )
    tracking_stability_score = float(
        np.clip(0.45 * coverage_pct + 0.35 * mean_conf_pct + 0.20 * max(0.0, 100.0 - (thigh_cv_pct + shank_cv_pct) * 2.0), 0.0, 100.0)
    )

    return {
        "has_valid_data": True,
        "rom": {
            "max_flexion_deg": round(max_flex, 2),
            "max_flexion_frame": peak_rec.frame_index,
            "max_flexion_time_s": round(peak_rec.timestamp_s, 3),
            "min_flexion_deg": round(min_flex, 2),
            "min_flexion_frame": valid_recs[min_idx_local].frame_index,
            "total_rom_deg": round(rom_deg, 2),
            "initial_angle_deg": round(float(flex_vals[0]), 2),
            "final_angle_deg": round(float(flex_vals[-1]), 2),
            "average_angle_deg": round(float(np.mean(flex_vals)), 2),
            "min_included_angle_deg": round(float(np.min(inc_vals)), 2),
            "max_included_angle_deg": round(float(np.max(inc_vals)), 2),
        },
        "velocity": {
            "max_angular_velocity_deg_s": round(max_vel, 2),
            "min_angular_velocity_deg_s": round(min_vel, 2),
            "average_signed_velocity_deg_s": round(mean_signed_vel, 2),
            "average_angular_speed_deg_s": round(mean_abs_speed, 2),
            "average_active_speed_deg_s": round(mean_active_speed, 2),
            "peak_absolute_speed_deg_s": round(max(abs(max_vel), abs(min_vel)), 2),
        },
        "acceleration": {
            "max_angular_acceleration_deg_s2": round(max_acc, 2),
            "min_angular_acceleration_deg_s2": round(min_acc, 2),
            "average_signed_acceleration_deg_s2": round(mean_signed_acc, 2),
            "average_abs_acceleration_deg_s2": round(mean_abs_acc, 2),
        },
        "duration": {
            "total_video_duration_s": round(total_video_duration_s, 3),
            "active_movement_duration_s": round(active_movement_duration_s, 3),
            "flexion_phase_duration_s": round(flexion_phase_s, 3),
            "extension_phase_duration_s": round(extension_phase_s, 3),
            "time_to_max_flexion_s": round(time_to_max_flexion_s, 3),
            "completed_cycles": n_reps,
        },
        "quality": {
            "objective": {
                "sparc_spectral_arc_length": round(sparc_val, 3) if sparc_val is not None else None,
                "rms_angular_jerk_deg_s3": round(rms_jerk, 1) if rms_jerk is not None else None,
                "vel_peak_cv_pct": round(vel_consistency_cv_pct, 2) if vel_consistency_cv_pct is not None else None,
                "rom_sd_deg": round(rom_sd_deg, 2) if rom_sd_deg is not None else None,
                "rom_cv_pct": round(rom_cv_pct, 2) if rom_cv_pct is not None else None,
                "max_flexion_sd_deg": round(max_flex_sd_deg, 2) if max_flex_sd_deg is not None else None,
                "cycle_flex_ext_symmetry_ratio": round(mean_cycle_symmetry, 3) if mean_cycle_symmetry is not None else None,
                "valid_frame_coverage_pct": round(coverage_pct, 1),
                "reliable_frame_pct": round(reliable_pct, 1),
                "mean_tracking_confidence_pct": round(mean_conf_pct, 1),
                "marker_confidence_pct": marker_mean_conf,
                "apparent_thigh_length_cv_pct": round(thigh_cv_pct, 2),
                "apparent_shank_length_cv_pct": round(shank_cv_pct, 2),
                "lost_or_invalid_frame_count": n_total - len(valid_recs),
            },
            "heuristic": {
                "smoothness_index_0_100": round(smoothness_score, 1) if smoothness_score is not None else None,
                "rom_consistency_index_0_100": round(rom_consistency_score, 1) if rom_consistency_score is not None else None,
                "velocity_consistency_index_0_100": round(vel_consistency_score, 1) if vel_consistency_score is not None else None,
                "tracking_quality_index_0_100": round(tracking_stability_score, 1),
            },
        },
    }
