"""Automatic 5-phase knee movement cycle and completed repetition detector."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks

from .models import FrameRecord, RepetitionRecord


PHASE_INITIAL = "Initial Position"
PHASE_FLEXION = "Knee Flexion"
PHASE_MAX_FLEXION = "Maximum Flexion"
PHASE_EXTENSION = "Knee Extension"
PHASE_RETURN = "Return to Initial Position"


def detect_cycles_and_phases(
    records: List[FrameRecord],
    fps: float,
) -> List[RepetitionRecord]:
    """
    Automatically label every frame with one of the 5 biomechanical movement phases:
      1. Initial Position
      2. Knee Flexion
      3. Maximum Flexion
      4. Knee Extension
      5. Return to Initial Position

    And identify strictly COMPLETED repetitions (onset near baseline -> peak flexion ->
    return near baseline), excluding incomplete/cut-off movements.
    """
    n = len(records)
    if n == 0:
        return []

    for r in records:
        r.phase = PHASE_INITIAL
        r.repetition_id = None

    valid_indices = [
        i for i, r in enumerate(records) if r.is_valid_geometry and r.flexion_angle_deg is not None
    ]
    if len(valid_indices) < 6:
        return []

    ts = np.array([r.timestamp_s for r in records], dtype=np.float64)
    flex = np.array(
        [r.flexion_angle_deg if (r.is_valid_geometry and r.flexion_angle_deg is not None) else np.nan for r in records],
        dtype=np.float64,
    )
    vel = np.array(
        [r.angular_velocity_deg_s if r.angular_velocity_deg_s is not None else 0.0 for r in records],
        dtype=np.float64,
    )

    # Build a temporary curve bridging ONLY short occlusion gaps (<= 0.45s) strictly for peak/boundary search
    curve = flex.copy()
    isnan = np.isnan(curve)
    if np.any(isnan) and not np.all(isnan):
        i = 0
        while i < n:
            if isnan[i]:
                j = i + 1
                while j < n and isnan[j]:
                    j += 1
                if i > 0 and j < n and (ts[j] - ts[i - 1]) <= 0.45:
                    curve[i:j] = np.linspace(curve[i - 1], curve[j], j - i + 2)[1:-1]
                i = j
            else:
                i += 1

    valid_vals = flex[~np.isnan(flex)]
    baseline_deg = float(np.percentile(valid_vals, 15))
    global_max_deg = float(np.max(valid_vals))
    global_span = global_max_deg - baseline_deg

    if global_span < 15.0:
        # No meaningful flexion movement occurred
        return []

    eff_fps = fps if fps > 1.0 else 30.0
    min_prominence = max(15.0, 0.28 * global_span)
    min_peak_dist = max(4, int(round(0.45 * eff_fps)))

    # Replace remaining NaNs with baseline-level floor only for find_peaks index safety
    search_signal = np.where(np.isnan(curve), baseline_deg, curve)
    peak_candidates, _ = find_peaks(
        search_signal,
        prominence=min_prominence,
        distance=min_peak_dist,
    )

    if len(peak_candidates) == 0:
        return []

    def nearest_valid_index(target_idx: int, lo: int, hi: int) -> Optional[int]:
        best_i = None
        best_d = n + 1
        for idx in range(max(0, lo), min(n, hi + 1)):
            if not np.isnan(flex[idx]):
                d = abs(idx - target_idx)
                if d < best_d:
                    best_d = d
                    best_i = idx
        return best_i

    repetitions: List[RepetitionRecord] = []
    rep_counter = 0

    for k, p_raw in enumerate(peak_candidates):
        left_bound = int(peak_candidates[k - 1]) if k > 0 else 0
        right_bound = int(peak_candidates[k + 1]) if k + 1 < len(peak_candidates) else (n - 1)

        # Refine peak to true valid measured maximum near p_raw
        p_win_lo = max(left_bound, int(p_raw) - int(round(0.20 * eff_fps)))
        p_win_hi = min(right_bound, int(p_raw) + int(round(0.20 * eff_fps)))
        valid_in_peak_win = [i for i in range(p_win_lo, p_win_hi + 1) if not np.isnan(flex[i])]
        if not valid_in_peak_win:
            continue
        peak_idx = max(valid_in_peak_win, key=lambda i: flex[i])
        peak_val = float(flex[peak_idx])

        # Find pre-flexion minimum trough between left_bound and peak_idx
        pre_segment = search_signal[left_bound : peak_idx + 1]
        trough_left_raw = left_bound + int(np.argmin(pre_segment))
        trough_left_val = float(search_signal[trough_left_raw])

        # Advance from trough_left to actual movement onset (leaving resting stance)
        onset_thresh = trough_left_val + max(2.8, 0.06 * (peak_val - trough_left_val))
        onset_raw = trough_left_raw
        for idx in range(peak_idx, trough_left_raw - 1, -1):
            if search_signal[idx] <= onset_thresh and vel[idx] <= 14.0:
                onset_raw = idx
                break

        start_idx = nearest_valid_index(onset_raw, left_bound, peak_idx)
        if start_idx is None or start_idx >= peak_idx:
            continue

        # Find post-extension minimum trough between peak_idx and right_bound
        post_segment = search_signal[peak_idx : right_bound + 1]
        trough_right_raw = peak_idx + int(np.argmin(post_segment))
        trough_right_val = float(search_signal[trough_right_raw])

        # Find first point after peak where leg returns near resting baseline & decelerates
        return_thresh = trough_right_val + max(3.5, 0.07 * (peak_val - trough_right_val))
        end_raw = trough_right_raw
        for idx in range(peak_idx + 1, trough_right_raw + 1):
            if search_signal[idx] <= return_thresh and abs(vel[idx]) <= 18.0:
                end_raw = idx
                break

        end_idx = nearest_valid_index(end_raw, peak_idx, right_bound)
        if end_idx is None or end_idx <= peak_idx:
            continue

        start_val = float(flex[start_idx])
        end_val = float(flex[end_idx])
        flex_gain = peak_val - start_val
        ext_recovery = peak_val - end_val

        # Strict completeness validation:
        # 1. Must begin near baseline (not mid-flexion at video start)
        # 2. Must achieve >= 15 deg flexion excursion
        # 3. Must extend back down by at least 70% of the flexion excursion (not cut off mid-air)
        starts_near_baseline = (start_val - baseline_deg) <= max(16.0, 0.30 * (peak_val - baseline_deg))
        returns_near_baseline = (
            ext_recovery >= 0.70 * flex_gain
            and (end_val - baseline_deg) <= max(16.0, 0.30 * (peak_val - baseline_deg))
        )

        # Also reject cycles split by a long (>0.45s) unmeasured tracking outage
        cycle_valid_frames = [i for i in range(start_idx, end_idx + 1) if not np.isnan(flex[i])]
        max_gap_s = 0.0
        for g in range(1, len(cycle_valid_frames)):
            gap = ts[cycle_valid_frames[g]] - ts[cycle_valid_frames[g - 1]]
            if gap > max_gap_s:
                max_gap_s = float(gap)

        if not (starts_near_baseline and returns_near_baseline and flex_gain >= 15.0 and max_gap_s <= 0.45):
            # Incomplete movement: label partial phases visually, but DO NOT count as completed repetition!
            _assign_phases_for_span(records, start_idx, peak_idx, end_idx, rep_id=None, completed=False)
            continue

        rep_counter += 1
        cycle_vals = [float(flex[i]) for i in cycle_valid_frames]
        min_flex = float(min(cycle_vals))
        max_flex = float(max(cycle_vals))
        rom = max_flex - min_flex

        dur_s = float(ts[end_idx] - ts[start_idx])
        flex_dur_s = float(ts[peak_idx] - ts[start_idx])
        ext_dur_s = float(ts[end_idx] - ts[peak_idx])
        sym = (flex_dur_s / ext_dur_s) if ext_dur_s > 0.02 else None

        flex_vels = [float(vel[i]) for i in range(start_idx, peak_idx + 1)]
        ext_vels = [float(vel[i]) for i in range(peak_idx, end_idx + 1)]
        peak_flex_vel = max(flex_vels) if flex_vels else 0.0
        peak_ext_vel = min(ext_vels) if ext_vels else 0.0

        rep = RepetitionRecord(
            rep_number=rep_counter,
            start_frame=start_idx,
            peak_frame=peak_idx,
            end_frame=end_idx,
            start_time_s=float(ts[start_idx]),
            peak_time_s=float(ts[peak_idx]),
            end_time_s=float(ts[end_idx]),
            duration_s=dur_s,
            flexion_duration_s=flex_dur_s,
            extension_duration_s=ext_dur_s,
            min_flexion_deg=min_flex,
            max_flexion_deg=max_flex,
            rom_deg=rom,
            peak_flexion_velocity_deg_s=peak_flex_vel,
            peak_extension_velocity_deg_s=peak_ext_vel,
            symmetry_ratio=sym,
        )
        repetitions.append(rep)
        _assign_phases_for_span(records, start_idx, peak_idx, end_idx, rep_id=rep_counter, completed=True)

    return repetitions


def _assign_phases_for_span(
    records: List[FrameRecord],
    start_idx: int,
    peak_idx: int,
    end_idx: int,
    rep_id: Optional[int],
    completed: bool,
) -> None:
    """Assign exact 5-stage movement phases across a detected movement span."""
    peak_angle = records[peak_idx].flexion_angle_deg or 0.0
    apex_half_win = max(1, int(round((end_idx - start_idx) * 0.045)))
    return_win = max(2, int(round((end_idx - peak_idx) * 0.14)))

    for idx in range(start_idx, end_idx + 1):
        rec = records[idx]
        if rep_id is not None:
            rec.repetition_id = rep_id

        ang = rec.flexion_angle_deg
        near_apex = abs(idx - peak_idx) <= apex_half_win or (
            ang is not None and abs(ang - peak_angle) <= 2.2 and abs(idx - peak_idx) <= apex_half_win * 2
        )

        if idx == start_idx:
            rec.phase = PHASE_INITIAL
        elif near_apex:
            rec.phase = PHASE_MAX_FLEXION
        elif idx < peak_idx:
            rec.phase = PHASE_FLEXION
        elif completed and idx >= (end_idx - return_win):
            rec.phase = PHASE_RETURN
        else:
            rec.phase = PHASE_EXTENSION

    # Also mark immediate post-cycle settling frames as Return to Initial Position
    if completed:
        settle_end = min(len(records) - 1, end_idx + max(2, return_win))
        for idx in range(end_idx, settle_end + 1):
            if records[idx].repetition_id in (None, rep_id):
                records[idx].phase = PHASE_RETURN
