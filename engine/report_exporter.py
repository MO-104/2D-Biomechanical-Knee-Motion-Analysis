"""Data export and scientific report generation: CSV, multi-sheet Excel, and ReportLab PDF."""

from __future__ import annotations

from datetime import datetime
import io
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .models import MARKER_METADATA, FrameRecord, RepetitionRecord, VideoMetadata
from .visualization import render_pdf_report_charts


def records_to_dataframe(records: List[FrameRecord]) -> pd.DataFrame:
    """Convert frame-by-frame measurement records into a structured Pandas DataFrame."""
    rows = []
    for r in records:
        hip = r.markers["HIP"]
        knee = r.markers["KNEE"]
        ankle = r.markers["ANKLE"]
        rows.append(
            {
                "frame_number": r.frame_index,
                "timestamp_s": round(r.timestamp_s, 5),
                "dt_s": round(r.dt_s, 5),
                "movement_phase": r.phase,
                "repetition_id": r.repetition_id,
                "is_valid_geometry": r.is_valid_geometry,
                "is_reliable": r.is_reliable,
                "mean_confidence_pct": round(r.mean_confidence() * 100.0, 1),
                "hip_x_px": round(hip.x, 2) if hip.x is not None else None,
                "hip_y_px": round(hip.y, 2) if hip.y is not None else None,
                "hip_confidence_pct": round(hip.confidence * 100.0, 1),
                "hip_status": hip.status,
                "knee_x_px": round(knee.x, 2) if knee.x is not None else None,
                "knee_y_px": round(knee.y, 2) if knee.y is not None else None,
                "knee_confidence_pct": round(knee.confidence * 100.0, 1),
                "knee_status": knee.status,
                "ankle_x_px": round(ankle.x, 2) if ankle.x is not None else None,
                "ankle_y_px": round(ankle.y, 2) if ankle.y is not None else None,
                "ankle_confidence_pct": round(ankle.confidence * 100.0, 1),
                "ankle_status": ankle.status,
                "thigh_length_px": round(r.thigh_length_px, 2) if r.thigh_length_px is not None else None,
                "shank_length_px": round(r.shank_length_px, 2) if r.shank_length_px is not None else None,
                "included_angle_raw_deg": round(r.included_angle_raw_deg, 2) if r.included_angle_raw_deg is not None else None,
                "knee_flexion_raw_deg": round(r.flexion_angle_raw_deg, 2) if r.flexion_angle_raw_deg is not None else None,
                "included_angle_deg": round(r.included_angle_deg, 2) if r.included_angle_deg is not None else None,
                "knee_flexion_deg": round(r.flexion_angle_deg, 2) if r.flexion_angle_deg is not None else None,
                "angular_velocity_deg_s": round(r.angular_velocity_deg_s, 2) if r.angular_velocity_deg_s is not None else None,
                "angular_acceleration_deg_s2": round(r.angular_acceleration_deg_s2, 2) if r.angular_acceleration_deg_s2 is not None else None,
                "warnings": "; ".join(r.warnings) if r.warnings else "",
            }
        )
    return pd.DataFrame(rows)


def export_csv(records: List[FrameRecord], output_csv_path: str | Path) -> Path:
    """Export all frame-by-frame measurements to CSV without inventing missing values."""
    dst = Path(output_csv_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df = records_to_dataframe(records)
    df.to_csv(dst, index=False)
    return dst


def export_excel(
    records: List[FrameRecord],
    repetitions: List[RepetitionRecord],
    summary: Dict[str, Any],
    video_meta: VideoMetadata,
    tracking_meta: Dict[str, Any],
    output_xlsx_path: str | Path,
) -> Path:
    """Export organized, formatted multi-sheet Excel biomechanical measurement workbook."""
    dst = Path(output_xlsx_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    df_frames = records_to_dataframe(records)

    rep_rows = []
    for rep in repetitions:
        rep_rows.append(
            {
                "Rep": rep.rep_number,
                "Max Flexion (°)": round(rep.max_flexion_deg, 2),
                "Min Flexion (°)": round(rep.min_flexion_deg, 2),
                "ROM (°)": round(rep.rom_deg, 2),
                "Duration (s)": round(rep.duration_s, 3),
                "Flexion Duration (s)": round(rep.flexion_duration_s, 3),
                "Extension Duration (s)": round(rep.extension_duration_s, 3),
                "Symmetry Ratio (Flex/Ext)": round(rep.symmetry_ratio, 3) if rep.symmetry_ratio is not None else None,
                "Start Frame": rep.start_frame,
                "Peak Frame": rep.peak_frame,
                "End Frame": rep.end_frame,
                "Start Time (s)": round(rep.start_time_s, 3),
                "Peak Time (s)": round(rep.peak_time_s, 3),
                "End Time (s)": round(rep.end_time_s, 3),
                "Peak Flexion Velocity (°/s)": round(rep.peak_flexion_velocity_deg_s, 2),
                "Peak Extension Velocity (°/s)": round(rep.peak_extension_velocity_deg_s, 2),
            }
        )
    df_reps = pd.DataFrame(
        rep_rows
        if rep_rows
        else [{"Rep": "No completed cycles detected", "Max Flexion (°)": None, "Min Flexion (°)": None, "ROM (°)": None, "Duration (s)": None}]
    )

    rom = summary.get("rom", {})
    vel = summary.get("velocity", {})
    acc = summary.get("acceleration", {})
    dur = summary.get("duration", {})
    q_obj = summary.get("quality", {}).get("objective", {})
    q_heu = summary.get("quality", {}).get("heuristic", {})

    summary_rows = [
        ("VIDEO METADATA", "Filename", video_meta.filename, ""),
        ("VIDEO METADATA", "Format / Codec", f"{video_meta.format_ext} ({video_meta.codec_fourcc})", ""),
        ("VIDEO METADATA", "Resolution", f"{video_meta.width} x {video_meta.height}", "px"),
        ("VIDEO METADATA", "Native FPS", round(video_meta.fps, 4), "frames/s"),
        ("VIDEO METADATA", "Total Frames", video_meta.total_frames, "frames"),
        ("VIDEO METADATA", "Total Video Duration", round(video_meta.duration_s, 4), "s"),
        ("VIDEO METADATA", "Timestamp Source", video_meta.timestamp_source, ""),
        ("MARKER TRACKING", "Initialization Method", tracking_meta.get("initialization_method", ""), ""),
        ("MARKER TRACKING", "Detected Marker Modality", tracking_meta.get("detected_modality", ""), ""),
        ("MARKER TRACKING", "HIP Mean Confidence (Greater Trochanter)", q_obj.get("marker_confidence_pct", {}).get("HIP"), "%"),
        ("MARKER TRACKING", "KNEE Mean Confidence (Lateral Femoral Epicondyle)", q_obj.get("marker_confidence_pct", {}).get("KNEE"), "%"),
        ("MARKER TRACKING", "ANKLE Mean Confidence (Lateral Malleolus)", q_obj.get("marker_confidence_pct", {}).get("ANKLE"), "%"),
        ("RANGE OF MOTION", "Maximum Knee Flexion", rom.get("max_flexion_deg"), "°"),
        ("RANGE OF MOTION", "Minimum Knee Flexion", rom.get("min_flexion_deg"), "°"),
        ("RANGE OF MOTION", "Total Range of Motion (ROM)", rom.get("total_rom_deg"), "°"),
        ("RANGE OF MOTION", "Initial Knee Flexion Angle", rom.get("initial_angle_deg"), "°"),
        ("RANGE OF MOTION", "Final Knee Flexion Angle", rom.get("final_angle_deg"), "°"),
        ("RANGE OF MOTION", "Average Knee Flexion Angle", rom.get("average_angle_deg"), "°"),
        ("ANGULAR VELOCITY", "Maximum Flexion Angular Velocity (+)", vel.get("max_angular_velocity_deg_s"), "°/s"),
        ("ANGULAR VELOCITY", "Maximum Extension Angular Velocity (-)", vel.get("min_angular_velocity_deg_s"), "°/s"),
        ("ANGULAR VELOCITY", "Average Signed Angular Velocity", vel.get("average_signed_velocity_deg_s"), "°/s"),
        ("ANGULAR VELOCITY", "Average Angular Speed |ω|", vel.get("average_angular_speed_deg_s"), "°/s"),
        ("ANGULAR ACCELERATION", "Maximum Angular Acceleration", acc.get("max_angular_acceleration_deg_s2"), "°/s²"),
        ("ANGULAR ACCELERATION", "Minimum Angular Acceleration", acc.get("min_angular_acceleration_deg_s2"), "°/s²"),
        ("ANGULAR ACCELERATION", "Average Signed Angular Acceleration", acc.get("average_signed_acceleration_deg_s2"), "°/s²"),
        ("ANGULAR ACCELERATION", "Average Absolute Angular Acceleration |α|", acc.get("average_abs_acceleration_deg_s2"), "°/s²"),
        ("MOVEMENT DURATION", "Total Video Duration", dur.get("total_video_duration_s"), "s"),
        ("MOVEMENT DURATION", "Active Movement Duration", dur.get("active_movement_duration_s"), "s"),
        ("MOVEMENT DURATION", "Flexion Phase Duration", dur.get("flexion_phase_duration_s"), "s"),
        ("MOVEMENT DURATION", "Extension Phase Duration", dur.get("extension_phase_duration_s"), "s"),
        ("MOVEMENT DURATION", "Time to Maximum Flexion", dur.get("time_to_max_flexion_s"), "s"),
        ("MOVEMENT DURATION", "Completed Movement Cycles", dur.get("completed_cycles"), "reps"),
        ("OBJECTIVE QUALITY", "SPARC Spectral Arc Length Smoothness", q_obj.get("sparc_spectral_arc_length"), "dimensionless"),
        ("OBJECTIVE QUALITY", "RMS Angular Jerk", q_obj.get("rms_angular_jerk_deg_s3"), "°/s³"),
        ("OBJECTIVE QUALITY", "Rep-to-Rep ROM Standard Deviation", q_obj.get("rom_sd_deg"), "°"),
        ("OBJECTIVE QUALITY", "Rep-to-Rep ROM Coefficient of Variation (CV)", q_obj.get("rom_cv_pct"), "%"),
        ("OBJECTIVE QUALITY", "Peak Flexion Velocity CV", q_obj.get("vel_peak_cv_pct"), "%"),
        ("OBJECTIVE QUALITY", "Cycle Flexion/Extension Symmetry Ratio", q_obj.get("cycle_flex_ext_symmetry_ratio"), "ratio"),
        ("OBJECTIVE QUALITY", "Valid Geometry Frame Coverage", q_obj.get("valid_frame_coverage_pct"), "%"),
        ("OBJECTIVE QUALITY", "High-Reliability Frame Rate", q_obj.get("reliable_frame_pct"), "%"),
        ("HEURISTIC SCORES", "Smoothness Composite Index [Heuristic]", q_heu.get("smoothness_index_0_100"), "/ 100"),
        ("HEURISTIC SCORES", "ROM Consistency Index [Heuristic]", q_heu.get("rom_consistency_index_0_100"), "/ 100"),
        ("HEURISTIC SCORES", "Velocity Consistency Index [Heuristic]", q_heu.get("velocity_consistency_index_0_100"), "/ 100"),
        ("HEURISTIC SCORES", "Tracking Stability Index [Heuristic]", q_heu.get("tracking_quality_index_0_100"), "/ 100"),
    ]
    df_summary = pd.DataFrame(summary_rows, columns=["Category", "Parameter", "Value", "Unit"])

    with pd.ExcelWriter(dst, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Executive Summary", index=False)
        df_reps.to_excel(writer, sheet_name="Repetition Analysis", index=False)
        df_frames.to_excel(writer, sheet_name="Frame Measurements", index=False)

        header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
        header_font = Font(color="00E5FF", bold=True, size=10)
        warn_fill = PatternFill(start_color="FFF3CD", end_color="FFF3CD", fill_type="solid")
        thin_border = Border(
            bottom=Side(style="thin", color="CBD5E1"),
            top=Side(style="thin", color="CBD5E1"),
            left=Side(style="thin", color="CBD5E1"),
            right=Side(style="thin", color="CBD5E1"),
        )

        for sheet_name, ws in writer.sheets.items():
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            for col_idx, col_cells in enumerate(ws.columns, start=1):
                max_len = max(
                    (len(str(c.value)) if c.value is not None else 0 for c in col_cells[:250]),
                    default=10,
                )
                ws.column_dimensions[get_column_letter(col_idx)].width = min(44, max(12, max_len + 3))

            if sheet_name == "Frame Measurements":
                # Highlight rows with occlusion or geometry warnings
                warn_col = df_frames.columns.get_loc("warnings") + 1
                for row_idx in range(2, ws.max_row + 1):
                    w_val = ws.cell(row=row_idx, column=warn_col).value
                    if w_val:
                        for c_idx in range(1, ws.max_column + 1):
                            ws.cell(row=row_idx, column=c_idx).fill = warn_fill
            else:
                for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=ws.max_column):
                    for cell in row:
                        cell.border = thin_border

    return dst


def _fmt(val: Any, suffix: str = "", decimals: int = 2) -> str:
    if val is None:
        return "N/A (Insufficient / Occluded)"
    if isinstance(val, float):
        return f"{val:.{decimals}f}{suffix}"
    return f"{val}{suffix}"


def export_pdf_report(
    records: List[FrameRecord],
    repetitions: List[RepetitionRecord],
    summary: Dict[str, Any],
    video_meta: VideoMetadata,
    tracking_meta: Dict[str, Any],
    output_pdf_path: str | Path,
) -> Path:
    """
    Generate a comprehensive multi-page scientific PDF biomechanical analysis report
    with embedded graphs, anatomical marker specifications, equations, ROM/velocity/acceleration
    tables, repetition analysis, tracking audit, and 2D sagittal limitations disclaimer.
    """
    dst = Path(output_pdf_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(dst),
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"2D Knee Motion Analysis Report - {video_meta.filename}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BioTitle",
        parent=styles["Title"],
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#0F172A"),
        alignment=0,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "BioSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#0284C7"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "BioH2",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=14,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BioBody",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12.2,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=5,
    )
    disclaimer_style = ParagraphStyle(
        "BioWarn",
        parent=styles["Normal"],
        fontSize=8.3,
        leading=11.5,
        textColor=colors.HexColor("#7C2D12"),
        backColor=colors.HexColor("#FFF7ED"),
        borderColor=colors.HexColor("#EA580C"),
        borderWidth=0.7,
        borderPadding=7,
        spaceBefore=6,
        spaceAfter=8,
    )

    def styled_table(data: List[List[Any]], col_widths=None) -> Table:
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#38BDF8")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                    ("FONTSIZE", (0, 1), (-1, -1), 8.2),
                    ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1E293B")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        return tbl

    rom = summary.get("rom", {})
    vel = summary.get("velocity", {})
    acc = summary.get("acceleration", {})
    dur = summary.get("duration", {})
    q_obj = summary.get("quality", {}).get("objective", {})
    q_heu = summary.get("quality", {}).get("heuristic", {})

    story = []
    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph("2D Sagittal Knee Biomechanical Motion Analysis Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {gen_ts}  |  Source Video: {video_meta.filename}  |  "
            f"Optical Fiducial Marker Kinematics Engine",
            subtitle_style,
        )
    )

    # 1. Video Information
    story.append(Paragraph("1. Video Information & Acquisition Parameters", h2_style))
    vid_table_data = [
        ["Property", "Measured Value", "Property", "Measured Value"],
        ["Source Filename", video_meta.filename, "Container / Codec", f"{video_meta.format_ext} / {video_meta.codec_fourcc}"],
        ["Frame Resolution", f"{video_meta.width} x {video_meta.height} px", "Native Frame Rate", f"{video_meta.fps:.4f} FPS"],
        ["Decoded Frames", f"{video_meta.total_frames} frames", "Video Duration", f"{video_meta.duration_s:.3f} s"],
        ["Timestamp Source", video_meta.timestamp_source, "Tracking Init", f"{tracking_meta.get('initialization_method')} (Frame {tracking_meta.get('initialization_frame')})"],
    ]
    story.append(styled_table(vid_table_data, col_widths=[1.4 * inch, 2.2 * inch, 1.4 * inch, 2.1 * inch]))

    # 2. Anatomical Marker Locations & Tracking Audit
    story.append(Paragraph("2. Anatomical Marker Definitions & Tracking Audit", h2_style))
    tracked_c = tracking_meta.get("tracked_counts", {})
    partial_c = tracking_meta.get("partial_occlusion_counts", {})
    lost_c = tracking_meta.get("lost_counts", {})
    m_conf = q_obj.get("marker_confidence_pct", {})

    marker_rows = [["ID", "Marker", "Anatomical Landmark", "Segment Role", "Tracked", "Partial Occ.", "Lost", "Mean Conf."]]
    for m_name in ("HIP", "KNEE", "ANKLE"):
        meta = MARKER_METADATA[m_name]
        marker_rows.append(
            [
                f"#{meta['id']}",
                m_name,
                meta["anatomical_location"],
                meta["segment_role"],
                str(tracked_c.get(m_name, 0)),
                str(partial_c.get(m_name, 0)),
                str(lost_c.get(m_name, 0)),
                f"{m_conf.get(m_name, 0.0):.1f}%",
            ]
        )
    story.append(
        styled_table(
            marker_rows,
            col_widths=[0.4 * inch, 0.65 * inch, 1.65 * inch, 1.55 * inch, 0.65 * inch, 0.78 * inch, 0.52 * inch, 0.9 * inch],
        )
    )

    # 3. Analysis Methodology
    story.append(Paragraph("3. Biomechanical Analysis Methodology", h2_style))
    story.append(
        Paragraph(
            "<b>Vector Joint Angle Definition:</b> From planar marker centers HIP (H), KNEE (K), and ANKLE (A), "
            "segment vectors V1 = K - H (Hip to Knee) and V2 = K - A (Ankle to Knee) define the included joint angle "
            "theta_inc = arccos((V1 · V2) / (|V1| x |V2|)) in degrees, and Knee Flexion Angle theta_flex = 180° - theta_inc "
            "(where 0° denotes full anatomical knee extension and 90° denotes 90° of knee flexion). "
            "<b>Signal Processing:</b> Contiguous valid angle segments are zero-phase low-pass filtered (4th-order dual-pass "
            "Butterworth at 6.0 Hz cutoff / adaptive Savitzky-Golay) without interpolating across missing/lost marker frames. "
            "Angular velocity (omega = d(theta_flex)/dt, positive = flexion, negative = extension) and angular acceleration "
            "(alpha = d(omega)/dt) are differentiated directly with respect to actual container presentation timestamps.",
            body_style,
        )
    )

    # 4. Kinematic Summary Tables (ROM, Velocity, Acceleration, Duration)
    story.append(Paragraph("4. Range of Motion, Angular Velocity, Acceleration & Duration", h2_style))
    kin_rows = [
        ["Kinematic Metric", "Value", "Kinematic Metric", "Value"],
        ["Maximum Knee Flexion", _fmt(rom.get("max_flexion_deg"), "°"), "Max Flexion Velocity (+)", _fmt(vel.get("max_angular_velocity_deg_s"), " °/s")],
        ["Minimum Knee Flexion", _fmt(rom.get("min_flexion_deg"), "°"), "Max Extension Velocity (-)", _fmt(vel.get("min_angular_velocity_deg_s"), " °/s")],
        ["Total Range of Motion (ROM)", _fmt(rom.get("total_rom_deg"), "°"), "Average Signed Velocity", _fmt(vel.get("average_signed_velocity_deg_s"), " °/s")],
        ["Initial Knee Flexion", _fmt(rom.get("initial_angle_deg"), "°"), "Average Angular Speed |ω|", _fmt(vel.get("average_angular_speed_deg_s"), " °/s")],
        ["Final Knee Flexion", _fmt(rom.get("final_angle_deg"), "°"), "Max Angular Acceleration", _fmt(acc.get("max_angular_acceleration_deg_s2"), " °/s²", 1)],
        ["Average Knee Flexion", _fmt(rom.get("average_angle_deg"), "°"), "Min Angular Acceleration", _fmt(acc.get("min_angular_acceleration_deg_s2"), " °/s²", 1)],
        ["Included Angle Range", f"{_fmt(rom.get('min_included_angle_deg'), '°')} – {_fmt(rom.get('max_included_angle_deg'), '°')}", "Avg |Angular Acceleration|", _fmt(acc.get("average_abs_acceleration_deg_s2"), " °/s²", 1)],
        ["Flexion / Extension Phase", f"{_fmt(dur.get('flexion_phase_duration_s'), ' s', 3)} / {_fmt(dur.get('extension_phase_duration_s'), ' s', 3)}", "Time to Max Flexion / Reps", f"{_fmt(dur.get('time_to_max_flexion_s'), ' s', 3)} / {dur.get('completed_cycles', 0)} reps"],
    ]
    story.append(styled_table(kin_rows, col_widths=[1.85 * inch, 1.7 * inch, 1.85 * inch, 1.7 * inch]))

    # 5. Repetition Analysis Table
    story.append(Paragraph("5. Completed Movement Cycle (Repetition) Analysis", h2_style))
    if repetitions:
        rep_tbl_rows = [["Rep", "Max Flexion", "Min Flexion", "ROM", "Duration", "Flex / Ext Dur", "Symmetry", "Frames"]]
        for rep in repetitions:
            rep_tbl_rows.append(
                [
                    f"Rep {rep.rep_number}",
                    f"{rep.max_flexion_deg:.2f}°",
                    f"{rep.min_flexion_deg:.2f}°",
                    f"{rep.rom_deg:.2f}°",
                    f"{rep.duration_s:.3f} s",
                    f"{rep.flexion_duration_s:.2f}s / {rep.extension_duration_s:.2f}s",
                    f"{rep.symmetry_ratio:.2f}" if rep.symmetry_ratio is not None else "N/A",
                    f"{rep.start_frame}–{rep.end_frame} (pk {rep.peak_frame})",
                ]
            )
        story.append(
            styled_table(
                rep_tbl_rows,
                col_widths=[0.58 * inch, 0.88 * inch, 0.88 * inch, 0.78 * inch, 0.80 * inch, 1.15 * inch, 0.72 * inch, 1.31 * inch],
            )
        )
    else:
        story.append(Paragraph("No completed baseline-to-peak-to-baseline movement cycles were detected.", body_style))

    # Page 2: Graphs + Movement Quality + Scientific Limitations
    story.append(PageBreak())
    story.append(Paragraph("6. Kinematic Time-Series & Spatial Trajectory Visualizations", h2_style))

    charts = render_pdf_report_charts(records, repetitions)
    img1 = RLImage(io.BytesIO(charts["kinematics_timeseries"]), width=7.05 * inch, height=5.85 * inch)
    img2 = RLImage(io.BytesIO(charts["trajectory_and_reps"]), width=7.05 * inch, height=2.92 * inch)
    story.append(img1)
    story.append(Spacer(1, 6))
    story.append(img2)

    cell_p_style = ParagraphStyle(
        "BioCell",
        parent=styles["Normal"],
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#1E293B"),
    )
    raw_qual_rows = [
        ["OBJECTIVE", "SPARC Smoothness", _fmt(q_obj.get("sparc_spectral_arc_length"), "", 3), "Spectral Arc Length of |ω(t)| (closer to -1.6 is smoother)"],
        ["OBJECTIVE", "RMS Angular Jerk", _fmt(q_obj.get("rms_angular_jerk_deg_s3"), " °/s³", 1), "Root-mean-square third derivative d³θ/dt³"],
        ["OBJECTIVE", "Rep-to-Rep ROM Variation (CV)", _fmt(q_obj.get("rom_cv_pct"), "%"), f"SD = {_fmt(q_obj.get('rom_sd_deg'), '°')} across completed cycles"],
        ["OBJECTIVE", "Peak Flexion Velocity CV", _fmt(q_obj.get("vel_peak_cv_pct"), "%"), "Inter-repetition peak flexion speed variability"],
        ["OBJECTIVE", "Cycle Temporal Symmetry", _fmt(q_obj.get("cycle_flex_ext_symmetry_ratio"), "", 3), "Mean Flexion Duration / Extension Duration ratio"],
        ["OBJECTIVE", "Tracking Coverage & Reliability", f"{_fmt(q_obj.get('valid_frame_coverage_pct'), '%', 1)} valid / {_fmt(q_obj.get('reliable_frame_pct'), '%', 1)} high-conf", f"{q_obj.get('lost_or_invalid_frame_count', 0)} frames flagged lost/occluded"],
        ["HEURISTIC SCORE", "Smoothness Index (0–100)", _fmt(q_heu.get("smoothness_index_0_100"), " / 100", 1), "Non-clinical heuristic rescaling of SPARC"],
        ["HEURISTIC SCORE", "ROM Consistency Index (0–100)", _fmt(q_heu.get("rom_consistency_index_0_100"), " / 100", 1), "Heuristic score = max(0, 100 - 2 * CV_ROM)"],
        ["HEURISTIC SCORE", "Tracking Stability Index (0–100)", _fmt(q_heu.get("tracking_quality_index_0_100"), " / 100", 1), "Composite of frame coverage, confidence & segment length CV"],
    ]
    qual_rows = [["Classification", "Indicator", "Measured Value", "Interpretation / Basis"]] + [
        [Paragraph(c, cell_p_style) for c in row] for row in raw_qual_rows
    ]
    story.append(
        KeepTogether(
            [
                Paragraph("7. Movement Quality: Objective Measurements vs. Heuristic Indices", h2_style),
                styled_table(
                    qual_rows,
                    col_widths=[1.15 * inch, 1.70 * inch, 1.55 * inch, 2.70 * inch],
                ),
            ]
        )
    )

    story.append(Paragraph("8. Tracking Quality Audit & 2D Biomechanical Limitations", h2_style))
    story.append(
        Paragraph(
            "<b>SCIENTIFIC & CLINICAL LIMITATION DISCLAIMER:</b> This system performs <b>2D sagittal-plane optical analysis</b> "
            "using single-camera skin/clothing-mounted visual markers. It is <b>NOT a clinical 3D motion capture system</b> and "
            "measurements must not be presented as clinically validated diagnostic outcomes. Apparent planar joint angles and "
            f"segment lengths (observed apparent thigh length CV: {_fmt(q_obj.get('apparent_thigh_length_cv_pct'), '%')}; "
            f"apparent shank length CV: {_fmt(q_obj.get('apparent_shank_length_cv_pct'), '%')}) are estimates subject to camera "
            "optical perspective, out-of-plane hip abduction/internal rotation, anatomical marker placement offset, garment/soft-tissue "
            "artifact (STA), and transient garment occlusion at high hip flexion. Frames with lost markers are left strictly unmeasured "
            "rather than replaced with fabricated coordinates.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return dst
