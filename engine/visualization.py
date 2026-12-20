"""Interactive Plotly graph builders for the web dashboard and static high-DPI chart renderers for PDF reporting."""

from __future__ import annotations

import io
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from .models import MARKER_METADATA, FrameRecord, RepetitionRecord


DARK_BG = "#0D131C"
PLOT_BG = "#111926"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_COLOR = "#E2E8F0"
MUTED_TEXT = "#94A3B8"
CYAN = "#00E5FF"
TEAL = "#10B981"
AMBER = "#F59E0B"
CORAL = "#FB7185"


def _base_dark_layout(title: str, x_title: str, y_title: str) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(size=13, color="#F1F5F9", family="Inter, Segoe UI, sans-serif"), x=0.02),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=TEXT_COLOR, size=11, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=54, r=20, t=42, b=44),
        hovermode="closest",
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=11, color=MUTED_TEXT)),
            gridcolor=GRID_COLOR,
            zerolinecolor="rgba(148, 163, 184, 0.25)",
            tickfont=dict(size=10, color=MUTED_TEXT),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=11, color=MUTED_TEXT)),
            gridcolor=GRID_COLOR,
            zerolinecolor="rgba(148, 163, 184, 0.30)",
            tickfont=dict(size=10, color=MUTED_TEXT),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=10, color=TEXT_COLOR),
            bgcolor="rgba(0,0,0,0)",
        ),
    )


def build_plotly_dashboard_figures(
    records: List[FrameRecord],
    repetitions: List[RepetitionRecord],
) -> Dict[str, Any]:
    """
    Build all 5 interactive Plotly graph specifications (JSON-serializable dicts)
    with frame_index embedded in customdata so clicking any point jumps the video.
    """
    ts = [r.timestamp_s for r in records]
    frames = [r.frame_index for r in records]
    cdata = [[r.frame_index, round(r.timestamp_s, 4), r.phase] for r in records]

    flex_smooth = [r.flexion_angle_deg for r in records]
    flex_raw = [r.flexion_angle_raw_deg for r in records]
    vel = [r.angular_velocity_deg_s for r in records]
    acc = [r.angular_acceleration_deg_s2 for r in records]

    # 1. Graph 1: Knee Flexion Angle vs Time
    fig_angle = go.Figure()
    fig_angle.add_trace(
        go.Scatter(
            x=ts,
            y=flex_raw,
            mode="lines",
            name="Raw Angle",
            line=dict(color="rgba(0, 229, 255, 0.30)", width=1.2, dash="dot"),
            customdata=cdata,
            connectgaps=False,
            hovertemplate="Frame %{customdata[0]} | %{x:.3f}s<br>Raw Flexion: %{y:.2f}°<extra></extra>",
        )
    )
    fig_angle.add_trace(
        go.Scatter(
            x=ts,
            y=flex_smooth,
            mode="lines+markers",
            name="Knee Flexion (°)",
            line=dict(color=CYAN, width=2.4),
            marker=dict(size=4, color=CYAN, opacity=0.0),
            customdata=cdata,
            connectgaps=False,
            hovertemplate=(
                "<b>Frame %{customdata[0]}</b> (%{x:.3f} s)<br>"
                "Knee Flexion: <b>%{y:.2f}°</b><br>"
                "Phase: %{customdata[2]}<extra></extra>"
            ),
        )
    )

    # Highlight repetition spans and peak markers
    for rep in repetitions:
        fig_angle.add_vrect(
            x0=rep.start_time_s,
            x1=rep.end_time_s,
            fillcolor="rgba(16, 185, 129, 0.08)",
            line_width=1,
            line_dash="dot",
            line_color="rgba(16, 185, 129, 0.35)",
            annotation_text=f"Rep {rep.rep_number}",
            annotation_position="top left",
            annotation_font=dict(size=10, color=TEAL),
        )

    if repetitions:
        fig_angle.add_trace(
            go.Scatter(
                x=[rep.peak_time_s for rep in repetitions],
                y=[rep.max_flexion_deg for rep in repetitions],
                mode="markers+text",
                name="Peak Flexion",
                text=[f"R{rep.rep_number}: {rep.max_flexion_deg:.1f}°" for rep in repetitions],
                textposition="top center",
                textfont=dict(size=10, color=AMBER),
                marker=dict(size=9, color=AMBER, symbol="diamond", line=dict(width=1.5, color="#0D131C")),
                customdata=[[rep.peak_frame, round(rep.peak_time_s, 4), "Maximum Flexion"] for rep in repetitions],
                hovertemplate="<b>Rep Peak (Frame %{customdata[0]})</b><br>Time: %{x:.3f} s<br>Max Flexion: %{y:.2f}°<extra></extra>",
            )
        )

    fig_angle.update_layout(**_base_dark_layout("Graph 1 — Knee Flexion Angle vs Time", "Time (s)", "Knee Flexion Angle (°)"))

    # 2. Graph 2: Angular Velocity vs Time
    fig_vel = go.Figure()
    fig_vel.add_hline(y=0.0, line_dash="dash", line_color="rgba(226, 232, 240, 0.30)", line_width=1)
    fig_vel.add_trace(
        go.Scatter(
            x=ts,
            y=vel,
            mode="lines+markers",
            name="Angular Velocity (°/s)",
            line=dict(color=TEAL, width=2.1),
            marker=dict(size=4, color=TEAL, opacity=0.0),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.10)",
            customdata=cdata,
            connectgaps=False,
            hovertemplate=(
                "<b>Frame %{customdata[0]}</b> (%{x:.3f} s)<br>"
                "Angular Velocity: <b>%{y:+.2f} °/s</b> (+Flex / -Ext)<extra></extra>"
            ),
        )
    )
    fig_vel.update_layout(**_base_dark_layout("Graph 2 — Knee Angular Velocity vs Time", "Time (s)", "Angular Velocity (°/s)"))

    # 3. Graph 3: Angular Acceleration vs Time
    fig_acc = go.Figure()
    fig_acc.add_hline(y=0.0, line_dash="dash", line_color="rgba(226, 232, 240, 0.30)", line_width=1)
    fig_acc.add_trace(
        go.Scatter(
            x=ts,
            y=acc,
            mode="lines+markers",
            name="Angular Acceleration (°/s²)",
            line=dict(color=CORAL, width=1.9),
            marker=dict(size=4, color=CORAL, opacity=0.0),
            customdata=cdata,
            connectgaps=False,
            hovertemplate=(
                "<b>Frame %{customdata[0]}</b> (%{x:.3f} s)<br>"
                "Angular Acceleration: <b>%{y:+.1f} °/s²</b><extra></extra>"
            ),
        )
    )
    fig_acc.update_layout(**_base_dark_layout("Graph 3 — Knee Angular Acceleration vs Time", "Time (s)", "Angular Acceleration (°/s²)"))

    # 4. Graph 4: 2D Spatial Marker Trajectory (Hip, Knee, Ankle)
    fig_traj = go.Figure()
    for m_name in ("HIP", "KNEE", "ANKLE"):
        xs = [r.markers[m_name].x for r in records]
        ys = [r.markers[m_name].y for r in records]
        m_color = MARKER_METADATA[m_name]["color_hex"]
        fig_traj.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"{m_name} Path",
                line=dict(color=m_color, width=2.0),
                marker=dict(size=4, color=m_color, opacity=0.65),
                customdata=cdata,
                connectgaps=False,
                hovertemplate=(
                    f"<b>{m_name}</b> — Frame %{{customdata[0]}} (%{{customdata[1]:.3f}} s)<br>"
                    "X: %{x:.1f} px | Y: %{y:.1f} px<extra></extra>"
                ),
            )
        )
    traj_layout = _base_dark_layout("Graph 4 — 2D Sagittal Marker Trajectories", "X Coordinate (px)", "Y Coordinate (px)")
    traj_layout["yaxis"]["autorange"] = "reversed"
    traj_layout["yaxis"]["scaleanchor"] = "x"
    traj_layout["yaxis"]["scaleratio"] = 1.0
    fig_traj.update_layout(**traj_layout)

    # 5. Graph 5: Repetition Analysis (Max Flexion & ROM across Repetitions)
    fig_rep = go.Figure()
    if repetitions:
        rep_labels = [f"Rep {r.rep_number}" for r in repetitions]
        rep_cdata = [[r.peak_frame, round(r.peak_time_s, 4), f"Rep {r.rep_number} Peak"] for r in repetitions]
        fig_rep.add_trace(
            go.Bar(
                x=rep_labels,
                y=[r.max_flexion_deg for r in repetitions],
                name="Max Flexion (°)",
                marker_color=CYAN,
                text=[f"{r.max_flexion_deg:.1f}°" for r in repetitions],
                textposition="outside",
                customdata=rep_cdata,
                hovertemplate="<b>%{x}</b> (Jump to Peak Frame %{customdata[0]})<br>Max Flexion: %{y:.2f}°<extra></extra>",
            )
        )
        fig_rep.add_trace(
            go.Bar(
                x=rep_labels,
                y=[r.rom_deg for r in repetitions],
                name="Total ROM (°)",
                marker_color=TEAL,
                text=[f"{r.rom_deg:.1f}°" for r in repetitions],
                textposition="outside",
                customdata=rep_cdata,
                hovertemplate="<b>%{x}</b> (Jump to Peak Frame %{customdata[0]})<br>ROM: %{y:.2f}°<extra></extra>",
            )
        )
        fig_rep.add_trace(
            go.Bar(
                x=rep_labels,
                y=[r.min_flexion_deg for r in repetitions],
                name="Min Flexion (°)",
                marker_color=AMBER,
                text=[f"{r.min_flexion_deg:.1f}°" for r in repetitions],
                textposition="outside",
                customdata=[[r.start_frame, round(r.start_time_s, 4), f"Rep {r.rep_number} Start"] for r in repetitions],
                hovertemplate="<b>%{x}</b> (Jump to Start Frame %{customdata[0]})<br>Min Flexion: %{y:.2f}°<extra></extra>",
            )
        )
    else:
        fig_rep.add_annotation(
            text="No completed flexion-extension repetitions detected",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=MUTED_TEXT),
        )

    rep_layout = _base_dark_layout("Graph 5 — Repetition Analysis (Max Flexion & ROM)", "Completed Repetition", "Angle (°)")
    rep_layout["barmode"] = "group"
    if repetitions:
        max_bar = max(max(r.max_flexion_deg, r.rom_deg) for r in repetitions)
        rep_layout["yaxis"]["range"] = [0, max_bar * 1.22]
    fig_rep.update_layout(**rep_layout)

    return {
        "angle": fig_angle.to_plotly_json(),
        "velocity": fig_vel.to_plotly_json(),
        "acceleration": fig_acc.to_plotly_json(),
        "trajectory": fig_traj.to_plotly_json(),
        "repetitions": fig_rep.to_plotly_json(),
    }


def render_pdf_report_charts(
    records: List[FrameRecord],
    repetitions: List[RepetitionRecord],
) -> Dict[str, bytes]:
    """Render clean high-DPI PNG chart bytes for inclusion in the ReportLab PDF report."""
    ts = np.array([r.timestamp_s for r in records], dtype=float)
    flex = np.array([r.flexion_angle_deg if r.flexion_angle_deg is not None else np.nan for r in records], dtype=float)
    vel = np.array([r.angular_velocity_deg_s if r.angular_velocity_deg_s is not None else np.nan for r in records], dtype=float)
    acc = np.array([r.angular_acceleration_deg_s2 if r.angular_acceleration_deg_s2 is not None else np.nan for r in records], dtype=float)

    out_pngs: Dict[str, bytes] = {}

    # Figure A: 3-panel Kinematics Time-Series (Flexion Angle, Velocity, Acceleration)
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 6.2), sharex=True, dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    axes[0].plot(ts, flex, color="#0284C7", linewidth=1.8, label="Knee Flexion (°)")
    for rep in repetitions:
        axes[0].axvspan(rep.start_time_s, rep.end_time_s, color="#10B981", alpha=0.10)
        axes[0].scatter([rep.peak_time_s], [rep.max_flexion_deg], color="#D97706", zorder=5, s=26)
        axes[0].annotate(
            f"R{rep.rep_number}: {rep.max_flexion_deg:.1f}°",
            (rep.peak_time_s, rep.max_flexion_deg),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=7.5,
            color="#B45309",
            fontweight="bold",
        )
    axes[0].set_ylabel("Flexion (°)", fontsize=8.5, fontweight="bold")
    axes[0].set_title("Sagittal Knee Kinematics vs. Time", fontsize=10, fontweight="bold", loc="left")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].axhline(0, color="#64748B", linestyle="--", linewidth=0.9)
    axes[1].plot(ts, vel, color="#0D9488", linewidth=1.5)
    axes[1].set_ylabel("Angular Vel (°/s)", fontsize=8.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    axes[2].axhline(0, color="#64748B", linestyle="--", linewidth=0.9)
    axes[2].plot(ts, acc, color="#E11D48", linewidth=1.3)
    axes[2].set_ylabel("Angular Acc (°/s²)", fontsize=8.5, fontweight="bold")
    axes[2].set_xlabel("Time (seconds)", fontsize=8.5, fontweight="bold")
    axes[2].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    buf1 = io.BytesIO()
    fig.savefig(buf1, format="png", dpi=180)
    plt.close(fig)
    out_pngs["kinematics_timeseries"] = buf1.getvalue()

    # Figure B: Side-by-side 2D Marker Trajectories + Repetition Comparison
    fig2, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(7.4, 3.1), dpi=180)
    fig2.patch.set_facecolor("#FFFFFF")

    colors_mpl = {"HIP": "#0284C7", "KNEE": "#059669", "ANKLE": "#D97706"}
    for m_name in ("HIP", "KNEE", "ANKLE"):
        xs = [r.markers[m_name].x if r.markers[m_name].x is not None else np.nan for r in records]
        ys = [r.markers[m_name].y if r.markers[m_name].y is not None else np.nan for r in records]
        ax_t.plot(xs, ys, label=m_name, color=colors_mpl[m_name], linewidth=1.5)
    ax_t.invert_yaxis()
    ax_t.set_aspect("equal", adjustable="datalim")
    ax_t.set_title("2D Marker Trajectories (px)", fontsize=9.5, fontweight="bold")
    ax_t.set_xlabel("X (px)", fontsize=8)
    ax_t.set_ylabel("Y (px)", fontsize=8)
    ax_t.legend(fontsize=7.5, loc="best")
    ax_t.grid(True, linestyle="--", alpha=0.35)

    if repetitions:
        x_idx = np.arange(len(repetitions))
        w_bar = 0.34
        maxs = [r.max_flexion_deg for r in repetitions]
        roms = [r.rom_deg for r in repetitions]
        ax_r.bar(x_idx - w_bar / 2, maxs, width=w_bar, color="#0284C7", label="Max Flexion (°)")
        ax_r.bar(x_idx + w_bar / 2, roms, width=w_bar, color="#10B981", label="ROM (°)")
        ax_r.set_xticks(x_idx)
        ax_r.set_xticklabels([f"Rep {r.rep_number}" for r in repetitions], fontsize=8)
        ax_r.set_ylabel("Degrees (°)", fontsize=8)
        ax_r.legend(fontsize=7.5)
    else:
        ax_r.text(0.5, 0.5, "No completed cycles", ha="center", va="center", fontsize=8.5, color="#64748B")
    ax_r.set_title("Repetition ROM & Peak Flexion", fontsize=9.5, fontweight="bold")
    ax_r.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=180)
    plt.close(fig2)
    out_pngs["trajectory_and_reps"] = buf2.getvalue()

    return out_pngs
