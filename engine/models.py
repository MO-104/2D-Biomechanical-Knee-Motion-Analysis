"""Data models and typed schemas for the 2D Knee Motion Analysis System."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


MARKER_NAMES = ("HIP", "KNEE", "ANKLE")

MARKER_METADATA = {
    "HIP": {
        "id": 1,
        "name": "HIP",
        "anatomical_location": "Greater Trochanter",
        "segment_role": "Proximal end of femur",
        "color_hex": "#00E5FF",      # Cyan
        "color_bgr": (255, 229, 0),
    },
    "KNEE": {
        "id": 2,
        "name": "KNEE",
        "anatomical_location": "Lateral Femoral Epicondyle",
        "segment_role": "Knee joint center",
        "color_hex": "#10B981",      # Emerald / Teal-Green
        "color_bgr": (129, 185, 16),
    },
    "ANKLE": {
        "id": 3,
        "name": "ANKLE",
        "anatomical_location": "Lateral Malleolus",
        "segment_role": "Distal end of lower leg",
        "color_hex": "#F59E0B",      # Amber-Gold (high contrast on dark UI & video)
        "color_bgr": (11, 158, 245),
    },
}


@dataclass
class MarkerObservation:
    """Single-frame measurement of a physical anatomical marker."""

    name: str
    x: Optional[float]          # Pixel X coordinate (None if lost / unmeasurable)
    y: Optional[float]          # Pixel Y coordinate (None if lost / unmeasurable)
    confidence: float           # [0.0, 1.0] objective tracking confidence
    status: str                 # "TRACKED", "PARTIAL_OCCLUSION", "LOST"
    radius_px: Optional[float] = None
    detection_method: str = "none"  # "fiducial_blob", "optical_flow_fused", "template_patch", "manual_init", "lost"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "x": round(self.x, 2) if self.x is not None else None,
            "y": round(self.y, 2) if self.y is not None else None,
            "confidence": round(float(self.confidence), 4),
            "confidence_pct": round(float(self.confidence) * 100.0, 1),
            "status": self.status,
            "radius_px": round(self.radius_px, 2) if self.radius_px is not None else None,
            "detection_method": self.detection_method,
        }


@dataclass
class FrameRecord:
    """Complete frame-by-frame tracking and biomechanical measurement record."""

    frame_index: int
    timestamp_s: float
    dt_s: float
    markers: Dict[str, MarkerObservation]

    # Geometry & Raw Kinematics
    is_valid_geometry: bool = False
    is_reliable: bool = False
    phase: str = "Initial Position"
    warnings: List[str] = field(default_factory=list)

    thigh_length_px: Optional[float] = None
    shank_length_px: Optional[float] = None

    # Angles (degrees)
    included_angle_raw_deg: Optional[float] = None
    flexion_angle_raw_deg: Optional[float] = None
    included_angle_deg: Optional[float] = None
    flexion_angle_deg: Optional[float] = None

    # Time derivatives
    angular_velocity_deg_s: Optional[float] = None      # Positive = flexion, Negative = extension
    angular_acceleration_deg_s2: Optional[float] = None
    repetition_id: Optional[int] = None

    def mean_confidence(self) -> float:
        vals = [m.confidence for m in self.markers.values()]
        return float(sum(vals) / len(vals)) if vals else 0.0

    def min_confidence(self) -> float:
        vals = [m.confidence for m in self.markers.values()]
        return float(min(vals)) if vals else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": round(self.timestamp_s, 5),
            "dt_s": round(self.dt_s, 5),
            "markers": {k: v.to_dict() for k, v in self.markers.items()},
            "mean_confidence": round(self.mean_confidence(), 4),
            "mean_confidence_pct": round(self.mean_confidence() * 100.0, 1),
            "min_confidence_pct": round(self.min_confidence() * 100.0, 1),
            "is_valid_geometry": self.is_valid_geometry,
            "is_reliable": self.is_reliable,
            "phase": self.phase,
            "warnings": list(self.warnings),
            "thigh_length_px": round(self.thigh_length_px, 2) if self.thigh_length_px is not None else None,
            "shank_length_px": round(self.shank_length_px, 2) if self.shank_length_px is not None else None,
            "included_angle_raw_deg": round(self.included_angle_raw_deg, 2) if self.included_angle_raw_deg is not None else None,
            "flexion_angle_raw_deg": round(self.flexion_angle_raw_deg, 2) if self.flexion_angle_raw_deg is not None else None,
            "included_angle_deg": round(self.included_angle_deg, 2) if self.included_angle_deg is not None else None,
            "flexion_angle_deg": round(self.flexion_angle_deg, 2) if self.flexion_angle_deg is not None else None,
            "angular_velocity_deg_s": round(self.angular_velocity_deg_s, 2) if self.angular_velocity_deg_s is not None else None,
            "angular_acceleration_deg_s2": round(self.angular_acceleration_deg_s2, 2) if self.angular_acceleration_deg_s2 is not None else None,
            "repetition_id": self.repetition_id,
        }


@dataclass
class RepetitionRecord:
    """Single completed knee flexion-extension movement cycle."""

    rep_number: int
    start_frame: int
    peak_frame: int
    end_frame: int
    start_time_s: float
    peak_time_s: float
    end_time_s: float
    duration_s: float
    flexion_duration_s: float
    extension_duration_s: float
    min_flexion_deg: float
    max_flexion_deg: float
    rom_deg: float
    peak_flexion_velocity_deg_s: float
    peak_extension_velocity_deg_s: float
    symmetry_ratio: Optional[float] = None  # flexion_duration / extension_duration

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 3)
        return d


@dataclass
class VideoMetadata:
    """Extracted native video file properties."""

    filename: str
    format_ext: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_s: float
    codec_fourcc: str
    timestamp_source: str  # "container_pts" or "nominal_fps"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "format_ext": self.format_ext,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 4),
            "total_frames": self.total_frames,
            "duration_s": round(self.duration_s, 4),
            "codec_fourcc": self.codec_fourcc,
            "timestamp_source": self.timestamp_source,
        }
