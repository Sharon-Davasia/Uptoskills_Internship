"""
ROI zone geometry — verbatim from `zone_violation_detection_cleaned.py`
(ROI_ZONES, build_pixel_zones, zone_for_point).

The zones are fixed proportional bands (ENTRY / CENTER / EXIT). They overlap on
purpose (ENTRY ends at 0.35, CENTER starts at 0.30), and `zone_for_point` returns
the *first* match in list order, so the overlap always resolves to ENTRY/MIDDLE
priority exactly as the original does. This ordering dependency is preserved and
documented rather than "cleaned up", because changing it would change behaviour.
"""
from __future__ import annotations

from core import config

ZONE_COLORS = {
    "ENTRY": (0, 200, 0),      # BGR green
    "CENTER": (255, 165, 0),   # BGR blue
    "EXIT": (0, 0, 220),       # BGR red
    "UNKNOWN": (128, 128, 128),
    "GLOBAL": (200, 200, 200),
}


def build_pixel_zones(frame_w: int, frame_h: int, roi_zones=None) -> list[dict]:
    zones = roi_zones if roi_zones is not None else config.ZONE_ROI
    return [
        {
            "name": z["name"],
            "x1": int(z["x1"] * frame_w),
            "y1": int(z["y1"] * frame_h),
            "x2": int(z["x2"] * frame_w),
            "y2": int(z["y2"] * frame_h),
        }
        for z in zones
    ]


def zone_for_point(cx: int, cy: int, pixel_zones: list[dict]) -> str:
    for z in pixel_zones:
        if z["x1"] <= cx <= z["x2"] and z["y1"] <= cy <= z["y2"]:
            return z["name"]
    return "UNKNOWN"


def overlaps() -> list[str]:
    """Describe which fixed zones overlap, for the diagnostics/UI disclosure."""
    zones = config.ZONE_ROI
    out = []
    for i, a in enumerate(zones):
        for b in zones[i + 1:]:
            if a["x1"] < b["x2"] and b["x1"] < a["x2"]:
                out.append(
                    f"{a['name']} [{a['x1']:.2f}-{a['x2']:.2f}] overlaps "
                    f"{b['name']} [{b['x1']:.2f}-{b['x2']:.2f}]; first match wins"
                )
    return out
