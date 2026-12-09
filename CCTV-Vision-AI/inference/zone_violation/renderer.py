"""Frame annotation for Module D — port of `draw_frame` plus helpers."""
from __future__ import annotations

import cv2
import numpy as np

from core import config
from inference.zone_violation.zone_manager import ZONE_COLORS

PERSON_PALETTE = [
    (255, 200, 0), (0, 165, 255), (180, 0, 255), (0, 255, 127), (255, 0, 127),
    (0, 128, 255), (127, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255),
    (100, 200, 255), (255, 100, 100), (100, 255, 100), (200, 100, 255),
    (255, 200, 100), (50, 150, 255), (255, 50, 150), (150, 255, 50),
    (50, 255, 150), (150, 50, 255),
]


def person_color(tid: int) -> tuple:
    return PERSON_PALETTE[int(tid) % len(PERSON_PALETTE)]


def zone_color(name: str) -> tuple:
    return ZONE_COLORS.get(name, ZONE_COLORS["UNKNOWN"])


def draw_frame(
    frame: np.ndarray,
    tracks: list[tuple],
    violations: list[dict],
    zone_info: dict,
    pixel_zones: list[dict],
    frame_idx: int,
    fps: float,
    cooldown_frac: float = 1.0,
    smoothed_conf: float = 0.0,
    show_zones: bool = True,
    show_radii: bool = True,
) -> np.ndarray:
    """Port of the original `draw_frame`. Same visuals, same colour coding."""
    frame = frame.copy()

    if show_zones:
        for z in pixel_zones:
            zc = zone_color(z["name"])
            cv2.rectangle(frame, (z["x1"], z["y1"]), (z["x2"], z["y2"]), zc, 2)
            cv2.putText(frame, z["name"], (z["x1"] + 4, z["y1"] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, zc, 2)

    for (tid, x1, y1, x2, y2) in tracks:
        pc = person_color(tid)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        zone_r = int(((x2 - x1) / 2) * config.ZONE_SCALE)
        cv2.rectangle(frame, (x1, y1), (x2, y2), pc, 2)
        if show_radii:
            overlay = frame.copy()
            cv2.circle(overlay, (cx, cy), zone_r, pc, -1)
            cv2.addWeighted(overlay, 0.07, frame, 0.93, 0, frame)
            cv2.circle(frame, (cx, cy), zone_r, pc, 1)

        info = zone_info.get(tid, {})
        zone_name = info.get("zone", "?")
        label = f"ID:{tid} [{zone_name}]"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - lh - 8), (x1 + lw, y1), pc, -1)
        cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    for v in violations:
        vc, sc = v["victim_center"], v["suspect_center"]
        cv2.line(frame, vc, sc, (0, 0, 255), 2)
        mid = ((vc[0] + sc[0]) // 2, (vc[1] + sc[1]) // 2)
        cv2.putText(frame, f"ALERT {v['trigger']}", mid,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    cv2.putText(frame, f"Frame:{frame_idx}  proc FPS:{fps:.1f}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    legend_y = frame.shape[0] - 70
    for zname in ("ENTRY", "CENTER", "EXIT"):
        zc = zone_color(zname)
        cv2.rectangle(frame, (8, legend_y), (28, legend_y + 16), zc, -1)
        cv2.putText(frame, zname, (32, legend_y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        legend_y += 20

    if violations:
        cv2.rectangle(frame, (0, 45), (frame.shape[1], 75), (0, 0, 200), -1)
        cv2.putText(frame, f"ZONE VIOLATION DETECTED  x{len(violations)}",
                    (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return frame


def draw_scale_indicator(frame: np.ndarray, scale: float) -> np.ndarray:
    """Note in the corner when the frame has been downscaled for processing."""
    if abs(scale - 1.0) < 0.01:
        return frame
    txt = f"downscaled {scale:.2f}x"
    cv2.putText(frame, txt, (8, frame.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1)
    return frame
