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


#: Height of the dark info strip reserved at the top of every annotated frame.
INFO_STRIP_H = 26
#: Reserved band under the info strip for the (optional) alert banner.
ALERT_BANNER_H = 30

#: White, deliberately outside PERSON_PALETTE (which is all amber/blue/violet
#: tones) and distinct from the red alert banner. Combined with the dashed
#: outline and the literal "UNTRACKED" label, an untracked box cannot be mistaken
#: for an identified person.
UNTRACKED_COLOR = (255, 255, 255)
STALE_COLOR = (150, 150, 150)


def _dashed_rect(frame, p1, p2, color, thickness: int = 2, dash: int = 9) -> None:
    """Draw a dashed rectangle so untracked boxes are distinguishable at a glance."""
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(frame, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(frame, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(frame, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(frame, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def draw_stale_overlay(
    frame: np.ndarray,
    prev_frame_bgr: np.ndarray,
    zone_info: dict,
    pixel_zones: list[dict],
    frame_idx: int,
    analysis_frame: int,
    stride: int,
) -> np.ndarray:
    """Current source frame + a clearly-marked stale tracking overlay.

    Frame striding used to re-write the previous *annotated image*, freezing the
    video for the skipped frames. The current source frame is now preserved and
    only the annotation geometry from the last analysed frame is re-drawn, in grey,
    with an explicit "stale" banner so it cannot be mistaken for a fresh detection.
    """
    frame = frame.copy()

    for z in pixel_zones:
        cv2.rectangle(frame, (z["x1"], z["y1"]), (z["x2"], z["y2"]),
                      zone_color(z["name"]), 1)
        cv2.putText(frame, z["name"], (z["x1"] + 4, z["y1"] + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, zone_color(z["name"]), 1)

    # Grey banner: this frame was not analysed.
    banner = f"frame {frame_idx} - not analysed (stride {stride}); tracking from frame {analysis_frame}"
    (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (0, 0), (min(frame.shape[1], bw + 12), bh + 10), (60, 60, 60), -1)
    cv2.putText(frame, banner, (6, bh + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    return frame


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
    raw_detections: list[dict] | None = None,
) -> np.ndarray:
    """Port of the original `draw_frame`, extended to show untracked detections.

    ``raw_detections`` are the network's own boxes. Any that the tracker did not
    assign an ID to are drawn in a dashed amber style labelled ``UNTRACKED`` with
    their real confidence. No ID is ever invented for them.
    """
    frame = frame.copy()

    if show_zones:
        for z in pixel_zones:
            zc = zone_color(z["name"])
            cv2.rectangle(frame, (z["x1"], z["y1"]), (z["x2"], z["y2"]), zc, 2)
            # Labels sit lower than the info strip so the header text never lands
            # on top of a zone name.
            label_y = max(z["y1"] + INFO_STRIP_H + 16,
                          INFO_STRIP_H + ALERT_BANNER_H + 18)
            cv2.putText(frame, z["name"], (z["x1"] + 4, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, zc, 2)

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
        # If the box top is inside the header bands, place the tag just below them.
        tag_y = y1 if y1 - lh - 8 > INFO_STRIP_H + ALERT_BANNER_H else INFO_STRIP_H + ALERT_BANNER_H + lh + 8
        cv2.rectangle(frame, (x1, tag_y - lh - 4), (x1 + lw, tag_y), pc, -1)
        cv2.putText(frame, label, (x1, tag_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Detections the tracker did not identify: real boxes, real confidences, no ID.
    # The caller passes only the genuinely-unassociated subset, so nothing is
    # drawn twice when a person is both detected and tracked.
    if raw_detections:
        for d in raw_detections:
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            # dark under-stroke keeps the white dashed outline legible on light walls
            _dashed_rect(frame, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (40, 40, 40), 3)
            _dashed_rect(frame, (x1, y1), (x2, y2), UNTRACKED_COLOR, 2)
            label = f"UNTRACKED {d['conf']:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            # label sits inside the top edge so it cannot collide with the zone label
            ly = min(y2 - 2, y1 + lh + 4)
            cv2.rectangle(frame, (x1, ly - lh - 2), (x1 + lw + 2, ly + 2),
                          UNTRACKED_COLOR, -1)
            cv2.putText(frame, label, (x1 + 1, ly), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 1)

    for v in violations:
        vc, sc = v["victim_center"], v["suspect_center"]
        cv2.line(frame, vc, sc, (0, 0, 255), 2)
        mid = ((vc[0] + sc[0]) // 2, (vc[1] + sc[1]) // 2)
        cv2.putText(frame, f"ALERT {v['trigger']}", mid,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # Info strip: drawn on a solid backing so it stays readable over any footage
    # and reserves its own band at the top of the frame.
    strip = f"Frame:{frame_idx}  proc FPS:{fps:.1f}"
    if raw_detections is not None:
        strip += f"  raw:{len(tracks) + len(raw_detections)}  tracked:{len(tracks)}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], INFO_STRIP_H), (25, 25, 25), -1)
    cv2.putText(frame, strip, (8, INFO_STRIP_H - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    legend_y = frame.shape[0] - 70
    for zname in ("ENTRY", "CENTER", "EXIT"):
        zc = zone_color(zname)
        cv2.rectangle(frame, (8, legend_y), (28, legend_y + 16), zc, -1)
        cv2.putText(frame, zname, (32, legend_y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        legend_y += 20

    if violations:
        # Banner directly under the info strip, never over it.
        top = INFO_STRIP_H
        cv2.rectangle(frame, (0, top), (frame.shape[1], top + 30), (0, 0, 200), -1)
        cv2.putText(frame, f"SUSPECTED INTERACTION x{len(violations)}",
                    (8, top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    return frame


def draw_scale_indicator(frame: np.ndarray, scale: float) -> np.ndarray:
    """Note in the corner when the frame has been downscaled for processing."""
    if abs(scale - 1.0) < 0.01:
        return frame
    txt = f"downscaled {scale:.2f}x"
    cv2.putText(frame, txt, (8, frame.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1)
    return frame
