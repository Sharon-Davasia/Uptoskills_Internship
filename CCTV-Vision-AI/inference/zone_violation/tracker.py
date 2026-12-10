"""
Tracking helpers — verbatim ports of `TrackInterpolator` and `PersonZoneTracker`
from `zone_violation_detection_cleaned.py`.

Both keep mutable per-video state, so a new instance MUST be created for every
video. `pipeline.run_zone_detection` does exactly that; no state is reused
across independent runs.
"""
from __future__ import annotations

from inference.zone_violation.zone_manager import zone_for_point


class TrackInterpolator:
    """Fills short detection gaps (<= max_gap frames) with linear interpolation."""

    def __init__(self, max_gap: int = 8):
        self.max_gap = max_gap
        self.last_seen: dict[int, int] = {}
        self.last_box: dict[int, tuple] = {}
        self.gap_buffer: dict[int, list] = {}
        self.frame_num = 0

    def update(self, tracks: list[tuple]) -> list[tuple]:
        self.frame_num += 1
        current_ids = {t[0] for t in tracks}
        recovered: list[tuple] = []
        for tid in list(self.gap_buffer.keys()):
            if tid in current_ids:
                gap_frames = self.gap_buffer[tid]
                start_box = self.last_box.get(tid)
                end_box = next((t[1:] for t in tracks if t[0] == tid), None)
                if start_box and end_box:
                    n = len(gap_frames)
                    for i, (fnum, _) in enumerate(gap_frames):
                        alpha = (i + 1) / (n + 1)
                        interp = tuple(
                            int(s * (1 - alpha) + e * alpha) for s, e in zip(start_box, end_box)
                        )
                        recovered.append((tid,) + interp)
                del self.gap_buffer[tid]
        for tid, *box in tracks:
            self.last_seen[tid] = self.frame_num
            self.last_box[tid] = tuple(box)
        for tid in list(self.gap_buffer.keys()):
            if tid not in current_ids:
                self.gap_buffer[tid].append((self.frame_num, None))
                if len(self.gap_buffer[tid]) > self.max_gap:
                    del self.gap_buffer[tid]
        for tid in set(self.last_seen.keys()) - current_ids:
            if tid not in self.gap_buffer:
                self.gap_buffer[tid] = [(self.frame_num, None)]
        return tracks + recovered

    @property
    def interpolated_count(self) -> int:
        return sum(len(v) for v in self.gap_buffer.values())


class PersonZoneTracker:
    """Assigns each tracked box centre to a zone and emits ENTRY/MOVE/STAY/EXIT."""

    def __init__(self):
        self._prev_zone: dict[int, str] = {}

    def update(self, tracks: list[tuple], pixel_zones: list[dict]) -> dict:
        result = {}
        for tid, x1, y1, x2, y2 in tracks:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            curr = zone_for_point(cx, cy, pixel_zones)
            prev = self._prev_zone.get(tid)
            if prev is None:
                event = "ENTRY"
            elif curr == "UNKNOWN" and prev != "UNKNOWN":
                event = "EXIT"
            elif curr != prev:
                event = "MOVE"
            else:
                event = "STAY"
            result[tid] = {"zone": curr, "event": event}
            self._prev_zone[tid] = curr
        active = {t[0] for t in tracks}
        for gone in set(self._prev_zone) - active:
            del self._prev_zone[gone]
        return result
