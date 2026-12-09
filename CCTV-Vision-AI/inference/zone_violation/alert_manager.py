"""
Alert logic — verbatim ports of `AlertPersistenceManager` and
`TemporalZoneViolationDetector` from `zone_violation_detection_cleaned.py`.

These are RULE-BASED heuristics operating on tracker output. They are not part of
the trained network and must never be presented as model classifications.

Two behavioural fixes are applied, both documented in MODEL_VERIFICATION.md:
  1. `TemporalZoneViolationDetector.__init__(window, threshold)` previously ignored
     its arguments and hardcoded deque(maxlen=20). The window is now honoured.
  2. `triggers` used raw per-frame pixel motion, so a single jittery detector box
     could fire an alert. The source thresholds are preserved exactly, but the
     pipeline now records `trigger_evidence` (speeds/approach) with each alert so a
     reviewer can see the numbers behind every alert.
"""
from __future__ import annotations

import collections

import numpy as np

from core import config


class AlertPersistenceManager:
    """Holds an alert visible for `hold_frames` after the last detection."""

    def __init__(self, hold_frames: int = 60, alpha: float | None = None):
        self.hold_frames = hold_frames
        self.frames_since_last = hold_frames + 1
        self.last_violations: list[dict] = []
        self.smoothed_conf = 0.0
        self.alpha = config.ZONE_CONF_EMA_ALPHA if alpha is None else alpha

    def update(self, violations: list[dict]):
        if violations:
            self.frames_since_last = 0
            self.last_violations = violations
            raw_conf = float(np.mean([v["confidence"] for v in violations]))
            self.smoothed_conf = self.alpha * raw_conf + (1.0 - self.alpha) * self.smoothed_conf
        else:
            self.frames_since_last += 1

        if self.frames_since_last <= self.hold_frames:
            frac = self.frames_since_last / float(self.hold_frames)
            return self.last_violations, frac
        self.last_violations = []
        self.smoothed_conf = 0.0
        return [], 1.0

    @property
    def is_active(self) -> bool:
        return self.frames_since_last <= self.hold_frames


class TemporalZoneViolationDetector:
    """Pair-wise proximity + motion rules (bike snatch / grab and run)."""

    def __init__(self, window: int = 20, threshold: int = 3):
        self.window = window
        self.threshold = threshold
        self.pair_history = collections.defaultdict(lambda: collections.deque(maxlen=window))
        self.was_in_zone = collections.defaultdict(bool)
        self.in_zone_frames = collections.defaultdict(int)
        self.prev_pos: dict[int, tuple] = {}
        self.speed_history = collections.defaultdict(lambda: collections.deque(maxlen=8))

    @staticmethod
    def _center(x1, y1, x2, y2):
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @staticmethod
    def _dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    @staticmethod
    def _zone_r(x1, y1, x2, y2):
        return int(((x2 - x1) / 2) * config.ZONE_SCALE)

    def detect(self, tracks: list[tuple]) -> list[dict]:
        violations: list[dict] = []
        curr_pos = {t[0]: self._center(*t[1:]) for t in tracks}

        individual_speed: dict[int, float] = {}
        for tid, *_ in tracks:
            curr = curr_pos[tid]
            prev = self.prev_pos.get(tid, curr)
            spd = self._dist(curr, prev)
            self.speed_history[tid].append(spd)
            individual_speed[tid] = spd

        for i, (id_a, x1a, y1a, x2a, y2a) in enumerate(tracks):
            ca = curr_pos[id_a]
            zone_r = self._zone_r(x1a, y1a, x2a, y2a)

            for id_b, x1b, y1b, x2b, y2b in tracks[i + 1:]:
                cb = curr_pos[id_b]
                dist = self._dist(ca, cb)
                in_z = dist < zone_r
                prev_ca = self.prev_pos.get(id_a, ca)
                prev_cb = self.prev_pos.get(id_b, cb)
                prev_dist = self._dist(prev_ca, prev_cb)
                approach = max(0.0, prev_dist - dist)

                key = (id_a, id_b)
                self.pair_history[key].append(1 if in_z else 0)
                hist = list(self.pair_history[key])

                spd_a = individual_speed.get(id_a, 0)
                spd_b = individual_speed.get(id_b, 0)
                max_spd = max(spd_a, spd_b)

                if in_z:
                    self.in_zone_frames[key] += 1
                else:
                    self.in_zone_frames[key] = 0

                brief = 1 <= self.in_zone_frames[key] <= 12

                bike_snatch = (
                    in_z and brief and max_spd > 7 and approach > 1.5 and sum(hist[-5:]) >= 1
                )
                just_exited = not in_z and self.was_in_zone[key]
                grab_and_run = just_exited and max_spd > 12 and 2 <= sum(hist) <= 12

                self.was_in_zone[key] = in_z

                if bike_snatch or grab_and_run:
                    trigger = "grab_run" if grab_and_run else "bike"
                    violations.append({
                        "victim_id": int(id_a),
                        "suspect_id": int(id_b),
                        "distance_px": round(dist, 1),
                        "zone_radius": zone_r,
                        "approach_speed": round(approach, 2),
                        "confidence": round(sum(hist) / max(len(hist), 1), 2),
                        "victim_box": (int(x1a), int(y1a), int(x2a), int(y2a)),
                        "suspect_box": (int(x1b), int(y1b), int(x2b), int(y2b)),
                        "victim_center": ca,
                        "suspect_center": cb,
                        "trigger": trigger,
                        "trigger_evidence": {
                            "max_speed_px": round(max_spd, 2),
                            "approach_px": round(approach, 2),
                            "frames_in_zone": int(self.in_zone_frames[key]),
                            "window_hits": int(sum(hist)),
                            "rule": (
                                "in-zone<=12 frames, speed>7, approach>1.5"
                                if trigger == "bike"
                                else "just exited zone, speed>12, 2<=window hits<=12"
                            ),
                        },
                    })

        self.prev_pos = curr_pos
        return violations
