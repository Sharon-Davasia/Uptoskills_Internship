"""Capture raw detector output before Ultralytics' tracker post-processing.

Why this exists
---------------
``model.track()`` runs the network, then a post-processing callback
(``ultralytics.trackers.track.on_predict_postprocess_end``) replaces the result's
boxes with **tracker output only**:

    det    = result.boxes.cpu().numpy()
    tracks = tracker.update(det, ...)
    if len(tracks) == 0:
        continue                       # -> results[i] keeps the RAW detections
    idx = tracks[:, -1].astype(int)
    predictor.results[i] = result[idx]  # -> results[i] keeps TRACKER output only
    predictor.results[i].update(boxes=torch.as_tensor(tracks[:, :-1]))

The tracker only returns boxes it associated with a confirmed track. With the
shipped BoT-SORT defaults (``track_high_thresh: 0.25``, ``new_track_thresh:
0.25``, ``track_low_thresh: 0.1``) a person detected at confidence 0.24 is a
genuine network detection that the tracker will never report — it is below both
stage-one and new-track thresholds. Because ``boxes.id`` is also ``None`` in that
case, the previous pipeline code (which only read boxes when ``boxes.id`` was not
``None``) discarded the detection entirely.

That is the confirmed counting defect on Robbery020: **frame 294 returns a real
person at confidence 0.27 with no assigned ID, and it vanished from the count.**

Getting both views without two forward passes
---------------------------------------------
``Model.track()`` registers its callback by appending, so a callback registered
*earlier* runs *first*. Registering our capture hook before ``track()`` therefore
observes ``predictor.results`` **after** detection+NMS but **before** the tracker
rewrites them. One network pass per frame; two genuine views of it.

The raw view is used for counting, the annotated overlay and diagnostics. The
tracked view is the only thing allowed into the temporal/zone rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FrameDetections:
    """One frame's detections, kept in both the raw and the tracked view."""

    frame_index: int
    timestamp: float
    #: every person the network returned above the confidence threshold.
    #: After ``reconcile()`` each entry carries ``track_id`` when the tracker
    #: associated it, and ``None`` when it did not — never an invented value.
    raw: list[dict] = field(default_factory=list)
    #: the subset the tracker actually identified (``track_id`` is never None here)
    tracked: list[dict] = field(default_factory=list)
    #: raw detections the tracker did not report at all
    untracked: list[dict] = field(default_factory=list)
    #: result-level detail useful for diagnosing why tracking failed
    tracker_note: str = ""

    @property
    def n_raw(self) -> int:
        return len(self.raw)

    @property
    def n_tracked(self) -> int:
        return len(self.tracked)

    @property
    def n_untracked(self) -> int:
        return len(self.untracked)

    @property
    def mean_conf(self) -> float:
        return float(np.mean([d["conf"] for d in self.raw])) if self.raw else 0.0

    def to_row(self) -> dict:
        """Flat record for CSV/JSON export — one row per frame."""
        return {
            "frame": self.frame_index,
            "timestamp_sec": round(self.timestamp, 3),
            "raw_detections": self.n_raw,
            "tracked_detections": self.n_tracked,
            "untracked_detections": self.n_untracked,
            "max_confidence": round(max((d["conf"] for d in self.raw), default=0.0), 4),
            "mean_confidence": round(self.mean_conf, 4),
            "track_ids": "|".join(str(d["track_id"]) for d in self.tracked),
        }


def _boxes_to_records(boxes, with_ids: bool) -> list[dict]:
    """Convert an ultralytics ``Boxes`` object into plain dicts."""
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(len(xyxy))
    ids = None
    if with_ids and boxes.id is not None:
        ids = boxes.id.cpu().numpy().astype(int)

    out: list[dict] = []
    for i, (box, conf) in enumerate(zip(xyxy, confs)):
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        out.append({
            "track_id": int(ids[i]) if ids is not None else None,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "conf": float(conf),
            "source": "tracker" if ids is not None else "detector",
        })
    return out


class DetectionCapture:
    """Register a pre-tracker snapshot callback on a YOLO model.

    Usage::

        capture = DetectionCapture()
        capture.attach(model)          # BEFORE calling model.track()
        results = model.track(frame, persist=True, ...)
        det = capture.collect(frame_index, timestamp)
        capture.detach(model)          # always, so predict() stays clean
    """

    def __init__(self) -> None:
        self._raw: list[dict] = []
        self._attached = False
        self._captured_any = False

    # -- lifecycle ---------------------------------------------------------
    def attach(self, model) -> None:
        """Register the capture hook so it runs BEFORE any tracker callback.

        Order matters and is not guaranteed by ``add_callback``: the tracker
        callbacks stay registered on the model after ``track()`` returns, so on a
        second run the list is already ``[base, tracker]`` and a plain append puts
        the hook *after* the tracker — the hook would then capture already-tracked
        results and the raw counts would silently be wrong from run 2 onward.
        The hook is therefore removed if present and inserted at the front, ahead
        of every tracker registration.
        """
        self._remove_hook(model)
        model.callbacks["on_predict_postprocess_end"].insert(0, self._hook)
        self._attached = True

    def _remove_hook(self, model) -> None:
        try:
            cbs = model.callbacks.get("on_predict_postprocess_end", [])
            for existing in [c for c in cbs
                             if getattr(getattr(c, "func", c), "__self__", None) is self]:
                cbs.remove(existing)
        except Exception:
            pass

    def detach(self, model) -> None:
        """Remove the callback so later ``predict()`` calls are unaffected.

        Idempotent and safe to call from a ``finally`` block.
        """
        self._remove_hook(model)
        self._attached = False

    def reset(self) -> None:
        self._raw = []
        self._captured_any = False

    # -- callback ----------------------------------------------------------
    def _hook(self, predictor) -> None:
        """Runs BEFORE the tracker callback: results still hold raw detections."""
        try:
            results = getattr(predictor, "results", None) or []
            self._raw = []
            for res in results:
                self._raw.extend(_boxes_to_records(getattr(res, "boxes", None),
                                                   with_ids=False))
            self._captured_any = True
        except Exception:
            self._raw = []

    # -- consumer ----------------------------------------------------------
    def collect(self, frame_index: int, timestamp: float) -> FrameDetections:
        """Merge the pre-tracker snapshot with whatever the tracker returned.

        ``collect`` must be called *after* ``model.track()`` has returned, so the
        tracker result is available for comparison. The raw list was recorded
        during the call.
        """
        det = FrameDetections(frame_index=frame_index, timestamp=timestamp,
                              raw=list(self._raw))
        if not self._captured_any:
            det.tracker_note = (
                "pre-tracker capture did not run; counts reflect tracker output only"
            )
        return det

    def reconcile(self, det: FrameDetections, tracked: list[dict]) -> FrameDetections:
        """Attach the tracker's view and compute the untracked remainder.

        Matching is by box centre distance. A raw detection counts as *tracked*
        when a tracker box overlaps it with high IoU or contains its centre —
        the tracker may refine coordinates, so exact equality is too strict.
        """
        # Only boxes the tracker actually identified count as tracked. Ultralytics
        # leaves boxes.id as None when the tracker returns nothing (first sighting
        # of a person), and a box with a None id is NOT a tracked person.
        identified = [t for t in tracked if t.get("track_id") is not None]
        det.tracked = identified
        matched: set[int] = set()
        for t in identified:
            best_i, best_score = None, 0.0
            for i, r in enumerate(det.raw):
                if i in matched:
                    continue
                score = _overlap_score(r, t)
                if score > best_score:
                    best_i, best_score = i, score
            if best_i is not None and best_score > 0.3:
                matched.add(best_i)
                # Stamp the genuinely associated tracker ID onto the raw record.
                # Without this the per-frame JSON reported every detection as
                # track_id=None even when the tracker had identified it, so the
                # individual records disagreed with the aggregate counts.
                det.raw[best_i]["track_id"] = t["track_id"]
        det.untracked = [r for i, r in enumerate(det.raw) if i not in matched]
        if det.raw and not identified:
            det.tracker_note = (
                f"{len(det.raw)} detection(s) below the tracker's association "
                f"thresholds (track_high_thresh / new_track_thresh); no IDs assigned"
            )
        elif det.untracked:
            det.tracker_note = (
                f"{len(det.untracked)} of {len(det.raw)} detection(s) left unassociated"
            )
        return det


def _iou(a: dict, b: dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    area_b = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _centre_inside(inner: dict, outer: dict) -> bool:
    cx = (inner["x1"] + inner["x2"]) / 2
    cy = (inner["y1"] + inner["y2"]) / 2
    return outer["x1"] <= cx <= outer["x2"] and outer["y1"] <= cy <= outer["y2"]


def _overlap_score(raw: dict, tracked: dict) -> float:
    """Best of IoU and 0.95 for centre containment (tracker may resize boxes)."""
    score = _iou(raw, tracked)
    if _centre_inside(raw, tracked):
        score = max(score, 0.95)
    elif _centre_inside(tracked, raw):
        score = max(score, 0.9)
    return score


def tracked_boxes(det: FrameDetections, ids_from: dict[int, int] | None = None) -> list[tuple]:
    """Tracker boxes as ``(id, x1, y1, x2, y2)`` tuples — the rule-layer input.

    ``ids_from`` optionally remaps ids (unused by default; kept explicit so no
    caller is tempted to invent ids for untracked detections).
    """
    out = []
    for d in det.tracked:
        if d.get("track_id") is None:
            continue
        tid = int(d["track_id"])
        if ids_from:
            tid = ids_from.get(tid, tid)
        out.append((tid, d["x1"], d["y1"], d["x2"], d["y2"]))
    return out


# ---------------------------------------------------------------------------
# Tracker lifecycle + configuration
# ---------------------------------------------------------------------------

def tracker_config(model) -> dict:
    """Read the tracker configuration the installed Ultralytics is really using.

    Reported, never modified: the brief requires the original tracker settings to
    be preserved, but an examiner should be able to see what they are.
    """
    info: dict[str, Any] = {"source": "ultralytics default", "loaded": False}
    try:
        from ultralytics.cfg import get_cfg
        from ultralytics.utils import DEFAULT_CFG

        args = get_cfg(DEFAULT_CFG)
        yaml_name = getattr(args, "tracker", "botsort.yaml")
        info["tracker_yaml"] = yaml_name
        try:
            from ultralytics.utils.checks import check_yaml

            # yaml_load moved between releases; yaml.safe_load on the checked
            # path works across the versions this app supports.
            import yaml as _yaml

            with open(check_yaml(yaml_name), encoding="utf-8") as fh:
                cfg = _yaml.safe_load(fh) or {}
            info.update({k: v for k, v in cfg.items() if not isinstance(v, dict)})
            info["loaded"] = True
            info["source"] = f"ultralytics/cfg/trackers/{yaml_name}"
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"

    # What the live predictor actually instantiated (authoritative).
    try:
        trackers = getattr(getattr(model, "predictor", None), "trackers", None) or []
        if trackers:
            args = getattr(trackers[0], "args", None)
            if args is not None:
                for key in ("track_high_thresh", "track_low_thresh", "new_track_thresh",
                            "track_buffer", "match_thresh", "fuse_score"):
                    if hasattr(args, key):
                        info[f"live_{key}"] = getattr(args, key)
            info["backend"] = type(trackers[0]).__name__
    except Exception:
        pass
    return info


def reset_tracker(model) -> bool:
    """Explicitly reset every tracker instance on the cached predictor.

    ``model.track(persist=True)`` keeps tracker state between calls, so without
    this an independent video inherits the previous video's tracks, lost-track
    buffers and ID counter. Called before each run; returns whether a reset
    actually happened.
    """
    reset_any = False
    try:
        trackers = getattr(getattr(model, "predictor", None), "trackers", None) or []
        for trk in trackers:
            if hasattr(trk, "reset"):
                trk.reset()
                reset_any = True
    except Exception:
        return False

    # Deliberately do NOT set model.predictor = None. Ultralytics guards tracker
    # registration with `if not hasattr(self.predictor, "trackers")`; clearing the
    # predictor makes every subsequent track() call register another tracker
    # callback, so post-processing runs N times per frame. That produced duplicate
    # boxes for the same person and inflated the ID counter.
    _dedupe_tracker_callbacks(model)
    return reset_any


def _dedupe_tracker_callbacks(model) -> None:
    """Keep exactly one tracker registration per event.

    Defensive: if a previous session (or a dropped predictor) left several
    tracker callbacks registered, each frame would be tracked repeatedly and a
    single person would be reported as multiple detections.
    """
    try:
        for event in ("on_predict_start", "on_predict_postprocess_end"):
            cbs = list(model.callbacks.get(event, []))
            if not cbs:
                continue
            seen: set[str] = set()
            keep: list = []
            for cb in cbs:
                target = getattr(cb, "func", cb)
                # The tracker registration is a functools.partial over the same
                # function, so identity is the function's own module+qualname —
                # NOT the callback's repr, which differs per partial instance.
                key = f"{getattr(target, '__module__', '')}." \
                      f"{getattr(target, '__qualname__', target)}"
                if "track" in key.lower():
                    if key in seen:
                        continue  # drop the duplicate registration
                    seen.add(key)
                keep.append(cb)
            model.callbacks[event] = keep
    except Exception:
        pass


def tracker_state_note(model) -> str:
    """Short human-readable statement of tracker state for run notes/logs."""
    trackers = getattr(getattr(model, "predictor", None), "trackers", None) or []
    if not trackers:
        return "no live tracker instance (fresh predictor will be created)"
    names = ", ".join(type(t).__name__ for t in trackers)
    return f"{len(trackers)} tracker instance(s) present: {names}"


# ---------------------------------------------------------------------------
# Frame-accurate timestamping
# ---------------------------------------------------------------------------

def source_timestamp(frame_index: int, fps: float) -> float:
    """Timestamp of a 1-based frame index in the SOURCE video.

    ``frame_index`` is 1-based (frame 1 is the first decoded frame), so its
    presentation time is ``(frame_index - 1) / fps``. Using ``frame_index / fps``
    shifts every timestamp one whole frame late, which made alert times disagree
    with the annotated video by ~83 ms at 12 fps.
    """
    if not fps or fps <= 0:
        return 0.0
    return max(0.0, (frame_index - 1) / fps)


def frame_at_timestamp(path, seconds: float):
    """Seek to ``seconds`` and return (frame, 1-based frame index) or (None, 0)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0:
            return None, 0
        idx = max(1, int(round(float(seconds) * fps)) + 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx - 1)
        ok, frame = cap.read()
        return (frame, idx) if ok else (None, 0)
    finally:
        cap.release()


def tracker_callbacks_present(model) -> int:
    """How many tracker callbacks are currently registered on the model."""
    try:
        return sum(
            1 for cb in model.callbacks.get("on_predict_postprocess_end", [])
            if "track" in f"{getattr(getattr(cb, 'func', cb), '__module__', '')}."
                           f"{getattr(getattr(cb, 'func', cb), '__qualname__', '')}".lower()
        )
    except Exception:
        return 0


def strip_tracker_callbacks(model) -> int:
    """Remove tracker post-processing so ``predict()`` returns raw detections.

    ``register_tracker`` attaches callbacks to the **model**, and they stay
    registered after ``track()`` returns. A later ``predict()`` on the same cached
    model therefore also runs the tracker and comes back with ``boxes.id``
    populated — measured directly. Any code that needs untouched detector output
    must strip these first. Returns how many were removed.
    """
    removed = 0
    try:
        for event in ("on_predict_start", "on_predict_postprocess_end"):
            keep = []
            for cb in model.callbacks.get(event, []):
                target = getattr(cb, "func", cb)
                name = (f"{getattr(target, '__module__', '')}."
                        f"{getattr(target, '__qualname__', target)}").lower()
                if "track" in name:
                    removed += 1
                    continue
                keep.append(cb)
            model.callbacks[event] = keep
    except Exception:
        return 0
    try:
        model.predictor = None  # force a clean predictor on the next call
    except Exception:
        pass
    return removed
