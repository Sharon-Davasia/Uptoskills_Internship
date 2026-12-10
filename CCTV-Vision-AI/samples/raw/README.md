# Raw demonstration clips — ACTION REQUIRED

This folder is **empty on purpose**. No unannotated source footage exists anywhere in
the repository: every video that ships with the original internship work is an
*output* of the original pipelines, with overlays already burned in.

Running live inference on those annotated outputs is genuine inference on genuine
pixels, but the new detections land on top of the old overlays, which looks confusing
in a live demonstration.

## What to add (three files)

| Purpose | Suggestion | Used by |
|---|---|---|
| Suspected incident | a short snatch / shoplifting clip, 5–15 s | Module A, Module D |
| Normal activity | pedestrians walking, no incident | Module A (demonstrates a correct "normal" verdict) |
| Multi-person scene | several people moving, ideally with crossings | Module D (shows tracking and zone assignment) |

**Requirements**

- Format: `.mp4`, `.avi`, `.mov`, `.mkv` or `.webm`
- Length: 5–20 seconds is ideal for a live demo
- Resolution: 640×480 up to 1920×1080 (4K works but is slower on CPU)
- **Unannotated** — no burned-in boxes, IDs or text
- Lawfully usable for an academic demonstration

## How the app uses them

Files placed here are picked up by the upload control on the
**Immediate Evidence Capture** and **Zone Violation Detection** pages. No code change
is needed.

The application deliberately does **not** auto-generate or download footage, and it
does **not** strip the overlays from the historical outputs to disguise them as raw
input.
