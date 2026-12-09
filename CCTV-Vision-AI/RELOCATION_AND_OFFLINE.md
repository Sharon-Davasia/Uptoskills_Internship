# RELOCATION AND OFFLINE OPERATION

Two guarantees that an audit can interrogate directly:

1. **The project runs with no network access.**
2. **The project still works after being moved to another folder, drive or machine.**

Both are enforced by code and checked by tests, not just asserted in a document.
This file records how each was verified and what remains unverified.

---

## Part 1 — Offline operation

### Why this needed work

Three packages in this stack will silently reach the internet if they are allowed to:

| Risk | Trigger |
|---|---|
| Ultralytics `AutoUpdate` | Detects a missing package at import and pip-installs it |
| `YOLO("yolov8n.pt")` by name | Downloads weights from GitHub releases |
| `torch.hub` / HF `from_pretrained` | Fetches weights on first use |

Every one of these would turn "works offline" into a false claim on the audit laptop.

### What the code does

`core/offline_guard.py` provides four pieces:

| Function | Purpose |
|---|---|
| `audit_code_paths()` | Statically scans the inference and page modules for the download constructs listed above |
| `scan_log_for_downloads()` | Reads app log files for evidence that a download was attempted after the fact |
| `scan_outputs_for_downloads()` | Scans captured run output for the same |
| `network_guard()` | Context manager that blocks outbound sockets while a model loads or runs |

Both checkpoints are always opened from an **explicit local path**. The only
`YOLO(...)` call in the codebase is `YOLO(str(ckpt_path))` inside
`inference/zone_violation/detector.py`, and the audit allows exactly that one form.

### Result — static audit

```
36 modules scanned
0 findings
```

Modules B and C are served from archived outputs precisely because *they* would need
network downloads (`yolov8n.pt`, COCO weights, `torchreid`). Rather than let the app
download them at run time, those two modules read the original pipeline outputs. That
is a scope decision, documented in `KNOWN_LIMITATIONS.md`.

### Result — runtime proof

System Diagnostics reloads **both** checkpoints inside `network_guard()` and executes a
forward pass on each. The check reports how many outbound calls were attempted:

```
Both checkpoints load with network blocked    PASS    (0 blocked calls)
```

Zero blocked calls means nothing even tried to reach the network. A weight download
that was being silently attempted would appear here as a blocked call and the check
would fail.

Diagnostics totals: **34 checks, 32 pass, 2 informational.** The two informational
entries are environment facts, not defects — no CUDA device present, and no calibration
artefacts (the documented calibration gap).

### What is NOT verified

The offline claim was verified on Linux by **blocking sockets**, not by physically
disconnecting a network adapter, and not on Windows. Blocking sockets is the stricter
test — with the adapter disabled a download would simply fail, whereas here the attempt
itself is recorded and counted.

To reproduce on Windows, disable Wi-Fi after `setup.bat` and open System Diagnostics.

---

## Part 2 — Relocation

### The defect that was found

The first build wrote **absolute** paths into its reports. Reproduced:

```
demo_backup/.../incident_01_evidence.json
  clip_path = /home/user/Uptoskills_Internship/CCTV-Vision-AI/demo_backup/.../incident_01.mp4
```

and a run performed inside a copy at `/tmp/relotest` wrote
`/tmp/relotest/CCTV-Vision-AI/outputs/...` into its JSON. Copying the folder to a USB
pendrive would therefore have broken every stored path, and every clip, key frame and
download button in the Evidence Explorer would have failed.

Two causes, both fixed:

1. Writers stored `str(path)` instead of a repository-relative form.
2. `EvidenceRunResult.summary()` and the incident `to_dict()` serialised live absolute
   fields directly.

### The fix

`core/config.py` gained a marker, a writer and a reader:

```python
PORTABLE_MARKER = "CCTV-Vision-AI/"

def portable(path) -> str:       # store: repository-relative POSIX string
def resolve_portable(stored):    # read:  back to a live Path
```

Every path written to disk now goes through `portable()`, producing values like:

```
CCTV-Vision-AI/outputs/evidence_capture/<run>/clips/incident_01.mp4
TASK-2 .../SN_64/SN_64_annotated.mp4
New folder/best_model (2).pt
```

`resolve_portable()` handles all four cases that occur in practice:

| Stored form | Handling |
|---|---|
| Repository-relative (`CCTV-Vision-AI/...`) | Resolved against the current repository root |
| Relative without the marker (`outputs/...`) | Tried against the root, then against the app folder |
| Prefix already present twice | Stripped and retried |
| Absolute and still valid | Used as-is |
| Absolute and dead (a machine that no longer exists) | The `CCTV-Vision-AI/` tail is re-anchored on the current root |
| Windows backslashes | Normalised to forward slashes before matching |

Live objects keep their absolute paths at run time, so the UI can open a clip
immediately. Only what is *persisted* is portabilised.

### Verification — a real move, not a simulation

The whole repository was copied to `/tmp/relo2`, real inference was run there, then the
tree was **renamed** to `/tmp/relo_moved` and finally `/tmp/relo_final`, and every
report was re-read from the new location.

```
APP_ROOT: /tmp/relo_final/CCTV-Vision-AI
portable refs: 14   unresolved: 0   stale absolutes: 0
```

Historical readers were re-checked in the relocated tree — all six loaders opened and
returned the same real numbers as at home:

| Loader | Result |
|---|---|
| `load_evidence_historical` | available, video accuracy 93.18 |
| `load_interaction_cases` | 3 cases |
| `load_zone_historical_alerts` | 24,627 events |
| `load_zone_historical_report`, `load_zone_historical_summary`, `load_interaction_batch_summary` | OK |

A synthetic dead absolute path (`/nonexistent/old/machine/CCTV-Vision-AI/...`) also
re-anchored correctly onto the live tree, which is exactly what happens when the app is
opened on a different machine from the one that produced a report.

### The shipped backup set was normalised too

The pre-generated `demo_backup/` still contained 36 build-machine absolute paths. These
were rewritten to portable form in place — **no pixel, score or metric was touched**,
only path strings — so even the fallback artefacts survive a move.

`demo_backup/MANIFEST.json` states plainly that these files are pre-generated and must
never be presented as a live run.

### Locked in by tests

`tests/test_portability.py` adds **31 tests**:

- `portable()` emits relative POSIX paths; round-trips through `resolve_portable()`
- dead absolute paths re-anchor; doubled prefixes and Windows separators resolve
- every JSON file under `demo_backup/` contains no `/home/` or `/tmp/` string
- every stored path in `demo_backup/` resolves to a file that exists
- `IncidentRecord.to_dict()` serialises portably while the live object stays absolute
- `setup.bat` and `run.bat` are pure ASCII
- `setup.bat` preserves a full candidate such as `py -3.11` (`%*`, never `%~1`)
- every `call :label` in both scripts has a matching `:label`
- `run.bat` contains no `taskkill` and binds to `127.0.0.1` only
- `.streamlit/config.toml` binds to `127.0.0.1` only
- the OpenCV name printed by `verify_environment.py` matches `requirements.txt`

Full suite: **161 passed**.

---

## Summary of claims

| Claim | Evidence | Verified on Windows? |
|---|---|---|
| No network needed at inference | Static audit 36/36 clean + checkpoint load with sockets blocked, 0 blocked calls | No |
| Project survives being moved | Real copy renamed twice, 0 stale paths, 0 unresolved refs | No |
| Old reports still readable after a move | Dead-absolute re-anchoring tested | No |
| Launcher never kills other processes | No `taskkill` in code; asserted by a test | No |
| Binding is local only | `127.0.0.1` in script, config and tests | No |

The Windows column is honest: everything above was executed on Linux with the same
Python 3.11 interpreter. The behaviour is OS-independent by construction, but it has not
been run on Windows. See `WINDOWS_COMPATIBILITY.md`.
