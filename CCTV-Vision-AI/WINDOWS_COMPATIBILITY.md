# WINDOWS COMPATIBILITY REVIEW

**Target:** Windows 10 / 11, x86-64, **Python 3.11**
**Build machine:** Linux x86-64, Python 3.11.2 (where every package was actually
installed, imported and exercised)
**Reviewed:** 2026-12-09

This document separates two very different claims:

- **VERIFIED RUNTIME** — the package was installed, imported and exercised on
  Python 3.11 during this build.
- **VERIFIED WHEEL AVAILABILITY** — the exact pinned version publishes a
  compatible Windows wheel on PyPI. The metadata was queried, not assumed.
- **UNTESTED ON WINDOWS** — no Windows machine was available. Nothing below was
  executed on Windows.

**No part of this application has been run on Windows.** Everything marked VERIFIED
refers to Linux execution plus Windows wheel metadata. Section 5 lists what must be
confirmed on the actual audit laptop.

---

## 1. Python version — a real constraint, not a preference

Five pins publish **no wheels for Python 3.10**; their `requires_python` is `>=3.11`:

| Package | Pin | `requires_python` |
|---|---|---|
| numpy | 1.26.4 | `>=3.9` |
| pandas | 2.2.3 | `>=3.9` |
| pyarrow | 19.0.1 | `>=3.9` |
| scikit-learn | 1.9.1 | `>=3.11` |
| pillow | 13.0.0 | `>=3.11` |
| streamlit | 1.68.0 | `>=3.11` |

Consequences, now enforced in the scripts:

- `setup.bat` **requires Python 3.11** and refuses to continue on any other version.
  A 3.10 interpreter now gets an actionable message instead of a pip resolver failure
  several minutes into installation.
- Python 3.12+ is reported as a **warning**, not a hard failure: torch 2.3.1 has no
  cp312 wheels, so the install would fall back to building from source or fail. 3.11
  is the verified version.
- `scripts/verify_environment.py` applies the same rule.

The earlier `>= 3.10` gate was wrong for this pin set and has been corrected.

---

## 2. Per-package status

| Package | Pin | Windows wheel (cp311 / abi3) | Runtime on Python 3.11 | Status |
|---|---|---|---|---|
| torch | 2.3.1 | `torch-2.3.1-cp311-cp311-win_amd64.whl` | Imported, ran inference | **VERIFIED (Linux) / UNTESTED (Windows)** |
| torchvision | 0.18.1 | `torchvision-0.18.1-cp311-cp311-win_amd64.whl` | Imported, used for EfficientNet-B0 | **VERIFIED (Linux) / UNTESTED (Windows)** |
| ultralytics | 8.4.53 | `ultralytics-8.4.53-py3-none-any.whl` (pure Python) | Loaded checkpoint, ran tracking | **VERIFIED (Linux) / UNTESTED (Windows)** |
| numpy | 1.26.4 | `numpy-1.26.4-cp311-cp311-win_amd64.whl` | Core numerics everywhere; held on the 1.x line | **VERIFIED (Linux) / UNTESTED (Windows)** |
| opencv-python | 4.11.0.86 | `opencv_python-4.11.0.86-cp37-abi3-win_amd64.whl` | Decoded/encoded video, optical flow | **VERIFIED (Linux, headless build) / UNTESTED (Windows)** |
| pillow | 13.0.0 | `pillow-13.0.0-cp311-cp311-win_amd64.whl` | Image conversion in preprocessing | **VERIFIED (Linux) / UNTESTED (Windows)** |
| scikit-learn | 1.9.1 | `scikit_learn-1.9.1-cp311-cp311-win_amd64.whl` | Imported (calibration **not** used) | **VERIFIED (Linux) / UNTESTED (Windows)** |
| streamlit | 1.68.0 | `streamlit-1.68.0-py3-none-any.whl` (pure Python) | Served all nine pages | **VERIFIED (Linux) / UNTESTED (Windows)** |
| plotly | 7.2.0 | `plotly-7.2.0-py3-none-any.whl` (pure Python) | Rendered every chart | **VERIFIED (Linux) / UNTESTED (Windows)** |
| pandas | 2.2.3 | `pandas-2.2.3-cp311-cp311-win_amd64.whl` | Tables and report parsing | **VERIFIED (Linux) / UNTESTED (Windows)** |
| pyarrow | 19.0.1 | `pyarrow-19.0.1-cp311-cp311-win_amd64.whl` | Streamlit dataframe serialisation | **VERIFIED (Linux) / UNTESTED (Windows)** |
| imageio-ffmpeg | 0.8.2 | `imageio_ffmpeg-0.8.2-py3-none-win_amd64.whl` | Bundled ffmpeg → H.264 output | **VERIFIED (Linux) / UNTESTED (Windows)** |
| lap | 0.5.14 | `lap-0.5.14-cp311-cp311-win_amd64.whl` | BoT-SORT association backend | **VERIFIED (Linux) / UNTESTED (Windows)** |
| pytest | 9.2.0 | `pytest-9.2.0-py3-none-any.whl` (pure Python) | Ran 253 tests | **VERIFIED (Linux) / UNTESTED (Windows)** |

Every pin either ships a cp311 `win_amd64` wheel or is pure Python. There is **no
package that requires a C compiler on Windows** among the direct pins.

---

## 3. The OpenCV conflict that was fixed

`ultralytics 8.4.53` declares:

```
opencv-python>=4.6.0
```

i.e. it requires the **standard** build by name. The previous requirements file pinned
only `opencv-python-headless`, which does not satisfy that requirement — pip would
install *both* distributions on a clean machine. On Windows (where `libGL` is not a
concern, unlike headless Linux servers) that is pure waste, and two `cv2` module trees
can shadow each other depending on install order.

**Fix:** `requirements.txt` pins `opencv-python==4.11.0.86` — one build, one `cv2`, no
ambiguity.

### The NumPy 2 question — resolved by not upgrading NumPy

An earlier revision pinned NumPy 2.4.6 and Pandas 3.1.2. That combination is what broke
the audit laptop: Streamlit serialises dataframes through PyArrow, and the versions that
pair with NumPy 2.x require the newer PyArrow, whose dataframe path fails against the
pinned stack. The visible symptom was not an import error but a **failed dataframe
render**, which is why it survived `pip check`.

The corrected, self-consistent set is:

| Package | Pin | Why this exact version |
|---|---|---|
| numpy | 1.26.4 | The 1.x line the trained checkpoints and OpenCV build were validated against |
| pandas | 2.2.3 | Last line that does not require `numpy>=2.0.2` |
| pyarrow | 19.0.1 | Within Streamlit's `>=12,<27` range and NumPy 1.x compatible |
| opencv-python | 4.11.0.86 | Matches the original internship environment |

Streamlit 1.68.0 itself declares `pyarrow>=12,<27` and `numpy>=1.25,<3`, so this set
satisfies every constraint. **NumPy was deliberately not upgraded**, and no model
architecture was changed.

Verification is by execution, not import: System Diagnostics runs NumPy→PyTorch,
PyTorch→NumPy and Pandas→PyArrow conversions live, and asserts the NumPy major version is
1. A silent resolver upgrade to NumPy 2 shows up there immediately.

Verified consequence on Linux: `ultralytics` imports and runs, and the bundled
`imageio-ffmpeg` still provides H.264 output.

---

## 4. Windows-specific behaviours reviewed

| Concern | Finding |
|---|---|
| Paths with spaces (`C:\Users\...\My Project\`) | All scripts quote every path. `cd /d "%~dp0"`, `"%VENV_PY%"`, `--server.address`. No unquoted concatenation. |
| Long paths (>260 chars) | Not mitigated. Deeply nested folders can still hit the limit. Keep the project near a drive root, e.g. `D:\CCTV-Vision-AI\`. |
| Administrator rights | Not required. The venv is created in the project folder; nothing installs system-wide. |
| Port conflicts | `run.bat` **no longer kills processes**. It scans `netstat` for a free port and starts on the next available one, so an unrelated service on 8501 is untouched. See §6. |
| Network binding | Defaults to `127.0.0.1` only. Not reachable from other machines. |
| Console encoding | Batch files avoid non-ASCII output; box-drawing characters were removed from script output so a non-UTF-8 code page cannot garble the messages. |
| Antivirus interference | Not testable here. Windows Defender may slow `pip install` or quarantine a fresh `.exe`; this is a known false-positive pattern. If installation stalls, allow the project folder in Defender. |
| `py` launcher vs `python` | `setup.bat` tries `py -3.11`, then `py -3` **verified to be 3.11**, then `python`. A wrong `py -3` default no longer silently selects 3.10. |
| Emoji in terminal | Ultralytics prints emoji; a legacy code page may render them as `?`. Cosmetic only. |

---

## 5. What is explicitly NOT verified on Windows

| Item | Status |
|---|---|
| `setup.bat` end-to-end on Windows | **NOT EXECUTED** — written and syntax-reviewed only |
| `run.bat` port fallback on Windows | **NOT EXECUTED** — logic reviewed, `netstat` parsing untested |
| CUDA execution | **NOT EXECUTED** — no GPU on the build machine |
| Inline video playback in Edge/Chrome | **NOT EXECUTED** — only verified that output is H.264/yuv420p/faststart |
| Offline run with the network adapter disabled | **NOT EXECUTED** — verified instead by static audit + socket guard |
| Windows path-length limits | **NOT EXECUTED** |

Run this on the audit laptop before the examiners arrive:

```bat
setup.bat
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe scripts\smoke_test.py --frames 60
run.bat
```

Expected: `READY` · `253 passed` · `ALL CHECKS PASSED` · app opens at
`http://127.0.0.1:8501`.

---

## 6. Port handling — what changed and why

**Before:** `run.bat` found whatever was listening on 8501 and ran
`taskkill /PID <pid> /F`. That force-terminates *any* process — an unrelated
application, or a production service — with no confirmation. Killing a process you did
not start is destructive and unacceptable in an audit environment.

**Now:** `run.bat` never terminates anything.

1. It scans `netstat -ano -p TCP` for `:<port> … LISTENING`.
2. It tests up to 20 ports starting at 8501 and takes the first free one.
3. If 8501 is taken it prints which port it chose and states that nothing was killed.
4. If all 20 are busy it exits with an actionable message.

The launcher also passes `--server.address 127.0.0.1` explicitly, so the binding is
local regardless of the config file.
