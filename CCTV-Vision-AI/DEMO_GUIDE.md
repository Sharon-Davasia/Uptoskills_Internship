# DEMO GUIDE — CCTV Vision AI

A 6-minute walkthrough for the external audit. Follow it in order.

---

## Before the examiners arrive (5 minutes, do this once)

1. Plug in the pendrive and copy `CCTV-Vision-AI/` **together with the original
   internship folders it sits inside** (the app reads checkpoints from their original
   paths — do not separate them).
2. Run `setup.bat` once on the demonstration laptop. It installs dependencies and
   ends with `READY`. **This step needs internet.**
3. Unplug the network cable / turn off Wi-Fi.
4. Run `run.bat`. The browser opens at `http://localhost:8501`.
5. Confirm the header shows **Models 2/2 verified**. If it does not, open *System
   Diagnostics → Self-test* and run it before the examiners sit down.

If anything is wrong, `run.bat` prints readable errors instead of failing silently.

**Backup plan:** `demo_backup/` holds genuinely generated outputs from earlier runs
plus `RUN_LOG.txt` describing exactly how they were produced. If live inference
misbehaves on the day, show those — and say plainly that they are pre-generated, not
live. Never imply otherwise.

---

## The demonstration (6 minutes)

### 0:00 — Open on the Overview page
> "This is an application I built around the four research modules from my
> Uptoskills internship. The models are the ones I trained — no retraining, no
> substitute networks. The dashboard, the local inference harness and the reporting
> layer were built afterwards to make that work runnable and examinable offline."

Point at the header: **Models 2/2 verified**, **CPU/CUDA auto-selected**,
**Uncalibrated mode**. Point at the four module cards: two live, two historical —
and say why, before anyone asks.

### 0:45 — Prove the checkpoints are real
*System Diagnostics → Checkpoints.*

> "Both trained checkpoints are loaded from their original locations in the
> repository. Module A is an EfficientNet-B0 classifier — 4.9 million parameters,
> loaded with strict tensor matching, zero missing or unexpected keys. Module D is a
> single-class YOLO person detector, 25.8 million parameters, and I verified that
> class 0 really is 'person' before keeping the `classes=[0]` filter."

Then *Self-test → Run full diagnostics.* Let the rows appear.

> "32 of 34 checks pass. The two that don't are facts about this laptop: there's no
> GPU, and the original isotonic calibrators were never saved with the checkpoint.
> Both are tagged as environment facts, not defects. One of the passing checks proves
> the offline claim directly — it reloads both checkpoints with every outbound socket
> blocked and records zero attempted connections."

### 1:45 — Module A: live inference
*Immediate Evidence Capture.*

1. Pick a repository video from the dropdown (or upload a clean clip if you brought one).
2. Leave **Fast classification** selected first, press **Run Analysis**.
3. Read the result out loud: the fused score, the CNN and optical-flow components,
   the temporal vote, and the threshold + margin rule.

> "That score is a real forward pass on 24 sampled frames with three TTA variants
> each. The classifier does not draw boxes — it labels whole frames. I deliberately
> didn't invent bounding boxes to make it look like a detector."

If the verdict looks wrong, use it:

> "It flagged this clip as normal/theft. Remember this runs uncalibrated — the
> original isotonic regression thresholds weren't saved, so I'm thresholding raw
> softmax at a documented provisional value. I'd rather show you an imperfect honest
> number than a calibrated one I can't reproduce."

### 2:45 — Module A: evidence extraction
Switch to **Full evidence capture**, set frame limit 200, run again.

While it streams, point at the live counter:

> "Every frame goes through the network, not a sample. When the vote and margin both
> fire, it opens an episode — 24 pre-roll frames plus the event plus 48 post-roll —
> and writes a clip, key frames, a CSV and a JSON."

When it finishes, open an incident: play the clip, show the key frames, download the
CSV.

> "I fixed four bugs from the original code here. The original stamped frames with
> wall-clock time instead of source-video time; it wrote clips at a hardcoded 12 fps
> so playback speed was wrong; and it duplicated the trigger frame — you can see that
> in the archived Robbery020 JSON, where frame 6 appears twice. Here every frame index
> is unique and monotonic, and the clip plays at the source frame rate."

### 3:45 — Module D: zone violation
*Zone Violation Detection.*

1. Pick the occlusion output video.
2. Set **frame stride 2**, **processing width 960** (disclose this).
3. Run Detection.

> "The network detects persons only. Everything else — the ENTRY/CENTER/EXIT bands,
> the pairwise distance, the motion triggers, the 60-frame alert persistence — is
> hand-written logic I recovered from the original script. The victim and suspect
> labels are positions in a heuristic pair, not identities."

Show the annotated video alongside the input, then the alert timeline.

> "Note the run notes: it says stride 2, 151 of 300 frames analysed by the network,
> and the frames were downscaled for encoding. I disclose that rather than hide it —
> the output video still has every source frame at the source frame rate."

Open the grouped incidents table.

> "Raw alerts are per-frame rule firings. I group them into incidents for reporting
> but I keep the raw records intact."

### 4:45 — Historical modules
*Interaction Duration Analysis* — pick SN_64, play the annotated video, show the event
table and the duration chart.

> "This is my Task 2 pipeline from the internship. It isn't running live because it
> expects a generic YOLOv8n COCO weight downloaded at run time — I don't have it
> locally, and swapping in a different detector would misrepresent the work. So this
> is an archived demonstration from the original run."

Point at the metrics row:

> "Every supervised metric here is NaN. The original pipeline only computed
> precision and recall when a ground-truth CSV was supplied, and none was. I show
> 'not available' rather than a zero or a guess."

*Occlusion Recovery* — show the video and the event timeline.

> "723 events parsed from the actual log: 335 identities re-attached, 354 tracks
> lost, 34 new IDs. Global IDs are temporary within-video identifiers, not
> real-world identities, and there's no ground truth for re-attachment precision, so
> I don't report one."

### 5:45 — Performance and honesty
*Model Performance.*

> "Everything here is read from the JSON and CSV files my internship runs produced,
> not hardcoded. Video accuracy was 93.18% — 41 of 44 videos. Frame accuracy 91.59%.
> But look at the AUC: 0.9757 validation against 0.76 test. That's a 0.22 gap. It's
> in my original report, and I left it visible because it's the most important thing
> on this page."

Point at the confusion matrix.

> "690 true positives against 116 true negatives. Precision 0.915, recall 0.986, but
> specificity only 0.644 — the model leans toward flagging normal activity. That's a
> property of the trained model, not of this interface."

Close with:

> "To be clear about scope: the models, training and evaluation are the internship
> work. The application layer is new. Every LIVE figure comes from real inference
> right now; every HISTORICAL figure comes from files the original runs wrote. I
> haven't blended the two anywhere."

---

## Likely questions and short answers

**"Did you train these models again for the demo?"**
No. Both checkpoints are the original files, byte-identical — the SHA-256 hashes in
the registry match the repository files. The app only does forward passes.

**"What's the difference between `.pth` and `.pt` here?"**
Both are PyTorch zip archives. The `.pth` is a plain dict holding `model_state_dict`
and three scalars. The `.pt` is an Ultralytics training checkpoint with the model,
EMA weights, optimiser state and training args. The extension alone tells you
nothing — I identified each by loading it and inspecting the tensors.

**"Why doesn't Module A draw boxes?"**
It's a binary frame classifier, not a detector. Drawing boxes would have been
fabrication.

**"Why is one module uncalibrated?"**
The original pipeline fitted per-domain isotonic regression and then searched
thresholds. Those fitted objects lived in memory in the Kaggle session and were never
saved — only the resulting threshold numbers survived in `accuracy_summary.json`.
Applying those numbers to raw softmax scores would be wrong, so I run uncalibrated at
a documented provisional threshold and say so on every screen.

**"Why can't B and C run live?"**
They depend on weights downloaded at run time and, for C, `torchreid`. Neither is
bundled. Substituting another model wouldn't be the same experiment, so I kept them
as complete archived demonstrations rather than faking a live run.

**"Is this accurate?"**
I report what the original evaluation measured and I state its limits: a 0.22 AUC
generalisation gap, a 0.644 specificity, and no ground truth for the zone rules or
for identity re-attachment.

**"Does it need internet?"**
No, not after `setup.bat`. There's no cloud service, no API, no telemetry.

---

## If something breaks during the demo

| Symptom | Action |
|---|---|
| Header shows fewer than 2 verified models | *System Diagnostics → Self-test*, read the failing row, explain it honestly |
| A page shows a red error panel | The message names the exception; the rest of the app keeps working |
| Detection is slow | Lower processing width to 640, raise frame stride to 3, or use a shorter clip |
| Video won't play inline | Download the clip and play it locally — the app reports the encoder per run |
| Port 8501 busy | `run.bat` stops the old instance automatically; otherwise reboot |

Do not improvise results. If a module fails live, show the backup and say it is
pre-generated.
