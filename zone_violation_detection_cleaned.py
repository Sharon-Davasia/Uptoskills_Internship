# %% [code]
# Cell 0 — Dataset path listing
print("=== ALL DATASET PATHS KAGGLE MOUNTED ===\n")
for item in os.listdir("/kaggle/input"):
    full = f"/kaggle/input/{item}"
    print(f" {full}")
    # go one level deeper
    try:
        for sub in os.listdir(full):
            sub_full = f"{full}/{sub}"
            print(f"   └── {sub_full}")
            # one more level
            try:
                for subsub in os.listdir(sub_full)[:5]:  # limit to 5
                    print(f"         └── {subsub}")
            except:
                pass
    except:
        pass

import os

base = "/kaggle/input/datasets/gauravsingh72509"

datasets = ["snatching-datasets", "non-snatching-datasets", "crowded-dataset"]

for ds in datasets:
    path = f"{base}/{ds}"
    print(f"\n {path}")
    try:
        for item in os.listdir(path):
            sub = f"{path}/{item}"
            print(f"   └── {sub}")
            try:
                files = os.listdir(sub)
                mp4s = [f for f in files if f.lower().endswith(".mp4")]
                print(f"          {len(mp4s)} .mp4 files found")
                if mp4s:
                    print(f"         First file: {mp4s[0]}")
            except:
                # it's a file, not a folder
                if item.lower().endswith(".mp4"):
                    print(f"          this is directly an mp4")
    except Exception as e:
        print(f"    Error: {e}")

# %% [code]
# Cell 1 — pip install
import subprocess, sys
 
subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "ultralytics>=8.2.0", "lapx", "numpy", "matplotlib",
     "Pillow", "tqdm", "opencv-python-headless", "pandas",
     "scipy", "ensemble-boxes", "-q"],
    check=True,
)

# %% [code]
# Cell 2 — All imports + GPU check
import os, cv2, json, shutil, random, time, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib     import Path
from tqdm        import tqdm
from ultralytics import YOLO
from collections import defaultdict, deque
import torch
 
try:
    from ensemble_boxes import weighted_boxes_fusion
    HAS_WBF = True
except ImportError:
    HAS_WBF = False
    print(" ensemble-boxes not found — falling back to NMS")
 
warnings.filterwarnings("ignore")
SESSION_START = time.time()
 
def elapsed_min():
    return (time.time() - SESSION_START) / 60
 
def phase_log(name):
    print(f"\n{'─'*70}")
    print(f"    {name}  |  Elapsed: {elapsed_min():.1f} min")
    print(f"{'─'*70}")
 
print(f"PyTorch : {torch.__version__}")
print(f"CUDA    : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU     : {torch.cuda.get_device_name(0)}")
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM    : {vram:.1f} GB")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True
else:
    vram = 0

# %% [code]
# Cell 3 — Single CONFIG block
KAGGLE_SNATCHING     = "/kaggle/input/datasets/gauravsingh72509/snatching-datasets/snatching"
KAGGLE_NON_SNATCHING = "/kaggle/input/datasets/gauravsingh72509/non-snatching-datasets/normal"
KAGGLE_CROWDED       = "/kaggle/input/datasets/gauravsingh72509/crowded-dataset"
 
for name, path in [("snatching",     KAGGLE_SNATCHING),
                   ("non_snatching", KAGGLE_NON_SNATCHING),
                   ("crowded",       KAGGLE_CROWDED)]:
    if os.path.exists(path):
        mp4s = [f for f in os.listdir(path) if f.lower().endswith(".mp4")]
        print(f"   {name:20s} → {path}  ({len(mp4s)} videos)")
    else:
        print(f"   {name:20s} → NOT FOUND: {path}")
        raise SystemExit(f"Dataset path not found: {path}")
 
print("   All dataset folders resolved.")
 
# ── Model selection by VRAM ───────────────────────────────────────────────────
if vram >= 14:
    STUDENT_MODEL = "yolov8m.pt"; TRAIN_BATCH = 32; TEACHER_MODEL = "yolov8x.pt"
elif vram >= 10:
    STUDENT_MODEL = "yolov8m.pt"; TRAIN_BATCH = 24; TEACHER_MODEL = "yolov8l.pt"
elif vram >= 6:
    STUDENT_MODEL = "yolov8s.pt"; TRAIN_BATCH = 32; TEACHER_MODEL = "yolov8l.pt"
else:
    # FIX 6: was TRAIN_BATCH=48 on CPU which crashes — fixed to 4
    STUDENT_MODEL = "yolov8s.pt"; TRAIN_BATCH = 4;  TEACHER_MODEL = "yolov8m.pt"
 
EST_MIN_PER_EPOCH = 3.2 if STUDENT_MODEL == "yolov8m.pt" else 1.8
print(f"   Teacher : {TEACHER_MODEL}")
print(f"   Student : {STUDENT_MODEL}   batch={TRAIN_BATCH}")
 
CONFIG = {
    # ── Dataset paths ──────────────────────────────────────────────────────
    "snatching_dir"    : KAGGLE_SNATCHING,
    "non_snatching_dir": KAGGLE_NON_SNATCHING,
    "crowded_dir"      : KAGGLE_CROWDED,
 
    # ── Working dirs ───────────────────────────────────────────────────────
    "frames_dir"  : "/kaggle/working/frames",
    "dataset_dir" : "/kaggle/working/yolo_dataset",
    "model_dir"   : "/kaggle/working/models",
    "output_dir"  : "/kaggle/working/outputs",
 
    # ── Teacher (3-pass, yolov8x for best label quality) ───────────────────
    "annot_model"      : TEACHER_MODEL,
    "annot_conf_high"  : 0.55,
    "annot_conf_mid"   : 0.35,
    "annot_conf_low"   : 0.20,
    "annot_wbf_iou"    : 0.50,
    "annot_batch"      : 16,
 
    # ── Student ────────────────────────────────────────────────────────────
    "train_model" : STUDENT_MODEL,
    "imgsz"       : 640,
    "batch"       : TRAIN_BATCH,
    "half"        : True if torch.cuda.is_available() else False,
    "device"      : 0 if torch.cuda.is_available() else "cpu",
 
    # ── Training ───────────────────────────────────────────────────────────
    "epochs"          : 50,
    "close_mosaic"    : 10,
    "patience"        : 15,
    "optimizer"       : "AdamW",
    "lr0"             : 3e-4,
    "lrf"             : 0.005,
    "warmup_epochs"   : 3,
    "cos_lr"          : True,
    "label_smoothing" : 0.01,
    "rect"            : False,
    "cache"           : "disk",
    "weight_decay"    : 5e-4,
    "nbs"             : 64,
 
    # ── Augmentation ──────────────────────────────────────────────────────
    "hsv_h": 0.020, "hsv_s": 0.80, "hsv_v": 0.50,
    "degrees": 12.0, "translate": 0.12, "scale": 0.70,
    "mosaic": 1.0, "mixup": 0.15, "copy_paste": 0.20,
    "fliplr": 0.50, "erasing": 0.30, "perspective": 0.001,
 
    # ── Frame extraction ───────────────────────────────────────────────────
    "every_n_frames": 8,
    "train_split"   : 0.85,
 
    # ── Inference ─────────────────────────────────────────────────────────
    "confidence"  : 0.25,
    "iou_thresh"  : 0.70,
    "infer_imgsz" : 640,
 
    # ── Zone violation ─────────────────────────────────────────────────────
    "zone_scale"  : 1.5,
 
    # ── Wider window + higher threshold for stable triggering ───────────
    "temporal_window"  : 15,
    "temporal_thresh"  : 3,
 
    # ── Alert persistence ─────────────────────────────────────────────────
    "alert_hold_frames"  : 60,
    "conf_ema_alpha"  : 0.35,
 
    # ── Tracking ──────────────────────────────────────────────────────────
    "interp_max_gap"  : 8,
    "snapshot_interval": 30,
 
    # ── Redetect ──────────────────────────────────────────────────────────
    "redetect_conf"  : 0.30,
    "redetect_imgsz" : 640,
 
    # ── Score formula ─────────────────────────────────────────────────────
    "score_det_weight"     : 0.65,
    "score_conf_weight"    : 0.25,
    "score_stab_weight"    : 0.10,
    "high_conf_thresh"     : 0.40,
    "det_rate_floor_score" : 0.90,
    "det_rate_floor_thresh": 0.90,
    "sparse_scene_thresh"  : 999.0,
    "sparse_high_det"      : 0.80,
    "sparse_low_det"       : 0.40,
    "sparse_score"         : 0.95,
    "max_persons_clamp"    : 12,
 
    # ── Time budget ────────────────────────────────────────────────────────
    "time_budget_minutes" : 300,
    "est_min_per_epoch"   : EST_MIN_PER_EPOCH,
}
 
VIDEOS_OUT_DIR = os.path.join(CONFIG["output_dir"], "annotated_videos")
for d in ["frames_dir", "dataset_dir", "model_dir", "output_dir"]:
    os.makedirs(CONFIG[d], exist_ok=True)
os.makedirs(VIDEOS_OUT_DIR, exist_ok=True)
 
est_f = 25; est_a = 45
est_t = CONFIG["epochs"] * EST_MIN_PER_EPOCH; est_e = 15
print(f"\n  Estimated time breakdown:")
print(f"     Frame extraction  : ~{est_f} min  (every_n=8)")
print(f"     3-pass annotation : ~{est_a} min  ({TEACHER_MODEL})")
print(f"     Training          : ~{est_t:.0f} min  ({STUDENT_MODEL}, 50 ep)")
print(f"     Eval + detection  : ~{est_e} min")
print(f"     Total estimate    : ~{est_f+est_a+est_t+est_e:.0f} min")

# %% [code]
# Cell 4 — WBF helper (wbf_merge)
def wbf_merge(boxes_list, scores_list, img_w, img_h,
               iou_thr=0.50, skip_box_thr=0.01):
    if HAS_WBF:
        norm_boxes, norm_scores, norm_labels = [], [], []
        for boxes, scores in zip(boxes_list, scores_list):
            nb, ns, nl = [], [], []
            for (x1,y1,x2,y2), s in zip(boxes, scores):
                nb.append([max(0.,x1/img_w), max(0.,y1/img_h),
                            min(1.,x2/img_w), min(1.,y2/img_h)])
                ns.append(float(s)); nl.append(0)
            norm_boxes.append(nb); norm_scores.append(ns); norm_labels.append(nl)
        if not any(norm_boxes): return []
        fb, fs, _ = weighted_boxes_fusion(
            norm_boxes, norm_scores, norm_labels,
            iou_thr=iou_thr, skip_box_thr=skip_box_thr, conf_type="avg")
        return [[b[0]*img_w, b[1]*img_h, b[2]*img_w, b[3]*img_h, s]
                for b, s in zip(fb, fs)]
    else:
        def iou(a, b):
            ix1,iy1 = max(a[0],b[0]), max(a[1],b[1])
            ix2,iy2 = min(a[2],b[2]), min(a[3],b[3])
            inter = max(0,ix2-ix1)*max(0,iy2-iy1)
            if inter == 0: return 0.
            return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-9)
        all_b = sorted(
            [box for boxes,scores in zip(boxes_list,scores_list)
             for (x1,y1,x2,y2),s in zip(boxes,scores)
             for box in [[x1,y1,x2,y2,s]]],
            key=lambda x: -x[4])
        acc = []
        for box in all_b:
            if not any(iou(box,a) >= iou_thr for a in acc): acc.append(box)
        return acc

# %% [code]
# Cell 5 — Frame extraction (extract_frames, extract_all_videos)
phase_log("PHASE 1 — Frame Extraction  (every_n=8)")
 
def extract_frames(video_path, output_folder, every_n, label=None):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return 0
    frame_id, saved = 0, 0
    stem = Path(video_path).stem
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        if frame_id % every_n == 0:
            tag  = f"_{label}" if label else ""
            name = os.path.join(output_folder, f"{stem}{tag}_{saved:05d}.jpg")
            cv2.imwrite(name, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        frame_id += 1
    cap.release()
    return saved
 
def extract_all_videos():
    sources = [
        (CONFIG["snatching_dir"],     "snatch",  "snatching"),
        (CONFIG["non_snatching_dir"], "normal",  "non_snatching"),
        (CONFIG["crowded_dir"],       "crowded", "crowded"),
    ]
    total = 0
    for src, label, folder in sources:
        if not os.path.exists(src): print(f"⚠  Not found: {src}"); continue
        out    = os.path.join(CONFIG["frames_dir"], folder)
        videos = [f for f in os.listdir(src)
                  if f.lower().endswith((".mp4",".avi",".mov",".mkv"))]
        print(f"\n [{folder}] — {len(videos)} video(s)")
        count = 0
        for v in tqdm(videos, desc=f"  {folder}"):
            count += extract_frames(os.path.join(src,v), out,
                                    every_n=CONFIG["every_n_frames"], label=label)
        total += count
        print(f"    {count} frames")
    print(f"\n   Total frames : {total}")
    return total
 
extract_all_videos()

# %% [code]
# Cell 6 — Three-pass annotation + write_data_yaml
def prepare_yolo_structure():
    for split in ["train","valid"]:
        os.makedirs(f"{CONFIG['dataset_dir']}/{split}/images", exist_ok=True)
        os.makedirs(f"{CONFIG['dataset_dir']}/{split}/labels", exist_ok=True)
    print(" YOLO folder structure ready")
 
def three_pass_annotate():
    t_start = time.time()
    print(f"\n Loading teacher: {CONFIG['annot_model']}")
    teacher = YOLO(CONFIG["annot_model"])
 
    all_frames = []
    for folder in ["snatching","non_snatching","crowded"]:
        p = os.path.join(CONFIG["frames_dir"], folder)
        if os.path.exists(p):
            for f in os.listdir(p):
                if f.lower().endswith((".jpg",".jpeg",".png")):
                    all_frames.append(os.path.join(p,f))
 
    if not all_frames: print("⚠  No frames found."); return
 
    random.shuffle(all_frames)
    split_idx = int(len(all_frames) * CONFIG["train_split"])
    splits    = {"train": all_frames[:split_idx], "valid": all_frames[split_idx:]}
    BATCH     = CONFIG["annot_batch"]
    stats     = {"labeled":0, "boxes":0, "empty":0}
 
    for split, frames in splits.items():
        img_out = f"{CONFIG['dataset_dir']}/{split}/images"
        lbl_out = f"{CONFIG['dataset_dir']}/{split}/labels"
        print(f"\n  [{split.upper()}] {len(frames)} frames")
 
        for i in tqdm(range(0, len(frames), BATCH), desc=f"  Annot {split}"):
            batch_paths = frames[i:i+BATCH]
            imgs, vpaths = [], []
            for p in batch_paths:
                img = cv2.imread(p)
                if img is not None: imgs.append(img); vpaths.append(p)
            if not imgs: continue
 
            res_high = teacher(imgs, classes=[0], conf=CONFIG["annot_conf_high"],
                               iou=0.40, half=CONFIG["half"], imgsz=640, verbose=False)
            res_mid  = teacher(imgs, classes=[0], conf=CONFIG["annot_conf_mid"],
                               iou=0.45, half=CONFIG["half"], imgsz=640, verbose=False)
            res_low  = teacher(imgs, classes=[0], conf=CONFIG["annot_conf_low"],
                               iou=0.50, half=CONFIG["half"], imgsz=640, verbose=False)
 
            for img_path, img, rh, rm, rl in zip(vpaths, imgs, res_high, res_mid, res_low):
                h, w  = img.shape[:2]
                fname = Path(img_path).stem
 
                def get_bs(res):
                    boxes, scores = [], []
                    if res.boxes is not None and len(res.boxes):
                        for box, conf in zip(res.boxes.xyxy, res.boxes.conf):
                            boxes.append(box.tolist()); scores.append(float(conf))
                    return boxes, scores
 
                bh, sh = get_bs(rh)
                bm, sm = get_bs(rm)
                bl, sl = get_bs(rl)
 
                merged = wbf_merge([bh,bm,bl],[sh,sm,sl], img_w=w, img_h=h,
                                    iou_thr=CONFIG["annot_wbf_iou"])
 
                filtered = []
                for box in merged:
                    x1,y1,x2,y2 = box[:4]
                    bw_px = x2 - x1; bh_px = y2 - y1
                    if bw_px < 8 or bh_px < 8: continue
                    if bw_px > 0.92*w or bh_px > 0.92*h: continue
                    if box[4] < CONFIG["annot_conf_low"]: continue
                    filtered.append(box)
 
                shutil.copy(img_path, os.path.join(img_out, Path(img_path).name))
                lines = []
                for box in filtered:
                    x1,y1,x2,y2 = box[:4]
                    cx  = max(0.001, min(0.999, ((x1+x2)/2)/w))
                    cy  = max(0.001, min(0.999, ((y1+y2)/2)/h))
                    nbw = max(0.001, min(0.999, (x2-x1)/w))
                    nbh = max(0.001, min(0.999, (y2-y1)/h))
                    lines.append(f"0 {cx:.6f} {cy:.6f} {nbw:.6f} {nbh:.6f}")
 
                with open(os.path.join(lbl_out, f"{fname}.txt"), "w") as f:
                    f.write("\n".join(lines))
 
                stats["labeled"] += 1
                stats["boxes"]   += len(lines)
                if len(lines) == 0: stats["empty"] += 1
 
    print(f"\n 3-pass annotation done in {(time.time()-t_start)/60:.1f} min")
    print(f"   Frames:{stats['labeled']}  Boxes:{stats['boxes']}  "
          f"avg={stats['boxes']/max(1,stats['labeled']):.1f}/fr  empty={stats['empty']}")
    del teacher
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return stats
 
def write_data_yaml():
    yaml_path = os.path.join(CONFIG["dataset_dir"], "data.yaml")
    with open(yaml_path,"w") as f:
        f.write(f"path: {CONFIG['dataset_dir']}\ntrain: train/images\n"
                f"val:   valid/images\n\nnc: 1\nnames:\n  0: person\n")
    print(f" data.yaml → {yaml_path}")
    return yaml_path
 
prepare_yolo_structure()
annot_stats = three_pass_annotate()
yaml_path   = write_data_yaml()
 
for split in ["train","valid"]:
    ni = len(os.listdir(f"{CONFIG['dataset_dir']}/{split}/images"))
    nl = len(os.listdir(f"{CONFIG['dataset_dir']}/{split}/labels"))
    print(f"  {split:<6}: {ni} images | {nl} labels")

# %% [code]
# Cell 7 — safe_epoch_count (time-budget guard)
def safe_epoch_count():
    remaining = CONFIG["time_budget_minutes"] - elapsed_min() - 30
    max_safe  = max(20, int(remaining / CONFIG["est_min_per_epoch"]))
    final     = min(CONFIG["epochs"], max_safe)
    print(f"\n    Elapsed    : {elapsed_min():.1f} min")
    print(f"    Remaining  : {remaining:.0f} min (30 min reserved)")
    print(f"    Safe epochs: {final}  (requested {CONFIG['epochs']})")
    return final

# %% [code]
# Cell 8 — train_model + model copy
phase_log("PHASE 3 — Student Training  (50 ep, rect=False, patience=15)")
 
def train_model(yaml_path):
    t0     = time.time()
    epochs = safe_epoch_count()
    accum  = max(1, round(CONFIG["nbs"] / CONFIG["batch"]))
    print(f"\n  {CONFIG['train_model']}  epochs={epochs}  "
          f"batch={CONFIG['batch']}  accum={accum}  rect=False")
 
    model = YOLO(CONFIG["train_model"])
    model.train(
        data=yaml_path, epochs=epochs, patience=CONFIG["patience"],
        imgsz=CONFIG["imgsz"], batch=CONFIG["batch"],
        device=CONFIG["device"], half=CONFIG["half"],
        optimizer=CONFIG["optimizer"], lr0=CONFIG["lr0"], lrf=CONFIG["lrf"],
        warmup_epochs=CONFIG["warmup_epochs"], cos_lr=CONFIG["cos_lr"],
        label_smoothing=CONFIG["label_smoothing"],
        weight_decay=CONFIG["weight_decay"],
        rect=CONFIG["rect"], cache=CONFIG["cache"],
        close_mosaic=CONFIG["close_mosaic"], nbs=CONFIG["nbs"],
        hsv_h=CONFIG["hsv_h"], hsv_s=CONFIG["hsv_s"], hsv_v=CONFIG["hsv_v"],
        degrees=CONFIG["degrees"], translate=CONFIG["translate"],
        scale=CONFIG["scale"], mosaic=CONFIG["mosaic"],
        mixup=CONFIG["mixup"], copy_paste=CONFIG["copy_paste"],
        fliplr=CONFIG["fliplr"], erasing=CONFIG["erasing"],
        perspective=CONFIG["perspective"],
        name="snatch_98plus", project=CONFIG["model_dir"],
        save=True, plots=True, verbose=True,
    )
    best_pt = os.path.join(CONFIG["model_dir"],"snatch_98plus","weights","best.pt")
    last_pt = os.path.join(CONFIG["model_dir"],"snatch_98plus","weights","last.pt")
    print(f"\n Training done in {(time.time()-t0)/60:.1f} min")
    return best_pt, last_pt
 
best_model_path, last_model_path = train_model(yaml_path)

import os

base = os.path.join(CONFIG["model_dir"], "snatch_98plus", "weights")
for f in os.listdir(base):
    full = os.path.join(base, f)
    size = os.path.getsize(full) / (1024*1024)
    print(f"  {f}  →  {size:.1f} MB")

import shutil

src = os.path.join(CONFIG["model_dir"], "snatch_98plus", "weights", "best.pt")
dst = "/kaggle/working/best_model.pt"

shutil.copy(src, dst)
print(f" Model saved to {dst}")
print(f"   Size: {os.path.getsize(dst)/1024/1024:.1f} MB")

# %% [code]
# Cell 9 — Load saved model (session resume)
import os, time, shutil
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Point these to where your .pt file is
best_model_path = "/kaggle/input/datasets/geeta2609/student-trained-model/best_model.pt"
last_modelpath = best_model_path                   

# Verify it loads correctly
model_check = YOLO(best_model_path)
print(f" Model loaded successfully")
print(f"   File : {best_model_path}")
print(f"   Size : {os.path.getsize(best_model_path)/1024/1024:.1f} MB")
print(f"   Task : {model_check.task}")

# %% [code]
# Cell 10 — evaluate_accuracy
phase_log("PHASE 5 — Accuracy Evaluation  (TTA enabled for Standard)")

def evaluate_accuracy(best_path, last_path, yaml_path):
    TARGET = 0.90
    results = {}

    for mode, pt, use_tta in [("Standard_TTA", best_path, True),
                               ("Standard",     best_path, False),
                               ("Last",         last_path, False)]:
        m = YOLO(pt).val(
            data=yaml_path, imgsz=CONFIG["imgsz"],
            batch=CONFIG["batch"], half=CONFIG["half"],
            device=CONFIG["device"], conf=CONFIG["confidence"],
            iou=CONFIG["iou_thresh"], augment=use_tta,
            verbose=False, plots=(mode=="Standard"),
            project=CONFIG["model_dir"],
            name=f"snatch_eval_{mode.lower()}")
        p    = float(m.box.mp)
        r    = float(m.box.mr)
        m50  = float(m.box.map50)
        m595 = float(m.box.map)
        results[mode] = dict(precision=p, recall=r,
                              f1=2*p*r/(p+r+1e-9), mAP50=m50, mAP50_95=m595)

    keys = list(results["Standard"].keys())
    results["Ensemble"] = {k:(results["Standard"][k]+results["Last"][k])/2 for k in keys}
    best_map = max(r["mAP50"] for r in results.values())

    print("\n"+"="*84)
    print(f"  {'Metric':<22}  {'Std+TTA':>9}  {'Standard':>9}  {'Last':>9}  {'Ensemble':>9}  Status")
    print("  "+"-"*80)
    for label, key, tgt in [
        ("Precision",      "precision", TARGET),
        ("Recall",         "recall",    TARGET),
        ("F1 Score",       "f1",        TARGET),
        ("mAP @ 0.50",     "mAP50",     TARGET),
        ("mAP @ 0.50:0.95","mAP50_95",  0.70),
    ]:
        tv = results["Standard_TTA"][key]
        sv = results["Standard"][key]
        lv = results["Last"][key]
        ev = results["Ensemble"][key]
        print(f"  {label:<22}  {tv:>9.4f}  {sv:>9.4f}  {lv:>9.4f}  {ev:>9.4f}  "
              f"{'  PASS' if max(tv,sv,lv,ev)>=tgt else '  BELOW'}")
    print("="*84)
    print(f"\n  {'  90%+ TARGET MET!' if best_map>=TARGET else '  below 90%'}"
          f"  best mAP@50 = {best_map:.4f}")

    summary = {
        "standard_tta": {k:round(v,4) for k,v in results["Standard_TTA"].items()},
        "standard"    : {k:round(v,4) for k,v in results["Standard"].items()},
        "last"        : {k:round(v,4) for k,v in results["Last"].items()},
        "ensemble"    : {k:round(v,4) for k,v in results["Ensemble"].items()},
        "best_mAP50"  : round(best_map,4),
        "target_90_met": bool(best_map>=TARGET),
    }
    path = f"{CONFIG['output_dir']}/accuracy_summary_98plus.json"
    with open(path,"w") as f: json.dump(summary, f, indent=2)
    print(f"   Summary → {path}")
    return summary

accuracy_results = evaluate_accuracy(best_model_path, last_model_path, yaml_path)

# %% [code]
# Cell 11 — detector warm-up
phase_log("PHASE 6 — Detection Engine")
 
detector_model = YOLO(best_model_path)
dummy = np.zeros((640,640,3), dtype=np.uint8)
for _ in range(3):
    detector_model(dummy, classes=[0], conf=CONFIG["confidence"],
                   half=CONFIG["half"], verbose=False, imgsz=640,
                   device=CONFIG["device"])
print(" Model warm-up done")

# %% [code]
# Cell 12 — TrackInterpolator
class TrackInterpolator:
    def __init__(self, max_gap=8):
        self.max_gap=max_gap; self.last_seen={}
        self.last_box={}; self.gap_buffer={}; self.frame_num=0
    def update(self, tracks):
        self.frame_num += 1
        current_ids = {t[0] for t in tracks}
        recovered   = []
        for tid in list(self.gap_buffer.keys()):
            if tid in current_ids:
                gap_frames = self.gap_buffer[tid]
                start_box  = self.last_box.get(tid)
                end_box    = next((t[1:] for t in tracks if t[0]==tid), None)
                if start_box and end_box:
                    n = len(gap_frames)
                    for i,(fnum,_) in enumerate(gap_frames):
                        alpha  = (i+1)/(n+1)
                        interp = tuple(int(s*(1-alpha)+e*alpha)
                                       for s,e in zip(start_box,end_box))
                        recovered.append((tid,)+interp)
                del self.gap_buffer[tid]
        for tid,*box in tracks:
            self.last_seen[tid]=self.frame_num
            self.last_box[tid]=tuple(box)
        for tid in list(self.gap_buffer.keys()):
            if tid not in current_ids:
                self.gap_buffer[tid].append((self.frame_num,None))
                if len(self.gap_buffer[tid])>self.max_gap:
                    del self.gap_buffer[tid]
        for tid in set(self.last_seen.keys())-current_ids:
            if tid not in self.gap_buffer:
                self.gap_buffer[tid]=[(self.frame_num,None)]
        return tracks+recovered

# %% [code]
# Cell 13 — ROI_ZONES + build_pixel_zones + zone_for_point
ROI_ZONES=[
    {"name":"ENTRY",  "x1":0.00,"y1":0.0,"x2":0.35,"y2":1.0},
    {"name":"CENTER", "x1":0.30,"y1":0.0,"x2":0.70,"y2":1.0},
    {"name":"EXIT",   "x1":0.65,"y1":0.0,"x2":1.00,"y2":1.0},
]
def build_pixel_zones(fw,fh,roi_zones=ROI_ZONES):
    return [{"name":z["name"],
             "x1":int(z["x1"]*fw),"y1":int(z["y1"]*fh),
             "x2":int(z["x2"]*fw),"y2":int(z["y2"]*fh)}
            for z in roi_zones]
def zone_for_point(cx,cy,pz):
    for z in pz:
        if z["x1"]<=cx<=z["x2"] and z["y1"]<=cy<=z["y2"]: return z["name"]
    return "UNKNOWN"

# %% [code]
# Cell 14 — PersonZoneTracker
class PersonZoneTracker:
    def __init__(self): self._prev_zone={}
    def update(self,tracks,pixel_zones):
        result={}
        for tid,x1,y1,x2,y2 in tracks:
            cx=(x1+x2)//2; cy=(y1+y2)//2
            curr=zone_for_point(cx,cy,pixel_zones)
            prev=self._prev_zone.get(tid)
            if prev is None:                          event="ENTRY"
            elif curr=="UNKNOWN" and prev!="UNKNOWN": event="EXIT"
            elif curr!=prev:                          event="MOVE"
            else:                                     event="STAY"
            result[tid]={"zone":curr,"event":event}
            self._prev_zone[tid]=curr
        active={t[0] for t in tracks}
        for gone in set(self._prev_zone)-active: del self._prev_zone[gone]
        return result

# %% [code]
# Cell 15 — AlertPersistenceManager
class AlertPersistenceManager:
    def __init__(self, hold_frames=60):
        self.hold_frames       = hold_frames
        self.frames_since_last = hold_frames + 1
        self.last_violations   = []
        self.smoothed_conf     = 0.0
        self.alpha             = CONFIG.get("conf_ema_alpha", 0.35)
 
    def update(self, violations):
        if violations:
            self.frames_since_last = 0
            self.last_violations   = violations
            raw_conf = float(np.mean([v["confidence"] for v in violations]))
            self.smoothed_conf = (self.alpha * raw_conf
                                  + (1.0 - self.alpha) * self.smoothed_conf)
        else:
            self.frames_since_last += 1
 
        if self.frames_since_last <= self.hold_frames:
            frac = self.frames_since_last / float(self.hold_frames)
            return self.last_violations, frac
        else:
            self.last_violations = []
            self.smoothed_conf   = 0.0
            return [], 1.0
 
    @property
    def is_active(self):
        return self.frames_since_last <= self.hold_frames

# %% [code]
# Cell 16 — TemporalZoneViolationDetector
class TemporalZoneViolationDetector:
    def __init__(self, window=20, threshold=3):
        self.window         = window
        self.threshold      = threshold
        self.pair_history   = collections.defaultdict(
                                  lambda: collections.deque(maxlen=20))
        self.was_in_zone    = collections.defaultdict(bool)
        self.in_zone_frames = collections.defaultdict(int)
        self.prev_pos       = {}
        self.speed_history  = collections.defaultdict(
                                  lambda: collections.deque(maxlen=8))

    def _center(self, x1, y1, x2, y2): return ((x1+x2)//2, (y1+y2)//2)
    def _dist(self, a, b): return ((a[0]-b[0])**2+(a[1]-b[1])**2)**0.5
    def _zone_r(self, x1, y1, x2, y2):
        return int(((x2-x1)/2) * CONFIG["zone_scale"])

    def detect(self, tracks):
        violations = []
        curr_pos   = {t[0]: self._center(*t[1:]) for t in tracks}

        individual_speed = {}
        for tid, *_ in tracks:
            curr = curr_pos[tid]
            prev = self.prev_pos.get(tid, curr)
            spd  = self._dist(curr, prev)
            self.speed_history[tid].append(spd)
            individual_speed[tid] = spd

        for i, (id_a, x1a, y1a, x2a, y2a) in enumerate(tracks):
            ca     = curr_pos[id_a]
            zone_r = self._zone_r(x1a, y1a, x2a, y2a)

            for id_b, x1b, y1b, x2b, y2b in tracks[i+1:]:
                cb        = curr_pos[id_b]
                dist      = self._dist(ca, cb)
                in_z      = dist < zone_r
                prev_ca   = self.prev_pos.get(id_a, ca)
                prev_cb   = self.prev_pos.get(id_b, cb)
                prev_dist = self._dist(prev_ca, prev_cb)
                approach  = max(0., prev_dist - dist)

                key  = (id_a, id_b)
                self.pair_history[key].append(1 if in_z else 0)
                hist = list(self.pair_history[key])

                spd_a   = individual_speed.get(id_a, 0)
                spd_b   = individual_speed.get(id_b, 0)
                max_spd = max(spd_a, spd_b)

                if in_z:
                    self.in_zone_frames[key] += 1
                else:
                    self.in_zone_frames[key] = 0

                brief = 1 <= self.in_zone_frames[key] <= 12

                # TRIGGER 1: bike snatch
                bike_snatch = (
                    in_z and brief and
                    max_spd > 7 and       # between 5 and 10
                    approach > 1.5 and    # between 1 and 2
                    sum(hist[-5:]) >= 1
                )

                # TRIGGER 2: grab and run
                just_exited  = not in_z and self.was_in_zone[key]
                grab_and_run = (
                    just_exited and
                    max_spd > 12 and      # between 8 and 18
                    2 <= sum(hist) <= 12
                )

                self.was_in_zone[key] = in_z

                if bike_snatch or grab_and_run:
                    trigger = "grab_run" if grab_and_run else "bike"
                    violations.append({
                        "victim_id"     : id_a,
                        "suspect_id"    : id_b,
                        "distance_px"   : round(dist, 1),
                        "zone_radius"   : zone_r,
                        "approach_speed": round(approach, 2),
                        "confidence"    : round(sum(hist)/max(len(hist),1), 2),
                        "victim_box"    : (x1a, y1a, x2a, y2a),
                        "suspect_box"   : (x1b, y1b, x2b, y2b),
                        "victim_center" : ca,
                        "suspect_center": cb,
                        "trigger"       : trigger,
                    })

        self.prev_pos = curr_pos
        return violations

# %% [code]
# Cell 17 — ZONE_COLORS + PERSON_PALETTE + get_person_color + get_zone_color
ZONE_COLORS = {
    "ENTRY"  : (0,   200,   0),   # Green  (BGR)
    "CENTER" : (255, 165,   0),   # Blue   (BGR)
    "EXIT"   : (0,     0, 220),   # Red    (BGR)
    "UNKNOWN": (128, 128, 128),   # Gray
    "GLOBAL" : (200, 200, 200),   # Light gray
}
PERSON_PALETTE = [
    (255, 200,   0),  # ID 0  - cyan-ish
    (  0, 165, 255),  # ID 1  - orange
    (180,   0, 255),  # ID 2  - purple
    (  0, 255, 127),  # ID 3  - spring green
    (255,   0, 127),  # ID 4  - deep pink
    (  0, 128, 255),  # ID 5  - dark orange
    (127, 255,   0),  # ID 6  - chartreuse
    (255,   0,   0),  # ID 7  - blue
    (  0, 255, 255),  # ID 8  - yellow
    (255,   0, 255),  # ID 9  - magenta
    (100, 200, 255),  # ID 10
    (255, 100, 100),  # ID 11
    (100, 255, 100),  # ID 12
    (200, 100, 255),  # ID 13
    (255, 200, 100),  # ID 14
    ( 50, 150, 255),  # ID 15
    (255,  50, 150),  # ID 16
    (150, 255,  50),  # ID 17
    ( 50, 255, 150),  # ID 18
    (150,  50, 255),  # ID 19
]

def get_person_color(tid):
    """Always returns same color for same track ID"""
    return PERSON_PALETTE[int(tid) % len(PERSON_PALETTE)]

def get_zone_color(zone_name):
    """Always returns same color for same zone"""
    return ZONE_COLORS.get(zone_name, (200, 200, 200))

# %% [code]
# Cell 18 — draw_frame
def draw_frame(frame, tracks, violations, zone_info, pixel_zones, frame_idx, fps,
               cooldown_frac=1.0, smoothed_conf=0.0):

    #  Draw ROI zones with FIXED colors per zone name
    for z in pixel_zones:
        zcolor = get_zone_color(z["name"])
        cv2.rectangle(frame,(z["x1"],z["y1"]),(z["x2"],z["y2"]),zcolor,2)
        # Zone label with background for visibility
        label_pos = (z["x1"]+4, z["y1"]+20)
        cv2.putText(frame, z["name"], label_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, zcolor, 2)

    #  Draw persons with FIXED color per track ID
    for (tid, x1, y1, x2, y2) in tracks:
        pcolor = get_person_color(tid)  # same ID = same color always
        cx, cy = (x1+x2)//2, (y1+y2)//2
        zone_r = int(((x2-x1)/2)*CONFIG["zone_scale"])

        # Bounding box
        cv2.rectangle(frame,(x1,y1),(x2,y2),pcolor,2)

        # Semi-transparent zone circle
        overlay = frame.copy()
        cv2.circle(overlay,(cx,cy),zone_r,pcolor,-1)
        cv2.addWeighted(overlay,0.07,frame,0.93,0,frame)
        cv2.circle(frame,(cx,cy),zone_r,pcolor,1)

        # Person label — ID + current zone
        info     = zone_info.get(tid,{})
        zone_name= info.get("zone","?")
        label    = f"ID:{tid} [{zone_name}]"

        # Label background for readability
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame,(x1, y1-lh-8),(x1+lw, y1),pcolor,-1)
        cv2.putText(frame, label,(x1, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)

    # Draw violation alerts
    for v in violations:
        vc, sc = v["victim_center"], v["suspect_center"]
        cv2.line(frame, vc, sc, (0,0,255), 2)
        mid = ((vc[0]+sc[0])//2, (vc[1]+sc[1])//2)
        cv2.putText(frame, f"ALERT {v['trigger']}", mid,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,255), 2)

    # HUD — frame info
    cv2.putText(frame, f"Frame:{frame_idx}  FPS:{fps:.1f}",
                (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,(255,255,255),1)

    # Zone legend bottom left
    legend_y = frame.shape[0] - 70
    for zname, zcolor in ZONE_COLORS.items():
        if zname == "UNKNOWN": continue
        cv2.rectangle(frame,(8,legend_y),(28,legend_y+16),zcolor,-1)
        cv2.putText(frame, zname,(32,legend_y+13),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)
        legend_y += 20

    # Violation banner
    if violations:
        cv2.rectangle(frame,(0,45),(frame.shape[1],75),(0,0,200),-1)
        cv2.putText(frame, f"⚠ ZONE VIOLATION DETECTED  x{len(violations)}",
                    (8,68), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    return frame

# %% [code]
# Cell 19 — compute_per_video_accuracy
def compute_per_video_accuracy(frame_detections, video_name, fps,
                                total_frames, total_violations):
    if not frame_detections: return {}
    df   = pd.DataFrame(frame_detections)
    fwd  = (df["n_detections"] > 0).sum()
    dr   = fwd / max(1, len(df))
    ac   = float(df["avg_conf"].mean()) if "avg_conf" in df else 0.
    ap   = float(df["n_detections"].mean())
    sp   = float(df["n_detections"].std())
    cons = 1.0 - min(1.0, sp / max(1, ap))
    dm   = total_frames / max(1, fps) / 60
    vr   = total_violations / max(0.001, dm)
    vs   = 0.50*dr + 0.30*ac + 0.20*cons
    return {
        "video"           : video_name,
        "total_frames"    : total_frames,
        "duration_min"    : round(dm, 2),
        "frames_with_det" : int(fwd),
        "detection_rate"  : round(dr, 4),
        "avg_conf"        : round(ac, 4),
        "avg_persons"     : round(ap, 2),
        "consistency"     : round(cons, 4),
        "total_violations": total_violations,
        "violation_rate"  : round(vr, 2),
        "video_score"     : round(vs, 4),
    }

# %% [code]
# Cell 20 — run_detection
def run_detection(video_path, output_video_path=None, max_frames=None):
    model = YOLO(best_model_path)
    cap   = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"   Cannot open {video_path}"); return [],[],{},None
    fw      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pixel_zones   = build_pixel_zones(fw,fh)
    interpolator  = TrackInterpolator(max_gap=8)
    zone_tracker  = PersonZoneTracker()
    viol_detector = TemporalZoneViolationDetector(window=20,threshold=3)
    persistence   = AlertPersistenceManager(
        hold_frames=CONFIG.get("alert_hold_frames", 60))
    writer=None; mp4_path=None
    if output_video_path:
        mp4_path = str(Path(output_video_path).with_suffix(".mp4"))
        writer   = cv2.VideoWriter(mp4_path,
                       cv2.VideoWriter_fourcc(*"mp4v"),src_fps,(fw,fh))
    alert_log=[]; snapshot_frames=[]; frame_idx=0; t0=time.time()
    limit = min(total, max_frames) if max_frames else total
    while True:
        ret,frame=cap.read()
        if not ret or (max_frames and frame_idx >= max_frames): break
        frame_idx+=1
        results=model.track(frame,persist=True,imgsz=CONFIG["imgsz"],
            conf=CONFIG["confidence"],iou=CONFIG["iou_thresh"],
            device=CONFIG["device"],half=CONFIG["half"],
            classes=[0],verbose=False)
        tracks=[]
        if results and results[0].boxes is not None:
            boxes=results[0].boxes
            if boxes.id is not None:
                for box,tid in zip(boxes.xyxy.cpu().numpy(),
                                   boxes.id.cpu().numpy().astype(int)):
                    x1,y1,x2,y2=map(int,box)
                    tracks.append((tid,x1,y1,x2,y2))
        tracks     = interpolator.update(tracks) if tracks else []
        zone_info  = zone_tracker.update(tracks,pixel_zones)
        violations = viol_detector.detect(tracks)
        display_violations, cooldown_frac = persistence.update(violations)
        for v in violations:
            alert_log.append({**v,"frame":frame_idx,
                              "timestamp":round(frame_idx/src_fps,2)})
            if frame_idx%CONFIG["snapshot_interval"]==0:
                snapshot_frames.append(frame.copy())
        fps_now = frame_idx/max(time.time()-t0,1e-6)
        frame   = draw_frame(
            frame, tracks, display_violations, zone_info, pixel_zones,
            frame_idx, fps_now,
            cooldown_frac=cooldown_frac,
            smoothed_conf=persistence.smoothed_conf,
        )
        if writer: writer.write(frame)
        if frame_idx%100==0:
            print(f"    frame {frame_idx}/{total} "
                  f"({frame_idx/max(total,1)*100:.0f}%)"
                  f"  tracks={len(tracks)}  alerts={len(alert_log)}")
    cap.release()
    if writer: writer.release()
    vid_acc={"video":video_path,"frames":frame_idx,
             "alerts":len(alert_log),
             "duration_s":round(frame_idx/max(src_fps,1),1)}
    mp4_out=(str(Path(output_video_path).with_suffix(".mp4"))
             if output_video_path else None)
    return alert_log,snapshot_frames,vid_acc,mp4_out

# %% [code]
# Cell 21 — Main detection loop over VIDEO_CATEGORIES

best_model_path = "/kaggle/input/datasets/geeta2609/student-trained-model/best_model.pt"
VIDEOS_OUT_DIR  = os.path.join(CONFIG["output_dir"], "videos")
os.makedirs(VIDEOS_OUT_DIR, exist_ok=True)

VIDEO_CATEGORIES = [
    (CONFIG["snatching_dir"],     "Snatching",    "SN"),
    (CONFIG["non_snatching_dir"], "NonSnatching", "NS"),
    (CONFIG["crowded_dir"],       "Crowded",      "CR"),
]

all_alert_logs      = []
all_snapshot_frames = []
all_video_accuracy  = []
generated_videos    = []
for source_dir, cat_name, cat_prefix in VIDEO_CATEGORIES:
    if not os.path.exists(source_dir):
        print(f"⚠  Skipping {cat_name}"); continue

    all_vids = sorted([f for f in os.listdir(source_dir)
                       if f.lower().endswith((".mp4",".avi",".mov",".mkv"))])
    if len(all_vids) >= 10:
        step   = len(all_vids) // 10
        sample = [all_vids[i*step] for i in range(10)]
    else:
        sample = all_vids

    print(f"\n{'='*60}\n   {cat_name} — {len(sample)}/{len(all_vids)}\n{'='*60}")

    for idx, vfile in enumerate(sample, 1):
        vpath   = os.path.join(source_dir, vfile)
        outpath = os.path.join(VIDEOS_OUT_DIR,
                               f"{cat_prefix}_{Path(vfile).stem}_final.avi")
        print(f"\n  [{idx}/{len(sample)}] {vfile}")
        try:
            log, snaps, vid_acc, mp4_out = run_detection(vpath, outpath)
        except Exception as e:
            import traceback; traceback.print_exc(); continue

        for e in log:
            e["category"] = cat_name
            e["video"]    = vfile
        vid_acc["category"] = cat_name
        all_alert_logs.extend(log)
        all_snapshot_frames.extend(snaps)
        all_video_accuracy.append(vid_acc)
        if mp4_out: generated_videos.append((cat_name, vfile, mp4_out))

# ─── Summary ─────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  Videos processed : {len(generated_videos)}")
print(f"  Total alerts     : {len(all_alert_logs)}")
print(f"{'='*60}\n")

sn = sum(v["alerts"] for v in all_video_accuracy if v["category"]=="Snatching")
ns = sum(v["alerts"] for v in all_video_accuracy if v["category"]=="NonSnatching")
cr = sum(v["alerts"] for v in all_video_accuracy if v["category"]=="Crowded")

print(f"  Snatching    : {sn}  ← should be > 0")
print(f"  NonSnatching : {ns}  ← should be low")
print(f"  Crowded      : {cr}  ← should be low")
print(f"  Bike     : {sum(1 for e in all_alert_logs if e.get('trigger')=='bike')}")
print(f"  Grab+run : {sum(1 for e in all_alert_logs if e.get('trigger')=='grab_run')}")
print()

for v in all_video_accuracy:
    ok = ("✅" if v["alerts"] > 0 and v["category"]=="Snatching"
          else "✅" if v["alerts"] == 0 and v["category"]=="NonSnatching"
          else "⚠ ")
    print(f"  {ok} {v['category']:15}| {Path(v['video']).name:42}| alerts={v['alerts']:4}")

# %% [code]
# Cell 22 — Save alert log JSON
phase_log("PHASE 7 — Save Alert Log JSON")

alert_log_path = os.path.join(CONFIG["output_dir"], "zone_violation_alerts.json")
with open(alert_log_path, "w") as f:
    json.dump(all_alert_logs, f, indent=2)
print(f" Alert log saved → {alert_log_path}  ({len(all_alert_logs)} events)")

# %% [code]
# Cell 23 — Diagnostic save_sample_frames (calls commented out by default)
def save_sample_frames(video_path, label, num_frames=6):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open {video_path}")
        return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = [int(total * i / num_frames) for i in range(num_frames)]
    for i, fidx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if not ret:
            continue
        out = os.path.join(CONFIG["output_dir"], f"{label}_frame{i+1}.jpg")
        cv2.imwrite(out, frame)
        print(f"Saved: {out}")
    cap.release()

# save_sample_frames(os.path.join(CONFIG["snatching_dir"], "SN_01.mp4"), "SN_01")
# save_sample_frames(os.path.join(CONFIG["non_snatching_dir"], "NS_38.mp4"), "NS_38_check")

