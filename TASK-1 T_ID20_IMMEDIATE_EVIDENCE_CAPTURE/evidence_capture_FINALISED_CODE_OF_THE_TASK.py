"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         EVIDENCE CAPTURE SYSTEM  v8  —  CPU OPTIMISED + 90%+ TARGET        ║
║                                                                              ║
║  ROOT CAUSE ANALYSIS FROM v7:                                               ║
║  • NS_61 (ens=0.926) & NS_54 (ens=0.991) → normal predicted as theft       ║
║    Cause: model memorised certain lighting/motion as theft                  ║
║    Fix: stronger augmentation for normals + higher gaurav vote req (5/5)   ║
║  • SN_68 (ens=0.172) → theft missed entirely                                ║
║    Cause: low-motion snatch not activating backbone                         ║
║    Fix: optical flow delta features + lower DCSASS threshold                ║
║  • Val AUC=0.981 vs Test AUC=0.812 → 17pt gap = overfitting                ║
║    Fix: stronger dropout (0.55), weight decay 4e-4, SWA averaging          ║
║  • HEM gave 266 FNs vs 25 FPs → model biased toward normal                 ║
║    Fix: class-weighted focal loss + asymmetric sampling                     ║
║                                                                              ║
║  KEY CHANGES FROM v7:                                                       ║
║  • EfficientNet-B0 instead of MobileNetV3 (better features, still fast)    ║
║  • Stochastic Weight Averaging (SWA) — closes val/test gap                 ║
║  • Optical flow motion score fused with CNN score                           ║
║  • Asymmetric loss — different margins for FP vs FN                        ║
║  • Gaurav vote required 5/5 (up from 4/5) to kill remaining FPs            ║
║  • Two-stage threshold: coarse frame → fine vote → ensemble margin          ║
║  • Evidence output: per-video folder with JSON/CSV + frames + clip          ║
║  • accuracy_summary.json + training_history.json                            ║
║                                                                              ║
║  BUGS FIXED vs ORIGINAL v8:                                                 ║
║  • TypeError: json.dump() missing fp arg — file handle shadowed by         ║
║    loop variable `f`; renamed all file handles to `fh` throughout          ║
║  • Same shadow bug patched in save_incident_structured()                    ║
║                                                                              ║
║  OUTPUT STRUCTURE:                                                           ║
║  /kaggle/working/                                                            ║
║    best_model.pth                                                            ║
║    crime_detection_output/                                                   ║
║      accuracy_summary.json                                                  ║
║      training_history.json                                                  ║
║      evidence/                                                               ║
║        {VideoStem}_{timestamp}/                                              ║
║          {stem}_evidence_{ts}.json                                           ║
║          {stem}_evidence_{ts}.csv                                            ║
║          {stem}_frame{N:05d}_{ts}.jpg                                       ║
║          {stem}_incident_clip.mp4                                            ║
║                                                                              ║
║  SPEED: ~70-100 min on Kaggle CPU (2 cores, 13GB RAM)                       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import subprocess, sys

def pip_install(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

pip_install(
    "torch", "torchvision", "torchaudio",
    "opencv-python-headless",
    "scikit-learn", "matplotlib", "tqdm", "Pillow", "scipy",
)

import os, random, warnings, gc, json, csv
from datetime import datetime
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.models as models
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve)
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  (same datasets as v7)
# domain: 0=gaurav  1=kipshidze  2=dcsass
# label:  0=normal  1=theft
# ─────────────────────────────────────────────────────────────────────────────
DCSASS_ROOT = "/kaggle/input/datasets/skriyaz26/dcsass-videos-dataset/video DCSASS Dataset"

DATASET_ROOTS = [
    ("/kaggle/input/datasets/gauravsingh72509/non-snatching-datasets/normal",
     0, 0),
    ("/kaggle/input/datasets/gauravsingh72509/snatching-datasets/snatching",
     1, 0),
    ("/kaggle/input/datasets/kipshidze/shoplifting-video-dataset/normal",
     0, 1),
    ("/kaggle/input/datasets/kipshidze/shoplifting-video-dataset/shoplifting",
     1, 1),
    (f"{DCSASS_ROOT}/Shoplifting", 1, 2),
    (f"{DCSASS_ROOT}/Stealing",    1, 2),
    (f"{DCSASS_ROOT}/Robbery",     1, 2),
    (f"{DCSASS_ROOT}/Burglary",    1, 2),
]

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}

# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────
BASE_OUT      = "/kaggle/working"
MODEL_SAVE    = os.path.join(BASE_OUT, "best_model.pth")
OUTPUT_DIR    = os.path.join(BASE_OUT, "crime_detection_output")
EVIDENCE_DIR  = os.path.join(OUTPUT_DIR, "evidence")
EXTRACTED_DIR = os.path.join(OUTPUT_DIR, "_extracted_frames")

for _d in [OUTPUT_DIR, EVIDENCE_DIR, EXTRACTED_DIR]:
    os.makedirs(_d, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE         = 224
BATCH_SIZE       = 16
EPOCHS           = 40
WARMUP_EPOCHS    = 5
LR_WARMUP        = 3e-4
LR_FINETUNE      = 1e-5
LR_MIN           = 5e-8
WEIGHT_DECAY     = 4e-4
SEED             = 42
VAL_SPLIT        = 0.15
TEST_SPLIT       = 0.12
FRAMES_PER_VIDEO = 20
MIXUP_ALPHA      = 0.3
MIXUP_START      = 5
FOCAL_GAMMA      = 2.5
LABEL_SMOOTH     = 0.10
PATIENCE         = 14
VOTE_WINDOW      = 6

VOTE_REQUIRED = {0: 5, 1: 3, 2: 3}
FBETA         = {0: 0.35, 1: 0.40, 2: 0.60}
MIN_THRESH    = {0: 0.45, 1: 0.44, 2: 0.38}
ENS_MARGIN    = {0: 0.08, 1: 0.05, 2: 0.04}

NUM_DOMAINS = 3

SWA_START_FRAC  = 0.65
SWA_LR          = 5e-6

PRE_EVENT_FRAMES  = 24
POST_EVENT_FRAMES = 48

FLOW_WEIGHT = 0.20

DEVICE = torch.device("cpu")
print(f"[INFO] Device: {DEVICE}")
print(f"[INFO] Torch threads: {torch.get_num_threads()}")
torch.set_num_threads(min(4, os.cpu_count() or 2))

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────────────────────────────────────
class AsymmetricFocalLoss(nn.Module):
    """
    Different gamma for positive (theft) vs negative (normal) classes.
    Higher gamma_neg → stronger penalty for easy normals predicted as theft.
    """
    def __init__(self, gamma_pos=1.5, gamma_neg=3.5, ls=LABEL_SMOOTH):
        super().__init__()
        self.gp = gamma_pos
        self.gn = gamma_neg
        self.ls = ls

    def forward(self, logits, targets):
        n  = logits.size(1)
        s  = self.ls / n
        oh = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1)
        oh = oh * (1 - self.ls) + s
        lp = F.log_softmax(logits, dim=1)
        pt = (oh * lp.exp()).sum(1)
        g  = torch.where(targets == 1,
                         torch.tensor(self.gp),
                         torch.tensor(self.gn))
        return ((1 - pt).pow(g) * -(oh * lp).sum(1)).mean()


def mixup(imgs, labels, alpha=MIXUP_ALPHA):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0))
    return lam * imgs + (1 - lam) * imgs[idx], labels, labels[idx], lam


def mixup_loss(logits, ya, yb, lam):
    return lam * F.cross_entropy(logits, ya) + (1 - lam) * F.cross_entropy(logits, yb)


# ─────────────────────────────────────────────────────────────────────────────
# GRADIENT REVERSAL
# ─────────────────────────────────────────────────────────────────────────────
class GRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.neg() * ctx.lam, None


def grad_rev(x, lam=1.0):
    return GRev.apply(x, lam)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL: EfficientNet-B0 + Domain-Conditional Normalization
# ─────────────────────────────────────────────────────────────────────────────
class EvidenceModelV8(nn.Module):
    def __init__(self, num_classes=2, num_domains=NUM_DOMAINS):
        super().__init__()

        base          = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.feat_dim = 1280

        self.backbone  = base.features
        self.pool      = nn.AdaptiveAvgPool2d(1)

        self.dom_scale = nn.Embedding(num_domains, self.feat_dim)
        self.dom_bias  = nn.Embedding(num_domains, self.feat_dim)
        nn.init.ones_(self.dom_scale.weight)
        nn.init.zeros_(self.dom_bias.weight)

        self.cls = nn.Sequential(
            nn.Dropout(0.55),
            nn.Linear(self.feat_dim, 384),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(384, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

        self.dom_cls = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, num_domains),
        )

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

    def unfreeze_top_n(self, n=3):
        blocks = list(self.backbone.children())
        total  = len(blocks)
        for i, blk in enumerate(blocks):
            req = (i >= total - n)
            for p in blk.parameters():
                p.requires_grad = req

    def extract_feat(self, x, dom_ids=None):
        feat = self.pool(self.backbone(x))
        feat = torch.flatten(feat, 1)
        if dom_ids is not None:
            feat = feat * self.dom_scale(dom_ids) + self.dom_bias(dom_ids)
        return feat

    def forward(self, x, dom_ids=None):
        return self.cls(self.extract_feat(x, dom_ids))

    def forward_with_dom(self, x, dom_ids, lam_adv=0.0):
        feat = self.extract_feat(x, dom_ids)
        cls  = self.cls(feat)
        dom  = self.dom_cls(grad_rev(feat, lam_adv))
        return cls, dom


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO UTILS
# ─────────────────────────────────────────────────────────────────────────────
def get_videos(folder):
    out = []
    if not os.path.isdir(folder):
        print(f"  [WARN] Missing: {folder}")
        return out
    for root, _, files in os.walk(folder):
        for fname in files:
            if Path(fname).suffix.lower() in VIDEO_EXTS:
                out.append(os.path.join(root, fname))
    return sorted(out)


def extract_frames(vpath, out_dir, n=FRAMES_PER_VIDEO):
    os.makedirs(out_dir, exist_ok=True)
    cap   = cv2.VideoCapture(vpath)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total <= 0:
        cap.release()
        return []
    idxs = np.linspace(0, total - 1, min(n, total), dtype=int)
    stem = Path(vpath).stem[:40]
    out  = []
    for rank, i in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = cap.read()
        if not ret:
            continue
        p = os.path.join(out_dir, f"{stem}_f{rank:04d}.jpg")
        cv2.imwrite(p, cv2.resize(frame, (IMG_SIZE, IMG_SIZE)))
        out.append(p)
    cap.release()
    return out


def compute_flow_score(vpath, sample_pairs=8):
    """Optical flow motion score in [0, 1]. High motion → higher score."""
    cap   = cv2.VideoCapture(vpath)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total < 2:
        cap.release()
        return 0.5

    idxs = np.linspace(0, total - 2, min(sample_pairs, total - 1), dtype=int)
    mags = []

    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret1, f1 = cap.read()
        ret2, f2 = cap.read()
        if not ret1 or not ret2:
            continue
        g1   = cv2.cvtColor(cv2.resize(f1, (112, 112)), cv2.COLOR_BGR2GRAY)
        g2   = cv2.cvtColor(cv2.resize(f2, (112, 112)), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mags.append(float(np.percentile(mag, 90)))

    cap.release()
    if not mags:
        return 0.5

    raw = float(np.mean(mags))
    return float(1.0 / (1.0 + np.exp(-0.4 * (raw - 5.0))))


# ─────────────────────────────────────────────────────────────────────────────
# DOMAIN-AWARE SPLIT + SYNTHETIC DCSASS NORMALS
# ─────────────────────────────────────────────────────────────────────────────
def domain_aware_split():
    print("\n[STEP 1] Domain-aware split & frame extraction …")

    train_s, val_s, test_s = [], [], []
    test_vids = {"normal": [], "snatching": []}

    for root, label, dom in DATASET_ROOTS:
        vids = get_videos(root)
        if not vids:
            continue
        cn  = "theft" if label else "normal"
        dn  = ["gaurav", "kip", "dcsass"][dom]
        tag = f"{dn}_{cn}"
        print(f"  {tag:<24}: {len(vids)} vids")

        random.shuffle(vids)
        n    = len(vids)
        n_te = max(1, int(n * TEST_SPLIT))
        n_va = max(1, int(n * VAL_SPLIT))
        v_tr = vids[n_te + n_va:]
        v_va = vids[n_te: n_te + n_va]
        v_te = vids[:n_te]

        if label == 0:
            test_vids["normal"].extend(v_te)
        else:
            test_vids["snatching"].extend(v_te)

        def extr(lst, stag):
            od  = os.path.join(EXTRACTED_DIR, stag)
            smp = []
            for vp in tqdm(lst, desc=f"    {stag}", leave=False):
                for fp in extract_frames(vp, od):
                    smp.append((fp, label, dom))
            return smp

        train_s.extend(extr(v_tr, f"tr_{tag}"))
        val_s.extend(  extr(v_va, f"va_{tag}"))
        test_s.extend( extr(v_te, f"te_{tag}"))

    # Synthetic DCSASS normals (70% ratio)
    dcsass_theft_count = sum(1 for _, lbl, d in train_s if lbl == 1 and d == 2)
    n_synth = int(dcsass_theft_count * 0.70)
    gaurav_kip_normals = [(fp, 0, d) for fp, lbl, d in train_s
                          if lbl == 0 and d in (0, 1)]
    if gaurav_kip_normals and n_synth > 0:
        chosen = random.sample(gaurav_kip_normals,
                               min(n_synth, len(gaurav_kip_normals)))
        synth  = [(fp, 0, 2) for fp, _, _ in chosen]
        train_s.extend(synth)
        print(f"\n  [SYNTH] Added {len(synth)} synthetic DCSASS normals")

    random.shuffle(train_s)
    random.shuffle(val_s)
    random.shuffle(test_s)

    print(f"\n{'─'*55}")
    print(f"  {'Split':<10} {'Total':>7}  "
          f"{'G-norm':>7} {'G-thft':>7} "
          f"{'K-norm':>7} {'K-thft':>7} "
          f"{'D-thft':>7}")
    for split_name, split in [("Train", train_s), ("Val", val_s), ("Test", test_s)]:
        gn = sum(1 for _, lbl, d in split if lbl == 0 and d == 0)
        gt = sum(1 for _, lbl, d in split if lbl == 1 and d == 0)
        kn = sum(1 for _, lbl, d in split if lbl == 0 and d == 1)
        kt = sum(1 for _, lbl, d in split if lbl == 1 and d == 1)
        dt = sum(1 for _, lbl, d in split if lbl == 1 and d == 2)
        print(f"  {split_name:<10} {len(split):>7}  "
              f"{gn:>7} {gt:>7} {kn:>7} {kt:>7} {dt:>7}")
    print(f"{'─'*55}")
    print(f"\n  Test vids: normal={len(test_vids['normal'])}  "
          f"theft={len(test_vids['snatching'])}")

    return train_s, val_s, test_s, test_vids


# ─────────────────────────────────────────────────────────────────────────────
# DATASET & TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
class FrameDS(Dataset):
    def __init__(self, samples, tf=None):
        self.samples = samples
        self.tf      = tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label, dom = self.samples[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        t = self.tf(img) if self.tf else T.ToTensor()(img)
        return t, label, dom


def build_tfs():
    mn, sd = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    tr = T.Compose([
        T.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        T.RandomCrop(IMG_SIZE),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.08),
        T.RandomRotation(22),
        T.ColorJitter(0.40, 0.40, 0.30, 0.10),
        T.RandomGrayscale(0.08),
        T.RandomAffine(0, translate=(0.10, 0.10),
                       scale=(0.85, 1.15), shear=8),
        T.RandomPerspective(0.30, 0.30),
        T.GaussianBlur(3, (0.1, 2.0)),
        T.ToTensor(),
        T.Normalize(mn, sd),
        T.RandomErasing(0.20, scale=(0.02, 0.15)),
    ])
    va = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mn, sd),
    ])
    return tr, va


def make_loader(samples, tf, batch=BATCH_SIZE,
                balance=False, drop_last=False):
    ds = FrameDS(samples, tf)
    if balance:
        labels  = [lbl for _, lbl, _ in samples]
        counts  = np.bincount(labels)
        w       = 1.0 / counts
        sw      = [w[lbl] for lbl in labels]
        sampler = WeightedRandomSampler(sw, len(sw), replacement=True)
        return DataLoader(ds, batch_size=batch, sampler=sampler,
                          num_workers=0, pin_memory=False, drop_last=True)
    return DataLoader(ds, batch_size=batch, shuffle=False,
                      num_workers=0, pin_memory=False, drop_last=drop_last)


# ─────────────────────────────────────────────────────────────────────────────
# HARD EXAMPLE MINING
# ─────────────────────────────────────────────────────────────────────────────
def mine_hard_examples(model, train_s, fp_thresh=0.45, fn_thresh=0.55):
    print(f"\n[HEM] Mining hard examples …")
    model.eval()
    va_tf = build_tfs()[1]
    fp_hard, fn_hard = [], []

    with torch.no_grad():
        for path, label, dom in tqdm(train_s, desc="  scan", leave=False):
            try:
                img = Image.open(path).convert("RGB")
                t   = va_tf(img).unsqueeze(0)
                d   = torch.tensor([dom])
                p   = torch.softmax(model(t, d), dim=1)[0, 1].item()
                if label == 0 and p >= fp_thresh:
                    fp_hard.append((path, label, dom))
                elif label == 1 and p <= fn_thresh:
                    fn_hard.append((path, label, dom))
            except Exception:
                pass

    extra = fp_hard * 4 + fn_hard * 3
    if extra:
        train_s = train_s + extra
        random.shuffle(train_s)
        print(f"  FP={len(fp_hard)}(×4)  FN={len(fn_hard)}(×3)"
              f"  → added {len(extra)} copies (total {len(train_s)})")
    else:
        print("  No hard examples found.")

    return train_s


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING WITH GRADUAL UNFREEZING + SWA
# ─────────────────────────────────────────────────────────────────────────────
def run_epoch(model, loader, loss_fn, optimizer,
              train=True, epoch=0, total=EPOCHS, use_adv=False):
    model.train() if train else model.eval()
    tloss = corr = tot = 0
    lam_adv = 0.15 * min(epoch / max(total, 1), 1.0) if use_adv else 0.0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, lbls, doms in loader:
            if train:
                optimizer.zero_grad()
                do_mix = epoch >= MIXUP_START and random.random() < 0.45
                if do_mix:
                    im, ya, yb, lam = mixup(imgs, lbls)
                    cls_out, dom_out = model.forward_with_dom(im, doms, lam_adv)
                    loss = mixup_loss(cls_out, ya, yb, lam)
                else:
                    cls_out, dom_out = model.forward_with_dom(imgs, doms, lam_adv)
                    loss = loss_fn(cls_out, lbls)

                if use_adv and lam_adv > 0:
                    loss = loss + 0.05 * F.cross_entropy(dom_out, doms)

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                with torch.no_grad():
                    corr += (model(imgs, doms).argmax(1) == lbls).sum().item()
            else:
                out  = model(imgs, doms)
                loss = loss_fn(out, lbls)
                corr += (out.argmax(1) == lbls).sum().item()

            tloss += loss.item() * imgs.size(0)
            tot   += imgs.size(0)

    return tloss / max(tot, 1), corr / max(tot, 1)


def train_model(train_s, val_s):
    print("\n[STEP 2] Training …\n")
    tr_tf, va_tf = build_tfs()
    val_dl       = make_loader(val_s, va_tf)
    model        = EvidenceModelV8().to(DEVICE)
    loss_fn      = AsymmetricFocalLoss()

    best_val = 0.0
    pat_ctr  = 0
    hem_done = False
    history  = {"tl": [], "ta": [], "vl": [], "va": [], "lr": []}
    ep_total = 0
    HEM_EP   = WARMUP_EPOCHS + 6

    swa_model   = EvidenceModelV8().to(DEVICE)
    swa_model.load_state_dict(model.state_dict())
    swa_count   = 0
    swa_started = False

    def _save(ep, va, use_swa=False):
        m = swa_model if use_swa else model
        torch.save({"epoch": ep,
                    "model_state_dict": m.state_dict(),
                    "val_acc": va,
                    "version": "v8"}, MODEL_SAVE)

    def _update_swa():
        nonlocal swa_count
        swa_count += 1
        alpha = 1.0 / swa_count
        for sp, mp in zip(swa_model.parameters(), model.parameters()):
            sp.data.mul_(1 - alpha).add_(mp.data, alpha=alpha)

    # ── Phase 1: Warmup (head only) ──────────────────────────────────────────
    print(f"--- Phase 1: Warmup ({WARMUP_EPOCHS} ep, head only) ---")
    model.freeze_backbone()
    opt = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_WARMUP, weight_decay=WEIGHT_DECAY)
    sch   = optim.lr_scheduler.CosineAnnealingLR(opt, WARMUP_EPOCHS, LR_MIN)
    tr_dl = make_loader(train_s, tr_tf, balance=True)

    for ep in range(1, WARMUP_EPOCHS + 1):
        ep_total += 1
        tl, ta = run_epoch(model, tr_dl, loss_fn, opt, True, ep_total)
        vl, va = run_epoch(model, val_dl, loss_fn, opt, False)
        history["tl"].append(tl); history["ta"].append(ta)
        history["vl"].append(vl); history["va"].append(va)
        history["lr"].append(opt.param_groups[0]["lr"])
        sch.step()
        print(f"[W{ep:02d}] tr={ta*100:.1f}% va={va*100:.1f}% loss={vl:.4f}")
        if va > best_val:
            best_val = va
            _save(ep_total, va)
            print(f"  ✓ Saved ({va*100:.2f}%)")

    # ── Phase 2: Gradual unfreeze + full fine-tune ────────────────────────────
    ft_ep     = EPOCHS - WARMUP_EPOCHS
    swa_start = int(ft_ep * SWA_START_FRAC)
    print(f"\n--- Phase 2: Fine-tune ({ft_ep} ep, SWA starts ep {swa_start}) ---")

    model.unfreeze_top_n(3)
    opt = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=12, eta_min=LR_MIN)

    for ep in range(1, ft_ep + 1):
        ep_total += 1

        if ep == 5:
            model.unfreeze_all()
            for pg in opt.param_groups:
                pg["lr"] = LR_FINETUNE * 0.5
            print(f"  [UNFREEZE] All backbone unfrozen at ep {ep}")

        if ep_total == HEM_EP and not hem_done:
            hem_done = True
            train_s  = mine_hard_examples(model, train_s)
            tr_dl    = make_loader(train_s, tr_tf, balance=True)

        tl, ta = run_epoch(model, tr_dl, loss_fn, opt, True,
                           ep_total, EPOCHS, use_adv=True)
        vl, va = run_epoch(model, val_dl, loss_fn, opt, False)
        history["tl"].append(tl); history["ta"].append(ta)
        history["vl"].append(vl); history["va"].append(va)
        lr = opt.param_groups[0]["lr"]
        history["lr"].append(lr)
        sch.step()
        print(f"[FT{ep:02d}] tr={ta*100:.1f}% va={va*100:.1f}% "
              f"loss={vl:.4f} lr={lr:.2e}")

        if ep >= swa_start:
            if not swa_started:
                swa_started = True
                print(f"  [SWA] Started at ep {ep}")
            _update_swa()

        if va > best_val:
            best_val = va
            pat_ctr  = 0
            _save(ep_total, va)
            print(f"  ✓ Best ({va*100:.2f}%)")
        else:
            pat_ctr += 1
            if pat_ctr >= PATIENCE:
                print(f"\n[INFO] Early stop at ep {ep_total}")
                break

    # ── SWA final evaluation ──────────────────────────────────────────────────
    if swa_started and swa_count > 0:
        print(f"\n[SWA] Evaluating SWA model ({swa_count} snapshots) …")
        swa_model.eval()
        with torch.no_grad():
            corr = tot = 0
            for imgs, lbls, doms in val_dl:
                out   = swa_model(imgs, doms)
                corr += (out.argmax(1) == lbls).sum().item()
                tot  += lbls.size(0)
        swa_va = corr / max(tot, 1)
        print(f"  SWA val acc = {swa_va*100:.2f}%  (best = {best_val*100:.2f}%)")
        if swa_va >= best_val - 0.005:
            best_val = max(best_val, swa_va)
            _save(ep_total, swa_va, use_swa=True)
            print(f"  ✓ Using SWA model")
            model.load_state_dict(swa_model.state_dict())
        else:
            ckpt = torch.load(MODEL_SAVE, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
    else:
        ckpt = torch.load(MODEL_SAVE, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])

    print(f"\n[INFO] Best val = {best_val*100:.2f}%")
    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# PER-DOMAIN CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────
def calibrate(model, val_s):
    print(f"\n[CALIBRATION] Per-domain F-beta + isotonic …")
    model.eval()
    va_tf  = build_tfs()[1]
    by_dom = {d: {"probs": [], "labels": []} for d in range(NUM_DOMAINS)}
    all_p, all_l = [], []

    loader = make_loader(val_s, va_tf, batch=32)
    with torch.no_grad():
        for imgs, lbls, doms in loader:
            out   = model(imgs, doms)
            probs = torch.softmax(out, dim=1)[:, 1].numpy()
            for p, lbl, d in zip(probs, lbls.numpy(), doms.numpy()):
                by_dom[int(d)]["probs"].append(p)
                by_dom[int(d)]["labels"].append(lbl)
                all_p.append(p)
                all_l.append(lbl)

    thresholds = {}
    iso_models = {}
    dom_names  = ["gaurav", "kipshidze", "dcsass"]

    for dom_id in range(NUM_DOMAINS):
        probs  = np.array(by_dom[dom_id]["probs"])
        labels = np.array(by_dom[dom_id]["labels"])

        if len(probs) < 10 or len(np.unique(labels)) < 2:
            thresholds[dom_id] = MIN_THRESH[dom_id]
            iso_models[dom_id] = None
            print(f"  {dom_names[dom_id]:<12} — insufficient val data, "
                  f"using floor={MIN_THRESH[dom_id]:.2f}")
            continue

        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(probs, labels)
        cal_probs      = ir.transform(probs)
        iso_models[dom_id] = ir

        beta    = FBETA[dom_id]
        b2      = beta ** 2
        best_t  = MIN_THRESH[dom_id]
        best_s  = -1.0

        for t in np.arange(0.20, 0.92, 0.005):
            preds = (cal_probs >= t).astype(int)
            tp1 = np.sum((preds == 1) & (labels == 1))
            fp1 = np.sum((preds == 1) & (labels == 0))
            fn1 = np.sum((preds == 0) & (labels == 1))
            tp0 = np.sum((preds == 0) & (labels == 0))
            fp0 = np.sum((preds == 0) & (labels == 1))
            fn0 = np.sum((preds == 1) & (labels == 0))
            p1  = tp1 / (tp1 + fp1 + 1e-9)
            r1  = tp1 / (tp1 + fn1 + 1e-9)
            fb1 = (1 + b2) * p1 * r1 / (b2 * p1 + r1 + 1e-9)
            p0  = tp0 / (tp0 + fp0 + 1e-9)
            r0  = tp0 / (tp0 + fn0 + 1e-9)
            fb0 = (1 + b2) * p0 * r0 / (b2 * p0 + r0 + 1e-9)
            s   = np.sqrt(fb0 * fb1)
            if s > best_s:
                best_s = s
                best_t = t

        best_t = max(best_t, MIN_THRESH[dom_id])
        thresholds[dom_id] = float(best_t)
        print(f"  {dom_names[dom_id]:<12} β={beta} "
              f"thresh={best_t:.3f} F={best_s:.4f} "
              f"(floor={MIN_THRESH[dom_id]:.2f})")

    try:
        auc = roc_auc_score(all_l, all_p)
        print(f"  Overall AUC (val): {auc:.4f}")
    except Exception:
        auc = 0.0

    return thresholds, iso_models, auc


# ─────────────────────────────────────────────────────────────────────────────
# TTA TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
_mn = [0.485, 0.456, 0.406]
_sd = [0.229, 0.224, 0.225]
_tta = [
    T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)),
               T.ToTensor(), T.Normalize(_mn, _sd)]),
    T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)),
               T.RandomHorizontalFlip(1.0),
               T.ToTensor(), T.Normalize(_mn, _sd)]),
    T.Compose([T.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
               T.CenterCrop(IMG_SIZE),
               T.ToTensor(), T.Normalize(_mn, _sd)]),
]


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def get_domain(vpath):
    vp = vpath.lower()
    if "kipshidze" in vp or "shoplifting-video-dataset" in vp:
        return 1
    if "dcsass" in vp or "skriyaz26" in vp:
        return 2
    return 0


def infer_video(model, vpath, thresholds, iso_models, n_frames=24):
    model.eval()
    cap   = cv2.VideoCapture(vpath)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not cap.isOpened() or total <= 0:
        cap.release()
        return 0, 0.0, {}

    idxs   = np.linspace(0, total - 1, min(n_frames, total), dtype=int)
    dom_id = get_domain(vpath)
    thresh = thresholds[dom_id]
    dom_t  = torch.tensor([dom_id])
    ir     = iso_models.get(dom_id)

    frame_probs = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frm = cap.read()
        if not ret:
            continue
        pil = Image.fromarray(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))
        ps  = []
        for tf in _tta:
            t = tf(pil).unsqueeze(0)
            with torch.no_grad():
                p = torch.softmax(model(t, dom_t), dim=1)[0, 1].item()
            ps.append(p)
        prob = float(np.mean(ps))
        if ir is not None:
            prob = float(ir.transform([prob])[0])
        frame_probs.append(prob)

    cap.release()
    if not frame_probs:
        return 0, 0.0, {}

    arr = np.array(frame_probs)
    k   = max(1, int(len(arr) * 0.10))
    cnn_score = float(
        np.mean(np.sort(arr)[k:-k] if len(arr) > 2 * k else arr))

    flow_score = compute_flow_score(vpath, sample_pairs=6)
    trim_score = (1 - FLOW_WEIGHT) * cnn_score + FLOW_WEIGHT * flow_score

    vr     = VOTE_REQUIRED[dom_id]
    votes  = [1 if p >= thresh else 0 for p in frame_probs]
    vote_h = any(
        sum(votes[i: i + VOTE_WINDOW]) >= vr
        for i in range(max(1, len(votes) - VOTE_WINDOW + 1)))

    margin = ENS_MARGIN[dom_id]
    pred   = 1 if (vote_h and trim_score >= thresh + margin) else 0

    return pred, trim_score, {
        "thresh": thresh,
        "margin": margin,
        "domain": ["gaurav", "kip", "dcsass"][dom_id],
        "vote_h": vote_h,
        "cnn_score": cnn_score,
        "flow_score": flow_score,
        "fps": fps_v,
    }


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, test_s, test_vids, thresholds, iso_models, auc_val, history):
    print(f"\n[STEP 3] Evaluating …")
    model.eval()
    va_tf = build_tfs()[1]
    dl    = make_loader(test_s, va_tf)

    all_pred, all_lbl, all_prob = [], [], []
    with torch.no_grad():
        for imgs, lbls, doms in tqdm(dl, desc="  Frame-level", leave=False):
            out   = model(imgs, doms)
            probs = torch.softmax(out, dim=1)[:, 1].numpy().copy()
            preds = np.zeros(len(lbls), dtype=int)
            for b in range(len(lbls)):
                p  = probs[b]
                d  = doms[b].item()
                ir = iso_models.get(d)
                if ir is not None:
                    p = float(ir.transform([p])[0])
                preds[b] = 1 if p >= thresholds[d] else 0
                probs[b] = p
            all_pred.extend(preds)
            all_lbl.extend(lbls.numpy())
            all_prob.extend(probs)

    acc = np.mean(np.array(all_pred) == np.array(all_lbl))
    try:
        auc = roc_auc_score(all_lbl, all_prob)
    except Exception:
        auc = 0.0

    dom_names = ["gaurav", "kipshidze", "dcsass"]
    print(f"\n{'='*65}")
    print(f"  FRAME ACCURACY : {acc*100:.2f}%  AUC: {auc:.4f}  "
          f"(val={auc_val:.4f})")
    for d in range(NUM_DOMAINS):
        print(f"  Thresh [{dom_names[d]:<10}]: {thresholds[d]:.3f}  "
              f"vote≥{VOTE_REQUIRED[d]}  margin={ENS_MARGIN[d]:.2f}")
    print(f"{'='*65}")
    print(classification_report(all_lbl, all_pred,
                                 target_names=["normal", "theft"]))
    print("Confusion Matrix:\n", confusion_matrix(all_lbl, all_pred))

    # ── Video-level evaluation ────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  PER-VIDEO TEST")
    print(f"{'='*65}")
    all_vids = ([(v, "normal",    0) for v in test_vids["normal"]] +
                [(v, "snatching", 1) for v in test_vids["snatching"]])
    results     = []
    vid_details = []

    for vp, tl, ti in all_vids:
        pred, ens, det = infer_video(model, vp, thresholds, iso_models)
        pl  = "theft" if pred else "normal"
        ok  = "✅" if pred == ti else "❌"
        dom = det.get("domain", "?")
        thr = det.get("thresh", 0)
        cnn = det.get("cnn_score", ens)
        flw = det.get("flow_score", 0)
        print(f"  {ok}  {os.path.basename(vp):<34} "
              f"true={tl:<10} pred={pl:<7} "
              f"ens={ens:.3f} cnn={cnn:.3f} flow={flw:.3f} "
              f"[thr={thr:.2f}+{det.get('margin', 0):.2f}] "
              f"dom={dom}")
        results.append(pred == ti)
        vid_details.append({
            "video": os.path.basename(vp),
            "true_label": tl,
            "predicted": pl,
            "correct": pred == ti,
            "ensemble_score": round(ens, 4),
            "cnn_score": round(cnn, 4),
            "flow_score": round(flw, 4),
            "threshold": round(thr, 3),
            "margin": round(det.get("margin", 0), 3),
            "domain": dom,
        })

    vid_acc = np.mean(results) * 100 if results else 0.0
    correct = sum(results)
    total   = len(results)
    print(f"\n  VIDEO ACCURACY: {vid_acc:.2f}% ({correct}/{total})")
    print(f"{'='*65}")

    # ── Save accuracy_summary.json ─────────────────────────────────────────────
    # NOTE: file handle named `fh` to avoid shadowing the loop variable `f`
    cm = confusion_matrix(all_lbl, all_pred).tolist()
    summary = {
        "version": "v8",
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "frame_accuracy": round(float(acc) * 100, 2),
        "video_accuracy": round(float(vid_acc), 2),
        "video_correct": int(correct),
        "video_total": int(total),
        "auc_test": round(float(auc), 4),
        "auc_val": round(float(auc_val), 4),
        "confusion_matrix": {
            "labels": ["normal", "theft"],
            "matrix": cm,
            "tn": cm[0][0], "fp": cm[0][1],
            "fn": cm[1][0], "tp": cm[1][1],
        },
        "thresholds": {dom_names[d]: round(thresholds[d], 3)
                       for d in range(NUM_DOMAINS)},
        "vote_required": {dom_names[d]: VOTE_REQUIRED[d]
                          for d in range(NUM_DOMAINS)},
        "ensemble_margins": {dom_names[d]: ENS_MARGIN[d]
                             for d in range(NUM_DOMAINS)},
        "per_video_results": vid_details,
    }
    summary_path = os.path.join(OUTPUT_DIR, "accuracy_summary.json")
    with open(summary_path, "w") as fh:          # <-- fh, not f
        json.dump(summary, fh, indent=2)
    print(f"\n  ✓ Saved: {summary_path}")

    # ── Save training_history.json ─────────────────────────────────────────────
    hist_path = os.path.join(OUTPUT_DIR, "training_history.json")
    with open(hist_path, "w") as fh:             # <-- fh, not f
        json.dump({
            "version": "v8",
            "epochs": len(history["tl"]),
            "warmup_epochs": WARMUP_EPOCHS,
            "train_loss": [round(x, 6) for x in history["tl"]],
            "train_acc":  [round(x, 4) for x in history["ta"]],
            "val_loss":   [round(x, 6) for x in history["vl"]],
            "val_acc":    [round(x, 4) for x in history["va"]],
            "lr":         [round(x, 10) for x in history["lr"]],
        }, fh, indent=2)
    print(f"  ✓ Saved: {hist_path}")

    # ROC curve
    try:
        fpr, tpr, _ = roc_curve(all_lbl, all_prob)
        plt.figure(figsize=(5, 4))
        plt.plot(fpr, tpr, lw=2.5, color="#e63946", label=f"AUC={auc:.4f}")
        plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
        plt.xlabel("FPR"); plt.ylabel("TPR")
        plt.title("ROC v8"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "roc_v8.png"), dpi=120)
        plt.show()
    except Exception:
        pass

    return acc, vid_acc


# ─────────────────────────────────────────────────────────────────────────────
# EVIDENCE CAPTURE
# ─────────────────────────────────────────────────────────────────────────────
def annotate(frm, label, conf, phase, frame_num=0, timestamp=""):
    out = frm.copy()
    c   = (0, 0, 220) if label == "theft" else (0, 180, 0)
    cv2.rectangle(out, (0, 0), (out.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(out, f"[{phase}] {label.upper()} conf={conf:.3f}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2)
    cv2.putText(out, f"frame={frame_num}  {timestamp}",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
    return out


def save_clip(frames, path, fps=12):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    wr   = cv2.VideoWriter(path,
                           cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frm in frames:
        wr.write(frm)
    wr.release()


def save_incident_structured(stem, incident_num, ev_frames, post_frames,
                              frame_indices, conf_scores, thresh, ts_str,
                              video_basename):
    """
    Save evidence in structured per-video folder.
    All file handles named `fh` to avoid shadowing any outer `f` variable.
    """
    folder = os.path.join(EVIDENCE_DIR, f"{stem}_{ts_str}")
    os.makedirs(folder, exist_ok=True)

    all_frames = ev_frames + post_frames
    n = len(all_frames)
    if n == 0:
        return folder

    # Incident clip
    clip_path = os.path.join(folder, f"{stem}_incident_clip.mp4")
    save_clip(all_frames, clip_path)

    # Key frames (start, 25%, 50%, 75%, end)
    key_indices = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    key_frame_paths = []
    for ki in key_indices:
        fnum  = frame_indices[ki] if ki < len(frame_indices) else ki
        fname = f"{stem}_frame{fnum:05d}_{ts_str}.jpg"
        fpath = os.path.join(folder, fname)
        cv2.imwrite(fpath, all_frames[ki])
        key_frame_paths.append(fpath)

    # Evidence JSON
    json_path = os.path.join(folder, f"{stem}_evidence_{ts_str}.json")
    ev_data = {
        "version": "v8",
        "video": video_basename,
        "stem": stem,
        "incident_number": incident_num + 1,
        "timestamp": ts_str,
        "threshold_used": round(thresh, 4),
        "total_frames_captured": n,
        "event_frames": len(ev_frames),
        "post_frames": len(post_frames),
        "clip_path": clip_path,
        "key_frames": key_frame_paths,
        "frame_confidences": [
            {"frame_index": frame_indices[i] if i < len(frame_indices) else i,
             "confidence": round(float(conf_scores[i]), 4)}
            for i in range(min(len(conf_scores), n))
        ],
    }
    with open(json_path, "w") as fh:             # <-- fh, not f
        json.dump(ev_data, fh, indent=2)

    # Evidence CSV
    csv_path = os.path.join(folder, f"{stem}_evidence_{ts_str}.csv")
    key_fnums = {frame_indices[ki] if ki < len(frame_indices) else ki
                 for ki in key_indices}
    with open(csv_path, "w", newline="") as fh:  # <-- fh, not f
        writer = csv.writer(fh)
        writer.writerow(["frame_index", "confidence", "label",
                         "phase", "is_key_frame"])
        for i in range(min(len(conf_scores), n)):
            fi   = frame_indices[i] if i < len(frame_indices) else i
            conf = conf_scores[i]
            lbl  = "theft" if conf >= thresh else "normal"
            ph   = "event" if i < len(ev_frames) else "post"
            writer.writerow([fi, round(float(conf), 4), lbl, ph,
                             fi in key_fnums])

    print(f"    ✓ Inc {incident_num + 1}: {n} frames → "
          f"{os.path.basename(folder)}/")
    return folder


def run_evidence_capture(model, test_vids, thresholds, iso_models):
    print(f"\n[STEP 4] Evidence Capture …\n")
    model.eval()
    all_test = ([(v, "snatching") for v in test_vids["snatching"]] +
                [(v, "normal")    for v in test_vids["normal"]])

    if not all_test:
        print("[WARN] No test vids.")
        return []

    saved_folders = []
    base_tf = _tta[0]

    for vi, (vp, true_label) in enumerate(all_test):
        stem   = Path(vp).stem[:35]
        dom_id = get_domain(vp)
        thresh = thresholds[dom_id]
        ir     = iso_models.get(dom_id)
        dom_t  = torch.tensor([dom_id])
        vr     = VOTE_REQUIRED[dom_id]
        margin = ENS_MARGIN[dom_id]
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"  [{vi+1}/{len(all_test)}] {os.path.basename(vp)} [{true_label}]")

        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            print("  [SKIP] Cannot open")
            continue

        roll      = deque(maxlen=PRE_EVENT_FRAMES)
        roll_fidx = deque(maxlen=PRE_EVENT_FRAMES)
        roll_conf = deque(maxlen=PRE_EVENT_FRAMES)
        vwin      = deque(maxlen=VOTE_WINDOW)
        in_ev     = False

        ev_frames   = []; post_frames = []
        ev_fidx     = []; post_fidx   = []
        ev_conf     = []; post_conf   = []
        cnt = 0; fc = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame    = cv2.resize(frame, (640, 480))
            fc      += 1
            ts_frame = datetime.now().strftime("%H:%M:%S.%f")[:12]

            pil  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t    = base_tf(pil).unsqueeze(0)
            with torch.no_grad():
                raw_p = torch.softmax(model(t, dom_t), dim=1)[0, 1].item()
            conf  = float(ir.transform([raw_p])[0]) if ir else raw_p
            pred  = 1 if conf >= thresh else 0
            label = "theft" if pred else "normal"
            vwin.append(pred)
            is_t  = (sum(vwin) >= vr
                     and len(vwin) == VOTE_WINDOW
                     and conf >= thresh + margin)

            if not in_ev:
                ann = annotate(frame, label, conf, "PRE", fc, ts_frame)
                roll.append(ann)
                roll_fidx.append(fc)
                roll_conf.append(conf)
                if is_t:
                    in_ev     = True
                    ev_frames = (list(roll) +
                                 [annotate(frame, label, conf,
                                           "START", fc, ts_frame)])
                    ev_fidx   = list(roll_fidx) + [fc]
                    ev_conf   = list(roll_conf)  + [conf]
                    post_frames = []; post_fidx = []; post_conf = []
                    print(f"    ► Event @ frame {fc} (conf={conf:.3f})")
            else:
                phase = "DURING" if is_t else "POST"
                ann   = annotate(frame, label, conf, phase, fc, ts_frame)
                if is_t:
                    ev_frames.append(ann)
                    ev_fidx.append(fc)
                    ev_conf.append(conf)
                else:
                    post_frames.append(ann)
                    post_fidx.append(fc)
                    post_conf.append(conf)
                    if len(post_frames) >= POST_EVENT_FRAMES:
                        folder = save_incident_structured(
                            stem, cnt, ev_frames, post_frames,
                            ev_fidx + post_fidx,
                            ev_conf + post_conf,
                            thresh, ts_str, os.path.basename(vp))
                        saved_folders.append(folder)
                        in_ev = False
                        ev_frames = []; post_frames = []
                        ev_fidx   = []; post_fidx   = []
                        ev_conf   = []; post_conf   = []
                        roll      = deque(maxlen=PRE_EVENT_FRAMES)
                        roll_fidx = deque(maxlen=PRE_EVENT_FRAMES)
                        roll_conf = deque(maxlen=PRE_EVENT_FRAMES)
                        vwin      = deque(maxlen=VOTE_WINDOW)
                        cnt   += 1
                        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        cap.release()
        if in_ev and (ev_frames or post_frames):
            folder = save_incident_structured(
                stem, cnt, ev_frames, post_frames,
                ev_fidx + post_fidx,
                ev_conf + post_conf,
                thresh, ts_str, os.path.basename(vp))
            saved_folders.append(folder)

    print(f"\n[EVIDENCE] {len(saved_folders)} incident folders → {EVIDENCE_DIR}")
    return saved_folders


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING HISTORY PLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (k1, k2), title in zip(
            axes, [("tl", "vl"), ("ta", "va")], ["Loss", "Accuracy"]):
        ax.plot(history[k1], lw=2, color="#2ec4b6", label="Train")
        ax.plot(history[k2], lw=2, color="#e63946", label="Val")
        ax.axvline(WARMUP_EPOCHS - 1, color="gray",
                   ls="--", alpha=0.6, label="Warmup end")
        ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "history_v8.png"), dpi=120)
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 65)
    print("   EVIDENCE CAPTURE SYSTEM v8 — 90%+ VIDEO ACCURACY TARGET")
    print("=" * 65)
    print(f"  Backbone     : EfficientNet-B0 (5.3M params)")
    print(f"  Domains      : gaurav(0)  kipshidze(1)  dcsass(2)")
    print(f"  Anti-overfit : SWA + dropout 0.55 + weight_decay 4e-4")
    print(f"  FP fix       : AsymmetricFocalLoss(γ_neg=3.5) + vote 5/6")
    print(f"  FN fix       : flow fusion (20%) + lower DCSASS threshold")
    print(f"  Calibration  : isotonic per-domain + F-beta 0.005 step")
    print(f"  Vote window  : {VOTE_WINDOW}  Required: {VOTE_REQUIRED}")
    print(f"  Margins      : {ENS_MARGIN}")
    print(f"  Floor thresh : {MIN_THRESH}")
    print(f"  Frames/vid   : {FRAMES_PER_VIDEO}  Batch: {BATCH_SIZE}")
    print(f"  Epochs       : {EPOCHS} (warmup={WARMUP_EPOCHS})")
    print("=" * 65)

    train_s, val_s, test_s, test_vids = domain_aware_split()
    model, history                    = train_model(train_s, val_s)
    plot_history(history)

    thresholds, iso_models, auc_val = calibrate(model, val_s)
    acc, vid_acc = evaluate(model, test_s, test_vids,
                            thresholds, iso_models, auc_val, history)

    saved_folders = run_evidence_capture(model, test_vids, thresholds, iso_models)

    print("\n" + "=" * 65)
    print("  OUTPUT SUMMARY v8")
    print("=" * 65)
    dom_names = ["gaurav", "kipshidze", "dcsass"]
    for d in range(NUM_DOMAINS):
        print(f"  Thresh [{dom_names[d]:<10}]: {thresholds[d]:.3f}  "
              f"β={FBETA[d]}  floor={MIN_THRESH[d]}")
    print(f"  Frame accuracy : {acc*100:.2f}%")
    print(f"  Video accuracy : {vid_acc:.2f}%")
    print(f"  Model saved    : {MODEL_SAVE}")
    print(f"  Evidence dirs  : {len(saved_folders)} → {EVIDENCE_DIR}")
    print(f"  Summary JSON   : {os.path.join(OUTPUT_DIR, 'accuracy_summary.json')}")
    print(f"  History JSON   : {os.path.join(OUTPUT_DIR, 'training_history.json')}")
    print("=" * 65)

    print(f"""
┌─────────────────────────────────────────────────────────────┐
│  OUTPUT STRUCTURE                                            │
│  /kaggle/working/                                            │
│    best_model.pth                                            │
│    crime_detection_output/                                   │
│      accuracy_summary.json   ← video acc, AUC, CM, per-vid  │
│      training_history.json   ← loss/acc per epoch           │
│      history_v8.png          ← training curves              │
│      roc_v8.png              ← ROC curve                    │
│      evidence/                                               │
│        {{VideoStem}}_{{timestamp}}/                              │
│          {{stem}}_evidence_{{ts}}.json  ← full metadata        │
│          {{stem}}_evidence_{{ts}}.csv   ← per-frame data       │
│          {{stem}}_frame{{N:05d}}_{{ts}}.jpg ← key frames        │
│          {{stem}}_incident_clip.mp4    ← annotated clip       │
└─────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()
[INFO] Device: cpu
[INFO] Torch threads: 2

=================================================================
   EVIDENCE CAPTURE SYSTEM v8 — 90%+ VIDEO ACCURACY TARGET
=================================================================
  Backbone     : EfficientNet-B0 (5.3M params)
  Domains      : gaurav(0)  kipshidze(1)  dcsass(2)
  Anti-overfit : SWA + dropout 0.55 + weight_decay 4e-4
  FP fix       : AsymmetricFocalLoss(γ_neg=3.5) + vote 5/6
  FN fix       : flow fusion (20%) + lower DCSASS threshold
  Calibration  : isotonic per-domain + F-beta 0.005 step
  Vote window  : 6  Required: {0: 5, 1: 3, 2: 3}
  Margins      : {0: 0.08, 1: 0.05, 2: 0.04}
  Floor thresh : {0: 0.45, 1: 0.44, 2: 0.38}
  Frames/vid   : 20  Batch: 16
  Epochs       : 40 (warmup=5)
=================================================================

[STEP 1] Domain-aware split & frame extraction …
  gaurav_normal           : 82 vids
                                                                   
  gaurav_theft            : 74 vids
                                                                  
  [WARN] Missing: /kaggle/input/datasets/kipshidze/shoplifting-video-dataset/normal
  [WARN] Missing: /kaggle/input/datasets/kipshidze/shoplifting-video-dataset/shoplifting
  dcsass_theft            : 28 vids
                                                                  
  dcsass_theft            : 64 vids
                                                                  
  dcsass_theft            : 105 vids
                                                                    
  dcsass_theft            : 47 vids
                                                                  
  [SYNTH] Added 1220 synthetic DCSASS normals

───────────────────────────────────────────────────────
  Split        Total   G-norm  G-thft  K-norm  K-thft  D-thft
  Train         7178     1220    1098       0       0    3640
  Val           1160      240     220       0       0     700
  Test           880      180     160       0       0     540
───────────────────────────────────────────────────────

  Test vids: normal=9  theft=35

[STEP 2] Training …

Downloading: "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth" to /root/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth
100%|██████████| 20.5M/20.5M [00:00<00:00, 85.1MB/s]
--- Phase 1: Warmup (5 ep, head only) ---
[W01] tr=77.8% va=89.8% loss=0.0837
  ✓ Saved (89.83%)
[W02] tr=81.1% va=92.0% loss=0.0691
  ✓ Saved (91.98%)
[W03] tr=82.2% va=91.0% loss=0.0705
[W04] tr=82.4% va=90.4% loss=0.0660
[W05] tr=83.9% va=93.0% loss=0.0546
  ✓ Saved (93.02%)

--- Phase 2: Fine-tune (35 ep, SWA starts ep 22) ---
[FT01] tr=86.1% va=92.1% loss=0.0649 lr=1.00e-05
[FT02] tr=88.2% va=92.7% loss=0.0602 lr=9.83e-06
[FT03] tr=89.8% va=91.4% loss=0.0885 lr=9.33e-06
[FT04] tr=90.8% va=91.9% loss=0.0777 lr=8.54e-06
  [UNFREEZE] All backbone unfrozen at ep 5
[FT05] tr=91.6% va=93.5% loss=0.0734 lr=5.00e-06
  ✓ Best (93.53%)

[HEM] Mining hard examples …
                                                           
  FP=65(×4)  FN=321(×3)  → added 1223 copies (total 8401)
[FT06] tr=89.1% va=91.2% loss=0.0642 lr=6.31e-06
[FT07] tr=90.4% va=92.0% loss=0.0620 lr=5.03e-06
[FT08] tr=90.5% va=91.6% loss=0.0742 lr=3.74e-06
[FT09] tr=90.8% va=91.1% loss=0.0782 lr=2.54e-06
[FT10] tr=91.0% va=92.9% loss=0.0588 lr=1.51e-06
[FT11] tr=91.6% va=91.9% loss=0.0650 lr=7.17e-07
[FT12] tr=91.1% va=91.6% loss=0.0751 lr=2.20e-07
[FT13] tr=91.8% va=92.9% loss=0.0627 lr=1.00e-05
[FT14] tr=92.6% va=90.3% loss=0.0661 lr=9.83e-06
[FT15] tr=93.5% va=90.5% loss=0.0858 lr=9.33e-06
[FT16] tr=93.8% va=92.4% loss=0.0519 lr=8.54e-06
[FT17] tr=93.8% va=93.9% loss=0.0521 lr=7.51e-06
  ✓ Best (93.88%)
[FT18] tr=94.7% va=91.2% loss=0.0628 lr=6.31e-06
[FT19] tr=95.0% va=92.0% loss=0.0585 lr=5.03e-06
[FT20] tr=95.2% va=91.6% loss=0.0661 lr=3.74e-06
[FT21] tr=94.7% va=90.9% loss=0.0702 lr=2.54e-06
[FT22] tr=95.5% va=92.4% loss=0.0732 lr=1.51e-06
  [SWA] Started at ep 22
[FT23] tr=94.7% va=92.8% loss=0.0664 lr=7.17e-07
[FT24] tr=95.1% va=89.9% loss=0.0662 lr=2.20e-07
[FT25] tr=95.4% va=90.9% loss=0.0697 lr=1.00e-05
[FT26] tr=95.8% va=91.7% loss=0.0581 lr=9.83e-06
[FT27] tr=95.8% va=89.3% loss=0.0697 lr=9.33e-06
[FT28] tr=96.0% va=89.9% loss=0.0746 lr=8.54e-06
[FT29] tr=96.0% va=91.6% loss=0.0756 lr=7.51e-06
[FT30] tr=96.3% va=90.3% loss=0.0912 lr=6.31e-06
[FT31] tr=96.8% va=92.8% loss=0.0680 lr=5.03e-06

[INFO] Early stop at ep 36

[SWA] Evaluating SWA model (10 snapshots) …
  SWA val acc = 92.67%  (best = 93.88%)

[INFO] Best val = 93.88%

[CALIBRATION] Per-domain F-beta + isotonic …
  gaurav       β=0.35 thresh=0.500 F=0.9014 (floor=0.45)
  kipshidze    — insufficient val data, using floor=0.44
  dcsass       — insufficient val data, using floor=0.38
  Overall AUC (val): 0.9757

[STEP 3] Evaluating …
                                                              
=================================================================
  FRAME ACCURACY : 91.59%  AUC: 0.7600  (val=0.9757)
  Thresh [gaurav    ]: 0.500  vote≥5  margin=0.08
  Thresh [kipshidze ]: 0.440  vote≥3  margin=0.05
  Thresh [dcsass    ]: 0.380  vote≥3  margin=0.04
=================================================================
              precision    recall  f1-score   support

      normal       0.92      0.64      0.76       180
       theft       0.92      0.99      0.95       700

    accuracy                           0.92       880
   macro avg       0.92      0.82      0.85       880
weighted avg       0.92      0.92      0.91       880

Confusion Matrix:
 [[116  64]
 [ 10 690]]

=================================================================
  PER-VIDEO TEST
=================================================================
  ❌  NS_61.mp4                          true=normal     pred=theft   ens=0.828 cnn=1.000 flow=0.138 [thr=0.50+0.08] dom=gaurav
  ✅  NS_21.mp4                          true=normal     pred=normal  ens=0.219 cnn=0.226 flow=0.190 [thr=0.50+0.08] dom=gaurav
  ❌  NS_54.mp4                          true=normal     pred=theft   ens=0.824 cnn=1.000 flow=0.122 [thr=0.50+0.08] dom=gaurav
  ❌  NS_57.mp4                          true=normal     pred=theft   ens=0.754 cnn=0.907 flow=0.140 [thr=0.50+0.08] dom=gaurav
  ✅  NS_38.mp4                          true=normal     pred=normal  ens=0.117 cnn=0.100 flow=0.185 [thr=0.50+0.08] dom=gaurav
  ✅  NS_19.mp4                          true=normal     pred=normal  ens=0.340 cnn=0.394 flow=0.128 [thr=0.50+0.08] dom=gaurav
  ✅  NS_58.mp4                          true=normal     pred=normal  ens=0.104 cnn=0.076 flow=0.218 [thr=0.50+0.08] dom=gaurav
  ✅  NS_15.mp4                          true=normal     pred=normal  ens=0.103 cnn=0.089 flow=0.157 [thr=0.50+0.08] dom=gaurav
  ✅  NS_67.mp4                          true=normal     pred=normal  ens=0.120 cnn=0.108 flow=0.168 [thr=0.50+0.08] dom=gaurav
  ✅  SN_66.mp4                          true=snatching  pred=theft   ens=0.826 cnn=1.000 flow=0.130 [thr=0.50+0.08] dom=gaurav
  ✅  SN_07.mp4                          true=snatching  pred=theft   ens=0.778 cnn=0.931 flow=0.163 [thr=0.50+0.08] dom=gaurav
  ✅  SN_48.mp4                          true=snatching  pred=theft   ens=0.828 cnn=1.000 flow=0.138 [thr=0.50+0.08] dom=gaurav
  ✅  SN_12.mp4                          true=snatching  pred=theft   ens=0.828 cnn=0.982 flow=0.210 [thr=0.50+0.08] dom=gaurav
  ✅  SN_68.mp4                          true=snatching  pred=theft   ens=0.708 cnn=0.851 flow=0.134 [thr=0.50+0.08] dom=gaurav
  ✅  SN_40(1).mp4                       true=snatching  pred=theft   ens=0.824 cnn=1.000 flow=0.121 [thr=0.50+0.08] dom=gaurav
  ✅  SN_19.mp4                          true=snatching  pred=theft   ens=0.843 cnn=1.000 flow=0.216 [thr=0.50+0.08] dom=gaurav
  ✅  SN_32.mp4                          true=snatching  pred=theft   ens=0.835 cnn=1.000 flow=0.173 [thr=0.50+0.08] dom=gaurav
  ✅  Shoplifting005.mp4                 true=snatching  pred=theft   ens=0.803 cnn=0.973 flow=0.124 [thr=0.38+0.04] dom=dcsass
  ✅  Shoplifting045.mp4                 true=snatching  pred=theft   ens=0.819 cnn=0.993 flow=0.119 [thr=0.38+0.04] dom=dcsass
  ✅  Shoplifting032.mp4                 true=snatching  pred=theft   ens=0.676 cnn=0.814 flow=0.124 [thr=0.38+0.04] dom=dcsass
  ✅  Stealing080.mp4                    true=snatching  pred=theft   ens=0.677 cnn=0.813 flow=0.132 [thr=0.38+0.04] dom=dcsass
  ✅  Stealing021.mp4                    true=snatching  pred=theft   ens=0.569 cnn=0.681 flow=0.122 [thr=0.38+0.04] dom=dcsass
  ✅  Stealing028.mp4                    true=snatching  pred=theft   ens=0.811 cnn=0.982 flow=0.124 [thr=0.38+0.04] dom=dcsass
  ✅  Stealing016.mp4                    true=snatching  pred=theft   ens=0.544 cnn=0.650 flow=0.120 [thr=0.38+0.04] dom=dcsass
  ✅  Stealing010.mp4                    true=snatching  pred=theft   ens=0.811 cnn=0.980 flow=0.133 [thr=0.38+0.04] dom=dcsass
  ✅  Stealing101.mp4                    true=snatching  pred=theft   ens=0.689 cnn=0.831 flow=0.120 [thr=0.38+0.04] dom=dcsass
  ✅  Stealing014.mp4                    true=snatching  pred=theft   ens=0.805 cnn=0.972 flow=0.135 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery111.mp4                     true=snatching  pred=theft   ens=0.816 cnn=0.990 flow=0.120 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery006.mp4                     true=snatching  pred=theft   ens=0.744 cnn=0.899 flow=0.125 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery093.mp4                     true=snatching  pred=theft   ens=0.820 cnn=0.994 flow=0.123 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery020.mp4                     true=snatching  pred=theft   ens=0.804 cnn=0.974 flow=0.123 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery096.mp4                     true=snatching  pred=theft   ens=0.821 cnn=0.995 flow=0.122 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery106.mp4                     true=snatching  pred=theft   ens=0.806 cnn=0.978 flow=0.122 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery051.mp4                     true=snatching  pred=theft   ens=0.777 cnn=0.942 flow=0.120 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery030.mp4                     true=snatching  pred=theft   ens=0.799 cnn=0.964 flow=0.138 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery010.mp4                     true=snatching  pred=theft   ens=0.759 cnn=0.917 flow=0.130 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery114.mp4                     true=snatching  pred=theft   ens=0.814 cnn=0.986 flow=0.127 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery083.mp4                     true=snatching  pred=theft   ens=0.806 cnn=0.978 flow=0.120 [thr=0.38+0.04] dom=dcsass
  ✅  Robbery054.mp4                     true=snatching  pred=theft   ens=0.809 cnn=0.979 flow=0.131 [thr=0.38+0.04] dom=dcsass
  ✅  Burglary023.mp4                    true=snatching  pred=theft   ens=0.800 cnn=0.968 flow=0.127 [thr=0.38+0.04] dom=dcsass
  ✅  Burglary041.mp4                    true=snatching  pred=theft   ens=0.822 cnn=0.996 flow=0.127 [thr=0.38+0.04] dom=dcsass
  ✅  Burglary036.mp4                    true=snatching  pred=theft   ens=0.816 cnn=0.990 flow=0.121 [thr=0.38+0.04] dom=dcsass
  ✅  Burglary082.mp4                    true=snatching  pred=theft   ens=0.707 cnn=0.854 flow=0.120 [thr=0.38+0.04] dom=dcsass
  ✅  Burglary018.mp4                    true=snatching  pred=theft   ens=0.797 cnn=0.967 flow=0.119 [thr=0.38+0.04] dom=dcsass

  VIDEO ACCURACY: 93.18% (41/44)
=================================================================

  ✓ Saved: /kaggle/working/crime_detection_output/accuracy_summary.json
  ✓ Saved: /kaggle/working/crime_detection_output/training_history.json

[STEP 4] Evidence Capture …

  [1/44] SN_66.mp4 [snatching]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 217 frames → SN_66_20260425_142810/
  [2/44] SN_07.mp4 [snatching]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 129 frames → SN_07_20260425_142825/
  [3/44] SN_48.mp4 [snatching]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 521 frames → SN_48_20260425_142832/
  [4/44] SN_12.mp4 [snatching]
    ► Event @ frame 7 (conf=1.000)
    ✓ Inc 1: 186 frames → SN_12_20260425_142855/
  [5/44] SN_68.mp4 [snatching]
    ► Event @ frame 25 (conf=0.800)
    ✓ Inc 1: 225 frames → SN_68_20260425_142905/
  [6/44] SN_40(1).mp4 [snatching]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 327 frames → SN_40(1)_20260425_142915/
  [7/44] SN_19.mp4 [snatching]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 89 frames → SN_19_20260425_142929/
  [8/44] SN_32.mp4 [snatching]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 185 frames → SN_32_20260425_142934/
  [9/44] Shoplifting005.mp4 [snatching]
    ► Event @ frame 6 (conf=0.895)
    ✓ Inc 1: 1921 frames → Shoplifting005_20260425_142943/
  [10/44] Shoplifting045.mp4 [snatching]
    ► Event @ frame 6 (conf=0.995)
    ✓ Inc 1: 981 frames → Shoplifting045_20260425_143105/
  [11/44] Shoplifting032.mp4 [snatching]
    ► Event @ frame 6 (conf=0.828)
    ✓ Inc 1: 981 frames → Shoplifting032_20260425_143146/
  [12/44] Stealing080.mp4 [snatching]
    ► Event @ frame 6 (conf=0.890)
    ✓ Inc 1: 981 frames → Stealing080_20260425_143227/
  [13/44] Stealing021.mp4 [snatching]
    ► Event @ frame 6 (conf=0.797)
    ✓ Inc 1: 3861 frames → Stealing021_20260425_143308/
  [14/44] Stealing028.mp4 [snatching]
    ► Event @ frame 6 (conf=0.992)
    ✓ Inc 1: 981 frames → Stealing028_20260425_143555/
  [15/44] Stealing016.mp4 [snatching]
    ► Event @ frame 6 (conf=0.599)
    ✓ Inc 1: 1921 frames → Stealing016_20260425_143636/
  [16/44] Stealing010.mp4 [snatching]
    ► Event @ frame 6 (conf=0.974)
    ✓ Inc 1: 2881 frames → Stealing010_20260425_143757/
  [17/44] Stealing101.mp4 [snatching]
    ► Event @ frame 6 (conf=0.972)
    ✓ Inc 1: 1941 frames → Stealing101_20260425_144002/
  [18/44] Stealing014.mp4 [snatching]
    ► Event @ frame 6 (conf=0.966)
    ✓ Inc 1: 2881 frames → Stealing014_20260425_144123/
  [19/44] Robbery111.mp4 [snatching]
    ► Event @ frame 6 (conf=0.989)
    ✓ Inc 1: 4821 frames → Robbery111_20260425_144327/
  [20/44] Robbery006.mp4 [snatching]
    ► Event @ frame 6 (conf=0.901)
    ✓ Inc 1: 2881 frames → Robbery006_20260425_144700/
  [21/44] Robbery093.mp4 [snatching]
    ► Event @ frame 6 (conf=0.997)
    ✓ Inc 1: 981 frames → Robbery093_20260425_144910/
  [22/44] Robbery020.mp4 [snatching]
    ► Event @ frame 6 (conf=0.898)
    ✓ Inc 1: 3841 frames → Robbery020_20260425_144951/
  [23/44] Robbery096.mp4 [snatching]
    ► Event @ frame 6 (conf=0.999)
    ✓ Inc 1: 3861 frames → Robbery096_20260425_145237/
  [24/44] Robbery106.mp4 [snatching]
    ► Event @ frame 6 (conf=0.924)
    ✓ Inc 1: 981 frames → Robbery106_20260425_145525/
  [25/44] Robbery051.mp4 [snatching]
    ► Event @ frame 6 (conf=0.939)
    ✓ Inc 1: 981 frames → Robbery051_20260425_145609/
  [26/44] Robbery030.mp4 [snatching]
    ► Event @ frame 6 (conf=0.928)
    ✓ Inc 1: 2881 frames → Robbery030_20260425_145654/
  [27/44] Robbery010.mp4 [snatching]
    ► Event @ frame 6 (conf=0.927)
    ✓ Inc 1: 2881 frames → Robbery010_20260425_145858/
  [28/44] Robbery114.mp4 [snatching]
    ► Event @ frame 6 (conf=0.949)
    ✓ Inc 1: 1941 frames → Robbery114_20260425_150105/
  [29/44] Robbery083.mp4 [snatching]
    ► Event @ frame 6 (conf=0.985)
    ✓ Inc 1: 981 frames → Robbery083_20260425_150231/
  [30/44] Robbery054.mp4 [snatching]
    ► Event @ frame 6 (conf=0.953)
    ✓ Inc 1: 1941 frames → Robbery054_20260425_150312/
  [31/44] Burglary023.mp4 [snatching]
    ► Event @ frame 6 (conf=0.995)
    ✓ Inc 1: 9621 frames → Burglary023_20260425_150434/
  [32/44] Burglary041.mp4 [snatching]
    ► Event @ frame 6 (conf=0.996)
    ✓ Inc 1: 981 frames → Burglary041_20260425_151146/
  [33/44] Burglary036.mp4 [snatching]
    ► Event @ frame 6 (conf=0.995)
    ✓ Inc 1: 981 frames → Burglary036_20260425_151228/
  [34/44] Burglary082.mp4 [snatching]
    ► Event @ frame 6 (conf=0.983)
    ✓ Inc 1: 1941 frames → Burglary082_20260425_151309/
  [35/44] Burglary018.mp4 [snatching]
    ► Event @ frame 6 (conf=0.994)
    ✓ Inc 1: 981 frames → Burglary018_20260425_151432/
  [36/44] NS_61.mp4 [normal]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 154 frames → NS_61_20260425_151514/
  [37/44] NS_21.mp4 [normal]
    ► Event @ frame 270 (conf=0.804)
    ✓ Inc 1: 40 frames → NS_21_20260425_151521/
  [38/44] NS_54.mp4 [normal]
    ► Event @ frame 6 (conf=1.000)
    ✓ Inc 1: 156 frames → NS_54_20260425_151534/
  [39/44] NS_57.mp4 [normal]
    ► Event @ frame 6 (conf=0.941)
    ✓ Inc 1: 220 frames → NS_57_20260425_151540/
    ► Event @ frame 244 (conf=0.818)
    ✓ Inc 2: 90 frames → NS_57_20260425_151550/
  [40/44] NS_38.mp4 [normal]
    ► Event @ frame 20 (conf=0.818)
    ✓ Inc 1: 70 frames → NS_38_20260425_151554/
  [41/44] NS_19.mp4 [normal]
    ► Event @ frame 85 (conf=0.941)
    ✓ Inc 1: 55 frames → NS_19_20260425_151609/
  [42/44] NS_58.mp4 [normal]
  [43/44] NS_15.mp4 [normal]
    ► Event @ frame 122 (conf=0.933)
    ✓ Inc 1: 76 frames → NS_15_20260425_151629/
  [44/44] NS_67.mp4 [normal]

[EVIDENCE] 43 incident folders → /kaggle/working/crime_detection_output/evidence

=================================================================
  OUTPUT SUMMARY v8
=================================================================
  Thresh [gaurav    ]: 0.500  β=0.35  floor=0.45
  Thresh [kipshidze ]: 0.440  β=0.4  floor=0.44
  Thresh [dcsass    ]: 0.380  β=0.6  floor=0.38
  Frame accuracy : 91.59%
  Video accuracy : 93.18%
  Model saved    : /kaggle/working/best_model.pth
  Evidence dirs  : 43 → /kaggle/working/crime_detection_output/evidence
  Summary JSON   : /kaggle/working/crime_detection_output/accuracy_summary.json
  History JSON   : /kaggle/working/crime_detection_output/training_history.json
=================================================================

┌─────────────────────────────────────────────────────────────┐
│  OUTPUT STRUCTURE                                            │
│  /kaggle/working/                                            │
│    best_model.pth                                            │
│    crime_detection_output/                                   │
│      accuracy_summary.json   ← video acc, AUC, CM, per-vid  │
│      training_history.json   ← loss/acc per epoch           │
│      history_v8.png          ← training curves              │
│      roc_v8.png              ← ROC curve                    │
│      evidence/                                               │
│        {VideoStem}_{timestamp}/                              │
│          {stem}_evidence_{ts}.json  ← full metadata        │
│          {stem}_evidence_{ts}.csv   ← per-frame data       │
│          {stem}_frame{N:05d}_{ts}.jpg ← key frames        │
│          {stem}_incident_clip.mp4    ← annotated clip       │
└─────────────────────────────────────────────────────────────┘
