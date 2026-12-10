"""
Exact reconstruction of `EvidenceModelV8` from
`TASK-1 T_ID20_IMMEDIATE_EVIDENCE_CAPTURE/evidence_capture_FINALISED_CODE_OF_THE_TASK.py`
(class at line 225 of the original file).

Nothing here is invented: layer types, ordering, dimensions, dropout rates and the
domain embedding initialisation are copied from the original definition so that the
trained `best_model.pth` loads with strict=True.

The only deliberate change is that the EfficientNet-B0 backbone is created with
``weights=None``. This is required because the complete trained state dict is
loaded immediately afterwards — downloading ImageNet weights would be pointless
work and would break offline execution.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

NUM_DOMAINS = 3
FEAT_DIM = 1280


class GRev(torch.autograd.Function):
    """Gradient reversal (training-only). Kept for architecture fidelity."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_rev(x, lam=1.0):
    return GRev.apply(x, lam)


class EvidenceModelV8(nn.Module):
    """Binary theft/normal frame classifier with domain-conditional features."""

    def __init__(self, num_classes: int = 2, num_domains: int = NUM_DOMAINS):
        super().__init__()

        # weights=None: the trained checkpoint supplies every parameter.
        base = models.efficientnet_b0(weights=None)
        self.feat_dim = FEAT_DIM

        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.dom_scale = nn.Embedding(num_domains, self.feat_dim)
        self.dom_bias = nn.Embedding(num_domains, self.feat_dim)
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

    def unfreeze_top_n(self, n: int = 3):
        blocks = list(self.backbone.children())
        total = len(blocks)
        for i, blk in enumerate(blocks):
            req = i >= total - n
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
        cls = self.cls(feat)
        dom = self.dom_cls(grad_rev(feat, lam_adv))
        return cls, dom


def build_model(device: torch.device) -> EvidenceModelV8:
    model = EvidenceModelV8(num_classes=2, num_domains=NUM_DOMAINS)
    model.to(device)
    model.eval()
    return model


def theft_probability(model: EvidenceModelV8, batch: torch.Tensor, domain_id: int) -> torch.Tensor:
    """Softmax probability of class 1 (theft-related) — the V8 raw score."""
    dom_t = torch.full((batch.shape[0],), int(domain_id), dtype=torch.long, device=batch.device)
    logits = model(batch, dom_t)
    return F.softmax(logits, dim=1)[:, 1]
