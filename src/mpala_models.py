"""
mpala_models.py  -  MPALA project: models, losses, samplers, augmentation and evaluation.
Imported by the training notebook AND the live-demo notebook, so both use identical code.

Contents
  * EmbedNet            : ImageNet backbone (ResNet50 / Wide-ResNet50 / VGG16_BN) -> 128-d embedding + classifier
  * class_weights       : inverse-frequency weights for Weighted Cross-Entropy (WCE)
  * batch_hard_triplet  : FaceNet-style triplet loss with batch-hard mining
  * PKBatchSampler      : P animals x K images per batch (needed for triplet mining)
  * build_transforms    : 'none' / 'light' / 'heavy' augmentation (rotation, flip, jitter, blur, blackout, salt & pepper)
  * embed_all, identification_eval : open-set enrolment evaluation (Rank-1 / Rank-5, ROC-AUC, EER)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import models, transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------ model
class EmbedNet(nn.Module):
    """Pretrained backbone -> Linear -> BatchNorm = embedding (L2-normalised, 128-d by default).
    A classifier on top of the embedding is used for (W)CE training; triplet loss uses the embedding."""

    def __init__(self, arch="resnet50", n_classes=10, emb_dim=128, pretrained=True, dropout=0.3):
        super().__init__()
        self.arch = arch
        if arch in ("resnet50", "wide_resnet50_2"):
            if arch == "resnet50":
                m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            else:
                m = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V2 if pretrained else None)
            feat = m.fc.in_features
            m.fc = nn.Identity()
            self.backbone = m
        elif arch == "vgg16_bn":
            m = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            feat = 512
        else:
            raise ValueError(f"Unknown arch {arch}")
        self.neck = nn.Sequential(nn.Linear(feat, emb_dim), nn.BatchNorm1d(emb_dim))
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        e = self.neck(self.backbone(x))
        return F.normalize(e, dim=1), self.classifier(self.drop(e))

    @torch.no_grad()
    def embed(self, x):
        return F.normalize(self.neck(self.backbone(x)), dim=1)


def set_backbone_trainable(model, flag):
    for p in model.backbone.parameters():
        p.requires_grad = flag


# ------------------------------------------------------------------ losses
def class_weights(labels, n_classes):
    """WCE weights inversely proportional to the number of images per class, normalised to mean 1."""
    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / counts
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def batch_hard_triplet(emb, labels, margin=0.3):
    """FaceNet triplet loss with batch-hard mining: for every anchor use the farthest positive
    and the closest negative in the batch. emb must be L2-normalised."""
    dist = torch.cdist(emb, emb, p=2)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos_mask, neg_mask = same & ~eye, ~same
    hardest_pos = (dist * pos_mask).max(dim=1).values
    hardest_neg = dist.masked_fill(~neg_mask, float("inf")).min(dim=1).values
    valid = pos_mask.any(1) & neg_mask.any(1)
    if valid.sum() == 0:
        return emb.sum() * 0.0, 0.0
    losses = F.relu(hardest_pos - hardest_neg + margin)[valid]
    return losses.mean(), float((losses > 0).float().mean())


# ------------------------------------------------------------------ data
class CropDataset(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.tf(img), self.labels[i]


class PKBatchSampler(Sampler):
    """Yields batches containing P classes x K samples each (sampling with replacement if a class is small)."""

    def __init__(self, labels, P=16, K=4, n_batches=None, seed=0):
        self.labels = np.asarray(labels)
        self.P, self.K = P, K
        self.by_class = {c: np.where(self.labels == c)[0] for c in np.unique(self.labels)}
        self.classes = np.array(list(self.by_class))
        self.n_batches = n_batches or max(1, len(self.labels) // (P * K))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            cls = self.rng.choice(self.classes, size=min(self.P, len(self.classes)), replace=False)
            batch = []
            for c in cls:
                idx = self.by_class[c]
                batch.extend(self.rng.choice(idx, size=self.K, replace=len(idx) < self.K).tolist())
            yield batch


class SaltPepper:
    """Salt-and-pepper noise on a tensor image in [0, 1]."""

    def __init__(self, amount=0.02, p=0.5):
        self.amount, self.p = amount, p

    def __call__(self, t):
        if torch.rand(1).item() > self.p:
            return t
        mask = torch.rand(t.shape[1:])
        t = t.clone()
        t[:, mask < self.amount / 2] = 0.0
        t[:, mask > 1 - self.amount / 2] = 1.0
        return t


def build_transforms(level="heavy", size=300, flip=True):
    """level: 'none' (resize + normalise), 'light' (small crop/rotation/jitter) or
    'heavy' (rotation +-15 deg, optional horizontal flip, colour jitter, Gaussian blur,
    blackout masks (RandomErasing) and salt-and-pepper noise)."""
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if level == "none":
        return T.Compose([T.Resize((size, size))] + norm)
    if level == "light":
        return T.Compose([T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                          T.RandomRotation(8),
                          T.ColorJitter(0.15, 0.15)] + norm)
    if level == "heavy":
        ops = [T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
               T.RandomRotation((-15, 15))]
        if flip:
            ops.append(T.RandomHorizontalFlip(0.5))
        ops += [T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2),
                T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
                T.ToTensor(),
                SaltPepper(0.02, p=0.3),
                T.RandomErasing(p=0.5, scale=(0.02, 0.12), value=0),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        return T.Compose(ops)
    raise ValueError(level)


def eval_transform(size=300):
    return build_transforms("none", size)


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def embed_all(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
            e = model.embed(x.to(device))
        out.append(F.normalize(e.float(), dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1), dtype=np.float32)


def _roc_eer(genuine, impostor):
    from sklearn.metrics import roc_auc_score, roc_curve
    y = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    s = np.r_[genuine, impostor]
    auc = roc_auc_score(y, s)
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return auc, float((fpr[i] + fnr[i]) / 2), float(thr[i]), (fpr, tpr)


def identification_eval(E, ids, k_enroll=3, n_draws=5, seed=0, return_details=False):
    """Open-set enrolment protocol on animals NEVER seen in training.
    For each animal, k_enroll images are 'enrolled' (their mean embedding = the animal's template);
    every remaining image is a probe that must be matched to the right template.
    Returns mean/std Rank-1 and Rank-5 over n_draws random enrolments, plus ROC-AUC and EER
    (verification: probe vs own template = genuine, vs other templates = impostor)."""
    ids = np.asarray(ids)
    animals = [a for a in np.unique(ids) if (ids == a).sum() > k_enroll]
    if len(animals) < 2:
        return {"rank1": np.nan, "rank1_std": np.nan, "rank5": np.nan, "auc": np.nan, "eer": np.nan,
                "threshold": np.nan, "n_animals": len(animals), "n_probes": 0}
    rng = np.random.default_rng(seed)
    r1s, r5s, genuine, impostor, per_animal = [], [], [], [], {}
    details = None
    for d in range(n_draws):
        G, probe_idx, probe_true = [], [], []
        for ai, a in enumerate(animals):
            idx = np.where(ids == a)[0]
            g = rng.choice(idx, k_enroll, replace=False)
            t = E[g].mean(0)
            G.append(t / (np.linalg.norm(t) + 1e-12))
            rest = np.setdiff1d(idx, g)
            probe_idx.extend(rest.tolist()); probe_true.extend([ai] * len(rest))
        G = np.stack(G); probe_idx = np.array(probe_idx); probe_true = np.array(probe_true)
        S = E[probe_idx] @ G.T
        order = np.argsort(-S, axis=1)
        top1 = order[:, 0] == probe_true
        r1s.append(top1.mean())
        r5s.append((order[:, :min(5, len(animals))] == probe_true[:, None]).any(1).mean())
        for ai, a in enumerate(animals):
            m = probe_true == ai
            per_animal.setdefault(a, []).append(top1[m].mean())
        if d == 0:
            gen_mask = np.zeros_like(S, dtype=bool); gen_mask[np.arange(len(S)), probe_true] = True
            genuine, impostor = S[gen_mask], S[~gen_mask]
            details = {"S": S, "order": order, "probe_idx": probe_idx, "probe_true": probe_true,
                       "animals": animals}
    auc, eer, thr, roc = _roc_eer(genuine, impostor)
    per_animal = {a: float(np.mean(v)) for a, v in per_animal.items()}
    vals = np.sort(list(per_animal.values()))
    res = {"rank1": float(np.mean(r1s)), "rank1_std": float(np.std(r1s)), "rank5": float(np.mean(r5s)),
           "auc": float(auc), "eer": eer, "threshold": thr,
           "worst10pct_rank1": float(vals[:max(1, len(vals) // 10)].mean()),
           "n_animals": len(animals), "n_probes": int(len(details["probe_idx"]))}
    if return_details:
        res.update({"per_animal": per_animal, "roc": roc, "details": details})
    return res
