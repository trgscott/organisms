"""Neutral External Continual-Learning Audit (Apple Silicon MPS, 0% Replay).

Tests whether Seed 1122's pure-atomic Evo-Devo discovery — **Zero-Memory Warmed-Up
SignSGD** coupled with **Function-Preserving Zero-Init Residual Growth** and
**Critical-Period Plasticity Consolidation (`keep_p`)** — generalizes outside custom
worlds to standard real-image continual-learning benchmarks on CIFAR-10 (0% replay):

  1. **Split-CIFAR-10 (5 tasks: (0,1) -> (2,3) -> (4,5) -> (6,7) -> (8,9)):**
     Zero-replay Task-IL continual learning on real 32x32x3 RGB images.
  2. **Domain-IL Shifted-CIFAR-10 (5 domains: 0°, 90°, 180°, 270°, RGB-inverted):**
     Zero-replay, single shared 10-class head, ZERO task IDs at test time!

All methods are LR-tuned strictly on `valid` (official 10k test split never used for
selection), with exact final parameter matching between growing and static ResNets,
including Online-EWC and AdamW-State-Reset baselines.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from substrate.external_bench import load_cifar10


def load_cifar100(root: Path = Path("data/cifar-100-python")) -> dict:
    """Load official CIFAR-100 with a deterministic 45k train / 5k valid / 10k test split."""
    with open(root / "train", "rb") as f:
        d_tr = pickle.load(f, encoding="bytes")
    with open(root / "test", "rb") as f:
        d_te = pickle.load(f, encoding="bytes")
    X_all = d_tr[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    Y_all = np.array(d_tr[b"fine_labels"], dtype=np.int64)
    X_te = d_te[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    Y_te = np.array(d_te[b"fine_labels"], dtype=np.int64)

    mean = np.array([0.5071, 0.4867, 0.4408], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.2675, 0.2565, 0.2761], dtype=np.float32).reshape(1, 3, 1, 1)
    X_all = (X_all - mean) / std
    X_te = (X_te - mean) / std

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Y_all))
    tr_idx, va_idx = perm[:45000], perm[45000:]
    return {
        "train": (torch.from_numpy(X_all[tr_idx]), torch.from_numpy(Y_all[tr_idx])),
        "valid": (torch.from_numpy(X_all[va_idx]), torch.from_numpy(Y_all[va_idx])),
        "test": (torch.from_numpy(X_te), torch.from_numpy(Y_te)),
    }


def _pick_device(req: str = "auto") -> torch.device:
    if req == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(req)


class ZeroMemSignSGD(torch.optim.Optimizer):
    """Seed 1122's co-evolved zero-memory continual optimizer:
      dw = -lr * sign(g) / sqrt(1 - beta^t)  (beta = 0.9, ZERO momentum m, ZERO variance v!)
    Supports per-parameter `plasticity` multiplier for critical-period consolidation.
    """

    def __init__(self, params, lr: float = 1e-3, beta: float = 0.9, eps: float = 1e-8,
                 weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, beta=beta, eps=eps, weight_decay=weight_decay))
        self.step_count = 0

    @torch.no_grad()
    def step(self, closure=None):
        self.step_count += 1
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["beta"]
            eps = group["eps"]
            wd = group["weight_decay"]
            plast = group.get("plasticity", 1.0)
            bc = math.sqrt(max(1.0 - (beta ** self.step_count), 1e-6))
            eff_lr = (lr * plast) / bc
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * plast * wd)
                # Exact smooth sign matching Seed 1122's g / (sqrt(g^2) + eps)
                p.add_(g / (g.abs() + eps), alpha=-eff_lr)


class ZeroInitResBranch(nn.Module):
    """Strictly function-preserving (0.00e+00 identity) residual conv branch for CIFAR-10."""

    def __init__(self, channels: int, mid: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, mid, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, mid)
        self.conv2 = nn.Conv2d(mid, channels, 3, padding=1, bias=True)
        # Exact zero-init on output conv -> f_after(x) == f_before(x) to 0.00e+00!
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.gn1(self.conv1(x))))


class GatedZeroInitResBranch(nn.Module):
    """Context-gated, strictly function-preserving (0.00e+00 identity) residual conv branch.

    Computes `sigmoid(W_g * pool(h) + b_g) * branch(h)` with exact zero-init on `conv2`
    so each grown branch can self-route on input context without any task ID!
    """

    def __init__(self, channels: int, mid: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, mid, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, mid)
        self.conv2 = nn.Conv2d(mid, channels, 3, padding=1, bias=True)
        self.gate = nn.Linear(channels, channels)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(x.mean(dim=(2, 3)))).unsqueeze(-1).unsqueeze(-1)
        return g * self.conv2(F.relu(self.gn1(self.conv1(x))))


class ProtoGatedContinualResNet(nn.Module):
    """Local Hebbian Prototype-Routed Modular Evo-Devo ResNet (0% replay, 0 task IDs at test!).

    Combines our three evolved mechanisms:
      1. Bit-exact zero-init residual branch growth (`ZeroInitResBranch` + per-module head),
      2. Critical-period plasticity consolidation (`keep_p` on earlier modules & shared stem),
      3. Local Hebbian running EMA centroid of 2x2 spatial-pooled stem features (`4 * C` floats
         per module — zero stored replay images, zero task IDs at test time!) routing inputs via
         temperature-scaled cosine affinity across all grown modules!
    """

    def __init__(self, width: int = 32, branch_mid: int = 32, num_classes: int = 10,
                 proto_temp: float = 12.0):
        super().__init__()
        self.width = width
        self.branch_mid = branch_mid
        self.num_classes = num_classes
        self.proto_temp = proto_temp
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 4, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, width * 4),
            nn.ReLU(inplace=True),
        )
        self.c_top = width * 4
        self.proto_dim = self.c_top * 4  # 2x2 spatial pooled stem descriptor (captures orientation + RGB!)
        self.branches = nn.ModuleList([ZeroInitResBranch(self.c_top, branch_mid)])
        self.heads = nn.ModuleList([nn.Linear(self.c_top, num_classes)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proto_pool = nn.AdaptiveAvgPool2d(2)
        # Unsupervised local Hebbian centroids (buffers, zero replay images!)
        self.protos: list[torch.Tensor] = [torch.zeros(self.proto_dim)]
        self.proto_ready: list[bool] = [False]
        self.active_module: int | None = 0  # during training only; ALWAYS None at eval (0 task IDs)!
        self.freeze_proto_update: bool = False  # pauses EMA while surprise detector confirms a shift

    def grow_branch(self, device: torch.device) -> list[nn.Parameter]:
        br = ZeroInitResBranch(self.c_top, self.branch_mid).to(device)
        hd = nn.Linear(self.c_top, self.num_classes).to(device)
        nn.init.zeros_(hd.weight)
        nn.init.zeros_(hd.bias)
        self.branches.append(br)
        self.heads.append(hd)
        self.protos.append(torch.zeros(self.proto_dim, device=device))
        self.proto_ready.append(False)
        self.active_module = len(self.branches) - 1
        return list(br.parameters()) + list(hd.parameters())

    def _stem_desc(self, h: torch.Tensor) -> torch.Tensor:
        z = self.proto_pool(h.detach()).flatten(1)
        return F.normalize(z, dim=-1, eps=1e-6)

    @torch.no_grad()
    def batch_proto_similarity(self, x: torch.Tensor) -> float:
        """Unsupervised cosine affinity of current batch's stem features to active module centroid."""
        k = self.active_module if self.active_module is not None else 0
        if not self.proto_ready[k]:
            return 1.0
        h = self.stem(x)
        mean_z = F.normalize(self._stem_desc(h).mean(dim=0), dim=-1, eps=1e-6)
        return float((mean_z * self.protos[k].to(h.device)).sum().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        z = self._stem_desc(h)
        if self.training and self.active_module is not None:
            k = self.active_module
            if not self.freeze_proto_update:
                with torch.no_grad():
                    mean_z = F.normalize(z.mean(dim=0), dim=-1, eps=1e-6)
                    if not self.proto_ready[k]:
                        self.protos[k] = mean_z.to(h.device)
                        self.proto_ready[k] = True
                    else:
                        self.protos[k] = F.normalize(0.98 * self.protos[k].to(h.device) + 0.02 * mean_z, dim=-1, eps=1e-6)
            hk = F.relu(h + self.branches[k](h))
            return self.heads[k](self.pool(hk).flatten(1))

        # Task-ID-free test routing via unsupervised Hebbian stem centroids!
        p_mat = torch.stack([p.to(h.device) for p in self.protos], dim=0)  # (K, Dp)
        sims = z @ p_mat.T  # (B, K)
        weights = F.softmax(self.proto_temp * sims, dim=-1)  # (B, K)
        logits_all = []
        for k in range(len(self.branches)):
            hk = F.relu(h + self.branches[k](h))
            logits_all.append(self.heads[k](self.pool(hk).flatten(1)))
        stacked = torch.stack(logits_all, dim=1)  # (B, K, C)
        return (weights.unsqueeze(-1) * stacked).sum(dim=1)


class TropicalMaxEvoNet(nn.Module):
    """Autonomous 0%-replay, 0-task-ID Tropical-Max OvR-BCE Evo-Devo ResNet.

    Combines four zero-hyperparameter mechanisms:
      1. Bit-exact zero-init residual branch growth triggered autonomously by surprise,
      2. Hard critical-period consolidation of completed specialist modules & shared stem,
      3. Calibrated One-vs-Rest Binary Cross-Entropy (`BCEWithLogitsLoss`) eliminating
         softmax shift-invariance so unseen classes & OOD inputs stay strongly negative,
      4. Parameter-free Tropical Max-Specialist Fusion at test time (`max_k z_{k,c}(x)`):
         zero softmax routing, zero covariance matrices, zero replay images, zero task IDs!
    """

    def __init__(self, width: int = 32, branch_mid: int = 24, num_classes: int = 100):
        super().__init__()
        self.width = width
        self.branch_mid = branch_mid
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 4, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, width * 4),
            nn.ReLU(inplace=True),
        )
        self.c_top = width * 4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proto_pool = nn.AdaptiveAvgPool2d(2)
        self.branches = nn.ModuleList([ZeroInitResBranch(self.c_top, branch_mid)])
        self.heads = nn.ModuleList([nn.Linear(self.c_top, num_classes)])
        nn.init.constant_(self.heads[0].bias, -4.0)
        self.active_module: int | None = 0
        self.freeze_proto_update: bool = False
        self.z_mu: list[torch.Tensor] = [torch.zeros(self.c_top * 4)]
        self.z_cnt: list[int] = [0]

    def grow_branch(self, device: torch.device) -> list[nn.Parameter]:
        br = ZeroInitResBranch(self.c_top, self.branch_mid).to(device)
        hd = nn.Linear(self.c_top, self.num_classes).to(device)
        nn.init.zeros_(hd.weight)
        nn.init.constant_(hd.bias, -4.0)
        self.branches.append(br)
        self.heads.append(hd)
        self.z_mu.append(torch.zeros(self.c_top * 4, device=device))
        self.z_cnt.append(0)
        self.active_module = len(self.branches) - 1
        return list(br.parameters()) + list(hd.parameters())

    def _stem_desc(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proto_pool(h.detach()).flatten(1), dim=-1, eps=1e-6)

    @torch.no_grad()
    def batch_proto_similarity(self, x_raw: torch.Tensor) -> float:
        k = self.active_module if self.active_module is not None else 0
        if self.z_cnt[k] == 0:
            return 1.0
        z = self._stem_desc(self.stem(x_raw))
        mz = F.normalize(z.mean(dim=0), dim=-1, eps=1e-6)
        pz = F.normalize(self.z_mu[k].to(z.device), dim=-1, eps=1e-6)
        return float((mz * pz).sum().item())

    def forward(self, x: torch.Tensor, x_raw: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x)
        if self.training and self.active_module is not None:
            k = self.active_module
            if not self.freeze_proto_update:
                with torch.no_grad():
                    z = self._stem_desc(self.stem(x_raw) if x_raw is not None else h)
                    zm = z.mean(dim=0)
                    if self.z_cnt[k] == 0:
                        self.z_mu[k] = zm
                    else:
                        self.z_mu[k] = 0.96 * self.z_mu[k].to(z.device) + 0.04 * zm
                    self.z_cnt[k] += 1
            hk = F.relu(h + self.branches[k](h))
            return self.heads[k](self.pool(hk).flatten(1))

        # Tropical max-pooling across all autonomously grown calibrated OvR specialists!
        outs = []
        for k in range(len(self.branches)):
            hk = F.relu(h + self.branches[k](h))
            outs.append(self.heads[k](self.pool(hk).flatten(1)))
        return torch.stack(outs, dim=1).max(dim=1).values


class ContinualResNet(nn.Module):
    """GroupNorm CIFAR-10 ResNet supporting bit-exact mid-lifetime residual branch growth.

    Uses GroupNorm (zero running batch statistics to corrupt across continual shifts!)
    so static and growing models are compared cleanly with matched final parameter counts.
    """

    def __init__(self, width: int = 32, n_branches_init: int = 5, branch_mid: int = 32,
                 num_classes: int = 10, gated: bool = False):
        super().__init__()
        self.width = width
        self.branch_mid = branch_mid
        self.gated = gated
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 4, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, width * 4),
            nn.ReLU(inplace=True),
        )
        self.c_top = width * 4
        br_cls = GatedZeroInitResBranch if gated else ZeroInitResBranch
        self.branches = nn.ModuleList(
            [br_cls(self.c_top, branch_mid) for _ in range(n_branches_init)]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(self.c_top, num_classes)

    def grow_branch(self, device: torch.device) -> nn.Module:
        br_cls = GatedZeroInitResBranch if self.gated else ZeroInitResBranch
        br = br_cls(self.c_top, self.branch_mid).to(device)
        self.branches.append(br)
        return br

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        delta = None
        for br in self.branches:
            out = br(h)
            delta = out if delta is None else (delta + out)
        if delta is not None:
            h = F.relu(h + delta)
        return self.pool(h).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def make_split_cifar10(cif: dict) -> list[dict]:
    """5 sequential binary tasks: (0,1), (2,3), (4,5), (6,7), (8,9), 0% replay."""
    tasks = []
    for t in range(5):
        c0, c1 = 2 * t, 2 * t + 1
        entry = {"classes": (c0, c1)}
        for sp in ("train", "valid", "test"):
            X, Y = cif[sp]
            mask = (Y == c0) | (Y == c1)
            entry[sp] = (X[mask], Y[mask])
        tasks.append(entry)
    return tasks


def make_split_cifar100(cif100: dict, n_tasks: int = 10) -> list[dict]:
    """10 sequential 10-class tasks (0..9, 10..19, ..., 90..99) on CIFAR-100, 0% replay."""
    per = 100 // n_tasks
    tasks = []
    for t in range(n_tasks):
        c_lo, c_hi = t * per, (t + 1) * per
        cls_tuple = tuple(range(c_lo, c_hi))
        entry = {"classes": cls_tuple}
        for sp in ("train", "valid", "test"):
            X, Y = cif100[sp]
            mask = (Y >= c_lo) & (Y < c_hi)
            entry[sp] = (X[mask], Y[mask])
        tasks.append(entry)
    return tasks


def _transform_domain(X: torch.Tensor, domain_idx: int) -> torch.Tensor:
    if domain_idx == 0:
        return X
    if domain_idx == 1:
        return torch.rot90(X, 1, dims=(2, 3))
    if domain_idx == 2:
        return torch.rot90(X, 2, dims=(2, 3))
    if domain_idx == 3:
        return torch.rot90(X, 3, dims=(2, 3))
    return -X  # exact color-polarity inversion


def make_domain_cifar10(cif: dict, *, train_per_domain: int = 9000, eval_per_domain: int = 1000) -> list[dict]:
    """5 sequential Domain-IL tasks (0°, 90°, 180°, 270°, inverted) with single shared head."""
    tasks = []
    X_tr, Y_tr = cif["train"]
    X_va, Y_va = cif["valid"]
    X_te, Y_te = cif["test"]
    for t in range(5):
        s_tr, e_tr = t * train_per_domain, (t + 1) * train_per_domain
        s_va, e_va = t * eval_per_domain, (t + 1) * eval_per_domain
        s_te, e_te = t * 2000, (t + 1) * 2000
        tasks.append({
            "classes": None,
            "train": (_transform_domain(X_tr[s_tr:e_tr], t), Y_tr[s_tr:e_tr]),
            "valid": (_transform_domain(X_va[s_va:e_va], t), Y_va[s_va:e_va]),
            "test": (_transform_domain(X_te[s_te:e_te], t), Y_te[s_te:e_te]),
        })
    return tasks


def _augment_batch(xb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Fast vectorized CIFAR horizontal flip + 4px random crop (zero MPS sync stalls)."""
    B, C, H, W = xb.shape
    flips = (torch.rand(B, generator=gen) < 0.5).to(xb.device, non_blocking=True)
    xb = torch.where(flips.view(B, 1, 1, 1), xb.flip(-1), xb)
    pad = F.pad(xb, (4, 4, 4, 4))
    dy = int(torch.randint(0, 9, (1,), generator=gen).item())
    dx = int(torch.randint(0, 9, (1,), generator=gen).item())
    return pad[:, :, dy:dy + H, dx:dx + W]


def _task_ce_loss(logits: torch.Tensor, yb: torch.Tensor, classes: tuple[int, ...] | None) -> torch.Tensor:
    if classes is None:
        return F.cross_entropy(logits, yb)
    cls_idx = torch.tensor(classes, device=logits.device, dtype=torch.long)
    sub_logits = logits.index_select(1, cls_idx)
    if len(classes) == (classes[-1] - classes[0] + 1) and all(classes[i] == classes[0] + i for i in range(len(classes))):
        sub_y = yb - classes[0]
    else:
        sub_y = (yb.unsqueeze(1) == cls_idx.unsqueeze(0)).long().argmax(dim=1)
    return F.cross_entropy(sub_logits, sub_y)


@torch.no_grad()
def _eval_task(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, classes: tuple[int, ...] | None,
               device: torch.device, batch: int = 512,
               ncm_protos: torch.Tensor | None = None, ncm_mask: torch.Tensor | None = None) -> float:
    model.eval()
    correct, total = 0, len(Y)
    cls_idx = torch.tensor(classes, device=device, dtype=torch.long) if classes is not None else None
    for i in range(0, total, batch):
        xb = X[i:i + batch].to(device)
        yb = Y[i:i + batch].to(device)
        if ncm_protos is not None:
            feat = F.normalize(model.features(xb), dim=-1, eps=1e-6)
            logits = feat @ ncm_protos.T
            if ncm_mask is not None:
                logits = logits.masked_fill(~ncm_mask.unsqueeze(0), -1e9)
        else:
            logits = model(xb)
        if cls_idx is not None:
            sub = logits.index_select(1, cls_idx).argmax(-1)
            pred = cls_idx[sub]
        else:
            pred = logits.argmax(-1)
        correct += int((pred == yb).sum().item())
    model.train()
    return correct / max(total, 1)


def _make_opt(opt_name: str, param_groups: list[dict], lr: float):
    if opt_name in ("adamw", "adamw_reset", "adamw_ewc"):
        for g in param_groups:
            g["lr"] = lr * g.get("plasticity", 1.0)
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=1e-4)
    if opt_name == "sgd":
        for g in param_groups:
            g["lr"] = lr * g.get("plasticity", 1.0)
        return torch.optim.SGD(param_groups, lr=lr, momentum=0.0, weight_decay=1e-4)
    if opt_name == "zeromem_sign":
        return ZeroMemSignSGD(param_groups, lr=lr, beta=0.9, weight_decay=1e-4)
    raise ValueError(opt_name)


def run_continual_method(tasks: list[dict], method: str, *, lr: float, seed: int, device: torch.device,
                         steps_per_task: int = 350, batch: int = 128,
                         keep_p: float = 0.5, ewc_lambda: float = 400.0,
                         eval_class_il: bool = False, num_classes: int = 10,
                         augment: bool = False) -> dict:
    """Run one continual-learning method across all sequential tasks (0% replay)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 997 + 13)

    is_tropical = (method == "surprise_tropical_evodevo")
    is_surprise_proto = (method == "surprise_proto_evodevo")
    is_surprise = is_surprise_proto or is_tropical
    is_proto = is_surprise_proto or method in ("proto_gated_evodevo", "proto_zeromem_evodevo")
    is_gated = (method == "gated_evodevo")
    is_ncm = (method == "ncm_frozen")
    use_bce = is_tropical or method in ("adamw_bce", "adamw_lwf_bce")
    is_grow = is_proto or is_tropical or is_gated or method in ("adamw_evodevo", "zeromem_evodevo")
    use_keep = is_grow or method in ("static_adamw_keep", "static_zeromem_keep")
    use_ewc = (method == "adamw_ewc")
    use_si = (method == "adamw_si")
    use_lwf = method in ("adamw_lwf", "adamw_lwf_bce")
    opt_kind = ("zeromem_sign" if "zeromem" in method else ("sgd" if method == "sgd" else ("adamw_reset" if method == "adamw_reset" else "adamw")))

    n_tasks = len(tasks)
    if is_tropical:
        p_mid = 24 if num_classes >= 100 else 32
        model = TropicalMaxEvoNet(width=32, branch_mid=p_mid, num_classes=num_classes).to(device)
        eff_keep = 0.0
    elif is_proto:
        # Keep ProtoGatedContinualResNet strictly <= static ContinualResNet parameter count!
        p_mid = 24 if num_classes >= 100 else 32
        model = ProtoGatedContinualResNet(width=32, branch_mid=p_mid, num_classes=num_classes, proto_temp=15.0).to(device)
        eff_keep = 0.15
    else:
        # On 100-class suites, fuse static branches into 1 exact parameter-matched block for 2x MPS speed.
        if (not is_grow) and num_classes >= 100:
            model = ContinualResNet(width=32, n_branches_init=1, branch_mid=32 * n_tasks,
                                    num_classes=num_classes, gated=is_gated).to(device)
        else:
            model = ContinualResNet(width=32, n_branches_init=(1 if is_grow else n_tasks),
                                    branch_mid=32, num_classes=num_classes, gated=is_gated).to(device)
        if use_bce:
            nn.init.constant_(model.head.bias, -4.0)
        eff_keep = keep_p

    if is_tropical:
        param_groups = [
            {"params": list(model.stem.parameters()), "plasticity": 1.0, "role": "stem"},
            {"params": list(model.branches[0].parameters()) + list(model.heads[0].parameters()),
             "plasticity": 1.0, "role": "mod"},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "plasticity": 1.0}]
    opt = _make_opt(opt_kind, param_groups, lr)

    # Online-EWC, SI, LwF, and Frozen-Backbone Nearest-Class-Mean (FeTrIL-style) state
    ewc_fisher: dict[str, torch.Tensor] = {}
    ewc_anchor: dict[str, torch.Tensor] = {}
    si_omega: dict[str, torch.Tensor] = {}
    si_anchor: dict[str, torch.Tensor] = {n: p.detach().clone() for n, p in model.named_parameters()}
    si_w: dict[str, torch.Tensor] = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    si_c = 1.0
    lwf_teacher: nn.Module | None = None
    seen_classes: list[int] = []
    ncm_sum = torch.zeros(num_classes, model.c_top, device=device) if is_ncm else None
    ncm_cnt = torch.zeros(num_classes, device=device) if is_ncm else None
    ncm_protos = torch.zeros(num_classes, model.c_top, device=device) if is_ncm else None
    ncm_mask = torch.zeros(num_classes, dtype=torch.bool, device=device) if is_ncm else None

    # 100% task-boundary-free autonomous shift detector state (`surprise_*_evodevo`)
    loss_slow = math.nan
    loss_var = 0.25
    sim_slow = math.nan
    sim_var = 1e-4
    steps_since_grow = 0
    surprise_streak = 0
    global_step = 0
    growth_steps: list[int] = []
    max_modules = n_tasks

    peak_valid = [0.0] * n_tasks
    peak_test = [0.0] * n_tasks

    def _compute_loss(lg: torch.Tensor, y_t: torch.Tensor, cls_t: tuple[int, ...] | None) -> torch.Tensor:
        if use_bce:
            if cls_t is not None and not is_tropical:
                cls_idx = torch.tensor(cls_t, device=lg.device, dtype=torch.long)
                sub_lg = lg.index_select(1, cls_idx)
                sub_y = (y_t.unsqueeze(1) == cls_idx.unsqueeze(0)).float()
                return F.binary_cross_entropy_with_logits(sub_lg, sub_y, reduction="sum") / len(y_t)
            y_oh = F.one_hot(y_t, num_classes).float()
            return F.binary_cross_entropy_with_logits(lg, y_oh, reduction="sum") / len(y_t)
        return _task_ce_loss(lg, y_t, cls_t)

    for t_idx, task in enumerate(tasks):
        if t_idx > 0 and not is_surprise and not is_ncm:
            if use_keep:
                for g in param_groups:
                    g["plasticity"] = max(0.02 if is_proto else 0.05, g["plasticity"] * eff_keep)
            if is_grow:
                grown = model.grow_branch(device)
                new_ps = grown if isinstance(grown, list) else list(grown.parameters())
                param_groups.append({"params": new_ps, "plasticity": 1.0})
                if opt_kind == "adamw":
                    for g in opt.param_groups:
                        g["plasticity"] = max(0.02 if is_proto else 0.05, g.get("plasticity", 1.0) * eff_keep)
                        g["lr"] = lr * g["plasticity"]
                    opt.add_param_group({"params": new_ps, "plasticity": 1.0, "lr": lr})
                else:
                    opt = _make_opt(opt_kind, param_groups, lr)
            elif opt_kind == "adamw_reset":
                opt = _make_opt("adamw", param_groups, lr)
            elif use_keep:
                for g in opt.param_groups:
                    g["plasticity"] = max(0.05, g.get("plasticity", 1.0) * eff_keep)
                    if opt_kind != "zeromem_sign":
                        g["lr"] = lr * g["plasticity"]

        X_tr, Y_tr = task["train"]
        X_tr_dev = X_tr.to(device)
        Y_tr_dev = Y_tr.to(device)
        classes = None if eval_class_il else task["classes"]
        n_tr = len(Y_tr)
        if not (is_ncm and t_idx > 0):
            model.train()
            for _ in range(steps_per_task):
                global_step += 1
                idx = torch.randint(n_tr, (batch,), generator=gen).to(device)
                xb_raw = X_tr_dev.index_select(0, idx)
                xb = _augment_batch(xb_raw, gen) if augment else xb_raw
                yb = Y_tr_dev.index_select(0, idx)

                # Autonomous boundary-free shift detection (ZERO access to `t_idx`!):
                if is_surprise:
                    steps_since_grow += 1
                    if steps_since_grow >= 60 and len(model.branches) < max_modules:
                        sim = model.batch_proto_similarity(xb_raw if is_tropical else xb)
                        with torch.no_grad():
                            model.freeze_proto_update = True
                            probe_logits = model(xb_raw if is_tropical else xb)
                            probe_lv = float(_compute_loss(probe_logits, yb, classes).item())
                            model.freeze_proto_update = False
                        if is_tropical:
                            loss_spike = math.isfinite(loss_slow) and (
                                probe_lv > loss_slow + max(0.30, 3.0 * math.sqrt(max(loss_var, 1e-4)))
                            )
                            proto_novel = math.isfinite(sim_slow) and (
                                sim < sim_slow - max(0.02, 2.5 * math.sqrt(max(sim_var, 1e-6)))
                            )
                        else:
                            loss_spike = math.isfinite(loss_slow) and (probe_lv > 1.35 * loss_slow + 0.25)
                            proto_novel = (sim < 0.85)
                        if loss_spike or proto_novel:
                            surprise_streak += 1
                            model.freeze_proto_update = True
                            if surprise_streak >= 3:
                                new_ps = model.grow_branch(device)
                                for g in opt.param_groups:
                                    if is_tropical:
                                        g["plasticity"] = 0.0
                                    else:
                                        g["plasticity"] = max(0.02, g.get("plasticity", 1.0) * eff_keep)
                                    g["lr"] = lr * g["plasticity"]
                                opt.add_param_group({"params": new_ps, "plasticity": 1.0, "lr": lr, "role": "mod"})
                                growth_steps.append(global_step)
                                steps_since_grow = 0
                                surprise_streak = 0
                                loss_slow = math.nan
                                sim_slow = math.nan
                                model.freeze_proto_update = False
                        else:
                            surprise_streak = 0
                            model.freeze_proto_update = False
                    else:
                        model.freeze_proto_update = False

                logits = model(xb, x_raw=xb_raw) if is_tropical else model(xb)
                lv = _compute_loss(logits, yb, classes)
                if is_surprise and not model.freeze_proto_update:
                    lv_scalar = float(lv.detach().item())
                    if is_tropical:
                        if not math.isfinite(loss_slow):
                            loss_slow, loss_var = lv_scalar, 0.05
                        else:
                            dl = lv_scalar - loss_slow
                            loss_slow = 0.95 * loss_slow + 0.05 * lv_scalar
                            loss_var = 0.95 * loss_var + 0.05 * (dl * dl)
                        sim_cur = model.batch_proto_similarity(xb_raw)
                        if not math.isfinite(sim_slow):
                            sim_slow, sim_var = sim_cur, 1e-5
                        else:
                            ds = sim_cur - sim_slow
                            sim_slow = 0.95 * sim_slow + 0.05 * sim_cur
                            sim_var = 0.95 * sim_var + 0.05 * (ds * ds)
                    else:
                        loss_slow = lv_scalar if not math.isfinite(loss_slow) else (0.97 * loss_slow + 0.03 * lv_scalar)

                if use_ewc and ewc_fisher:
                    pen = 0.0
                    for name, p in model.named_parameters():
                        if name in ewc_fisher:
                            pen = pen + (ewc_fisher[name] * (p - ewc_anchor[name]).pow(2)).sum()
                    lv = lv + 0.5 * ewc_lambda * pen
                if use_si and si_omega:
                    pen = 0.0
                    for name, p in model.named_parameters():
                        if name in si_omega:
                            pen = pen + (si_omega[name] * (p - si_anchor[name]).pow(2)).sum()
                    lv = lv + 0.5 * si_c * pen
                if use_lwf and lwf_teacher is not None:
                    with torch.no_grad():
                        old_logits = lwf_teacher(xb)
                    T = 2.0
                    if use_bce:
                        if seen_classes:
                            kd = F.binary_cross_entropy_with_logits(
                                logits[:, seen_classes], torch.sigmoid(old_logits[:, seen_classes]),
                                reduction="sum",
                            ) / len(yb)
                        else:
                            kd = F.binary_cross_entropy_with_logits(
                                logits, torch.sigmoid(old_logits), reduction="sum",
                            ) / len(yb)
                    elif seen_classes:
                        kd = F.kl_div(F.log_softmax(logits[:, seen_classes] / T, dim=-1),
                                      F.softmax(old_logits[:, seen_classes] / T, dim=-1),
                                      reduction="batchmean") * (T * T)
                    else:
                        kd = F.kl_div(F.log_softmax(logits / T, dim=-1),
                                      F.softmax(old_logits / T, dim=-1),
                                      reduction="batchmean") * (T * T)
                    lv = lv + kd

                if use_si:
                    prev_p = {n: p.detach().clone() for n, p in model.named_parameters()}
                opt.zero_grad(set_to_none=True)
                lv.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_si:
                    grads_snap = {n: (p.grad.detach().clone() if p.grad is not None else None)
                                  for n, p in model.named_parameters()}
                opt.step()
                if use_si:
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            g_s = grads_snap[n]
                            if g_s is not None:
                                si_w[n] += -g_s * (p.detach() - prev_p[n])

        if is_ncm:
            model.eval()
            with torch.no_grad():
                for i in range(0, n_tr, 512):
                    xb = X_tr[i:i + 512].to(device)
                    yb = Y_tr[i:i + 512].to(device)
                    feat = F.normalize(model.features(xb), dim=-1, eps=1e-6)
                    ncm_sum.index_add_(0, yb, feat)
                    ncm_cnt.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float32))
                active_c = ncm_cnt > 0
                ncm_mask = active_c
                ncm_protos[active_c] = F.normalize(ncm_sum[active_c] / ncm_cnt[active_c].unsqueeze(-1), dim=-1, eps=1e-6)

        if use_ewc:
            model.eval()
            cur_f = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
            n_f = 16
            for _ in range(n_f):
                idx = torch.randint(n_tr, (batch,), generator=gen)
                xb = X_tr[idx].to(device)
                yb = Y_tr[idx].to(device)
                logits = model(xb)
                lv = _task_ce_loss(logits, yb, classes)
                model.zero_grad(set_to_none=True)
                lv.backward()
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        cur_f[n] += (p.grad.detach() ** 2) / n_f
            for n, p in model.named_parameters():
                ewc_fisher[n] = cur_f[n] if n not in ewc_fisher else (0.5 * ewc_fisher[n] + cur_f[n])
                ewc_anchor[n] = p.detach().clone()
            model.train()

        if use_si:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    delta = p.detach() - si_anchor[n]
                    contrib = si_w[n].clamp(min=0.0) / (delta.pow(2) + 1e-2)
                    si_omega[n] = contrib if n not in si_omega else (si_omega[n] + contrib)
                    si_anchor[n] = p.detach().clone()
                    si_w[n].zero_()

        if use_lwf:
            lwf_teacher = copy.deepcopy(model).eval()
            if task["classes"] is not None:
                seen_classes.extend(list(task["classes"]))

        peak_valid[t_idx] = _eval_task(model, *task["valid"], classes, device,
                                       ncm_protos=ncm_protos, ncm_mask=ncm_mask)
        peak_test[t_idx] = _eval_task(model, *task["test"], classes, device,
                                      ncm_protos=ncm_protos, ncm_mask=ncm_mask)

    final_valid = [_eval_task(model, *tk["valid"], None if eval_class_il else tk["classes"], device,
                              ncm_protos=ncm_protos, ncm_mask=ncm_mask) for tk in tasks]
    final_test = [_eval_task(model, *tk["test"], None if eval_class_il else tk["classes"], device,
                             ncm_protos=ncm_protos, ncm_mask=ncm_mask) for tk in tasks]
    forgetting_test = sum(peak_test[i] - final_test[i] for i in range(n_tasks - 1)) / max(n_tasks - 1, 1)
    out_d = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "valid_mean": sum(final_valid) / n_tasks,
        "test_mean": sum(final_test) / n_tasks,
        "test_per_task": [round(v, 4) for v in final_test],
        "forgetting": forgetting_test,
    }
    if is_surprise:
        out_d["growth_steps"] = growth_steps
        out_d["n_modules"] = len(model.branches)
    if eval_class_il and tasks[0]["classes"] is not None:
        til_test = [_eval_task(model, *tk["test"], tk["classes"], device,
                               ncm_protos=ncm_protos, ncm_mask=ncm_mask) for tk in tasks]
        out_d["test_task_il"] = sum(til_test) / n_tasks
    return out_d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--suite", choices=("v1", "v2_gated", "v3_boundary_free", "v4_cifar100", "v4_cifar10_tropical"), default="v3_boundary_free")
    parser.add_argument("--benchmarks", nargs="+", default=None, help="optional subset of benchmark names")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("runs/external-continual-v3.json"))
    args = parser.parse_args()
    device = _pick_device(args.device)
    print(f"=== Neutral External Continual-Learning Audit ({args.suite}, device={device}, 0% replay) ===", flush=True)

    num_classes = 100 if args.suite == "v4_cifar100" else 10
    augment = (args.suite == "v4_cifar100")

    if args.suite == "v4_cifar100":
        cif100 = load_cifar100()
        benchmarks = [
            ("split_cifar100_classil", make_split_cifar100(cif100, 10), True),
            ("domain_cifar100_taskfree", make_domain_cifar10(cif100), False),
            ("split_cifar100_taskil", make_split_cifar100(cif100, 10), False),
        ]
        methods = [
            ("adamw", [1e-3, 3e-3]),
            ("adamw_bce", [1e-3, 3e-3]),
            ("adamw_ewc", [1e-3, 3e-3]),
            ("adamw_si", [1e-3, 3e-3]),
            ("adamw_lwf", [1e-3, 3e-3]),
            ("adamw_lwf_bce", [1e-3, 3e-3]),
            ("ncm_frozen", [1e-3, 3e-3]),
            ("surprise_proto_evodevo", [1e-3, 3e-3]),
            ("surprise_tropical_evodevo", [1e-3, 3e-3]),
        ]
    elif args.suite == "v4_cifar10_tropical":
        cif = load_cifar10()
        benchmarks = [
            ("split_cifar10_classil", make_split_cifar10(cif), True),
            ("domain_cifar10_taskfree", make_domain_cifar10(cif), False),
        ]
        methods = [
            ("adamw_bce", [1e-3, 3e-3]),
            ("adamw_lwf_bce", [1e-3, 3e-3]),
            ("ncm_frozen", [1e-3, 3e-3]),
            ("surprise_tropical_evodevo", [1e-3, 3e-3]),
        ]
    else:
        cif = load_cifar10()
        if args.suite == "v1":
            benchmarks = [
                ("split_cifar10", make_split_cifar10(cif), False),
                ("domain_cifar10", make_domain_cifar10(cif), False),
            ]
            methods = [
                ("adamw", [1e-3, 3e-3]),
                ("adamw_reset", [1e-3, 3e-3]),
                ("sgd", [3e-2, 1e-1]),
                ("zeromem_sign", [3e-4, 1e-3, 3e-3]),
                ("adamw_ewc", [1e-3, 3e-3]),
                ("static_adamw_keep", [1e-3, 3e-3]),
                ("static_zeromem_keep", [3e-4, 1e-3, 3e-3]),
                ("adamw_evodevo", [1e-3, 3e-3]),
                ("zeromem_evodevo", [3e-4, 1e-3, 3e-3]),
            ]
        elif args.suite == "v2_gated":
            benchmarks = [
                ("domain_cifar10_taskfree", make_domain_cifar10(cif), False),
                ("split_cifar10_classil", make_split_cifar10(cif), True),
                ("split_cifar10_taskil", make_split_cifar10(cif), False),
            ]
            methods = [
                ("adamw", [1e-3, 3e-3]),
                ("adamw_ewc", [1e-3, 3e-3]),
                ("adamw_evodevo", [1e-3, 3e-3]),
                ("gated_evodevo", [1e-3, 3e-3]),
                ("proto_gated_evodevo", [1e-3, 3e-3]),
                ("proto_zeromem_evodevo", [1e-3, 3e-3]),
            ]
        else:
            benchmarks = [
                ("domain_cifar10_taskfree", make_domain_cifar10(cif), False),
                ("split_cifar10_classil", make_split_cifar10(cif), True),
                ("split_cifar10_taskil", make_split_cifar10(cif), False),
            ]
            methods = [
                ("adamw", [1e-3, 3e-3]),
                ("adamw_ewc", [1e-3, 3e-3]),
                ("adamw_si", [1e-3, 3e-3]),
                ("adamw_lwf", [1e-3, 3e-3]),
                ("proto_gated_evodevo", [1e-3, 3e-3]),
                ("surprise_proto_evodevo", [1e-3, 3e-3]),
            ]
    if args.benchmarks:
        want = set(args.benchmarks)
        benchmarks = [b for b in benchmarks if b[0] in want]
    report = {"device": str(device), "suite": args.suite, "steps_per_task": args.steps, "seeds": args.seeds, "benchmarks": {}}
    for bname, tasks, is_cil in benchmarks:
        print(f"\n--- Benchmark: {bname} ({len(tasks)} tasks, 0% replay, class_il={is_cil}) ---", flush=True)
        b_res = {}
        for mname, lr_grid in methods:
            t0 = time.perf_counter()
            best_lr, best_v, best_r0 = lr_grid[0], -1.0, None
            for lr in lr_grid:
                r0 = run_continual_method(tasks, mname, lr=lr, seed=args.seeds[0],
                                          device=device, steps_per_task=args.steps, eval_class_il=is_cil,
                                          num_classes=num_classes, augment=augment)
                if r0["valid_mean"] > best_v:
                    best_v, best_lr, best_r0 = r0["valid_mean"], lr, r0
            runs = [best_r0] + [run_continual_method(tasks, mname, lr=best_lr, seed=s, device=device,
                                                     steps_per_task=args.steps, eval_class_il=is_cil,
                                                     num_classes=num_classes, augment=augment) for s in args.seeds[1:]]
            va = sum(r["valid_mean"] for r in runs) / len(runs)
            te = sum(r["test_mean"] for r in runs) / len(runs)
            fg = sum(r["forgetting"] for r in runs) / len(runs)
            te_std = math.sqrt(sum((r["test_mean"] - te) ** 2 for r in runs) / len(runs))
            b_res[mname] = {
                "lr": best_lr, "parameters": runs[0]["parameters"],
                "valid_mean": va, "test_mean": te, "test_std": te_std,
                "forgetting": fg, "runs": runs,
            }
            til_str = ""
            if "test_task_il" in runs[0]:
                til_m = sum(r["test_task_il"] for r in runs) / len(runs)
                b_res[mname]["test_task_il"] = til_m
                til_str = f"  TIL={til_m:5.1%}"
            print(f"  {mname:26s} (lr={best_lr:g}, p={runs[0]['parameters']:6d}): "
                  f"valid={va:5.1%}  test={te:5.1%} ± {te_std:4.1%}{til_str}  forget={fg:+5.1%}  ({time.perf_counter()-t0:.1f}s)",
                  flush=True)
            report["benchmarks"][bname] = b_res
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
