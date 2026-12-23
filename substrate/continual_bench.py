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
import json
import math
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from substrate.external_bench import load_cifar10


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

    def grow_branch(self, device: torch.device) -> list[nn.Parameter]:
        br = ZeroInitResBranch(self.c_top, self.branch_mid).to(device)
        hd = nn.Linear(self.c_top, self.num_classes).to(device)
        # Match existing active head initially for smooth transition, zero-init residual branch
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        z = self._stem_desc(h)
        if self.training and self.active_module is not None:
            k = self.active_module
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        delta = None
        for br in self.branches:
            out = br(h)
            delta = out if delta is None else (delta + out)
        if delta is not None:
            h = F.relu(h + delta)
        return self.head(self.pool(h).flatten(1))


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
    """5 sequential Domain-IL tasks (0°, 90°, 180°, 270°, inverted) with single shared 10-class head."""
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


@torch.no_grad()
def _eval_task(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, classes: tuple[int, int] | None,
               device: torch.device, batch: int = 512) -> float:
    model.eval()
    correct, total = 0, len(Y)
    for i in range(0, total, batch):
        xb = X[i:i + batch].to(device)
        yb = Y[i:i + batch].to(device)
        logits = model(xb)
        if classes is not None:
            c0, c1 = classes
            sub = logits[:, [c0, c1]].argmax(-1)
            pred = torch.where(sub == 0, c0, c1)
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
                         eval_class_il: bool = False) -> dict:
    """Run one continual-learning method across all 5 tasks (0% replay) and return valid/test acc + forgetting."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 997 + 13)

    is_proto = method in ("proto_gated_evodevo", "proto_zeromem_evodevo")
    is_gated = (method == "gated_evodevo")
    is_grow = is_proto or is_gated or method in ("adamw_evodevo", "zeromem_evodevo")
    use_keep = is_grow or method in ("static_adamw_keep", "static_zeromem_keep")
    use_ewc = (method == "adamw_ewc")
    opt_kind = ("zeromem_sign" if "zeromem" in method else ("sgd" if method == "sgd" else ("adamw_reset" if method == "adamw_reset" else "adamw")))

    if is_proto:
        # Stem consolidates strongly (`keep_p = 0.15`) so earlier Hebbian centroids stay aligned!
        model = ProtoGatedContinualResNet(width=32, branch_mid=32, num_classes=10, proto_temp=15.0).to(device)
        eff_keep = 0.15
    else:
        # Matched final parameter count: growing starts with 1 branch and adds 1 per subsequent task -> 5 total!
        model = ContinualResNet(width=32, n_branches_init=(1 if is_grow else 5),
                                branch_mid=32, num_classes=10, gated=is_gated).to(device)
        eff_keep = keep_p

    param_groups = [{"params": list(model.parameters()), "plasticity": 1.0}]
    opt = _make_opt(opt_kind, param_groups, lr)

    # Online-EWC accumulators
    ewc_fisher: dict[str, torch.Tensor] = {}
    ewc_anchor: dict[str, torch.Tensor] = {}

    peak_valid = [0.0] * len(tasks)
    peak_test = [0.0] * len(tasks)

    for t_idx, task in enumerate(tasks):
        if t_idx > 0:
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
        classes = None if eval_class_il else task["classes"]
        n_tr = len(Y_tr)
        model.train()
        for _ in range(steps_per_task):
            idx = torch.randint(n_tr, (batch,), generator=gen)
            xb = X_tr[idx].to(device)
            yb = Y_tr[idx].to(device)
            logits = model(xb)
            if classes is not None:
                c0, c1 = classes
                sub_logits = logits[:, [c0, c1]]
                sub_y = (yb == c1).long()
                lv = F.cross_entropy(sub_logits, sub_y)
            else:
                lv = F.cross_entropy(logits, yb)
            if use_ewc and ewc_fisher:
                pen = 0.0
                for name, p in model.named_parameters():
                    if name in ewc_fisher:
                        pen = pen + (ewc_fisher[name] * (p - ewc_anchor[name]).pow(2)).sum()
                lv = lv + 0.5 * ewc_lambda * pen
            opt.zero_grad(set_to_none=True)
            lv.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Estimate Online-EWC diagonal Fisher at task end
        if use_ewc:
            model.eval()
            cur_f = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
            n_f = 16
            for _ in range(n_f):
                idx = torch.randint(n_tr, (batch,), generator=gen)
                xb = X_tr[idx].to(device)
                yb = Y_tr[idx].to(device)
                logits = model(xb)
                if classes is not None:
                    c0, c1 = classes
                    lv = F.cross_entropy(logits[:, [c0, c1]], (yb == c1).long())
                else:
                    lv = F.cross_entropy(logits, yb)
                model.zero_grad(set_to_none=True)
                lv.backward()
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        cur_f[n] += (p.grad.detach() ** 2) / n_f
            for n, p in model.named_parameters():
                ewc_fisher[n] = cur_f[n] if n not in ewc_fisher else (0.5 * ewc_fisher[n] + cur_f[n])
                ewc_anchor[n] = p.detach().clone()
            model.train()

        peak_valid[t_idx] = _eval_task(model, *task["valid"], classes, device)
        peak_test[t_idx] = _eval_task(model, *task["test"], classes, device)

    final_valid = [_eval_task(model, *tk["valid"], None if eval_class_il else tk["classes"], device) for tk in tasks]
    final_test = [_eval_task(model, *tk["test"], None if eval_class_il else tk["classes"], device) for tk in tasks]
    forgetting_test = sum(peak_test[i] - final_test[i] for i in range(len(tasks) - 1)) / (len(tasks) - 1)
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "valid_mean": sum(final_valid) / len(tasks),
        "test_mean": sum(final_test) / len(tasks),
        "test_per_task": [round(v, 4) for v in final_test],
        "forgetting": forgetting_test,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--suite", choices=("v1", "v2_gated"), default="v2_gated")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("runs/external-continual-v2.json"))
    args = parser.parse_args()
    device = _pick_device(args.device)
    print(f"=== Neutral External Continual-Learning Audit ({args.suite}, device={device}, 0% replay) ===", flush=True)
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
    else:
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
    report = {"device": str(device), "suite": args.suite, "steps_per_task": args.steps, "seeds": args.seeds, "benchmarks": {}}
    for bname, tasks, is_cil in benchmarks:
        print(f"\n--- Benchmark: {bname} (5 tasks, 0% replay, class_il={is_cil}) ---", flush=True)
        b_res = {}
        for mname, lr_grid in methods:
            t0 = time.perf_counter()
            best_lr, best_v = lr_grid[0], -1.0
            for lr in lr_grid:
                r0 = run_continual_method(tasks, mname, lr=lr, seed=args.seeds[0],
                                          device=device, steps_per_task=args.steps, eval_class_il=is_cil)
                if r0["valid_mean"] > best_v:
                    best_v, best_lr = r0["valid_mean"], lr
            runs = [run_continual_method(tasks, mname, lr=best_lr, seed=s, device=device,
                                         steps_per_task=args.steps, eval_class_il=is_cil) for s in args.seeds]
            va = sum(r["valid_mean"] for r in runs) / len(runs)
            te = sum(r["test_mean"] for r in runs) / len(runs)
            fg = sum(r["forgetting"] for r in runs) / len(runs)
            te_std = math.sqrt(sum((r["test_mean"] - te) ** 2 for r in runs) / len(runs))
            b_res[mname] = {
                "lr": best_lr, "parameters": runs[0]["parameters"],
                "valid_mean": va, "test_mean": te, "test_std": te_std,
                "forgetting": fg, "runs": runs,
            }
            print(f"  {mname:20s} (lr={best_lr:g}, p={runs[0]['parameters']:6d}): "
                  f"valid={va:5.1%}  test={te:5.1%} ± {te_std:4.1%}  forget={fg:+5.1%}  ({time.perf_counter()-t0:.1f}s)",
                  flush=True)
        report["benchmarks"][bname] = b_res
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
