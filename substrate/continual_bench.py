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


class ContinualResNet(nn.Module):
    """GroupNorm CIFAR-10 ResNet supporting bit-exact mid-lifetime residual branch growth.

    Uses GroupNorm (zero running batch statistics to corrupt across continual shifts!)
    so static and growing models are compared cleanly with matched final parameter counts.
    """

    def __init__(self, width: int = 32, n_branches_init: int = 5, branch_mid: int = 32,
                 num_classes: int = 10):
        super().__init__()
        self.width = width
        self.branch_mid = branch_mid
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
        self.branches = nn.ModuleList(
            [ZeroInitResBranch(self.c_top, branch_mid) for _ in range(n_branches_init)]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(self.c_top, num_classes)

    def grow_branch(self, device: torch.device) -> nn.Module:
        br = ZeroInitResBranch(self.c_top, self.branch_mid).to(device)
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
                         keep_p: float = 0.5, ewc_lambda: float = 400.0) -> dict:
    """Run one continual-learning method across all 5 tasks (0% replay) and return valid/test acc + forgetting."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 997 + 13)

    is_grow = method in ("adamw_evodevo", "zeromem_evodevo")
    use_keep = method in ("adamw_evodevo", "zeromem_evodevo", "static_adamw_keep", "static_zeromem_keep")
    use_ewc = (method == "adamw_ewc")
    opt_kind = ("zeromem_sign" if "zeromem" in method else ("sgd" if method == "sgd" else ("adamw_reset" if method == "adamw_reset" else "adamw")))

    # Matched final parameter count: growing starts with 1 branch and adds 1 per subsequent task -> 5 total!
    # Static starts with all 5 branches at t=0 -> EXACT SAME final parameter count!
    model = ContinualResNet(width=32, n_branches_init=(1 if is_grow else 5), branch_mid=32, num_classes=10).to(device)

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
                    g["plasticity"] = max(0.05, g["plasticity"] * keep_p)
            if is_grow:
                br = model.grow_branch(device)
                param_groups.append({"params": list(br.parameters()), "plasticity": 1.0})
                if opt_kind == "adamw":
                    # Preserve surviving AdamW states while scaling old-group LR by keep_p!
                    for g in opt.param_groups:
                        g["plasticity"] = max(0.05, g.get("plasticity", 1.0) * keep_p)
                        g["lr"] = lr * g["plasticity"]
                    opt.add_param_group({"params": list(br.parameters()), "plasticity": 1.0, "lr": lr})
                else:
                    opt = _make_opt(opt_kind, param_groups, lr)
            elif opt_kind == "adamw_reset":
                opt = _make_opt("adamw", param_groups, lr)
            elif use_keep:
                for g in opt.param_groups:
                    g["plasticity"] = max(0.05, g.get("plasticity", 1.0) * keep_p)
                    if opt_kind != "zeromem_sign":
                        g["lr"] = lr * g["plasticity"]

        X_tr, Y_tr = task["train"]
        classes = task["classes"]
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

    final_valid = [_eval_task(model, *tk["valid"], tk["classes"], device) for tk in tasks]
    final_test = [_eval_task(model, *tk["test"], tk["classes"], device) for tk in tasks]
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
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("runs/external-continual.json"))
    args = parser.parse_args()
    device = _pick_device(args.device)
    print(f"=== Neutral External Continual-Learning Audit (device={device}, 0% replay) ===", flush=True)
    cif = load_cifar10()

    benchmarks = [
        ("split_cifar10", make_split_cifar10(cif)),
        ("domain_cifar10", make_domain_cifar10(cif)),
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
    report = {"device": str(device), "steps_per_task": args.steps, "seeds": args.seeds, "benchmarks": {}}
    for bname, tasks in benchmarks:
        print(f"\n--- Benchmark: {bname} (5 tasks, 0% replay) ---", flush=True)
        b_res = {}
        for mname, lr_grid in methods:
            t0 = time.perf_counter()
            best_lr, best_v = lr_grid[0], -1.0
            for lr in lr_grid:
                r0 = run_continual_method(tasks, mname, lr=lr, seed=args.seeds[0],
                                          device=device, steps_per_task=args.steps)
                if r0["valid_mean"] > best_v:
                    best_v, best_lr = r0["valid_mean"], lr
            runs = [run_continual_method(tasks, mname, lr=best_lr, seed=s, device=device,
                                         steps_per_task=args.steps) for s in args.seeds]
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
