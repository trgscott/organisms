"""Gradient training of a graph genome's parameters, with default Adam or an evolvable rule Graph."""
from __future__ import annotations

import math
import platform
import subprocess
import sys
from typing import Callable

import numpy as np
import torch

from substrate.graph import (
    RULE_BASE_INPUTS_EXT, Graph, compile_graph, compile_graph_with_local_stats,
    inherit_params, init_params, rule_arity, trace_shapes,
)

_META_CACHE: dict | None = None


def run_metadata() -> dict:
    """Capture reproducibility metadata (git commit, dirty state, runtime versions, threads)."""
    global _META_CACHE
    if _META_CACHE is None:
        git_commit, git_dirty = "unknown", None
        try:
            sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            st = subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            git_commit, git_dirty = sha, bool(st)
        except Exception:
            pass
        _META_CACHE = {
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        }
    return {**_META_CACHE, "torch_threads": torch.get_num_threads()}


def estimate_graph_ops(graph: Graph) -> int:
    """Approximate per-example forward scalar ops (MACs/FLOPs) for compute-efficiency tracking."""
    shapes = trace_shapes(graph)

    def _body_ops(nodes, in_shapes_b, bodies_map, depth=0) -> int:
        if depth > 4:
            return 0
        # Estimate inner body ops conservatively from node types & leading dimensions
        total = 0
        for n in nodes:
            if n.op == "linear":
                w = int(n.attrs.get("width", 1))
                total += max(w, 1) * max(w, 1)
            elif n.op == "matmul":
                total += 64
            elif n.op not in ("input", "const", "param", "reshape", "permute", "stopgrad"):
                total += 16
        return total

    total = 0
    for i, node in enumerate(graph.nodes):
        out_elems = math.prod(shapes[i]) if shapes[i] else 1
        op = node.op
        if op in ("input", "const", "param", "reshape", "permute", "stopgrad"):
            continue
        if op == "linear":
            in_sh = shapes[node.inputs[0]]
            in_feat = in_sh[-1] if in_sh else 1
            total += out_elems * in_feat
        elif op == "matmul":
            sa = shapes[node.inputs[0]]
            k_dim = sa[-1] if sa else 1
            total += out_elems * k_dim
        elif op == "call":
            body = graph.bodies.get(node.attrs.get("body", ""))
            total += out_elems + (_body_ops(body.nodes, [], graph.bodies, 1) if body is not None else 0)
        elif op == "scan":
            seq_sh = shapes[node.inputs[0]]
            seq_len = seq_sh[0] if seq_sh else 1
            body = graph.bodies.get(node.attrs.get("body", ""))
            total += seq_len * (out_elems + (_body_ops(body.nodes, [], graph.bodies, 1) if body is not None else 0))
        elif op == "loop":
            steps_l = int(node.attrs.get("steps", 1))
            body = graph.bodies.get(node.attrs.get("body", ""))
            total += steps_l * (out_elems + (_body_ops(body.nodes, [], graph.bodies, 1) if body is not None else 0))
        else:
            total += out_elems
    return max(int(total), 1)


def _as_inputs(x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _default_loss(outputs: list[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(outputs[0].expand(len(targets), -1), targets)


def _rule_input_flags(rule: Graph) -> dict:
    """Inspect which base inputs a 6-base or 10-base learning rule actually reads (lazy dispatch!)."""
    ins = {n.attrs["index"] for n in rule.nodes if n.op == "input"}
    for body in rule.bodies.values():
        ins.update(n.attrs["index"] for n in body.nodes if n.op == "input")
    n_base, n_states = rule_arity(rule)
    return {
        "n_base": n_base,
        "n_states": n_states,
        "use_grad": (1 in ins) or (5 in ins),
        "use_w_rms": 4 in ins,
        "use_g_rms": 5 in ins,
        "use_local": n_base >= RULE_BASE_INPUTS_EXT and ((8 in ins) or (9 in ins)),
    }


def _flatten_local_stats(p_names: list[str], plist: list[torch.Tensor],
                         stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
                         dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten per-parameter `(hebb, post_sq)` tensors to `(total_p, 1)` matching `flat_w`."""
    h_parts, ps_parts = [], []
    for k, p in zip(p_names, plist):
        st = stats.get(k)
        if st is not None and tuple(st[0].shape) == tuple(p.shape):
            h_parts.append(st[0].to(dtype=dtype).reshape(-1))
            ps_parts.append(st[1].to(dtype=dtype).reshape(-1))
        else:
            z = torch.zeros(p.numel(), dtype=dtype)
            h_parts.append(z)
            ps_parts.append(z)
    return torch.cat(h_parts).unsqueeze(1), torch.cat(ps_parts).unsqueeze(1)


def _per_tensor_rms(tensors: list[torch.Tensor], sizes: list[int], dtype: torch.dtype) -> torch.Tensor:
    parts = [torch.full((sz,), math.sqrt(float((t * t).mean().item())), dtype=dtype)
             for t, sz in zip(tensors, sizes)]
    return torch.cat(parts).unsqueeze(1)


def apply_rule_step(
    run_rule,
    rule_params: dict[str, torch.Tensor],
    p_names: list[str],
    plist: list[torch.Tensor],
    shapes: list[tuple[int, ...]],
    sizes: list[int],
    total_p: int,
    s_bufs: list[torch.Tensor],
    *,
    step_num: int,
    total_steps: int,
    last_loss: float,
    loss_delta: float,
    flags: dict,
    zeros_rms: torch.Tensor,
    zeros_flat: torch.Tensor,
    generator: torch.Generator,
    local_stats: dict | None = None,
    plasticities: list[float] | None = None,
) -> list[torch.Tensor] | None:
    """Execute one vectorized 6-base or 10-base `Graph.rule` parameter update in place.

    Shared by both `train()` and Evo-Devo's `develop_and_train()`. Returns updated flat
    carried-state buffers, or `None` if any output tensor is non-finite.
    """
    with torch.no_grad():
        w_list = [p.detach() for p in plist]
        flat_w = torch.cat([t.reshape(-1) for t in w_list]).unsqueeze(1)
        dtype = flat_w.dtype
        if flags["use_grad"]:
            g_list = [p.grad if p.grad is not None else torch.zeros_like(p) for p in plist]
            flat_g = torch.cat([t.reshape(-1) for t in g_list]).unsqueeze(1)
            g_rms = _per_tensor_rms(g_list, sizes, dtype) if flags["use_g_rms"] else zeros_rms
        else:
            flat_g = zeros_flat
            g_rms = zeros_rms
        t_t = torch.tensor([[float(step_num)]], dtype=dtype)
        prog_t = torch.tensor([[float(step_num) / float(max(total_steps, 1))]], dtype=dtype)
        w_rms = _per_tensor_rms(w_list, sizes, dtype) if flags["use_w_rms"] else zeros_rms
        rule_inputs = [flat_w, flat_g, t_t, prog_t, w_rms, g_rms]
        if flags["n_base"] >= RULE_BASE_INPUTS_EXT:
            loss_t = torch.tensor([[last_loss]], dtype=dtype)
            delta_t = torch.tensor([[loss_delta]], dtype=dtype)
            if flags["use_local"] and local_stats is not None:
                flat_hebb, flat_ps = _flatten_local_stats(p_names, plist, local_stats, dtype)
            else:
                flat_hebb, flat_ps = zeros_flat, zeros_flat
            rule_inputs.extend([loss_t, delta_t, flat_hebb, flat_ps])
        rule_inputs.extend(s_bufs)
        rule_outs = run_rule(rule_params, rule_inputs, generator)
        if any(not torch.isfinite(o).all() for o in rule_outs):
            return None
        dw_flat = rule_outs[0].expand(total_p, 1).squeeze(1)
        next_s = [o.expand(total_p, 1) for o in rule_outs[1:]]
        off = 0
        if plasticities is None:
            for p, sz, sh in zip(plist, sizes, shapes):
                p.add_(dw_flat[off:off + sz].reshape(sh))
                off += sz
        else:
            for p, sz, sh, alpha in zip(plist, sizes, shapes, plasticities):
                p.add_(dw_flat[off:off + sz].reshape(sh), alpha=alpha)
                off += sz
        return next_s


def train(graph: Graph, x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
          y: torch.Tensor, *, steps: int, lr: float = 1e-2, batch: int = 64, seed: int = 0,
          params: dict[str, torch.Tensor] | None = None,
          parent_params: dict[str, torch.Tensor] | None = None,
          rule: Graph | None = None,
          loss_fn: Callable[[list[torch.Tensor], torch.Tensor], torch.Tensor] | None = None,
          env: dict | None = None,
          early_stop: bool = False,
          full_batch: bool = False):
    """Train parameters on `loss_fn` / `env` (default: cross entropy on output 0).

    Uses `rule` if explicitly passed, else `graph.rule` if attached to the genome,
    else PyTorch Adam (`lr`). Supports both:
      - 6-base gradient rules: `(w, g, step, progress, w_rms, g_rms, *states)`
      - 10-base gradient-free / hybrid rules: `+ (loss, loss_delta, hebb, post_sq)`
    When `rule` does not reference `g` (input 1) or `g_rms` (input 5), `value.backward()`
    is skipped completely (running under `torch.no_grad()`), enabling pure gradient-free
    plasticity and non-differentiable discrete-reward environments!
    """
    generator = torch.Generator().manual_seed(seed)
    xs = _as_inputs(x)
    n_examples = len(y)
    objective = _default_loss if loss_fn is None else loss_fn
    if params is None:
        params = inherit_params(graph, parent_params, generator)
    active_rule = rule if rule is not None else graph.rule
    p_names = list(params.keys())
    plist = [params[k] for k in p_names]
    optimizer = None
    run_rule = None
    rule_params: dict[str, torch.Tensor] = {}
    shapes: list[tuple[int, ...]] = []
    sizes: list[int] = []
    total_p = 0
    s_bufs: list[torch.Tensor] = []
    flags: dict = {"n_base": 6, "n_states": 0, "use_grad": True, "use_w_rms": False, "use_g_rms": False, "use_local": False}
    use_grad = True
    use_local = False
    zeros_rms: torch.Tensor | None = None
    zeros_flat: torch.Tensor | None = None
    if plist:
        if active_rule is None:
            optimizer = torch.optim.Adam(plist, lr=lr)
        else:
            flags = _rule_input_flags(active_rule)
            use_grad = flags["use_grad"]
            use_local = flags["use_local"]
            run_rule = compile_graph(active_rule)
            dtype = plist[0].dtype
            rule_params = init_params(active_rule, torch.Generator().manual_seed(0), dtype=dtype)
            shapes = [tuple(p.shape) for p in plist]
            sizes = [p.numel() for p in plist]
            total_p = sum(sizes)
            s_bufs = [torch.zeros(total_p, 1, dtype=dtype) for _ in range(flags["n_states"])]
            zeros_rms = torch.zeros(1, 1, dtype=dtype)
            zeros_flat = torch.zeros(total_p, 1, dtype=dtype)

    run = compile_graph_with_local_stats(graph) if use_local else compile_graph(graph)
    last_loss = math.nan
    prev_loss = math.nan
    check_step = min(steps // 4, 250) if (early_stop and loss_fn is None and env is None and steps >= 400) else -1
    min_loss = math.inf
    recent: list[float] = []
    for step in range(steps):
        if full_batch:
            batch_xs = xs
            batch_y = y
        else:
            chosen = torch.randint(n_examples, (batch,), generator=generator)
            batch_xs = [t[chosen] for t in xs]
            batch_y = y[chosen]
        if use_local:
            run.reset_stats()
        if run_rule is not None and not use_grad:
            with torch.no_grad():
                if env is not None:
                    value = env["train_loss"](run, params, batch_xs, batch_y, generator)
                    outputs = None
                else:
                    outputs = run(params, batch_xs, generator)
                    value = objective(outputs, batch_y)
        else:
            if env is not None:
                value = env["train_loss"](run, params, batch_xs, batch_y, generator)
                outputs = None
            else:
                outputs = run(params, batch_xs, generator)
                value = objective(outputs, batch_y)
        last_loss = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
        if not math.isfinite(last_loss):
            return params, math.nan
        loss_delta = 0.0 if not math.isfinite(prev_loss) else (last_loss - prev_loss)
        prev_loss = last_loss
        # A graph whose output ignores every parameter has nothing to learn under backprop.
        if optimizer is None and run_rule is None:
            if early_stop:
                return params, last_loss
            continue
        if (optimizer is not None or use_grad) and (not isinstance(value, torch.Tensor) or not value.requires_grad):
            if early_stop:
                return params, last_loss
            continue
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
        else:
            if use_grad:
                for p in plist:
                    p.grad = None
                value.backward()
            next_s = apply_rule_step(
                run_rule, rule_params, p_names, plist, shapes, sizes, total_p, s_bufs,
                step_num=step + 1, total_steps=steps, last_loss=last_loss, loss_delta=loss_delta,
                flags=flags, zeros_rms=zeros_rms, zeros_flat=zeros_flat, generator=generator,
                local_stats=(run.get_stats() if use_local else None),
            )
            if next_s is None:
                return params, math.nan
            s_bufs = next_s
        if check_step > 0 and outputs is not None:
            if last_loss < min_loss:
                min_loss = last_loss
            if step >= check_step - 20:
                recent.append(last_loss)
            if step == check_step:
                chance = math.log(max(outputs[0].shape[-1], 2))
                if (sum(recent) / len(recent)) >= 0.99 * chance and min_loss >= 0.97 * chance:
                    return params, last_loss
                recent.clear()
    return params, last_loss


def loss(graph: Graph, params: dict[str, torch.Tensor],
         x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
         y: torch.Tensor, seed: int = 0,
         loss_fn: Callable[[list[torch.Tensor], torch.Tensor], torch.Tensor] | None = None) -> float:
    """Mean objective loss (default: cross entropy); a non-finite value is reported as 1e9."""
    xs = _as_inputs(x)
    objective = _default_loss if loss_fn is None else loss_fn
    run = compile_graph(graph)
    with torch.no_grad():
        outputs = run(params, xs, torch.Generator().manual_seed(seed))
        value = float(objective(outputs, y))
    return value if math.isfinite(value) else 1e9


def bounded_loss(graph: Graph, params: dict[str, torch.Tensor],
                 x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
                 y: torch.Tensor, seed: int = 0,
                 loss_fn: Callable[[list[torch.Tensor], torch.Tensor], torch.Tensor] | None = None,
                 env: dict | None = None) -> float:
    """Strictly proper, bounded validation score for selection (`[0, 1]` Brier score for
    classification & interactive envs; objective `loss_fn` otherwise). Unlike unbounded
    cross-entropy, Brier score is uniquely minimized by true calibrated probabilities
    (cannot reward class collapse) while preventing overconfident logit outliers from
    discarding 85-90%-accurate expressive stepping stones in favor of underfitting models."""
    if env is not None:
        return env["valid_brier"](compile_graph(graph), params, _as_inputs(x), y,
                                  torch.Generator().manual_seed(seed))
    if loss_fn is not None:
        return loss(graph, params, x, y, seed=seed, loss_fn=loss_fn)
    xs = _as_inputs(x)
    n = len(y)
    run = compile_graph(graph)
    with torch.no_grad():
        logits = run(params, xs, torch.Generator().manual_seed(seed))[0].expand(n, -1)
        if not torch.isfinite(logits).all():
            return 1e9
        probs = torch.nn.functional.softmax(logits, dim=-1)
        oh = torch.nn.functional.one_hot(y, num_classes=logits.shape[-1]).to(probs.dtype)
        val = float(0.5 * ((probs - oh) ** 2).sum(-1).mean())
    return val if math.isfinite(val) else 1e9


def example_losses(graph: Graph, params: dict[str, torch.Tensor],
                   x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
                   y: torch.Tensor, *, limit: int = 64, seed: int = 0,
                   loss_fn: Callable[[list[torch.Tensor], torch.Tensor], torch.Tensor] | None = None,
                   env: dict | None = None) -> list[float]:
    """Per-example validation losses on up to `limit` examples for op-name-free behavioral niching."""
    if env is not None:
        return env["example_losses"](compile_graph(graph), params, _as_inputs(x), y,
                                     torch.Generator().manual_seed(seed), limit=limit)
    xs = _as_inputs(x)
    n = min(len(y), limit)
    sub_xs = [t[:n] for t in xs]
    sub_y = y[:n]
    run = compile_graph(graph)
    with torch.no_grad():
        outputs = run(params, sub_xs, torch.Generator().manual_seed(seed))
        if loss_fn is None:
            logits = outputs[0].expand(n, -1)
            if not torch.isfinite(logits).all():
                return [1e9] * n
            per = torch.nn.functional.cross_entropy(logits, sub_y, reduction="none")
            return [float(v) if math.isfinite(float(v)) else 1e9 for v in per.tolist()]
        vals: list[float] = []
        for i in range(n):
            v = float(loss_fn([o[i:i + 1] for o in outputs], sub_y[i:i + 1]))
            vals.append(v if math.isfinite(v) else 1e9)
        return vals


def accuracy(graph: Graph, params: dict[str, torch.Tensor],
             x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
             y: torch.Tensor, seed: int = 0,
             env: dict | None = None, **env_kwargs) -> float:
    if env is not None:
        return env["accuracy"](compile_graph(graph), params, _as_inputs(x), y,
                               torch.Generator().manual_seed(seed), **env_kwargs)
    xs = _as_inputs(x)
    run = compile_graph(graph)
    with torch.no_grad():
        logits = run(params, xs, torch.Generator().manual_seed(seed))[0]
    if not torch.isfinite(logits).all():
        return 0.0
    return float((logits.argmax(-1) == y).float().mean())
