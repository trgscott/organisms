"""Tensor-valued graph genomes and their execution with PyTorch.

Every value carries a leading batch axis that no operation can address: axis
arguments count the remaining axes from zero, so examples stay independent.
Parameters and constants have batch size one and broadcast. Nodes are stored
in evaluation order and may only read earlier nodes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch


UNARY = {"exp": torch.exp, "log": torch.log, "sin": torch.sin,
         "relu": torch.relu, "tanh": torch.tanh, "abs": torch.abs, "sqrt": torch.sqrt}
BINARY = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div}
REDUCTIONS = {
    "sum": lambda x, axis, keep: x.sum(axis, keepdim=keep),
    "mean": lambda x, axis, keep: x.mean(axis, keepdim=keep),
    "max": lambda x, axis, keep: x.amax(axis, keepdim=keep),
    "argmax": lambda x, axis, keep: x.argmax(axis, keepdim=keep).to(x.dtype),
}
# Number of inputs per operation; None means one or more.
ARITY = {"input": (0,), "param": (0,), "const": (0,), "noise": (1,), "index": (1,),
         **{name: (1,) for name in UNARY}, **{name: (2,) for name in BINARY},
         "where": (3,), "stopgrad": (1,), "reshape": (1,), "permute": (1,), "concat": None,
         "reduce": (1,), "gather": (1, 2), "shift": (1,), "matmul": (2,), "linear": (1,),
         "scan": (2,), "call": None, "loop": (1, 2)}
MAX_SCAN_DEPTH = 4
MAX_LOOP_STEPS = 8
RULE_BASE_INPUTS = 6       # (w, g, step, progress, w_rms, g_rms) + K carried state inputs
RULE_BASE_INPUTS_EXT = 10  # + (loss, loss_delta, hebb, post_sq) for gradient-free / hybrid plasticity
VALID_RULE_BASES = (RULE_BASE_INPUTS, RULE_BASE_INPUTS_EXT)
MAX_RULE_STATES = 4


DEV_RULE_INPUTS = 7   # (progress, loss_cur, loss_delta, act_rms, grad_rms, edge_depth, node_util)
DEV_RULE_OUTPUTS = 3  # (grow_score, op_logit, consolidate_logit)


def dev_rule_shapes(n_outputs: int = DEV_RULE_OUTPUTS) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Input and output shapes for a within-lifetime developmental growth controller Graph."""
    return [(1,)] * DEV_RULE_INPUTS, [(1,)] * n_outputs


def rule_shapes(n_states: int, *, n_base: int = RULE_BASE_INPUTS) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Input and output shapes for a learning rule carrying `n_states` per-parameter state slots."""
    if type(n_states) is not int or not 0 <= n_states <= MAX_RULE_STATES:
        raise ValueError(f"rule state count must be an integer in 0..{MAX_RULE_STATES}")
    if n_base not in VALID_RULE_BASES:
        raise ValueError(f"rule base input count must be in {VALID_RULE_BASES}")
    return [(1,)] * (n_base + n_states), [(1,)] * (1 + n_states)


def rule_arity(rule: Graph) -> tuple[int, int]:
    """Return `(n_base, n_states)` for a 6-base (legacy) or 10-base (gradient-free/hybrid) learning rule."""
    n_states = len(rule.outputs) - 1
    n_base = len(rule.input_shapes) - n_states
    return n_base, n_states


@dataclass(frozen=True)
class Node:
    op: str
    inputs: tuple[int, ...] = ()
    attrs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Param:
    """A learned tensor, initialized as mean + std * standard normal."""
    shape: tuple[int, ...]
    std: float = 0.0
    mean: float = 0.0


@dataclass
class Body:
    """A reusable sub-graph invoked by `call` (1+ inputs) or `scan` (input 0 element, input 1 state)."""
    nodes: list[Node]
    output: int


@dataclass
class Graph:
    input_shapes: list[tuple[int, ...]]
    nodes: list[Node]
    outputs: list[int]
    params: dict[str, Param] = field(default_factory=dict)
    bodies: dict[str, Body] = field(default_factory=dict)
    inherit_scale: float = 0.0
    rule: Graph | None = None
    dev_rule: Graph | None = None
    dev_motifs: dict[str, Body] = field(default_factory=dict)
    op_weights: dict[str, float] | None = None

    def complexity(self) -> dict:
        info = {"nodes": len(self.nodes) + sum(len(body.nodes) for body in self.bodies.values()),
                "parameters": sum(math.prod(p.shape) for p in self.params.values())}
        if self.rule is not None:
            info["rule_nodes"] = self.rule.complexity()["nodes"]
            info["rule_states"] = len(self.rule.outputs) - 1
        if self.dev_rule is not None:
            info["dev_rule_nodes"] = self.dev_rule.complexity()["nodes"]
        if self.dev_motifs:
            info["dev_motifs"] = len(self.dev_motifs)
            info["dev_motif_nodes"] = sum(len(b.nodes) for b in self.dev_motifs.values())
        return info


@dataclass
class _Env:
    params: dict[str, torch.Tensor]
    bodies: dict[str, Body]
    generator: torch.Generator | None
    dtype: torch.dtype
    depth: int = 0
    # When set, called as infer(attrs, n_in) to create a linear layer's parameters.
    infer: object = None


def _axis(x: torch.Tensor, axis: int) -> int:
    if type(axis) is not int or not 0 <= axis < x.dim() - 1:
        raise ValueError("axis must index a non-batch axis")
    return axis + 1


def _align(*tensors: torch.Tensor):
    """Right-align non-batch shapes so broadcasting never touches the batch axis."""
    if len(tensors) == 2 and tensors[0].dim() == tensors[1].dim():
        return tensors
    rank = max(t.dim() for t in tensors)
    return [t if t.dim() == rank else t.reshape(t.shape[:1] + (1,) * (rank - t.dim()) + t.shape[1:])
            for t in tensors]


def _batch(*tensors: torch.Tensor):
    size = max(t.shape[0] for t in tensors)
    if all(t.shape[0] == size for t in tensors):
        return tensors
    return [t if t.shape[0] == size else t.expand(size, *t.shape[1:]) for t in tensors]


def _shift(x: torch.Tensor, axis: int, k: int) -> torch.Tensor:
    """out[i] = x[i - k] along the axis, zero where that falls outside."""
    n = x.shape[axis]
    if type(k) is not int:
        raise ValueError("shift must be an integer")
    if k == 0:
        return x
    if abs(k) >= n:
        return torch.zeros_like(x)
    shape = list(x.shape)
    shape[axis] = abs(k)
    pad = x.new_zeros(shape)
    if k > 0:
        return torch.cat([pad, x.narrow(axis, 0, n - k)], axis)
    return torch.cat([x.narrow(axis, -k, n + k), pad], axis)


def _apply(node: Node, x: list[torch.Tensor], args: list[torch.Tensor], env: _Env) -> torch.Tensor:
    op, a = node.op, node.attrs
    if op == "linear":
        if x[0].dim() < 2:
            raise ValueError("linear needs at least one non-batch axis")
        weight = env.infer(a, x[0].shape[-1]) if env.infer else env.params[a["weight"]]
        y = x[0] @ weight
        bias = a.get("bias")
        return y + env.params[bias] if bias else y
    if op == "input":
        return args[a["index"]]
    if op in UNARY:
        return UNARY[op](x[0])
    if op in BINARY:
        return BINARY[op](*_align(*x))
    if op == "shift":
        return _shift(x[0], _axis(x[0], a["axis"]), a["k"])
    if op == "concat":
        parts = _batch(*x)
        return torch.cat(parts, _axis(parts[0], a["axis"]))
    if op == "reshape":
        return x[0].reshape(x[0].shape[0], *a["shape"])
    if op == "reduce":
        return REDUCTIONS[a["kind"]](x[0], _axis(x[0], a["axis"]), bool(a.get("keep", False)))
    if op == "param":
        return env.params[a["name"]].unsqueeze(0)
    if op == "const":
        return torch.full((1,), float(a["value"]), dtype=env.dtype)
    if op == "noise":
        return torch.randn(x[0].shape, generator=env.generator, dtype=x[0].dtype)
    if op == "index":
        axis = _axis(x[0], a["axis"])
        shape = [1] * x[0].dim()
        shape[axis] = x[0].shape[axis]
        return torch.arange(x[0].shape[axis], dtype=x[0].dtype).reshape(shape)
    if op == "where":
        condition, yes, no = _align(*x)
        return torch.where(condition > 0, yes, no)
    if op == "stopgrad":
        return x[0].detach()
    if op == "permute":
        if sorted(a["perm"]) != list(range(x[0].dim() - 1)):
            raise ValueError("perm must permute the non-batch axes")
        return x[0].permute(0, *(p + 1 for p in a["perm"]))
    if op == "gather":
        axis = _axis(x[0], a["axis"])
        if len(x) == 1:
            return x[0].index_select(axis, torch.tensor(a["indices"], dtype=torch.long))
        # Computed indices are rounded and clamped; no gradient reaches them.
        data, index = _batch(*x)
        if index.dim() != 2:
            raise ValueError("computed indices must be one vector per example")
        index = index.detach().round().clamp(0, data.shape[axis] - 1).long()
        shape = [1] * data.dim()
        shape[0], shape[axis] = index.shape
        target = list(data.shape)
        target[axis] = index.shape[1]
        return torch.gather(data, axis, index.reshape(shape).expand(target))
    if op == "matmul":
        left, right = _align(*x)
        if left.dim() < 3:
            raise ValueError("matmul needs at least two non-batch axes")
        return left @ right
    if op == "scan":
        if env.depth >= MAX_SCAN_DEPTH:
            raise ValueError("scan bodies are nested too deeply or recursively")
        body = env.bodies[a["body"]]
        sequence, state = _batch(*x)
        axis = _axis(sequence, a["axis"])
        inner = _Env(env.params, env.bodies, env.generator, env.dtype, env.depth + 1, env.infer)
        states = []
        body_nodes, body_out = body.nodes, body.output
        for elem in sequence.unbind(axis):
            state = _run(body_nodes, [elem, state], inner)[body_out]
            states.append(state)
        # States are stacked along a new first non-batch axis.
        return torch.stack(_batch(*states), dim=1)
    if op == "call":
        if env.depth >= MAX_SCAN_DEPTH:
            raise ValueError("called bodies are nested too deeply or recursively")
        body = env.bodies[a["body"]]
        inner = _Env(env.params, env.bodies, env.generator, env.dtype, env.depth + 1, env.infer)
        return _run(body.nodes, list(x), inner)[body.output]
    if op == "loop":
        if env.depth >= MAX_SCAN_DEPTH:
            raise ValueError("loop bodies are nested too deeply or recursively")
        body = env.bodies[a["body"]]
        halt_key = a.get("halt")
        halt_body = env.bodies[halt_key] if halt_key else None
        n_steps = int(a["steps"])
        aligned = _batch(*x)
        state = aligned[0]
        ctx = aligned[1] if len(aligned) > 1 else None
        init_shape = tuple(state.shape[1:])
        inner = _Env(env.params, env.bodies, env.generator, env.dtype, env.depth + 1, env.infer)
        if halt_body is None:
            for _ in range(n_steps):
                bargs = [state, ctx] if ctx is not None else [state]
                state = _run(body.nodes, bargs, inner)[body.output]
                if tuple(state.shape[1:]) != init_shape:
                    raise ValueError("loop body must preserve state shape")
            return state
        # Differentiable PonderNet / ACT geometric adaptive halting (weights sum to 1.0 identically).
        bsz = state.shape[0]
        rem = torch.ones((bsz,) + (1,) * (state.dim() - 1), dtype=state.dtype)
        acc = None
        for step_i in range(n_steps):
            bargs = [state, ctx] if ctx is not None else [state]
            state = _run(body.nodes, bargs, inner)[body.output]
            if tuple(state.shape[1:]) != init_shape:
                raise ValueError("loop body must preserve state shape")
            if step_i == n_steps - 1:
                w_step = rem
            else:
                h_args = [state, ctx] if ctx is not None else [state]
                h_raw = _run(halt_body.nodes, h_args, inner)[halt_body.output]
                h_scalar = h_raw.reshape(h_raw.shape[0], -1).mean(dim=1)
                if h_scalar.shape[0] == 1 and bsz > 1:
                    h_scalar = h_scalar.expand(bsz)
                p_halt = torch.sigmoid(h_scalar).reshape((bsz,) + (1,) * (state.dim() - 1))
                w_step = rem * p_halt
                rem = rem * (1.0 - p_halt)
            term = w_step * state
            acc = term if acc is None else (acc + term)
            if not torch.is_grad_enabled() and step_i < n_steps - 1 and float(rem.max().item()) < 1e-4:
                acc = acc + rem * state
                break
        return acc
    raise ValueError(f"unknown operation {op!r}")


def _run(nodes: list[Node], args: list[torch.Tensor], env: _Env) -> list[torch.Tensor]:
    values: list[torch.Tensor] = []
    for node in nodes:
        values.append(_apply(node, [values[i] for i in node.inputs], args, env))
    return values


def _body_arity(body: Body) -> int:
    return max((n.attrs["index"] + 1 for n in body.nodes if n.op == "input"
                and type(n.attrs.get("index")) is int), default=0)


def _check_nodes(nodes: list[Node], arguments: int | None, graph: Graph) -> None:
    for position, node in enumerate(nodes):
        if node.op not in ARITY:
            raise ValueError(f"unknown operation {node.op!r}")
        if ARITY[node.op] is None:
            if not node.inputs:
                raise ValueError(f"{node.op} needs at least one input")
        elif len(node.inputs) not in ARITY[node.op]:
            raise ValueError(f"{node.op} has the wrong number of inputs")
        if any(type(i) is not int or not 0 <= i < position for i in node.inputs):
            raise ValueError("nodes may only read earlier nodes")
        a = node.attrs
        if node.op == "input":
            idx = a.get("index")
            if type(idx) is not int or idx < 0 or (arguments is not None and idx >= arguments):
                raise ValueError("input index out of range")
        names = {"param": ("name",), "linear": ("weight", "bias")}.get(node.op, ())
        if any(a.get(key) is not None and a.get(key) not in graph.params for key in names):
            raise ValueError("unknown parameter")
        if node.op in ("param", "linear") and a.get(names[0]) is None:
            raise ValueError("missing parameter name")
        if node.op == "scan":
            if a.get("body") not in graph.bodies:
                raise ValueError("unknown scan body")
            if _body_arity(graph.bodies[a["body"]]) > 2:
                raise ValueError("scan body expects more than two inputs")
        if node.op == "call":
            if a.get("body") not in graph.bodies:
                raise ValueError("unknown called body")
            if _body_arity(graph.bodies[a["body"]]) > len(node.inputs):
                raise ValueError("call supplies fewer inputs than body expects")
        if node.op == "loop":
            if a.get("body") not in graph.bodies:
                raise ValueError("unknown loop body")
            if _body_arity(graph.bodies[a["body"]]) > len(node.inputs):
                raise ValueError("loop supplies fewer inputs than body expects")
            n_steps = a.get("steps")
            if type(n_steps) is not int or not 1 <= n_steps <= MAX_LOOP_STEPS:
                raise ValueError(f"loop steps must be an integer in 1..{MAX_LOOP_STEPS}")
            halt_key = a.get("halt")
            if halt_key is not None:
                if halt_key not in graph.bodies:
                    raise ValueError("unknown loop halt body")
                if _body_arity(graph.bodies[halt_key]) > len(node.inputs):
                    raise ValueError("loop supplies fewer inputs than halt body expects")
        if node.op == "gather" and (len(node.inputs) == 1) != ("indices" in a):
            raise ValueError("gather needs constant indices or an index input, not both")


def init_params(graph: Graph, generator: torch.Generator, dtype=torch.float32) -> dict[str, torch.Tensor]:
    params = {}
    for name, spec in graph.params.items():
        value = torch.randn(spec.shape, generator=generator, dtype=dtype) * spec.std + spec.mean
        params[name] = value.requires_grad_()
    return params


def inherit_params(graph: Graph, parent_params: dict[str, torch.Tensor] | None,
                   generator: torch.Generator, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Initialize parameters, optionally blending matching parent tensors by `graph.inherit_scale`."""
    params = init_params(graph, generator, dtype=dtype)
    scale = float(graph.inherit_scale)
    if not parent_params or scale <= 0.0:
        return params
    for name, fresh in params.items():
        prev = parent_params.get(name)
        if prev is not None and tuple(prev.shape) == tuple(fresh.shape):
            prev_t = prev.detach().to(dtype=dtype)
            if torch.isfinite(prev_t).all():
                blended = prev_t.clone() if scale >= 1.0 else (scale * prev_t + (1.0 - scale) * fresh.detach())
                params[name] = blended.requires_grad_()
    return params


def _record_linear_stats(acc: dict, x: torch.Tensor, y: torch.Tensor,
                         w_key: str, b_key: str | None) -> None:
    """Accumulate same-shape local Hebbian (X^T Y / N) and post-squared (mean(Y^2)) statistics."""
    with torch.no_grad():
        xd = x.detach().reshape(-1, x.shape[-1])
        yd = y.detach().reshape(-1, y.shape[-1])
        n_rows = max(xd.shape[0], 1)
        h_w = (xd.transpose(0, 1) @ yd) / float(n_rows)
        ps_vec = (yd * yd).mean(dim=0)
        ps_w = ps_vec.unsqueeze(0).expand(xd.shape[-1], yd.shape[-1])
        prev = acc.get(w_key)
        if prev is None:
            acc[w_key] = [h_w, ps_w.clone(), 1]
        else:
            prev[0] = prev[0] + h_w
            prev[1] = prev[1] + ps_w
            prev[2] += 1
        if b_key:
            h_b = yd.mean(dim=0)
            prev_b = acc.get(b_key)
            if prev_b is None:
                acc[b_key] = [h_b, ps_vec.clone(), 1]
            else:
                prev_b[0] = prev_b[0] + h_b
                prev_b[1] = prev_b[1] + ps_vec
                prev_b[2] += 1


def _compile_nodes(nodes: list[Node], compiled_bodies: dict, local_acc: dict | None = None):
    """Pre-resolve static node attributes and input indices into direct per-node closures."""
    steps = []
    for node in nodes:
        op, ins, a = node.op, node.inputs, node.attrs
        if op == "linear":
            i0, w_key, b_key = ins[0], a["weight"], a.get("bias")
            if local_acc is not None:
                if b_key:
                    def _lin_b(v, args, p, g, dt, i0=i0, wk=w_key, bk=b_key, acc=local_acc):
                        x = v[i0]
                        y = (x @ p[wk]) + p[bk]
                        _record_linear_stats(acc, x, y, wk, bk)
                        return y
                    steps.append(_lin_b)
                else:
                    def _lin(v, args, p, g, dt, i0=i0, wk=w_key, acc=local_acc):
                        x = v[i0]
                        y = x @ p[wk]
                        _record_linear_stats(acc, x, y, wk, None)
                        return y
                    steps.append(_lin)
            elif b_key:
                steps.append(lambda v, args, p, g, dt, i0=i0, wk=w_key, bk=b_key: (v[i0] @ p[wk]) + p[bk])
            else:
                steps.append(lambda v, args, p, g, dt, i0=i0, wk=w_key: v[i0] @ p[wk])
        elif op == "input":
            idx = a["index"]
            steps.append(lambda v, args, p, g, dt, idx=idx: args[idx])
        elif op in UNARY:
            i0, fn = ins[0], UNARY[op]
            steps.append(lambda v, args, p, g, dt, i0=i0, fn=fn: fn(v[i0]))
        elif op in BINARY:
            i0, i1, fn = ins[0], ins[1], BINARY[op]
            def _bin(v, args, p, g, dt, i0=i0, i1=i1, fn=fn):
                x0, x1 = v[i0], v[i1]
                if x0.dim() == x1.dim():
                    return fn(x0, x1)
                return fn(*_align(x0, x1))
            steps.append(_bin)
        elif op == "shift":
            i0, ax, k = ins[0], a["axis"] + 1, a["k"]
            steps.append(lambda v, args, p, g, dt, i0=i0, ax=ax, k=k: _shift(v[i0], ax, k))
        elif op == "concat":
            ax = a["axis"] + 1
            steps.append(lambda v, args, p, g, dt, ins=ins, ax=ax: torch.cat(_batch(*(v[i] for i in ins)), ax))
        elif op == "reshape":
            i0, target = ins[0], tuple(a["shape"])
            steps.append(lambda v, args, p, g, dt, i0=i0, target=target: v[i0].reshape(v[i0].shape[0], *target))
        elif op == "reduce":
            i0, fn, ax, keep = ins[0], REDUCTIONS[a["kind"]], a["axis"] + 1, bool(a.get("keep", False))
            steps.append(lambda v, args, p, g, dt, i0=i0, fn=fn, ax=ax, keep=keep: fn(v[i0], ax, keep))
        elif op == "param":
            name = a["name"]
            steps.append(lambda v, args, p, g, dt, name=name: p[name].unsqueeze(0))
        elif op == "const":
            val = float(a["value"])
            cache: dict = {}
            def _const(v, args, p, g, dt, val=val, cache=cache):
                t = cache.get(dt)
                if t is None:
                    t = torch.full((1,), val, dtype=dt)
                    cache[dt] = t
                return t
            steps.append(_const)
        elif op == "noise":
            i0 = ins[0]
            steps.append(lambda v, args, p, g, dt, i0=i0: torch.randn(v[i0].shape, generator=g, dtype=v[i0].dtype))
        elif op == "index":
            i0, ax = ins[0], a["axis"] + 1
            def _index(v, args, p, g, dt, i0=i0, ax=ax):
                t = v[i0]
                shape = [1] * t.dim()
                shape[ax] = t.shape[ax]
                return torch.arange(t.shape[ax], dtype=t.dtype).reshape(shape)
            steps.append(_index)
        elif op == "where":
            i0, i1, i2 = ins
            def _where(v, args, p, g, dt, i0=i0, i1=i1, i2=i2):
                c, y, n = _align(v[i0], v[i1], v[i2])
                return torch.where(c > 0, y, n)
            steps.append(_where)
        elif op == "stopgrad":
            i0 = ins[0]
            steps.append(lambda v, args, p, g, dt, i0=i0: v[i0].detach())
        elif op == "permute":
            i0, perm = ins[0], (0, *(p_ax + 1 for p_ax in a["perm"]))
            steps.append(lambda v, args, p, g, dt, i0=i0, perm=perm: v[i0].permute(*perm))
        elif op == "gather":
            ax = a["axis"] + 1
            if len(ins) == 1:
                i0, idx_t = ins[0], torch.tensor(a["indices"], dtype=torch.long)
                steps.append(lambda v, args, p, g, dt, i0=i0, ax=ax, idx_t=idx_t: v[i0].index_select(ax, idx_t))
            else:
                i0, i1 = ins
                def _gather_dyn(v, args, p, g, dt, i0=i0, i1=i1, ax=ax):
                    data, index = _batch(v[i0], v[i1])
                    index = index.detach().round().clamp(0, data.shape[ax] - 1).long()
                    shape = [1] * data.dim()
                    shape[0], shape[ax] = index.shape
                    target = list(data.shape)
                    target[ax] = index.shape[1]
                    return torch.gather(data, ax, index.reshape(shape).expand(target))
                steps.append(_gather_dyn)
        elif op == "matmul":
            i0, i1 = ins
            def _mm(v, args, p, g, dt, i0=i0, i1=i1):
                x0, x1 = v[i0], v[i1]
                if x0.dim() == x1.dim():
                    return x0 @ x1
                left, right = _align(x0, x1)
                return left @ right
            steps.append(_mm)
        elif op == "scan":
            i0, i1, body_key, ax = ins[0], ins[1], a["body"], a["axis"] + 1
            def _scan(v, args, p, g, dt, i0=i0, i1=i1, bk=body_key, ax=ax, cb=compiled_bodies):
                body_steps, body_out = cb[bk]
                sequence, state = _batch(v[i0], v[i1])
                states = []
                n_body = len(body_steps)
                for elem in sequence.unbind(ax):
                    bv = [None] * n_body
                    bargs = (elem, state)
                    for k, fn in enumerate(body_steps):
                        bv[k] = fn(bv, bargs, p, g, dt)
                    state = bv[body_out]
                    states.append(state)
                return torch.stack(_batch(*states), dim=1)
            steps.append(_scan)
        elif op == "call":
            body_key = a["body"]
            def _call(v, args, p, g, dt, ins=ins, bk=body_key, cb=compiled_bodies):
                body_steps, body_out = cb[bk]
                bargs = [v[i] for i in ins]
                bv = [None] * len(body_steps)
                for k, fn in enumerate(body_steps):
                    bv[k] = fn(bv, bargs, p, g, dt)
                return bv[body_out]
            steps.append(_call)
        elif op == "loop":
            body_key, n_loop, halt_key = a["body"], int(a["steps"]), a.get("halt")
            def _loop(v, args, p, g, dt, ins=ins, bk=body_key, nl=n_loop, hk=halt_key, cb=compiled_bodies):
                body_steps, body_out = cb[bk]
                n_body = len(body_steps)
                aligned = _batch(*(v[i] for i in ins))
                state = aligned[0]
                ctx = aligned[1] if len(aligned) > 1 else None
                if hk is None:
                    for _ in range(nl):
                        bargs = (state, ctx) if ctx is not None else (state,)
                        bv = [None] * n_body
                        for k, fn in enumerate(body_steps):
                            bv[k] = fn(bv, bargs, p, g, dt)
                        state = bv[body_out]
                    return state
                halt_steps, halt_out = cb[hk]
                n_halt = len(halt_steps)
                bsz = state.shape[0]
                rshape = (bsz,) + (1,) * (state.dim() - 1)
                rem = torch.ones(rshape, dtype=state.dtype)
                acc = None
                for step_i in range(nl):
                    bargs = (state, ctx) if ctx is not None else (state,)
                    bv = [None] * n_body
                    for k, fn in enumerate(body_steps):
                        bv[k] = fn(bv, bargs, p, g, dt)
                    state = bv[body_out]
                    if step_i == nl - 1:
                        w_step = rem
                    else:
                        hargs = (state, ctx) if ctx is not None else (state,)
                        hv = [None] * n_halt
                        for k, fn in enumerate(halt_steps):
                            hv[k] = fn(hv, hargs, p, g, dt)
                        h_raw = hv[halt_out]
                        h_scalar = h_raw.reshape(h_raw.shape[0], -1).mean(dim=1)
                        if h_scalar.shape[0] == 1 and bsz > 1:
                            h_scalar = h_scalar.expand(bsz)
                        p_halt = torch.sigmoid(h_scalar).reshape(rshape)
                        w_step = rem * p_halt
                        rem = rem * (1.0 - p_halt)
                    term = w_step * state
                    acc = term if acc is None else (acc + term)
                    if not torch.is_grad_enabled() and step_i < nl - 1 and float(rem.max().item()) < 1e-4:
                        acc = acc + rem * state
                        break
                return acc
            steps.append(_loop)
        else:
            raise ValueError(f"unknown operation {op!r}")
    return tuple(steps)


def compile_graph(graph: Graph):
    """Compile a validated Graph into a fast callable `(params, inputs, generator=None) -> list[Tensor]`."""
    compiled_bodies: dict = {}
    for name, body in graph.bodies.items():
        compiled_bodies[name] = (_compile_nodes(body.nodes, compiled_bodies), body.output)
    main_steps = _compile_nodes(graph.nodes, compiled_bodies)
    n_main = len(main_steps)
    outputs = tuple(graph.outputs)

    def run_compiled(params: dict[str, torch.Tensor], inputs: list[torch.Tensor],
                     generator: torch.Generator | None = None) -> list[torch.Tensor]:
        dt = inputs[0].dtype
        vals = [None] * n_main
        for k, fn in enumerate(main_steps):
            vals[k] = fn(vals, inputs, params, generator, dt)
        return [vals[o] for o in outputs]

    run_compiled.input_shapes = tuple(graph.input_shapes)
    return run_compiled


def compile_graph_with_local_stats(graph: Graph):
    """Compile a Graph with zero-overhead-when-unused local Hebbian & post-squared hooks.

    Exposes `run.reset_stats()` and `run.get_stats() -> dict[str, tuple[Tensor, Tensor]]`
    while keeping the exact same `(params, inputs, generator=None) -> list[Tensor]` signature
    as `compile_graph` so all `env["train_loss"]` hooks work unchanged.
    """
    local_acc: dict = {}
    compiled_bodies: dict = {}
    for name, body in graph.bodies.items():
        compiled_bodies[name] = (_compile_nodes(body.nodes, compiled_bodies, local_acc), body.output)
    main_steps = _compile_nodes(graph.nodes, compiled_bodies, local_acc)
    n_main = len(main_steps)
    outputs = tuple(graph.outputs)

    def run_compiled(params: dict[str, torch.Tensor], inputs: list[torch.Tensor],
                     generator: torch.Generator | None = None) -> list[torch.Tensor]:
        dt = inputs[0].dtype
        vals = [None] * n_main
        for k, fn in enumerate(main_steps):
            vals[k] = fn(vals, inputs, params, generator, dt)
        return [vals[o] for o in outputs]

    def reset_stats() -> None:
        local_acc.clear()

    def get_stats() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {k: (h / float(cnt), ps / float(cnt)) for k, (h, ps, cnt) in local_acc.items()}

    run_compiled.input_shapes = tuple(graph.input_shapes)
    run_compiled.reset_stats = reset_stats
    run_compiled.get_stats = get_stats
    return run_compiled


def forward(graph: Graph, params: dict[str, torch.Tensor], inputs: list[torch.Tensor],
            generator: torch.Generator | None = None) -> list[torch.Tensor]:
    if len(inputs) != len(graph.input_shapes) or any(
            tuple(x.shape[1:]) != tuple(shape) for x, shape in zip(inputs, graph.input_shapes)):
        raise ValueError("inputs must match the declared shapes after the batch axis")
    env = _Env(params, graph.bodies, generator, inputs[0].dtype)
    values = _run(graph.nodes, list(inputs), env)
    return [values[i] for i in graph.outputs]


def check_rule(rule: Graph) -> int:
    """Validate a 6-base or 10-base learning-rule Graph; return carried state count K."""
    if rule.rule is not None or rule.dev_rule is not None:
        raise ValueError("learning rules cannot themselves carry nested learning or developmental rules")
    n_base, n_states = rule_arity(rule)
    if n_base not in VALID_RULE_BASES or not 0 <= n_states <= MAX_RULE_STATES:
        raise ValueError(
            f"learning rule must take base {VALID_RULE_BASES} + 0..{MAX_RULE_STATES} state scalar (1,) inputs"
        )
    in_shapes, out_shapes = rule_shapes(n_states, n_base=n_base)
    if [tuple(s) for s in rule.input_shapes] != in_shapes:
        raise ValueError("learning rule inputs must all have shape (1,)")
    if check(rule) != out_shapes:
        raise ValueError(f"learning rule with {n_states} state(s) must return {1 + n_states} scalar (1,) outputs")
    return n_states


def check_dev_rule(dev_rule: Graph) -> None:
    """Validate a within-lifetime developmental controller Graph `(7 scalar inputs) -> (2 or 3 scalar outputs)`."""
    if dev_rule.rule is not None or dev_rule.dev_rule is not None:
        raise ValueError("developmental rules cannot carry nested learning or developmental rules")
    in_shapes, _ = dev_rule_shapes()
    if [tuple(s) for s in dev_rule.input_shapes] != in_shapes:
        raise ValueError(f"developmental rule must take {DEV_RULE_INPUTS} scalar (1,) inputs")
    actual = check(dev_rule)
    if actual not in ([(1,)] * 2, [(1,)] * DEV_RULE_OUTPUTS):
        raise ValueError(f"developmental rule must return 2 or {DEV_RULE_OUTPUTS} scalar (1,) outputs")


def _check_dev_motif(body: Body) -> None:
    """Validate a latent genome-encoded developmental motif `Body` (Ribosome-in-DNA blueprint).

    Symbolic `linear` parameter names are instantiated fresh on expression during a lifetime
    (so they do not sit in `graph.params` at birth).
    """
    if not body.nodes or type(body.output) is not int or not 0 <= body.output < len(body.nodes):
        raise ValueError("dev_motif output out of range")
    for position, node in enumerate(body.nodes):
        if node.op not in ARITY or node.op in ("scan", "call", "loop", "param"):
            raise ValueError(f"unsupported dev_motif op {node.op!r}")
        if ARITY[node.op] is None:
            if not node.inputs:
                raise ValueError(f"{node.op} needs at least one input")
        elif len(node.inputs) not in ARITY[node.op]:
            raise ValueError(f"{node.op} has the wrong number of inputs")
        if any(type(i) is not int or not 0 <= i < position for i in node.inputs):
            raise ValueError("dev_motif nodes may only read earlier nodes")
        if node.op == "input":
            idx = node.attrs.get("index")
            if type(idx) is not int or not 0 <= idx <= 1:
                raise ValueError("dev_motif input index must be 0 or 1")
        if node.op == "linear":
            w = node.attrs.get("width")
            if not node.attrs.get("weight") or type(w) is not int or w < 1:
                raise ValueError("dev_motif linear needs weight name and positive width")


def check(graph: Graph) -> list[tuple[int, ...]]:
    """Validate structure and shapes by tracing zeros; return output shapes without batch."""
    if not (isinstance(graph.inherit_scale, (int, float)) and not isinstance(graph.inherit_scale, bool)
            and math.isfinite(graph.inherit_scale) and 0.0 <= graph.inherit_scale <= 1.0):
        raise ValueError("inherit_scale must be a finite number in [0, 1]")
    if graph.op_weights is not None:
        if (not isinstance(graph.op_weights, dict)
                or any(not isinstance(k, str) or not isinstance(v, (int, float))
                       or isinstance(v, bool) or not math.isfinite(v) or v <= 0.0
                       for k, v in graph.op_weights.items())):
            raise ValueError("op_weights must map operator names to finite positive numbers")
    if graph.rule is not None:
        check_rule(graph.rule)
    if graph.dev_rule is not None:
        check_dev_rule(graph.dev_rule)
    for motif in graph.dev_motifs.values():
        _check_dev_motif(motif)
    _check_nodes(graph.nodes, len(graph.input_shapes), graph)
    for body in graph.bodies.values():
        _check_nodes(body.nodes, None, graph)
        if type(body.output) is not int or not 0 <= body.output < len(body.nodes):
            raise ValueError("body output out of range")
    if not graph.outputs or any(type(i) is not int or not 0 <= i < len(graph.nodes) for i in graph.outputs):
        raise ValueError("graph outputs out of range")
    generator = torch.Generator().manual_seed(0)
    try:
        with torch.no_grad():
            outputs = forward(graph, init_params(graph, generator),
                              [torch.zeros(2, *shape) for shape in graph.input_shapes], generator)
    except (RuntimeError, IndexError, TypeError, KeyError) as error:
        raise ValueError(f"graph cannot be executed: {error}") from error
    return [tuple(out.shape[1:]) for out in outputs]


def _trace(graph: Graph):
    """Run zeros through the main nodes, sizing each linear layer from its input.

    Returns the non-batch shape of every node reached, the parameter table
    that execution implies, and the first error, if any.
    """
    scopes = [graph.nodes] + [body.nodes for body in graph.bodies.values()]
    owned = {n.attrs.get(key) for nodes in scopes for n in nodes if n.op == "linear"
             for key in ("weight", "bias")} - {None}
    used = {n.attrs.get("name") for nodes in scopes for n in nodes if n.op == "param"}
    specs = {name: p for name, p in graph.params.items() if name in used and name not in owned}
    values = {name: torch.zeros(p.shape) for name, p in specs.items()}

    def infer(attrs, n_in):
        width = attrs["width"]
        if type(width) is not int or width < 1:
            raise ValueError("linear width must be a positive integer")
        for name, spec in ((attrs["weight"], Param((n_in, width), n_in ** -.5)),
                           (attrs.get("bias"), Param((width,)))):
            if name and specs.setdefault(name, spec).shape != spec.shape:
                raise ValueError("shared linear layers need equal shapes")
            if name:
                values.setdefault(name, torch.zeros(spec.shape))
        return values[attrs["weight"]]

    env = _Env(values, graph.bodies, torch.Generator().manual_seed(0), torch.float32, infer=infer)
    args = [torch.zeros(2, *shape) for shape in graph.input_shapes]
    reached, shapes, error = [], [], None
    with torch.no_grad():
        for node in graph.nodes:
            try:
                reached.append(_apply(node, [reached[i] for i in node.inputs], args, env))
            except (RuntimeError, IndexError, TypeError, KeyError, ValueError) as problem:
                error = problem
                break
            shapes.append(tuple(reached[-1].shape[1:]))
    return shapes, specs, error


def trace_shapes(graph: Graph) -> list[tuple[int, ...]]:
    """Non-batch shapes of the main nodes, up to the first that cannot execute."""
    return _trace(graph)[0]


def _reachable_bodies(graph: Graph) -> set[str]:
    called: set[str] = set()
    def _refs(nodes):
        out = []
        for n in nodes:
            if n.op in ("scan", "call", "loop"):
                out.append(n.attrs.get("body"))
                if n.op == "loop" and n.attrs.get("halt"):
                    out.append(n.attrs.get("halt"))
        return out
    stack = _refs(graph.nodes)
    while stack:
        name = stack.pop()
        if name and name not in called and name in graph.bodies:
            called.add(name)
            stack.extend(_refs(graph.bodies[name].nodes))
    return called


def resolve(graph: Graph) -> Graph:
    """Rebuild the parameter table from usage, so edits need no matching shape changes.

    A linear layer's parameters take their shape from its input and its
    `width`; unused parameters and bodies are dropped.
    """
    _, specs, error = _trace(graph)
    if error is not None:
        raise ValueError(f"graph cannot be executed: {error}")
    called = _reachable_bodies(graph)
    # Re-filter params against only reachable bodies so dead-body params are dropped.
    scopes = [graph.nodes] + [graph.bodies[name].nodes for name in called]
    used_params = (
        {n.attrs.get("name") for nodes in scopes for n in nodes if n.op == "param"}
        | {n.attrs.get(key) for nodes in scopes for n in nodes if n.op == "linear"
           for key in ("weight", "bias")}
    ) - {None}
    specs = {name: p for name, p in specs.items() if name in used_params}
    result = Graph(list(graph.input_shapes), list(graph.nodes), list(graph.outputs), specs,
                   {name: body for name, body in graph.bodies.items() if name in called},
                   inherit_scale=float(graph.inherit_scale),
                   rule=resolve(graph.rule) if graph.rule is not None else None,
                   dev_rule=resolve(graph.dev_rule) if graph.dev_rule is not None else None,
                   dev_motifs=dict(graph.dev_motifs),
                   op_weights=dict(graph.op_weights) if graph.op_weights is not None else None)
    check(result)
    return result


def encode(graph: Graph) -> dict:
    def nodes(items):
        return [[n.op, list(n.inputs), n.attrs] for n in items]
    out = {"schema_version": 1, "kind": "tensor-graph",
           "input_shapes": [list(s) for s in graph.input_shapes],
           "nodes": nodes(graph.nodes), "outputs": list(graph.outputs),
           "params": {k: [list(p.shape), p.std, p.mean] for k, p in graph.params.items()},
           "bodies": {k: [nodes(b.nodes), b.output] for k, b in graph.bodies.items()}}
    if graph.inherit_scale:
        out["inherit_scale"] = float(graph.inherit_scale)
    if graph.rule is not None:
        out["rule"] = encode(graph.rule)
    if graph.dev_rule is not None:
        out["dev_rule"] = encode(graph.dev_rule)
    if graph.dev_motifs:
        out["dev_motifs"] = {k: [nodes(b.nodes), b.output] for k, b in sorted(graph.dev_motifs.items())}
    if graph.op_weights is not None:
        out["op_weights"] = {k: round(float(v), 6) for k, v in sorted(graph.op_weights.items())}
    return out


def decode(value: dict) -> Graph:
    if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("kind") != "tensor-graph":
        raise ValueError("expected a version-1 tensor-graph genome")
    try:
        def nodes(items):
            return [Node(op, tuple(inputs), dict(attrs)) for op, inputs, attrs in items]
        rule = decode(value["rule"]) if value.get("rule") is not None else None
        dev_rule = decode(value["dev_rule"]) if value.get("dev_rule") is not None else None
        raw_m = value.get("dev_motifs")
        dev_motifs = ({k: Body(nodes(items), output) for k, (items, output) in raw_m.items()}
                      if raw_m else {})
        raw_w = value.get("op_weights")
        op_weights = {str(k): float(v) for k, v in raw_w.items()} if raw_w is not None else None
        graph = Graph([tuple(s) for s in value["input_shapes"]], nodes(value["nodes"]),
                      list(value["outputs"]),
                      {k: Param(tuple(shape), std, mean) for k, (shape, std, mean) in value["params"].items()},
                      {k: Body(nodes(items), output) for k, (items, output) in value["bodies"].items()},
                      inherit_scale=float(value.get("inherit_scale", 0.0)),
                      rule=rule, dev_rule=dev_rule, dev_motifs=dev_motifs, op_weights=op_weights)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"malformed tensor-graph genome: {error}") from error
    check(graph)
    return graph


class Builder:
    """Convenience for writing graphs by hand; scan bodies share the parameter table."""

    def __init__(self, *input_shapes, params: dict[str, Param] | None = None):
        self.input_shapes = [tuple(shape) for shape in input_shapes]
        self.nodes: list[Node] = []
        self.params = {} if params is None else params
        self.bodies: dict[str, Body] = {}

    def add(self, op: str, *inputs: int, **attrs) -> int:
        self.nodes.append(Node(op, tuple(inputs), attrs))
        return len(self.nodes) - 1

    def input(self, index: int = 0) -> int:
        return self.add("input", index=index)

    def const(self, value: float) -> int:
        return self.add("const", value=value)

    def param(self, name: str, shape, std: float = 0.0, mean: float = 0.0) -> int:
        self.params[name] = Param(tuple(shape), std, mean)
        return self.add("param", name=name)

    def linear(self, x: int, name: str, n_in: int, n_out: int, bias: bool = True) -> int:
        """Reusing a name shares the same weights."""
        self.params[name + ".w"] = Param((n_in, n_out), n_in ** -.5)
        if bias:
            self.params[name + ".b"] = Param((n_out,))
        return self.add("linear", x, weight=name + ".w", bias=name + ".b" if bias else None,
                        width=n_out)

    def body(self, name: str, step: Builder, output: int) -> None:
        self.bodies[name] = Body(step.nodes, output)

    def graph(self, *outputs: int) -> Graph:
        graph = Graph(self.input_shapes, self.nodes, list(outputs), self.params, self.bodies)
        check(graph)
        return graph
