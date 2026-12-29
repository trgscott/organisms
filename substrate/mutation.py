"""Generic structural mutations of tensor-graph genomes. None knows any task.

Each operator proposes an edit; `mutate` keeps the first proposal that
executes, preserves the output shapes and stays within the size limits.
Linear parameter shapes are re-inferred, so an edit never needs a matching
parameter change.
"""
from __future__ import annotations

import math
import random

import torch

from substrate.graph import (
    MAX_LOOP_STEPS, MAX_RULE_STATES, RULE_BASE_INPUTS, Body, Graph, Node, Param, _body_arity,
    check, check_rule, encode, forward, init_params, resolve, rule_arity, rule_shapes, trace_shapes,
)


UNARY_CHOICES = ("relu", "tanh", "exp", "log", "sin", "abs", "sqrt", "stopgrad")
BINARY_CHOICES = ("add", "sub", "mul", "div")
WIDTH_MIN, WIDTH_MAX = 1, 64
KINDS = ("sum", "mean", "max")
REDUCE_KINDS = ("sum", "mean", "max", "argmax")
SOURCE_KINDS = ("param", "const", "index", "noise")


def _sample_width(rng: random.Random, current: int | None = None,
                  low: int = WIDTH_MIN, high: int = WIDTH_MAX) -> int:
    """Log-uniform continuous width in `[low, high]`, or relative perturbation around `current`."""
    if current is not None and rng.random() < .5:
        proposed = int(round(current * math.exp(rng.gauss(0.0, 0.5))))
        proposed = max(low, min(high, proposed))
        if proposed == current:
            proposed = max(low, min(high, current + rng.choice((-1, 1))))
        return proposed
    return max(low, min(high, int(round(math.exp(rng.uniform(math.log(low), math.log(high)))))))


META_DEFAULTS = {
    "_meta_sigma": (0.30, 0.05, 1.0),
    "_meta_const_sigma": (0.45, 0.05, 1.5),
    "_meta_p_residual": (0.50, 0.05, 0.95),
    "_meta_p_splice": (0.75, 0.10, 0.95),
}


def _meta(graph: Graph, key: str) -> float:
    default, lo, hi = META_DEFAULTS[key]
    if not graph.op_weights or key not in graph.op_weights:
        return default
    return max(lo, min(hi, float(graph.op_weights[key])))


def default_op_weights(names) -> dict[str, float]:
    out = {name: 1.0 for name in names}
    for k, (val, _, _) in META_DEFAULTS.items():
        out[k] = val
    return out


def evolve_op_weights(rng: random.Random, weights: dict[str, float] | None, names, *,
                      sigma: float | None = None, rate: float = 0.35) -> dict[str, float]:
    """Copy a genome's operator weights and self-adaptive meta-parameters, applying gentle
    log-normal drift using the genome's own `_meta_sigma` (Evolution-Strategies self-adaptation)."""
    key_list = [k for k in names if not k.startswith("_meta_")]
    out = {k: float(weights.get(k, 1.0)) if weights else 1.0 for k in key_list}
    meta_vals = {
        k: max(lo, min(hi, float(weights.get(k, default)) if weights else default))
        for k, (default, lo, hi) in META_DEFAULTS.items()
    }
    eff_sigma = meta_vals["_meta_sigma"] if sigma is None else float(sigma)
    if key_list and rng.random() < rate:
        for k in rng.sample(key_list, k=min(len(key_list), rng.randint(1, 2))):
            out[k] = max(0.1, min(10.0, out[k] * math.exp(rng.gauss(0.0, eff_sigma))))
        mean = sum(out.values()) / len(out)
        if mean > 0:
            out = {k: round(v / mean, 4) for k, v in out.items()}
    if rng.random() < rate:
        mk = rng.choice(tuple(META_DEFAULTS))
        _, lo, hi = META_DEFAULTS[mk]
        meta_vals[mk] = round(max(lo, min(hi, meta_vals[mk] * math.exp(rng.gauss(0.0, 0.25)))), 4)
    out.update(meta_vals)
    return out


def blend_op_weights(rng: random.Random, wa: dict[str, float] | None,
                     wb: dict[str, float] | None, names) -> dict[str, float]:
    """Recombine two parent genomes' operator policies and self-adaptive meta-parameters."""
    key_list = [k for k in names if not k.startswith("_meta_")]
    blended = {}
    for k in key_list:
        a = float(wa.get(k, 1.0)) if wa else 1.0
        b = float(wb.get(k, 1.0)) if wb else 1.0
        blended[k] = math.sqrt(a * b) if rng.random() < .5 else rng.choice((a, b))
    for mk, (default, lo, hi) in META_DEFAULTS.items():
        a = float(wa.get(mk, default)) if wa else default
        b = float(wb.get(mk, default)) if wb else default
        blended[mk] = max(lo, min(hi, math.sqrt(max(a * b, 1e-8)) if rng.random() < .5 else rng.choice((a, b))))
    return evolve_op_weights(rng, blended, key_list)


def _perturb_const(rng: random.Random, value: float, *, sigma: float = 0.45) -> float:
    """Scale-aware generic constant perturbation covering 1e-8 to 10+ smoothly."""
    val = float(value)
    if val != 0.0 and rng.random() < .5:
        factor = math.exp(rng.gauss(0.0, sigma))
        if rng.random() < .15:
            factor = -factor
        return val * factor
    step = max(abs(val) * 0.25, 0.05)
    return val + rng.gauss(0.0, step)


def _edges(nodes, outputs):
    """(consumer, slot) pairs; a consumer of None is a graph output."""
    return ([(c, slot) for c, node in enumerate(nodes) for slot in range(len(node.inputs))]
            + [(None, k) for k in range(len(outputs))])


def _source(nodes, outputs, edge):
    consumer, slot = edge
    return outputs[slot] if consumer is None else nodes[consumer].inputs[slot]


def _insert(nodes, outputs, edge, build):
    """Put build(source, base) on an edge; its last node feeds the consumer.

    New nodes may read the source, any earlier node, or each other from `base`.
    """
    consumer, slot = edge
    position = len(nodes) if consumer is None else consumer
    new = build(_source(nodes, outputs, edge), position)

    def bump(i):
        return i + len(new) if i >= position else i

    result = nodes[:position] + new + [Node(n.op, tuple(bump(i) for i in n.inputs), n.attrs)
                                       for n in nodes[position:]]
    outs = [bump(o) for o in outputs]
    last = position + len(new) - 1
    if consumer is None:
        outs[slot] = last
    else:
        node = result[consumer + len(new)]
        inputs = list(node.inputs)
        inputs[slot] = last
        result[consumer + len(new)] = Node(node.op, tuple(inputs), node.attrs)
    return result, outs


def _prune(nodes, outputs):
    keep, stack = set(), list(outputs)
    while stack:
        i = stack.pop()
        if i not in keep:
            keep.add(i)
            stack.extend(nodes[i].inputs)
    order = sorted(keep)
    remap = {old: new for new, old in enumerate(order)}
    return ([Node(nodes[i].op, tuple(remap[j] for j in nodes[i].inputs), nodes[i].attrs) for i in order],
            [remap[o] for o in outputs])


def _fresh(graph: Graph, prefix: str, taken: set[str] | None = None) -> str:
    used = set(graph.params) | set(graph.bodies) if taken is None else taken
    number = 0
    while any(name == f"{prefix}{number}" or name.startswith(f"{prefix}{number}.") for name in used):
        number += 1
    return f"{prefix}{number}"


def _linear(graph, source, width, taken: set[str] | None = None):
    name = _fresh(graph, "p", taken)
    return Node("linear", (source,), {"weight": name + ".w", "bias": name + ".b", "width": width})


def _is_finite(graph: Graph) -> bool:
    """Quick finite-output check on unit-normal inputs so NaN-on-init proposals fail fast."""
    generator = torch.Generator().manual_seed(0)
    params = init_params(graph, generator)
    inputs = [torch.randn(2, *shape, generator=generator) for shape in graph.input_shapes]
    with torch.no_grad():
        outputs = forward(graph, params, inputs, generator)
    return all(torch.isfinite(out).all() for out in outputs)


def _graph_dims(graph: Graph, shapes) -> list[int]:
    dims = {d for sh in (*shapes, *graph.input_shapes) for d in sh if WIDTH_MIN <= d <= WIDTH_MAX}
    return sorted(dims)


def _residual_add(graph: Graph, edge, build):
    """Lightweight 1-node additive residual wrapper: `s + branch(s)` (avoids 3-node bloat)."""
    def wrapped(s, base):
        branch = build(s, base)
        return branch + [Node("add", (s, base + len(branch) - 1))]

    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, wrapped)
    return nodes, outputs, graph.bodies


def _can_residual(graph: Graph) -> bool:
    return bool(graph.params) and len(graph.nodes) <= 58


def insert_unary(rng, graph, shapes):
    op = rng.choice(UNARY_CHOICES)
    edge = rng.choice(_edges(graph.nodes, graph.outputs))
    build = lambda s, base: [Node(op, (s,))]
    if _can_residual(graph) and rng.random() < _meta(graph, "_meta_p_residual"):
        return _residual_add(graph, edge, build)
    return (*_insert(graph.nodes, graph.outputs, edge, build), graph.bodies)


def insert_linear(rng, graph, shapes):
    edge = rng.choice(_edges(graph.nodes, graph.outputs))
    shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    dims = _graph_dims(graph, shapes)
    r = rng.random()
    if shape and r < .25:
        width = shape[-1]
    elif dims and r < .50:
        width = rng.choice(dims)
    else:
        width = _sample_width(rng)
    if shape and width == shape[-1] and _can_residual(graph) and rng.random() < _meta(graph, "_meta_p_residual"):
        # Exact 2-node function-preserving zero-init residual linear: `s + W(s)` with W=0, b=0.
        name = _fresh(graph, "p")
        params = dict(graph.params)
        params[name + ".w"] = Param((shape[-1], width), std=0.0, mean=0.0)
        params[name + ".b"] = Param((width,), std=0.0, mean=0.0)
        lin = Node("linear", (0,), {"weight": name + ".w", "bias": name + ".b", "width": width})
        nodes, outputs = _insert(graph.nodes, graph.outputs, edge,
                                 lambda s, base: [Node("linear", (s,), lin.attrs), Node("add", (s, base))])
        return nodes, outputs, graph.bodies, params
    return (*_insert(graph.nodes, graph.outputs, edge, lambda s, base: [_linear(graph, s, width)]),
            graph.bodies)


def insert_shift(rng, graph, shapes):
    """Atomic 1-step shift along any axis of length >= 2 (direct or lightweight additive residual)."""
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if any(dim >= 2 for dim in shapes[_source(graph.nodes, graph.outputs, e)])]
    edge = rng.choice(edges)
    shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    axis = rng.choice([ax for ax, dim in enumerate(shape) if dim >= 2])
    k = rng.choice((-1, 1))
    build = lambda s, base: [Node("shift", (s,), {"axis": axis, "k": k})]
    if _can_residual(graph) and rng.random() < _meta(graph, "_meta_p_residual"):
        return _residual_add(graph, edge, build)
    return (*_insert(graph.nodes, graph.outputs, edge, build), graph.bodies)


def delete(rng, graph, shapes):
    target = rng.choice([i for i, node in enumerate(graph.nodes) if node.inputs])
    node = graph.nodes[target]
    if node.op == "concat" and len(node.inputs) >= 3 and rng.random() < .5:
        drop = rng.randrange(len(node.inputs))
        kept = node.inputs[:drop] + node.inputs[drop + 1:]
        nodes = list(graph.nodes)
        nodes[target] = Node(node.op, kept, node.attrs)
        return nodes, graph.outputs, graph.bodies
    replacement = rng.choice(node.inputs)
    nodes = [Node(n.op, tuple(replacement if i == target else i for i in n.inputs), n.attrs)
             for n in graph.nodes]
    return nodes, [replacement if o == target else o for o in graph.outputs], graph.bodies


def change(rng, graph, shapes):
    """Change one attribute or swap an operation for another of the same arity."""
    tunable = ("linear", "shift", "reduce", "const", "reshape", "gather", "loop") + UNARY_CHOICES + BINARY_CHOICES
    target = rng.choice([i for i, node in enumerate(graph.nodes) if node.op in tunable])
    node = graph.nodes[target]
    op, attrs = node.op, dict(node.attrs)
    if op == "linear":
        dims = _graph_dims(graph, shapes)
        if dims and rng.random() < .25:
            attrs["width"] = rng.choice(dims)
        else:
            attrs["width"] = _sample_width(rng, current=int(attrs["width"]))
    elif op == "loop":
        cur_s = int(attrs.get("steps", 2))
        cands = [s for s in range(2, MAX_LOOP_STEPS + 1) if s != cur_s]
        if cands:
            attrs["steps"] = rng.choice(cands)
        else:
            raise ValueError("no alternate loop step count")
    elif op == "shift":
        attrs["k"] += rng.choice((-1, 1))
    elif op == "reduce":
        field = rng.choice(("kind", "axis", "keep"))
        if field == "kind":
            attrs["kind"] = rng.choice(REDUCE_KINDS)
        elif field == "axis":
            attrs["axis"] = rng.randrange(len(shapes[node.inputs[0]]))
        else:
            attrs["keep"] = not bool(attrs.get("keep", False))
    elif op == "const":
        attrs["value"] = _perturb_const(rng, attrs["value"], sigma=_meta(graph, "_meta_const_sigma"))
    elif op == "reshape":
        before, after = shapes[node.inputs[0]], shapes[target]
        if len(after) != len(before) + 1:
            raise ValueError("only axis-splitting reshapes can be re-factored")
        options = []
        for axis in range(len(before)):
            if (before[:axis] == after[:axis] and before[axis + 1:] == after[axis + 2:]
                    and after[axis] * after[axis + 1] == before[axis]):
                n = before[axis]
                for d in range(1, n):
                    if n % d == 0 and (n // d, d) != (after[axis], after[axis + 1]):
                        options.append(list(before[:axis]) + [n // d, d] + list(before[axis + 1:]))
                break
        attrs["shape"] = rng.choice(options)
    elif op == "gather":
        if "indices" not in attrs or not attrs["indices"]:
            raise ValueError("cannot perturb computed gather")
        n = shapes[node.inputs[0]][attrs["axis"]]
        idx = list(attrs["indices"])
        if idx == list(range(idx[0], idx[0] + len(idx))):
            start, stop = idx[0], idx[-1] + 1
            if rng.random() < .5:
                start = max(0, min(stop - 1, start + rng.choice((-1, 1))))
            else:
                stop = max(start + 1, min(n, stop + rng.choice((-1, 1))))
            attrs["indices"] = list(range(start, stop))
        else:
            pos = rng.randrange(len(idx))
            idx[pos] = rng.randrange(n)
            attrs["indices"] = idx
    else:
        op = rng.choice(UNARY_CHOICES if op in UNARY_CHOICES else BINARY_CHOICES)
    nodes = list(graph.nodes)
    nodes[target] = Node(op, node.inputs, attrs)
    return nodes, graph.outputs, graph.bodies


def insert_source(rng, graph, shapes):
    """Combine an edge with a learned parameter tensor, scalar constant, positional index, or noise."""
    edge = rng.choice(_edges(graph.nodes, graph.outputs))
    shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    if not shape:
        raise ValueError("source injection needs at least one non-batch axis")
    kind = rng.choice(SOURCE_KINDS)
    op = rng.choice(("add", "mul"))
    params = dict(graph.params)
    if kind == "param":
        name = _fresh(graph, "t")
        p_shape = rng.choice(((shape[-1],), (1,)))
        params[name] = Param(p_shape, std=0.1, mean=1.0 if op == "mul" else 0.0)

        def build(s, base):
            return [Node("param", (), {"name": name}), Node(op, (s, base))]
    elif kind == "const":
        op = rng.choice(BINARY_CHOICES)
        val = (10.0 ** rng.uniform(-3.0, 0.0)) * rng.choice((-1.0, 1.0))

        def build(s, base):
            return [Node("const", (), {"value": val}), Node(op, (s, base))]
    elif kind == "index":
        valid_axes = [ax for ax, dim in enumerate(shape) if dim >= 2]
        axis = rng.choice(valid_axes)
        scale = 1.0 / shape[axis]

        def build(s, base):
            return [Node("index", (s,), {"axis": axis}),
                    Node("const", (), {"value": scale}),
                    Node("mul", (base, base + 1)),
                    Node(op, (s, base + 2))]
    else:
        def build(s, base):
            return [Node("noise", (s,)), Node("const", (), {"value": 0.1}),
                    Node("mul", (base, base + 1)), Node("add", (s, base + 2))]

    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build)
    return nodes, outputs, graph.bodies, params


def self_reduce(rng, graph, shapes):
    """Apply a kept reduction along an axis (standalone, binary self-combine, or zero-init residual)."""
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if any(dim >= 2 for dim in shapes[_source(graph.nodes, graph.outputs, e)])]
    edge = rng.choice(edges)
    shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    axis = rng.choice([ax for ax, dim in enumerate(shape) if dim >= 2])
    kind = rng.choice(KINDS)
    mode = rng.choice(("bare", "combine", "residual"))
    if mode == "bare":
        return (*_insert(graph.nodes, graph.outputs, edge,
                         lambda s, base: [Node("reduce", (s,), {"kind": kind, "axis": axis, "keep": True})]),
                graph.bodies)
    if mode == "residual" and _can_residual(graph):
        return _residual_add(graph, edge,
                             lambda s, base: [Node("reduce", (s,), {"kind": kind, "axis": axis, "keep": True})])
    op = rng.choice(BINARY_CHOICES)

    def build(s, base):
        return [Node("reduce", (s,), {"kind": kind, "axis": axis, "keep": True}),
                Node(op, (s, base))]

    return (*_insert(graph.nodes, graph.outputs, edge, build), graph.bodies)


def insert_matmul(rng, graph, shapes):
    """Pure atomic single `matmul` primitive between two shape-compatible tensors (zero projections,
    zero value routing); optionally wrapped as a function-preserving zero-init residual."""
    all_opts = []
    for edge in _edges(graph.nodes, graph.outputs):
        consumer, _ = edge
        source = _source(graph.nodes, graph.outputs, edge)
        sa = shapes[source]
        if len(sa) < 2:
            continue
        position = len(graph.nodes) if consumer is None else consumer
        present_inputs = {n.attrs["index"] for n in graph.nodes[:position] if n.op == "input"}
        missing_inputs = [idx for idx in range(len(graph.input_shapes)) if idx not in present_inputs]
        pool = [("node", i, shapes[i]) for i in range(position) if i != source]
        pool += [("missing", idx, graph.input_shapes[idx]) for idx in missing_inputs]
        for kind, ref, sb in pool:
            if len(sb) == 1 and sb[0] == sa[-1]:
                all_opts.append((edge, sa, "vec", kind, ref, sb))
            elif len(sb) >= 2:
                if sa[-1] == sb[-2]:
                    all_opts.append((edge, sa, "direct", kind, ref, sb))
                if sa[-1] == sb[-1]:
                    all_opts.append((edge, sa, "trans_b", kind, ref, sb))
    if not all_opts:
        raise ValueError("no shape-compatible operand for atomic matmul")

    edge, sa, mode, kind, ref, sb = rng.choice(all_opts)
    consumer, _ = edge

    def build(s, base):
        out: list[Node] = []

        def emit(node: Node) -> int:
            out.append(node)
            return base + len(out) - 1

        other = emit(Node("input", (), {"index": ref})) if kind == "missing" else ref
        if mode == "vec":
            col = emit(Node("reshape", (other,), {"shape": [sb[0], 1]}))
            emit(Node("matmul", (s, col)))
        elif mode == "direct":
            emit(Node("matmul", (s, other)))
        else:
            perm = list(range(len(sb) - 2)) + [len(sb) - 1, len(sb) - 2]
            bt = emit(Node("permute", (other,), {"perm": perm}))
            emit(Node("matmul", (s, bt)))
        return out

    out_last = 1 if mode == "vec" else (sb[-1] if mode == "direct" else sb[-2])
    broadcasts = (out_last == 1 or out_last == sa[-1]) and (len(sb) <= 2 or sb[:-2] == sa[:-2])
    feeds_linear = consumer is not None and graph.nodes[consumer].op == "linear"
    if broadcasts and _can_residual(graph) and (not feeds_linear or rng.random() < _meta(graph, "_meta_p_residual")):
        return _residual_add(graph, edge, build)
    return (*_insert(graph.nodes, graph.outputs, edge, build), graph.bodies)


def combine(rng, graph, shapes):
    """Combine the value on an edge with an earlier node or an unused input stream."""
    all_edges = _edges(graph.nodes, graph.outputs)
    op = rng.choice(BINARY_CHOICES + ("where", "concat"))

    if op == "concat":
        # Prefer edges feeding linear layers so feature-axis concat stays shape-valid.
        lin_edges = [e for e in all_edges if e[0] is not None and graph.nodes[e[0]].op == "linear"]
        edge = rng.choice(lin_edges if (lin_edges and rng.random() < .8) else all_edges)
        source = _source(graph.nodes, graph.outputs, edge)
        position = len(graph.nodes) if edge[0] is None else edge[0]
        src_shape = shapes[source]
        compat = []
        for idx in range(position):
            if idx == source:
                continue
            sb = shapes[idx]
            if len(sb) == len(src_shape) >= 1:
                for ax in range(len(src_shape)):
                    if src_shape[:ax] == sb[:ax] and src_shape[ax + 1:] == sb[ax + 1:]:
                        compat.append((idx, ax))
        if not compat:
            raise ValueError("no shape-compatible node for concat")
        other, ax = rng.choice(compat)
        pair = (source, other) if rng.random() < .5 else (other, source)
        return (*_insert(graph.nodes, graph.outputs, edge,
                         lambda s, base: [Node("concat", pair, {"axis": ax})]), graph.bodies)

    edge = rng.choice(all_edges)
    source = _source(graph.nodes, graph.outputs, edge)
    position = len(graph.nodes) if edge[0] is None else edge[0]
    src_shape = shapes[source]

    present_inputs = {n.attrs["index"] for n in graph.nodes[:position] if n.op == "input"}
    missing_inputs = [idx for idx in range(len(graph.input_shapes)) if idx not in present_inputs]
    others = [i for i in range(position) if i != source]
    candidates = [("node", i) for i in others] + [("missing", idx) for idx in missing_inputs]
    kind, ref = rng.choice(candidates)

    if kind == "missing":
        in_shape = graph.input_shapes[ref]
        bop = rng.choice(BINARY_CHOICES)
        if in_shape == src_shape:
            build_in = lambda s, base: [Node("input", (), {"index": ref}), Node(bop, (s, base))]
        else:
            if not src_shape:
                raise ValueError("cannot project missing input onto scalar")
            lin = _linear(graph, 0, src_shape[-1])
            build_in = lambda s, base: [Node("input", (), {"index": ref}),
                                        Node("linear", (base,), lin.attrs),
                                        Node(bop, (s, base + 1))]
        if _can_residual(graph) and rng.random() < _meta(graph, "_meta_p_residual"):
            return _residual_add(graph, edge, build_in)
        return (*_insert(graph.nodes, graph.outputs, edge, build_in), graph.bodies)

    other = ref
    pair = (source, other) if rng.random() < .5 else (other, source)

    def build(s, base):
        if op == "where":
            return [Node("const", (), {"value": 0.0}), Node("where", (other, s, base))]
        return [Node(op, pair)]

    if _can_residual(graph) and rng.random() < _meta(graph, "_meta_p_residual"):
        return _residual_add(graph, edge, build)
    return (*_insert(graph.nodes, graph.outputs, edge, build), graph.bodies)


def bilinear(rng, graph, shapes):
    """Couple a tensor with an earlier tensor (or aligned Key/Value pair) via bilinear contraction."""
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if len(shapes[_source(graph.nodes, graph.outputs, e)]) in (1, 2)]
    edge = rng.choice(edges)
    consumer, _ = edge
    source = _source(graph.nodes, graph.outputs, edge)
    position = len(graph.nodes) if consumer is None else consumer
    src_shape = shapes[source]
    feeds_linear = consumer is not None and graph.nodes[consumer].op == "linear"

    present_here = {n.attrs["index"] for n in graph.nodes[:position] if n.op == "input"}
    missing_here = [idx for idx in range(len(graph.input_shapes)) if idx not in present_here]

    def _r2_pool(exclude_node: int | None = None, exclude_missing: int | None = None,
                 match_len: int | None = None) -> list[tuple[str, int, tuple[int, ...]]]:
        pool = []
        for i in range(position):
            if i != source and i != exclude_node and len(shapes[i]) == 2:
                if match_len is None or shapes[i][0] == match_len:
                    pool.append(("node", i, shapes[i]))
        for idx in missing_here:
            sh = graph.input_shapes[idx]
            if idx != exclude_missing and len(sh) == 2:
                if match_len is None or sh[0] == match_len:
                    pool.append(("missing", idx, sh))
        return pool

    if len(src_shape) == 1:
        D = src_shape[0]
        k_pool = _r2_pool()
        if not k_pool:
            raise ValueError("rank-1 bilinear requires a rank-2 key tensor")
        exact_k = [c for c in k_pool if c[2][1] == D]
        k_kind, k_ref, k_sh = rng.choice(exact_k if (exact_k and rng.random() < 0.7) else k_pool)
        v_pool = _r2_pool(
            exclude_node=k_ref if k_kind == "node" else None,
            exclude_missing=k_ref if k_kind == "missing" else None,
            match_len=k_sh[0],
        )
        if v_pool and rng.random() < 0.7:
            v_kind, v_ref, v_sh = rng.choice(v_pool)
        else:
            v_kind, v_ref, v_sh = k_kind, k_ref, k_sh

        def build_r1(s, base):
            out: list[Node] = []

            def emit(node: Node) -> int:
                out.append(node)
                return base + len(out) - 1

            k_id = emit(Node("input", (), {"index": k_ref})) if k_kind == "missing" else k_ref
            if (v_kind, v_ref) == (k_kind, k_ref):
                v_id = k_id
            elif v_kind == "missing":
                v_id = emit(Node("input", (), {"index": v_ref}))
            else:
                v_id = v_ref
            q_row = emit(Node("reshape", (s,), {"shape": [1, D]}))
            k_use = k_id if k_sh[1] == D else emit(_linear(graph, k_id, D))
            k_t = emit(Node("permute", (k_use,), {"perm": [1, 0]}))
            attn = emit(Node("matmul", (q_row, k_t)))
            mixed = emit(Node("matmul", (attn, v_id)))
            flat = emit(Node("reshape", (mixed,), {"shape": [v_sh[1]]}))
            if v_sh[1] != D and not feeds_linear:
                emit(_linear(graph, flat, D))
            return out

        return (*_insert(graph.nodes, graph.outputs, edge, build_r1), graph.bodies)

    S, D = src_shape
    others = [i for i in range(position) if i != source and len(shapes[i]) in (1, 2)]
    candidates = [("node", i) for i in others] + [("missing", idx) for idx in missing_here]
    kind, ref = rng.choice(candidates)
    missing_idx = ref if kind == "missing" else None
    other = -1 if kind == "missing" else ref
    so = graph.input_shapes[ref] if kind == "missing" else shapes[ref]

    v_choice = None
    if len(so) == 2:
        v_pool = _r2_pool(
            exclude_node=other if missing_idx is None else None,
            exclude_missing=missing_idx,
            match_len=so[0],
        )
        if v_pool and rng.random() < 0.5:
            v_choice = rng.choice(v_pool)

    def build_r2(s, base):
        out: list[Node] = []

        def emit(node: Node) -> int:
            out.append(node)
            return base + len(out) - 1

        k_id = emit(Node("input", (), {"index": missing_idx})) if missing_idx is not None else other
        if len(so) == 1:
            k_use = k_id if so[0] == D else emit(_linear(graph, k_id, D))
            col = emit(Node("reshape", (k_use,), {"shape": [D, 1]}))
            sc = emit(Node("matmul", (s, col)))
            emit(Node("mul", (s, sc)))
            return out
        if len(so) == 2:
            k_use = k_id if so[1] == D else emit(_linear(graph, k_id, D))
            k_t = emit(Node("permute", (k_use,), {"perm": [1, 0]}))
            attn = emit(Node("matmul", (s, k_t)))
            if v_choice is not None:
                vk, vr, vsh = v_choice
                v_id = emit(Node("input", (), {"index": vr})) if vk == "missing" else vr
                v_use = v_id if vsh[1] == D else emit(_linear(graph, v_id, D))
            else:
                v_use = k_use
            emit(Node("matmul", (attn, v_use)))
            return out
        raise ValueError("incompatible shapes for bilinear contraction")

    return (*_insert(graph.nodes, graph.outputs, edge, build_r2), graph.bodies)


def permute(rng, graph, shapes):
    """Transpose two axes of a rank >= 2 tensor, either bare or around a linear projection."""
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if len(shapes[_source(graph.nodes, graph.outputs, e)]) >= 2]
    edge = rng.choice(edges)
    shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    rank = len(shape)
    a, b = sorted(rng.sample(range(rank), 2))
    perm = list(range(rank))
    perm[a], perm[b] = perm[b], perm[a]
    if rng.random() < .5:
        return (*_insert(graph.nodes, graph.outputs, edge,
                         lambda s, base: [Node("permute", (s,), {"perm": perm})]),
                graph.bodies)
    to_last = [i for i in range(rank) if i != a] + [a]
    back = [to_last.index(i) for i in range(rank)]
    lin = _linear(graph, 0, shape[a])
    return (*_insert(graph.nodes, graph.outputs, edge,
                     lambda s, base: [Node("permute", (s,), {"perm": to_last}),
                                      Node("linear", (base,), lin.attrs),
                                      Node("permute", (base + 1,), {"perm": back})]),
            graph.bodies)


def slice_gather(rng, graph, shapes):
    """Select a contiguous gather slice along an axis (or project two slices and combine)."""
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if any(dim >= 2 for dim in shapes[_source(graph.nodes, graph.outputs, e)])]
    edge = rng.choice(edges)
    consumer, _ = edge
    shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    axis = rng.choice([ax for ax, dim in enumerate(shape) if dim >= 2])
    cut = rng.randrange(1, shape[axis])
    left_idx, right_idx = list(range(0, cut)), list(range(cut, shape[axis]))

    # If feeding a linear layer along its feature axis, a single gather slice is directly valid.
    if consumer is not None and graph.nodes[consumer].op == "linear" and axis == len(shape) - 1:
        chosen = rng.choice((left_idx, right_idx))
        return (*_insert(graph.nodes, graph.outputs, edge,
                         lambda s, base: [Node("gather", (s,), {"axis": axis, "indices": chosen})]),
                graph.bodies)

    # Otherwise transform one slice before recombining so the edit is never a no-op identity.
    op = rng.choice(UNARY_CHOICES)
    if rng.random() < .5:
        def build(s, base):
            return [Node("gather", (s,), {"axis": axis, "indices": left_idx}),
                    Node("gather", (s,), {"axis": axis, "indices": right_idx}),
                    Node(op, (base,)),
                    Node("concat", (base + 2, base + 1), {"axis": axis})]
    else:
        def build(s, base):
            return [Node("gather", (s,), {"axis": axis, "indices": left_idx}),
                    Node("gather", (s,), {"axis": axis, "indices": right_idx}),
                    Node(op, (base + 1,)),
                    Node("concat", (base, base + 2), {"axis": axis})]
    return (*_insert(graph.nodes, graph.outputs, edge, build), graph.bodies)


def map_split(rng, graph, shapes):
    """Split one axis into elements on an edge, and flatten or reduce them again downstream."""
    edge = rng.choice(_edges(graph.nodes, graph.outputs))
    shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    axis = rng.randrange(len(shape))
    size = rng.choice([d for d in range(1, shape[axis]) if shape[axis] % d == 0])
    split = list(shape[:axis]) + [shape[axis] // size, size] + list(shape[axis + 1:])
    position = len(graph.nodes) if edge[0] is None else edge[0]
    nodes, outputs = _insert(graph.nodes, graph.outputs, edge,
                             lambda s, base: [Node("reshape", (s,), {"shape": split})])
    after = trace_shapes(Graph(graph.input_shapes, nodes, outputs, graph.params, graph.bodies))
    downstream = {position}
    for i in range(position + 1, len(after)):
        if downstream.intersection(nodes[i].inputs):
            downstream.add(i)
    start = rng.choice(sorted(i for i in downstream if len(after[i]) >= axis + 2))
    leaving = [e for e in _edges(nodes, outputs) if _source(nodes, outputs, e) == start]
    wide = after[start]
    if rng.random() < .5:
        merged = list(wide[:axis]) + [wide[axis] * wide[axis + 1]] + list(wide[axis + 2:])
        merge = Node("reshape", (start,), {"shape": merged})
    else:
        merge = Node("reduce", (start,), {"kind": rng.choice(KINDS), "axis": axis})
    return (*_insert(nodes, outputs, rng.choice(leaving), lambda s, base: [merge]), graph.bodies)


def neighbourhood(rng, graph, shapes):
    """Concatenate a value with one to three copies shifted along another axis."""
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if len(shapes[_source(graph.nodes, graph.outputs, e)]) >= 2]
    edge = rng.choice(edges)
    consumer, _ = edge
    src_shape = shapes[_source(graph.nodes, graph.outputs, edge)]
    rank = len(src_shape)
    axis, copies, sign = rng.randrange(rank - 1), rng.randint(1, 3), rng.choice((-1, 1))
    feeds_linear = consumer is not None and graph.nodes[consumer].op == "linear"

    def build(s, base):
        shifts = [Node("shift", (s,), {"axis": axis, "k": sign * j}) for j in range(1, copies + 1)]
        cat = Node("concat", (s, *range(base, base + copies)), {"axis": rank - 1})
        if feeds_linear:
            return shifts + [cat]
        # Preserve feature width for fixed-shape consumers (analogous to bilinear & scan_wrap).
        return shifts + [cat, _linear(graph, base + copies, src_shape[-1])]

    return (*_insert(graph.nodes, graph.outputs, edge, build), graph.bodies)


def share(rng, graph, shapes):
    """Give two compatible linear layers the same parameters, or give a shared one its own."""
    linears = [i for i, node in enumerate(graph.nodes) if node.op == "linear"]
    names = [graph.nodes[i].attrs["weight"] for i in linears]
    pairs = [(a, b) for a in linears for b in linears
             if a != b and graph.nodes[a].attrs["weight"] != graph.nodes[b].attrs["weight"]
             and shapes[graph.nodes[a].inputs[0]][-1] == shapes[graph.nodes[b].inputs[0]][-1]]
    shared = [i for i, name in zip(linears, names) if names.count(name) > 1]
    nodes = list(graph.nodes)
    if pairs and (not shared or rng.random() < .5):
        donor, target = rng.choice(pairs)
        nodes[target] = Node("linear", nodes[target].inputs, dict(nodes[donor].attrs))
    else:
        target = rng.choice(shared)
        nodes[target] = Node("linear", nodes[target].inputs,
                             _linear(graph, 0, nodes[target].attrs["width"]).attrs)
    return nodes, graph.outputs, graph.bodies


def swap_merge(rng, graph, shapes):
    """Turn a flatten of two adjacent axes into a reduction over the first, or the reverse."""
    options = []
    for i, node in enumerate(graph.nodes):
        if not node.inputs:
            continue
        before, after = shapes[node.inputs[0]], shapes[i]
        if node.op == "reshape" and len(after) == len(before) - 1:
            for axis in range(len(after)):
                if (before[:axis] == after[:axis] and before[axis] * before[axis + 1] == after[axis]
                        and before[axis + 2:] == after[axis + 1:]):
                    options.append((i, Node("reduce", node.inputs, {"kind": rng.choice(KINDS), "axis": axis})))
                    break
        elif node.op == "reduce" and not node.attrs.get("keep") and node.attrs["axis"] + 1 < len(before):
            axis = node.attrs["axis"]
            merged = list(before[:axis]) + [before[axis] * before[axis + 1]] + list(before[axis + 2:])
            options.append((i, Node("reshape", node.inputs, {"shape": merged})))
    target, replacement = rng.choice(options)
    nodes = list(graph.nodes)
    nodes[target] = replacement
    return nodes, graph.outputs, graph.bodies


def scan_wrap(rng, graph, shapes):
    """Run a carried state along the first axis of a value; the step starts as a running sum
    with a zero-initialized element-shaped initial state `h0` so recurrent linear layers on
    `state` are immediately valid from iteration 0."""
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if len(shapes[_source(graph.nodes, graph.outputs, e)]) >= 2]
    edge = rng.choice(edges)
    elem_shape = shapes[_source(graph.nodes, graph.outputs, edge)][1:]
    name = _fresh(graph, "b")
    h0_name = _fresh(graph, "h")
    params = dict(graph.params)
    params[h0_name] = Param(elem_shape, std=0.0, mean=0.0)
    step = Body([Node("input", (), {"index": 0}), Node("input", (), {"index": 1}), Node("add", (0, 1))], 2)
    nodes, outputs = _insert(
        graph.nodes, graph.outputs, edge,
        lambda s, base: [Node("param", (), {"name": h0_name}), Node("scan", (s, base), {"body": name, "axis": 0})])
    return nodes, outputs, {**graph.bodies, name: step}, params


def loop_wrap(rng, graph, shapes):
    """Wrap an edge in a weight-tied iterative `loop(state[, ctx], body, steps)` (optionally
    with a differentiable PonderNet adaptive-halting `halt` body), lifting the acyclic DAG ceiling."""
    if len(graph.bodies) >= 5:
        raise ValueError("graph already at module limit")
    edges = [e for e in _edges(graph.nodes, graph.outputs)
             if len(shapes[_source(graph.nodes, graph.outputs, e)]) >= 1
             and shapes[_source(graph.nodes, graph.outputs, e)][-1] <= 48]
    if not edges:
        raise ValueError("no valid edge for loop_wrap")
    edge = rng.choice(edges)
    consumer, _ = edge
    src = _source(graph.nodes, graph.outputs, edge)
    sh = shapes[src]
    D = sh[-1]
    position = len(graph.nodes) if consumer is None else consumer

    steps = rng.randint(2, 4)
    taken_b = set(graph.bodies)
    body_name = _fresh(graph, "lb", taken_b)
    taken_b.add(body_name)
    taken_p = set(graph.params)
    w_name = _fresh(graph, "lp", taken_p)
    taken_p.update({w_name + ".w", w_name + ".b"})

    # Optionally supply ANY earlier tensor as immutable context (like iterative cross-modal / graph loops).
    ctx_cands = [i for i in range(position) if i != src and len(shapes[i]) >= 1]
    use_ctx = bool(ctx_cands) and rng.random() < 0.5
    ctx_id = rng.choice(ctx_cands) if use_ctx else None

    if use_ctx and shapes[ctx_id] == sh:
        # Residual update reading both state (0) and same-shape context (1): state + tanh(linear(state + ctx))
        b_nodes = [
            Node("input", (), {"index": 0}),
            Node("input", (), {"index": 1}),
            Node("add", (0, 1)),
            Node("linear", (2,), {"weight": w_name + ".w", "bias": w_name + ".b", "width": D}),
            Node("tanh", (3,)),
            Node("add", (0, 4)),
        ]
        step_body = Body(b_nodes, 5)
    elif use_ctx:
        # Cross-shape context: pool ctx down to scalar so `input(1)` is live for `edit_body` with zero shape constraints!
        b_nodes = [Node("input", (), {"index": 0}), Node("input", (), {"index": 1})]
        cur_c = 1
        for _ in range(len(shapes[ctx_id])):
            b_nodes.append(Node("reduce", (cur_c,), {"kind": "mean", "axis": 0}))
            cur_c = len(b_nodes) - 1
        b_nodes.append(Node("linear", (0,), {"weight": w_name + ".w", "bias": w_name + ".b", "width": D}))
        lin_i = len(b_nodes) - 1
        b_nodes.append(Node("add", (lin_i, cur_c)))
        b_nodes.append(Node("tanh", (len(b_nodes) - 1,)))
        b_nodes.append(Node("add", (0, len(b_nodes) - 1)))
        step_body = Body(b_nodes, len(b_nodes) - 1)
    else:
        # Residual weight-tied update: state + tanh(linear(state))
        b_nodes = [
            Node("input", (), {"index": 0}),
            Node("linear", (0,), {"weight": w_name + ".w", "bias": w_name + ".b", "width": D}),
            Node("tanh", (1,)),
            Node("add", (0, 2)),
        ]
        step_body = Body(b_nodes, 3)

    bodies = {**graph.bodies, body_name: step_body}
    loop_attrs: dict = {"body": body_name, "steps": steps}
    if rng.random() < 0.5 and len(bodies) < 6:
        halt_name = _fresh(graph, "lh", taken_b)
        hw_name = _fresh(graph, "lh", taken_p)
        halt_body = Body([
            Node("input", (), {"index": 0}),
            Node("linear", (0,), {"weight": hw_name + ".w", "bias": hw_name + ".b", "width": 1}),
        ], 1)
        bodies[halt_name] = halt_body
        loop_attrs["halt"] = halt_name

    nodes, outputs = _insert(
        graph.nodes, graph.outputs, edge,
        lambda s, base: [Node("loop", (s, ctx_id) if ctx_id is not None else (s,), loop_attrs)],
    )
    return nodes, outputs, bodies


def encapsulate(rng, graph, shapes):
    """Factor a connected single-exit subgraph (2-6 nodes) into a reusable per-genome module."""
    if len(graph.nodes) < 6 or len(graph.bodies) >= 4:
        raise ValueError("graph too small or already at module limit")
    consumers: dict[int, set] = {i: set() for i in range(len(graph.nodes))}
    for i, node in enumerate(graph.nodes):
        for j in node.inputs:
            consumers[j].add(i)
    for o in graph.outputs:
        consumers[o].add("out")

    roots = [i for i, node in enumerate(graph.nodes) if node.inputs and node.op != "call"]
    root = rng.choice(roots)
    target_size = rng.randint(2, 6)
    selected = {root}
    while len(selected) < target_size:
        frontier = [j for idx in selected for j in graph.nodes[idx].inputs
                    if j not in selected and graph.nodes[j].op != "input"
                    and consumers[j].issubset(selected)]
        if not frontier:
            break
        selected.add(rng.choice(sorted(set(frontier))))
    if len(selected) < 2:
        raise ValueError("no multi-node convex subgraph rooted here")

    order = sorted(selected)
    ext_inputs: list[int] = []
    for idx in order:
        for j in graph.nodes[idx].inputs:
            if j not in selected and j not in ext_inputs:
                ext_inputs.append(j)
    if not 1 <= len(ext_inputs) <= 3:
        raise ValueError("module must take 1 to 3 external inputs")

    body_nodes: list[Node] = [Node("input", (), {"index": k}) for k in range(len(ext_inputs))]
    ext_map = {ext: k for k, ext in enumerate(ext_inputs)}
    body_map: dict[int, int] = {}
    for idx in order:
        node = graph.nodes[idx]
        mapped_in = tuple(body_map[j] if j in body_map else ext_map[j] for j in node.inputs)
        body_map[idx] = len(body_nodes)
        body_nodes.append(Node(node.op, mapped_in, dict(node.attrs)))

    name = _fresh(graph, "m")
    nodes = list(graph.nodes)
    nodes[root] = Node("call", tuple(ext_inputs), {"body": name})
    return nodes, graph.outputs, {**graph.bodies, name: Body(body_nodes, body_map[root])}


def _clone_body_fresh(body: Body, prefix: str, params: dict) -> tuple[Body, dict]:
    """Copy a module's topology with fresh parameter names so it can adapt to new shapes."""
    new_params = dict(params)
    new_nodes: list[Node] = []
    for node in body.nodes:
        attrs = dict(node.attrs)
        if node.op == "param":
            old = attrs["name"]
            fresh_name = prefix + old
            attrs["name"] = fresh_name
            if old in params:
                new_params[fresh_name] = params[old]
        elif node.op == "linear":
            attrs["weight"] = prefix + attrs["weight"]
            if attrs.get("bias"):
                attrs["bias"] = prefix + attrs["bias"]
        new_nodes.append(Node(node.op, node.inputs, attrs))
    return Body(new_nodes, body.output), new_params


def insert_call(rng, graph, shapes, *, library: list[Body] | None = None):
    """Invoke an existing per-genome module (or an archive-evolved module via horizontal gene transfer)."""
    own = [k for k in sorted(graph.bodies)
           if graph.bodies[k].nodes[graph.bodies[k].output].op != "input"]
    use_lib = bool(library) and (not own or rng.random() < .5)
    if use_lib:
        body = rng.choice(library)
        name = None
    else:
        name = rng.choice(own)
        body = graph.bodies[name]
    arity = max(_body_arity(body), 1)
    edge = rng.choice(_edges(graph.nodes, graph.outputs))
    source = _source(graph.nodes, graph.outputs, edge)
    position = len(graph.nodes) if edge[0] is None else edge[0]

    if arity == 1:
        call_inputs = (source,)
    else:
        others = [i for i in range(position) if i != source]
        if not others:
            raise ValueError("need additional earlier nodes for multi-input module")
        extra = [rng.choice(others) for _ in range(arity - 1)]
        slot = rng.randrange(arity)
        extra.insert(slot, source)
        call_inputs = tuple(extra)

    bodies = dict(graph.bodies)
    params = dict(graph.params)
    if use_lib or rng.random() < .5:
        clone_name = _fresh(graph, "m")
        prefix = _fresh(graph, "c") + "_"
        cloned, params = _clone_body_fresh(body, prefix, params)
        bodies[clone_name] = cloned
        target_body = clone_name
    else:
        target_body = name

    nodes, outputs = _insert(graph.nodes, graph.outputs, edge,
                             lambda s, base: [Node("call", call_inputs, {"body": target_body})])
    return nodes, outputs, bodies, params


def edit_body(rng, graph, shapes):
    """Insert, delete, or modify a node inside any per-genome module or scan body."""
    name = rng.choice(sorted(graph.bodies))
    body = graph.bodies[name]
    action = rng.choice(("insert", "delete", "change"))
    if action == "insert":
        edge = rng.choice(_edges(body.nodes, [body.output]))
        new = (Node(rng.choice(UNARY_CHOICES), (0,)) if rng.random() < .5
               else _linear(graph, 0, _sample_width(rng)))
        nodes, outputs = _insert(body.nodes, [body.output], edge,
                                 lambda s, base: [Node(new.op, (s,), new.attrs)])
    elif action == "delete":
        target = rng.choice([i for i, node in enumerate(body.nodes) if node.inputs])
        replacement = rng.choice(body.nodes[target].inputs)
        nodes = [Node(n.op, tuple(replacement if i == target else i for i in n.inputs), n.attrs)
                 for n in body.nodes]
        nodes, outputs = _prune(nodes, [replacement if body.output == target else body.output])
        if nodes[outputs[0]].op == "input":
            raise ValueError("cannot collapse body to a trivial identity")
    else:
        tunable = ("linear", "const", "shift", "reduce") + UNARY_CHOICES + BINARY_CHOICES
        target = rng.choice([i for i, node in enumerate(body.nodes) if node.op in tunable])
        node = body.nodes[target]
        op, attrs = node.op, dict(node.attrs)
        if op == "linear":
            attrs["width"] = _sample_width(rng, current=int(attrs["width"]))
        elif op == "const":
            attrs["value"] = _perturb_const(rng, attrs["value"], sigma=_meta(graph, "_meta_const_sigma"))
        elif op == "shift":
            attrs["k"] += rng.choice((-1, 1))
        elif op == "reduce":
            attrs["kind"] = rng.choice(REDUCE_KINDS)
        else:
            op = rng.choice(UNARY_CHOICES if op in UNARY_CHOICES else BINARY_CHOICES)
        nodes = list(body.nodes)
        nodes[target] = Node(op, node.inputs, attrs)
        outputs = [body.output]
    return graph.nodes, graph.outputs, {**graph.bodies, name: Body(nodes, outputs[0])}


ATOMIC_OPERATORS = (insert_unary, insert_linear, insert_source, insert_shift, insert_matmul, combine,
                    self_reduce, delete, change, map_split, permute, slice_gather, swap_merge, scan_wrap,
                    loop_wrap, share, encapsulate, insert_call, edit_body)
COMPOUND_OPERATORS = (neighbourhood, bilinear)
OPERATORS = ATOMIC_OPERATORS
RULE_OPERATORS = tuple(op for op in ATOMIC_OPERATORS if op not in (scan_wrap, loop_wrap, insert_matmul))


def operator_pool(*, allow_compound: bool = False, evolve_rule: bool = False,
                  has_state: bool = False) -> list:
    pool: list = list(ATOMIC_OPERATORS + COMPOUND_OPERATORS) if allow_compound else list(ATOMIC_OPERATORS)
    if evolve_rule:
        pool.append("mutate_rule")
    if has_state:
        pool.append("resize_state")
    return pool


def policy_names(*, allow_compound: bool = False, evolve_rule: bool = False,
                 rule_mode: bool = False, has_state: bool = False) -> list[str]:
    if rule_mode:
        return [op.__name__ for op in RULE_OPERATORS] + ["add_rule_state", "drop_rule_state", "crossover"]
    return [op if isinstance(op, str) else op.__name__
            for op in operator_pool(allow_compound=allow_compound, evolve_rule=evolve_rule,
                                    has_state=has_state)] + ["crossover"]


def _scan_steps(graph: Graph) -> int:
    """Total sequential iterations executed by `scan` and `loop` nodes (multiplicative across nesting)."""
    shapes = trace_shapes(graph)

    def _body_mult(body_key: str | None, depth: int = 0) -> int:
        if not body_key or body_key not in graph.bodies or depth > 4:
            return 1
        mult = 1
        for bn in graph.bodies[body_key].nodes:
            if bn.op == "loop":
                mult += int(bn.attrs.get("steps", 1)) * _body_mult(bn.attrs.get("body"), depth + 1)
            elif bn.op == "scan":
                mult += 8 * _body_mult(bn.attrs.get("body"), depth + 1)
            elif bn.op == "call":
                mult += _body_mult(bn.attrs.get("body"), depth + 1) - 1
        return mult

    total = 0
    for node in graph.nodes:
        if node.op == "scan" and node.inputs and node.inputs[0] < len(shapes):
            shape = shapes[node.inputs[0]]
            axis = node.attrs.get("axis", 0)
            if 0 <= axis < len(shape):
                total += shape[axis] * _body_mult(node.attrs.get("body"))
        elif node.op == "loop":
            total += int(node.attrs.get("steps", 1)) * _body_mult(node.attrs.get("body"))
        elif node.op == "call":
            body = graph.bodies.get(node.attrs.get("body"))
            if body:
                for bn in body.nodes:
                    if bn.op == "scan":
                        in_shape = shapes[node.inputs[0]] if node.inputs and node.inputs[0] < len(shapes) else ()
                        total += (in_shape[0] if in_shape else 1) * _body_mult(bn.attrs.get("body"))
                    elif bn.op == "loop":
                        total += int(bn.attrs.get("steps", 1)) * _body_mult(bn.attrs.get("body"))
    return total


def _validate(child: Graph, target: list[tuple[int, ...]] | None, *, max_nodes: int, max_parameters: int,
              max_scan_steps: int, max_elements: int, originals: set[str],
              validator=None) -> bool:
    size = child.complexity()
    checked = check(child)
    if ((target is not None and checked != target) or size["nodes"] > max_nodes
            or size["parameters"] > max_parameters
            or _scan_steps(child) > max_scan_steps
            or any(math.prod(s) > max_elements for s in trace_shapes(child))
            or any(not math.isfinite(float(n.attrs.get("value", 0))) for n in child.nodes)
            or repr(encode(child)) in originals):
        return False
    return validator(child) if validator is not None else _is_finite(child)


def _rename_attrs(node: Node, prefix: str) -> dict:
    attrs = dict(node.attrs)
    if node.op == "param":
        attrs["name"] = prefix + attrs["name"]
    elif node.op == "linear":
        attrs["weight"] = prefix + attrs["weight"]
        if attrs.get("bias"):
            attrs["bias"] = prefix + attrs["bias"]
    elif node.op in ("scan", "call", "loop"):
        attrs["body"] = prefix + attrs["body"]
        if node.op == "loop" and attrs.get("halt"):
            attrs["halt"] = prefix + attrs["halt"]
    return attrs


def _import_subgraph(donor: Graph, target_idx: int, prefix: str, base: int,
                     input_map: dict[int, int] | None = None) -> tuple[list[Node], int, dict, dict]:
    """Copy target_idx and its ancestors from donor with renamed params/bodies, starting at `base`."""
    keep, stack = set(), [target_idx]
    while stack:
        i = stack.pop()
        if i not in keep:
            keep.add(i)
            stack.extend(donor.nodes[i].inputs)
    order = sorted(keep)
    remap: dict[int, int] = {}
    imported: list[Node] = []
    for old in order:
        node = donor.nodes[old]
        if input_map and node.op == "input" and node.attrs["index"] in input_map:
            remap[old] = input_map[node.attrs["index"]]
            continue
        remap[old] = base + len(imported)
        imported.append(Node(node.op, tuple(remap[j] for j in node.inputs), _rename_attrs(node, prefix)))
    params = {prefix + k: v for k, v in donor.params.items()}
    bodies = {prefix + k: Body([Node(n.op, n.inputs, _rename_attrs(n, prefix)) for n in b.nodes], b.output)
              for k, b in donor.bodies.items()}
    return imported, remap[target_idx], params, bodies


def _mutate_inherit(rng: random.Random, scale: float) -> float:
    """Continuous inheritance scale perturbation in `[0.0, 1.0]` with occasional endpoint snaps."""
    if rng.random() >= .25:
        return scale
    if rng.random() < .25:
        return 0.0 if rng.random() < .5 else 1.0
    return round(max(0.0, min(1.0, float(scale) + rng.gauss(0.0, 0.20))), 3)


def add_rule_state(rng: random.Random, rule: Graph) -> Graph | None:
    """Append one generic carried state slot (delay register or running accumulator)."""
    check_rule(rule)
    n_base, n_states = rule_arity(rule)
    if n_states >= MAX_RULE_STATES:
        return None
    new_in_shapes, _ = rule_shapes(n_states + 1, n_base=n_base)
    nodes = list(rule.nodes)
    outputs = list(rule.outputs)
    src = rng.randrange(len(nodes))
    s_idx = len(nodes)
    nodes.append(Node("input", (), {"index": n_base + n_states}))
    if rng.random() < .5:
        new_out = src
    else:
        new_out = len(nodes)
        nodes.append(Node("add", (s_idx, src)))
    outputs.append(new_out)
    nodes, outputs = _prune(nodes, outputs)
    return resolve(Graph(list(new_in_shapes), nodes, outputs, dict(rule.params), dict(rule.bodies),
                         op_weights=dict(rule.op_weights) if rule.op_weights else None))


def drop_rule_state(rng: random.Random, rule: Graph) -> Graph | None:
    """Remove one carried state slot, replacing any reads of it with 0.0."""
    check_rule(rule)
    n_base, n_states = rule_arity(rule)
    if n_states <= 0:
        return None
    drop_k = rng.randrange(n_states)
    drop_in = n_base + drop_k
    nodes: list[Node] = []
    for n in rule.nodes:
        if n.op == "input":
            idx = n.attrs["index"]
            if idx == drop_in:
                nodes.append(Node("const", (), {"value": 0.0}))
            elif idx > drop_in:
                nodes.append(Node("input", (), {"index": idx - 1}))
            else:
                nodes.append(n)
        else:
            nodes.append(n)
    outputs = [o for pos, o in enumerate(rule.outputs) if pos != 1 + drop_k]
    nodes, outputs = _prune(nodes, outputs)
    new_in_shapes, _ = rule_shapes(n_states - 1, n_base=n_base)
    return resolve(Graph(list(new_in_shapes), nodes, outputs, dict(rule.params), dict(rule.bodies),
                         op_weights=dict(rule.op_weights) if rule.op_weights else None))


def crossover(rng: random.Random, parent_a: Graph, parent_b: Graph, *, max_nodes: int = 64,
              max_parameters: int = 20000, max_scan_steps: int = 32, max_elements: int = 8192,
              tries: int = 40, evolve_inheritance: bool = False, evolve_policy: bool = False,
              policy_keys: list[str] | None = None,
              validator=None) -> tuple[Graph, str] | None:
    """Recombine structure from two graphs by splicing or merging a donor subgraph."""
    allow_smaller_donor = validator is not None and len(parent_b.input_shapes) <= len(parent_a.input_shapes)
    if parent_a.input_shapes != parent_b.input_shapes and not allow_smaller_donor:
        return None
    shapes_a, shapes_b = trace_shapes(parent_a), trace_shapes(parent_b)
    target = check(parent_a)
    if not allow_smaller_donor and check(parent_b) != target:
        return None
    originals = {repr(encode(parent_a)), repr(encode(parent_b))}
    edges_a = _edges(parent_a.nodes, parent_a.outputs)
    donors = [j for j, n in enumerate(parent_b.nodes) if n.inputs]
    if not edges_a or not donors:
        return None

    taken = set(parent_a.params) | set(parent_a.bodies) | set(parent_b.params) | set(parent_b.bodies)
    prefix = _fresh(parent_a, "x", taken) + "_"
    for _ in range(tries):
        edge = rng.choice(edges_a)
        consumer, slot = edge
        src_a = _source(parent_a.nodes, parent_a.outputs, edge)
        sa = shapes_a[src_a]
        is_linear = consumer is not None and parent_a.nodes[consumer].op == "linear"
        exact = [j for j in donors if shapes_b[j] == sa]
        lead = [j for j in donors if len(shapes_b[j]) == len(sa) and len(sa) >= 1 and shapes_b[j][:-1] == sa[:-1]]
        pool = exact if exact and rng.random() < .6 else (lead if (is_linear or rng.random() < .5) and lead else exact)
        if not pool:
            continue
        donor_idx = rng.choice(pool)
        sb = shapes_b[donor_idx]
        can_merge = parent_a.complexity()["nodes"] < max_nodes - 12 and (
            sb == sa or (len(sb) == len(sa) >= 1 and sb[:-1] == sa[:-1]))
        p_splice = _meta(parent_a, "_meta_p_splice")
        mode = "splice" if (sb == sa or is_linear) and (not can_merge or rng.random() < p_splice) else "merge"
        if mode == "merge" and not can_merge:
            mode = "splice"

        try:
            position = len(parent_a.nodes) if consumer is None else consumer
            input_map = {n.attrs["index"]: idx for idx, n in enumerate(parent_a.nodes[:position])
                         if n.op == "input"}
            imported, donor_out, extra_params, extra_bodies = _import_subgraph(
                parent_b, donor_idx, prefix, position, input_map)
            if mode == "splice":
                if not imported:
                    nodes = list(parent_a.nodes)
                    outputs = list(parent_a.outputs)
                    if consumer is None:
                        outputs[slot] = donor_out
                    else:
                        node = nodes[consumer]
                        ins = list(node.inputs)
                        ins[slot] = donor_out
                        nodes[consumer] = Node(node.op, tuple(ins), node.attrs)
                else:
                    nodes, outputs = _insert(parent_a.nodes, parent_a.outputs, edge, lambda s, base: imported)
            else:
                if sb == sa and rng.random() < .6:
                    combine_node = Node(rng.choice(("add", "mul")), (src_a, donor_out))
                else:
                    combine_node = Node("concat", (src_a, donor_out), {"axis": len(sa) - 1})
                nodes, outputs = _insert(parent_a.nodes, parent_a.outputs, edge,
                                         lambda s, base: imported + [combine_node])
            nodes, outputs = _prune(list(nodes), list(outputs))
            scale = rng.choice((parent_a.inherit_scale, parent_b.inherit_scale))
            if evolve_inheritance:
                scale = _mutate_inherit(rng, scale)
            child_rule = parent_a.rule
            if parent_a.rule is not None and parent_b.rule is not None:
                if rng.random() < .5:
                    crossed = crossover_rule(rng, parent_a.rule, parent_b.rule)
                    child_rule = crossed[0] if crossed is not None else rng.choice((parent_a.rule, parent_b.rule))
                else:
                    child_rule = rng.choice((parent_a.rule, parent_b.rule))
            elif parent_b.rule is not None and rng.random() < .5:
                child_rule = parent_b.rule
            child_weights = (blend_op_weights(rng, parent_a.op_weights, parent_b.op_weights, policy_keys)
                             if evolve_policy and policy_keys else parent_a.op_weights)
            child = resolve(Graph(list(parent_a.input_shapes), nodes, outputs,
                                  {**parent_a.params, **extra_params},
                                  {**parent_a.bodies, **extra_bodies},
                                  inherit_scale=scale, rule=child_rule, op_weights=child_weights))
        except (IndexError, ValueError):
            continue
        if _validate(child, target, max_nodes=max_nodes, max_parameters=max_parameters,
                     max_scan_steps=max_scan_steps, max_elements=max_elements,
                     originals=originals, validator=validator):
            return child, f"crossover_{mode}"
    return None


def mutate_rule(rng: random.Random, rule: Graph, *, max_nodes: int = 36,
                max_parameters: int = 0, tries: int = 60, op_tries: int = 5,
                weights: dict[str, float] | None = None,
                evolve_policy: bool = False,
                forbid_grad: bool = False) -> tuple[Graph, str] | None:
    """Mutate a learning-rule Graph (including variable state count K in 0..4), verified by rollout_check."""
    from substrate.rules import rollout_check
    from substrate.training import _rule_input_flags

    def _valid_rule(cand: Graph) -> bool:
        if forbid_grad and _rule_input_flags(cand)["use_grad"]:
            return False
        return rollout_check(cand)

    pkeys = policy_names(rule_mode=True) if evolve_policy else None
    effective_weights = weights if weights is not None else (rule.op_weights if evolve_policy else None)
    choices: list = list(RULE_OPERATORS) + ["add_rule_state", "drop_rule_state"]
    op_w = ([max(effective_weights.get(op if isinstance(op, str) else op.__name__, 1.0), 1e-6)
             for op in choices] if effective_weights else None)
    originals = {repr(encode(rule))}
    target = check(rule)
    shapes = trace_shapes(rule)
    for _ in range(tries):
        operator = rng.choices(choices, weights=op_w, k=1)[0] if op_w else rng.choice(choices)
        if operator in ("add_rule_state", "drop_rule_state"):
            for _ in range(op_tries):
                try:
                    child = add_rule_state(rng, rule) if operator == "add_rule_state" else drop_rule_state(rng, rule)
                except (IndexError, ValueError):
                    continue
                if child is None:
                    break
                if evolve_policy and pkeys:
                    child = Graph(child.input_shapes, child.nodes, child.outputs, child.params, child.bodies,
                                  inherit_scale=child.inherit_scale, rule=child.rule,
                                  op_weights=evolve_op_weights(rng, rule.op_weights, pkeys))
                if _validate(child, None, max_nodes=max_nodes, max_parameters=max_parameters,
                             max_scan_steps=0, max_elements=64, originals=originals,
                             validator=_valid_rule):
                    return child, operator
            continue
        for _ in range(op_tries):
            try:
                result = operator(rng, rule, shapes)
                if len(result) == 4:
                    nodes, outputs, bodies, params = result
                else:
                    nodes, outputs, bodies = result
                    params = dict(rule.params)
                nodes, outputs = _prune(list(nodes), list(outputs))
                child_w = (evolve_op_weights(rng, rule.op_weights, pkeys)
                           if evolve_policy and pkeys else rule.op_weights)
                child = resolve(Graph(list(rule.input_shapes), nodes, outputs, dict(params), dict(bodies),
                                      op_weights=child_w))
            except (IndexError, ValueError):
                continue
            if _validate(child, target, max_nodes=max_nodes, max_parameters=max_parameters,
                         max_scan_steps=0, max_elements=64, originals=originals,
                         validator=_valid_rule):
                return child, operator.__name__
    return None


def crossover_rule(rng: random.Random, rule_a: Graph, rule_b: Graph, *, max_nodes: int = 36,
                   max_parameters: int = 0, tries: int = 40,
                   evolve_policy: bool = False) -> tuple[Graph, str] | None:
    """Recombine two learning-rule Graphs using structural crossover, verified by rollout_check."""
    from substrate.rules import rollout_check
    pkeys = policy_names(rule_mode=True) if evolve_policy else None
    return crossover(rng, rule_a, rule_b, max_nodes=max_nodes, max_parameters=max_parameters,
                     max_scan_steps=0, max_elements=64, tries=tries,
                     evolve_policy=evolve_policy, policy_keys=pkeys, validator=rollout_check)


def resize_state(rng: random.Random, graph: Graph, state_io: tuple[int, int], *,
                 low: int = 1, high: int = 32) -> Graph | None:
    """Mutate the persistent memory state width `D` of a multi-turn cell `(..., (D,)) -> (..., (D,))`."""
    s_in, s_out = state_io
    cur_sh = graph.input_shapes[s_in]
    if len(cur_sh) != 1:
        return None
    d_old = cur_sh[0]
    d_new = _sample_width(rng, d_old, low=low, high=high)
    if d_new == d_old:
        return None
    new_in_shapes = list(graph.input_shapes)
    new_in_shapes[s_in] = (d_new,)
    nodes = list(graph.nodes)
    outputs = list(graph.outputs)
    out_idx = outputs[s_out]
    if nodes[out_idx].op == "linear":
        attrs = dict(nodes[out_idx].attrs)
        attrs["width"] = d_new
        nodes[out_idx] = Node("linear", nodes[out_idx].inputs, attrs)
    else:
        nodes.append(_linear(graph, out_idx, d_new))
        outputs[s_out] = len(nodes) - 1
    nodes, outputs = _prune(nodes, outputs)
    try:
        child = resolve(Graph(new_in_shapes, nodes, outputs, dict(graph.params), dict(graph.bodies),
                              inherit_scale=graph.inherit_scale, rule=graph.rule,
                              op_weights=dict(graph.op_weights) if graph.op_weights else None))
    except (IndexError, ValueError):
        return None
    checked = check(child)
    if checked[s_out] != (d_new,):
        return None
    return child


def mutate(rng: random.Random, graph: Graph, *, max_nodes: int = 64, max_parameters: int = 20000,
           max_scan_steps: int = 32, max_elements: int = 8192, tries: int = 60,
           op_tries: int = 5, weights: dict[str, float] | None = None,
           evolve_inheritance: bool = False, evolve_rule: bool = False,
           allow_compound: bool = False, evolve_policy: bool = False,
           body_library: list[Body] | None = None,
           state_io: tuple[int, int] | None = None,
           validator=None) -> tuple[Graph, str] | None:
    """One valid structural change, or None if no proposal succeeded. The parent is untouched.

    By default (`allow_compound=False`), only pure atomic operators are enabled — no
    multi-op `neighbourhood` or `bilinear` macros. Each drawn operator gets up to `op_tries`
    attempts before another operator is drawn.
    """
    shapes, target, originals = trace_shapes(graph), check(graph), {repr(encode(graph))}
    has_state = state_io is not None
    choices = operator_pool(allow_compound=allow_compound,
                            evolve_rule=evolve_rule and graph.rule is not None,
                            has_state=has_state)
    pkeys = (policy_names(allow_compound=allow_compound,
                          evolve_rule=evolve_rule and graph.rule is not None,
                          has_state=has_state)
             if evolve_policy else None)
    effective_weights = weights if weights is not None else (graph.op_weights if evolve_policy else None)
    op_weights = ([max(effective_weights.get(op if isinstance(op, str) else op.__name__, 1.0), 1e-6)
                   for op in choices] if effective_weights else None)
    for _ in range(tries):
        operator = rng.choices(choices, weights=op_weights, k=1)[0] if op_weights else rng.choice(choices)
        if operator == "mutate_rule":
            res = mutate_rule(rng, graph.rule, evolve_policy=evolve_policy)
            if res is not None:
                child_w = (evolve_op_weights(rng, graph.op_weights, pkeys)
                           if evolve_policy and pkeys else graph.op_weights)
                child = Graph(list(graph.input_shapes), list(graph.nodes), list(graph.outputs),
                              dict(graph.params), dict(graph.bodies),
                              inherit_scale=graph.inherit_scale, rule=res[0], op_weights=child_w)
                if repr(encode(child)) not in originals:
                    return child, "mutate_rule"
            continue
        if operator == "resize_state" and state_io is not None:
            for _ in range(op_tries):
                child = resize_state(rng, graph, state_io)
                if child is None:
                    continue
                if evolve_policy and pkeys:
                    child = Graph(child.input_shapes, child.nodes, child.outputs, child.params, child.bodies,
                                  inherit_scale=child.inherit_scale, rule=child.rule,
                                  op_weights=evolve_op_weights(rng, graph.op_weights, pkeys))
                exp_target = list(target)
                exp_target[state_io[1]] = child.input_shapes[state_io[0]]
                if _validate(child, exp_target, max_nodes=max_nodes, max_parameters=max_parameters,
                             max_scan_steps=max_scan_steps, max_elements=max_elements,
                             originals=originals, validator=validator):
                    return child, "resize_state"
            continue
        for _ in range(op_tries):
            try:
                if operator is insert_call and body_library:
                    result = insert_call(rng, graph, shapes, library=body_library)
                else:
                    result = operator(rng, graph, shapes)
                if len(result) == 4:
                    nodes, outputs, bodies, params = result
                else:
                    nodes, outputs, bodies = result
                    params = dict(graph.params)
                nodes, outputs = _prune(list(nodes), list(outputs))
                scale = _mutate_inherit(rng, graph.inherit_scale) if evolve_inheritance else graph.inherit_scale
                child_w = (evolve_op_weights(rng, graph.op_weights, pkeys)
                           if evolve_policy and pkeys else graph.op_weights)
                child = resolve(Graph(list(graph.input_shapes), nodes, outputs, dict(params), dict(bodies),
                                      inherit_scale=scale, rule=graph.rule, op_weights=child_w))
            except (IndexError, ValueError):
                # An empty choice or a graph that cannot execute: retry this operator.
                continue
            if _validate(child, target, max_nodes=max_nodes, max_parameters=max_parameters,
                         max_scan_steps=max_scan_steps, max_elements=max_elements,
                         originals=originals, validator=validator):
                return child, operator.__name__
    return None
