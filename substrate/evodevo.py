"""Milestone 6-2: Evo-Devo — Within-Lifetime Structural Development & Continual Learning.

Separates three timescales inside the exact same 28-primitive tensor-graph IR:
  1. Evolution (across lifetimes, pure Darwinian at birth): evolves a compact birth
     seed `Graph`, a fast weight-learning rule `Graph.rule`, and a developmental
     growth controller `Graph.dev_rule` (0 parameters, 7 local telemetry inputs ->
     `(grow_score, op_logit)` per candidate edge).
  2. Development (within one continual lifetime, slow): at checkpoints during life,
     `Graph.dev_rule` reads local lifetime signals `(progress, loss_cur, loss_delta,
     act_rms, grad_rms, edge_depth, node_util)` and decides *when*, *where*, and
     *which* strictly function-preserving structural growth op to apply (`y_after == y_before`
     to `< 1e-6`, preserving 100% of learned weights and optimizer state!).
  3. Learning (within one lifetime, fast): updates synaptic weights continuously via
     `Graph.rule` across staged environmental transitions without resetting weights.

Run benchmarks or pure-atomic Evo-Devo confirmation:
  .venv/bin/python -m substrate.evodevo --bench continual_grounded_rel
  .venv/bin/python -m substrate.evodevo --task continual_natural_vlm --seeds 0 1 2 --candidates 400 --output runs/evodevo.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from substrate.graph import (
    DEV_RULE_INPUTS, RULE_BASE_INPUTS_EXT, Body, Builder, Graph, Node, Param,
    _body_arity, _check_dev_motif, check, check_dev_rule, compile_graph,
    compile_graph_with_local_stats, decode, dev_rule_shapes, encode, forward,
    init_params, resolve, rule_shapes, trace_shapes,
)
from substrate.mutation import (
    ATOMIC_OPERATORS, RULE_OPERATORS, _edges, _fresh, _insert, _prune, _source,
    _validate, blend_op_weights, crossover, default_op_weights, evolve_op_weights,
    mutate, policy_names,
)
from substrate.natural_world import (
    CHAR_VOCAB_SIZE, MAX_TEXT_LEN, N_PATCHES, PATCH_DIM, ViTVLM,
    _make_natural_partner_split, _make_natural_split,
)
from substrate.rules import adam_rule, hebbian_start_rule, sgd_rule, spsa_perturbation_rule
from substrate.search import (
    _alps_layer, _archive_key, _merge_finalists, _node_band, _pick_parent,
    _refresh_novelty, _rule_sig, _select_distinct_topologies, _topo_sig,
    behavior_hash, generic_descriptor, start, struct_bucket,
)
from substrate.training import (
    _flatten_local_stats, _per_tensor_rms, _rule_input_flags, accuracy, bounded_loss, example_losses,
)
from substrate.world import (
    HELD_OUT_COMBOS, N_COLORS, N_OBJECTS, OBJECT_FEAT_DIM, REL_UTT_LEN, REL_VOCAB_SIZE,
    TOK_LEFT, TOK_PAD, TOK_PICK, TOK_RIGHT, TRAIN_COMBOS_DISJOINT, VALID_COMBOS,
    _encode_object, _make_grounded_rel_split, _sample_latin_scene,
)
from substrate.grounded import MultimodalTransformer


# =============================================================================
# Developmental Rule Starters, Witness & Validation
# =============================================================================


def start_dev_rule() -> Graph:
    """Minimal silent developmental controller at birth (`grow=-0.1, op=0.0, consolidate=-2.0`).

    Zero researcher-supplied growth or consolidation triggers and zero dead `mul(x, 0.0)`
    absorbers: stays 100% silent at birth (`growths = 0`), yet a single atomic mutation
    can wake growth, select an operator, or wire any of the 7 local telemetry inputs.
    """
    in_sh, _ = dev_rule_shapes()
    b = Builder(*in_sh)
    g0 = b.add("reshape", b.const(-0.1), shape=[1])
    o0 = b.add("reshape", b.const(0.0), shape=[1])
    c0 = b.add("reshape", b.const(-2.0), shape=[1])
    return b.graph(g0, o0, c0)


def plateau_dev_rule() -> Graph:
    """Hand-built 28-primitive developmental witness (expressiveness check; NEVER given to search).

    Triggers growth when `loss_cur > 0.35` and `loss_delta > -0.05` (loss spike or plateau)
    while `node_util < 0.85`, targeting the highest-`grad_rms` edge, choosing `residual_shift`
    on early stems vs `residual_couple` on deeper edges, and closing the critical period
    (`consolidate_logit = 6.0 * (progress - 0.38)`) once Stage 2 begins so pre-existing
    Stage-1 circuits resist catastrophic forgetting while newly grown branches train freely.
    """
    in_sh, _ = dev_rule_shapes()
    b = Builder(*in_sh)
    progress = b.input(0)
    loss_cur = b.input(1)
    loss_delta = b.input(2)
    grad_rms = b.input(4)
    edge_depth = b.input(5)
    node_util = b.input(6)

    need = b.add("sub", loss_cur, b.const(0.35))
    plat = b.add("mul", b.add("add", loss_delta, b.const(0.05)), b.const(0.5))
    g_pref = b.add("mul", grad_rms, b.const(0.1))
    cap_pen = b.add("mul", b.add("relu", b.add("sub", node_util, b.const(0.85))), b.const(2.0))
    grow_score = b.add("sub", b.add("add", b.add("add", need, plat), g_pref), cap_pen)
    op_logit = b.add("mul", b.add("sub", edge_depth, b.const(0.25)), b.const(2.0))
    cons_logit = b.add("mul", b.add("sub", progress, b.const(0.38)), b.const(6.0))
    return b.graph(grow_score, op_logit, cons_logit)


def dev_rule_check(rule: Graph) -> bool:
    """Fast finite-output validation for mutated `Graph.dev_rule` candidates."""
    try:
        check_dev_rule(rule)
        if rule.complexity()["parameters"] != 0:
            return False
        run = compile_graph(rule)
        xs = [torch.tensor([[0.5], [1.2], [0.1], [0.8]], dtype=torch.float32) for _ in range(DEV_RULE_INPUTS)]
        with torch.no_grad():
            outs = run({}, xs, torch.Generator().manual_seed(0))
        return all(torch.isfinite(o).all() for o in outs)
    except (ValueError, RuntimeError, IndexError, KeyError, TypeError):
        return False


def mutate_dev_rule(rng: random.Random, dev_rule: Graph, *, max_nodes: int = 28,
                    tries: int = 50, op_tries: int = 4) -> tuple[Graph, str] | None:
    """Mutate a parameter-free `Graph.dev_rule` using the exact same generic `RULE_OPERATORS`."""
    originals = {repr(encode(dev_rule))}
    target = check(dev_rule)
    shapes = trace_shapes(dev_rule)
    for _ in range(tries):
        operator = rng.choice(RULE_OPERATORS)
        for _ in range(op_tries):
            try:
                result = operator(rng, dev_rule, shapes)
                if len(result) == 4:
                    nodes, outputs, bodies, params = result
                else:
                    nodes, outputs, bodies = result
                    params = dict(dev_rule.params)
                nodes, outputs = _prune(list(nodes), list(outputs))
                child = resolve(Graph(list(dev_rule.input_shapes), nodes, outputs, dict(params), dict(bodies)))
            except (IndexError, ValueError):
                continue
            if _validate(child, target, max_nodes=max_nodes, max_parameters=0,
                         max_scan_steps=0, max_elements=64, originals=originals,
                         validator=dev_rule_check):
                return child, operator.__name__
    return None


def crossover_dev_rule(rng: random.Random, a: Graph, b: Graph, *, max_nodes: int = 28) -> Graph | None:
    res = crossover(rng, a, b, max_nodes=max_nodes, max_parameters=0, max_scan_steps=0,
                    max_elements=64, tries=30, validator=dev_rule_check)
    return res[0] if res is not None else None


# =============================================================================
# Strictly Function-Preserving Mid-Lifetime Growth Operators (< 1e-6 identity!)
# =============================================================================


def _candidate_growth_edges(graph: Graph, shapes: list[tuple[int, ...]]) -> list[tuple[int | None, int]]:
    """All edges whose source carries a multi-channel representation (`len(shape) >= 1` and `shape[-1] >= 2`)."""
    out = []
    for edge in _edges(graph.nodes, graph.outputs):
        src = _source(graph.nodes, graph.outputs, edge)
        if src < len(shapes) and len(shapes[src]) >= 1 and shapes[src][-1] >= 2:
            out.append(edge)
    return out


ATOMIC_DEV_OPS = (
    "atomic_linear",
    "atomic_unary",
    "atomic_shift",
    "atomic_call_reuse",
    "atomic_gate_branch",
    "atomic_widen",
    "atomic_proto_branch",
    "atomic_couple",
)

_LEGACY_OP_ALIAS = {
    "residual_mlp": "atomic_linear",
    "residual_shift": "atomic_shift",
    "residual_couple": "atomic_couple",
}


def _choose_op_kind(op_logit: float) -> str:
    """Map scalar `op_logit` continuously onto 8 function-preserving atomic developmental edits."""
    if op_logit < -1.05:
        return "atomic_linear"
    if op_logit < -0.70:
        return "atomic_unary"
    if op_logit < -0.35:
        return "atomic_shift"
    if op_logit < 0.0:
        return "atomic_call_reuse"
    if op_logit < 0.35:
        return "atomic_gate_branch"
    if op_logit < 0.70:
        return "atomic_widen"
    if op_logit < 1.05:
        return "atomic_proto_branch"
    return "atomic_couple"


def _build_preserved_params(new_graph: Graph, old_params: dict[str, torch.Tensor],
                            zero_init_names: set[str], generator: torch.Generator, *,
                            custom_inits: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Copy all surviving trained parameters verbatim; initialize newly grown params cleanly
    (forcing exact 0.0 on `zero_init_names` so `f_after(x) == f_before(x)` to < 1e-6!)."""
    fresh = init_params(new_graph, generator)
    out: dict[str, torch.Tensor] = {}
    for name, spec in new_graph.params.items():
        if custom_inits and name in custom_inits and tuple(custom_inits[name].shape) == tuple(spec.shape):
            out[name] = custom_inits[name].detach().to(dtype=fresh[name].dtype).clone().requires_grad_()
        elif name in old_params and tuple(old_params[name].shape) == tuple(spec.shape):
            out[name] = old_params[name].detach().clone().requires_grad_()
        elif name in zero_init_names:
            out[name] = torch.zeros(spec.shape, dtype=fresh[name].dtype, requires_grad=True)
        else:
            out[name] = fresh[name].detach().clone().requires_grad_()
    return out


def _try_atomic_widen(graph: Graph, params: dict[str, torch.Tensor],
                      preferred_src: int, generator: torch.Generator, *,
                      max_nodes: int, max_parameters: int, max_elements: int) -> tuple[Graph, dict[str, torch.Tensor]] | None:
    """True Layer-2 geometric morphology (Net2WiderNet): widen an internal `linear` layer
    `D -> D + delta` mid-lifetime while zero-padding outgoing consumer weights for bit-exact
    `0.00e+00` forward identity and 100% preservation of surviving trained weights!"""
    target_out = check(graph)
    w_counts: Counter = Counter(n.attrs.get("weight") for n in graph.nodes if n.op == "linear")
    for b in graph.bodies.values():
        w_counts.update(bn.attrs.get("weight") for bn in b.nodes if bn.op == "linear")

    # Candidate internal `linear` nodes (preferring `preferred_src` first, then other widenable layers).
    lin_ids = [i for i, n in enumerate(graph.nodes) if n.op == "linear"]
    if preferred_src in lin_ids:
        lin_ids = [preferred_src] + [i for i in lin_ids if i != preferred_src]

    for lid in lin_ids:
        if lid in graph.outputs:
            continue
        lnode = graph.nodes[lid]
        w_name = lnode.attrs["weight"]
        b_name = lnode.attrs.get("bias")
        if w_counts[w_name] != 1 or w_name not in params:
            continue
        consumers = [j for j, n in enumerate(graph.nodes) if lid in n.inputs]
        if not consumers:
            continue
        # Every consumer must be a non-shared `linear` node so zero-padding outgoing rows is exact!
        if any(graph.nodes[j].op != "linear" or w_counts[graph.nodes[j].attrs["weight"]] != 1
               or graph.nodes[j].attrs["weight"] not in params for j in consumers):
            continue
        d_old = int(lnode.attrs["width"])
        delta = max(2, min(8, d_old))
        d_new = min(64, d_old + delta)
        if d_new <= d_old:
            continue

        new_nodes = list(graph.nodes)
        new_attrs = dict(lnode.attrs)
        new_attrs["width"] = d_new
        new_nodes[lid] = Node("linear", lnode.inputs, new_attrs)
        try:
            cand = resolve(Graph(list(graph.input_shapes), new_nodes, list(graph.outputs),
                                 dict(graph.params), dict(graph.bodies),
                                 inherit_scale=graph.inherit_scale, rule=graph.rule,
                                 dev_rule=graph.dev_rule,
                                 op_weights=dict(graph.op_weights) if graph.op_weights else None))
            sz = cand.complexity()
            if (check(cand) != target_out or sz["nodes"] > max_nodes
                    or sz["parameters"] > max_parameters
                    or any(math.prod(s) > max_elements for s in trace_shapes(cand))):
                continue
            fresh = init_params(cand, generator)
            custom: dict[str, torch.Tensor] = {}
            # Producer linear: preserve [:d_old], fresh-init [d_old:] so gradients flow immediately!
            old_w = params[w_name].detach()
            new_w = fresh[w_name].detach().clone()
            new_w[:, :d_old] = old_w
            custom[w_name] = new_w
            if b_name and b_name in params and b_name in cand.params:
                new_b = torch.zeros(cand.params[b_name].shape, dtype=old_w.dtype)
                new_b[:d_old] = params[b_name].detach()
                custom[b_name] = new_b
            # Consumer linears: preserve [:d_old, :], EXACT 0.0 on [d_old:, :] -> 0.00e+00 identity!
            for j in consumers:
                cw = graph.nodes[j].attrs["weight"]
                old_cw = params[cw].detach()
                new_cw = torch.zeros(cand.params[cw].shape, dtype=old_cw.dtype)
                new_cw[:d_old, :] = old_cw
                custom[cw] = new_cw
            new_p = _build_preserved_params(cand, params, set(), generator, custom_inits=custom)
            return cand, new_p
        except (ValueError, IndexError, RuntimeError, KeyError):
            continue
    return None


def grow_at_edge(graph: Graph, params: dict[str, torch.Tensor],
                 edge: tuple[int | None, int], op_kind: str,
                 generator: torch.Generator, *,
                 max_nodes: int = 64, max_parameters: int = 20000,
                 max_elements: int = 8192,
                 edge_act: torch.Tensor | None = None) -> tuple[Graph, dict[str, torch.Tensor], str] | None:
    """Apply one strictly function-preserving ATOMIC structural growth edit at `edge` mid-lifetime.

    Eight pure-atomic developmental primitives (zero hardcoded MLP/attention macros; all verified
    bit-exact `< 1e-6` forward identity while retaining 100% of surviving trained weights):
      - `atomic_linear`      : `s + W s + b` (`W = 0, b = 0`)
      - `atomic_unary`       : `s + a * phi(s)` (`a = 0`, `phi in {tanh, relu}`)
      - `atomic_shift`       : `s + a * shift(s, axis=0, k=±1)` (`a = 0`)
      - `atomic_call_reuse`  : `s + a * call(body, s)` (duplicating an evolved `Body`, or `mean_keep(s)`, `a = 0`)
      - `atomic_gate_branch` : `s + tanh(W_g s + b_g) * (W_v s + b_v)` (`W_v = 0, b_v = 0`)
      - `atomic_widen`       : Net2WiderNet `D -> D + delta` on internal `linear` layer (`0.00e+00` identity!)
      - `atomic_proto_branch`: pure-28-primitive Hebbian prototype-gated residual branch (anchored to
                               local birth centroid `dg_proto*` with `plasticity = 0.0`, `W_v = 0`)
      - `atomic_couple`      : pure-bilinear cross-stream residual (`W_out = 0`, zero `tanh`)
    """
    shapes = trace_shapes(graph)
    target_out = check(graph)
    consumer, _ = edge
    src = _source(graph.nodes, graph.outputs, edge)
    sh = shapes[src]
    if not sh:
        return None
    D = sh[-1]
    position = len(graph.nodes) if consumer is None else consumer

    canonical = _LEGACY_OP_ALIAS.get(op_kind, op_kind)
    order = [canonical] + [k for k in ("atomic_proto_branch", "atomic_widen", "atomic_couple",
                                       "atomic_gate_branch", "atomic_shift", "atomic_call_reuse",
                                       "atomic_unary", "atomic_linear") if k != canonical]
    for kind in order:
        new_params_spec = dict(graph.params)
        zero_names: set[str] = set()
        custom_inits: dict[str, torch.Tensor] = {}
        try:
            if kind == "atomic_widen":
                widened = _try_atomic_widen(graph, params, src, generator,
                                            max_nodes=max_nodes, max_parameters=max_parameters,
                                            max_elements=max_elements)
                if widened is not None:
                    return widened[0], widened[1], "atomic_widen"
                continue

            if kind == "atomic_proto_branch":
                # Pure 28-primitive Hebbian prototype-gated self-routing residual branch:
                #   s + relu(cos_sim(s, c_proto) - b_thresh) * (W_v s + b_v)  with W_v = 0, b_v = 0!
                # `dg_proto*` is frozen to backprop (`plasticity = 0.0`) so later stages cannot
                # corrupt earlier regimes' unsupervised routing centroids!
                flat_dim = math.prod(sh)
                use_full = (len(sh) == 2 and flat_dim <= 256)
                c_dim = flat_dim if use_full else D
                p_name = _fresh(graph, "dg_proto")
                b_name = _fresh(graph, "dg_pth", set(graph.params) | {p_name})
                wv_name = _fresh(graph, "dg_v", set(graph.params) | {p_name, b_name})
                new_params_spec[p_name] = Param((c_dim,), std=0.0, mean=0.0)
                new_params_spec[b_name] = Param((1,), std=0.0, mean=0.5)
                zero_names.update({wv_name + ".w", wv_name + ".b"})

                # Initialize Hebbian centroid from actual current-stage activation if provided!
                if edge_act is not None and edge_act.numel() > 0:
                    ad = edge_act.detach()
                    if use_full:
                        mean_v = ad.reshape(ad.shape[0], -1).mean(dim=0)
                    else:
                        mean_v = ad.reshape(-1, D).mean(dim=0)
                    if mean_v.numel() == c_dim:
                        nrm = float(mean_v.norm().item())
                        c_init = (mean_v / max(nrm, 1e-6)) if nrm > 1e-6 else F.normalize(
                            torch.randn(c_dim, generator=generator), dim=0, eps=1e-6)
                    else:
                        c_init = F.normalize(torch.randn(c_dim, generator=generator), dim=0, eps=1e-6)
                else:
                    c_init = F.normalize(torch.randn(c_dim, generator=generator), dim=0, eps=1e-6)
                custom_inits[p_name] = c_init
                custom_inits[b_name] = torch.tensor([0.5], dtype=torch.float32)

                if use_full:
                    def build_proto_full(s, base, pn=p_name, bn=b_name, wv=wv_name, fd=c_dim, d=D):
                        return [
                            Node("reshape", (s,), {"shape": [fd]}),                      # base+0: (fd,)
                            Node("mul", (base, base)),                                   # base+1: s^2
                            Node("reduce", (base + 1,), {"kind": "sum", "axis": 0, "keep": True}),  # base+2
                            Node("const", (), {"value": 1e-6}),                          # base+3
                            Node("add", (base + 2, base + 3)),                           # base+4
                            Node("sqrt", (base + 4,)),                                   # base+5: ||s||
                            Node("div", (base, base + 5)),                               # base+6: s_hat
                            Node("param", (), {"name": pn}),                             # base+7: c_proto
                            Node("mul", (base + 6, base + 7)),                           # base+8
                            Node("reduce", (base + 8,), {"kind": "sum", "axis": 0, "keep": True}),  # base+9: cos_sim (1,)
                            Node("param", (), {"name": bn}),                             # base+10: b_thresh
                            Node("sub", (base + 9, base + 10)),                          # base+11
                            Node("relu", (base + 11,)),                                  # base+12: gate (1,)
                            Node("linear", (s,), {"weight": wv + ".w", "bias": wv + ".b", "width": d}),  # base+13
                            Node("mul", (base + 12, base + 13)),                         # base+14
                            Node("add", (s, base + 14)),                                 # base+15
                        ]
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_proto_full)
                else:
                    last_ax = len(sh) - 1
                    def build_proto_ch(s, base, pn=p_name, bn=b_name, wv=wv_name, ax=last_ax, d=D):
                        return [
                            Node("mul", (s, s)),                                         # base+0
                            Node("reduce", (base,), {"kind": "sum", "axis": ax, "keep": True}),  # base+1
                            Node("const", (), {"value": 1e-6}),                          # base+2
                            Node("add", (base + 1, base + 2)),                           # base+3
                            Node("sqrt", (base + 3,)),                                   # base+4
                            Node("div", (s, base + 4)),                                  # base+5: s_hat
                            Node("param", (), {"name": pn}),                             # base+6: c_proto (D,)
                            Node("mul", (base + 5, base + 6)),                           # base+7
                            Node("reduce", (base + 7,), {"kind": "sum", "axis": ax, "keep": True}),  # base+8: cos_sim
                            Node("param", (), {"name": bn}),                             # base+9: b_thresh
                            Node("sub", (base + 8, base + 9)),                           # base+10
                            Node("relu", (base + 10,)),                                  # base+11: gate
                            Node("linear", (s,), {"weight": wv + ".w", "bias": wv + ".b", "width": d}),  # base+12
                            Node("mul", (base + 11, base + 12)),                         # base+13
                            Node("add", (s, base + 13)),                                 # base+14
                        ]
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_proto_ch)

            elif kind == "atomic_linear":
                w_name = _fresh(graph, "dg_l")
                zero_names.update({w_name + ".w", w_name + ".b"})

                def build_lin(s, base, wn=w_name, d=D):
                    return [
                        Node("linear", (s,), {"weight": wn + ".w", "bias": wn + ".b", "width": d}),
                        Node("add", (s, base)),
                    ]
                nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_lin)

            elif kind == "atomic_gate_branch":
                # Context-gated zero-init developmental branch (0.00e+00 identity, zero task IDs!):
                #   s + tanh(W_g s + b_g) * (W_v s + b_v)  with W_v = 0, b_v = 0!
                wg_name = _fresh(graph, "dg_g")
                wv_name = _fresh(graph, "dg_v", set(graph.params) | {wg_name + ".w", wg_name + ".b"})
                zero_names.update({wv_name + ".w", wv_name + ".b"})

                def build_gb(s, base, wg=wg_name, wv=wv_name, d=D):
                    return [
                        Node("linear", (s,), {"weight": wg + ".w", "bias": wg + ".b", "width": d}),
                        Node("tanh", (base,)),
                        Node("linear", (s,), {"weight": wv + ".w", "bias": wv + ".b", "width": d}),
                        Node("mul", (base + 1, base + 2)),
                        Node("add", (s, base + 3)),
                    ]
                nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_gb)

            elif kind == "atomic_unary":
                u_op = "tanh" if (len(graph.nodes) % 2 == 0) else "relu"
                a_name = _fresh(graph, "dg_u")
                new_params_spec[a_name] = Param((1,), std=0.0, mean=0.0)
                zero_names.add(a_name)

                def build_un(s, base, uo=u_op, an=a_name):
                    return [
                        Node(uo, (s,)),
                        Node("param", (), {"name": an}),
                        Node("mul", (base, base + 1)),
                        Node("add", (s, base + 2)),
                    ]
                nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_un)

            elif kind == "atomic_shift":
                if len(sh) < 2 or sh[0] < 2:
                    continue
                k_dir = -1 if (len(graph.nodes) % 2 == 0) else 1
                a_name = _fresh(graph, "dg_s")
                new_params_spec[a_name] = Param((1,), std=0.0, mean=0.0)
                zero_names.add(a_name)

                def build_shift(s, base, kd=k_dir, an=a_name):
                    return [
                        Node("shift", (s,), {"axis": 0, "k": kd}),
                        Node("param", (), {"name": an}),
                        Node("mul", (base, base + 1)),
                        Node("add", (s, base + 2)),
                    ]
                nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_shift)

            elif kind == "atomic_call_reuse":
                # Reuse an existing 1-arg evolved `Body` if shape-compatible; else residual self-pool.
                a_name = _fresh(graph, "dg_c")
                new_params_spec[a_name] = Param((1,), std=0.0, mean=0.0)
                zero_names.add(a_name)
                reused_key = None
                for bk, body in graph.bodies.items():
                    in_idxs = {bn.attrs["index"] for bn in body.nodes if bn.op == "input"}
                    if in_idxs == {0}:
                        try:
                            probe_g = resolve(Graph(list(graph.input_shapes),
                                                    *_insert(graph.nodes, graph.outputs, edge,
                                                             lambda s, base, bkey=bk, an=a_name: [
                                                                 Node("call", (s,), {"body": bkey}),
                                                                 Node("param", (), {"name": an}),
                                                                 Node("mul", (base, base + 1)),
                                                                 Node("add", (s, base + 2)),
                                                             ]),
                                                    new_params_spec, dict(graph.bodies)))
                            if check(probe_g) == target_out:
                                reused_key = bk
                                break
                        except (ValueError, IndexError, KeyError):
                            continue
                if reused_key is not None:
                    def build_call(s, base, bkey=reused_key, an=a_name):
                        return [
                            Node("call", (s,), {"body": bkey}),
                            Node("param", (), {"name": an}),
                            Node("mul", (base, base + 1)),
                            Node("add", (s, base + 2)),
                        ]
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_call)
                else:
                    def build_pool(s, base, an=a_name):
                        return [
                            Node("reduce", (s,), {"kind": "mean", "axis": 0, "keep": True}),
                            Node("param", (), {"name": an}),
                            Node("mul", (base, base + 1)),
                            Node("add", (s, base + 2)),
                        ]
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_pool)

            else:  # atomic_couple (pure bilinear cross-stream residual, ZERO tanh & ZERO missing-input bias!)
                present_in = {n.attrs["index"] for n in graph.nodes[:position] if n.op == "input"}
                missing_in = [idx for idx in range(len(graph.input_shapes)) if idx not in present_in]
                cand_pool: list[tuple[str, int, tuple[int, ...]]] = [
                    ("missing", idx, graph.input_shapes[idx]) for idx in missing_in
                ]
                for i in range(position):
                    if i != src and len(shapes[i]) in (1, 2):
                        cand_pool.append(("node", i, shapes[i]))
                if not cand_pool:
                    continue
                pick_idx = int(torch.randint(len(cand_pool), (1,), generator=generator).item())
                other_kind, other_ref, other_sh = cand_pool[pick_idx]

                wk_name = _fresh(graph, "dg_k")
                wo_name = _fresh(graph, "dg_o", set(graph.params) | {wk_name + ".w", wk_name + ".b"})
                zero_names.update({wo_name + ".w", wo_name + ".b"})

                if len(sh) == 2 and len(other_sh) == 2:
                    L_o = other_sh[0]
                    if sh[0] * L_o > max_elements:
                        continue
                    def build_mm(s, base, ok=other_kind, oref=other_ref, wk=wk_name, wo=wo_name, d=D):
                        out = []
                        def emit(n):
                            out.append(n); return base + len(out) - 1
                        oid = emit(Node("input", (), {"index": oref})) if ok == "missing" else oref
                        kp = emit(Node("linear", (oid,), {"weight": wk + ".w", "bias": wk + ".b", "width": d}))
                        kt = emit(Node("permute", (kp,), {"perm": [1, 0]}))
                        mm = emit(Node("matmul", (s, kt)))
                        proj = emit(Node("linear", (mm,), {"weight": wo + ".w", "bias": wo + ".b", "width": d}))
                        emit(Node("add", (s, proj)))
                        return out
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_mm)
                else:
                    def build_gate(s, base, ok=other_kind, oref=other_ref, osh=other_sh, wk=wk_name, wo=wo_name, d=D):
                        out = []
                        def emit(n):
                            out.append(n); return base + len(out) - 1
                        oid = emit(Node("input", (), {"index": oref})) if ok == "missing" else oref
                        cur = oid
                        for _ in range(len(osh) - 1):
                            cur = emit(Node("reduce", (cur,), {"kind": "mean", "axis": 0}))
                        kp = emit(Node("linear", (cur,), {"weight": wk + ".w", "bias": wk + ".b", "width": d}))
                        gated = emit(Node("mul", (s, kp)))
                        proj = emit(Node("linear", (gated,), {"weight": wo + ".w", "bias": wo + ".b", "width": d}))
                        emit(Node("add", (s, proj)))
                        return out
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_gate)

            nodes, outputs = _prune(list(nodes), list(outputs))
            cand = resolve(Graph(list(graph.input_shapes), nodes, outputs, new_params_spec,
                                 dict(graph.bodies), inherit_scale=graph.inherit_scale,
                                 rule=graph.rule, dev_rule=graph.dev_rule,
                                 op_weights=dict(graph.op_weights) if graph.op_weights else None))
            sz = cand.complexity()
            if (check(cand) != target_out or sz["nodes"] > max_nodes
                    or sz["parameters"] > max_parameters
                    or any(math.prod(s) > max_elements for s in trace_shapes(cand))):
                continue
            new_p = _build_preserved_params(cand, params, zero_names, generator, custom_inits=custom_inits)
            return cand, new_p, kind
        except (ValueError, IndexError, RuntimeError, KeyError):
            continue
    return None


# =============================================================================
# Ribosome-in-DNA: Genome-Encoded Developmental Motif Blueprints (`Graph.dev_motifs`)
# =============================================================================


def start_dev_motifs(*, proto_route: bool = False) -> dict[str, Body]:
    """Minimal 'maternal ribosome' encoded directly inside DNA (`Graph.dev_motifs`).

    Zero hand-crafted MLPs, attention blocks, or task templates:
      - `dm0` (1-arg shared self-transform): `input(0) -> linear(8) -> tanh`
      - `dm1` (2-arg shared cross-stream coupler): `input(0) * linear(reduce(input(1), mean), 1)`
      - `dmp0` (optional when `proto_route=True`; 1-arg regime-isolated specialist):
        any motif key starting with `dmp` is expressed with the stationary unit-gain
        `dg_proto_gate`, while `dm*` remain shared (un-gated) so Stage-1 sensory organs
        stay open across future stages while `Graph.dev_rule` freely chooses shared vs specialist!
    """
    dm0 = Body([
        Node("input", (), {"index": 0}),
        Node("linear", (0,), {"weight": "m0.w", "bias": "m0.b", "width": 8}),
        Node("tanh", (1,)),
    ], 2)
    dm1 = Body([
        Node("input", (), {"index": 0}),
        Node("input", (), {"index": 1}),
        Node("reduce", (1,), {"kind": "mean", "axis": 0}),
        Node("linear", (2,), {"weight": "m1.w", "bias": "m1.b", "width": 1}),
        Node("mul", (0, 3)),
    ], 4)
    motifs = {"dm0": dm0, "dm1": dm1}
    if proto_route:
        motifs["dmp0"] = Body([
            Node("input", (), {"index": 0}),
            Node("linear", (0,), {"weight": "mp0.w", "bias": "mp0.b", "width": 8}),
            Node("tanh", (1,)),
        ], 2)
    return motifs


def _motif_sanity_check(body: Body) -> bool:
    """Fast structural & execution smoke test for a mutated developmental motif `Body`."""
    try:
        _check_dev_motif(body)
        if len(body.nodes) > 14:
            return False
        arity = max(1, _body_arity(body))
        # Test instantiating on a tiny dummy 2-stream graph to confirm shapes & finiteness!
        b_nodes = [Node("input", (), {"index": 0}), Node("input", (), {"index": 1})]
        call_ins = (0,) if arity == 1 else (0, 1)
        b_nodes.append(Node("call", call_ins, {"body": "probe"}))
        g_probe = resolve(Graph([(4, 6), (6, 8)], b_nodes, [2], {}, {"probe": body}))
        gen = torch.Generator().manual_seed(0)
        xs = [torch.randn(2, 4, 6, generator=gen), torch.randn(2, 6, 8, generator=gen)]
        with torch.no_grad():
            out = forward(g_probe, init_params(g_probe, gen), xs, gen)[0]
        return bool(torch.isfinite(out).all()) and math.prod(out.shape[1:]) <= 2048
    except (ValueError, RuntimeError, IndexError, KeyError, TypeError):
        return False


def mutate_dev_motif(rng: random.Random, graph: Graph, *, max_motifs: int = 4) -> tuple[dict[str, Body], str] | None:
    """Pure-atomic evolution of genome-encoded developmental motifs (`Graph.dev_motifs`).

    Can mutate an existing motif (insert unary/linear/shift/reduce/matmul/permute/combine/delete/change),
    duplicate a motif (up to `max_motifs`), drop a motif (if `len > 1`), or **harvest an evolved
    `Body` from `graph.bodies` directly into `graph.dev_motifs`**!
    """
    motifs = dict(graph.dev_motifs) if graph.dev_motifs else start_dev_motifs()
    keys = sorted(motifs.keys())
    roll = rng.random()

    # 1. Harvest an evolved `Body` from `graph.bodies` into developmental DNA!
    if roll < 0.12 and len(motifs) < max_motifs and graph.bodies:
        harvestable = []
        for bk, body in graph.bodies.items():
            try:
                _check_dev_motif(body)
                if 1 <= _body_arity(body) <= 2 and len(body.nodes) <= 12 and _motif_sanity_check(body):
                    harvestable.append(body)
            except ValueError:
                continue
        if harvestable:
            nk = f"dm{len(motifs)}"
            while nk in motifs:
                nk += "_"
            motifs[nk] = rng.choice(harvestable)
            return motifs, "harvest_dev_motif"

    # 2. Drop a motif if we have more than 1
    if roll < 0.20 and len(motifs) > 1:
        drop_k = rng.choice(keys)
        del motifs[drop_k]
        return motifs, "drop_dev_motif"

    # 3. Duplicate & mutate a motif (gene duplication!)
    dup_mode = (roll < 0.30 and len(motifs) < max_motifs)
    target_k = rng.choice(keys)
    base_body = motifs[target_k]

    for _ in range(30):
        nodes = [Node(n.op, tuple(n.inputs), dict(n.attrs)) for n in base_body.nodes]
        out_idx = int(base_body.output)
        arity = max(1, _body_arity(base_body))
        op_choice = rng.choice((
            "insert_unary", "insert_linear", "insert_shift", "insert_reduce",
            "insert_matmul", "combine", "change", "delete",
        ))
        try:
            used_w = {n.attrs.get("weight", "").rsplit(".", 1)[0] for n in nodes if n.op == "linear"}
            fresh_w = f"mw{len(used_w)}"
            while fresh_w in used_w:
                fresh_w += "x"

            if op_choice == "insert_unary":
                src = rng.randrange(len(nodes))
                uop = rng.choice(("relu", "tanh", "sin", "abs", "exp"))
                nid = len(nodes)
                nodes.append(Node(uop, (src,)))
                if src == out_idx or rng.random() < 0.6:
                    out_idx = nid

            elif op_choice == "insert_linear":
                src = rng.randrange(len(nodes))
                w = rng.choice((1, 4, 6, 8, 12, 16))
                nid = len(nodes)
                nodes.append(Node("linear", (src,), {"weight": fresh_w + ".w", "bias": fresh_w + ".b", "width": w}))
                if src == out_idx or rng.random() < 0.6:
                    out_idx = nid

            elif op_choice == "insert_shift":
                src = rng.randrange(len(nodes))
                nid = len(nodes)
                nodes.append(Node("shift", (src,), {"axis": 0, "k": rng.choice((-1, 1))}))
                if src == out_idx or rng.random() < 0.6:
                    out_idx = nid

            elif op_choice == "insert_reduce":
                src = rng.randrange(len(nodes))
                nid = len(nodes)
                nodes.append(Node("reduce", (src,), {"kind": rng.choice(("mean", "max", "sum")),
                                                     "axis": 0, "keep": rng.choice((True, False))}))
                if src == out_idx or rng.random() < 0.5:
                    out_idx = nid

            elif op_choice == "insert_matmul" and len(nodes) >= 2:
                a_i = rng.randrange(len(nodes))
                b_i = rng.randrange(len(nodes))
                p_id = len(nodes)
                # Project b_i -> permute -> matmul(a_i, permute(b_i)) or direct matmul
                if rng.random() < 0.5:
                    nodes.append(Node("permute", (b_i,), {"perm": [1, 0]}))
                    mm_id = len(nodes)
                    nodes.append(Node("matmul", (a_i, p_id)))
                else:
                    mm_id = len(nodes)
                    nodes.append(Node("matmul", (a_i, b_i)))
                out_idx = mm_id

            elif op_choice == "combine" and len(nodes) >= 2:
                a_i = rng.randrange(len(nodes))
                b_i = rng.randrange(len(nodes))
                nid = len(nodes)
                nodes.append(Node(rng.choice(("add", "sub", "mul")), (a_i, b_i)))
                out_idx = nid

            elif op_choice == "change":
                editable = [i for i, n in enumerate(nodes)
                            if n.op in ("linear", "shift", "reduce", "relu", "tanh", "sin", "abs", "exp", "add", "sub", "mul")]
                if not editable:
                    continue
                ti = rng.choice(editable)
                tn = nodes[ti]
                na = dict(tn.attrs)
                nop = tn.op
                if nop == "linear":
                    na["width"] = rng.choice((1, 4, 6, 8, 12, 16, 24))
                elif nop == "shift":
                    na["k"] = -int(na.get("k", 1))
                elif nop == "reduce":
                    na["kind"] = rng.choice(("mean", "max", "sum"))
                elif nop in ("relu", "tanh", "sin", "abs", "exp"):
                    nop = rng.choice(("relu", "tanh", "sin", "abs", "exp"))
                else:
                    nop = rng.choice(("add", "sub", "mul"))
                nodes[ti] = Node(nop, tn.inputs, na)

            elif op_choice == "delete" and len(nodes) > 3:
                # Re-point output to an earlier non-input ancestor to prune cleanly.
                cands = [i for i in range(len(nodes)) if i != out_idx and nodes[i].op != "input"]
                if not cands:
                    continue
                out_idx = rng.choice(cands)

            # Prune unreachable nodes inside the motif cleanly.
            keep, stack = set(), [out_idx]
            while stack:
                ci = stack.pop()
                if ci not in keep:
                    keep.add(ci)
                    stack.extend(nodes[ci].inputs)
            order = sorted(keep)
            rmap = {old: new for new, old in enumerate(order)}
            pruned_nodes = [Node(nodes[old].op, tuple(rmap[j] for j in nodes[old].inputs), dict(nodes[old].attrs))
                            for old in order]
            cand_body = Body(pruned_nodes, rmap[out_idx])
            if _motif_sanity_check(cand_body):
                if dup_mode:
                    nk = f"dm{len(motifs)}"
                    while nk in motifs:
                        nk += "_"
                    motifs[nk] = cand_body
                    return motifs, "dup_dev_motif"
                motifs[target_k] = cand_body
                return motifs, "mutate_dev_motif"
        except (IndexError, ValueError, KeyError):
            continue
    return None


def _proto_gate_body() -> Body:
    """Reusable 29-primitive unit-gain Hebbian cosine prototype gate `Body` (shared across all growths!).

    Inputs: `(x_vec (C,), c_proto (C,), b_thresh (1,), g_gain (1,)) -> tanh(relu(cos_sim(x_vec, c_proto) - b_thresh) * g_gain) (1,)`.
    - Cross-stage (`cos_sim <= b_thresh`): exact `0.0000` (zero interference).
    - Within-stage (`cos_sim ~= mu`): `tanh(1.0) ~= 0.76` (full unit-scale gradient flow, zero attenuation).
    """
    return Body([
        Node("input", (), {"index": 0}),
        Node("input", (), {"index": 1}),
        Node("input", (), {"index": 2}),
        Node("input", (), {"index": 3}),
        Node("mul", (0, 0)),
        Node("reduce", (4,), {"kind": "sum", "axis": 0, "keep": True}),
        Node("const", (), {"value": 1e-6}),
        Node("add", (5, 6)),
        Node("sqrt", (7,)),
        Node("div", (0, 8)),
        Node("mul", (9, 1)),
        Node("reduce", (10,), {"kind": "sum", "axis": 0, "keep": True}),
        Node("sub", (11, 2)),
        Node("relu", (12,)),
        Node("mul", (13, 3)),
        Node("tanh", (14,)),
    ], 15)


def _sensory_summary_body(in_shapes: list[tuple[int, ...]]) -> tuple[Body, int]:
    """Build a compact 29-primitive `Body` that summarizes raw stationary inputs into one unit-concatenated vector.

    Each input `x_i` is flattened if `prod(shape) <= 64`, otherwise mean-pooled to `(shape[-1],)`,
    then L2-normalized before concatenation so all modalities contribute equally regardless of scale.
    """
    nodes: list[Node] = []
    def emit(nd: Node) -> int:
        nodes.append(nd)
        return len(nodes) - 1
    eps_id = emit(Node("const", (), {"value": 1e-6}))
    normed_ids: list[int] = []
    total_dim = 0
    for idx, sh in enumerate(in_shapes):
        cur = emit(Node("input", (), {"index": idx}))
        prod = math.prod(sh)
        if prod <= 64:
            if len(sh) > 1:
                cur = emit(Node("reshape", (cur,), {"shape": [prod]}))
            dim = prod
        else:
            for _ in range(len(sh) - 1):
                cur = emit(Node("reduce", (cur,), {"kind": "mean", "axis": 0}))
            dim = sh[-1]
        sq = emit(Node("mul", (cur, cur)))
        sm = emit(Node("reduce", (sq,), {"kind": "sum", "axis": 0, "keep": True}))
        add = emit(Node("add", (sm, eps_id)))
        nrm = emit(Node("sqrt", (add,)))
        unit = emit(Node("div", (cur, nrm)))
        normed_ids.append(unit)
        total_dim += dim
    out_id = normed_ids[0] if len(normed_ids) == 1 else emit(Node("concat", tuple(normed_ids), {"axis": 0}))
    return Body(nodes, out_id), total_dim


def _eval_sensory_vec(xs: list[torch.Tensor], in_indices: list[int]) -> torch.Tensor:
    """Exact PyTorch mirror of `_sensory_summary_body` for initializing `(c_proto, b_thresh, g_gain)`."""
    parts = []
    for idx in in_indices:
        x = xs[idx].detach()
        B = x.shape[0]
        if x[0].numel() <= 64:
            v = x.reshape(B, -1)
        else:
            v = x.reshape(B, -1, x.shape[-1]).mean(dim=1)
        parts.append(F.normalize(v, dim=-1, eps=1e-6))
    return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]


def _node_activation(graph: Graph, params: dict[str, torch.Tensor], batch_xs: list[torch.Tensor],
                     ref_kind: str, ref_id: int, generator: torch.Generator) -> torch.Tensor | None:
    """Evaluate the live activation tensor of node `ref_id` (or absent input `ref_id`) on `batch_xs`."""
    if ref_kind == "missing":
        return batch_xs[ref_id].detach()
    from substrate.graph import _Env, _apply
    with torch.no_grad():
        env = _Env(params, graph.bodies, generator, batch_xs[0].dtype)
        vals = []
        for n in graph.nodes[:ref_id + 1]:
            vals.append(_apply(n, [vals[j] for j in n.inputs], batch_xs, env))
        return vals[ref_id].detach()


def express_motif(graph: Graph, params: dict[str, torch.Tensor],
                  edge: tuple[int | None, int], motif_key: str, motif_body: Body,
                  generator: torch.Generator, *,
                  max_nodes: int = 64, max_parameters: int = 20000,
                  max_elements: int = 8192,
                  proto_route: bool = False,
                  batch_xs: list[torch.Tensor] | None = None) -> tuple[Graph, dict[str, torch.Tensor], str] | None:
    """Universal Ribosome-in-DNA expression physics: instantiate genome-encoded `motif_body`
    at `edge` with fresh per-growth weights and bit-exact `0.00e+00` forward identity!

    When `proto_route=True`, attaches a compact shared-`Body` stationary-input Hebbian cosine
    prototype gate `tanh(relu(cos_sim(sensory_in, c_proto) - b_thresh) * g_gain)` where `c_proto`
    is frozen to the birth-stage sensory batch mean and `(b_thresh, g_gain)` self-calibrate to the
    birth distribution's lower 1.5-sigma edge with unit within-stage gain (`~0.76`) and exact `0.0`
    cross-stage isolation — zero task IDs, zero magic thresholds, zero hidden-activation drift!
    """
    shapes = trace_shapes(graph)
    target_out = check(graph)
    consumer, _ = edge
    src = _source(graph.nodes, graph.outputs, edge)
    sh = shapes[src]
    if not sh:
        return None
    D = sh[-1]
    position = len(graph.nodes) if consumer is None else consumer
    arity = max(1, _body_arity(motif_body))

    p_prefix = _fresh(graph, "dgm") + "_"
    inst_nodes = []
    for n in motif_body.nodes:
        na = dict(n.attrs)
        if n.op == "linear":
            na["weight"] = p_prefix + str(na["weight"])
            if na.get("bias"):
                na["bias"] = p_prefix + str(na["bias"])
        inst_nodes.append(Node(n.op, tuple(n.inputs), na))
    inst_body = Body(inst_nodes, int(motif_body.output))
    body_name = _fresh(graph, "dm_i", set(graph.bodies))
    new_bodies = {**graph.bodies, body_name: inst_body}
    if proto_route and "dg_proto_gate" not in new_bodies:
        new_bodies["dg_proto_gate"] = _proto_gate_body()

    present_in_map: dict[int, int] = {}
    for idx_n, nd in enumerate(graph.nodes[:position]):
        if nd.op == "input" and nd.attrs["index"] not in present_in_map:
            present_in_map[int(nd.attrs["index"])] = idx_n

    if arity <= 1:
        ctx_trials: list[tuple[str, int] | None] = [None]
    else:
        missing_in = [idx for idx in range(len(graph.input_shapes)) if idx not in present_in_map]
        pool: list[tuple[str, int]] = [("missing", idx) for idx in missing_in] + [
            ("node", i) for i in range(position) if i != src and len(shapes[i]) >= 1
        ]
        if not pool:
            return None
        perm = torch.randperm(len(pool), generator=generator).tolist()
        ctx_trials = [pool[k] for k in perm[:4]]

    for ctx_item in ctx_trials:
        sens_indices = sorted(set(present_in_map.keys()) | (
            {ctx_item[1]} if (ctx_item is not None and ctx_item[0] == "missing") else set()
        ))
        sens_bname = None
        sens_dim = 0
        trial_bodies = dict(new_bodies)
        if proto_route and sens_indices:
            sens_bname = "dg_sens_" + "_".join(str(i) for i in sens_indices)
            sens_body, sens_dim = _sensory_summary_body([graph.input_shapes[i] for i in sens_indices])
            if sens_bname not in trial_bodies:
                trial_bodies[sens_bname] = sens_body

        for mode in ("scalar_gate", "zero_proj"):
            new_params_spec = dict(graph.params)
            zero_names: set[str] = set()
            custom_inits: dict[str, torch.Tensor] = {}
            try:
                p_name = b_name = g_name = None
                use_pr = bool(proto_route and sens_bname is not None and sens_dim > 0)
                if use_pr:
                    p_name = _fresh(graph, "dg_proto", set(new_params_spec))
                    b_name = _fresh(graph, "dg_pth", set(new_params_spec) | {p_name})
                    g_name = _fresh(graph, "dg_pgn", set(new_params_spec) | {p_name, b_name})
                    new_params_spec[p_name] = Param((sens_dim,), std=0.0, mean=0.0)
                    new_params_spec[b_name] = Param((1,), std=0.0, mean=0.25)
                    new_params_spec[g_name] = Param((1,), std=0.0, mean=4.0)
                    c_init = None
                    b_init = 0.25
                    g_init = 4.0
                    if batch_xs is not None:
                        svec = _eval_sensory_vec(batch_xs, sens_indices)
                        if svec.numel() > 0 and svec.shape[-1] == sens_dim:
                            mv = svec.mean(dim=0)
                            if float(mv.norm().item()) > 1e-6:
                                c_init = F.normalize(mv, dim=0, eps=1e-6)
                                sims = F.normalize(svec, dim=-1, eps=1e-6) @ c_init
                                mu_s = float(sims.mean().item())
                                sd_s = float(sims.std(unbiased=False).item()) if sims.numel() > 1 else 0.05
                                b_init = max(0.0, min(0.98, mu_s - 1.5 * sd_s))
                                g_init = min(100.0, 1.0 / max(mu_s - b_init, 0.01))
                    if c_init is None:
                        c_init = F.normalize(torch.randn(sens_dim, generator=generator), dim=0, eps=1e-6)
                    custom_inits[p_name] = c_init
                    custom_inits[b_name] = torch.tensor([b_init], dtype=torch.float32)
                    custom_inits[g_name] = torch.tensor([g_init], dtype=torch.float32)

                if mode == "scalar_gate":
                    a_name = _fresh(graph, "dg_a", set(new_params_spec))
                    new_params_spec[a_name] = Param((1,), std=0.0, mean=0.0)
                    zero_names.add(a_name)

                    def build_sg(s, base, ci=ctx_item, bn=body_name, an=a_name,
                                 pr=use_pr, pn=p_name, thn=b_name, gn=g_name,
                                 sbn=sens_bname, sidx=sens_indices, pmap=present_in_map):
                        out = []
                        def emit(nd):
                            out.append(nd); return base + len(out) - 1
                        new_in_map = dict(pmap)
                        if ci is None:
                            c_ins = (s,)
                        elif ci[0] == "missing":
                            oid = emit(Node("input", (), {"index": ci[1]}))
                            new_in_map[ci[1]] = oid
                            c_ins = (s, oid)
                        else:
                            c_ins = (s, ci[1])
                        cid = emit(Node("call", c_ins, {"body": bn}))
                        aid = emit(Node("param", (), {"name": an}))
                        branch = emit(Node("mul", (cid, aid)))
                        if pr:
                            s_ins = tuple(new_in_map[i] for i in sidx)
                            avec = emit(Node("call", s_ins, {"body": sbn}))
                            pid = emit(Node("param", (), {"name": pn}))
                            tid = emit(Node("param", (), {"name": thn}))
                            gnid = emit(Node("param", (), {"name": gn}))
                            gid = emit(Node("call", (avec, pid, tid, gnid), {"body": "dg_proto_gate"}))
                            branch = emit(Node("mul", (branch, gid)))
                        emit(Node("add", (s, branch)))
                        return out
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_sg)
                else:
                    wo_name = _fresh(graph, "dg_o", set(new_params_spec))
                    zero_names.update({wo_name + ".w", wo_name + ".b"})

                    def build_zp(s, base, ci=ctx_item, bn=body_name, wo=wo_name, d=D,
                                 pr=use_pr, pn=p_name, thn=b_name, gn=g_name,
                                 sbn=sens_bname, sidx=sens_indices, pmap=present_in_map):
                        out = []
                        def emit(nd):
                            out.append(nd); return base + len(out) - 1
                        new_in_map = dict(pmap)
                        if ci is None:
                            c_ins = (s,)
                        elif ci[0] == "missing":
                            oid = emit(Node("input", (), {"index": ci[1]}))
                            new_in_map[ci[1]] = oid
                            c_ins = (s, oid)
                        else:
                            c_ins = (s, ci[1])
                        cid = emit(Node("call", c_ins, {"body": bn}))
                        branch = emit(Node("linear", (cid,), {"weight": wo + ".w", "bias": wo + ".b", "width": d}))
                        if pr:
                            s_ins = tuple(new_in_map[i] for i in sidx)
                            avec = emit(Node("call", s_ins, {"body": sbn}))
                            pid = emit(Node("param", (), {"name": pn}))
                            tid = emit(Node("param", (), {"name": thn}))
                            gnid = emit(Node("param", (), {"name": gn}))
                            gid = emit(Node("call", (avec, pid, tid, gnid), {"body": "dg_proto_gate"}))
                            branch = emit(Node("mul", (branch, gid)))
                        emit(Node("add", (s, branch)))
                        return out
                    nodes, outputs = _insert(graph.nodes, graph.outputs, edge, build_zp)

                nodes, outputs = _prune(list(nodes), list(outputs))
                cand = resolve(Graph(list(graph.input_shapes), nodes, outputs, new_params_spec,
                                     trial_bodies, inherit_scale=graph.inherit_scale,
                                     rule=graph.rule, dev_rule=graph.dev_rule,
                                     dev_motifs=dict(graph.dev_motifs),
                                     op_weights=dict(graph.op_weights) if graph.op_weights else None))
                sz = cand.complexity()
                if (check(cand) != target_out or sz["nodes"] > max_nodes
                        or sz["parameters"] > max_parameters
                        or any(math.prod(s) > max_elements for s in trace_shapes(cand))):
                    continue
                new_p = _build_preserved_params(cand, params, zero_names, generator, custom_inits=custom_inits)
                tag = f"proto_motif:{motif_key}" if proto_route else f"motif:{motif_key}"
                return cand, new_p, tag
            except (ValueError, IndexError, RuntimeError, KeyError):
                continue
    return None


def prune_unused_branch(graph: Graph, params: dict[str, torch.Tensor], *,
                        rms_threshold: float = 0.02) -> tuple[Graph, dict[str, torch.Tensor]] | None:
    """Function-preserving developmental pruning: remove one grown residual branch (`dg_*`)
    whose zero-init output parameter stayed near zero (`rms < rms_threshold`), freeing node
    and parameter capacity for subsequent continual stages without forgetting."""
    target_out = check(graph)
    for idx, node in enumerate(graph.nodes):
        if node.op != "add" or len(node.inputs) != 2:
            continue
        lhs, rhs = node.inputs
        rhs_node = graph.nodes[rhs]
        out_pnames: list[str] = []
        if rhs_node.op == "linear" and str(rhs_node.attrs.get("weight", "")).startswith("dg_"):
            out_pnames = [k for k in (rhs_node.attrs.get("weight"), rhs_node.attrs.get("bias")) if k in params]
        elif rhs_node.op == "mul" and len(rhs_node.inputs) == 2:
            # Handle both direct `mul(branch, alpha)` and proto-gated `mul(mul(branch, alpha), gate)` / `mul(linear, gate)`.
            check_nodes = [graph.nodes[r_in] for r_in in rhs_node.inputs]
            for cn in list(check_nodes):
                if cn.op == "mul":
                    check_nodes.extend(graph.nodes[j] for j in cn.inputs)
            for rn in check_nodes:
                if rn.op == "param" and str(rn.attrs.get("name", "")).startswith("dg_a"):
                    out_pnames = [rn.attrs["name"]]
                    break
                if rn.op == "param" and str(rn.attrs.get("name", "")).startswith("dg_") and not str(rn.attrs.get("name", "")).startswith("dg_p"):
                    out_pnames = [rn.attrs["name"]]
                    break
                if rn.op == "linear" and str(rn.attrs.get("weight", "")).startswith(("dg_v", "dg_o")):
                    out_pnames = [k for k in (rn.attrs.get("weight"), rn.attrs.get("bias")) if k in params]
                    break
        if not out_pnames:
            continue
        rms = max(float((params[k].detach() ** 2).mean().sqrt().item()) for k in out_pnames)
        if rms >= rms_threshold:
            continue
        # Bypass `idx` -> `lhs` cleanly and prune orphaned branch nodes/params!
        new_nodes = [
            Node(n.op, tuple(lhs if inp == idx else inp for inp in n.inputs), dict(n.attrs))
            for n in graph.nodes
        ]
        new_outputs = [lhs if o == idx else o for o in graph.outputs]
        try:
            new_nodes, new_outputs = _prune(new_nodes, new_outputs)
            cand = resolve(Graph(list(graph.input_shapes), new_nodes, new_outputs, dict(graph.params),
                                 dict(graph.bodies), inherit_scale=graph.inherit_scale,
                                 rule=graph.rule, dev_rule=graph.dev_rule,
                                 op_weights=dict(graph.op_weights) if graph.op_weights else None))
            if check(cand) != target_out:
                continue
            new_p = {k: params[k].detach().clone().requires_grad_()
                     for k in cand.params if k in params}
            if len(new_p) == len(cand.params):
                return cand, new_p
        except (ValueError, IndexError, KeyError):
            continue
    return None


# =============================================================================
# Local Lifetime Telemetry & Unified Continual `develop_and_train` Loop
# =============================================================================


def _compute_edge_telemetry(graph: Graph, params: dict[str, torch.Tensor],
                            batch_xs: list[torch.Tensor], batch_y: torch.Tensor,
                            edges: list[tuple[int | None, int]],
                            *, progress: float, loss_cur: float, loss_delta: float,
                            max_nodes: int, generator: torch.Generator,
                            use_grad: bool = True) -> list[torch.Tensor]:
    """Compute exact 7 generic local telemetry tensors `(N_edges, 1)` on one minibatch.

    When `use_grad=False` (pure gradient-free mode), skips `backward()` completely (`grad_rms=0`).
    """
    from substrate.graph import _Env, _apply
    env = _Env(params, graph.bodies, generator, batch_xs[0].dtype)
    vals: list[torch.Tensor] = []
    if use_grad:
        for node in graph.nodes:
            t = _apply(node, [vals[i] for i in node.inputs], batch_xs, env)
            if t.requires_grad:
                t.retain_grad()
            vals.append(t)
        logits = vals[graph.outputs[0]].expand(len(batch_y), -1)
        lv = F.cross_entropy(logits, batch_y)
        for p in params.values():
            p.grad = None
        if lv.requires_grad:
            lv.backward()
    else:
        with torch.no_grad():
            for node in graph.nodes:
                vals.append(_apply(node, [vals[i] for i in node.inputs], batch_xs, env))

    n_nodes = max(len(graph.nodes), 1)
    n_edges = len(edges)
    act_rms = torch.zeros(n_edges, 1)
    grad_rms = torch.zeros(n_edges, 1)
    depth = torch.zeros(n_edges, 1)
    with torch.no_grad():
        for i, edge in enumerate(edges):
            src = _source(graph.nodes, graph.outputs, edge)
            t = vals[src]
            act_rms[i, 0] = min(float((t.detach() * t.detach()).mean().sqrt().item()), 100.0)
            if t.grad is not None and torch.isfinite(t.grad).all():
                grad_rms[i, 0] = min(float((t.grad * t.grad).mean().sqrt().item()), 100.0)
            depth[i, 0] = float(src) / float(n_nodes)
    for p in params.values():
        p.grad = None

    def col(v: float) -> torch.Tensor:
        return torch.full((n_edges, 1), float(v), dtype=torch.float32)

    return [
        col(progress),
        col(min(loss_cur, 10.0)),
        col(max(-5.0, min(5.0, loss_delta))),
        act_rms,
        grad_rms,
        depth,
        col(float(len(graph.nodes)) / float(max(max_nodes, 1))),
    ]


def develop_and_train(genome: Graph, stages: list[tuple[list[torch.Tensor], torch.Tensor, int]], *,
                      seed: int = 0, lr: float = 1e-2, batch: int = 64,
                      dev_interval: int = 125, max_growths: int = 6,
                      max_nodes: int = 64, max_parameters: int = 20000,
                      force_dev_mode: str = "rule",
                      discrete_reward: bool = False,
                      full_batch: bool = False,
                      proto_route: bool = False,
                      surprise_dev: bool = False) -> tuple[Graph, dict[str, torch.Tensor], list[dict], float]:
    """Run one Evo-Devo organism continuously across staged training environments!

    `force_dev_mode`:
      - `"rule"`   : use `genome.dev_rule` (if None, static topology!)
      - `"none"`   : disable within-lifetime growth (exact causal ablation!)
      - `"random"` : grow randomly on checkpoints at 50% probability (random-growth control!)
    """
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed * 31337 + 17)
    cur_graph = genome
    params = init_params(cur_graph, gen)
    total_steps = sum(s_steps for _, _, s_steps in stages)

    # Persistent optimizer state dictionary keyed by parameter NAME so surviving parameters
    # keep 100% of their Adam / Graph.rule momentum states across mid-lifetime growth!
    active_rule = genome.rule
    run_rule = compile_graph(active_rule) if active_rule is not None else None
    rule_params = (init_params(active_rule, torch.Generator().manual_seed(0))
                   if active_rule is not None else {})
    rflags = (_rule_input_flags(active_rule) if active_rule is not None
              else {"n_base": 6, "n_states": 0, "use_grad": True, "use_w_rms": False, "use_g_rms": False, "use_local": False})
    n_rule_base = rflags["n_base"]
    n_rule_states = rflags["n_states"]
    use_grad = rflags["use_grad"]
    use_w_rms, use_g_rms, use_local = rflags["use_w_rms"], rflags["use_g_rms"], rflags["use_local"]
    zeros_rms = torch.zeros(1, 1)

    opt_states: dict[str, list[torch.Tensor]] = {}  # param_name -> [s0, s1, ...]
    adam_m: dict[str, torch.Tensor] = {}
    adam_v: dict[str, torch.Tensor] = {}
    param_step: dict[str, int] = {}
    plasticity: dict[str, float] = {k: 1.0 for k in params}

    run_dev = (compile_graph(genome.dev_rule)
               if (force_dev_mode == "rule" and genome.dev_rule is not None) else None)
    run = compile_graph_with_local_stats(cur_graph) if use_local else compile_graph(cur_graph)

    growth_log: list[dict] = []
    global_step = 0
    ema_loss = math.nan
    loss_fast = math.nan
    loss_slow = math.nan
    steps_since_dev = 0
    min_dev_gap = max(60, total_steps // 12)
    eff_max_nodes = max(max_nodes, 140) if proto_route else max_nodes
    prev_ckpt_loss = math.nan
    prev_step_loss = math.nan
    last_loss = math.nan

    for stage_idx, (sx, sy, stage_steps) in enumerate(stages):
        n_ex = len(sy)
        for _ in range(stage_steps):
            global_step += 1
            steps_since_dev += 1
            if full_batch:
                b_xs = sx
                b_y = sy
            else:
                chosen = torch.randint(n_ex, (batch,), generator=gen)
                b_xs = [t[chosen] for t in sx]
                b_y = sy[chosen]

            # Developmental checkpoint: either fixed `dev_interval` OR autonomous fast-vs-slow surprise!
            periodic_gap = max(80, total_steps // 10)
            surprise_hit = (surprise_dev and steps_since_dev >= min_dev_gap
                            and ((global_step % periodic_gap == 0)
                                 or (math.isfinite(loss_fast) and math.isfinite(loss_slow)
                                     and loss_fast > 1.20 * loss_slow + 0.08)))
            fixed_hit = (not surprise_dev and dev_interval > 0
                         and global_step > 1 and (global_step % dev_interval == 0))
            if (len(growth_log) < max_growths and (surprise_hit or fixed_hit)
                    and (run_dev is not None or force_dev_mode == "random")):
                shapes = trace_shapes(cur_graph)
                cand_edges = _candidate_growth_edges(cur_graph, shapes)
                if cand_edges:
                    if surprise_dev and math.isfinite(loss_fast) and math.isfinite(loss_slow):
                        cur_l = loss_fast
                        d_loss = loss_fast - loss_slow
                    else:
                        cur_l = ema_loss if math.isfinite(ema_loss) else 2.0
                        d_loss = (cur_l - prev_ckpt_loss) if math.isfinite(prev_ckpt_loss) else 0.0
                        prev_ckpt_loss = cur_l
                    trigger, edge_pick, op_kind, op_logit_val, cons_logit = False, None, "atomic_linear", 0.0, -4.0
                    if force_dev_mode == "random":
                        if rng.random() < 0.5:
                            trigger = True
                            edge_pick = rng.choice(cand_edges)
                            if cur_graph.dev_motifs:
                                op_kind = rng.choice(sorted(cur_graph.dev_motifs.keys()))
                            else:
                                op_kind = rng.choice(ATOMIC_DEV_OPS)
                            cons_logit = -4.0
                    elif run_dev is not None:
                        telem = _compute_edge_telemetry(
                            cur_graph, params, b_xs, b_y, cand_edges,
                            progress=float(global_step) / float(max(total_steps, 1)),
                            loss_cur=cur_l, loss_delta=d_loss,
                            max_nodes=eff_max_nodes, generator=gen,
                            use_grad=(use_grad and not discrete_reward),
                        )
                        with torch.no_grad():
                            d_outs = run_dev({}, telem, gen)
                        g_scores = d_outs[0].expand(len(cand_edges), 1).squeeze(1)
                        o_logits = d_outs[1].expand(len(cand_edges), 1).squeeze(1)
                        c_logits = (d_outs[2].expand(len(cand_edges), 1).squeeze(1)
                                    if len(d_outs) >= 3 else torch.full((len(cand_edges),), -4.0))
                        if (torch.isfinite(g_scores).all() and torch.isfinite(o_logits).all()
                                and torch.isfinite(c_logits).all()):
                            best_i = int(g_scores.argmax().item())
                            if float(g_scores[best_i].item()) > 0.0:
                                trigger = True
                                edge_pick = cand_edges[best_i]
                                op_logit_val = float(o_logits[best_i].item())
                                if cur_graph.dev_motifs:
                                    mkeys = sorted(cur_graph.dev_motifs.keys())
                                    sig_p = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, op_logit_val))))
                                    op_kind = mkeys[min(len(mkeys) - 1, int(sig_p * len(mkeys)))]
                                else:
                                    op_kind = _choose_op_kind(op_logit_val)
                                cons_logit = float(c_logits[best_i].item())
                    if trigger and edge_pick is not None:
                        old_names = set(params.keys())
                        if cur_graph.dev_motifs:
                            # Ribosome-in-DNA: express genome-encoded `Graph.dev_motifs` blueprint!
                            mkeys = sorted(cur_graph.dev_motifs.keys())
                            try_keys = [op_kind] + [k for k in mkeys if k != op_kind]
                            grown = None
                            for mk in try_keys:
                                if mk in cur_graph.dev_motifs:
                                    # Hybrid Ribosome: `dmp*` motifs are regime-isolated specialists (`proto_route=True`),
                                    # while `dm*` motifs are shared organs so Stage-1 sensory cortices stay open!
                                    use_pr_mk = bool(proto_route and mk.startswith("dmp"))
                                    grown = express_motif(cur_graph, params, edge_pick, mk,
                                                          cur_graph.dev_motifs[mk], gen,
                                                          max_nodes=eff_max_nodes, max_parameters=max_parameters,
                                                          proto_route=use_pr_mk, batch_xs=b_xs)
                                    if grown is not None:
                                        break
                        else:
                            edge_act = None
                            if op_kind == "atomic_proto_branch":
                                from substrate.graph import _Env, _apply
                                src_id = _source(cur_graph.nodes, cur_graph.outputs, edge_pick)
                                with torch.no_grad():
                                    _env = _Env(params, cur_graph.bodies, gen, b_xs[0].dtype)
                                    _vs = []
                                    for _n in cur_graph.nodes[:src_id + 1]:
                                        _vs.append(_apply(_n, [_vs[j] for j in _n.inputs], b_xs, _env))
                                    edge_act = _vs[src_id].detach()
                            grown = grow_at_edge(cur_graph, params, edge_pick, op_kind, gen,
                                                 max_nodes=max_nodes, max_parameters=max_parameters,
                                                 edge_act=edge_act)
                        if grown is not None:
                            new_g, new_p, used_kind = grown
                            keep_p = 1.0 / (1.0 + math.exp(max(-10.0, min(10.0, cons_logit))))
                            for k in old_names:
                                if k in new_p:
                                    if k.startswith(("dg_proto", "dg_pgn")):
                                        plasticity[k] = 0.0
                                    else:
                                        plasticity[k] = max(0.01, plasticity.get(k, 1.0) * keep_p)
                            for k in new_p:
                                if k not in old_names:
                                    plasticity[k] = 0.0 if k.startswith(("dg_proto", "dg_pgn")) else 1.0
                            growth_log.append({
                                "step": global_step, "stage": stage_idx, "op": used_kind,
                                "keep_plastic": round(keep_p, 4),
                                "nodes_before": cur_graph.complexity()["nodes"],
                                "nodes_after": new_g.complexity()["nodes"],
                                "params_before": cur_graph.complexity()["parameters"],
                                "params_after": new_g.complexity()["parameters"],
                            })
                            cur_graph, params = new_g, new_p
                            steps_since_dev = 0
                            loss_slow = math.nan
                            run = compile_graph_with_local_stats(cur_graph) if use_local else compile_graph(cur_graph)
                    elif run_dev is not None and len(growth_log) > 0:
                        # Explicit strong negative dev signal (`grow_score < -1.0`) triggers safe
                        # pruning of any near-zero unused grown branch, freeing capacity cleanly.
                        if torch.isfinite(g_scores).all() and float(g_scores.min().item()) < -1.0:
                            pruned = prune_unused_branch(cur_graph, params)
                            if pruned is not None:
                                new_g, new_p = pruned
                                growth_log.append({
                                    "step": global_step, "stage": stage_idx, "op": "prune_unused",
                                    "keep_plastic": 1.0,
                                    "nodes_before": cur_graph.complexity()["nodes"],
                                    "nodes_after": new_g.complexity()["nodes"],
                                    "params_before": cur_graph.complexity()["parameters"],
                                    "params_after": new_g.complexity()["parameters"],
                                })
                                cur_graph, params = new_g, new_p
                                run = compile_graph_with_local_stats(cur_graph) if use_local else compile_graph(cur_graph)

            if use_local:
                run.reset_stats()
            if (run_rule is not None and not use_grad) or discrete_reward:
                with torch.no_grad():
                    outputs = run(params, b_xs, gen)
                    logits = outputs[0].expand(len(b_y), -1)
                    value = ((logits.argmax(dim=-1) != b_y).float().mean()
                             if discrete_reward else F.cross_entropy(logits, b_y))
            else:
                outputs = run(params, b_xs, gen)
                logits = outputs[0].expand(len(b_y), -1)
                value = F.cross_entropy(logits, b_y)
            last_loss = float(value.detach())
            if not math.isfinite(last_loss):
                return cur_graph, params, growth_log, math.nan
            step_delta = 0.0 if not math.isfinite(prev_step_loss) else (last_loss - prev_step_loss)
            prev_step_loss = last_loss
            ema_loss = last_loss if not math.isfinite(ema_loss) else (0.9 * ema_loss + 0.1 * last_loss)
            loss_fast = last_loss if not math.isfinite(loss_fast) else (0.8 * loss_fast + 0.2 * last_loss)
            loss_slow = last_loss if not math.isfinite(loss_slow) else (0.98 * loss_slow + 0.02 * last_loss)
            if not params or ((run_rule is None or use_grad) and not value.requires_grad):
                continue

            p_names = list(params.keys())
            plist = [params[k] for k in p_names]
            if run_rule is None or use_grad:
                for p in plist:
                    p.grad = None
                value.backward()

            with torch.no_grad():
                if run_rule is None:
                    # Per-parameter-name Adam preserving momentum/variance across mid-lifetime growth!
                    for k, p in zip(p_names, plist):
                        if p.grad is None:
                            continue
                        g = p.grad
                        if k not in adam_m or adam_m[k].shape != p.shape:
                            adam_m[k] = torch.zeros_like(p)
                            adam_v[k] = torch.zeros_like(p)
                            param_step[k] = 0
                        param_step[k] += 1
                        t = param_step[k]
                        adam_m[k].mul_(0.9).add_(g, alpha=0.1)
                        adam_v[k].mul_(0.999).addcmul_(g, g, value=0.001)
                        m_hat = adam_m[k] / (1.0 - 0.9 ** t)
                        v_hat = adam_v[k] / (1.0 - 0.999 ** t)
                        p.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-lr * plasticity.get(k, 1.0))
                else:
                    w_list = [p.detach() for p in plist]
                    shapes_p = [tuple(p.shape) for p in plist]
                    sizes_p = [p.numel() for p in plist]
                    total_p = sum(sizes_p)
                    flat_w = torch.cat([t.reshape(-1) for t in w_list]).unsqueeze(1)
                    dtype = flat_w.dtype
                    if use_grad:
                        g_list = [p.grad if p.grad is not None else torch.zeros_like(p) for p in plist]
                        flat_g = torch.cat([t.reshape(-1) for t in g_list]).unsqueeze(1)
                        g_rms = _per_tensor_rms(g_list, sizes_p, dtype) if use_g_rms else zeros_rms
                    else:
                        flat_g = torch.zeros(total_p, 1, dtype=dtype)
                        g_rms = zeros_rms
                    # Assemble per-parameter persistent rule states cleanly across growth events!
                    s_bufs = []
                    for si in range(n_rule_states):
                        parts = []
                        for k, sz in zip(p_names, sizes_p):
                            if k not in opt_states or len(opt_states[k]) != n_rule_states or opt_states[k][si].numel() != sz:
                                opt_states[k] = [torch.zeros(sz, 1, dtype=dtype) for _ in range(n_rule_states)]
                            parts.append(opt_states[k][si])
                        s_bufs.append(torch.cat(parts, dim=0))
                    t_t = torch.tensor([[float(global_step)]], dtype=dtype)
                    prog_t = torch.tensor([[float(global_step) / float(max(total_steps, 1))]], dtype=dtype)
                    w_rms = _per_tensor_rms(w_list, sizes_p, dtype) if use_w_rms else zeros_rms
                    r_ins = [flat_w, flat_g, t_t, prog_t, w_rms, g_rms]
                    if n_rule_base >= RULE_BASE_INPUTS_EXT:
                        r_ins.extend([torch.tensor([[last_loss]], dtype=dtype),
                                      torch.tensor([[step_delta]], dtype=dtype)])
                        if use_local:
                            fh, fps = _flatten_local_stats(p_names, plist, run.get_stats(), dtype)
                            r_ins.extend([fh, fps])
                        else:
                            z_f = torch.zeros(total_p, 1, dtype=dtype)
                            r_ins.extend([z_f, z_f])
                    r_ins.extend(s_bufs)
                    rule_outs = run_rule(rule_params, r_ins, gen)
                    if any(not torch.isfinite(o).all() for o in rule_outs):
                        return cur_graph, params, growth_log, math.nan
                    dw_flat = rule_outs[0].expand(total_p, 1).squeeze(1)
                    next_s = [o.expand(total_p, 1) for o in rule_outs[1:]]
                    off = 0
                    for k, p, sz, sh in zip(p_names, plist, sizes_p, shapes_p):
                        p.add_(dw_flat[off:off + sz].reshape(sh), alpha=plasticity.get(k, 1.0))
                        for si in range(n_rule_states):
                            opt_states[k][si] = next_s[si][off:off + sz].clone()
                        off += sz

    return cur_graph, params, growth_log, last_loss


# =============================================================================
# Continual Multi-Stage Grounded Worlds
# =============================================================================


def continual_grounded_rel_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 600,
                                s2_rel_fraction: float = 0.75) -> dict:
    """Continual 2-stage grounded language world (strict 3-way disjoint combinations):
      - Stage 1 (`train_s1`): compositional attribute grounding (`[PICK, C, S, PAD]`, `rel=0.0`)
      - Stage 2 (`train_s2`): order-sensitive relational (`rel=s2_rel_fraction`; `1.0` = zero replay!)
      - Evaluated on BOTH Stage-1 retention (`held_out_s1`) AND Stage-2 relational (`held_out_s2`),
        plus `control_shuffled_utt` and `control_world_only`!
    """
    all_c = TRAIN_COMBOS_DISJOINT | VALID_COMBOS | HELD_OUT_COMBOS
    return {
        "train_s1": _make_grounded_rel_split(seed * 1000 + 1, train_examples,
                                             allowed_combos=TRAIN_COMBOS_DISJOINT, rel_fraction=0.0),
        "train_s2": _make_grounded_rel_split(seed * 1000 + 2, train_examples,
                                             allowed_combos=TRAIN_COMBOS_DISJOINT, rel_fraction=s2_rel_fraction),
        "valid_s1": _make_grounded_rel_split(seed * 1000 + 3, eval_examples,
                                             allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                             required_combos=VALID_COMBOS, rel_fraction=0.0),
        "valid_s2": _make_grounded_rel_split(seed * 1000 + 4, eval_examples,
                                             allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                             required_combos=VALID_COMBOS, rel_fraction=1.0),
        "held_out_s1": _make_grounded_rel_split(seed * 1000 + 5, eval_examples,
                                                allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                rel_fraction=0.0),
        "held_out_s2": _make_grounded_rel_split(seed * 1000 + 6, eval_examples,
                                                allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                rel_fraction=1.0),
        "control_shuffled_utt": _make_grounded_rel_split(seed * 1000 + 7, eval_examples,
                                                         allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                         rel_fraction=1.0, shuffle_utterance=True),
        "control_world_only": _make_grounded_rel_split(seed * 1000 + 8, eval_examples,
                                                       allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                       zero_utterance=True),
        "input_shapes": [(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM)],
        "n_out": N_OBJECTS,
    }


def continual_natural_vlm_task(seed: int, *, train_examples: int = 2048, eval_examples: int = 600,
                               noise_std: float = 0.10, s2_rel_fraction: float = 0.75) -> dict:
    """Milestone 6-2 Flagship: Continual 2-stage raw-RGB (`[16,108]`) + raw-char English (`[48,28]`):
      - Stage 1 (`train_s1`): visual object grounding (4 distinct rendered shapes, `rel=0.0`)
      - Stage 2 (`train_s2`): 2D spatial relational (`rel=s2_rel_fraction`; `1.0` = zero replay!)
      - Strict 3-way disjoint `(color, shape)` pools AND unseen English phrasings!
    """
    return {
        "train_s1": _make_natural_split(seed * 1000 + 1, train_examples, split="train",
                                        allowed=TRAIN_COMBOS_DISJOINT, rel_fraction=0.0, noise_std=noise_std),
        "train_s2": _make_natural_split(seed * 1000 + 2, train_examples, split="train",
                                        allowed=TRAIN_COMBOS_DISJOINT, rel_fraction=s2_rel_fraction, noise_std=noise_std),
        "valid_s1": _make_natural_split(seed * 1000 + 3, eval_examples, split="valid",
                                        allowed=VALID_COMBOS, rel_fraction=0.0, noise_std=noise_std),
        "valid_s2": _make_natural_split(seed * 1000 + 4, eval_examples, split="valid",
                                        allowed=VALID_COMBOS, rel_fraction=1.0, noise_std=noise_std),
        "held_out_s1": _make_natural_split(seed * 1000 + 5, eval_examples, split="held_out",
                                           allowed=HELD_OUT_COMBOS, rel_fraction=0.0, noise_std=noise_std),
        "held_out_s2": _make_natural_split(seed * 1000 + 6, eval_examples, split="held_out",
                                           allowed=HELD_OUT_COMBOS, rel_fraction=1.0, noise_std=noise_std),
        "control_shuffled_words": _make_natural_split(seed * 1000 + 7, eval_examples, split="held_out",
                                                      allowed=HELD_OUT_COMBOS, rel_fraction=1.0,
                                                      noise_std=noise_std, shuffle_words=True),
        "control_shuffled_chars": _make_natural_split(seed * 1000 + 8, eval_examples, split="held_out",
                                                      allowed=HELD_OUT_COMBOS, rel_fraction=1.0,
                                                      noise_std=noise_std, shuffle_chars=True),
        "control_world_only": _make_natural_split(seed * 1000 + 9, eval_examples, split="held_out",
                                                  allowed=HELD_OUT_COMBOS, noise_std=noise_std, zero_text=True),
        "input_shapes": [(MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM)],
        "n_out": N_PATCHES,
    }


_EVO_DATA: dict = {}


def _make_verb_shift_split(seed: int, examples: int, *, mode: str,
                           allowed_combos: set[tuple[int, int]],
                           required_combos: set[tuple[int, int]] | None = None,
                           swap_verb: bool = False, zero_utterance: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Generate direct-reference (`[PICK, C, S, PAD]` -> `+C + S`) vs conflicting Latin-ring
    partner-reference (`[LEFT_OF, C, S, PAD]` -> unique same-color partner `+C - S`;
    `[RIGHT_OF, C, S, PAD]` -> unique same-shape partner `-C + S`) episodes.

    In `partner` mode the named object `(C, S)` is NEVER the target (0% direct-match accuracy)
    and Stage 2 gradients actively invert Stage 1's attribute polarity, creating genuine
    catastrophic forgetting under zero-replay continual shift.
    """
    gen = torch.Generator().manual_seed(seed)
    utts = torch.zeros(examples, REL_UTT_LEN, REL_VOCAB_SIZE)
    scenes = torch.zeros(examples, N_OBJECTS, OBJECT_FEAT_DIM)
    targets = torch.zeros(examples, dtype=torch.long)
    done = 0
    while done < examples:
        objs, xs, ys = _sample_latin_scene(gen)
        cands: list[tuple[list[int], int]] = []
        for idx, (c, s) in enumerate(objs):
            if (c, s) not in allowed_combos:
                continue
            if required_combos is not None and (c, s) not in required_combos:
                continue
            if mode == "direct":
                cands.append(([TOK_PICK, c, N_COLORS + s, TOK_PAD], idx))
            elif mode == "color_partner":
                same_c = [j for j, (cj, _) in enumerate(objs) if cj == c and j != idx][0]
                cands.append(([TOK_RIGHT if swap_verb else TOK_LEFT, c, N_COLORS + s, TOK_PAD], same_c))
            elif mode == "shape_partner":
                same_s = [j for j, (_, sj) in enumerate(objs) if sj == s and j != idx][0]
                cands.append(([TOK_LEFT if swap_verb else TOK_RIGHT, c, N_COLORS + s, TOK_PAD], same_s))
            else:
                same_c = [j for j, (cj, _) in enumerate(objs) if cj == c and j != idx][0]
                same_s = [j for j, (_, sj) in enumerate(objs) if sj == s and j != idx][0]
                cands.append(([TOK_RIGHT if swap_verb else TOK_LEFT, c, N_COLORS + s, TOK_PAD], same_c))
                cands.append(([TOK_LEFT if swap_verb else TOK_RIGHT, c, N_COLORS + s, TOK_PAD], same_s))
        if not cands:
            continue
        pick = int(torch.randint(len(cands), (1,), generator=gen).item())
        toks, tgt = cands[pick]
        if not zero_utterance:
            for pos, tok in enumerate(toks):
                utts[done, pos, tok] = 1.0
        for i in range(N_OBJECTS):
            scenes[done, i] = torch.tensor(_encode_object(objs[i][0], objs[i][1], xs[i], ys[i]))
        targets[done] = tgt
        done += 1
    return [utts, scenes], targets


def continual_verb_shift_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 600) -> dict:
    """True conflicting zero-replay continual grounded world:
      - Stage 1 (`train_s1`): Direct reference `[PICK, C, S, PAD]` -> pick `(C, S)` (`+C + S`).
      - Stage 2 (`train_s2`): Partner reference `[LEFT/RIGHT, C, S, PAD]` (0% replay!)
        -> pick unique same-color (`+C - S`) or same-shape (`-C + S`) partner (`(C, S)` is 0% right!).
      - Strict 3-way disjoint `(color, shape)` pools + `swap_verb` & `world_only` controls.
    """
    all_c = TRAIN_COMBOS_DISJOINT | VALID_COMBOS | HELD_OUT_COMBOS
    return {
        "train_s1": _make_verb_shift_split(seed * 1000 + 1, train_examples, mode="direct",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT),
        "train_s2": _make_verb_shift_split(seed * 1000 + 2, train_examples, mode="partner",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT),
        "valid_s1": _make_verb_shift_split(seed * 1000 + 3, eval_examples, mode="direct",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                           required_combos=VALID_COMBOS),
        "valid_s2": _make_verb_shift_split(seed * 1000 + 4, eval_examples, mode="partner",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                           required_combos=VALID_COMBOS),
        "held_out_s1": _make_verb_shift_split(seed * 1000 + 5, eval_examples, mode="direct",
                                              allowed_combos=all_c, required_combos=HELD_OUT_COMBOS),
        "held_out_s2": _make_verb_shift_split(seed * 1000 + 6, eval_examples, mode="partner",
                                              allowed_combos=all_c, required_combos=HELD_OUT_COMBOS),
        "control_shuffled_utt": _make_verb_shift_split(seed * 1000 + 7, eval_examples, mode="partner",
                                                       allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                       swap_verb=True),
        "control_world_only": _make_verb_shift_split(seed * 1000 + 8, eval_examples, mode="partner",
                                                     allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                     zero_utterance=True),
        "input_shapes": [(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM)],
        "n_out": N_OBJECTS,
    }


def continual_vlm_shift_task(seed: int, *, train_examples: int = 2048, eval_examples: int = 600,
                             noise_std: float = 0.10) -> dict:
    """Conflicting zero-replay continual raw-RGB (`[16,108]`) + raw-char English (`[48,28]`):
      - Stage 1 (`train_s1`): Direct raw-RGB reference `"pick the red box"` -> pick `(C, S)`.
      - Stage 2 (`train_s2`): Zero-replay conflicting partner shift (`"same color not red box"`
        or `"same shape not red box"` -> unique same-color/same-shape partner; `(C, S)` is 0% right!).
      - Strict 3-way disjoint `(color, shape)` pools AND unseen phrasing templates!
    """
    all_c = TRAIN_COMBOS_DISJOINT | VALID_COMBOS | HELD_OUT_COMBOS
    return {
        "train_s1": _make_natural_partner_split(seed * 1000 + 1, train_examples, split="train", mode="direct",
                                                allowed=TRAIN_COMBOS_DISJOINT, noise_std=noise_std),
        "train_s2": _make_natural_partner_split(seed * 1000 + 2, train_examples, split="train", mode="partner",
                                                allowed=TRAIN_COMBOS_DISJOINT, noise_std=noise_std),
        "valid_s1": _make_natural_partner_split(seed * 1000 + 3, eval_examples, split="valid", mode="direct",
                                                allowed=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                                required=VALID_COMBOS, noise_std=noise_std),
        "valid_s2": _make_natural_partner_split(seed * 1000 + 4, eval_examples, split="valid", mode="partner",
                                                allowed=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                                required=VALID_COMBOS, noise_std=noise_std),
        "held_out_s1": _make_natural_partner_split(seed * 1000 + 5, eval_examples, split="held_out", mode="direct",
                                                   allowed=all_c, required=HELD_OUT_COMBOS, noise_std=noise_std),
        "held_out_s2": _make_natural_partner_split(seed * 1000 + 6, eval_examples, split="held_out", mode="partner",
                                                   allowed=all_c, required=HELD_OUT_COMBOS, noise_std=noise_std),
        "control_shuffled_words": _make_natural_partner_split(seed * 1000 + 7, eval_examples, split="held_out",
                                                              mode="partner", allowed=all_c,
                                                              required=HELD_OUT_COMBOS, noise_std=noise_std,
                                                              shuffle_words=True),
        "control_shuffled_chars": _make_natural_partner_split(seed * 1000 + 8, eval_examples, split="held_out",
                                                              mode="partner", allowed=all_c,
                                                              required=HELD_OUT_COMBOS, noise_std=noise_std,
                                                              shuffle_chars=True),
        "control_world_only": _make_natural_partner_split(seed * 1000 + 9, eval_examples, split="held_out",
                                                          mode="partner", allowed=all_c,
                                                          required=HELD_OUT_COMBOS, noise_std=noise_std,
                                                          zero_text=True),
        "input_shapes": [(MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM)],
        "n_out": N_PATCHES,
    }


def continual_3stage_shift_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 600) -> dict:
    """True 3-stage conflicting zero-replay continual grounded world (ZERO task IDs):
      - Stage 1: Direct reference `[PICK, C, S, PAD]` -> `+C + S`
      - Stage 2: Same-color partner `[LEFT_OF, C, S, PAD]` -> `+C - S` (0% replay!)
      - Stage 3: Same-shape partner `[RIGHT_OF, C, S, PAD]` -> `-C + S` (0% replay!)
      Evaluated equally across ALL 3 stages `(S1 + S2 + S3) / 3` on unseen combos!
    """
    all_c = TRAIN_COMBOS_DISJOINT | VALID_COMBOS | HELD_OUT_COMBOS
    return {
        "train_s1": _make_verb_shift_split(seed * 1000 + 1, train_examples, mode="direct",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT),
        "train_s2": _make_verb_shift_split(seed * 1000 + 2, train_examples, mode="color_partner",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT),
        "train_s3": _make_verb_shift_split(seed * 1000 + 11, train_examples, mode="shape_partner",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT),
        "valid_s1": _make_verb_shift_split(seed * 1000 + 3, eval_examples, mode="direct",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                           required_combos=VALID_COMBOS),
        "valid_s2": _make_verb_shift_split(seed * 1000 + 4, eval_examples, mode="color_partner",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                           required_combos=VALID_COMBOS),
        "valid_s3": _make_verb_shift_split(seed * 1000 + 12, eval_examples, mode="shape_partner",
                                           allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                           required_combos=VALID_COMBOS),
        "held_out_s1": _make_verb_shift_split(seed * 1000 + 5, eval_examples, mode="direct",
                                              allowed_combos=all_c, required_combos=HELD_OUT_COMBOS),
        "held_out_s2": _make_verb_shift_split(seed * 1000 + 6, eval_examples, mode="color_partner",
                                              allowed_combos=all_c, required_combos=HELD_OUT_COMBOS),
        "held_out_s3": _make_verb_shift_split(seed * 1000 + 13, eval_examples, mode="shape_partner",
                                              allowed_combos=all_c, required_combos=HELD_OUT_COMBOS),
        "control_shuffled_utt": _make_verb_shift_split(seed * 1000 + 7, eval_examples, mode="partner",
                                                       allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                       swap_verb=True),
        "control_world_only": _make_verb_shift_split(seed * 1000 + 8, eval_examples, mode="partner",
                                                     allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                     zero_utterance=True),
        "input_shapes": [(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM)],
        "n_out": N_OBJECTS,
    }


def _get_data(task: str, seed: int, examples: int) -> dict:
    key = (task, seed, examples)
    if key not in _EVO_DATA:
        if task == "continual_grounded_rel":
            _EVO_DATA[key] = continual_grounded_rel_task(seed, train_examples=examples, s2_rel_fraction=0.75)
        elif task == "continual_rel_noreplay":
            _EVO_DATA[key] = continual_grounded_rel_task(seed, train_examples=examples, s2_rel_fraction=1.0)
        elif task == "continual_verb_shift":
            _EVO_DATA[key] = continual_verb_shift_task(seed, train_examples=examples)
        elif task == "continual_3stage_shift":
            _EVO_DATA[key] = continual_3stage_shift_task(seed, train_examples=examples)
        elif task == "continual_natural_vlm":
            _EVO_DATA[key] = continual_natural_vlm_task(seed, train_examples=examples, s2_rel_fraction=0.75)
        elif task == "continual_vlm_noreplay":
            _EVO_DATA[key] = continual_natural_vlm_task(seed, train_examples=examples, s2_rel_fraction=1.0)
        elif task == "continual_vlm_shift":
            _EVO_DATA[key] = continual_vlm_shift_task(seed, train_examples=examples)
        else:
            raise ValueError(f"unknown evodevo task {task!r}")
    return _EVO_DATA[key]


def _make_stages(data: dict, total_steps: int) -> list[tuple[list[torch.Tensor], torch.Tensor, int]]:
    if "train_s3" in data:
        s1 = max(1, total_steps // 3)
        s2 = max(1, total_steps // 3)
        s3 = max(1, total_steps - s1 - s2)
        return [(*data["train_s1"], s1), (*data["train_s2"], s2), (*data["train_s3"], s3)]
    s1_steps = max(1, (total_steps * 4) // 10)
    s2_steps = max(1, total_steps - s1_steps)
    return [(*data["train_s1"], s1_steps), (*data["train_s2"], s2_steps)]


def eval_continual_transformer(task: str, seed: int = 0, *, steps: int = 1000, examples: int = 1024,
                               seeds: int = 3) -> dict:
    """Fair continual PyTorch Transformer baseline trained on the exact same multi-stage schedule."""
    data = _get_data(task, seed, examples)
    stages = _make_stages(data, steps)
    is_rel = task in ("continual_grounded_rel", "continual_rel_noreplay",
                      "continual_verb_shift", "continual_3stage_shift")
    has_s3 = "valid_s3" in data
    keys = ["valid_s1", "valid_s2", "held_out_s1", "held_out_s2", "control_world_only"]
    if has_s3:
        keys.extend(["valid_s3", "held_out_s3"])
    if is_rel:
        keys.append("control_shuffled_utt")
    else:
        keys.extend(["control_shuffled_words", "control_shuffled_chars"])
    out = {k: [] for k in keys}
    n_params = 0
    for s in range(seeds):
        torch.manual_seed(s)
        gen = torch.Generator().manual_seed(s)
        model = (MultimodalTransformer(d_model=48, n_layers=2, dropout=0.1)
                 if is_rel else ViTVLM(d_model=48, n_layers=2, dropout=0.05))
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.02)
        for sx, sy, s_steps in stages:
            for _ in range(s_steps):
                idx = torch.randint(len(sy), (64,), generator=gen)
                logits = model(sx[0][idx], sx[1][idx])[0]
                lv = F.cross_entropy(logits, sy[idx])
                opt.zero_grad(set_to_none=True)
                lv.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            for sp in keys:
                ex, ey = data[sp]
                pred = model(ex[0], ex[1])[0].argmax(-1)
                out[sp].append(float((pred == ey).float().mean()))
    res = {"parameters": n_params, **{k: sum(v) / seeds for k, v in out.items()}}
    if has_s3:
        res["held_out_combined"] = (res["held_out_s1"] + res["held_out_s2"] + res["held_out_s3"]) / 3.0
    else:
        res["held_out_combined"] = 0.5 * res["held_out_s1"] + 0.5 * res["held_out_s2"]
    return res


# =============================================================================
# Evo-Devo Candidate Evaluation, Mutation & Pure-Atomic Archive Search
# =============================================================================


def _evaluate_evodevo_job(job: tuple) -> dict:
    proto_route = False
    surprise_dev = False
    if len(job) == 8:
        genome_enc, data_seed, train_seed, steps, examples, task, dev_interval, force_mode = job
        discrete_reward = False
    elif len(job) == 9:
        genome_enc, data_seed, train_seed, steps, examples, task, dev_interval, force_mode, discrete_reward = job
    else:
        (genome_enc, data_seed, train_seed, steps, examples, task, dev_interval,
         force_mode, discrete_reward, proto_route, surprise_dev) = job
    torch.set_num_threads(1)
    genome = decode(genome_enc)
    data = _get_data(task, data_seed, examples)
    stages = _make_stages(data, steps)
    adult_g, params, glog, tr_loss = develop_and_train(
        genome, stages, seed=train_seed, dev_interval=dev_interval, force_dev_mode=force_mode,
        discrete_reward=discrete_reward, full_batch=discrete_reward,
        proto_route=proto_route, surprise_dev=surprise_dev,
    )
    if not math.isfinite(tr_loss):
        mr, jb = generic_descriptor(genome)
        return {"valid_loss": 1e9, "valid_accuracy": 0.0, "valid_s1": 0.0, "valid_s2": 0.0,
                "held_out_s1": 0.0, "held_out_s2": 0.0, "held_out_accuracy": 0.0,
                "growths": len(glog), "adult_nodes": adult_g.complexity()["nodes"],
                "adult_params": adult_g.complexity()["parameters"],
                **genome.complexity(), "struct": struct_bucket(genome),
                "max_rank": mr, "join_bin": jb, "behavior": 0, "_cases": []}

    has_s3 = "valid_s3" in data
    vl_s1 = bounded_loss(adult_g, params, *data["valid_s1"])
    vl_s2 = bounded_loss(adult_g, params, *data["valid_s2"])
    va_s1 = accuracy(adult_g, params, *data["valid_s1"])
    va_s2 = accuracy(adult_g, params, *data["valid_s2"])
    ho_s1 = accuracy(adult_g, params, *data["held_out_s1"])
    ho_s2 = accuracy(adult_g, params, *data["held_out_s2"])
    if has_s3:
        vl_s3 = bounded_loss(adult_g, params, *data["valid_s3"])
        va_s3 = accuracy(adult_g, params, *data["valid_s3"])
        ho_s3 = accuracy(adult_g, params, *data["held_out_s3"])
        raw_v_loss = (vl_s1 + vl_s2 + vl_s3) / 3.0
        va_mean = (va_s1 + va_s2 + va_s3) / 3.0
        ho_mean = (ho_s1 + ho_s2 + ho_s3) / 3.0
        cases = (example_losses(adult_g, params, *data["valid_s1"], limit=24)
                 + example_losses(adult_g, params, *data["valid_s2"], limit=24)
                 + example_losses(adult_g, params, *data["valid_s3"], limit=24))
    else:
        raw_v_loss = 0.5 * vl_s1 + 0.5 * vl_s2
        va_mean = 0.5 * (va_s1 + va_s2)
        ho_mean = 0.5 * (ho_s1 + ho_s2)
        cases = example_losses(adult_g, params, *data["valid_s1"], limit=32) + example_losses(
            adult_g, params, *data["valid_s2"], limit=32)
    # Ecological fitness: grounded action error + smooth bounded cross-entropy tie-breaker,
    # preventing uncalibrated logit sharpness from penalizing higher-accuracy developing adults.
    v_loss = (1.0 - va_mean) + 0.1 * raw_v_loss
    mr, jb = generic_descriptor(adult_g)
    return {
        "valid_loss": v_loss, "raw_valid_loss": raw_v_loss, "valid_s1": va_s1, "valid_s2": va_s2,
        "valid_accuracy": va_mean,
        "held_out_s1": ho_s1, "held_out_s2": ho_s2, "held_out_accuracy": ho_mean,
        "growths": len(glog), "growth_ops": [e["op"] for e in glog],
        "adult_nodes": adult_g.complexity()["nodes"],
        "adult_params": adult_g.complexity()["parameters"],
        **genome.complexity(), "struct": struct_bucket(adult_g),
        "max_rank": mr, "join_bin": jb, "behavior": behavior_hash(cases), "_cases": cases,
    }


def _mutate_evodevo(rng: random.Random, graph: Graph, *, evolve_dev: bool, evolve_rule: bool,
                    max_birth_nodes: int = 64,
                    forbid_grad: bool = False,
                    body_library: list[Body] | None = None) -> tuple[Graph, str] | None:
    """Peer-subsystem self-adaptive mutation across (birth arch, Graph.rule, Graph.dev_rule, Graph.dev_motifs).

    All active genetic subsystems start at symmetric weight `1.0` inside `Graph.op_weights`
    (`_sub_arch`, `_sub_rule`, `_sub_dev`, `_sub_motif`), self-adapting log-normally per lineage.
    """
    if evolve_dev and graph.dev_rule is not None:
        ow = dict(graph.op_weights) if graph.op_weights else {}
        w_arch = max(0.05, float(ow.get("_sub_arch", 1.0)))
        w_rule = max(0.05, float(ow.get("_sub_rule", 1.0))) if (evolve_rule and graph.rule is not None) else 0.0
        w_dev = max(0.05, float(ow.get("_sub_dev", 1.0)))
        w_motif = max(0.05, float(ow.get("_sub_motif", 1.0))) if graph.dev_motifs else 0.0
        total_w = w_arch + w_rule + w_dev + w_motif
        pick = rng.random() * total_w
        if pick < w_motif and graph.dev_motifs:
            m_res = mutate_dev_motif(rng, graph)
            if m_res is not None:
                new_ow = dict(ow)
                new_ow["_sub_motif"] = min(10.0, max(0.05, w_motif * math.exp(rng.gauss(0.0, 0.2))))
                child = Graph(list(graph.input_shapes), list(graph.nodes), list(graph.outputs),
                              dict(graph.params), dict(graph.bodies),
                              inherit_scale=0.0, rule=graph.rule, dev_rule=graph.dev_rule,
                              dev_motifs=m_res[0], op_weights=new_ow)
                return child, m_res[1]
        elif pick < w_motif + w_dev:
            res = mutate_dev_rule(rng, graph.dev_rule)
            if res is not None:
                new_ow = dict(ow)
                new_ow["_sub_dev"] = min(10.0, max(0.05, w_dev * math.exp(rng.gauss(0.0, 0.2))))
                child = Graph(list(graph.input_shapes), list(graph.nodes), list(graph.outputs),
                              dict(graph.params), dict(graph.bodies),
                              inherit_scale=0.0, rule=graph.rule, dev_rule=res[0],
                              dev_motifs=dict(graph.dev_motifs), op_weights=new_ow)
                return child, "mutate_dev_rule"
        elif pick < w_motif + w_dev + w_rule and graph.rule is not None:
            from substrate.mutation import mutate_rule as _mutate_rule
            r_res = _mutate_rule(rng, graph.rule, forbid_grad=forbid_grad)
            if r_res is not None:
                new_ow = dict(ow)
                new_ow["_sub_rule"] = min(10.0, max(0.05, w_rule * math.exp(rng.gauss(0.0, 0.2))))
                child = Graph(list(graph.input_shapes), list(graph.nodes), list(graph.outputs),
                              dict(graph.params), dict(graph.bodies),
                              inherit_scale=0.0, rule=r_res[0], dev_rule=graph.dev_rule,
                              dev_motifs=dict(graph.dev_motifs), op_weights=new_ow)
                return child, "mutate_rule"
        # Fall through to architecture mutation and self-adapt `_sub_arch`.
        res = mutate(rng, graph, max_nodes=max_birth_nodes, evolve_inheritance=False,
                     evolve_rule=False, allow_compound=False, evolve_policy=True,
                     body_library=body_library)
        if res is None:
            return None
        child, op_name = res
        new_ow = dict(child.op_weights) if child.op_weights else {}
        new_ow["_sub_arch"] = min(10.0, max(0.05, w_arch * math.exp(rng.gauss(0.0, 0.2))))
        new_ow["_sub_rule"] = w_rule if w_rule > 0 else 1.0
        new_ow["_sub_dev"] = w_dev
        if w_motif > 0:
            new_ow["_sub_motif"] = w_motif
        child = Graph(list(child.input_shapes), list(child.nodes), list(child.outputs),
                      dict(child.params), dict(child.bodies),
                      inherit_scale=0.0, rule=child.rule, dev_rule=graph.dev_rule,
                      dev_motifs=dict(graph.dev_motifs), op_weights=new_ow)
        return child, op_name
    if forbid_grad and evolve_rule and graph.rule is not None and rng.random() < 0.20:
        from substrate.mutation import mutate_rule as _mutate_rule
        r_res = _mutate_rule(rng, graph.rule, forbid_grad=True)
        if r_res is not None:
            child = Graph(list(graph.input_shapes), list(graph.nodes), list(graph.outputs),
                          dict(graph.params), dict(graph.bodies),
                          inherit_scale=0.0, rule=r_res[0], dev_rule=graph.dev_rule,
                          dev_motifs=dict(graph.dev_motifs),
                          op_weights=dict(graph.op_weights) if graph.op_weights else None)
            return child, "mutate_rule"
    res = mutate(rng, graph, max_nodes=max_birth_nodes, evolve_inheritance=False,
                 evolve_rule=(evolve_rule and not forbid_grad),
                 allow_compound=False, evolve_policy=True, body_library=body_library)
    if res is None:
        return None
    child, op_name = res
    if graph.dev_rule is not None or graph.dev_motifs:
        child = Graph(list(child.input_shapes), list(child.nodes), list(child.outputs),
                      dict(child.params), dict(child.bodies),
                      inherit_scale=0.0, rule=child.rule, dev_rule=graph.dev_rule,
                      dev_motifs=dict(graph.dev_motifs), op_weights=child.op_weights)
    return child, op_name


def _crossover_evodevo(rng: random.Random, a: Graph, b: Graph, pkeys: list[str], *,
                       max_birth_nodes: int = 64) -> tuple[Graph, str] | None:
    res = crossover(rng, a, b, max_nodes=max_birth_nodes, evolve_inheritance=False,
                    evolve_policy=True, policy_keys=pkeys)
    if res is None:
        return None
    child, op_name = res
    dev_r = a.dev_rule
    if a.dev_rule is not None and b.dev_rule is not None:
        if rng.random() < 0.5:
            cx_d = crossover_dev_rule(rng, a.dev_rule, b.dev_rule)
            dev_r = cx_d if cx_d is not None else rng.choice((a.dev_rule, b.dev_rule))
        else:
            dev_r = rng.choice((a.dev_rule, b.dev_rule))
    motifs = dict(a.dev_motifs)
    if a.dev_motifs and b.dev_motifs:
        all_k = sorted(set(a.dev_motifs) | set(b.dev_motifs))
        motifs = {}
        for k in all_k[:4]:
            if k in a.dev_motifs and k in b.dev_motifs:
                motifs[k] = rng.choice((a.dev_motifs[k], b.dev_motifs[k]))
            elif k in a.dev_motifs:
                motifs[k] = a.dev_motifs[k]
            else:
                motifs[k] = b.dev_motifs[k]
    child = Graph(list(child.input_shapes), list(child.nodes), list(child.outputs),
                  dict(child.params), dict(child.bodies),
                  inherit_scale=0.0, rule=child.rule, dev_rule=dev_r,
                  dev_motifs=motifs, op_weights=child.op_weights)
    return child, op_name


def confirm_evodevo(genome_enc: dict, data_seed: int, *, task: str, steps: int = 1000,
                    examples: int = 1024, trainings: int = 5, dev_interval: int = 125,
                    discrete_reward: bool = False,
                    proto_route: bool = False, surprise_dev: bool = False) -> dict:
    """Confirm an evolved Evo-Devo genome from scratch + exact causal ablations:
      - `winner`       : full Evo-Devo (`Graph` + `Graph.rule` + `Graph.dev_rule`)
      - `no_dev`       : EXACT same birth `Graph` + `Graph.rule`, `dev_rule` disabled!
      - `random_growth`: EXACT same birth `Graph` + `Graph.rule`, random growth control!
      - `default_adam` : same birth `Graph` + `Graph.dev_rule`, fixed PyTorch Adam!
    """
    genome = decode(genome_enc)
    data = _get_data(task, data_seed, examples)
    stages = _make_stages(data, steps)
    extra_splits = [k for k in data if k.startswith("control_")]

    def measure(g: Graph, force_mode: str) -> dict:
        has_s3 = "valid_s3" in data
        s1s, s2s, s3s, combs, v1s, v2s, growths, a_nodes, a_params = [], [], [], [], [], [], [], [], []
        extras = {k: [] for k in extra_splits}
        ops_hist: Counter = Counter()
        for k in range(trainings):
            adult, p, glog, _ = develop_and_train(g, stages, seed=900_000 + k,
                                                  dev_interval=dev_interval, force_dev_mode=force_mode,
                                                  discrete_reward=discrete_reward, full_batch=discrete_reward,
                                                  proto_route=proto_route, surprise_dev=surprise_dev)
            v1s.append(accuracy(adult, p, *data["valid_s1"]))
            v2s.append(accuracy(adult, p, *data["valid_s2"]))
            h1 = accuracy(adult, p, *data["held_out_s1"])
            h2 = accuracy(adult, p, *data["held_out_s2"])
            s1s.append(h1); s2s.append(h2)
            if has_s3:
                h3 = accuracy(adult, p, *data["held_out_s3"])
                s3s.append(h3)
                combs.append((h1 + h2 + h3) / 3.0)
            else:
                combs.append(0.5 * (h1 + h2))
            growths.append(len(glog))
            for e in glog:
                ops_hist[e["op"]] += 1
            a_nodes.append(adult.complexity()["nodes"])
            a_params.append(adult.complexity()["parameters"])
            for sp in extra_splits:
                extras[sp].append(accuracy(adult, p, *data[sp]))
        out_m = {
            "valid_s1_mean": sum(v1s) / trainings, "valid_s2_mean": sum(v2s) / trainings,
            "held_out_s1_mean": sum(s1s) / trainings, "held_out_s2_mean": sum(s2s) / trainings,
            "held_out_mean": sum(combs) / trainings, "held_out_min": min(combs),
            "mean_growths": sum(growths) / trainings, "growth_ops": dict(ops_hist),
            "adult_nodes_mean": sum(a_nodes) / trainings, "adult_params_mean": sum(a_params) / trainings,
            **{f"{sp}_mean": sum(vals) / trainings for sp, vals in extras.items()},
        }
        if has_s3:
            out_m["held_out_s3_mean"] = sum(s3s) / trainings
        return out_m

    adam_g = Graph(list(genome.input_shapes), list(genome.nodes), list(genome.outputs),
                   dict(genome.params), dict(genome.bodies), inherit_scale=0.0,
                   rule=None, dev_rule=genome.dev_rule, dev_motifs=dict(genome.dev_motifs))
    return {
        "winner": measure(genome, "rule"),
        "no_dev": measure(genome, "none"),
        "random_growth": measure(genome, "random"),
        "with_default_adam": measure(adam_g, "rule"),
    }


def _init_evodevo_rule(start_rule: str) -> Graph:
    if start_rule == "adam":
        return adam_rule(1e-2, n_base=RULE_BASE_INPUTS_EXT)
    if start_rule == "sgd":
        return sgd_rule(1e-2, n_base=RULE_BASE_INPUTS_EXT)
    if start_rule == "spsa":
        return spsa_perturbation_rule(lr=0.40, sigma=0.10)
    if start_rule == "hebbian":
        return hebbian_start_rule(0.05)
    raise ValueError(f"unknown start_rule {start_rule!r}")


def search_evodevo(seed: int, *, task: str = "continual_grounded_rel",
                   evolve_dev: bool = True, selection: bool = True,
                   candidates: int = 1000, steps: int = 1000, screen_steps: int = 400,
                   examples: int = 1024, workers: int = 10, batch: int = 20,
                   verify_trainings: int = 3, finalists: int = 8,
                   max_birth_nodes: int = 64,
                   start_rule: str = "adam",
                   forbid_grad: bool = False,
                   discrete_reward: bool = False,
                   use_ribosome: bool = False,
                   proto_route: bool = False,
                   surprise_dev: bool = False) -> dict:
    """100% debt-free pure-atomic Evo-Devo archive search (`evolve_dev=False` gives exact static A/B).

    When `use_ribosome=True`, replaces hard-coded developmental growth templates with genome-encoded
    `Graph.dev_motifs` co-evolving alongside birth topology, `Graph.rule`, and `Graph.dev_rule`.
    """
    rng = random.Random(seed)
    data = _get_data(task, seed, examples)
    init_g = start(data["input_shapes"], data["n_out"])
    init_g.rule = _init_evodevo_rule(start_rule)
    init_g.dev_rule = start_dev_rule() if evolve_dev else None
    init_g.dev_motifs = start_dev_motifs(proto_route=proto_route) if (evolve_dev and use_ribosome) else {}
    pkeys = policy_names(allow_compound=False, evolve_rule=True)
    init_g.op_weights = default_op_weights(pkeys)

    step_budget = candidates * steps
    eff_screen = min(screen_steps, steps) if screen_steps > 0 else steps
    multi_fidelity = eff_screen < steps
    est_gens = max(step_budget // max(batch * eff_screen, 1), 1)
    age_gap = max(5, int(round(math.sqrt(est_gens))))
    dev_int_screen = max(50, eff_screen // 4)
    dev_int_full = max(50, steps // 8)

    graphs: list[Graph] = []
    records: list[dict] = []
    archive: dict = {}
    case_losses: dict[int, list[float]] = {}
    novelty_ids: list[int] = []
    hall_of_fame: list[int] = []
    verified_hall: list[int] = []
    operators: Counter = Counter()
    steps_used = 0
    generation = 0
    start_loss = math.inf

    def s_score(idx: int) -> float:
        return records[idx]["screen_loss"]

    def a_score(idx: int) -> float:
        return 0.5 * records[idx]["valid_loss"] + 0.5 * records[idx]["max_valid_loss"]

    def evodevo_sig(idx: int) -> tuple:
        g = graphs[idx]
        m_sig = (tuple((k, tuple(n.op for n in b.nodes)) for k, b in sorted(g.dev_motifs.items()))
                 if g.dev_motifs else None)
        return (_topo_sig(g), _topo_sig(g.dev_rule) if g.dev_rule is not None else None, m_sig)

    def select_distinct(pool_ids, fn, limit: int) -> list[int]:
        picked: list[int] = []
        seen: set[tuple] = set()
        for idx in sorted(pool_ids, key=fn):
            sig = evodevo_sig(idx)
            if sig in seen:
                continue
            seen.add(sig)
            picked.append(idx)
            if len(picked) >= limit:
                break
        return picked

    def upsert_hall(hall: list[int], idx: int, fn) -> None:
        sig = evodevo_sig(idx)
        for pos, ex in enumerate(hall):
            if ex == idx:
                break
            if evodevo_sig(ex) == sig:
                if fn(idx) < fn(ex):
                    hall[pos] = idx
                break
        else:
            hall.append(idx)
        hall.sort(key=fn)
        if len(hall) > max(finalists * 2, 16):
            del hall[max(finalists * 2, 16):]

    def evodevo_key(idx: int) -> tuple:
        base = _archive_key(records[idx], graphs[idx], generation, "generic", age_gap=age_gap)
        if evolve_dev:
            g_cnt = records[idx].get("growths", 0)
            g_bin = 0 if g_cnt == 0 else (1 if g_cnt <= 2 else 2)
            return base + (g_bin,)
        return base

    def place(idx: int) -> None:
        key = evodevo_key(idx)
        if key not in archive or records[idx]["screen_loss"] < records[archive[key]]["screen_loss"]:
            archive[key] = idx

    def advance_alps() -> bool:
        if not selection:
            return False
        moved = []
        for k in list(archive):
            if k[0] != "alps":
                continue
            idx = archive[k]
            nk = evodevo_key(idx)
            if nk != k:
                del archive[k]
                moved.append(idx)
        for idx in moved:
            place(idx)
        restarted = (generation > 0 and generation % age_gap == 0)
        if restarted:
            for k in [k for k in archive if k[0] == "alps" and k[1] == 0]:
                del archive[k]
        return restarted

    def add_obs(idx: int, metrics: dict) -> None:
        rec = records[idx]
        if multi_fidelity and rec["full_evals"] == 0:
            for f in ("valid_loss", "valid_accuracy", "valid_s1", "valid_s2",
                      "held_out_accuracy", "held_out_s1", "held_out_s2"):
                rec[f] = metrics[f]
            rec["screen_loss"] = metrics["valid_loss"]
            rec["max_valid_loss"] = metrics["valid_loss"]
            rec["full_evals"] = 1
            rec["evals"] = 1
            return
        n = rec["full_evals"] if multi_fidelity else rec["evals"]
        for f in ("valid_loss", "valid_accuracy", "valid_s1", "valid_s2",
                  "held_out_accuracy", "held_out_s1", "held_out_s2"):
            rec[f] = (rec[f] * n + metrics[f]) / (n + 1)
        rec["screen_loss"] = rec["valid_loss"]
        rec["max_valid_loss"] = max(rec["max_valid_loss"], metrics["valid_loss"])
        rec["full_evals"] = n + 1
        rec["evals"] = n + 1

    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        def run_batch(new_items, reeval_ids):
            nonlocal steps_used, novelty_ids
            jobs = []
            for k, (g, parent, _, _) in enumerate(new_items):
                t_seed = seed * 1_000_003 + len(records) + k
                jobs.append((encode(g), seed, t_seed, eff_screen, examples, task,
                             dev_int_screen, "rule" if evolve_dev else "none", discrete_reward,
                             proto_route, surprise_dev))
            for idx in reeval_ids:
                t_seed = seed * 1_000_003 + 700_000 + idx * 97 + records[idx]["full_evals"] * 7919
                jobs.append((encode(graphs[idx]), seed, t_seed, steps, examples, task,
                             dev_int_full, "rule" if evolve_dev else "none", discrete_reward,
                             proto_route, surprise_dev))
            steps_used += len(new_items) * eff_screen + len(reeval_ids) * steps
            res = list(pool.map(_evaluate_evodevo_job, jobs)) if pool else [_evaluate_evodevo_job(j) for j in jobs]
            new_res, re_res = res[:len(new_items)], res[len(new_items):]
            new_ids = []
            for (g, parent, op_name, origin_gen), m in zip(new_items, new_res):
                cases = m.pop("_cases", [])
                rec = {"id": len(records), "parent": parent, "operator": op_name,
                       "evals": 0 if multi_fidelity else 1, "full_evals": 0 if multi_fidelity else 1,
                       "screen_loss": m["valid_loss"], "max_valid_loss": m["valid_loss"],
                       "origin_gen": origin_gen, **m}
                graphs.append(g)
                records.append(rec)
                operators[op_name] += 1
                new_ids.append(rec["id"])
                if cases:
                    case_losses[rec["id"]] = cases
                place(rec["id"])
                upsert_hall(hall_of_fame, rec["id"], s_score if multi_fidelity else a_score)
            for idx, m in zip(reeval_ids, re_res):
                m.pop("_cases", None)
                add_obs(idx, m)
                place(idx)
                upsert_hall(hall_of_fame, idx, s_score if multi_fidelity else a_score)
                upsert_hall(verified_hall, idx, a_score)
            if selection and new_ids:
                av = sorted(records[i]["screen_loss"] for i in set(archive.values()))
                med = av[len(av) // 2] if av else start_loss
                max_nl = min(start_loss * 1.02, med * 1.08) if math.isfinite(start_loss) else 1e8
                novelty_ids = _refresh_novelty(novelty_ids, new_ids, set(archive.values()) | set(hall_of_fame),
                                               case_losses, records, max_loss=max_nl, max_size=12)

        run_batch([(init_g, None, "start", 0)], [])
        start_loss = records[0]["screen_loss"]
        reserve = finalists * verify_trainings * steps
        while steps_used + reserve + eff_screen <= step_budget:
            generation += 1
            restarted = advance_alps()
            rem = step_budget - reserve - steps_used
            reeval_ids = []
            pop_ids = set(archive.values())
            if selection and len(pop_ids) >= 4:
                ranked = select_distinct(pop_ids | set(hall_of_fame), s_score, finalists)
                for idx in ranked:
                    if len(reeval_ids) >= 1 or (len(reeval_ids) + 1) * steps > rem:
                        break
                    if records[idx]["full_evals"] < 2 and records[idx]["screen_loss"] < start_loss:
                        reeval_ids.append(idx)
            new_slots = min(batch - len(reeval_ids), (rem - len(reeval_ids) * steps) // eff_screen)
            active = pop_ids | set(hall_of_fame)
            has_sig = selection and bool(active) and min(records[i]["screen_loss"] for i in active) < start_loss
            own_bodies = ([b for idx in (pop_ids | set(novelty_ids))
                           for b in graphs[idx].bodies.values()
                           if b.nodes[b.output].op != "input"] if selection else [])
            l0 = sum(1 for k in archive if k[0] == "alps" and k[1] == 0)
            fresh_q = min(4, max(0, new_slots)) if (selection and (restarted or l0 < 3)) else 0
            children, fails = [], 0
            while len(children) < max(0, new_slots):
                if len(children) < fresh_q:
                    parent, p_graph, orig = 0, graphs[0], generation
                else:
                    parent = (_pick_parent(rng, archive, records, focused=True, top_k=None,
                                           score_fn=s_score, case_losses=case_losses,
                                           novelty_ids=novelty_ids,
                                           hall_ids=list(set(hall_of_fame) | set(verified_hall)),
                                           has_signal=has_sig, archive_mode="generic")
                              if selection else rng.randrange(len(records)))
                    p_graph = graphs[parent]
                    orig = generation if parent == 0 else records[parent]["origin_gen"]
                res = None
                cx_pool = list(pop_ids | set(novelty_ids))
                if len(children) >= fresh_q and has_sig and len(cx_pool) >= 2 and rng.random() < 0.15:
                    other = rng.choice([i for i in cx_pool if i != parent] or [parent])
                    if other != parent:
                        res = _crossover_evodevo(rng, p_graph, graphs[other], pkeys,
                                                 max_birth_nodes=max_birth_nodes)
                        if res is not None:
                            orig = min(orig, records[other]["origin_gen"])
                if res is None:
                    res = _mutate_evodevo(rng, p_graph, evolve_dev=evolve_dev, evolve_rule=True,
                                          max_birth_nodes=max_birth_nodes,
                                          forbid_grad=forbid_grad,
                                          body_library=own_bodies or None)
                if res is None:
                    fails += 1
                    if fails > 100:
                        break
                    continue
                children.append((res[0], parent, res[1], orig))
            if not children and not reeval_ids:
                break
            run_batch(children, reeval_ids)

        pool_ids = set(archive.values()) | set(novelty_ids) | set(hall_of_fame)
        if selection:
            vh_top = select_distinct(verified_hall, a_score, max(1, finalists // 2))
            rest = select_distinct(pool_ids - set(vh_top), s_score, finalists)
            finalist_ids = (vh_top + [i for i in rest if i not in vh_top])[:finalists]
        else:
            finalist_ids = select_distinct(list(range(len(records))), s_score, finalists)
        while steps_used + steps <= step_budget:
            pending = [i for i in finalist_ids if records[i]["full_evals"] < verify_trainings]
            if not pending:
                break
            take = pending[:min(batch, (step_budget - steps_used) // steps)]
            if not take:
                break
            run_batch([], take)
    finally:
        if pool:
            pool.shutdown(wait=True)

    verified = [i for i in finalist_ids if records[i]["full_evals"] > 0]
    best_id = min(verified or finalist_ids, key=a_score)
    best = {**records[best_id], "selection_score": a_score(best_id)}
    lineage, cur = [], best
    while cur["parent"] is not None:
        lineage.append(cur["operator"])
        cur = records[cur["parent"]]
    return {
        "seed": seed, "task": task, "evolve_dev": evolve_dev, "selection": selection,
        "use_ribosome": use_ribosome, "proto_route": proto_route, "surprise_dev": surprise_dev,
        "candidates": len(records), "steps_used": steps_used, "step_budget": step_budget,
        "screen_steps": eff_screen, "steps": steps, "examples": examples,
        "winner": best, "winner_genome": encode(graphs[best_id]),
        "winner_lineage": lineage[::-1], "operators": dict(operators),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("continual_grounded_rel", "continual_rel_noreplay",
                                           "continual_verb_shift", "continual_3stage_shift",
                                           "continual_natural_vlm", "continual_vlm_noreplay",
                                           "continual_vlm_shift"),
                        default="continual_grounded_rel")
    parser.add_argument("--bench", action="store_true", help="run continual witness & Transformer baselines only")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--screen-steps", type=int, default=400)
    parser.add_argument("--examples", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-birth-nodes", type=int, default=64)
    parser.add_argument("--start-rule", choices=("adam", "sgd", "spsa", "hebbian"), default="adam")
    parser.add_argument("--forbid-grad", action="store_true", help="restrict Graph.rule to 0-backward() gradient-free plasticity")
    parser.add_argument("--discrete-reward", action="store_true", help="train strictly on non-differentiable hard-argmax 0/1 error")
    parser.add_argument("--ribosome", action="store_true", help="use Ribosome-in-DNA genome-encoded Graph.dev_motifs instead of fixed Python templates")
    parser.add_argument("--proto-ribosome", action="store_true", help="Ribosome-in-DNA + shared-Body Hebbian prototype gating + autonomous surprise cadence")
    parser.add_argument("--no-static-ab", action="store_true", help="skip the static evolve_dev=False arm")
    parser.add_argument("--no-control", action="store_true", help="skip the random-walk control arm")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.bench:
        print(f"=== Continual Benchmark Baselines: {args.task} ===", flush=True)
        data = _get_data(args.task, 0, args.examples)
        stages = _make_stages(data, args.steps)
        g_birth = start(data["input_shapes"], data["n_out"])
        g_birth.rule = _init_evodevo_rule(args.start_rule)
        g_birth.dev_rule = plateau_dev_rule()
        conf = confirm_evodevo(encode(g_birth), 0, task=args.task, steps=args.steps,
                               examples=args.examples, trainings=3,
                               discrete_reward=args.discrete_reward)
        for label in ("no_dev", "random_growth", "winner"):
            c = conf[label]
            print(f"  birth+{label:<14s}: ho={c['held_out_mean']:6.1%} (S1={c['held_out_s1_mean']:5.1%}, "
                  f"S2={c['held_out_s2_mean']:5.1%}) growths={c['mean_growths']:.1f} "
                  f"adult_n={c['adult_nodes_mean']:.1f} adult_p={c['adult_params_mean']:.0f}", flush=True)
        tf = eval_continual_transformer(args.task, 0, steps=args.steps, examples=args.examples, seeds=3)
        print(f"  continual_tf (p={tf['parameters']}): ho={tf['held_out_combined']:6.1%} "
              f"(S1={tf['held_out_s1']:5.1%}, S2={tf['held_out_s2']:5.1%})", flush=True)
        return

    if args.output is None:
        parser.error("--output is required when running search")
    if args.output.exists():
        parser.error("output file already exists")
    arms = [(True, True)]
    if not args.no_static_ab:
        arms.append((False, True))
    if not args.no_control:
        arms.append((True, False))
    runs = []
    for seed in args.seeds:
        for ev_dev, sel in arms:
            use_ribo = bool(args.ribosome or args.proto_ribosome)
            use_proto = bool(args.proto_ribosome)
            use_surp = bool(args.proto_ribosome)
            run = search_evodevo(seed, task=args.task, evolve_dev=ev_dev, selection=sel,
                                 candidates=args.candidates, steps=args.steps,
                                 screen_steps=args.screen_steps, examples=args.examples,
                                 workers=args.workers, max_birth_nodes=args.max_birth_nodes,
                                 start_rule=args.start_rule, forbid_grad=args.forbid_grad,
                                 discrete_reward=args.discrete_reward,
                                 use_ribosome=use_ribo, proto_route=use_proto,
                                 surprise_dev=use_surp)
            run["max_birth_nodes"] = args.max_birth_nodes
            run["start_rule"] = args.start_rule
            run["forbid_grad"] = args.forbid_grad
            run["discrete_reward"] = args.discrete_reward
            run["use_ribosome"] = use_ribo
            run["proto_route"] = use_proto
            run["surprise_dev"] = use_surp
            run["confirmation"] = confirm_evodevo(run["winner_genome"], seed, task=args.task,
                                                  steps=args.steps, examples=args.examples, trainings=5,
                                                  discrete_reward=args.discrete_reward,
                                                  proto_route=use_proto, surprise_dev=use_surp)
            runs.append(run)
            cw = run["confirmation"]["winner"]
            nd = run["confirmation"]["no_dev"]
            rg = run["confirmation"]["random_growth"]
            print(f"seed {seed} dev={str(ev_dev):<5s} sel={str(sel):<5s}: cands={run['candidates']} "
                  f"ho={cw['held_out_mean']:.3f} (S1={cw['held_out_s1_mean']:.3f}, S2={cw['held_out_s2_mean']:.3f}) "
                  f"| no_dev={nd['held_out_mean']:.3f} rand_grow={rg['held_out_mean']:.3f} "
                  f"| growths={cw['mean_growths']:.1f} adult_n={cw['adult_nodes_mean']:.0f}", flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main()
