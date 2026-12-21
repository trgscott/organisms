"""Evolvable learning rules represented as tensor-graph genomes.

Every learning rule is a standard `Graph` using the same 28 primitives as network
architectures. It maps 6 base scalar `(1,)` inputs plus `K` evolvable carried state
slots (`0 <= K <= 4`) per parameter coordinate:
  0: w           current parameter value
  1: g           current gradient dL/dw
  2: step        1-based training step (1, 2, ..., T)
  3: progress    normalized training progress step / T in (0, 1]
  4: w_rms       per-tensor parameter RMS norm sqrt(mean(w^2))
  5: g_rms       per-tensor gradient RMS norm sqrt(mean(g^2))
  6..6+K-1: s_k  carried per-parameter state slots (start at 0)
to `1 + K` scalar `(1,)` outputs:
  0: dw          additive parameter update (w <- w + dw)
  1..K: s_k'     next carried state slots

Because coordinates sit along the leading batch axis, one compiled forward pass updates
every parameter of any network simultaneously in vectorized PyTorch regardless of how the
network's topology or tensor shapes evolve, while `w_rms` and `g_rms` also unlock
per-tensor norm-scaled optimizers such as LARS, LAMB, and tensor gradient clipping.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from multiprocessing import get_context
from pathlib import Path
import random

import torch

from substrate.graph import (
    RULE_BASE_INPUTS, RULE_BASE_INPUTS_EXT, Builder, Graph, check_rule, compile_graph, decode,
    encode, init_params, rule_arity, rule_shapes,
)


def sgd_rule(lr: float = 1e-2, *, n_base: int = RULE_BASE_INPUTS) -> Graph:
    """Stateless (K=0) vanilla gradient descent: dw = -lr * g."""
    b = Builder(*rule_shapes(0, n_base=n_base)[0])
    dw = b.add("mul", b.const(-lr), b.input(1))
    return b.graph(dw)


def sign_sgd_rule(lr: float = 3e-3) -> Graph:
    """Stateless (K=0) SignSGD: dw = -lr * sign(g) via hard `where` switch."""
    b = Builder(*rule_shapes(0)[0])
    sign_g = b.add("where", b.input(1), b.const(1.0), b.const(-1.0))
    dw = b.add("mul", b.const(-lr), sign_g)
    return b.graph(dw)


def lars_rule(lr: float = 1e-2, trust: float = 1.0, weight_decay: float = 1e-2,
              eps: float = 1e-8) -> Graph:
    """Stateless (K=0) LARS-style layer-wise RMS-scaled SGD using `w_rms` and `g_rms`."""
    b = Builder(*rule_shapes(0)[0])
    w, g, w_rms, g_rms = b.input(0), b.input(1), b.input(4), b.input(5)
    scale = b.add("div", b.add("mul", b.const(trust), b.add("add", w_rms, b.const(eps))),
                  b.add("add", g_rms, b.add("mul", b.const(weight_decay), w_rms)))
    eff_g = b.add("add", g, b.add("mul", b.const(weight_decay), w))
    dw = b.add("mul", b.const(-lr), b.add("mul", scale, eff_g))
    return b.graph(dw)


def momentum_rule(lr: float = 1e-2, beta: float = 0.9) -> Graph:
    """1-state (K=1) exact PyTorch SGD with momentum: m' = beta * m + g, dw = -lr * m'."""
    b = Builder(*rule_shapes(1)[0])
    g, m = b.input(1), b.input(6)
    m_next = b.add("add", b.add("mul", b.const(beta), m), g)
    dw = b.add("mul", b.const(-lr), m_next)
    return b.graph(dw, m_next)


def rmsprop_rule(lr: float = 1e-2, beta: float = 0.99, eps: float = 1e-8) -> Graph:
    """1-state (K=1) exact RMSProp: v' = beta * v + (1 - beta) * g^2."""
    b = Builder(*rule_shapes(1)[0])
    g, v = b.input(1), b.input(6)
    v_next = b.add("add", b.add("mul", b.const(beta), v),
                   b.add("mul", b.const(1.0 - beta), b.add("mul", g, g)))
    denom = b.add("add", b.add("sqrt", v_next), b.const(eps))
    dw = b.add("mul", b.const(-lr), b.add("div", g, denom))
    return b.graph(dw, v_next)


def lion_rule(lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.99,
              weight_decay: float = 1e-2) -> Graph:
    """1-state (K=1) exact Lion optimizer: sign-interpolated momentum with decoupled decay."""
    b = Builder(*rule_shapes(1)[0])
    w, g, m = b.input(0), b.input(1), b.input(6)
    interp = b.add("add", b.add("mul", b.const(beta1), m), b.add("mul", b.const(1.0 - beta1), g))
    sign_u = b.add("where", interp, b.const(1.0), b.const(-1.0))
    dw = b.add("mul", b.const(-lr), b.add("add", sign_u, b.add("mul", b.const(weight_decay), w)))
    m_next = b.add("add", b.add("mul", b.const(beta2), m), b.add("mul", b.const(1.0 - beta2), g))
    return b.graph(dw, m_next)


def adam_rule(lr: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999,
              eps: float = 1e-8, *, n_base: int = RULE_BASE_INPUTS) -> Graph:
    """2-state (K=2) exact bias-corrected Adam built from the generic primitives.

    Supports both legacy 6-base (`n_base=6`) and extended 10-base (`n_base=10`, exposing
    `loss, loss_delta, hebb, post_sq` lazily for hybrid/gradient-free co-evolution).
    """
    b = Builder(*rule_shapes(2, n_base=n_base)[0])
    g, step, m, v = b.input(1), b.input(2), b.input(n_base), b.input(n_base + 1)
    m_next = b.add("add", b.add("mul", b.const(beta1), m), b.add("mul", b.const(1.0 - beta1), g))
    v_next = b.add("add", b.add("mul", b.const(beta2), v),
                   b.add("mul", b.const(1.0 - beta2), b.add("mul", g, g)))
    bc1 = b.add("sub", b.const(1.0), b.add("exp", b.add("mul", step, b.const(math.log(beta1)))))
    bc2 = b.add("sub", b.const(1.0), b.add("exp", b.add("mul", step, b.const(math.log(beta2)))))
    m_hat = b.add("div", m_next, bc1)
    v_hat = b.add("div", v_next, bc2)
    denom = b.add("add", b.add("sqrt", v_hat), b.const(eps))
    dw = b.add("mul", b.const(-lr), b.add("div", m_hat, denom))
    return b.graph(dw, m_next, v_next)


def adamw_rule(lr: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999,
               eps: float = 1e-8, weight_decay: float = 1e-2) -> Graph:
    """2-state (K=2) exact decoupled AdamW: Adam update minus lr * weight_decay * w."""
    b = Builder(*rule_shapes(2)[0])
    w, g, step, m, v = b.input(0), b.input(1), b.input(2), b.input(6), b.input(7)
    m_next = b.add("add", b.add("mul", b.const(beta1), m), b.add("mul", b.const(1.0 - beta1), g))
    v_next = b.add("add", b.add("mul", b.const(beta2), v),
                   b.add("mul", b.const(1.0 - beta2), b.add("mul", g, g)))
    bc1 = b.add("sub", b.const(1.0), b.add("exp", b.add("mul", step, b.const(math.log(beta1)))))
    bc2 = b.add("sub", b.const(1.0), b.add("exp", b.add("mul", step, b.const(math.log(beta2)))))
    m_hat = b.add("div", m_next, bc1)
    v_hat = b.add("div", v_next, bc2)
    denom = b.add("add", b.add("sqrt", v_hat), b.const(eps))
    adam_dw = b.add("mul", b.const(-lr), b.add("div", m_hat, denom))
    dw = b.add("sub", adam_dw, b.add("mul", b.const(lr * weight_decay), w))
    return b.graph(dw, m_next, v_next)


def lamb_rule(lr: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999,
              eps: float = 1e-8, weight_decay: float = 1e-2) -> Graph:
    """2-state (K=2) LAMB-style trust-ratio AdamW using per-tensor `w_rms`."""
    b = Builder(*rule_shapes(2)[0])
    w, g, step, w_rms, m, v = b.input(0), b.input(1), b.input(2), b.input(4), b.input(6), b.input(7)
    m_next = b.add("add", b.add("mul", b.const(beta1), m), b.add("mul", b.const(1.0 - beta1), g))
    v_next = b.add("add", b.add("mul", b.const(beta2), v),
                   b.add("mul", b.const(1.0 - beta2), b.add("mul", g, g)))
    bc1 = b.add("sub", b.const(1.0), b.add("exp", b.add("mul", step, b.const(math.log(beta1)))))
    bc2 = b.add("sub", b.const(1.0), b.add("exp", b.add("mul", step, b.const(math.log(beta2)))))
    m_hat = b.add("div", m_next, bc1)
    v_hat = b.add("div", v_next, bc2)
    step_dir = b.add("add", b.add("div", m_hat, b.add("add", b.add("sqrt", v_hat), b.const(eps))),
                     b.add("mul", b.const(weight_decay), w))
    trust = b.add("add", w_rms, b.const(0.1))
    dw = b.add("mul", b.const(-lr), b.add("mul", trust, step_dir))
    return b.graph(dw, m_next, v_next)


def oja_rule(lr: float = 1e-2) -> Graph:
    """Stateless (K=0, 10-base) exact Oja's PCA / normalized Hebbian plasticity (ZERO backward()!):
      dw = lr * (hebb - post_sq * w)
    """
    b = Builder(*rule_shapes(0, n_base=RULE_BASE_INPUTS_EXT)[0])
    w, hebb, post_sq = b.input(0), b.input(8), b.input(9)
    dw = b.add("mul", b.const(lr), b.add("sub", hebb, b.add("mul", post_sq, w)))
    return b.graph(dw)


def hebbian_three_factor_rule(lr: float = 1e-2, decay: float = 0.9,
                              weight_decay: float = 1e-2) -> Graph:
    """1-state (K=1, 10-base) exact 3-factor reward-modulated Hebbian plasticity (ZERO backward()!):
      e' = decay * e + hebb
      dw = lr * (-loss_delta * e' - weight_decay * post_sq * w)
    """
    b = Builder(*rule_shapes(1, n_base=RULE_BASE_INPUTS_EXT)[0])
    w, loss_delta, hebb, post_sq, e = b.input(0), b.input(7), b.input(8), b.input(9), b.input(10)
    e_next = b.add("add", b.add("mul", b.const(decay), e), hebb)
    mod = b.add("mul", b.add("mul", b.const(-1.0), loss_delta), e_next)
    reg = b.add("mul", b.const(weight_decay), b.add("mul", post_sq, w))
    dw = b.add("mul", b.const(lr), b.add("sub", mod, reg))
    return b.graph(dw, e_next)


def spsa_perturbation_rule(lr: float = 1e-2, sigma: float = 0.05) -> Graph:
    """1-state (K=1, 10-base) exact 2-step zeroth-order SPSA / Weight-Perturbation (ZERO backward()!):
      - Probe step  (abs(s) <= 0): eps = sigma * sign(noise(w)); dw = +eps; s' = eps
      - Update step (abs(s) >  0): dw = -s - (lr / sigma^2) * loss_delta * s; s' = 0
    """
    b = Builder(*rule_shapes(1, n_base=RULE_BASE_INPUTS_EXT)[0])
    w, loss_delta, s = b.input(0), b.input(7), b.input(10)
    eps = b.add("mul", b.const(sigma), b.add("where", b.add("noise", w), b.const(1.0), b.const(-1.0)))
    is_update = b.add("abs", s)
    coeff = b.add("add", b.const(1.0), b.add("mul", b.const(lr / (sigma * sigma)), loss_delta))
    upd_dw = b.add("mul", b.const(-1.0), b.add("mul", coeff, s))
    dw = b.add("where", is_update, upd_dw, eps)
    s_next = b.add("where", is_update, b.const(0.0), eps)
    return b.graph(dw, s_next)


def hebbian_start_rule(lr: float = 1e-2) -> Graph:
    """Minimal stateless (K=0, 10-base) gradient-free starter: dw = -lr * loss_delta * hebb."""
    b = Builder(*rule_shapes(0, n_base=RULE_BASE_INPUTS_EXT)[0])
    dw = b.add("mul", b.const(-lr), b.add("mul", b.input(7), b.input(8)))
    return b.graph(dw)


def rollout_check(rule: Graph, *, steps: int = 5) -> bool:
    """Fast multi-step finiteness check on synthetic 6-base or 10-base variable-state rule rollouts."""
    try:
        n_states = check_rule(rule)
        n_base, _ = rule_arity(rule)
        run = compile_graph(rule)
        r_params = init_params(rule, torch.Generator().manual_seed(0))
        gen = torch.Generator().manual_seed(1)
        w = torch.randn(4, 1, generator=gen)
        states = [torch.zeros(4, 1) for _ in range(n_states)]
        prev_l = 1.5
        with torch.no_grad():
            for s in range(1, steps + 1):
                g = torch.zeros(4, 1) if s == steps else torch.randn(4, 1, generator=gen) * 0.5
                t_t = torch.tensor([[float(s)]])
                p_t = torch.tensor([[float(s) / 100.0]])
                w_rms = torch.full((4, 1), math.sqrt(float((w * w).mean().item())))
                g_rms = torch.full((4, 1), math.sqrt(float((g * g).mean().item())))
                r_ins = [w, g, t_t, p_t, w_rms, g_rms]
                if n_base >= RULE_BASE_INPUTS_EXT:
                    cur_l = max(0.05, prev_l - 0.15)
                    r_ins.extend([
                        torch.tensor([[cur_l]]),
                        torch.tensor([[cur_l - prev_l]]),
                        torch.randn(4, 1, generator=gen) * 0.25,
                        torch.rand(4, 1, generator=gen) * 0.5,
                    ])
                    prev_l = cur_l
                r_ins.extend(states)
                outs = run(r_params, r_ins, gen)
                if any(not torch.isfinite(o).all() for o in outs):
                    return False
                if outs[0].abs().max().item() > 1e4 or any(o.abs().max().item() > 1e6 for o in outs[1:]):
                    return False
                w = w + outs[0].expand(4, 1)
                states = [o.expand(4, 1) for o in outs[1:]]
                if not torch.isfinite(w).all() or w.abs().max().item() > 1e4:
                    return False
    except (RuntimeError, ValueError, IndexError, TypeError, KeyError):
        return False
    return True


_RULE_CACHE: dict = {}


def _meta_suite(data_seed: int):
    if data_seed not in _RULE_CACHE:
        from substrate.tasks import pattern_task
        from substrate.witnesses import convolution, recurrent
        _RULE_CACHE[data_seed] = (
            [pattern_task(data_seed, train_examples=256),
             pattern_task(data_seed + 1000, train_examples=256)],
            convolution(20, 5, 16, 2),
            recurrent(20, 16, 2),
        )
    return _RULE_CACHE[data_seed]


def _output_inputs(rule: Graph, out_idx: int) -> set[int]:
    """Input indices that transitively feed output `out_idx`."""
    seen, stack = set(), [out_idx]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(rule.nodes[i].inputs)
    return {rule.nodes[i].attrs["index"] for i in seen if rule.nodes[i].op == "input"}


def _rule_features(rule: Graph) -> int:
    """Generic structural signature for rule MAP-Elites: state count + extra-signal usage."""
    _, n_states = rule_arity(rule)
    dw_ins = _output_inputs(rule, rule.outputs[0])
    uses_extra = bool(dw_ins - {1})
    return min(n_states, 3) * 2 + int(uses_extra)


def _rule_ops(rule: Graph) -> set[str]:
    ops = {n.op for n in rule.nodes}
    for body in rule.bodies.values():
        ops.update(n.op for n in body.nodes)
    return ops


def _rule_age_layer(age: int) -> int:
    if age <= 1:
        return 0
    if age <= 4:
        return 1
    if age <= 9:
        return 2
    return 3


def _rule_innov_age(parent: Graph | None, child: Graph, parent_age: int) -> int:
    if parent is None:
        return 0
    _, p_k = rule_arity(parent)
    _, c_k = rule_arity(child)
    if (_rule_ops(child) - _rule_ops(parent)) or len(child.bodies) > len(parent.bodies) or c_k > p_k:
        return 0
    return parent_age + 1


def _rule_cell(metrics: dict) -> tuple[int, int, int]:
    return (min(metrics["nodes"] // 6, 3),
            int(metrics.get("features", 0)),
            _rule_age_layer(int(metrics.get("innov_age", 0))))


def evaluate_rule(job) -> dict:
    genome, data_seed, train_seed, steps, trainings = job
    torch.set_num_threads(1)
    from substrate.training import accuracy, loss, train
    rule = decode(genome)
    _, n_states = rule_arity(rule)
    datasets, conv, rnn = _meta_suite(data_seed)
    conv_loss = rnn_loss = conv_acc = rnn_acc = 0.0
    total = trainings * len(datasets)
    for d_i, data in enumerate(datasets):
        for k in range(trainings):
            t_seed = train_seed + 7_919_000 * k + 101 * d_i
            pc, _ = train(conv, *data["train"], steps=steps, seed=t_seed, rule=rule)
            cl = loss(conv, pc, *data["valid"])
            ca = accuracy(conv, pc, *data["valid"])
            if cl >= 1e8:
                return {"valid_loss": 1e9, "conv_loss": 1e9, "rnn_loss": 1e9,
                        "conv_valid_acc": 0.0, "rnn_valid_acc": 0.0,
                        "nodes": rule.complexity()["nodes"],
                        "states": n_states,
                        "features": _rule_features(rule)}
            pr, _ = train(rnn, *data["train"], steps=steps, seed=t_seed + 13, rule=rule)
            rl = loss(rnn, pr, *data["valid"])
            ra = accuracy(rnn, pr, *data["valid"])
            if rl >= 1e8:
                return {"valid_loss": 1e9, "conv_loss": cl, "rnn_loss": 1e9,
                        "conv_valid_acc": ca, "rnn_valid_acc": 0.0,
                        "nodes": rule.complexity()["nodes"],
                        "states": n_states,
                        "features": _rule_features(rule)}
            conv_loss += cl / total
            rnn_loss += rl / total
            conv_acc += ca / total
            rnn_acc += ra / total
    return {"valid_loss": 0.5 * (conv_loss + rnn_loss), "conv_loss": conv_loss, "rnn_loss": rnn_loss,
            "conv_valid_acc": conv_acc, "rnn_valid_acc": rnn_acc,
            "nodes": rule.complexity()["nodes"],
            "states": n_states,
            "features": _rule_features(rule)}


def search_rules(seed: int, *, candidates: int = 800, selection: bool = True, batch: int = 20,
                 workers: int = 8, steps: int = 250, verify_trainings: int = 5,
                 finalists: int = 8, policy: str = "genome",
                 parsimony: float = 0.0) -> dict:
    """Evolve a variable-state learning-rule Graph starting from stateless `sgd_rule(1e-2)`.

    Meta-trained strictly on `pattern_task` validation loss across `convolution` and
    `recurrent` architectures; held-out positions and unseen tasks/architectures never
    influence selection. By default (`policy="genome"`), each rule genome carries and
    mutates its own operator/crossover weights with no external bandit.
    """
    from substrate.mutation import (
        crossover_rule, default_op_weights, mutate_rule, policy_names,
    )
    rng = random.Random(seed)
    pool = get_context("spawn").Pool(workers) if workers > 1 else None
    graphs, records, archive, operators = [], [], {}, Counter()
    op_names = policy_names(rule_mode=True)
    op_trials = {name: 6.0 for name in op_names}
    op_wins = {name: 1.2 for name in op_names}
    use_verification = verify_trainings > 1 and candidates >= 120
    evals_used = 0
    challengers: list[int] = []

    def bandit_weights() -> dict[str, float]:
        return {name: 0.05 + op_wins[name] / op_trials[name] for name in op_names}

    def score_of(idx: int) -> float:
        rec = records[idx]
        return 0.5 * rec["valid_loss"] + 0.5 * rec["max_valid_loss"] + parsimony * rec["nodes"]

    def place(idx: int) -> bool:
        rec = records[idx]
        key = _rule_cell(rec)
        if key not in archive:
            archive[key] = idx
            return True
        inc = archive[key]
        if inc == idx:
            return False
        if rec["valid_loss"] < records[inc]["valid_loss"]:
            if use_verification and records[inc]["evals"] >= 2 and rec["evals"] < 2:
                if idx not in challengers:
                    challengers.append(idx)
                return False
            archive[key] = idx
            return True
        return False

    def eval_batch(new_items, reeval_ids):
        nonlocal evals_used
        jobs = []
        for k, (rule, _, _, _) in enumerate(new_items):
            jobs.append((encode(rule), seed, seed * 1_000_003 + evals_used + k, steps, 1))
        for idx in reeval_ids:
            t_seed = seed * 1_000_003 + 700_000 + idx * 97 + records[idx]["evals"] * 7919
            jobs.append((encode(graphs[idx]), seed, t_seed, steps, 1))
        evals_used += len(jobs)

        results = pool.map(evaluate_rule, jobs) if pool else [evaluate_rule(j) for j in jobs]
        new_res = results[:len(new_items)]
        reev_res = results[len(new_items):]

        for (rule, parent, second_parent, op), m in zip(new_items, new_res):
            p_graph = graphs[parent] if parent is not None else None
            p_age = records[parent].get("innov_age", 0) if parent is not None else 0
            rec = {"id": len(records), "parent": parent, "operator": op,
                   "evals": 1, "max_valid_loss": m["valid_loss"],
                   "innov_age": _rule_innov_age(p_graph, rule, p_age), **m}
            if second_parent is not None:
                rec["second_parent"] = second_parent
            graphs.append(rule)
            records.append(rec)
            operators[op] += 1
            place(rec["id"])
            if policy == "bandit" and parent is not None:
                ref = records[parent]["valid_loss"]
                if second_parent is not None:
                    ref = min(ref, records[second_parent]["valid_loss"])
                bucket = "crossover" if op.startswith("crossover") else op
                if bucket in op_trials:
                    op_trials[bucket] += 1.0
                    if m["valid_loss"] < ref - max(0.01, 0.05 * ref):
                        op_wins[bucket] += 1.0

        for idx, m in zip(reeval_ids, reev_res):
            rec = records[idx]
            n = rec["evals"]
            for field in ("valid_loss", "conv_loss", "rnn_loss", "conv_valid_acc", "rnn_valid_acc"):
                rec[field] = (rec[field] * n + m[field]) / (n + 1)
            rec["max_valid_loss"] = max(rec["max_valid_loss"], m["valid_loss"])
            rec["evals"] = n + 1
            place(idx)

    finalist_ids: list[int] = []
    try:
        start_rule = sgd_rule(1e-2, n_base=RULE_BASE_INPUTS_EXT)
        if policy == "genome":
            start_rule = Graph(start_rule.input_shapes, start_rule.nodes, start_rule.outputs,
                               start_rule.params, start_rule.bodies,
                               op_weights=default_op_weights(op_names))
        eval_batch([(start_rule, None, None, "start")], [])
        start_loss = records[0]["valid_loss"]
        verify_threshold = start_loss
        reserve = finalists * (verify_trainings - 1) if use_verification else 0
        while evals_used + reserve < candidates:
            remaining = candidates - reserve - evals_used
            reeval_ids: list[int] = []
            if use_verification and selection and len(archive) >= 4:
                challengers[:] = [
                    cid for cid in challengers
                    if records[cid]["evals"] < 2
                    and records[cid]["valid_loss"] < verify_threshold
                    and records[cid]["valid_loss"] < records[archive[_rule_cell(records[cid])]]["valid_loss"]
                ]
                challengers.sort(key=lambda cid: records[cid]["valid_loss"])
                while challengers and len(reeval_ids) < 2 and len(reeval_ids) < remaining:
                    reeval_ids.append(challengers.pop(0))
                ranked = sorted(archive.values(), key=score_of)[:finalists]
                for idx in ranked:
                    if len(reeval_ids) >= 3 or len(reeval_ids) >= remaining:
                        break
                    if (records[idx]["evals"] < verify_trainings
                            and records[idx]["valid_loss"] < verify_threshold
                            and idx not in reeval_ids):
                        reeval_ids.append(idx)

            new_slots = min(batch - len(reeval_ids), remaining - len(reeval_ids))
            children, failures = [], 0
            best_loss = min(records[idx]["valid_loss"] for idx in archive.values())
            has_signal = selection and best_loss < verify_threshold
            b_weights = bandit_weights() if (policy == "bandit" and has_signal) else None
            ids = list(archive.values())
            elite_k = max(2, int(round(math.sqrt(len(ids)))))
            top_ids = sorted(ids, key=score_of)[:min(elite_k, len(ids))]

            while len(children) < max(0, new_slots):
                second_parent, result = None, None
                if selection:
                    parent = rng.choice(ids) if rng.random() < 0.5 else rng.choice(top_ids)
                else:
                    parent = rng.randrange(len(records))
                p_graph = graphs[parent]
                if policy == "genome":
                    gw = p_graph.op_weights or default_op_weights(op_names)
                    c_prob = gw.get("crossover", 1.0) / max(sum(gw.values()), 1e-6)
                else:
                    c_prob = 0.20 if has_signal else 0.0
                if has_signal and c_prob > 0 and len(ids) >= 2 and rng.random() < c_prob:
                    other = rng.choice(ids) if rng.random() < 0.5 else rng.choice(top_ids)
                    if other == parent:
                        other = rng.choice([i for i in ids if i != parent])
                    result = crossover_rule(rng, p_graph, graphs[other],
                                            evolve_policy=(policy == "genome"))
                    if result is not None:
                        second_parent = other
                if result is None:
                    result = mutate_rule(rng, p_graph,
                                         weights=b_weights if policy == "bandit" else None,
                                         evolve_policy=(policy == "genome"))
                if result is None:
                    failures += 1
                    if failures > 100:
                        raise RuntimeError("rule mutation repeatedly failed")
                    continue
                children.append((result[0], parent, second_parent, result[1]))
            if not children and not reeval_ids:
                break
            eval_batch(children, reeval_ids)

        if use_verification and finalists > 0:
            pool_ids = set(archive.values()) | set(challengers) if selection else set(range(len(records)))
            finalist_ids = sorted(pool_ids, key=score_of)[:finalists]
            while evals_used < candidates:
                pending = [idx for idx in finalist_ids if records[idx]["evals"] < verify_trainings]
                if not pending:
                    break
                eval_batch([], pending[:min(batch, candidates - evals_used)])
    finally:
        if pool:
            pool.close()
            pool.join()

    best_id = min(finalist_ids, key=score_of) if finalist_ids else min(range(len(records)), key=lambda i: records[i]["valid_loss"])
    best = {**records[best_id], "selection_score": score_of(best_id)}
    lineage, cur = [], best
    while cur["parent"] is not None:
        lineage.append(cur["operator"])
        cur = records[cur["parent"]]
    rep_weights = graphs[best_id].op_weights if policy == "genome" else bandit_weights()
    return {"seed": seed, "selection": selection, "policy": policy, "candidates": len(records),
            "evals_used": evals_used, "steps": steps, "winner": best,
            "winner_genome": encode(graphs[best_id]), "winner_lineage": lineage[::-1],
            "archive_cells": len(archive), "operators": dict(operators),
            "operator_weights": {k: round(v, 4) for k, v in (rep_weights or {}).items()}}


def confirm_rule(rule_genome: dict, *, steps: int = 250, seeds: tuple[int, ...] = (100, 101, 102, 103, 104)) -> dict:
    """Evaluate a learning rule zero-shot on 4 (architecture, task) suites on fresh seeds."""
    from substrate.reachability import attention_ladder
    from substrate.tasks import content_lookup_keys_task, pattern_order_task, pattern_task
    from substrate.training import accuracy, loss, train
    from substrate.witnesses import convolution, recurrent, windows

    rule = decode(rule_genome)
    b = Builder((23,))
    h = b.add("relu", b.linear(windows(b, b.input(), 23, 5), "det", 5, 16))
    pos = b.add("mul", b.add("index", h, axis=0), b.const(1.0 / 23.0))
    conv_idx = b.graph(b.linear(b.add("reduce", b.add("mul", h, pos), kind="sum", axis=0), "o", 16, 3))

    suites = [
        ("conv_pattern", convolution(20, 5, 16, 2), lambda s: pattern_task(s, train_examples=256)),
        ("rnn_pattern", recurrent(20, 16, 2), lambda s: pattern_task(s, train_examples=256)),
        ("attn_lookup_keys", attention_ladder(split_inputs=True)["attention"],
         lambda s: content_lookup_keys_task(s, train_examples=512, split_inputs=True)),
        ("conv_idx_order", conv_idx, lambda s: pattern_order_task(s, train_examples=256)),
    ]
    out = {}
    for name, net, task_fn in suites:
        vls, hos = [], []
        for s in seeds:
            d = task_fn(s)
            p, _ = train(net, *d["train"], steps=steps, seed=s, rule=rule)
            vls.append(loss(net, p, *d["valid"]))
            hos.append(accuracy(net, p, *d["held_out"]))
        out[name] = {
            "valid_loss_mean": sum(vls) / len(seeds),
            "held_out_mean": sum(hos) / len(seeds),
            "held_out_min": min(hos),
        }
    out["mean_all_4"] = sum(out[k]["held_out_mean"] for k, _, _ in suites) / 4.0
    out["mean_unseen_transfer"] = 0.5 * (out["attn_lookup_keys"]["held_out_mean"]
                                         + out["conv_idx_order"]["held_out_mean"])
    return out


# =============================================================================
# Milestone 6-3: Pure Gradient-Free & Discrete-Reward Learning-Rule Evolution
# =============================================================================


_GF_CACHE: dict = {}


def _discrete_zero_one_loss(outputs: list[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
    """100% non-differentiable hard-argmax 0/1 error rate (zero gradients; PyTorch Adam fails)."""
    return (outputs[0].argmax(dim=-1) != targets).float().mean()


def _compact_grounded_net() -> Graph:
    from substrate.world import N_OBJECTS, OBJECT_FEAT_DIM, REL_UTT_LEN, REL_VOCAB_SIZE
    b = Builder((REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM))
    u = b.add("reduce", b.input(0), kind="mean", axis=0)
    q = b.linear(u, "q", REL_VOCAB_SIZE, OBJECT_FEAT_DIM)
    q2 = b.add("reshape", q, shape=[OBJECT_FEAT_DIM, 1])
    sc = b.add("matmul", b.input(1), q2)
    return b.graph(b.add("reshape", sc, shape=[N_OBJECTS]))


def _nonlinear_grounded_net() -> Graph:
    from substrate.world import N_OBJECTS, OBJECT_FEAT_DIM, REL_UTT_LEN, REL_VOCAB_SIZE
    b = Builder((REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM))
    u = b.add("reduce", b.input(0), kind="mean", axis=0)
    h = b.add("tanh", b.linear(u, "h", REL_VOCAB_SIZE, 12))
    q = b.linear(h, "q", 12, OBJECT_FEAT_DIM)
    q2 = b.add("reshape", q, shape=[OBJECT_FEAT_DIM, 1])
    sc = b.add("matmul", b.input(1), q2)
    return b.graph(b.add("reshape", sc, shape=[N_OBJECTS]))


def _unseen_mlp_binary_task(seed: int) -> tuple[Graph, dict]:
    b = Builder((6,))
    h = b.add("tanh", b.linear(b.input(0), "h1", 6, 8))
    net = b.graph(b.linear(h, "h2", 8, 2))
    gen = torch.Generator().manual_seed(seed * 997 + 17)
    def _split(n):
        x = torch.randn(n, 6, generator=gen)
        score = x[:, 0] * x[:, 1] - 0.8 * x[:, 2] + 0.5 * x[:, 3]
        return [x], (score > 0).long()
    return net, {"train": _split(128), "valid": _split(128), "held_out": _split(256)}


def _discrete_gf_suite(data_seed: int):
    if data_seed not in _GF_CACHE:
        from substrate.world import (
            HELD_OUT_COMBOS, TRAIN_COMBOS_DISJOINT, VALID_COMBOS, _make_grounded_rel_split,
        )
        all_c = TRAIN_COMBOS_DISJOINT | VALID_COMBOS | HELD_OUT_COMBOS
        d1 = {
            "train": _make_grounded_rel_split(data_seed * 100 + 1, 256,
                                              allowed_combos=TRAIN_COMBOS_DISJOINT, rel_fraction=0.0),
            "valid": _make_grounded_rel_split(data_seed * 100 + 2, 256,
                                              allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                              required_combos=VALID_COMBOS, rel_fraction=0.0),
            "held_out": _make_grounded_rel_split(data_seed * 100 + 3, 500,
                                                 allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                 rel_fraction=0.0),
        }
        d2 = {
            "train": _make_grounded_rel_split(data_seed * 100 + 11, 256,
                                              allowed_combos=TRAIN_COMBOS_DISJOINT, rel_fraction=0.0),
            "valid": _make_grounded_rel_split(data_seed * 100 + 12, 256,
                                              allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                              required_combos=VALID_COMBOS, rel_fraction=0.0),
            "held_out": _make_grounded_rel_split(data_seed * 100 + 13, 500,
                                                 allowed_combos=all_c, required_combos=HELD_OUT_COMBOS,
                                                 rel_fraction=0.0),
        }
        _GF_CACHE[data_seed] = ([d1, d2], _compact_grounded_net())
    return _GF_CACHE[data_seed]


def evaluate_rule_discrete_gf(job) -> dict:
    genome, data_seed, train_seed, steps, trainings = job
    torch.set_num_threads(1)
    from substrate.training import _rule_input_flags, accuracy, train
    rule = decode(genome)
    if _rule_input_flags(rule)["use_grad"]:
        return {"valid_loss": 1e9, "valid_acc": 0.0, "nodes": rule.complexity()["nodes"],
                "states": rule_arity(rule)[1], "features": _rule_features(rule)}
    _, n_states = rule_arity(rule)
    datasets, net = _discrete_gf_suite(data_seed)
    v_acc = 0.0
    total = trainings * len(datasets)
    for d_i, data in enumerate(datasets):
        for k in range(trainings):
            t_seed = train_seed + 7_919_000 * k + 101 * d_i
            p, tl = train(net, *data["train"], steps=steps, batch=256, seed=t_seed,
                          loss_fn=_discrete_zero_one_loss, rule=rule, full_batch=True)
            if not math.isfinite(tl):
                return {"valid_loss": 1e9, "valid_acc": 0.0, "nodes": rule.complexity()["nodes"],
                        "states": n_states, "features": _rule_features(rule)}
            v_acc += accuracy(net, p, *data["valid"]) / total
    return {"valid_loss": 1.0 - v_acc, "valid_acc": v_acc,
            "nodes": rule.complexity()["nodes"], "states": n_states,
            "features": _rule_features(rule)}


def search_rules_discrete_gf(seed: int, *, start_gf: str = "hebbian", candidates: int = 400,
                             selection: bool = True, batch: int = 20, workers: int = 10,
                             steps: int = 600, verify_trainings: int = 3, finalists: int = 6) -> dict:
    """Pure gradient-free (`forbid_grad=True`, ZERO `backward()`) learning-rule evolution
    on non-differentiable discrete 0/1 grounded-language action rewards."""
    from substrate.mutation import (
        crossover_rule, default_op_weights, mutate_rule, policy_names,
    )
    from substrate.training import _rule_input_flags

    rng = random.Random(seed)
    pool = get_context("spawn").Pool(workers) if workers > 1 else None
    graphs, records, archive, operators = [], [], {}, Counter()
    op_names = policy_names(rule_mode=True)
    use_verification = verify_trainings > 1 and candidates >= 60
    evals_used = 0
    challengers: list[int] = []

    def score_of(idx: int) -> float:
        rec = records[idx]
        return 0.5 * rec["valid_loss"] + 0.5 * rec["max_valid_loss"]

    def place(idx: int) -> bool:
        rec = records[idx]
        key = _rule_cell(rec)
        if key not in archive:
            archive[key] = idx
            return True
        inc = archive[key]
        if inc == idx:
            return False
        if rec["valid_loss"] < records[inc]["valid_loss"]:
            if use_verification and records[inc]["evals"] >= 2 and rec["evals"] < 2:
                if idx not in challengers:
                    challengers.append(idx)
                return False
            archive[key] = idx
            return True
        return False

    def eval_batch(new_items, reeval_ids):
        nonlocal evals_used
        jobs = [(encode(rule), seed, seed * 1_000_003 + evals_used + k, steps, 1)
                for k, (rule, _, _, _) in enumerate(new_items)]
        jobs.extend((encode(graphs[idx]), seed,
                     seed * 1_000_003 + 700_000 + idx * 97 + records[idx]["evals"] * 7919, steps, 1)
                    for idx in reeval_ids)
        evals_used += len(jobs)
        results = pool.map(evaluate_rule_discrete_gf, jobs) if pool else [evaluate_rule_discrete_gf(j) for j in jobs]
        for (rule, parent, second_parent, op), m in zip(new_items, results[:len(new_items)]):
            p_graph = graphs[parent] if parent is not None else None
            p_age = records[parent].get("innov_age", 0) if parent is not None else 0
            rec = {"id": len(records), "parent": parent, "operator": op,
                   "evals": 1, "max_valid_loss": m["valid_loss"],
                   "innov_age": _rule_innov_age(p_graph, rule, p_age), **m}
            if second_parent is not None:
                rec["second_parent"] = second_parent
            graphs.append(rule)
            records.append(rec)
            operators[op] += 1
            place(rec["id"])
        for idx, m in zip(reeval_ids, results[len(new_items):]):
            rec = records[idx]
            n = rec["evals"]
            rec["valid_loss"] = (rec["valid_loss"] * n + m["valid_loss"]) / (n + 1)
            rec["valid_acc"] = (rec["valid_acc"] * n + m["valid_acc"]) / (n + 1)
            rec["max_valid_loss"] = max(rec["max_valid_loss"], m["valid_loss"])
            rec["evals"] = n + 1
            place(idx)

    finalist_ids: list[int] = []
    try:
        init_r = (spsa_perturbation_rule(0.10, 0.05) if start_gf == "spsa" else hebbian_start_rule(0.05))
        init_r = Graph(init_r.input_shapes, init_r.nodes, init_r.outputs,
                       init_r.params, init_r.bodies, op_weights=default_op_weights(op_names))
        eval_batch([(init_r, None, None, "start")], [])
        start_loss = records[0]["valid_loss"]
        reserve = finalists * (verify_trainings - 1) if use_verification else 0
        while evals_used + reserve < candidates:
            remaining = candidates - reserve - evals_used
            reeval_ids: list[int] = []
            if use_verification and selection and len(archive) >= 4:
                ranked = sorted(archive.values(), key=score_of)[:finalists]
                for idx in ranked:
                    if len(reeval_ids) >= 2 or len(reeval_ids) >= remaining:
                        break
                    if records[idx]["evals"] < verify_trainings and records[idx]["valid_loss"] < start_loss:
                        reeval_ids.append(idx)
            new_slots = min(batch - len(reeval_ids), remaining - len(reeval_ids))
            children, failures = [], 0
            ids = list(archive.values())
            top_ids = sorted(ids, key=score_of)[:min(6, len(ids))]
            has_signal = selection and min(records[i]["valid_loss"] for i in ids) < start_loss
            while len(children) < max(0, new_slots):
                second_parent, result = None, None
                parent = (rng.choice(ids) if rng.random() < 0.6 else rng.choice(top_ids)) if selection else rng.randrange(len(records))
                p_graph = graphs[parent]
                if has_signal and len(ids) >= 2 and rng.random() < 0.15:
                    other = rng.choice([i for i in ids if i != parent] or [parent])
                    if other != parent:
                        cx = crossover_rule(rng, p_graph, graphs[other], evolve_policy=True)
                        if cx is not None and not _rule_input_flags(cx[0])["use_grad"]:
                            result, second_parent = cx, other
                if result is None:
                    result = mutate_rule(rng, p_graph, evolve_policy=True, forbid_grad=True)
                if result is None:
                    failures += 1
                    if failures > 100:
                        break
                    continue
                children.append((result[0], parent, second_parent, result[1]))
            if not children and not reeval_ids:
                break
            eval_batch(children, reeval_ids)
        if use_verification and finalists > 0:
            pool_ids = set(archive.values()) | set(challengers) if selection else set(range(len(records)))
            finalist_ids = sorted(pool_ids, key=score_of)[:finalists]
            while evals_used < candidates:
                pending = [i for i in finalist_ids if records[i]["evals"] < verify_trainings]
                if not pending:
                    break
                eval_batch([], pending[:min(batch, candidates - evals_used)])
    finally:
        if pool:
            pool.close()
            pool.join()

    best_id = min(finalist_ids, key=score_of) if finalist_ids else min(range(len(records)), key=lambda i: records[i]["valid_loss"])
    best = {**records[best_id], "selection_score": score_of(best_id)}
    lineage, cur = [], best
    while cur["parent"] is not None:
        lineage.append(cur["operator"])
        cur = records[cur["parent"]]
    return {"seed": seed, "mode": "discrete_gf", "start_gf": start_gf, "selection": selection,
            "candidates": len(records), "evals_used": evals_used, "steps": steps,
            "winner": best, "winner_genome": encode(graphs[best_id]),
            "winner_lineage": lineage[::-1], "archive_cells": len(archive), "operators": dict(operators)}


def confirm_rule_discrete_gf(rule_genome: dict, *, steps: int = 600,
                             seeds: tuple[int, ...] = (100, 101, 102, 103, 104)) -> dict:
    """Confirm a pure gradient-free rule zero-shot on 3 strictly unseen non-differentiable
    discrete 0/1 hard-argmax tasks (verifying literally ZERO `backward()` calls!)."""
    from substrate.training import _rule_input_flags, accuracy, train
    from substrate.world import (
        HELD_OUT_COMBOS, TRAIN_COMBOS_DISJOINT, VALID_COMBOS, _make_grounded_rel_split,
    )
    rule = decode(rule_genome)
    assert not _rule_input_flags(rule)["use_grad"], "discrete_gf confirmation requires gradient-free rule"
    all_c = TRAIN_COMBOS_DISJOINT | VALID_COMBOS | HELD_OUT_COMBOS
    g_lin = _compact_grounded_net()
    g_nl = _nonlinear_grounded_net()

    res: dict = {}
    for name, net in (("grounded_unseen_combos", g_lin), ("unseen_nl_grounded", g_nl)):
        vas, hos = [], []
        for s in seeds:
            tr = _make_grounded_rel_split(s * 100 + 1, 256, allowed_combos=TRAIN_COMBOS_DISJOINT, rel_fraction=0.0)
            va = _make_grounded_rel_split(s * 100 + 2, 256, allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                          required_combos=VALID_COMBOS, rel_fraction=0.0)
            ho = _make_grounded_rel_split(s * 100 + 3, 500, allowed_combos=all_c,
                                          required_combos=HELD_OUT_COMBOS, rel_fraction=0.0)
            p, _ = train(net, *tr, steps=steps, batch=256, seed=s, loss_fn=_discrete_zero_one_loss,
                         rule=rule, full_batch=True)
            vas.append(accuracy(net, p, *va))
            hos.append(accuracy(net, p, *ho))
        res[name] = {"valid_mean": sum(vas) / len(seeds), "held_out_mean": sum(hos) / len(seeds),
                     "held_out_min": min(hos)}

    mlp_vas, mlp_hos = [], []
    for s in seeds:
        net_m, d_m = _unseen_mlp_binary_task(s)
        p, _ = train(net_m, *d_m["train"], steps=steps, batch=128, seed=s, loss_fn=_discrete_zero_one_loss,
                     rule=rule, full_batch=True)
        mlp_vas.append(accuracy(net_m, p, *d_m["valid"]))
        mlp_hos.append(accuracy(net_m, p, *d_m["held_out"]))
    res["unseen_mlp_binary"] = {"valid_mean": sum(mlp_vas) / len(seeds),
                                "held_out_mean": sum(mlp_hos) / len(seeds),
                                "held_out_min": min(mlp_hos)}
    res["mean_all_3"] = sum(res[k]["held_out_mean"] for k in ("grounded_unseen_combos", "unseen_nl_grounded", "unseen_mlp_binary")) / 3.0
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("standard", "discrete_gf"), default="standard")
    parser.add_argument("--start-gf", choices=("hebbian", "spsa"), default="hebbian")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--candidates", type=int, default=800)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--no-control", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output file already exists")
    torch.set_num_threads(1)
    runs = []
    for seed in args.seeds:
        for selection in ((True,) if args.no_control else (True, False)):
            if args.mode == "discrete_gf":
                run = search_rules_discrete_gf(seed, start_gf=args.start_gf, candidates=args.candidates,
                                               selection=selection, workers=args.workers, steps=args.steps)
                run["confirmation"] = confirm_rule_discrete_gf(run["winner_genome"], steps=args.steps)
                runs.append(run)
                c = run["confirmation"]
                print(f"seed {seed} gf({args.start_gf}) sel {selection}: meta_acc={run['winner']['valid_acc']:.3f} "
                      f"nodes={run['winner']['nodes']} K={run['winner']['states']} | "
                      f"grnd_unseen={c['grounded_unseen_combos']['held_out_mean']:.3f} "
                      f"nl_grnd={c['unseen_nl_grounded']['held_out_mean']:.3f} "
                      f"mlp_bin={c['unseen_mlp_binary']['held_out_mean']:.3f} | "
                      f"mean3={c['mean_all_3']:.3f}", flush=True)
            else:
                run = search_rules(seed, candidates=args.candidates, selection=selection,
                                   workers=args.workers, steps=args.steps)
                run["confirmation"] = confirm_rule(run["winner_genome"], steps=args.steps)
                runs.append(run)
                c = run["confirmation"]
                print(f"seed {seed} sel {selection}: meta_loss={run['winner']['valid_loss']:.4f} "
                      f"nodes={run['winner']['nodes']} | "
                      f"conv={c['conv_pattern']['held_out_mean']:.3f} "
                      f"rnn={c['rnn_pattern']['held_out_mean']:.3f} "
                      f"attn(unseen)={c['attn_lookup_keys']['held_out_mean']:.3f} "
                      f"order(unseen)={c['conv_idx_order']['held_out_mean']:.3f} | "
                      f"mean4={c['mean_all_4']:.3f}", flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main()
