"""Archive search over tensor-graph structures on the flat-input pattern task.

Every candidate is trained from scratch on a small training set and scored by
validation loss at the trained positions. Accuracy at unseen positions is
recorded for analysis and never used to choose parents or the winner.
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

from substrate.evo_common import (
    EvalJob, advance_alps, config_fingerprint, decode_archive, encode_archive,
    encode_rng_state, load_checkpoint, load_param_cache, merge_finalists_by_sig,
    restore_rng_state, save_checkpoint, save_param_cache, select_distinct_by_sig,
    upsert_hall, validate_checkpoint_config,
)
from substrate.graph import (
    RULE_BASE_INPUTS_EXT, Body, Builder, Graph, Node, check, decode, encode, resolve, trace_shapes,
)
from substrate.mutation import (
    crossover, default_op_weights, mutate, policy_names,
)
from substrate.rules import adam_rule, sgd_rule
from substrate.tasks import (
    content_lookup_keys_task, content_lookup_task, lookup_task, multihop_task, pattern_order_task,
    pattern_task, pattern_xor_task, unsegmented_lookup_task,
)
from substrate.training import accuracy, bounded_loss, example_losses, run_metadata, train
from substrate.natural_world import (
    natural_dialogue_mem_task, natural_dialogue_task, natural_memory_task,
    natural_vision_lang_task,
)
from substrate.world import (
    grounded_clarify_task, grounded_dialogue_task, grounded_prod_task,
    grounded_rel_task, grounded_vocab_task,
)


_DATA: dict = {}


def _data(seed: int, examples: int, task: str = "pattern") -> dict:
    key = (task, seed, examples)
    if key not in _DATA:
        if task == "pattern":
            _DATA[key] = pattern_task(seed, train_examples=examples)
        elif task == "pattern_xor":
            _DATA[key] = pattern_xor_task(seed, train_examples=examples)
        elif task == "pattern_order":
            _DATA[key] = pattern_order_task(seed, train_examples=examples)
        elif task == "lookup":
            _DATA[key] = {
                "train": lookup_task(seed * 1000, examples),
                "valid": lookup_task(seed * 1000 + 1, 1000),
                "held_out": lookup_task(seed * 1000 + 2, 1000),
            }
        elif task == "content_lookup":
            _DATA[key] = content_lookup_task(seed, train_examples=examples, split_inputs=False)
        elif task == "content_lookup_split":
            _DATA[key] = content_lookup_task(seed, train_examples=examples, split_inputs=True)
        elif task == "content_lookup_keys":
            _DATA[key] = content_lookup_keys_task(seed, train_examples=examples, split_inputs=True)
        elif task == "unsegmented_lookup":
            _DATA[key] = unsegmented_lookup_task(seed, train_examples=examples)
        elif task == "grounded_rel":
            _DATA[key] = grounded_rel_task(seed, train_examples=examples)
        elif task == "grounded_vocab":
            _DATA[key] = grounded_vocab_task(seed, train_examples=examples)
        elif task == "grounded_prod":
            _DATA[key] = grounded_prod_task(seed, train_examples=examples)
        elif task == "grounded_dialogue":
            _DATA[key] = grounded_dialogue_task(seed, train_examples=examples)
        elif task == "grounded_clarify":
            _DATA[key] = grounded_clarify_task(seed, train_examples=examples)
        elif task == "multihop":
            _DATA[key] = multihop_task(seed, train_examples=examples)
        elif task == "natural_vision_lang":
            _DATA[key] = natural_vision_lang_task(seed, train_examples=examples)
        elif task == "natural_dialogue":
            _DATA[key] = natural_dialogue_task(seed, train_examples=examples)
        elif task == "natural_dialogue_mem":
            _DATA[key] = natural_dialogue_mem_task(seed, train_examples=examples)
        elif task == "natural_memory":
            _DATA[key] = natural_memory_task(seed, train_examples=examples)
        else:
            raise ValueError(f"unknown task {task!r}")
    return _DATA[key]


def struct_bucket(graph: Graph) -> int:
    """Legacy op-named structural archive axis (kept only for A/B comparison):
    0 = flat, 1 = rank>=2, 2 = scan, 3 = matmul.
    """
    ops = {n.op for n in graph.nodes}
    for body in graph.bodies.values():
        ops.update(n.op for n in body.nodes)
    if "matmul" in ops:
        return 3
    if "scan" in ops:
        return 2
    if any(len(s) >= 2 for s in trace_shapes(graph)):
        return 1
    return 0


def generic_descriptor(graph: Graph) -> tuple[int, int]:
    """Op-name-free topological/geometric archive descriptor:
    (max_rank capped at 3, join_bin over multi-input DAG nodes + callable bodies).
    """
    max_rank = min(max((len(s) for s in trace_shapes(graph)), default=0), 3)
    joins = sum(1 for n in graph.nodes if len(n.inputs) >= 2) + len(graph.bodies)
    join_bin = 0 if joins == 0 else (1 if joins == 1 else (2 if joins <= 3 else 3))
    return max_rank, join_bin


def behavior_hash(case_losses: list[float]) -> int:
    """4-bit op-name-free behavioral fingerprint via Walsh-Hadamard signs of centered case losses."""
    if not case_losses or any(v >= 1e8 for v in case_losses):
        return 0
    mean = sum(case_losses) / len(case_losses)
    centered = [v - mean for v in case_losses]
    if max(abs(v) for v in centered) < 1e-5:
        return 0
    bits = 0
    for b in range(4):
        mask = 1 << b
        proj = sum(v if (i & mask) else -v for i, v in enumerate(centered))
        if proj > 0.0:
            bits |= mask
    return bits


def _alps_layer(age: int, age_gap: int = 25) -> int:
    """3 geometric True-ALPS generational age layers scaled strictly by `age_gap`."""
    if age < age_gap:
        return 0
    if age < 3 * age_gap:
        return 1
    return 2


def _node_band(nodes: int) -> int:
    """4 compact-to-large graph size bands so lean stepping stones stay protected while
    multi-output and sequence-emitting graphs can grow cleanly up to `max_nodes = 64`."""
    if nodes <= 16:
        return 0
    if nodes <= 32:
        return 1
    if nodes <= 48:
        return 2
    return 3


def _norm_behavior(case_losses: list[float]) -> list[float] | None:
    """Zero-mean unit-norm behavioral vector over per-example validation losses."""
    if not case_losses or any(v >= 1e8 for v in case_losses):
        return None
    mean = sum(case_losses) / len(case_losses)
    centered = [v - mean for v in case_losses]
    norm = math.sqrt(sum(v * v for v in centered))
    if norm < 1e-6:
        return None
    return [v / norm for v in centered]


def _l2_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _refresh_novelty(existing: list[int], candidate_ids: list[int], ref_ids: set[int],
                     case_losses: dict[int, list[float]], records: list[dict], *,
                     max_loss: float, max_size: int = 16, k: int = 5) -> list[int]:
    """Select up to `max_size` behaviorally novel stepping stones by k-NN distance in
    standardized per-example validation loss space (completely op-name-free)."""
    pool = []
    seen = set()
    for idx in list(existing) + list(candidate_ids):
        if idx in seen or records[idx]["valid_loss"] > max_loss:
            continue
        vec = _norm_behavior(case_losses.get(idx, []))
        if vec is not None:
            seen.add(idx)
            pool.append((idx, vec))
    if not pool:
        return []
    refs = []
    for rid in ref_ids | seen:
        vec = _norm_behavior(case_losses.get(rid, []))
        if vec is not None:
            refs.append((rid, vec))
    scored = []
    for idx, vec in pool:
        dists = sorted(_l2_dist(vec, rvec) for rid, rvec in refs if rid != idx)
        nov = sum(dists[:k]) / max(len(dists[:k]), 1) if dists else 1.0
        scored.append((nov, -records[idx]["valid_loss"], idx, vec))
    scored.sort(reverse=True)
    chosen: list[int] = []
    chosen_vecs: list[list[float]] = []
    for _, _, idx, vec in scored:
        if all(_l2_dist(vec, cv) >= 0.15 for cv in chosen_vecs):
            chosen.append(idx)
            chosen_vecs.append(vec)
            if len(chosen) >= max_size:
                break
    return chosen


def evaluate(job) -> dict:
    if isinstance(job, EvalJob):
        genome, data_seed, train_seed, steps = job.genome, job.data_seed, job.train_seed, job.steps
        examples, trainings, task = job.examples, job.trainings, job.task
        parent_params, early_stop = job.parent_params, job.early_stop
        return_params, ecological_fitness = job.return_params, job.ecological_fitness
    else:
        parent_params = None
        early_stop = False
        return_params = False
        ecological_fitness = False
        if len(job) == 6:
            genome, data_seed, train_seed, steps, examples, trainings = job
            task = "pattern"
        elif len(job) == 7:
            genome, data_seed, train_seed, steps, examples, trainings, task = job
        elif len(job) == 10:
            (genome, data_seed, train_seed, steps, examples, trainings, task,
             parent_params, early_stop, return_params) = job
        else:
            (genome, data_seed, train_seed, steps, examples, trainings, task,
             parent_params, early_stop, return_params, ecological_fitness) = job
    torch.set_num_threads(1)
    graph, data = decode(genome), _data(data_seed, examples, task)
    env = data.get("env")
    totals = {"valid_loss": 0.0, "valid_accuracy": 0.0, "held_out_accuracy": 0.0}
    last_params = None
    agg_cases: list[float] | None = None
    for k in range(trainings):
        init_parent = parent_params if (k == 0 and parent_params is not None) else None
        params, tr_loss = train(graph, *data["train"], steps=steps, seed=train_seed + 7_919_000 * k,
                                parent_params=init_parent, env=env, early_stop=early_stop)
        if not math.isfinite(tr_loss):
            max_rank, join_bin = generic_descriptor(graph)
            return {"valid_loss": 1e9, "valid_accuracy": 0.0, "held_out_accuracy": 0.0,
                    **graph.complexity(), "struct": struct_bucket(graph),
                    "max_rank": max_rank, "join_bin": join_bin, "behavior": 0, "_cases": [],
                    "inherit_scale": float(graph.inherit_scale)}
        raw_vl = bounded_loss(graph, params, *data["valid"], env=env)
        va = accuracy(graph, params, *data["valid"], env=env)
        vl = ((1.0 - va) + 0.1 * raw_vl) if ecological_fitness else raw_vl
        totals["valid_loss"] += vl / trainings
        totals["valid_accuracy"] += va / trainings
        totals["held_out_accuracy"] += accuracy(graph, params, *data["held_out"], env=env) / trainings
        cases = example_losses(graph, params, *data["valid"], limit=64, env=env)
        agg_cases = cases if agg_cases is None else [a + b for a, b in zip(agg_cases, cases)]
        last_params = params
    mean_cases = [v / trainings for v in agg_cases] if agg_cases else []
    max_rank, join_bin = generic_descriptor(graph)
    result = {**totals, **graph.complexity(), "struct": struct_bucket(graph),
              "max_rank": max_rank, "join_bin": join_bin,
              "behavior": behavior_hash(mean_cases),
              "_cases": mean_cases,
              "inherit_scale": float(graph.inherit_scale)}
    if return_params and last_params is not None:
        result["_params"] = {k: v.detach().clone() for k, v in last_params.items()}
    return result


def start(length: int | list[tuple[int, ...]] | tuple[tuple[int, ...], ...] = 20,
          n_out: int = 2,
          output_shapes: list[tuple[int, ...]] | None = None) -> Graph:
    """The smallest valid graph: one minimal linear layer per input summing to each required
    output shape. Whenever a rank-2 input already matches a 1D output's leading axis (`s[0] == n_out`),
    a shared per-element projection `(M, C) -> (M, 1) -> (M,)` is strictly smaller (by factor `M`)
    and preserves element/spatial correspondence without any task-specific assumptions."""
    if output_shapes is None:
        if isinstance(length, int):
            b = Builder((length,))
            return b.graph(b.linear(b.input(), "p0", length, n_out))
        shapes = [tuple(s) for s in length]
        b = Builder(*shapes)
        terms = []
        for i, s in enumerate(shapes):
            if len(s) == 2 and s[0] == n_out:
                h = b.add("reshape", b.linear(b.input(i), f"p{i}", s[-1], 1), shape=[n_out])
            else:
                h = b.linear(b.input(i), f"p{i}", s[-1], n_out)
                for _ in range(len(s) - 1):
                    h = b.add("reduce", h, kind="mean", axis=0)
            terms.append(h)
        out = terms[0]
        for term in terms[1:]:
            out = b.add("add", out, term)
        return b.graph(out)

    shapes = [(length,)] if isinstance(length, int) else [tuple(s) for s in length]
    b = Builder(*shapes)
    outs = []
    for o_idx, out_sh in enumerate(output_shapes):
        flat_out = math.prod(out_sh)
        terms = []
        for i, s in enumerate(shapes):
            pname = f"p{i}" if o_idx == 0 else f"p{o_idx}_{i}"
            if len(out_sh) == 1 and len(s) == 2 and s[0] == out_sh[0]:
                h = b.add("reshape", b.linear(b.input(i), pname, s[-1], 1), shape=[out_sh[0]])
            else:
                h = b.linear(b.input(i), pname, s[-1], flat_out)
                for _ in range(len(s) - 1):
                    h = b.add("reduce", h, kind="mean", axis=0)
            terms.append(h)
        summed = terms[0]
        for term in terms[1:]:
            summed = b.add("add", summed, term)
        if len(out_sh) > 1:
            summed = b.add("reshape", summed, shape=list(out_sh))
        outs.append(summed)
    return b.graph(*outs)


def cell(metrics: dict) -> tuple[int, int, int]:
    return (int(math.log2(max(metrics["parameters"], 1))) // 2,
            int(metrics.get("max_rank", 1)),
            int(metrics.get("join_bin", 0)))


def _archive_key(rec: dict, graph: Graph, generation: int, age_gap: int = 25) -> tuple:
    """Single-cell True-ALPS MAP-Elites key: zero op names, zero multi-cell colonization,
    preserving generational age, parameter capacity (`log2(params)//2`), compact `node_band`,
    tensor rank, and multi-input sensory connectivity."""
    age = max(0, generation - int(rec.get("origin_gen", 0)))
    layer = _alps_layer(age, age_gap=age_gap)
    p_band = min(int(math.log2(max(int(rec.get("parameters", 1)), 1))) // 2, 6)
    nb = _node_band(int(rec.get("nodes", 1)))
    mr = int(rec.get("max_rank", 1))
    n_in = len(graph.input_shapes)
    all_in = int(len({n.attrs["index"] for n in graph.nodes if n.op == "input"}) == n_in) if n_in > 1 else 0
    return ("alps", layer, p_band, nb, mr, all_in)


def _lexicase_pick(rng: random.Random, ids: list[int], case_losses: dict[int, list[float]]) -> int:
    """Epsilon-lexicase parent selection over per-example validation losses (op-name-free)."""
    pool = [i for i in ids if i in case_losses and case_losses[i]]
    if len(pool) <= 1:
        return rng.choice(ids)
    n_cases = len(case_losses[pool[0]])
    order = rng.sample(range(n_cases), k=min(8, n_cases))
    for c in order:
        vals = [case_losses[i][c] for i in pool]
        best = min(vals)
        sv = sorted(vals)
        med = sv[len(sv) // 2]
        devs = sorted(abs(v - med) for v in vals)
        eps = max(0.05, devs[len(devs) // 2])
        narrowed = [i for i, v in zip(pool, vals) if v <= best + eps]
        if narrowed:
            pool = narrowed
        if len(pool) <= 1:
            break
    return rng.choice(pool)


def _pick_parent(rng: random.Random, archive: dict, records: list[dict], *,
                 focused: bool, top_k: int | None, score_fn,
                 case_losses: dict[int, list[float]] | None = None,
                 novelty_ids: list[int] | None = None,
                 hall_ids: list[int] | None = None,
                 has_signal: bool = False) -> int:
    ids = list(set(archive.values()))
    if not focused or not ids:
        return rng.choice(ids) if ids else 0

    # Equal 4-way symmetric role balance (zero hand-tuned mixture probabilities):
    #   0: young Layer-0 lineages, 1: behavioral novelty / lexicase, 2: uniform archive, 3: top-sqrt(N) elites.
    young_ids = [idx for key, idx in archive.items() if key[0] == "alps" and key[1] == 0]
    nov_pool = list(novelty_ids or [])
    role = rng.randrange(4)
    if role == 0 and young_ids:
        return rng.choice(young_ids)
    if role == 1:
        if nov_pool and rng.random() < 0.5:
            return rng.choice(nov_pool)
        combined = list(set(ids) | set(nov_pool))
        if case_losses and len(combined) >= 2:
            return _lexicase_pick(rng, combined, case_losses)
        return rng.choice(combined)
    if role == 3 and has_signal:
        elite_pool = list(set(ids) | set(hall_ids or []))
        elite_k = top_k if top_k is not None else max(2, int(round(math.sqrt(len(elite_pool)))))
        return rng.choice(sorted(elite_pool, key=score_fn)[:min(elite_k, len(elite_pool))])
    return rng.choice(ids)


def harvest_library(run_paths: list[Path], output: Path | None = None) -> list:
    """Deterministically extract all unique non-trivial evolved `Body` modules from
    `selection=True` winners in completed run archives (zero human curation, topology only)."""
    seen: set[str] = set()
    bodies: list = []
    for path in run_paths:
        runs = json.loads(Path(path).read_text())
        for run in runs:
            if not run.get("selection", True):
                continue
            genome = run.get("winner_genome", {})
            for body_enc in genome.get("bodies", {}).values():
                nodes_enc, out_idx = body_enc
                if not nodes_enc or nodes_enc[out_idx][0] == "input":
                    continue
                key = json.dumps(body_enc, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    bodies.append(body_enc)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(bodies, indent=1))
    return bodies


def load_library(path: Path) -> list[Body]:
    raw = json.loads(Path(path).read_text())
    return [Body([Node(op, tuple(ins), dict(attrs)) for op, ins, attrs in nodes_enc], out_idx)
            for nodes_enc, out_idx in raw]


def _node_sig(node: Node, *, include_floats: bool) -> tuple:
    attrs = []
    for k, v in sorted(node.attrs.items()):
        if isinstance(v, list):
            attrs.append((k, tuple(v)))
        elif isinstance(v, float) and not include_floats:
            continue
        else:
            attrs.append((k, v))
    return (node.op, node.inputs, tuple(attrs))


def _rule_sig(rule: Graph | None) -> tuple | None:
    if rule is None:
        return None
    bodies = tuple(
        (name, body.output, tuple(_node_sig(n, include_floats=True) for n in body.nodes))
        for name, body in sorted(rule.bodies.items())
    )
    return (
        len(rule.input_shapes),
        tuple(rule.outputs),
        tuple(_node_sig(n, include_floats=True) for n in rule.nodes),
        bodies,
    )


def _topo_sig(graph: Graph) -> tuple:
    """Architecture topology signature ignoring rule, inherit_scale, op_weights, and float constants."""
    nodes = tuple(_node_sig(n, include_floats=False) for n in graph.nodes)
    bodies = tuple(
        (name, body.output, tuple(_node_sig(n, include_floats=False) for n in body.nodes))
        for name, body in sorted(graph.bodies.items())
    )
    params = tuple((name, p.shape) for name, p in sorted(graph.params.items()))
    return (nodes, tuple(graph.outputs), bodies, params)


def _select_distinct_topologies(ids: set[int] | list[int], graphs: list[Graph],
                                score_fn, limit: int) -> list[int]:
    """Pick up to `limit` best-scoring candidates with at most one per architecture topology."""
    return select_distinct_by_sig(ids, lambda i: _topo_sig(graphs[i]), score_fn, limit, allow_overflow=True)


def _merge_finalists(verified_ids: set[int] | list[int], candidate_pool: set[int] | list[int],
                     graphs: list[Graph], verified_score_fn, screen_score_fn, limit: int) -> list[int]:
    """Combine proven from-scratch elites (`verified_ids`) with top unverified challengers
    (`candidate_pool`) so unverified inherited screens can never evict verified architectures."""
    return merge_finalists_by_sig(verified_ids, candidate_pool, lambda i: _topo_sig(graphs[i]),
                                  verified_score_fn, screen_score_fn, limit)


def search(seed: int, *, candidates: int = 2000, selection: bool = True, batch: int = 20,
           workers: int = 8, steps: int = 1000, screen_steps: int | None = None,
           examples: int = 128, trainings: int = 1,
           top_k: int | None = None, allow_compound: bool = False,
           evolve_inheritance: bool = False, evolve_rule: bool = True, start_rule: str = "adam",
           early_stop: bool = True, verify_trainings: int = 5, finalists: int = 12,
           parsimony: float = 0.0, seed_library: list[Body] | None = None,
           ecological_fitness: bool = False,
           control_mode: str = "random_walk",
           checkpoint_path: Path | None = None, checkpoint_every: int = 10,
           resume: bool = False, max_generations: int | None = None,
           task: str = "pattern") -> dict:
    """Pure-atomic one-base-system archive search with True ALPS generational layers,
    compact-graph protection, behavioral novelty, strictly proper Brier selection,
    equal-step-budget multi-fidelity screening (`screen_steps`), per-genome evolvable
    mutation policies, co-evolving `Graph` learning rules, and from-scratch noisy-elite
    verification — all counted inside the declared total gradient-step budget.

    When `selection=False`:
      - `control_mode="random_walk"` (default): blind random-mutation baseline.
      - `control_mode="selection_only"`: matched control keeping ALPS archive structure,
        Layer-0 restarts, crossover, module sharing, and verification cadence identical
        while replacing all fitness-based decisions with uniform random choices.
    """
    if control_mode not in ("random_walk", "selection_only"):
        raise ValueError(f"invalid control_mode {control_mode!r}; expected 'random_walk' or 'selection_only'")
    matched_ctrl = (not selection and control_mode == "selection_only")
    rng = random.Random(seed)
    pool = get_context("spawn").Pool(workers) if workers > 1 else None
    graphs, records, archive, operators = [], [], {}, Counter()
    trained_params: dict[int, dict[str, torch.Tensor]] = {}
    case_losses: dict[int, list[float]] = {}
    sample = _data(seed, examples, task)
    env = sample.get("env")
    train_x, train_y = sample["train"]
    if env is not None:
        init_graph = start(env["input_shapes"], output_shapes=env["output_shapes"])
    else:
        n_out = int(train_y.max().item()) + 1
        if isinstance(train_x, (list, tuple)):
            init_graph = start([tuple(t.shape[1:]) for t in train_x], n_out)
        else:
            init_graph = start(int(train_x.shape[1]), n_out)
    if evolve_rule:
        init_graph.rule = (sgd_rule(1e-2, n_base=RULE_BASE_INPUTS_EXT)
                           if start_rule == "sgd"
                           else adam_rule(1e-2, n_base=RULE_BASE_INPUTS_EXT))

    state_io = env.get("state_io") if env is not None else None
    op_names = policy_names(allow_compound=allow_compound, evolve_rule=evolve_rule,
                            has_state=state_io is not None)
    init_graph.op_weights = default_op_weights(op_names)

    total_budget = candidates * trainings
    step_budget = total_budget * steps
    adaptive_screen = (screen_steps is None)
    if screen_steps is None:
        eff_screen = max(1, steps // 4) if (steps >= 16 and candidates >= 200) else steps
    elif screen_steps <= 0 or screen_steps >= steps:
        eff_screen = steps
    else:
        eff_screen = screen_steps
    multi_fidelity = eff_screen < steps
    use_verification = verify_trainings > 1 and total_budget >= 200
    trainings_used = 0
    steps_used = 0
    challengers: list[int] = []
    novelty_ids: list[int] = []
    hall_of_fame: list[int] = []
    verified_hall: list[int] = []
    sig_cache: dict[int, tuple] = {}
    generation = 0
    est_gens = max(step_budget // max(batch * eff_screen * trainings, 1), 1)
    age_gap = max(5, int(round(math.sqrt(est_gens))))
    screen_verified = 0
    screen_confirmed = 0
    start_loss = math.inf
    seeded_bodies = list(seed_library or [])

    def topo_sig_of(idx: int) -> tuple:
        sig = sig_cache.get(idx)
        if sig is None:
            sig = _topo_sig(graphs[idx])
            sig_cache[idx] = sig
        return sig

    def screen_score(idx: int) -> float:
        rec = records[idx]
        return rec["screen_loss"] + parsimony * rec["nodes"]

    def archive_score(idx: int) -> float:
        rec = records[idx]
        return 0.5 * rec["valid_loss"] + 0.5 * rec["max_valid_loss"] + parsimony * rec["nodes"]

    def active_population() -> set[int]:
        return set(archive.values())

    def _upsert_hall(target_hall: list[int], idx: int, score_fn) -> None:
        upsert_hall(target_hall, idx, topo_sig_of, score_fn, max(finalists * 2, 24))

    def update_hall(idx: int) -> None:
        _upsert_hall(hall_of_fame, idx, screen_score if multi_fidelity else archive_score)
        if records[idx]["full_evals"] > 0:
            _upsert_hall(verified_hall, idx, archive_score)

    def add_observation(idx: int, metrics: dict) -> None:
        rec = records[idx]
        if multi_fidelity and rec["full_evals"] == 0:
            for field in ("valid_loss", "valid_accuracy", "held_out_accuracy"):
                rec[field] = metrics[field]
            rec["screen_loss"] = metrics["valid_loss"]
            rec["max_valid_loss"] = metrics["valid_loss"]
            rec["full_evals"] = 1
            rec["evals"] = 1
            new_cases = metrics.get("_cases")
            if new_cases:
                case_losses[idx] = new_cases
                rec["behavior"] = behavior_hash(new_cases)
            return
        n = rec["full_evals"] if multi_fidelity else rec["evals"]
        for field in ("valid_loss", "valid_accuracy", "held_out_accuracy"):
            rec[field] = (rec[field] * n + metrics[field]) / (n + 1)
        if multi_fidelity:
            rec["screen_loss"] = rec["valid_loss"]
        new_cases = metrics.get("_cases")
        if new_cases and idx in case_losses and len(case_losses[idx]) == len(new_cases):
            case_losses[idx] = [(a * n + b) / (n + 1) for a, b in zip(case_losses[idx], new_cases)]
            rec["behavior"] = behavior_hash(case_losses[idx])
        rec["max_valid_loss"] = max(rec["max_valid_loss"], metrics["valid_loss"])
        rec["full_evals"] = n + 1
        rec["evals"] = n + 1

    def prune_param_cache() -> None:
        keep = (set(archive.values()) | set(challengers) | set(novelty_ids)
                | set(hall_of_fame) | set(verified_hall) | {0})
        for stale_id in list(trained_params):
            if stale_id not in keep:
                del trained_params[stale_id]
        for stale_id in list(case_losses):
            if stale_id not in keep:
                del case_losses[stale_id]

    def place_in_archive(idx: int) -> bool:
        rec = records[idx]
        key = _archive_key(rec, graphs[idx], generation, age_gap=age_gap)
        if key not in archive:
            archive[key] = idx
            return True
        inc = archive[key]
        if inc == idx:
            return False
        if matched_ctrl:
            if rng.random() < 0.5:
                archive[key] = idx
                return True
            return False
        cmp_field = "screen_loss" if multi_fidelity else "valid_loss"
        if rec[cmp_field] < records[inc][cmp_field]:
            # Protect a multi-eval verified incumbent from single-seed noise in single-fidelity mode.
            if not multi_fidelity and use_verification and records[inc]["evals"] >= 2 and rec["evals"] < 2:
                if idx not in challengers:
                    challengers.append(idx)
                return False
            archive[key] = idx
            return True
        return False

    def advance_alps_layers() -> bool:
        """Age all ALPS incumbents upward; flush Layer 0 every `age_gap` generations."""
        if not (selection or matched_ctrl):
            return False
        return advance_alps(
            archive,
            lambda idx: _archive_key(records[idx], graphs[idx], generation, age_gap=age_gap),
            place_in_archive, generation, age_gap,
        )

    ckpt_config = {
        "kind": "search", "seed": seed, "task": task, "candidates": candidates,
        "selection": selection, "control_mode": control_mode, "batch": batch,
        "steps": steps, "screen_steps": screen_steps, "examples": examples,
        "trainings": trainings, "top_k": top_k, "allow_compound": allow_compound,
        "evolve_inheritance": evolve_inheritance, "evolve_rule": evolve_rule,
        "start_rule": start_rule, "early_stop": early_stop,
        "verify_trainings": verify_trainings, "finalists": finalists,
        "parsimony": parsimony, "ecological_fitness": ecological_fitness,
        "seed_library_size": len(seeded_bodies),
    }

    def _save_ckpt() -> None:
        if checkpoint_path is None:
            return
        save_checkpoint(checkpoint_path, {
            "version": 2, "kind": "search",
            "config": ckpt_config, "config_fingerprint": config_fingerprint(ckpt_config),
            "generation": generation, "trainings_used": trainings_used,
            "steps_used": steps_used, "eff_screen": eff_screen,
            "multi_fidelity": multi_fidelity,
            "screen_verified": screen_verified, "screen_confirmed": screen_confirmed,
            "start_loss": start_loss if math.isfinite(start_loss) else None,
            "graphs": [encode(g) for g in graphs],
            "records": records,
            "archive": encode_archive(archive),
            "case_losses": {str(k): v for k, v in case_losses.items()},
            "novelty_ids": novelty_ids, "hall_of_fame": hall_of_fame,
            "verified_hall": verified_hall, "challengers": challengers,
            "operators": dict(operators),
            "rng_state": encode_rng_state(rng),
        })
        if evolve_inheritance:
            save_param_cache(checkpoint_path, trained_params)

    def eval_batch(new_items, reeval_ids):
        nonlocal trainings_used, steps_used, novelty_ids, eff_screen, multi_fidelity
        nonlocal screen_verified, screen_confirmed
        jobs = []
        for k, (graph, parent, _, _, _) in enumerate(new_items):
            t_seed = seed * 1_000_003 + trainings_used + k * trainings
            # Any child whose learning rule differs from its weight-donor parent must train from
            # scratch so broken or tiny-step mutated rules cannot coast on parent weights.
            rule_changed = (parent is not None
                            and _rule_sig(graph.rule) != _rule_sig(graphs[parent].rule))
            p_weights = (trained_params.get(parent)
                         if (evolve_inheritance and parent is not None
                             and graph.inherit_scale > 0.0 and not rule_changed)
                         else None)
            want_params = evolve_inheritance and selection
            jobs.append(EvalJob(
                genome=encode(graph), data_seed=seed, train_seed=t_seed, steps=eff_screen,
                examples=examples, trainings=trainings, task=task, parent_params=p_weights,
                early_stop=early_stop and not multi_fidelity, return_params=want_params,
                ecological_fitness=ecological_fitness,
            ))
        offset = len(new_items) * trainings
        want_verify_params = evolve_inheritance and selection
        for k, idx in enumerate(reeval_ids):
            t_seed = seed * 1_000_003 + 700_000 + idx * 97 + records[idx]["full_evals"] * 7919
            # Verification always trains from scratch for full `steps` without early stopping,
            # and returns fresh-trained weights to overwrite any stale inherited weight cache.
            jobs.append(EvalJob(
                genome=encode(graphs[idx]), data_seed=seed, train_seed=t_seed, steps=steps,
                examples=examples, trainings=1, task=task, parent_params=None,
                early_stop=False, return_params=want_verify_params,
                ecological_fitness=ecological_fitness,
            ))
        trainings_used += offset + len(reeval_ids)
        steps_used += offset * eff_screen + len(reeval_ids) * steps

        results = pool.map(evaluate, jobs) if pool else [evaluate(job) for job in jobs]
        new_results = results[:len(new_items)]
        reeval_results = results[len(new_items):]

        archive_ids = set(archive.values())
        archive_losses = sorted(records[idx]["screen_loss"] for idx in archive_ids)
        median_loss = archive_losses[len(archive_losses) // 2] if archive_losses else math.inf

        new_ids: list[int] = []
        for (graph, parent, second_parent, operator, origin_gen), metrics in zip(new_items, new_results):
            cached = metrics.pop("_params", None)
            cases = metrics.pop("_cases", None)
            record = {"id": len(records), "parent": parent, "operator": operator,
                      "evals": 0 if multi_fidelity else trainings,
                      "full_evals": 0 if multi_fidelity else trainings,
                      "screen_loss": metrics["valid_loss"],
                      "max_valid_loss": metrics["valid_loss"],
                      "origin_gen": origin_gen, **metrics}
            if second_parent is not None:
                record["second_parent"] = second_parent
            graphs.append(graph)
            records.append(record)
            operators[operator] += 1
            new_ids.append(record["id"])
            if cases:
                case_losses[record["id"]] = cases
            place_in_archive(record["id"])
            update_hall(record["id"])
            if cached is not None:
                trained_params[record["id"]] = cached

        for idx, metrics in zip(reeval_ids, reeval_results):
            was_screen_only = (records[idx]["full_evals"] == 0)
            fresh_params = metrics.pop("_params", None)
            if want_verify_params:
                if fresh_params is not None:
                    trained_params[idx] = fresh_params
                else:
                    trained_params.pop(idx, None)
            add_observation(idx, metrics)
            metrics.pop("_cases", None)
            place_in_archive(idx)
            update_hall(idx)
            if adaptive_screen and multi_fidelity and was_screen_only and math.isfinite(start_loss):
                screen_verified += 1
                if metrics["valid_loss"] < start_loss:
                    screen_confirmed += 1
                if screen_verified >= 4:
                    if screen_confirmed * 2 < screen_verified:
                        eff_screen = min(steps, eff_screen * 2)
                        multi_fidelity = eff_screen < steps
                    screen_verified = 0
                    screen_confirmed = 0

        if selection and new_ids:
            # Viability-gated behavioral novelty: only non-broken stepping stones earn novelty slots.
            arch_vals = sorted(records[i]["screen_loss"] for i in set(archive.values()))
            med_val = arch_vals[len(arch_vals) // 2] if arch_vals else start_loss
            max_nov_loss = min(start_loss * 1.02, med_val * 1.08) if math.isfinite(start_loss) else 1e8
            novelty_ids = _refresh_novelty(
                novelty_ids, new_ids, set(archive.values()) | set(hall_of_fame),
                case_losses, records, max_loss=max_nov_loss, max_size=12,
            )
        prune_param_cache()

    finalist_ids: list[int] = []
    resumed = False
    try:
        if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = load_checkpoint(checkpoint_path)
            validate_checkpoint_config(ckpt, ckpt_config)
            generation = int(ckpt["generation"])
            trainings_used = int(ckpt["trainings_used"])
            steps_used = int(ckpt["steps_used"])
            eff_screen = int(ckpt["eff_screen"])
            multi_fidelity = bool(ckpt["multi_fidelity"])
            screen_verified = int(ckpt["screen_verified"])
            screen_confirmed = int(ckpt["screen_confirmed"])
            start_loss = math.inf if ckpt["start_loss"] is None else float(ckpt["start_loss"])
            graphs[:] = [decode(g) for g in ckpt["graphs"]]
            records[:] = ckpt["records"]
            archive.clear()
            archive.update(decode_archive(ckpt["archive"]))
            case_losses.clear()
            case_losses.update({int(k): v for k, v in ckpt["case_losses"].items()})
            novelty_ids[:] = list(ckpt["novelty_ids"])
            hall_of_fame[:] = list(ckpt["hall_of_fame"])
            verified_hall[:] = list(ckpt["verified_hall"])
            challengers[:] = list(ckpt["challengers"])
            operators.clear()
            operators.update(ckpt["operators"])
            restore_rng_state(rng, ckpt["rng_state"])
            if evolve_inheritance:
                trained_params.clear()
                trained_params.update(load_param_cache(checkpoint_path))
            resumed = True
        else:
            eval_batch([(init_graph, None, None, "start", 0)], [])
            start_loss = records[0]["screen_loss"]
        verify_threshold = start_loss
        reserve_steps = (finalists * (verify_trainings if multi_fidelity else (verify_trainings - 1)) * steps
                         if use_verification else 0)
        parent_score = screen_score if multi_fidelity else archive_score
        gens_this_call = 0
        while steps_used + reserve_steps + eff_screen * trainings <= step_budget:
            if max_generations is not None and gens_this_call >= max_generations:
                break
            generation += 1
            gens_this_call += 1
            restarted = advance_alps_layers()
            remaining_steps = step_budget - reserve_steps - steps_used
            reeval_ids: list[int] = []
            pop_ids = set(archive.values())
            if use_verification and selection and len(pop_ids) >= 4:
                if not multi_fidelity:
                    challengers[:] = [
                        cid for cid in challengers
                        if records[cid]["evals"] < 2
                        and records[cid]["valid_loss"] < verify_threshold
                        and (
                            _archive_key(records[cid], graphs[cid], generation, age_gap=age_gap) not in archive
                            or records[cid]["valid_loss"]
                            < records[archive[_archive_key(records[cid], graphs[cid], generation, age_gap=age_gap)]]["valid_loss"]
                        )
                    ]
                    challengers.sort(key=lambda cid: records[cid]["valid_loss"])
                    while challengers and len(reeval_ids) < 2 and (len(reeval_ids) + 1) * steps <= remaining_steps:
                        reeval_ids.append(challengers.pop(0))
                max_mid = 1 if multi_fidelity else 3
                ranked = _select_distinct_topologies(pop_ids | set(hall_of_fame), graphs, parent_score, finalists)
                for idx in ranked:
                    if len(reeval_ids) >= max_mid or (len(reeval_ids) + 1) * steps > remaining_steps:
                        break
                    if (records[idx]["full_evals"] < (2 if multi_fidelity else verify_trainings)
                            and records[idx]["screen_loss"] < verify_threshold
                            and idx not in reeval_ids):
                        reeval_ids.append(idx)
            elif use_verification and matched_ctrl and len(pop_ids) >= 4:
                # Matched selection-only control: identical mid-search verification cadence, random picks!
                max_mid = 1 if multi_fidelity else 3
                elig = [idx for idx in sorted(pop_ids)
                        if records[idx]["full_evals"] < (2 if multi_fidelity else verify_trainings)]
                rng.shuffle(elig)
                for idx in elig:
                    if len(reeval_ids) >= max_mid or (len(reeval_ids) + 1) * steps > remaining_steps:
                        break
                    reeval_ids.append(idx)

            avail_for_new = remaining_steps - len(reeval_ids) * steps
            new_slots = min(batch - len(reeval_ids), avail_for_new // (eff_screen * trainings))
            children, failures = [], 0
            active_ids = pop_ids | set(hall_of_fame)
            best_loss = min(records[idx]["screen_loss"] for idx in active_ids) if active_ids else start_loss
            has_signal = selection and best_loss < verify_threshold
            use_machinery = selection or matched_ctrl
            # Intra-run population library + optional cross-task non-curated evolved `call` library.
            own_bodies = ([b for idx in (pop_ids | set(novelty_ids))
                           for b in graphs[idx].bodies.values()
                           if b.nodes[b.output].op != "input"]
                          if use_machinery else [])
            body_library = (own_bodies + seeded_bodies) if (own_bodies or seeded_bodies) else None

            layer0_count = sum(1 for k in archive if k[0] == "alps" and k[1] == 0)
            fresh_quota = min(4, max(0, new_slots)) if (use_machinery and (restarted or layer0_count < 3)) else 0

            def _pick_matched_ctrl_parent() -> int:
                ids_m = sorted(pop_ids)
                if not ids_m:
                    return 0
                young_m = [idx for key, idx in archive.items() if key[0] == "alps" and key[1] == 0]
                if young_m and rng.randrange(4) == 0:
                    return rng.choice(young_m)
                return rng.choice(ids_m)

            while len(children) < max(0, new_slots):
                second_parent, result = None, None
                if len(children) < fresh_quota:
                    parent = 0
                    child_origin = generation
                    p_graph = graphs[0]
                else:
                    if selection:
                        parent = _pick_parent(rng, archive, records, focused=True, top_k=top_k,
                                              score_fn=parent_score, case_losses=case_losses,
                                              novelty_ids=novelty_ids,
                                              hall_ids=list(set(hall_of_fame) | set(verified_hall)),
                                              has_signal=has_signal)
                    elif matched_ctrl:
                        parent = _pick_matched_ctrl_parent()
                    else:
                        parent = rng.randrange(len(records))
                    p_graph = graphs[parent]
                    child_origin = generation if parent == 0 else records[parent]["origin_gen"]

                gw = p_graph.op_weights or default_op_weights(op_names)
                op_sum = sum(v for k, v in gw.items() if not k.startswith("_meta_"))
                c_prob = gw.get("crossover", 1.0) / max(op_sum, 1e-6)

                cx_pool = sorted(pop_ids | set(novelty_ids))
                cx_enabled = (has_signal if selection else matched_ctrl)
                if (len(children) >= fresh_quota and cx_enabled and c_prob > 0
                        and len(cx_pool) >= 2 and rng.random() < c_prob):
                    other = (_pick_parent(rng, archive, records, focused=True, top_k=top_k,
                                          score_fn=parent_score, case_losses=case_losses,
                                          novelty_ids=novelty_ids,
                                          hall_ids=list(set(hall_of_fame) | set(verified_hall)),
                                          has_signal=has_signal)
                             if selection else _pick_matched_ctrl_parent())
                    if other == parent:
                        others = [idx for idx in cx_pool if idx != parent]
                        other = rng.choice(others) if others else parent
                    if other != parent:
                        result = crossover(rng, p_graph, graphs[other],
                                           evolve_inheritance=evolve_inheritance,
                                           evolve_policy=True,
                                           policy_keys=op_names)
                        if result is not None:
                            second_parent = other
                            child_origin = min(child_origin, records[other]["origin_gen"])
                if result is None:
                    result = mutate(rng, p_graph,
                                    evolve_inheritance=evolve_inheritance,
                                    evolve_rule=evolve_rule,
                                    allow_compound=allow_compound,
                                    evolve_policy=True,
                                    body_library=body_library,
                                    state_io=state_io)
                if result is None:
                    failures += 1
                    if failures > 100:
                        raise RuntimeError("mutation repeatedly failed to produce a valid graph")
                    continue
                children.append((result[0], parent, second_parent, result[1], child_origin))
            if not children and not reeval_ids:
                break
            eval_batch(children, reeval_ids)
            if checkpoint_path is not None and checkpoint_every > 0 and (generation % checkpoint_every == 0):
                _save_ckpt()
        if checkpoint_path is not None and max_generations is not None:
            _save_ckpt()

        if use_verification and finalists > 0 and max_generations is None:
            if selection:
                candidate_pool = (set(archive.values()) | set(novelty_ids)
                                  | set(hall_of_fame) | set(challengers))
                finalist_ids = _merge_finalists(verified_hall, candidate_pool, graphs,
                                                archive_score, parent_score, finalists)
            else:
                seen_genomes, finalist_ids = set(), []
                for rec in sorted(records, key=lambda r: r["screen_loss"]):
                    key = repr(encode(graphs[rec["id"]]))
                    if key not in seen_genomes:
                        seen_genomes.add(key)
                        finalist_ids.append(rec["id"])
                        if len(finalist_ids) >= finalists:
                            break
            # Finish verifying finalists at full `steps` up to `verify_trainings` within step_budget.
            while steps_used + steps <= step_budget:
                pending = [idx for idx in finalist_ids if records[idx]["full_evals"] < verify_trainings]
                if not pending:
                    break
                take = pending[:min(batch, (step_budget - steps_used) // steps)]
                if not take:
                    break
                eval_batch([], take)
    finally:
        if pool:
            pool.close()
            pool.join()

    if finalist_ids:
        verified = [idx for idx in finalist_ids if records[idx]["full_evals"] > 0]
        pick_pool = verified if verified else finalist_ids
        best_id = min(pick_pool, key=archive_score)
        best = {**records[best_id], "selection_score": archive_score(best_id)}
    else:
        best = min(records, key=lambda r: r["valid_loss"])

    curve = []
    step_mark = max(100, (len(records) // 35) // 100 * 100) if len(records) > 4000 else 100
    for stop in range(step_mark, len(records) + 1, step_mark):
        leader = min(records[:stop], key=lambda r: r["screen_loss"])
        curve.append({"candidates": stop, "valid_loss": leader["valid_loss"],
                      "held_out_accuracy": leader["held_out_accuracy"]})
    lineage, current = [], best
    while current["parent"] is not None:
        lineage.append(current["operator"])
        current = records[current["parent"]]
    finalist_results = [
        {"id": idx, "evals": records[idx]["evals"], "nodes": records[idx]["nodes"],
         "parameters": records[idx]["parameters"], "valid_loss": records[idx]["valid_loss"],
         "valid_accuracy": records[idx]["valid_accuracy"],
         "held_out_accuracy": records[idx]["held_out_accuracy"],
         "selection_score": archive_score(idx)}
        for idx in finalist_ids
    ]
    inherit_counts = Counter(str(rec.get("inherit_scale", 0.0)) for rec in records)
    unique_archived = active_population()
    struct_counts = Counter(str(records[idx].get("struct", 0)) for idx in unique_archived)
    rep_weights = graphs[best["id"]].op_weights
    return {"seed": seed, "task": task, "selection": selection,
            "control_mode": ("selection" if selection else control_mode),
            "resumed": resumed, "trainings": trainings,
            "candidates": len(records), "trainings_used": trainings_used,
            "steps_used": steps_used, "step_budget": step_budget, "screen_steps": eff_screen,
            "seed_library_size": len(seeded_bodies),
            "top_k": top_k, "allow_compound": allow_compound,
            "evolve_inheritance": evolve_inheritance, "evolve_rule": evolve_rule,
            "start_rule": start_rule, "ecological_fitness": ecological_fitness,
            "early_stop": early_stop,
            "verify_trainings": verify_trainings if use_verification else 1,
            "finalists": len(finalist_results), "parsimony": parsimony,
            "steps": steps, "examples": examples,
            "metadata": run_metadata(),
            "winner": best, "winner_genome": encode(graphs[best["id"]]),
            "winner_lineage": lineage[::-1], "curve": curve, "archive_cells": len(unique_archived),
            "archive_by_struct": dict(struct_counts),
            "inherit_scales": dict(inherit_counts),
            "operators": dict(operators),
            "operator_weights": {k: round(v, 4) for k, v in (rep_weights or {}).items()},
            "finalist_results": finalist_results}


def _preserve_meta(src: Graph, nodes: list[Node], outputs: list[int],
                   params: dict, bodies: dict) -> Graph:
    """Rebuild an ablated/transformed Graph while strictly preserving unrelated genome attributes
    (evolved learning rule, developmental rule/motifs, mutation policy, and inheritance scale)."""
    return resolve(Graph(
        list(src.input_shapes), nodes, outputs, params, bodies,
        inherit_scale=src.inherit_scale,
        rule=src.rule,
        dev_rule=src.dev_rule,
        dev_motifs=dict(src.dev_motifs),
        op_weights=dict(src.op_weights) if src.op_weights is not None else None,
    ))


def inline_calls(graph: Graph) -> Graph:
    """Expand `call` nodes into the main graph (preserving shared parameters & genome metadata) for ablations."""
    cur = graph
    for _ in range(4):
        if not any(n.op == "call" for n in cur.nodes):
            break
        nodes, remap = [], {}
        for i, node in enumerate(cur.nodes):
            inputs = tuple(remap[j] for j in node.inputs)
            if node.op == "call":
                body = cur.bodies[node.attrs["body"]]
                bmap: dict[int, int] = {}
                for bi, bnode in enumerate(body.nodes):
                    if bnode.op == "input":
                        bmap[bi] = inputs[bnode.attrs["index"]]
                    else:
                        bmap[bi] = len(nodes)
                        nodes.append(Node(bnode.op, tuple(bmap[j] for j in bnode.inputs), dict(bnode.attrs)))
                remap[i] = bmap[body.output]
            else:
                remap[i] = len(nodes)
                nodes.append(Node(node.op, inputs, node.attrs))
        cur = _preserve_meta(cur, nodes, [remap[o] for o in cur.outputs],
                             dict(cur.params), dict(cur.bodies))
    return cur


def _rewrite(graph: Graph, replace) -> Graph | None:
    """Rebuild a graph, letting replace(node, inputs, base, input_shape) substitute nodes."""
    graph = inline_calls(graph)
    shapes, nodes, remap, changed = trace_shapes(graph), [], {}, False
    for i, node in enumerate(graph.nodes):
        inputs = tuple(remap[j] for j in node.inputs)
        new = replace(node, inputs, len(nodes), shapes[node.inputs[0]] if node.inputs else ())
        changed = changed or new is not None
        nodes.extend(new or [Node(node.op, inputs, node.attrs)])
        remap[i] = len(nodes) - 1
    if not changed:
        return None
    try:
        result = _preserve_meta(graph, nodes, [remap[o] for o in graph.outputs],
                                dict(graph.params), dict(graph.bodies))
    except ValueError:
        return None
    # An ablation that changes the output shape is not a comparable network.
    return result if check(result) == check(graph) else None


def without_loop(graph: Graph) -> Graph | None:
    """Collapse every iterative `loop` node to `steps = 1` (exact causal depth ablation!)."""
    def replace(node, inputs, base, shape):
        if node.op != "loop" or int(node.attrs.get("steps", 1)) <= 1:
            return None
        attrs = dict(node.attrs)
        attrs["steps"] = 1
        return [Node("loop", inputs, attrs)]
    return _rewrite(graph, replace)


def without_pooling(graph: Graph) -> Graph | None:
    """Every reduction over an element axis becomes a flatten, keeping positions apart."""
    def replace(node, inputs, base, shape):
        axis = node.attrs.get("axis")
        if node.op != "reduce" or node.attrs.get("keep") or node.attrs["kind"] == "argmax" or axis + 1 >= len(shape):
            return None
        merged = list(shape[:axis]) + [shape[axis] * shape[axis + 1]] + list(shape[axis + 2:])
        return [Node("reshape", inputs, {"shape": merged})]
    return _rewrite(graph, replace)


def without_pooling_projected(graph: Graph) -> Graph | None:
    """Replace every element-axis reduction with a flatten; if that would alter downstream
    non-linear shapes or the output shape, project back to the reduced feature width with
    a position-specific linear layer so positions stay separate."""
    direct = without_pooling(graph)
    if direct is not None:
        return direct
    counter = [0]

    def replace(node, inputs, base, shape):
        axis = node.attrs.get("axis")
        if node.op != "reduce" or node.attrs.get("keep") or node.attrs["kind"] == "argmax" or axis + 1 >= len(shape):
            return None
        merged = list(shape[:axis]) + [shape[axis] * shape[axis + 1]] + list(shape[axis + 2:])
        if axis == len(shape) - 2:
            name = f"unpool_{counter[0]}"
            counter[0] += 1
            return [Node("reshape", inputs, {"shape": merged}),
                    Node("linear", (base,), {"weight": name + ".w", "bias": name + ".b", "width": shape[-1]})]
        return [Node("reshape", inputs, {"shape": merged})]

    return _rewrite(graph, replace)


def without_sharing(graph: Graph) -> Graph | None:
    """Every linear layer applied across elements gets separate weights for each element."""
    def replace(node, inputs, base, shape):
        if node.op != "linear" or len(shape) < 2:
            return None
        elements, width = math.prod(shape[:-1]), node.attrs["width"]
        attrs = {"weight": node.attrs["weight"] + "/each", "width": elements * width,
                 "bias": node.attrs["bias"] + "/each" if node.attrs.get("bias") else None}
        return [Node("reshape", inputs, {"shape": [elements * shape[-1]]}),
                Node("linear", (base,), attrs),
                Node("reshape", (base + 1,), {"shape": [*shape[:-1], width]})]
    return _rewrite(graph, replace)


def without_routing(graph: Graph) -> Graph | None:
    """Replace every `matmul` node with uniform unrouted weights/averages of matching shape."""
    graph = inline_calls(graph)
    shapes = trace_shapes(graph)
    nodes, remap, changed = [], {}, False
    for i, node in enumerate(graph.nodes):
        inputs = tuple(remap[j] for j in node.inputs)
        if node.op == "matmul":
            changed = True
            target_shape = shapes[i]
            sa, sb = shapes[node.inputs[0]], shapes[node.inputs[1]]
            a_ref, b_ref = inputs
            if len(target_shape) >= 2 and target_shape[-1] == 1 and len(sa) == len(target_shape) and sa[:-1] == target_shape[:-1]:
                # Exact shape (..., S, 1) filled with 1.0 (uniform slot weights).
                base = len(nodes)
                nodes.extend([
                    Node("reduce", (a_ref,), {"kind": "mean", "axis": len(sa) - 1, "keep": True}),
                    Node("const", (), {"value": 0.0}),
                    Node("mul", (base, base + 1)),
                    Node("const", (), {"value": 1.0}),
                    Node("add", (base + 2, base + 3)),
                ])
            elif len(sb) == 2 and target_shape == (1, sb[1]):
                # Exact shape (1, D): uniform mean over slots of right operand.
                nodes.append(Node("reduce", (b_ref,), {"kind": "mean", "axis": 0, "keep": True}))
            elif len(sb) == 2 and target_shape == sb:
                # Exact shape (S, D): broadcast uniform mean over slots of right operand.
                base = len(nodes)
                nodes.extend([
                    Node("const", (), {"value": 0.0}),
                    Node("mul", (b_ref, base)),
                    Node("reduce", (b_ref,), {"kind": "mean", "axis": 0, "keep": True}),
                    Node("add", (base + 1, base + 2)),
                ])
            else:
                nodes.append(Node("const", (), {"value": 1.0 / max(target_shape[-1], 1)}))
            remap[i] = len(nodes) - 1
        else:
            nodes.append(Node(node.op, inputs, node.attrs))
            remap[i] = len(nodes) - 1
    if not changed:
        return None
    try:
        result = _preserve_meta(graph, nodes, [remap[o] for o in graph.outputs],
                                dict(graph.params), dict(graph.bodies))
    except ValueError:
        return None
    return result if check(result) == check(graph) else None


def confirm(genome: dict, data_seed: int, *, steps: int, examples: int, trainings: int = 5,
            task: str = "pattern") -> dict:
    """Retrain the winner and its ablations with fresh seeds; report held-out accuracy."""
    graph, data = decode(genome), _data(data_seed, examples, task)
    env = data.get("env")
    shapes = trace_shapes(graph)

    extra_splits = [k for k, v in data.items()
                    if k not in ("train", "valid", "held_out")
                    and isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], torch.Tensor)]

    def measure(candidate, *, with_extras: bool = False):
        if candidate is None:
            return None
        splits = ["valid", "held_out"] + (extra_splits if with_extras else [])
        scores = {sp: [] for sp in splits}
        extra_env_scores: dict[str, list[float]] = {}
        if with_extras and task == "grounded_prod":
            extra_env_scores["control_shuffled_utt"] = []
        elif with_extras and task in ("grounded_dialogue", "natural_dialogue", "natural_dialogue_mem", "natural_memory"):
            extra_env_scores["held_out_repair_only"] = []
            extra_env_scores["control_zero_state"] = []
            extra_env_scores["control_zero_state_repair"] = []
        elif with_extras and task == "grounded_clarify":
            extra_env_scores["held_out_info_rate"] = []
            extra_env_scores["control_zero_reply"] = []
            extra_env_scores["control_shuffled_reply"] = []
            extra_env_scores["control_zero_state"] = []
        numerical_failures = 0
        for k in range(trainings):
            params, tr_loss = train(candidate, *data["train"], steps=steps, seed=900_000 + k, env=env)
            if not math.isfinite(tr_loss):
                numerical_failures += 1
                for split in splits:
                    scores[split].append(0.0)
                for sp in extra_env_scores:
                    extra_env_scores[sp].append(0.0)
                continue
            for split in splits:
                scores[split].append(accuracy(candidate, params, *data[split], env=env))
            if with_extras and task == "grounded_prod":
                extra_env_scores["control_shuffled_utt"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, shuffle_tokens=True))
            elif with_extras and task in ("grounded_dialogue", "natural_dialogue", "natural_dialogue_mem", "natural_memory"):
                extra_env_scores["held_out_repair_only"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, repair_only=True))
                extra_env_scores["control_zero_state"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, zero_state=True))
                extra_env_scores["control_zero_state_repair"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, zero_state=True, repair_only=True))
            elif with_extras and task == "grounded_clarify":
                extra_env_scores["held_out_info_rate"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, return_info=True))
                extra_env_scores["control_zero_reply"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, zero_reply=True))
                extra_env_scores["control_shuffled_reply"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, shuffle_reply=True))
                extra_env_scores["control_zero_state"].append(
                    accuracy(candidate, params, *data["held_out"], env=env, zero_state=True))
        out = {"valid_mean": sum(scores["valid"]) / trainings,
               "held_out_mean": sum(scores["held_out"]) / trainings,
               "held_out_min": min(scores["held_out"]),
               "valid_per_seed": [round(v, 4) for v in scores["valid"]],
               "held_out_per_seed": [round(v, 4) for v in scores["held_out"]],
               "numerical_failures": numerical_failures,
               **candidate.complexity()}
        for sp in (extra_splits if with_extras else []):
            out[f"{sp}_mean"] = sum(scores[sp]) / trainings
        for sp, vals in extra_env_scores.items():
            out[f"{sp}_mean"] = sum(vals) / trainings
        return out

    default_adam = None
    if graph.rule is not None:
        default_adam = Graph(list(graph.input_shapes), list(graph.nodes), list(graph.outputs),
                             dict(graph.params), dict(graph.bodies),
                             inherit_scale=graph.inherit_scale, rule=None)

    return {"winner": measure(graph, with_extras=True), "with_default_adam": measure(default_adam),
            "without_pooling": measure(without_pooling(graph)),
            "without_pooling_projected": measure(without_pooling_projected(graph)),
            "without_sharing": measure(without_sharing(graph)),
            "without_routing": measure(without_routing(graph)),
            "operations": dict(Counter(node.op for node in graph.nodes)),
            "bodies": len(graph.bodies),
            "calls": sum(node.op == "call" for node in graph.nodes),
            "loops": sum(node.op == "loop" for node in graph.nodes),
            "without_loop": measure(without_loop(graph)),
            "has_rule": graph.rule is not None,
            "rule_nodes": graph.rule.complexity()["nodes"] if graph.rule is not None else 0,
            "linear_over_elements": sum(node.op == "linear" and len(shapes[node.inputs[0]]) >= 2
                                        for node in graph.nodes),
            "reductions": [node.attrs["kind"] for node in graph.nodes if node.op == "reduce"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pattern", "pattern_xor", "pattern_order", "lookup",
                                           "content_lookup", "content_lookup_split",
                                           "content_lookup_keys", "unsegmented_lookup", "multihop",
                                           "grounded_rel", "grounded_vocab",
                                           "grounded_prod", "grounded_dialogue",
                                           "grounded_clarify", "natural_vision_lang",
                                           "natural_dialogue", "natural_dialogue_mem", "natural_memory"),
                        default="pattern")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--candidates", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--screen-steps", type=int, default=None,
                        help="multi-fidelity screening steps (default 250 when steps>=500; 0 disables)")
    parser.add_argument("--seed-library", type=Path, default=None,
                        help="optional JSON file of non-curated evolved `call` bodies from prior runs")
    parser.add_argument("--examples", type=int, default=128)
    parser.add_argument("--trainings", nargs="+", type=int, default=[1],
                        help="trainings averaged per candidate; several values run several arms")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--allow-compound-ops", action="store_true",
                        help="opt-in historical comparison: enable multi-op neighbourhood & bilinear macros")
    parser.add_argument("--evolve-inherit", action="store_true",
                        help="opt-in: enable evolvable Lamarckian weight inheritance (pure Darwinian by default)")
    parser.add_argument("--no-inherit", action="store_true",
                        help="deprecated alias (pure Darwinian from-scratch screening is now the default)")
    parser.add_argument("--no-evolve-rule", action="store_true",
                        help="disable learning-rule co-evolution (use fixed PyTorch Adam)")
    parser.add_argument("--start-rule", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--no-early-stop", action="store_true", help="disable dead-candidate early stopping")
    parser.add_argument("--verify-trainings", type=int, default=5)
    parser.add_argument("--finalists", type=int, default=12)
    parser.add_argument("--parsimony", type=float, default=0.0)
    parser.add_argument("--ecological-fitness", action="store_true",
                        help="rank by grounded action error (1 - valid_accuracy) + 0.1 * bounded_loss")
    parser.add_argument("--no-control", action="store_true", help="skip the no-selection arm")
    parser.add_argument("--control-mode", choices=("random_walk", "selection_only", "both"),
                        default="random_walk",
                        help="no-selection control arm(s): random_walk, selection_only (matched), or both")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="optional checkpoint path for periodic atomic saves & resume")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="resume from --checkpoint if it exists")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output file already exists")
    torch.set_num_threads(1)
    seeded = load_library(args.seed_library) if args.seed_library else None
    runs = []
    if args.no_control:
        arm_specs = [(True, "random_walk")]
    elif args.control_mode == "both":
        arm_specs = [(True, "random_walk"), (False, "random_walk"), (False, "selection_only")]
    else:
        arm_specs = [(True, "random_walk"), (False, args.control_mode)]
    for seed in args.seeds:
        for trainings in args.trainings:
            for selection, cmode in arm_specs:
                ckpt_p = (args.checkpoint.with_name(f"{args.checkpoint.stem}-s{seed}-t{trainings}-{('sel' if selection else cmode)}{args.checkpoint.suffix}")
                          if args.checkpoint is not None else None)
                run = search(seed, candidates=args.candidates, selection=selection, workers=args.workers,
                             steps=args.steps, screen_steps=args.screen_steps,
                             examples=args.examples, trainings=trainings,
                             top_k=args.top_k,
                             allow_compound=args.allow_compound_ops,
                             evolve_inheritance=(args.evolve_inherit and not args.no_inherit),
                             evolve_rule=not args.no_evolve_rule, start_rule=args.start_rule,
                             early_stop=not args.no_early_stop,
                             verify_trainings=args.verify_trainings,
                             finalists=args.finalists, parsimony=args.parsimony,
                             seed_library=seeded, ecological_fitness=args.ecological_fitness,
                             control_mode=cmode, checkpoint_path=ckpt_p,
                             checkpoint_every=args.checkpoint_every, resume=args.resume,
                             task=args.task)
                run["confirmation"] = confirm(run["winner_genome"], seed, steps=args.steps,
                                              examples=args.examples, task=args.task)
                runs.append(run)
                print(f"seed {seed} selection {selection} ({run['control_mode']}) trainings {trainings}: "
                      f"cands={run['candidates']} steps_used={run['steps_used']} "
                      f"valid loss {run['winner']['valid_loss']:.4f} (n={run['winner']['evals']}), "
                      f"held-out {run['confirmation']['winner']['held_out_mean']:.3f} "
                      f"(min {run['confirmation']['winner']['held_out_min']:.3f})", flush=True)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main()
