"""Shared evolutionary search infrastructure: typed jobs, hall/ALPS helpers, and atomic checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
from typing import Any, Callable


@dataclass(frozen=True)
class EvalJob:
    """Typed worker job payload for `substrate.search.evaluate`."""
    genome: dict
    data_seed: int
    train_seed: int
    steps: int
    examples: int
    trainings: int
    task: str = "pattern"
    parent_params: dict | None = None
    early_stop: bool = False
    return_params: bool = False
    ecological_fitness: bool = False


@dataclass(frozen=True)
class EvoDevoJob:
    """Typed worker job payload for `substrate.evodevo._evaluate_evodevo_job`."""
    genome: dict
    data_seed: int
    train_seed: int
    steps: int
    examples: int
    task: str
    dev_interval: int
    force_mode: str = "rule"
    discrete_reward: bool = False
    proto_route: bool = False
    surprise_dev: bool = False


def upsert_hall(hall: list[int], idx: int, sig_fn: Callable[[int], tuple],
                score_fn: Callable[[int], float], cap: int) -> None:
    """Insert or improve `idx` inside a topology-deduplicated Hall of Fame."""
    sig = sig_fn(idx)
    for pos, existing in enumerate(hall):
        if existing == idx:
            break
        if sig_fn(existing) == sig:
            if score_fn(idx) < score_fn(existing):
                hall[pos] = idx
            break
    else:
        hall.append(idx)
    hall.sort(key=score_fn)
    if len(hall) > cap:
        del hall[cap:]


def select_distinct_by_sig(pool_ids: set[int] | list[int], sig_fn: Callable[[int], tuple],
                           score_fn: Callable[[int], float], limit: int, *,
                           allow_overflow: bool = True) -> list[int]:
    """Select up to `limit` lowest-scoring candidates with at most one per distinct signature."""
    ordered = sorted(pool_ids, key=score_fn)
    picked: list[int] = []
    seen: set[tuple] = set()
    overflow: list[int] = []
    for idx in ordered:
        sig = sig_fn(idx)
        if sig not in seen:
            seen.add(sig)
            picked.append(idx)
            if len(picked) >= limit:
                return picked
        elif allow_overflow:
            overflow.append(idx)
    if allow_overflow and len(picked) < limit:
        picked.extend(overflow[:limit - len(picked)])
    return picked


def merge_finalists_by_sig(verified_ids: set[int] | list[int], candidate_pool: set[int] | list[int],
                           sig_fn: Callable[[int], tuple],
                           verified_score_fn: Callable[[int], float],
                           screen_score_fn: Callable[[int], float], limit: int) -> list[int]:
    """Reserve half of `limit` for proven from-scratch elites (`verified_ids`) and fill the rest
    with top distinct challengers from `candidate_pool`."""
    if limit <= 0:
        return []
    v_quota = limit // 2
    proven = select_distinct_by_sig(verified_ids, sig_fn, verified_score_fn, v_quota, allow_overflow=True)
    seen_sigs = {sig_fn(i) for i in proven}
    picked = list(proven)
    for idx in sorted(candidate_pool, key=screen_score_fn):
        if len(picked) >= limit:
            break
        if idx in picked:
            continue
        sig = sig_fn(idx)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            picked.append(idx)
    if len(picked) < limit:
        for idx in sorted(verified_ids, key=verified_score_fn):
            if len(picked) >= limit:
                break
            if idx not in picked:
                sig = sig_fn(idx)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    picked.append(idx)
    if len(picked) < limit:
        for idx in sorted(set(verified_ids) | set(candidate_pool), key=screen_score_fn):
            if len(picked) >= limit:
                break
            if idx not in picked:
                picked.append(idx)
    return picked


def advance_alps(archive: dict, key_fn: Callable[[int], tuple],
                 place_fn: Callable[[int], Any], generation: int, age_gap: int) -> bool:
    """Age all ALPS archive incumbents upward and flush Layer 0 every `age_gap` generations."""
    moved: list[int] = []
    for key in list(archive):
        if not key or key[0] != "alps":
            continue
        idx = archive[key]
        new_key = key_fn(idx)
        if new_key != key:
            del archive[key]
            moved.append(idx)
    for idx in moved:
        place_fn(idx)
    restarted = (generation > 0 and generation % age_gap == 0)
    if restarted:
        for key in [k for k in archive if k and k[0] == "alps" and k[1] == 0]:
            del archive[key]
    return restarted


def encode_rng_state(rng: random.Random) -> list:
    version, internal, gauss_next = rng.getstate()
    return [version, list(internal), gauss_next]


def restore_rng_state(rng: random.Random, payload: list) -> None:
    version, internal, gauss_next = payload
    rng.setstate((int(version), tuple(int(x) for x in internal), gauss_next))


def encode_archive(archive: dict[tuple, int]) -> list[list]:
    return [[list(k), int(v)] for k, v in archive.items()]


def decode_archive(items: list[list]) -> dict[tuple, int]:
    return {tuple(k): int(v) for k, v in items}


def save_checkpoint(path: Path, state: dict) -> None:
    """Atomically write a JSON checkpoint (`tmp` + `os.replace`) so crashes never corrupt state."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, p)


def load_checkpoint(path: Path) -> dict:
    return json.loads(Path(path).read_text())
