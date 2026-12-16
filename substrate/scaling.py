"""Architectural & Optimizer Scaling Audit (Option A — Bridge to Milestone 6).

Directly tests whether the mathematical mechanisms discovered by pure-atomic evolution on
small 6-object worlds actually **scale** to larger, noisier, deeper, and higher-data regimes
against strongly tuned Transformers and modern optimizers (`Adam`, `AdamW`, `Lion`):

Part 1 — Architecture Scaling (`--part arch`):
  - S1: Base `grounded_rel` (6 objects, 4x4, 1-hop) scaled in data (`1,024 -> 8,192` examples).
  - S2: Scaled 2D noisy relational world (`12` objects, `6x6` combos, 4 spatial relations
        `LEFT/RIGHT/ABOVE/BELOW`, Gaussian perceptual noise `sigma=0.25`, `2,048` & `8,192` examples).
  - S3: 2-Hop multi-relation chains (`16` objects, `6x6` combos, `L=7` utterances
        `[ATTR_t, REL1, C_m, S_m, REL2, C_a, S_a]` where intermediate landmark `(C_m, S_m)`
        appears TWICE so 1-hop shortcuts fail, Gaussian noise `sigma=0.15`, `4,096` & `12,288` examples).
  - S4: Scaled 2-turn physical state-changing interactive repair (`12` objects, `6x6` combos,
        4 spatial repair directions, Gaussian noise `sigma=0.20`, `2,048` & `8,192` examples).

Part 2 — External Optimizer Generality (`--part opt`):
  - Standalone `RMSModulatedAdam` (Seed 942's exact co-evolved rule:
    `v_t = beta2 * v_{t-1} + (1 - beta2) * (g_t^2 * g_rms)`) vs. LR-tuned `Adam`, `AdamW`,
    and `Lion` across 6 diverse external PyTorch architectures and tasks.

Run:
  .venv/bin/python -m substrate.scaling --part arch --workers 10 --output runs/scaling-arch.json
  .venv/bin/python -m substrate.scaling --part opt  --workers 10 --output runs/scaling-opt.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from substrate.world import (
    N_OBJECTS, OBJECT_FEAT_DIM, REL_UTT_LEN, REL_VOCAB_SIZE,
    grounded_prod_log_listener_scores, grounded_prod_task, grounded_rel_task,
    _hard_listener_accuracy,
)
from substrate.grounded import MultimodalSpeakerTransformer


# =============================================================================
# Standalone PyTorch Optimizers (Exact Seed-942 RMS-Modulated Adam + Lion)
# =============================================================================


class RMSModulatedAdam(torch.optim.Optimizer):
    """Exact standalone PyTorch implementation of Seed 942's co-evolved learning rule:
      m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
      v_t = beta2 * v_{t-1} + (1 - beta2) * (g_t^2 * g_rms)
      w_t = w_{t-1} * (1 - lr * wd) - lr * (m_hat / (sqrt(v_hat) + eps))
    where `g_rms = sqrt(mean(g_t^2))` is the per-tensor gradient RMS norm.
    """

    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                t = st["step"]
                m, v = st["m"], st["v"]
                g_rms = (g * g).mean().sqrt().clamp(min=1e-12)
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).add_(g * g * g_rms, alpha=1.0 - beta2)
                m_hat = m / (1.0 - beta1 ** t)
                v_hat = v / (1.0 - beta2 ** t)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss


class LionOptimizer(torch.optim.Optimizer):
    """Standard Lion optimizer (Chen et al., 2023) for fair modern-optimizer comparison."""

    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.99),
                 weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                upd = m.mul(beta1).add(g, alpha=1.0 - beta1).sign_()
                p.add_(upd, alpha=-lr)
                m.mul_(beta2).add_(g, alpha=1.0 - beta2)
        return loss


def make_optimizer(name: str, params, lr: float):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    if name == "lion":
        return LionOptimizer(params, lr=lr, weight_decay=1e-2)
    if name == "rms_adam":
        return RMSModulatedAdam(params, lr=lr, weight_decay=0.0)
    if name == "rms_adamw":
        return RMSModulatedAdam(params, lr=lr, weight_decay=1e-2)
    raise ValueError(f"unknown optimizer {name!r}")


# =============================================================================
# Scaled Grounded Relational & Multi-Turn Worlds (S2, S3, S4)
# =============================================================================

# 6x6 compositional space (36 pairs) with strict 3-way disjoint split:
#   train:    (c - s) % 6 in {1, 2, 3} -> 18 pairs (each color & shape appears 3x)
#   valid:    (c - s) % 6 in {4, 5}    -> 12 pairs (disjoint from train & held_out)
#   held_out: (c - s) % 6 == 0         ->  6 diagonal pairs (strictly untouched)
S_COLORS = 6
S_SHAPES = 6
S_FEAT_DIM = S_COLORS + S_SHAPES + 2  # 6 color + 6 shape + (x, y) = 14
# Vocabulary for 6x6 2D worlds (18 tokens):
# 0..5 colors, 6..11 shapes, 12 PICK, 13 LEFT, 14 RIGHT, 15 ABOVE, 16 BELOW, 17 PAD
S_VOCAB = 18
S_PICK, S_LEFT, S_RIGHT, S_ABOVE, S_BELOW, S_PAD = 12, 13, 14, 15, 16, 17

S_TRAIN_COMBOS = {(c, s) for c in range(S_COLORS) for s in range(S_SHAPES) if (c - s) % 6 in (1, 2, 3)}
S_VALID_COMBOS = {(c, s) for c in range(S_COLORS) for s in range(S_SHAPES) if (c - s) % 6 in (4, 5)}
S_HELD_COMBOS = {(c, s) for c in range(S_COLORS) for s in range(S_SHAPES) if (c - s) % 6 == 0}
S_ALL_COMBOS = S_TRAIN_COMBOS | S_VALID_COMBOS | S_HELD_COMBOS


def _encode_s_obj(c: int, s: int, x: float, y: float) -> list[float]:
    vec = [-1.0] * (S_COLORS + S_SHAPES)
    vec[c] = 1.0
    vec[S_COLORS + s] = 1.0
    return vec + [float(x), float(y)]


def _rel_holds(rel_tok: int, x_a: float, y_a: float, x_b: float, y_b: float) -> bool:
    if rel_tok == S_LEFT:
        return x_a < x_b - 0.15
    if rel_tok == S_RIGHT:
        return x_a > x_b + 0.15
    if rel_tok == S_BELOW:
        return y_a < y_b - 0.15
    if rel_tok == S_ABOVE:
        return y_a > y_b + 0.15
    return False


def _make_scaled_rel_1hop_split(seed: int, n_examples: int, *, n_objects: int = 12,
                                allowed: set[tuple[int, int]],
                                required: set[tuple[int, int]] | None = None,
                                noise_std: float = 0.25,
                                shuffle_utt: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """S2: 12-object, 6x6 compositional, 2D 4-relation noisy relational grounding (`L=4`).

    Every example creates a balanced scene where the queried attribute appears on 2–3 objects
    and the relational landmark uniquely disambiguates the target along `x` or `y`.
    """
    gen = torch.Generator().manual_seed(seed)
    utts = torch.zeros(n_examples, 4, S_VOCAB)
    scenes = torch.zeros(n_examples, n_objects, S_FEAT_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)

    pool_allowed = sorted(allowed)
    pool_req = sorted(required) if required is not None else pool_allowed
    rels = (S_LEFT, S_RIGHT, S_ABOVE, S_BELOW)

    # Discretized well-separated 2D coordinates on [-1, 1]^2 (4x4 grid of 16 positions).
    grid = [(-0.9 + 0.6 * gx, -0.9 + 0.6 * gy) for gx in range(4) for gy in range(4)]

    done = 0
    while done < n_examples:
        # Pick 12 distinct pairs from `allowed`, ensuring at least 2 come from `required` when set.
        if len(pool_allowed) < n_objects:
            raise ValueError("allowed combo pool smaller than n_objects")
        perm = torch.randperm(len(pool_allowed), generator=gen)[:n_objects].tolist()
        objs = [pool_allowed[k] for k in perm]
        if required is not None and not any(p in required for p in objs):
            objs[0] = pool_req[int(torch.randint(len(pool_req), (1,), generator=gen).item())]
            # Ensure uniqueness
            if len(set(objs)) < n_objects:
                continue

        g_perm = torch.randperm(len(grid), generator=gen)[:n_objects].tolist()
        coords = [grid[k] for k in g_perm]

        # Find a clean order-sensitive 2D relational query where target's queried attribute
        # appears at least twice in the scene (so simple attribute matching fails!).
        attr_kind = int(torch.randint(2, (1,), generator=gen).item())
        by_val: dict[int, list[int]] = {}
        for idx, pair in enumerate(objs):
            by_val.setdefault(pair[attr_kind], []).append(idx)
        cands = []
        for val, slots in by_val.items():
            if len(slots) < 2:
                continue
            for t_i in slots:
                for ref_i in range(n_objects):
                    if ref_i in slots:
                        continue
                    if required is not None and (objs[t_i] not in required and objs[ref_i] not in required):
                        continue
                    for rtok in rels:
                        if _rel_holds(rtok, coords[t_i][0], coords[t_i][1], coords[ref_i][0], coords[ref_i][1]):
                            # Uniqueness: no OTHER object with same attr `val` satisfies `rtok` to `ref_i`.
                            if all(not _rel_holds(rtok, coords[o][0], coords[o][1], coords[ref_i][0], coords[ref_i][1])
                                   for o in slots if o != t_i):
                                t_tok = val if attr_kind == 0 else (S_COLORS + val)
                                rc, rs = objs[ref_i]
                                cands.append(([t_tok, rtok, rc, S_COLORS + rs], t_i))
        if not cands:
            continue
        toks, t_i = cands[int(torch.randint(len(cands), (1,), generator=gen).item())]
        if shuffle_utt:
            p = torch.randperm(4, generator=gen).tolist()
            toks = [toks[k] for k in p]
        for pos, tok in enumerate(toks):
            utts[done, pos, tok] = 1.0
        for slot in range(n_objects):
            c, s = objs[slot]
            scenes[done, slot] = torch.tensor(_encode_s_obj(c, s, coords[slot][0], coords[slot][1]))
        targets[done] = t_i
        done += 1

    if noise_std > 0.0:
        scenes = scenes + torch.randn(scenes.shape, generator=gen) * noise_std
    return [utts, scenes], targets


def scaled_rel_s2_task(seed: int, *, train_examples: int = 8192, eval_examples: int = 1000,
                       noise_std: float = 0.25) -> dict:
    """S2: 12 objects, 6x6 disjoint combos, 2D 4-relation syntax, Gaussian perceptual noise."""
    return {
        "train": _make_scaled_rel_1hop_split(seed * 1000 + 1, train_examples, allowed=S_TRAIN_COMBOS,
                                             noise_std=noise_std),
        "valid": _make_scaled_rel_1hop_split(seed * 1000 + 2, eval_examples,
                                             allowed=S_TRAIN_COMBOS | S_VALID_COMBOS,
                                             required=S_VALID_COMBOS, noise_std=noise_std),
        "held_out": _make_scaled_rel_1hop_split(seed * 1000 + 3, eval_examples,
                                                allowed=S_ALL_COMBOS,
                                                required=S_HELD_COMBOS, noise_std=noise_std),
        "control_shuffled_utt": _make_scaled_rel_1hop_split(seed * 1000 + 4, eval_examples,
                                                            allowed=S_ALL_COMBOS,
                                                            required=S_HELD_COMBOS, noise_std=noise_std,
                                                            shuffle_utt=True),
        "n_objects": 12, "feat_dim": S_FEAT_DIM, "utt_len": 4, "vocab": S_VOCAB,
    }


def _rel_holds_2d_band(rel_tok: int, x_a: float, y_a: float, x_b: float, y_b: float) -> bool:
    """2D spatially-localized relation (same row for LEFT/RIGHT, same col for ABOVE/BELOW)
    so 2-hop chains can have two 100% symmetric 1-hop matches (`t_good REL1 m_good` AND
    `t_decoy REL1 m_decoy`) that only the 2nd hop (`m_good REL2 anchor`) disambiguates."""
    if rel_tok == S_LEFT:
        return x_a < x_b - 0.15 and abs(y_a - y_b) < 0.35
    if rel_tok == S_RIGHT:
        return x_a > x_b + 0.15 and abs(y_a - y_b) < 0.35
    if rel_tok == S_BELOW:
        return y_a < y_b - 0.15 and abs(x_a - x_b) < 0.35
    if rel_tok == S_ABOVE:
        return y_a > y_b + 0.15 and abs(x_a - x_b) < 0.35
    return False


def _make_scaled_rel_2hop_split(seed: int, n_examples: int, *, n_objects: int = 16,
                                allowed: set[tuple[int, int]],
                                required: set[tuple[int, int]] | None = None,
                                noise_std: float = 0.15,
                                shuffle_utt: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """S3: 16-object, 6x6 compositional, **2-hop relational chains** (`L = 7`):
      `[ATTR_t, REL_1, C_m, S_m, REL_2, C_a, S_a]`

    CRITICAL ANTI-SHORTCUT INVARIANT (100% symmetric 50.0% cap for any 1-hop model):
      - Intermediate landmark `(C_m, S_m)` appears **TWICE** (`m_good` and `m_decoy`) on
        two distinct rows/columns of the 4x4 grid.
      - Target twin pair (`t_good`, `t_decoy`, sharing `ATTR_t`) satisfies BOTH
        `t_good REL_1 m_good` (not `m_decoy`) AND `t_decoy REL_1 m_decoy` (not `m_good`).
      - Unique anchor `(C_a, S_a)` disambiguates `m_good` vs `m_decoy` via `REL_2`.
    """
    gen = torch.Generator().manual_seed(seed)
    utts = torch.zeros(n_examples, 7, S_VOCAB)
    scenes = torch.zeros(n_examples, n_objects, S_FEAT_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)

    pool_allowed = sorted(allowed)
    grid_vals = (-0.9, -0.3, 0.3, 0.9)
    all_cells = [(gx, gy) for gx in range(4) for gy in range(4)]

    done = 0
    while done < n_examples:
        attr_kind = int(torch.randint(2, (1,), generator=gen).item())
        val = int(torch.randint(S_COLORS, (1,), generator=gen).item())
        t_cands = [p for p in pool_allowed if p[attr_kind] == val]
        if len(t_cands) < 2:
            continue
        tp = torch.randperm(len(t_cands), generator=gen)[:2].tolist()
        p_tgood, p_tdecoy = t_cands[tp[0]], t_cands[tp[1]]
        rest = [p for p in pool_allowed if p[attr_kind] != val]
        if len(rest) < n_objects - 3:
            continue
        rp = torch.randperm(len(rest), generator=gen)[:n_objects - 3].tolist()
        p_mid, p_anc = rest[rp[0]], rest[rp[1]]
        others = [rest[k] for k in rp[2:]]
        if required is not None and not any(p in required for p in (p_tgood, p_tdecoy, p_mid, p_anc)):
            continue

        # Constructive O(1) 4x4 grid placement guaranteeing 100% symmetric 2-hop geometry!
        horiz = int(torch.randint(2, (1,), generator=gen).item()) == 0
        rows2 = torch.randperm(4, generator=gen)[:2].tolist()
        r_good, r_decoy = rows2[0], rows2[1]
        if horiz:
            rel1 = S_LEFT if int(torch.randint(2, (1,), generator=gen).item()) == 0 else S_RIGHT
            # Place (t_good, m_good) on row r_good and (t_decoy, m_decoy) on row r_decoy
            # with exact same horizontal ordering `rel1`!
            c_pair1 = sorted(torch.randperm(4, generator=gen)[:2].tolist())
            c_pair2 = sorted(torch.randperm(4, generator=gen)[:2].tolist())
            if rel1 == S_LEFT:
                cell_tg, cell_mg = (c_pair1[0], r_good), (c_pair1[1], r_good)
                cell_td, cell_md = (c_pair2[0], r_decoy), (c_pair2[1], r_decoy)
            else:
                cell_mg, cell_tg = (c_pair1[0], r_good), (c_pair1[1], r_good)
                cell_md, cell_td = (c_pair2[0], r_decoy), (c_pair2[1], r_decoy)
            # Place anchor on same column as m_good (or anywhere above/below m_good vs m_decoy)
            rel2 = S_ABOVE if r_good > r_decoy else S_BELOW
            # Anchor strictly between/adjacent along y so ONLY m_good satisfies global `rel2` to anchor!
            used = {cell_tg, cell_mg, cell_td, cell_md}
            anc_cands = [cell for cell in all_cells if cell not in used
                         and _rel_holds(rel2, grid_vals[cell_mg[0]], grid_vals[cell_mg[1]],
                                        grid_vals[cell[0]], grid_vals[cell[1]])
                         and not _rel_holds(rel2, grid_vals[cell_md[0]], grid_vals[cell_md[1]],
                                            grid_vals[cell[0]], grid_vals[cell[1]])]
            if not anc_cands:
                continue
            cell_anc = anc_cands[int(torch.randint(len(anc_cands), (1,), generator=gen).item())]
        else:
            rel1 = S_BELOW if int(torch.randint(2, (1,), generator=gen).item()) == 0 else S_ABOVE
            r_pair1 = sorted(torch.randperm(4, generator=gen)[:2].tolist())
            r_pair2 = sorted(torch.randperm(4, generator=gen)[:2].tolist())
            if rel1 == S_BELOW:
                cell_tg, cell_mg = (r_good, r_pair1[0]), (r_good, r_pair1[1])
                cell_td, cell_md = (r_decoy, r_pair2[0]), (r_decoy, r_pair2[1])
            else:
                cell_mg, cell_tg = (r_good, r_pair1[0]), (r_good, r_pair1[1])
                cell_md, cell_td = (r_decoy, r_pair2[0]), (r_decoy, r_pair2[1])
            rel2 = S_RIGHT if r_good > r_decoy else S_LEFT
            used = {cell_tg, cell_mg, cell_td, cell_md}
            anc_cands = [cell for cell in all_cells if cell not in used
                         and _rel_holds(rel2, grid_vals[cell_mg[0]], grid_vals[cell_mg[1]],
                                        grid_vals[cell[0]], grid_vals[cell[1]])
                         and not _rel_holds(rel2, grid_vals[cell_md[0]], grid_vals[cell_md[1]],
                                            grid_vals[cell[0]], grid_vals[cell[1]])]
            if not anc_cands:
                continue
            cell_anc = anc_cands[int(torch.randint(len(anc_cands), (1,), generator=gen).item())]

        used.add(cell_anc)
        rem_cells = [c for c in all_cells if c not in used]
        rem_perm = torch.randperm(len(rem_cells), generator=gen).tolist()
        raw_cells = [cell_tg, cell_td, cell_mg, cell_md, cell_anc] + [rem_cells[k] for k in rem_perm]
        raw_objs = [p_tgood, p_tdecoy, p_mid, p_mid, p_anc] + others
        slot_perm = torch.randperm(n_objects, generator=gen).tolist()
        objs = [raw_objs[slot_perm[i]] for i in range(n_objects)]
        s_coords = [(grid_vals[raw_cells[slot_perm[i]][0]], grid_vals[raw_cells[slot_perm[i]][1]])
                    for i in range(n_objects)]
        t_slot = slot_perm.index(0)

        t_tok = val if attr_kind == 0 else (S_COLORS + val)
        toks = [t_tok, rel1, p_mid[0], S_COLORS + p_mid[1], rel2, p_anc[0], S_COLORS + p_anc[1]]
        if shuffle_utt:
            sp = torch.randperm(7, generator=gen).tolist()
            toks = [toks[k] for k in sp]
        for pos, tok in enumerate(toks):
            utts[done, pos, tok] = 1.0
        for slot in range(n_objects):
            c, s = objs[slot]
            scenes[done, slot] = torch.tensor(_encode_s_obj(c, s, s_coords[slot][0], s_coords[slot][1]))
        targets[done] = t_slot
        done += 1

    if noise_std > 0.0:
        scenes = scenes + torch.randn(scenes.shape, generator=gen) * noise_std
    return [utts, scenes], targets


def scaled_rel_s3_2hop_task(seed: int, *, train_examples: int = 12288, eval_examples: int = 1000,
                            noise_std: float = 0.15) -> dict:
    """S3: 16 objects, 6x6 disjoint combos, 2-hop multi-relation chains (`L=7`), noisy perception."""
    return {
        "train": _make_scaled_rel_2hop_split(seed * 1000 + 11, train_examples, allowed=S_TRAIN_COMBOS,
                                             noise_std=noise_std),
        "valid": _make_scaled_rel_2hop_split(seed * 1000 + 12, eval_examples,
                                             allowed=S_TRAIN_COMBOS | S_VALID_COMBOS,
                                             required=S_VALID_COMBOS, noise_std=noise_std),
        "held_out": _make_scaled_rel_2hop_split(seed * 1000 + 13, eval_examples,
                                                allowed=S_ALL_COMBOS,
                                                required=S_HELD_COMBOS, noise_std=noise_std),
        "control_shuffled_utt": _make_scaled_rel_2hop_split(seed * 1000 + 14, eval_examples,
                                                            allowed=S_ALL_COMBOS,
                                                            required=S_HELD_COMBOS, noise_std=noise_std,
                                                            shuffle_utt=True),
        "n_objects": 16, "feat_dim": S_FEAT_DIM, "utt_len": 7, "vocab": S_VOCAB,
    }


def _make_scaled_dialogue_split(seed: int, n_examples: int, *, split: str, n_objects: int = 12,
                                noise_std: float = 0.20) -> tuple[list[torch.Tensor], torch.Tensor]:
    """S4: 12-object, 6x6 compositional, 2D 4-direction noisy multi-turn interactive repair.

    Every queried attribute appears on EXACTLY 2 objects (`target` and `twin`, 50% Turn-1 cap),
    and all 6 values of the queried attribute appear twice (100% symmetry -> 1/12 world-only chance).
    Turn 2 feedback gives exact 2D direction (`YES / LEFT / RIGHT / ABOVE / BELOW`) from `a1` to `target`.
    """
    gen = torch.Generator().manual_seed(seed)
    utt1 = torch.zeros(n_examples, 4, S_VOCAB)
    scenes = torch.zeros(n_examples, n_objects, S_FEAT_DIM)
    resp_table = torch.zeros(n_examples, n_objects, 4, S_VOCAB)
    targets = torch.zeros(n_examples, dtype=torch.long)

    grid = [(-0.9 + 0.6 * gx, -0.9 + 0.6 * gy) for gx in range(4) for gy in range(4)]

    for i in range(n_examples):
        ask_color = int(torch.randint(2, (1,), generator=gen).item()) == 0
        pairs = []
        if split == "train":
            for v in range(S_COLORS):
                cand = [p for p in sorted(S_TRAIN_COMBOS) if p[0 if ask_color else 1] == v]
                pick = torch.randperm(len(cand), generator=gen)[:2].tolist()
                pairs.extend([cand[pick[0]], cand[pick[1]]])
            chosen_v = int(torch.randint(S_COLORS, (1,), generator=gen).item())
            t_raw = 2 * chosen_v + int(torch.randint(2, (1,), generator=gen).item())
        else:
            special = sorted(S_VALID_COMBOS if split == "valid" else S_HELD_COMBOS)
            for v in range(S_COLORS):
                sp_c = [p for p in special if p[0 if ask_color else 1] == v]
                tr_c = [p for p in sorted(S_TRAIN_COMBOS) if p[0 if ask_color else 1] == v]
                sp = sp_c[int(torch.randint(len(sp_c), (1,), generator=gen).item())]
                tr = tr_c[int(torch.randint(len(tr_c), (1,), generator=gen).item())]
                pairs.extend([sp, tr])
            chosen_v = int(torch.randint(S_COLORS, (1,), generator=gen).item())
            t_raw = 2 * chosen_v + (int(torch.randint(2, (1,), generator=gen).item()) if split == "valid" else 0)

        slot_perm = torch.randperm(n_objects, generator=gen).tolist()
        g_perm = torch.randperm(len(grid), generator=gen)[:n_objects].tolist()
        objs = [pairs[slot_perm[s]] for s in range(n_objects)]
        coords = [grid[k] for k in g_perm]
        t_slot = slot_perm.index(t_raw)
        tc, ts = objs[t_slot]
        toks = [S_PICK, tc, S_PAD, S_PAD] if ask_color else [S_PICK, S_PAD, S_COLORS + ts, S_PAD]
        for pos, tok in enumerate(toks):
            utt1[i, pos, tok] = 1.0
        for slot in range(n_objects):
            c, s = objs[slot]
            scenes[i, slot] = torch.tensor(_encode_s_obj(c, s, coords[slot][0], coords[slot][1]))

        tx, ty = coords[t_slot]
        for j in range(n_objects):
            if j == t_slot:
                fb = [S_PICK, S_PAD, S_PAD, S_PAD]
            else:
                dx, dy = tx - coords[j][0], ty - coords[j][1]
                # Encode BOTH axes when both differ (clean 2D repair signal!).
                r0 = S_RIGHT if dx > 0.15 else (S_LEFT if dx < -0.15 else S_PAD)
                r1 = S_ABOVE if dy > 0.15 else (S_BELOW if dy < -0.15 else S_PAD)
                fb = [r0, r1, S_PAD, S_PAD]
            for pos, tok in enumerate(fb):
                resp_table[i, j, pos, tok] = 1.0
        targets[i] = t_slot

    if noise_std > 0.0:
        scenes = scenes + torch.randn(scenes.shape, generator=gen) * noise_std
    return [utt1, scenes, resp_table], targets


def scaled_dialogue_s4_task(seed: int, *, train_examples: int = 8192, eval_examples: int = 1000,
                            noise_std: float = 0.20) -> dict:
    """S4: 12-object, 6x6 disjoint combos, 2D noisy 2-turn physical state-changing repair."""
    return {
        "train": _make_scaled_dialogue_split(seed * 1000 + 21, train_examples, split="train", noise_std=noise_std),
        "valid": _make_scaled_dialogue_split(seed * 1000 + 22, eval_examples, split="valid", noise_std=noise_std),
        "held_out": _make_scaled_dialogue_split(seed * 1000 + 23, eval_examples, split="held_out", noise_std=noise_std),
        "n_objects": 12, "feat_dim": S_FEAT_DIM, "utt_len": 4, "vocab": S_VOCAB,
    }


def scaled_dialogue_rollout(model, xs: list[torch.Tensor], *, hard_only: bool = False, zero_state: bool = False):
    """Exact 2-turn physical state-changing rollout for S4 (`y` lifted by +2.5 on Turn 1)."""
    utt1, scene1, resp_table = xs[0], xs[1], xs[2]
    bsz, n_obj, fdim = scene1.shape
    h0 = torch.zeros(bsz, model.state_dim, dtype=utt1.dtype)
    logits1, state1 = model(utt1, scene1, h0)
    if zero_state:
        state1 = torch.zeros_like(state1)
    a1 = logits1.argmax(-1)
    hard_a1 = F.one_hot(a1, num_classes=n_obj).to(utt1.dtype)
    if hard_only:
        a1_oh = hard_a1
    else:
        p1 = F.softmax(logits1, dim=-1)
        a1_oh = hard_a1 + p1 - p1.detach()
    lift = torch.zeros_like(scene1)
    lift[:, :, fdim - 1] = 2.5 * a1_oh
    scene2 = scene1 + lift
    utt2 = (a1_oh[:, :, None, None] * resp_table).sum(dim=1)
    logits2, _ = model(utt2, scene2, state1)
    return logits1, logits2, a1


# =============================================================================
# Generalized Evolved Architecture Families vs. Fair Scaled Transformers
# =============================================================================


class ScaledMLPMixerOuter(nn.Module):
    """Generalized Seed 752 (Frozen v4b, 99.9% on 5a):
      Residual MLP-Mixer over utterance tokens -> second-order outer product `H^T @ U`
      -> multi-head permutation-equivariant scene `matmul` readout.
    """

    def __init__(self, utt_len: int, vocab: int, feat_dim: int, d_model: int = 24, n_layers: int = 1):
        super().__init__()
        self.utt_in = nn.Linear(vocab, d_model)
        self.tok_mix = nn.ModuleList([nn.Linear(utt_len, utt_len) for _ in range(n_layers)])
        self.ch_mix = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.outer_proj = nn.Linear(d_model, d_model)
        self.obj_proj = nn.Linear(feat_dim, d_model)
        self.head_proj = nn.Linear(d_model, feat_dim)
        # Optional scene-context interaction for multi-hop depth > 1
        self.n_layers = n_layers
        if n_layers > 1:
            self.obj_mix = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers - 1)])
            self.obj_key = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers - 1)])
            self.obj_val = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers - 1)])
            self.q_hop = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers - 1)])

    def forward(self, utt: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        u0 = self.utt_in(utt)  # (B, L, D)
        h = u0
        for tm, cm in zip(self.tok_mix, self.ch_mix):
            h = h + tm(h.transpose(1, 2)).transpose(1, 2)
            h = h + cm(h + h.max(dim=-1, keepdim=True).values)
        # Exact Seed 752 second-order utterance outer product: (B, D, L) @ (B, L, D) -> (B, D, D)
        gram = self.outer_proj(torch.matmul(h.transpose(1, 2), u0))  # (B, D, D)
        if self.n_layers == 1:
            # Exact Seed 752 readout: (B, D, F) @ (B, F, M) -> mean over D heads -> (B, M)
            q_heads = self.head_proj(gram)  # (B, D, F)
            return torch.matmul(q_heads, scene.transpose(1, 2)).mean(dim=1)
        # Depth > 1: use the outer-product query bank to iteratively attend & update objects!
        obj = self.obj_proj(scene)  # (B, M, D)
        q_bank = gram.mean(dim=1)   # (B, D)
        for om, ok, ov, qh in zip(self.obj_mix, self.obj_key, self.obj_val, self.q_hop):
            # Pairwise object message passing conditioned on utterance outer product
            ctx = torch.matmul(obj, ok(obj).transpose(1, 2)) * (obj.shape[-1] ** -0.5)
            obj = obj + om(torch.matmul(F.softmax(ctx, dim=-1), ov(obj)) * qh(q_bank).unsqueeze(1))
        return torch.matmul(gram, obj.transpose(1, 2)).mean(dim=1)


class ScaledPathSignatureNet(nn.Module):
    """Generalized Seed 751 (Frozen v4b, 99.4% on 5a):
      Causal prefix-sum `cumsum(U)` -> Level-2 Path Signature `matmul(cumsum(U)^T, U)`
      -> `sin` query bank -> permutation-equivariant scene `matmul` (stackable for multi-hop!).
    """

    def __init__(self, utt_len: int, vocab: int, feat_dim: int, d_model: int = 24, n_hops: int = 1):
        super().__init__()
        self.utt_in = nn.Linear(vocab, d_model)
        self.sig_proj = nn.Linear(d_model, d_model)
        self.obj_in = nn.Linear(feat_dim, d_model)
        self.n_hops = n_hops
        self.hop_q = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_hops)])
        self.hop_k = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_hops)])
        self.hop_rel = nn.ModuleList([nn.Linear(feat_dim + d_model, d_model) for _ in range(n_hops - 1)])
        self.out_q = nn.Linear(d_model, d_model)

    def forward(self, utt: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        u = self.utt_in(utt)  # (B, L, D)
        prefix = torch.cumsum(u, dim=1)  # Exact Seed 751 causal prefix-sum scan!
        # Exact Level-2 Path Signature: upper-triangular ordered pair matrix (B, D, D)
        sig = torch.sin(self.sig_proj(torch.matmul(prefix.transpose(1, 2), u)))  # (B, D, D)
        obj = self.obj_in(scene)  # (B, M, D)
        if self.n_hops == 1:
            q_bank = self.hop_q[0](sig)  # (B, D, D)
            return torch.matmul(q_bank, self.hop_k[0](obj).transpose(1, 2)).mean(dim=1)
        # Multi-hop: resolve intermediate landmark via path-signature query, form relative coords, repeat!
        sig_vec = sig.mean(dim=1)  # (B, D)
        for h_idx in range(self.n_hops - 1):
            q_lm = self.hop_q[h_idx](sig_vec).unsqueeze(-1)  # (B, D, 1)
            att = F.softmax(torch.matmul(self.hop_k[h_idx](obj), q_lm).squeeze(-1), dim=-1)  # (B, M)
            lm_raw = torch.sum(scene * att.unsqueeze(-1), dim=1, keepdim=True)  # (B, 1, F)
            lm_emb = torch.sum(obj * att.unsqueeze(-1), dim=1, keepdim=True)    # (B, 1, D)
            obj = obj + torch.sin(self.hop_rel[h_idx](torch.cat([scene - lm_raw, obj - lm_emb], dim=-1)))
        return torch.matmul(self.out_q(sig), self.hop_k[-1](obj).transpose(1, 2)).mean(dim=1)


class ScaledTropicalAttentionNet(nn.Module):
    """Generalized Seed 813 (Frozen v5, 99.1% on attention):
      Zero-softmax Tropical (Max-Plus) Attention `max_j (V_j + score(i, j))` for relational scenes.
    """

    def __init__(self, utt_len: int, vocab: int, feat_dim: int, d_model: int = 32, n_layers: int = 2):
        super().__init__()
        self.utt_proj = nn.Linear(vocab, d_model)
        self.utt_pos = nn.Parameter(torch.randn(1, utt_len, d_model) * 0.05)
        self.obj_proj = nn.Linear(feat_dim, d_model)
        self.n_layers = n_layers
        self.q_proj = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.k_proj = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.v_proj = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.ff = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, 1)

    def forward(self, utt: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        u_tok = self.utt_proj(utt) + self.utt_pos
        s_tok = self.obj_proj(scene)
        h = torch.cat([s_tok, u_tok], dim=1)  # (B, M + L, D)
        scale = h.shape[-1] ** -0.5
        for qp, kp, vp, ff in zip(self.q_proj, self.k_proj, self.v_proj, self.ff):
            # Exact Tropical (Max-Plus) Self-Attention: ZERO softmax / exp!
            # For each token i and channel d: max_j (V_{j,d} + (Q_i · K_j) / sqrt(D))
            scores = torch.matmul(qp(h), kp(h).transpose(1, 2)) * scale  # (B, N, N)
            v = vp(h)  # (B, N, D)
            # Broadcast add (B, N, N, 1) + (B, 1, N, D) -> max over j -> (B, N, D)
            trop = (scores.unsqueeze(-1) + v.unsqueeze(1)).max(dim=2).values
            h = h + ff(trop - trop.mean(dim=-1, keepdim=True))
        return self.head(h[:, :scene.shape[1]]).squeeze(-1)


class ScaledMultimodalTransformer(nn.Module):
    """Fair scaled permutation-equivariant Multimodal Transformer baseline for S1, S2, S3."""

    def __init__(self, utt_len: int, vocab: int, feat_dim: int, d_model: int = 48,
                 n_layers: int = 2, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.obj_proj = nn.Linear(feat_dim, d_model)
        self.utt_proj = nn.Linear(vocab, d_model)
        self.obj_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.utt_pos = nn.Embedding(utt_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.act_head = nn.Linear(d_model, 1)

    def forward(self, utt: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        s_tok = self.obj_proj(scene) + self.obj_type
        u_tok = self.utt_proj(utt) + self.utt_pos(torch.arange(utt.shape[1], device=utt.device))
        h = self.core(torch.cat([s_tok, u_tok], dim=1))
        return self.act_head(h[:, :scene.shape[1]]).squeeze(-1)


class ScaledBayesianBeliefFilter(nn.Module):
    """Generalized Seed 914 (Multiplicative) & Seed 932 (Additive Log-Odds) Bayesian Belief Filters for S4."""

    def __init__(self, utt_len: int, vocab: int, feat_dim: int, n_objects: int,
                 d_model: int = 24, mode: str = "additive"):
        super().__init__()
        self.mode = mode
        self.state_dim = n_objects  # Per-object belief state (exact Seed 914 / 932 principle!)
        self.utt_proj = nn.Linear(vocab, d_model)
        self.obj_proj = nn.Linear(feat_dim, d_model)
        self.lift_proj = nn.Linear(feat_dim, 1)
        self.rel_proj = nn.Linear(feat_dim, d_model)
        self.ev_head = nn.Linear(d_model * 2, 1)
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.state_mix = nn.Linear(n_objects, n_objects)

    def forward(self, utt: torch.Tensor, scene: torch.Tensor, prev_state: torch.Tensor):
        # Detect lifted object smoothly via exp(linear(scene)) — exact Seed 914 mechanism!
        lift_w = F.softmax(self.lift_proj(scene), dim=1)  # (B, M, 1)
        lifted = (scene * lift_w).sum(dim=1, keepdim=True)  # (B, 1, F)
        rel_diff = scene - lifted                           # (B, M, F)

        u_emb = torch.tanh(self.utt_proj(utt)).mean(dim=1)  # (B, D)
        o_emb = torch.tanh(self.obj_proj(scene))            # (B, M, D)
        r_emb = torch.tanh(self.rel_proj(rel_diff))         # (B, M, D)
        # Cross-modal evidence L_t per object
        ev_in = torch.cat([o_emb * u_emb.unsqueeze(1), r_emb * u_emb.unsqueeze(1)], dim=-1)
        ev = self.ev_head(ev_in).squeeze(-1)  # (B, M)
        ev_norm = ev - ev.max(dim=-1, keepdim=True).values  # Exact Seed 932 max-subtraction!

        if self.mode == "additive":
            logits = ev_norm + self.prior_scale * prev_state
            next_state = self.state_mix(ev_norm) + prev_state
        else:
            # Multiplicative belief-state filter (Seed 914): gate current evidence by prior belief!
            prior_gate = torch.sigmoid(self.prior_scale * prev_state) * 2.0
            logits = ev_norm * prior_gate
            next_state = ev_norm
        return logits, next_state


class ScaledMultiTurnTransformer(nn.Module):
    """Fair scaled Multi-Turn Transformer baseline for S4 (12 objects, 6x6, 2D noisy repair)."""

    def __init__(self, utt_len: int, vocab: int, feat_dim: int, d_model: int = 48,
                 n_layers: int = 2, n_heads: int = 4, state_dim: int = 16, dropout: float = 0.05):
        super().__init__()
        self.state_dim = state_dim
        self.obj_proj = nn.Linear(feat_dim, d_model)
        self.utt_proj = nn.Linear(vocab, d_model)
        self.state_in = nn.Linear(state_dim, d_model)
        self.utt_pos = nn.Embedding(utt_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.act_head = nn.Linear(d_model, 1)
        self.state_out = nn.Linear(d_model, state_dim)

    def forward(self, utt: torch.Tensor, scene: torch.Tensor, state: torch.Tensor):
        s_tok = self.obj_proj(scene)
        u_tok = self.utt_proj(utt) + self.utt_pos(torch.arange(utt.shape[1], device=utt.device))
        m_tok = self.state_in(state).unsqueeze(1)
        h = self.core(torch.cat([s_tok, u_tok, m_tok], dim=1))
        return self.act_head(h[:, :scene.shape[1]]).squeeze(-1), state + torch.tanh(self.state_out(h[:, -1]))


# =============================================================================
# Part 1 Runner: Architecture Scaling Jobs (Valid-Only LR Selection!)
# =============================================================================


def _build_arch(arch_name: str, spec: dict) -> nn.Module:
    L, V, Fdim, M = spec["utt_len"], spec["vocab"], spec["feat_dim"], spec["n_objects"]
    if arch_name == "mixer_outer_1L":
        return ScaledMLPMixerOuter(L, V, Fdim, d_model=24, n_layers=1)
    if arch_name == "mixer_outer_2L":
        return ScaledMLPMixerOuter(L, V, Fdim, d_model=32, n_layers=2)
    if arch_name == "path_sig_1hop":
        return ScaledPathSignatureNet(L, V, Fdim, d_model=24, n_hops=1)
    if arch_name == "path_sig_2hop":
        return ScaledPathSignatureNet(L, V, Fdim, d_model=32, n_hops=2)
    if arch_name == "tropical_attn":
        return ScaledTropicalAttentionNet(L, V, Fdim, d_model=32, n_layers=2)
    if arch_name == "tf_48_2L":
        return ScaledMultimodalTransformer(L, V, Fdim, d_model=48, n_layers=2, n_heads=4, dropout=0.05)
    if arch_name == "tf_64_3L":
        return ScaledMultimodalTransformer(L, V, Fdim, d_model=64, n_layers=3, n_heads=4, dropout=0.05)
    if arch_name == "belief_additive":
        return ScaledBayesianBeliefFilter(L, V, Fdim, M, d_model=32, mode="additive")
    if arch_name == "belief_mult":
        return ScaledBayesianBeliefFilter(L, V, Fdim, M, d_model=32, mode="mult")
    if arch_name == "multiturn_tf_48":
        return ScaledMultiTurnTransformer(L, V, Fdim, d_model=48, n_layers=2, n_heads=4, state_dim=16)
    if arch_name == "multiturn_tf_64":
        return ScaledMultiTurnTransformer(L, V, Fdim, d_model=64, n_layers=3, n_heads=4, state_dim=16)
    raise ValueError(f"unknown arch {arch_name!r}")


def _run_arch_job(job: tuple) -> dict:
    regime, n_train, arch_name, lr, seed, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    if regime == "S1":
        data = grounded_rel_task(seed, train_examples=n_train, eval_examples=1000)
        spec = {"n_objects": N_OBJECTS, "feat_dim": OBJECT_FEAT_DIM, "utt_len": REL_UTT_LEN, "vocab": REL_VOCAB_SIZE}
    elif regime == "S2":
        data = scaled_rel_s2_task(seed, train_examples=n_train, eval_examples=1000)
        spec = data
    elif regime == "S3":
        data = scaled_rel_s3_2hop_task(seed, train_examples=n_train, eval_examples=1000)
        spec = data
    elif regime == "S4":
        data = scaled_dialogue_s4_task(seed, train_examples=n_train, eval_examples=1000)
        spec = data
    else:
        raise ValueError(f"unknown regime {regime!r}")

    model = _build_arch(arch_name, spec)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    tr_xs, y_tr = data["train"]
    t0 = time.perf_counter()

    for _ in range(steps):
        idx = torch.randint(len(y_tr), (64,), generator=gen)
        if regime == "S4":
            l1, l2, _ = scaled_dialogue_rollout(model, [t[idx] for t in tr_xs], hard_only=False)
            loss = 0.5 * F.cross_entropy(l1, y_tr[idx]) + F.cross_entropy(l2, y_tr[idx])
        else:
            logits = model(tr_xs[0][idx], tr_xs[1][idx])
            loss = F.cross_entropy(logits, y_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    model.eval()
    res = {"regime": regime, "n_train": n_train, "arch": arch_name, "lr": lr, "seed": seed,
           "params": n_params, "elapsed_s": round(elapsed, 2)}
    with torch.no_grad():
        if regime == "S4":
            for sp in ("valid", "held_out"):
                ev_xs, ev_y = data[sp]
                _, l2, a1 = scaled_dialogue_rollout(model, ev_xs, hard_only=True)
                res[sp] = float((l2.argmax(-1) == ev_y).float().mean())
                if sp == "held_out":
                    rep = (a1 != ev_y)
                    res["ho_repair"] = float(((l2.argmax(-1) == ev_y)[rep]).float().mean()) if rep.any() else 0.0
                    _, l2_zs, _ = scaled_dialogue_rollout(model, ev_xs, hard_only=True, zero_state=True)
                    res["zero_state"] = float((l2_zs.argmax(-1) == ev_y).float().mean())
        else:
            for sp in ("valid", "held_out", "control_shuffled_utt"):
                ev_xs, ev_y = data[sp]
                logits = model(ev_xs[0], ev_xs[1])
                res[sp] = float((logits.argmax(-1) == ev_y).float().mean())
    return res


# =============================================================================
# Part 2 Runner: 6 Diverse External Benchmarks for `RMS-Modulated Adam`
# =============================================================================


def _make_ext_task(task_name: str, seed: int):
    gen = torch.Generator().manual_seed(seed)
    if task_name == "deep_tanh_spiral":
        # 8-layer tanh MLP on 4-class interlocking spirals (classic vanishing-gradient stress test).
        def sample_spiral(n, g):
            xs, ys = [], []
            for c in range(4):
                r = torch.linspace(0.15, 1.0, n // 4)
                th = r * 4.5 + c * (math.pi / 2.0) + torch.randn(n // 4, generator=g) * 0.18
                xs.append(torch.stack([r * torch.cos(th), r * torch.sin(th)], dim=-1))
                ys.append(torch.full((n // 4,), c, dtype=torch.long))
            X, Y = torch.cat(xs), torch.cat(ys)
            perm = torch.randperm(len(Y), generator=g)
            return X[perm], Y[perm]
        tr, va, te = sample_spiral(1024, gen), sample_spiral(512, gen), sample_spiral(512, gen)
        layers = [nn.Linear(2, 48), nn.Tanh()]
        for _ in range(7):
            layers.extend([nn.Linear(48, 48), nn.Tanh()])
        layers.append(nn.Linear(48, 4))
        model = nn.Sequential(*layers)
        return model, tr, va, te, "cls"

    if task_name == "cnn_shapes16":
        # 2D ConvNet on noisy 16x16 4-class geometric shapes (horizontal bar, vertical bar, cross, ring).
        def sample_imgs(n, g):
            imgs = torch.randn(n, 1, 16, 16, generator=g) * 0.55
            ys = torch.randint(0, 4, (n,), generator=g)
            for i in range(n):
                cls = int(ys[i])
                cx = int(torch.randint(4, 12, (1,), generator=g))
                cy = int(torch.randint(4, 12, (1,), generator=g))
                if cls == 0:
                    imgs[i, 0, cy, max(0, cx - 3):min(16, cx + 4)] += 1.6
                elif cls == 1:
                    imgs[i, 0, max(0, cy - 3):min(16, cy + 4), cx] += 1.6
                elif cls == 2:
                    imgs[i, 0, cy, max(0, cx - 3):min(16, cx + 4)] += 1.3
                    imgs[i, 0, max(0, cy - 3):min(16, cy + 4), cx] += 1.3
                else:
                    for dy in (-2, -1, 0, 1, 2):
                        for dx in (-2, -1, 0, 1, 2):
                            if max(abs(dx), abs(dy)) == 2 and 0 <= cy + dy < 16 and 0 <= cx + dx < 16:
                                imgs[i, 0, cy + dy, cx + dx] += 1.6
            return imgs, ys
        tr, va, te = sample_imgs(1024, gen), sample_imgs(512, gen), sample_imgs(512, gen)
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
            nn.Flatten(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 4),
        )
        return model, tr, va, te, "cls"

    if task_name == "gru_long_memory":
        # 2-layer GRU classifying whether two marked positions in a noisy T=36 sequence have the same sign.
        def sample_seq(n, g):
            T = 36
            x = torch.zeros(n, T, 2)
            x[:, :, 0] = torch.randn(n, T, generator=g)
            ys = torch.zeros(n, dtype=torch.long)
            for i in range(n):
                p1 = int(torch.randint(0, 8, (1,), generator=g))
                p2 = int(torch.randint(24, T, (1,), generator=g))
                x[i, p1, 1] = 1.0
                x[i, p2, 1] = 1.0
                ys[i] = int((x[i, p1, 0] * x[i, p2, 0]) > 0.0)
            return x, ys
        tr, va, te = sample_seq(1024, gen), sample_seq(512, gen), sample_seq(512, gen)
        class GRUCls(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(2, 32, num_layers=2, batch_first=True)
                self.head = nn.Linear(32, 2)
            def forward(self, x):
                h, _ = self.gru(x)
                return self.head(h[:, -1])
        return GRUCls(), tr, va, te, "cls"

    if task_name == "ill_cond_reg":
        # Multi-scale ill-conditioned regression: features span 1000x scale -> gradients span 1000x across layers!
        scales = torch.logspace(-1.5, 1.5, 32)
        w_true = torch.randn(32, 1, generator=gen) / scales.unsqueeze(1)
        def sample_reg(n, g):
            x = torch.randn(n, 32, generator=g) * scales
            y = (x @ w_true).squeeze(-1) + torch.randn(n, generator=g) * 0.1
            return x, y
        tr, va, te = sample_reg(1024, gen), sample_reg(512, gen), sample_reg(512, gen)
        model = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        return model, tr, va, te, "reg"

    if task_name == "tf_scaled_s2":
        data = scaled_rel_s2_task(seed, train_examples=2048, eval_examples=600)
        model = ScaledMultimodalTransformer(4, S_VOCAB, S_FEAT_DIM, d_model=48, n_layers=2, n_heads=4, dropout=0.05)
        return model, data["train"], data["valid"], data["held_out"], "s2"

    if task_name == "tf_comm_prod":
        data = grounded_prod_task(seed, train_examples=1024, eval_examples=600)
        model = MultimodalSpeakerTransformer(d_model=48, n_layers=2, dropout=0.05)
        return model, data["train"], data["valid"], data["held_out"], "prod"

    raise ValueError(f"unknown external task {task_name!r}")


def _run_opt_job(job: tuple) -> dict:
    task_name, opt_name, lr, seed, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model, tr, va, te, kind = _make_ext_task(task_name, seed)
    opt = make_optimizer(opt_name, model.parameters(), lr=lr)
    tr_x, tr_y = tr

    for _ in range(steps):
        idx = torch.randint(len(tr_y), (64,), generator=gen)
        if kind == "cls":
            loss = F.cross_entropy(model(tr_x[idx]), tr_y[idx])
        elif kind == "reg":
            loss = F.mse_loss(model(tr_x[idx]).squeeze(-1), tr_y[idx])
        elif kind == "s2":
            loss = F.cross_entropy(model(tr_x[0][idx], tr_x[1][idx]), tr_y[idx])
        elif kind == "prod":
            ul = model(tr_x[0][idx], tr_x[1][idx])
            ls = grounded_prod_log_listener_scores(ul, tr_x[0][idx])
            null_col = torch.full((64, 1), math.log(0.25), dtype=ls.dtype)
            loss = F.cross_entropy(torch.cat([ls, null_col], dim=-1), tr_y[idx])
        if not torch.isfinite(loss):
            return {"task": task_name, "opt": opt_name, "lr": lr, "seed": seed,
                    "valid": -1e9 if kind == "reg" else 0.0, "held_out": -1e9 if kind == "reg" else 0.0, "nan": True}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    scores = {}
    with torch.no_grad():
        for sp_name, (ex, ey) in (("valid", va), ("held_out", te)):
            if kind == "cls":
                out = model(ex)
                scores[sp_name] = float((out.argmax(-1) == ey).float().mean()) if torch.isfinite(out).all() else 0.0
            elif kind == "reg":
                out = model(ex).squeeze(-1)
                scores[sp_name] = -float(F.mse_loss(out, ey)) if torch.isfinite(out).all() else -1e9
            elif kind == "s2":
                out = model(ex[0], ex[1])
                scores[sp_name] = float((out.argmax(-1) == ey).float().mean()) if torch.isfinite(out).all() else 0.0
            elif kind == "prod":
                ul = model(ex[0], ex[1])
                scores[sp_name] = _hard_listener_accuracy(ul, ex[0], ey) if torch.isfinite(ul).all() else 0.0
    return {"task": task_name, "opt": opt_name, "lr": lr, "seed": seed, **scores, "nan": False}


def run_arch_audit(*, workers: int = 10, seeds: int = 3, output: Path | None = None) -> dict:
    # Fair validation LR grid for EVERY architecture (selected strictly on `valid`, reported on `held_out`).
    lrs = (1e-3, 3e-3, 1e-2)
    configs = [
        ("S1", 1024, ("mixer_outer_1L", "path_sig_1hop", "tropical_attn", "tf_48_2L"), 1000),
        ("S1", 8192, ("mixer_outer_1L", "path_sig_1hop", "tropical_attn", "tf_48_2L", "tf_64_3L"), 1500),
        ("S2", 2048, ("mixer_outer_1L", "mixer_outer_2L", "path_sig_1hop", "path_sig_2hop", "tropical_attn", "tf_48_2L", "tf_64_3L"), 1200),
        ("S2", 8192, ("mixer_outer_1L", "mixer_outer_2L", "path_sig_1hop", "path_sig_2hop", "tropical_attn", "tf_48_2L", "tf_64_3L"), 1800),
        ("S3", 4096, ("mixer_outer_2L", "path_sig_1hop", "path_sig_2hop", "tropical_attn", "tf_48_2L", "tf_64_3L"), 1500),
        ("S3", 12288, ("mixer_outer_2L", "path_sig_1hop", "path_sig_2hop", "tropical_attn", "tf_48_2L", "tf_64_3L"), 2200),
        ("S4", 2048, ("belief_additive", "belief_mult", "multiturn_tf_48", "multiturn_tf_64"), 1200),
        ("S4", 8192, ("belief_additive", "belief_mult", "multiturn_tf_48", "multiturn_tf_64"), 1800),
    ]
    jobs = [(reg, ntr, arch, lr, s, steps)
            for reg, ntr, archs, steps in configs
            for arch in archs for lr in lrs for s in range(seeds)]
    print(f"Launching Part 1 Architecture Scaling Audit: {len(jobs)} jobs across {workers} workers...", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw = list(ex.map(_run_arch_job, jobs))
    elapsed = time.perf_counter() - t0
    print(f"Part 1 completed in {elapsed:.1f}s.", flush=True)

    # Select best LR per (regime, n_train, arch) strictly by mean `valid` accuracy!
    summary = []
    for reg, ntr, archs, _ in configs:
        print(f"\n=== {reg} (n_train={ntr}) ===", flush=True)
        for arch in archs:
            best_lr, best_va = None, -1.0
            for lr in lrs:
                rows = [r for r in raw if r["regime"] == reg and r["n_train"] == ntr and r["arch"] == arch and r["lr"] == lr]
                va = sum(r["valid"] for r in rows) / len(rows)
                if va > best_va:
                    best_va, best_lr = va, lr
            rows = [r for r in raw if r["regime"] == reg and r["n_train"] == ntr and r["arch"] == arch and r["lr"] == best_lr]
            ho = sum(r["held_out"] for r in rows) / len(rows)
            entry = {"regime": reg, "n_train": ntr, "arch": arch, "best_lr": best_lr,
                     "params": rows[0]["params"], "valid": best_va, "held_out": ho,
                     "held_out_min": min(r["held_out"] for r in rows)}
            if reg == "S4":
                entry["ho_repair"] = sum(r["ho_repair"] for r in rows) / len(rows)
                entry["zero_state"] = sum(r["zero_state"] for r in rows) / len(rows)
                print(f"  {arch:<16s} p={entry['params']:6d} lr={best_lr:<6g} | valid={best_va:6.1%} ho={ho:6.1%} "
                      f"(min {entry['held_out_min']:5.1%}) rep={entry['ho_repair']:6.1%} 0st={entry['zero_state']:6.1%}", flush=True)
            else:
                entry["shuf_utt"] = sum(r["control_shuffled_utt"] for r in rows) / len(rows)
                print(f"  {arch:<16s} p={entry['params']:6d} lr={best_lr:<6g} | valid={best_va:6.1%} ho={ho:6.1%} "
                      f"(min {entry['held_out_min']:5.1%}) shuf={entry['shuf_utt']:6.1%}", flush=True)
            summary.append(entry)

    payload = {"elapsed_s": round(elapsed, 1), "summary": summary, "raw": raw}
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=1))
    return payload


def run_opt_audit(*, workers: int = 10, seeds: int = 5, output: Path | None = None) -> dict:
    # Wide fair LR grid for EVERY optimizer (including tiny LRs for Lion and large LRs for Adam).
    lrs = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
    opts = ("adam", "adamw", "lion", "rms_adam", "rms_adamw")
    tasks = [
        ("deep_tanh_spiral", 800),
        ("cnn_shapes16", 600),
        ("gru_long_memory", 800),
        ("ill_cond_reg", 800),
        ("tf_scaled_s2", 1000),
        ("tf_comm_prod", 1000),
    ]
    jobs = [(tname, opt_n, lr, s, steps)
            for tname, steps in tasks for opt_n in opts for lr in lrs for s in range(seeds)]
    print(f"\nLaunching Part 2 External Optimizer Audit: {len(jobs)} jobs across {workers} workers...", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw = list(ex.map(_run_opt_job, jobs))
    elapsed = time.perf_counter() - t0
    print(f"Part 2 completed in {elapsed:.1f}s.", flush=True)

    summary = []
    for tname, _ in tasks:
        print(f"\n=== Optimizer task: {tname} ===", flush=True)
        for opt_n in opts:
            best_lr, best_va = None, -1e18
            for lr in lrs:
                rows = [r for r in raw if r["task"] == tname and r["opt"] == opt_n and r["lr"] == lr]
                va = sum(r["valid"] for r in rows) / len(rows)
                if va > best_va:
                    best_va, best_lr = va, lr
            rows = [r for r in raw if r["task"] == tname and r["opt"] == opt_n and r["lr"] == best_lr]
            ho = sum(r["held_out"] for r in rows) / len(rows)
            ho_std = math.sqrt(sum((r["held_out"] - ho) ** 2 for r in rows) / len(rows))
            n_nan = sum(int(r["nan"]) for r in rows)
            entry = {"task": tname, "opt": opt_n, "best_lr": best_lr, "valid": best_va,
                     "held_out": ho, "held_out_std": ho_std, "nans": n_nan}
            summary.append(entry)
            if tname == "ill_cond_reg":
                print(f"  {opt_n:<10s} best_lr={best_lr:<6g} | valid_mse={-best_va:8.4f} ho_mse={-ho:8.4f} ± {ho_std:.4f} (nans={n_nan})", flush=True)
            else:
                print(f"  {opt_n:<10s} best_lr={best_lr:<6g} | valid={best_va:6.1%} ho={ho:6.1%} ± {ho_std:4.1%} (nans={n_nan})", flush=True)

    payload = {"elapsed_s": round(elapsed, 1), "summary": summary, "raw": raw}
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=1))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("arch", "opt", "both"), default="both")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--opt-seeds", type=int, default=5)
    parser.add_argument("--output-arch", type=Path, default=Path("runs/scaling-arch.json"))
    parser.add_argument("--output-opt", type=Path, default=Path("runs/scaling-opt.json"))
    args = parser.parse_args()
    if args.part in ("arch", "both"):
        run_arch_audit(workers=args.workers, seeds=args.seeds, output=args.output_arch)
    if args.part in ("opt", "both"):
        run_opt_audit(workers=args.workers, seeds=args.opt_seeds, output=args.output_opt)


if __name__ == "__main__":
    main()
