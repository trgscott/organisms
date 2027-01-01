"""Milestone 6-1: Raw Visual-Patch Perception + Character-Level English Grounded World.

Moves decisively beyond Milestone 5's pre-parsed 10-float object vectors and 12-token toy
grammar toward natural sensory and linguistic interfaces using the exact same generic
`[L, V]` language + `[P, C]` perceptual tensor contract:

  - Stream 0 (`text`):  `(48, 28)` raw character-level variable-length English instructions
    (`0=PAD`, `1=' '`, `2..27='a'..'z'`), featuring multi-word synonyms (`red/crimson`,
    `circle/ball`, `left of/west of`, ...), paraphrases, and strictly held-out English
    phrasing templates — zero word tokenizers and zero word-embedding tables.
  - Stream 1 (`image`): `(16, 108)` raw RGB visual patches (`4x4` grid of `6x6x3` patches)
    from a rendered `24x24x3` continuous RGB canvas containing 4 anti-aliased colored shapes
    with continuous sub-pixel jitter (bleeding across patch boundaries), RGB lighting/tint
    jitter, and additive Gaussian pixel noise (`sigma=0.10`) — zero pre-parsed object slots
    and zero explicit `(x, y)` coordinate inputs!
  - Action target: spatial patch index `0..15` on the `4x4` visual grid containing the target
    object's center.

Strict 3-way disjoint compositional & phrasing splits (`train` / `valid` / `held_out`) plus
four airtight negative controls (`control_world_only`, `control_text_only`,
`control_shuffled_words`, `control_shuffled_chars`), a 28-primitive `Graph` witness, and a
fair tuned Vision-Language Transformer (`ViTVLM`: grounded vs. next-character LM).

Run:
  .venv/bin/python -m substrate.natural_world --seeds 3 --steps 1000 --examples 2048
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from substrate.graph import Builder, Graph, check
from substrate.training import accuracy, train
from substrate.world import (
    HELD_OUT_COMBOS, INITIAL_STATE_DIM, TRAIN_COMBOS_DISJOINT, VALID_COMBOS,
)


IMG_SIZE = 24
PATCH_SIZE = 6
GRID_SIDE = IMG_SIZE // PATCH_SIZE  # 4
N_PATCHES = GRID_SIDE * GRID_SIDE   # 16
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3  # 108 raw RGB floats per patch

CHAR_VOCAB_SIZE = 28  # 0=PAD, 1=' ', 2..27='a'..'z'
MAX_TEXT_LEN = 48

# Base RGB colors (0..1 before per-episode tint jitter and [-1, 1] normalization)
_BASE_RGB = (
    (0.92, 0.14, 0.14),  # 0: red / crimson
    (0.14, 0.36, 0.94),  # 1: blue / cobalt
    (0.14, 0.84, 0.24),  # 2: green / emerald
    (0.95, 0.82, 0.10),  # 3: yellow / gold
)
_BG_RGB = (0.10, 0.12, 0.15)

_COLOR_WORDS = (
    ("red", "crimson"),
    ("blue", "cobalt"),
    ("green", "emerald"),
    ("yellow", "gold"),
)
_SHAPE_WORDS = (
    ("circle", "ball"),
    ("square", "box"),
    ("cross", "plus"),
    ("ring", "hoop"),
)
_REL_WORDS = {
    "left": ("left of", "west of"),
    "right": ("right of", "east of"),
    "above": ("above", "over"),
    "below": ("below", "under"),
}

_ATTR_TEMPLATES = {
    "train": (
        "pick the {c} {s}",
        "find a {c} {s}",
        "click {c} {s}",
        "select the {c} {s} now",
    ),
    "valid": (
        "pick a {c} {s} now",
        "select {c} {s}",
    ),
    "held_out": (
        "find the {c} {s} now",
        "pick {c} {s}",
    ),
}
_REL_TEMPLATES = {
    "train": (
        "pick the {a} {r} the {rc} {rs}",
        "find the {a} one {r} {rc} {rs}",
        "click {a} {r} the {rc} {rs}",
    ),
    "valid": (
        "select the {a} {r} {rc} {rs}",
        "pick {a} one {r} the {rc} {rs}",
    ),
    "held_out": (
        "find the {a} {r} the {rc} {rs}",
        "select {a} one {r} {rc} {rs}",
    ),
}

# Precomputed pixel coordinate grid for fast vectorized 24x24 anti-aliased rendering.
_PY = torch.arange(IMG_SIZE, dtype=torch.float32).unsqueeze(1).expand(IMG_SIZE, IMG_SIZE)
_PX = torch.arange(IMG_SIZE, dtype=torch.float32).unsqueeze(0).expand(IMG_SIZE, IMG_SIZE)


def _encode_chars(text: str) -> torch.Tensor:
    out = torch.zeros(MAX_TEXT_LEN, CHAR_VOCAB_SIZE, dtype=torch.float32)
    s = text.lower()[:MAX_TEXT_LEN]
    for i, ch in enumerate(s):
        if ch == " ":
            out[i, 1] = 1.0
        elif "a" <= ch <= "z":
            out[i, 2 + (ord(ch) - ord("a"))] = 1.0
        else:
            out[i, 0] = 1.0
    if len(s) < MAX_TEXT_LEN:
        out[len(s):, 0] = 1.0
    return out


def _render_scene_patches(cells: list[int], pairs: list[tuple[int, int]],
                          gen: torch.Generator, noise_std: float = 0.10) -> torch.Tensor:
    """Render 4 anti-aliased colored shapes onto a 24x24x3 noisy RGB image and slice into (16, 108) patches."""
    img = torch.tensor(_BG_RGB, dtype=torch.float32).view(1, 1, 3).expand(IMG_SIZE, IMG_SIZE, 3).clone()
    for cell, (color, shape) in zip(cells, pairs):
        row, col = divmod(cell, GRID_SIDE)
        # Continuous sub-pixel jitter within [-0.8, +0.8] px (edges bleed across patch boundaries!)
        jx = float((torch.rand(1, generator=gen).item() * 1.6) - 0.8)
        jy = float((torch.rand(1, generator=gen).item() * 1.6) - 0.8)
        cx = col * PATCH_SIZE + (PATCH_SIZE - 1) * 0.5 + jx
        cy = row * PATCH_SIZE + (PATCH_SIZE - 1) * 0.5 + jy
        dx = _PX - cx
        dy = _PY - cy
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)

        if shape == 0:  # smooth anti-aliased filled circle
            alpha = (2.55 - dist).clamp(0.0, 1.0)
        elif shape == 1:  # filled square
            linf = torch.maximum(dx.abs(), dy.abs())
            alpha = (2.35 - linf).clamp(0.0, 1.0)
        elif shape == 2:  # thick cross / plus
            arm_h = torch.minimum((0.85 - dy.abs()).clamp(0.0, 1.0), (2.65 - dx.abs()).clamp(0.0, 1.0))
            arm_v = torch.minimum((0.85 - dx.abs()).clamp(0.0, 1.0), (2.65 - dy.abs()).clamp(0.0, 1.0))
            alpha = torch.maximum(arm_h, arm_v)
        else:  # anti-aliased hollow ring / hoop
            outer = (2.75 - dist).clamp(0.0, 1.0)
            inner = (dist - 1.15).clamp(0.0, 1.0)
            alpha = (outer * inner).clamp(0.0, 1.0)

        # Per-object RGB lighting/tint jitter
        jitter = (torch.rand(3, generator=gen) * 0.20 - 0.10)
        rgb = (torch.tensor(_BASE_RGB[color], dtype=torch.float32) + jitter).clamp(0.02, 0.99)
        img = img * (1.0 - alpha.unsqueeze(-1)) + rgb.view(1, 1, 3) * alpha.unsqueeze(-1)

    if noise_std > 0.0:
        img = img + torch.randn(IMG_SIZE, IMG_SIZE, 3, generator=gen) * noise_std
    # Normalize RGB from [0, 1] roughly to [-1, 1] and reshape cleanly into (16, 108) patches.
    img = (img - 0.5) * 2.0
    patches = img.view(GRID_SIDE, PATCH_SIZE, GRID_SIDE, PATCH_SIZE, 3)
    patches = patches.permute(0, 2, 1, 3, 4).reshape(N_PATCHES, PATCH_DIM)
    return patches


def _rel_ok_grid(rel: str, cell_a: int, cell_b: int) -> bool:
    ra, ca = divmod(cell_a, GRID_SIDE)
    rb, cb = divmod(cell_b, GRID_SIDE)
    if rel == "left":
        return ca < cb
    if rel == "right":
        return ca > cb
    if rel == "above":
        return ra < rb
    if rel == "below":
        return ra > rb
    return False


def _make_natural_split(seed: int, n_examples: int, *, split: str,
                        allowed: set[tuple[int, int]],
                        required: set[tuple[int, int]] | None = None,
                        rel_fraction: float = 0.65,
                        noise_std: float = 0.10,
                        zero_text: bool = False,
                        zero_image: bool = False,
                        shuffle_words: bool = False,
                        shuffle_chars: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    texts = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    images = torch.zeros(n_examples, N_PATCHES, PATCH_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)

    pool = sorted(allowed)
    req_pool = sorted(required) if required is not None else pool
    rels = ("left", "right", "above", "below")

    done = 0
    while done < n_examples:
        want_rel = float(torch.rand(1, generator=gen).item()) < rel_fraction
        cells = torch.randperm(N_PATCHES, generator=gen)[:4].tolist()

        if not want_rel:
            # 4 distinct pairs strictly from this split's own pool (100% uniform visual symmetry -> exact 25% world-only!).
            if len(pool) < 4:
                continue
            p4 = torch.randperm(len(pool), generator=gen)[:4].tolist()
            pairs = [pool[k] for k in p4]
            t_idx = int(torch.randint(4, (1,), generator=gen).item())
            tc, ts = pairs[t_idx]
            target_cell = cells[t_idx]
            c_word = _COLOR_WORDS[tc][int(torch.randint(2, (1,), generator=gen).item())]
            s_word = _SHAPE_WORDS[ts][int(torch.randint(2, (1,), generator=gen).item())]
            tmpl = _ATTR_TEMPLATES[split][int(torch.randint(len(_ATTR_TEMPLATES[split]), (1,), generator=gen).item())]
            sentence = tmpl.format(c=c_word, s=s_word)
        else:
            # 3 symmetric twin pairs (A, A, B, B, C, C) strictly from this split's own pool at 6 UNIFORM
            # random cells on the 4x4 grid -> exact 1/6 (16.7%) visual-only symmetry AND kills the
            # spatial-extremum shortcut (target is NOT simply the leftmost/topmost object in the scene!).
            cells = torch.randperm(N_PATCHES, generator=gen)[:6].tolist()
            p3 = torch.randperm(len(pool), generator=gen)[:3].tolist()
            pA, pB, pC = pool[p3[0]], pool[p3[1]], pool[p3[2]]
            pairs = [pA, pA, pB, pB, pC, pC]
            operm = torch.randperm(6, generator=gen).tolist()
            pairs = [pairs[k] for k in operm]

            # Enumerate all unambiguous 2D relational queries across all 6 objects:
            # `t_i` (pair X) satisfies `rel` to AT LEAST ONE copy of landmark pair Y while its twin `tw_i`
            # satisfies `rel` to NO copy of Y.
            q_cands = []
            for t_i in range(6):
                p_tgt = pairs[t_i]
                tw_i = next(j for j in range(6) if j != t_i and pairs[j] == p_tgt)
                other_pairs = sorted({p for p in pairs if p != p_tgt})
                for p_ref in other_pairs:
                    ref_slots = [j for j in range(6) if pairs[j] == p_ref]
                    for rel in rels:
                        t_ok = any(_rel_ok_grid(rel, cells[t_i], cells[r_j]) for r_j in ref_slots)
                        tw_ok = any(_rel_ok_grid(rel, cells[tw_i], cells[r_j]) for r_j in ref_slots)
                        if t_ok and not tw_ok:
                            q_cands.append((t_i, p_tgt, p_ref, rel))
            if not q_cands:
                continue
            t_i, p_tgt, p_ref, rel = q_cands[int(torch.randint(len(q_cands), (1,), generator=gen).item())]
            target_cell = cells[t_i]
            # Name target by color or shape (preferring an attribute unique to p_tgt among the 3 scene pairs).
            other_c = {p[0] for p in pairs if p != p_tgt}
            other_s = {p[1] for p in pairs if p != p_tgt}
            a_choices = []
            if p_tgt[0] not in other_c:
                a_choices.append(_COLOR_WORDS[p_tgt[0]][int(torch.randint(2, (1,), generator=gen).item())])
            if p_tgt[1] not in other_s:
                a_choices.append(_SHAPE_WORDS[p_tgt[1]][int(torch.randint(2, (1,), generator=gen).item())])
            if not a_choices:
                a_choices.append(
                    f"{_COLOR_WORDS[p_tgt[0]][int(torch.randint(2, (1,), generator=gen).item())]} "
                    f"{_SHAPE_WORDS[p_tgt[1]][int(torch.randint(2, (1,), generator=gen).item())]}"
                )
            a_word = a_choices[int(torch.randint(len(a_choices), (1,), generator=gen).item())]
            r_word = _REL_WORDS[rel][int(torch.randint(2, (1,), generator=gen).item())]
            rc_word = _COLOR_WORDS[p_ref[0]][int(torch.randint(2, (1,), generator=gen).item())]
            rs_word = _SHAPE_WORDS[p_ref[1]][int(torch.randint(2, (1,), generator=gen).item())]
            tmpl = _REL_TEMPLATES[split][int(torch.randint(len(_REL_TEMPLATES[split]), (1,), generator=gen).item())]
            sentence = tmpl.format(a=a_word, r=r_word, rc=rc_word, rs=rs_word)

        if shuffle_words:
            ws = sentence.split(" ")
            wp = torch.randperm(len(ws), generator=gen).tolist()
            sentence = " ".join(ws[k] for k in wp)
        elif shuffle_chars:
            cs = list(sentence)
            cp = torch.randperm(len(cs), generator=gen).tolist()
            sentence = "".join(cs[k] for k in cp)

        if not zero_text:
            texts[done] = _encode_chars(sentence)
        if not zero_image:
            images[done] = _render_scene_patches(cells, pairs, gen, noise_std=noise_std)
        targets[done] = target_cell
        done += 1

    return [texts, images], targets


_PARTNER_COLOR_TEMPLATES = {
    "train": ("same color not {c} {s}", "other {c} besides {s}"),
    "valid": ("match hue not {c} {s}",),
    "held_out": ("twin tint not {c} {s}",),
}
_PARTNER_SHAPE_TEMPLATES = {
    "train": ("same shape not {c} {s}", "other {s} besides {c}"),
    "valid": ("match form not {c} {s}",),
    "held_out": ("twin kind not {c} {s}",),
}


def _make_natural_partner_split(seed: int, n_examples: int, *, split: str, mode: str,
                                allowed: set[tuple[int, int]],
                                required: set[tuple[int, int]] | None = None,
                                noise_std: float = 0.10,
                                zero_text: bool = False,
                                shuffle_words: bool = False,
                                shuffle_chars: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Generate raw-RGB 6-object Latin-ring scenes for conflicting zero-replay continual shift:
      - `mode="direct"` : `"pick the {c} {s}"` -> target is `(c, s)`
      - `mode="partner"`: `"same color not {c} {s}"` -> unique same-color partner `(c, s')`;
                          `"same shape not {c} {s}"` -> unique same-shape partner `(c', s)`
                          (picking `(c, s)` itself is ALWAYS 0% wrong!).
    """
    gen = torch.Generator().manual_seed(seed)
    texts = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    images = torch.zeros(n_examples, N_PATCHES, PATCH_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)
    done = 0
    while done < n_examples:
        c_perm = torch.randperm(4, generator=gen)[:3].tolist()
        s_perm = torch.randperm(4, generator=gen)[:3].tolist()
        pairs = [
            (c_perm[0], s_perm[0]), (c_perm[0], s_perm[1]),
            (c_perm[1], s_perm[1]), (c_perm[1], s_perm[2]),
            (c_perm[2], s_perm[2]), (c_perm[2], s_perm[0]),
        ]
        operm = torch.randperm(6, generator=gen).tolist()
        pairs = [pairs[k] for k in operm]
        cells = torch.randperm(N_PATCHES, generator=gen)[:6].tolist()
        cands = []
        for idx, (c, s) in enumerate(pairs):
            if (c, s) not in allowed:
                continue
            if required is not None and (c, s) not in required:
                continue
            if mode == "direct":
                cands.append(("direct", c, s, cells[idx]))
            else:
                same_c = [j for j, (cj, _) in enumerate(pairs) if cj == c and j != idx][0]
                same_s = [j for j, (_, sj) in enumerate(pairs) if sj == s and j != idx][0]
                cands.append(("color", c, s, cells[same_c]))
                cands.append(("shape", c, s, cells[same_s]))
        if not cands:
            continue
        kind, c, s, target_cell = cands[int(torch.randint(len(cands), (1,), generator=gen).item())]
        c_word = _COLOR_WORDS[c][int(torch.randint(2, (1,), generator=gen).item())]
        s_word = _SHAPE_WORDS[s][int(torch.randint(2, (1,), generator=gen).item())]
        if kind == "direct":
            tmpls = _ATTR_TEMPLATES[split]
        elif kind == "color":
            tmpls = _PARTNER_COLOR_TEMPLATES[split]
        else:
            tmpls = _PARTNER_SHAPE_TEMPLATES[split]
        sentence = tmpls[int(torch.randint(len(tmpls), (1,), generator=gen).item())].format(c=c_word, s=s_word)
        if shuffle_words:
            ws = sentence.split(" ")
            wp = torch.randperm(len(ws), generator=gen).tolist()
            sentence = " ".join(ws[k] for k in wp)
        elif shuffle_chars:
            cs = list(sentence)
            cp = torch.randperm(len(cs), generator=gen).tolist()
            sentence = "".join(cs[k] for k in cp)
        if not zero_text:
            texts[done] = _encode_chars(sentence)
        images[done] = _render_scene_patches(cells, pairs, gen, noise_std=noise_std)
        targets[done] = target_cell
        done += 1
    return [texts, images], targets


def natural_vision_lang_task(seed: int, *, train_examples: int = 2048, eval_examples: int = 800,
                             noise_std: float = 0.10) -> dict:
    """Milestone 6-1: Raw 24x24 RGB Visual Patches `[16, 108]` + Raw Char-Level English `[48, 28]`.

    Strict 3-way disjoint `(color, shape)` pools AND unseen English phrasing templates:
      - `train`:    all 4 scene objects strictly from `TRAIN_COMBOS_DISJOINT` (8 pairs) + train phrasings
      - `valid`:    all 4 scene objects strictly from `VALID_COMBOS` (4 disjoint pairs) + unseen valid phrasings
      - `held_out`: all 4 scene objects strictly from `HELD_OUT_COMBOS` (4 untouched diagonal pairs) + unseen held-out phrasings
    """
    return {
        "train": _make_natural_split(seed * 1000 + 1, train_examples, split="train",
                                     allowed=TRAIN_COMBOS_DISJOINT, noise_std=noise_std),
        "valid": _make_natural_split(seed * 1000 + 2, eval_examples, split="valid",
                                     allowed=VALID_COMBOS, noise_std=noise_std),
        "held_out": _make_natural_split(seed * 1000 + 3, eval_examples, split="held_out",
                                        allowed=HELD_OUT_COMBOS, noise_std=noise_std),
        "held_out_rel_only": _make_natural_split(seed * 1000 + 4, eval_examples, split="held_out",
                                                 allowed=HELD_OUT_COMBOS, rel_fraction=1.0, noise_std=noise_std),
        "control_shuffled_words": _make_natural_split(seed * 1000 + 5, eval_examples, split="held_out",
                                                      allowed=HELD_OUT_COMBOS, rel_fraction=1.0,
                                                      noise_std=noise_std, shuffle_words=True),
        "control_shuffled_chars": _make_natural_split(seed * 1000 + 6, eval_examples, split="held_out",
                                                      allowed=HELD_OUT_COMBOS, rel_fraction=1.0,
                                                      noise_std=noise_std, shuffle_chars=True),
        "control_world_only": _make_natural_split(seed * 1000 + 7, eval_examples, split="held_out",
                                                  allowed=HELD_OUT_COMBOS, noise_std=noise_std, zero_text=True),
        "control_text_only": _make_natural_split(seed * 1000 + 8, eval_examples, split="held_out",
                                                 allowed=HELD_OUT_COMBOS, noise_std=noise_std, zero_image=True),
    }


# =============================================================================
# 28-Primitive Expressiveness Witness (Raw RGB Vision + Raw Char English)
# =============================================================================


def natural_vlm_witness(width: int = 32) -> Graph:
    """Hand-built 28-primitive Graph expressiveness witness for Milestone 6-1 (`natural_vision_lang`).

    Built strictly from generic primitives (zero Conv2d, zero tokenizer, zero ViT block):
      - Character-level English encoder: 3-char shift window (`concat(c, shift±1)`) -> ReLU ->
        causal `scan` RNN (`h_t = tanh(W_x x_t + W_h h_{t-1})`) reading variable-length phrases.
      - Raw RGB patch visual encoder: shared per-patch projection (`108 -> W`) + learned
        spatial patch coordinate embedding (`param (16, W)`) + pairwise object-landmark
        self-attention over the 16 visual patches -> `(16,)` pointing logits.
    """
    b = Builder((MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM))
    txt, img = b.input(0), b.input(1)

    # 1. Raw character 3-gram local window + recurrent scan encoder (variable-length English).
    c_l = b.add("shift", txt, axis=0, k=-1)
    c_r = b.add("shift", txt, axis=0, k=1)
    c_win = b.add("concat", c_l, txt, c_r, axis=1)  # (48, 84)
    c_h = b.add("relu", b.linear(c_win, "cw", CHAR_VOCAB_SIZE * 3, width))  # (48, W)
    step = Builder(params=b.params)
    h_new = step.add("tanh", step.add("add", step.linear(step.input(0), "rx", width, width),
                                      step.linear(step.input(1), "rh", width, width, bias=False)))
    b.body("char_rnn", step, h_new)
    states = b.add("scan", c_h, b.param("h0", (width,)), body="char_rnn", axis=0)  # (48, W)
    u_sum = b.add("add", b.add("reduce", states, kind="max", axis=0),
                  b.add("reduce", states, kind="mean", axis=0))  # (W,)
    q_ref = b.linear(u_sum, "q_ref", width, width)
    q_tgt = b.linear(u_sum, "q_tgt", width, width)

    # 2. Raw RGB patch encoder (108 raw pixels -> W) + learned 2D patch position code (16, W).
    v0 = b.add("relu", b.linear(img, "vp", PATCH_DIM, width))  # (16, W)
    pos = b.param("pos", (N_PATCHES, width), std=0.1, mean=0.0)
    v = b.add("add", v0, pos)  # (16, W)

    # 3. Attend over the 16 visual patches to locate landmark & compute relative visual+spatial features.
    ref_log = b.add("matmul", v, b.add("reshape", q_ref, shape=[width, 1]))  # (16, 1)
    ref_log = b.add("sub", ref_log, b.add("reduce", ref_log, kind="max", axis=0, keep=True))
    ref_e = b.add("exp", b.add("mul", ref_log, b.const(2.0)))
    ref_w = b.add("div", ref_e, b.add("reduce", ref_e, kind="sum", axis=0, keep=True))
    ref_ctx = b.add("reduce", b.add("mul", v, ref_w), kind="sum", axis=0, keep=True)  # (1, W)

    diff = b.add("sub", v, ref_ctx)  # (16, W)
    fused = b.add("concat", v, diff, b.add("mul", v, q_tgt), b.add("mul", diff, q_tgt), axis=1)  # (16, 4W)
    h_out = b.add("relu", b.linear(fused, "hf", width * 4, width))
    logits = b.add("reshape", b.linear(h_out, "ho", width, 1), shape=[N_PATCHES])
    return b.graph(logits)


# =============================================================================
# Fair Tuned Vision-Language Transformer Baselines (Grounded vs. Next-Char LM)
# =============================================================================


class ViTVLM(nn.Module):
    """Fair Vision-Language Transformer over raw RGB patches `[16, 108]` and raw chars `[48, 28]`.

    Supports BOTH pure grounded pointing loss (`grounded_only`) AND next-character LM
    joint/pretraining (`next_char_joint`, `next_char_pretrain`) on the exact same architecture.
    """

    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        # Vision stem: raw 6x6x3 RGB patch projection + learned 2D patch position embeddings
        self.patch_proj = nn.Sequential(nn.Linear(PATCH_DIM, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.patch_pos = nn.Parameter(torch.randn(1, N_PATCHES, d_model) * 0.02)
        # Character-level English stem: 1D char Conv (k=3) + positional embedding (stride 2 -> 24 tokens)
        self.char_conv = nn.Conv1d(CHAR_VOCAB_SIZE, d_model, kernel_size=3, padding=1)
        self.char_pos = nn.Parameter(torch.randn(1, MAX_TEXT_LEN, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.point_head = nn.Linear(d_model, 1)
        self.char_head = nn.Linear(d_model, CHAR_VOCAB_SIZE)

    def forward(self, text: torch.Tensor, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v_tok = self.patch_proj(patches) + self.patch_pos  # (B, 16, D)
        c_tok = F.gelu(self.char_conv(text.transpose(1, 2)).transpose(1, 2)) + self.char_pos  # (B, 48, D)
        # Pool chars by 2 to keep Transformer sequence length compact (16 + 24 = 40) while preserving order;
        # next-char head predicts directly from causal/shifted full char tokens when needed.
        c_tok2 = 0.5 * (c_tok[:, 0::2] + c_tok[:, 1::2])  # (B, 24, D)
        h = self.core(torch.cat([v_tok, c_tok2], dim=1))
        patch_logits = self.point_head(h[:, :N_PATCHES]).squeeze(-1)
        # Causal char logits over `c_tok[:, :-1]` conditioned on global visual summary
        v_summary = h[:, :N_PATCHES].mean(dim=1, keepdim=True)
        char_logits = self.char_head(c_tok[:, :-1] + v_summary)
        return patch_logits, char_logits


def eval_vit_vlm(data: dict, *, mode: str = "grounded_only", d_model: int = 48, n_layers: int = 2,
                 lr: float = 3e-3, weight_decay: float = 0.02, dropout: float = 0.05,
                 steps: int = 1000, batch: int = 64, seeds: int = 3) -> dict:
    (tx_tr, im_tr), y_tr = data["train"]
    splits = ("valid", "held_out", "held_out_rel_only", "control_shuffled_words",
              "control_shuffled_chars", "control_world_only", "control_text_only")
    out = {k: [] for k in splits}
    n_params = 0
    for s in range(seeds):
        torch.manual_seed(s)
        gen = torch.Generator().manual_seed(s)
        model = ViTVLM(d_model=d_model, n_layers=n_layers, dropout=dropout)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for step in range(steps):
            idx = torch.randint(len(y_tr), (batch,), generator=gen)
            p_log, c_log = model(tx_tr[idx], im_tr[idx])
            loss_p = F.cross_entropy(p_log, y_tr[idx])
            c_tgt = tx_tr[idx, 1:].argmax(-1)
            loss_c = F.cross_entropy(c_log.reshape(-1, CHAR_VOCAB_SIZE), c_tgt.reshape(-1))
            if mode == "grounded_only":
                lv = loss_p
            elif mode == "next_char_joint":
                lv = 0.2 * loss_p + 0.8 * loss_c
            elif mode == "next_char_pretrain":
                lv = loss_c if step < int(0.8 * steps) else loss_p
            else:
                raise ValueError(f"unknown mode {mode!r}")
            opt.zero_grad(set_to_none=True)
            lv.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            for sp in splits:
                (tx_ev, im_ev), y_ev = data[sp]
                pred = model(tx_ev, im_ev)[0].argmax(-1)
                out[sp].append(float((pred == y_ev).float().mean()))
    return {"parameters": n_params, **{k: sum(v) / len(v) for k, v in out.items()}}


# =============================================================================
# Milestone 7 Bridge: `natural_dialogue` (2-Turn Physical Raw-RGB + Raw-Char Repair)
# =============================================================================


def _make_patch_border_mask() -> torch.Tensor:
    m = torch.zeros(PATCH_SIZE, PATCH_SIZE, 3, dtype=torch.float32)
    m[0, :, :] = 1.0
    m[-1, :, :] = 1.0
    m[:, 0, :] = 1.0
    m[:, -1, :] = 1.0
    return m.reshape(PATCH_DIM)


PATCH_BORDER_MASK = _make_patch_border_mask()

# Disjoint raw-character English Turn-2 teacher repair phrasings (codes: 0=YES, 1=LEFT, 2=RIGHT, 3=ABOVE, 4=BELOW):
# 4 diverse train carriers so the model learns the invariant words ("yes/left/right/above/below")
# rather than memorizing 2 strings; `valid` and `held_out` remain strictly unseen carrier phrasings!
_DIALOGUE_FB_STRINGS = (
    # 0..3: 4 diverse train phrasings
    ("yes keep that one", "no go left of it", "no go right of it", "no look above it", "no look below it"),
    ("yes good choice", "not there try left", "not there try right", "not there try above", "not there try below"),
    ("yes right spot", "wrong move left", "wrong move right", "wrong move above", "wrong move below"),
    ("yes stay there", "nope shift left", "nope shift right", "nope shift above", "nope shift below"),
    # 4: unseen valid phrasing
    ("yes hold this item", "bad pick head left", "bad pick head right", "bad pick head above", "bad pick head below"),
    # 5: unseen held-out phrasing
    ("yes lock that cell", "missed aim go left", "missed aim go right", "missed aim go above", "missed aim go below"),
)


def _build_dialogue_fb_banks() -> torch.Tensor:
    # Banks 0..3: train; Bank 4: valid; Bank 5: held_out; Bank 6: char-shuffled held_out; Bank 7: zero feedback.
    banks = torch.zeros(8, 5, MAX_TEXT_LEN, CHAR_VOCAB_SIZE, dtype=torch.float32)
    for b_i, strs in enumerate(_DIALOGUE_FB_STRINGS):
        for c_i, s in enumerate(strs):
            banks[b_i, c_i] = _encode_chars(s)
    gen = torch.Generator().manual_seed(777)
    for c_i, s in enumerate(_DIALOGUE_FB_STRINGS[5]):
        cs = list(s)
        cp = torch.randperm(len(cs), generator=gen).tolist()
        banks[6, c_i] = _encode_chars("".join(cs[k] for k in cp))
    return banks


DIALOGUE_FB_BANKS = _build_dialogue_fb_banks()


def _direction_code(cell_from: int, cell_to: int) -> int:
    """Return exact 2D directional repair code from `cell_from` to `cell_to` (0=YES, 1=L, 2=R, 3=A, 4=B)."""
    if cell_from == cell_to:
        return 0
    rf, cf = divmod(cell_from, GRID_SIDE)
    rt, ct = divmod(cell_to, GRID_SIDE)
    dr, dc = rt - rf, ct - cf
    if abs(dc) >= abs(dr):
        return 1 if dc < 0 else 2
    return 3 if dr < 0 else 4


_SINGLE_ATTR_TEMPLATES = {
    "train": ("pick the {a} one", "grab a {a} object", "find the {a} shape"),
    "valid": ("choose the {a} piece", "select a {a} item"),
    "held_out": ("touch the {a} mark", "point to a {a} form"),
}


def _make_natural_dialogue_split(seed: int, n_examples: int, *, split: str,
                                 allowed: set[tuple[int, int]] | None = None,
                                 noise_std: float = 0.10,
                                 zero_text: bool = False,
                                 zero_feedback: bool = False,
                                 shuffle_chars: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Generate 2-turn raw-RGB (`[16, 108]`) + raw-char English (`[48, 28]`) interactive repair episodes.

    Uses the exact symmetric 6-object sampling construction of `grounded_dialogue` (zero leakage):
      - `train`: 3 queried-attribute values × both pairs in `TRAIN_COMBOS_DISJOINT` (exact 50% Turn-1 ceiling!).
      - `valid`: 3 values × (1 `VALID_COMBOS` + 1 `TRAIN_COMBOS_DISJOINT`), fair 50/50 target flip.
      - `held_out`: 3 values × (1 `HELD_OUT_COMBOS` + 1 `TRAIN_COMBOS_DISJOINT`), target = unseen diagonal combo.
      - Turn 1 names ONE attribute (`"pick the crimson one"` or `"pick the circle one"`, matching
        TWO distinct objects). Turn 2 draws a bright RGB cursor around `a_1` and emits raw-char
        directional feedback (`yes/left/right/above/below`, NEVER repeating the Turn-1 attribute!).
    """
    gen = torch.Generator().manual_seed(seed)
    text1 = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    patches1 = torch.zeros(n_examples, N_PATCHES, PATCH_DIM)
    resp_code = torch.zeros(n_examples, N_PATCHES, dtype=torch.long)
    bank_id = torch.zeros(n_examples, dtype=torch.long)
    targets = torch.zeros(n_examples, dtype=torch.long)

    for done in range(n_examples):
        ask_color = bool(int(torch.randint(2, (1,), generator=gen).item()) == 0)
        vals = torch.randperm(4, generator=gen)[:3].tolist()
        pairs: list[tuple[int, int]] = []
        if split == "train":
            for v in vals:
                matching = [p for p in sorted(TRAIN_COMBOS_DISJOINT) if p[0 if ask_color else 1] == v]
                pairs.extend(matching)
            chosen_val = vals[int(torch.randint(3, (1,), generator=gen).item())]
            m_idx = [i for i, p in enumerate(pairs) if p[0 if ask_color else 1] == chosen_val]
            target_raw = m_idx[int(torch.randint(2, (1,), generator=gen).item())]
        elif split == "valid":
            for v in vals:
                sp = next(p for p in sorted(VALID_COMBOS) if p[0 if ask_color else 1] == v)
                tr_cands = [p for p in sorted(TRAIN_COMBOS_DISJOINT) if p[0 if ask_color else 1] == v]
                tr_p = tr_cands[int(torch.randint(len(tr_cands), (1,), generator=gen).item())]
                pairs.extend([sp, tr_p])
            chosen_val = vals[int(torch.randint(3, (1,), generator=gen).item())]
            m_idx = [i for i, p in enumerate(pairs) if p[0 if ask_color else 1] == chosen_val]
            target_raw = m_idx[int(torch.randint(2, (1,), generator=gen).item())]
        else:
            # Held-out: ALL 6 scene objects are 100% UNSEEN in training (3 HELD_OUT + 3 VALID),
            # eliminating seen-vs-unseen RGB familiarity bias while keeping target strictly in HELD_OUT_COMBOS!
            for v in vals:
                ho_p = next(p for p in sorted(HELD_OUT_COMBOS) if p[0 if ask_color else 1] == v)
                va_p = next(p for p in sorted(VALID_COMBOS) if p[0 if ask_color else 1] == v)
                pairs.extend([ho_p, va_p])
            chosen_val = vals[int(torch.randint(3, (1,), generator=gen).item())]
            m_idx = [i for i, p in enumerate(pairs) if p[0 if ask_color else 1] == chosen_val]
            target_raw = m_idx[0]

        operm = torch.randperm(6, generator=gen).tolist()
        pairs = [pairs[k] for k in operm]
        t_slot = operm.index(target_raw)
        cells = torch.randperm(N_PATCHES, generator=gen)[:6].tolist()
        t_cell = cells[t_slot]
        tc, ts = pairs[t_slot]

        a_word = (_COLOR_WORDS[tc][int(torch.randint(2, (1,), generator=gen).item())]
                  if ask_color else _SHAPE_WORDS[ts][int(torch.randint(2, (1,), generator=gen).item())])
        tmpl = _SINGLE_ATTR_TEMPLATES[split][int(torch.randint(len(_SINGLE_ATTR_TEMPLATES[split]), (1,), generator=gen).item())]
        sentence = tmpl.format(a=a_word)
        if shuffle_chars:
            cs = list(sentence)
            cp = torch.randperm(len(cs), generator=gen).tolist()
            sentence = "".join(cs[k] for k in cp)

        if not zero_text:
            text1[done] = _encode_chars(sentence)
        patches1[done] = _render_scene_patches(cells, pairs, gen, noise_std=noise_std)
        for j in range(N_PATCHES):
            resp_code[done, j] = _direction_code(j, t_cell)

        if zero_text or zero_feedback:
            bank_id[done] = 7
        elif shuffle_chars:
            bank_id[done] = 6
        elif split == "train":
            bank_id[done] = int(torch.randint(4, (1,), generator=gen).item())
        elif split == "valid":
            bank_id[done] = 4
        else:
            bank_id[done] = 5
        targets[done] = t_cell

    return [text1, patches1, resp_code, bank_id], targets


def natural_dialogue_rollout(run, params, xs: list[torch.Tensor], generator, *,
                             hard_only: bool = False,
                             zero_state: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unroll one shared cell `G(text_t [48,28], patches_t [16,108], state_{t-1} [D]) -> (logits_t [16], state_t [D])`
    across 2 physical state-changing turns on noisy 24x24x3 RGB canvases + raw char English."""
    text1, patches1, resp_code, bank_id = xs[0], xs[1], xs[2], xs[3]
    bsz = len(text1)
    in_shapes = getattr(run, "input_shapes", None)
    state_dim = in_shapes[2][0] if in_shapes else INITIAL_STATE_DIM
    h0 = torch.zeros(bsz, state_dim, dtype=text1.dtype)

    out1 = run(params, [text1, patches1, h0], generator)
    logits1 = out1[0].expand(bsz, N_PATCHES)
    state1 = out1[1].expand(bsz, state_dim)
    if zero_state:
        state1 = torch.zeros_like(state1)

    a1 = logits1.argmax(-1)
    hard_a1 = F.one_hot(a1, num_classes=N_PATCHES).to(text1.dtype)
    if hard_only:
        a1_oh = hard_a1
    else:
        p1 = F.softmax(logits1, dim=-1)
        a1_oh = hard_a1 + p1 - p1.detach()

    # Physical world state change: bright 1-pixel selection frame drawn around picked cell `a1`!
    cursor = 1.5 * a1_oh.unsqueeze(-1) * PATCH_BORDER_MASK.to(dtype=patches1.dtype)
    patches2 = patches1 + cursor

    # Conditional raw-char teacher repair feedback `text2` given the agent's Turn-1 action `a1`.
    resp_oh = F.one_hot(resp_code, num_classes=5).to(text1.dtype)  # (B, 16, 5)
    choice5 = torch.einsum("bi,bik->bk", a1_oh, resp_oh)           # (B, 5)
    fb_per_ex = DIALOGUE_FB_BANKS[bank_id].to(dtype=text1.dtype)   # (B, 5, 48, 28)
    text2 = torch.einsum("bk,bklv->blv", choice5, fb_per_ex)       # (B, 48, 28)

    out2 = run(params, [text2, patches2, state1], generator)
    logits2 = out2[0].expand(bsz, N_PATCHES)
    return logits1, logits2, a1


def _make_dialogue_env(rollout_fn) -> dict:
    def train_loss(run, params, batch_xs, batch_y, generator) -> torch.Tensor:
        logits1, logits2, _ = rollout_fn(run, params, batch_xs, generator, hard_only=False)
        return 0.5 * F.cross_entropy(logits1, batch_y) + F.cross_entropy(logits2, batch_y)

    def valid_brier(run, params, xs, y, generator) -> float:
        with torch.no_grad():
            _, logits2, _ = rollout_fn(run, params, xs, generator, hard_only=True)
            if not torch.isfinite(logits2).all():
                return 1e9
            probs = F.softmax(logits2, dim=-1)
            oh = F.one_hot(y, num_classes=N_PATCHES).float()
            val = float(0.5 * ((probs - oh) ** 2).sum(-1).mean())
        return val if math.isfinite(val) else 1e9

    def eval_accuracy(run, params, xs, y, generator, *,
                      zero_state: bool = False, repair_only: bool = False) -> float:
        with torch.no_grad():
            _, logits2, a1 = rollout_fn(run, params, xs, generator, hard_only=True, zero_state=zero_state)
            if not torch.isfinite(logits2).all():
                return 0.0
            correct = (logits2.argmax(-1) == y).float()
            if repair_only:
                mask = (a1 != y)
                if not bool(mask.any()):
                    return 0.0
                return float(correct[mask].mean())
            return float(correct.mean())

    def eval_cases(run, params, xs, y, generator, *, limit: int = 64) -> list[float]:
        n = min(len(y), limit)
        sub_xs = [t[:n] for t in xs]
        sub_y = y[:n]
        with torch.no_grad():
            _, logits2, _ = rollout_fn(run, params, sub_xs, generator, hard_only=True)
            if not torch.isfinite(logits2).all():
                return [1e9] * n
            per = F.cross_entropy(logits2, sub_y, reduction="none")
            return [float(v) if math.isfinite(float(v)) else 1e9 for v in per.tolist()]

    return {
        "input_shapes": [(MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM), (INITIAL_STATE_DIM,)],
        "output_shapes": [(N_PATCHES,), (INITIAL_STATE_DIM,)],
        "state_io": (2, 1),
        "train_loss": train_loss,
        "valid_brier": valid_brier,
        "accuracy": eval_accuracy,
        "example_losses": eval_cases,
    }


def _make_natural_dialogue_env() -> dict:
    return _make_dialogue_env(natural_dialogue_rollout)


def natural_dialogue_task(seed: int, *, train_examples: int = 2048, eval_examples: int = 600,
                          noise_std: float = 0.10) -> dict:
    """Milestone 7 Bridge: 2-Turn Physical State-Changing Raw-RGB + Raw-Char Interactive Repair."""
    return {
        "train": _make_natural_dialogue_split(seed * 1000 + 1, train_examples, split="train",
                                              allowed=TRAIN_COMBOS_DISJOINT, noise_std=noise_std),
        "valid": _make_natural_dialogue_split(seed * 1000 + 2, eval_examples, split="valid",
                                              allowed=VALID_COMBOS, noise_std=noise_std),
        "held_out": _make_natural_dialogue_split(seed * 1000 + 3, eval_examples, split="held_out",
                                                 allowed=HELD_OUT_COMBOS, noise_std=noise_std),
        "control_no_feedback": _make_natural_dialogue_split(seed * 1000 + 4, eval_examples, split="held_out",
                                                            allowed=HELD_OUT_COMBOS, noise_std=noise_std,
                                                            zero_feedback=True),
        "control_shuffled_chars": _make_natural_dialogue_split(seed * 1000 + 5, eval_examples, split="held_out",
                                                               allowed=HELD_OUT_COMBOS, noise_std=noise_std,
                                                               shuffle_chars=True),
        "control_world_only": _make_natural_dialogue_split(seed * 1000 + 6, eval_examples, split="held_out",
                                                           allowed=HELD_OUT_COMBOS, noise_std=noise_std,
                                                           zero_text=True),
        "env": _make_natural_dialogue_env(),
    }


def natural_dialogue_witness(width: int = 24, state_dim: int = 16) -> Graph:
    """Hand-built 28-primitive expressiveness witness for `natural_dialogue` (NEVER given to search).

    Uses a 3-gram raw-char encoder, raw-RGB visual encoder, cross-modal patch match, 2D spatial
    cursor-propagation repair head, and persistent per-patch log-odds belief memory (`state_dim=16`).
    """
    b = Builder((MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM), (state_dim,))
    tx, im, st = b.input(0), b.input(1), b.input(2)

    # 3-char local n-gram encoder -> pooled utterance query `q` (width,)
    t_l = b.add("shift", tx, axis=0, k=-1)
    t_r = b.add("shift", tx, axis=0, k=1)
    t3 = b.add("concat", t_l, tx, t_r, axis=1)  # (48, 84)
    th = b.add("relu", b.linear(t3, "c1", CHAR_VOCAB_SIZE * 3, width))  # (48, W)
    q = b.add("reduce", th, kind="mean", axis=0)                        # (W,)

    # Visual patch encoder + cross-modal match (16,)
    vh = b.add("relu", b.linear(im, "v1", PATCH_DIM, width))            # (16, W)
    match = b.add("reduce", b.add("mul", vh, q), kind="sum", axis=1)    # (16,)

    # Physical RGB cursor highlight detector -> 5 INDEPENDENT 2D directional propagation maps across 16 cells!
    cur_1 = b.add("relu", b.linear(im, "cur", PATCH_DIM, 1))              # (16, 1)
    cur_flat = b.add("reshape", cur_1, shape=[N_PATCHES])                 # (16,)
    prop_all = b.add("reshape", b.linear(cur_flat, "prop", N_PATCHES, N_PATCHES * 5),
                     shape=[N_PATCHES, 5])                                # (16, 5)
    dir_gate = b.linear(q, "dg", width, 5)                                # (5,)
    dir_bias = b.add("reduce", b.add("mul", prop_all, dir_gate), kind="sum", axis=1)  # (16,)

    # Additive Log-Odds Bayesian Belief Fusion with direct skip from persistent Turn-1 belief `state`!
    mem_prior = b.add("add", st, b.linear(st, "mem", state_dim, N_PATCHES))  # (16,)
    logits = b.add("add", b.add("add", match, dir_bias), mem_prior)
    next_st = b.add("sub", logits, b.add("reduce", logits, kind="max", axis=0, keep=True))
    return b.graph(logits, next_st)


class MultiTurnViTVLM(nn.Module):
    """Fair Multi-Turn Vision-Language Transformer baseline (~55k params) for `natural_dialogue`."""

    def __init__(self, d_model: int = 48, n_layers: int = 2, n_heads: int = 4,
                 state_dim: int = 16, dropout: float = 0.05):
        super().__init__()
        self.state_dim = state_dim
        self.patch_proj = nn.Sequential(nn.Linear(PATCH_DIM, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.patch_pos = nn.Parameter(torch.randn(1, N_PATCHES, d_model) * 0.02)
        self.char_conv = nn.Conv1d(CHAR_VOCAB_SIZE, d_model, kernel_size=3, padding=1)
        self.char_pos = nn.Parameter(torch.randn(1, MAX_TEXT_LEN, d_model) * 0.02)
        self.state_in = nn.Linear(state_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.point_head = nn.Linear(d_model, 1)
        self.state_out = nn.Linear(d_model, state_dim)

    def step(self, text: torch.Tensor, patches: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v_tok = self.patch_proj(patches) + self.patch_pos
        c_tok = F.gelu(self.char_conv(text.transpose(1, 2)).transpose(1, 2)) + self.char_pos
        c_tok2 = 0.5 * (c_tok[:, 0::2] + c_tok[:, 1::2])
        s_tok = self.state_in(state).unsqueeze(1)
        h = self.core(torch.cat([v_tok, c_tok2, s_tok], dim=1))
        logits = self.point_head(h[:, :N_PATCHES]).squeeze(-1)
        next_st = self.state_out(h[:, -1])
        return logits, next_st


def _eval_multiturn_vit(data: dict, rollout_mt, *, d_model: int = 48, n_layers: int = 2,
                        lr: float = 3e-3, weight_decay: float = 0.02, dropout: float = 0.05,
                        steps: int = 1000, batch: int = 64, seeds: int = 3) -> dict:
    xs_tr, y_tr = data["train"]
    n_params = 0
    keys = ("valid", "held_out", "held_out_repair_only", "control_zero_state",
            "control_zero_state_repair", "control_no_feedback",
            "control_shuffled_chars", "control_world_only")
    out = {k: [] for k in keys}
    for s in range(seeds):
        torch.manual_seed(s)
        gen = torch.Generator().manual_seed(s)
        model = MultiTurnViTVLM(d_model=d_model, n_layers=n_layers, dropout=dropout)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(steps):
            idx = torch.randint(len(y_tr), (batch,), generator=gen)
            b_xs = [t[idx] for t in xs_tr]
            l1, l2, _ = rollout_mt(model, b_xs, hard_only=False)
            lv = 0.5 * F.cross_entropy(l1, y_tr[idx]) + F.cross_entropy(l2, y_tr[idx])
            opt.zero_grad(set_to_none=True)
            lv.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            for sp in ("valid", "held_out", "control_no_feedback", "control_shuffled_chars", "control_world_only"):
                ex, ey = data[sp]
                _, l2, a1 = rollout_mt(model, ex, hard_only=True)
                out[sp].append(float((l2.argmax(-1) == ey).float().mean()))
                if sp == "held_out":
                    mask = (a1 != ey)
                    out["held_out_repair_only"].append(float((l2.argmax(-1) == ey).float()[mask].mean()) if bool(mask.any()) else 0.0)
                    _, l2z, _ = rollout_mt(model, ex, hard_only=True, zero_state=True)
                    out["control_zero_state"].append(float((l2z.argmax(-1) == ey).float().mean()))
                    out["control_zero_state_repair"].append(float((l2z.argmax(-1) == ey).float()[mask].mean()) if bool(mask.any()) else 0.0)
    return {"parameters": n_params, **{k: sum(v) / len(v) for k, v in out.items()}}


def eval_multiturn_vit_vlm(data: dict, *, d_model: int = 48, n_layers: int = 2,
                           lr: float = 3e-3, weight_decay: float = 0.02, dropout: float = 0.05,
                           steps: int = 1000, batch: int = 64, seeds: int = 3) -> dict:
    def rollout_mt(model: MultiTurnViTVLM, xs: list[torch.Tensor], *, hard_only: bool, zero_state: bool = False):
        text1, patches1, resp_code, bank_id = xs[0], xs[1], xs[2], xs[3]
        bsz = len(text1)
        h0 = torch.zeros(bsz, model.state_dim, dtype=text1.dtype)
        l1, s1 = model.step(text1, patches1, h0)
        if zero_state:
            s1 = torch.zeros_like(s1)
        a1 = l1.argmax(-1)
        hard_a1 = F.one_hot(a1, num_classes=N_PATCHES).to(text1.dtype)
        a1_oh = hard_a1 if hard_only else (hard_a1 + F.softmax(l1, dim=-1) - F.softmax(l1, dim=-1).detach())
        patches2 = patches1 + 1.5 * a1_oh.unsqueeze(-1) * PATCH_BORDER_MASK.to(dtype=patches1.dtype)
        resp_oh = F.one_hot(resp_code, num_classes=5).to(text1.dtype)
        choice5 = torch.einsum("bi,bik->bk", a1_oh, resp_oh)
        text2 = torch.einsum("bk,bklv->blv", choice5, DIALOGUE_FB_BANKS[bank_id].to(dtype=text1.dtype))
        l2, _ = model.step(text2, patches2, s1)
        return l1, l2, a1

    return _eval_multiturn_vit(data, rollout_mt, d_model=d_model, n_layers=n_layers, lr=lr,
                               weight_decay=weight_decay, dropout=dropout, steps=steps, batch=batch, seeds=seeds)


# Exact 8-object 2-regular Latin rings: every color appears TWICE and every shape appears TWICE!
# `RING_VALID` keeps `HELD_OUT_COMBOS` 100% untouched while exact 50/50 target selection cancels
# any seen-vs-unseen familiarity shortcut (`linear_start` = exact 12.5% chance on valid).
_MEM_RING_TRAIN = sorted(TRAIN_COMBOS_DISJOINT)
_MEM_RING_VALID = sorted(VALID_COMBOS) + [(0, 2), (1, 3), (2, 0), (3, 1)]
_MEM_RING_HO = sorted(HELD_OUT_COMBOS) + sorted(VALID_COMBOS)

_MEM_YES_TEMPLATES = {
    "train": ("yes keep that one", "yes stay there", "yes that is right"),
    "valid": ("yes hold that spot", "yes stick with it"),
    "held_out": ("yes leave it there", "yes keep it now"),
}
_MEM_NO_ATTR_TEMPLATES = {
    "train": ("no pick the {a} one", "no find the {a} shape", "no grab a {a} object"),
    "valid": ("no select the {a} item", "no choose the {a} piece"),
    "held_out": ("no touch the {a} form", "no point to the {a} mark"),
}
_MEM_MISS_TEMPLATES = {
    "train": ("no try again", "no wrong one", "no not that"),
    "valid": ("no pick again", "no miss there"),
    "held_out": ("no look again", "no guess again"),
}


_MEM_AND_ATTR_TEMPLATES = {
    "train": ("and it is {a}", "also pick the {a} one", "make it the {a} shape"),
    "valid": ("and choose the {a} item", "also select the {a} piece"),
    "held_out": ("and touch the {a} form", "also point to {a}"),
}


def _make_natural_dialogue_mem_split(seed: int, n_examples: int, *, split: str,
                                     noise_std: float = 0.10,
                                     zero_text: bool = False,
                                     zero_feedback: bool = False,
                                     shuffle_chars: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Generate cursor-free 2-turn raw-RGB + raw-char interactive repair episodes.

    Uses 8-object 2-regular Latin-Ring scenes (every color appears twice, every shape appears
    twice; all 8 objects on `held_out` are 100% unseen in `train`, with exact 50/50 target
    balance across the two matching unseen twins):
      - Turn 1 names ONE attribute (`"pick the crimson one"`, matching exact 2 twins -> 50% T1 ceiling).
      - Turn 2 renders NO cursor on `patches2` and replies conditionally on `a1`:
          * `"yes keep that one"` if `a1 == target`,
          * `"no pick the circle one"` (complementary attribute) if `a1 == other_twin`,
          * `"no try again"` (generic rejection) if `a1` is neither Turn-1 twin.
      - Because Turn-2 feedback depends on `a1`, a deterministic stateless symmetry-breaking policy
        can use the `"yes"`/`"no"` bit as 1-bit external memory (up to 62.5% idealized); therefore
        memory use on this interactive-repair task is measured strictly via causal `zero_state`
        interventions (`full - control_zero_state`). For a pure action-independent memory benchmark
        with a proven universal 50.0% zero-memory ceiling, use `natural_memory_task`.
    """
    gen = torch.Generator().manual_seed(seed)
    t1 = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    t2_yes = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    t2_no = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    t2_miss = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    p1 = torch.zeros(n_examples, N_PATCHES, PATCH_DIM)
    p2 = torch.zeros(n_examples, N_PATCHES, PATCH_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)
    other_twins = torch.zeros(n_examples, dtype=torch.long)
    ring = _MEM_RING_TRAIN if split == "train" else (_MEM_RING_VALID if split == "valid" else _MEM_RING_HO)

    for done in range(n_examples):
        ask_color = bool(int(torch.randint(2, (1,), generator=gen).item()) == 0)
        val = int(torch.randint(4, (1,), generator=gen).item())
        operm = torch.randperm(8, generator=gen).tolist()
        pairs = [ring[k] for k in operm]
        m_idx = [j for j, p in enumerate(pairs) if p[0 if ask_color else 1] == val]
        # Exact 50/50 target balance across the two matching twins on ALL splits (train, valid, held_out!)
        # so neither familiarity nor held-out subset identity can ever break the 50% twin symmetry.
        pick_bit = int(torch.randint(2, (1,), generator=gen).item())
        t_slot = m_idx[pick_bit]
        o_slot = m_idx[1 - pick_bit]

        cells = torch.randperm(N_PATCHES, generator=gen)[:8].tolist()
        t_cell = cells[t_slot]
        o_cell = cells[o_slot]
        tc, ts = pairs[t_slot]
        w_c = _COLOR_WORDS[tc][int(torch.randint(2, (1,), generator=gen).item())]
        w_s = _SHAPE_WORDS[ts][int(torch.randint(2, (1,), generator=gen).item())]
        a1_w, a2_w = (w_c, w_s) if ask_color else (w_s, w_c)
        tm1 = _SINGLE_ATTR_TEMPLATES[split][int(torch.randint(len(_SINGLE_ATTR_TEMPLATES[split]), (1,), generator=gen).item())]
        tmy = _MEM_YES_TEMPLATES[split][int(torch.randint(len(_MEM_YES_TEMPLATES[split]), (1,), generator=gen).item())]
        tmn = _MEM_NO_ATTR_TEMPLATES[split][int(torch.randint(len(_MEM_NO_ATTR_TEMPLATES[split]), (1,), generator=gen).item())]
        tmm = _MEM_MISS_TEMPLATES[split][int(torch.randint(len(_MEM_MISS_TEMPLATES[split]), (1,), generator=gen).item())]
        s1, sy, sn, sm = tm1.format(a=a1_w), tmy, tmn.format(a=a2_w), tmm
        if shuffle_chars:
            def _shuf(s: str) -> str:
                cs = list(s)
                cp = torch.randperm(len(cs), generator=gen).tolist()
                return "".join(cs[k] for k in cp)
            s1, sy, sn, sm = _shuf(s1), _shuf(sy), _shuf(sn), _shuf(sm)
        if not zero_text:
            t1[done] = _encode_chars(s1)
            if not zero_feedback:
                t2_yes[done] = _encode_chars(sy)
                t2_no[done] = _encode_chars(sn)
                t2_miss[done] = _encode_chars(sm)
        p1[done] = _render_scene_patches(cells, pairs, gen, noise_std=noise_std)
        p2[done] = p1[done] + torch.randn(N_PATCHES, PATCH_DIM, generator=gen) * 0.05
        targets[done] = t_cell
        other_twins[done] = o_cell

    return [t1, p1, p2, t2_yes, t2_no, t2_miss, targets, other_twins], targets


def natural_dialogue_mem_rollout(run, params, xs: list[torch.Tensor], generator, *,
                                 hard_only: bool = False,
                                 zero_state: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cursor-free 2-turn rollout requiring genuine persistent Turn-1 visual-linguistic belief memory."""
    t1, p1, p2, t2_yes, t2_no, t2_miss, tgt, other = xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7]
    bsz = len(t1)
    in_shapes = getattr(run, "input_shapes", None)
    state_dim = in_shapes[2][0] if in_shapes else INITIAL_STATE_DIM
    h0 = torch.zeros(bsz, state_dim, dtype=t1.dtype)

    out1 = run(params, [t1, p1, h0], generator)
    logits1 = out1[0].expand(bsz, N_PATCHES)
    state1 = out1[1].expand(bsz, state_dim)
    if zero_state:
        state1 = torch.zeros_like(state1)

    a1 = logits1.argmax(-1)
    hard_a1 = F.one_hot(a1, num_classes=N_PATCHES).to(t1.dtype)
    if hard_only:
        a1_oh = hard_a1
    else:
        p_sm = F.softmax(logits1, dim=-1)
        a1_oh = hard_a1 + p_sm - p_sm.detach()

    t_oh = F.one_hot(tgt, num_classes=N_PATCHES).to(t1.dtype)
    o_oh = F.one_hot(other, num_classes=N_PATCHES).to(t1.dtype)
    is_hit = (a1_oh * t_oh).sum(-1).view(bsz, 1, 1)
    is_twin = (a1_oh * o_oh).sum(-1).view(bsz, 1, 1)
    is_miss = (1.0 - is_hit - is_twin).clamp(min=0.0)
    t2 = is_hit * t2_yes + is_twin * t2_no + is_miss * t2_miss

    out2 = run(params, [t2, p2, state1], generator)
    logits2 = out2[0].expand(bsz, N_PATCHES)
    return logits1, logits2, a1


def _make_natural_dialogue_mem_env() -> dict:
    return _make_dialogue_env(natural_dialogue_mem_rollout)


def natural_dialogue_mem_task(seed: int, *, train_examples: int = 2048, eval_examples: int = 600,
                              noise_std: float = 0.10) -> dict:
    """Milestone 7: Cursor-Free Memory-Required Raw-RGB + Raw-Char 2-Turn Interactive Repair."""
    return {
        "train": _make_natural_dialogue_mem_split(seed * 1000 + 1, train_examples, split="train", noise_std=noise_std),
        "valid": _make_natural_dialogue_mem_split(seed * 1000 + 2, eval_examples, split="valid", noise_std=noise_std),
        "held_out": _make_natural_dialogue_mem_split(seed * 1000 + 3, eval_examples, split="held_out", noise_std=noise_std),
        "control_no_feedback": _make_natural_dialogue_mem_split(seed * 1000 + 4, eval_examples, split="held_out",
                                                                noise_std=noise_std, zero_feedback=True),
        "control_shuffled_chars": _make_natural_dialogue_mem_split(seed * 1000 + 5, eval_examples, split="held_out",
                                                                   noise_std=noise_std, shuffle_chars=True),
        "control_world_only": _make_natural_dialogue_mem_split(seed * 1000 + 6, eval_examples, split="held_out",
                                                               noise_std=noise_std, zero_text=True),
        "env": _make_natural_dialogue_mem_env(),
    }


def natural_dialogue_mem_witness(width: int = 24, state_dim: int = 16) -> Graph:
    """Hand-built 29-primitive factorized Additive Log-Odds witness for `natural_dialogue_mem` (NEVER given to search)."""
    b = Builder((MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM), (state_dim,))
    tx, im, st = b.input(0), b.input(1), b.input(2)
    t3 = b.add("concat", b.add("shift", tx, axis=0, k=-1), tx, b.add("shift", tx, axis=0, k=1), axis=1)
    q = b.add("reduce", b.add("relu", b.linear(t3, "c1", CHAR_VOCAB_SIZE * 3, width)), kind="max", axis=0)
    im3 = b.add("reshape", im, shape=[N_PATCHES, 36, 3])
    col = b.add("reduce", im3, kind="max", axis=1)   # area-invariant peak RGB (16, 3)
    shp = b.add("reduce", im3, kind="max", axis=2)   # color-invariant shape silhouette (16, 36)
    vc = b.add("relu", b.linear(col, "vc", 3, 16))
    vs = b.add("relu", b.linear(shp, "vs", 36, 16))
    match = b.add("add",
                  b.add("reduce", b.add("mul", vc, b.linear(q, "qc", width, 16)), kind="sum", axis=1),
                  b.add("reduce", b.add("mul", vs, b.linear(q, "qs", width, 16)), kind="sum", axis=1))
    mem_prior = st if state_dim == N_PATCHES else b.linear(st, "mem", state_dim, N_PATCHES)
    logits = b.add("add", match, mem_prior)
    next_st = b.add("sub", logits, b.add("reduce", logits, kind="max", axis=0, keep=True))
    if state_dim != N_PATCHES:
        next_st = b.linear(next_st, "sout", N_PATCHES, state_dim)
    return b.graph(logits, next_st)


def eval_multiturn_vit_vlm_mem(data: dict, *, d_model: int = 48, n_layers: int = 2,
                               lr: float = 3e-3, weight_decay: float = 0.02, dropout: float = 0.05,
                               steps: int = 1000, batch: int = 64, seeds: int = 3) -> dict:
    """Fair tuned `MultiTurnViTVLM` (~54k params) baseline on cursor-free `natural_dialogue_mem`."""
    def rollout_mt(model: MultiTurnViTVLM, xs: list[torch.Tensor], *, hard_only: bool, zero_state: bool = False):
        t1, p1, p2, t2y, t2n, t2m, tgt, other = xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7]
        bsz = len(t1)
        h0 = torch.zeros(bsz, model.state_dim, dtype=t1.dtype)
        l1, s1 = model.step(t1, p1, h0)
        if zero_state:
            s1 = torch.zeros_like(s1)
        a1 = l1.argmax(-1)
        hard_a1 = F.one_hot(a1, num_classes=N_PATCHES).to(t1.dtype)
        a1_oh = hard_a1 if hard_only else (hard_a1 + F.softmax(l1, dim=-1) - F.softmax(l1, dim=-1).detach())
        is_hit = (a1_oh * F.one_hot(tgt, num_classes=N_PATCHES).to(t1.dtype)).sum(-1).view(bsz, 1, 1)
        is_twin = (a1_oh * F.one_hot(other, num_classes=N_PATCHES).to(t1.dtype)).sum(-1).view(bsz, 1, 1)
        is_miss = (1.0 - is_hit - is_twin).clamp(min=0.0)
        t2 = is_hit * t2y + is_twin * t2n + is_miss * t2m
        l2, _ = model.step(t2, p2, s1)
        return l1, l2, a1

    return _eval_multiturn_vit(data, rollout_mt, d_model=d_model, n_layers=n_layers, lr=lr,
                               weight_decay=weight_decay, dropout=dropout, steps=steps, batch=batch, seeds=seeds)


def _make_natural_memory_split(seed: int, n_examples: int, *, split: str,
                               noise_std: float = 0.10,
                               zero_text: bool = False,
                               zero_turn2: bool = False,
                               shuffle_chars: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Generate action-independent, pure-memory 2-turn raw-RGB + raw-char episodes.

    Separates working memory cleanly from action-dependent interactive repair:
      - Uses 8-object 2-regular Latin-Ring scenes (every color appears exact twice, every shape
        appears exact twice; exact 50/50 target balance across matching twins on ALL splits,
        including 100% unseen `(color, shape)` objects on `held_out`).
      - Turn 1 names ONE attribute (`"pick the crimson one"` -> 2 matching twins -> 50% ceiling).
      - Turn 2 names the COMPLEMENTARY attribute (`"and it is square"`) **completely independently
        of Turn-1 action `a1`** (zero external-state signalling, zero cursor!).
      - Proven universal Bayes ceilings across ALL policies (including omniscient RGB+shape+set
        stateless oracles): `full = 100.0%`, `zero_state <= 50.0%`, `no_feedback <= 50.0%`, `world_only = 12.5%`.
    """
    gen = torch.Generator().manual_seed(seed)
    t1 = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    t2 = torch.zeros(n_examples, MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    p1 = torch.zeros(n_examples, N_PATCHES, PATCH_DIM)
    p2 = torch.zeros(n_examples, N_PATCHES, PATCH_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)
    ring = _MEM_RING_TRAIN if split == "train" else (_MEM_RING_VALID if split == "valid" else _MEM_RING_HO)

    for done in range(n_examples):
        ask_color = bool(int(torch.randint(2, (1,), generator=gen).item()) == 0)
        val = int(torch.randint(4, (1,), generator=gen).item())
        operm = torch.randperm(8, generator=gen).tolist()
        pairs = [ring[k] for k in operm]
        m_idx = [j for j, p in enumerate(pairs) if p[0 if ask_color else 1] == val]
        t_slot = m_idx[int(torch.randint(2, (1,), generator=gen).item())]
        cells = torch.randperm(N_PATCHES, generator=gen)[:8].tolist()
        t_cell = cells[t_slot]
        tc, ts = pairs[t_slot]
        w_c = _COLOR_WORDS[tc][int(torch.randint(2, (1,), generator=gen).item())]
        w_s = _SHAPE_WORDS[ts][int(torch.randint(2, (1,), generator=gen).item())]
        a1_w, a2_w = (w_c, w_s) if ask_color else (w_s, w_c)
        tm1 = _SINGLE_ATTR_TEMPLATES[split][int(torch.randint(len(_SINGLE_ATTR_TEMPLATES[split]), (1,), generator=gen).item())]
        tm2 = _MEM_AND_ATTR_TEMPLATES[split][int(torch.randint(len(_MEM_AND_ATTR_TEMPLATES[split]), (1,), generator=gen).item())]
        s1, s2 = tm1.format(a=a1_w), tm2.format(a=a2_w)
        if shuffle_chars:
            def _shuf(s: str) -> str:
                cs = list(s)
                cp = torch.randperm(len(cs), generator=gen).tolist()
                return "".join(cs[k] for k in cp)
            s1, s2 = _shuf(s1), _shuf(s2)
        if not zero_text:
            t1[done] = _encode_chars(s1)
            if not zero_turn2:
                t2[done] = _encode_chars(s2)
        p1[done] = _render_scene_patches(cells, pairs, gen, noise_std=noise_std)
        p2[done] = p1[done] + torch.randn(N_PATCHES, PATCH_DIM, generator=gen) * 0.05
        targets[done] = t_cell
    return [t1, p1, p2, t2], targets


def natural_memory_rollout(run, params, xs: list[torch.Tensor], generator, *,
                           hard_only: bool = False,
                           zero_state: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Action-independent 2-turn rollout (`Turn 1: attr1`, `Turn 2: attr2`) with zero external-state leakage."""
    t1, p1, p2, t2 = xs[0], xs[1], xs[2], xs[3]
    bsz = len(t1)
    in_shapes = getattr(run, "input_shapes", None)
    state_dim = in_shapes[2][0] if in_shapes else INITIAL_STATE_DIM
    h0 = torch.zeros(bsz, state_dim, dtype=t1.dtype)
    out1 = run(params, [t1, p1, h0], generator)
    logits1 = out1[0].expand(bsz, N_PATCHES)
    state1 = out1[1].expand(bsz, state_dim)
    if zero_state:
        state1 = torch.zeros_like(state1)
    a1 = logits1.argmax(-1)
    out2 = run(params, [t2, p2, state1], generator)
    logits2 = out2[0].expand(bsz, N_PATCHES)
    return logits1, logits2, a1


def natural_memory_task(seed: int, *, train_examples: int = 2048, eval_examples: int = 600,
                        noise_std: float = 0.10) -> dict:
    """Pure action-independent 2-turn raw-RGB + raw-char memory benchmark (universal 50% zero-memory ceiling)."""
    return {
        "train": _make_natural_memory_split(seed * 1000 + 1, train_examples, split="train", noise_std=noise_std),
        "valid": _make_natural_memory_split(seed * 1000 + 2, eval_examples, split="valid", noise_std=noise_std),
        "held_out": _make_natural_memory_split(seed * 1000 + 3, eval_examples, split="held_out", noise_std=noise_std),
        "control_no_feedback": _make_natural_memory_split(seed * 1000 + 4, eval_examples, split="held_out",
                                                          noise_std=noise_std, zero_turn2=True),
        "control_shuffled_chars": _make_natural_memory_split(seed * 1000 + 5, eval_examples, split="held_out",
                                                             noise_std=noise_std, shuffle_chars=True),
        "control_world_only": _make_natural_memory_split(seed * 1000 + 6, eval_examples, split="held_out",
                                                         noise_std=noise_std, zero_text=True),
        "env": _make_dialogue_env(natural_memory_rollout),
    }


def eval_multiturn_vit_vlm_memory(data: dict, *, d_model: int = 48, n_layers: int = 2,
                                  lr: float = 3e-3, weight_decay: float = 0.02, dropout: float = 0.05,
                                  steps: int = 1000, batch: int = 64, seeds: int = 3) -> dict:
    """Fair tuned `MultiTurnViTVLM` (~54k params) baseline on action-independent `natural_memory`."""
    def rollout_mt(model: MultiTurnViTVLM, xs: list[torch.Tensor], *, hard_only: bool, zero_state: bool = False):
        t1, p1, p2, t2 = xs[0], xs[1], xs[2], xs[3]
        bsz = len(t1)
        h0 = torch.zeros(bsz, model.state_dim, dtype=t1.dtype)
        l1, s1 = model.step(t1, p1, h0)
        if zero_state:
            s1 = torch.zeros_like(s1)
        l2, _ = model.step(t2, p2, s1)
        return l1, l2, l1.argmax(-1)

    return _eval_multiturn_vit(data, rollout_mt, d_model=d_model, n_layers=n_layers, lr=lr,
                               weight_decay=weight_decay, dropout=dropout, steps=steps, batch=batch, seeds=seeds)


def run_benchmark(*, seeds: int = 3, steps: int = 1000, examples: int = 2048):
    torch.set_num_threads(1)
    from substrate.search import start as start_graph
    print("=== Milestone 6-1: natural_vision_lang (24x24 RGB Patches [16,108] + Char-Level English [48,28]) ===",
          flush=True)
    data = natural_vision_lang_task(0, train_examples=examples, eval_examples=800)
    models = {
        "linear_start": start_graph([(MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM)], N_PATCHES),
        "witness_vlm": natural_vlm_witness(32),
    }
    splits = ("valid", "held_out", "held_out_rel_only", "control_shuffled_words",
              "control_shuffled_chars", "control_world_only", "control_text_only")
    print(f"{'model':<22s} {'params':>7s} {'valid':>7s} {'ho_all':>7s} {'ho_rel':>7s} {'shuf_w':>7s} {'shuf_c':>7s} {'world':>7s} {'txt0':>7s}")
    for name, g in models.items():
        check(g)
        accs = {k: [] for k in splits}
        for s in range(seeds):
            p, _ = train(g, *data["train"], steps=steps, seed=s)
            for k in splits:
                accs[k].append(accuracy(g, p, *data[k]))
        m = {k: sum(v) / seeds for k, v in accs.items()}
        print(f"{name:<22s} {g.complexity()['parameters']:>7d} {m['valid']:>6.1%} {m['held_out']:>6.1%} "
              f"{m['held_out_rel_only']:>6.1%} {m['control_shuffled_words']:>6.1%} "
              f"{m['control_shuffled_chars']:>6.1%} {m['control_world_only']:>6.1%} "
              f"{m['control_text_only']:>6.1%}", flush=True)

    for label, mode in (
        ("vit_vlm_grounded", "grounded_only"),
        ("vit_vlm_next_char_jnt", "next_char_joint"),
        ("vit_vlm_next_char_pre", "next_char_pretrain"),
    ):
        res = eval_vit_vlm(data, mode=mode, steps=steps, seeds=seeds)
        print(f"{label:<22s} {res['parameters']:>7d} {res['valid']:>6.1%} {res['held_out']:>6.1%} "
              f"{res['held_out_rel_only']:>6.1%} {res['control_shuffled_words']:>6.1%} "
              f"{res['control_shuffled_chars']:>6.1%} {res['control_world_only']:>6.1%} "
              f"{res['control_text_only']:>6.1%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--examples", type=int, default=2048)
    args = parser.parse_args()
    run_benchmark(seeds=args.seeds, steps=args.steps, examples=args.examples)


if __name__ == "__main__":
    main()
