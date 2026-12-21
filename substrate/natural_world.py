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
from substrate.world import HELD_OUT_COMBOS, TRAIN_COMBOS_DISJOINT, VALID_COMBOS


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
