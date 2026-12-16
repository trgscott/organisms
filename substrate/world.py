"""Grounded relational scene world and scripted teacher for Milestone 5.

Designed with generic perceptual and language tensor streams (zero hardcoded
attribute-slot decoders or ontology-specific outputs) so the same agent genome
interface scales from Milestone 5a (scripted relational scenes & unseen
vocabularies) to 5b (bidirectional production / multi-turn state changes) and
eventually natural perceptual/language streams.

Two tasks share one perceptual `SceneWorld`:
1. `grounded_rel_task`:
   - Stream 0: utterance token sequence `(4, 12)` (`[verb/attr, rel/attr, ref_color, ref_shape]`)
   - Stream 1: shuffled scene objects `(6, 10)` (`4 color + 4 shape + x + y`)
   - Target: index `0..5` of the object in the scene satisfying the instruction.
   - Symmetric Latin-ring 6-object scenes guarantee exact 1/6 (16.7%) world-only
     chance; mixes compositional attribute references (`PICK C S`) and
     order-sensitive relational references (`ATTR REL REF_C REF_S`), holding out
     the 4 diagonal `(color, shape)` combinations strictly for `held_out`.

2. `grounded_vocab_task`:
   - Stream 0: `K = 8` interactive grounded teacher turns `(8, 2*V + F)` where
     each turn pairs the teacher's 2-word utterance (in the episode's fresh
     random lexicon) with the perceived features of the demonstrated object.
   - Stream 1: query utterance `(2, V)` in that episode's lexicon naming an
     **unseen `(color, shape)` combination** never demonstrated in the `K` turns.
   - Stream 2: shuffled current scene `(6, F)` with same-color and same-shape
     distractors.
   - Target: index `0..5` of the queried object in the current scene.
   - `train` and `valid` draw lexicons from tokens `0..11` (and non-diagonal
     target combinations); `held_out` tests **brand-new unseen tokens `12..15`**
     (never non-zero during training!) combined with held-out diagonal combinations.
"""
from __future__ import annotations

import math

import torch


N_COLORS = 4
N_SHAPES = 4
N_OBJECTS = 6
OBJECT_FEAT_DIM = N_COLORS + N_SHAPES + 2  # 4 color + 4 shape + (x, y) = 10

# Fixed vocabulary layout for `grounded_rel_task` (12 tokens, generic one-hot stream):
# 0..3: color words, 4..7: shape words, 8: PICK, 9: LEFT_OF, 10: RIGHT_OF, 11: PAD
REL_VOCAB_SIZE = 12
TOK_PICK = 8
TOK_LEFT = 9
TOK_RIGHT = 10
TOK_PAD = 11
REL_UTT_LEN = 4

# Open vocabulary size for `grounded_vocab_task` (3 disjoint token pools — zero leakage):
# - train:    tokens 0..7   (8! = 40,320 lexicons)
# - valid:    queried tokens from 8..11 (unseen in train; tests open-vocab binding without touching held_out)
# - held_out: queried tokens from 12..15 (strictly unseen in train & valid) + held-out diagonal combos
OPEN_VOCAB_SIZE = 16
TRAIN_VOCAB_TOKENS = tuple(range(8))
VALID_VOCAB_TOKENS = (8, 9, 10, 11)
UNSEEN_VOCAB_TOKENS = (12, 13, 14, 15)
VOCAB_CONTEXT_TURNS = 8

X_SLOTS = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)
HELD_OUT_COMBOS = {(c, s) for c in range(N_COLORS) for s in range(N_SHAPES) if (c - s) % 4 == 0}
VALID_COMBOS = {(c, s) for c in range(N_COLORS) for s in range(N_SHAPES) if (c - s) % 4 == 3}
TRAIN_COMBOS_DISJOINT = {(c, s) for c in range(N_COLORS) for s in range(N_SHAPES) if (c - s) % 4 in (1, 2)}
TRAIN_COMBOS = [(c, s) for c in range(N_COLORS) for s in range(N_SHAPES) if (c, s) not in HELD_OUT_COMBOS]


def _encode_object(color: int, shape: int, x_pos: float, y_pos: float) -> list[float]:
    vec = [-1.0] * (N_COLORS + N_SHAPES)
    vec[color] = 1.0
    vec[N_COLORS + shape] = 1.0
    return vec + [float(x_pos), float(y_pos)]


def _sample_latin_scene(gen: torch.Generator) -> tuple[list[tuple[int, int]], list[float], list[float]]:
    """Sample a 6-object Latin-ring scene where 3 colors and 3 shapes each appear twice.

    Every one of the 6 objects has identical structural symmetry, guaranteeing zero
    scene-structure leakage (exact 1/6 = 16.7% world-only ceiling).
    """
    c_perm = torch.randperm(N_COLORS, generator=gen)[:3].tolist()
    s_perm = torch.randperm(N_SHAPES, generator=gen)[:3].tolist()
    # 6 distinct (color, shape) pairs where each chosen color & shape appears exactly twice.
    pairs = [
        (c_perm[0], s_perm[0]), (c_perm[0], s_perm[1]),
        (c_perm[1], s_perm[1]), (c_perm[1], s_perm[2]),
        (c_perm[2], s_perm[2]), (c_perm[2], s_perm[0]),
    ]
    # Shuffle slot order and x-coordinates independently.
    slot_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
    x_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
    ys = (torch.rand(N_OBJECTS, generator=gen) * 2.0 - 1.0).tolist()
    objs = [pairs[slot_perm[i]] for i in range(N_OBJECTS)]
    xs = [X_SLOTS[x_perm[i]] for i in range(N_OBJECTS)]
    return objs, xs, ys


def _valid_rel_queries(objs: list[tuple[int, int]], xs: list[float], *,
                       allowed_combos: set[tuple[int, int]],
                       required_combos: set[tuple[int, int]] | None = None) -> list[tuple[list[int], int, str]]:
    """Enumerate all unambiguous compositional & relational queries for a Latin-ring scene.

    Every queried object/landmark must lie in `allowed_combos`; when `required_combos`
    is set, at least one referenced `(color, shape)` must come from `required_combos`.
    """
    queries: list[tuple[list[int], int, str]] = []
    # 1. Compositional 2-attribute reference: [PICK, C, S, PAD]
    for idx, pair in enumerate(objs):
        if pair not in allowed_combos:
            continue
        if required_combos is not None and pair not in required_combos:
            continue
        c, s = pair
        queries.append(([TOK_PICK, c, N_COLORS + s, TOK_PAD], idx, "attr"))

    # 2. Order-sensitive relational references:
    #    [COLOR_t, LEFT/RIGHT, COLOR_ref, SHAPE_ref]  or  [SHAPE_t, LEFT/RIGHT, COLOR_ref, SHAPE_ref]
    for attr_kind in (0, 1):
        by_val: dict[int, list[int]] = {}
        for idx, pair in enumerate(objs):
            by_val.setdefault(pair[attr_kind], []).append(idx)
        for val, slots in by_val.items():
            if len(slots) != 2:
                continue
            i0, i1 = slots
            left_i, right_i = (i0, i1) if xs[i0] < xs[i1] else (i1, i0)
            for ref_i, ref_pair in enumerate(objs):
                if ref_i in (left_i, right_i):
                    continue
                if not (xs[left_i] < xs[ref_i] < xs[right_i]):
                    continue
                if ref_pair not in allowed_combos:
                    continue
                rc, rs = ref_pair
                tok_target = val if attr_kind == 0 else (N_COLORS + val)
                for target_i, rel_tok in ((left_i, TOK_LEFT), (right_i, TOK_RIGHT)):
                    tgt_pair = objs[target_i]
                    if tgt_pair not in allowed_combos:
                        continue
                    if required_combos is not None and (tgt_pair not in required_combos and ref_pair not in required_combos):
                        continue
                    queries.append(([tok_target, rel_tok, rc, N_COLORS + rs], target_i, "rel"))
    return queries


def _make_grounded_rel_split(seed: int, n_examples: int, *,
                             allowed_combos: set[tuple[int, int]],
                             required_combos: set[tuple[int, int]] | None = None,
                             rel_fraction: float = 0.70,
                             shuffle_utterance: bool = False,
                             zero_utterance: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    utts = torch.zeros(n_examples, REL_UTT_LEN, REL_VOCAB_SIZE)
    scenes = torch.zeros(n_examples, N_OBJECTS, OBJECT_FEAT_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)

    done = 0
    while done < n_examples:
        objs, xs, ys = _sample_latin_scene(gen)
        all_q = _valid_rel_queries(objs, xs, allowed_combos=allowed_combos, required_combos=required_combos)
        if not all_q:
            continue
        want_rel = float(torch.rand(1, generator=gen).item()) < rel_fraction
        pool = [q for q in all_q if (q[2] == "rel") == want_rel]
        if not pool:
            pool = all_q
        toks, target_idx, _ = pool[int(torch.randint(len(pool), (1,), generator=gen).item())]
        if shuffle_utterance:
            perm = torch.randperm(REL_UTT_LEN, generator=gen).tolist()
            toks = [toks[p] for p in perm]
        if not zero_utterance:
            for pos, tok in enumerate(toks):
                utts[done, pos, tok] = 1.0
        for slot, ((c, s), x_p, y_p) in enumerate(zip(objs, xs, ys)):
            scenes[done, slot] = torch.tensor(_encode_object(c, s, x_p, y_p))
        targets[done] = target_idx
        done += 1
    return [utts, scenes], targets


def grounded_rel_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 1000) -> dict:
    """Milestone 5a-1: Compositional & order-sensitive relational grounding.

    Strict 3-way disjoint compositional split over the 16 `(color, shape)` pairs:
      - `train`:    8 pairs `(c - s) % 4 in {1, 2}` (each color & shape appears twice)
      - `valid`:    4 disjoint pairs `(c - s) % 4 == 3` (selects compositional learners, never touches `held_out`)
      - `held_out`: 4 strictly untouched diagonal pairs `(c - s) % 4 == 0`
      - `held_out_rel_only`: relational-only held-out split (tests syntax + spatial grounding)
      - `control_shuffled_utt`: word order randomly shuffled (tests bag-of-words ceiling)
      - `control_world_only`: utterance zeroed (tests scene-structure leakage — ~16.7%)
    """
    all_combos = TRAIN_COMBOS_DISJOINT | VALID_COMBOS | HELD_OUT_COMBOS
    return {
        "train": _make_grounded_rel_split(seed * 1000 + 1, train_examples,
                                          allowed_combos=TRAIN_COMBOS_DISJOINT),
        "valid": _make_grounded_rel_split(seed * 1000 + 2, eval_examples,
                                          allowed_combos=TRAIN_COMBOS_DISJOINT | VALID_COMBOS,
                                          required_combos=VALID_COMBOS),
        "held_out": _make_grounded_rel_split(seed * 1000 + 3, eval_examples,
                                             allowed_combos=all_combos,
                                             required_combos=HELD_OUT_COMBOS),
        "held_out_rel_only": _make_grounded_rel_split(seed * 1000 + 4, eval_examples,
                                                      allowed_combos=all_combos,
                                                      required_combos=HELD_OUT_COMBOS,
                                                      rel_fraction=1.0),
        "control_shuffled_utt": _make_grounded_rel_split(seed * 1000 + 5, eval_examples,
                                                         allowed_combos=all_combos,
                                                         required_combos=HELD_OUT_COMBOS,
                                                         rel_fraction=1.0, shuffle_utterance=True),
        "control_world_only": _make_grounded_rel_split(seed * 1000 + 6, eval_examples,
                                                       allowed_combos=all_combos,
                                                       required_combos=HELD_OUT_COMBOS,
                                                       zero_utterance=True),
    }


def _make_grounded_vocab_split(seed: int, n_examples: int, *,
                               vocab_split: str, combo_split: str,
                               zero_context: bool = False,
                               zero_language: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build episodes where each episode has its own freshly sampled word->concept lexicon.

    Returns 4 clean raw modality streams (no concatenated mixed-modality hacks):
      - `ctx_utt`: `(8, 2*V)` teacher's 2-word utterances across 8 grounded interaction turns
      - `ctx_obj`: `(8, F)` perceived features of the object demonstrated on each turn
      - `query`:   `(2*V,)` teacher's 2-word query naming an unseen `(color, shape)` combo
      - `scene`:   `(6, F)` shuffled candidate objects in the current world

    Leakage-free scene invariant: the 8 demonstrated objects `D` form the two off-diagonals
    `{(c_ring[k], s_ring[(k+1)%4]), (c_ring[k], s_ring[(k+2)%4])}`, while ALL 6 scene objects
    are drawn uniformly from the 8 un-demonstrated pairs `U = {(c_ring[k], s_ring[k]),
    (c_ring[k], s_ring[(k+3)%4])}`. Every object in `U` is 100% isomorphic with respect to
    `ctx_obj` (0 exact matches, 2 color matches, 2 shape matches), guaranteeing an exact
    1/6 (16.7%) ceiling when language streams (`ctx_utt`, `query`) are zeroed.
    """
    gen = torch.Generator().manual_seed(seed)
    word_dim = 2 * OPEN_VOCAB_SIZE
    ctx_utt = torch.zeros(n_examples, VOCAB_CONTEXT_TURNS, word_dim)
    ctx_obj = torch.zeros(n_examples, VOCAB_CONTEXT_TURNS, OBJECT_FEAT_DIM)
    query = torch.zeros(n_examples, word_dim)
    scenes = torch.zeros(n_examples, N_OBJECTS, OBJECT_FEAT_DIM)
    targets = torch.zeros(n_examples, dtype=torch.long)

    combo_pools = {
        "train": sorted(TRAIN_COMBOS_DISJOINT),
        "valid": sorted(VALID_COMBOS),
        "held_out": sorted(HELD_OUT_COMBOS),
    }
    pool = combo_pools[combo_split]

    for i in range(n_examples):
        c_q, s_q = pool[int(torch.randint(len(pool), (1,), generator=gen).item())]

        if vocab_split == "train":
            # Natural-world fast mapping mix (strictly within tokens 0..7):
            # 1/3 stable core lexicon, 1/3 1-word fast-mapped swap, 1/3 full random permutation.
            mode = i % 3
            if mode == 0:
                c_words = [0, 1, 2, 3]
                s_words = [4, 5, 6, 7]
            elif mode == 1:
                c_words = [0, 1, 2, 3]
                s_words = [4, 5, 6, 7]
                swap_is_color = int(torch.randint(2, (1,), generator=gen).item()) == 0
                all_w = c_words + s_words
                pos_a = c_q if swap_is_color else (N_COLORS + s_q)
                others_p = [p for p in range(8) if p != pos_a]
                pos_b = others_p[int(torch.randint(len(others_p), (1,), generator=gen).item())]
                all_w[pos_a], all_w[pos_b] = all_w[pos_b], all_w[pos_a]
                c_words, s_words = all_w[:4], all_w[4:]
            else:
                perm = torch.randperm(len(TRAIN_VOCAB_TOKENS), generator=gen).tolist()
                c_words = [TRAIN_VOCAB_TOKENS[k] for k in perm[:4]]
                s_words = [TRAIN_VOCAB_TOKENS[k] for k in perm[4:]]
        elif vocab_split == "valid" and (i % 2 == 0):
            # 50% of valid: 1 core word (0..7) + 1 unseen-in-train token (8..11) fast mapping.
            novel_perm = torch.randperm(len(VALID_VOCAB_TOKENS), generator=gen).tolist()
            novel_tok = VALID_VOCAB_TOKENS[novel_perm[0]]
            c_words = [0, 1, 2, 3]
            s_words = [4, 5, 6, 7]
            if int(torch.randint(2, (1,), generator=gen).item()) == 0:
                c_words[c_q] = novel_tok
            else:
                s_words[s_q] = novel_tok
        else:
            # 50% of valid (tokens 8..11) and 100% of held_out (strictly untouched tokens 12..15):
            # BOTH queried words are brand-new unseen tokens!
            novel = VALID_VOCAB_TOKENS if vocab_split == "valid" else UNSEEN_VOCAB_TOKENS
            base_rest = list(TRAIN_VOCAB_TOKENS) if vocab_split == "valid" else list(TRAIN_VOCAB_TOKENS) + list(VALID_VOCAB_TOKENS)
            novel_perm = torch.randperm(len(novel), generator=gen).tolist()
            novel_toks = [novel[k] for k in novel_perm]
            rest_pool = base_rest + novel_toks[2:]
            rest_perm = torch.randperm(len(rest_pool), generator=gen)[:6].tolist()
            rest_toks = [rest_pool[k] for k in rest_perm]
            c_words = [0] * N_COLORS
            s_words = [0] * N_SHAPES
            c_words[c_q] = novel_toks[0]
            s_words[s_q] = novel_toks[1]
            r_it = iter(rest_toks)
            for c in range(N_COLORS):
                if c != c_q:
                    c_words[c] = next(r_it)
            for s in range(N_SHAPES):
                if s != s_q:
                    s_words[s] = next(r_it)

        c_order = [c_q] + [c for c in range(N_COLORS) if c != c_q]
        s_order = [s_q] + [s for s in range(N_SHAPES) if s != s_q]
        cp = torch.randperm(3, generator=gen).tolist()
        sp = torch.randperm(3, generator=gen).tolist()
        c_ring = [c_q] + [c_order[1 + k] for k in cp]
        s_ring = [s_q] + [s_order[1 + k] for k in sp]
        demo_pairs = ([(c_ring[k], s_ring[(k + 1) % 4]) for k in range(4)]
                      + [(c_ring[k], s_ring[(k + 2) % 4]) for k in range(4)])
        demo_perm = torch.randperm(VOCAB_CONTEXT_TURNS, generator=gen).tolist()
        demo_xs = (torch.rand(VOCAB_CONTEXT_TURNS, generator=gen) * 2.0 - 1.0).tolist()
        demo_ys = (torch.rand(VOCAB_CONTEXT_TURNS, generator=gen) * 2.0 - 1.0).tolist()
        if not zero_context:
            for t_idx, p_idx in enumerate(demo_perm):
                dc, ds = demo_pairs[p_idx]
                if not zero_language:
                    ctx_utt[i, t_idx, c_words[dc]] = 1.0
                    ctx_utt[i, t_idx, OPEN_VOCAB_SIZE + s_words[ds]] = 1.0
                ctx_obj[i, t_idx] = torch.tensor(_encode_object(dc, ds, demo_xs[t_idx], demo_ys[t_idx]))

        if not zero_language:
            query[i, c_words[c_q]] = 1.0
            query[i, OPEN_VOCAB_SIZE + s_words[s_q]] = 1.0

        # Draw all 5 distractors uniformly from the 7 other un-demonstrated pairs in U
        # (guaranteed isomorphic with respect to `ctx_obj` -> zero non-linguistic leakage!).
        undemo_others = ([(c_ring[k], s_ring[k]) for k in range(1, 4)]
                         + [(c_ring[k], s_ring[(k + 3) % 4]) for k in range(4)])
        d_perm = torch.randperm(len(undemo_others), generator=gen)[:N_OBJECTS - 1].tolist()
        scene_pairs = [(c_q, s_q)] + [undemo_others[k] for k in d_perm]
        slot_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
        x_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
        s_ys = (torch.rand(N_OBJECTS, generator=gen) * 2.0 - 1.0).tolist()
        for slot in range(N_OBJECTS):
            orig = slot_perm[slot]
            sc, ss = scene_pairs[orig]
            scenes[i, slot] = torch.tensor(_encode_object(sc, ss, X_SLOTS[x_perm[slot]], s_ys[slot]))
            if orig == 0:
                targets[i] = slot

    return [ctx_utt, ctx_obj, query, scenes], targets


def grounded_vocab_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 1000) -> dict:
    """Milestone 5a-2: Interactive unseen-vocabulary acquisition + unseen combinations.

    Strict 3-way disjointness on BOTH tokens AND `(color, shape)` combinations, with zero
    non-linguistic leakage:
      - `train`:    tokens `0..7` (fast-mapping mix) + 8 train combos `(c-s)%4 in {1,2}`
      - `valid`:    unseen-in-train tokens `8..11` (50% 1-novel / 50% 2-novel) + 4 disjoint valid combos
      - `held_out`: 100% strictly untouched tokens `12..15` (both words) + 4 untouched diagonal combos
      - `held_out_tokens_only`: 100% untouched tokens `12..15` on train combos (isolates vocab transfer)
      - `control_no_context`: context turns zeroed (~16.7%)
      - `control_no_language`: `ctx_utt` and `query` zeroed (~16.7%)
    """
    return {
        "train": _make_grounded_vocab_split(seed * 1000 + 11, train_examples,
                                            vocab_split="train", combo_split="train"),
        "valid": _make_grounded_vocab_split(seed * 1000 + 12, eval_examples,
                                            vocab_split="valid", combo_split="valid"),
        "held_out": _make_grounded_vocab_split(seed * 1000 + 13, eval_examples,
                                               vocab_split="held_out", combo_split="held_out"),
        "held_out_tokens_only": _make_grounded_vocab_split(seed * 1000 + 16, eval_examples,
                                                           vocab_split="held_out", combo_split="train"),
        "control_no_context": _make_grounded_vocab_split(seed * 1000 + 14, eval_examples,
                                                         vocab_split="held_out", combo_split="held_out",
                                                         zero_context=True),
        "control_no_language": _make_grounded_vocab_split(seed * 1000 + 15, eval_examples,
                                                          vocab_split="held_out", combo_split="held_out",
                                                          zero_language=True),
    }


def serialize_grounded_rel_tokens(utts: torch.Tensor, scenes: torch.Tensor,
                                  targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Serialize `(scene, utterance, action)` episodes into discrete token sequences
    for the fair matched **next-token-trained autoregressive baseline**.

    Token layout (vocab size = 28):
      - `0..11`: utterance vocabulary (4 colors, 4 shapes, PICK, LEFT_OF, RIGHT_OF, PAD)
      - `12..17`: discrete x-position tokens `0..5`
      - `18..23`: target slot action tokens `0..5`
      - `24..27`: structural delimiters (BOS, SEP_OBJ, SEP_UTT, SEP_ACT)
    Sequence length = 1 + 6*4 + 4 + 2 = 31 tokens:
      `[BOS, c0, s0, x0, SEP_OBJ, ..., c5, s5, x5, SEP_UTT, u0, u1, u2, u3, SEP_ACT, action]`
    Every piece of information available to grounded learners is present verbatim.
    """
    n = len(targets)
    BOS, SEP_OBJ, SEP_UTT, SEP_ACT = 24, 25, 26, 27
    seq = torch.empty(n, 31, dtype=torch.long)
    seq[:, 0] = BOS
    pos = 1
    x_grid = torch.tensor(X_SLOTS)
    for slot in range(N_OBJECTS):
        c_idx = scenes[:, slot, :N_COLORS].argmax(-1)
        s_idx = scenes[:, slot, N_COLORS:N_COLORS + N_SHAPES].argmax(-1) + N_COLORS
        x_idx = (scenes[:, slot, N_COLORS + N_SHAPES:N_COLORS + N_SHAPES + 1] - x_grid).abs().argmin(-1) + 12
        seq[:, pos] = c_idx
        seq[:, pos + 1] = s_idx
        seq[:, pos + 2] = x_idx
        seq[:, pos + 3] = SEP_UTT if slot == N_OBJECTS - 1 else SEP_OBJ
        pos += 4
    # Utterance tokens (4)
    u_idx = utts.argmax(-1)
    seq[:, pos:pos + REL_UTT_LEN] = u_idx
    pos += REL_UTT_LEN
    seq[:, pos] = SEP_ACT
    seq[:, pos + 1] = targets + 18
    return seq, 28


def serialize_grounded_vocab_tokens(ctx_utt: torch.Tensor, ctx_obj: torch.Tensor,
                                    query: torch.Tensor, scenes: torch.Tensor,
                                    targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Serialize `(context turns, scene, query, action)` episodes into discrete token sequences
    for the fair matched **next-token-trained autoregressive baseline** on `grounded_vocab`.

    Token layout (vocab size = 34):
      - `0..15`: open word vocabulary (`8..11` valid-only, `12..15` strictly unseen in held_out)
      - `16..19`: perceptual color tokens `0..3`
      - `20..23`: perceptual shape tokens `0..3`
      - `24..29`: target slot action tokens `0..5`
      - `30..33`: delimiters (BOS, SEP_TURN, SEP_SCENE, SEP_ACT)
    Sequence length = 1 + 8*5 + 6*3 + 2 + 2 = 63 tokens.
    """
    n = len(targets)
    BOS, SEP_TURN, SEP_SCENE, SEP_ACT = 30, 31, 32, 33
    seq = torch.empty(n, 63, dtype=torch.long)
    seq[:, 0] = BOS
    pos = 1
    for k in range(VOCAB_CONTEXT_TURNS):
        w0 = ctx_utt[:, k, :OPEN_VOCAB_SIZE].argmax(-1)
        w1 = ctx_utt[:, k, OPEN_VOCAB_SIZE:2 * OPEN_VOCAB_SIZE].argmax(-1)
        feat = ctx_obj[:, k]
        c_idx = feat[:, :N_COLORS].argmax(-1) + 16
        s_idx = feat[:, N_COLORS:N_COLORS + N_SHAPES].argmax(-1) + 20
        seq[:, pos] = w0
        seq[:, pos + 1] = w1
        seq[:, pos + 2] = c_idx
        seq[:, pos + 3] = s_idx
        seq[:, pos + 4] = SEP_SCENE if k == VOCAB_CONTEXT_TURNS - 1 else SEP_TURN
        pos += 5
    for slot in range(N_OBJECTS):
        c_idx = scenes[:, slot, :N_COLORS].argmax(-1) + 16
        s_idx = scenes[:, slot, N_COLORS:N_COLORS + N_SHAPES].argmax(-1) + 20
        seq[:, pos] = c_idx
        seq[:, pos + 1] = s_idx
        seq[:, pos + 2] = SEP_TURN if slot == N_OBJECTS - 1 else SEP_SCENE
        pos += 3
    seq[:, pos] = query[:, :OPEN_VOCAB_SIZE].argmax(-1)
    seq[:, pos + 1] = query[:, OPEN_VOCAB_SIZE:].argmax(-1)
    seq[:, pos + 2] = SEP_ACT
    seq[:, pos + 3] = targets + 24
    return seq, 34


# =============================================================================
# Milestone 5b-1: Grounded Relational Production (`grounded_prod_task`)
# =============================================================================

DIALOGUE_STATE_DIM = 8
INITIAL_STATE_DIM = 2
PROD_LISTENER_BETA = 10.0


def grounded_prod_listener_scores(utt_probs: torch.Tensor, scenes: torch.Tensor) -> torch.Tensor:
    """Exact differentiable semantic grounded listener for the 4-token relational language.

    Inputs:
      - `utt_probs`: `(B, 4, 12)` token distributions (soft softmax during training; exact
        hard one-hot `argmax` tokens during validation/held-out evaluation).
      - `scenes`:    `(B, 6, 10)` perceived object features (`4 color + 4 shape + x + y`).

    Grammar (exact same 12-token vocabulary as `grounded_rel`):
      1. Compositional attribute utterance `[PICK, C, S, PAD]`
      2. Order-sensitive relational utterance `[ATTR_t, LEFT_OF/RIGHT_OF, C_ref, S_ref]`

    Returns per-object semantic satisfaction scores in `[0, 1]` of shape `(B, 6)`.
    """
    obj_c = (scenes[..., :N_COLORS] > 0.0).to(utt_probs.dtype)           # (B, 6, 4)
    obj_s = (scenes[..., N_COLORS:N_COLORS + N_SHAPES] > 0.0).to(utt_probs.dtype)  # (B, 6, 4)
    obj_attr = torch.cat([obj_c, obj_s], dim=-1)                         # (B, 6, 8)
    x = scenes[..., N_COLORS + N_SHAPES]                                 # (B, 6)

    # Branch 1: [PICK, C, S, PAD]
    m_c = (obj_c * utt_probs[:, 1:2, :N_COLORS]).sum(-1)
    m_s = (obj_s * utt_probs[:, 2:3, N_COLORS:N_COLORS + N_SHAPES]).sum(-1)
    score_pick = (utt_probs[:, 0:1, TOK_PICK] * utt_probs[:, 3:4, TOK_PAD]) * m_c * m_s

    # Branch 2: [ATTR_t, LEFT_OF/RIGHT_OF, C_ref, S_ref]
    m_tgt = (obj_attr * utt_probs[:, 0:1, :N_COLORS + N_SHAPES]).sum(-1)
    m_ref = ((obj_c * utt_probs[:, 2:3, :N_COLORS]).sum(-1)
             * (obj_s * utt_probs[:, 3:4, N_COLORS:N_COLORS + N_SHAPES]).sum(-1))
    is_left = (x.unsqueeze(2) < x.unsqueeze(1)).to(utt_probs.dtype)      # (B, 6, 6): x_i < x_j
    is_right = (x.unsqueeze(2) > x.unsqueeze(1)).to(utt_probs.dtype)     # (B, 6, 6): x_i > x_j
    # Smooth noisy-OR over landmark slots: exact boolean OR on hard one-hot tokens, smooth in [0, 1].
    left_sup = 1.0 - torch.prod(1.0 - is_left * m_ref.unsqueeze(1), dim=-1)
    right_sup = 1.0 - torch.prod(1.0 - is_right * m_ref.unsqueeze(1), dim=-1)
    m_rel = utt_probs[:, 1:2, TOK_LEFT] * left_sup + utt_probs[:, 1:2, TOK_RIGHT] * right_sup
    score_rel = m_tgt * m_rel
    return score_pick + score_rel


def grounded_prod_log_listener_scores(utt_logits: torch.Tensor, scenes: torch.Tensor) -> torch.Tensor:
    """Exact same semantic listener computed cleanly in log-space (eliminating the `1e-5`
    probability clamp that zeroed out gradients when a non-present landmark was emitted)."""
    lp = torch.nn.functional.log_softmax(utt_logits, dim=-1)  # (B, 4, 12)
    obj_c = (scenes[..., :N_COLORS] > 0.0).to(lp.dtype)
    obj_s = (scenes[..., N_COLORS:N_COLORS + N_SHAPES] > 0.0).to(lp.dtype)
    obj_attr = torch.cat([obj_c, obj_s], dim=-1)
    x = scenes[..., N_COLORS + N_SHAPES]

    # Branch 1: [PICK, C, S, PAD]
    log_mc = (obj_c * lp[:, 1:2, :N_COLORS]).sum(-1)
    log_ms = (obj_s * lp[:, 2:3, N_COLORS:N_COLORS + N_SHAPES]).sum(-1)
    log_pick = lp[:, 0:1, TOK_PICK] + lp[:, 3:4, TOK_PAD] + log_mc + log_ms

    # Branch 2: [ATTR_t, LEFT/RIGHT, C_ref, S_ref]
    attr_lp = lp[:, 0:1, :N_COLORS + N_SHAPES].expand(-1, scenes.shape[1], -1)
    log_m_tgt = torch.logsumexp(attr_lp.masked_fill(obj_attr < 0.5, -1e9), dim=-1)
    log_m_ref = ((obj_c * lp[:, 2:3, :N_COLORS]).sum(-1)
                 + (obj_s * lp[:, 3:4, N_COLORS:N_COLORS + N_SHAPES]).sum(-1))
    is_left = (x.unsqueeze(2) < x.unsqueeze(1))
    is_right = (x.unsqueeze(2) > x.unsqueeze(1))
    lm_ref_exp = log_m_ref.unsqueeze(1).expand(-1, scenes.shape[1], -1)
    log_left_sup = torch.logsumexp(lm_ref_exp.masked_fill(~is_left, -30.0), dim=-1)
    log_right_sup = torch.logsumexp(lm_ref_exp.masked_fill(~is_right, -30.0), dim=-1)
    log_rel = log_m_tgt + torch.logaddexp(lp[:, 1:2, TOK_LEFT] + log_left_sup,
                                          lp[:, 1:2, TOK_RIGHT] + log_right_sup)
    return torch.logaddexp(log_pick, log_rel)


def _hard_listener_accuracy(utt_logits: torch.Tensor, scenes: torch.Tensor, targets: torch.Tensor,
                            *, shuffle_tokens: bool = False, seed: int = 0) -> float:
    """Exact expected communicative accuracy of a discrete listener with uniform tie-breaking."""
    if not torch.isfinite(utt_logits).all():
        return 0.0
    toks = utt_logits.argmax(-1)  # (B, 4)
    if shuffle_tokens:
        gen = torch.Generator().manual_seed(seed + 4242)
        # Apply a random non-identity permutation to each example's 4 tokens.
        perms = torch.stack([torch.randperm(REL_UTT_LEN, generator=gen) for _ in range(len(toks))])
        toks = toks.gather(1, perms)
    hard_p = torch.nn.functional.one_hot(toks, num_classes=REL_VOCAB_SIZE).float()
    scores = grounded_prod_listener_scores(hard_p, scenes)  # (B, 6)
    max_s = scores.max(dim=-1, keepdim=True).values
    is_top = scores >= (max_s - 1e-6)
    n_top = is_top.sum(dim=-1).float().clamp(min=1.0)
    hit = is_top.gather(1, targets.unsqueeze(1)).squeeze(1).float()
    return float((hit / n_top).mean())


def _sample_prod_scene(gen: torch.Generator, pair_pool: list[tuple[int, int]]):
    """Sample a 6-object referential scene: 2 twin pairs (A, A, B, B) + 2 unique landmarks (L1, L2).

    Every twin pair has at least one unique landmark strictly between its two copies in `x`,
    so ALL 6 objects are 100% uniquely describable while 4/6 objects (66.7%) require
    order-sensitive relational syntax (`[ATTR, LEFT/RIGHT, C_ref, S_ref]`).
    """
    while True:
        perm4 = torch.randperm(len(pair_pool), generator=gen)[:4].tolist()
        pA, pB, pL1, pL2 = [pair_pool[k] for k in perm4]
        x_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
        xs_raw = [X_SLOTS[k] for k in x_perm]
        # Indices in raw list: 0,1 = A twins; 2,3 = B twins; 4 = L1; 5 = L2
        a_lo, a_hi = min(xs_raw[0], xs_raw[1]), max(xs_raw[0], xs_raw[1])
        b_lo, b_hi = min(xs_raw[2], xs_raw[3]), max(xs_raw[2], xs_raw[3])
        if (a_lo < xs_raw[4] < a_hi or a_lo < xs_raw[5] < a_hi) and (
            b_lo < xs_raw[4] < b_hi or b_lo < xs_raw[5] < b_hi
        ):
            raw_pairs = [pA, pA, pB, pB, pL1, pL2]
            raw_is_twin = [True, True, True, True, False, False]
            slot_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
            ys = (torch.rand(N_OBJECTS, generator=gen) * 2.0 - 1.0).tolist()
            objs = [raw_pairs[slot_perm[i]] for i in range(N_OBJECTS)]
            xs = [xs_raw[slot_perm[i]] for i in range(N_OBJECTS)]
            is_twin = [raw_is_twin[slot_perm[i]] for i in range(N_OBJECTS)]
            return objs, xs, ys, is_twin


def _canonical_prod_utterance(objs: list[tuple[int, int]], xs: list[float],
                              is_twin: list[bool], target_idx: int) -> list[int]:
    """Produce one canonical valid teacher utterance (used ONLY for the supervised LM baseline)."""
    tc, ts = objs[target_idx]
    if not is_twin[target_idx]:
        return [TOK_PICK, tc, N_COLORS + ts, TOK_PAD]
    # Find twin partner and a unique landmark strictly between target and partner.
    partner = next(j for j in range(N_OBJECTS) if j != target_idx and objs[j] == (tc, ts))
    lo, hi = min(xs[target_idx], xs[partner]), max(xs[target_idx], xs[partner])
    lm = next(j for j in range(N_OBJECTS) if not is_twin[j] and lo < xs[j] < hi)
    rel = TOK_LEFT if xs[target_idx] < xs[lm] else TOK_RIGHT
    lc, ls = objs[lm]
    return [tc, rel, lc, N_COLORS + ls]


def _make_grounded_prod_split(seed: int, n_examples: int, *,
                              pair_pool: list[tuple[int, int]],
                              ambig_only: bool = False,
                              zero_goal: bool = False) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    scenes = torch.zeros(n_examples, N_OBJECTS, OBJECT_FEAT_DIM)
    goals = torch.zeros(n_examples, N_OBJECTS, 1)
    targets = torch.zeros(n_examples, dtype=torch.long)
    canonical = torch.zeros(n_examples, REL_UTT_LEN, dtype=torch.long)

    for i in range(n_examples):
        objs, xs, ys, is_twin = _sample_prod_scene(gen, pair_pool)
        candidates = [j for j in range(N_OBJECTS) if is_twin[j]] if ambig_only else list(range(N_OBJECTS))
        t_idx = candidates[int(torch.randint(len(candidates), (1,), generator=gen).item())]
        for slot, ((c, s), x_p, y_p) in enumerate(zip(objs, xs, ys)):
            scenes[i, slot] = torch.tensor(_encode_object(c, s, x_p, y_p))
        if not zero_goal:
            goals[i, t_idx, 0] = 1.0
        targets[i] = t_idx
        canonical[i] = torch.tensor(_canonical_prod_utterance(objs, xs, is_twin, t_idx), dtype=torch.long)
    return [scenes, goals], targets, canonical


def _make_grounded_prod_env() -> dict:
    """Objective-agnostic training & evaluation hooks for `grounded_prod`."""
    def train_loss(run, params, batch_xs, batch_y, generator) -> torch.Tensor:
        utt_logits = run(params, batch_xs, generator)[0]
        utt_logits = utt_logits.expand(len(batch_y), REL_UTT_LEN, REL_VOCAB_SIZE)
        # Parameter-free exact Bayesian log-space semantic listener with a 7th "unintelligible"
        # reject option (`log(0.25)`): prevents shared grammar tokens from cancelling in softmax
        # and preserves non-vanishing gradients everywhere (zero dead clamp, zero token labels).
        log_scores = grounded_prod_log_listener_scores(utt_logits, batch_xs[0])
        null_col = torch.full((len(batch_y), 1), math.log(0.25), dtype=log_scores.dtype)
        return torch.nn.functional.cross_entropy(torch.cat([log_scores, null_col], dim=-1), batch_y)

    def valid_brier(run, params, xs, y, generator) -> float:
        with torch.no_grad():
            utt_logits = run(params, xs, generator)[0].expand(len(y), REL_UTT_LEN, REL_VOCAB_SIZE)
            if not torch.isfinite(utt_logits).all():
                return 1e9
            oh = torch.nn.functional.one_hot(y, num_classes=N_OBJECTS).float()
            log_s = grounded_prod_log_listener_scores(utt_logits, xs[0])
            null_col = torch.full((len(y), 1), math.log(0.25), dtype=log_s.dtype)
            oh7 = torch.nn.functional.one_hot(y, num_classes=N_OBJECTS + 1).float()
            p_soft7 = torch.nn.functional.softmax(torch.cat([log_s, null_col], dim=-1), dim=-1)
            hard_p = torch.nn.functional.one_hot(utt_logits.argmax(-1), num_classes=REL_VOCAB_SIZE).float()
            p_hard = torch.nn.functional.softmax(PROD_LISTENER_BETA * grounded_prod_listener_scores(hard_p, xs[0]), dim=-1)
            b_soft = float(0.5 * ((p_soft7 - oh7) ** 2).sum(-1).mean())
            b_hard = float(0.5 * ((p_hard - oh) ** 2).sum(-1).mean())
            val = 0.5 * b_soft + 0.5 * b_hard
        return val if math.isfinite(val) else 1e9

    def eval_accuracy(run, params, xs, y, generator, *, shuffle_tokens: bool = False) -> float:
        with torch.no_grad():
            utt_logits = run(params, xs, generator)[0].expand(len(y), REL_UTT_LEN, REL_VOCAB_SIZE)
        return _hard_listener_accuracy(utt_logits, xs[0], y, shuffle_tokens=shuffle_tokens)

    def eval_cases(run, params, xs, y, generator, *, limit: int = 64) -> list[float]:
        n = min(len(y), limit)
        sub_xs = [t[:n] for t in xs]
        sub_y = y[:n]
        with torch.no_grad():
            utt_logits = run(params, sub_xs, generator)[0].expand(n, REL_UTT_LEN, REL_VOCAB_SIZE)
            if not torch.isfinite(utt_logits).all():
                return [1e9] * n
            log_s = grounded_prod_log_listener_scores(utt_logits, sub_xs[0])
            null_col = torch.full((n, 1), math.log(0.25), dtype=log_s.dtype)
            per = torch.nn.functional.cross_entropy(torch.cat([log_s, null_col], dim=-1), sub_y, reduction="none")
            return [float(v) if math.isfinite(float(v)) else 1e9 for v in per.tolist()]

    return {
        "input_shapes": [(N_OBJECTS, OBJECT_FEAT_DIM), (N_OBJECTS, 1)],
        "output_shapes": [(REL_UTT_LEN, REL_VOCAB_SIZE)],
        "train_loss": train_loss,
        "valid_brier": valid_brier,
        "accuracy": eval_accuracy,
        "example_losses": eval_cases,
    }


def grounded_prod_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 1000) -> dict:
    """Milestone 5b-1: Grounded compositional & relational language production via communicative success.

    Zero token-level supervision during training: the agent receives `(scene (6, 10), goal (6, 1))`,
    emits a 4-token utterance `(4, 12)`, and learns strictly from whether a grounded listener picks
    the intended target object!

    Strict 3-way disjoint `(color, shape)` split with 100% within-split symmetry:
      - `train`:    all 4 scene pairs drawn from the 8 train pairs `(c - s) % 4 in {1, 2}`
      - `valid`:    all 4 scene pairs are the 4 disjoint valid pairs `(c - s) % 4 == 3`
      - `held_out`: all 4 scene pairs are the 4 untouched diagonal pairs `(c - s) % 4 == 0`
      - `held_out_ambig_only`: 100% twin targets (non-relational `[PICK C S]` strictly capped at 50%)
      - `control_zero_goal`: goal pointer zeroed (exact 1/6 = 16.7% ceiling)
    """
    tr_x, tr_y, tr_can = _make_grounded_prod_split(seed * 1000 + 21, train_examples,
                                                   pair_pool=sorted(TRAIN_COMBOS_DISJOINT))
    va_x, va_y, va_can = _make_grounded_prod_split(seed * 1000 + 22, eval_examples,
                                                   pair_pool=sorted(VALID_COMBOS))
    ho_x, ho_y, ho_can = _make_grounded_prod_split(seed * 1000 + 23, eval_examples,
                                                   pair_pool=sorted(HELD_OUT_COMBOS))
    am_x, am_y, am_can = _make_grounded_prod_split(seed * 1000 + 24, eval_examples,
                                                   pair_pool=sorted(HELD_OUT_COMBOS), ambig_only=True)
    zg_x, zg_y, _ = _make_grounded_prod_split(seed * 1000 + 25, eval_examples,
                                              pair_pool=sorted(HELD_OUT_COMBOS), zero_goal=True)
    return {
        "train": (tr_x, tr_y),
        "valid": (va_x, va_y),
        "held_out": (ho_x, ho_y),
        "held_out_ambig_only": (am_x, am_y),
        "control_zero_goal": (zg_x, zg_y),
        "canonical": {"train": tr_can, "valid": va_can, "held_out": ho_can, "held_out_ambig_only": am_can},
        "env": _make_grounded_prod_env(),
    }


# =============================================================================
# Milestone 5b-2: Multi-Turn State-Changing World & Interactive Repair (`grounded_dialogue_task`)
# =============================================================================


def _sample_dialogue_scene(gen: torch.Generator, *, split: str):
    """Sample a 6-object scene where the queried attribute (50% color, 50% shape) appears on
    EXACTLY 2 objects (`target` and `twin`), and all 3 values of that attribute in the scene
    appear exactly twice (100% symmetry -> exact 16.7% world-only & 50.0% Turn-1 ceilings!).
    """
    ask_color = int(torch.randint(2, (1,), generator=gen).item()) == 0
    if split == "train":
        # Every color and every shape appears exactly twice in TRAIN_COMBOS_DISJOINT (8 pairs).
        vals = torch.randperm(N_COLORS, generator=gen)[:3].tolist()
        pairs = []
        for v in vals:
            matching = [p for p in sorted(TRAIN_COMBOS_DISJOINT) if p[0 if ask_color else 1] == v]
            pairs.extend(matching)
        chosen_val = vals[int(torch.randint(3, (1,), generator=gen).item())]
        matching_idx = [i for i, p in enumerate(pairs) if p[0 if ask_color else 1] == chosen_val]
        target_raw = matching_idx[int(torch.randint(2, (1,), generator=gen).item())]
    else:
        special = sorted(VALID_COMBOS if split == "valid" else HELD_OUT_COMBOS)
        # Pick 3 distinct values of the queried kind; for EACH value pick 1 special pair + 1 train pair
        # (so all 3 pairs have identical 1-special + 1-train structure -> exact 1/6 symmetry!).
        vals = torch.randperm(N_COLORS, generator=gen)[:3].tolist()
        pairs = []
        for v in vals:
            sp = next(p for p in special if p[0 if ask_color else 1] == v)
            tr_cands = [p for p in sorted(TRAIN_COMBOS_DISJOINT) if p[0 if ask_color else 1] == v]
            tr_p = tr_cands[int(torch.randint(len(tr_cands), (1,), generator=gen).item())]
            pairs.extend([sp, tr_p])
        chosen_val = vals[int(torch.randint(3, (1,), generator=gen).item())]
        matching_idx = [i for i, p in enumerate(pairs) if p[0 if ask_color else 1] == chosen_val]
        # On valid: fair 50/50 coin flip (prevents selecting "pick novel combo" on Turn 1).
        # On held_out: 100% special diagonal combo (unseen in train & valid; still 50/50 unpredictable from train).
        target_raw = matching_idx[int(torch.randint(2, (1,), generator=gen).item())] if split == "valid" else matching_idx[0]

    slot_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
    x_perm = torch.randperm(N_OBJECTS, generator=gen).tolist()
    ys = (torch.rand(N_OBJECTS, generator=gen) * 2.0 - 1.0).tolist()
    objs = [pairs[slot_perm[i]] for i in range(N_OBJECTS)]
    xs = [X_SLOTS[x_perm[i]] for i in range(N_OBJECTS)]
    target_slot = slot_perm.index(target_raw)
    tc, ts = objs[target_slot]
    utt1_toks = [TOK_PICK, tc, TOK_PAD, TOK_PAD] if ask_color else [TOK_PICK, TOK_PAD, N_COLORS + ts, TOK_PAD]
    return objs, xs, ys, target_slot, utt1_toks


def _make_grounded_dialogue_split(seed: int, n_examples: int, *, split: str,
                                  zero_utt1: bool = False,
                                  zero_feedback: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build episodes for the 2-turn state-changing interactive repair world.

    Stored inputs `xs = [utt1 (N, 4, 12), scene1 (N, 6, 10), resp_table (N, 6, 4, 12)]`:
    note `resp_table` is the environment's private conditional teacher table (NEVER fed to the
    agent; the agent only receives `(utt_t (4, 12), scene_t (6, 10), state_{t-1} (8,))` per turn!).
    """
    gen = torch.Generator().manual_seed(seed)
    utt1 = torch.zeros(n_examples, REL_UTT_LEN, REL_VOCAB_SIZE)
    scene1 = torch.zeros(n_examples, N_OBJECTS, OBJECT_FEAT_DIM)
    resp_table = torch.zeros(n_examples, N_OBJECTS, REL_UTT_LEN, REL_VOCAB_SIZE)
    targets = torch.zeros(n_examples, dtype=torch.long)

    for i in range(n_examples):
        objs, xs, ys, t_slot, toks = _sample_dialogue_scene(gen, split=split)
        if not zero_utt1:
            for pos, tok in enumerate(toks):
                utt1[i, pos, tok] = 1.0
        for slot, ((c, s), x_p, y_p) in enumerate(zip(objs, xs, ys)):
            scene1[i, slot] = torch.tensor(_encode_object(c, s, x_p, y_p))
        if not zero_feedback:
            x_t = xs[t_slot]
            for j in range(N_OBJECTS):
                if j == t_slot:
                    fb = [TOK_PICK, TOK_PAD, TOK_PAD, TOK_PAD]
                elif x_t < xs[j]:
                    fb = [TOK_LEFT, TOK_PAD, TOK_PAD, TOK_PAD]
                else:
                    fb = [TOK_RIGHT, TOK_PAD, TOK_PAD, TOK_PAD]
                for pos, tok in enumerate(fb):
                    resp_table[i, j, pos, tok] = 1.0
        targets[i] = t_slot
    return [utt1, scene1, resp_table], targets


def grounded_dialogue_rollout(run, params, xs: list[torch.Tensor], generator, *,
                              hard_only: bool = False,
                              zero_state: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unroll one cell `G(utt_t, scene_t, state_{t-1}) -> (action_logits_t, state_t)` across 2 turns.

    Turn 1: agent perceives `(utt1, scene1, 0)` and picks object `a1 = argmax(logits1)`.
    World state changes: object `a1` is physically lifted (`y[a1] += 2.0`), creating `scene2`.
    Teacher reacts dynamically to `a1`: emits conditional feedback `utt2` (`YES`, `LEFT_OF`, or `RIGHT_OF`).
    Turn 2: the EXACT SAME cell perceives `(utt2, scene2, state1)` and produces final `logits2`.
    """
    utt1, scene1, resp_table = xs[0], xs[1], xs[2]
    bsz = len(utt1)
    in_shapes = getattr(run, "input_shapes", None)
    state_dim = in_shapes[2][0] if in_shapes else DIALOGUE_STATE_DIM
    h0 = torch.zeros(bsz, state_dim, dtype=utt1.dtype)

    out1 = run(params, [utt1, scene1, h0], generator)
    logits1 = out1[0].expand(bsz, N_OBJECTS)
    state1 = out1[1].expand(bsz, state_dim)
    if zero_state:
        state1 = torch.zeros_like(state1)

    a1 = logits1.argmax(-1)
    hard_a1 = torch.nn.functional.one_hot(a1, num_classes=N_OBJECTS).to(utt1.dtype)
    if hard_only:
        a1_oh = hard_a1
    else:
        p1 = torch.nn.functional.softmax(logits1, dim=-1)
        a1_oh = hard_a1 + p1 - p1.detach()

    # Physical world state change: lifted object `a1` rises by +2.0 in `y` (channel 9).
    lift = torch.zeros_like(scene1)
    lift[:, :, N_COLORS + N_SHAPES + 1] = 2.0 * a1_oh
    scene2 = scene1 + lift

    # Conditional teacher feedback `utt2` given the agent's actual Turn-1 action `a1`.
    utt2 = (a1_oh[:, :, None, None] * resp_table).sum(dim=1)

    out2 = run(params, [utt2, scene2, state1], generator)
    logits2 = out2[0].expand(bsz, N_OBJECTS)
    return logits1, logits2, a1


def _make_grounded_dialogue_env() -> dict:
    """Objective-agnostic 2-turn interactive hooks for `grounded_dialogue`."""
    def train_loss(run, params, batch_xs, batch_y, generator) -> torch.Tensor:
        logits1, logits2, _ = grounded_dialogue_rollout(run, params, batch_xs, generator, hard_only=False)
        # Goal completion at every turn: Turn 1 is mathematically capped at 50% (ambiguous twin pair),
        # teaching the agent to grasp a valid matching candidate so Turn 2 repair is uniquely solvable.
        return 0.5 * torch.nn.functional.cross_entropy(logits1, batch_y) + torch.nn.functional.cross_entropy(logits2, batch_y)

    def valid_brier(run, params, xs, y, generator) -> float:
        with torch.no_grad():
            _, logits2, _ = grounded_dialogue_rollout(run, params, xs, generator, hard_only=True)
            if not torch.isfinite(logits2).all():
                return 1e9
            probs = torch.nn.functional.softmax(logits2, dim=-1)
            oh = torch.nn.functional.one_hot(y, num_classes=N_OBJECTS).float()
            val = float(0.5 * ((probs - oh) ** 2).sum(-1).mean())
        return val if math.isfinite(val) else 1e9

    def eval_accuracy(run, params, xs, y, generator, *,
                      zero_state: bool = False, repair_only: bool = False) -> float:
        with torch.no_grad():
            _, logits2, a1 = grounded_dialogue_rollout(run, params, xs, generator,
                                                       hard_only=True, zero_state=zero_state)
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
            _, logits2, _ = grounded_dialogue_rollout(run, params, sub_xs, generator, hard_only=True)
            if not torch.isfinite(logits2).all():
                return [1e9] * n
            per = torch.nn.functional.cross_entropy(logits2, sub_y, reduction="none")
            return [float(v) if math.isfinite(float(v)) else 1e9 for v in per.tolist()]

    return {
        "input_shapes": [(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM), (INITIAL_STATE_DIM,)],
        "output_shapes": [(N_OBJECTS,), (INITIAL_STATE_DIM,)],
        "state_io": (2, 1),
        "train_loss": train_loss,
        "valid_brier": valid_brier,
        "accuracy": eval_accuracy,
        "example_losses": eval_cases,
    }


def grounded_dialogue_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 1000) -> dict:
    """Milestone 5b-2: 2-turn state-changing world & interactive repair with evolvable persistent state.

    The exact same evolved cell `G(utt_t, scene_t, state_{t-1}) -> (action_logits_t, state_t)`
    acts on Turn 1, physically changes the world (`scene1 -> scene2`), receives conditional
    teacher feedback (`YES`, `LEFT_OF`, or `RIGHT_OF` relative to its Turn-1 pick), and must
    combine Turn 1's remembered attribute (carried in `state1`) with Turn 2's spatial repair.
    """
    return {
        "train": _make_grounded_dialogue_split(seed * 1000 + 31, train_examples, split="train"),
        "valid": _make_grounded_dialogue_split(seed * 1000 + 32, eval_examples, split="valid"),
        "held_out": _make_grounded_dialogue_split(seed * 1000 + 33, eval_examples, split="held_out"),
        "control_no_feedback": _make_grounded_dialogue_split(seed * 1000 + 34, eval_examples,
                                                             split="held_out", zero_feedback=True),
        "control_world_only": _make_grounded_dialogue_split(seed * 1000 + 35, eval_examples,
                                                            split="held_out", zero_utt1=True,
                                                            zero_feedback=True),
        "env": _make_grounded_dialogue_env(),
    }


# =============================================================================
# Milestone 5b-3: Bidirectional Interactive Clarification (`grounded_clarify_task`)
# =============================================================================

CLARIFY_UTT_LEN = 2


def grounded_clarify_listener_scores(reply_probs: torch.Tensor, scenes: torch.Tensor) -> torch.Tensor:
    """Exact differentiable semantic listener for 2-word grounded clarification `(B, 2, 12)`:
      Branch 1: `[C, S]` (compositional attribute check, e.g. 'red circle?')
      Branch 2: `[LEFT_OF/RIGHT_OF, ATTR_ref]` (spatial relational check, e.g. 'left of blue?')
    """
    obj_c = (scenes[..., :N_COLORS] > 0.0).to(reply_probs.dtype)
    obj_s = (scenes[..., N_COLORS:N_COLORS + N_SHAPES] > 0.0).to(reply_probs.dtype)
    obj_attr = torch.cat([obj_c, obj_s], dim=-1)
    x = scenes[..., N_COLORS + N_SHAPES]

    # Branch 1: [C, S]
    m_c = (obj_c * reply_probs[:, 0:1, :N_COLORS]).sum(-1)
    m_s = (obj_s * reply_probs[:, 1:2, N_COLORS:N_COLORS + N_SHAPES]).sum(-1)
    s_attr = m_c * m_s

    # Branch 2: [LEFT_OF/RIGHT_OF, ATTR_ref]
    m_ref = (obj_attr * reply_probs[:, 1:2, :N_COLORS + N_SHAPES]).sum(-1)
    is_left = (x.unsqueeze(2) < x.unsqueeze(1)).to(reply_probs.dtype)
    is_right = (x.unsqueeze(2) > x.unsqueeze(1)).to(reply_probs.dtype)
    left_sup = 1.0 - torch.prod(1.0 - is_left * m_ref.unsqueeze(1), dim=-1)
    right_sup = 1.0 - torch.prod(1.0 - is_right * m_ref.unsqueeze(1), dim=-1)
    s_rel = reply_probs[:, 0:1, TOK_LEFT] * left_sup + reply_probs[:, 0:1, TOK_RIGHT] * right_sup
    return (s_attr + s_rel).clamp(max=1.0)


def grounded_clarify_log_listener_scores(reply_logits: torch.Tensor, scenes: torch.Tensor) -> torch.Tensor:
    """Exact log-space semantic listener for 2-word grounded clarification `(B, 2, 12)`."""
    lp = torch.nn.functional.log_softmax(reply_logits, dim=-1)
    obj_c = (scenes[..., :N_COLORS] > 0.0).to(lp.dtype)
    obj_s = (scenes[..., N_COLORS:N_COLORS + N_SHAPES] > 0.0).to(lp.dtype)
    obj_attr = torch.cat([obj_c, obj_s], dim=-1)
    x = scenes[..., N_COLORS + N_SHAPES]

    log_attr = (obj_c * lp[:, 0:1, :N_COLORS]).sum(-1) + (obj_s * lp[:, 1:2, N_COLORS:N_COLORS + N_SHAPES]).sum(-1)
    attr_lp = lp[:, 1:2, :N_COLORS + N_SHAPES].expand(-1, scenes.shape[1], -1)
    log_m_ref = torch.logsumexp(attr_lp.masked_fill(obj_attr < 0.5, -1e9), dim=-1)
    is_left = (x.unsqueeze(2) < x.unsqueeze(1))
    is_right = (x.unsqueeze(2) > x.unsqueeze(1))
    lm_exp = log_m_ref.unsqueeze(1).expand(-1, scenes.shape[1], -1)
    log_left = torch.logsumexp(lm_exp.masked_fill(~is_left, -30.0), dim=-1)
    log_right = torch.logsumexp(lm_exp.masked_fill(~is_right, -30.0), dim=-1)
    log_rel = torch.logaddexp(lp[:, 0:1, TOK_LEFT] + log_left, lp[:, 0:1, TOK_RIGHT] + log_right)
    return torch.logaddexp(log_attr, log_rel)


def _make_grounded_clarify_split(seed: int, n_examples: int, *, split: str,
                                 unseen_target_only: bool = False,
                                 zero_utt1: bool = False) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build episodes for the 2-turn bidirectional clarification world.

    Stored inputs `xs = [utt1 (N, 4, 12), scene (N, 6, 10), twin_idx (N,)]` where `twin_idx`
    is private environment metadata (NEVER fed to the agent; the agent only perceives
    `(utt_t (4, 12), scene (6, 10), state_{t-1} (D,))` with evolvable `D`!).
    On `held_out`, the twin pair always contains one strictly unseen diagonal `(color, shape)`
    and one train combo with a fair 50/50 target flip (exact 50.0% non-clarifying ceiling),
    while `held_out_unseen_only` isolates episodes where the target is the unseen diagonal combo.
    """
    gen = torch.Generator().manual_seed(seed)
    utt1 = torch.zeros(n_examples, REL_UTT_LEN, REL_VOCAB_SIZE)
    scenes = torch.zeros(n_examples, N_OBJECTS, OBJECT_FEAT_DIM)
    twins = torch.zeros(n_examples, dtype=torch.long)
    targets = torch.zeros(n_examples, dtype=torch.long)

    for i in range(n_examples):
        objs, xs, ys, t_slot, toks = _sample_dialogue_scene(gen, split=split)
        ask_color = (toks[1] < N_COLORS)
        q_val = toks[1] if ask_color else (toks[2] - N_COLORS)
        twin_slot = next(j for j in range(N_OBJECTS)
                         if j != t_slot and objs[j][0 if ask_color else 1] == q_val)
        if split == "held_out" and not unseen_target_only:
            if int(torch.randint(2, (1,), generator=gen).item()) == 1:
                t_slot, twin_slot = twin_slot, t_slot
        if not zero_utt1:
            for pos, tok in enumerate(toks):
                utt1[i, pos, tok] = 1.0
        for slot, ((c, s), x_p, y_p) in enumerate(zip(objs, xs, ys)):
            scenes[i, slot] = torch.tensor(_encode_object(c, s, x_p, y_p))
        twins[i] = twin_slot
        targets[i] = t_slot
    return [utt1, scenes, twins], targets


def grounded_clarify_rollout(run, params, xs: list[torch.Tensor], targets: torch.Tensor, generator, *,
                             hard_only: bool = False,
                             zero_state: bool = False,
                             zero_reply: bool = False,
                             shuffle_reply: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unroll one unified bidirectional cell across 2 turns:
      `G(utt_t (4, 12), scene (6, 10), state_{t-1} (D,)) -> (action_logits_t (6,), reply_utt_t (2, 12), state_t (D,))`

    Uses Straight-Through discrete Gumbel-Softmax teacher responses during training (making
    continuous-channel leaks mathematically impossible!) and exact hard `argmax` tokens during
    validation & held-out evaluation. Zero token-level supervision anywhere!
    """
    utt1, scene, twin_idx = xs[0], xs[1], xs[2]
    bsz = len(utt1)
    in_shapes = getattr(run, "input_shapes", None)
    state_dim = in_shapes[2][0] if in_shapes else DIALOGUE_STATE_DIM
    h0 = torch.zeros(bsz, state_dim, dtype=utt1.dtype)

    out1 = run(params, [utt1, scene, h0], generator)
    logits1 = out1[0].expand(bsz, N_OBJECTS)
    reply_logits = out1[1].expand(bsz, CLARIFY_UTT_LEN, REL_VOCAB_SIZE)
    state1 = out1[2].expand(bsz, state_dim)
    if zero_state:
        state1 = torch.zeros_like(state1)

    yes_utt = torch.zeros(1, REL_UTT_LEN, REL_VOCAB_SIZE, dtype=utt1.dtype)
    yes_utt[0, 0, TOK_PICK] = 1.0
    yes_utt[0, 1:, TOK_PAD] = 1.0
    no_utt = torch.zeros(1, REL_UTT_LEN, REL_VOCAB_SIZE, dtype=utt1.dtype)
    no_utt[0, 0, TOK_PAD] = 1.0
    no_utt[0, 1, TOK_PICK] = 1.0
    no_utt[0, 2:, TOK_PAD] = 1.0
    unc_utt = torch.zeros(1, REL_UTT_LEN, REL_VOCAB_SIZE, dtype=utt1.dtype)
    unc_utt[0, :, TOK_PAD] = 1.0

    if zero_reply:
        tri = torch.tensor([0.0, 0.0, 1.0], dtype=utt1.dtype).expand(bsz, 3)
    elif hard_only:
        toks = reply_logits.argmax(-1)
        if shuffle_reply:
            # Swap the two token positions (destroying `[C, S]` and `[LEFT/RIGHT, ATTR]` word order!).
            toks = toks.flip(dims=[1])
        hard_p = torch.nn.functional.one_hot(toks, num_classes=REL_VOCAB_SIZE).to(utt1.dtype)
        scores = grounded_clarify_listener_scores(hard_p, scene)
        s_tgt = scores.gather(1, targets.unsqueeze(1)).squeeze(1)
        s_twin = scores.gather(1, twin_idx.unsqueeze(1)).squeeze(1)
        p_yes = s_tgt * (1.0 - s_twin)
        p_no = (1.0 - s_tgt) * s_twin
        p_unc = (1.0 - p_yes - p_no).clamp(min=0.0)
        tri = torch.stack([p_yes, p_no, p_unc], dim=-1)
    else:
        # Forward pass: exact discrete one-hot Gumbel tokens -> exact discrete YES/NO/UNCLEAR teacher reply.
        u_n = torch.rand(reply_logits.shape, generator=generator, dtype=utt1.dtype).clamp(1e-6, 1.0 - 1e-6)
        toks = (reply_logits - torch.log(-torch.log(u_n))).argmax(-1)
        hard_p = torch.nn.functional.one_hot(toks, num_classes=REL_VOCAB_SIZE).to(utt1.dtype)
        scores = grounded_clarify_listener_scores(hard_p, scene)
        s_tgt = scores.gather(1, targets.unsqueeze(1)).squeeze(1)
        s_twin = scores.gather(1, twin_idx.unsqueeze(1)).squeeze(1)
        hy = s_tgt * (1.0 - s_twin)
        hn = (1.0 - s_tgt) * s_twin
        hard_tri = torch.stack([hy, hn, (1.0 - hy - hn).clamp(min=0.0)], dim=-1)

        # Backward pass: smooth geometric-mean log-space straight-through gradient!
        log_s = grounded_clarify_log_listener_scores(reply_logits, scene)
        g_tgt = 0.5 * log_s.gather(1, targets.unsqueeze(1)).squeeze(1)
        g_twin = 0.5 * log_s.gather(1, twin_idx.unsqueeze(1)).squeeze(1)
        soft_tri = torch.nn.functional.softmax(
            torch.stack([g_tgt, g_twin, torch.full_like(g_tgt, -1.5)], dim=-1), dim=-1)
        tri = hard_tri + soft_tri - soft_tri.detach()

    utt2 = tri[:, 0:1, None] * yes_utt + tri[:, 1:2, None] * no_utt + tri[:, 2:3, None] * unc_utt
    out2 = run(params, [utt2, scene, state1], generator)
    logits2 = out2[0].expand(bsz, N_OBJECTS)
    info_rate = (tri[:, 0] + tri[:, 1]).detach()
    return logits1, logits2, reply_logits, info_rate


def _make_grounded_clarify_env() -> dict:
    """Objective-agnostic 2-turn bidirectional clarification hooks (zero token supervision!)."""
    def train_loss(run, params, batch_xs, batch_y, generator) -> torch.Tensor:
        logits1, logits2, _, _ = grounded_clarify_rollout(run, params, batch_xs, batch_y, generator, hard_only=False)
        return 0.25 * torch.nn.functional.cross_entropy(logits1, batch_y) + torch.nn.functional.cross_entropy(logits2, batch_y)

    def valid_brier(run, params, xs, y, generator) -> float:
        with torch.no_grad():
            _, logits2, reply_l, _ = grounded_clarify_rollout(run, params, xs, y, generator, hard_only=True)
            if not (torch.isfinite(logits2).all() and torch.isfinite(reply_l).all()):
                return 1e9
            probs = torch.nn.functional.softmax(logits2, dim=-1)
            oh = torch.nn.functional.one_hot(y, num_classes=N_OBJECTS).float()
            val = float(0.5 * ((probs - oh) ** 2).sum(-1).mean())
        return val if math.isfinite(val) else 1e9

    def eval_accuracy(run, params, xs, y, generator, *,
                      zero_state: bool = False,
                      zero_reply: bool = False,
                      shuffle_reply: bool = False,
                      return_info: bool = False) -> float:
        with torch.no_grad():
            _, logits2, reply_l, info = grounded_clarify_rollout(
                run, params, xs, y, generator, hard_only=True,
                zero_state=zero_state, zero_reply=zero_reply, shuffle_reply=shuffle_reply,
            )
            if not (torch.isfinite(logits2).all() and torch.isfinite(reply_l).all()):
                return 0.0
            if return_info:
                return float(info.mean())
            return float((logits2.argmax(-1) == y).float().mean())

    def eval_cases(run, params, xs, y, generator, *, limit: int = 64) -> list[float]:
        n = min(len(y), limit)
        sub_xs = [t[:n] for t in xs]
        sub_y = y[:n]
        with torch.no_grad():
            _, logits2, reply_l, _ = grounded_clarify_rollout(run, params, sub_xs, sub_y, generator, hard_only=True)
            if not (torch.isfinite(logits2).all() and torch.isfinite(reply_l).all()):
                return [1e9] * n
            per = torch.nn.functional.cross_entropy(logits2, sub_y, reduction="none")
            return [float(v) if math.isfinite(float(v)) else 1e9 for v in per.tolist()]

    return {
        "input_shapes": [(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM), (INITIAL_STATE_DIM,)],
        "output_shapes": [(N_OBJECTS,), (CLARIFY_UTT_LEN, REL_VOCAB_SIZE), (INITIAL_STATE_DIM,)],
        "state_io": (2, 2),
        "train_loss": train_loss,
        "valid_brier": valid_brier,
        "accuracy": eval_accuracy,
        "example_losses": eval_cases,
    }


def grounded_clarify_task(seed: int, *, train_examples: int = 1024, eval_examples: int = 1000) -> dict:
    """Milestone 5b-3: Bidirectional multi-turn interactive clarification with evolvable memory.

    One unified cell comprehends Turn 1's ambiguous instruction, emits a discrete 2-word
    clarifying question `(2, 12)` (`[C, S]` or `[LEFT/RIGHT, ATTR]`) back to the teacher
    with zero target-question supervision, stores its own evolvable persistent state `state_1 (D,)`,
    receives a dynamic grounded `YES / NO / UNCLEAR` answer, and selects the exact target on Turn 2.
    """
    return {
        "train": _make_grounded_clarify_split(seed * 1000 + 41, train_examples, split="train"),
        "valid": _make_grounded_clarify_split(seed * 1000 + 42, eval_examples, split="valid"),
        "held_out": _make_grounded_clarify_split(seed * 1000 + 43, eval_examples, split="held_out"),
        "held_out_unseen_only": _make_grounded_clarify_split(seed * 1000 + 45, eval_examples,
                                                             split="held_out", unseen_target_only=True),
        "control_world_only": _make_grounded_clarify_split(seed * 1000 + 44, eval_examples,
                                                           split="held_out", zero_utt1=True),
        "env": _make_grounded_clarify_env(),
    }

