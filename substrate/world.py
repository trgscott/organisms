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
