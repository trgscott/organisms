"""Continual multi-stage grounded worlds and Transformer baselines for Evo-Devo."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from substrate.grounded import MultimodalTransformer
from substrate.natural_world import (
    CHAR_VOCAB_SIZE, MAX_TEXT_LEN, N_PATCHES, PATCH_DIM, ViTVLM,
    _make_natural_partner_split, _make_natural_split,
)
from substrate.world import (
    HELD_OUT_COMBOS, N_COLORS, N_OBJECTS, OBJECT_FEAT_DIM, REL_UTT_LEN, REL_VOCAB_SIZE,
    TOK_LEFT, TOK_PAD, TOK_PICK, TOK_RIGHT, TRAIN_COMBOS_DISJOINT, VALID_COMBOS,
    _encode_object, _make_grounded_rel_split, _sample_latin_scene,
)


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
