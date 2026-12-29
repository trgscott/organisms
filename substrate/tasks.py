"""Flat-input tasks for the rediscovery milestone and witness checks."""
from __future__ import annotations

import torch


PATTERN = (1.0, 1.0, -1.0, 1.0, -1.0)
PATTERN_B = (-1.0, 1.0, 1.0, -1.0, -1.0)


def _pattern_examples(count: int, positions: torch.Tensor, length: int,
                      generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    pattern = torch.tensor(PATTERN)
    xs, ys = [], []
    need = {0: count - count // 2, 1: count // 2}
    while need[0] or need[1]:
        x = torch.randint(0, 2, (4 * count, length), generator=generator).float() * 2 - 1
        label = torch.randint(0, 2, (len(x),), generator=generator)
        place = positions[torch.randint(len(positions), (len(x),), generator=generator)]
        rows = label.nonzero().flatten()
        for offset in range(len(PATTERN)):
            x[rows, place[rows] + offset] = pattern[offset]
        found = (x.unfold(1, len(PATTERN), 1) == pattern).all(-1)
        # Negatives contain the pattern nowhere; positives only at the planted position.
        expected = torch.zeros_like(found)
        expected[rows, place[rows]] = True
        clean = (found == expected).all(1)
        for value in (0, 1):
            keep = (clean & (label == value)).nonzero().flatten()[:need[value]]
            xs.append(x[keep])
            ys.append(label[keep])
            need[value] -= len(keep)
    order = torch.randperm(count, generator=generator)
    return torch.cat(xs)[order], torch.cat(ys)[order]


def pattern_task(seed: int, *, length: int = 20, train_examples: int = 256,
                 eval_examples: int = 1000) -> dict:
    """Is a fixed five-element pattern present in a flat +/-1 vector?

    Half the possible positions appear in training. `valid` has fresh examples
    at those positions; `held_out` uses only the other positions. Selection may
    see `train` and `valid`, never `held_out`.
    """
    generator = torch.Generator().manual_seed(seed)
    count = length - len(PATTERN) + 1
    order = torch.randperm(count, generator=generator)
    seen, unseen = order[:count // 2].sort().values, order[count // 2:].sort().values
    return {"train": _pattern_examples(train_examples, seen, length, generator),
            "valid": _pattern_examples(eval_examples, seen, length, generator),
            "held_out": _pattern_examples(eval_examples, unseen, length, generator),
            "train_positions": seen.tolist(), "held_out_positions": unseen.tolist()}


def pattern_xor_task(seed: int, *, length: int = 24, train_examples: int = 256,
                     eval_examples: int = 1000) -> dict:
    """Does EXACTLY ONE of two five-element patterns (A or B, not both) appear in a flat +/-1 vector?

    Half of the `length - 4` possible start positions appear in `train` and `valid`;
    `held_out` places patterns only at the other half. Balanced across the 4 regimes
    (neither, A only, B only, both A and B). Requires local pattern detection PLUS
    nonlinear cross-pattern interaction (XOR) that generalizes to unseen positions.
    """
    generator = torch.Generator().manual_seed(seed)
    pa, pb = torch.tensor(PATTERN), torch.tensor(PATTERN_B)
    w = len(PATTERN)
    count_pos = length - w + 1
    order = torch.randperm(count_pos, generator=generator)
    seen, unseen = order[:count_pos // 2].sort().values, order[count_pos // 2:].sort().values

    def sample(count: int, pos_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        per = count // 4
        need = {0: per, 1: per, 2: per, 3: count - 3 * per}
        pos_list = pos_t.tolist()
        non_overlap = [(i, j) for i in pos_list for j in pos_list if abs(i - j) >= w]
        no_t = torch.tensor(non_overlap)
        while any(need.values()):
            batch = 512
            x = torch.randint(0, 2, (batch, length), generator=generator).float() * 2 - 1
            mode = torch.randint(4, (batch,), generator=generator)
            m1 = (mode == 1).nonzero().flatten()
            if len(m1):
                p = pos_t[torch.randint(len(pos_t), (len(m1),), generator=generator)]
                for off in range(w):
                    x[m1, p + off] = pa[off]
            m2 = (mode == 2).nonzero().flatten()
            if len(m2):
                p = pos_t[torch.randint(len(pos_t), (len(m2),), generator=generator)]
                for off in range(w):
                    x[m2, p + off] = pb[off]
            m3 = (mode == 3).nonzero().flatten()
            if len(m3):
                pair = no_t[torch.randint(len(no_t), (len(m3),), generator=generator)]
                for off in range(w):
                    x[m3, pair[:, 0] + off] = pa[off]
                    x[m3, pair[:, 1] + off] = pb[off]
            wins = x.unfold(1, w, 1)
            ca = (wins == pa).all(-1).sum(1)
            cb = (wins == pb).all(-1).sum(1)
            for md, (ea, eb, lbl) in ((0, (0, 0, 0)), (1, (1, 0, 1)), (2, (0, 1, 1)), (3, (1, 1, 0))):
                if need[md] <= 0:
                    continue
                keep = ((mode == md) & (ca == ea) & (cb == eb)).nonzero().flatten()[:need[md]]
                if len(keep):
                    xs.append(x[keep])
                    ys.append(torch.full((len(keep),), lbl, dtype=torch.long))
                    need[md] -= len(keep)
        perm_o = torch.randperm(count, generator=generator)
        return torch.cat(xs)[perm_o], torch.cat(ys)[perm_o]

    return {"train": sample(train_examples, seen),
            "valid": sample(eval_examples, seen),
            "held_out": sample(eval_examples, unseen),
            "train_positions": seen.tolist(), "held_out_positions": unseen.tolist()}


def pattern_order_task(seed: int, *, length: int = 23, train_examples: int = 256,
                       eval_examples: int = 1000) -> dict:
    """3-class compositional sequence task on a flat +/-1 vector:
      class 0: only one of the two five-element patterns (A or B) appears
      class 1: both appear, with A before B
      class 2: both appear, with B before A

    `train` and `valid` use short gaps (<= 3) between A and B and half of single-pattern
    positions; `held_out` uses unseen longer gaps (>= 4) and the other half of single
    positions. Requires local pattern detection PLUS non-decaying order reasoning.
    """
    generator = torch.Generator().manual_seed(seed)
    pa, pb = torch.tensor(PATTERN), torch.tensor(PATTERN_B)
    w = len(PATTERN)
    n_pos = length - w + 1
    order = torch.randperm(n_pos, generator=generator)
    seen_s, unseen_s = order[:n_pos // 2].sort().values, order[n_pos // 2:].sort().values
    short_pairs = [(i, j) for i in range(n_pos) for j in range(i + w, n_pos) if (j - (i + w)) <= 3]
    long_pairs = [(i, j) for i in range(n_pos) for j in range(i + w, n_pos) if (j - (i + w)) >= 4]

    def sample(count: int, pos_single: torch.Tensor, pairs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        pairs_t = torch.tensor(pairs)
        xs, ys = [], []
        per = count // 3
        need = {0: per, 1: per, 2: count - 2 * per}
        while any(need.values()):
            batch = 512
            x = torch.randint(0, 2, (batch, length), generator=generator).float() * 2 - 1
            cls = torch.randint(3, (batch,), generator=generator)
            m0 = (cls == 0).nonzero().flatten()
            if len(m0):
                which = torch.randint(2, (len(m0),), generator=generator)
                p = pos_single[torch.randint(len(pos_single), (len(m0),), generator=generator)]
                m0a, m0b = m0[which == 0], m0[which == 1]
                pa_i, pb_i = p[which == 0], p[which == 1]
                for off in range(w):
                    if len(m0a):
                        x[m0a, pa_i + off] = pa[off]
                    if len(m0b):
                        x[m0b, pb_i + off] = pb[off]
            for c_val in (1, 2):
                mc = (cls == c_val).nonzero().flatten()
                if len(mc):
                    pr = pairs_t[torch.randint(len(pairs_t), (len(mc),), generator=generator)]
                    p_a = pr[:, 0] if c_val == 1 else pr[:, 1]
                    p_b = pr[:, 1] if c_val == 1 else pr[:, 0]
                    for off in range(w):
                        x[mc, p_a + off] = pa[off]
                        x[mc, p_b + off] = pb[off]
            wins = x.unfold(1, w, 1)
            fa = (wins == pa).all(-1)
            fb = (wins == pb).all(-1)
            ca, cb = fa.sum(1), fb.sum(1)
            pos_a = fa.float().argmax(1)
            pos_b = fb.float().argmax(1)
            for c_val in (0, 1, 2):
                if need[c_val] <= 0:
                    continue
                if c_val == 0:
                    ok = (cls == 0) & ((ca + cb) == 1)
                elif c_val == 1:
                    ok = (cls == 1) & (ca == 1) & (cb == 1) & (pos_a < pos_b)
                else:
                    ok = (cls == 2) & (ca == 1) & (cb == 1) & (pos_b < pos_a)
                keep = ok.nonzero().flatten()[:need[c_val]]
                if len(keep):
                    xs.append(x[keep])
                    ys.append(torch.full((len(keep),), c_val, dtype=torch.long))
                    need[c_val] -= len(keep)
        perm_o = torch.randperm(count, generator=generator)
        return torch.cat(xs)[perm_o], torch.cat(ys)[perm_o]

    return {"train": sample(train_examples, seen_s, short_pairs),
            "valid": sample(eval_examples, seen_s, short_pairs),
            "held_out": sample(eval_examples, unseen_s, long_pairs),
            "train_single_positions": seen_s.tolist(), "held_out_single_positions": unseen_s.tolist()}


def lookup_task(seed: int, examples: int, *, slots: int = 4, keys: int = 4,
                values: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Slots hold distinct one-hot keys with one-hot values; return the queried key's value."""
    generator = torch.Generator().manual_seed(seed)
    key = torch.rand(examples, keys, generator=generator).argsort(1)[:, :slots]
    value = torch.randint(values, (examples, slots), generator=generator)
    pick = torch.randint(slots, (examples,), generator=generator)
    rows = torch.arange(examples)
    one_hot = torch.nn.functional.one_hot
    memory = torch.cat((one_hot(key, keys), one_hot(value, values)), -1).reshape(examples, -1)
    x = torch.cat((memory, one_hot(key[rows, pick], keys)), 1).float()
    return x, value[rows, pick]


def _content_lookup_examples(count: int, target_slots: torch.Tensor, *, slots: int, key_bits: int,
                             values: int, generator: torch.Generator,
                             split_inputs: bool = False):
    """Generate [slot_0..slot_{S-1}, query] examples with distinct +/-1 binary keys."""
    total_keys = 1 << key_bits
    all_keys = (((torch.arange(total_keys).unsqueeze(1) >> torch.arange(key_bits)) & 1).float() * 2 - 1)
    key_idx = torch.rand(count, total_keys, generator=generator).argsort(1)[:, :slots]
    keys = all_keys[key_idx]  # (count, slots, key_bits)
    val_idx = torch.randint(values, (count, slots), generator=generator)
    vals = torch.nn.functional.one_hot(val_idx, values).float() * 2 - 1
    pick = target_slots[torch.randint(len(target_slots), (count,), generator=generator)]
    rows = torch.arange(count)
    memory = torch.cat((keys, vals), -1).reshape(count, -1)
    query = keys[rows, pick]
    if split_inputs:
        return [memory, query], val_idx[rows, pick]
    x = torch.cat((memory, query), 1)
    return x, val_idx[rows, pick]


def content_lookup_task(seed: int, *, slots: int = 6, key_bits: int = 6, values: int = 4,
                        train_examples: int = 512, eval_examples: int = 1000,
                        split_inputs: bool = False) -> dict:
    """Content lookup requiring key-query matching across unseen slot positions.

    Slots hold distinct +/-1 binary keys paired with +/-1 values, followed by a query key.
    Half the slot positions are queried in `train` and `valid`; `held_out` queries only the
    remaining slots. Selection may see `train` and `valid`, never `held_out`.
    When `split_inputs=True`, memory `(slots * (key_bits + values),)` and query `(key_bits,)`
    arrive as two separate input streams.
    """
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(slots, generator=generator)
    seen, unseen = order[:slots // 2].sort().values, order[slots // 2:].sort().values
    opts = dict(slots=slots, key_bits=key_bits, values=values, generator=generator,
                split_inputs=split_inputs)
    return {"train": _content_lookup_examples(train_examples, seen, **opts),
            "valid": _content_lookup_examples(eval_examples, seen, **opts),
            "held_out": _content_lookup_examples(eval_examples, unseen, **opts),
            "train_slots": seen.tolist(), "held_out_slots": unseen.tolist()}


def content_lookup_keys_task(seed: int, *, slots: int = 6, key_bits: int = 6, values: int = 4,
                             train_examples: int = 512, eval_examples: int = 1000,
                             split_inputs: bool = True) -> dict:
    """Content lookup generalizing to unseen keys across all slot positions.

    All `slots` positions are queried uniformly in `train`, `valid`, and `held_out` (so no
    slot-masking shortcut exists). Half of the `2**key_bits` binary keys appear only in
    `train`/`valid`; the other half appear only in `held_out`.
    """
    generator = torch.Generator().manual_seed(seed)
    total_keys = 1 << key_bits
    all_keys = (((torch.arange(total_keys).unsqueeze(1) >> torch.arange(key_bits)) & 1).float() * 2 - 1)
    perm = torch.randperm(total_keys, generator=generator)
    seen_k, unseen_k = perm[:total_keys // 2].sort().values, perm[total_keys // 2:].sort().values

    def sample(count: int, key_pool: torch.Tensor):
        idx = torch.rand(count, len(key_pool), generator=generator).argsort(1)[:, :slots]
        keys = all_keys[key_pool[idx]]
        val_idx = torch.randint(values, (count, slots), generator=generator)
        vals = torch.nn.functional.one_hot(val_idx, values).float() * 2 - 1
        pick = torch.randint(slots, (count,), generator=generator)
        rows = torch.arange(count)
        memory = torch.cat((keys, vals), -1).reshape(count, -1)
        query = keys[rows, pick]
        if split_inputs:
            return [memory, query], val_idx[rows, pick]
        return torch.cat((memory, query), 1), val_idx[rows, pick]

    return {"train": sample(train_examples, seen_k),
            "valid": sample(eval_examples, seen_k),
            "held_out": sample(eval_examples, unseen_k),
            "train_keys": seen_k.tolist(), "held_out_keys": unseen_k.tolist()}


def unsegmented_lookup_task(seed: int, *, length: int = 23, n_records: int = 3,
                            key_bits: int = 5, val_bits: int = 2,
                            train_examples: int = 512, eval_examples: int = 1000) -> dict:
    """Unsegmented associative retrieval: records placed at arbitrary unaligned tape offsets.

    Input 0 is a flat `+/-1` sequence of length `length` containing `n_records` non-overlapping
    `(key_bits, val_bits)` records separated by random `+/-1` filler gaps; input 1 is a query key.
    Half of the `2**key_bits` keys appear only in `train`/`valid`; the rest appear only in
    `held_out`. Solving it requires both local translation-invariant windowing and query-conditioned
    content routing (pure MLP, Conv, RNN, and 2-layer Transformer baselines all fail near chance).
    """
    generator = torch.Generator().manual_seed(seed)
    total_keys = 1 << key_bits
    all_keys = (((torch.arange(total_keys).unsqueeze(1) >> torch.arange(key_bits)) & 1).float() * 2 - 1)
    perm = torch.randperm(total_keys, generator=generator)
    seen_k, unseen_k = perm[:total_keys // 2].sort().values, perm[total_keys // 2:].sort().values
    rec_len = key_bits + val_bits
    slack = length - n_records * rec_len
    if slack < 0:
        raise ValueError("length is too short for the requested records")

    def sample(count: int, key_pool: torch.Tensor):
        xs_out, qs_out, ys_out = [], [], []
        need = count
        while need > 0:
            batch = max(need * 2, 256)
            xs = torch.randint(0, 2, (batch, length), generator=generator).float() * 2 - 1
            kidx = torch.rand(batch, len(key_pool), generator=generator).argsort(1)[:, :n_records]
            keys = all_keys[key_pool[kidx]]
            v_cls = torch.randint(1 << val_bits, (batch, n_records), generator=generator)
            vals = torch.stack([(v_cls >> b) & 1 for b in range(val_bits)], dim=-1).float() * 2 - 1
            recs = torch.cat((keys, vals), dim=-1)
            cuts = torch.randint(0, slack + 1, (batch, n_records), generator=generator).sort(dim=1).values
            starts = cuts + torch.arange(n_records).unsqueeze(0) * rec_len
            for r in range(n_records):
                s_r = starts[:, r:r + 1] + torch.arange(rec_len).unsqueeze(0)
                xs.scatter_(1, s_r, recs[:, r, :])
            pick = torch.randint(n_records, (batch,), generator=generator)
            r1 = torch.arange(batch)
            qry = keys[r1, pick]
            true_start = starts[r1, pick]
            all_win = xs.unfold(1, key_bits, 1)
            matches = (all_win == qry.unsqueeze(1)).all(-1)
            clean = (matches.sum(1) == 1) & matches[r1, true_start]
            keep = clean.nonzero().flatten()[:need]
            if len(keep):
                xs_out.append(xs[keep])
                qs_out.append(qry[keep])
                ys_out.append(v_cls[r1[keep], pick[keep]])
                need -= len(keep)
        return [torch.cat(xs_out), torch.cat(qs_out)], torch.cat(ys_out)

    return {"train": sample(train_examples, seen_k),
            "valid": sample(eval_examples, seen_k),
            "held_out": sample(eval_examples, unseen_k),
            "train_keys": seen_k.tolist(), "held_out_keys": unseen_k.tolist()}


def multihop_task(seed: int, *, n_nodes: int = 10, train_examples: int = 512,
                  eval_examples: int = 600) -> dict:
    """Variable-depth multi-hop pointer chasing testing iterative / looped depth extrapolation.

    Input 0: directed pointer adjacency matrix `A (N, N)` (`A[i, j] = 1` means node `i` points to `j`).
    Input 1: one-hot start node `q0 (N, 1)`.
    Every graph contains TWO strictly isomorphic absorbing-sink chains of length `k`
    (`v_0 -> v_1 -> ... -> v_k -> v_k`, remaining nodes in a cycle), so `A` alone has a strict
    50% ceiling (`control_zero_query`) and `q0` alone has a 0% ceiling (`control_zero_graph`).
      - `train` & `valid`: variable depth `k in {1, 2, 3}`
      - `held_out`: strictly unseen OOD depth `k = 4`!
    """
    if n_nodes < 10:
        raise ValueError("multihop_task needs at least 10 nodes for two isomorphic 4-hop chains")
    gen = torch.Generator().manual_seed(seed)

    def sample(count: int, depths: tuple[int, ...], *, zero_query: bool = False, zero_graph: bool = False):
        A = torch.zeros(count, n_nodes, n_nodes)
        q0 = torch.zeros(count, n_nodes, 1)
        y = torch.zeros(count, dtype=torch.long)
        for i in range(count):
            k = depths[int(torch.randint(len(depths), (1,), generator=gen).item())]
            perm = torch.randperm(n_nodes, generator=gen).tolist()
            c_len = k + 1
            chain_a = perm[:c_len]
            chain_b = perm[c_len:2 * c_len]
            rest = perm[2 * c_len:]
            if not zero_graph:
                for ch in (chain_a, chain_b):
                    for t in range(k):
                        A[i, ch[t], ch[t + 1]] = 1.0
                    A[i, ch[k], ch[k]] = 1.0  # absorbing sink
                if rest:
                    for t in range(len(rest)):
                        A[i, rest[t], rest[(t + 1) % len(rest)]] = 1.0
            if not zero_query:
                q0[i, chain_a[0], 0] = 1.0
            y[i] = chain_a[k]
        return [A, q0], y

    return {
        "train": sample(train_examples, (1, 2, 3)),
        "valid": sample(eval_examples, (1, 2, 3)),
        "held_out": sample(eval_examples, (4,)),
        "control_zero_query": sample(eval_examples, (4,), zero_query=True),
        "control_zero_graph": sample(eval_examples, (4,), zero_graph=True),
    }
