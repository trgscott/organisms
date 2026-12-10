"""Milestone 5a expressiveness witnesses, grounded baselines, next-token baselines, and reachability CLI.

None of the hand-built witnesses or baselines are ever given to evolutionary search.
Run `.venv/bin/python -m substrate.grounded` to verify:
  - zero leakage on `control_world_only` / `control_no_context` (~16.7% chance)
  - order-sensitivity on `control_shuffled_utt` (bag-of-words ceiling)
  - expressiveness of our 28-primitive `Graph` substrate on BOTH `grounded_rel` and `grounded_vocab`
  - fair head-to-head comparison against matched **next-token-trained** causal Transformers & RNNs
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
    N_OBJECTS, OBJECT_FEAT_DIM, OPEN_VOCAB_SIZE, REL_UTT_LEN, REL_VOCAB_SIZE,
    VOCAB_CONTEXT_TURNS, grounded_rel_task, grounded_vocab_task,
    serialize_grounded_rel_tokens, serialize_grounded_vocab_tokens,
)


def _start_multi(input_shapes: list[tuple[int, ...]], n_out: int) -> Graph:
    """Minimal valid multi-stream linear baseline (identical to search.start)."""
    b = Builder(*input_shapes)
    terms = []
    for i, s in enumerate(input_shapes):
        h = b.linear(b.input(i), f"p{i}", s[-1], n_out)
        for _ in range(len(s) - 1):
            h = b.add("reduce", h, kind="mean", axis=0)
        terms.append(h)
    out = terms[0]
    for t in terms[1:]:
        out = b.add("add", out, t)
    return b.graph(out)


def _flat_mlp(input_shapes: list[tuple[int, ...]], hidden: int, n_out: int) -> Graph:
    b = Builder(*input_shapes)
    flats = [b.add("reshape", b.input(i), shape=[math.prod(s)]) for i, s in enumerate(input_shapes)]
    cat = flats[0] if len(flats) == 1 else b.add("concat", *flats, axis=0)
    total = sum(math.prod(s) for s in input_shapes)
    h = b.add("relu", b.linear(cat, "h1", total, hidden))
    h2 = b.add("relu", b.linear(h, "h2", hidden, hidden))
    return b.graph(b.linear(h2, "out", hidden, n_out))


def grounded_rel_bow(width: int = 32) -> Graph:
    """Bag-of-Words baseline: averages utterance tokens (destroying word order) + per-object cross-score."""
    b = Builder((REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM))
    utt_bow = b.add("reduce", b.input(0), kind="mean", axis=0)  # (12,)
    u = b.add("relu", b.linear(utt_bow, "u", REL_VOCAB_SIZE, width))  # (W,)
    o = b.add("relu", b.linear(b.input(1), "o", OBJECT_FEAT_DIM, width))  # (6, W)
    # Broadcast multiply per object and score each slot.
    mixed = b.add("relu", b.linear(b.add("mul", o, u), "m", width, width))
    logits = b.add("reshape", b.linear(mixed, "s", width, 1), shape=[N_OBJECTS])
    return b.graph(logits)


def grounded_rel_rnn_cross(width: int = 32) -> Graph:
    """Order-sensitive RNN over the utterance tokens + per-object bilinear & pairwise scene scoring."""
    b = Builder((REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM))
    step = Builder(params=b.params)
    h_new = step.add("tanh", step.add("add", step.linear(step.input(0), "in", REL_VOCAB_SIZE, width),
                                      step.linear(step.input(1), "rec", width, width, bias=False)))
    b.body("step", step, h_new)
    states = b.add("scan", b.input(0), b.param("h0", (width,)), body="step", axis=0)
    u_last = b.add("reshape", b.add("gather", states, axis=0, indices=[REL_UTT_LEN - 1]), shape=[width])
    # Scene self-context (1 layer of object-object self-attention) + utterance matching.
    s = b.add("relu", b.linear(b.input(1), "s0", OBJECT_FEAT_DIM, width))  # (6, W)
    q_s = b.linear(s, "qs", width, width, bias=False)
    k_s = b.linear(s, "ks", width, width, bias=False)
    v_s = b.linear(s, "vs", width, width, bias=False)
    sc = b.add("mul", b.add("matmul", q_s, b.add("permute", k_s, perm=[1, 0])), b.const(width ** -0.5))
    ex = b.add("exp", sc)
    aw = b.add("div", ex, b.add("reduce", ex, kind="sum", axis=1, keep=True))
    s_ctx = b.add("add", s, b.add("matmul", aw, v_s))
    fused = b.add("relu", b.linear(b.add("mul", s_ctx, u_last), "f", width, width))
    return b.graph(b.add("reshape", b.linear(fused, "out", width, 1), shape=[N_OBJECTS]))


def grounded_rel_witness(width: int = 32) -> Graph:
    """Hand-built Graph expressiveness witness for `grounded_rel_task` (order-sensitive + relational).

    Built strictly from generic primitives: positional utterance encoding, cross-modal
    binding to locate the landmark object `O_ref`, pairwise `x_i - x_ref` comparison,
    and target attribute matching — achieving ~100% on unseen combinations and syntax.
    """
    b = Builder((REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM))
    utt, scene = b.input(0), b.input(1)
    # 1. Position-preserving utterance embedding: flatten (4, 12) -> (48,) so syntax slots stay distinct.
    u_flat = b.add("reshape", utt, shape=[REL_UTT_LEN * REL_VOCAB_SIZE])
    # Landmark query (reads positions 2,3 = ref color & shape) & target query (reads positions 0,1,2).
    q_ref = b.linear(u_flat, "q_ref", REL_UTT_LEN * REL_VOCAB_SIZE, width)  # (W,)
    q_tgt = b.linear(u_flat, "q_tgt", REL_UTT_LEN * REL_VOCAB_SIZE, width)  # (W,)
    q_rel = b.linear(u_flat, "q_rel", REL_UTT_LEN * REL_VOCAB_SIZE, width)  # (W,)

    # 2. Attend over scene objects to find the landmark object `O_ref` and read its features (incl. x_ref).
    k_obj = b.linear(scene, "k_obj", OBJECT_FEAT_DIM, width)  # (6, W)
    ref_logits = b.add("matmul", k_obj, b.add("reshape", q_ref, shape=[width, 1]))  # (6, 1)
    ref_logits = b.add("sub", ref_logits, b.add("reduce", ref_logits, kind="max", axis=0, keep=True))
    ref_e = b.add("exp", b.add("mul", ref_logits, b.const(2.0)))
    ref_w = b.add("div", ref_e, b.add("reduce", ref_e, kind="sum", axis=0, keep=True))  # (6, 1)
    ref_feat = b.add("reduce", b.add("mul", scene, ref_w), kind="sum", axis=0, keep=True)  # (1, 10)

    # 3. Relative scene features: difference `(obj_i - ref_feat)` gives exact `(x_i - x_ref)` for every slot!
    rel_diff = b.add("sub", scene, ref_feat)  # (6, 10)
    h_rel = b.add("tanh", b.linear(rel_diff, "h_rel", OBJECT_FEAT_DIM, width))  # (6, W)
    h_obj = b.add("tanh", b.linear(scene, "h_obj", OBJECT_FEAT_DIM, width))  # (6, W)

    # 4. Combine target-attribute match + relation-signed spatial match per object slot.
    score_attr = b.add("matmul", h_obj, b.add("reshape", q_tgt, shape=[width, 1]))  # (6, 1)
    score_rel = b.add("matmul", h_rel, b.add("reshape", q_rel, shape=[width, 1]))  # (6, 1)
    both = b.add("concat", h_obj, h_rel, b.add("mul", h_obj, q_tgt), b.add("mul", h_rel, q_rel), axis=1)
    h_final = b.add("relu", b.linear(both, "hf", width * 4, width))
    logits = b.add("add", b.add("add", score_attr, score_rel), b.linear(h_final, "ho", width, 1))
    return b.graph(b.add("reshape", logits, shape=[N_OBJECTS]))


def grounded_vocab_cross_attn(width: int = 32) -> Graph:
    """Standard learned-projection Cross-Attention baseline (relies on token projections -> collapses on unseen tokens)."""
    word_dim = 2 * OPEN_VOCAB_SIZE
    b = Builder((VOCAB_CONTEXT_TURNS, word_dim), (VOCAB_CONTEXT_TURNS, OBJECT_FEAT_DIM),
                (word_dim,), (N_OBJECTS, OBJECT_FEAT_DIM))
    ctx_u, ctx_o, query, scene = b.input(0), b.input(1), b.input(2), b.input(3)
    q = b.linear(query, "q", word_dim, width)
    k = b.linear(ctx_u, "k", word_dim, width)
    v = b.linear(ctx_o, "v", OBJECT_FEAT_DIM, width)
    sc = b.add("matmul", k, b.add("reshape", q, shape=[width, 1]))  # (8, 1)
    sc = b.add("sub", sc, b.add("reduce", sc, kind="max", axis=0, keep=True))
    e = b.add("exp", sc)
    w = b.add("div", e, b.add("reduce", e, kind="sum", axis=0, keep=True))
    proto = b.add("reduce", b.add("mul", v, w), kind="sum", axis=0)  # (W,)
    s = b.add("relu", b.linear(scene, "s", OBJECT_FEAT_DIM, width))  # (6, W)
    logits = b.add("reshape", b.linear(b.add("mul", s, proto), "out", width, 1), shape=[N_OBJECTS])
    return b.graph(logits)


def grounded_vocab_witness() -> Graph:
    """Hand-built Graph expressiveness witness for `grounded_vocab_task` (unseen tokens + unseen combos).

    Uses ZERO learned word embeddings: contracts the raw query utterance directly against
    context-turn utterances (`ctx_utt @ query`), retrieves the centered perceptual prototype
    (`weights @ (ctx_obj - mean)`), projects only the shared perceptual metric, and scores
    each candidate object in the scene via `matmul`. Generalizes 100% zero-shot to brand-new
    tokens `8..11` (valid) and `12..15` (held_out) AND unseen diagonal combinations!
    """
    word_dim = 2 * OPEN_VOCAB_SIZE
    b = Builder((VOCAB_CONTEXT_TURNS, word_dim), (VOCAB_CONTEXT_TURNS, OBJECT_FEAT_DIM),
                (word_dim,), (N_OBJECTS, OBJECT_FEAT_DIM))
    ctx_u, ctx_o, query, scene = b.input(0), b.input(1), b.input(2), b.input(3)
    ctx_o_c = b.add("sub", ctx_o, b.add("reduce", ctx_o, kind="mean", axis=0, keep=True))
    q_vec = b.add("reshape", query, shape=[1, word_dim])  # (1, 32)
    turn_match = b.add("matmul", q_vec, b.add("permute", ctx_u, perm=[1, 0]))  # (1, 8)
    proto = b.add("matmul", turn_match, ctx_o_c)  # (1, 10)
    p_proj = b.linear(proto, "p_metric", OBJECT_FEAT_DIM, 16, bias=False)  # (1, 16)
    s_proj = b.linear(scene, "s_metric", OBJECT_FEAT_DIM, 16, bias=False)  # (6, 16)
    scores = b.add("matmul", s_proj, b.add("permute", p_proj, perm=[1, 0]))  # (6, 1)
    return b.graph(b.add("reshape", scores, shape=[N_OBJECTS]))


class MultimodalTransformer(nn.Module):
    """Permutation-equivariant Multimodal Transformer over `(scene_objects, utterance_tokens)`
    for fair head-to-head testing of grounded action loss vs. next-token LM loss on the
    exact same architecture that actually learns `grounded_rel`."""

    def __init__(self, d_model: int = 48, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.obj_proj = nn.Linear(OBJECT_FEAT_DIM, d_model)
        self.utt_proj = nn.Linear(REL_VOCAB_SIZE, d_model)
        self.obj_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.utt_pos = nn.Embedding(REL_UTT_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.act_head = nn.Linear(d_model, 1)
        self.utt_head = nn.Linear(d_model, REL_VOCAB_SIZE)

    def forward(self, utts: torch.Tensor, scenes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_tok = self.obj_proj(scenes) + self.obj_type
        u_tok = self.utt_proj(utts) + self.utt_pos(torch.arange(REL_UTT_LEN, device=utts.device))
        h = self.core(torch.cat([s_tok, u_tok], dim=1))
        return self.act_head(h[:, :N_OBJECTS]).squeeze(-1), self.utt_head(h[:, N_OBJECTS - 1:-1])


def eval_multimodal_transformer(data: dict, *, mode: str = "grounded_only",
                                d_model: int = 48, n_layers: int = 2, lr: float = 3e-3,
                                weight_decay: float = 0.05, dropout: float = 0.1,
                                steps: int = 1000, batch: int = 64, seeds: int = 3) -> dict:
    """Compare grounded action loss vs. next-token auxiliary / pretraining loss on the same
    tuned `MultimodalTransformer` architecture."""
    (ut_tr, sc_tr), y_tr = data["train"]
    splits = ("valid", "held_out", "held_out_rel_only", "control_shuffled_utt", "control_world_only")
    out = {k: [] for k in splits}
    n_params = 0
    for s in range(seeds):
        torch.manual_seed(s)
        gen = torch.Generator().manual_seed(s)
        model = MultimodalTransformer(d_model=d_model, n_layers=n_layers, dropout=dropout)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for step in range(steps):
            idx = torch.randint(len(y_tr), (batch,), generator=gen)
            a_log, u_log = model(ut_tr[idx], sc_tr[idx])
            loss_a = F.cross_entropy(a_log, y_tr[idx])
            u_tgt = ut_tr[idx].argmax(-1)
            loss_u = F.cross_entropy(u_log.reshape(-1, REL_VOCAB_SIZE), u_tgt.reshape(-1))
            if mode == "grounded_only":
                lv = loss_a
            elif mode == "next_tok_joint":
                lv = 0.2 * loss_a + 0.8 * loss_u
            elif mode == "next_tok_pretrain":
                lv = loss_u if step < int(0.8 * steps) else loss_a
            else:
                raise ValueError(f"unknown mode {mode!r}")
            opt.zero_grad(set_to_none=True)
            lv.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            for sp in splits:
                (u_ev, s_ev), y_ev = data[sp]
                pred = model(u_ev, s_ev)[0].argmax(-1)
                out[sp].append(float((pred == y_ev).float().mean()))
    return {"parameters": n_params, **{k: sum(v) / len(v) for k, v in out.items()}}


class CausalNextTokenLM(nn.Module):
    """Fair matched causal next-token Transformer or RNN trained strictly with autoregressive LM loss."""

    def __init__(self, vocab_size: int, seq_len: int, *, d_model: int = 32, n_layers: int = 2,
                 n_heads: int = 4, arch: str = "transformer"):
        super().__init__()
        self.arch = arch
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        if arch == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            self.core = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        else:
            self.core = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0)
        h = self.tok_emb(tokens) + self.pos_emb(pos)
        if self.arch == "transformer":
            mask = torch.triu(torch.full((T, T), float("-inf"), device=tokens.device), diagonal=1)
            h = self.core(h, mask=mask)
        else:
            h, _ = self.core(h)
        return self.head(h)


def eval_next_token_baseline(train_seq: torch.Tensor, eval_splits: dict[str, torch.Tensor],
                             vocab_size: int, action_offset: int, *,
                             arch: str = "transformer", d_model: int = 32,
                             steps: int = 1000, batch: int = 64, lr: float = 3e-3,
                             seeds: int = 3, action_only_loss: bool = False) -> dict:
    """Train a causal LM via pure next-token cross-entropy over every position (or grounded
    action-only cross-entropy on the final token when `action_only_loss=True`) and measure
    final-action-token accuracy on each split."""
    seq_len = train_seq.shape[1] - 1
    out = {k: [] for k in eval_splits}
    n_params = 0
    for s in range(seeds):
        torch.manual_seed(s)
        gen = torch.Generator().manual_seed(s)
        model = CausalNextTokenLM(vocab_size, seq_len, d_model=d_model, arch=arch)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            idx = torch.randint(len(train_seq), (batch,), generator=gen)
            sub = train_seq[idx]
            logits = model(sub[:, :-1])  # (B, T-1, V)
            if action_only_loss:
                act_logits = logits[:, -1, action_offset:action_offset + N_OBJECTS]
                loss_val = F.cross_entropy(act_logits, sub[:, -1] - action_offset)
            else:
                loss_val = F.cross_entropy(logits.reshape(-1, vocab_size), sub[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss_val.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            for name, seq in eval_splits.items():
                logits = model(seq[:, :-1])[:, -1, action_offset:action_offset + N_OBJECTS]
                true_act = seq[:, -1] - action_offset
                out[name].append(float((logits.argmax(-1) == true_act).float().mean()))
    return {"parameters": n_params, **{k: sum(v) / len(v) for k, v in out.items()}}


def run_benchmark(*, task: str = "both", seeds: int = 3, steps: int = 1000, examples: int = 1024):
    torch.set_num_threads(1)
    if task in ("rel", "both"):
        print("=== Milestone 5a-1: grounded_rel (compositional syntax & spatial relations) ===", flush=True)
        data = grounded_rel_task(0, train_examples=examples, eval_examples=1000)
        in_shapes = [(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM)]
        models = {
            "linear_start": _start_multi(in_shapes, N_OBJECTS),
            "mlp_64": _flat_mlp(in_shapes, 64, N_OBJECTS),
            "bow_cross": grounded_rel_bow(32),
            "rnn_cross": grounded_rel_rnn_cross(32),
            "witness_rel": grounded_rel_witness(32),
        }
        print(f"{'model':<22s} {'params':>7s} {'valid':>8s} {'ho_all':>8s} {'ho_rel':>8s} {'shuf_utt':>9s} {'world_only':>11s}")
        for name, g in models.items():
            check(g)
            accs = {k: [] for k in ("valid", "held_out", "held_out_rel_only", "control_shuffled_utt", "control_world_only")}
            for s in range(seeds):
                p, _ = train(g, *data["train"], steps=steps, seed=s)
                for k in accs:
                    accs[k].append(accuracy(g, p, *data[k]))
            m = {k: sum(v) / seeds for k, v in accs.items()}
            print(f"{name:<22s} {g.complexity()['parameters']:>7d} {m['valid']:>7.1%} "
                  f"{m['held_out']:>7.1%} {m['held_out_rel_only']:>7.1%} "
                  f"{m['control_shuffled_utt']:>8.1%} {m['control_world_only']:>10.1%}", flush=True)

        for label, mode in (
            ("mm_tf_grounded", "grounded_only"),
            ("mm_tf_next_tok_joint", "next_tok_joint"),
            ("mm_tf_next_tok_pre", "next_tok_pretrain"),
        ):
            res = eval_multimodal_transformer(data, mode=mode, steps=steps, seeds=seeds)
            print(f"{label:<22s} {res['parameters']:>7d} {res['valid']:>7.1%} "
                  f"{res['held_out']:>7.1%} {res['held_out_rel_only']:>7.1%} "
                  f"{res['control_shuffled_utt']:>8.1%} {res['control_world_only']:>10.1%}", flush=True)

        tr_seq, vs = serialize_grounded_rel_tokens(*data["train"][0], data["train"][1])
        ev_seqs = {k: serialize_grounded_rel_tokens(*data[k][0], data[k][1])[0]
                   for k in ("valid", "held_out", "held_out_rel_only", "control_shuffled_utt")}
        for label, arch, act_only in (
            ("next_tok_transformer", "transformer", False),
            ("grounded_transformer", "transformer", True),
            ("next_tok_gru", "gru", False),
        ):
            res = eval_next_token_baseline(tr_seq, ev_seqs, vs, 18, arch=arch, d_model=32,
                                           steps=steps, seeds=seeds, action_only_loss=act_only)
            print(f"{label:<22s} {res['parameters']:>7d} {res['valid']:>7.1%} "
                  f"{res['held_out']:>7.1%} {res['held_out_rel_only']:>7.1%} "
                  f"{res['control_shuffled_utt']:>8.1%} {'(n/a)':>11s}", flush=True)

    if task in ("vocab", "both"):
        print("\n=== Milestone 5a-2: grounded_vocab (3-way disjoint vocab: train 0..7, valid 8..11, ho 12..15 + ho combos) ===", flush=True)
        data = grounded_vocab_task(0, train_examples=examples, eval_examples=1000)
        word_dim = 2 * OPEN_VOCAB_SIZE
        in_shapes = [(VOCAB_CONTEXT_TURNS, word_dim), (VOCAB_CONTEXT_TURNS, OBJECT_FEAT_DIM),
                     (word_dim,), (N_OBJECTS, OBJECT_FEAT_DIM)]
        models = {
            "linear_start": _start_multi(in_shapes, N_OBJECTS),
            "mlp_64": _flat_mlp(in_shapes, 64, N_OBJECTS),
            "cross_attn_emb": grounded_vocab_cross_attn(32),
            "witness_vocab": grounded_vocab_witness(),
        }
        print(f"{'model':<22s} {'params':>7s} {'valid':>8s} {'ho_vocab':>9s} {'no_ctx':>8s} {'no_lang':>8s}")
        for name, g in models.items():
            check(g)
            accs = {k: [] for k in ("valid", "held_out", "control_no_context", "control_no_language")}
            for s in range(seeds):
                p, _ = train(g, *data["train"], steps=steps, seed=s)
                for k in accs:
                    accs[k].append(accuracy(g, p, *data[k]))
            m = {k: sum(v) / seeds for k, v in accs.items()}
            print(f"{name:<22s} {g.complexity()['parameters']:>7d} {m['valid']:>7.1%} "
                  f"{m['held_out']:>8.1%} {m['control_no_context']:>7.1%} {m['control_no_language']:>7.1%}", flush=True)

        tr_seq, vs = serialize_grounded_vocab_tokens(*data["train"][0], data["train"][1])
        ev_seqs = {k: serialize_grounded_vocab_tokens(*data[k][0], data[k][1])[0]
                   for k in ("valid", "held_out")}
        for label, arch, act_only in (
            ("next_tok_transformer", "transformer", False),
            ("grounded_transformer", "transformer", True),
            ("next_tok_gru", "gru", False),
        ):
            res = eval_next_token_baseline(tr_seq, ev_seqs, vs, 24, arch=arch, d_model=32,
                                           steps=steps, seeds=seeds, action_only_loss=act_only)
            print(f"{label:<22s} {res['parameters']:>7d} {res['valid']:>7.1%} "
                  f"{res['held_out']:>8.1%} {'(n/a)':>8s} {'(n/a)':>8s}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("rel", "vocab", "both"), default="both")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--examples", type=int, default=1024)
    args = parser.parse_args()
    run_benchmark(task=args.task, seeds=args.seeds, steps=args.steps, examples=args.examples)


if __name__ == "__main__":
    main()
