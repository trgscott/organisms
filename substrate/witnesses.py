"""Known architectures hand-built from the generic parts. Never given to search."""
from __future__ import annotations

from substrate.graph import Builder, Graph


def mlp(n_in: int, hidden: int, n_out: int) -> Graph:
    b = Builder((n_in,))
    h = b.add("relu", b.linear(b.input(), "hidden", n_in, hidden))
    return b.graph(b.linear(h, "readout", hidden, n_out))


def windows(b: Builder, x: int, length: int, width: int) -> int:
    """(length,) -> (length, width): row i holds x[i:i+width], zero past the end."""
    column = b.add("reshape", x, shape=[length, 1])
    return b.add("concat", *[b.add("shift", column, axis=0, k=-j) for j in range(width)], axis=1)


def convolution(length: int, width: int, hidden: int, n_out: int) -> Graph:
    """One shared detector over every window of a flat input, max-pooled over positions."""
    b = Builder((length,))
    h = b.add("relu", b.linear(windows(b, b.input(), length, width), "detector", width, hidden))
    return b.graph(b.linear(b.add("reduce", h, kind="max", axis=0), "readout", hidden, n_out))


def recurrent(length: int, hidden: int, n_out: int) -> Graph:
    """A tanh recurrent network reading a flat input one element at a time."""
    b = Builder((length,))
    step = Builder(params=b.params)
    new = step.add("tanh", step.add("add", step.linear(step.input(0), "in", 1, hidden),
                                    step.linear(step.input(1), "rec", hidden, hidden, bias=False)))
    b.body("step", step, new)
    sequence = b.add("reshape", b.input(), shape=[length, 1])
    states = b.add("scan", sequence, b.param("h0", (hidden,)), body="step", axis=0)
    last = b.add("reshape", b.add("gather", states, axis=0, indices=[length - 1]), shape=[hidden])
    return b.graph(b.linear(last, "readout", hidden, n_out))


def attention(slots: int, key: int, value: int, width: int, n_out: int) -> Graph:
    """Single-head dot-product attention from a query over key/value slots in a flat input."""
    slot = key + value
    b = Builder((slots * slot + key,))
    x = b.input()
    memory = b.add("reshape", b.add("gather", x, axis=0, indices=list(range(slots * slot))),
                   shape=[slots, slot])
    query = b.add("reshape", b.add("gather", x, axis=0,
                                   indices=list(range(slots * slot, slots * slot + key))), shape=[1, key])
    q = b.linear(query, "query", key, width, bias=False)
    k = b.linear(memory, "key", slot, width, bias=False)
    v = b.linear(memory, "value", slot, width, bias=False)
    scores = b.add("mul", b.add("matmul", q, b.add("permute", k, perm=[1, 0])), b.const(width ** -.5))
    e = b.add("exp", scores)
    weights = b.add("div", e, b.add("reduce", e, kind="sum", axis=1, keep=True))
    mixed = b.add("reshape", b.add("matmul", weights, v), shape=[width])
    return b.graph(b.linear(mixed, "readout", width, n_out))


def layer_norm(size: int, eps: float = 1e-5) -> Graph:
    """Layer normalization; the square root is exp(log(.) / 2)."""
    b = Builder((size,))
    x = b.input()
    centred = b.add("add", x, b.add("mul", b.add("reduce", x, kind="mean", axis=0, keep=True), b.const(-1)))
    variance = b.add("reduce", b.add("mul", centred, centred), kind="mean", axis=0, keep=True)
    deviation = b.add("exp", b.add("mul", b.add("log", b.add("add", variance, b.const(eps))), b.const(.5)))
    scaled = b.add("mul", b.add("div", centred, deviation), b.param("gain", (size,), mean=1.0))
    return b.graph(b.add("add", scaled, b.param("offset", (size,))))


def looped_pointer_chasing(n_nodes: int = 10, steps: int = 4, *, adaptive_halt: bool = False) -> Graph:
    """Weight-tied iterative `loop` (optionally PonderNet adaptive-halting) witness for `multihop_task`.

    Inputs: `(A (N, N), q0 (N, 1))`. Each loop step applies a learned propagation + residual
    projection over `(state, A)` — reusing the exact same weights across all `steps` iterations!
    """
    b = Builder((n_nodes, n_nodes), (n_nodes, 1))
    A, q0 = b.input(0), b.input(1)
    step = Builder(params=b.params)
    s_in, a_in = step.input(0), step.input(1)
    a_t = step.add("permute", a_in, perm=[1, 0])
    hop = step.add("matmul", a_t, s_in)
    # Learned residual mix over `(hop, s_in)` so training verifies gradients through all `steps` loop iterations.
    pair = step.add("concat", hop, s_in, axis=1)  # (N, 2)
    s_next = step.linear(pair, "step_mix", 2, 1)  # (N, 1)
    b.body("hop_step", step, s_next)

    loop_attrs: dict = {"body": "hop_step", "steps": steps}
    if adaptive_halt:
        hb = Builder(params=b.params)
        hs, ha = hb.input(0), hb.input(1)
        # Halt when current node is an absorbing sink (self-loop diagonal of `A` aligned with `state`!).
        ha_t = hb.add("permute", ha, perm=[1, 0])
        h_hop = hb.add("matmul", ha_t, hs)
        diff = hb.add("sub", h_hop, hs)
        abs_d = hb.add("abs", diff)
        h_feat = hb.add("concat", hs, abs_d, axis=1)  # (N, 2)
        h_logit = hb.linear(hb.add("reduce", h_feat, kind="sum", axis=0), "halt_head", 2, 1)
        b.body("halt_gate", hb, h_logit)
        loop_attrs["halt"] = "halt_gate"

    final_q = b.add("loop", q0, A, **loop_attrs)
    logits = b.add("reshape", final_q, shape=[n_nodes])
    return b.graph(logits)
