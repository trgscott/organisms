"""Does each part of the convolution witness pay under gradient training?

Hand-built structures between a dense network and the witness are trained on
the flat-input pattern task. `valid` is what selection could see; `held_out`
positions are reported but must never select. Not a search result.
"""
from __future__ import annotations

import argparse
import json

import torch

from substrate.graph import Builder, Graph
from substrate.tasks import PATTERN, content_lookup_keys_task, content_lookup_task, pattern_task
from substrate.training import accuracy, train
from substrate.witnesses import attention, convolution, mlp, recurrent, windows


def ladder(length: int = 20, hidden: int = 16) -> dict[str, Graph]:
    width = len(PATTERN)
    blocks = length // width

    def split(pool: bool) -> Graph:
        b = Builder((length,))
        h = b.add("relu", b.linear(b.add("reshape", b.input(), shape=[blocks, width]),
                                   "detector", width, hidden))
        if pool:
            return b.graph(b.linear(b.add("reduce", h, kind="max", axis=0), "readout", hidden, 2))
        return b.graph(b.linear(b.add("reshape", h, shape=[blocks * hidden]), "readout", blocks * hidden, 2))

    def windows_flat() -> Graph:
        b = Builder((length,))
        h = b.add("relu", b.linear(windows(b, b.input(), length, width), "detector", width, hidden))
        return b.graph(b.linear(b.add("reshape", h, shape=[length * hidden]), "readout", length * hidden, 2))

    linear = Builder((length,))
    return {"linear": linear.graph(linear.linear(linear.input(), "readout", length, 2)),
            "mlp": mlp(length, hidden, 2),
            "split_shared": split(False), "split_shared_pool": split(True),
            "windows_shared": windows_flat(), "convolution": convolution(length, width, hidden, 2),
            "recurrent": recurrent(length, hidden, 2)}


def run(seeds: int = 5, steps: int = 500, train_examples: int = 256) -> dict:
    rows = {}
    for name, graph in ladder().items():
        scores = {"valid": [], "held_out": [], "train": []}
        for seed in range(seeds):
            data = pattern_task(seed, train_examples=train_examples)
            params, _ = train(graph, *data["train"], steps=steps, seed=seed)
            for split in scores:
                scores[split].append(accuracy(graph, params, *data[split]))
        rows[name] = {**graph.complexity(),
                      **{f"{split}_mean": sum(v) / seeds for split, v in scores.items()},
                      "valid_min": min(scores["valid"]), "held_out_min": min(scores["held_out"])}
    return {"seeds": seeds, "steps": steps, "train_examples": train_examples, "structures": rows,
            "kind": "hand-built structures under gradient training; not a search result"}


def attention_ladder(slots: int = 6, key_bits: int = 6, values: int = 4,
                     width: int = 16, split_inputs: bool = False) -> dict[str, Graph]:
    """Hand-built structures between a dense network and dot-product attention."""
    slot = key_bits + values
    mem_len = slots * slot
    n_in = mem_len + key_bits
    in_shapes = ((mem_len,), (key_bits,)) if split_inputs else ((n_in,),)

    def split_memory_query(b: Builder):
        if split_inputs:
            mem = b.add("reshape", b.input(0), shape=[slots, slot])
            qry = b.add("reshape", b.input(1), shape=[1, key_bits])
            return mem, qry
        x = b.input()
        mem = b.add("reshape", b.add("gather", x, axis=0, indices=list(range(mem_len))),
                    shape=[slots, slot])
        qry = b.add("reshape", b.add("gather", x, axis=0, indices=list(range(mem_len, n_in))),
                    shape=[1, key_bits])
        return mem, qry

    def make_mlp(hidden: int) -> Graph:
        if not split_inputs:
            return mlp(n_in, hidden, values)
        b = Builder(*in_shapes)
        joined = b.add("concat", b.input(0), b.input(1), axis=0)
        h = b.add("relu", b.linear(joined, "hidden", n_in, hidden))
        return b.graph(b.linear(h, "readout", hidden, values))

    lin_b = Builder(*in_shapes)
    if split_inputs:
        lin = lin_b.graph(lin_b.add("add", lin_b.linear(lin_b.input(0), "p0", mem_len, values),
                                    lin_b.linear(lin_b.input(1), "p1", key_bits, values)))
    else:
        lin = lin_b.graph(lin_b.linear(lin_b.input(), "readout", n_in, values))

    # Shared slot encoder pooled before seeing the query (fixed-vector bottleneck).
    b = Builder(*in_shapes)
    mem, qry = split_memory_query(b)
    pooled = b.add("reduce", b.add("relu", b.linear(mem, "slot", slot, width)), kind="sum", axis=0)
    hq = b.add("relu", b.linear(b.add("reshape", qry, shape=[key_bits]), "query", key_bits, width))
    mix = b.add("relu", b.linear(b.add("concat", pooled, hq, axis=0), "mix", 2 * width, width))
    split_sum = b.graph(b.linear(mix, "readout", width, values))

    # Elementwise multiplicative gate between shared slot features and query, pooled over slots.
    b = Builder(*in_shapes)
    mem, qry = split_memory_query(b)
    gated = b.add("relu", b.add("mul", b.linear(mem, "slot", slot, width), b.linear(qry, "query", key_bits, width)))
    elem_gate = b.graph(b.linear(b.add("reduce", gated, kind="sum", axis=0), "readout", width, values))

    # Unnormalized dot-product attention (q @ k^T) @ v without softmax.
    b = Builder(*in_shapes)
    mem, qry = split_memory_query(b)
    q = b.linear(qry, "query", key_bits, width, bias=False)
    k = b.linear(mem, "key", slot, width, bias=False)
    v = b.linear(mem, "value", slot, width, bias=False)
    scores = b.add("mul", b.add("matmul", q, b.add("permute", k, perm=[1, 0])), b.const(width ** -.5))
    mixed = b.add("reshape", b.add("matmul", scores, v), shape=[width])
    linear_attn = b.graph(b.linear(mixed, "readout", width, values))

    # ReLU-activated dot-product attention without exp/div normalization.
    b = Builder(*in_shapes)
    mem, qry = split_memory_query(b)
    q = b.linear(qry, "query", key_bits, width, bias=False)
    k = b.linear(mem, "key", slot, width, bias=False)
    v = b.linear(mem, "value", slot, width, bias=False)
    scores = b.add("relu", b.add("mul", b.add("matmul", q, b.add("permute", k, perm=[1, 0])),
                                 b.const(width ** -.5)))
    mixed = b.add("reshape", b.add("matmul", scores, v), shape=[width])
    relu_attn = b.graph(b.linear(mixed, "readout", width, values))

    # Full softmax dot-product attention.
    if not split_inputs:
        full_attn = attention(slots, key_bits, values, width, values)
    else:
        b = Builder(*in_shapes)
        mem, qry = split_memory_query(b)
        q = b.linear(qry, "query", key_bits, width, bias=False)
        k = b.linear(mem, "key", slot, width, bias=False)
        v = b.linear(mem, "value", slot, width, bias=False)
        scores = b.add("mul", b.add("matmul", q, b.add("permute", k, perm=[1, 0])), b.const(width ** -.5))
        e = b.add("exp", scores)
        weights = b.add("div", e, b.add("reduce", e, kind="sum", axis=1, keep=True))
        mixed = b.add("reshape", b.add("matmul", weights, v), shape=[width])
        full_attn = b.graph(b.linear(mixed, "readout", width, values))

    return {"linear": lin, "mlp": make_mlp(width), "mlp_64": make_mlp(64),
            "split_sum": split_sum, "elem_gate": elem_gate, "linear_attn": linear_attn,
            "relu_attn": relu_attn, "attention": full_attn}


def run_attention(seeds: int = 5, steps: int = 1000, train_examples: int = 512,
                  split_inputs: bool = False, unseen_keys: bool = False) -> dict:
    rows = {}
    for name, graph in attention_ladder(split_inputs=split_inputs).items():
        scores = {"valid": [], "held_out": [], "train": []}
        for seed in range(seeds):
            if unseen_keys:
                data = content_lookup_keys_task(seed, train_examples=train_examples, split_inputs=split_inputs)
            else:
                data = content_lookup_task(seed, train_examples=train_examples, split_inputs=split_inputs)
            params, _ = train(graph, *data["train"], steps=steps, seed=seed)
            for split in scores:
                scores[split].append(accuracy(graph, params, *data[split]))
        rows[name] = {**graph.complexity(),
                      **{f"{split}_mean": sum(v) / seeds for split, v in scores.items()},
                      "valid_min": min(scores["valid"]), "held_out_min": min(scores["held_out"])}
    task_name = "content_lookup_keys" if unseen_keys else ("content_lookup_split" if split_inputs else "content_lookup")
    return {"task": task_name, "seeds": seeds, "steps": steps,
            "train_examples": train_examples, "structures": rows,
            "kind": "hand-built structures under gradient training; not a search result"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pattern", "attention", "attention2", "attention_keys"),
                        default="pattern")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--train-examples", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.task in ("attention", "attention2", "attention_keys"):
        examples = 512 if args.train_examples is None else args.train_examples
        print(json.dumps(run_attention(args.seeds, args.steps, examples,
                                       split_inputs=(args.task != "attention"),
                                       unseen_keys=(args.task == "attention_keys")), indent=2))
    else:
        examples = 256 if args.train_examples is None else args.train_examples
        print(json.dumps(run(args.seeds, args.steps, examples), indent=2))


if __name__ == "__main__":
    main()
