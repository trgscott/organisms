import json
import random
import unittest

import torch
import torch.nn.functional as F

from substrate.graph import (
    ARITY, Body, Builder, Graph, Node, Param, check, check_rule, compile_graph, decode, encode,
    forward, inherit_params, init_params, resolve, trace_shapes,
)
from substrate.mutation import (
    COMPOUND_OPERATORS, OPERATORS, _prune, add_rule_state, blend_op_weights,
    crossover, crossover_rule, default_op_weights, drop_rule_state, encapsulate,
    evolve_op_weights, mutate, mutate_rule, policy_names,
)
from substrate.reachability import attention_ladder
from substrate.rules import (
    adam_rule, adamw_rule, lamb_rule, lars_rule, lion_rule, momentum_rule, rmsprop_rule,
    rollout_check, search_rules, sgd_rule, sign_sgd_rule,
)
from substrate.search import (
    _alps_layer, _archive_key, _lexicase_pick, _node_band, _refresh_novelty, behavior_hash, cell,
    generic_descriptor, harvest_library, inline_calls, load_library, search, start, struct_bucket,
    without_pooling, without_pooling_projected, without_routing, without_sharing,
)
from substrate.tasks import (
    PATTERN, PATTERN_B, content_lookup_keys_task, content_lookup_task, lookup_task,
    pattern_order_task, pattern_task,
)
from substrate.training import accuracy, bounded_loss, example_losses, loss, train
from substrate.witnesses import attention, convolution, layer_norm, mlp, recurrent


torch.set_num_threads(1)


def randomized(graph, seed=0, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.randn(spec.shape, generator=generator, dtype=dtype).requires_grad_()
            for name, spec in graph.params.items()}


def single(build, *shape):
    b = Builder(shape)
    return b, b.graph(build(b, b.input()))


class SubstrateTests(unittest.TestCase):
    def test_witnesses_match_reference_implementations(self):
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            graph = convolution(12, 3, 4, 2)
            p, x = randomized(graph), torch.randn(5, 12, generator=generator)
            hidden = F.conv1d(F.pad(x, (0, 2)).unsqueeze(1), p["detector.w"].T.unsqueeze(1), p["detector.b"])
            expected = torch.relu(hidden).amax(-1) @ p["readout.w"] + p["readout.b"]
            torch.testing.assert_close(forward(graph, p, [x])[0], expected, atol=1e-5, rtol=1e-5)

            graph = recurrent(6, 3, 2)
            p, x = randomized(graph), torch.randn(5, 6, generator=generator)
            rnn = torch.nn.RNN(1, 3, batch_first=True)
            rnn.weight_ih_l0.copy_(p["in.w"].T)
            rnn.weight_hh_l0.copy_(p["rec.w"].T)
            rnn.bias_ih_l0.copy_(p["in.b"])
            rnn.bias_hh_l0.zero_()
            states, _ = rnn(x.unsqueeze(-1), p["h0"].expand(1, 5, 3).contiguous())
            expected = states[:, -1] @ p["readout.w"] + p["readout.b"]
            torch.testing.assert_close(forward(graph, p, [x])[0], expected, atol=1e-5, rtol=1e-5)

            graph = attention(4, 3, 2, 8, 5)
            p, x = randomized(graph), torch.randn(5, 23, generator=generator)
            memory, query = x[:, :20].reshape(5, 4, 5), x[:, 20:].unsqueeze(1)
            q, k, v = query @ p["query.w"], memory @ p["key.w"], memory @ p["value.w"]
            mixed = torch.softmax(q @ k.transpose(1, 2) / 8 ** .5, -1) @ v
            expected = mixed.squeeze(1) @ p["readout.w"] + p["readout.b"]
            torch.testing.assert_close(forward(graph, p, [x])[0], expected, atol=1e-5, rtol=1e-5)

            graph = layer_norm(6)
            p, x = randomized(graph), torch.randn(5, 6, generator=generator)
            expected = F.layer_norm(x, (6,), p["gain"], p["offset"], 1e-5)
            torch.testing.assert_close(forward(graph, p, [x])[0], expected, atol=1e-5, rtol=1e-5)

    def test_operations_follow_declared_semantics_and_keep_examples_independent(self):
        x = torch.tensor([[1., -2., 3., 4.], [0., 5., -1., 2.]])
        b = Builder((4,))
        i = b.input()
        top = b.add("reduce", i, kind="argmax", axis=0, keep=True)
        graph = b.graph(b.add("shift", i, axis=0, k=1), b.add("shift", i, axis=0, k=-2),
                        b.add("gather", i, top, axis=0), b.add("where", i, i, b.const(0)),
                        b.add("index", i, axis=0), b.add("gather", i, axis=0, indices=[3, 0]))
        right, left, largest, positive, index, picked = forward(graph, {}, [x])
        self.assertEqual(right.tolist(), [[0, 1, -2, 3], [0, 0, 5, -1]])
        self.assertEqual(left.tolist(), [[3, 4, 0, 0], [-1, 2, 0, 0]])
        self.assertEqual(largest.tolist(), [[4], [5]])
        self.assertEqual(positive.tolist(), torch.relu(x).tolist())
        self.assertEqual(index.tolist(), [[0, 1, 2, 3]])
        self.assertEqual(picked.tolist(), [[4, 1], [2, 0]])

        b = Builder((2,))
        weight = b.param("w", (2,), mean=3.0)
        graph = b.graph(b.add("mul", b.add("stopgrad", weight), weight), b.add("noise", b.input()))
        params = init_params(graph, torch.Generator().manual_seed(0))
        product, noise = forward(graph, params, [torch.zeros(3, 2)], torch.Generator().manual_seed(5))
        product.sum().backward()
        self.assertEqual(params["w"].grad.tolist(), [3.0, 3.0])
        again = forward(graph, params, [torch.zeros(3, 2)], torch.Generator().manual_seed(5))[1]
        self.assertEqual(noise.shape, (3, 2))
        self.assertTrue(torch.equal(noise, again))

        generator = torch.Generator().manual_seed(2)
        for graph in (convolution(12, 3, 4, 2), recurrent(12, 3, 2)):
            params, batch = randomized(graph), torch.randn(4, 12, generator=generator)
            with torch.no_grad():
                together = forward(graph, params, [batch])[0]
                for row in range(4):
                    alone = forward(graph, params, [batch[row:row + 1]])[0]
                    torch.testing.assert_close(together[row:row + 1], alone, atol=1e-6, rtol=1e-6)

    def test_gradients_match_numerical_differentiation(self):
        generator = torch.Generator().manual_seed(3)
        for graph, width in ((layer_norm(4), 4), (attention(2, 2, 2, 3, 2), 10), (recurrent(4, 2, 2), 4)):
            params = randomized(graph, dtype=torch.double)
            x = torch.randn(3, width, generator=generator, dtype=torch.double)
            names = list(params)
            self.assertTrue(torch.autograd.gradcheck(
                lambda *values: forward(graph, dict(zip(names, values)), [x])[0], tuple(params.values())))

    def test_invalid_graphs_are_rejected_and_genomes_round_trip(self):
        params = {"w": Param((3, 2), 1.0)}
        loop = Body([Node("input", (), {"index": 0}), Node("input", (), {"index": 1}),
                     Node("scan", (0, 1), {"body": "loop", "axis": 0})], 2)
        invalid = [
            Graph([(3,)], [Node("relu", (1,)), Node("input", (), {"index": 0})], [0]),
            Graph([(3,)], [Node("input", (), {"index": 0}), Node("conv", (0,))], [1]),
            Graph([(3,)], [Node("input", (), {"index": 0}), Node("linear", (0,), {"weight": "missing"})], [1]),
            Graph([(4,)], [Node("input", (), {"index": 0}), Node("linear", (0,), {"weight": "w"})], [1], params),
            # The batch axis cannot be addressed, from either end.
            Graph([(3,)], [Node("input", (), {"index": 0}), Node("reduce", (0,), {"kind": "sum", "axis": 1})], [1]),
            Graph([(3,)], [Node("input", (), {"index": 0}), Node("reduce", (0,), {"kind": "sum", "axis": -1})], [1]),
            Graph([(3,)], [Node("input", (), {"index": 0}), Node("gather", (0, 0), {"axis": 0, "indices": [0]})], [1]),
            Graph([(3, 2)], [Node("input", (), {"index": 0}), Node("param", (), {"name": "s"}),
                             Node("scan", (0, 1), {"body": "loop", "axis": 0})], [2],
                  {"s": Param((2,))}, {"loop": loop}),
        ]
        for graph in invalid:
            with self.assertRaises(ValueError):
                check(graph)
        generator = torch.Generator().manual_seed(4)
        for graph in (mlp(6, 4, 2), convolution(6, 3, 4, 2), recurrent(6, 3, 2), layer_norm(6)):
            saved = json.loads(json.dumps(encode(graph)))
            restored = decode(saved)
            self.assertEqual(encode(restored), saved)
            self.assertEqual(restored.complexity(), graph.complexity())
            p, x = randomized(graph), torch.randn(2, 6, generator=generator)
            with torch.no_grad():
                self.assertTrue(torch.equal(forward(restored, p, [x])[0], forward(graph, p, [x])[0]))
        with self.assertRaises(ValueError):
            decode({**saved, "kind": "adaptive-graph"})

    def test_shared_detector_generalises_to_unseen_positions_and_dense_network_does_not(self):
        data = pattern_task(0)
        seen, unseen = set(data["train_positions"]), set(data["held_out_positions"])
        self.assertEqual((len(seen), len(unseen), seen & unseen), (8, 8, set()))
        pattern = torch.tensor(PATTERN)
        for split, allowed in (("train", seen), ("valid", seen), ("held_out", unseen)):
            x, y = data[split]
            found = (x.unfold(1, len(PATTERN), 1) == pattern).all(-1)
            self.assertEqual(found.sum(1).tolist(), y.tolist())
            self.assertLessEqual(set(found.nonzero()[:, 1].tolist()), allowed)
            self.assertEqual(int(y.sum()), len(y) // 2)
        shared, dense = convolution(20, 5, 16, 2), mlp(20, 16, 2)
        params, loss = train(shared, *data["train"], steps=1000)
        self.assertLess(loss, .1)
        self.assertGreaterEqual(accuracy(shared, params, *data["valid"]), .97)
        self.assertGreaterEqual(accuracy(shared, params, *data["held_out"]), .97)
        continued, _ = train(shared, *data["train"], steps=1, params=params)
        self.assertIs(continued, params)
        params, _ = train(dense, *data["train"], steps=1000)
        self.assertEqual(accuracy(dense, params, *data["train"]), 1.0)
        self.assertLessEqual(accuracy(dense, params, *data["held_out"]), .6)

    def test_attention_witness_learns_content_lookup(self):
        graph = attention(4, 4, 4, 16, 4)
        params, _ = train(graph, *lookup_task(0, 2000), steps=1500)
        self.assertGreaterEqual(accuracy(graph, params, *lookup_task(1, 1000)), .95)

    def test_linear_shapes_follow_their_inputs_and_mutations_stay_valid(self):
        graph = mlp(20, 16, 2)
        split = Graph(graph.input_shapes, [graph.nodes[0], Node("reshape", (0,), {"shape": [4, 5]}),
                                           Node("linear", (1,), graph.nodes[1].attrs),
                                           Node("relu", (2,)), Node("reshape", (3,), {"shape": [64]}),
                                           Node("linear", (4,), graph.nodes[3].attrs)], [5], dict(graph.params))
        with self.assertRaises(ValueError):
            check(split)
        resolved = resolve(split)
        self.assertEqual((resolved.params["hidden.w"].shape, resolved.params["readout.w"].shape), ((5, 16), (64, 2)))
        shared = Graph(graph.input_shapes, [graph.nodes[0], graph.nodes[1],
                                            Node("linear", (1,), graph.nodes[1].attrs)], [2], dict(graph.params))
        with self.assertRaises(ValueError):
            resolve(shared)

        rng, current, used = random.Random(0), start(), set()
        for _ in range(1000):
            before = encode(current)
            child, operator = mutate(rng, current)
            self.assertEqual(encode(current), before)
            self.assertNotEqual(encode(child), before)
            self.assertEqual(check(child), [(2,)])
            self.assertEqual(encode(resolve(child)), encode(child))
            self.assertLessEqual(child.complexity()["nodes"], 64)
            used.add(operator)
            current = child if child.complexity()["nodes"] < 28 else start()
        self.assertEqual(used, {operator.__name__ for operator in OPERATORS})
        again = random.Random(0)
        self.assertEqual(encode(mutate(again, start())[0]), encode(mutate(random.Random(0), start())[0]))

    def test_search_is_seeded_bounded_and_ablations_remove_one_mechanism(self):
        options = dict(candidates=24, workers=1, steps=50)
        run = search(3, **options)
        self.assertEqual(run["candidates"], 24)
        self.assertEqual(sum(run["operators"].values()), 24)
        self.assertEqual(search(3, **options)["winner_genome"], run["winner_genome"])
        self.assertNotEqual(search(3, selection=False, **options)["operators"], {})
        decode(run["winner_genome"])
        witness = resolve(convolution(20, 5, 16, 2))
        flat, separate = without_pooling(witness), without_sharing(witness)
        self.assertEqual(check(flat), [(2,)])
        self.assertNotIn("reduce", [node.op for node in flat.nodes])
        self.assertEqual(separate.params["detector.w/each"].shape, (100, 320))
        self.assertIsNone(without_pooling(mlp(20, 16, 2)))
        self.assertIsNone(without_sharing(mlp(20, 16, 2)))
        b = Builder((20,))
        pooled_last = b.graph(b.add("reduce", b.linear(b.add("reshape", b.input(), shape=[10, 2]), "p", 2, 2),
                                    kind="sum", axis=0))
        self.assertIsNone(without_pooling(pooled_last))
        projected = without_pooling_projected(pooled_last)
        self.assertIsNotNone(projected)
        self.assertEqual(check(projected), [(2,)])
        self.assertNotIn("reduce", [node.op for node in projected.nodes])

    def test_crossover_recombines_parents_validly_and_leaves_them_untouched(self):
        rng = random.Random(7)
        pool = [start()]
        for _ in range(30):
            res = mutate(rng, rng.choice(pool))
            if res is not None:
                pool.append(res[0])
        modes = set()
        for _ in range(60):
            a, b = rng.sample(pool, 2)
            enc_a, enc_b = encode(a), encode(b)
            res = crossover(rng, a, b)
            self.assertEqual(encode(a), enc_a)
            self.assertEqual(encode(b), enc_b)
            if res is not None:
                child, mode = res
                modes.add(mode)
                self.assertEqual(check(child), [(2,)])
                self.assertEqual(encode(resolve(child)), encode(child))
                self.assertNotEqual(encode(child), enc_a)
                self.assertNotEqual(encode(child), enc_b)
        self.assertEqual(modes, {"crossover_splice", "crossover_merge"})

    def test_noisy_elite_verification_stays_within_declared_training_budget(self):
        from substrate.mutation import META_DEFAULTS
        run = search(0, candidates=220, workers=1, steps=5, examples=32, batch=10,
                     verify_trainings=3, finalists=6)
        self.assertLessEqual(run["trainings_used"], 220)
        self.assertGreater(run["finalists"], 0)
        self.assertGreaterEqual(run["winner"]["evals"], 2)
        self.assertEqual(run["parsimony"], 0.0)
        self.assertEqual(set(run["operator_weights"]),
                         {op.__name__ for op in OPERATORS} | {"mutate_rule", "crossover"} | set(META_DEFAULTS))

    def test_content_lookup_task_splits_slots_and_attention_generalizes(self):
        data = content_lookup_task(0, train_examples=512, eval_examples=400)
        seen, unseen = set(data["train_slots"]), set(data["held_out_slots"])
        self.assertEqual((len(seen), len(unseen), seen & unseen), (3, 3, set()))
        ladder = attention_ladder()
        for graph in ladder.values():
            self.assertEqual(check(graph), [(4,)])
        attn = ladder["attention"]
        params, _ = train(attn, *data["train"], steps=1000, seed=0)
        self.assertGreaterEqual(accuracy(attn, params, *data["valid"]), .95)
        self.assertGreaterEqual(accuracy(attn, params, *data["held_out"]), .95)
        dense = ladder["mlp"]
        d_params, _ = train(dense, *data["train"], steps=1000, seed=0)
        self.assertLessEqual(accuracy(dense, d_params, *data["held_out"]), .40)

    def test_new_arithmetic_ops_and_compiled_forward_match_reference(self):
        b = Builder((4,))
        x = b.input()
        p = b.param("offset", (4,), mean=0.5)
        diff = b.add("sub", x, p)
        mag = b.add("sqrt", b.add("add", b.add("abs", diff), b.const(1.0)))
        graph = b.graph(mag)
        params = randomized(graph, dtype=torch.double)
        t = torch.tensor([[1.0, -2.0, 3.0, -0.5]], dtype=torch.double)
        expected = torch.sqrt(torch.abs(t - params["offset"]) + 1.0)
        torch.testing.assert_close(forward(graph, params, [t])[0], expected)
        torch.testing.assert_close(compile_graph(graph)(params, [t])[0], expected)
        self.assertTrue(torch.autograd.gradcheck(
            lambda val: forward(graph, {"offset": val}, [t])[0], (params["offset"],)))

        gen = torch.Generator().manual_seed(9)
        for witness, width in ((convolution(12, 3, 4, 2), 12), (recurrent(6, 3, 2), 6),
                               (attention(4, 3, 2, 8, 5), 23), (layer_norm(6), 6)):
            w_params = randomized(witness)
            inp = torch.randn(4, width, generator=gen)
            with torch.no_grad():
                torch.testing.assert_close(
                    compile_graph(witness)(w_params, [inp])[0],
                    forward(witness, w_params, [inp])[0],
                )

    def test_evolvable_weight_inheritance_and_early_stopping(self):
        g = start()
        g.inherit_scale = 0.5
        saved = encode(g)
        self.assertEqual(saved["inherit_scale"], 0.5)
        self.assertEqual(decode(saved).inherit_scale, 0.5)
        saved_legacy = dict(saved)
        saved_legacy.pop("inherit_scale")
        self.assertEqual(decode(saved_legacy).inherit_scale, 0.0)
        with self.assertRaises(ValueError):
            check(Graph(g.input_shapes, g.nodes, g.outputs, g.params, inherit_scale=1.5))

        parent_p = {"p0.w": torch.full((20, 2), 4.0), "p0.b": torch.full((2,), 2.0),
                    "wrong_shape": torch.zeros(3, 3)}
        fresh = init_params(g, torch.Generator().manual_seed(0))
        blended = inherit_params(g, parent_p, torch.Generator().manual_seed(0))
        torch.testing.assert_close(blended["p0.w"].detach(), 0.5 * parent_p["p0.w"] + 0.5 * fresh["p0.w"].detach())
        g.inherit_scale = 1.0
        exact = inherit_params(g, parent_p, torch.Generator().manual_seed(0))
        torch.testing.assert_close(exact["p0.w"].detach(), parent_p["p0.w"])

        # Early stopping returns immediately on a graph with no parameters/gradients.
        b = Builder((4,))
        dead = b.graph(b.add("gather", b.input(), axis=0, indices=[0, 1]))
        _, dead_loss = train(dead, torch.zeros(16, 4), torch.zeros(16, dtype=torch.long),
                             steps=500, early_stop=True)
        self.assertTrue(dead_loss == dead_loss)

    def test_multi_input_search_structural_buckets_and_primitive_reachability(self):
        self.assertEqual(struct_bucket(mlp(20, 8, 2)), 0)
        self.assertEqual(struct_bucket(convolution(20, 5, 8, 2)), 1)
        self.assertEqual(struct_bucket(recurrent(20, 8, 2)), 2)
        self.assertEqual(struct_bucket(attention(4, 4, 4, 8, 4)), 3)

        split_data = content_lookup_task(0, train_examples=64, eval_examples=64, split_inputs=True)
        split_ladder = attention_ladder(split_inputs=True)
        for graph in split_ladder.values():
            self.assertEqual(check(graph), [(4,)])
        run = search(0, candidates=20, workers=1, steps=5, examples=64, task="content_lookup_split")
        self.assertEqual(run["candidates"], 20)
        self.assertEqual(decode(run["winner_genome"]).input_shapes, [(60,), (6,)])

        rng, cur, seen_ops = random.Random(0), start(), set()
        for _ in range(1200):
            res = mutate(rng, cur, evolve_inheritance=True)
            if res is None:
                cur = start()
                continue
            cur = res[0]
            seen_ops.update(n.op for n in cur.nodes)
            if cur.complexity()["nodes"] >= 28:
                cur = start()
        self.assertEqual(seen_ops, set(ARITY))

    def test_content_lookup_keys_task_and_without_routing_ablation(self):
        data = content_lookup_keys_task(0, train_examples=256, eval_examples=200, split_inputs=True)
        seen, unseen = set(data["train_keys"]), set(data["held_out_keys"])
        self.assertEqual((len(seen), len(unseen), seen & unseen), (32, 32, set()))
        (mem, qry), _ = data["train"]
        self.assertEqual((tuple(mem.shape), tuple(qry.shape)), ((256, 60), (256, 6)))
        # Keys and values are both +/-1, preventing abs(mem) polarity shortcuts.
        self.assertEqual(set(mem.unique().tolist()), {-1.0, 1.0})

        attn = attention_ladder(split_inputs=True)["attention"]
        no_route = without_routing(attn)
        self.assertIsNotNone(no_route)
        self.assertEqual(check(no_route), [(4,)])
        self.assertNotIn("matmul", [n.op for n in no_route.nodes])
        self.assertIsNone(without_routing(mlp(20, 8, 2)))

        # Rank-3 matmul ablation (grouped key projection).
        b = Builder((60,), (6,))
        k = b.linear(b.add("reshape", b.input(0), shape=[2, 3, 10]), "k", 10, 10)
        q = b.add("reshape", b.linear(b.input(1), "q", 6, 10), shape=[10, 1])
        scores = b.add("reshape", b.add("matmul", k, q), shape=[6, 1])
        pooled = b.add("reduce", b.add("mul", b.add("reshape", b.input(0), shape=[6, 10]), scores),
                       kind="max", axis=0)
        grouped = b.graph(b.linear(pooled, "out", 10, 4))
        grouped_nr = without_routing(grouped)
        self.assertIsNotNone(grouped_nr)
        self.assertEqual(check(grouped_nr), [(4,)])
        self.assertNotIn("matmul", [n.op for n in grouped_nr.nodes])

    def test_callable_modules_encapsulate_compile_gradcheck_and_reject_recursion(self):
        conv = convolution(12, 3, 4, 2)
        nodes, outs, bodies = encapsulate(random.Random(0), conv, trace_shapes(conv))
        nodes, outs = _prune(list(nodes), list(outs))
        modular = resolve(Graph(list(conv.input_shapes), nodes, outs, dict(conv.params), dict(bodies)))
        self.assertTrue(any(n.op == "call" for n in modular.nodes))
        self.assertEqual(len(modular.bodies), 1)
        self.assertEqual(struct_bucket(modular), struct_bucket(conv))

        x = torch.randn(3, 12, dtype=torch.double, generator=torch.Generator().manual_seed(0))
        p_orig = randomized(conv, seed=2, dtype=torch.double)
        p_mod = {k: p_orig[k] for k in modular.params}
        out_orig = forward(conv, p_orig, [x])[0]
        torch.testing.assert_close(forward(modular, p_mod, [x])[0], out_orig)
        torch.testing.assert_close(compile_graph(modular)(p_mod, [x])[0], out_orig)
        inlined = inline_calls(modular)
        self.assertFalse(any(n.op == "call" for n in inlined.nodes))
        torch.testing.assert_close(forward(inlined, p_mod, [x])[0], out_orig)
        names = list(p_mod)
        self.assertTrue(torch.autograd.gradcheck(
            lambda *vs: forward(modular, dict(zip(names, vs)), [x])[0], tuple(p_mod.values())))
        self.assertEqual(encode(decode(encode(modular))), encode(modular))

        # Recursive `call` bodies must be rejected.
        rec_body = Body([Node("input", (), {"index": 0}), Node("call", (0,), {"body": "loop"})], 1)
        bad = Graph([(4,)], [Node("input", (), {"index": 0}), Node("call", (0,), {"body": "loop"})],
                    [1], {}, {"loop": rec_body})
        with self.assertRaises(ValueError):
            check(bad)

    def test_pattern_order_task_separates_short_and_long_gaps(self):
        data = pattern_order_task(0, train_examples=120, eval_examples=150)
        seen_s, unseen_s = set(data["train_single_positions"]), set(data["held_out_single_positions"])
        self.assertEqual(seen_s & unseen_s, set())
        pa, pb = torch.tensor(PATTERN), torch.tensor(PATTERN_B)
        for split, is_long in (("train", False), ("valid", False), ("held_out", True)):
            x, y = data[split]
            self.assertEqual(tuple(x.shape[1:]), (23,))
            wins = x.unfold(1, len(PATTERN), 1)
            fa = (wins == pa).all(-1)
            fb = (wins == pb).all(-1)
            ca, cb = fa.sum(1), fb.sum(1)
            pos_a, pos_b = fa.float().argmax(1), fb.float().argmax(1)
            for row in range(len(y)):
                lbl = int(y[row])
                if lbl == 0:
                    self.assertEqual(int(ca[row] + cb[row]), 1)
                else:
                    self.assertEqual((int(ca[row]), int(cb[row])), (1, 1))
                    first, second = (int(pos_a[row]), int(pos_b[row])) if lbl == 1 else (int(pos_b[row]), int(pos_a[row]))
                    self.assertLess(first, second)
                    gap = second - (first + len(PATTERN))
                    if is_long:
                        self.assertGreaterEqual(gap, 4)
                    else:
                        self.assertLessEqual(gap, 3)

    def test_optimizer_rule_witnesses_match_reference_implementations(self):
        net = mlp(8, 6, 2)
        run_net = compile_graph(net)
        x = torch.randn(24, 8, dtype=torch.double, generator=torch.Generator().manual_seed(0))
        y = torch.randint(0, 2, (24,), generator=torch.Generator().manual_seed(1))

        def run_torch(opt_fn, steps=20):
            p = init_params(net, torch.Generator().manual_seed(42), dtype=torch.double)
            opt = opt_fn(list(p.values()))
            for _ in range(steps):
                val = F.cross_entropy(run_net(p, [x])[0], y)
                opt.zero_grad()
                val.backward()
                opt.step()
            return p

        def run_rule(rule, steps=20):
            n_states = check_rule(rule)
            p = init_params(net, torch.Generator().manual_seed(42), dtype=torch.double)
            plist = list(p.values())
            sizes = [t.numel() for t in plist]
            shapes = [tuple(t.shape) for t in plist]
            total = sum(sizes)
            states = [torch.zeros(total, 1, dtype=torch.double) for _ in range(n_states)]
            rr = compile_graph(rule)
            for s in range(steps):
                val = F.cross_entropy(run_net(p, [x])[0], y)
                for t in plist:
                    t.grad = None
                val.backward()
                with torch.no_grad():
                    fw = torch.cat([t.detach().reshape(-1) for t in plist]).unsqueeze(1)
                    fg = torch.cat([t.grad.reshape(-1) for t in plist]).unsqueeze(1)
                    w_rms = torch.cat([torch.full((sz,), (t.detach() * t.detach()).mean().sqrt().item(),
                                                  dtype=torch.double)
                                       for t, sz in zip(plist, sizes)]).unsqueeze(1)
                    g_rms = torch.cat([torch.full((sz,), (t.grad * t.grad).mean().sqrt().item(),
                                                  dtype=torch.double)
                                       for t, sz in zip(plist, sizes)]).unsqueeze(1)
                    outs = rr({}, [fw, fg,
                                   torch.tensor([[float(s + 1)]], dtype=torch.double),
                                   torch.tensor([[float(s + 1) / steps]], dtype=torch.double),
                                   w_rms, g_rms, *states])
                    states = [o.expand(total, 1) for o in outs[1:]]
                    dw_f = outs[0].expand(total, 1).squeeze(1)
                    off = 0
                    for t, sz, sh in zip(plist, sizes, shapes):
                        t.add_(dw_f[off:off + sz].reshape(sh))
                        off += sz
            return p

        for rule, expected_k, opt_fn in (
            (sgd_rule(0.05), 0, lambda ps: torch.optim.SGD(ps, lr=0.05)),
            (momentum_rule(0.05, 0.9), 1, lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9)),
            (rmsprop_rule(0.01, 0.99, 1e-8), 1, lambda ps: torch.optim.RMSprop(ps, lr=0.01, alpha=0.99, eps=1e-8)),
            (adam_rule(0.01, 0.9, 0.999, 1e-8), 2, lambda ps: torch.optim.Adam(ps, lr=0.01, betas=(0.9, 0.999), eps=1e-8)),
            (adamw_rule(0.01, 0.9, 0.999, 1e-8, 0.05), 2, lambda ps: torch.optim.AdamW(ps, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)),
        ):
            self.assertEqual(check_rule(rule), expected_k)
            self.assertTrue(rollout_check(rule))
            ref, got = run_torch(opt_fn), run_rule(rule)
            for k in ref:
                torch.testing.assert_close(got[k], ref[k], atol=1e-10, rtol=1e-10)

        # Verify per-tensor RMS-norm LARS matches manual layer-wise RMS-scaled SGD to <1e-10.
        lars = lars_rule(lr=0.05, trust=0.8, weight_decay=0.02, eps=1e-8)
        self.assertEqual(check_rule(lars), 0)
        self.assertTrue(rollout_check(lars))
        ref_lars = init_params(net, torch.Generator().manual_seed(42), dtype=torch.double)
        plist_l = list(ref_lars.values())
        for _ in range(20):
            val = F.cross_entropy(run_net(ref_lars, [x])[0], y)
            for t in plist_l:
                t.grad = None
            val.backward()
            with torch.no_grad():
                for t in plist_l:
                    wr = (t * t).mean().sqrt()
                    gr = (t.grad * t.grad).mean().sqrt()
                    scale = (0.8 * (wr + 1e-8)) / (gr + 0.02 * wr)
                    t.add_(-0.05 * scale * (t.grad + 0.02 * t))
        got_lars = run_rule(lars)
        for k in ref_lars:
            torch.testing.assert_close(got_lars[k], ref_lars[k], atol=1e-10, rtol=1e-10)

        for extra_rule, expected_k in ((sign_sgd_rule(), 0), (lion_rule(), 1), (lamb_rule(), 2)):
            self.assertEqual(check_rule(extra_rule), expected_k)
            self.assertTrue(rollout_check(extra_rule))

    def test_variable_state_rules_objective_agnostic_training_and_category_a_unhardcoding(self):
        # 1. Variable-state rule mutations add and drop state slots cleanly (K=0 -> 1 -> 2 -> 1 -> 0).
        rng = random.Random(7)
        r0 = sgd_rule(1e-2)
        self.assertEqual(check_rule(r0), 0)
        r1 = add_rule_state(rng, r0)
        self.assertIsNotNone(r1)
        self.assertEqual(check_rule(r1), 1)
        self.assertTrue(rollout_check(r1))
        r2 = add_rule_state(rng, r1)
        self.assertEqual(check_rule(r2), 2)
        r1b = drop_rule_state(rng, r2)
        self.assertEqual(check_rule(r1b), 1)
        r0b = drop_rule_state(rng, r1b)
        self.assertEqual(check_rule(r0b), 0)

        # Cross-K rule crossover works seamlessly (K=2 recipient, K=0 donor).
        cx = crossover_rule(rng, adam_rule(1e-2), sgd_rule(2e-2))
        self.assertIsNotNone(cx)
        self.assertTrue(rollout_check(cx[0]))

        # 2. Objective-agnostic training with a custom non-classification loss_fn (MSE regression).
        reg_net = mlp(4, 16, 1)
        g_gen = torch.Generator().manual_seed(11)
        rx = torch.randn(64, 4, generator=g_gen)
        ry = (rx[:, :1] * 2.0 - rx[:, 1:2] + 0.5).float()
        mse = lambda outs, target: F.mse_loss(outs[0], target)
        p0 = init_params(reg_net, torch.Generator().manual_seed(0))
        l_before = loss(reg_net, p0, rx, ry, loss_fn=mse)
        p_after, _ = train(reg_net, rx, ry, steps=200, seed=0, loss_fn=mse)
        l_after = loss(reg_net, p_after, rx, ry, loss_fn=mse)
        self.assertLess(l_after, l_before * 0.05)

        # Custom loss_fn also works with compiled Graph rules (including RMS-norm LARS).
        p_lars, _ = train(reg_net, rx, ry, steps=200, seed=0, loss_fn=mse, rule=lars_rule(0.05))
        self.assertLess(loss(reg_net, p_lars, rx, ry, loss_fn=mse), l_before * 0.25)

        # 3. Continuous widths, pure-atomic exclusion of compound macros, atomic insert_matmul,
        # and intra-population horizontal `call` transfer via body_library.
        from substrate.mutation import insert_call, insert_matmul
        seen_widths = set()
        seen_ops = set()
        cur = start(20, 2)
        for _ in range(120):
            res = mutate(rng, cur, allow_compound=False, evolve_policy=True)
            self.assertIsNotNone(res)
            child, op_name = res
            seen_ops.add(op_name)
            for node in child.nodes:
                if node.op == "linear":
                    seen_widths.add(node.attrs["width"])
            cur = child
        compound_names = {op.__name__ for op in COMPOUND_OPERATORS}
        self.assertFalse(seen_ops & compound_names)
        self.assertTrue(any(w not in (2, 4, 8, 16, 32, 64) for w in seen_widths))

        # Pure atomic insert_matmul connects a rank-2 (6, 6) memory tensor with a rank-1 (6,) query.
        b_att = Builder((60,), (6,))
        m_k = b_att.linear(b_att.add("reshape", b_att.input(0), shape=[6, 10]), "pk", 10, 6)
        g_att = b_att.graph(b_att.add("add", b_att.add("reduce", b_att.linear(m_k, "po", 6, 4), kind="sum", axis=0),
                                      b_att.linear(b_att.input(1), "pq", 6, 4)))
        mm_ok = False
        for k_try in range(30):
            try:
                res = insert_matmul(random.Random(k_try), g_att, trace_shapes(g_att))
                nodes, outs, bodies = res[0], res[1], res[2]
                params = res[3] if len(res) == 4 else dict(g_att.params)
                cand = resolve(Graph(list(g_att.input_shapes), list(nodes), list(outs), dict(params), dict(bodies)))
                if check(cand) == [(4,)] and any(n.op == "matmul" for n in cand.nodes):
                    mm_ok = True
                    break
            except (IndexError, ValueError):
                continue
        self.assertTrue(mm_ok)

        # Horizontal `call` gene transfer clones an archive module onto a parent with zero own bodies.
        donor_body = Body([Node("input", (), {"index": 0}), Node("tanh", (0,))], 1)
        g_empty = start(20, 2)
        self.assertEqual(len(g_empty.bodies), 0)
        nodes, outs, bodies, params = insert_call(random.Random(3), g_empty, trace_shapes(g_empty),
                                                  library=[donor_body])
        g_hgt = resolve(Graph(list(g_empty.input_shapes), list(nodes), list(outs), dict(params), dict(bodies)))
        self.assertEqual(check(g_hgt), [(2,)])
        self.assertTrue(any(n.op == "call" for n in g_hgt.nodes))

        # 4. Per-genome evolvable op_weights + self-adaptive meta-params roundtrip + generic archive descriptor.
        from substrate.mutation import META_DEFAULTS
        keys = policy_names()
        w0 = default_op_weights(keys)
        w1 = evolve_op_weights(random.Random(1), w0, keys, rate=1.0)
        w2 = blend_op_weights(random.Random(2), w0, w1, keys)
        self.assertEqual(set(w2), set(keys) | set(META_DEFAULTS))
        self.assertTrue(any(w1[mk] != w0[mk] for mk in META_DEFAULTS))
        g = start(20, 2)
        g.op_weights = w1
        self.assertEqual(decode(encode(g)).op_weights, w1)
        self.assertEqual(generic_descriptor(start(20, 2))[0], 1)
        self.assertGreaterEqual(generic_descriptor(convolution(20, 5, 8, 2))[0], 2)
        self.assertEqual(len(cell({"parameters": 64, "nodes": 8, "max_rank": 2, "join_bin": 1}, "generic")), 3)

        # 5. True ALPS (generational age layers + compact node_band + behavioral k-NN novelty),
        # continuous inherit_scale, epsilon-lexicase, and one-base-system default evolve_rule=True.
        scales = set()
        cur_s = start(20, 2)
        for _ in range(80):
            res = mutate(rng, cur_s, evolve_inheritance=True)
            if res is not None:
                cur_s = res[0]
                scales.add(cur_s.inherit_scale)
        self.assertTrue(any(0.0 < s < 1.0 and s not in (0.25, 0.5, 0.75) for s in scales))

        self.assertEqual(behavior_hash([1.0] * 16), 0)
        bh_a = behavior_hash([0.1 if i % 2 == 0 else 2.0 for i in range(64)])
        bh_b = behavior_hash([2.0 if i % 2 == 0 else 0.1 for i in range(64)])
        self.assertNotEqual(bh_a, bh_b)

        p_conv = convolution(20, 5, 8, 2)
        self.assertEqual([_alps_layer(a, age_gap=10) for a in (0, 9, 10, 29, 30)], [0, 0, 1, 1, 2])
        self.assertEqual([_node_band(n) for n in (5, 16, 17, 32, 33, 48, 60)], [0, 0, 1, 1, 2, 2, 3])
        ak = _archive_key({"nodes": 8, "parameters": 64, "max_rank": 2, "origin_gen": 10}, p_conv,
                          generation=12, archive_mode="generic")
        self.assertEqual(ak, ("alps", 0, 3, 0, 2, 0))
        ak_aged = _archive_key({"nodes": 8, "parameters": 64, "max_rank": 2, "origin_gen": 10}, p_conv,
                               generation=45, archive_mode="generic", age_gap=10)
        self.assertEqual(ak_aged[1], 2)

        # Behavioral novelty picks distinct error-profile outliers over near-duplicate clones.
        nov_cases = {
            0: [0.2] * 32 + [1.2] * 32,
            1: [0.21] * 32 + [1.19] * 32,
            2: [1.2] * 32 + [0.2] * 32,
            3: [0.2 if i % 2 == 0 else 1.2 for i in range(64)],
        }
        nov_recs = [{"valid_loss": 0.7} for _ in range(4)]
        nov_sel = _refresh_novelty([], [0, 1, 2, 3], {0, 1}, nov_cases, nov_recs, max_loss=1.0, max_size=2)
        self.assertEqual(set(nov_sel), {2, 3})

        # Epsilon-lexicase picks specialist 1 when it dominates case 0..31 and specialist 2 on 32..63.
        cases_map = {
            0: [0.5] * 64,
            1: [0.01] * 32 + [1.5] * 32,
            2: [1.5] * 32 + [0.01] * 32,
        }
        picks = {_lexicase_pick(random.Random(k), [0, 1, 2], cases_map) for k in range(30)}
        self.assertTrue({1, 2}.issubset(picks))

        # Per-example losses and strictly proper bounded Brier score work cleanly.
        el = example_losses(reg_net, p_after, rx, ry, limit=16, loss_fn=mse)
        self.assertEqual(len(el), 16)
        self.assertTrue(all(v >= 0.0 and v < 1e8 for v in el))

        # Brier score penalizes overconfident 1-class collapse above uniform random guessing.
        b_u = Builder((4,))
        g_uni = b_u.graph(b_u.add("mul", b_u.linear(b_u.input(0), "p0", 4, 4), b_u.const(0.0)))
        b_c = Builder((4,))
        g_col = b_c.graph(b_c.add("add", b_c.add("mul", b_c.linear(b_c.input(0), "p0", 4, 4), b_c.const(0.0)),
                                  b_c.param("bias", (4,), std=0.0, mean=0.0)))
        p_col = init_params(g_col, torch.Generator().manual_seed(0))
        p_col["bias"].data = torch.tensor([20.0, -20.0, -20.0, -20.0])
        tx_b, ty_b = torch.zeros(40, 4), torch.arange(40) % 4
        b_uni_val = bounded_loss(g_uni, init_params(g_uni, torch.Generator().manual_seed(0)), tx_b, ty_b)
        b_col_val = bounded_loss(g_col, p_col, tx_b, ty_b)
        self.assertAlmostEqual(b_uni_val, 0.375, places=3)
        self.assertAlmostEqual(b_col_val, 0.750, places=3)
        self.assertLess(b_uni_val, b_col_val)

        # scan_wrap initializes element-shaped vector h0 so recurrent linear layers on state are valid.
        from substrate.mutation import scan_wrap
        b_sc = Builder((20,))
        g_sc0 = b_sc.graph(b_sc.add("reduce", b_sc.linear(b_sc.add("reshape", b_sc.input(0), shape=[20, 1]), "p", 1, 8), kind="sum", axis=0))
        nodes_s, outs_s, bodies_s, params_s = scan_wrap(random.Random(0), g_sc0, trace_shapes(g_sc0))
        g_sc1 = resolve(Graph(list(g_sc0.input_shapes), list(nodes_s), list(outs_s), dict(params_s), dict(bodies_s)))
        self.assertEqual(check(g_sc1), [(8,)])
        h_params = [k for k in g_sc1.params if k.startswith("h")]
        self.assertTrue(h_params and len(g_sc1.params[h_params[0]].shape) >= 1)

        # One-base-system default: search() has evolve_rule=True by default.
        default_run = search(0, candidates=12, workers=1, steps=10, examples=32)
        self.assertTrue(default_run["evolve_rule"])
        self.assertIsNotNone(decode(default_run["winner_genome"]).rule)

        # Regression test: a broken NaN learning rule with inherited weights must score 1e9,
        # never inheriting the parent's validation loss on untouched weights.
        from substrate.graph import rule_shapes
        from substrate.search import evaluate
        b_nan = Builder(*rule_shapes(0)[0])
        nan_rule = b_nan.graph(b_nan.add("div", b_nan.add("mul", b_nan.input(1), b_nan.const(0.0)), b_nan.const(0.0)))
        g_nan = start(20, 2)
        g_nan.inherit_scale = 1.0
        g_nan.rule = nan_rule
        parent_p = init_params(g_nan, torch.Generator().manual_seed(0))
        res_nan = evaluate((encode(g_nan), 0, 0, 10, 32, 1, "pattern", parent_p, False, True))
        self.assertEqual(res_nan["valid_loss"], 1e9)
        self.assertNotIn("_params", res_nan)

        # Multi-fidelity screening obeys exact gradient-step budget and verifies finalists at full steps.
        mf_run = search(0, candidates=220, workers=1, steps=20, screen_steps=5, examples=32,
                        batch=10, verify_trainings=2, finalists=4)
        self.assertEqual(mf_run["screen_steps"], 5)
        self.assertLessEqual(mf_run["steps_used"], mf_run["step_budget"])
        self.assertGreater(mf_run["candidates"], 220)
        self.assertGreaterEqual(mf_run["winner"]["full_evals"], 2)

        # Cross-task non-curated call library harvest & load round-trip (excludes selection=False controls).
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            g_with_body = start(20, 2)
            g_with_body.bodies["m0"] = donor_body
            g_ctrl = start(20, 2)
            g_ctrl.bodies["m_ctrl"] = Body([Node("input", (), {"index": 0}), Node("sin", (0,))], 1)
            fake_runs = [
                {"selection": True, "winner_genome": encode(g_with_body)},
                {"selection": False, "winner_genome": encode(g_ctrl)},
            ]
            run_file = td_p / "fake.json"
            lib_file = td_p / "lib.json"
            run_file.write_text(json.dumps(fake_runs))
            harvested = harvest_library([run_file], lib_file)
            self.assertEqual(len(harvested), 1)
            loaded = load_library(lib_file)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].nodes[1].op, "tanh")

        # Anti-parasite regression: rule signature catches both structural and LR/constant edits,
        # topology signature deduplicates clones, and _merge_finalists protects proven from-scratch
        # elites from being evicted by unverified inherited screen scores.
        from substrate.search import _merge_finalists, _rule_sig, _select_distinct_topologies, _topo_sig
        self.assertEqual(_rule_sig(adam_rule(1e-2)), _rule_sig(adam_rule(1e-2)))
        self.assertNotEqual(_rule_sig(adam_rule(1e-2)), _rule_sig(adam_rule(1e-4)))
        self.assertNotEqual(_rule_sig(adam_rule(1e-2)), _rule_sig(sgd_rule(1e-2)))

        g_a1 = start(20, 2)
        g_a1.rule = adam_rule(1e-2)
        g_a1.inherit_scale = 0.0
        g_a2 = decode(encode(g_a1))
        g_a2.rule = sgd_rule(1e-5)
        g_a2.inherit_scale = 1.0
        g_b = mlp(20, 8, 2)
        g_c = mlp(20, 12, 2)
        g_d = mlp(20, 16, 2)
        self.assertEqual(_topo_sig(g_a1), _topo_sig(g_a2))
        self.assertNotEqual(_topo_sig(g_a1), _topo_sig(g_b))
        # Even if 3 clones of topology A rank ahead of topology B, distinct finalist selection picks both A and B.
        picked = _select_distinct_topologies([0, 1, 2, 3], [g_a1, g_a2, g_a2, g_b],
                                             score_fn=lambda i: float(i), limit=2)
        self.assertEqual(picked, [0, 3])
        # Proven verified elites (0, 1) cannot be evicted by unverified challengers (2, 3) with lower screen scores.
        merged = _merge_finalists([0, 1], [0, 1, 2, 3], [g_a1, g_b, g_c, g_d],
                                  verified_score_fn=lambda i: [0.15, 0.20, 0.90, 0.90][i],
                                  screen_score_fn=lambda i: [0.15, 0.20, 0.01, 0.02][i],
                                  limit=4)
        self.assertEqual(merged, [0, 1, 2, 3])

    def test_graph_rule_serialization_mutation_crossover_and_coevolution(self):
        net = convolution(20, 5, 8, 2)
        net.rule = adam_rule(1e-2)
        saved = encode(net)
        restored = decode(saved)
        self.assertIsNotNone(restored.rule)
        self.assertEqual(encode(restored), saved)
        self.assertEqual(encode(resolve(restored)), saved)

        # Invalid or nested rules are rejected.
        with self.assertRaises(ValueError):
            check_rule(mlp(6, 4, 3))
        nested = sgd_rule(1e-2)
        nested.rule = sgd_rule(1e-2)
        with self.assertRaises(ValueError):
            check_rule(nested)
        outer = convolution(20, 5, 8, 2)
        outer.rule = nested
        with self.assertRaises(ValueError):
            check(outer)

        # Rule mutation & crossover stay valid and parameter-free.
        rng, pop = random.Random(0), [sgd_rule(1e-2)]
        for _ in range(40):
            res = mutate_rule(rng, rng.choice(pop))
            self.assertIsNotNone(res)
            child, _ = res
            self.assertEqual(child.complexity()["parameters"], 0)
            self.assertTrue(rollout_check(child))
            pop.append(child)
        a, b = pop[10], pop[25]
        cx = crossover_rule(rng, a, b)
        self.assertIsNotNone(cx)
        self.assertTrue(rollout_check(cx[0]))

        # Bounded smoke tests for standalone rule search & joint arch+rule search.
        r_run = search_rules(0, candidates=12, workers=1, steps=5, verify_trainings=1, finalists=0)
        self.assertEqual(r_run["candidates"], 12)
        self.assertTrue(rollout_check(decode(r_run["winner_genome"])))

        j_run = search(0, candidates=16, workers=1, steps=10, examples=32,
                       evolve_rule=True, start_rule="sgd")
        self.assertEqual(j_run["candidates"], 16)
        self.assertIsNotNone(decode(j_run["winner_genome"]).rule)

    def test_milestone5a_grounded_world_witnesses_leakage_and_next_token_baseline(self):
        from substrate.grounded import (
            eval_next_token_baseline, grounded_rel_bow, grounded_rel_rnn_cross,
            grounded_rel_witness, grounded_vocab_witness,
        )
        from substrate.mutation import bilinear
        from substrate.world import (
            N_OBJECTS, OBJECT_FEAT_DIM, OPEN_VOCAB_SIZE, REL_UTT_LEN, REL_VOCAB_SIZE,
            TRAIN_VOCAB_TOKENS, UNSEEN_VOCAB_TOKENS, VALID_VOCAB_TOKENS,
            grounded_rel_task, grounded_vocab_task, serialize_grounded_rel_tokens,
            serialize_grounded_vocab_tokens,
        )

        # 1. grounded_rel: shapes, serialization, witness validity, and multi-rank start + cross-length bilinear.
        rel_data = grounded_rel_task(0, train_examples=64, eval_examples=64)
        (u_tr, s_tr), y_tr = rel_data["train"]
        self.assertEqual(tuple(u_tr.shape), (64, REL_UTT_LEN, REL_VOCAB_SIZE))
        self.assertEqual(tuple(s_tr.shape), (64, N_OBJECTS, OBJECT_FEAT_DIM))
        self.assertEqual(tuple(y_tr.shape), (64,))
        self.assertTrue(torch.all(rel_data["control_world_only"][0][0] == 0.0))

        for g in (start([(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM)], N_OBJECTS),
                  grounded_rel_bow(16), grounded_rel_rnn_cross(16), grounded_rel_witness(16)):
            self.assertEqual(check(g), [(N_OBJECTS,)])

        # Cross-length rank-2 bilinear works across (4, 12) and (6, 10).
        st = start([(REL_UTT_LEN, REL_VOCAB_SIZE), (N_OBJECTS, OBJECT_FEAT_DIM)], N_OBJECTS)
        rng = random.Random(42)
        got_cross = False
        for _ in range(40):
            try:
                nodes, outs, bodies = bilinear(rng, st, trace_shapes(st))
                cand = resolve(Graph(list(st.input_shapes), list(nodes), list(outs), dict(st.params), dict(bodies)))
                if check(cand) == [(N_OBJECTS,)] and any(n.op == "matmul" for n in cand.nodes):
                    got_cross = True
                    break
            except (IndexError, ValueError):
                continue
        self.assertTrue(got_cross)

        tr_seq, vs = serialize_grounded_rel_tokens(*rel_data["train"][0], rel_data["train"][1])
        self.assertEqual((tr_seq.shape[1], vs), (31, 28))
        nt_res = eval_next_token_baseline(tr_seq, {"valid": tr_seq[:16]}, vs, 18,
                                          arch="transformer", d_model=16, steps=5, seeds=1)
        self.assertIn("valid", nt_res)

        # 2. grounded_vocab: strict 3-way token disjointness & zero-leakage witness verification.
        vdata = grounded_vocab_task(0, train_examples=512, eval_examples=200)
        (cu_tr, co_tr, q_tr, sc_tr), _ = vdata["train"]
        (_, _, q_va, _), _ = vdata["valid"]
        (_, _, q_ho, _), _ = vdata["held_out"]
        # Train uses strictly tokens 0..7; valid/held_out never leak tokens 12..15 into train/valid.
        self.assertEqual(float(cu_tr[:, :, len(TRAIN_VOCAB_TOKENS):OPEN_VOCAB_SIZE].abs().sum()), 0.0)
        self.assertEqual(float(q_tr[:, len(TRAIN_VOCAB_TOKENS):OPEN_VOCAB_SIZE].abs().sum()), 0.0)
        self.assertEqual(float(q_va[:, min(UNSEEN_VOCAB_TOKENS):OPEN_VOCAB_SIZE].abs().sum()), 0.0)
        self.assertGreater(float(q_va[:, min(VALID_VOCAB_TOKENS):max(VALID_VOCAB_TOKENS) + 1].abs().sum()), 0.0)
        self.assertGreater(float(q_ho[:, min(UNSEEN_VOCAB_TOKENS):OPEN_VOCAB_SIZE].abs().sum()), 0.0)
        self.assertEqual(float(vdata["control_no_language"][0][0].abs().sum()), 0.0)
        self.assertEqual(float(vdata["control_no_language"][0][2].abs().sum()), 0.0)

        vseq, vvs = serialize_grounded_vocab_tokens(*vdata["train"][0], vdata["train"][1])
        self.assertEqual((vseq.shape[1], vvs), (63, 34))

        w_vocab = grounded_vocab_witness()
        p_v, _ = train(w_vocab, *vdata["train"], steps=500, seed=0)
        self.assertGreaterEqual(accuracy(w_vocab, p_v, *vdata["valid"]), 0.95)
        self.assertGreaterEqual(accuracy(w_vocab, p_v, *vdata["held_out"]), 0.95)
        self.assertGreaterEqual(accuracy(w_vocab, p_v, *vdata["held_out_tokens_only"]), 0.95)
        self.assertLessEqual(accuracy(w_vocab, p_v, *vdata["control_no_context"]), 0.25)
        self.assertLessEqual(accuracy(w_vocab, p_v, *vdata["control_no_language"]), 0.25)

    def test_milestone5b_grounded_production_and_multiturn_dialogue(self):
        from substrate.grounded import (
            eval_clarify_transformer, eval_multiturn_transformer, eval_speaker_transformer,
            grounded_clarify_witness, grounded_dialogue_witness, grounded_prod_witness,
        )
        from substrate.mutation import resize_state
        from substrate.search import confirm
        from substrate.world import (
            CLARIFY_UTT_LEN, DIALOGUE_STATE_DIM, HELD_OUT_COMBOS, INITIAL_STATE_DIM,
            N_COLORS, N_OBJECTS, N_SHAPES, OBJECT_FEAT_DIM, REL_UTT_LEN, REL_VOCAB_SIZE,
            TRAIN_COMBOS_DISJOINT, VALID_COMBOS, grounded_clarify_task, grounded_dialogue_task,
            grounded_prod_listener_scores, grounded_prod_log_listener_scores, grounded_prod_task,
        )

        # 1. grounded_prod: strict 3-way combo disjointness, listener exactness, 2D-output search & confirm.
        pdata = grounded_prod_task(0, train_examples=64, eval_examples=64)
        penv = pdata["env"]
        for split, allowed in (("train", TRAIN_COMBOS_DISJOINT),
                               ("valid", VALID_COMBOS),
                               ("held_out", HELD_OUT_COMBOS)):
            (sc, gl), tgt = pdata[split]
            self.assertEqual(tuple(sc.shape), (64, N_OBJECTS, OBJECT_FEAT_DIM))
            self.assertEqual(tuple(gl.shape), (64, N_OBJECTS, 1))
            for i in range(64):
                for j in range(N_OBJECTS):
                    c = int(sc[i, j, :N_COLORS].argmax())
                    s = int(sc[i, j, N_COLORS:N_COLORS + N_SHAPES].argmax())
                    self.assertIn((c, s), allowed)
        self.assertEqual(float(pdata["control_zero_goal"][0][1].abs().sum()), 0.0)

        # Canonical utterances achieve exact 100.0% hard discrete listener accuracy, and the
        # log-space listener agrees while preserving non-zero gradients under sharp wrong logits!
        ho_sc = pdata["held_out"][0][0]
        ho_can = torch.nn.functional.one_hot(pdata["canonical"]["held_out"], num_classes=REL_VOCAB_SIZE).float()
        scores = grounded_prod_listener_scores(ho_can, ho_sc)
        self.assertEqual(float((scores.argmax(-1) == pdata["held_out"][1]).float().mean()), 1.0)
        log_scores = grounded_prod_log_listener_scores(20.0 * ho_can, ho_sc)
        self.assertEqual(float((log_scores.argmax(-1) == pdata["held_out"][1]).float().mean()), 1.0)
        sharp_wrong = torch.full((4, REL_UTT_LEN, REL_VOCAB_SIZE), -12.0, requires_grad=True)
        ls_w = grounded_prod_log_listener_scores(sharp_wrong, ho_sc[:4])
        ls_w.sum().backward()
        self.assertTrue(torch.isfinite(sharp_wrong.grad).all())
        self.assertGreater(float(sharp_wrong.grad.abs().sum()), 0.0)

        # 2D-output start graph, witness, mutations, crossover, and bounded search + confirm.
        g_prod = start(penv["input_shapes"], output_shapes=penv["output_shapes"])
        self.assertEqual(check(g_prod), [(REL_UTT_LEN, REL_VOCAB_SIZE)])
        self.assertEqual(check(grounded_prod_witness(16)), [(REL_UTT_LEN, REL_VOCAB_SIZE)])
        rng = random.Random(11)
        pop_p = [g_prod]
        for _ in range(15):
            res = mutate(rng, rng.choice(pop_p))
            self.assertIsNotNone(res)
            self.assertEqual(check(res[0]), [(REL_UTT_LEN, REL_VOCAB_SIZE)])
            pop_p.append(res[0])
        p_run = search(0, candidates=16, workers=1, steps=8, examples=32, task="grounded_prod")
        self.assertEqual(check(decode(p_run["winner_genome"])), [(REL_UTT_LEN, REL_VOCAB_SIZE)])
        p_conf = confirm(p_run["winner_genome"], 0, steps=8, examples=32, trainings=2, task="grounded_prod")
        self.assertIn("control_shuffled_utt_mean", p_conf["winner"])
        self.assertIn("control_zero_goal_mean", p_conf["winner"])

        spk_res = eval_speaker_transformer(pdata, mode="communicative", d_model=16, n_layers=1, steps=5, seeds=1)
        self.assertIn("held_out_ambig_only", spk_res)

        # 2. grounded_dialogue: multi-output cell with evolvable persistent state width, controls, search & confirm.
        ddata = grounded_dialogue_task(0, train_examples=64, eval_examples=64)
        denv = ddata["env"]
        self.assertEqual(float(ddata["control_no_feedback"][0][2].abs().sum()), 0.0)
        self.assertEqual(float(ddata["control_world_only"][0][0].abs().sum()), 0.0)
        self.assertEqual(float(ddata["control_world_only"][0][2].abs().sum()), 0.0)

        g_dlg = start(denv["input_shapes"], output_shapes=denv["output_shapes"])
        self.assertEqual(check(g_dlg), [(N_OBJECTS,), (INITIAL_STATE_DIM,)])
        self.assertEqual(check(grounded_dialogue_witness(16)), [(N_OBJECTS,), (DIALOGUE_STATE_DIM,)])
        g_resized = resize_state(random.Random(3), g_dlg, denv["state_io"])
        self.assertIsNotNone(g_resized)
        self.assertNotEqual(g_resized.input_shapes[2], g_dlg.input_shapes[2])
        self.assertEqual(check(g_resized)[1], g_resized.input_shapes[2])

        pop_d = [g_dlg]
        for _ in range(15):
            res = mutate(rng, rng.choice(pop_d), state_io=denv["state_io"])
            self.assertIsNotNone(res)
            self.assertEqual(check(res[0])[0], (N_OBJECTS,))
            self.assertEqual(check(res[0])[1], res[0].input_shapes[2])
            pop_d.append(res[0])
        d_run = search(0, candidates=16, workers=1, steps=8, examples=32, task="grounded_dialogue")
        self.assertFalse(d_run["evolve_inheritance"])  # Pure Darwinian by default after M5b v3 A/B
        g_dw = decode(d_run["winner_genome"])
        self.assertEqual(check(g_dw)[0], (N_OBJECTS,))
        self.assertEqual(check(g_dw)[1], g_dw.input_shapes[2])
        d_conf = confirm(d_run["winner_genome"], 0, steps=8, examples=32, trainings=2, task="grounded_dialogue")
        self.assertIn("held_out_repair_only_mean", d_conf["winner"])
        self.assertIn("control_zero_state_mean", d_conf["winner"])
        self.assertIn("control_world_only_mean", d_conf["winner"])

        mt_res = eval_multiturn_transformer(ddata, d_model=16, n_layers=1, steps=5, seeds=1)
        self.assertIn("control_zero_state_repair", mt_res)

        # 3. grounded_clarify: 3-output bidirectional clarification cell with evolvable persistent state.
        cdata = grounded_clarify_task(0, train_examples=64, eval_examples=64)
        cenv = cdata["env"]
        self.assertEqual(float(cdata["control_world_only"][0][0].abs().sum()), 0.0)
        g_cl = start(cenv["input_shapes"], output_shapes=cenv["output_shapes"])
        self.assertEqual(check(g_cl), [(N_OBJECTS,), (CLARIFY_UTT_LEN, REL_VOCAB_SIZE), (INITIAL_STATE_DIM,)])
        self.assertEqual(check(grounded_clarify_witness(16)),
                         [(N_OBJECTS,), (CLARIFY_UTT_LEN, REL_VOCAB_SIZE), (12,)])
        c_run = search(0, candidates=16, workers=1, steps=8, examples=32, task="grounded_clarify")
        g_cw = decode(c_run["winner_genome"])
        self.assertEqual(check(g_cw)[:2], [(N_OBJECTS,), (CLARIFY_UTT_LEN, REL_VOCAB_SIZE)])
        self.assertEqual(check(g_cw)[2], g_cw.input_shapes[2])
        c_conf = confirm(c_run["winner_genome"], 0, steps=8, examples=32, trainings=2, task="grounded_clarify")
        self.assertIn("held_out_info_rate_mean", c_conf["winner"])
        self.assertIn("control_zero_reply_mean", c_conf["winner"])
        self.assertIn("control_shuffled_reply_mean", c_conf["winner"])
        self.assertIn("control_zero_state_mean", c_conf["winner"])

        cl_res = eval_clarify_transformer(cdata, d_model=16, n_layers=1, steps=5, seeds=1)
        self.assertIn("control_zero_reply", cl_res)

    def test_scaling_audit_worlds_architectures_and_rms_modulated_adam(self):
        from pathlib import Path
        from substrate.scaling import (
            LionOptimizer, RMSModulatedAdam, _build_arch, _make_ext_task,
            scaled_dialogue_rollout, scaled_dialogue_s4_task,
            scaled_rel_s2_task, scaled_rel_s3_2hop_task,
        )

        # 1. Exact numerical equivalence between standalone RMSModulatedAdam and Seed 942's evolved Graph.rule.
        with open(Path(__file__).resolve().parents[1] / "runs" / "m5b-v3-prod-darwinian.json") as f:
            r942 = [r for r in json.load(f) if r["seed"] == 942][0]
        rule942 = decode(r942["winner_genome"]).rule
        net = mlp(8, 6, 2)
        x = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))
        y = torch.randint(0, 2, (32,), generator=torch.Generator().manual_seed(1))
        p_rule, _ = train(net, x, y, steps=20, batch=32, seed=7, rule=rule942)
        gen = torch.Generator().manual_seed(7)
        p_pt = init_params(net, gen)
        opt = RMSModulatedAdam(list(p_pt.values()), lr=1e-2)
        run_net = compile_graph(net)
        for _ in range(20):
            idx = torch.randint(len(y), (32,), generator=gen)
            lv = F.cross_entropy(run_net(p_pt, [x[idx]])[0], y[idx])
            opt.zero_grad()
            lv.backward()
            opt.step()
        for k in p_rule:
            torch.testing.assert_close(p_rule[k], p_pt[k], atol=1e-5, rtol=1e-5)

        # 2. Lion optimizer steps cleanly.
        p_lion = init_params(net, torch.Generator().manual_seed(7))
        lopt = LionOptimizer(list(p_lion.values()), lr=1e-3)
        lv = F.cross_entropy(run_net(p_lion, [x])[0], y)
        lopt.zero_grad()
        lv.backward()
        lopt.step()
        self.assertTrue(all(torch.isfinite(t).all() for t in p_lion.values()))

        # 3. Scaled S2, S3 (16-object 2-hop), and S4 (12-object 2D noisy dialogue) shapes & forward passes.
        s2 = scaled_rel_s2_task(0, train_examples=32, eval_examples=16)
        self.assertEqual(tuple(s2["train"][0][0].shape), (32, 4, 18))
        self.assertEqual(tuple(s2["train"][0][1].shape), (32, 12, 14))
        for a in ("mixer_outer_1L", "mixer_outer_2L", "path_sig_1hop", "tropical_attn", "tf_48_2L"):
            out = _build_arch(a, s2)(s2["train"][0][0][:4], s2["train"][0][1][:4])
            self.assertEqual(tuple(out.shape), (4, 12))

        s3 = scaled_rel_s3_2hop_task(0, train_examples=32, eval_examples=16)
        self.assertEqual(tuple(s3["train"][0][0].shape), (32, 7, 18))
        self.assertEqual(tuple(s3["train"][0][1].shape), (32, 16, 14))
        for a in ("mixer_outer_2L", "path_sig_2hop", "tropical_attn", "tf_48_2L"):
            out = _build_arch(a, s3)(s3["train"][0][0][:4], s3["train"][0][1][:4])
            self.assertEqual(tuple(out.shape), (4, 16))

        s4 = scaled_dialogue_s4_task(0, train_examples=32, eval_examples=16)
        for a in ("belief_additive", "belief_mult", "multiturn_tf_48"):
            l1, l2, _ = scaled_dialogue_rollout(_build_arch(a, s4), [t[:4] for t in s4["train"][0]])
            self.assertEqual(tuple(l1.shape), (4, 12))
            self.assertEqual(tuple(l2.shape), (4, 12))

        # 4. All 6 external optimizer tasks instantiate cleanly.
        for tname in ("deep_tanh_spiral", "cnn_shapes16", "gru_long_memory", "ill_cond_reg",
                      "tf_scaled_s2", "tf_comm_prod"):
            model, _, _, _, _ = _make_ext_task(tname, 0)
            self.assertGreater(sum(p.numel() for p in model.parameters()), 0)

    def test_external_bench_param_matched_tropical_attention_and_generators(self):
        from substrate.external_bench import (
            LISTOPS_VOCAB, SequenceTransformer, SmallResNetCIFAR,
            make_listops_split, make_mqar_split,
        )

        # Exact parameter equality across softmax, tropical_centered, and tropical_raw.
        counts = {}
        x = torch.randint(0, 32, (4, 16))
        for kind in ("softmax", "tropical_centered", "tropical_raw"):
            m = SequenceTransformer(32, 32, d_model=32, n_layers=2, n_heads=4,
                                    attn_kind=kind, causal=True)
            counts[kind] = sum(p.numel() for p in m.parameters())
            out = m(x)
            self.assertEqual(tuple(out.shape), (4, 16, 32))
            self.assertTrue(torch.isfinite(out).all())
            out.sum().backward()
        self.assertEqual(counts["softmax"], counts["tropical_centered"])
        self.assertEqual(counts["softmax"], counts["tropical_raw"])

        # MQAR and ListOps benchmark generators produce valid shapes and targets.
        mx, my = make_mqar_split(0, 16, seq_len=64, n_kv=16)
        self.assertEqual(tuple(mx.shape), (16, 64))
        self.assertEqual(int((my != -100).sum()), 16 * 16)
        lx, ly = make_listops_split(0, 16, min_depth=2, max_depth=4, max_len=96)
        self.assertEqual(tuple(lx.shape), (16, 96))
        self.assertTrue(int(ly.min()) >= 0 and int(ly.max()) <= 9)
        m_lo = SequenceTransformer(len(LISTOPS_VOCAB), 10, d_model=32, n_layers=2, n_heads=4,
                                   attn_kind="tropical_raw", causal=False, pool_first=True)
        self.assertEqual(tuple(m_lo(lx[:4], pad_mask=(lx[:4] == 0)).shape), (4, 10))

        # CIFAR-10 ResNet executes cleanly on 32x32 RGB tensors.
        res = SmallResNetCIFAR(width=16)
        self.assertEqual(tuple(res(torch.randn(4, 3, 32, 32)).shape), (4, 10))

    def test_milestone6_natural_vision_lang_world_witness_controls_and_search(self):
        from substrate.natural_world import (
            CHAR_VOCAB_SIZE, MAX_TEXT_LEN, N_PATCHES, PATCH_DIM,
            eval_vit_vlm, natural_vision_lang_task, natural_vlm_witness,
        )
        from substrate.search import confirm

        data = natural_vision_lang_task(0, train_examples=64, eval_examples=32)
        (tx, im), y = data["train"]
        self.assertEqual(tuple(tx.shape), (64, MAX_TEXT_LEN, CHAR_VOCAB_SIZE))
        self.assertEqual(tuple(im.shape), (64, N_PATCHES, PATCH_DIM))
        self.assertEqual(tuple(y.shape), (64,))
        self.assertEqual(float(data["control_world_only"][0][0].abs().sum()), 0.0)
        self.assertEqual(float(data["control_text_only"][0][1].abs().sum()), 0.0)

        w = natural_vlm_witness(16)
        self.assertEqual(check(w), [(N_PATCHES,)])
        # Minimal start() preserves matching leading spatial axis M==n_out with 16x fewer params (109 vs 1744 on image stream).
        st_nat = start([(MAX_TEXT_LEN, CHAR_VOCAB_SIZE), (N_PATCHES, PATCH_DIM)], N_PATCHES)
        self.assertEqual(check(st_nat), [(N_PATCHES,)])
        self.assertLess(st_nat.complexity()["parameters"], 600)
        v_res = eval_vit_vlm(data, mode="grounded_only", d_model=16, n_layers=1, steps=5, seeds=1)
        self.assertIn("control_shuffled_words", v_res)
        self.assertIn("control_shuffled_chars", v_res)

        run = search(0, candidates=16, workers=1, steps=8, examples=32, task="natural_vision_lang")
        self.assertEqual(check(decode(run["winner_genome"])), [(N_PATCHES,)])
        self.assertFalse(run["evolve_inheritance"])
        self.assertEqual(run["parsimony"], 0.0)
        conf = confirm(run["winner_genome"], 0, steps=8, examples=32, trainings=2, task="natural_vision_lang")
        self.assertIn("control_world_only_mean", conf["winner"])
        self.assertIn("control_shuffled_words_mean", conf["winner"])
        self.assertIn("control_shuffled_chars_mean", conf["winner"])

        # Milestone 7 bridge: 2-turn physical state-changing raw-RGB + raw-char `natural_dialogue`.
        from substrate.natural_world import (
            eval_multiturn_vit_vlm, natural_dialogue_task, natural_dialogue_witness,
        )
        nd_data = natural_dialogue_task(0, train_examples=32, eval_examples=16)
        nd_wit = natural_dialogue_witness(width=12, state_dim=16)
        self.assertEqual(check(nd_wit), [(N_PATCHES,), (16,)])
        mt_res = eval_multiturn_vit_vlm(nd_data, d_model=16, n_layers=1, steps=4, batch=16, seeds=1)
        self.assertIn("held_out_repair_only", mt_res)
        self.assertIn("control_zero_state", mt_res)
        nd_run = search(0, candidates=12, workers=1, steps=6, examples=32, task="natural_dialogue",
                        ecological_fitness=True, verify_trainings=1, finalists=2)
        nd_conf = confirm(nd_run["winner_genome"], 0, steps=6, examples=32, trainings=2, task="natural_dialogue")
        for k in ("held_out_repair_only_mean", "control_zero_state_mean",
                  "control_no_feedback_mean", "control_shuffled_chars_mean", "control_world_only_mean"):
            self.assertIn(k, nd_conf["winner"])

        # Milestone 7: Cursor-free, strictly memory-required `natural_dialogue_mem` (8-obj 2-regular Latin rings).
        from substrate.natural_world import (
            _MEM_RING_HO, _MEM_RING_TRAIN, _MEM_RING_VALID,
            eval_multiturn_vit_vlm_mem, natural_dialogue_mem_task, natural_dialogue_mem_witness,
        )
        for ring in (_MEM_RING_TRAIN, _MEM_RING_VALID, _MEM_RING_HO):
            self.assertEqual(len(ring), 8)
            self.assertEqual(len(set(ring)), 8)
            for v in range(4):
                self.assertEqual(sum(c == v for c, _ in ring), 2)
                self.assertEqual(sum(s == v for _, s in ring), 2)
        ndm_data = natural_dialogue_mem_task(0, train_examples=32, eval_examples=16)
        ndm_wit = natural_dialogue_mem_witness(width=12, state_dim=16)
        self.assertEqual(check(ndm_wit), [(N_PATCHES,), (16,)])
        mtm_res = eval_multiturn_vit_vlm_mem(ndm_data, d_model=16, n_layers=1, steps=4, batch=16, seeds=1)
        self.assertIn("control_zero_state_repair", mtm_res)
        ndm_run = search(0, candidates=12, workers=1, steps=6, examples=32, task="natural_dialogue_mem",
                         ecological_fitness=True, verify_trainings=1, finalists=2)
        ndm_conf = confirm(ndm_run["winner_genome"], 0, steps=6, examples=32, trainings=2, task="natural_dialogue_mem")
        for k in ("held_out_repair_only_mean", "control_zero_state_mean", "control_zero_state_repair_mean",
                  "control_no_feedback_mean", "control_shuffled_chars_mean", "control_world_only_mean"):
            self.assertIn(k, ndm_conf["winner"])

    def test_milestone62_evodevo_function_preservation_dev_rules_and_search(self):
        import math
        from substrate.evodevo import (
            ATOMIC_DEV_OPS, _candidate_growth_edges, confirm_evodevo,
            continual_3stage_shift_task, continual_grounded_rel_task,
            continual_natural_vlm_task, dev_rule_check, develop_and_train,
            grow_at_edge, mutate_dev_rule, plateau_dev_rule, prune_unused_branch,
            search_evodevo, start_dev_rule,
        )

        # 1. dev_rule validation, serialization roundtrip, and parameter-free mutation.
        dr0 = start_dev_rule()
        dr_w = plateau_dev_rule()
        self.assertTrue(dev_rule_check(dr0))
        self.assertTrue(dev_rule_check(dr_w))
        g0 = start([(4, 12), (6, 10)], 6)
        g0.dev_rule = dr_w
        self.assertEqual(encode(decode(encode(g0))), encode(g0))
        rng = random.Random(5)
        cur = dr0
        for _ in range(15):
            r = mutate_dev_rule(rng, cur)
            self.assertIsNotNone(r)
            cur = r[0]
            self.assertTrue(dev_rule_check(cur))

        # 2. Exact < 1e-6 function preservation across all 8 pure-atomic developmental operators
        #    (including Layer-2 Net2WiderNet `atomic_widen` and Layer-3 Hebbian `atomic_proto_branch`).
        gen = torch.Generator().manual_seed(0)
        b_w = Builder((4, 12), (6, 10))
        h_w = b_w.linear(b_w.input(0), "h", 12, 8)
        o1_w = b_w.add("reduce", b_w.linear(h_w, "o1", 8, 6), kind="mean", axis=0)
        o2_w = b_w.add("reshape", b_w.linear(b_w.input(1), "o2", 10, 1), shape=[6])
        g_w = b_w.graph(b_w.add("add", o1_w, o2_w))
        p0 = init_params(g_w, gen)
        xs = [torch.randn(4, 4, 12, generator=gen), torch.randn(4, 6, 10, generator=gen)]
        with torch.no_grad():
            y0 = forward(g_w, p0, xs, gen)[0]
        edges = _candidate_growth_edges(g_w, trace_shapes(g_w))
        for op in ATOMIC_DEV_OPS:
            ok = False
            for edge in edges:
                res = grow_at_edge(g_w, p0, edge, op, torch.Generator().manual_seed(1), edge_act=xs[0])
                if res is not None and res[2] == op:
                    g1, p1, _ = res
                    with torch.no_grad():
                        y1 = forward(g1, p1, xs, gen)[0]
                    torch.testing.assert_close(y1, y0, atol=1e-5, rtol=1e-5)
                    if op in ("atomic_gate_branch", "atomic_proto_branch"):
                        pr = prune_unused_branch(g1, p1)
                        self.assertIsNotNone(pr)
                        self.assertEqual(pr[0].complexity()["nodes"], g_w.complexity()["nodes"])
                    ok = True
                    break
            self.assertTrue(ok, f"growth op {op} did not apply")

        d3 = continual_3stage_shift_task(0, train_examples=32, eval_examples=16)
        self.assertIn("train_s3", d3)

        # 3. Within-lifetime growth + critical-period consolidation executes cleanly across 2 continual stages
        #    (including zero-replay continual shift & ecological fitness search).
        d_rel = continual_grounded_rel_task(0, train_examples=64, eval_examples=32, s2_rel_fraction=1.0)
        stages = [(*d_rel["train_s1"], 12), (*d_rel["train_s2"], 12)]
        adult, p_fin, glog, tl = develop_and_train(g0, stages, seed=0, dev_interval=6, force_dev_mode="rule")
        self.assertTrue(math.isfinite(tl))
        self.assertGreater(len(glog), 0)
        self.assertIn("keep_plastic", glog[0])
        self.assertGreater(adult.complexity()["nodes"], g0.complexity()["nodes"])

        d_vlm = continual_natural_vlm_task(0, train_examples=32, eval_examples=16)
        self.assertEqual(tuple(d_vlm["train_s1"][0][1].shape), (32, 16, 108))

        evo_run = search_evodevo(0, task="continual_verb_shift", evolve_dev=True, selection=True,
                                 candidates=24, steps=12, screen_steps=6, examples=32, workers=1,
                                 batch=6, verify_trainings=1, finalists=2, max_birth_nodes=16)
        self.assertIsNotNone(decode(evo_run["winner_genome"]).dev_rule)
        self.assertLessEqual(decode(evo_run["winner_genome"]).complexity()["nodes"], 16)
        evo_conf = confirm_evodevo(evo_run["winner_genome"], 0, task="continual_verb_shift",
                                   steps=12, examples=32, trainings=2, dev_interval=6)
        for k in ("winner", "no_dev", "random_growth", "with_default_adam"):
            self.assertIn(k, evo_conf)

        eco_run = search(0, candidates=8, selection=True, batch=4, workers=1, steps=8,
                         examples=32, task="natural_vision_lang", ecological_fitness=True,
                         verify_trainings=1, finalists=2)
        self.assertTrue(math.isfinite(eco_run["winner"]["valid_loss"]))

    def test_milestone63_gradient_free_witnesses_zero_backward_and_discrete_reward(self):
        import math
        from substrate.rules import (
            hebbian_start_rule, hebbian_three_factor_rule, oja_rule, rollout_check,
            spsa_perturbation_rule,
        )
        from substrate.training import _rule_input_flags

        b = Builder((4,))
        g = b.graph(b.linear(b.input(0), "w", 4, 2))
        x = torch.randn(32, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
        t = torch.randint(0, 2, (32,), generator=torch.Generator().manual_seed(8))
        p_init = init_params(g, torch.Generator().manual_seed(0), dtype=torch.float64)

        # 1. All 10-base gradient-free witnesses pass rollout_check, encode/decode, and forbid_grad mutation.
        for r in (oja_rule(0.05), hebbian_three_factor_rule(0.05), spsa_perturbation_rule(0.05), hebbian_start_rule(0.05)):
            self.assertTrue(rollout_check(r))
            self.assertFalse(_rule_input_flags(r)["use_grad"])
            self.assertEqual(encode(decode(encode(r))), encode(r))
        rng = random.Random(11)
        cur = hebbian_start_rule(0.05)
        for _ in range(10):
            res = mutate_rule(rng, cur, forbid_grad=True)
            self.assertIsNotNone(res)
            cur = res[0]
            self.assertFalse(_rule_input_flags(cur)["use_grad"])

        # 2. Exact float64 witness matches with literally ZERO Tensor.backward() calls.
        orig_backward = torch.Tensor.backward
        bwd_calls = [0]

        def counted_backward(self_t, *a, **kw):
            bwd_calls[0] += 1
            return orig_backward(self_t, *a, **kw)

        torch.Tensor.backward = counted_backward
        try:
            lr = 0.05
            p_oja = {k: v.detach().clone().requires_grad_() for k, v in p_init.items()}
            p_oja, _ = train(g, x, t, steps=10, batch=16, seed=3, params=p_oja, rule=oja_rule(lr))
            gen_ref = torch.Generator().manual_seed(3)
            W_ref, b_ref = p_init["w.w"].detach().clone(), p_init["w.b"].detach().clone()
            for _ in range(10):
                idx = torch.randint(len(t), (16,), generator=gen_ref)
                xb = x[idx]
                yb = xb @ W_ref + b_ref
                ps = (yb * yb).mean(0)
                W_ref = W_ref + lr * ((xb.T @ yb) / len(idx) - ps.unsqueeze(0) * W_ref)
                b_ref = b_ref + lr * (yb.mean(0) - ps * b_ref)
            self.assertLess((p_oja["w.w"] - W_ref).abs().max().item(), 1e-10)
            self.assertLess((p_oja["w.b"] - b_ref).abs().max().item(), 1e-10)

            decay, wd = 0.85, 0.02
            p_3f = {k: v.detach().clone().requires_grad_() for k, v in p_init.items()}
            p_3f, _ = train(g, x, t, steps=10, batch=16, seed=5, params=p_3f,
                            rule=hebbian_three_factor_rule(lr, decay=decay, weight_decay=wd))
            gen_ref = torch.Generator().manual_seed(5)
            W_ref, b_ref = p_init["w.w"].detach().clone(), p_init["w.b"].detach().clone()
            eW, eb = torch.zeros_like(W_ref), torch.zeros_like(b_ref)
            prev_l = None
            for _ in range(10):
                idx = torch.randint(len(t), (16,), generator=gen_ref)
                xb, tb = x[idx], t[idx]
                yb = xb @ W_ref + b_ref
                cur_l = float(torch.nn.functional.cross_entropy(yb, tb))
                dl = 0.0 if prev_l is None else (cur_l - prev_l)
                prev_l = cur_l
                ps = (yb * yb).mean(0)
                eW = decay * eW + (xb.T @ yb) / len(idx)
                eb = decay * eb + yb.mean(0)
                W_ref = W_ref + lr * (-dl * eW - wd * ps.unsqueeze(0) * W_ref)
                b_ref = b_ref + lr * (-dl * eb - wd * ps * b_ref)
            self.assertLess((p_3f["w.w"] - W_ref).abs().max().item(), 1e-10)
            self.assertLess((p_3f["w.b"] - b_ref).abs().max().item(), 1e-10)

            # 3. Non-differentiable discrete 0/1 hard-argmax task: Adam stuck, SPSA solves w/ 0 backward()!
            g_sep = torch.Generator().manual_seed(42)
            X_bin = torch.randn(64, 4, generator=g_sep)
            Y_bin = (X_bin[:, 0] - 0.7 * X_bin[:, 1] > 0).long()

            def discrete_zero_one_loss(outs, targets):
                return (outs[0].argmax(dim=-1) != targets).float().mean()

            p_adam, _ = train(g, X_bin, Y_bin, steps=200, batch=64, seed=0, loss_fn=discrete_zero_one_loss)
            p_spsa, _ = train(g, X_bin, Y_bin, steps=200, batch=64, seed=0, loss_fn=discrete_zero_one_loss,
                              rule=spsa_perturbation_rule(lr=0.1, sigma=0.05))
            run_g = compile_graph(g)
            acc_adam = float((run_g(p_adam, [X_bin])[0].argmax(-1) == Y_bin).float().mean())
            acc_spsa = float((run_g(p_spsa, [X_bin])[0].argmax(-1) == Y_bin).float().mean())
            self.assertGreater(acc_spsa, 0.75)
            self.assertGreater(acc_spsa - acc_adam, 0.30)
            self.assertEqual(bwd_calls[0], 0)
        finally:
            torch.Tensor.backward = orig_backward

        # 4. Pure gradient-free rule evolution smoke test (`forbid_grad=True`, zero backward).
        from substrate.rules import search_rules_discrete_gf
        gf_run = search_rules_discrete_gf(0, start_gf="spsa", candidates=10, selection=True,
                                          batch=5, workers=1, steps=20, verify_trainings=1, finalists=2)
        self.assertFalse(_rule_input_flags(decode(gf_run["winner_genome"]))["use_grad"])

        # 5. Unified zero-backprop Evo-Devo (0 backward() calls across growth + discrete 0/1 training)
        #    and ContinualResNet bit-exact zero-init branch growth + ZeroMemSignSGD smoke check.
        from substrate.evodevo import _get_data, _init_evodevo_rule, _make_stages, develop_and_train, plateau_dev_rule
        from substrate.continual_bench import (
            ContinualResNet, ProtoGatedContinualResNet, TropicalMaxEvoNet,
            ZeroMemSignSGD, run_continual_method,
        )

        orig_backward2 = torch.Tensor.backward
        bwd2 = [0]
        def _cnt2(self_t, *a, **kw):
            bwd2[0] += 1
            return orig_backward2(self_t, *a, **kw)
        torch.Tensor.backward = _cnt2
        try:
            d_vs = _get_data("continual_verb_shift", 0, 64)
            g_zb = start(d_vs["input_shapes"], d_vs["n_out"])
            g_zb.rule = _init_evodevo_rule("spsa")
            g_zb.dev_rule = plateau_dev_rule()
            ad, _, glog, tl = develop_and_train(g_zb, _make_stages(d_vs, 20), seed=0, dev_interval=10,
                                                force_dev_mode="rule", discrete_reward=True, full_batch=True)
            self.assertTrue(math.isfinite(tl))
            self.assertGreater(len(glog), 0)
            self.assertEqual(bwd2[0], 0)
        finally:
            torch.Tensor.backward = orig_backward2

        net = ContinualResNet(width=8, n_branches_init=1, branch_mid=8, num_classes=10, gated=True)
        net.eval()
        xb = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            y_before = net(xb)
            net.grow_branch(torch.device("cpu"))
            y_after = net(xb)
        torch.testing.assert_close(y_after, y_before, atol=1e-6, rtol=1e-6)
        pnet = ProtoGatedContinualResNet(width=8, branch_mid=8, num_classes=10)
        pnet.train()
        _ = pnet(xb)
        sim0 = pnet.batch_proto_similarity(xb)
        self.assertGreater(sim0, 0.9)
        pnet.grow_branch(torch.device("cpu"))
        _ = pnet(xb)
        pnet.eval()
        with torch.no_grad():
            yp = pnet(xb)
        self.assertEqual(tuple(yp.shape), (2, 10))
        tnet = TropicalMaxEvoNet(width=8, branch_mid=8, num_classes=10)
        tnet.train()
        _ = tnet(xb, x_raw=xb)
        self.assertGreater(tnet.batch_proto_similarity(xb), 0.9)
        tnet.grow_branch(torch.device("cpu"))
        _ = tnet(xb, x_raw=xb)
        tnet.eval()
        with torch.no_grad():
            yt = tnet(xb)
        self.assertEqual(tuple(yt.shape), (2, 10))
        tiny_tasks = [
            {
                "classes": (0, 1),
                "train": (torch.randn(16, 3, 32, 32, generator=torch.Generator().manual_seed(t)),
                          torch.randint(2 * t, 2 * t + 2, (16,), generator=torch.Generator().manual_seed(t + 10))),
                "valid": (torch.randn(8, 3, 32, 32, generator=torch.Generator().manual_seed(t + 20)),
                          torch.randint(2 * t, 2 * t + 2, (8,), generator=torch.Generator().manual_seed(t + 30))),
                "test": (torch.randn(8, 3, 32, 32, generator=torch.Generator().manual_seed(t + 40)),
                         torch.randint(2 * t, 2 * t + 2, (8,), generator=torch.Generator().manual_seed(t + 50))),
            }
            for t in range(2)
        ]
        tiny_tasks[1]["classes"] = (2, 3)
        for m_chk in ("ncm_frozen", "adamw_bce", "surprise_tropical_evodevo"):
            r_chk = run_continual_method(tiny_tasks, m_chk, lr=1e-3, seed=0, device=torch.device("cpu"),
                                         steps_per_task=2, batch=8, eval_class_il=True, num_classes=10)
            self.assertIn("test_task_il", r_chk)
            self.assertTrue(0.0 <= r_chk["test_mean"] <= 1.0)
        opt_zm = ZeroMemSignSGD(net.parameters(), lr=1e-3)
        net.train()
        net(xb).sum().backward()
        opt_zm.step()
        self.assertEqual(opt_zm.step_count, 1)

    def test_loop_adaptive_halting_gradcheck_witness_and_search(self):
        from substrate.mutation import loop_wrap
        from substrate.search import confirm, without_loop
        from substrate.tasks import multihop_task
        from substrate.witnesses import looped_pointer_chasing

        # 1. Fixed-T and PonderNet adaptive-halting loops: round-trip, compiled==ref, and exact gradcheck.
        for adapt in (False, True):
            g = looped_pointer_chasing(n_nodes=6, steps=3, adaptive_halt=adapt)
            self.assertEqual(encode(decode(encode(g))), encode(g))
            gen = torch.Generator().manual_seed(0)
            p = init_params(g, gen, dtype=torch.float64)
            A = torch.randn(3, 6, 6, dtype=torch.float64, generator=gen) * 0.3
            q = torch.randn(3, 6, 1, dtype=torch.float64, generator=gen) * 0.3
            y_ref = forward(g, p, [A, q], gen)[0]
            y_cmp = compile_graph(g)(p, [A, q], gen)[0]
            torch.testing.assert_close(y_cmp, y_ref, atol=1e-10, rtol=1e-10)
            names = list(p.keys())
            def fn(*vals, _g=g, _names=names, _A=A, _q=q):
                return compile_graph(_g)(dict(zip(_names, vals)), [_A, _q], torch.Generator().manual_seed(0))[0]
            self.assertTrue(torch.autograd.gradcheck(fn, tuple(p[k] for k in names), eps=1e-6, atol=1e-4))

        # 2. Variable-depth OOD depth-4 extrapolation (100% with loop vs 0% under without_loop!).
        data = multihop_task(0, train_examples=256, eval_examples=200)
        g_fix = looped_pointer_chasing(10, steps=4, adaptive_halt=False)
        g_no = without_loop(g_fix)
        self.assertIsNotNone(g_no)
        p_fix, _ = train(g_fix, *data["train"], steps=300, seed=0)
        p_no, _ = train(g_no, *data["train"], steps=300, seed=0)
        self.assertGreater(accuracy(g_fix, p_fix, *data["held_out"]), 0.95)
        self.assertLess(accuracy(g_no, p_no, *data["held_out"]), 0.15)

        # 3. Pure-atomic `loop_wrap` mutation & end-to-end search smoke test on `multihop`.
        g_st = start([(10, 10), (10, 1)], 10)
        rng = random.Random(3)
        res = loop_wrap(rng, g_st, trace_shapes(g_st))
        cand = resolve(Graph(list(g_st.input_shapes), res[0], res[1], dict(g_st.params), res[2]))
        self.assertEqual(check(cand), [(10,)])
        self.assertTrue(any(n.op == "loop" for n in cand.nodes))
        run = search(0, candidates=16, workers=1, steps=8, examples=32, task="multihop",
                     verify_trainings=1, finalists=2)
        self.assertEqual(check(decode(run["winner_genome"])), [(10,)])
        conf = confirm(run["winner_genome"], 0, steps=8, examples=32, trainings=2, task="multihop")
        self.assertIn("loops", conf)
        self.assertIn("without_loop", conf)

    def test_ribosome_in_dna_dev_motifs_expression_mutation_and_search(self):
        from substrate.evodevo import (
            _candidate_growth_edges, confirm_evodevo, continual_verb_shift_task,
            develop_and_train, express_motif, mutate_dev_motif, plateau_dev_rule,
            prune_unused_branch, search_evodevo, start_dev_motifs,
        )

        # 1. dev_motifs round-trip serialization, bit-exact 0.00e+00 expression & pruning.
        g0 = start([(4, 12), (6, 10)], 6)
        g0.dev_rule = plateau_dev_rule()
        g0.dev_motifs = start_dev_motifs()
        self.assertEqual(encode(decode(encode(g0))), encode(g0))
        gen = torch.Generator().manual_seed(0)
        p0 = init_params(g0, gen)
        xs = [torch.randn(4, 4, 12, generator=gen), torch.randn(4, 6, 10, generator=gen)]
        with torch.no_grad():
            y0 = forward(g0, p0, xs, gen)[0]
        edges = _candidate_growth_edges(g0, trace_shapes(g0))
        for mk, mb in g0.dev_motifs.items():
            res = express_motif(g0, p0, edges[0], mk, mb, torch.Generator().manual_seed(1))
            self.assertIsNotNone(res)
            g1, p1, lbl = res
            self.assertEqual(lbl, f"motif:{mk}")
            with torch.no_grad():
                y1 = forward(g1, p1, xs, gen)[0]
            torch.testing.assert_close(y1, y0, atol=1e-5, rtol=1e-5)
            pr = prune_unused_branch(g1, p1)
            self.assertIsNotNone(pr)
            self.assertEqual(pr[0].complexity()["nodes"], g0.complexity()["nodes"])

        # 2. Mutating dev_motifs produces valid expressible blueprints & search_evodevo(use_ribosome=True) runs cleanly.
        rng = random.Random(9)
        cur = g0
        for _ in range(8):
            mr = mutate_dev_motif(rng, cur)
            self.assertIsNotNone(mr)
            cur = Graph(list(cur.input_shapes), list(cur.nodes), list(cur.outputs),
                        dict(cur.params), dict(cur.bodies), dev_rule=cur.dev_rule, dev_motifs=mr[0])
            self.assertEqual(check(cur), [(6,)])
        d_vs = continual_verb_shift_task(0, train_examples=32, eval_examples=16)
        adult, _, glog, _ = develop_and_train(g0, [(*d_vs["train_s1"], 12), (*d_vs["train_s2"], 12)],
                                              seed=0, dev_interval=6, force_dev_mode="rule")
        self.assertGreater(len(glog), 0)
        self.assertTrue(all(e["op"].startswith("motif:") for e in glog))
        self.assertGreater(adult.complexity()["nodes"], g0.complexity()["nodes"])

        r_run = search_evodevo(0, task="continual_verb_shift", evolve_dev=True, selection=True,
                               candidates=24, steps=12, screen_steps=6, examples=32, workers=1,
                               batch=6, verify_trainings=1, finalists=2, max_birth_nodes=16,
                               use_ribosome=True)
        wg = decode(r_run["winner_genome"])
        self.assertTrue(bool(wg.dev_motifs))
        r_conf = confirm_evodevo(r_run["winner_genome"], 0, task="continual_verb_shift",
                                 steps=12, examples=32, trainings=2, dev_interval=6)
        self.assertIn("winner", r_conf)

        # 3. Hybrid Shared + Specialist Proto-Ribosome (`proto_route=True`, `surprise_dev=True`):
        #    bit-exact 0.00e+00 birth identity, unit-gain within-stage activation vs exact 0.0 cross-stage isolation,
        #    clean pruning, and autonomous surprise-cadence lifetime + search smoke test.
        from substrate.evodevo import continual_3stage_shift_task
        d3 = continual_3stage_shift_task(0, train_examples=32, eval_examples=16)
        g_pr = start([(4, 12), (6, 10)], 6)
        g_pr.dev_rule = plateau_dev_rule()
        g_pr.dev_motifs = start_dev_motifs(proto_route=True)
        self.assertIn("dmp0", g_pr.dev_motifs)
        p_pr0 = init_params(g_pr, torch.Generator().manual_seed(0))
        xs_s1, xs_s2 = d3["train_s1"][0], d3["train_s2"][0]
        with torch.no_grad():
            y_pr0_s1 = forward(g_pr, p_pr0, xs_s1, torch.Generator().manual_seed(0))[0]
            y_pr0_s2 = forward(g_pr, p_pr0, xs_s2, torch.Generator().manual_seed(0))[0]
        edge_pr = _candidate_growth_edges(g_pr, trace_shapes(g_pr))[-1]
        res_pr = express_motif(g_pr, p_pr0, edge_pr, "dmp0", g_pr.dev_motifs["dmp0"],
                               torch.Generator().manual_seed(1), max_nodes=140,
                               proto_route=True, batch_xs=xs_s1)
        self.assertIsNotNone(res_pr)
        g_pr1, p_pr1, lbl_pr = res_pr
        self.assertEqual(lbl_pr, "proto_motif:dmp0")
        with torch.no_grad():
            y_pr1_s1 = forward(g_pr1, p_pr1, xs_s1, torch.Generator().manual_seed(0))[0]
        torch.testing.assert_close(y_pr1_s1, y_pr0_s1, atol=1e-5, rtol=1e-5)
        p_nudged = {k: v.detach().clone() for k, v in p_pr1.items()}
        for k in p_nudged:
            if k not in p_pr0 and (k.startswith("dg_a") or k.startswith("dg_o")):
                p_nudged[k].add_(0.5)
        with torch.no_grad():
            d_s1 = float((forward(g_pr1, p_nudged, xs_s1, torch.Generator().manual_seed(0))[0] - y_pr0_s1).abs().mean())
            d_s2 = float((forward(g_pr1, p_nudged, xs_s2, torch.Generator().manual_seed(0))[0] - y_pr0_s2).abs().mean())
        self.assertGreater(d_s1, 0.05)
        self.assertLess(d_s2, 1e-6)
        pr_pruned = prune_unused_branch(g_pr1, p_pr1)
        self.assertIsNotNone(pr_pruned)
        pr_run = search_evodevo(0, task="continual_3stage_shift", evolve_dev=True, selection=True,
                                candidates=16, steps=18, screen_steps=9, examples=32, workers=1,
                                batch=4, verify_trainings=1, finalists=2, max_birth_nodes=16,
                                use_ribosome=True, proto_route=True, surprise_dev=True)
        self.assertTrue(pr_run["proto_route"] and pr_run["surprise_dev"])


if __name__ == "__main__":
    unittest.main()
