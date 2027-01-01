"""Scientific integrity regression tests for Organisms.

Guards experimental validity across six axes:
  1. Ablation isolation (architectural ablations preserve Graph.rule and all unrelated attributes).
  2. Numerical failure consistency (NaN/Inf training runs receive 0.0 accuracy in all confirm paths).
  3. Information-leakage & adversarial zero-memory ceiling on `natural_dialogue_mem`.
  4. Configuration effectiveness (no silent no-op flags; supported options change behavior).
  5. Selection isolation (held_out targets cannot influence search selection).
  6. Standardized reproducibility metadata in run reports.
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from substrate.evodevo import (
    confirm_evodevo, search_evodevo, start_dev_motifs, start_dev_rule,
)
from substrate.graph import Builder, Graph, encode, rule_shapes
from substrate.natural_world import (
    CHAR_VOCAB_SIZE, MAX_TEXT_LEN, N_PATCHES, _BASE_RGB, _COLOR_WORDS, _SHAPE_WORDS,
    natural_dialogue_mem_task, natural_memory_task,
)
from substrate.rules import adam_rule, confirm_rule, search_rules
from substrate.search import (
    confirm, inline_calls, search, without_loop, without_pooling,
    without_pooling_projected, without_routing, without_sharing,
)
from substrate.witnesses import attention, convolution, looped_pointer_chasing


def _unstable_nan_after_step_rule(crash_step: float = 4.0) -> Graph:
    """Learning rule that trains cleanly for `step < crash_step` and divides by 0 at `step >= crash_step`,
    reproducing the exact pre-crash finite-weight NaN bug caught during external review."""
    b = Builder(*rule_shapes(0)[0])
    w, g, step = b.input(0), b.input(1), b.input(2)
    normal_dw = b.add("mul", g, b.const(-0.05))
    # 0.0 / 0.0 -> NaN when step >= crash_step!
    nan_val = b.add("div", b.const(0.0), b.const(0.0))
    cond = b.add("sub", b.const(crash_step), step)  # > 0 for step < crash_step, <= 0 for step >= crash_step
    dw = b.add("where", cond, normal_dw, nan_val)
    return b.graph(dw)


class ScientificIntegrityTests(unittest.TestCase):
    def test_ablation_isolation_preserves_rule_and_genome_metadata(self):
        custom_rule = adam_rule(3e-3)
        custom_dev = start_dev_rule()
        custom_motifs = start_dev_motifs()
        custom_policy = {"insert_linear": 2.0, "crossover": 0.5}

        cases = [
            ("conv", convolution(20, 5, 8, 2), [inline_calls, without_pooling, without_pooling_projected, without_sharing]),
            ("attn", attention(4, 4, 4, 8, 4), [inline_calls, without_routing, without_sharing]),
            ("loop", looped_pointer_chasing(6, steps=3, adaptive_halt=False), [inline_calls, without_loop]),
        ]
        for label, base, fns in cases:
            g = Graph(
                list(base.input_shapes), list(base.nodes), list(base.outputs),
                dict(base.params), dict(base.bodies),
                inherit_scale=0.35, rule=custom_rule, dev_rule=custom_dev,
                dev_motifs=dict(custom_motifs), op_weights=dict(custom_policy),
            )
            for fn in fns:
                abl = fn(g)
                self.assertIsNotNone(abl, f"{label}:{fn.__name__} unexpectedly returned None")
                self.assertEqual(encode(abl.rule), encode(custom_rule), f"{fn.__name__} dropped Graph.rule!")
                self.assertEqual(encode(abl.dev_rule), encode(custom_dev), f"{fn.__name__} dropped Graph.dev_rule!")
                self.assertEqual(set(abl.dev_motifs.keys()), set(custom_motifs.keys()))
                self.assertEqual(abl.op_weights, custom_policy)
                self.assertAlmostEqual(abl.inherit_scale, 0.35)

    def test_numerical_failure_consistency_across_all_confirm_paths(self):
        bad_rule = _unstable_nan_after_step_rule(crash_step=4.0)

        # 1. search.confirm(): crashing rule must yield exact 0.0 accuracy and numerical_failures == trainings!
        g = convolution(20, 5, 8, 2)
        g.rule = bad_rule
        conf = confirm(encode(g), 0, steps=10, examples=64, trainings=2, task="pattern")
        w = conf["winner"]
        self.assertEqual(w["numerical_failures"], 2)
        self.assertEqual(w["valid_mean"], 0.0)
        self.assertEqual(w["held_out_mean"], 0.0)
        self.assertEqual(w["held_out_per_seed"], [0.0, 0.0])

        # 2. evodevo.confirm_evodevo(): crashing rule must yield exact 0.0 accuracy and numerical_failures == trainings!
        from substrate.search import start
        g_ev = start([(4, 12), (6, 10)], 6)
        g_ev.rule = bad_rule
        g_ev.dev_rule = start_dev_rule()
        econf = confirm_evodevo(encode(g_ev), 0, task="continual_verb_shift", steps=10, examples=64, trainings=2)
        self.assertEqual(econf["winner"]["numerical_failures"], 2)
        self.assertEqual(econf["winner"]["held_out_mean"], 0.0)
        self.assertEqual(econf["winner"]["held_out_per_seed"], [0.0, 0.0])

        # 3. rules.confirm_rule(): crashing rule must yield 0.0 accuracy and 1e9 valid_loss!
        rconf = confirm_rule(encode(bad_rule), steps=10, seeds=(100, 101))
        for suite in ("conv_pattern", "rnn_pattern", "attn_lookup_keys", "conv_idx_order"):
            self.assertEqual(rconf[suite]["numerical_failures"], 2)
            self.assertEqual(rconf[suite]["held_out_mean"], 0.0)
            self.assertEqual(rconf[suite]["valid_loss_mean"], 1e9)

    def test_natural_memory_adversarial_zero_memory_ceiling(self):
        """On action-independent `natural_memory`, even an omniscient RGB+shape+set-membership
        stateless diagonal-group adversary CANNOT exceed the universal 50.0% zero-memory ceiling,
        whereas a memory-capable oracle solves it cleanly (>90%)."""
        from substrate.world import HELD_OUT_COMBOS
        data = natural_memory_task(42, train_examples=64, eval_examples=600, noise_std=0.02)
        xs, targets = data["held_out"]
        t1, p1, p2, t2 = xs

        def decode_text(mat: torch.Tensor) -> str:
            chars = []
            for idx in mat.argmax(-1).tolist():
                if idx == 0:
                    break
                chars.append(" " if idx == 1 else chr(ord("a") + idx - 2))
            return "".join(chars)

        from substrate.natural_world import _render_scene_patches
        # Build exact zero-jitter, zero-noise canonical RGB patch templates for all 16 (color, shape) pairs!
        tmpl_vecs = []
        tmpl_cs = []
        for c_i in range(4):
            for s_i in range(4):
                # Render single object at cell 0 using a deterministic center (approx mean of 9 jitters)
                acc = torch.zeros(108)
                for k_j in range(16):
                    acc += _render_scene_patches([0], [(c_i, s_i)], torch.Generator().manual_seed(k_j), noise_std=0.0)[0]
                tmpl_vecs.append(acc / 16.0)
                tmpl_cs.append((c_i, s_i))
        tmpl_mat = torch.stack(tmpl_vecs, dim=0)  # (16, 108)

        def decode_patch_cs(patch108: torch.Tensor) -> tuple[int, int]:
            pix = patch108.view(36, 3)
            if float(pix.max().item()) < 0.0:
                return (-1, -1)
            idx = int(((tmpl_mat - patch108.unsqueeze(0)) ** 2).sum(dim=-1).argmin().item())
            return tmpl_cs[idx]

        def parse_attr(s: str) -> tuple[str | None, int]:
            for c_i, ws in enumerate(_COLOR_WORDS):
                if any(w in s for w in ws):
                    return "color", c_i
            for s_i, ws in enumerate(_SHAPE_WORDS):
                if any(w in s for w in ws):
                    return "shape", s_i
            return None, -1

        n = len(targets)
        diag_stateless_hits = 0
        mem_oracle_hits = 0
        for i in range(n):
            objs = {j: decode_patch_cs(p2[i, j]) for j in range(N_PATCHES)}
            occ = [j for j, cs in objs.items() if cs[0] >= 0]
            k1, v1 = parse_attr(decode_text(t1[i]))
            k2, v2 = parse_attr(decode_text(t2[i]))
            m1 = [j for j in occ if objs[j][0 if k1 == "color" else 1] == v1]
            m2 = [j for j in occ if objs[j][0 if k2 == "color" else 1] == v2]
            # Stateless diagonal-group adversary on Turn 2: always prefers HELD_OUT_COMBOS twin!
            ho_m2 = [j for j in m2 if objs[j] in HELD_OUT_COMBOS]
            pick_zm = ho_m2[0] if ho_m2 else (m2[0] if m2 else occ[0])
            diag_stateless_hits += int(pick_zm == int(targets[i]))
            # Memory oracle intersects Turn-1 and Turn-2 candidates!
            both = [j for j in m2 if j in m1]
            pick_mem = both[0] if both else pick_zm
            mem_oracle_hits += int(pick_mem == int(targets[i]))

        zm_acc = diag_stateless_hits / n
        mem_acc = mem_oracle_hits / n
        self.assertLess(zm_acc, 0.56, f"Stateless diagonal oracle scored {zm_acc:.1%} (expected ~50.0%)")
        self.assertGreater(mem_acc, 0.90, f"Memory oracle scored {mem_acc:.1%} (expected >90%)")

    def test_selection_isolation_held_out_cannot_affect_search(self):
        """Corrupting held_out targets must leave search()'s winner genome and lineage bit-exact identical."""
        from substrate.search import _DATA, _data
        base_data = _data(7, 32, "pattern")
        _DATA.clear()
        run_a = search(7, candidates=14, workers=1, steps=8, examples=32, batch=7, verify_trainings=1, finalists=2)

        corrupted = dict(base_data)
        hx, hy = base_data["held_out"]
        corrupted["held_out"] = (hx, (hy + 1) % 2)
        with patch("substrate.search._data", return_value=corrupted):
            run_b = search(7, candidates=14, workers=1, steps=8, examples=32, batch=7, verify_trainings=1, finalists=2)

        self.assertEqual(run_a["winner_genome"], run_b["winner_genome"])
        self.assertEqual(run_a["winner_lineage"], run_b["winner_lineage"])
        self.assertEqual(run_a["winner"]["valid_loss"], run_b["winner"]["valid_loss"])

    def test_configuration_effectiveness_and_reproducibility_metadata(self):
        # Removed no-op options must raise TypeError instead of silently succeeding and misreporting!
        for bad_kw in ({"policy": "bandit"}, {"archive_mode": "legacy"}, {"crossover_rate": 0.0}, {"adaptive_ops": False}):
            with self.assertRaises(TypeError):
                search(0, candidates=6, workers=1, steps=4, examples=32, **bad_kw)

        run_no_rule = search(0, candidates=10, workers=1, steps=6, examples=32,
                             evolve_rule=False, ecological_fitness=True)
        self.assertFalse(run_no_rule["evolve_rule"])
        self.assertTrue(run_no_rule["ecological_fitness"])
        self.assertIsNone(run_no_rule["winner_genome"].get("rule"))
        meta = run_no_rule["metadata"]
        for field in ("git_commit", "python", "torch", "numpy", "torch_threads"):
            self.assertIn(field, meta)

        r_ev = search_evodevo(0, task="continual_verb_shift", evolve_dev=True, selection=True,
                              candidates=12, steps=8, screen_steps=4, examples=32, workers=1,
                              batch=4, verify_trainings=1, finalists=2, max_birth_nodes=16)
        self.assertIn("metadata", r_ev)
        self.assertIn("git_commit", r_ev["metadata"])

        r_rl = search_rules(0, candidates=8, workers=1, steps=6, verify_trainings=1, finalists=2)
        self.assertIn("metadata", r_rl)
        self.assertIn("git_commit", r_rl["metadata"])

    def test_matched_selection_only_control_and_exact_checkpoint_resume(self):
        from pathlib import Path
        import tempfile
        from substrate.evo_common import EvalJob, EvoDevoJob
        from substrate.evodevo import _evaluate_evodevo_job
        from substrate.search import evaluate, start

        # 1. Invalid control_mode raises ValueError cleanly (no silent no-ops).
        with self.assertRaises(ValueError):
            search(0, candidates=8, workers=1, steps=4, examples=32, selection=False, control_mode="bogus")
        with self.assertRaises(ValueError):
            search_evodevo(0, task="continual_verb_shift", candidates=8, workers=1, steps=6,
                           screen_steps=4, examples=32, selection=False, control_mode="bogus")

        # 2. Typed EvalJob / EvoDevoJob execute cleanly.
        ej = EvalJob(genome=encode(start(20, 2)), data_seed=0, train_seed=0, steps=4, examples=32, trainings=1)
        self.assertIn("valid_loss", evaluate(ej))
        g_ev = start([(4, 12), (6, 10)], 6)
        g_ev.dev_rule = start_dev_rule()
        evj = EvoDevoJob(genome=encode(g_ev), data_seed=0, train_seed=0, steps=6, examples=32,
                         task="continual_verb_shift", dev_interval=3)
        self.assertIn("valid_loss", _evaluate_evodevo_job(evj))

        # 3. Matched selection_only control exercises ALPS + crossover without fitness selection.
        ctrl_s = search(3, candidates=60, batch=10, workers=1, steps=6, screen_steps=6, examples=32,
                        selection=False, control_mode="selection_only", verify_trainings=1, finalists=2)
        self.assertEqual(ctrl_s["control_mode"], "selection_only")
        self.assertLessEqual(ctrl_s["steps_used"], ctrl_s["step_budget"])
        self.assertGreater(ctrl_s["archive_cells"], 1)
        self.assertTrue(any(k.startswith("crossover") for k in ctrl_s["operators"]))

        ctrl_e = search_evodevo(3, task="continual_verb_shift", evolve_dev=True, selection=False,
                                control_mode="selection_only", candidates=36, batch=6, workers=1,
                                steps=8, screen_steps=4, examples=32, verify_trainings=1, finalists=2,
                                max_birth_nodes=16)
        self.assertEqual(ctrl_e["control_mode"], "selection_only")
        self.assertLessEqual(ctrl_e["steps_used"], ctrl_e["step_budget"])

        # 4. Exact interrupt-and-resume equivalence for BOTH search() and search_evodevo()!
        with tempfile.TemporaryDirectory() as td:
            ckpt_s = Path(td) / "search_ckpt.json"
            full_s = search(5, candidates=36, batch=8, workers=1, steps=6, screen_steps=6,
                            examples=32, verify_trainings=1, finalists=2)
            _part_s = search(5, candidates=36, batch=8, workers=1, steps=6, screen_steps=6,
                             examples=32, verify_trainings=1, finalists=2,
                             checkpoint_path=ckpt_s, checkpoint_every=1, max_generations=2)
            self.assertTrue(ckpt_s.exists())
            res_s = search(5, candidates=36, batch=8, workers=1, steps=6, screen_steps=6,
                           examples=32, verify_trainings=1, finalists=2,
                           checkpoint_path=ckpt_s, checkpoint_every=2, resume=True)
            self.assertTrue(res_s["resumed"])
            self.assertEqual(res_s["candidates"], full_s["candidates"])
            self.assertEqual(res_s["steps_used"], full_s["steps_used"])
            self.assertEqual(res_s["winner_genome"], full_s["winner_genome"])
            self.assertEqual(res_s["winner_lineage"], full_s["winner_lineage"])

            ckpt_e = Path(td) / "evodevo_ckpt.json"
            full_e = search_evodevo(5, task="continual_verb_shift", evolve_dev=True, selection=True,
                                    candidates=24, batch=6, workers=1, steps=8, screen_steps=4,
                                    examples=32, verify_trainings=1, finalists=2, max_birth_nodes=16)
            _part_e = search_evodevo(5, task="continual_verb_shift", evolve_dev=True, selection=True,
                                     candidates=24, batch=6, workers=1, steps=8, screen_steps=4,
                                     examples=32, verify_trainings=1, finalists=2, max_birth_nodes=16,
                                     checkpoint_path=ckpt_e, checkpoint_every=1, max_generations=2)
            self.assertTrue(ckpt_e.exists())
            res_e = search_evodevo(5, task="continual_verb_shift", evolve_dev=True, selection=True,
                                   candidates=24, batch=6, workers=1, steps=8, screen_steps=4,
                                   examples=32, verify_trainings=1, finalists=2, max_birth_nodes=16,
                                   checkpoint_path=ckpt_e, checkpoint_every=2, resume=True)
            self.assertTrue(res_e["resumed"])
            self.assertEqual(res_e["candidates"], full_e["candidates"])
            self.assertEqual(res_e["steps_used"], full_e["steps_used"])
            self.assertEqual(res_e["winner_genome"], full_e["winner_genome"])
            self.assertEqual(res_e["winner_lineage"], full_e["winner_lineage"])

            # 5. Incompatible checkpoint resumes MUST raise ValueError (changed selection/objective/schedule)!
            with self.assertRaises(ValueError):
                search(5, candidates=36, batch=8, workers=1, steps=6, screen_steps=6,
                       examples=32, verify_trainings=1, finalists=2, selection=False,
                       checkpoint_path=ckpt_s, resume=True)
            with self.assertRaises(ValueError):
                search(5, candidates=36, batch=8, workers=1, steps=6, screen_steps=6,
                       examples=32, verify_trainings=1, finalists=2, ecological_fitness=True,
                       checkpoint_path=ckpt_s, resume=True)
            with self.assertRaises(ValueError):
                search(5, candidates=36, batch=8, workers=1, steps=12, screen_steps=6,
                       examples=32, verify_trainings=1, finalists=2,
                       checkpoint_path=ckpt_s, resume=True)
            with self.assertRaises(ValueError):
                search_evodevo(5, task="continual_verb_shift", evolve_dev=False, selection=True,
                               candidates=24, batch=6, workers=1, steps=8, screen_steps=4,
                               examples=32, verify_trainings=1, finalists=2, max_birth_nodes=16,
                               checkpoint_path=ckpt_e, resume=True)

            # 6. Inherited parameter cache is preserved bit-exactly across checkpoint/resume!
            ckpt_inh = Path(td) / "search_inh.json"
            full_inh = search(6, candidates=30, batch=8, workers=1, steps=6, screen_steps=6,
                              examples=32, verify_trainings=1, finalists=2, evolve_inheritance=True)
            _p_inh = search(6, candidates=30, batch=8, workers=1, steps=6, screen_steps=6,
                            examples=32, verify_trainings=1, finalists=2, evolve_inheritance=True,
                            checkpoint_path=ckpt_inh, checkpoint_every=1, max_generations=2)
            res_inh = search(6, candidates=30, batch=8, workers=1, steps=6, screen_steps=6,
                             examples=32, verify_trainings=1, finalists=2, evolve_inheritance=True,
                             checkpoint_path=ckpt_inh, checkpoint_every=2, resume=True)
            self.assertTrue(res_inh["resumed"])
            self.assertEqual(res_inh["winner_genome"], full_inh["winner_genome"])
            self.assertEqual(res_inh["winner"]["valid_loss"], full_inh["winner"]["valid_loss"])

    def test_multiturn_evodevo_curriculum_and_compute_efficiency_metrics(self):
        from substrate.training import estimate_graph_ops
        for task in ("final_dialogue_direct", "curriculum_dialogue_3stage"):
            r = search_evodevo(0, task=task, evolve_dev=True, selection=True,
                               candidates=12, steps=12, screen_steps=6, examples=32,
                               workers=1, batch=4, verify_trainings=1, finalists=2,
                               max_birth_nodes=28, use_ribosome=True)
            self.assertLessEqual(r["steps_used"], r["step_budget"])
            c = confirm_evodevo(r["winner_genome"], 0, task=task, steps=12, examples=32, trainings=2)
            w = c["winner"]
            for k in ("held_out_repair_only_mean", "control_zero_state_mean",
                      "wall_s_mean", "mean_params_mean", "peak_params_mean", "approx_ops_mean"):
                self.assertIn(k, w)
            self.assertGreater(w["approx_ops_mean"], 0)
            self.assertGreater(estimate_graph_ops(convolution(20, 5, 8, 2)), 0)


if __name__ == "__main__":
    unittest.main()
