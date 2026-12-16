# Design progression (plain-English history of the substrate)

[Project overview](../README.md) | [Design & principles](design.md) | [Results reporting](results_reporting.md) | [Noteworthy architectures](../examples/noteworthy.html)

This document explains, in plain English, what the Organisms substrate is at its
core and how it has evolved step by step. For numbers, tables, and confirmation
runs at each stage, see [Results reporting](results_reporting.md).

---

## Starting point: what the base substrate actually is

Every candidate organism is a **tensor-graph genome** ([graph.py](../substrate/graph.py)):

- **Values are multi-dimensional arrays (tensors)** — scalars, vectors,
  sequences, matrices, or grids. Every tensor automatically carries a hidden
  leading "batch" axis so many examples run in parallel without ever leaking
  information between examples.
- **A genome is a small program** made of an ordered list of nodes (operations
  like `add`, `mul`, `tanh`, `reshape`, `shift`, `matmul`, `reduce`, `scan`,
  `linear`), a table of named learnable parameter tensors, and a table of small
  reusable sub-graphs ("bodies").
- **Weight sharing happens naturally.** If a `linear` layer is applied to a
  2D tensor `[positions, channels]`, the same weight matrix automatically runs
  across every position. If two nodes reference the same parameter name, they
  share the exact same weights.
- **Evolution searches structure; gradient descent sets weights.** Starting from
  the tiniest valid network (one plain linear layer from inputs to outputs),
  evolution mutates and recombines graphs. Each candidate is trained with
  PyTorch automatic differentiation on a small training set, scored strictly on
  validation data, and judged later on held-out test data that selection never
  sees.
- **No named neural modules are supplied.** There is no built-in "Conv2D",
  "LSTM", "MultiHeadAttention", or "LayerNorm" node. Instead, we prove those
  architectures are efficiently expressible by hand-building them out of the
  same generic primitives as *witnesses* ([witnesses.py](../substrate/witnesses.py)),
  which are never given to search.

---

## Chronological progression of the substrate

### Stage 1 — The initial tensor-graph substrate (November 2026)

We built the first PyTorch CPU substrate on a 14-core MacBook Pro (single-thread
PyTorch workers in parallel processes, which benchmarked ~5× faster than MLX or
GPU for small evolving graphs):

- **24 initial generic primitives:** data sources (`input`, `param`, `const`,
  `noise`, `index`), elementwise math (`add`, `mul`, `div`, `exp`, `log`, `sin`,
  `relu`, `tanh`, `where`), tensor structure (`reshape`, `permute`, `concat`,
  `reduce`, `gather`, `shift`), matrix multiplication (`matmul`), sequential
  loops (`scan`), `stopgrad`, and `linear` (whose input weight dimensions are
  re-inferred automatically after every structural edit so mutations stay valid).
- **Basic MAP-Elites archive:** kept the best graph in each cell of a simple
  `(parameter count, node count)` grid, drawing parents uniformly and training
  each candidate from scratch with PyTorch Adam on cross-entropy.
- **What we learned:** Evolution could find partial weight sharing, but single
  noisy trainings caused a "winner's curse" (lucky random initializations
  overwrote genuinely better structures), uniform selection over ~125 cells
  starved breakthroughs of follow-up mutations, and unbounded 3D tensor reshapes
  slowed down workers.

### Stage 2 — Structural crossover, noisy-elite verification & two-regime search

To fix evaluation noise and slow refinement without leaking held-out data:

- Added **structural crossover** (`crossover_splice` and `crossover_merge`) to
  transplant compatible sub-graphs between two archive elites.
- Added **noisy-elite verification** inside the declared training budget:
  challenging a multi-eval incumbent or entering the finalist pool triggers
  fresh from-scratch re-evaluations, scored by a reliability metric penalizing
  worst-seed blowups (`0.5 × mean + 0.5 × max + parsimony × nodes`).
- Added **compute safety guards** (`max_scan_steps = 32`, `max_elements = 8192`)
  and **two-regime selection** (after discovering that aggressive Boltzmann
  selection locked prematurely onto a deceptive 4-block local optimum on the
  pattern task): explore uniformly until a real breakthrough appears, then mix
  uniform archive sampling with focused top-12 exploitation and crossover.

### Stage 3 — Arithmetic completeness, compiled execution & weight inheritance

- Added minimal missing arithmetic (`sub`, `abs`, `sqrt`) so every textbook
  formula (such as LayerNorm and optimizer updates) is clean to write.
- Added **`compile_graph`** (pre-compiling graph node dispatch into flat Python
  closures for ~1.1–1.25× speedup) and **valley-safe early stopping** (stopping
  dead/zero-gradient graphs at 25% of training steps while leaving slow learning
  stepping stones alone).
- Added **multi-input sensory streams** (allowing separate modality inputs like
  memory + query or utterance + scene) and **evolvable weight inheritance**
  (`Graph.inherit_scale`, letting children optionally blend matching trained
  parent weights during search while keeping all verification strictly from
  scratch).
- Introduced a 4-level structural archive axis (`struct_bucket`: flat, rank ≥ 2,
  `scan`, `matmul`) — later audited and removed in Stage 6 as an unintended
  search bias.

### Stage 4 — Flattening mutation weights & per-genome callable `call` modules

Reviewing the mutation code against the project's "minimal biases" principle
highlighted hidden nested probabilities inside operators and a lack of
structural modularity:

- Added the **`call` primitive** (bringing the primitive set to **28 ops**),
  together with `encapsulate` (factoring a connected 2–6 node sub-graph into a
  reusable per-genome module), `insert_call`, and generalized `edit_body`. This
  gave evolution Darwinian modularity without any external curated library.
- Flattened all nested sub-probabilities into **equal-weight top-level
  operators**, giving each drawn operator up to 5 retry attempts (`op_tries=5`)
  so shape-sensitive operators aren't starved by validity rejections.
- Fixed a FIFO challenger-queue starvation bug (switching to a lowest-loss
  priority queue and merging challengers into finalists).

### Stage 5 — Evolvable learning rules as ordinary tensor graphs (`Graph.rule`)

To make the learning algorithm itself evolvable without inventing a separate
optimizer DSL:

- Represented any learning rule as an **ordinary 28-primitive `Graph`** attached
  to a genome (`Graph.rule`) operating in vectorized PyTorch across all
  parameter coordinates simultaneously along the batch axis.
- First built a fixed 2-state interface `(w, g, m, v, step, progress) -> (dw,
  m', v')`, then generalized it in Stage 6 to **variable state count `K = 0..4`**
  plus **lazy per-tensor RMS norms (`w_rms`, `g_rms`)**, unlocking all 9
  canonical optimizers (`SGD`, `SignSGD`, `LARS`, `Momentum`, `RMSProp`, `Lion`,
  `Adam`, `AdamW`, `LAMB`) at `0.86×` the CPU runtime of `torch.optim.Adam`.
- Added both standalone rule evolution (`substrate/rules.py`) and joint
  architecture + rule co-evolution (`mutate_rule` and `crossover_rule`).

### Stage 6 — Un-hardcoding & exposing the "~30× niche subsidy"

Before moving to grounded language, we audited and removed five remaining
hand-tuned knobs:

1. Fixed 2-state learning rules → **variable-state (`K = 0..4`) + per-tensor RMS
   norms (`w_rms`, `g_rms`)** with `add_rule_state` / `drop_rule_state`.
2. Hardcoded cross-entropy → **objective-agnostic `loss_fn`** in
   [training.py](../substrate/training.py) (verified on MSE regression).
3. Discrete power-of-two `WIDTHS = (2, 4, 8, 16, 32, 64)` → **continuous
   log-uniform widths in `[1, 64]`**.
4. Centralized adaptive bandit + fixed `crossover_rate` → **per-genome evolvable
   mutation policy (`Graph.op_weights`)**.
5. Hand-named `struct_bucket` (`"scan"` / `"matmul"`) → **op-name-free archive**.

Controlled ablations immediately revealed a critical truth: `struct_bucket` had
been giving `matmul` graphs ~45 protected archive cells (~35% of parent picks)
versus ~1.3% under symmetric niches — an unacknowledged **~30× niche subsidy**.

### Stage 7 — One-base-system defaults & grounded relational language (`world.py`)

- Honored the *One base system* principle by turning **`evolve_rule = True` on
  by default** (`--no-evolve-rule` to disable) and making `inherit_scale`
  continuous in `[0, 1]`.
- Added op-name-free stepping-stone protection (4-bit Walsh-Hadamard behavioral
  error-profile hashing, population-rarity age layers, and epsilon-lexicase
  parent selection).
- Built the Milestone 5a grounded relational world ([world.py](../substrate/world.py))
  and fair baseline suite ([grounded.py](../substrate/grounded.py)): raw ordered
  utterance streams `[L, V]` + shuffled symmetric Latin-ring scenes `[M, F]`
  with strict 3-way disjoint combinations and vocabularies, leakage controls
  (`control_world_only`, `control_shuffled_utt`, `control_no_context`,
  `control_no_language`), and matched next-token-trained Transformer/GRU
  baselines.

### Stage 8 — Removing compound architecture macros

An external review rightly pointed out that two remaining mutation operators —
`neighbourhood` (inserting 1–3 shifts + `concat` + `linear` in one step) and
`bilinear` (inserting `(Q @ K^T) @ V` in one step) — supplied multi-op motifs
closely resembling convolution windows and attention minus softmax.

To make the "built from generic parts" standard airtight:

- **Removed `neighbourhood` and `bilinear` from the default operator pool**
  (kept only behind opt-in `--allow-compound-ops` for historical comparisons).
- Kept atomic `scan_wrap` (1-primitive `scan` insertion), added atomic 1-node
  `concat` to `combine`, and added standalone single-primitive **`insert_matmul`**
  (after proposal logging proved `combine` had proposed `0/4,000` valid `matmul`s
  on attention!). Verified **28/28 primitives are atomically reachable**.
- Added lightweight **residual wrappers** (`s + branch` and zero-init residual
  `linear` with `W=0, b=0`) to soften single-step structural valleys without
  naming any motif, shape-aware width alignment (`_graph_dims`), and intra-run
  **Darwinian horizontal `call` gene transfer** (`body_library`) so useful
  modules evolved in one lineage can be cloned by others inside the same run.

### Stage 9 — True ALPS MAP-Elites, strictly proper Brier selection & vector-`h0` `scan_wrap`

Adding matching no-selection control arms to the pure-atomic frozen suite
uncovered three deep search/training mechanics that we fixed cleanly:

1. **Unbounded cross-entropy was killing expressive stepping stones:** On small
   training sets, a 92%-accurate RNN inflated its logits to `±20`, causing a few
   confident mistakes to push raw validation cross-entropy to `1.019` — worse
   than `start` (`0.748`)! Switching outer validation selection to the **strictly
   proper, bounded `[0, 1]` Brier score** ([bounded_loss](../substrate/training.py))
   eliminated logit-inflation inversions while remaining mathematically impossible
   to exploit via class collapse.
2. **Scalar `scan` state blocked recurrent weight matrices:** `scan_wrap` had
   initialized `state` as scalar `const(0.0)`, causing `linear` on `input(1)` to
   fail rank checks on step 0. Switching `h0` to a zero-initialized element-shaped
   `Param(elem_shape)` unlocked full recurrent `W h_{t-1}` evolution in one edit.
3. **True ALPS MAP-Elites + compact `node_band` + viability-gated behavioral
   novelty:** Replaced static multi-cell `("op", op)` colonization (which caused
   archive basin entrenchment) with a **single-cell** archive keyed by
   `(alps_layer, param_band, node_band, max_rank, all_in)` — zero op names,
   periodic Layer-0 restarts from `start` every 25 generations, full parameter
   and compact-graph protection, and a 12-slot viability-gated behavioral k-NN
   novelty buffer.

### Stage 10 — Multi-fidelity screening, cross-task `call` libraries & the Lamarckian parasite diagnosis

To explore ~3.5× more pure-atomic topologies inside the exact same gradient-step
budget (`4,000,000` steps per arm) without adding any architectural priors:

- **Equal-step-budget multi-fidelity screening (`--screen-steps 250`):**
  Every candidate is screened for 250 gradient steps (where validation Brier
  score already separates breakthroughs from baselines), while top Hall-of-Fame
  finalists receive full `1,000`-step × 5 from-scratch verification counted
  strictly against the same `4,000,000`-step cap for both selection and controls.
- **Two subtle bugs caught and fixed on the first v4 run:** `evaluate()` now
  immediately rejects `NaN` training runs (instead of scoring untouched inherited
  parent weights), and mid-search full-step verification overwrites stale
  `screen_loss` so inherited frauds are demoted from the Hall of Fame.
- **Zero-curation cross-task `call` library (`harvest_library` / `--seed-library`):**
  Tested whether unique non-trivial `Body` modules harvested deterministically
  from dev benchmarks (`pattern`, `content_lookup_keys`) transfer zero-shot to
  strictly unseen `grounded_rel`. This produced a clean null result due to 1D-vs-2D
  tensor rank mismatch.
- **Newly uncovered bottleneck — Lamarckian dead-rule parasites:** Even after
  fixing `NaN` rules, Frozen v4b revealed that with `inherit_scale = 1.0`,
  `mutate_rule` can produce a non-`NaN` rule with near-zero update magnitude
  (dropping momentum/variance states). That child coasts on converged parent
  weights during the 250-step screen and floods all 5 Hall-of-Fame slots with
  clones that collapse to ~18% from scratch — masking evolved `grounded_rel`
  architectures that average **81–86%** with default Adam (and hit **99.9%**
  and **99.4%** pure-atomic on individual seeds).

### Stage 11 — Anti-parasite fresh-init on rule edits & topology-deduplicated finalists

Two domain-agnostic, zero-prior fixes in [search.py](../substrate/search.py)
completely eliminated Lamarckian dead-rule parasites:

1. **Fresh initialization on any rule change (`_rule_sig`):** Whenever a child's
   `Graph.rule` differs from its weight-donor parent's rule — whether from
   `mutate_rule` (structural or constant/LR edit) or rule crossover — weight
   inheritance is disabled (`parent_params = None`) for that evaluation. Every
   mutated learning rule must prove it trains from scratch rather than coasting
   on inherited parent weights.
2. **Topology-deduplicated Hall of Fame & finalists (`_topo_sig`):** Both
   `hall_of_fame`, mid-search full-step verification, and final `finalist_ids`
   retain at most one genome per architecture topology (ignoring rule,
   `inherit_scale`, `op_weights`, and float-constant tweaks), ensuring distinct
   architectures receive full from-scratch verification instead of clones of a
   single lineage.

In **Frozen v5** (brand-new seeds, pure-atomic defaults, equal `4,000,000`-step
budget/arm), these two fixes eliminated dead-rule collapses (`0/15`) and cleared
both **`grounded_rel` (`5/5` strict passes, `81.5%` vs `70.2%` control, `+47.2 pp`
vs `+9.9 pp` syntax drop)** and **`content_lookup_keys` (`3/5 ≥ 90%`, `72.5%` vs
`44.9%` control)** — while honestly leaving IID-validated `pattern` (`0/5`) open.

### Stage 12 — Milestone 5b: objective-agnostic interactive & communicative environments

With the pure-atomic Frozen v5 search algorithm left **completely untouched**,
we generalized [training.py](../substrate/training.py) and
[search.py](../substrate/search.py) to support an optional `env` hook and
arbitrary output shapes (`start(..., output_shapes=...)`) — enabling two brand-new
interactive grounded-language worlds in [world.py](../substrate/world.py):

1. **2D-output communicative production (`grounded_prod`):** Agents receive
   `(scene (6, 10), goal (6, 1))`, emit a 4-word utterance `(4, 12)`, and learn
   strictly from communicative success through a differentiable Bayesian grounded
   listener (with a 7th "unintelligible" reject option to prevent shared grammar
   tokens from cancelling in softmax, and strict hard discrete `argmax` evaluation
   with `1/k` tie credit — zero target text or next-token loss).
2. **Multi-output cross-turn state worlds (`grounded_dialogue`):** A single
   evolved cell `G(utt_t, scene_t, state_{t-1}) -> (action_logits_t (6,), state_t (8,))`
   acts on Turn 1, physically lifts its chosen object in the world (`y[a_1] += 2.0`),
   receives dynamic conditional teacher feedback (`YES`, `LEFT_OF`, or `RIGHT_OF`),
   and runs again on Turn 2 using its own evolvable persistent memory `state_1`.

Under frozen pure-atomic defaults, `grounded_dialogue` beat both random-walk
controls (`65.3%` vs `44.9%`, `+20.4 pp`) and our 40k-param `MultiTurnTransformer`
(`55.8%`) — discovering an 836-param **Bayesian Belief-State Filter** (`93.3%`,
`91.0%` repair-only, `-65.4 pp` zero-state drop) — while `grounded_prod` showed
5-seed reliability is still open (`34.8%` vs `35.3%` ctrl) despite Seed 901
discovering a `100%`-grammatical relational speaker (`59.0%`, `63.8%` Adam)
purely from communicative success.

### Stage 13 — Milestone 5b v2: log-space communicative listener, `max_nodes = 64` & weight-accumulation diagnosis

Diagnostic inspection of the first Milestone 5b runs uncovered two structural
constraints: (1) `scores.clamp(min=1e-5)` inside `grounded_prod`'s listener
zeroed out gradients whenever a speaker emitted a non-present landmark, driving
87% of training landmarks onto 3 favorite pairs, and (2) `max_nodes = 40` pinned
5/5 `grounded_prod` and 4/5 `grounded_dialogue` winners against the node cap.

- Replaced the clamped listener with exact parameter-free log-space evaluation
  ([grounded_prod_log_listener_scores](../substrate/world.py), `beta = 1.0`),
  lifting `witness_prod` (`ho_ambig: 48.8% → 54.4%`) and `spk_tf_comm`
  (`valid: 34.9% → 40.8%`).
- Raised `max_nodes` from `40 → 64` in [mutation.py](../substrate/mutation.py)
  with 4 `_node_band` archive bins (`≤16 / ≤32 / ≤48 / 49..64`) in
  [search.py](../substrate/search.py).
- **Result:** Milestone 5b-2 (`grounded_dialogue`) **cleared its pre-declared
  `3/5` strict pass bar** (`61.8%` vs `44.0%` control, `3/5` vs `0/5` strict
  passes; Seed 932 hit **`94.2%` / `92.7%` repair-only** via an evolved
  **Additive Log-Odds Bayesian Belief Filter**), while `grounded_prod` yielded a
  20-node zero-nonlinearity tropical speaker hitting **`71.9%` on ambiguous twins**
  (Seed 923) alongside a clean diagnosis of **Lamarckian weight-accumulation
  parasites** (45–64 node `inherit_scale = 1.0` lineages accumulating thousands
  of inherited steps across generations, winning the 250-step screen, and then
  collapsing from scratch during verification).

### Stage 14 — Zero-magic-number verification fix & decisive Darwinian vs. Inheritance A/B

Rather than imposing an arbitrary `inherit_depth` cap, we fixed the two exact
measurement bugs in [search.py](../substrate/search.py) — overwriting cached
`trained_params[idx]` with fresh-init weights whenever mid-search verification
evaluates `idx`, and maintaining a dedicated `verified_hall` (`_merge_finalists`)
so unverified inherited screens can never evict proven from-scratch elites from
`finalist_ids` (plus relaxing `verify_threshold` to `0.95 * start_loss`) — and
ran a direct 5-seed paired A/B (`evolve_inheritance=True` vs. pure Darwinian
`--no-inherit`) on `grounded_prod`.

- **Clean empirical verdict:** While the measurement fix eliminated `0.70`
  finalist collapses (`0/5`), pure Darwinian `--no-inherit` beat
  `evolve_inheritance=True` on **5/5 paired seeds by `+27.8 pp`** (`57.3%` vs
  `29.6%`; control `30.3%`), surpassing the 39k communicative Transformer
  (`53.1%`) on the 5-seed mean.
- **Standout discoveries:** Seed 942 strictly cleared all 4 `grounded_prod`
  bars (**`82.4%`** held-out, **`75.5%`** ambiguous twins, `1,000/1,000`
  grammatical 4-word relational sentences, 1,033 params, zero target text) by
  co-evolving **`RMS-Modulated Adam`** (`v_t = 0.999 v_{t-1} + 0.001 g² · g_rms`),
  which beat default PyTorch Adam by **`+48.7 pp`** (`82.4%` vs `33.7%`) and
  drove a **`+14.0 pp`** mean optimizer advantage across all 5 Darwinian seeds.

### Stage 15 — Pure Darwinian default, evolvable persistent state & bidirectional clarification (`grounded_clarify`)

Following the decisive `+27.8 pp` (`5/5` seeds) Darwinian A/B verdict and our
active un-hardcoding plan, we retired two fixed choices and built our first
unified bidirectional comprehension + production benchmark:

- **Pure Darwinian screening by default (`evolve_inheritance = False`):**
  From-scratch screening is now the default in [search.py](../substrate/search.py)
  (`--evolve-inherit` kept opt-in for future continual-lifetime experiments).
- **Evolvable persistent state width (`resize_state`, retiring `DIALOGUE_STATE_DIM = 8`):**
  Multi-turn cells now start minimal (`D = 2`) and freely mutate their carried
  state width `D ∈ [1, 32]` via `resize_state` in [mutation.py](../substrate/mutation.py),
  with `compile_graph` exposing `input_shapes` dynamically to rollouts.
- **Bidirectional interactive clarification (`grounded_clarify`):** Built in
  [world.py](../substrate/world.py) and [grounded.py](../substrate/grounded.py)
  using a Straight-Through discrete Gumbel-Softmax teacher (making
  continuous-channel leaks mathematically impossible, zero target-question
  supervision). On the first 5-seed pure-atomic run, selection beat controls
  (`33.1%` vs `30.1%`, informative question rate `30.2%` vs `18.1%`, `+12.1 pp`),
  but `0/5` broke past the 50% Turn-1 ceiling (vs `56.0%` tuned 40.8k
  `clarify_tf` and `65.4%` 863p `witness_clarify`), cleanly exposing the 3-head
  co-adaptation cliff (3 coupled heads consuming ~30 of 64 nodes at `start()`).

### Stage 16 — Architectural & Optimizer Scaling Audit (Bridge to Milestone 6)

To determine whether our pure-atomic discoveries genuinely **scale** beyond
6-object 1,024-example worlds, we built [scaling.py](../substrate/scaling.py)
and ran fair validation-LR-tuned multi-seed audits across 12–16 objects, `6×6`
compositional spaces, 2-hop multi-relation chains (`L = 7`), continuous Gaussian
perceptual noise, and up to `12,288` examples — plus 6 external PyTorch
benchmarks for Seed 942's `RMS-Modulated Adam`:

- **Three evolved mechanisms scaled strongly past 103k–105k 3-layer Transformers
  at 10×–58× fewer parameters:**
  1. **MLP-Mixer Outer-Product (Seed 752, 9k params):** Hit **`92.9%`** (`min
     91.4%`) on 16-object noisy 2-hop S3 vs `90.2%` for `103k` `tf_64_3L` (and
     `86.0%` vs `85.4%` on 12-object noisy S2).
  2. **Zero-Softmax Tropical Max-Plus Attention (Seed 813, 9.8k params, zero
     `softmax`/`exp`):** Hit **`91.1%`** (`min 89.1%`) on 16-object 2-hop S3 —
     beating BOTH `40k` `tf_48_2L` (`80.6%`) and `103k` `tf_64_3L` (`90.2%`)!
  3. **Additive Log-Odds Bayesian Belief Filter (Seed 932, 1.8k params):** Hit
     **`95.1%`** (`94.8%` repair) on 12-object noisy 2D multi-turn S4 vs `81.8%`
     for `105k` CLS-state `multiturn_tf_64` — and a controlled ablation showed
     transplanting Seed 932's **per-object stabilized log-odds belief state**
     into the 40k Transformer lifted it `+17.0 pp` (`82.1% → 99.1%`)!
- **What did not scale:** `path_sig` (`55–70.5%`) and naive `belief_mult`
  (`63.6%`), cleanly separating scalable mechanisms from small-world curiosities.
- **External optimizer generality (`RMSModulatedAdam`):** Won **4/6** external
  benchmarks (`ill_cond_reg` `-30.4%` MSE, `tf_comm_prod` `+6.4 pp`,
  `tf_scaled_s2` `+1.3 pp`, `deep_tanh_spiral` `99.8%`), beat `Adam`/`Lion` by
  `+10.9 pp` on `gru_long_memory` (tying `AdamW`), and lost cleanly on noisy
  2D ConvNets (`cnn_shapes16`: `88.3%` vs `95.7%` Lion / `92.5%` Adam).

### Stage 17 — External Benchmark Audit on Neutral Ground (MQAR, ListOps, TinyShakespeare GPT & CIFAR-10 ResNet)

To verify our evolved discoveries outside custom worlds, we built
[external_bench.py](../substrate/external_bench.py) on Apple Silicon MPS with
exact matched parameter counts, cosine LR schedules, warmup, gradient clipping,
and valid-only LR sweeps:

- **Zero-Softmax Multi-Head Tropical Attention (Seed 813, zero `softmax`/`exp`):**
  - **MQAR (*Zoology*, `116k` params):** Hit **`100.0%` (`min 100.0%`)** by
    step `600` on 3/3 seeds — forming induction heads **2×–6× faster** than
    standard Softmax Attention in a fair extended-step control (`softmax` took
    `1,200` steps at undecayed `lr=1e-3`, `3,600` steps at `lr=3e-3`).
  - **ListOps (*LRA*, `151k` params):** Matched Softmax (`37.7%–38.1%` ID vs
    `39.7%`; **`29.8%`** vs `29.3%` OOD depth `5–6`).
  - **TinyShakespeare 808k Causal GPT (`L = 128`):** Matched real natural-language
    Softmax GPT within `0.0089` nats (`val 1.5017` vs `1.5059`; `test 1.7646` vs
    `1.7557`, `2.546` vs `2.533` BPC) with **zero `softmax`, zero `exp`, and zero
    division** (pending a fused Flash-Tropical kernel for wall-clock parity).
- **Co-Evolved `RMS-Modulated Adam` (Seed 942) with standard cosine decay:**
  - **TinyShakespeare 808k GPT:** Beat tuned cosine `AdamW` (`1.7424 ± 0.0060`
    vs `1.7569 ± 0.0061`, `-0.021 BPC`) and `Lion` (`1.9233`).
  - **CIFAR-10 1.04M ResNet (Crop+Flip):** Beat tuned cosine `AdamW`
    (`88.49% ± 0.18%` / `88.47%` vs `88.29% ± 0.13%`) and `Lion` (`86.43%`),
    confirming cosine decay resolves the unscheduled late-stage CNN noise drift.








