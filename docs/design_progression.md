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

### Stage 18 — Step 6a un-hardcoding & Milestone 6-1 (raw RGB patches + raw character-level English)

We retired two more fixed search heuristics from our active un-hardcoding debt
table and built the project's first natural-modality grounded world:

- **Step 6a un-hardcoding ([mutation.py](../substrate/mutation.py), [search.py](../substrate/search.py)):**
  Folded mutation step-size scales (`_meta_sigma`, `_meta_const_sigma`) and
  structural probabilities (`_meta_p_residual`, `_meta_p_splice`) directly into
  per-genome self-adaptive `Graph.op_weights`, and retired the fixed
  `parsimony = 0.0005 * nodes` penalty (`parsimony = 0.0` default; compact
  graphs stay protected natively via `_node_band` archive diversity).
- **Milestone 6-1 ([natural_world.py](../substrate/natural_world.py)):**
  Replaced pre-parsed object vectors and 12-token vocabularies with rendered
  `24×24×3` noisy RGB canvases sliced into `[16, 108]` visual patches (zero
  explicit `(x, y)` coordinates, sub-pixel jitter bleeding across patch edges)
  and raw variable-length character-level English `[48, 28]` (zero tokenizers,
  multi-word synonyms, unseen phrasing templates, 3-way disjoint `(color, shape)`
  pools). Catching and closing a 4-object spatial-extremum shortcut via our
  `selection=False` / `shuf_c` control led to a verified shortcut-free 6-object
  `(A, A, B, B, C, C)` design (`world_only = 18.8%`, `bag-of-chars = 17.6%`).
- **First Milestone 6-1 pure-atomic result:** At `1,000,000` steps/arm (~3.2k
  screened candidates), selection beat random-walk controls on **5/5 paired
  seeds** (`27.0%` vs `21.7%`, `+5.3 pp`; Seed 971 hit `30.2%` with spontaneous
  4-block character chunking giving `-8.0 pp` word-order drop), while trailing
  the 54k `ViTVLM` baselines (`46.0%` grounded / `53.5%` joint next-char — an
  honest marker of the combined raw-RGB + raw-char + 2D-spatial binding frontier).

### Stage 19 — Retiring the final 2 search debt items (100% debt-free search) & minimal spatial `start()`

We retired the last two fixed search heuristics in [search.py](../substrate/search.py),
bringing the active un-hardcoding debt table in [design.md](design.md) to **6/6 retired**:

- Replaced hand-picked parent-selection probabilities (`18/17/40/25%`), fixed
  `top_k = 12`, and fixed ALPS age cutoffs (`10, 30, 25`) with **uniform 4-way
  symmetric role selection**, `top_k = sqrt(|P|)`, and **budget-scaled
  `O(sqrt(G))` geometric ALPS layers** (`age < age_gap`, `< 3 * age_gap`).
- Replaced `verify_threshold = 0.95 * start_loss` and fixed `screen_steps = 250`
  with **zero-threshold `< start_loss`** and **adaptive successive halving**
  (starting at `steps // 4` and automatically doubling the screening rung if
  `< 50%` of promoted candidates confirm at full `steps`).
- Tightened `start()` to construct the strictly smallest valid graph when a
  rank-2 input's leading axis already matches a 1D output (`s[0] == n_out` →
  `(M, C) -> (M, 1) -> (M,)`, 16× smaller on `[16, 108] -> (16,)`), speeding
  Milestone 6-1 search by **2.3×**.
- On **Milestone 6-1 v2** (`2M` steps/arm, `seeds 980..984`), minimal `start()`
  lifted controls `+5.0 pp` (`21.7% → 26.7%`) and Seed 981 reached `31.5%`
  (`min 31.1%`, `-12.8 pp` char-order drop, matching our 15k `witness_vlm` at
  `32.7%`), while overall selection tied control on held-out (`26.0%` vs `26.7%`,
  `0/5 ≥ 55%`) — cleanly exposing the simultaneous 3-circuit co-emergence wall
  of static-topology evolution on raw RGB + raw characters and motivating
  **Milestone 6-2 (Evo-Devo: lifetime structural development)**.

### Stage 20 — Milestone 6-2 Evo-Devo (`Graph.dev_rule`), ecological fitness & Dual-Stream Patch-Gram VLM

To separate **evolutionary birth priors** from **within-lifetime structural
development** without sacrificing pure-Darwinian rigor, we added an optional,
parameter-free developmental program `Graph.dev_rule` (`7` generic local
telemetry inputs → `(grow_score, op_logit)`) in [graph.py](../substrate/graph.py)
and built a three-timescale Evo-Devo engine in [evodevo.py](../substrate/evodevo.py):

- **Bit-exact function-preserving mid-lifetime growth (`0.00e+00` identity):**
  Three residual growth operators (`residual_mlp`, `residual_shift`,
  `residual_couple`) expand an organism mid-lifetime while preserving `f_after(x)
  == f_before(x)` to `< 1e-6` and retaining 100% of surviving weights and
  per-parameter optimizer states across two continual stages (`S1` object
  grounding → `S2` relational + replay).
- **Controlled 4-experiment diagnosis (36 paired arms, `runs/m62-*.json`):**
  1. On **unconstrained symbolic continual learning** (`m62-evodevo-rel.json`),
     Seed 1000 reached **`61.1%`** (`S1 63.3% / S2 58.9%` in `279p`, nearly
     double the 40k continual Transformer's `31.3%`) statically (`growths = 0`),
     showing that when static DNA can already encode a 55-node adult at birth,
     delaying growth wastes gradient steps.
  2. Under a **zygote bottleneck** (`max_birth_nodes = 16`), symbolic worlds
     revealed a **combo-memorization trap** (growing dense `tanh` blocks lifted
     training accuracy `+39.6 pp` while memorizing the 8 training color×shape
     pairs and crashing OOD accuracy), whereas raw sensory `continual_natural_vlm`
     (`24×24×3` RGB + raw char English) gained **`+7.3 pp` to `+12.6 pp`** OOD
     from mid-lifetime growth (`birth + plateau = 27.9%` vs `20.6%`; Seed 1031
     `24.0% → 36.6%`).
  3. **Sharp-logit calibration trap & ecological fitness breakthrough:**
     Forensic inspection of Seed 1031 showed that higher-capacity developing
     adults learned sharper logits (`logit_std = 2.89` vs `2.53`) that boosted
     OOD accuracy `+5.4 to +12.6 pp` while *worsening* raw uncalibrated
     `bounded_loss` (`0.4450 > 0.4281`). Switching search fitness to **ecological
     action error** `(1 - valid_accuracy) + 0.1 * bounded_loss` (`m62-evodevo-v2-vlm.json`)
     immediately woke up the first spontaneously evolved `Graph.dev_rule` from
     silent `-0.1` (`grow_score = loss_cur - 0.1`, `16 → 39` nodes, `31.1%`,
     though causally neutral vs `no_dev = 31.4%`) and unlocked a **2,529-param,
     15-node Dual-Stream Bilinear Patch-Gram Cross-Attention VLM** (`Seed 1040`,
     **`38.9%`**, `S1 48.2% / S2 29.6%`, `-30.3 pp` world-only, `-18.6 pp`
     word-order, `-17.3 pp` char-order — zero nonlinearities, 21× smaller than
     54k `ViTVLM` `42.0%`), lifting static VLM mean **`+11.4 pp`** (`20.7% → 32.1%`).
- **Milestone 6-2 v3 (critical-period consolidation) & Milestone 6-1 v3 (ecological-fitness backport):**
  - Extended `Graph.dev_rule` with a backward-compatible 3rd output
    `consolidate_logit` (scaling pre-existing parameter plasticity by
    `sigmoid(-consolidate_logit)` on growth) and made `residual_couple` pure
    bilinear (curing symbolic combo memorization: `birth + random_growth`
    jumped `16.3% → 33.9%` on zero-replay `continual_rel_noreplay`, beating the
    40k continual Transformer `22.3%` / `S1 4.0%`, while critical-period
    consolidation lifted Seed 1000 to **`62.6%`** / `S1 67.8%`, `+8.5 pp`
    Stage-1 retention). In search (`m62-v3-noreplay-rel.json`), 0/3 seeds
    mutated all 3 `dev_rule` outputs out of silent `(-0.1, 0.0, -4.0)` at `~4%`
    dev-mutation rate — pinpointing `dev_rule` search-budget allocation as the
    next clean Evo-Devo engineering step.
  - Backporting `--ecological-fitness` to flat `natural_vision_lang`
    ([m6-v3-ecological-vlm.json](../runs/m6-v3-ecological-vlm.json), `1M`/arm;
    [m6-v4-ecological-vlm.json](../runs/m6-v4-ecological-vlm.json), `2M`/arm)
    lifted flat raw-RGB + raw-char evolution to **`32.5%` across 6 fresh seeds**
    vs `27.4%` control (`+5.1 pp`, `6/6` lower `valid_loss`; v4 hit **`32.7%`**
    with `3/3` paired wins, matching our 15k `witness_vlm`), with **Seed 990**
    setting a flat record of **`39.7%` / `41.3%` Adam** (`8,460p`, `-26.2 pp`
    world-only, `-20.4 pp` word-order, `-22.5 pp` char-order) via a
    spontaneously evolved **4-char convolutional n-gram reader** + **weight-tied
    48-char MLP-Mixer** + **cross-modal RGB-patch `matmul`** — while honestly
    trailing the 54k `ViTVLM` (`46.0%`).

### Stage 21 — Peer-Subsystem Co-Evolution, Neutral-Drift Fix & 3/3 Causal Evo-Devo Pass (`m62-v4b`)

To overcome `dev_rule` mutation starvation and test Evo-Devo on a genuinely
conflicting zero-replay continual environment:

- **Conflicting zero-replay continual world (`continual_verb_shift`):** Stage 1
  (`t = 0..400`) teaches direct reference `[PICK, C, S, PAD]` (`+C + S`); Stage 2
  (`t = 400..1000`, `0%` Stage-1 replay) shifts to Latin-ring partner reference
  (`[LEFT_OF, C, S, PAD]` → unique same-color partner `+C − S`; `[RIGHT_OF, C,
  S, PAD]` → unique same-shape partner `−C + S`), where picking `(C, S)` scores
  exact `0%` and Stage-2 gradients actively invert Stage-1 polarity.
- **Peer-subsystem self-adaptive co-evolution & neutral-drift fix:** Treated
  `(birth arch, Graph.rule, Graph.dev_rule)` as three peer evolvable subsystems
  (`_sub_arch`, `_sub_rule`, `_sub_dev`, starting symmetric `1/3 : 1/3 : 1/3`
  inside `Graph.op_weights`). An initial run (`m62-v4-verb-shift.json`) revealed
  that dead `mul(x, 0.0)` wrappers in `start_dev_rule` created a 3–5 step neutral
  moat that `sel=False` walked out of (`50.8%`) while `sel=True` discarded
  neutral stepping stones (`26.3%`). Replacing those wrappers with 1-step live
  `reshape(const(-0.1 / 0.0 / -2.0))` (still 100% silent at birth!) and
  deduplicating Hall-of-Fame/finalists on `(birth_topo, dev_rule_topo)` unlocked
  a **3/3 strict causal Evo-Devo pass** ([m62-v4b-verb-shift.json](../runs/m62-v4b-verb-shift.json)):
  - **Mean `59.0%`** (`30.7%, 72.9%, 73.5%`) vs `20.0%` `no_dev` (`+39.0 pp`),
    `25.0%` `random_growth` (`+34.0 pp`), `35.2%` Static Evolution (`+23.8 pp`),
    `23.8%` Control (`+35.2 pp`), and `36.5%` 40k Continual Transformer (`+22.5 pp`).
  - **Seed 1072 (`73.5%`, `S2 = 98.4%`, `21` adult nodes / `522p`):**
    Spontaneously evolved a **loss-gated two-stage morphogenesis switch**
    (`op_logit = sqrt(loss_cur - 0.1)`) that grows once in Stage 1 (`t = 125`),
    halts when Stage 1 converges (`loss_cur < 0.1`), wakes up at the exact
    Stage-2 shift (`t = 500`) to grow a 2nd `residual_couple` module while
    consolidating (`keep_p = 0.881`), and halts again — paired with a co-evolved
    `Graph.rule` beating PyTorch Adam by **`+11.9 pp`** (`73.5%` vs `61.6%`).
  - **Seed 1071 (`72.9%`, `S1 65.4% / S2 80.3%`):** Born literally blind (`42p`,
    only `input(0)` language, `no_dev = 16.0%`), wires its own visual cortex
    `input(1)` via 6 iterative pure-bilinear `residual_couple` layers (`1,230p`)
    paired with a linear-LR-decay co-evolved `Graph.rule` (`+5.9 pp` over Adam).
  - **Raw-RGB + raw-char transfer (`m62-v4b-natural-vlm.json`, `500k`/arm, 25%
    replay):** On non-conflicting `continual_natural_vlm`, Static Evolution
    (`30.1%`) still edged Evo-Devo (`27.3%` vs `20.0%` `no_dev`, `17.8%`
    `random_growth`, `25.5%` Control), yet **Seed 1080 (`30.1%`)** evolved an
    automatic two-phase operator-switching rule (`grow_score = op_logit =
    loss_cur - 0.1`) that wires raw RGB pixels via `residual_couple` at high
    loss (`t = 125`, `no_dev = 8.3%` → **`+21.8 pp`**) and switches to 5
    `residual_shift` layers as loss drops (`+9.5 pp > rand_grow`, `-24.6 pp`
    world-only, `-15.2 pp` word-order, `-15.0 pp` char-order).

### Stage 22 — Milestone 6-3: Gradient-Free & Discrete-Reward Plasticity (`Graph.rule` 10-base)

To retire backpropagation (`value.backward()`) as the sole within-lifetime
learning paradigm without breaking any legacy 6-base genomes:

- **Backward-compatible 10-base `Graph.rule` & lazy `backward()` ([graph.py](../substrate/graph.py), [training.py](../substrate/training.py), [evodevo.py](../substrate/evodevo.py)):**
  Extended `Graph.rule` to optionally accept `(loss, loss_delta, hebb, post_sq)`
  alongside `(w, g, step, progress, w_rms, g_rms, *states)`. Whenever a rule
  does not read `g` (`input 1`) or `g_rms` (`input 5`), training executes under
  `torch.no_grad()` with **literally zero `backward()` calls**, and local
  linear hooks (`compile_graph_with_local_stats`) accumulate same-shape
  Hebbian correlation $H = \frac{1}{N} X^\top Y$ and post-squared activity
  $\frac{1}{N}\sum Y^2$ lazily with zero overhead to backprop rules.
- **Verified `< 1e-10` gradient-free witnesses ([rules.py](../substrate/rules.py)):**
  `oja_rule` (`0.00e+00`), `hebbian_three_factor_rule` (`0.00e+00`), and
  `spsa_perturbation_rule` (`2.48e-08`, solving a non-differentiable hard-`argmax`
  0/1 task at `85.9%` where PyTorch Adam sits dead at `7.8%`).
- **Pure gradient-free evolution on discrete 0/1 grounded rewards (`m63-gf-*.json`):**
  Starting from `SPSA(0.10, 0.05)` with `forbid_grad=True`, evolution beat
  no-selection controls **3/3** on meta-valid (`39.7%` vs `32.0%`, `+7.7 pp`)
  and discovered **Asymmetric Probe-Keep SPSA** (Seed 1110: probes at
  `+1.916·ε` while storing `+ε`, yielding $\Delta w_{\text{net}} = +0.916\epsilon
  - 40\,\Delta L\,\epsilon$ to diffuse off flat hard-`argmax` plateaus),
  outperforming best tuned textbook SPSA zero-shot across 3 unseen
  non-differentiable tasks (**`43.3%`** vs `40.8%`, `+15.4 pp` over starter on
  unseen grounded combos) with **zero `backward()` calls** — while starting from
  stateless `hebbian_start` stayed in a 5-edit neutral valley (`26.7%`).

### Stage 23 — Milestone 6-2b: Pure-Atomic Morphogenesis, Unified 10-Base Evo-Devo & Hidden-Priors Audit

To retire the final major technical-debt row (3 fixed residual growth templates
in `evodevo.py`) and unify M6-2 (Evo-Devo) with M6-3 (10-base hybrid/gradient-free
plasticity):

- **5 bit-exact (`0.00e+00`) atomic developmental primitives ([evodevo.py](../substrate/evodevo.py)):**
  Replaced the 3 fixed growth templates with `atomic_linear`, `atomic_unary`,
  `atomic_shift`, `atomic_call_reuse`, and pure-bilinear `atomic_couple`, and
  upgraded Evo-Devo's `Graph.rule` starter to 10-base `adam_rule`.
- **New continual-learning record & deep optimizer-state finding (`m62b-atomic-verb-shift.json`):**
  Pure-atomic Evo-Devo averaged **`46.1%`** (`+31.5 pp > no_dev`, `+26.4 pp >
  rand_grow`, `+21.2 pp > Static`, `+9.6 pp > 40k Transformer`). **Seed 1122**
  reached **`80.1%`** (`S1 67.8% / S2 92.3%`, `swap_verb = 0.0%`, `8 → 39`
  nodes / `1,422p`, **`+63.9 pp > no_dev`**) by co-evolving **zero-memory
  warmed-up SignSGD** (dropping BOTH `m` and `v` to beat PyTorch Adam by
  **`+19.4 pp`** because stale Stage-1 optimizer state poisons Stage 2!), while
  **Seed 1120** (`46.3%`) spontaneously wired 10-base `loss_delta` (`input 7`)
  into its learning rule.
- **Conflicting zero-replay raw-RGB shift (`continual_vlm_shift`, `m62b-atomic-vlm-shift.json`):**
  All arms (`16.3–19.6%`) AND the 54k continual `ViTVLM` (`19.0%`, `S2 7.9%`)
  stalled under 1,000-step zero-replay polarity inversion on raw `24×24×3` RGB +
  raw chars — marking an honest Milestone 7 boundary.
- **Repository-wide Hidden Researcher Priors Audit:** Documented 6 smaller
  remaining priors transparently in [design.md](design.md) (`adam_rule` starter,
  `atomic_couple`'s missing-input preference, fixed `dev_interval`/`op_logit`
  bins, fixed `batch = 64`/Xavier init/`early_stop`, legacy `rules.py` search
  heuristics, and acyclic top-level DAGs).

### Stage 24 — External Continual-Learning Audit (Split/Domain-CIFAR-10), Audit Retirements & Zero-Backprop Evo-Devo

- **Neutral external continual-learning audit ([continual_bench.py](../substrate/continual_bench.py), MPS, 0% replay, exact matched `464,362` final params):**
  - On **Split-CIFAR-10**, **`adamw_evodevo`** (zero-init residual branch
    growth + critical-period `keep_p`) won **#1 overall (`76.1%`, `forget
    +12.9%`, fastest `71.9s`)**, beating `Online-EWC` (`73.4%`, `forget +20.4%`),
    `AdamW` (`71.8%`, `forget +21.7%`), and `static_adamw_keep` (`67.4%`,
    `+8.7 pp` causal proof of mid-lifetime growth!). Seed 1122's
    `static_zeromem_keep` hit `72.0% ± 1.4%` with the **lowest forgetting of all
    9 methods (`+5.8%`, 3.7× less than `AdamW`, zero `m, v` memory)**.
  - On **task-free Domain-CIFAR-10** (single shared 10-class head),
    `adamw_evodevo` (`23.4%`, fastest `97.3s`) beat `Online-EWC` (`22.5%`) and
    `static_adamw_keep` (`22.7%`) while trailing `AdamW` (`25.0%`), and pure
    SignSGD/SGD underfit (`15–16%`).
- **Audit retirements (`m62c-unbiased-*.json`):** Removed `atomic_couple`'s
  `missing_in` preference (proving unbiased pure-atomic Evo-Devo still hits
  `66.6%` / `S1 64.7% / S2 68.6%` / `+48.8 pp > no_dev` on Seed 1162 while
  transparently quantifying the bias's ~15–20 pp search-reliability boost),
  migrated `rules.py` to debt-free `parsimony = 0.0` / 50-50 top-$\sqrt{|P|}$ /
  `< start_loss`, and tested `--start-rule sgd` (`19.7%`, showing simultaneous
  `SGD→Adam + dev_rule` co-evolution needs more search budget).
- **Unified zero-backprop Evo-Devo (`m63b-zerobackprop-evodevo.json`):**
  Verified end-to-end continual morphogenesis + discrete hard-`argmax` 0/1
  training with **literally `0` `Tensor.backward()` calls** (Seed 1151 grew
  `3.6` times → `21` adult nodes), while honestly marking the 6-class
  zeroth-order sample-efficiency frontier (`17.6%`).

### Stage 25 — One-Base-System 10-Base Consistency & Hebbian Prototype-Routed Modular Evo-Devo

- **One-base-system 10-base consistency:** Flipped [search.py](../substrate/search.py)
  and [rules.py](../substrate/rules.py) to match [evodevo.py](../substrate/evodevo.py)
  on the unified 10-base `Graph.rule` starter (`forbid_grad = False`), so every
  search entry point can freely evolve backprop, hybrid, or zero-backprop rules.
- **Context-gated branching, pruning & Hebbian prototype-routed Evo-Devo (`external-continual-v2/v3.json`, `m62d/e-3stage*.json`):**
  Added bit-exact `0.00e+00` `atomic_gate_branch`, `prune_unused_branch`,
  Layer-2 Net2WiderNet **`atomic_widen`**, and pure-28-primitive Hebbian
  **`atomic_proto_branch`** (`8` total `ATOMIC_DEV_OPS`) to
  [evodevo.py](../substrate/evodevo.py), plus the 6-dimension architectural &
  biological freedom taxonomy in [design.md](design.md). On MPS CIFAR-10
  (`0%` replay, ~465k cap), **100% task-boundary-free `surprise_proto_evodevo`**
  (zero task boundaries at train *or* test, zero teacher copy) detected hidden
  shifts within 3 steps, **outperforming even the boundary oracle on
  Domain-CIFAR-10 (`34.0%` vs `31.3%`, `394k` params, `+9.0 pp > AdamW`,
  `+10.2 pp > SI`, `+11.5 pp > EWC`)** and crushing **all four** baselines
  including `LwF` (`17.8%`), `SI` (`17.6%`), `EWC` (`17.7%`), and `AdamW`
  (`17.3%`) on 10-way **Split-CIFAR-10 Class-IL (`28.4% ± 0.9%`, `+10.6 pp >
  LwF`, 35% faster)** — while `LwF` still led on boundary-informed Task-IL
  (`88.1%` vs `79.8–81.7%`) and Domain-IL (`37.1%`). On symbolic
  `continual_3stage_shift`, partitioning `op_logit` into 8 narrow bins +
  16-node `atomic_proto_branch` cost left selection at `22.8%` vs `26.5%`
  Static, flagging developmental-op selection & compact module growth as the
  next Evo-Devo search refinement.

### Stage 26 — Milestone 7 Bridge: Multi-Turn Physical Raw-RGB + Raw-Char Interactive Repair (`m7-natural-dialogue.json`)

Unified Milestone 5b (`grounded_dialogue`, 2-turn physical state-changing repair
+ evolvable persistent memory `resize_state`) with Milestone 6-1 (raw noisy
`24×24×3` RGB patches `[16, 108]` + raw 48-char English `[48, 28]`, 100% unseen
`(color, shape)` objects & unseen carrier phrasings on `held_out`):

- **3/3 pure-atomic selection seeds beat the 54,305-param `MultiTurnViTVLM` (`33.5%`):**
  Pure-atomic Darwinian search (`--ecological-fitness`, 10-base `Graph.rule`,
  `1M` steps/arm) averaged **`41.0%`** (`33.9%, 47.9%, 41.3%`) vs **`32.4%`**
  paired control (`+8.6 pp`, `3/3` lower `valid_loss`) with **`35.7%` interactive
  repair** (**5.3×** `MultiTurnViTVLM`'s `6.8%`), `-22.7 pp` no-feedback drop,
  `-17.6 pp` char-order drop, and `17.3%` `world_only`.
- **Seed 1201 (`47.9%` / `min 47.0%`, `repair = 44.5%`, `3,665` params — 14.8×
  smaller than `MultiTurnViTVLM`):** Spontaneously invented a **28×28 character
  co-occurrence Gram matrix** projected through an exact **rank-2 `(x, y)`
  coordinate bottleneck** summed with a `sin`-filtered raw-RGB occupancy &
  cursor detector.
- **Open Milestone 7 frontier:** Both `MultiTurnViTVLM` and all 3 evolved
  winners repaired reactively from Turn 2's physical RGB cursor + raw-char
  direction (`zero_state = 41.1%` vs `41.0%`), leaving persistent cross-turn
  raw-RGB belief memory (`50% → 85%+`) as the next interactive-language frontier.

### Stage 27 — 29th Primitive `loop` (Weight-Tied & PonderNet Adaptive Halting) & Indirect-Encoding Design

Lifted the acyclic fixed-depth DAG restriction in Dimension 4 of
[design.md](design.md) by adding **`loop(state[, context], body=b, steps=T[,
halt=h])`** (`1 <= T <= 8`) to [graph.py](../substrate/graph.py), `loop_wrap` +
multiplicative `_scan_steps` bounding to [mutation.py](../substrate/mutation.py),
and `without_loop` causal ablation to [search.py](../substrate/search.py) —
verified bit-exact (`0.00e+00` compiled vs. reference) and passing numerical
`gradcheck` for both fixed-$T$ and differentiable PonderNet geometric halting:

- **Variable-depth OOD depth-4 pointer chasing (`m7-loop-multihop.json`, `1.2M`/arm):**
  Train/valid at `k ∈ {1, 2, 3}`, held-out strictly at unseen depth `k = 4`
  (witness `100.0%` vs `0.0%` `without_loop`). Pure-atomic evolution averaged
  **`79.6%`** (`95.9%, 94.0%, 48.8%`) vs **`51.7%`** paired control (`+27.9 pp`,
  `3/3` wins, **`3/3` used `loop`**), with **Seed 1210 (`95.9%`, `130p`)**
  pairing two PonderNet adaptive-halting `loop` nodes with a co-evolved
  **Fast-Forgetting-Variance Adam rule (`v' = 0.8991·v + 0.001·g²`)** beating
  PyTorch Adam by **`+35.3 pp`** (`95.9%` vs `60.6%`) and **Seed 1211
  (`94.0%`, `min 91.5%`)** embedding a PonderNet `loop` inside `call m0`.
- **`natural_dialogue` w/ `loop` (`m7-loop-natural-dialogue.json`, `500k`/arm):**
  `3/3` winners adopted `loop` and compressed below the 64-node wall (`40–45`
  nodes vs `58–60`; Seed 1221 evolved `D = 29` and hit `34.2%` > 54k ViT
  `33.5%`), while overall `500k`-step mean (`29.0%` vs `29.5%` control) showed
  `loop` gives its decisive advantage on true multi-hop depth tasks.
- Also documented the **Indirect Encoding & Developmental Ribosome-in-DNA**
  principle in [design.md](design.md) (keeping 29-op base physics fixed outside
  DNA while moving evolvable developmental motif `Body`s inside DNA next).

### Stage 28 — Ribosome-in-DNA Evo-Devo (`Graph.dev_motifs`, `m7-ribosome-*.json`)

Moved the developmental building blocks out of hard-coded Python templates and
directly into the genome via backward-compatible `Graph.dev_motifs: dict[str,
Body]` in [graph.py](../substrate/graph.py) and 4-subsystem co-evolution
(`arch`, `rule`, `dev_rule`, `dev_motifs` — including gene duplication and
harvesting evolved `Body` modules into developmental DNA) in
[evodevo.py](../substrate/evodevo.py), with Python enforcing only the universal
physics of bit-exact `0.00e+00` residual expression (`s + alpha * call(motif)`):

- **New all-time continual-learning record (`m7-ribosome-verb-shift.json`, 3/3 active):**
  Ribosome-in-DNA Evo-Devo averaged **`46.6%`** vs `20.1%` `no_dev` (`+26.5 pp`),
  `26.3%` `random_growth` (`+20.3 pp`), `21.5%` Static (`+25.1 pp`), `24.4%`
  Control (`+22.2 pp`), and `36.5%` 40k Continual Transformer. **Seed 1232**
  shattered our continual record at **`89.3%`** (`S1 = 78.6%`, **`S2 = 100.0%`**,
  `swap_verb = 0.0%`, `world_only = 14.3%`): born **literally deaf** in just
  **7 nodes and 11 parameters** (`no_dev = 16.3%` → **`+73.0 pp` causal!**), it
  mutated its own developmental gene `dm1` into a 3-node pure-ReLU cross-modal
  receptive field (`relu(reduce(input(1), mean))`) and stamped it out 6 times
  (`11 → 791` params, 50× smaller and `+52.8 pp` higher than the 40k Transformer!).
- **3-stage continual balance (`m7-ribosome-3stage.json`):** Beat Static
  (`27.1%` vs `26.5%`), Control (`20.6%`), and 40k Continual Transformer
  (`22.9%`), preserving Stage 2 (`23.3%` vs `7.2%` Static / `0.9%` 40k TF).

### Stage 29 — Hybrid Shared + Specialist Proto-Ribosome & Surprise Cadence (`--proto-ribosome`)

Combined Ribosome-in-DNA (`Graph.dev_motifs`) with our CIFAR-10 continual
breakthrough (`surprise_proto_evodevo`) inside [evodevo.py](../substrate/evodevo.py):
a shared-`Body` stationary-input unit-gain Hebbian prototype gate
(`dg_proto_gate`: `tanh(relu(cos_sim(sensory_in, c_proto) - b_thresh) * g_gain)`,
self-calibrated from the birth batch for `0.00e+00` birth identity, `0.718`
within-stage gain, and exact `0.0000` cross-stage isolation — zero task IDs)
plus fast/slow EMA surprise checkpoints (`loss_fast > 1.20 * loss_slow + 0.08`):

- **Key biological finding:** Prototype-gating *every* motif (`m7-proto-ribosome-3stage.json`)
  blinded Stage-1 sensory organs when Stage 2 arrived (`1/3` active, `27.1%` vs
  `29.1%` Static). Separating **shared motifs (`dm0/dm1`)** from a **proto-routed
  specialist motif (`dmp0`)** immediately unlocked **`3/3` active 3-stage seeds**
  (`m7-hybrid-proto-ribosome-3stage.json`: `6.0, 6.0, 5.2` growths; `22.8%` vs
  `20.5%` `no_dev` and `17.9%` `rand_grow`, evolving spatial `shift` and
  Gram-matrix `dmp0` specialists), while raw-RGB `continual_natural_vlm` at
  `500k` steps (`m7-hybrid-proto-ribosome-vlm.json`: `27.0%` vs `27.7%` Static,
  `0/3` active) showed 4-subsystem evolution stays dormant under short raw-RGB
  screens.



















