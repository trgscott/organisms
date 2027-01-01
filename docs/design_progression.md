# Design progression (plain-English history of the substrate)

[Project overview](../README.md) | [Design & principles](design.md) | [Results reporting](results_reporting.md) | [Noteworthy architectures](../examples/noteworthy.html)

This document explains, in plain English, what the Organisms substrate is at its
core and how its design evolved step by step — focusing on *what problems we
hit, what design changes we made, and why*. For all empirical numbers, tables,
seeds, JSON archives, and confirmation runs, see
[Results reporting](results_reporting.md).

---

## Starting point: what the base substrate actually is

Every candidate organism is a **tensor-graph genome** ([graph.py](../substrate/graph.py)):

- **Values are multi-dimensional arrays (tensors)** — scalars, vectors,
  sequences, matrices, or grids. Every tensor automatically carries a hidden
  leading "batch" axis so many examples run in parallel without ever leaking
  information between examples.
- **A genome is a small program** made of an ordered list of nodes (operations
  like `add`, `mul`, `tanh`, `reshape`, `shift`, `matmul`, `reduce`, `scan`,
  `loop`, `linear`), a table of named learnable parameter tensors, and a table
  of small reusable sub-graphs ("bodies").
- **Weight sharing happens naturally.** If a `linear` layer is applied to a
  2D tensor `[positions, channels]`, the same weight matrix automatically runs
  across every position. If two nodes reference the same parameter name, they
  share the exact same weights.
- **Evolution searches structure; plasticity sets weights.** Starting from the
  tiniest valid network (one plain linear layer from inputs to outputs),
  evolution mutates and recombines graphs. Each candidate trains on a small
  training set, is scored strictly on validation data, and is judged later on
  held-out test data that selection never sees.
- **No named neural modules are supplied.** There is no built-in "Conv2D",
  "LSTM", "MultiHeadAttention", or "LayerNorm" node. Instead, we prove those
  architectures are efficiently expressible by hand-building them out of the
  same generic primitives as *witnesses* ([witnesses.py](../substrate/witnesses.py)),
  which are never given to search.

---

## Phase I — Building the Clean-Room Substrate (Stages 1–6)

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
been giving `matmul` graphs protected archive cells worth roughly a ~30×
selection subsidy compared to symmetric niches. Removing it made every later
claim cleaner.

---

## Phase II — Pure-Atomic Search & Grounded Language Worlds (Stages 7–15)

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

### Stage 10 — Multi-fidelity screening, cross-task module libraries & dead-rule parasites

To evaluate far more pure-atomic topologies inside the same total gradient-step
budget without adding architectural priors:

- **Equal-budget multi-fidelity screening:** Every candidate trains for a short
  screening run first, while top Hall-of-Fame finalists receive full multi-seed
  from-scratch verification counted strictly against the same total step cap
  for both selection and control arms.
- **Validation hardening:** Rejecting `NaN` training runs outright and
  overwriting stale screening scores during mid-search verification prevented
  broken rules from surviving on untouched inherited parent weights.
- **Cross-task `call` library test:** Deterministically harvesting evolved
  modules from earlier benchmarks produced a clean null result on unseen
  grounded language due to 1D-vs-2D tensor rank mismatch.
- **New failure mode uncovered — Lamarckian dead-rule parasites:** With weight
  inheritance enabled, a mutated learning rule that barely updates weights can
  coast on converged parent weights during short screening, flood the finalist
  pool with clones, and then collapse when trained from scratch.

### Stage 11 — Anti-parasite fresh-init on rule edits & topology deduplication

Two domain-agnostic fixes in [search.py](../substrate/search.py) eliminated
dead-rule parasites:

1. **Fresh weights on any rule edit:** Whenever a child's `Graph.rule` differs
   from its parent's, weight inheritance is disabled for that evaluation so
   every new learning rule must prove it can train from scratch.
2. **Topology-deduplicated Hall of Fame:** Finalists and mid-search
   verification keep at most one genome per distinct architecture topology,
   stopping near-duplicate clones of a single lineage from crowding out rival
   structures.

### Stage 12 — Objective-agnostic interactive & communicative worlds (Milestone 5b)

Leaving the pure-atomic search algorithm untouched, we generalized
[training.py](../substrate/training.py) and [search.py](../substrate/search.py)
with an optional interactive environment hook and arbitrary output shapes,
enabling two new grounded worlds in [world.py](../substrate/world.py):

1. **Communicative production (`grounded_prod`):** Agents observe a scene and
   target goal, emit a multi-word utterance, and learn strictly from
   communicative success through a differentiable Bayesian listener (with an
   "unintelligible" reject option and hard discrete `argmax` evaluation — zero
   target text or next-token loss).
2. **Multi-turn state-changing repair (`grounded_dialogue`):** One evolved cell
   acts on Turn 1, physically moves its chosen object in the scene, receives
   conditional teacher feedback, and acts again on Turn 2 using an evolvable
   persistent memory vector.

### Stage 13 — Log-space listener, higher node cap & weight-accumulation diagnosis

Diagnosing the first interactive runs revealed two bottlenecks: a clamped floor
inside the communicative listener zeroed out gradients for rare landmarks, and
the 40-node graph cap pinned almost every winning architecture against the
ceiling.

- Replaced the clamped listener with exact parameter-free log-space scoring so
  gradients flow cleanly across the full vocabulary.
- Raised `max_nodes` from 40 to 64 (with an extra compact-archive size band).
- Uncovered a subtler **Lamarckian weight-accumulation parasite**: even without
  broken rules, deep lineages with weight inheritance can accumulate thousands
  of inherited gradient steps across generations, beating genuinely better
  architectures during short screens and collapsing from scratch later.

### Stage 14 — From-scratch verification hygiene & the Darwinian vs. Inheritance A/B

Rather than inventing an arbitrary inheritance-depth cap, we fixed the
measurement leak directly — overwriting cached weights with fresh-trained ones
after mid-search verification and reserving half the finalist pool for proven
from-scratch architectures — and ran a direct paired A/B comparing inherited
screening against pure Darwinian screening (fresh weights at every birth).

- **Design lesson:** Pure Darwinian screening won decisively across the board.
  Aligning short screening 100% with from-scratch performance removed the
  shortcut of hoarding gradient steps across generations and put sharp
  selective pressure on *both* architectures and learning rules (spontaneously
  yielding **`RMS-Modulated Adam`**, which modulates Adam's second moment with
  per-tensor gradient RMS).

### Stage 15 — Pure Darwinian default, evolvable memory width & bidirectional clarification

Acting on the Darwinian A/B verdict and our un-hardcoding plan:

- Made **pure Darwinian screening** the default in
  [search.py](../substrate/search.py) (keeping cross-generational weight
  inheritance opt-in only for explicit comparisons).
- Retired the fixed cross-turn memory size by introducing `resize_state` in
  [mutation.py](../substrate/mutation.py), so multi-turn cells start tiny and
  freely evolve their persistent state width.
- Built our first unified bidirectional world (`grounded_clarify`), where one
  three-output cell must act, ask a discrete clarifying question via
  Straight-Through Gumbel-Softmax (preventing continuous-channel leaks), and
  remember the teacher's answer. This cleanly exposed a **three-head
  co-adaptation cliff** when all three coupled capabilities must emerge from
  scratch at once.

---

## Phase III — External Scaling Audits & 100% Debt-Free Search (Stages 16–19)

### Stage 16 — Scaled-world architectural & optimizer audit (`scaling.py`)

Before pushing into natural sensory modalities, we built
[scaling.py](../substrate/scaling.py) to test whether our evolved structures
were genuinely scalable ideas or fragile small-world artifacts — testing them
across larger noisy multi-object scenes, 2-hop chains, multi-turn repair, and
standard PyTorch tasks.

- **What scaled:** Generalized **MLP-Mixer Outer-Product**, **Zero-Softmax
  Tropical Attention**, **Additive Log-Odds Bayesian Belief Filtering** (which
  also boosted a standard Transformer when transplanted into it), and
  **`RMS-Modulated Adam`** all scaled cleanly well past their original worlds.
- **What didn't:** Path-signature and naive multiplicative belief updates did
  not scale cleanly, cleanly separating durable architectural insights from
  small-world curiosities.

### Stage 17 — External benchmark audit on neutral ground (`external_bench.py`)

To test our best evolved mechanisms completely outside custom worlds, we built
an Apple Silicon MPS audit suite ([external_bench.py](../substrate/external_bench.py))
covering MQAR, ListOps, causal TinyShakespeare GPT, and CIFAR-10 ResNet with
exact matched parameter counts, warmup, cosine schedules, and fair LR sweeps.

- **Design validation:** **Zero-Softmax Tropical Attention** (zero `softmax`,
  zero `exp`, zero division) matched Softmax GPT on natural language and
  learned associative recall far faster, while **`RMS-Modulated Adam`** paired
  with standard cosine decay beat tuned `AdamW` and `Lion` on both language
  modeling and image classification — confirming that the substrate can
  discover mechanisms that transfer to real external benchmarks (detailed
  tables in [Results reporting](results_reporting.md)).

### Stage 18 — Self-adaptive mutation & natural sensory modalities (Milestone 6-1)

We folded remaining fixed mutation parameters (step sizes, residual-wrap and
splice probabilities) into each genome's evolvable `op_weights`, retired the
fixed `parsimony` size penalty (relying strictly on archive diversity instead),
and built [natural_world.py](../substrate/natural_world.py):

- Replaced clean symbolic object vectors and 12-word vocabularies with rendered
  noisy `24×24×3` RGB image patches (zero explicit `(x, y)` coordinates) and
  raw variable-length character-level English (zero tokenizers, unseen phrasing
  templates, and disjoint attribute pools).
- Our no-selection and shuffled-character controls caught and closed an early
  spatial-extremum shortcut, leading to a verified shortcut-free 6-object world.

### Stage 19 — Completing 100% debt-free search & minimal spatial `start()`

We retired the final hand-picked search heuristics in
[search.py](../substrate/search.py):

- Replaced hand-tuned parent-selection mixtures and fixed ALPS age cutoffs with
  uniform symmetric role selection, square-root top-$k$ sizing, and
  budget-scaled geometric ALPS layers.
- Replaced hard-coded screening thresholds with adaptive successive halving
  that automatically lengthens screening whenever too few promoted candidates
  confirm at full steps.
- Tightened `start()` so when a 2D input's spatial axis already matches the
  output size, the starter network maps per-patch instead of flattening across
  every pixel first.
- Static-topology runs on raw pixels + raw characters exposed the difficulty of
  evolving perception, character reading, and spatial reasoning simultaneously
  from birth — motivating **within-lifetime development (Evo-Devo)**.

---

## Phase IV — Three-Timescale Evo-Devo & Gradient-Free Plasticity (Stages 20–25)

### Stage 20 — Within-lifetime development (`Graph.dev_rule`), ecological fitness & consolidation

To separate evolutionary birth blueprints from within-lifetime structural
growth, we added a parameter-free developmental controller (`Graph.dev_rule`)
to [graph.py](../substrate/graph.py) and built the three-timescale engine in
[evodevo.py](../substrate/evodevo.py):

- **Bit-exact function-preserving growth:** New residual structure is inserted
  mid-lifetime with exact zero initial effect on forward outputs while
  preserving all surviving weights and per-parameter optimizer states across
  continual shifts.
- **Two diagnostic discoveries shaped the design:**
  1. **Sharp-logit calibration trap:** Higher-accuracy developing adults
     sometimes produced sharper logits whose uncalibrated Brier loss looked
     *worse* than weaker static models. Introducing **ecological action
     fitness** (combining action error with a light Brier tie-breaker) resolved
     this distortion on both Evo-Devo and flat raw-RGB tasks.
  2. **Critical-period consolidation:** Adding a third `dev_rule` output that
     damps the plasticity of older weights upon growth — and keeping cross-stream
     coupling pure bilinear to prevent memorizing small symbolic sets — enabled
     organisms to retain earlier stages without replay.

### Stage 21 — Peer-subsystem co-evolution & fixing the neutral developmental moat

Early Evo-Devo searches rarely mutated `dev_rule` into active growth. We
diagnosed two structural reasons and fixed both cleanly:

- **Peer-subsystem co-evolution:** Birth architecture, learning rule, and
  developmental rule now share symmetric self-adaptive mutation rates instead
  of starving `dev_rule` of edits.
- **Removing the neutral moat:** Dead multiply-by-zero wrappers in the starter
  `dev_rule` had required several neutral edits in a row before growth could
  ever activate. Replacing them with a clean, still-silent 1-step starter and
  deduplicating finalists on `(birth_topo, dev_rule_topo)` unlocked reliable
  causal Evo-Devo on conflicting zero-replay continual shifts (`continual_verb_shift`).

### Stage 22 — Gradient-free & discrete-reward plasticity (Milestone 6-3)

To retire backpropagation as the only possible within-lifetime learning
mechanism without breaking legacy genomes:

- Extended `Graph.rule` backward-compatibly to **10 base inputs**, adding
  global loss, loss change, and same-shape local Hebbian correlation /
  post-activity statistics collected via lazy hooks on `linear` layers.
- Whenever a learning rule does not read gradient inputs, training runs under
  `torch.no_grad()` with **zero `backward()` calls** and zero overhead for
  gradient-based rules.
- Verified three textbook gradient-free witnesses (`Oja`, `3-factor Hebbian`,
  and `SPSA`) against reference implementations and demonstrated pure
  zero-`backward()` rule evolution on non-differentiable hard-`argmax` discrete
  reward tasks where Adam cannot move.

### Stage 23 — Pure-atomic morphogenesis & the Hidden Researcher Priors Audit

We decomposed the 3 fixed growth templates in [evodevo.py](../substrate/evodevo.py)
into bit-exact function-preserving atomic developmental edits (`atomic_linear`,
`atomic_unary`, `atomic_shift`, `atomic_call_reuse`, and pure-bilinear
`atomic_couple`) and conducted a repository-wide **Hidden Researcher Priors
Audit** (recorded openly in [Design & principles](design.md)).

- **Key conceptual discovery:** Under atomic morphogenesis, evolution
  spontaneously discovered **zero-memory warmed-up SignSGD** — dropping *both*
  Adam's momentum and variance states because stale Stage-1 optimizer state
  actively poisons Stage-2 continual adaptation.

### Stage 24 — External continual-learning audit (`continual_bench.py`) & retiring remaining biases

To test whether our evolved Evo-Devo and zero-memory plasticity insights
generalize outside our symbolic worlds, we built an MPS 0%-replay CIFAR-10
continual-learning audit ([continual_bench.py](../substrate/continual_bench.py))
comparing matched-parameter models against `EWC`, `SI`, `LwF`, and `AdamW`.

- Retired two remaining minor biases uncovered in the audit (removing
  `atomic_couple`'s missing-input preference and migrating standalone
  [rules.py](../substrate/rules.py) to zero parsimony) and verified unified
  end-to-end **zero-backprop Evo-Devo** (mid-lifetime growth + discrete-reward
  learning with zero `backward()` calls).

### Stage 25 — One-base-system consistency, prototype-routed Evo-Devo & freedom taxonomy

- **One-base-system consistency:** Unified [search.py](../substrate/search.py),
  [rules.py](../substrate/rules.py), and [evodevo.py](../substrate/evodevo.py)
  on the same 10-base `Graph.rule` starter so every search entry point can
  freely evolve backprop, hybrid, or zero-backprop learning rules.
- **Modular developmental operators & boundary-free routing:** Added
  function-preserving width expansion (Net2WiderNet `atomic_widen`),
  context-gated branching, safe near-zero branch pruning
  (`prune_unused_branch`), and Hebbian cosine prototype-gated branching. On
  0%-replay continual CIFAR-10, combining mid-lifetime growth with
  self-routing prototypes and autonomous surprise shift detection eliminated
  the need for task boundaries at both train and test time.
- **Clarifying morphology vs. topology:** Added the 6-dimension architectural
  and biological freedom taxonomy to [Design & principles](design.md) so we
  track intra-cell compute, temporal/spiking dynamics, physical morphology,
  wiring/control flow, credit assignment, and developmental morphogenesis
  separately.

---

## Phase V — Bridging to Milestone 7: Iterative Depth, Multi-Turn Vision & Ribosome-in-DNA (Stages 26–29)

### Stage 26 — Multi-turn physical raw-RGB + raw-character repair (`natural_dialogue`)

Combined Milestone 5b's two-turn state-changing repair loop and evolvable
persistent memory with Milestone 6-1's raw noisy RGB patches and raw character
streams inside [natural_world.py](../substrate/natural_world.py).

- Pure-atomic evolution outperformed a much larger multi-turn ViT baseline
  using compact character-Gram and spatial-filtering circuits, while causal
  ablations exposed the next genuine frontier: both evolved networks and the
  ViT repaired reactively from Turn 2's visual cursor rather than truly relying
  on Turn-1 persistent memory.

### Stage 27 — 29th generic primitive `loop` (weight-tied & PonderNet adaptive halting)

Lifted the fixed-depth acyclic DAG ceiling in [graph.py](../substrate/graph.py)
by adding **`loop(state[, context], body, steps[, halt])`**, supporting both
fixed weight-tied iteration and differentiable PonderNet geometric adaptive
halting (with exact compiled-vs-reference agreement, numerical gradient checks,
and a `without_loop` depth ablation).

- On variable-depth pointer chasing (`multihop`), pure-atomic evolution
  spontaneously adopted adaptive-halting `loop` nodes to extrapolate to unseen
  reasoning depths, while on multi-turn raw-RGB repair `loop` compressed
  architectures cleanly below the 64-node cap.

### Stage 28 — Ribosome-in-DNA (`Graph.dev_motifs`)

To move beyond fixed Python growth operators toward true **indirect encoding**
while keeping base tensor physics fixed outside DNA, we added
`Graph.dev_motifs` to [graph.py](../substrate/graph.py) and
[evodevo.py](../substrate/evodevo.py):

- Developmental motif blueprints now live directly inside the genome (starting
  from two minimal maternal motifs) and co-evolve symmetrically alongside birth
  architecture, learning rule, and developmental timing — including gene
  duplication and harvesting evolved `call` modules into developmental DNA.
- Python enforces only the universal physics of bit-exact zero-init residual
  expression; everything about *what* gets grown is evolvable. Evolution used
  this to unfold tiny born-deaf seeds into compact continual learners that set
  a new project high on conflicting shifts.

### Stage 29 — Hybrid Shared + Specialist Proto-Ribosome & autonomous surprise cadence

Combined Ribosome-in-DNA with stationary-input Hebbian prototype gating and
fast-vs-slow EMA surprise checkpoints (`--proto-ribosome`) in
[evodevo.py](../substrate/evodevo.py):

- **Core biological lesson:** Prototype-gating *every* grown motif blinded
  Stage-1 sensory organs the moment Stage 2 arrived. Separating **shared
  reusable motifs** (`dm0`, `dm1`) from **prototype-routed specialist motifs**
  (`dmp0`) — with a self-calibrated unit-gain sensory gate that gives strong
  within-stage signal and exact zero cross-stage interference — unlocked active
  multi-stage growth while highlighting per-stage screening length and
  4-subsystem search allocation as the next Evo-Devo levers.

### Stage 30 — Scaling Continual Evo-Devo to 100 Classes & Tropical Max-Specialist Fusion

Scaling our boundary-free continual ResNet audit from CIFAR-10 to 10-task
100-class Split-CIFAR-100 and Domain-CIFAR-100 in
[continual_bench.py](../substrate/continual_bench.py) revealed a crisp routing
failure mode: averaging raw Softmax logits across 10 grown specialist modules
allowed 9 non-specialist modules' strongly negative unseen-class logits to
outvote the single true specialist.

- **Tropical Max-Specialist Fusion (`TropicalMaxEvoNet`):** Replacing Softmax
  cross-entropy + logit averaging with unweighted One-vs-Rest Binary
  Cross-Entropy (eliminating Softmax shift-invariance so each specialist learns
  calibrated log-odds), hard consolidation of completed specialists on
  autonomous surprise shifts, and parameter-free **Tropical `max` fusion across
  modules** resolved cross-module interference with zero task boundaries, zero
  replay, and zero routing hyperparameters.
- **SOTA reality check (`SimpleCIL` & `RanPAC`):** Benchmarking honestly on
  both frozen pretrained DINOv2 embeddings and from-scratch 18-layer ResNet-18
  confirmed that Tropical-Max Evo-Devo cleanly beats all gradient-based
  continual baselines (and matches `RanPAC` closely on the hardest `10×10`
  from-scratch regime at far smaller memory), while closed-form global
  random-feature ridge solvers (`RanPAC`) still hold an edge on static
  frozen-backbone image classification — reinforcing interactive, plastic
  grounded worlds as Organisms' true frontier.

### Stage 31 — Cursor-Free Memory-Required Raw-RGB Dialogue (`natural_dialogue_mem`)

To close the reactive Turn-2 cursor shortcut found in Stage 26, we built a
cursor-free, strictly memory-required two-turn raw-RGB + raw-character world in
[natural_world.py](../substrate/natural_world.py) using symmetric 8-object
2-regular Latin-Ring scenes (every color and every shape appearing twice so
reactive single-turn models face a strict Bayes ceiling).

- **Design lessons:** Building the hand-built expressiveness witness exposed
  both an area-vs-color confounding pitfall in naive mean-RGB pooling (cured by
  peak-RGB + max-channel shape factorization) and a subtle validation-ring
  familiarity trap (cured by exact 50/50 twin sampling on validation).
- **The 3-cliff co-adaptation frontier:** While the compact 29-primitive
  additive log-odds witness cleanly demonstrated persistent raw-RGB memory
  (outperforming a much larger multi-turn ViT whose single CLS state token
  barely used memory at all), from-scratch pure-atomic search at laptop budgets
  was stopped by needing raw-character n-grams, factorized RGB perception, and
  expanded per-patch belief memory to co-emerge at once — pinpointing modular
  co-adaptation and developmental staging as the central Milestone 7 challenge.

### Stage 32 — Experimental Integrity Milestone (Ablation Isolation, `NaN` Hygiene & Scientific Regression Tests)

Following an external methodology and code review, we paused capability work to
harden experimental correctness and reproducibility across the substrate:

- **Strict ablation isolation:** Fixed architectural transformations
  (`inline_calls`, `_rewrite`, `without_routing`) in [search.py](../substrate/search.py)
  to preserve `Graph.rule` and all other genome attributes so structural
  ablations never silently swap an evolved learning rule for default Adam.
- **Consistent numerical-failure scoring:** Updated all confirmation paths in
  [search.py](../substrate/search.py), [evodevo.py](../substrate/evodevo.py),
  and [rules.py](../substrate/rules.py) so non-finite training runs always
  receive zero accuracy and explicit failure counts rather than scoring
  pre-crash weights.
- **Adversarially airtight memory dialogue:** Closed both the held-out
  set-membership shortcut and deliberate Turn-1 miss gaming in
  `natural_dialogue_mem` ([natural_world.py](../substrate/natural_world.py)) by
  balancing unseen matching twins 50/50 and returning generic non-informative
  feedback whenever Turn 1 does not select a matching twin.
- **Truthful configuration, matched controls & resumable infrastructure:**
  Removed silent no-op legacy search options, added standardized run metadata
  (git commit, runtime versions, effective config), extracted shared
  evolutionary infrastructure ([evo_common.py](../substrate/evo_common.py) with
  typed job dataclasses, shared hall/ALPS helpers, and atomic exact-RNG
  checkpoint/resume), added matched `selection_only` controls alongside
  `random_walk`, re-verified archived headline winners (recording one retracted
  secondary ablation transparently in [Results reporting](results_reporting.md)),
  and added a dedicated [test_scientific_integrity.py](../tests/test_scientific_integrity.py)
  suite.

- **Separated pure memory from interactive repair:** Following a clever
  stateless symmetry-breaking counterexample on action-dependent Turn-2
  feedback, we separated pure action-independent memory (`natural_memory`,
  proving a universal 50% zero-memory ceiling on balanced 2-regular rings) from
  interactive repair (`natural_dialogue_mem`, judged strictly via causal
  `zero_state` interventions) and hardened checkpoint resume with full
  `config_fingerprint` validation and inherited parameter-cache persistence.

### Stage 33 — Milestone 8 Foundation: Multi-Turn Evo-Devo, Compute Tracking & First 6-Arm Curriculum Factorial

Extended the three-timescale Evo-Devo engine ([evodevo.py](../substrate/evodevo.py),
[continual_worlds.py](../substrate/continual_worlds.py)) to natively support
multi-turn interactive `env` curricula (including `resize_state`), compute
efficiency tracking (wall-clock time, step-weighted mean parameters, peak
parameters, and approximate forward ops), and a reproducible 6-arm factorial
protocol (`--factorial-6arm`: final task vs. progressive 3-stage curriculum
crossed with static, Ribosome-in-DNA developmental, random-growth, and matched
`selection_only` control arms):

- **What we learned:** In the first 6-arm run on multi-turn grounded dialogue,
  multi-turn Ribosome-in-DNA organisms successfully grew causal circuits mid-life
  (evolving `sin` and spatial `shift` DNA motifs while using substantially fewer
  step-weighted parameters and ops than static curriculum networks). At the same
  time, the matched `selection_only` control cleanly exposed a validation-split
  familiarity trap (selected models beat controls on validation by fitting
  seen-combo pairs before reaching the true compositional belief-filter basin),
  giving a clear null verdict on the development-plus-curriculum interaction at
  short budgets and pinpointing 100%-unseen validation scenes as the next fix.

For all numerical tables, seeds, baseline comparisons, and negative runs across
Stages 1–33, see [Results reporting](results_reporting.md).
