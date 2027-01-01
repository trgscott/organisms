# Design and research direction

[Project overview](../README.md) | [Design progression](design_progression.md) | [Results reporting](results_reporting.md) | [Noteworthy architectures](../examples/noteworthy.html)

This document states the ambition, principles, design decisions, risks, and
roadmap of the Organisms project in plain English. For the chronological story
of how the software substrate changed, see
[Design progression](design_progression.md). For all experimental numbers,
tables, ablations, negative runs, and retractions, see
[Results reporting](results_reporting.md).

## Long-term goals and design principles

### The goal

Build a system that starts from as little as possible and, through evolution
and within-lifetime development, can construct and adapt **any** artificial
neural computation — its **morphology, topology, developmental program, and
learning rules** — by composing generic parts and operations. That range runs
from simple feed-forward networks to convolutions, recurrent networks,
transformers, continually growing lifelong learners, and computational
structures nobody has designed yet.

Three connected outcomes would count as real success:

- **A novel discovered building block.** Rebuilding a transformer from generic
  parts is interesting. Discovering a genuinely better architecture,
  sub-structure, or learning rule — faster, more general, or capable of new
  behaviour at scale — is a major prize.
- **A general system of network growth and lifelong adaptation.** Compact,
  indirect DNA that unfolds its own morphology, topology, and plasticity over a
  continuous lifetime with minimal researcher priors — valuable as a paradigm
  and self-developing system in its own right, not merely as a factory for
  static blueprints.
- **Grounded interactive language.** An organism that learns natural language
  through perception, memory, and interaction in a changing environment — as
  natural an environment as possible — rather than passive next-token
  prediction over static text.

Improvements must be genuinely useful, not merely unusual: better learning
efficiency, stronger generalization, or new capabilities. Understanding *what*
evolved, *how* it develops, and *why* it works is part of the research.

### Principles

- **Total freedom, with one fixed boundary.** In the long run, only compute
  and size limits are fixed by the researcher. Morphology (compute primitives,
  temporal/state dynamics, and eventually spatial/embodied form), topology,
  interfaces, memory, developmental growth programs, learning rules (both
  gradient-based and gradient-free), mutation policies, population structure,
  and eventually objectives are all meant to be evolvable. Temporary fixed
  choices in a milestone experiment are declared explicitly as limits of that
  experiment, never disguised as design principles.
- **Efficient expressiveness & indirect encoding.** Being able to express an
  architecture "in principle" is not enough. The representation must express
  modern structures efficiently from generic parts — multi-dimensional tensors,
  shared weights, collections, reductions, sequential and iterative loops,
  reusable modules, and content-based routing, never named layers such as a
  supplied attention block. To scale to large brains without searching over
  millions of individual edges, developmental rules and blueprints belong
  inside DNA while base tensor physics stays fixed outside it.
- **One base system.** Every capability is available and evolvable by default
  (including both backpropagation and gradient-free plasticity inside the same
  learning-rule representation). Controlled comparisons disable a capability
  explicitly rather than hiding features behind opt-in flags.
- **No cheating and no scaffolding.** No task-specific structure, no hidden
  archive subsidies for target operations, no compound architecture macros
  masquerading as atomic rediscovery, and no curriculum or seeded solution that
  a claim cannot stand without.
- **Three timescales: Evolution → Development → Learning.** Cross-generational
  **Evolution** is pure Darwinian (fresh weights at birth, co-evolving compact
  seeds, learning rules `Graph.rule`, developmental controllers
  `Graph.dev_rule`, and genome-encoded developmental blueprints
  `Graph.dev_motifs`). **Development** grows, prunes, and specializes structure
  while consolidating synaptic plasticity *within* one continuous lifetime via
  function-preserving edits. **Learning** updates weights and working memory
  rapidly via evolved plasticity rules (backpropagation, local Hebbian/surprise
  signals, or purely gradient-free updates).
- **Weight inheritance is opt-in, not default.** Our Milestone 5b v3 A/B proved
  that Lamarckian weight inheritance across generations hurts from-scratch
  architecture search (`-27.8 pp`, 0/5 paired wins) by letting poor topologies
  hoard free gradient steps. Pure Darwinian screening (`evolve_inheritance =
  False`) is now default; `--evolve-inherit` remains available for explicit A/B
  checks, while within-lifetime continuity is handled by Evo-Devo.
- **Search is open.** Crossover, quality-diversity, age-layered populations,
  behavioral novelty, evolved mutation policies, and horizontal sharing of
  evolved modules are all in scope.
- **Language through grounded interaction.** Generating one token at a time is
  fine; relying on passive next-token prediction as the central learning signal
  is not the aim. We start with a scripted teacher in a grounded world and
  stage upward toward natural perception and natural language.
- **Fast exploration, strict confirmation.** Explore informally and quickly.
  Confirm any claim only under pre-declared budgets, numeric pass criteria,
  held-out tests, fair tuned baselines, and matching no-selection controls.
  Negative results and retractions are recorded openly.

## Research roadmap

| Milestone | Aim | Evidence required |
|---|---|---|
| **1. Unified substrate** | One gradient-trainable tensor-graph genome with all capabilities evolvable by default | Correct execution, gradient checks, pure-atomic reachability of all 28 primitives |
| **2. Expressiveness witnesses** | Hand-built reference architectures and optimizers from the generic parts (never given to search) | Witnesses match PyTorch/reference implementations to `< 1e-10` |
| **3. Rediscovery** | Pure-atomic evolution rebuilds weight sharing and content-based attention from scratch | Pre-declared pass rate on fresh seeds vs. no-selection controls; ablations prove the mechanism is used |
| **4. Advantage** | An evolved structure beats properly validation-tuned hand-designed baselines at equal training budget | Confirmed on fresh seeds against tuned single-paradigm and hybrid baselines |
| **5a. Grounded comprehension** | Agents learn compositional relational language and unseen vocabularies from a scripted teacher | Unseen combinations & untouched vocabularies, zero leakage, syntax controls, fair comparison against a tuned next-token baseline |
| **5b. Grounded production & multi-turn worlds** | Agents act over multi-turn state-changing worlds and produce grounded language back to a teacher/listener | Communicative success & interactive repair without corpus next-token likelihood |
| **External scaling & transfer** | Distill evolved architectures and learning rules and test them on harder scaled worlds and neutral external benchmarks (MQAR, ListOps, GPT, CIFAR-10) | Matched-parameter gains or parity against strongly tuned standard baselines |
| **6-1. Natural sensory modalities** | Scale the exact same generic interface (`[L, V]` raw characters, `[M, F]` raw noisy RGB patches) without tokenizers or explicit `(x, y)` coordinates | Grounded generalization on unseen combos & phrasings with full modality/order controls vs. tuned ViT-VLM baselines |
| **6-2. Causal Evo-Devo** | Evolve coupled learning (`Graph.rule`) and developmental growth/consolidation (`Graph.dev_rule`) programs operating within one continual lifetime | Evolved `dev_rule` causally beats Static Evolution, `no_dev`, and `random_growth` on zero-replay continual shifts (symbolic + raw RGB/char) |
| **6-3. Gradient-free & discrete-reward plasticity** | Extend `Graph.rule` with lazy `backward()`, global `(loss, loss_delta)`, and same-shape local Hebbian correlation $H = \frac{1}{B} X^\top Y$ so evolution can discover non-backprop (3-factor Hebbian, zeroth-order perturbation) or hybrid learning rules | Expressiveness witnesses (Oja, 3-factor Hebbian, SPSA/MeZO) match references to `< 1e-10`; evolved gradient-free or hybrid rules train on non-differentiable discrete-action worlds without Gumbel-Softmax or differentiable listeners |
| **7. Unified open-ended grounded organisms** | Combine natural perception/chars (6-1), atomic Evo-Devo growth (6-2), and evolved credit assignment (6-3) in multi-turn physical worlds at larger accelerator scale | Sustained continual grounded language & interactive skill acquisition in rich open-ended environments |

## Key design decisions

- **Hardware & accelerator:** PyTorch on CPU using single-thread parallel
  worker processes across the M4 Pro's performance cores (~5× faster than MLX
  or GPU for small evolving graphs). Keeping all tasks and models pure batched
  PyTorch ensures a clean switch to GPU/MPS when natural-environment scales
  justify it.
- **Minimal generic primitive set (29 ops):** Covers sources, minimal
  arithmetic (`add`, `sub`, `mul`, `div`, `exp`, `log`, `sin`, `abs`, `sqrt`,
  `where`), tensor structure (`reshape`, `permute`, `concat`, `reduce`,
  `gather`, `shift`), `matmul`, control (`scan`, `call`, **`loop`** with
  optional differentiable PonderNet adaptive halting, `stopgrad`), and basic
  conveniences (`linear`, `relu`, `tanh`). Rich activations (GCU, SiLU/Swish,
  GELU, SwiGLU, Maxout) and looped/universal architectures are composed rather
  than hard-coded.
- **Purist pure-atomic mutation pool:** Multi-op architecture macros
  (`neighbourhood`, `bilinear`) are disabled by default (opt-in only via
  `--allow-compound-ops` for historical comparisons) so discoveries are
  genuinely assembled from atomic edits and evolved `call` modules.
- **Learning & developmental rules as ordinary graphs (`Graph.rule`, `Graph.dev_rule`, `Graph.dev_motifs`):**
  Optimizers (`Graph.rule`, unified 10-base signature exposing `w, g, step,
  progress, w_rms, g_rms, loss, loss_delta, hebb, post_sq` + `K = 0..4` carried
  states, with lazy `backward()` skipping when `g` is unused), within-lifetime
  developmental controllers (`Graph.dev_rule`, parameter-free, 7 local telemetry
  inputs → `(grow_score, op_logit, consolidate_logit)`), and genome-encoded
  developmental motif blueprints (`Graph.dev_motifs`, `--ribosome`) are all
  ordinary 29-primitive tensor graphs.
- **Op-name-free selection, proper Brier & ecological action fitness:**
  Search runs inside a 100% debt-free True ALPS MAP-Elites archive (uniform
  4-way symmetric parent selection, `top_k = sqrt(|P|)`, `O(sqrt(G))` geometric
  ALPS layers, `parsimony = 0.0`, adaptive successive halving, zero op names
  anywhere). Synthetic/early tasks use strictly proper bounded Brier loss;
  hard raw-sensory grounded worlds also support `--ecological-fitness`
  (`(1 - valid_accuracy) + 0.1 * bounded_loss`) after Milestone 6-2 exposed a
  sharp-logit calibration trap where uncalibrated OOD loss penalized higher-accuracy
  models.
- **Generic modality streams for language:** Environments expose raw ordered
  sequences `[L, V]` (word tokens or raw ASCII characters) and shuffled
  perceptual sets `[M, F]` (object vectors or raw `24×24×3` RGB pixel patches)
  with zero ontology decoders or forced tokenizers, ensuring the exact same
  genome interface scales seamlessly from Milestone 5a through Milestone 6.

### Dimensions of architectural & biological freedom (living framework)

To avoid conflating **morphology** (what units and bodies are made of, their
geometry, and their dynamics) with **topology** (how units are wired and routed),
we track freedom across six distinct, non-exhaustive dimensions — noting
honestly what is currently flexible in **Evolution** vs. **Development** vs.
**not yet modeled**:

| Dimension | What it covers | Evolution today | Development today | Honest blind spots / not yet modeled |
|---|---|---|---|---|
| **1. Compute primitives** *(intra-cell morphology)* | Arithmetic, nonlinearities, stochasticity (`noise`), local projections | High (all 29 generic ops freely composable in `Graph`, `rule`, `dev_rule`) | Moderate (`--ribosome` `Graph.dev_motifs` lets Development evolve and stamp arbitrary compute motifs from DNA; default mode uses 8 atomic ops) | Developmental motifs currently disallow nested `scan`/`loop`/`call` inside a motif |
| **2. State & temporal dynamics** *(event / neural dynamics)* | Recurrence (`scan`), persistent cross-turn state (`resize_state`), continuous vs. discrete/spiking dynamics | Moderate (synchronous discrete-time `scan` + evolvable state width `D`; spiking threshold/reset can be emulated via `where`, not native) | None yet (cannot grow `scan` loops or state width mid-lifetime) | True **spiking / event-driven** asynchronous neurons, membrane time constants, continuous-time ODEs, and neuromodulatory compartments |
| **3. Spatial & physical morphology** *(geometric & embodied form)* | Tensor geometry (rank, widths, spatial shifts, pooling) **and** physical space (wiring length, sensory/motor body geometry) | High for tensor geometry; **0% for physical space** | Low (`atomic_shift` + Net2WiderNet `atomic_widen`; no mid-lifetime rank/axis change) | Spatial embedding with distance-dependent wiring cost/delay; evolvable sensorimotor morphology (saccades, variable crops, embodied bodies) |
| **4. Wiring & control flow** *(topology)* | Connectivity, branching/merging, weight sharing, modular reuse (`call`), dynamic routing (`matmul`, gating), iterative depth & halting (`loop`) | High for DAGs + bounded `scan` (`≤ 32`) + weight-tied / PonderNet adaptive-halting **`loop`** (`1..8` steps) | Moderate (residual insertion, coupling, prototype gating, near-zero branch pruning) | Unbounded arbitrary cyclic graphs (outside bounded `loop`/`scan`); arbitrary mid-lifetime edge rewiring |
| **5. Credit assignment & plasticity** *(learning dynamics)* | Weight-update rules (`Graph.rule`): backprop, hybrid surprise/Hebbian, pure zero-`backward()` rules | High (unified 10-base `Graph.rule` across all entry points, `K = 0..4` states) | Plasticity gating (`keep_p`) via `Graph.dev_rule` | Elementwise per-parameter updates only; no arbitrary multi-phase energy relaxation (Equilibrium Propagation / Predictive Coding) yet |
| **6. Developmental morphogenesis** *(growth & consolidation rules)* | `Graph.dev_rule` transforming dimensions 1–5 *during* one lifetime from local telemetry | Free evolution of parameter-free `Graph.dev_rule` | Function-preserving growth, pruning, and critical-period consolidation | Fixed checkpoint cadence (`dev_interval`), uniform `keep_p` across prior weights, narrow reach into dimensions 1–3 |

### Indirect encoding & the "ribosome-in-DNA" principle (long-term scaling)

Our genomes are currently **hybrid**: birth topology (`Graph.nodes`) is mostly
direct, while `call`/`scan`/`loop` bodies provide temporal/modular reuse and
`Graph.dev_rule` provides lifetime developmental compression (e.g. a 42-param
birth seed unfolding into a 1,230-param continual adult). Scaling to much larger
networks without searching directly over millions of edges requires deeper
**indirect encoding** — guided by a biological separation between **physics**
and the **developmental ribosome**:

- **Keep base physics fixed outside DNA:** The 29 tensor primitives, shape
  rules, and conservation laws (`graph.py`) stay fixed outside the genome;
  mutating the lowest-level interpreter causes infinite regress and near-100%
  lethal pleiotropy (just as biology's core genetic code and chemical physics
  stay frozen).
- **Move the developmental ribosome inside DNA (`Graph.dev_motifs`, implemented in M7):**
  Rather than hard-coding growth templates in Python, `--ribosome` moves
  developmental motif blueprints directly into `Graph.dev_motifs` (seeded with
  2 minimal maternal motifs `dm0`, `dm1` at generation 0), co-evolving across
  4 peer subsystems (`arch`, `rule`, `dev_rule`, `dev_motifs` — including gene
  duplication and harvesting evolved `Body` modules into developmental DNA)
  while Python enforces only the universal physics of bit-exact `0.00e+00`
  zero-init residual expression (`s + alpha * call(motif, s[, ctx])`).
- **Longer-term generative encodings (Milestone 7+):** Iterated `loop` bodies
  open a direct path to **Neural Cellular Automata / GRN** cell-division
  programs and coordinate-based **Hypernetworks** that unfold compact evolved
  DNA into large modular phenotypes.

### Documentation roles (standing convention)

To keep the repository readable as it grows, each document has a strict,
non-overlapping role:

- **[README.md](../README.md):** Plain-English front door — goals, conceptual
  overview, headline status, and quick start. No walls of benchmark numbers.
- **[docs/design.md](design.md):** Living blueprint — principles, roadmap,
  freedom taxonomy, design decisions, open conceptual questions, and evidence
  standards.
- **[docs/design_progression.md](design_progression.md):** Plain-English
  conceptual history of *what problems we hit, what design changes we made, and
  why*. Avoids repeating raw percentages, seed IDs, or JSON logs.
- **[docs/results_reporting.md](results_reporting.md):** Single source of truth
  for all empirical numbers, tables, seeds, JSON archives, baseline
  comparisons, ablations, negative runs, and retractions.
- **[examples/noteworthy.html](../examples/noteworthy.html):** Visual gallery
  explaining the most interesting evolved architectures and learning rules.

### Open design questions

- **Multi-stage & natural-modality Evo-Devo (`M6-2` → `M7`):** Evo-Devo and
  Ribosome-in-DNA (`Graph.dev_motifs`) now clearly beat static evolution and
  continual Transformers on 2-stage conflicting symbolic shifts, and distilled
  boundary-free prototype routing works strongly on 0%-replay continual
  CIFAR-10. Scaling evolved developmental programs cleanly to 3+ continual
  stages and conflicting raw-RGB shifts under practical search budgets remains
  open.
- **Persistent cross-turn raw-RGB memory & visual binding (`M6-1` / `M7`):**
  Pure-atomic evolution already beats a multi-turn ViT baseline on two-turn
  raw-RGB interactive repair, but ablations show both evolved models and the
  ViT repair reactively from Turn 2's visual cursor rather than fusing Turn-1
  memory. Designing and solving genuinely memory-required raw-RGB dialogue —
  and closing the gap to ViT baselines on flat raw-RGB comprehension — remains
  open.
- **Gradient-free scaling, multi-head co-adaptation & IID generalization:**
  Pure zero-`backward()` evolution already beats tuned SPSA on small
  non-differentiable discrete-reward tasks, while high-dimensional
  zero-backprop continual learning, 3-head bidirectional clarification, and
  IID-validated sequence order generalization remain open frontiers.

### Active un-hardcoding debt (planned removals)

Only compute and size limits (`max_nodes`, `max_parameters`, `max_scan_steps`,
`max_elements`, `MAX_RULE_STATES`, step budget) belong permanently on the
researcher side of the boundary. Every other fixed heuristic currently in the
codebase is treated as explicit technical debt with a concrete retirement path:

| Current fixed choice | Location | Planned removal / how it becomes evolvable or unnecessary | Target stage |
|---|---|---|---|
| ~~Fixed persistent memory shape `DIALOGUE_STATE_DIM = 8`~~ | [world.py](../substrate/world.py), [mutation.py](../substrate/mutation.py) | **Retired in Milestone 5b-3:** multi-turn cells start minimal (`D = 2`) and freely mutate persistent state width `D ∈ [1, 32]` via `resize_state` | **Done (M5b-3)** |
| ~~Lamarckian `evolve_inheritance = True` default~~ | [search.py](../substrate/search.py) | **Retired after M5b v3 A/B (`+27.8 pp`, 5/5 Darwinian wins):** pure Darwinian (`evolve_inheritance = False`) is now default for from-scratch architecture search (`--evolve-inherit` opt-in for future continual-lifetime deployment) | **Done (M5b-3)** |
| ~~Fixed parent-selection mixture (`18 / 17 / 40 / 25%`) & ALPS cutoffs (`age <= 10, 30`, `age_gap = 25`)~~ | [search.py](../substrate/search.py) | **Retired in Step 6a-2:** uniform 4-way symmetric parent selection across evolutionary roles, `top_k = sqrt(|P|)`, and budget-scaled `O(sqrt(G))` geometric ALPS layers (`age < age_gap`, `< 3 * age_gap`) | **Done (M6a-2)** |
| ~~Fixed `parsimony = 0.0005 * nodes` tie-breaker~~ | [search.py](../substrate/search.py) | **Retired in Step 6a:** default `parsimony = 0.0` (compact graphs remain protected via `_node_band` archive diversity and explicit `max_nodes`/`max_parameters` compute boundaries, zero artificial loss penalty) | **Done (M6a)** |
| ~~Fixed mutation step scales (`sigma = 0.30/0.45`, `0.5` residual wrap, `0.75` splice/merge)~~ | [mutation.py](../substrate/mutation.py) | **Retired in Step 6a:** self-adaptive `_meta_sigma`, `_meta_const_sigma`, `_meta_p_residual`, and `_meta_p_splice` now evolve & recombine per genome inside `Graph.op_weights` | **Done (M6a)** |
| ~~Fixed `screen_steps = 250` & `verify_threshold = 0.95 * start_loss`~~ | [search.py](../substrate/search.py) | **Retired in Step 6a-2:** zero-threshold `verify_threshold = start_loss` (`< start_loss`) and adaptive successive-halving screening (`steps // 4`, automatically doubling rung if `< 50%` of promoted candidates confirm at full `steps`) | **Done (M6a-2)** |
| ~~Fixed 3-template mid-lifetime growth operators (`residual_mlp`, `residual_shift`, `residual_couple`)~~ | [evodevo.py](../substrate/evodevo.py) | **Retired in Milestone 6-2b:** decomposed into 5 bit-exact (`0.00e+00`) function-preserving atomic developmental edits (`atomic_linear`, `atomic_unary`, `atomic_shift`, `atomic_call_reuse`, pure-bilinear `atomic_couple`) paired with 10-base `Graph.rule` | **Done (M6-2b)** |
| ~~Backpropagation (`value.backward()`) as the only within-lifetime weight-update signal~~ | [training.py](../substrate/training.py), [graph.py](../substrate/graph.py), [rules.py](../substrate/rules.py) | **Retired in Milestone 6-3:** backward-compatible 10-base `Graph.rule` (`+ loss, loss_delta, hebb, post_sq`), lazy `_rule_uses_grad` skipping `value.backward()` completely when `g` is unused, zero-overhead local linear Hebbian hooks, 3 verified `< 1e-10` gradient-free witnesses (`Oja`, `3-factor Hebbian`, `SPSA`), and pure gradient-free evolution (`--mode discrete_gf`) on non-differentiable hard-`argmax` discrete rewards | **Done (M6-3)** |

### Remaining subtle researcher priors (post-M6-3 audit)

With all 8 major debt items above retired, a repository-wide code audit identified
six smaller, genuine remaining priors that we track openly rather than pretending
the system is completely prior-free:

| Remaining subtle prior | Location | Honest nature & future un-hardcoding path |
|---|---|---|
| `adam_rule(1e-2)` starter in architecture & Evo-Devo search | [search.py](../substrate/search.py), [evodevo.py](../substrate/evodevo.py) | Supplies a strong starting optimizer instead of starting at `sgd_rule` or `hebbian_start_rule` (though `rules.py` shows Adam-class optimizers are reachable from SGD) |
| ~~Deterministic missing-input preference in `atomic_couple`~~ & 5-node residual contraction | [evodevo.py](../substrate/evodevo.py) | **Missing-input preference retired in M6-2c:** `atomic_couple` now samples uniformly across absent inputs and existing nodes (quantifying the prior's exact ~15–20 pp search-reliability boost while still reaching `66.6%` / `+48.8 pp > no_dev` unbiased); decomposing the 5-node contraction so `dev_rule` selects the source edge directly remains open |
| Fixed developmental cadence (`dev_interval = steps // 8`, `max_growths = 6`), `op_logit` bins, & `sigmoid(-c)` plasticity floor `0.01` | [evodevo.py](../substrate/evodevo.py) | Fixed checkpoint spacing and consolidation mapping; eventually `dev_rule` can output continuous step-interval / per-edge plasticity directly |
| Fixed `batch = 64`, Xavier init on `linear`, & `early_stop` (`0.99/0.97 * chance`) | [graph.py](../substrate/graph.py), [training.py](../substrate/training.py) | Convenient training defaults; `Param.std`/`mean` on `linear` and minibatch size are not yet evolvable |
| ~~Standalone `rules.py` legacy heuristics (`parsimony = 0.002`, `60/40%`, `0.65 * start_loss`)~~ & `all_in` multi-input niche in `search.py` | [rules.py](../substrate/rules.py), [search.py](../substrate/search.py) | **`rules.py` migrated to `parsimony = 0.0`, 50/50 top-$\sqrt{|P|}$, and `< start_loss` in M6-2c;** `all_in` in `search.py` still explicitly protects multi-stream graphs |
| Bounded `loop` (`max_steps = 8`) & `scan` (`max_scan_steps = 32`) instead of arbitrary cyclic graphs | [graph.py](../substrate/graph.py) | `loop` + PonderNet adaptive halting lifted fixed-depth DAG limits; arbitrary unbounded cyclic computation remains deferred to Milestone 7+ |

### Active frontier: Evolution into Development (Evo-Devo & Ribosome-in-DNA)

With all 8 major debt items above retired, [evodevo.py](../substrate/evodevo.py)
implements the **three-timescale** substrate:
1. **Evolution** (across lifetimes, pure Darwinian): co-evolves a compact birth
   seed + 10-base `Graph.rule` (weight plasticity) + `Graph.dev_rule`
   (regulatory growth/consolidation timing) + `Graph.dev_motifs` (genome-encoded
   developmental motif blueprints under `--ribosome`), all in the exact same 29
   generic primitives.
2. **Development** (within one continual lifetime): bit-exact (`0.00e+00`)
   function-preserving growth — either via 8 atomic primitives (including
   Net2WiderNet `atomic_widen` and Hebbian `atomic_proto_branch`) or via
   universal Ribosome-in-DNA motif expression (`s + alpha * call(motif, s[, ctx])`)
   — plus safe `prune_unused_branch` pruning and critical-period synaptic
   consolidation (`plasticity[k] *= sigmoid(-consolidate_logit)`), preserving
   100% of surviving weights and optimizer state.
3. **Learning** (fast within-lifetime weight & working-memory updates, backprop,
   hybrid surprise/Hebbian, or pure zero-`backward()`).

For all Evo-Devo confirmation tables, ablations, and Ribosome-in-DNA results,
see [Results reporting](results_reporting.md).

## Risks

- **Compute vs. search space:** Pure-atomic search over 18+ operators with
  gradient training inside every evaluation is compute-intensive; laptop-scale
  budgets can leave multi-step discoveries rare even when reachable.
- **Basin entrenchment & neutral valleys:** Multi-step structures (like 2-hop
  unseen-vocabulary induction heads or atomic attention) often traverse neutral
  or slightly worse intermediate edits before paying off.
- **Hidden priors & task exploits:** Evolution reliably discovers unintended
  shortcuts (slot masking, scene-symmetry leakage, IID bigram memorization).
  Every task requires explicit negative controls and genome inspection.
- **Overfitting search to dev benchmarks:** Tuning search against every task
  hides overfitting. At least one benchmark (`grounded_rel`) is kept strictly
  unseen during search development and evaluated only under frozen protocols.

## The substrate

Active code lives in [substrate/](../substrate/):

- [graph.py](../substrate/graph.py): 29-primitive tensor-graph IR (including
  weight-tied / PonderNet `loop`), shape inference, compilation
  (`compile_graph`, `compile_graph_with_local_stats`), `Graph.dev_rule` &
  `Graph.dev_motifs`, and JSON serialization.
- [training.py](../substrate/training.py): objective-agnostic training (`loss_fn`
  / `env`), unified 10-base `Graph.rule` execution with lazy `backward()`
  skipping & local Hebbian hooks, strictly proper `bounded_loss`, and
  per-example validation losses.
- [mutation.py](../substrate/mutation.py): 19 pure-atomic structural operators
  (including `loop_wrap`), structural crossover, self-adaptive `op_weights`,
  `resize_state`, and variable-state / gradient-free rule edits.
- [search.py](../substrate/search.py) & [evo_common.py](../substrate/evo_common.py):
  100% debt-free True ALPS MAP-Elites, shared hall/ALPS/checkpointing
  infrastructure (`EvalJob`/`EvoDevoJob`, atomic resumable checkpoints),
  behavioral novelty, epsilon-lexicase selection, ecological fitness, matched
  `selection_only` and `random_walk` controls, noisy-elite verification, and
  rule-preserving causal ablations (including `without_loop`).
- [rules.py](../substrate/rules.py): 12 verified optimizer witnesses (9 backprop
  + 3 zero-`backward()` gradient-free: `Oja`, `3-factor Hebbian`, `SPSA`) and
  standalone backprop & discrete-reward gradient-free rule evolution.
- [world.py](../substrate/world.py) & [grounded.py](../substrate/grounded.py):
  Milestone 5a/5b grounded comprehension, communicative production, 2-turn
  interactive repair, bidirectional clarification, leakage controls, and tuned
  grounded vs. next-token baselines.
- [scaling.py](../substrate/scaling.py), [external_bench.py](../substrate/external_bench.py) & [continual_bench.py](../substrate/continual_bench.py):
  12–16 object noisy 2-hop/2-turn scaling audit, neutral external MPS benchmarks
  (MQAR, ListOps, 808k TinyShakespeare GPT, 1.04M CIFAR-10 ResNet), and 0%-replay
  continual-learning audit (Split-CIFAR-10 Task-IL/Class-IL & Domain-IL CIFAR-10
  with boundary-free `surprise_proto_evodevo`, `EWC`, `SI`, and `LwF`).
- [natural_world.py](../substrate/natural_world.py): Milestone 6-1/7 raw noisy
  `24×24×3` RGB visual patches (`[16, 108]`) + raw character-level English
  (`[48, 28]`) grounded comprehension (`natural_vision_lang`), 2-turn physical
  repair (`natural_dialogue`), and cursor-free memory-required dialogue
  (`natural_dialogue_mem`), witnesses, and tuned `ViTVLM` / `MultiTurnViTVLM`
  baselines.
- [evodevo.py](../substrate/evodevo.py) & [continual_worlds.py](../substrate/continual_worlds.py):
  three-timescale Evo-Devo engine (`Graph.dev_rule`, Ribosome-in-DNA
  `Graph.dev_motifs`, 8 bit-exact atomic growth ops incl. `atomic_widen` &
  `atomic_proto_branch`, `prune_unused_branch`, critical-period consolidation,
  and causal ablations) paired with staged continual worlds and Transformer
  baselines.
- [witnesses.py](../substrate/witnesses.py), [tasks.py](../substrate/tasks.py),
  [reachability.py](../substrate/reachability.py): hand-built architecture
  witnesses (including `looped_pointer_chasing`) and synthetic rediscovery /
  `multihop` OOD depth benchmarks.

For the full chronological history of how this substrate evolved, read
[Design progression](design_progression.md). For all experimental results,
baselines, and confirmation status, read
[Results reporting](results_reporting.md).

## Evidence standards

Exploration is informal and labelled as such. A result is confirmed only under
a protocol written down **before** running:

- Declared budget, numeric pass threshold, and matching no-selection control.
- Parents and winners chosen strictly on validation; held-out data never selects.
- Baselines given fair validation tuning at equal training budget.
- No post-hoc budget extensions, threshold tweaks, or code changes between runs.
- Numerical failures counted as failures; means reported ahead of single peaks.
- Hand-built witnesses reported as expressiveness, never as discovery.
- **Strict publication bar:** We do not treat small-scale synthetic milestones as
  paper-worthy on their own. A development warrants a peer-reviewed research
  paper only when it combines: (1) a genuinely novel capability, mechanism, or
  scientific finding, (2) verified scaling or external generality against
  strongly tuned modern baselines, (3) pre-declared multi-seed reliability with
  airtight negative controls and ablations, and (4) a clear insight that
  meaningfully shifts how researchers think about architecture search,
  optimization, or grounded language.
