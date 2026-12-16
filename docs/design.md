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

Build a system that starts from as little as possible and, through evolution,
can construct **any** artificial neural network structure by composing generic
parts and operations. That range runs from simple feed-forward networks to
convolutions, recurrent networks, transformers, and computational structures
nobody has designed yet.

Two outcomes would count as real success:

- **A novel architecture that excites the field.** Rebuilding a transformer
  from generic parts is interesting. Finding something genuinely better —
  faster, more general, or capable of new behaviour — is the real prize.
- **A network that learns natural language through grounded interaction**, in
  as natural an environment as possible, rather than passive next-token
  prediction over static text.

Improvements must be genuinely useful, not merely unusual: better learning
efficiency, stronger generalization, or new capabilities. Understanding *what*
evolved and *why* it works is part of the research.

### Principles

- **Total freedom, with one fixed boundary.** In the long run, only compute
  and size limits are fixed by the researcher. Topology, operations and their
  composition, interfaces, memory, learning rules, mutation policies,
  population structure, and eventually objectives are all meant to be
  evolvable. Temporary fixed choices in a milestone experiment are declared
  explicitly as limits of that experiment, never disguised as design principles.
- **Efficient expressiveness.** Being able to express an architecture "in
  principle" is not enough. The representation must express modern structures
  efficiently, which requires multi-dimensional tensors, shared weights,
  collections, reductions, sequential loops, and content-based routing built
  from generic parts — never named modules such as a supplied attention layer.
- **One base system.** Every capability is available and evolvable by default.
  Controlled comparisons disable a capability explicitly rather than hiding
  features behind opt-in flags.
- **No cheating and no scaffolding.** No task-specific structure, no hidden
  archive subsidies for target operations, no compound architecture macros
  masquerading as atomic rediscovery, and no curriculum or seeded solution that
  a claim cannot stand without.
- **Evolution finds structure; learning sets weights.** Evolution searches
  network topologies and learning rules. Lifetime learning sets weights, using
  gradient descent via automatic differentiation as the default engine.
- **Inheritance scale is an evolvable feature.** Offspring may inherit learned parent
  weights whenever that helps (with final confirmation always trained from
  scratch to verify genuine structural capability).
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
| **6. Natural language & environments** | Scale the same generic modality interface (`[L, V]` language, `[M, F]` perception) to natural perception and natural-language teachers | Generalization in realistic open-ended interactive environments |

## Key design decisions

- **Hardware & accelerator:** PyTorch on CPU using single-thread parallel
  worker processes across the M4 Pro's performance cores (~5× faster than MLX
  or GPU for small evolving graphs). Keeping all tasks and models pure batched
  PyTorch ensures a clean switch to GPU/MPS when natural-environment scales
  justify it.
- **Minimal generic primitive set (28 ops):** Covers sources, minimal
  arithmetic (`add`, `sub`, `mul`, `div`, `exp`, `log`, `sin`, `abs`, `sqrt`,
  `where`), tensor structure (`reshape`, `permute`, `concat`, `reduce`,
  `gather`, `shift`), `matmul`, control (`scan`, `call`, `stopgrad`), and
  basic conveniences (`linear`, `relu`, `tanh`). Rich activations (GCU,
  SiLU/Swish, GELU, SwiGLU, Maxout) are composed rather than hard-coded.
- **Purist pure-atomic mutation pool:** Multi-op architecture macros
  (`neighbourhood`, `bilinear`) are disabled by default (opt-in only via
  `--allow-compound-ops` for historical comparisons) so discoveries are
  genuinely assembled from atomic edits and evolved `call` modules.
- **Learning rules as ordinary graphs (`Graph.rule`):** Optimizers use the exact
  same 28 primitives with variable state count `K = 0..4` and lazy per-tensor
  RMS norms (`w_rms`, `g_rms`), enabled by default (`--no-evolve-rule` for
  fixed PyTorch Adam).
- **Op-name-free selection & proper scoring:** Validation selection uses the
  strictly proper, bounded `[0, 1]` Brier score (preventing overconfident logit
  outliers from discarding high-accuracy stepping stones) inside a True ALPS
  MAP-Elites archive keyed strictly by `(age_layer, param_band, node_band,
  max_rank, all_in)` with periodic Layer-0 restarts and viability-gated
  behavioral novelty — zero op names anywhere.
- **Generic modality streams for language:** Environments expose raw ordered
  token sequences `[L, V]` and shuffled perceptual feature sets `[M, F]` with
  zero ontology decoders or forced word-embedding tables, ensuring the exact
  same genome interface scales smoothly from Milestone 5a to Milestone 6.

### Open design questions

- **Pure-atomic multi-step search reliability:** Frozen v5 cleared pure-atomic
  reliability bars on unseen `grounded_rel` (`5/5`) and `content_lookup_keys`
  (`3/5`), while IID-validated `pattern` weight sharing remains unsolved
  (`0/5`) because dense memorizers score competitively on the IID validation
  split. Improving neutral stepping-stone search without smuggling in target
  priors remains an ongoing research direction alongside Milestone 5b.
- **Unbounded cyclic / adaptive computation:** Top-level graphs are currently
  DAGs with bounded `scan` loops. Cross-turn persistent memory and adaptive
  halting (e.g., for looped transformers and multi-turn dialogue) are planned
  for Milestone 5b+.
- **Natural-environment scaling:** Moving from one-hot words and object vectors
  to raw bytes/subwords, visual patches, and open-ended interactive teachers.

### Active un-hardcoding debt (planned removals)

Only compute and size limits (`max_nodes`, `max_parameters`, `max_scan_steps`,
`max_elements`, `MAX_RULE_STATES`, step budget) belong permanently on the
researcher side of the boundary. Every other fixed heuristic currently in the
codebase is treated as explicit technical debt with a concrete retirement path:

| Current fixed choice | Location | Planned removal / how it becomes evolvable or unnecessary | Target stage |
|---|---|---|---|
| ~~Fixed persistent memory shape `DIALOGUE_STATE_DIM = 8`~~ | [world.py](../substrate/world.py), [mutation.py](../substrate/mutation.py) | **Retired in Milestone 5b-3:** multi-turn cells start minimal (`D = 2`) and freely mutate persistent state width `D ∈ [1, 32]` via `resize_state` | **Done (M5b-3)** |
| ~~Lamarckian `evolve_inheritance = True` default~~ | [search.py](../substrate/search.py) | **Retired after M5b v3 A/B (`+27.8 pp`, 5/5 Darwinian wins):** pure Darwinian (`evolve_inheritance = False`) is now default for from-scratch architecture search (`--evolve-inherit` opt-in for future continual-lifetime deployment) | **Done (M5b-3)** |
| Fixed parent-selection mixture (`18 / 17 / 40 / 25%`) & ALPS cutoffs (`age <= 10, 30`, `age_gap = 25`) | [search.py](../substrate/search.py) | Replace hand-tuned mixture & restart thresholds with quantile/rank-based population dynamics or meta-evolved selection schedules | Milestone 6 prep |
| Fixed `parsimony = 0.0005 * nodes` tie-breaker | [search.py](../substrate/search.py) | Replace explicit node penalty with real wall-clock / FLOP compute-budget accounting (smaller graphs naturally buy more evaluations inside a fixed compute budget) | Milestone 6 |
| Fixed mutation step scales (`sigma = 0.30/0.45`, `0.5` residual wrap, `0.75` splice/merge) | [mutation.py](../substrate/mutation.py) | Fold per-genome mutation step-size & splice/merge weights into `Graph.op_weights` (self-adaptive evolution strategies) | Milestone 6 prep |
| Fixed `screen_steps = 250` & `verify_threshold = 0.95 * start_loss` | [search.py](../substrate/search.py) | Replace fixed screening fraction with adaptive successive halving driven directly by validation rank stability | Milestone 6 prep |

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

- [graph.py](../substrate/graph.py): tensor-graph IR, shape inference,
  compilation (`compile_graph`), weight inheritance, and JSON serialization.
- [training.py](../substrate/training.py): objective-agnostic gradient training
  (`loss_fn`), compiled `Graph.rule` execution, strictly proper `bounded_loss`
  (Brier score), and per-example validation losses.
- [mutation.py](../substrate/mutation.py): 18 pure-atomic structural operators,
  structural crossover, per-genome `op_weights`, and variable-state rule edits.
- [search.py](../substrate/search.py): True ALPS MAP-Elites, behavioral
  novelty, epsilon-lexicase selection, noisy-elite verification, and ablations.
- [rules.py](../substrate/rules.py): 9 verified optimizer witnesses and
  standalone learning-rule evolution.
- [world.py](../substrate/world.py) & [grounded.py](../substrate/grounded.py):
  Milestone 5a grounded relational world, scripted teacher, leakage controls,
  and tuned grounded vs. next-token baselines.
- [witnesses.py](../substrate/witnesses.py), [tasks.py](../substrate/tasks.py),
  [reachability.py](../substrate/reachability.py): hand-built architecture
  witnesses and synthetic rediscovery benchmarks.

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
