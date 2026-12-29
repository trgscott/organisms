# Organisms

**Can evolution build any neural network architecture — and learn language through
grounded interaction — starting from generic parts and almost no built-in
priors?**

Organisms is an open-ended machine learning research project exploring two
long-term ambitions:

1. **Unconstrained architectural evolution.** Start from the smallest valid
   network and evolve *any* neural computation — feed-forward nets,
   convolutions, recurrent networks, transformers, and structures nobody has
   designed yet — by composing generic tensor primitives rather than assembling
   pre-built blocks like `Conv2d` or `MultiHeadAttention`.
2. **Grounded interactive language.** Learn natural language in as natural an
   environment as possible through grounded interaction with a teacher, rather
   than passive next-token prediction over static text. A key question is whether this will result in scientifically interesting and new scalable architectures.

**Neither ambition has been achieved yet.** This repository is an active,
openly audited research workspace: negative runs, hidden-bias audits, and
retracted claims are recorded alongside breakthroughs.

---

## How it works

Active development lives in [substrate/](substrate/):

- **One generic tensor-graph genome:** Every network is a computation graph
  over arbitrary-rank PyTorch tensors built from **29 generic primitives**
  (arithmetic, reshaping, shifting, reductions, matrix multiplication,
  sequential `scan` loops, reusable `call` modules, and weight-tied /
  PonderNet adaptive-halting **`loop`** iteration). No named neural layers are
  supplied.
- **Three timescales — Evolution → Development → Learning:** Pure Darwinian
  evolution mutates and recombines birth topologies using **18 pure-atomic
  operators** (zero compound macros by default), `Graph.dev_rule` governs
  function-preserving within-lifetime structural growth and synaptic
  consolidation, and PyTorch automatic differentiation trains weights inside
  each lifetime.
- **Everything is evolvable by default:** Layer widths, persistent state widths
  (`resize_state`), per-genome self-adaptive mutation policies, callable
  sub-modules, **learning rules (`Graph.rule`)**, and **developmental rules
  (`Graph.dev_rule`)** are all ordinary 28-primitive graphs (`--evolve-inherit`
  remains opt-in after pure Darwinian screening beat inherited screening 5/5).
- **100% debt-free search & controls:** Selection uses an op-name-free True
  ALPS archive (uniform 4-way symmetric parent roles, `O(√G)` ALPS layers,
  `parsimony = 0.0`, adaptive successive halving), behavioral novelty, and
  bounded Brier or ecological action fitness (`--ecological-fitness`) — judged
  on held-out splits, causal ablations, tuned baselines, and paired controls.

---

## Where the project stands

- **Expressiveness is verified:** All 5 canonical architecture families and 9
  textbook optimizers (including `AdamW`, `Lion`, `LARS`, and `LAMB`) are
  hand-built as witnesses from the same 28 primitives and verified to `< 1e-10`.
- **Pure-atomic reliability clears on 5a grounded language, attention & 5b multi-turn repair (`grounded_prod` & `pattern` still open):**
  Under pure-atomic defaults (zero macros, zero op-named niches, equal 4M-step
  budget with matching controls), evolution has cleared **`5/5` strict passes on
  unseen `grounded_rel`** (**81.5%** vs **70.2%** control, **+47.2 pp** vs
  **+9.9 pp** syntax drop, median **162 parameters** — 247× smaller and +25.2 pp
  higher than our tuned 40k `MultimodalTransformer`), **`3/5 ≥ 90%` on
  content-based attention** (**72.5%** vs **44.9%** control, discovering 16-node
  **Tropical Max-Plus Attention** at `99.1%`), and   **`3/5` strict passes on 2-turn state-changing interactive repair (`grounded_dialogue`)** (**61.8%** vs
  **44.0%** control, discovering an **Additive Log-Odds Bayesian Belief Filter**
  hitting **`94.2%`** / **`92.7%`** repair-only vs `55.8%` for a 40k
  `MultiTurnTransformer`). On communicative language production
  (`grounded_prod`, zero target text), pure Darwinian screening (`--no-inherit`)
  beat inherited screening on **5/5 paired seeds (+27.8 pp)**, averaging
  **`57.3%`** vs **`30.3%`** control (beating the 39k communicative Transformer
  `53.1%`) and discovering a **1,033-param speaker + co-evolved `RMS-Modulated
  Adam`** (`v_t ← 0.999 v + 0.001 g² · g_rms`) hitting **`82.4%`** (`75.5%`
  ambiguous twins, **`+48.7 pp` over PyTorch Adam**). Pure Darwinian screening
  and evolvable persistent state width (`resize_state`) are now defaults; 3/5
  reliability on `grounded_prod` (`1/5`), bidirectional `grounded_clarify`
  (`0/5`, `33.1%` vs `30.1%` ctrl), and IID-validated `pattern` (`0/5`) remain
  open frontiers.
- **Scaling audit confirms 3 evolved mechanisms beat 103k–105k 3-layer Transformers at 10×–58× fewer parameters:**
  On 12–16 object `6×6` noisy 2-hop & 2-turn worlds (`8k–12k` examples,
  [scaling.py](substrate/scaling.py)), generalized **MLP-Mixer Outer-Product**
  (`92.9%`, 9k params) and **Zero-Softmax Tropical Attention** (`91.1%`, 9.8k
  params) both beat a tuned 103k 3-layer Transformer (`90.2%`), while **Additive
  Log-Odds Belief Filtering** (`95.1%`, 1.8k params) beat a 105k CLS-memory
  Transformer (`81.8%`) — and transplanting its per-object belief state into the
  40k Transformer lifted it to `99.1%`. On **neutral external benchmarks**
  ([external_bench.py](substrate/external_bench.py), exact matched params,
  cosine schedule on MPS), **Zero-Softmax Tropical Attention** formed MQAR
  induction heads **2×–6× faster** than Softmax (`99.4%–100.0%` by step `600`),
  matched ListOps (`29.8%` vs `29.3%` OOD), and matched **808k TinyShakespeare
  Causal GPT** (`val 1.5017` vs `1.5059`, `test 1.7646` vs `1.7557`, zero
  `softmax`/`exp`), while cosine-scheduled **`RMS-Modulated Adam`** beat tuned
  `AdamW` and `Lion` on **both** TinyShakespeare 808k GPT (`1.7424` vs `1.7569`)
  and **CIFAR-10 1.04M ResNet** (`88.49%` vs `88.29%`).
- **Milestone 6-1 & 6-2 (100% debt-free search, raw `24×24×3` RGB + raw char English, and Evo-Devo):**
  All 6 non-compute search heuristics in [docs/design.md](docs/design.md) are
  now retired (self-adaptive mutation meta-params, `parsimony = 0.0`, uniform
  4-way symmetric parent selection, `O(√G)` ALPS layers, adaptive successive
  halving). In [natural_world.py](substrate/natural_world.py) (`[16, 108]` noisy
  RGB patches + `[48, 28]` raw character-level English, zero tokenizers or
  `(x, y)` inputs) and [evodevo.py](substrate/evodevo.py) (`Graph.dev_rule` +
  bit-exact `0.00e+00` function-preserving mid-lifetime growth), diagnosing a
  **sharp-logit calibration trap** and switching to ecological action fitness
  unlocked a **15-node, 2,529-param Dual-Stream Bilinear Patch-Gram VLM**
  (`38.9%` combined OOD, `-30.3 pp` world-only, `-18.6 pp` word-order, `-17.3 pp`
  char-order — zero nonlinearities, 21× smaller than 54k `ViTVLM` `42.0%`) and
  jumped flat `natural_vision_lang` to **`39.7%` / `41.3%` Adam** (`32.2%` vs
  `27.2%` control, Seed 990 `8,460p` via a 4-char n-gram reader + weight-tied
  MLP-Mixer). On zero-replay conflicting `continual_verb_shift`, peer-subsystem
  Evo-Devo cleared **3/3 strict causal passes** (**`59.0%`** vs `20.0%`
  `no_dev` [`+39.0 pp`], `25.0%` `random_growth` [`+34.0 pp`], `35.2%` Static
  [`+23.8 pp`], `23.8%` Control, `36.5%` 40k Transformer), discovering a
  loss-gated two-stage morphogenesis rule (`sqrt(loss - 0.1)`, **`73.5%`**,
  `S2 98.4%`, `+11.9 pp` co-evolved `Graph.rule`), a 42p born-blind organism
  that wires its own visual cortex mid-lifetime (**`72.9%`**, `+56.9 pp >
  no_dev`), and — after replacing all growth templates with **5 bit-exact
  (`0.00e+00`) pure-atomic developmental primitives + 10-base `Graph.rule`** —
  an **`80.1%`** (`S1 67.8% / S2 92.3%`, `+63.9 pp > no_dev`) organism that
  co-evolved **zero-memory warmed-up SignSGD** (`+19.4 pp` over PyTorch Adam by
  dropping stale Stage-1 momentum/variance!). **Milestone 6-3** further retired
  backpropagation as the sole learning paradigm via a 10-base `Graph.rule` with
  lazy `backward()` skipping and local Hebbian hooks (`Oja`, `3-factor Hebbian`,
  `SPSA` verified with **0 `backward()` calls**), evolving **Asymmetric
  Probe-Keep SPSA** (`43.3%` vs `40.8%` tuned textbook SPSA across 3 unseen
  non-differentiable hard-`argmax` discrete-reward tasks where PyTorch Adam is
  dead at chance). On a **neutral 0%-replay CIFAR-10 continual audit**
  ([continual_bench.py](substrate/continual_bench.py), ~`465k` cap on MPS,
  **0 task boundaries at train OR test**), autonomous **`surprise_proto_evodevo`**
  detected hidden shifts within 3 steps — hitting **`34.0%`** on Task-Free
  Domain-CIFAR-10 (`394k` params, `+9.0 pp > AdamW`, `+10.2 pp > SI`, `+11.5 pp
  > EWC`; boundary-oracle `LwF` `37.1%`), **`28.4% ± 0.9%`** on 10-way Split
  Class-IL (**`+10.6 pp`** over collapsed `LwF` `17.8%` / `EWC` `17.7%` / `SI`
  `17.6%`, 35% faster), and **`79.8%`** on Split Task-IL (`proto_gated_evodevo`
  `81.7%`, `LwF` `88.1%`). On our **Milestone 7 bridge (`natural_dialogue`:
  2-turn physical raw-RGB + raw-char repair)**, 3/3 pure-atomic selection seeds
  beat the 54k `MultiTurnViTVLM` (`33.5%`, `6.8%` repair), averaging **`41.0%`**
  vs `32.4%` control (`35.7%` repair, `-22.7 pp` no-feedback, `-17.6 pp`
  char-order), led by a **3,665-param Char-Gram Rank-2 `(x, y)` Repair VLM**
  (**`47.9%`**, `44.5%` repair — 14.8× smaller than the 54k ViT). Adding the
  29th generic primitive **`loop`** (weight-tied & PonderNet adaptive halting,
  verified with exact `gradcheck`) lifted the fixed-depth DAG ceiling: on
  variable-depth pointer chasing (`multihop`, train `k=1..3` → unseen OOD depth
  `k=4`), pure-atomic evolution hit **`79.6%`** vs `51.7%` control (`+27.9 pp`,
  `3/3` used `loop`, peak **`95.9%`** in `130p` with a `+35.3 pp` co-evolved
  Fast-Forgetting-Variance Adam rule). Moving developmental building blocks into
  DNA via **Ribosome-in-DNA (`Graph.dev_motifs`)** set a new continual-learning
  record of **`89.3%`** (`S1 78.6% / S2 100.0%`, `11p → 791p` born-deaf seed,
  **`+73.0 pp > no_dev`**, `+52.8 pp > 40k Transformer`) with zero hard-coded
  Python growth templates.

Explore the full documentation:

- **[Noteworthy evolved architectures](examples/noteworthy.html)** —
  interactive visual gallery of the most interesting evolved graphs, their
  exact conditions, ablations, and why they matter.
- **[Design & principles](docs/design.md)** — goals, principles,
  roadmap, key design decisions, risks, and evidence standards.
- **[Design progression](docs/design_progression.md)** — chronological story of how the substrate and search algorithm evolved.
- **[Results reporting](docs/results_reporting.md)** — complete chronological
  record of all confirmation runs, controls, tuned baselines, negative runs,
  and retractions.

---

## Quick start

Requires Python 3.11+ (tested on Apple Silicon macOS with PyTorch CPU workers).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s tests
```

Run the hand-built reachability ladders and grounded-language vs. next-token
baselines (a few seconds, no search):

```bash
.venv/bin/python -m substrate.reachability
.venv/bin/python -m substrate.reachability --task attention_keys
.venv/bin/python -m substrate.grounded --task both
```

Run a pure-atomic evolutionary search (flat grounded world, raw-RGB + raw-char
VLM, or three-timescale Evo-Devo), or evolve standalone learning rules:

```bash
.venv/bin/python -m substrate.search --task grounded_rel --seeds 0 --candidates 2000 --output runs/example.json
.venv/bin/python -m substrate.search --task natural_vision_lang --ecological-fitness --seeds 0 --candidates 1000 --examples 2048 --output runs/vlm-example.json
.venv/bin/python -m substrate.evodevo --task continual_natural_vlm --seeds 0 --candidates 500 --examples 2048 --output runs/evodevo-example.json
.venv/bin/python -m substrate.rules --seeds 0 --candidates 1500 --output runs/rules-example.json
```

---

## Project layout

| Path | Responsibility |
|---|---|
| [substrate/](substrate/) | Tensor-graph genome, gradient training, pure-atomic mutation/crossover, True ALPS search, grounded world & baselines, witnesses, and tasks |
| [docs/design.md](docs/design.md) | Goals, principles, roadmap, design decisions, risks, and evidence standards |
| [docs/design_progression.md](docs/design_progression.md) | Plain-English chronological history of how the substrate changed |
| [docs/results_reporting.md](docs/results_reporting.md) | Chronological record of all empirical runs, controls, ablations, and retractions |
| [examples/noteworthy.html](examples/noteworthy.html) | Self-contained interactive gallery of noteworthy evolved architectures & rules |
| [runs/](runs/) | Saved JSON archives of every confirmation, ablation, and baseline run |
| [tests/](tests/) | Unit tests, expressiveness checks, and repository-wide documentation link tests |

---

## License

Licensed under the [Apache License 2.0](LICENSE).

