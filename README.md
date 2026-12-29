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
  evolution mutates and recombines birth topologies using **19 pure-atomic
  operators** (zero compound macros by default), `Graph.dev_rule` +
  `Graph.dev_motifs` govern function-preserving within-lifetime structural
  growth and synaptic consolidation, and 10-base `Graph.rule` trains weights
  via backprop, hybrid surprise/Hebbian, or pure zero-`backward()` updates.
- **Everything is evolvable by default:** Layer widths, persistent state widths
  (`resize_state`), per-genome self-adaptive mutation policies, callable
  sub-modules, **learning rules (`Graph.rule`)**, **developmental rules
  (`Graph.dev_rule`)**, and **DNA developmental motifs (`Graph.dev_motifs`)**
  are all ordinary 29-primitive graphs (`--evolve-inherit` remains opt-in after
  pure Darwinian screening beat inherited screening 5/5).
- **100% debt-free search & controls:** Selection uses an op-name-free True
  ALPS archive (uniform 4-way symmetric parent roles, `O(√G)` ALPS layers,
  `parsimony = 0.0`, adaptive successive halving), behavioral novelty, and
  bounded Brier or ecological action fitness (`--ecological-fitness`) — judged
  on held-out splits, causal ablations, tuned baselines, and paired controls.

---

## Where the project stands

- **Expressiveness is verified:** All 6 canonical architecture families
  (including weight-tied / PonderNet `loop`) and 12 optimizers (9 backprop + 3
  zero-`backward()` gradient-free: `Oja`, `3-factor Hebbian`, `SPSA`) are
  hand-built as witnesses from the same 29 primitives and verified to `< 1e-10`.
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
- **Milestone 6 (100% debt-free search, raw RGB + raw chars, causal Evo-Devo & gradient-free plasticity):**
  All 8 major non-compute heuristics in [docs/design.md](docs/design.md) are
  retired. On [natural_world.py](substrate/natural_world.py) (`[16, 108]` noisy
  `24×24×3` RGB patches + `[48, 28]` raw char English, zero tokenizers),
  ecological action fitness unlocked a **2,529p Dual-Stream Bilinear Patch-Gram
  VLM** (`38.9%` continual OOD, zero nonlinearities) and jumped flat
  `natural_vision_lang` to **`39.7%` / `41.3%` Adam** (`32.5%` vs `27.4%` ctrl;
  54k `ViTVLM` `46.0%`). On conflicting zero-replay `continual_verb_shift`,
  pure-atomic Evo-Devo cleared **3/3 strict causal passes** (`59.0%` vs `20.0%`
  `no_dev`, `35.2%` Static, `36.5%` 40k TF), hitting **`80.1%`** with atomic
  growth + co-evolved zero-memory SignSGD (`+19.4 pp > Adam`). **Milestone 6-3**
  retired backprop-only training via unified 10-base `Graph.rule` with lazy
  `backward()` skipping, evolving **Asymmetric Probe-Keep SPSA** (`43.3%` vs
  `40.8%` tuned SPSA across 3 unseen hard-`argmax` discrete-reward tasks where
  Adam is dead at chance). On a **neutral 0%-replay CIFAR-10 audit** on MPS
  ([continual_bench.py](substrate/continual_bench.py), ~`465k` cap, **0 task
  boundaries at train or test**), autonomous **`surprise_proto_evodevo`** hit
  **`34.0%`** on Domain-CIFAR-10 (`+9.0 pp > AdamW`, `+10.2 pp > SI`, `+11.5 pp
  > EWC`; boundary-oracle `LwF` `37.1%`), **`28.4% ± 0.9%`** on 10-way Split
  Class-IL (**`+10.6 pp`** over collapsed `LwF` `17.8%` / `EWC` / `SI`, 35%
  faster), and **`79.8%`** on Split Task-IL (`proto_gated_evodevo` `81.7%`).
- **Milestone 7 bridge (multi-turn raw-RGB repair, PonderNet `loop` & Ribosome-in-DNA):**
  On 2-turn physical raw-RGB + raw-char `natural_dialogue`, 3/3 pure-atomic
  selection seeds beat the 54k `MultiTurnViTVLM` (`33.5%`, `6.8%` repair),
  averaging **`41.0%`** vs `32.4%` control (`35.7%` repair), led by a **3,665p
  Char-Gram Rank-2 `(x, y)` Repair VLM** (**`47.9%`**, `44.5%` repair). Adding
  the 29th generic primitive **`loop`** (weight-tied & PonderNet adaptive
  halting) hit **`79.6%`** vs `51.7%` control on OOD depth-4 `multihop` (`3/3`
  used `loop`, peak **`95.9%`** in `130p` with a `+35.3 pp` Fast-Forgetting
  Adam rule). Moving developmental blueprints into DNA (**Ribosome-in-DNA
  `Graph.dev_motifs`**) set a new continual-learning record of **`89.3%`**
  (`S1 78.6% / S2 100.0%`, `11p → 791p` born-deaf seed, **`+73.0 pp > no_dev`**,
  `+52.8 pp > 40k Transformer`) with zero hard-coded Python growth templates;
  adding a hybrid shared (`dm0/1`) + stationary prototype-routed specialist
  (`dmp0`) ribosome (`--proto-ribosome`) verified exact `0.0000` cross-stage
  isolation and `3/3` active 3-stage growth (`+4.9 pp > rand_grow`), while short
  `500k`-step raw-RGB continual VLM evolution (`27.0%` vs `27.7%` Static) remains
  an open search-budget frontier.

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

