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
  over arbitrary-rank PyTorch tensors built from **28 generic primitives**
  (arithmetic, reshaping, shifting, reductions, matrix multiplication,
  sequential `scan` loops, and reusable `call` modules). No named neural layers
  are supplied.
- **Evolution finds structure; learning sets weights:** Evolution mutates and
  recombines graph topologies using **18 pure-atomic operators** (no compound
  convolution or attention macros by default), while PyTorch automatic
  differentiation trains weights inside each lifetime.
- **Everything is evolvable by default:** Layer widths, weight inheritance,
  per-genome mutation policies, callable sub-modules, and even the **learning
  rule itself** (optimizers expressed as ordinary 28-primitive graphs) are all
  part of the genome.
- **Strict, op-name-free search & controls:** Selection uses an op-name-free
  True ALPS archive, behavioral novelty, and a strictly proper bounded Brier
  score — judged on held-out test splits, ablations, tuned baselines, and
  matching no-selection control arms.

---

## Where the project stands

- **Expressiveness is verified:** All 5 canonical architecture families and 9
  textbook optimizers (including `AdamW`, `Lion`, `LARS`, and `LAMB`) are
  hand-built as witnesses from the same 28 primitives and verified to `< 1e-10`.
- **Pure-atomic reliability clears on 5a grounded language & attention; Milestone 5b underway:**
  In Frozen v5 (pure-atomic defaults, zero macros, zero op-named niches, equal
  4M-step budget with matching controls), evolution cleared **`5/5` strict
  passes on unseen `grounded_rel`** (**81.5%** vs **70.2%** control, **+47.2 pp**
  vs **+9.9 pp** syntax drop, median **162 parameters** — 247× smaller and
  +25.2 pp higher than our tuned 40k-parameter `MultimodalTransformer`) and
  **`3/5 ≥ 90%` on content-based attention** (**72.5%** vs **44.9%** control,
  discovering 16-node **Tropical Max-Plus Attention** at `99.1%`). In
  **Milestone 5b** (same frozen search untouched), pure-atomic multi-output
  evolution on 2-turn state-changing interactive repair (`grounded_dialogue`)
  beat both controls (**65.3%** vs **44.9%**, `+43.0 pp` vs `+8.3 pp` memory
  drop) and a 40k `MultiTurnTransformer` (`55.8%`), discovering an 836-param
  **Bayesian Belief-State Filter** (`93.3%`, `91.0%` repair-only), while
  communicative language production (`grounded_prod`) produced a 100%-grammatical
  relational speaker (`59.0%` with zero target text) though 5-seed reliability
  (`34.8%` vs `35.3%` ctrl) and IID-validated `pattern` (`0/5`) remain open.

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

Run a pure-atomic evolutionary search (pass `--no-evolve-rule` for fixed
PyTorch Adam, or `--allow-compound-ops` for historical compound-macro
comparisons), or evolve standalone learning rules from vanilla SGD:

```bash
.venv/bin/python -m substrate.search --task grounded_rel --seeds 0 --candidates 2000 --output runs/example.json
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

