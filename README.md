# Organisms

**Can evolution and development build any neural computation — and learn
language through grounded interaction — starting from generic parts and almost
no built-in priors?**

Organisms is an open-ended machine learning research project exploring three
connected long-term ambitions:

1. **Unconstrained discovery of architectures and learning rules.** Start from
   the smallest valid network and evolve *any* neural computation — feed-forward
   nets, convolutions, recurrent networks, transformers, and novel structures or
   optimizers nobody has designed yet — by composing generic tensor primitives
   rather than assembling pre-built blocks like `Conv2d` or `MultiHeadAttention`.
2. **Self-developing, continually adapting organisms.** Evolve compact indirect
   DNA that unfolds its own morphology, topology, developmental growth program,
   and plasticity (gradient-based or gradient-free) across a continuous lifetime
   — treating the *system of growth and lifelong adaptation itself* as a
   first-class goal alongside any individual structure it discovers.
3. **Grounded interactive language.** Learn natural language in as natural an
   environment as possible through perception, memory, and grounded interaction
   over time, rather than passive next-token prediction over static text.

**None of these ambitions has been achieved at full scale yet.** This repository
is an active, openly audited research workspace: negative runs, hidden-bias
audits, and retracted claims are recorded alongside breakthroughs.

---

## How it works

Active development lives in [substrate/](substrate/):

- **One minimal tensor-graph genome:** Every network is a computation graph
  built from **29 generic tensor primitives** (basic arithmetic, reshaping,
  shifting, reductions, matrix multiplication, sequential `scan` loops,
  reusable `call` modules, and weight-tied / adaptive-halting `loop`
  iteration). No named neural layers such as `Conv2d` or `MultiHeadAttention`
  are supplied.
- **Three timescales — Evolution → Development → Learning:** Pure Darwinian
  evolution searches compact birth architectures using **19 single-step atomic
  edits** (no multi-op architecture macros). Within a single lifetime, a
  developmental program grows and prunes structure without disrupting prior
  behavior and consolidates older weights. At the fastest timescale, an
  evolved learning rule updates weights using backpropagation, local Hebbian /
  surprise signals, or purely gradient-free updates.
- **Everything is evolvable by default:** Layer widths, cross-turn memory
  size, mutation policies, reusable sub-modules, learning rules, developmental
  controllers, and genome-encoded developmental blueprints are all represented
  in the same 29-primitive graph language.
- **Clean search and strict evidence:** Selection uses an op-name-free,
  age-layered diversity archive (no hard-coded niche subsidies for target
  operations and no artificial size penalties) and is judged on held-out test
  splits, causal ablations, fairly tuned baselines, and paired no-selection
  controls.

---

## Where the project stands

- **Core substrate and expressiveness are proven:** All canonical neural
  architecture families (MLPs, convolutions, recurrent networks, transformers,
  and adaptive-halting iterative networks) and 12 learning rules (both
  backprop and zero-backprop gradient-free rules) are expressible from the
  same 29 primitives and verified against reference implementations.
- **Pure-atomic evolution solves symbolic grounded language and multi-turn
  repair:** Starting from the smallest valid linear graph, atomic evolution
  reliably solves compositional language comprehension, content-based
  attention, and two-turn state-changing interactive repair — discovering
  compact structures (such as Bayesian belief-state filters and zero-softmax
  attention) that outperform much larger tuned Transformers. Communicative
  language production without target text has produced strong individual
  discoveries, while multi-seed reliability, three-head bidirectional
  clarification, and IID sequence generalization remain open frontiers.
- **Three evolved discoveries transfer onto neutral external benchmarks:**
  Distilled versions of evolved mechanisms hold up outside our own worlds —
  **Zero-Softmax Tropical Attention** matches Softmax GPT on TinyShakespeare
  and forms MQAR induction heads far faster with zero `softmax` or `exp`;
  co-evolved **`RMS-Modulated Adam`** beats tuned `AdamW` and `Lion` on both
  TinyShakespeare GPT and CIFAR-10 ResNet; and boundary-free, zero-replay
  **prototype-routed Evo-Devo** substantially outperforms standard continual
  learning baselines (`LwF`, `EWC`, `SI`, `AdamW`) on class-incremental
  CIFAR-10 without task IDs.
- **Natural sensory modalities, causal Evo-Devo, and zero-backprop learning
  are working:** The exact same interface now runs on raw noisy RGB image
  patches and raw character-level English (no tokenizers or coordinate
  priors). Mid-lifetime developmental growth causally beats static evolution
  and continual Transformers on conflicting zero-replay shifts, and the
  unified learning-rule engine can evolve pure zero-`backward()` rules on
  non-differentiable discrete-reward tasks where Adam is stuck at chance.
- **Early Milestone 7 bridges are in place:** We have added iterative depth
  (`loop` with adaptive halting) for out-of-distribution multi-hop reasoning,
  moved developmental growth blueprints into DNA (**Ribosome-in-DNA**), and
  beaten a multi-turn ViT baseline on two-turn raw-RGB interactive repair.
  The main open frontiers are genuine persistent visual working memory across
  turns, scaling multi-stage raw-sensory Evo-Devo, and scaling our external
  breakthroughs further.

---

## Documentation

Each document has a single, distinct job:

| Document | Role |
|---|---|
| **[README.md](README.md)** | Plain-English front door: goals, conceptual overview, headline status, and quick start |
| **[docs/design.md](docs/design.md)** | Living blueprint: principles, roadmap, freedom taxonomy, open conceptual questions, and evidence standards |
| **[docs/design_progression.md](docs/design_progression.md)** | Plain-English conceptual history of *how* and *why* the substrate changed over time |
| **[docs/results_reporting.md](docs/results_reporting.md)** | Single source of truth for all empirical numbers, tables, seeds, JSON archives, baselines, ablations, and negative runs |
| **[examples/noteworthy.html](examples/noteworthy.html)** | Interactive visual gallery of the most interesting evolved architectures and learning rules |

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

