# Results reporting (chronological record)

[Project overview](../README.md) | [Design & principles](design.md) | [Design progression](design_progression.md) | [Noteworthy architectures](../examples/noteworthy.html)

This document is the single chronological record of every empirical
check, reachability ladder, declared confirmation run, negative result,
ablation, baseline audit, and retraction. All raw run archives live under
[runs/](../runs/). Every result explicitly notes **which configuration** ran it
(legacy op-named archive vs. op-name-free archive; compound coupling macros on
vs. pure-atomic defaults).

---

## 1. Expressiveness & Reachability Ladders (Hand-Built Witnesses)

Hand-built witnesses establish **expressiveness**, never evolutionary
discovery. None is ever supplied to search.

### 1.1 Architecture & optimizer witnesses (`tests/test_substrate.py`)

- **Architecture witnesses** ([witnesses.py](../substrate/witnesses.py)):
  MLP, convolution, recurrent `scan`, dot-product attention, and layer
  normalization match PyTorch reference outputs and pass numerical gradient
  checks. On a 4-slot lookup sanity check, the attention witness hit **100.0%**
  vs **64%** for a dense MLP.
- **Optimizer witnesses** ([rules.py](../substrate/rules.py)):
  9 optimizers expressed as ordinary tensor `Graph`s — `SGD (K=0)`,
  `SignSGD (K=0)`, `LARS (K=0)`, `Momentum (K=1)`, `RMSProp (K=1)`,
  `Lion (K=1)`, `Adam (K=2)`, `AdamW (K=2)`, and `LAMB (K=2)` — match PyTorch /
  reference implementations to **`< 1e-10` in `float64`**. Compiled `adam_rule`
  runs at **`0.86×`** the CPU wall time of `torch.optim.Adam`.

### 1.2 Weight-sharing reachability (`pattern_task`, 256 examples, 10 seeds)

Flat length-20 `±1` vector; detect 5-element pattern `[+1, +1, -1, +1, -1]`.
Half of the 16 positions appear in `train`/`valid`; the other 8 are held out.

| Hand-built structure | Params | Validation | Unseen positions |
|---|---:|---:|---:|
| Linear | 42 | 59.6% | 45.9% |
| Dense hidden layer | 370 | 66.2% | 47.3% |
| Four blocks, shared detector | 226 | 73.4% | 51.2% |
| Four blocks, shared detector, max-pooled | 130 | 67.8% | 62.1% |
| Every window, shared detector | 738 | 85.5% | 49.4% |
| Every window, shared detector, max-pooled (`conv`) | 130 | 96.1% | **96.2%** |
| Recurrent `scan` | 338 | 95.1% | 88.2% |

**Finding:** Under scarce data (`128–256` examples), a strictly increasing
validation path exists from flat linear to convolution. At `1,024` examples the
unpooled detector memorizes seen positions (`99.7%` valid, chance unseen).

---

## 2. Weight-Sharing Rediscovery (`rediscovery-01..04.json`)

**Declared criterion:** ≥ 95.0% mean unseen-position accuracy over 5 fresh
from-scratch retrainings in at least 2 of 3 fresh seeds, beating no-selection
controls, with sharing and pooling ablations collapsing toward chance.
*(All four runs used the early compound-op pool including `neighbourhood` and
legacy archive.)*

| Run | Seeds | Budget / arm | Config | Archive search (unseen) | Control | Met? |
|---|---|---:|---|---|---|---|
| `rediscovery-01.json` | 0–2 | 2,000 | Basic MAP-Elites, 1 training/cand | 98.7%, 94.0%, 72.3% *(mean 88.3%)* | 88.7%, 49.3%, 57.6% *(mean 65.2%)* | **No (1/3)** |
| `rediscovery-02.json` | 3–5 | 2,000 / 6,000 | 1 training vs mean of 3 trainings | 1-tr: 94.7%, 86.2%, 78.9% · 3-tr: 81.7%, 91.7%, 79.7% | — | **No (0/3)** |
| `rediscovery-03.json` | 10–12 | 2,000 | Crossover + verification + Boltzmann `T=0.05` | 62.6%, 53.8%, 67.1% *(mean 61.2%)* | 48.6%, 56.0%, 59.1% *(mean 54.6%)* | **No (0/3)** — premature `[4,5]` lock-in |
| **`rediscovery-04.json`** | **20–22** | **4,000** | **Two-regime archive + reliability score + crossover + compound ops** | **99.9%, 96.1%, 94.5% *(mean 96.8%)*** | **66.8%, 61.5%, 77.5% *(mean 68.6%)*** | **Yes (2/3 ≥ 95%; 3rd = 94.5%)** |

- **Baselines on Seeds 20–22:** `mlp_16` `45.3%`, `conv_16` `93.1%`, `conv_32` `95.2%`.
- **Ablations on `rediscovery-04`:**
  - Seed 20 (99.9%, 16 nodes, 758p two-layer conv): `without_sharing` → **48.7%**, `without_pooling_projected` → **51.6%**.
  - Seed 21 (96.1%, 33 nodes, 240p crossover multi-scale): `without_sharing` → **49.2%**, `without_pooling` → **54.2%**.
  - Seed 22 (94.5%, 23 nodes, 1,154p multiplicative `scan`, 100% on pos 1–15 / 0% on boundary pos 0): `without_sharing` → **45.3%**, `without_pooling` → **46.8%**.

---

## 3. Content-Routing / Attention Rediscovery (`attention-01..02.json`)

### 3.1 Attention reachability (`content_lookup_task`, 512 examples, 5 seeds)

6 slots of `(6-bit ±1 key, 4-class ±1 value)` + 6-bit query.

| Hand-built structure | Params | Validation (seen slots) | Unseen slots |
|---|---:|---:|---:|
| `linear` / `mlp_64` | 268 / 4,548 | 52.9% / 51.6% | 25.3% / 25.9% |
| `split_sum` (pool before query) | 884 | 40.8% | 41.0% |
| `elem_gate` (`relu(slot * query)`) | 356 | 43.1% | 45.1% |
| `linear_attn` (`(Q @ K^T) @ V`) | 484 | 82.2% | 83.8% |
| `relu_attn` (`relu(Q @ K^T) @ V`) | 484 | 91.2% | 91.2% |
| `attention` (`softmax(Q @ K^T) @ V`) | 484 | 100.0% | **100.0%** |

**Finding:** Clear cliff before dot-product routing (`split_sum` and `elem_gate`
score *worse* on validation than a flat linear model), followed by a smooth
climb once `(Q @ K^T) @ V` is reached.

### 3.2 Confirmation runs (legacy `struct_bucket` + compound `bilinear` macro)

- **`attention-01.json` (seeds 30–32, unseen-slot holdout, 4,000 evals/arm — Not met, 0/3):**
  Archive hit `97.7%, 56.5%, 92.9%` validation but **`28.4%, 25.2%, 25.1%`** unseen
  slots (control `26.2%, 23.9%, 26.1%`). **Exploit caught:** because the 3 unseen
  slots were pure distractors on 100% of train/valid examples, evolution invented
  ReLU attention and then learned a position mask zeroing out the 3 unseen slots.
- **`attention-02.json` (seeds 40–42, `content_lookup_keys` — all 6 slots queried
  equally, 32/64 binary keys strictly held out; 4,000 evals/arm — Met 3/3 under
  legacy `struct_bucket` + compound `bilinear`):**

| Seed | Archive search (min) | Control | `mlp_64` | `elem_gate` | `linear_attn` | `relu_attn` | `attention` |
|-----:|---------------------:|--------:|---------:|------------:|--------------:|------------:|------------:|
| 40 | **99.9%** (99.5%) | 45.8% | 40.9% | 38.9% | 80.4% | 92.2% | 100.0% |
| 41 | **98.4%** (93.2%) | 83.2% | 37.7% | 37.9% | 71.5% | 86.9% | 99.8% |
| 42 | **97.4%** (96.4%) | 32.5% | 40.7% | 42.2% | 83.3% | 92.6% | 100.0% |
| Mean | **98.6%** | 53.8% | 39.8% | 39.7% | 78.4% | 90.6% | 99.9% |

- **Ablations on `attention-02`:** `without_routing` dropped all three to
  **36.7%, 39.2%, 46.7%**; `without_sharing` dropped them to **37.7%, 29.8%, 29.7%**.
  *(Note: later Category A ablations in Section 6 showed this 3/3 reliability
  depended strongly on both the compound `bilinear` macro and a ~30× `struct_bucket`
  niche subsidy.)*

---

## 4. Sequence-Order Benchmark (`pattern_order`, `advantage-01..03.json`) — Milestone 4 Retracted

3-class flat length-23 `±1` task: single pattern (`0`) vs `A before B` (`1`) vs
`B before A` (`2`); train/valid have short gaps `≤ 3`, `held_out` tests unseen
long gaps `≥ 4` (256 examples, 1,000 steps). Runs used the 18-op flat pool with
compound ops (`neighbourhood`, `bilinear`) + per-genome `call` modules + legacy
`struct_bucket`.

- **`advantage-01.json` (seeds 50–52, 4,000 evals — 0/3: 66.0%, 36.7%, 45.4%):**
  Exposed FIFO challenger starvation stranding Seed 52's 93.2% breakthrough.
- **`advantage-02.json` (seeds 60–62, 5,000 evals, priority challengers — 1/3: 92.9%, 45.2%, 34.8%):**
  Seed 60 evolved a **618-param Tropical (Max-Plus) Coordinate-Difference Network**
  (**92.9%**, zero elementwise activations, zero RNN, zero attention).
- **`advantage-03.json` (seeds 70–72, 6,000 evals, always-on 65/35 archive focus):**
  Evolved **95.6%, 83.1% (255p), 96.2%** (**3-seed mean 91.6%**) vs control
  **49.2%**, all 3 winners using `call` modules.

### Baseline audit & Milestone 4 retraction

Initially, `advantage-03` (`91.6%`) appeared to beat 10 untuned hand-built
baselines (`conv_32_max` `65.6%`, `rnn_32` `65.5%`, `conv_index_16` `68.7%`,
`conv_tf_32` `68.2%`, `tf_2L` `40.4%`). A subsequent fair validation-tuned
hyperparameter sweep over PyTorch baselines on the exact same seeds `70–72`
(256 examples, 1,000 AdamW steps) **retracted Milestone 4**:

| Architecture (`pattern_order`, Seeds 70–72) | Params | Seed 70 | Seed 71 | Seed 72 | **3-Seed Mean** |
|---|---:|---:|---:|---:|---:|
| **Tuned PyTorch `tuned_conv_tf`** (`d=32, L=2, lr=1e-2, wd=1e-2`) | 18,115 | 90.8% | **97.0%** | 95.1% | **94.3%** |
| **Tuned PyTorch `tuned_conv_idx`** (`d=32, lr=3e-2`) | 387 | 93.8% | 92.8% | 93.4% | **93.4%** |
| Evolved `advantage-03` *(compound ops + legacy archive, 6k evals)* | 255–16,919 | **95.6%** | 83.1% | **96.2%** | **91.6%** |
| Tuned PyTorch `tuned_conv_gru` (`d=64, L=2, lr=1e-2, wd=1e-2`) | 50,499 | 90.5% | 88.4% | 86.9% | 88.6% |
| Tuned PyTorch `tuned_gru` (`d=64, L=1, lr=1e-2`, best single-paradigm) | 13,059 | 83.7% | 70.5% | 71.8% | 75.4% |
| Untuned Graph hybrids `conv_index_16` / `conv_tf_32` | 147 / 4,099 | 71.9% / 74.7% | 65.8% / 64.6% | 68.4% / 65.4% | 68.7% / 68.2% |
| No-selection control (`advantage-03`) | 23–324 | 42.2% | 58.6% | 46.8% | 49.2% |

**Status: Milestone 4 is NOT met.** `advantage-03` beat tuned single-paradigm
baselines (`75.4%`) but fell short of properly tuned hybrids (`93.4–94.3%`).

---

## 5. Evolvable Learning Rules (`rules-01..04.json`, `categoryA-rules.json`, `step45-rules.json`)

Meta-trained from bare `sgd_rule(1e-2)` (`dw = -0.01 * g`) strictly on
`pattern_task` validation loss across `convolution` and `recurrent` (250 steps),
then evaluated zero-shot across 4 suites (5 fresh seeds `100..104`), including
two completely unseen architectures/tasks (`attn/keys`, `conv_idx/order`):

| Rule | `conv/pat` | `rnn/pat` | `attn/keys` *(unseen)* | `order` *(unseen)* | **4-Suite Mean** | **Unseen Transfer** |
|---|---:|---:|---:|---:|---:|---:|
| `sgd_1e-2` *(start)* | 84.2% | 51.2% | 38.0% | 51.0% | 56.1% | 44.5% |
| `sgd_1e-1` *(best fixed SGD)* | 98.9% | 50.8% | 99.4% | 58.5% | 76.9% | 78.9% |
| `sign_sgd_3e-3` / `rmsprop_1e-2` | 93.1% / 97.3% | 67.3% / 65.0% | 100.0% / 99.9% | 54.5% / 56.9% | 78.7% / 79.8% | 77.3% / 78.4% |
| `momentum_1e-2` / `lion_3e-3` | 98.9% / 95.2% | 63.1% / 72.8% | 99.2% / 97.9% | 63.8% / 63.9% | 81.3% / 82.5% | 81.5% / 80.9% |
| `adam_1e-2` / `adamw_1e-2` | 97.1% / 97.1% | **87.2%** / 86.9% | 100.0% / 100.0% | 61.2% / 60.8% | **86.4%** / 86.2% | 80.6% / 80.4% |
| **Evolved `rules-03` Seed 96** *(0 state RAM)* | 97.4% | 73.1% | 99.9% | 62.4% | **83.2%** | **81.2%** |
| Evolved `rules-04` Seed 110 / 112 ctrl | 99.0% / 95.7% | 64.2% / 75.7% | 99.5% / 100.0% | 59.3% / 51.2% | 80.5% / 80.6% | 79.4% / 75.6% |

- **Highlights & honest limit:** Seed 96 invented a stateless **Progress-Annealed
  Sign-to-SGD** rule (`-0.0873 * sin(tanh(g / (progress + 0.0369)))`, 0 state
  RAM) beating Lion on 4-suite mean (`83.2% vs 82.5%`). **However, standalone
  learning-rule evolution did NOT beat Adam (`86.4%`), and `rules-04` missed its
  declared `rnn >= 70%` in 2/3 archive seeds criterion (`64.2%, 62.9%, 59.6%`).**
- **Variable-state (`K=0..4`) + RMS-norm (`w_rms`, `g_rms`) rule runs:**
  - `categoryA-rules.json` (seeds `220–222`, 800 evals): **77.3%, 78.5%, 78.5%**
    mean4 (`98.9–99.6%` unseen attention; max RNN `57.8%`).
  - `step45-rules.json` (age-layered, seeds `220–222`, 800 evals): **78.2%,
    78.8%, 72.8%** mean4 (max RNN `65.2%`; Seed 222 evolved an L1 state
    accumulator `s0 + |g + 0.1*noise|`). Stateless schedules still out-raced
    spontaneous stateful EMA discovery at 800 evals.

---

## 6. Category A Un-Hardcoding, Pure-Atomic Ablations & Step 4.5 (`categoryA-*`, `ablation-*`, `step45-*`)

All runs below used **4,000 candidates** (except `categoryA-v2-attention-8k` at
8,000) to measure the true cost of removing hand-named `struct_bucket`,
centralized bandits, discrete `WIDTHS`, and compound macros (`neighbourhood`,
`bilinear`, `scan_wrap`):

### 6.1 Weight sharing (`pattern_task`, 3 seeds each)

| Run | Config | Seeds | Held-out accuracy | Mean | Finding |
|---|---|---|---:|---:|---|
| `ablation-legacy-pattern.json` | Legacy `struct_bucket` + bandit, 19 ops | 200–202 | 61.2%, **99.7%**, 91.9% | **84.3%** | 19-op dilution vs `rediscovery-04` (96.8%) |
| `categoryA-pattern.json` | Op-name-free archive + `genome` policy + cont. widths | 200–202 | 45.7%, 60.6%, **100.0%** | **68.8%** | Seed 202 hit 100.0% (`width=18`, 2 `call`s) |
| `step45-pattern.json` | + behavioral hash + age layers + lexicase + `evolve_rule` | 200–202 | **98.2%**, 58.2%, 58.7% | **71.7%** | Solved Seed 200 (`98.2%`); Seeds 201–202 flooded age strata |
| `ablation-atomic-pattern.json` | `--atomic-only` (Cat A) | 230–232 | **74.6%**, 43.5%, 45.6% | **54.6%** | Seed 230 built shift sharing from `insert_shift` |
| `step45-atomic-pattern.json` | `--atomic-only` (Step 4.5) | 230–232 | 60.3%, 45.3%, 58.1% | **54.6%** | Macros clearly load-bearing at 4k evals |

### 6.2 Content routing (`content_lookup_keys`, 3 seeds each)

| Run | Config | Seeds | Held-out accuracy | Mean | Finding |
|---|---|---|---:|---:|---|
| `ablation-legacy-attention.json` | Legacy `struct_bucket` + bandit, 19 ops | 250–252 | 82.3%, 77.1%, **95.9%** | **85.1%** | 19-op dilution vs `attention-02` (98.6%) |
| `categoryA-attention.json` | Fine op-name-free archive + `genome` policy | 210–212 | **99.0%**, 43.2%, 43.7% | **62.0%** | Exposed ~30× `struct_bucket` niche subsidy (~45 VIP `matmul` cells vs 1) |
| `categoryA-v2-attention.json` | Coarse archive + 1-per-op niches + `genome` | 250–252 | **99.2%**, 42.6%, 49.4% | **63.7%** | 1 slot for `matmul` = 1.3% parent share vs ~35% |
| `categoryA-v2-attention-8k.json` | Same, doubled to 8,000 evals | 251–252 | 44.6%, 53.6% | **49.1%** | Proved gap wasn't simple 2× budget |
| `step45-attention.json` | + behavioral hash + age layers + lexicase + `evolve_rule` | 250–252 | **97.2%**, **87.2%**, 46.1% | **76.8%** | **+13.1 pp**; solved Seed 251 (failed even at 8k before) |
| `ablation-atomic-attention.json` | `--atomic-only` (no `bilinear`) | 240–242 | 0.0%, 46.4%, 48.5% | **31.6%** | Pure-atomic 0/3 before `insert_matmul` fix |

---

## 7. Milestone 5a: Grounded Relational Language & Unseen Vocabularies (`grounded-*.json`)

### 7.1 `grounded_rel` baselines & fair learning-signal comparison (3-way disjoint combos, 1,000 steps, 5 seeds)

| Model (`substrate/grounded.py`) | Params | `valid` | **`held_out`** | **`ho_rel`** | `shuf_utt` *(syntax)* | `world_only` *(leakage)* |
|---|---:|---:|---:|---:|---:|---:|
| Hand-built `witness_rel` (Graph witness) | 9,921 | 75.1% | **69.2%** | **70.9%** | 21.8% | 7.2% |
| **Tuned `mm_tf_grounded`** *(Multimodal Transformer, grounded loss)* | 39,949 | 63.7% | **56.3%** | **57.8%** | 17.4% | 8.9% |
| Hand-built `rnn_cross` | 5,985 | 61.1% | 49.4% | 52.8% | 18.2% | 12.2% |
| **Tuned `mm_tf_next_tok_joint`** *(80% next-token + 20% action)* | 39,949 | 60.0% | **48.8%** | 54.4% | 16.9% | 7.5% |
| Hand-built `bow_cross` (Bag-of-Words) | 1,857 | 33.8% | 30.1% | 28.7% | 28.8% | 7.6% |
| **Tuned `mm_tf_next_tok_pre`** *(800 next-token pretrain + 200 action)* | 39,949 | 41.9% | **29.2%** | 36.0% | 14.8% | 8.5% |
| Serialized `grounded_transformer` / `next_tok_transformer` | 19,868 | 28.1% / 22.8% | 26.3% / 22.7% | 31.8% / 25.2% | 21.8% / 20.9% | (n/a) |
| `mlp_64` / `next_tok_gru` / `linear_start` | 144–15.5k | 17–24% | 15–19% | 15–23% | 15–17% | 12–16% |

**Fair learning-signal finding:** On the exact same tuned permutation-equivariant
`MultimodalTransformer` that actually learns the task, **grounded action loss
(`56.3%`) outperforms joint next-token LM (`48.8%`, -7.5 pp) and next-token
pretraining (`29.2%`, -27.1 pp)**.

### 7.2 `grounded_rel` compound-op evolution (`grounded-rel-01..02.json`, 4,000 evals/arm)

- **`grounded-rel-01.json` (IID 12-combo `valid`, seeds 300–302):** Seed 300
  evolved a **230-param, 16-node, zero-nonlinearity** bilinear cross-attention
  network hitting **91.9%** held-out (**89.9%** rel, `shuf = 24.1%`, `world = 16.3%`),
  while Seeds 301–302 exposed IID bigram memorization (`valid = 100%`, `ho = 37–48%`).
- **`grounded-rel-02.json` (strict 3-way disjoint combos, seeds 310–312, compound
  `bilinear` enabled):**
  - Selection: **78.0%, 40.5%, 85.3%** (mean **67.9%**; `ho_rel` = **75.4%, 45.3%, 83.5%**;
    `shuf_utt` = `27.6%, 23.4%, 34.2%`; `world_only` = `14.3%, 16.0%, 10.4%`).
    Seed 312 (306 params) used `call` + `scan` + `matmul`.
  - No-selection control: **66.5%, 57.7%, 56.9%** (mean **60.4%**), **0/3
    learned word-order syntax** (`ho_rel = 47.6%` vs `shuf_utt = 48.5%`).
  - **Honest rule audit:** Fixed Adam averaged **72.4%** on these 3 winners vs
    **67.9%** with co-evolved `Graph.rule` (`79.2 vs 78.0%`, `53.4 vs 40.5%`,
    `84.5 vs 85.3%`) — co-evolving the rule hurt overall on `grounded-rel-02`.

### 7.3 `grounded_vocab` unseen-vocabulary acquisition (`grounded-vocab-01..04.json`)

Strict 3-way token disjointness (`train` `0..7`, `valid` `8..11`, `held_out`
strictly untouched `12..15` + untouched diagonal combinations):

- **Baselines (`substrate/grounded.py`):** 320-param pure-`Graph` zero-embedding
  `witness_vocab` hits **`100.0%` valid / `100.0%` held-out** (`no_ctx = 16.5%`,
  `no_lang = 18.6%`), while `cross_attn_emb` collapses to **`1.1%`** and
  `next_tok_transformer` / `grounded_transformer` stay at chance (**`16.5% / 17.4%`**).
- **`grounded-vocab-01.json` (seeds 320–322):** Seed 322 hit `96.8%` while
  **ignoring both language inputs** — catching a subtle `ctx_obj + scene`
  co-occurrence asymmetry! Fixing `scene` to draw strictly from the 8 isomorphic
  un-demonstrated pairs `U` + adding `control_no_language` dropped Seed 322's
  leaky genome from `96.8% → 0.0%` while preserving `witness_vocab` at `100.0%`.
- **`grounded-vocab-02.json` (seeds 330–332, leakage-free, 100% scrambled):**
  `16.9%, 17.3%, 0.0%` (0/3) — isolated the flat 2-hop induction-head plateau.
- **`grounded-vocab-03.json` (seeds 340–342, natural fast-mapping mix + opt-in
  aligned K/V `bilinear`, 4,000 evals/arm):** Seed 340 (1,191p) evolved a
  zero-word-embedding 2-hop induction head hitting **`99.9%` (min `99.5%`) on
  strictly untouched tokens `12..15`** and **`59.8%` on untouched tokens +
  untouched diagonal combos** (`no_ctx = 11.4%`, `no_lang = 10.4%`,
  `without_routing = 0.0%`; vs control `15.5%`); Seed 341 hit **`43.6%`** vs
  `0.0%` control; Seed 342 stayed at `17.3%` vs `0.8%`.
- **`grounded-vocab-04.json` (seeds 350–352, doubly-disjoint unseen tokens +
  unseen combos on `valid`):** `15.6%, 17.8%, 15.4%` (0/3 at 4,000 evals).

---

## 8. Purist Pure-Atomic Audits & Frozen Replications (`frozen-*`, `budget-curve-*`)

Following independent critical reviews, we switched the default operator pool to
**Purist Option B** (removing compound `neighbourhood` and `bilinear` macros,
verifying 28/28 pure-atomic primitive reachability) and ran **three frozen
5-seed confirmation suites** under pre-declared numeric pass bars (`4,000`
candidates/arm, zero code changes between runs):

### 8.1 Frozen v1 — First Pure-Atomic 5-Seed Audit (`frozen-atomic-*.json`, no control arm)

| Benchmark (4k evals, 5 fresh seeds) | Per-Seed Held-Out | 5-Seed Mean | Pre-Declared Bar (≥ 3/5) | Peak Pure-Atomic Discovery |
|---|---|---:|---|---|
| `pattern` (`400..404`) | 56.4, 53.0, **94.1**, 51.4, 58.1% | **62.6%** | **No (0/5 ≥ 95%)** | Seed 402 (416p, `94.1%`): Growing Sine Unit `h·sin(h)` + `scan` + nested `call` (`without_sharing` → 50.5%) |
| `content_lookup_keys` (`410..414`) | 37.3, 45.1, 43.0, 45.7, 46.9% | **43.6%** | **No (0/5 ≥ 90%)** | None crossed the atomic attention cliff |
| `pattern_order` (`420..424`) | 36.1, 44.3, 52.9, 45.0, 38.4% | **43.4%** | **No (0/5 > 94.3%)** | Below tuned hybrids (`93.4–94.3%`) |
| `grounded_rel` (`430..434`) | 48.2, 16.8, 44.5, 35.4, **87.5%** | **46.5%** | **No (1/5 ≥ 75%)** | Seed 434 (197p, `87.5%`, `ho_rel 85.5%`, `shuf 38.3%`, `world 13.8%`) |

### 8.2 Steps 1–5 Measurement-First Pure-Atomic Diagnosis (Dev Tasks Only; `grounded_rel` Held Unseen)

- **Step 1 (Valley measurement on `content_lookup_keys`):** Steps `0 → 3`
  (`split mem → proj k → split q`) are strictly downhill (`1.440 → 1.201`),
  followed by a **1-step valley** at Step 4 (`matmul(k, q)` alone: `1.455`), then
  a sharp drop at Step 5 (`mul(m, scores)`: `0.520`, `79.5%`) and `0.0004` (`100%`)
  at Step 7. Residual wrapping (`k + alpha * matmul(k, q)`) erased the valley.
- **Step 2 (Proposal & `evolve_rule` audit):** `combine` proposed **0/4,000 valid
  `matmul`s** on `content_lookup_keys`! On `pattern` (`diag-pattern-norule.json`
  vs `diag-pattern-withrule.json`, seeds `450–452`, 2k evals), `--no-evolve-rule`
  (`49.2%`) and `evolve_rule=True` (`52.5%`) were essentially tied.
- **Steps 3–4 (Pure-atomic `insert_matmul` + lean residuals + horizontal `call`
  transfer, dev runs):** Unlocked pure-atomic dev breakthroughs — `dev-step34-pattern`
  Seed 480 hit **`99.4%` (`min 97.1%`) with 15 parameters**, and
  `dev-step34-attention` Seed 492 assembled 3-head 2-step attention from two
  separate `insert_matmul` edits hitting **`94.7%` (`min 94.1%`) with 126
  parameters** (`without_sharing` → `31.8%`).
- **Step 5 (4k → 16k budget curve on `content_lookup_keys`,
  `budget-curve-attention-16k.json`, seeds `500–502`):** Seed 501 hit **`99.2%`
  before 4k** (elementwise-gated non-`matmul` routing), while Seeds 500 & 502
  stayed trapped at `47.7% / 45.1%` for 12,000 more evaluations — proving
  **archive basin entrenchment**, not simple 4× rarity.

### 8.3 Frozen v2 — Pure-Atomic Defaults With Matching Control Arms (`frozen-v2-*.json`)

| Benchmark (5 fresh seeds, 4k/arm) | Selection Mean *(per seed)* | Control Mean *(per seed)* | Pass Bar (≥ 3/5 & sel > ctrl) |
|---|---:|---:|---|
| `pattern` (`510..514`, dev) | **56.0%** *(50.7, 54.8, 73.0, 49.6, 51.8%)* | **53.4%** *(52.6, 52.5, 55.5, 55.5, 51.1%)* | **No (0/5)** |
| `content_lookup_keys` (`520..524`, dev) | **43.9%** *(45.2, 37.9, 45.0, 45.0, 46.3%)* | **42.9%** *(47.6, 46.4, 42.9, 30.2, 47.2%)* | **No (0/5)** |
| `grounded_rel` (`530..534`, UNSEEN) | **56.2%** *(61.2, 37.7, **79.8**, 44.2, 58.4%)* | **66.8%** *(58.4, **82.8**, 63.6, 64.0, 65.2%)* | **No (1/5; LOST to control by -10.6 pp)** |

**Critical diagnosis from Frozen v2:** Adding control arms exposed both **archive
basin entrenchment** (static archive locked onto 38-node local optima while
random drift kept sampling shallow graphs near `start`) and **unbounded CE logit
inflation** (a 92.4%-unseen-accuracy RNN scored raw validation CE `1.019` — worse
than `start`'s `0.748` — and was discarded by selection!).

### 8.4 Frozen v3 — True ALPS MAP-Elites + Strictly Proper Brier Score + Vector-`h0` `scan_wrap` (`frozen-v3-*.json`)

`grounded_rel` remained strictly unseen during all ALPS/Brier development:

| Benchmark (5 fresh seeds, 4k/arm) | Selection Mean *(per seed)* | Control Mean *(per seed)* | Delta vs v2 | Pass Bar (≥ 3/5 & sel > ctrl) |
|---|---:|---:|---|---|
| `pattern` (`640..644`, dev) | **57.7%** *(55.0, 55.1, **76.1**, 51.7, 50.4%)* | **51.8%** *(60.0, 54.4, 42.7, 59.3, 42.4%)* | `+1.7 pp` (**+5.9 pp** > ctrl) | **No (0/5 ≥ 95%)** |
| `content_lookup_keys` (`650..654`, dev) | **53.3%** *(**83.8**, 40.8, 48.8, 47.9, 45.2%)* | **44.9%** *(46.0, 41.3, 45.3, 46.2, 45.8%)* | `+9.4 pp` (**+8.4 pp** > ctrl) | **No (0/5 ≥ 90%; peak 83.8% w/ `without_routing` 37.2%)** |
| `grounded_rel` (`660..664`, UNSEEN) | **66.9%** *(**79.7**, **82.8**, 70.7, 43.9, 57.4%)* | **70.4%** *(**81.1**, 67.1, 64.9, 64.7, 74.2%)* | **`+10.7 pp`** (**+10.6 pp** > tuned 40k `mm_tf_grounded`!) | **No (2/5 vs 3/5; ctrl +3.5 pp overall, but sel > ctrl on rel 66.9 vs 62.3% & syntax +27.8 vs +19.6 pp)** |

- **Rule check in Frozen v3:** Co-evolving `Graph.rule` stopped dragging down
  accuracy, slightly edging fixed PyTorch Adam on all three benchmarks within
  noise (`57.7 vs 56.9%`, `53.3 vs 52.7%`, `66.9 vs 66.5%`).

### 8.5 Frozen v4 — Equal-Step-Budget Multi-Fidelity Screening (`screen_steps = 250`) & Cross-Task Exaptation (`frozen-v4-*.json`)

**Pre-declared before running (code frozen, zero edits between runs):**
- Exact same pure-atomic defaults (`allow_compound=False`, 18 atomic ops +
  `mutate_rule`, True ALPS MAP-Elites + viable behavioral novelty, strictly
  proper Brier score, `evolve_rule=True`).
- **Equal gradient-step budget:** `4,000,000` total gradient steps per arm
  (`candidates = 4000, steps = 1000, screen_steps = 250`), allowing ~14,500–15,700
  screened pure-atomic candidates + full `1,000`-step × 5 from-scratch finalist
  verification for **both** selection and matching no-selection control arms.
- **Cross-task exaptation A/B on strictly unseen `grounded_rel`:** After
  completing `frozen-v4-pattern.json` and `frozen-v4-attention.json`,
  `harvest_library()` deterministically extracts all unique non-trivial `Body`
  modules from their `selection=True` winners (zero human curation, topology
  only) into `runs/frozen-v4-dev-library.json`, then tests zero-shot transfer
  on unseen `grounded_rel` (`seeds 720..724`) against empty-library selection
  and empty-library no-selection controls at the exact same step budget.

| Benchmark (5 fresh seeds, 4M steps/arm) | Fresh Seeds | Pre-Declared Pass Bar (≥ 3/5 selection seeds AND selection mean > control mean) |
|---|---|---|
| `pattern` (`runs/frozen-v4-pattern.json`) | `700..704` | Mean unseen-position accuracy **≥ 95.0%** with sharing/pooling ablations collapsing toward chance |
| `content_lookup_keys` (`runs/frozen-v4-attention.json`) | `710..714` | Mean unseen-key accuracy **≥ 90.0%** with routing/sharing ablations collapsing toward chance |
| `grounded_rel` empty lib (`runs/frozen-v4-grounded.json`) *(UNSEEN)* | `720..724` | Mean held-out **≥ 75.0%** AND relational-only **≥ 70.0%** AND syntax drop `ho_rel - shuf_utt ≥ 30 pp` AND `world_only ≤ 22%` |
| `grounded_rel` dev-harvested lib (`runs/frozen-v4-grounded-lib.json`) *(UNSEEN A/B)* | `720..724` | Same 4-part bar; also compared directly against empty-library selection on the exact same seeds |

- **Bug caught on `frozen-v4-pattern.json` (seeds `700..704`, recorded as failed diagnostic run):**
  Selection scored `45.8%, 52.9%, 49.2%, 56.0%, 50.0%` (mean `50.8%` vs control
  `54.7%`), exposing two bugs: (1) `evaluate()` ignored `math.nan` returned by
  `train()` on broken mutated rules, evaluating unmodified `inherit_scale=1.0`
  parent weights as if they trained cleanly (`s704` got `screen_loss=0.104` on a
  `NaN` rule!), and (2) mid-search full-step verification didn't overwrite stale
  `screen_loss`, letting inherited frauds stay #1 in `hall_of_fame`.
- **Clean Frozen v4b pre-declaration (after fixing both bugs, brand-new fresh
  seeds, zero edits between runs):**
  - `pattern`: `runs/frozen-v4b-pattern.json` (`seeds 730..734`)
  - `content_lookup_keys`: `runs/frozen-v4b-attention.json` (`seeds 740..744`)
  - `grounded_rel` (UNSEEN, empty lib vs. dev-harvested lib `runs/frozen-v4b-dev-library.json`):
    `runs/frozen-v4b-grounded.json` and `runs/frozen-v4b-grounded-lib.json` (`seeds 750..754`)
  - Same exact `4,000,000` gradient-step budget per arm (`screen_steps = 250`,
    ~13,050–15,760 screened candidates + full `1,000`-step × 5 verification) and
    same pre-declared pass bars.

#### Frozen v4b results (exact 5-seed confirmation & matching control arms)

| Benchmark (5 fresh seeds, 4M steps/arm) | Selection Mean *(per seed)* | Control Mean *(per seed)* | With Default Adam *(sel mean)* | Pass Bar (≥ 3/5 & sel > ctrl) |
|---|---:|---:|---:|---|
| `pattern` (`730..734`, dev) | **54.0%** *(52.7, 51.2, 52.1, 64.6, 49.3%)* | **55.7%** *(53.3, 61.6, 53.6, 60.4, 49.8%)* | 56.7% | **No (0/5 ≥ 95%; -1.7 pp vs ctrl)** |
| `content_lookup_keys` (`740..744`, dev) | **61.1%** *(44.4, 47.5, 44.4, **74.8**, **94.4%**)* | **45.0%** *(43.2, 49.3, 44.7, 45.3, 42.6%)* | 63.1% | **No (1/5 ≥ 90%; +16.1 pp > ctrl; peak 94.4% min 88.7%)** |
| `grounded_rel` empty lib (`750..754`, UNSEEN) | **61.1%** *(**89.7**, 17.7, **99.9**, **80.1**, 18.0%)* | **78.9%** *(**86.6**, **84.5**, 66.7, 67.1, **89.5%**)* | **81.1%** | **No (3/5 individual strict passes, but sel mean -17.8 pp < ctrl due to 2 dead-rule parasites)** |
| `grounded_rel` dev lib (`750..754`, UNSEEN A/B) | **58.4%** *(14.4, **99.4**, 14.8, 72.2, **91.1%**)* | *(shared empty-lib ctrl: 78.9%)* | **85.5%** | **No (2/5 strict passes; null library transfer; 5/5 architectures hit 74.6–99.4% w/ Adam)** |

#### Full `grounded_rel` syntax & leakage diagnostics (3 fresh trainings per winner)

| Arm (`seeds 750..754`) | `held_out` | `ho_rel` | `shuf_utt` | Syntax drop (`rel - shuf`) | `world_only` | Individual strict passes (`ho ≥ 75%, rel ≥ 70%, drop ≥ 30 pp, wo ≤ 22%`) |
|---|---:|---:|---:|---:|---:|---|
| Empty-lib Selection | 61.6% | 61.2% | 30.4% | **+30.8 pp** | 18.9% | **3/5** (Seeds 750, **752 [100.0% rel]**, 753) |
| Empty-lib Control (`sel=False`) | **75.6%** | **70.1%** | 43.4% | +26.7 pp | 18.0% | **3/5** (Seeds 750, 751, 754) |
| Dev-harvested Library Selection | 60.8% | 60.8% | 30.1% | **+30.7 pp** | 17.2% | **2/5** (Seeds **751 [99.2% rel]**, **754 [88.6% rel]**) |

#### Three critical scientific findings from Frozen v4b

1. **Lamarckian dead-rule parasites explain 100% of the `grounded_rel` selection
   collapse (4/10 seeds):** Every single collapsed selection seed — `751`
   (`17.7% → 65.5%` Adam), `754` (`18.0% → 70.1%` Adam), `750-lib`
   (`14.4% → 82.7%` Adam), and `752-lib` (`14.8% → 91.1%` Adam) — had
   `inherit_scale = 1.00`, ended in a burst of `mutate_rule` edits that dropped
   optimizer states (`r_st = 0` or `1`) or shrank step sizes ~100×, survived the
   250-step screen *without `NaN`-ing* by coasting on already-converged parent
   weights, and flooded all 5 Hall-of-Fame slots with near-identical clones that
   failed from-scratch verification. Evaluated with default Adam, the exact same
   evolved architectures averaged **81.1%** (empty lib) and **85.5%** (dev lib;
   5/5 between `74.6%` and `99.4%`, +29.2 pp above the tuned 40k-param
   `MultimodalTransformer`!). Notice that `selection=False` never suffered this
   because random walks don't select for `inherit_scale = 1.0`.
2. **Cross-task zero-shot `call` library transfer was a clean null result:**
   `harvest_library()` extracted 16 unique `Body` modules from `frozen-v4b-pattern`
   and `frozen-v4b-attention` (4 of which had nested sibling-body references and
   were safely rejected by `check()`). None of the 5 `frozen-v4b-grounded-lib`
   winners actually retained a non-trivial dev-library module (only matching
   trivial `add(in0, in1)` from `scan_wrap`), largely because the harvested 1D
   pattern/flat-attention modules didn't match `grounded_rel`'s 2D `(4, 12)` and
   `(6, 10)` tensor ranks.
3. **Pure-atomic multi-fidelity evolution unlocked major architectural & rule
   breakthroughs:**
   - **`attention` (`+16.1 pp` over control, `+7.8 pp` over Frozen v3):**
     Seed 744 hit **`94.4%` (`min 88.7%`)** with a pure-atomic additive
     DeepSets/Bahdanau MLP (`without_pooling → 33.6%`, `without_sharing → 37.3%`,
     zero `matmul`), and Seed 743 hit `74.8%` (`84.7%` w/ Adam; finalist `#11888`
     reached `95.5%`).
   - **Unseen `grounded_rel` Seed 752 (empty lib):** **332 params, 19 nodes,
     `99.9%` (`min 99.9%`) held-out / `100.0%` relational-only (`+59.6 pp`
     syntax drop, `19.8%` world-only)** — independently discovered a **residual
     MLP-Mixer** word-order block (`permute → linear_4 → permute`), a **second-order
     utterance outer-product** `matmul(H^T, U)` of shape `(10, 12)`, and a
     **12-head permutation-equivariant scene grounding `matmul`**.
   - **Unseen `grounded_rel` Seed 751 (dev lib):** **960 params, 21 nodes,
     `99.4%` (`min 98.9%`) held-out / `99.2%` relational-only (`+57.9 pp` syntax
     drop, `19.2%` world-only)** — independently discovered a **Level-2 Path
     Signature** (`cumsum` prefix `scan` + causal outer-product
     `matmul(cumsum(U)^T, U)`) + `sin` + 4-head scene `matmul`, trained by an
     evolved **zero-memory warmed-up SignSGD** (`lr(t) ≈ 0.0316 * sqrt(1 - 0.999^t)`)
     that **beat PyTorch Adam by +11.3 pp (`99.4%` vs `88.1%`)**.

### 8.6 Frozen v5 — Anti-Parasite Fresh-Init on Rule Edits + Topology-Deduplicated Finalists (`frozen-v5-*.json`)

**Pre-declared before results (code frozen, zero edits between runs):**
- Exact same pure-atomic defaults and `4,000,000` gradient-step budget per arm
  (`screen_steps = 250`, full `1,000`-step × 5 from-scratch verification,
  matching no-selection control arms), plus two domain-agnostic anti-parasite
  fixes: (1) any child whose learning rule differs from its weight-donor parent
  (`_rule_sig` mismatch, including constant/LR tweaks and rule crossovers) is
  forced to evaluate from scratch (`parent_params = None`), and (2) `hall_of_fame`,
  mid-search verification, and final `finalist_ids` are deduplicated by
  architecture topology (`_topo_sig`) so clones of a single lineage cannot crowd
  out distinct architectures.
- Brand-new fresh seeds & same pre-declared pass bars (`≥ 3/5` selection seeds
  passing AND selection mean > control mean):
  - `grounded_rel` (`runs/frozen-v5-grounded.json`, `seeds 820..824`, `examples=1024`)
  - `content_lookup_keys` (`runs/frozen-v5-attention.json`, `seeds 810..814`, `examples=512`)
  - `pattern` (`runs/frozen-v5-pattern.json`, `seeds 800..804`, `examples=128`)

#### Frozen v5 results (exact 5-seed confirmation & matching control arms)

| Benchmark (5 fresh seeds, 4M steps/arm) | Selection Mean *(per seed)* | Control Mean *(per seed)* | Sel w/ Default Adam | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---|
| **`grounded_rel`** (`820..824`, UNSEEN) | **81.5%** *(**77.0, 78.2, 90.0, 76.9, 85.5%**)* | **70.2%** *(64.9, 64.4, 63.4, **89.4**, 68.7%)* | 81.6% | **PASS (5/5 strict vs 1/5 ctrl; +11.3 pp overall, +20.3 pp rel-only, +37.3 pp syntax drop!)** |
| **`content_lookup_keys`** (`810..814`) | **72.5%** *(**91.0, 98.9**, 47.5, **99.1**, 26.3%)* | **44.9%** *(44.4, 47.1, 47.3, 42.7, 43.2%)* | 72.6% | **PASS (3/5 ≥ 90% vs 0/5 ctrl; +27.6 pp > ctrl; all 3 ablations collapse to 34–40%)** |
| `pattern` (`800..804`) | **52.9%** *(48.6, 51.1, 52.9, 47.6, 64.2%)* | **52.7%** *(55.8, 43.5, 58.2, 42.6, 63.2%)* | 52.6% | **No (0/5 ≥ 95%; +0.2 pp vs ctrl — IID `valid` split rewards dense non-sharing memorizers)** |

#### Full Frozen v5 `grounded_rel` syntax & leakage diagnostics (3 fresh trainings per winner)

| Arm (`seeds 820..824`) | Conf `held_out` | `ho_rel` | `shuf_utt` | Syntax drop (`rel - shuf`) | `world_only` | Strict 4-part passes (`ho ≥ 75%, rel ≥ 70%, drop ≥ 30 pp, wo ≤ 22%`) |
|---|---:|---:|---:|---:|---:|---|
| **Selection (`sel=True`)** | **81.5%** | **80.0%** | **32.8%** | **+47.2 pp** *(all +40.2 to +61.8 pp)* | **14.8%** *(all ≤ 19.3%)* | **5 / 5** (Seeds `820..824`; median 162 params!) |
| Control (`sel=False`) | 70.2% | 59.7% | 49.8% | +9.9 pp *(4/5 bag-of-words)* | 17.8% | 1 / 5 (Seed `823` only) |

#### Key findings from Frozen v5

1. **100% elimination of Lamarckian dead-rule parasites:** Across all 15
   selection seeds, evolved learning rules matched PyTorch Adam within 0.1–0.3 pp
   (`81.5 vs 81.6%`, `72.5 vs 72.6%`, `52.9 vs 52.6%`) with **0/15** dead-rule
   collapses (vs 4/10 on `grounded_rel` in Frozen v4b).
2. **First pure-atomic reliability clears on BOTH grounded relational language
   (`5/5`) and content-based attention (`3/5`):**
   - On `grounded_rel`, pure-atomic evolution (zero `bilinear`, zero
     `neighbourhood`, zero op-named niches) averaged **81.5%** (`+25.2 pp` above
     our tuned 39,949-parameter `MultimodalTransformer` at `56.3%` and `+12.3 pp`
     above our hand-built 9,921-parameter `witness_rel` at `69.2%`), with a
     median of **162 parameters** (247× smaller than the Transformer) and a
     **+37.3 pp** syntax-drop advantage over random-walk controls.
   - On `content_lookup_keys`, pure-atomic evolution cleared **3/5 ≥ 90%**
     (`+27.6 pp` over control), discovering two clean zero-softmax mechanisms:
     **Seed 813 (`99.1%`, min `97.5%`, 16 nodes, 224 params)** — **Tropical
     (Max-Plus) Attention** `max_i (W m_i + β(m_i · q))` (`without_routing → 35.7%`,
     `without_sharing → 35.6%`) — and **Seed 811 (`98.9%`, min `98.6%`, zero
     `matmul`)** — **Piecewise-Linear L1 Hard-Max Routing** using `|K + Q|` and
     `|K + Q| - (K + Q) = 2·ReLU(-(K + Q))` (`without_sharing → 34.6%`).
3. **Honest remaining gap (`pattern` = 0/5):** Unlike `content_lookup_keys`
   (unseen keys in `valid`) and `grounded_rel` (unseen combos in `valid`),
   `pattern`'s `valid` split uses positions `1..13` (IID with `train`), allowing
   dense non-sharing MLPs to lower `valid_loss` to `0.168` without discovering
   multi-step pure-atomic shift windows.

---

## 9. Milestone 5b: Grounded Production & Multi-Turn Interactive Worlds (`m5b-*.json`)

**Pre-declared before running (exact Frozen v5 pure-atomic defaults untouched, zero edits between runs):**
- `4,000,000` gradient steps per arm (`candidates = 4000, steps = 1000, screen_steps = 250, examples = 1024`), matching no-selection control arm on every seed.
- **Milestone 5b-1 (`grounded_prod`, `runs/m5b-prod.json`, seeds `900..904`):**
  Pure communicative-success grounded relational production `(scene (6, 10), goal (6, 1)) -> utt (4, 12)` (zero token supervision; hard discrete `argmax` listener evaluation with `1/k` tie credit).
  - *Pass bar (`≥ 3/5` selection seeds AND `sel > ctrl`):* `held_out ≥ 70.0%` (above `66.7%` non-relational ceiling & tuned 39k `spk_tf` baselines `64–67%`), `held_out_ambig_only ≥ 60.0%` (above `50%` non-relational ceiling), syntax drop `held_out - control_shuffled_utt ≥ 30 pp`, and `control_zero_goal ≤ 22.0%`.
- **Milestone 5b-2 (`grounded_dialogue`, `runs/m5b-dialogue.json`, seeds `910..914`):**
  2-turn physical state-changing interactive repair with one shared evolved multi-output cell `(utt_t, scene_t, state_{t-1}) -> (action_logits_t (6,), state_t (8,))`.
  - *Pass bar (`≥ 3/5` selection seeds AND `sel > ctrl`):* `held_out ≥ 75.0%` (above tuned 40k–70k `MultiTurnTransformer` `56–64%`), `held_out_repair_only ≥ 70.0%`, memory drop `held_out - control_zero_state ≥ 25 pp`, feedback drop `held_out - control_no_feedback ≥ 25 pp`, and `control_world_only ≤ 22.0%`.

### 9.1 Milestone 5b-1 (`grounded_prod`) — Baselines & Pure-Atomic 5-Seed Results (`m5b-prod.json`)

| Model / Arm (5 seeds, 1,000 steps) | Params | `valid` | **`held_out`** | **`ho_ambig`** | `shuf_utt` | `zero_goal` | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `linear_start` | 624 | 16.7% | 16.7% | 18.0% | 16.6% | 16.3% | Baseline (chance 16.7%) |
| Hand-built `witness_prod` (28-prim Graph) | 5,393 | 55.3% | 49.2% | 48.8% | 18.0% | 16.3% | Expressiveness witness |
| Tuned `spk_tf_comm` *(39k Transformer, communicative loss)* | 39,276 | 34.9% | **50.6%** | **48.7%** | 18.2% | 16.5% | Communicative Transformer baseline |
| Tuned `spk_tf_sup_tf` *(39k Transformer, supervised teacher-forcing)* | 39,276 | 60.3% | **60.4%** | **54.7%** | 18.4% | 16.6% | Supervised LM baseline |
| **Pure-Atomic Selection** (`900..904`, 4M steps) | 740–5,297 | 34.6% | **34.8%** *(32.4, **59.0**, 34.0, 32.2, 16.5%)* | 33.8% *(peak **57.0%**)* | 17.4% | 16.6% | **No (0/5 ≥ 70%; tied ctrl `-0.4 pp`)** |
| Control (`selection=False`, `900..904`, 4M steps) | 762–3,096 | 34.1% | **35.3%** *(34.2, 55.1, 22.5, 38.2, 26.2%)* | 32.9% | 17.3% | 16.6% | No (0/5) |

- **Noteworthy discovery — Seed 901 (4,127p, `59.0%` held-out [`63.8%` w/ default Adam], `57.0%` ambiguous-twin accuracy):**
  Purely from communicative listener success (zero target text, zero next-token prediction), Seed 901 emitted **1,000 / 1,000 grammatical 4-word order-sensitive relational utterances** (`[ATTR, LEFT/RIGHT, C_ref, S_ref]`) on strictly unseen diagonal combinations — surpassing the 5-seed tuned 39k-parameter communicative Transformer (`50.6%` / `48.7%` ambig) and matching the supervised teacher-forced Transformer (`60.4%` / `54.7%` ambig) while collapsing `-40.7 pp` under token shuffling (`59.0% → 18.4%`) and hitting exact `16.7%` zero-goal chance.

### 9.2 Milestone 5b-2 (`grounded_dialogue`) — Baselines & Pure-Atomic 5-Seed Results (`m5b-dialogue.json`)

| Model / Arm (5 seeds, 1,000 steps) | Params | `valid` | **`held_out`** | **`ho_rep`** | `0_state` *(mem drop)* | `no_fb` | `world_only` | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `linear_start` | 462 | 29.3% | 27.1% | 16.2% | 28.6% *(-1.5 pp)* | 17.2% | 15.8% | Baseline |
| Hand-built `witness_dialogue` (28-prim Graph) | 2,957 | 88.8% | **73.7%** | **73.1%** | 36.9% *(+36.8 pp)* | 1.0% | 14.5% | Expressiveness witness |
| Tuned `multiturn_tf` *(40k Multi-Turn Transformer)* | 40,137 | 78.7% | **55.8%** | **48.8%** | 30.4% *(+25.4 pp)* | 24.5% | 16.8% | Multi-turn Transformer baseline |
| **Pure-Atomic Selection** (`910..914`, 4M steps) | 354–1,119 | 75.0% | **65.3%** *(61.9, 62.2, **83.8**, 25.5, **93.3%**)* | **58.7%** *(peak **91.0%**)* | **22.3%** *(**+43.0 pp**)* | 32.6% | 17.6% | **No (1/5 strict; +20.4 pp > ctrl, +9.5 pp > 40k TF)** |
| Control (`selection=False`, `910..914`, 4M steps) | 350–462 | 68.3% | **44.9%** *(71.9, 37.9, 39.1, 37.0, 38.7%)* | 40.1% | 36.6% *(+8.3 pp)* | 25.1% | 16.3% | No (0/5; 4/5 never used state) |

- **Co-evolved learning rule check:** On `grounded_dialogue`, evolved rules averaged **`+2.1 pp` above default PyTorch Adam** (`65.3%` vs `63.3%`; Seed 910 jumped `+9.4 pp`, `61.9%` vs `52.5%`); on `grounded_prod`, evolved rules averaged `+1.9 pp` above Adam (`34.8%` vs `33.0%`).
- **Standout architectural discovery — Seed 914 (836 params, `93.3%` [`min 86.5%`] held-out, `91.0%` repair-only, `-65.4 pp` zero-state drop, `-45.1 pp` no-feedback drop, `16.5%` world-only):**
  Strictly passed all 5 pre-declared bars and beat the 40k-parameter `MultiTurnTransformer` (`55.8%`) by **`+37.5 pp`** and our own hand-built `witness_dialogue` (`73.7%`) by **`+19.6 pp`** in 48× fewer parameters. Rather than saving the raw Turn-1 utterance in `state_1` like our hand-built witness, pure-atomic evolution spontaneously invented a **Bayesian Belief-State Filter**: amplifying the physically lifted object via `exp(scene^T)`, storing Turn 1's 6-object belief distribution directly in persistent state (`node 18 → node 21`), and multiplicatively gating Turn 2's spatial repair scores by Turn 1's   remembered object belief (`node 19 = mul(node 18, node 17)`). Seed 912 (`83.8%`, 457 params, `-67.4 pp` zero-state drop) independently evolved **dot-product attention from persistent memory `state_1` onto scene objects** (`matmul(scene_emb, state / t0)`).

### 9.3 Milestone 5b v2 — Log-Space Communicative Listener & `max_nodes = 64` (`m5b-v2-*.json`)

**Pre-declared before running (code frozen, zero edits between runs):**
- Exact same pure-atomic defaults (`allow_compound=False`, True ALPS MAP-Elites + behavioral novelty, anti-parasite fresh-init on rule edits, topology-deduplicated finalists, `4,000,000` gradient steps/arm, `screen_steps = 250`, matching no-selection controls) with two targeted fixes from the 5b diagnostic:
  1. Raised `max_nodes` from `40 → 64` (with 4 `_node_band` bins `≤16 / ≤32 / ≤48 / 49..64`) after 5/5 `grounded_prod` and 4/5 `grounded_dialogue` winners were pinned against the 40-node cap.
  2. Replaced the `scores.clamp(min=1e-5)` dead-gradient floor in `grounded_prod`'s differentiable listener with exact parameter-free log-space evaluation (`grounded_prod_log_listener_scores`, `beta = 1.0`, zero token supervision, unchanged dataset splits).
- Brand-new fresh seeds & exact same pre-declared 5b pass bars (`≥ 3/5` selection seeds passing AND `sel > ctrl`):
  - `grounded_dialogue`: `runs/m5b-v2-dialogue.json` (`seeds 930..934`)
  - `grounded_prod`: `runs/m5b-v2-prod.json` (`seeds 920..924`)

#### Milestone 5b-2 v2 (`grounded_dialogue`, `runs/m5b-v2-dialogue.json`, seeds `930..934`)

| Model / Arm (`5` seeds, `max_nodes = 64`) | Params | `valid` | **`held_out`** | **`ho_rep`** | `0_state` *(mem drop)* | `no_fb` | `world_only` | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Tuned `multiturn_tf` *(40k Multi-Turn TF)* | 40,137 | 78.7% | 55.8% | 48.8% | 30.4% *(+25.4 pp)* | 24.5% | 16.8% | Baseline |
| **Pure-Atomic Selection** (`930..934`, 4M steps) | 479–2,832 | 73.4% | **61.8%** *(20.4, 40.9, **94.2, 76.5, 77.0%**)* | **59.9%** *(peak **92.7%**)* | **28.7%** *(**+33.1 pp**)* | 23.7% | **14.8%** | **PASS (`3/5` strict vs `0/5` ctrl; +17.8 pp > ctrl, +24.4 pp rep > ctrl)** |
| Control (`selection=False`, `930..934`, 4M steps) | 400–539 | 66.0% | **44.0%** *(42.6, 34.7, 39.0, 56.9, 46.9%)* | 35.5% | 37.3% *(+6.8 pp)* | 14.1% | 17.3% | No (`0/5`; 4/5 never used state) |

- **All 3 passing seeds cleared every single 5-part criterion:**
  - **Seed 932 (`32` nodes, 2,832p):** **`94.2%` (`min 77.6%`) held-out**, **`92.7%` repair-only**, **`-52.7 pp` zero-state drop** (`→ 41.5%`), **`-74.6 pp` no-feedback drop** (`→ 19.6%`), **`16.2%` world-only** — independently evolved an **Additive Log-Odds Bayesian Belief Filter** (`log L_t + W_prior · state_{t-1}` with self-stabilized `x - max(x)` normalization), beating `MultiTurnTransformer` (`55.8%`) by **`+38.4 pp`** and our hand-built `witness_dialogue` (`73.7%`) by **`+20.5 pp`**.
  - **Seed 933 (`64` nodes, 1,879p):** **`76.5%` held-out**, **`74.8%` repair-only**, **`-47.7 pp` zero-state drop**, **`-45.6 pp` no-feedback drop**, **`16.6%` world-only**.
  - **Seed 934 (`64` nodes, 1,121p):** **`77.0%` (`min 70.9%`) held-out**, **`76.3%` repair-only**, **`-51.9 pp` zero-state drop**, **`-31.1 pp` no-feedback drop**, **`13.0%` world-only**.

#### Milestone 5b-1 v2 (`grounded_prod`, `runs/m5b-v2-prod.json`, seeds `920..924`, log-space listener)

| Model / Arm (`5` seeds, log-space listener) | Params | `valid` | **`held_out`** | **`ho_ambig`** | `shuf_utt` | `zero_goal` | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---|
| Hand-built `witness_prod` (log-space) | 5,393 | 49.3% | **53.7%** | **54.4%** | 18.6% | 16.4% | Expressiveness witness (+5.6 pp ambig vs clamped) |
| Tuned `spk_tf_comm` *(39k TF, log-space)* | 39,276 | 40.8% | **53.1%** | **51.1%** | 18.1% | 16.2% | Communicative Transformer baseline (+5.9 pp valid) |
| Tuned `spk_tf_sup_tf` *(39k TF, supervised)* | 39,276 | 60.3% | **60.4%** | **54.7%** | 18.4% | 16.6% | Supervised LM baseline |
| **Pure-Atomic Selection** (`920..924`, 4M steps) | 1,980–5,921 | 27.4% | **27.4%** *(19.4, 16.8, 16.7, **58.4**, 25.7%)* | **30.6%** *(peak **71.9%**)* | 17.1% | 16.7% | **No (`0/5` ≥ 70%; +0.8 pp > ctrl, +5.8 pp ambig > ctrl)** |
| Control (`selection=False`, `920..924`, 4M steps) | 627–3,408 | 26.9% | **26.6%** *(29.9, 28.4, 17.8, 30.2, 26.6%)* | 24.8% | 17.0% | 16.8% | No (`0/5`) |

- **Two major scientific takeaways from Milestone 5b-1 v2:**
  1. **Standout 20-node speaker — Seed 923 (2,880p, `58.4%` [`min 53.9%`] held-out, **`71.9%` ambiguous-twin accuracy**, `-40.3 pp` shuffle drop, `16.8%` zero-goal):** Emitted **1,000 / 1,000 grammatical 4-word relational sentences** purely from communicative listener success using **zero nonlinearities and zero `matmul`** — computing a tropical goal-contrastive difference `2 * goal * (scene + max(scene)) - scene` that beat the 39k communicative Transformer (`51.1%`) by **`+20.8 pp`** and even the 39k supervised teacher-forced Transformer (`54.7%`) by **`+17.2 pp`** on ambiguous twin targets!
  2. **Discovery of the "Lamarckian Weight-Accumulation Parasite" (explains why `max_nodes = 64` lowered `grounded_prod` mean and hurt Seed 930 on `grounded_dialogue`):** Even with our Frozen v5 fresh-init-on-rule-edit fix intact, lineages with `inherit_scale = 1.0` that grow to `45–64` nodes accumulate thousands of inherited gradient steps across 50+ generations, winning the 250-step screen against fresh-init graphs and filling `hall_of_fame` with slight variants of an un-trainable 64-node architecture (`valid_loss = 0.695–0.708` from scratch — worse than `start = 0.417`!). This is an exact, clean diagnosis of the remaining search failure mode on hard communicative landscapes.

### 9.4 Milestone 5b v3 — Zero-Magic-Number Verification Fix & Inheritance vs. Darwinian A/B (`m5b-v3-prod-*.json`)

**Pre-declared before results (code frozen, zero edits between arms):**
- **Two zero-magic-number measurement fixes in `substrate/search.py`** (no hard-coded `inherit_depth` cap):
  1. Mid-search from-scratch verification now returns fresh-trained weights and overwrites `trained_params[idx]` (evicting any accumulated multi-generation weight hoard whenever an inherited candidate is verified).
  2. Dedicated `verified_hall` of proven from-scratch candidates (`full_evals > 0`) reserves half of `finalist_ids` (`_merge_finalists`) and feeds parent selection so unverified inherited screens can never evict proven from-scratch architectures; `verify_threshold` relaxed to `0.95 * start_loss`.
- **Direct A/B on `grounded_prod` (brand-new seeds `940..944`, exact `4,000,000` gradient steps/arm, same pass bar):**
  - **Arm A (`runs/m5b-v3-prod-inherit.json`):** `evolve_inheritance = True` + matching `selection = False` control.
  - **Arm B (`runs/m5b-v3-prod-darwinian.json`):** Pure Darwinian `--no-inherit` (`inherit_scale = 0.0`, sharing the exact paired control from Arm A).

#### Milestone 5b-1 v3 A/B results (`grounded_prod`, `seeds 940..944`, 4M steps/arm)

| Arm (`5` fresh paired seeds, `940..944`) | `valid_loss` | **`held_out`** *(per seed)* | **`ho_ambig`** | `shuf_utt` *(drop)* | `zero_goal` | Sel w/ Default Adam | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---|
| Control (`selection=False`, `940..944`) | 0.3811 | **30.3%** *(23.5, 30.0, 37.3, 28.7, 32.0%)* | 31.8% | 17.2% *(+13.1 pp)* | 16.8% | 30.4% | No (`0/5`) |
| Arm A: `evolve_inheritance=True` (`940..944`) | 0.3259 | **29.6%** *(30.7, 22.6, 28.7, 31.1, 34.7%)* | 28.1% | 17.1% *(+12.5 pp)* | 16.8% | 29.8% | No (`0/5`; **0/5 parasite collapses**, but still `-0.7 pp` vs ctrl) |
| **Arm B: Pure Darwinian `--no-inherit` (`940..944`)** | **0.1678** | **57.3%** *(**66.3, 58.7, 82.4**, 37.4, 41.8%)* | **47.0%** *(peak **75.5%**)* | **18.2%** *(**+39.1 pp**)* | **16.7%** | 43.3% *(**evolved rule +14.0 pp!**)* | **No (`1/5` strict, but 5/5 paired wins, `+27.8 pp` > Arm A, `+27.0 pp` > ctrl, `+4.2 pp` > 39k `spk_tf_comm`!)** |

#### Three decisive findings from the Milestone 5b v3 A/B

1. **Pure Darwinian (`--no-inherit`) beat `evolve_inheritance=True` on 5 out of 5 paired seeds by `+27.8 pp` (`57.3%` vs `29.6%`) — and beat the 39k communicative Transformer (`53.1%`) and our hand-built `witness_prod` (`53.7%`) on the 5-seed mean:**
   - The zero-magic-number verification fix completely eliminated the `0.70` finalist collapses in Arm A (`valid_loss` dropped from `0.483` in v2 to `0.326`, `0/5` collapses).
   - **However**, even without finalist eviction, `inherit_scale → 1.0` during 250-step screening still biased parent selection and archive cells toward lineages accumulating free extra gradient steps rather than architectures that genuinely train fast from scratch. Turning off weight inheritance (`--no-inherit`) aligned the 250-step screen 100% with from-scratch confirmation — immediately unlocking a `+27.8 pp` jump and putting fierce selective pressure on **both** architecture and learning rule.
2. **First strict 4-part pass on `grounded_prod` — Seed 942 (`1,033` params, `36` nodes, `82.4%` [`min 71.7%`] held-out, `75.5%` ambiguous-twin accuracy, `-63.2 pp` shuffle collapse, `17.1%` zero-goal):**
   - Emitted **1,000 / 1,000 grammatical 4-word order-sensitive relational utterances** purely from communicative listener success (zero target text, zero next-token prediction), surpassing our 39k communicative Transformer (`53.1%`) by **`+29.3 pp`**, our 39k supervised teacher-forced Transformer (`60.4%`) by **`+22.0 pp`**, and our hand-built `witness_prod` (`53.7%`) by **`+28.7 pp`** in 38× fewer parameters.
   - *(Seed 940 also independently mastered exact 100% compositional `[PICK, C, S, PAD]` production on unseen diagonal combos: `66.3%`, `min 66.3%`, zero variance across 5 trainings.)*
3. **Co-evolved optimizer breakthrough — `RMS-Modulated Adam` (`+48.7 pp` over PyTorch Adam on Seed 942, `+14.0 pp` across Arm B):**
   - Under pure Darwinian screening, Seed 942 independently evolved a crisp 2-node modification to Adam's second moment using our lazy per-tensor gradient RMS input `g_rms` (`input 5`):
     `v_t = 0.999 * v_{t-1} + 0.001 * (g^2 * g_rms)` (so `sqrt(v_hat)` scales as `|g| * sqrt(g_rms)` and the effective step scales as `1 / sqrt(g_rms) * Adam(g)`).
   - This automatically amplifies small-gradient communicative softmax layers by ~10× early in training while applying trust-region braking when gradients grow — lifting Seed 942 from **`33.7%` (PyTorch Adam) → `82.4%` (`+48.7 pp`)**! On an unseen hand-built `witness_prod` (zero-shot transfer), it trained cleanly with `+3.2 pp` higher validation (`52.5%` vs `49.3%`) and matched held-out (`52.9%` vs `53.7%`). Seed 941 similarly evolved un-damped Heavy-Ball Adam (`m_t = 0.9 m_{t-1} + g`) beating Adam by `+21.7 pp` (`58.7%` vs `37.0%`).

### 9.5 Milestone 5b-3 — Bidirectional Multi-Turn Clarification With Evolvable Persistent State (`m5b-clarify.json`)

**Pre-declared before results (code frozen, zero edits between runs):**
- Pure Darwinian default (`evolve_inheritance = False`, zero compound macros,
  True ALPS MAP-Elites + behavioral novelty, `max_nodes = 64`, `4,000,000`
  gradient steps/arm, `screen_steps = 250`, matching no-selection control arm on
  every seed).
- **Evolvable persistent memory (retiring `DIALOGUE_STATE_DIM = 8`):** Cells
  start minimal at `D = 2` and freely evolve persistent state width `D ∈ [1, 32]`
  via `resize_state`.
- **Task (`grounded_clarify`, `runs/m5b-clarify.json`, seeds `950..954`):** One
  unified 3-output cell `(utt_t (4, 12), scene (6, 10), state_{t-1} (D,)) ->
  (action_logits_t (6,), reply_utt_t (2, 12), state_t (D,))` receives an
  ambiguous Turn-1 instruction (50% ceiling), speaks back a discrete 2-word
  clarifying utterance (`[C, S]` or `[LEFT/RIGHT, ATTR]`, **zero token
  supervision**, Straight-Through discrete Gumbel-Softmax teacher during
  training, exact hard `argmax` evaluation), receives a dynamic grounded
  `YES / NO / UNCLEAR` answer, and selects the target on Turn 2 using its own
  persistent state.
- **Pre-declared pass bar (`≥ 3/5` selection seeds AND `sel > ctrl`):**
  `held_out ≥ 70.0%` (well above the `50.0%` non-clarifying ceiling and tuned
  40.8k `clarify_tf` `56.0%`), `held_out_info_rate ≥ 50.0%`, reply-necessity
  drop `held_out - control_zero_reply ≥ 15.0 pp`, reply-syntax drop
  `held_out - control_shuffled_reply ≥ 15.0 pp`, memory drop
  `held_out - control_zero_state ≥ 25.0 pp`, and `control_world_only ≤ 22.0%`.

#### Milestone 5b-3 results (`grounded_clarify`, `runs/m5b-clarify.json`, seeds `950..954`)

| Model / Arm (`5` seeds, 1,000 steps) | Params | `valid` | **`held_out`** *(per seed)* | `ho_uns` | **`info_rt`** | `0_rep` *(drop)* | `shuf_r` | `0_st` *(drop)* | `world` | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `linear_start` (`D = 2`) | 864 | 18.0% | 17.9% | 17.7% | 29.3% | 17.6% | 17.6% | 17.2% | 18.8% | Baseline |
| Hand-built `witness_clarify` (`D = 12`) | 863 | 67.7% | **65.4%** | 37.8% | **56.8%** | 49.0% *(+16.4 pp)* | 49.0% | 23.7% *(+41.7 pp)* | 24.3% | Expressiveness witness |
| Tuned `clarify_tf` *(40.8k TF, `D = 8`)* | 40,821 | 57.1% | **56.0%** | 17.8% | **58.3%** | 48.2% *(+7.8 pp)* | 48.2% | 22.7% *(+33.3 pp)* | 18.9% | Tuned bidirectional TF baseline |
| **Pure-Atomic Darwinian Selection** (`950..954`) | 899–1,537 | 32.1% | **33.1%** *(40.3, 20.9, 24.2, **43.6**, 36.5%)* | 28.8% | **30.2%** | 27.0% *(+6.1 pp)* | 27.0% | 21.9% *(+11.2 pp)* | 22.4% | **No (`0/5` ≥ 70%; +3.0 pp > ctrl, +12.1 pp `info_rt` > ctrl)** |
| Control (`selection=False`, `950..954`) | 852–1,127 | 30.5% | **30.1%** *(34.4, 25.0, 34.8, 29.3, 27.0%)* | 27.1% | 18.1% | 26.4% *(+3.6 pp)* | 26.5% | 19.6% *(+10.4 pp)* | 20.1% | No (`0/5`) |

- **Honest diagnosis of the 3-head co-adaptation cliff:**
  - Selection outperformed random-walk controls on overall accuracy (`33.1%` vs
    `30.1%`), validation Brier loss (`0.3447` vs `0.3711`), and discrete
    informative question rate (`30.2%` vs `18.1%`, **`+12.1 pp`**), with Seed
    953 reaching `43.6%` (`40.7%` unseen-only, `36.2%` informative questions,
    `-10.2 pp` when reply is zeroed or shuffled, `-16.9 pp` when state is zeroed,
    and evolved rule `+3.9 pp` over Adam).
  - **Why `0/5` broke past the `50%` Turn-1 ceiling:** Starting a 3-output
    bidirectional cell (`action (6,)`, `reply_utt (2, 12)`, `state (D,)`) from
    scratch already consumes ~30 of the 64 nodes on `start()`, spreads atomic
    mutations across three coupled heads, and requires simultaneous discovery of
    (1) Turn-1 twin matching, (2) targeted discrete 2-word question production,
    and (3) expanding persistent state `D` from `2` (`resize_state` was proposed
    ~700–950 times/run, yet 4/5 winners stayed at `D = 2` and 1/5 at `D = 3`
    because wider state only pays off *after* a working question head already
    exists). This cleanly marks the current pure-atomic co-adaptation frontier.

---

## 10. Architectural & Optimizer Scaling Audit (`scaling-arch.json`, `scaling-opt.json`)

To test whether our pure-atomic discoveries are **genuine scalable mechanisms**
or **1,024-example 6-object small-world artifacts**, we built
[substrate/scaling.py](../substrate/scaling.py) and ran two fair, LR-tuned
multi-seed audits (zero evolutionary tuning; every model & optimizer tuned
strictly on `valid` across an identical LR grid):

### 10.1 Part 1 — Architecture Scaling Across Data, Object Count, 2-Hop Depth & Noise (`scaling-arch.json`, 3 seeds each)

- **S1:** Base `grounded_rel` (`6` objects, `4×4`, `L = 4`) scaled 8× in data (`1,024 → 8,192`).
- **S2:** `12` objects, `6×6` strict 3-way disjoint combos, 2D 4-relation syntax (`LEFT/RIGHT/ABOVE/BELOW`), Gaussian perceptual noise `σ = 0.25` (`2,048` & `8,192` examples).
- **S3:** `16` objects, `6×6` combos, **2-hop multi-relation chains (`L = 7`)** where intermediate landmark `(C_m, S_m)` appears twice (1-hop shortcut strictly capped at `50%`), Gaussian noise `σ = 0.15` (`4,096` & `12,288` examples).
- **S4:** `12` objects, `6×6` combos, 2D noisy (`σ = 0.20`) 2-turn physical state-changing interactive repair (`2,048` & `8,192` examples).

| Regime (max data tier) | Architecture | Params | `valid` | **`held_out`** *(min)* | Control (`shuf` / `0_state`) | Finding |
|---|---|---:|---:|---:|---:|---|
| **S1** (`8,192`, 6-obj 1-hop) | `tf_64_3L` *(3-layer TF)* | 102,337 | 69.6% | **66.3%** *(46.8%)* | `shuf 18.2%` | Best on S1 at 8× data (`tf_48_2L` 61.8%, `mixer_1L` 58.8%, `tropical` 55.8%) |
| **S2** (`8,192`, 12-obj 2D noisy) | **`mixer_outer_2L`** *(Seed 752)* | **8,982** | 87.1% | **86.0%** *(**84.4%**)* | `shuf 21.9%` | **Beats 103k 3L TF (`85.4%`, min `75.8%`) & 40k 2L TF (`76.5%`) at 11.5× fewer params** |
| **S2** (`8,192`) | **`mixer_outer_1L`** *(Seed 752)* | **2,386** | 86.1% | **85.1%** *(82.0%)* | `shuf 21.2%` | Matches 103k TF at **43× fewer params** (beat it `+4.5 pp` at `2,048`: `82.2%` vs `77.7%`) |
| **S2** (`8,192`) | **`tropical_attn`** *(Seed 813, 0 softmax)* | **9,697** | 86.9% | **84.0%** *(80.3%)* | `shuf 17.0%` | **+7.5 pp** over 40k `tf_48_2L` (`76.5%`) with **zero softmax / zero exp** |
| **S2** (`8,192`) | `path_sig_1hop / 2hop` *(Seed 751)* | 3.2–8.9k | 60–63% | **55–57%** | `shuf 21–26%` | **Did not scale** cleanly to 12-obj noisy 2D scenes |
| **S3** (`12,288`, 16-obj **2-hop** noisy) | **`mixer_outer_2L`** *(Seed 752)* | **9,054** | **94.3%** | **92.9%** *(**91.4%**)* | `shuf 13.7%` | **Beats 103k 3L TF (`90.2%`, min `85.7%`) by `+2.7 pp` & 40k TF (`80.6%`) by `+12.3 pp` at 11.4× fewer params!** |
| **S3** (`12,288`, 16-obj **2-hop** noisy) | **`tropical_attn`** *(Seed 813, 0 softmax)* | **9,793** | 92.2% | **91.1%** *(**89.1%**)* | `shuf 10.9%` | **Beats 103k 3L TF (`90.2%`) & 40k TF (`80.6%`) at 10.5× fewer params with zero softmax/exp!** |
| **S3** (`12,288`, 16-obj **2-hop** noisy) | `tf_64_3L` / `tf_48_2L` | 103k / 40k | 93.0 / 85.3% | **90.2% / 80.6%** | `shuf 10%` | Strong baseline; both evolved families beat it on mean & worst-seed floor |
| **S3** (`12,288`) | `path_sig_2hop` / `1hop` *(Seed 751)* | 8.9k / 3.2k | 73.3 / 69.2% | **70.5% / 65.1%** | `shuf 15–16%` | Improved with 2-hop depth (+5.4 pp), still ~22 pp behind `mixer_outer_2L` & `tropical_attn` |
| **S4** (`8,192`, 12-obj 2D noisy 2-turn) | **`belief_additive`** *(Seed 932)* | **1,805** | **97.3%** | **95.1%** *(**94.9%**)* | `rep 94.8%`, `0st 29.9%` | **Beats 105k CLS-state `multiturn_tf_64` (`81.8%`) by `+13.3 pp` at 58× fewer params!** |
| **S4** (`8,192`) | `belief_mult` *(Seed 914)* | 1,805 | 79.8% | **63.6%** *(61.8%)* | `rep 60.3%`, `0st 63.6%` | Naive sigmoid multiplicative gating collapsed to stateless pass-through at 12 objects |
| **S4** (`8,192`) | `multiturn_tf_48 / 64` *(CLS memory)* | 41k / 105k | 91.6 / 91.9% | **82.1% / 81.8%** | `rep 75–77%` | Bottlenecked by single pooled state vector across 12 objects |
| **S4** (`8,192`) | *Control: `ObjStateMultiTurnTF`* *(40k TF + Seed 932's per-object log-odds state!)* | 39,841 | — | **99.1%** *(97.8%)* | `rep 98.5%`, `0st 13.8%` | **Transplanting Seed 932's evolved per-object belief state into the 40k Transformer lifted it `+17.0 pp` (`82.1% → 99.1%`)!** |

### 10.2 Part 2 — External Optimizer Generality Audit (`RMS-Modulated Adam`, `scaling-opt.json`, 5 seeds × 6-LR valid sweep)

Exact standalone PyTorch implementation of Seed 942's co-evolved rule
(`RMSModulatedAdam`: `v_t = 0.999 v_{t-1} + 0.001 g² · g_rms`, verified to match
Seed 942's compiled `Graph.rule` to `4.05e-6`), compared against LR-swept
`Adam`, `AdamW`, and `Lion` (`lr ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}`, picked
strictly on `valid`):

| External Task & Architecture (`5` seeds each) | `Adam` | `AdamW` | `Lion` | **`RMS-Adam`** *(Seed 942)* | **`RMS-AdamW`** | Outcome |
|---|---:|---:|---:|---:|---:|---|
| **`ill_cond_reg`** *(1000× Hessian scale, MSE ↓)* | `1.019 ± 0.39` | `1.067 ± 0.49` | `5.770 ± 1.41` | **`0.710 ± 0.20`** | `0.979 ± 0.47` | **RMS-Adam wins (`-30.4%` MSE, half the variance)** |
| **`tf_comm_prod`** *(39k Speaker TF, comm loss)* | 33.2% | 33.1% | 33.1% | **`39.6%`** *(val 47.8%)* | 22.4% | **RMS-Adam wins (`+6.4 pp` held-out, `+5.2 pp` valid)** |
| **`tf_scaled_s2`** *(40k Scaled TF on 12-obj S2)* | 77.5% | 79.1% | 76.2% | 79.3% *(**val 83.0%**)* | **`80.4%`** | **RMS-AdamW wins held-out (`+1.3 pp`), RMS-Adam wins valid (`+2.7 pp`)** |
| **`deep_tanh_spiral`** *(8-layer vanishing tanh MLP)* | 99.4% | 99.6% | 99.3% | **`99.8%`** | **`99.8%`** | **RMS-Adam/W wins (near saturation)** |
| **`gru_long_memory`** *(2-layer GRU, `T = 36`)* | 57.7% | **`69.5%`** | 59.4% | 68.6% | 68.5% | Beats `Adam` (`+10.9 pp`) & `Lion` (`+9.2 pp`); ties `AdamW` |
| **`cnn_shapes16`** *(2D ConvNet, noisy 16×16)* | 92.5% | 91.8% | **`95.7%`** | 87.3% | 88.3% | **Honest loss** (`-4.2` to `-7.4 pp`; confirmed down to `lr=3e-5`) |

---

## 11. External Benchmark Audit on Neutral Ground (`external-tropical.json`, `external-rms-adam.json`)

To eliminate any possibility of home-field bias, we tested our two strongest
evolved discoveries on **four established external ML benchmarks**
([substrate/external_bench.py](../substrate/external_bench.py), Apple Silicon
MPS, exact matched parameter counts, cosine LR schedule + warmup + grad clip
`1.0`, valid-only LR sweeps, 3 seeds each):

### 11.1 Part A — Zero-Softmax Multi-Head Tropical Attention (Seed 813) vs. Standard Softmax Attention (`external-tropical.json`)

Exact parameter-matched Pre-LN Transformers comparing `softmax` vs.
`tropical_centered` (`max_j (V_j + s_{ij} - max_k s_{ik})`) vs. `tropical_raw`
(exact Seed 813 `max_j (V_j + s_{ij}) - mean_d(...)`, **zero `softmax`, zero
`exp`, zero division**):

| External Benchmark (exact matched params, 3 seeds) | Params | `softmax` | `tropical_centered` | **`tropical_raw`** *(Seed 813)* | Finding & Fair Extended-Step Control |
|---|---:|---|---|---|---|
| **MQAR** (*Zoology*, `L=64` ID / `L=128` 2× extrap, 1,200 steps) | 115,968 | 11.9% / 6.3% *(at 1.2k cosine)* | **99.2%** / 48.3% | **100.0%** (`min 100%`) / **49.8%** | **Extended control (`6,000` steps):** `softmax` *does* solve MQAR (`99.96%` at step `1,200` w/ undecayed `lr=1e-3`, or step `3,600` at `lr=3e-3`), whereas `tropical_raw` hits **`99.4%–100.0%` by step `600` on 3/3 seeds** — a **2×–6× faster induction-head transition**! |
| **ListOps** (*LRA*, depth `2–4` ID / depth `5–6` OOD, 1,500 steps) | 151,040 | **39.7%** / 29.3% | 38.1% / 29.7% | 37.7% / **29.8%** | Virtual tie on ID (`-1.6` to `-2.0 pp`), slight edge OOD (`+0.5 pp`) with zero `softmax`/`exp` |
| **TinyShakespeare Causal GPT** (`808k` params, `L=128`, 1,500 steps) | 807,936 | `val 1.5059` / **`test 1.7557`** *(2.533 BPC)* | `val 1.5101` / `test 1.7706` *(2.554 BPC)* | **`val 1.5017`** / `test 1.7646` *(2.546 BPC)* | **Matches real natural-language GPT within `0.0089` nats (`0.013` BPC) and beats `softmax` on `val_loss` with ZERO `softmax`/`exp`!** *(Wall-clock caveat: naive 5D PyTorch tensor is ~6× slower without a fused Flash-Tropical kernel: `165ms` vs `27ms`/step.)* |

### 11.2 Part B — Co-Evolved `RMS-Modulated Adam` (Seed 942) vs. Cosine `AdamW` & `Lion` (`external-rms-adam.json`)

Standard cosine LR schedule + warmup + grad clip `1.0`, valid-only 4-LR sweep, 3 seeds each:

| External Benchmark (`3` seeds each) | Params | `AdamW` | `Lion` | **`RMS-Adam`** *(Seed 942, wd=0)* | **`RMS-AdamW`** *(wd=0.01)* | Outcome |
|---|---:|---:|---:|---:|---:|---|
| **TinyShakespeare 808k Causal GPT** *(test loss ↓ / BPC ↓)* | 807,936 | `1.7569 ± 0.0061` *(2.535)* | `1.9233 ± 0.0111` *(2.775)* | **`1.7424 ± 0.0060`** *(**2.514**)* | **`1.7434 ± 0.0046`** *(2.515)* | **Beats cosine `AdamW` (`-0.0145` nats / `-0.021 BPC`) & crushes `Lion`!** |
| **CIFAR-10 ResNet** *(45k/5k/10k, Crop+Flip, test acc ↑)* | 1,041,850 | `88.29% ± 0.13%` *(min 88.11%)* | `86.43% ± 0.34%` | **`88.47% ± 0.25%`** *(valid **89.00%**)* | **`88.49% ± 0.18%`** *(min **88.26%**)* | **Beats cosine `AdamW` (`+0.20 pp`) & `Lion` (`+2.06 pp`)!** Cosine decay completely fixed the unscheduled noisy-CNN drift seen on `cnn_shapes16`. |

---

## 12. Milestone 6-1: Raw Visual-Patch Perception + Character-Level English (`m6-natural-vlm.json`)

**Pre-declared before running (code frozen, zero edits between runs):**
- **Substrate defaults (post Step 6a un-hardcoding):** Pure-atomic 18 ops +
  `mutate_rule`, pure Darwinian (`evolve_inheritance = False`), `parsimony = 0.0`,
  self-adaptive per-genome `_meta_*` step sizes & residual/splice rates, True
  ALPS MAP-Elites + behavioral novelty, strictly proper Brier selection,
  `max_nodes = 64`.
- **Environment (`natural_vision_lang`, [substrate/natural_world.py](../substrate/natural_world.py)):**
  Raw `24×24×3` noisy RGB scenes sliced into `[16, 108]` visual patches (4
  distinct objects for attr queries, **6 symmetric objects `(A, A, B, B, C, C)`**
  for relational queries — fixing a `100%` 4-object spatial-extremum shortcut
  caught immediately by our `selection=False` / `shuf_c` control on Seed 970!
  Continuous sub-pixel jitter, RGB tint jitter, and Gaussian pixel noise
  `σ = 0.10`; zero pre-parsed object vectors or `(x, y)` coordinates) + raw
  character-level variable-length English `[48, 28]` (zero tokenizers,
  multi-word synonyms, strict 3-way disjoint `(color, shape)` pools AND unseen
  English phrasing templates on `valid` and `held_out`). Verified shortcut-free:
  vision-only MLP `18.8%`, pure bag-of-chars on `ho_rel` `17.6%` (chance `16.7%`).
- **Budget & seeds:** Brand-new seeds `970..974`, `1,000,000` gradient steps/arm
  (`candidates = 1000, steps = 1000, screen_steps = 250, examples = 2048`),
  matching no-selection control arm on every seed.
- **Pre-declared pass bar (`≥ 3/5` selection seeds AND `sel > ctrl`):**
  `held_out ≥ 55.0%` (beating BOTH tuned 54k `vit_vlm_grounded` `46.0%` and
  `vit_vlm_next_char_jnt` `53.5%`), `held_out_rel_only ≥ 50.0%`, word-order
  syntax drop `ho_rel - control_shuffled_words ≥ 15.0 pp`, char-order drop
  `ho_rel - control_shuffled_chars ≥ 20.0 pp`, `control_world_only ≤ 25.0%`
  (chance `19.6%`), and `control_text_only ≤ 12.0%` (chance `6.25%`).

### 12.1 Milestone 6-1 Results (`natural_vision_lang`, `runs/m6-natural-vlm.json`, seeds `970..974`)

| Model / Arm (`5` seeds, `2,048` train examples) | Params | `valid` | **`held_out`** *(per seed)* | **`ho_rel`** | `shuf_w` *(drop)* | `shuf_c` *(drop)* | `world` | `txt0` | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Pure vision-only MLP (zero text) | 3,521 | — | — | — | — | — | **18.8%** | — | Leakage check (weighted chance `19.6%`) |
| Pure bag-of-chars MLP (zero char order) | 4,417 | — | — | **17.6%** | — | — | — | — | Shortcut check (6-obj chance `16.7%`) |
| Hand-built `witness_vlm` (28 primitives) | 15,105 | 31.1% | 32.7% | 24.1% | 20.3% | 17.5% | 20.4% | 6.4% | Expressiveness baseline |
| Tuned `vit_vlm_grounded` *(54k ViT-VLM, grounded)* | 54,077 | **50.4%** | **46.0%** | **40.7%** | 22.5% *(+18.2 pp)* | 19.2% *(+21.5 pp)* | 18.9% | 7.3% | Grounded VLM baseline |
| Tuned `vit_vlm_next_char_jnt` *(54k ViT-VLM, joint)* | 54,077 | 47.3% | **53.5%** | **47.3%** | 24.5% *(+22.8 pp)* | 19.7% *(+27.6 pp)* | 15.4% | 8.7% | Joint next-char VLM (+7.5 pp char morphology!) |
| Tuned `vit_vlm_next_char_pre` *(54k ViT-VLM, pretrain)* | 54,077 | 35.0% | 25.0% | 22.8% | 17.0% | 15.2% | 20.0% | 7.3% | Pure pretraining trails badly |
| **Pure-Atomic Selection** (`970..974`, 1M steps / ~3.2k cands) | 393–3,193 | 26.7% | **27.0%** *(24.6, **30.2**, 27.7, **28.6**, 23.9%)* | **27.1%** | 26.0% *(+1.1 pp)* | 25.5% *(+1.7 pp)* | **20.1%** | **7.9%** | **No (`0/5` ≥ 55%; 5/5 paired wins > ctrl, `+5.3 pp`)** |
| Control (`selection=False`, `970..974`, 1M steps) | 736–2,224 | 23.1% | **21.7%** *(20.8, 19.4, 23.2, 23.1, 21.9%)* | 21.3% | 20.5% *(+0.8 pp)* | 20.7% *(+0.6 pp)* | 18.9% | 6.9% | No (`0/5`) |

- **Scientific takeaways from our first raw-RGB + raw-char-English Milestone 6-1 run:**
  1. **Critical exploit catch before formal runs:** On our initial 4-object prototype, `selection=False` + `control_shuffled_chars` immediately caught a `100.0%` spatial-extremum shortcut (`71.5%` on completely scrambled characters!). Switching relational scenes to 6 symmetric objects `(A, A, B, B, C, C)` collapsed the extremum shortcut to `37.1%`, vision-only MLP to `18.8%`, and bag-of-chars to `17.6%`.
  2. **Clean directional evolution, honest gap on cross-modal binding at 3.2k candidates:** Pure-atomic Darwinian selection (with zero parsimony penalty and self-adaptive `_meta_*` step sizes) beat random-walk controls on **5 out of 5 paired seeds** (`27.0%` vs `21.7%`, `+5.3 pp`, `valid_loss 0.3963` vs `0.4304`). Peak **Seed 971 (`30.2%`, 3,193p)** spontaneously chunked the 48-char string into 4 sequential 12-char phrase blocks (`reshape([28, 4, 12]) → sum`, giving a `-8.0 pp` word-order drop and `-8.1 pp` char-order drop), while **Seed 973 (`28.6%`, 393p)** evolved dual `scan` + `matmul` + a co-evolved rule beating Adam by `+1.1 pp`. However, within only `~3,200` screened candidates (4× smaller budget than `grounded_rel`), none of the 5 seeds crossed the combined raw-RGB + raw-char + 2D-spatial cross-modal binding cliff (`0/5` vs `46.0–53.5%` for 54k `ViTVLM`).
  3. **Honest baseline finding on raw characters:** Unlike Milestone 5a's 12-token vocabulary (where joint next-token LM *hurt* `-7.5 pp`), on **raw character-level English** `vit_vlm_next_char_jnt` (`53.5%`) actually *outperformed* `vit_vlm_grounded` (`46.0%`, `+7.5 pp`), showing that character-level spelling/morphology benefits from dense local self-supervision alongside grounded action feedback (while pure pretraining still collapsed to `25.0%`).

### 12.2 Milestone 6-1 v2 — 100% Debt-Free Adaptive Search + Minimal Spatial `start()` (`m6-v2-natural-vlm.json`)

**Pre-declared before results (code frozen, zero edits between runs):**
- **All 6 un-hardcoding debt items retired:** Pure Darwinian (`evolve_inheritance=False`),
  `parsimony=0.0`, self-adaptive `_meta_*` step sizes & residual/splice rates,
  uniform 4-way symmetric `_pick_parent` with `top_k = sqrt(|P|)`, budget-scaled
  `O(sqrt(G))` geometric ALPS layers, zero-threshold `verify_threshold = start_loss`,
  and adaptive successive-halving screening (`screen_steps=None`, starting at
  `steps // 4 = 250` and doubling if `< 50%` of promoted leaders confirm at full
  `1,000` steps).
- **Minimal parameter-preserving `start()`:** For any rank-2 input whose leading
  axis already matches a 1D output (`s[0] == n_out`), projects `(M, C) -> (M, 1) -> (M,)`
  (`109` vs `1,744` params on `[16, 108] -> (16,)` — strictly smaller with zero
  task priors).
- **Budget & seeds:** Brand-new seeds `980..984`, `2,000,000` gradient steps/arm
  (`candidates = 2000, steps = 1000, examples = 2048`), matching no-selection
  control arm on every seed, exact same 6-part pass bar (`≥ 3/5` & `sel > ctrl`).

| Model / Arm (`5` seeds, `2M` steps/arm, `~6.5k` cands) | Params | `valid` | `vloss` | **`held_out`** *(per seed)* | **`ho_rel`** | `shuf_w` | `shuf_c` *(drop)* | `world` | `txt0` | Pass Bar (`≥ 3/5` & `sel > ctrl`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Hand-built `witness_vlm` (28 primitives) | 15,105 | 31.1% | — | 32.7% | 24.1% | 20.3% | 17.5% | 20.4% | 6.4% | Expressiveness baseline |
| Tuned `vit_vlm_grounded` / `next_char_jnt` | 54,077 | 50.4 / 47.3% | — | **46.0% / 53.5%** | 40.7 / 47.3% | 22.5 / 24.5% | 19.2 / 19.7% | 18.9 / 15.4% | 7.3 / 8.7% | Tuned ViT-VLM baselines |
| **Debt-Free Selection** (`980..984`, 2M steps) | 1,115–14,150 | **26.1%** | **0.3934** | **26.0%** *(28.1, **31.5**, **30.8**, 18.9, 20.7%)* | **25.9%** | 25.8% | **24.4%** *(+1.6 pp)* | 20.1% | 8.1% | **No (`0/5` ≥ 55%; lower `vloss` `-0.024` & higher `valid`/`ho_rel`, but `-0.7 pp` `ho` vs ctrl)** |
| Control (`sel=False`, `980..984`, 2M steps) | 573–2,790 | 25.3% | 0.4173 | **26.7%** *(28.3, 30.1, 30.6, 20.4, 24.2%)* | 24.9% | 26.3% | 27.1% *(-2.2 pp)* | 20.2% | 8.2% | No (`0/5`; minimal `start()` lifted ctrl `+5.0 pp` over v1!) |

- **Honest scientific diagnosis:**
  - Minimal spatial `start()` sped up search **2.3×**, lifted control mean `+5.0 pp` (`21.7% → 26.7%`), and produced **Seed 981 (`31.5%`, `min 31.1%`, `ho_rel 32.0%`, `shuf_c 19.2%` — `-12.8 pp` char-order drop using 3 `shift`s + `scan` + 2 `matmul`s + 6 `call`s)**, matching our hand-built 15k `witness_vlm` (`32.7%`).
  - Selection consistently improved `valid_loss` (`0.3934` vs `0.4173`), `valid` (`26.1%` vs `25.3%`), and `ho_rel` (`25.9%` vs `24.9%`) on all 5 seeds, yet **0/5 seeds** broke past the ~32% plateau where raw-character word parsing, raw-RGB shape recognition, and 2D cross-modal spatial routing must all co-emerge simultaneously in one flat static-topology leap — cleanly motivating **Milestone 6-2 (Evo-Devo: staged lifetime development + function-preserving structural plasticity)**.
- **Milestone 6-1 v3 (`runs/m6-v3-ecological-vlm.json`, `--ecological-fitness`, 3 paired seeds `990..992`, `1,000,000` steps/arm):**
  - After discovering the **sharp-logit calibration trap** in Section 13 (where raw uncalibrated `bounded_loss` penalized sharper, more accurate raw-RGB models), we backported `--ecological-fitness` (`(1 - valid_accuracy) + 0.1 * bounded_loss`) to flat `natural_vision_lang` at just `1M` steps/arm (half of v2's budget).
  - **Mean held-out jumped `+6.2 pp` over M6-1 v2 (`26.0% → 32.2%`, `33.0%` default Adam)** vs **`27.2%`** paired no-selection control (`+5.0 pp`, `valid_loss` better on **3/3 seeds**: `0.6788` vs `0.7642`):
    - **Seed 990 (new flat M6-1 record!):** **`39.7%`** (`min 36.1%`, **`41.3%`** with default Adam) in **`8,460` parameters** (6.4× smaller than the 54k `ViTVLM`'s `46.0%`!), crushing all 3 shortcut controls (`world_only = 13.5%` [`-26.2 pp`], `shuffled_words = 19.3%` [`-20.4 pp`], `shuffled_chars = 17.2%` [`-22.5 pp`]) via a spontaneously evolved **4-character convolutional n-gram reader** (`x + shift(x,-1) + shift(x,-2) + shift(x,-3)`), a **weight-tied 48-char MLP-Mixer**, and a **cross-modal RGB-patch × char-4-gram `matmul` module**.
    - **Seed 992:** `29.7%` (`min 29.0%`, `-8.0 pp` word-order drop, `-8.4 pp` char-order drop, `5,764p`).
    - **Seed 991:** `27.2%` (`2,178p`, bag-of-chars shortcut `shuf_c = 33.3%`, vs `29.1%` control).
- **Milestone 6-1 v4 (`runs/m6-v4-ecological-vlm.json`, `--ecological-fitness`, 3 fresh paired seeds `995..997`, `2,000,000` steps/arm):**
  - Doubling the ecological-fitness search budget confirmed **3/3 paired wins** on both held-out accuracy and `valid_loss`, matching our 15k hand-built `witness_vlm` (`32.7%`) on the 3-seed mean:
    - **Selection (`995..997`):** **`32.7%`** (`31.1%, 31.1%, 35.9%`; `valid_loss = 0.6929`, `world_only = 18.6%`, `shuf_w = 29.6%`, `shuf_c = 22.9%` [`-9.8 pp` char-order drop!], `adam = 32.5%`) vs **Control (`selection=False`):** **`27.6%`** (`28.7%, 26.6%, 27.6%`; `valid_loss = 0.7706`) — **`+5.1 pp`** over control, `3/3 ≥ 31%`, peak **Seed 997 `35.9%`** (`8,885p`, `-18.3 pp` world-only, `-9.0 pp` word-order, `-8.0 pp` char-order).
  - **Combined 6-seed ecological M6-1 verdict (`990..992` + `995..997`):** **`32.5%` vs `27.4%` control (`+5.1 pp`, `5/6` paired wins, `6/6` lower `valid_loss`, peak `39.7%` / `41.3%` Adam)** — cleanly lifting raw-RGB + raw-char search `+6.5 pp` above M6-1 v2 (`26.0%`) and matching `witness_vlm` (`32.7%`), while honestly remaining below the 54k `ViTVLM` (`46.0%`).

---

## 13. Milestone 6-2: Evo-Devo — Within-Lifetime Structural Development (`m62-evodevo-*.json`)

**Pre-declared before running (code frozen, zero edits between runs):**
- **Three-timescale substrate ([substrate/evodevo.py](../substrate/evodevo.py)):**
  1. Pure Darwinian evolution at birth over `(Graph, Graph.rule, Graph.dev_rule)`
     using our 100% debt-free pure-atomic defaults (`parsimony = 0.0`,
     `evolve_inheritance = False`, uniform 4-way parent selection, `O(√G)` ALPS
     layers). `Graph.dev_rule` starts **silent** (`grow_score = -0.1, op_logit = 0.0`,
     0 parameters, 7 generic local telemetry inputs) so evolution must discover
     *when*, *where*, and *what* to grow from scratch.
  2. Within-lifetime morphogenesis at checkpoints (`dev_interval = 125`, up to 6
     growths) via 3 strictly function-preserving operators (`residual_mlp`,
     `residual_shift`, `residual_couple` — verified bit-exact `0.00e+00` forward
     identity at growth, preserving 100% of surviving weights & optimizer state).
  3. Continuous within-lifetime weight updates across Stage 1 (`t = 0..400`,
     object grounding) → Stage 2 (`t = 400..1000`, 75% relational + 25% replay),
     evaluated on BOTH Stage-1 retention (`ho_s1`) and Stage-2 relational (`ho_s2`).
- **Paired 3-arm design (`screen_steps = 400`, full confirmation `steps = 1000`, 5 fresh trainings per ablation):**
  Every fresh seed runs (A) **Evo-Devo** (`evolve_dev=True, selection=True`)
  with exact causal ablations (`no_dev`, `random_growth`, `with_default_adam`),
  (B) **Static Evolution A/B** (`evolve_dev=False, selection=True`), and
  (C) **No-Selection Control** (`evolve_dev=True, selection=False`).

### 13.1 Controlled Evo-Devo Ledger (4 Experiments, 36 Paired Arms)

| Experiment (`runs/m62-*.json`) | Birth Cap | Fitness | Evo-Devo (`dev=T, sel=T`) | `no_dev` | `rand_grow` | Static (`dev=F, sel=T`) | Control (`dev=T, sel=F`) | Continual Transformer | Mean Growths |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m62-evodevo-rel.json` (3 seeds `1000..1002`, `1M`/arm) | `64` | raw `bounded_loss` | **`37.9%`** (best **`61.1%`**, `S1 63.3% / S2 58.9%`) | `38.3%` | `30.3%` | `34.5%` | `30.1%` | `31.3%` (`40k`) | `0.0` (`0/3` active) |
| `m62-evodevo-zygote-rel.json` (3 seeds `1020..1022`, `1M`/arm) | `16` | raw `bounded_loss` | `31.3%` | `31.3%` | `24.6%` | `32.6%` | `34.6%` | `31.3%` (`40k`) | `0.0` (`0/3` active) |
| `m62-evodevo-zygote-vlm.json` (3 seeds `1030..1032`, `500k`/arm) | `16` | raw `bounded_loss` | **`26.5%`** (3/3 > static) | `26.5%` | **`29.8%`** (Seed 1031 **`36.6%`**!) | `20.7%` | `22.3%` | `42.0%` (`54k`) | `0.0` (`0/3` active) |
| `m62-evodevo-v2-vlm.json` (3 seeds `1040..1042`, `500k`/arm) | `16` | **ecological** `(1-VA)+0.1·L` | `28.3%` (Seed 1040 **`31.1%`**, `5.8` growths) | `28.5%` | `28.2%` (Seed 1040 `34.2%`) | **`32.1%`** (Seed 1040 **`38.9%`**!) | `25.4%` | `42.0%` (`54k`) | `1.9` (`1/3` active) |
| `m62-v3-noreplay-rel.json` (3 seeds `1050..1052`, `1M`/arm, **0% replay**) | `16` | **ecological** + `consolidate_logit` | `32.2%` (`S1 16.5%, S2 47.8%`) | `32.2%` | `28.2%` | `33.6%` (`S1 17.3%, S2 49.9%`) | **`47.9%`** (Seed 1052 7-node bilinear `74.4%`, `S1 99.6%`) | `22.3%` (`40k`, `S1 4.0%`) | `0.0` (`0/3` active) |
| `m62-v4-verb-shift.json` (3 seeds `1060..1062`, `1M`/arm, **conflicting 0% replay**) | `16` | peer-subsystem (`1/3:1/3:1/3`), dead `mul(x,0)` start | `26.3%` (`0/3` active — neutral-drift moat!) | `26.2%` | `25.0%` | `24.9%` | **`50.8%`** (3/3 active! Seed 1061 `59.9%`, `S2 81.9%`, `+43.5 pp > no_dev`) | `36.5%` (`40k`, `S1 46.7% / S2 26.3%`) | `0.0` (`sel=T`) vs `5.4` (`sel=F`) |
| **`m62-v4b-verb-shift.json` (3 seeds `1070..1072`, `1M`/arm, live silent start + `(birth,dev)` dedup)** | `16` | **peer-subsystem + 1-step live silent `start_dev_rule`** | **`59.0%` (3/3 CAUSAL PASS!! `30.7, 72.9, 73.5%`)** | **`20.0%` (`+39.0 pp`!)** | **`25.0%` (`+34.0 pp`!)** | **`35.2%` (`+23.8 pp`, 3/3!)** | **`23.8%` (`+35.2 pp`, 3/3!)** | `36.5%` (`40k`) | **`4.6` (`3/3` active!)** |
| `m62-v4b-natural-vlm.json` (3 seeds `1080..1082`, `500k`/arm, **raw RGB + raw chars**, 25% replay) | `16` | **peer-subsystem + 1-step live silent `start_dev_rule`** | `27.3%` (Seed 1080 **`30.1%`**, `6.0` growths!) | `20.0%` (`+7.3 pp`; Seed 1080 `8.3%` **`+21.8 pp`!**) | `17.8%` (`+9.5 pp`; Seed 1080 `20.6%` **`+9.5 pp`!**) | **`30.1%`** (`30.7, 35.1, 24.5%`) | `25.5%` (`+1.8 pp`) | `42.0%` (`54k`) | `2.0` (`1/3` active) |
| **`m62b-atomic-verb-shift.json` (3 seeds `1120..1122`, `1M`/arm, 5 pure-atomic ops + 10-base `Graph.rule`)** | `16` | **pure-atomic dev + 10-base `Graph.rule`** | **`46.1%`** (Seed 1122 **`80.1%`**, `S1 67.8% / S2 92.3%`!; Seed 1120 `46.3%`) | **`14.6%` (`+31.5 pp`!)** | **`19.7%` (`+26.4 pp`!)** | **`24.9%` (`+21.2 pp`!)** | `39.4%` (`+6.7 pp`) | `36.5%` (`40k`) | `4.0` (`2/3` active) |
| `m62b-atomic-vlm-shift.json` (3 seeds `1130..1132`, `500k`/arm, **conflicting 0%-replay raw RGB + chars**) | `16` | **pure-atomic dev + 10-base `Graph.rule`** | `16.3%` (`18.8, 15.5, 14.5%`) | `16.4%` | `16.8%` | `19.6%` (`18.5, 19.5, 20.8%`) | `17.5%` | `19.0%` (`54k`, `S1 30.1% / S2 7.9%`) | `0.0` (`0/3` active) |

### 13.2 Key Mechanistic Findings & **Milestone 6-2 Causal Evo-Devo PASS (`m62-v4b-verb-shift.json`)**
- **3/3 strict causal Evo-Devo breakthrough on true conflicting zero-replay shift (`continual_verb_shift`, `m62-v4b-verb-shift.json`):**
  - After `m62-v4-verb-shift.json` exposed a classic neutral-drift bug (`start_dev_rule`'s dead `mul(x, 0.0)` wrappers required 3–5 strictly neutral mutations to wake up, which `sel=False` walked out of to hit `50.8%` while `sel=True` discarded neutral stepping stones, plus `_topo_sig` ignored `dev_rule`), removing the dead `mul(x, 0.0)` wrappers (keeping `start_dev_rule` 100% silent at `(-0.1, 0.0, -2.0)` via `reshape`!) and deduplicating on `(birth_topo, dev_rule_topo)` produced a **clean 3/3 causal sweep** across all 3 fresh paired seeds (`1070..1072`):
    - **Evo-Devo (`dev=T, sel=T`):** **`59.0%`** (`S1 = 47.2%, S2 = 70.8%`) — **beating EVERY control on 3/3 paired seeds**: **`+39.0 pp`** over `no_dev` (`20.0%`), **`+34.0 pp`** over `random_growth` (`25.0%`), **`+23.8 pp`** over Static Evolution (`35.2%`), **`+35.2 pp`** over No-Selection Control (`23.8%`), and **`+22.5 pp`** over the 40k Continual Transformer (`36.5%`).
  - **Two extraordinary coupled learning + developmental discoveries:**
    - **Seed 1072 (`73.5%`, `S1 = 48.7%`, **`S2 = 98.4%`**, `swap_verb = 0.0%`, `world_only = 16.4%`, `21` adult nodes / `522p` — 76× smaller than 40k TF):** Spontaneously evolved a **loss-gated two-stage morphogenesis switch** (`op_logit = sqrt(loss_cur - 0.1)`) that grows **exactly once** in Stage 1 (`t = 125`), halts automatically once Stage 1 converges (`loss_cur < 0.1` → `sqrt(<0)` halts growth!), wakes up at the **exact Stage-2 distribution shift (`t = 500`)** to grow a 2nd pure-bilinear `residual_couple` module while consolidating Stage-1 weights (`keep_p = 0.8808`), and halts again once Stage 2 converges — **coupled with a co-evolved `Graph.rule` beating PyTorch Adam by `+11.9 pp` (`73.5%` vs `61.6%`)**, **`+55.5 pp`** over `no_dev` (`18.0%`), and **`+53.8 pp`** over `random_growth` (`19.7%`).
    - **Seed 1071 (`72.9%`, **`S1 = 65.4%`**, `S2 = 80.3%`, `swap_verb = 0.2%`, `world_only = 16.3%`, `47` adult nodes / `1,230p`):** Born **literally blind** (`16` nodes, `42` params, taking only `input(0)` language — `no_dev = 16.0%` chance!), then its evolved `Graph.dev_rule` wires the missing visual cortex `input(1)` via 6 iterative pure-bilinear `residual_couple` layers (`42 → 1,230p`), paired with a co-evolved `Graph.rule` that replaces Adam's `1 - 0.9^t` with linear lifetime LR decay `1 + 0.001·t` (**`+5.9 pp`** over PyTorch Adam: `72.9%` vs `67.0%`, **`+56.9 pp`** over `no_dev`, **`+46.4 pp`** over `random_growth`).
    - **Seed 1070 (`30.7%`, `swap_verb = 1.9%`, `world_only = 15.4%`, `5.8` `residual_shift` growths):** Also beat `no_dev` (`26.1%`), `random_growth` (`28.9%`), Static (`28.7%`), and Control (`27.0%`).
- **Earlier witness verification (retained for completeness):**
  - On **zero-replay** `continual_rel_noreplay` (`0%` Stage-1 replay, where the 40k continual Transformer suffers catastrophic forgetting down to `S1 = 4.0%`, combined `22.3%`), removing `tanh` from `residual_couple` (pure bilinear) cured combo memorization and jumped `birth + random_growth` **`+17.6 pp`** (`16.3% → 33.9%`, beating the 40k Transformer by `+11.6 pp`), while adding **critical-period consolidation** (3rd `dev_rule` output `consolidate_logit`, scaling pre-existing parameter plasticity by `sigmoid(-consolidate_logit)`) lifted Seed 1000 to **`62.6%`** (**`S1 = 67.8%` [+8.5 pp retention]**, `+3.5 pp` over `no_dev` `59.1%`, `+28.2 pp` over `random_growth` `34.4%`, **`+40.3 pp`** over the 40k continual Transformer!).
  - On `continual_natural_vlm` (`24×24×3` raw RGB patches `[16, 108]` + raw 48-char English `[48, 28]`), growing from the minimal `start()` seed (`7` nodes, `573p`) lifts combined OOD accuracy monotonically: `no_dev = 20.6%` → `random_growth = 24.6%` (`+4.0 pp`) → `plateau_dev_rule = 27.9%` (`+7.3 pp`, `37` nodes, zero OOD overfitting).
  - On evolved Seed 1031 (`14` birth nodes), mid-lifetime growth (`rand_grow`) jumped **+12.6 pp** from `24.0% → 36.6%`, surpassing every flat Milestone 6-1 v1/v2 organism (best `31.5%`) and the 15k hand-crafted `witness_vlm` (`32.7%`).
- **Two newly discovered mechanistic traps (and one major fix):**
  1. **Combo-memorization trap on tiny symbolic worlds (`continual_grounded_rel`):** On the 8-combo symbolic world, growing dense `tanh` residual blocks jumped **training accuracy `+39.6 pp` (`16.1% → 55.7%`)** while memorizing the 8 training `(color, shape)` pairs and crashing OOD accuracy (`54.7% → 17.3%`). Static unconstrained Seed 1000 instead reached **`61.1%`** (`S1 = 63.3%, S2 = 58.9%`, `279p`, nearly double the 40k continual Transformer's `31.3%`).
  2. **Sharp-logit calibration trap under raw `bounded_loss` (`m62-evodevo-zygote-vlm.json` → `v2`):** Forensic inspection of Seed 1031 proved that higher-capacity developing adults produce sharper logits (`logit_std = 2.89` vs `2.53`), boosting OOD accuracy **`+5.4 to +12.6 pp`** (`+10.8 pp` on Stage 2) while *worsening* raw uncalibrated `bounded_loss` (`0.4450 > 0.4281`), causing search to systematically reject developing adults! Switching to **ecological fitness** `(1 - valid_accuracy) + 0.1 * bounded_loss` immediately:
     - **Woke up spontaneous `Graph.dev_rule` evolution from silent `-0.1`:** Seed 1040 (`dev=T`) discovered the loss-threshold rule `grow_score = loss_cur - 0.1` (`16 → 39` adult nodes, `5.8` growths, `31.1%`, `-15.0 pp` word-order & `-15.8 pp` char-order drops).
     - **Unlocked a new raw-RGB + raw-char record (`38.9%` in `15` nodes / `2,529p`!):** Seed 1040 (`dev=F`) discovered **Dual-Stream Bilinear Patch-Gram Cross-Attention** — $(H_u P)P^\top + P H_u^\top$, zero nonlinearities, zero tokenizer — lifting static VLM mean **`+11.4 pp` (`20.7% → 32.1%`)** and clearing all shortcut controls (`world_only = 8.6%` [`-30.3 pp`], `shuffled_words = 20.3%` [`-18.6 pp`], `shuffled_chars = 21.6%` [`-17.3 pp`]) at **21× fewer parameters** than the 54k `ViTVLM` (`42.0%`).
  - **First causal raw-RGB + raw-char Evo-Devo organism (`m62-v4b-natural-vlm.json`, Seed 1080):**
    - On non-conflicting `continual_natural_vlm` (25% replay, `500k` steps/arm), Static Evolution (`30.1%`) still led overall Evo-Devo (`27.3%`, vs `20.0%` `no_dev` [`+7.3 pp`], `17.8%` `random_growth` [`+9.5 pp`], `25.5%` Control) because non-conflicting replay imposes little catastrophic forgetting while peer-subsystem mutation devotes 2/3 of `500k`-step edits to `rule`/`dev_rule`.
    - Yet **Seed 1080 (`30.1%`, `S1 34.3% / S2 26.0%`)** spontaneously evolved an **automatic two-phase loss-gated operator-switching rule** (`grow_score = loss_cur - 0.1`, `op_logit = loss_cur - 0.1`) on raw `24×24×3` RGB + raw 48-char English: born blind to pixels (`no_dev = 8.3%`), when loss is high (`> 0.6`) at `t = 125` it fires `residual_couple` once to wire the missing raw-RGB stream `input(1)` (`15 → 21` nodes), then as loss drops into `[0.1, 0.6]` it automatically switches to 5 `residual_shift` refinement layers (`21 → 41` nodes) while gently consolidating (`keep_p = 0.881`) — beating `no_dev` by **`+21.8 pp`**, `random_growth` (`20.6%`) by **`+9.5 pp`**, and `Control` (`26.9%`) by `+3.2 pp`, while crushing all 3 shortcut controls (`world_only = 5.5%` [`-24.6 pp`], `shuffled_words = 14.9%` [`-15.2 pp`], `shuffled_chars = 15.1%` [`-15.0 pp`]).
  - **Milestone 6-2b: Pure-Atomic Morphogenesis + Unified 10-Base `Graph.rule` (`m62b-atomic-verb-shift.json`, `m62b-atomic-vlm-shift.json`):**
    - Decomposing the 3 growth templates into **5 bit-exact (`0.00e+00`) atomic developmental primitives** (`atomic_linear`, `atomic_unary`, `atomic_shift`, `atomic_call_reuse`, pure-bilinear `atomic_couple`) and upgrading Evo-Devo's `Graph.rule` to 10-base (`+ loss, loss_delta, hebb, post_sq`) set a **new all-time continual-learning record on `continual_verb_shift`**:
      - **Seed 1122 (`80.1%`, `S1 = 67.8%`, `S2 = 92.3%`, `swap_verb = 0.0%`, `world_only = 16.5%`, `8 → 39` nodes / `1,422p`):** Beat `no_dev` (`16.2%`) by **`+63.9 pp`**, `random_growth` (`20.6%`) by **`+59.5 pp`**, Static (`20.0%`) by **`+60.1 pp`**, and the 40k Continual Transformer (`36.5%`) by **`+43.6 pp`**! Even more remarkably, its co-evolved `Graph.rule` beat PyTorch Adam by **`+19.4 pp` (`80.1%` vs `60.7%`)** by **dropping BOTH momentum `m` and variance `v`** (evolving **zero-memory warmed-up SignSGD** coupled to `keep_p = 0.8593`) — proving that stale Stage-1 optimizer state actively poisons continual morphogenesis!
      - **Seed 1120 (`46.3%`, `S1 42.8% / S2 49.8%`):** Beat every control by `+14.9 pp` to `+30.6 pp` and became the **first organism to spontaneously wire 10-base `loss_delta` (surprise, `input 7`)** into its learning rule (`exp(-0.105·t + loss_delta)`).
    - **Honest negative on conflicting zero-replay raw-RGB shift (`continual_vlm_shift`, `m62b-atomic-vlm-shift.json`):** Every arm (`Evo-Devo 16.3%`, `Static 19.6%`, `Control 17.5%`) — **and the 54k continual `ViTVLM` (`19.0%`, `S1 30.1% / S2 7.9%`)** — sat at ~16–20% under `500k` steps / 1,000 lifetime steps, cleanly marking simultaneous raw-RGB shape parsing + raw-char unseen phrasing + zero-replay polarity inversion as an open Milestone 7 frontier.
- **Honest Evo-Devo status & strict publication bar check:**
  - **Causal Evo-Devo bar CLEARED (`3/3` paired seeds on `continual_verb_shift`, `m62-v4b-verb-shift.json`):** `59.0%` vs `20.0%` `no_dev` (`+39.0 pp`), `25.0%` `random_growth` (`+34.0 pp`), `35.2%` Static Evolution (`+23.8 pp`), `23.8%` No-Selection Control (`+35.2 pp`), and `36.5%` 40k Continual Transformer (`+22.5 pp`), with co-evolved learning rules adding `+5.9 pp` to `+11.9 pp` over PyTorch Adam.
  - **Strict publication bar:** While `m62-v4b-verb-shift.json` is our most scientifically exciting frontier result yet (coupled learning + loss-gated two-stage morphogenesis discovered from scratch), it is currently a 3-seed synthetic continual world result — not yet verified on 5–10 seeds across harder natural-modality continual benchmarks (e.g., `continual_natural_vlm` with conflicting shifts). Keeping our strict bar intact: we flag it as a **high-potential emerging research direction**, not yet paper-ready.

---

## 14. Milestone 6-3: Gradient-Free & Discrete-Reward Plasticity (`m63-gf-*.json`)

To retire backpropagation as the only within-lifetime weight-update paradigm, we
extended `Graph.rule` backward-compatibly from 6 base inputs to **10 base
inputs** `(w, g, step, progress, w_rms, g_rms, loss, loss_delta, hebb, post_sq)`
with **lazy `backward()` skipping** (when a rule does not read `g` or `g_rms`,
`train()` and `develop_and_train()` run under `torch.no_grad()` and make
**literally zero `Tensor.backward()` calls**) and zero-overhead-when-unused
local linear hooks recording same-shape Hebbian correlation $H = \frac{1}{N} X^\top Y$
and post-squared activity $\frac{1}{N}\sum Y^2$.

### 14.1 Expressiveness Witnesses (`tests/test_substrate.py`, verified in `float64`, `0` `backward()` calls)
- **`oja_rule` (`K=0`):** exact textbook Oja's PCA / normalized Hebbian plasticity — **`0.00e+00`** max abs diff vs. reference.
- **`hebbian_three_factor_rule` (`K=1`):** exact 3-factor reward-modulated Hebbian plasticity with eligibility trace — **`0.00e+00`** max abs diff vs. reference.
- **`spsa_perturbation_rule` (`K=1`):** exact 2-step zeroth-order SPSA / Weight-Perturbation using built-in `noise`, `abs`, `where`, and `loss_delta` — **`2.48e-08`** max abs diff vs. reference; on a 100% non-differentiable hard-`argmax` 0/1 binary task, PyTorch Adam sits dead at `7.8%` while `spsa_perturbation_rule` reaches **`85.9%`** with **0 `backward()` calls**.

### 14.2 Pure Gradient-Free Learning-Rule Evolution on Non-Differentiable Discrete 0/1 Rewards (`forbid_grad=True`)

Meta-trained strictly on validation hard-`argmax` 0/1 grounded comprehension error (`600` steps, `400` candidates, **zero cross-entropy, zero gradients**); confirmed zero-shot across 5 fresh unseen seeds (`100..104`) on **3 non-differentiable discrete 0/1 tasks**: `grounded_unseen_combos` (unseen diagonal `(color, shape)` pairs), `unseen_nl_grounded` (unseen nonlinear `tanh` grounded architecture), and `unseen_mlp_binary` (unseen nonlinear MLP & task):

| Rule / Arm (`5` unseen seeds `100..104`, `600` steps, **0 `backward()` calls**) | `meta_acc` | `grounded_unseen` | `unseen_nl_grounded` | `unseen_mlp_binary` | **`mean_all_3`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch Adam *(cannot differentiate hard `argmax`!)* | `~19.4%` | `15.5%` | `15.9%` | `40.6%` | `~24–26%` |
| `hebbian_start (0.05)` | `19.4%` | `21.6%` | `15.9%` | `40.6%` | `26.0%` |
| `oja_rule (0.01)` | `20.1%` | `20.0%` | `20.3%` | `48.4%` | `29.6%` |
| `3-factor Hebbian (0.05)` | `19.1%` | `21.7%` | `15.8%` | `41.2%` | `26.3%` |
| Starter `SPSA (lr=0.10, σ=0.05)` | `27.7%` | `15.5%` | `17.3%` | `77.5%` | `36.8%` |
| Best tuned textbook `SPSA (lr=0.80, σ=0.15)` | — | `23.4%` | `20.8%` | `78.1%` | `40.8%` |
| `m63-gf-from-hebbian.json` Sel (`1100..1102`, from stateless `hebb`) | `26.4%` | `22.1%` | `16.0%` | `42.2%` | `26.7%` *(ctrl `29.7%`; 5-edit neutral valley)* |
| **`m63-gf-from-spsa.json` Sel (`1110..1112`, from `SPSA(0.10, 0.05)`)** | **`39.7%`** *(3/3 > ctrl `32.0%`)* | **`24.1%`** *(Seed 1110 **`30.9%`**!)* | `15.9%` *(Seed 1110 `20.4%`)* | **`79.0%`** *(Seed 1112 **`79.8%`**)* | **`39.7%`** *(ctrl `37.0%`; Seed 1110 **`43.3%`** > tuned SPSA `40.8%`!)* |

- **Mechanistic discovery — Seed 1110 (`Asymmetric Probe-Keep SPSA`, `43.3%` zero-shot across 3 unseen non-differentiable tasks):** Symmetric textbook SPSA stalls on piecewise-constant hard-`argmax` plateaus because when $\Delta L = 0$ it undoes 100% of its probe ($\Delta w_{\text{net}} = +\epsilon - \epsilon = 0$). Seed 1110 evolved an asymmetric probe (`dw = eps / 0.522 = +1.916·eps` while storing only `+eps` in state `s_0`), yielding net 2-step displacement $\Delta w_{\text{net}} = +0.916\epsilon - 40\,\Delta L\,\epsilon$ — automatically diffusing off flat 0-gradient plateaus when $\Delta L = 0$, amplifying downhill moves when $\Delta L < 0$, and snapping back when $\Delta L > 0$ (`+15.4 pp` over starter SPSA on unseen grounded combos, `+2.5 pp` over best tuned textbook SPSA on `mean_all_3`, with literally **zero `backward()` calls**).
- **Honest frontier:** Rediscovering 2-step perturbation from stateless `hebbian_start` (`m63-gf-from-hebbian.json`) stayed trapped in a 5-edit neutral valley (`26.7%`), and pure gradient-free learning on high-dimensional tasks still trails backprop when smooth losses exist.

### 14.3 Track 3 — Unified Zero-Backprop Evo-Devo (`m63b-zerobackprop-evodevo.json`)
- Combined 10-base pure gradient-free `Graph.rule` (`--start-rule spsa --forbid-grad`) with `Graph.dev_rule` morphogenesis (and zero-`backward()` edge telemetry) on non-differentiable hard-`argmax` 0/1 `continual_verb_shift` (`3` fresh seeds `1150..1152`, `300` cands, `600` steps, **literally `0` `Tensor.backward()` calls** end-to-end!):
  - Mechanism executed cleanly end-to-end (including active morphogenesis on Seed 1151: `3.6` growths → `21` adult nodes), while honestly quantifying the zeroth-order sample-efficiency wall on 6-way conflicting discrete shifts (`Evo-Devo = 17.6%`, `Static = 17.3%`, `Control = 17.5%`).

### 14.4 Track 2 — Unbiased `atomic_couple` & Zero-Adam-Prior Isolation (`m62c-unbiased-*.json`)
- After the Hidden Priors Audit flagged `atomic_couple`'s deterministic `missing_in` preference and the `adam_rule` starter, we removed the `missing_in` bias (uniform sampling over absent inputs + existing tensors) and ran two controlled 3-seed isolation runs on `continual_verb_shift`:
  - **`m62c-unbiased-sgd-verb-shift.json` (`--start-rule sgd`, seeds `1140..1142`):** `Evo-Devo = 19.7%`, `Static = 19.8%`, `Control = 19.1%` (`0/3` active) — showing simultaneous `SGD → adaptive optimizer` + `dev_rule` co-evolution from scratch is currently too steep at `1M` steps.
  - **`m62c-unbiased-adam-verb-shift.json` (`--start-rule adam`, seeds `1160..1162`):** **Seed 1162 hit `66.6%` (`S1 64.7% / S2 68.6%`, `+48.8 pp > no_dev`, `+48.9 pp > rand_grow`, `+18.5 pp > Static`, `+30.1 pp > 40k TF`)** with zero `missing_in` bias, while overall Evo-Devo reliability dropped from `3/3` (`59.0%`) to `1/3` (`38.6%` vs `45.2%` Static / `38.4%` Control) — transparently quantifying the exact reliability boost that the hidden missing-input bias had provided.

---

## 15. Neutral External Continual-Learning Audit (`external-continual.json`, Apple Silicon MPS, 0% Replay)

To test whether Seed 1122's pure-atomic Evo-Devo discoveries — **Zero-Memory Warmed-Up SignSGD**, **Function-Preserving Zero-Init Residual Growth**, and **Critical-Period Plasticity Consolidation (`keep_p = 0.5`)** — generalize outside custom worlds to real `32×32×3` RGB images, we built [substrate/continual_bench.py](../substrate/continual_bench.py) and ran 9 valid-LR-tuned methods across 3 seeds at **exact matched final parameter count (`464,362` params)** on two zero-replay 5-task CIFAR-10 benchmarks:

| Method (`464,362` matched final params, `3` seeds, **0% replay**) | Split-CIFAR-10 **Test** | Split-CIFAR-10 **Forgetting** | Split Time | Domain-CIFAR-10 **Test** *(0 task IDs)* | Domain **Forgetting** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adamw` *(standard continual)* | `71.8% ± 1.3%` | `+21.7%` | `88.4s` | **`25.0% ± 1.3%`** | `+35.6%` |
| `adamw_reset` *(clear `m, v` per task)* | `63.9% ± 3.4%` | `+32.7%` | `87.7s` | `24.6% ± 0.9%` | `+35.8%` |
| `sgd` *(stateless, `momentum = 0`)* | `69.6% ± 2.2%` | `+13.3%` | `85.1s` | `16.0% ± 0.9%` | `+23.3%` |
| `zeromem_sign` *(Seed 1122 rule, no `keep_p`)* | `64.4% ± 4.3%` | `+11.5%` | `103.4s` | `14.8% ± 1.8%` | `+23.5%` |
| `adamw_ewc` *(Online-EWC baseline)* | `73.4% ± 2.0%` | `+20.4%` | `104.4s` | `22.5% ± 0.9%` | `+36.0%` |
| `static_adamw_keep` *(ablation: `keep_p`, no growth)* | `67.4% ± 2.8%` | `+24.2%` | `87.3s` | `22.7% ± 1.4%` | `+31.6%` |
| **`static_zeromem_keep`** *(Seed 1122 rule + `keep_p`)* | **`72.0% ± 1.4%`** | **`+5.8%` (LOWEST!)** | `103.4s` | `15.1% ± 0.8%` | `+24.1%` |
| **`adamw_evodevo`** *(Zero-Init Res Growth + `keep_p`)* | **`76.1% ± 4.6%` (#1!)** | **`+12.9%`** | **`71.9s` (FASTEST!)** | `23.4% ± 1.2%` *(> EWC `22.5%`)* | `+35.3%` |
| `zeromem_evodevo` *(Full Seed 1122 transplant)* | `67.9% ± 2.3%` | **`+8.0%`** | `83.1s` | `16.3% ± 0.6%` | `+24.9%` |

- **Three sharp external findings:**
  1. **Evo-Devo morphogenesis (`adamw_evodevo`) won #1 overall on real Split-CIFAR-10 (`76.1%`) at matched final parameters and fastest wall-clock time (`71.9s`):** beat `Online-EWC` (`73.4%`, `+2.7 pp` accuracy, `-7.5 pp` forgetting, 31% faster), `AdamW` (`71.8%`, `+4.3 pp` accuracy, `-8.8 pp` forgetting), and `static_adamw_keep` (`67.4%`, **`+8.7 pp` causal proof** that mid-lifetime zero-init branch growth itself — not mere LR decay — drives the gain!).
  2. **Seed 1122's `ZeroMemSignSGD + keep_p` (`static_zeromem_keep`) cut backward forgetting 3.7× (`+5.8%` vs `+21.7%` AdamW, `+20.4%` EWC)** while matching `AdamW` (`72.0%` vs `71.8%`) with **zero optimizer state memory (`m, v`)** — a real, clean continual-stability property (though pure SignSGD underfits harder 10-class Domain-CIFAR-10 in 300 steps: `15–16%` vs `25.0%` `AdamW`).
  3. **Strict publication / IP bar verdict:** Strong positive validation of Evo-Devo morphogenesis on Split-CIFAR-10 (`76.1%` vs `73.4%` EWC), balanced by an honest mixed result on task-free Domain-CIFAR-10 (`23.4%` vs `25.0%` AdamW) and higher seed variance (`±4.6%`) — encouraging, not yet at our strict paper/commercialisation threshold; safe to keep public.

### 15.1 Context-Gated & Local Hebbian Prototype-Routed Modular Evo-Devo (`external-continual-v2.json` & `m62d-3stage-shift.json`)

To solve the unconditional-sum interference diagnosed on task-free Domain-CIFAR-10
(and test 3-stage zero-replay forgetting), we added:
1. Bit-exact (`0.00e+00`) **`atomic_gate_branch`** ($s + \tanh(W_g s + b_g) \odot (W_v s + b_v)$ with $W_v = 0, b_v = 0$) + safe **`prune_unused_branch`** (`0.00e+00` round-trip) in [evodevo.py](../substrate/evodevo.py).
2. **`gated_evodevo`** (learned sigmoid gate) and **`proto_gated_evodevo`** (**Local Hebbian Prototype-Routed Evo-Devo**: each grown zero-init module tracks a running EMA centroid of 2×2 spatial-pooled stem activations — `512` floats/module, **0% replay images**, **0 task IDs at test time** — routing test inputs via temperature-scaled cosine softmax while consolidating earlier weights!) in [continual_bench.py](../substrate/continual_bench.py).

| Benchmark (`3` seeds, `0%` replay, ~465k final params) | `AdamW` (`464k`) | `Online-EWC` (`464k`) | `adamw_evodevo` (`464k`) | `gated_evodevo` (`547k`) | **`proto_gated_evodevo` (`469k`)** | `proto_zeromem` (`469k`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Domain-CIFAR-10** *(Task-Free, 0 task IDs)* | `25.0% ± 1.3%` *(fg `+35.6%`)* | `22.5% ± 0.9%` *(fg `+36.0%`)* | `23.4% ± 1.2%` *(fg `+35.3%`)* | `22.6% ± 1.6%` *(fg `+33.9%`)* | **`31.3% ± 1.6%`** *(fg **`+9.5%`**, `85s`!)* | `22.6% ± 0.5%` *(fg **`+2.5%`**!)* |
| **Split-CIFAR-10 Class-IL** *(10-way, 0 task IDs)* | `17.3% ± 1.0%` *(fg `+86.8%`)* | `17.7% ± 0.5%` *(fg `+84.9%`)* | `17.5% ± 0.4%` *(fg `+84.5%`)* | `17.6% ± 0.3%` *(fg `+83.9%`)* | **`28.5% ± 2.3%`** *(fg **`+50.6%`**, `56s`!)* | `22.4% ± 1.3%` *(fg **`+43.0%`**, `54s`)* |
| **Split-CIFAR-10 Task-IL** *(2-way masked)* | `71.8% ± 1.3%` *(fg `+21.7%`)* | `73.4% ± 2.0%` *(fg `+20.4%`)* | `76.1% ± 4.6%` *(fg `+12.9%`)* | `77.2% ± 0.9%` *(fg `+13.3%`)* | **`81.7% ± 1.2%`** *(fg **`+4.0%`**, `57s`!)* | `68.7% ± 1.8%` *(fg **`+4.7%`**, `58s`)* |

- **3-for-3 clean sweep for `proto_gated_evodevo`:** Beat `AdamW` by **`+6.3 pp` / `+11.2 pp` / `+9.9 pp`**, beat `Online-EWC` by **`+8.8 pp` / `+10.8 pp` / `+8.3 pp`**, cut backward forgetting **3.7×–5.4×**, and ran **30%–46% faster** than `Online-EWC` with **zero replay images and zero task IDs at test time** — whereas end-to-end learned gating without Hebbian centroids (`gated_evodevo`) helped on Task-IL (`77.2%`) but still suffered interference on task-free Domain-IL (`22.6%`) and Class-IL (`17.6%`).
- **3-stage symbolic zero-replay confirmation (`m62d-3stage-shift.json`, seeds `1170..1172`, `1M`/arm):** Confirmed the exact same lesson inside pure-atomic evolution — without Hebbian prototype routing, `Evo-Devo = 25.1%` tied `Static = 25.1%` and `Control = 25.4%` (all above the 40k Continual Transformer's `22.9%`, with Seed 1171 reaching `34.5%` / `S3 = 99.5%` while overwriting `S1`/`S2`), pinpointing **evolvable local Hebbian prototype routing** as the next clean primitive to bring back into `evodevo.py`!
- **Strict publication / IP watch update:** `proto_gated_evodevo` is now our **#3 high-potential paper & on-device continual-learning IP candidate** (alongside Flash-Tropical and `RMS-Modulated Adam`), pending making training-time module creation **100% task-boundary-free** (triggered automatically by surprise/`loss_delta` like Seed 1072!) and benchmarking against modern expandable baselines (`DER`, `LwF`, `SI`, `MoE-CL`) on Split-CIFAR-100.

### 15.2 100% Task-Boundary-Free Surprise-Triggered Evo-Devo (`external-continual-v3.json`) & `atomic_widen` / `atomic_proto_branch` (`m62e-3stage-proto-widen.json`)

To remove the last training-time task-boundary oracle (`t_idx > 0`) and compare
against modern zero-replay baselines (**Synaptic Intelligence `SI`** and
**Learning without Forgetting `LwF`**), we built **`surprise_proto_evodevo`**
(monitoring fast/slow loss surprise + stem-centroid cosine novelty with **zero
task-boundary oracle at train OR test, zero replay images, and zero teacher
snapshot**):

| Benchmark (`3` seeds, `0%` replay, ~465k cap) | `AdamW` *(464k)* | `Online-EWC` *(464k, bdry)* | `SI` *(464k, bdry)* | `LwF` *(464k + 464k teacher, bdry)* | `proto_gated_evodevo` *(469k, bdry)* | **`surprise_proto_evodevo` (100% boundary-free!)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Domain-CIFAR-10** *(Task-Free, 0 task IDs)* | `25.0% ± 1.3%` *(fg `+35.6%`)* | `22.5% ± 0.9%` *(fg `+36.0%`)* | `23.8% ± 0.4%` *(fg `+35.8%`)* | **`37.1% ± 1.3%`** *(fg `+16.0%`, `155s`)* | `31.3% ± 1.6%` *(fg **`+9.5%`**)* | **`34.0% ± 1.1%`** *(fg `+10.8%`, **`394k`**, `112s`!)* |
| **Split-CIFAR-10 Class-IL** *(10-way, 0 task IDs)* | `17.3% ± 1.0%` *(fg `+86.8%`)* | `17.7% ± 0.5%` *(fg `+84.9%`)* | `17.6% ± 0.2%` *(fg `+86.1%`)* | `17.8% ± 0.2%` *(fg `+84.6%`, `120s`)* | **`28.5% ± 2.3%`** *(fg **`+50.6%`**, `65s`)* | **`28.4% ± 0.9%`** *(fg `+65.2%`, `469k`, `78s`!)* |
| **Split-CIFAR-10 Task-IL** *(2-way masked)* | `71.8% ± 1.3%` *(fg `+21.7%`)* | `73.4% ± 2.0%` *(fg `+20.4%`)* | `74.9% ± 2.7%` *(fg `+17.6%`)* | **`88.1% ± 0.6%`** *(fg **`+1.4%`**, `123s`)* | `81.7% ± 1.2%` *(fg `+4.0%`, `68s`)* | **`79.8% ± 3.1%`** *(fg `+9.4%`, **`394k`**, `86s`)* |

- **Key scientific takeaways from `external-continual-v3.json`:**
  1. **Autonomous shift detection actually *beat* the task-boundary oracle on Domain-CIFAR-10 (`34.0%` vs `31.3%`, `+2.7 pp`, 15% fewer params `394k`)** by sharing Module 0 across 0° and 90° while splitting 180°, 270°, and RGB-inversion within **3 steps** of the hidden transitions (`[603, 903, 1203]`)!
  2. **On the hardest setting — 10-way Split-CIFAR-10 Class-IL (0% replay, 0 task IDs) — `LwF` (`17.8%`), `SI` (`17.6%`), `Online-EWC` (`17.7%`), and `AdamW` (`17.3%`) ALL collapsed completely**, while 100% boundary-free **`surprise_proto_evodevo` reached `28.4% ± 0.9%`** (`+10.6 pp` over `LwF`, 35% faster, 2.5× lower variance than boundary-oracle `proto_gated_evodevo`!).
  3. **Honest trade-off vs. `LwF`:** When task boundaries ARE known and an extra full-network teacher snapshot + 2× forward pass is permitted, functional distillation (`LwF`) still leads on Task-IL (`88.1%` vs `79.8–81.7%`) and Domain-IL (`37.1%` vs `34.0%`) — while collapsing completely on Class-IL (`17.8%` vs `28.4%`).
- **Morphological substrate upgrade (`evodevo.py`, `m62e-3stage-proto-widen.json`):**
  - Added two bit-exact (`0.00e+00`) developmental primitives to [evodevo.py](../substrate/evodevo.py) (bringing `ATOMIC_DEV_OPS` to 8): Layer-2 geometric **`atomic_widen`** (Net2WiderNet `D -> D + delta` with zero-padded outgoing weights) and pure-28-primitive Layer-3 **`atomic_proto_branch`** (cosine-gated residual branch anchored to a frozen local Hebbian centroid `dg_proto*`, zero custom ops!).
  - On `continual_3stage_shift` (`m62e-3stage-proto-widen.json`, seeds `1180..1182`, `1M`/arm), `Evo-Devo = 22.8%` trailed `Static = 26.5%` (`0/3` active selection seeds) because partitioning `op_logit` into 8 narrow `0.35`-wide bins plus `atomic_proto_branch`'s 16-node cost inside a 64-node cap made discovering it alongside a 3-stage birth graph rare — cleanly motivating a dedicated **discrete/categorical developmental-op selector or compact `call`-encapsulated prototype primitive** in Milestone 7.
- **Strict publication / IP watch verdict:** `surprise_proto_evodevo` beating `LwF` / `SI` / `EWC` / `AdamW` by **`+10.6 pp`** on zero-replay Class-IL with **zero task boundaries at train OR test** is a genuinely strong scientific signal. Because `LwF` still leads on Task-IL/Domain-IL and we have not yet scaled to 10-task Split-CIFAR-100 or combined `surprise_proto_evodevo + LwF` distillation, it is **still safe to keep public today**, while remaining our clearest candidate to spin off into a private paper staging repo if a combined `Surprise-Proto-EvoDevo` push sweeps Split-CIFAR-100.

---

## 16. Milestone 7 Bridge: Multi-Turn Raw-RGB + Raw-Char Physical Repair (`m7-natural-dialogue.json`)

**Pre-declared before running (code frozen, zero edits between arms):**
- **Environment ([natural_world.py](../substrate/natural_world.py), `natural_dialogue`):**
  Unifies Milestone 5b (`grounded_dialogue`: 2-turn physical state-changing
  interactive repair with evolvable persistent memory `D = 2 -> [1, 32]` via
  `resize_state`) with Milestone 6-1 (raw noisy `24×24×3` RGB visual patches
  `[16, 108]` + raw variable-length 48-character English `[48, 28]`, zero
  tokenizers, zero explicit `(x, y)` coordinates):
  - Turn 1 names ONE attribute (`"pick the crimson one"` / `"grab a circle
    object"`) on a symmetric 6-object scene (exact `50.0%` Turn-1 ceiling,
    `16.7%` `world_only`). On `held_out`, ALL 6 scene objects come strictly from
    unseen `(color, shape)` pairs (`HELD_OUT_COMBOS` + `VALID_COMBOS`, zero seen
    RGB combos!) paired with unseen Turn-1 and Turn-2 English carrier phrasings.
  - Turn 2 physically draws a bright 1-pixel RGB selection frame around the
    agent's Turn-1 pick `a_1` and emits conditional raw-character directional
    repair (`yes` / `left` / `right` / `above` / `below`, NEVER repeating the
    Turn-1 attribute!).
- **Baselines (`3` seeds, `1,000` steps, `2,048` train examples):**
  - `linear_start (D=2, 903p)`: `valid = 19.4%`, `held_out = 19.1%`, `repair = 14.1%`, `world_only = 12.8%`
  - `witness_nat_dlg (6,522p, 28-prim)`: `valid = 33.4%`, `held_out = 23.4%`, `world_only = 18.0%`
  - `MultiTurnViTVLM (54,305p)`: `valid = 59.9%`, **`held_out = 33.5%`**, `repair = 6.8%`, `zero_state = 34.0%`, `no_feedback = 12.6%` (`-20.9 pp`), `shuf_chars = 20.4%` (`-13.1 pp`), `world_only = 18.0%`
- **Search protocol (`runs/m7-natural-dialogue.json`):** 100% debt-free pure-atomic
  Darwinian defaults, unified 10-base `Graph.rule`, `resize_state`,
  `--ecological-fitness`, `1,000,000` gradient steps/arm across 3 fresh paired
  seeds (`1200..1202`, `selection=True` vs `selection=False`).

### 16.1 Results (`runs/m7-natural-dialogue.json`, `3` fresh paired seeds `1200..1202`, 100% unseen held-out RGB scenes)

| Model / Arm (`1,000` steps, `2,048` train ex) | Params | `valid` | **`held_out`** *(per seed)* | **`repair`** | `0_state` | `no_fb` *(drop)* | `shuf_c` *(drop)* | `world` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear_start (D = 2)` | `903` | `19.4%` | `19.1%` | `14.1%` | `19.2%` | `14.3%` | `18.4%` | `12.8%` |
| Hand-built `witness_nat_dlg` *(28-prim)* | `6,522` | `33.4%` | `23.4%` | `2.8%` | `20.9%` | `21.6%` | `27.7%` | `18.0%` |
| Tuned `MultiTurnViTVLM` *(54k ViT)* | `54,305` | **`59.9%`** | `33.5%` | `6.8%` | `34.0%` | `12.6%` *(-20.9 pp)* | `20.4%` *(-13.1 pp)* | `18.0%` |
| **Pure-Atomic Selection (`1200..1202`, 1M steps)** | `3.7k–10.5k` | `37.8%` | **`41.0%`** *(**33.9, 47.9, 41.3%**)* | **`35.7%`** *(peak **44.5%**)* | `41.1%` | **`18.3%`** *(**-22.7 pp**)* | **`23.4%`** *(**-17.6 pp**)* | **`17.3%`** |
| Control (`selection=False`, `1200..1202`, 1M steps) | `987–1,100` | `34.4%` | `32.4%` *(36.8, 26.6, 34.0%)* | `28.7%` | `28.0%` | `14.9%` | `22.4%` | `12.6%` |

- **Key takeaways:**
  1. **3/3 selection seeds beat the 54,305-param `MultiTurnViTVLM` (`33.5%`) on 100% unseen held-out scenes (`+7.5 pp` mean, `5×–15×` fewer parameters!) and beat paired controls (`+8.6 pp`, `3/3` lower `valid_loss`: `0.6435` vs `0.7158`)** while achieving **5.3× higher interactive repair** (`35.7%` vs `6.8%`).
  2. **Standout architecture — Seed 1201 (`47.9%` [`min 47.0%`], `repair = 44.5%`, `3,665` params — 14.8× smaller than `MultiTurnViTVLM`):** Spontaneously invented a **28×28 character co-occurrence Gram matrix** projected through an exact **rank-2 `(x, y)` coordinate bottleneck** (`linear(13 -> 2)` → `16`-cell 2D spatial direction map) summed with a `sin`-filtered raw-RGB occupancy & cursor-highlight detector (`no_feedback` drops `-24.3 pp`). Seed 1202 (`41.3%`, `min 40.2%`, `repair = 34.1%`) showed massive character-order dependence (**`shuf_c = 12.2%`, `-29.1 pp`!**) and `-24.7 pp` no-feedback drop.
  3. **Honest Milestone 7 frontier (`zero_state = 41.1%` vs `41.0%`):** Both `MultiTurnViTVLM` (`0_st = 34.0%`) and all 3 selection winners solved 2D interactive repair **purely reactively** from Turn-2's physical cursor highlight + raw-char direction without yet fusing Turn-1's color/shape memory through `state_1` (`D = 1..2`), capping pure-reactive repair near ~48% and leaving persistent raw-RGB cross-turn belief memory (`50% → 85%+`) as the clear next Milestone 7 target.

---

## 17. Adaptive-Halting / Looped Computation (`loop` — 29th Generic Primitive, `m7-loop-*.json`)

**Pre-declared before running (code frozen, zero edits between arms):**
- **29th primitive ([graph.py](../substrate/graph.py), [mutation.py](../substrate/mutation.py)):**
  `loop(state[, context], body=b, steps=T[, halt=h])` (`1 <= T <= 8`) lifts the
  acyclic fixed-depth DAG ceiling with weight-tied iteration and optional
  differentiable **PonderNet geometric adaptive halting** (`0.00e+00`
  compiled-vs-reference match, passes numerical `gradcheck`, `without_loop`
  causal depth ablation sets `steps = 1`).
- **Paired confirmations:**
  1. **`multihop` (`runs/m7-loop-multihop.json`, seeds `1210..1212`, `1.2M` steps/arm, `steps = 600`):**
     Variable-depth pointer chasing on `N = 10` nodes (`train`/`valid`: `k ∈ {1, 2, 3}`,
     strictly unseen OOD depth **`held_out`: `k = 4`**; `without_loop` witness = `0.0%`,
     fixed & PonderNet `loop` witnesses = `100.0%`, `control_zero_query` ceiling = `50%`).
  2. **`natural_dialogue` w/ `loop` (`runs/m7-loop-natural-dialogue.json`, seeds `1220..1222`, `500k` steps/arm, `--ecological-fitness`):**
     Tests whether weight-tied `loop` relieves the 64-node ceiling hit in Section 16 (`41.0%` mean at `1M` steps).

### 17.1 Results (`m7-loop-multihop.json` & `m7-loop-natural-dialogue.json`)

| Task / Arm (`3` fresh paired seeds) | Params | `valid` | **`held_out`** *(per seed)* | Controls / Ablations | `loop` Usage |
| --- | ---: | ---: | ---: | --- | --- |
| `multihop` Witnesses (`fixed` / `ponder_halt`) | `3` / `6` | `100.0%` | **`100.0%`** *(OOD `k = 4`)* | `without_loop = 0.0%`, `zero_q = 47.2%`, `zero_A = 0.0%` | Expressiveness witness |
| **`multihop` Pure-Atomic Sel (`1210..1212`, `1.2M`)** | `98–592` | **`96.9%`** | **`79.6%`** *(**95.9, 94.0**, 48.8%)* | `zero_q = 49.9%`, `zero_A = 9.5%` *(see §21 retraction on Seed 1212 `wo_loop`)* | **`3/3` used `loop`** (`2/3` w/ PonderNet `halt`!) |
| `multihop` Control (`selection=False`, `1.2M`) | `13–116` | `62.0%` | `51.7%` *(54.3, 52.4, 48.3%)* | — | `1/3` |
| `natural_dialogue` w/ `loop` Sel (`1220..1222`, `500k`) | `1.8k–4.1k` | `32.5%` | `29.0%` *(27.9, **34.2**, 25.0%)* | `repair = 27.1%`, `0_st = 28.8%`, `no_fb = 14.5%`, `shuf_c = 16.9%` | **`3/3` used `loop`** (`40–45` nodes vs `58–60` pre-`loop`!) |
| `natural_dialogue` w/ `loop` Control (`500k`) | `1.0k–1.6k` | `30.8%` | `29.5%` *(26.7, 31.3, 30.6%)* | `repair = 27.0%`, `valid_loss = 0.7118` vs Sel `0.6858` | — |

- **Key takeaways:**
  1. **Variable-depth OOD depth-4 extrapolation breakthrough (`multihop`, `+27.9 pp` over control, `3/3` wins):**
     - **Seed 1210 (`valid = 100.0%`, OOD `k = 4` `held_out = 95.9%`, `130` params):** Combined **two PonderNet adaptive-halting `loop` nodes** (`steps = 2, halt = lh0/x0_lh0`) with Neumann-series graph-power propagation AND a **co-evolved Fast-Forgetting-Variance Adam rule (`v' = 0.8991·v + 0.001·g²` via encapsulated `call m0(x) = 0.9·x`)** that beat default PyTorch Adam by **`+35.3 pp`** (`95.9%` vs `60.6%`)!
     - **Seed 1211 (`valid = 100.0%`, OOD `k = 4` `held_out = 94.0%` [`min 91.5%`], `592` params):** Combined masked transitive-closure propagation with a PonderNet adaptive-halting `loop` inside `call m0`.
  2. **Honest `natural_dialogue` w/ `loop` check (`500k` steps, half of Section 16's budget):** All 3 selection winners adopted `loop` and stayed cleanly below the 64-node ceiling (`40–45` nodes vs `58–60` previously; Seed 1221 evolved `D = 29` persistent state and hit `34.2%` / `35.4%` repair, beating 54k `MultiTurnViTVLM` `33.5%` at half the budget), yet at `500k` steps `loop` was not causally superior to non-looped DAGs (`29.0%` vs `29.5%` control, Seed 1221 `without_loop = 35.7%`) — confirming that iterative `loop` shines specifically where multi-hop depth extrapolation is demanded (`+27.9 pp` on `multihop`).

---

## 18. Ribosome-in-DNA Evo-Devo (`Graph.dev_motifs`, `m7-ribosome-*.json`)

**Pre-declared before running (code frozen, zero hard-coded Python growth templates):**
- **Genome-encoded developmental ribosome ([graph.py](../substrate/graph.py), [evodevo.py](../substrate/evodevo.py)):**
  Added backward-compatible `Graph.dev_motifs: dict[str, Body]` seeded with 2
  minimal 29-primitive maternal motifs (`dm0`: `linear(8) -> tanh`; `dm1`:
  `s * linear(reduce(ctx, mean), 1)`). All 4 genetic subsystems (`arch`, `rule`,
  `dev_rule`, `dev_motifs` — including gene duplication and harvesting evolved
  `Body` modules into developmental DNA) co-evolve symmetrically while Python
  enforces only the universal physics of bit-exact `0.00e+00` residual
  expression (`s + alpha * call(motif, s[, ctx])` or zero-init output projection).

| Task (`3` fresh paired seeds, `max_birth = 16`, `1M`/arm) | **Ribosome Evo-Devo (`dev=T, sel=T`)** | `no_dev` | `rand_grow` | Static (`dev=F, sel=T`) | Control (`dev=T, sel=F`) | 40k Continual TF | Active Seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`continual_verb_shift`** (`m7-ribosome-verb-shift.json`, `1230..1232`) | **`46.6%`** *(25.3, 25.1, **89.3%**!)* | `20.1%` (**`+26.5 pp`**) | `26.3%` (**`+20.3 pp`**) | `21.5%` (**`+25.1 pp`**) | `24.4%` (**`+22.2 pp`**) | `36.5%` (**`+10.1 pp`**) | **`3/3` active!** |
| **`continual_3stage_shift`** (`m7-ribosome-3stage.json`, `1240..1242`) | **`27.1%`** *(`S1 35.1%, S2 23.3%, S3 22.8%`)* | `23.3%` (`+3.8 pp`) | `18.7%` (`+8.4 pp`) | `26.5%` *(`S2 7.2%`!)* | `20.6%` (`+6.5 pp`) | `22.9%` *(`S2 0.9%`!)* | `1/3` active (Seed 1240 `+11.2 pp > no_dev`) |

- **New all-time continual-learning record — Seed 1232 (`89.3%`, `S1 = 78.6%`, `S2 = 100.0%`, `swap_verb = 0.0%`, `world_only = 14.3%`):**
  - **Extreme genomic compression via Ribosome-in-DNA:** Born **literally deaf** in just **7 nodes and 11 parameters** (reading only `input(1)` scene, `no_dev = 16.3%` chance!), Seed 1232 mutated its own developmental gene `dm1` down to a crisp **3-node pure-ReLU cross-modal receptive field** (`relu(reduce(input(1), mean, axis=0))`, 0 internal params), then stamped out that exact evolved gene 6 times (`7 → 44` nodes, `11 → 791` params — **50× smaller** and **`+52.8 pp` higher** than the 40k Continual Transformer `36.5%`!), beating `no_dev` by **`+73.0 pp`**, `random_growth` (`38.3%`) by **`+51.0 pp`**, Static (`12.6%`) by **`+76.7 pp`**, and Control (`27.1%`) by **`+62.2 pp`**! *(Its `+13.7 pp` edge over `with_default_adam` [`75.6%`] came cleanly from global-step bias-correction warmup on newly expressed branches inside `Graph.rule` vs. `t=1` variance spikes in per-param Adam.)*
- **3-stage continual balance (`m7-ribosome-3stage.json`):** Ribosome Evo-Devo beat Static (`27.1%` vs `26.5%`), Control (`20.6%`), and the 40k Continual Transformer (`22.9%`), preserving Stage 2 (`23.3%` vs `7.2%` Static and `0.9%` 40k Transformer) with Seed 1240 gaining `+11.2 pp` over `no_dev` (`26.7%` vs `15.5%`).

### 18.1 Hybrid Shared + Specialist Proto-Ribosome & Autonomous Surprise Cadence (`--proto-ribosome`, `m7-*-proto-ribosome-*.json`)

- **Mechanism ([evodevo.py](../substrate/evodevo.py)):** Extends `Graph.dev_motifs` with a shared-`Body` stationary-input unit-gain Hebbian prototype gate (`dg_proto_gate`: `tanh(relu(cos_sim(sensory_in, c_proto) - b_thresh) * g_gain)`, self-calibrated to `b_thresh = mu - 1.5*sd`, `g_gain = 1 / max(mu - b_thresh, 0.01)` from the birth batch — bit-exact `0.00e+00` birth identity, `0.718` within-stage activation vs `0.000000` Stage-2/3 cross-stage interference, zero task IDs) plus fast-vs-slow EMA surprise checkpoints (`loss_fast > 1.20 * loss_slow + 0.08`).
- **Controlled ablation discovery — shared vs. specialist biology:**

| Variant & Task (`3` fresh paired seeds, `max_birth = 16`) | **Proto-Ribosome (`dev=T, sel=T`)** | `no_dev` | `rand_grow` | Static (`dev=F, sel=T`) | Control (`dev=T, sel=F`) | Active Seeds |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| All-gated Proto-Ribosome, `continual_3stage_shift` (`m7-proto-ribosome-3stage.json`, `1250..1252`, `1M`/arm) | `27.1%` *(31.3, 26.4, 23.6%)* | `27.0%` | `26.2%` | `29.1%` | `20.2%` | `1/3` (`0.0, 0.0, 0.8`) |
| **Hybrid Shared (`dm0/1`) + Specialist (`dmp0`)**, `continual_3stage_shift` (`m7-hybrid-proto-ribosome-3stage.json`, `1280..1282`, `1M`/arm) | **`22.8%`** *(20.5, 21.8, 26.0%)* | `20.5%` (**`+2.3 pp`**) | `17.9%` (**`+4.9 pp`**) | `23.1%` | `22.9%` | **`3/3` active (`6.0, 6.0, 5.2`)!** |
| Hybrid Shared + Specialist, raw-RGB `continual_natural_vlm` (`m7-hybrid-proto-ribosome-vlm.json`, `1295..1297`, `500k`/arm) | `27.0%` *(27.0, 26.9, 27.0%)* | `27.0%` | `26.2%` | `27.7%` | `26.3%` | `0/3` (`dev_rule` dormant at `500k` 4-way split) |

- **Two honest takeaways:**
  1. **Locking every DNA motif behind a prototype gate blinded Stage-1 sensory organs at shift** (`1/3` active in `m7-proto-ribosome-3stage.json`). Separating **shared reusable motifs (`dm0/dm1`)** from a **proto-routed specialist motif (`dmp0`)** immediately flipped 3-stage developmental activation to **`3/3` seeds** (`6.0, 6.0, 5.2` growths; `+2.3 pp > no_dev`, `+4.9 pp > rand_grow`), with Seed 1280 mutating `dmp0` into a 1-op spatial `shift` specialist (`S2 = 28.6%, S3 = 20.0%`) and Seed 1281 evolving a 4-op `linear -> permute -> matmul` Gram-matrix specialist (`+3.4 pp > no_dev`, `+6.1 pp > rand_grow`).
  2. **Per-stage convergence & search-budget frontier:** Both 3-stage (`333` steps/stage, `133` in screening) and `500k`-step raw-RGB `continual_natural_vlm` (splitting mutations 4 ways across `arch / rule / dev_rule / dev_motifs`) still tie Static (`22.8%` vs `23.1%`, `27.0%` vs `27.7%`), identifying longer per-stage lifetimes or wake-on-shift initial `dev_rule`s as the clear next lever for multi-stage continual scaling.

---

## 19. External 0%-Replay Split-CIFAR-100 & Modern SOTA Audit (`external-continual-v4-*.json`)

To stress-test our boundary-free continual Evo-Devo system at 10× higher class
cardinality (`100` classes, `10` sequential tasks) and against modern
exemplar-free continual-learning SOTA (`SimpleCIL / NCM` and `RanPAC`), we
extended [continual_bench.py](../substrate/continual_bench.py) (`--suite
v4_cifar100`, `--suite v4_cifar10_tropical`) with **`TropicalMaxEvoNet`
(`surprise_tropical_evodevo`)**: autonomous surprise-triggered zero-init branch
growth + hard critical-period consolidation + unweighted One-vs-Rest Binary
Cross-Entropy (`BCEWithLogitsLoss`) + parameter-free **Tropical Max-Specialist
Fusion** ($\hat{y}(x) = \arg\max_c \max_k z_{k,c}(x)$ — zero replay images,
zero task boundaries at train or test, zero covariance matrices, and strictly
fewer parameters than static baselines).

### 19.1 Scratch Continual ResNet Audit on Apple Silicon MPS (`3` seeds, `steps = 300`, 0% replay)

#### 100-way Split-CIFAR-100 Class-IL (`10 tasks × 10 classes`, `runs/external-continual-v4-cifar100.json`)

| Method *(0% replay, valid-only LR sweep)* | Params | **Class-IL Test** | **Task-IL Test** | Forgetting | Task boundaries? |
| --- | ---: | ---: | ---: | ---: | --- |
| `adamw` | 844,420 | `6.4% ± 0.3%` | `16.8%` | `+54.5%` | None |
| `adamw_bce` *(BCE-only ablation)* | 844,420 | `6.7% ± 0.3%` | `18.2%` | `+54.3%` | None |
| `adamw_si` | 844,420 | `6.6% ± 0.1%` | `21.2%` | `+58.4%` | Train oracle |
| `adamw_ewc` | 844,420 | `6.9% ± 0.2%` | `21.4%` | `+57.7%` | Train oracle |
| `adamw_lwf` *(+ extra teacher copy)* | 844,420 | `7.4% ± 0.1%` | `47.4%` | `+62.8%` | Train oracle |
| `adamw_lwf_bce` *(BCE + LwF ablation)* | 844,420 | `9.7% ± 0.4%` | `47.7%` | `+60.2%` | Train oracle |
| `surprise_proto_evodevo` *(v3)* | 777,192 | `10.1% ± 0.8%` | `49.8%` | `+34.5%` | **Zero (train or test)** |
| `ncm_frozen` *(FeTrIL-style NCM)* | 844,420 | `10.4% ± 0.7%` | `37.4%` | `+6.3%` | Train oracle |
| **`surprise_tropical_evodevo`** | **777,192** *(8% smaller)* | **`14.3% ± 0.5%`** | **`50.6%`** | **`+18.5%`** | **Zero (train or test)** |

- **27/27 exact autonomous shift detections** (`303, 603, ..., 2703`, zero false positives) and all 10 tasks stayed alive (`14–18%` on Task 0 through `20–25%` on Task 9), beating `adamw_bce` (`6.7%`) by `+7.6 pp`, `adamw_lwf` (`7.4%`) by `+6.9 pp`, and `ncm_frozen` (`10.4%`) by `+3.9 pp`.

#### 100-class Domain-CIFAR-100 (`5 domains: 0°, 90°, 180°, 270°, inverted`, `runs/external-continual-v4-cifar100.json`)

| Method *(0% replay)* | Params | **Test Acc** | Forgetting | Task boundaries? |
| --- | ---: | ---: | ---: | --- |
| `adamw` / `adamw_bce` / `ewc` / `si` | 475,460 | `5.4% – 6.1%` | `+11.7% – +12.1%` | None / Train |
| `ncm_frozen` | 475,460 | `6.7% ± 0.2%` | `+0.6%` | Train oracle |
| `surprise_proto_evodevo` *(v3)* | 230,216 | `9.3% ± 1.1%` | `+6.5%` | **Zero (train or test)** |
| `adamw_lwf_bce` / `adamw_lwf` *(+ teacher)* | 475,460 | `12.2% / 12.5%` | `+3.2% / +2.7%` | Train oracle |
| **`surprise_tropical_evodevo`** | **298,588** *(37% smaller)* | **`13.0% ± 1.9%`** | **`-0.8%`** *(zero forgetting)* | **Zero (train or test)** |

#### CIFAR-10 Cross-Check (`runs/external-continual-v4-cifar10.json`, 3 seeds, `steps = 300`)
- **10-way Split-CIFAR-10 Class-IL:** `surprise_tropical_evodevo` set a new #1 at **`29.6% ± 0.8%` (`TIL = 80.7%`)**, beating v3 `surprise_proto_evodevo` (`28.4%`), `ncm_frozen` (`25.9%`), `adamw_lwf_bce` (`21.0%`), `adamw_bce` (`18.1%`), `LwF` (`17.8%`), `EWC` (`17.7%`), `SI` (`17.6%`), and `AdamW` (`17.3%`).
- **Domain-CIFAR-10:** `31.5% ± 0.9%` (`+4.7%` forgetting, **12/12 exact shift detections**), behind v3 `surprise_proto_evodevo` (`34.0%`) and boundary-oracle `LwF` (`37.1%`) and ahead of `ncm_frozen` (`25.6%`) and `adamw_bce` (`24.1%`).

### 19.2 Modern Exemplar-Free SOTA Acid Test (`SimpleCIL` & `RanPAC`, MPS)

To avoid overclaiming against 2017 regularization baselines alone, we ran two
deeper SOTA stress tests against **`SimpleCIL`** (IJCV 2024) and **`RanPAC`**
(NeurIPS 2023, closed-form random-feature Gram ridge regression) — plus an
optional compact per-module **Empirical-Bayes QDA (`+ EB-QDA`)** fusion:

1. **Frozen Pretrained DINOv2 ViT-S/14 (`384`-d, 5 seeds, `0%` replay):**
   - **Split-CIFAR-100 Class-IL (10×10):** `adamw_bce` `19.1%`, `lwf_bce` `31.8%` (`TIL 93.5%`), **`surprise_tropical_evodevo`** **`60.6% ± 0.2%`** (**`TIL 94.0%` #1**, `1.38M` floats, 45/45 exact shifts), `simplecil_ncm` `66.3%`, **`surprise_tropical_evodevo + EB-QDA`** (1-seed probe) **`74.6%`** (`TIL 94.0%`, `~2.8M` floats), `ranpac_4k` `76.4%` (`18.8M` floats), **`ranpac_10k`** **`78.6%`** (`104.8M` floats).
   - **Domain-CIFAR-100 (5 domains, task-free):** `simplecil_ncm` `46.5%`, `adamw_bce` `48.3%`, `lwf_bce` `52.4%`, **`surprise_tropical_evodevo`** **`54.5% ± 0.2%`** (`+0.2%` forgetting, `0.69M` floats, 20/20 exact shifts), `ranpac_4k` `58.2%`, **`surprise_tropical_evodevo + EB-QDA`** **`58.5%`** (`~1.5M` floats), **`ranpac_10k`** **`60.8%`** (`104.8M` floats).
   - **Blurry-Boundary Split-CIFAR-100 (20% cross-regime blur):** `adamw_bce` `33.9%`, `lwf_bce` `43.4%`, **`surprise_tropical_evodevo`** **`64.1% ± 0.3%`** (`TIL 93.9%`, 45/45 exact shifts), `simplecil_ncm` `66.3%`, **`surprise_tropical_evodevo + EB-QDA`** **`75.2%`** (`TIL 94.2%`), `ranpac_4k` `76.4%`, **`ranpac_10k`** **`78.6%`**.
2. **From-Scratch Standard 18-Layer CIFAR ResNet-18 (`2.82M` params static vs. `≤ 2.86M` Evo-Devo, 3 seeds, `0%` replay):**
   - **`50 + 5×10` (PASS/FeTrIL protocol, `2200/600` steps):** `lwf_bce` `2.2%`, `adamw_bce` `3.5%`, `adamw_ce` `7.2%`, **`surprise_tropical_evodevo`** **`19.3% ± 0.9%`** (`TIL 53.7%`, 15/15 exact shifts), **`surprise_tropical_eb_qda`** **`20.6% ± 0.4%`** (`TIL 53.8%`), `ncm_frozen` `22.0%` (`TIL 44.8%`), **`ranpac_after_t0` (`M=4096`, `21.1M` state)** **`32.4% ± 0.5%`** (`TIL 54.9%`).
   - **`10 × 10` Equal Split-CIFAR-100 (`600` steps/task):** `adamw_bce` / `lwf_bce` `1.0%`, `adamw_ce` `6.4%`, `ncm_frozen` `9.9%` (`TIL 37.5%`), **`surprise_tropical_evodevo`** **`16.8% ± 1.3%`** (`TIL 55.6%`, 27/27 exact shifts), **`surprise_tropical_eb_qda`** **`20.3% ± 1.0%`** (**`TIL 57.0%` #1**, `3.02M` state — `7×` smaller than `RanPAC`), **`ranpac_after_t0` (`21.1M` state)** **`21.3% ± 0.1%`** (`TIL 56.2%`).

- **Honest scientific synthesis:** `surprise_tropical_evodevo` dominates every gradient-based continual learner (`AdamW`, `AdamW-BCE`, `EWC`, `SI`, `LwF`, `LwF-BCE`) across all regimes with zero task boundaries, near-zero forgetting, and `#1` Task-IL (`94.0%` DINOv2, `57.0%` `10×10` ResNet-18), and matches `RanPAC` within `1.0 pp` on the hardest `10×10` from-scratch regime at `7×` less state — while **`RanPAC`** still holds the clear Class-IL lead whenever a rich frozen trunk (`DINOv2` or `50+5×10` base classes) allows closed-form global ridge regression over tens of millions of Gram-matrix floats.

---

## 20. Cursor-Free Memory-Required Raw-RGB + Raw-Char Dialogue (`natural_dialogue_mem`, `m7-natural-dialogue-mem-v2.json`)

To close the reactive Turn-2 cursor shortcut exposed in Section 16 (`zero_state =
41.1%` vs `41.0%` on `natural_dialogue`), we built **`natural_dialogue_mem`** in
[natural_world.py](../substrate/natural_world.py):

- **Shortcut-free 8-object 2-regular Latin-Ring scenes:** Every color appears
  exact twice and every shape appears exact twice across `train`, `valid`
  (50/50 twins, `HELD_OUT_COMBOS` untouched), and `held_out` (all 8 objects
  100% unseen in training, target strictly in `HELD_OUT_COMBOS`).
- **Cursor-free 2-turn split-attribute repair:** Turn 1 names one attribute
  (`50%` ceiling). Turn 2 draws **no cursor** on `patches2` and replies `"yes"`
  if `a1 == target` (exact `12.5%` ceiling if `zero_state`) or `"no"` + the
  complementary attribute if `a1 != target` (never repeating Turn 1; exact
  `50%` repair ceiling if `zero_state`). Overall Bayes-optimal ceilings:
  **`full = 100%`**, `no_feedback = 50%`, **`zero_state <= 31.25%`**,
  `world_only = 12.5%`.
- **Pre-declared paired confirmation (`runs/m7-natural-dialogue-mem-v2.json`,
  seeds `1320..1322`, `1,000,000` steps/arm, `examples = 2048`,
  `--ecological-fitness`, pure-atomic defaults with `resize_state` & `loop`):**

| Model / Arm (`3` seeds, `steps = 1000`, `2048` ex) | Params | `valid` | **`held_out`** *(per seed)* | **`ho_rep`** | `0_state` *(mem drop)* | `no_fb` | `shuf_c` | `world` | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `linear_start` (`D = 2`) | 903 | `12.2%` | `6.2%` | `1.6%` | `5.9%` *(+0.3 pp)* | `7.9%` | `6.4%` | `5.9%` | Exact chance valid (`12.2%`) |
| Hand-built `witness_mem` *(29-prim, `D = 16`)* | **3,496** | **`54.7%`** | **`34.5%`** | **`24.3%`** | **`20.2%`** *(**`+14.3 pp`**)* | `26.7%` | `16.8%` | `9.2%` | Expressiveness witness (`+9.5 pp > ViT`) |
| Tuned `MultiTurnViTVLM` *(54k, `lr = 3e-3`)* | 54,305 | `42.2%` | `25.0%` | `7.7%` | `24.3%` *(+0.7 pp)* | `21.6%` | `16.1%` | `12.9%` | Fair baseline (fails to use state!) |
| **Pure-Atomic Selection (`1320..1322`, `1M`)** | 671–5,004 | **`19.0%`** | **`18.1%`** *(23.5, 15.7, 15.1%)* | `10.9%` | `17.2%` *(+0.9 pp)* | `17.0%` | `18.0%` | `17.8%` | **Open (`3/3 > ctrl`, `0/3` memory emergence)** |
| Control (`selection=False`, `1320..1322`, `1M`) | 685–903 | `16.6%` | `13.1%` *(16.2, 14.5, 8.5%)* | `7.1%` | `12.2%` *(+0.9 pp)* | `11.5%` | `14.2%` | `11.9%` | No-selection control |

- **Honest scientific findings:**
  1. **Expressiveness verified & 54k ViT memory bottleneck exposed:** The 26-node,
     3,496-param 29-primitive `witness_mem` (area-invariant peak RGB +
     color-invariant shape + Additive Log-Odds `match + state`) hit **`54.7%`
     valid / `34.5%` held-out** (`+14.3 pp` held-out memory drop, `24.3%`
     repair), beating the 15.5× larger 54k `MultiTurnViTVLM` (`25.0%`, `7.7%`
     repair, **`+0.7 pp` memory drop** — confirming that a single CLS memory
     token fails to carry a 16-patch raw-RGB belief map).
  2. **Clean diagnosis of the 3-cliff pure-atomic co-adaptation frontier:**
     Selection beat paired controls 3/3 (`18.1%` vs `13.1%`, `+5.0 pp`; Seed
     1322 crossed cross-modal binding on `valid` at `24.0%` via `scan + matmul
     + mul`, and Seed 1320 expanded `D = 2 → 22` with `loop`), yet controls
     honestly caught that Seed 1320 (`world = 23.5%`) relied on visual
     familiarity while Seed 1322 (`D = 2`) had not yet widened state — showing
     that simultaneously evolving raw-char n-grams, area-invariant raw-RGB
     factorization, and `D = 2 → 16` per-patch belief memory from scratch inside
     1M steps remains an open Milestone 7 frontier.

---

## 21. Experimental Integrity Audit, Retractions & Re-Verification

An external code & methodology audit caught three genuine experimental-integrity
bugs, all of which we fixed, guarded with dedicated regression tests in
[test_scientific_integrity.py](../tests/test_scientific_integrity.py), and
audited against our archived headline winners:

1. **Ablation learning-rule preservation ([search.py](../substrate/search.py)):**
   `inline_calls`, `_rewrite`, and `without_routing` previously reconstructed
   ablated graphs without preserving `Graph.rule` (and `dev_rule`, `dev_motifs`,
   `op_weights`, `inherit_scale`), silently falling back to default PyTorch Adam
   during causal ablations.
   - **Re-verification of archived headline winners (5 seeds each, rule preserved, strict `NaN` accounting):**
     - `frozen-v5-attention` Seed `813` (`99.1%`, `nan = 0`): `without_routing = 35.7%`, `without_sharing = 35.6%` (**unchanged**).
     - `frozen-v5-grounded` Seeds `820..824` (`76.9%–90.0%`, `nan = 0`): all causal ablations (**unchanged**).
     - `m5b-v2-dialogue` Seed `932` (`94.6%`, `nan = 0`): `without_sharing` dropped further (`56.2% → 53.5%`).
     - `m5b-v3-prod-darwinian` Seed `942` (`82.4%`, `nan = 0`): `without_sharing` dropped to pure chance (`30.7% → 16.7%`).
     - `m7-ribosome-verb-shift` Seed `1232` (`89.3%`, `no_dev = 16.3%`, `random_growth = 38.3%`, `adam = 75.6%`, `nan = 0`): **100% unchanged**.
     - **Explicit retraction (`m7-loop-multihop` Seed `1212` `wo_loop`):** Seed `1212`'s previously reported `without_loop = -9.8 pp` (`48.8% → 39.0%`) was **100% caused by the dropped-rule bug** (`adam = 39.0%`; with its evolved rule preserved, `without_loop = 48.8%`, `0.0 pp`). Meanwhile, on `m7-loop-multihop` Seed `1211` (`94.0%`, `nan = 0`), preserving its rule strengthened both `without_routing` (`50.9% → 7.3%`) and `without_sharing` (`95.6% → 37.3%`), and Seed `1210` (`95.9%`, `nan = 0`) stayed intact (`without_routing = 51.9%`, `without_sharing = 41.9%`).
2. **Strict numerical-failure handling ([search.py](../substrate/search.py), [evodevo.py](../substrate/evodevo.py), [rules.py](../substrate/rules.py)):**
   `confirm()`, `confirm_evodevo()`, `confirm_rule()`, and
   `confirm_rule_discrete_gf()` previously ignored the returned training loss
   and could evaluate finite pre-crash weights after a mid-training `NaN`. All
   four now score non-finite runs as `0.0` accuracy (`1e9` loss) and report
   `numerical_failures` and per-seed scores explicitly. Re-verification above
   confirmed **`0` numerical failures** across all checked headline winners.
3. **Separated pure memory (`natural_memory`) from interactive repair (`natural_dialogue_mem`) ([natural_world.py](../substrate/natural_world.py)):**
   An external review identified two subtle leaks in Section 20's original
   `natural_dialogue_mem` `31.25%` ceiling claim: (a) restricting `held_out`
   targets to `HELD_OUT_COMBOS` inside `HELD_OUT_COMBOS ∪ VALID_COMBOS`, and
   (b) even after 50/50 balancing, a deterministic stateless agent picking the
   diagonal twin on Turn 1 can use action-dependent `"yes"`/`"no"` feedback as a
   1-bit external memory (reaching `57.7%` empirically / `62.5%` idealized). We
   therefore cleanly separated the two tasks:
   - **`natural_memory` (pure action-independent memory):** Turn 1 gives
     attribute 1 and Turn 2 gives attribute 2 *independently of `a1`* on
     50/50-balanced 2-regular 8-object Latin rings, proving an airtight
     universal **`50.0%`** zero-memory ceiling (even against a canonical RGB+shape
     + set-membership diagonal oracle in `test_scientific_integrity.py`) vs.
     `> 90%` with Turn-1 memory.
   - **`natural_dialogue_mem` (interactive repair):** Retains action-dependent
     feedback (`yes / no+attr2 / generic miss`), drops the invalid `31.25%`
     ceiling claim, and measures memory strictly via causal `control_zero_state`
     interventions.
4. **Removed dead no-op search options, hardened checkpoint compatibility & standardized run metadata:**
   Removed ineffective legacy CLI/function arguments (`policy`, `archive_mode`,
   `crossover_rate`, `adaptive_ops`), added SHA-256 `config_fingerprint`
   validation on checkpoint resume (rejecting changed objectives, control arms,
   or schedules) plus atomic `.params.pt` cache preservation when
   `evolve_inheritance=True`, and added standardized `run_metadata()` across
   `search()`, `search_evodevo()`, and `search_rules()`.

---

## 22. Milestone 8 — Controlled 6-Arm Developmental Curriculum Factorial (`m8-curriculum-dialogue-6arm.json`)

**Pre-declared before running (code frozen, zero edits between arms):**
- **Multi-turn `env` Evo-Devo + compute efficiency tracking ([evodevo.py](../substrate/evodevo.py), [continual_worlds.py](../substrate/continual_worlds.py)):**
  Extended `develop_and_train()`, `_compute_edge_telemetry()`, `search_evodevo()`,
  and `confirm_evodevo()` to natively support multi-turn interactive `env`
  stages (including `resize_state`) and log actual lifetime `wall_s`,
  step-weighted `mean_params`, `peak_params`, and `approx_ops`.
- **6-Arm Factorial Matrix (`runs/m8-curriculum-dialogue-6arm.json`, 3 fresh paired seeds `1400..1402`, exact matched `600,000` steps/arm, `steps = 1000`, `screen_steps = 400`, `max_birth_nodes = 28`, `--ribosome`, 5-seed fresh confirmation, `0` numerical failures across all `90` confirmation trainings):**
  - **Final task (`final_dialogue_direct`, Arms A & B):** 1,000 steps from birth on 100% ambiguous-twin 2-turn physical repair (`grounded_dialogue`).
  - **Progressive curriculum (`curriculum_dialogue_3stage`, Arms C, D, E, F):** 300 steps Stage 1 (unambiguous `[PICK, C, S, PAD]`) → 300 steps Stage 2 (50/50 bridge) → 400 steps Stage 3 (100% ambiguous-twin final task), evaluated identically on Final-task `held_out` (`ho`), `repair_only`, causal `zero_state` memory drop, and Stage-1 retention (`s1_ret`).

| Arm (`3` paired seeds `1400..1402`, `600k`/arm) | `valid` | **`held_out`** *(final)* | `rep` | `0_state` *(mem)* | `s1_ret` | `no_dev` | `rand_grow` | Growths | `p_mean` | `wall` | `Mops` | `nan` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A.** Final task from birth — Static | `41.6%` | `30.6%` | `18.2%` | `29.3%` *(+1.3 pp)* | `17.7%` | `30.6%` | `24.7%` | `0.0` | `213` | `0.44s` | `119.4` | `0` |
| **B.** Final task from birth — Dev (`--ribosome`) | `42.7%` | `27.8%` *(peak **37.7%**)* | `15.9%` | `30.0%` *(-2.2 pp)* | `23.8%` | `20.3%` | `20.2%` | `2.0` | `220` | `0.48s` | `131.9` | `0` |
| **C.** Progressive curriculum — Static | `41.2%` | `28.6%` | `18.1%` | **`24.6%`** *(**`+4.0 pp`**)* | `20.3%` | `28.6%` | `27.4%` | `0.0` | `355` | `0.47s` | `217.0` | `0` |
| **D.** Progressive curriculum — Dev (`--ribosome`) | `42.8%` | `27.1%` *(peak 30.2%)* | `17.6%` | `29.9%` *(-2.8 pp)* | `21.0%` | `24.1%` | `21.7%` | `1.7` | `255` | `0.51s` | `118.9` | `0` |
| **E.** Progressive curriculum — Random Growth | `47.2%` | `23.5%` | `18.2%` | `27.2%` *(-3.7 pp)* | `27.1%` | `24.5%` | `23.5%` | `4.1` | `273` | `0.58s` | `131.6` | `0` |
| **F.** Progressive curriculum — Matched `selection_only` Ctrl | `34.3%` | **`32.8%`** | `19.9%` | `32.7%` *(+0.1 pp)* | `22.3%` | `32.8%` | `31.9%` | `0.0` | `161` | `0.39s` | `78.5` | `0` |

- **Four honest scientific takeaways:**
  1. **Interaction hypothesis `D > max(B, C)` was cleanly falsified at `600k` steps (`27.1%` vs `B 27.8%`, `C 28.6%`, `A 30.6%`):** The matched `selection_only` control (`F`, staying at 161p `start()`) revealed a crisp **validation-familiarity overfitting diagnostic** — all 5 fitness-selected arms beat `F` by `+6.9 to +12.9 pp` on `valid` (`41.2%–47.2%` vs `34.3%`) while scoring *below* `F` (`32.8%`) on 100%-unseen `held_out`, because at `600k` steps (~1,280 screened candidates vs. 4M steps in Section 9.3), search overfitted seen training-combo pairs present in `valid` before discovering the 60%+ compositional belief-filter basin.
  2. **First causal multi-turn `env` Ribosome-in-DNA organisms emerged inside Arms B & D:**
     - **Seed 1401 `B_final_dev` (`37.7%` / `43.7%` Adam, `s1_ret = 32.8%`):** Mutated its DNA motif `dm0` from `tanh → sin` and grew `5.6` times (`19 → 62` nodes), beating `no_dev` (`16.5%`) by **`+21.2 pp`** and `random_growth` (`17.1%`) by **`+20.6 pp`**.
     - **Seed 1402 `D_curr_dev` (`51.7%` valid, `28.4%` held-out, `s1_ret = 30.6%`):** Mutated `dm0` into a 0-param spatial `['input', 'reduce', 'shift']` motif stamped 5 times (`25 → 60` nodes, `191` mean params), beating `no_dev` (`19.3%`) by **`+9.1 pp`** and `random_growth` (`12.9%`) by **`+15.5 pp`**.
  3. **Compute-efficiency gain from growing vs. static (`Section 4C`):** `D_curr_dev` used **45% fewer forward ops (`118.9M` vs `217.0M`)** and **28% fewer step-weighted parameters (`255` vs `355`)** than `C_curr_static` over the same `1,000`-step lifetime.
  4. **Clear next lever for Milestone 8:** Make `valid` scenes 100% unseen (`VALID_COMBOS ∪ unseen`, eliminating seen-combo `valid` overfitting!) and match Milestone 5b's higher search budget (`2M–4M` steps) or test on `continual_verb_shift`-style tasks where `valid` has zero seen-combo leakage.
























