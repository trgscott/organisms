"""External Benchmark Audit (Neutral Ground) for Evolved Mechanisms.

Tests our two strongest pure-atomic discoveries on **established external ML benchmarks**
(zero custom tasks from Organisms), at exact matched parameter counts, with fair
validation-only LR sweeps, cosine LR schedules, and gradient clipping on Apple Silicon MPS / CPU:

Part A — Zero-Softmax Multi-Head Tropical Attention (Seed 813) vs. Standard Softmax Attention:
  1. `mqar`           : Multi-Query Associative Recall (Arora et al., 2023 *Zoology*),
                        including zero-shot 2x length extrapolation (`L=64 -> L=128`).
  2. `listops`        : Hierarchical Tree Evaluation (Nangia & Bowman, 2018 / *Long Range Arena*),
                        including zero-shot deeper-tree OOD extrapolation (`depth 2-4 -> 5-6`).
  3. `shakespeare`    : Character-level TinyShakespeare Causal GPT (~800k params, context 128).

Part B — Co-Evolved `RMS-Modulated Adam` (Seed 942) vs. Cosine-Scheduled `AdamW` & `Lion`:
  1. `shakespeare_opt`: Real NLP ~800k Causal GPT on TinyShakespeare (cosine + warmup + grad clip).
  2. `cifar10_opt`    : Real vision ResNet on CIFAR-10 (45k train / 5k valid / 10k test, standard
                        crop + flip augmentation, cosine + warmup + grad clip).

Run:
  .venv/bin/python -m substrate.external_bench --part arch --output-arch runs/external-tropical.json
  .venv/bin/python -m substrate.external_bench --part opt  --output-opt  runs/external-rms-adam.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from substrate.scaling import LionOptimizer, RMSModulatedAdam


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# =============================================================================
# Parameter-Matched Multi-Head Softmax vs. Zero-Softmax Tropical Attention
# =============================================================================


class SinusoidalPositionalEncoding(nn.Module):
    """Parameter-free sinusoidal positional encoding enabling zero-shot length extrapolation."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.shape[1]]


class GenericAttentionBlock(nn.Module):
    """Pre-LN Transformer block with EXACTLY matched parameters across `attn_kind`:
      - `softmax`          : standard scaled dot-product softmax attention
      - `tropical_centered`: zero-softmax max-plus semiring `max_j (V_j + (s_{ij} - max_k s_{ik}))`
      - `tropical_raw`     : exact Seed-813 raw max-plus `max_j (V_j + s_{ij}) - mean_d(...)`
    """

    def __init__(self, d_model: int, n_heads: int, *, attn_kind: str = "softmax",
                 causal: bool = False, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.attn_kind = attn_kind
        self.causal = causal

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def _tropical_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       pad_mask: torch.Tensor | None) -> torch.Tensor:
        """Tiled exact Zero-Softmax Tropical (Max-Plus) Multi-Head Attention (zero exp, zero softmax)."""
        B, H, T, D = q.shape
        scale = D ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, T, T)
        if self.causal:
            cmask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(cmask, -1e4)
        if pad_mask is not None:
            # pad_mask: (B, T) True where PAD
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e4)
        if self.attn_kind == "tropical_centered":
            # Exact max-plus semiring normalization: s_{ij} - max_k s_{ik} <= 0 (0 at argmax key!)
            scores = scores - scores.max(dim=-1, keepdim=True).values

        # Tile along query axis T to keep peak memory small on MPS/CPU.
        tile = 32
        chunks = []
        for start in range(0, T, tile):
            sc = scores[:, :, start:start + tile, :]  # (B, H, t, T)
            # (B, H, t, T, 1) + (B, H, 1, T, D) -> max over key axis 3 -> (B, H, t, D)
            out_t = (sc.unsqueeze(-1) + v.unsqueeze(2)).max(dim=3).values
            if self.attn_kind == "tropical_raw":
                out_t = out_t - out_t.mean(dim=-1, keepdim=True)
            chunks.append(out_t)
        return torch.cat(chunks, dim=2)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, H, T, D)

        if self.attn_kind == "softmax":
            scale = self.d_head ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if self.causal:
                cmask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(cmask, float("-inf"))
            if pad_mask is not None:
                scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
            attn = self.drop(F.softmax(scores, dim=-1))
            y = torch.matmul(attn, v)
        else:
            y = self._tropical_attn(q, k, v, pad_mask)

        y = y.transpose(1, 2).contiguous().reshape(B, T, C)
        x = x + self.drop(self.proj(y))
        x = x + self.ff(self.ln2(x))
        return x


class SequenceTransformer(nn.Module):
    """Unified parameter-matched Transformer for MQAR, ListOps, and Causal LM."""

    def __init__(self, vocab_size: int, out_dim: int, *, d_model: int = 128, n_layers: int = 4,
                 n_heads: int = 4, attn_kind: str = "softmax", causal: bool = True,
                 dropout: float = 0.0, max_len: int = 512, pool_first: bool = False):
        super().__init__()
        self.pool_first = pool_first
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.blocks = nn.ModuleList([
            GenericAttentionBlock(d_model, n_heads, attn_kind=attn_kind, causal=causal, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, idx: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pos(self.emb(idx))
        for blk in self.blocks:
            x = blk(x, pad_mask=pad_mask)
        x = self.ln_f(x)
        if self.pool_first:
            return self.head(x[:, 0])
        return self.head(x)


# =============================================================================
# External Benchmark 1: MQAR (Arora et al., 2023 *Zoology*)
# =============================================================================


def make_mqar_split(seed: int, n_examples: int, *, seq_len: int = 64, n_kv: int = 16,
                    vocab_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard Multi-Query Associative Recall (`vocab_size=128`, disjoint key/value pools):
      - First `2 * n_kv` tokens: `k_0, v_0, k_1, v_1, ..., k_{K-1}, v_{K-1}`
      - Remaining `seq_len - 2 * n_kv` tokens: `n_kv` random queries `(q_j, PAD)` placed at
        random gaps, where `targets[pos_of_q_j] = v_j` (and `-100` everywhere else!).
      - Trains causal associative recall at `L=64` and tests zero-shot length extrapolation at `L=128`.
    """
    rng = np.random.default_rng(seed)
    PAD = 0
    n_keys = (vocab_size - 2) // 2
    keys_pool = np.arange(1, 1 + n_keys)
    vals_pool = np.arange(1 + n_keys, 1 + 2 * n_keys)
    X = np.full((n_examples, seq_len), PAD, dtype=np.int64)
    Y = np.full((n_examples, seq_len), -100, dtype=np.int64)

    ctx_len = 2 * n_kv
    q_space = seq_len - ctx_len
    for i in range(n_examples):
        ks = rng.choice(keys_pool, size=n_kv, replace=False)
        vs = rng.choice(vals_pool, size=n_kv, replace=True)
        X[i, 0:ctx_len:2] = ks
        X[i, 1:ctx_len:2] = vs
        # Place `n_kv` queries in the query region (random permutation of all keys!)
        q_order = rng.permutation(n_kv)
        q_slots = np.sort(rng.choice(q_space, size=n_kv, replace=False))
        for q_idx, slot in zip(q_order, q_slots):
            pos = ctx_len + int(slot)
            X[i, pos] = ks[q_idx]
            Y[i, pos] = vs[q_idx]
    return torch.from_numpy(X), torch.from_numpy(Y)


# =============================================================================
# External Benchmark 2: ListOps (Nangia & Bowman 2018 / Long Range Arena)
# =============================================================================

LISTOPS_VOCAB = {"<PAD>": 0, "<CLS>": 1, "[MAX": 2, "[MIN": 3, "[MED": 4, "[SM": 5, "]": 6,
                 **{str(d): 7 + d for d in range(10)}}
LISTOPS_OPS = ("[MAX", "[MIN", "[MED", "[SM")


def _gen_listops_tree(rng: random.Random, depth: int, max_depth: int, max_args: int = 4) -> tuple[list[str], int]:
    op = rng.choice(LISTOPS_OPS)
    n_args = rng.randint(2, max_args)
    toks = [op]
    vals = []
    # Guarantee at least one sub-expression when below target depth so trees actually reach target depth.
    sub_pos = rng.randrange(n_args) if depth < max_depth else -1
    for i in range(n_args):
        if i == sub_pos or (depth < max_depth and rng.random() < 0.35):
            sub_t, sub_v = _gen_listops_tree(rng, depth + 1, max_depth, max_args)
            toks.extend(sub_t)
            vals.append(sub_v)
        else:
            d = rng.randrange(10)
            toks.append(str(d))
            vals.append(d)
    toks.append("]")
    if op == "[MAX":
        val = max(vals)
    elif op == "[MIN":
        val = min(vals)
    elif op == "[MED":
        sv = sorted(vals)
        val = sv[len(sv) // 2]
    else:
        val = sum(vals) % 10
    return toks, val


def make_listops_split(seed: int, n_examples: int, *, min_depth: int = 2, max_depth: int = 4,
                       max_len: int = 96) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    X = torch.zeros(n_examples, max_len, dtype=torch.long)
    Y = torch.zeros(n_examples, dtype=torch.long)
    done = 0
    while done < n_examples:
        d_target = rng.randint(min_depth, max_depth)
        toks, val = _gen_listops_tree(rng, 1, d_target, max_args=4)
        if len(toks) + 1 > max_len:
            continue
        ids = [LISTOPS_VOCAB["<CLS>"]] + [LISTOPS_VOCAB[t] for t in toks]
        X[done, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        Y[done] = val
        done += 1
    return X, Y


# =============================================================================
# External Benchmark 3: TinyShakespeare Character-Level Causal LM
# =============================================================================


def load_tinyshakespeare(path: Path = Path("data/tinyshakespeare.txt")) -> dict:
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = len(data)
    n_tr = int(0.8 * n)
    n_va = int(0.9 * n)
    return {"train": data[:n_tr], "valid": data[n_tr:n_va], "test": data[n_va:], "vocab_size": len(chars)}


# =============================================================================
# External Benchmark 4: CIFAR-10 Standard Vision ResNet
# =============================================================================


def load_cifar10(root: Path = Path("data/cifar-10-batches-py")) -> dict:
    xs_tr, ys_tr = [], []
    for k in range(1, 6):
        with open(root / f"data_batch_{k}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs_tr.append(d[b"data"].reshape(-1, 3, 32, 32))
        ys_tr.extend(d[b"labels"])
    with open(root / "test_batch", "rb") as f:
        dt = pickle.load(f, encoding="bytes")
    X_all = np.concatenate(xs_tr, axis=0).astype(np.float32) / 255.0
    Y_all = np.array(ys_tr, dtype=np.int64)
    X_te = dt[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    Y_te = np.array(dt[b"labels"], dtype=np.int64)

    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)
    X_all = (X_all - mean) / std
    X_te = (X_te - mean) / std

    # Deterministic 45k train / 5k valid split (zero leakage to official 10k test).
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Y_all))
    tr_idx, va_idx = perm[:45000], perm[45000:]
    return {
        "train": (torch.from_numpy(X_all[tr_idx]), torch.from_numpy(Y_all[tr_idx])),
        "valid": (torch.from_numpy(X_all[va_idx]), torch.from_numpy(Y_all[va_idx])),
        "test": (torch.from_numpy(X_te), torch.from_numpy(Y_te)),
    }


class SmallResNetCIFAR(nn.Module):
    """Standard fast CIFAR-10 ResNet (~600k params, BatchNorm + Residual blocks)."""

    def __init__(self, width: int = 48):
        super().__init__()
        def conv_bn(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))
        self.stem = conv_bn(3, width)
        self.l1 = nn.Sequential(conv_bn(width, width * 2), nn.MaxPool2d(2))
        self.r1 = nn.Sequential(conv_bn(width * 2, width * 2), conv_bn(width * 2, width * 2))
        self.l2 = nn.Sequential(conv_bn(width * 2, width * 4), nn.MaxPool2d(2))
        self.r2 = nn.Sequential(conv_bn(width * 4, width * 4), conv_bn(width * 4, width * 4))
        self.pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Linear(width * 4, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.l1(x)
        x = x + self.r1(x)
        x = self.l2(x)
        x = x + self.r2(x)
        return self.head(self.pool(x).flatten(1))


def _augment_cifar_batch(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Fast vectorized standard CIFAR-10 random horizontal flip + pad-4 random crop."""
    B, C, H, W = x.shape
    flip = torch.rand(B, generator=gen, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(dims=[3]), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (B,), generator=gen, device=x.device)
    ox = torch.randint(0, 9, (B,), generator=gen, device=x.device)
    rows = oy[:, None] + torch.arange(H, device=x.device)[None, :]
    cols = ox[:, None] + torch.arange(W, device=x.device)[None, :]
    b_idx = torch.arange(B, device=x.device)[:, None, None, None]
    c_idx = torch.arange(C, device=x.device)[None, :, None, None]
    return padded[b_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]


# =============================================================================
# Training & Evaluation Helpers (Cosine Schedule + Warmup + Grad Clip)
# =============================================================================


def _make_opt(name: str, params, lr: float):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "lion":
        return LionOptimizer(params, lr=lr, weight_decay=0.01)
    if name == "rms_adam":
        return RMSModulatedAdam(params, lr=lr, weight_decay=0.0)
    if name == "rms_adamw":
        return RMSModulatedAdam(params, lr=lr, weight_decay=0.01)
    raise ValueError(f"unknown optimizer {name!r}")


def _set_cosine_lr(opt, base_lr: float, step: int, total_steps: int, warmup: int = 100):
    if step < warmup:
        lr = base_lr * float(step + 1) / float(max(warmup, 1))
    else:
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
    for pg in opt.param_groups:
        pg["lr"] = lr


def _eval_mqar_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch: int = 128) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb, yb = x[i:i + batch].to(device), y[i:i + batch].to(device)
            logits = model(xb)
            mask = (yb != -100)
            correct += int((logits.argmax(-1)[mask] == yb[mask]).sum().item())
            total += int(mask.sum().item())
    return correct / max(total, 1)


def _eval_listops_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch: int = 128) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb, yb = x[i:i + batch].to(device), y[i:i + batch].to(device)
            logits = model(xb, pad_mask=(xb == 0))
            correct += int((logits.argmax(-1) == yb).sum().item())
            total += len(yb)
    return correct / max(total, 1)


def _eval_lm_loss(model: nn.Module, stream: torch.Tensor, device: torch.device, *,
                  block_size: int = 128, n_batches: int = 40, batch: int = 64) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(999)
    losses = []
    max_start = len(stream) - block_size - 1
    with torch.no_grad():
        for _ in range(n_batches):
            starts = torch.randint(0, max_start, (batch,), generator=gen)
            xb = torch.stack([stream[s:s + block_size] for s in starts]).to(device)
            yb = torch.stack([stream[s + 1:s + block_size + 1] for s in starts]).to(device)
            logits = model(xb)
            losses.append(float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1)).item()))
    return sum(losses) / len(losses)


def _eval_cifar_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch: int = 256) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb, yb = x[i:i + batch].to(device), y[i:i + batch].to(device)
            logits = model(xb)
            correct += int((logits.argmax(-1) == yb).sum().item())
            total += len(yb)
    return correct / max(total, 1)


# =============================================================================
# Part A: External Architecture Audit (Tropical vs. Softmax Attention)
# =============================================================================


def run_external_arch_audit(*, device: torch.device, seeds: int = 3, output: Path | None = None) -> dict:
    attn_kinds = ("softmax", "tropical_centered", "tropical_raw")
    results: dict = {"device": str(device), "mqar": [], "listops": [], "shakespeare": []}

    # --- A1: MQAR (L=64 train/ID, L=128 zero-shot 2x length extrapolation) ---
    print("\n=== External Benchmark A1: MQAR (Zoology, L=64 ID + L=128 2x extrapolation) ===", flush=True)
    x_tr, y_tr = make_mqar_split(10, 10000, seq_len=64, n_kv=16)
    x_va, y_va = make_mqar_split(11, 1000, seq_len=64, n_kv=16)
    x_id, y_id = make_mqar_split(12, 1000, seq_len=64, n_kv=16)
    x_ex, y_ex = make_mqar_split(13, 1000, seq_len=128, n_kv=32)

    mqar_lrs = (1e-3, 3e-3, 1e-2)
    mqar_steps = 1200
    for kind in attn_kinds:
        # Fair valid-only LR sweep on seed 0, then 3 full seeds at best LR!
        best_lr, best_va = None, -1.0
        for lr in mqar_lrs:
            torch.manual_seed(0)
            gen = torch.Generator().manual_seed(0)
            m = SequenceTransformer(128, 128, d_model=64, n_layers=2, n_heads=4,
                                    attn_kind=kind, causal=True).to(device)
            opt = _make_opt("adamw", m.parameters(), lr)
            for step in range(mqar_steps):
                _set_cosine_lr(opt, lr, step, mqar_steps, warmup=80)
                idx = torch.randint(len(x_tr), (64,), generator=gen)
                xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
                logits = m(xb)
                loss = F.cross_entropy(logits.reshape(-1, 128), yb.reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            va = _eval_mqar_model(m, x_va, y_va, device)
            if va > best_va:
                best_va, best_lr = va, lr

        vas, ids, exs, ms_list = [], [], [], []
        n_params = 0
        for s in range(seeds):
            torch.manual_seed(s)
            gen = torch.Generator().manual_seed(s)
            m = SequenceTransformer(128, 128, d_model=64, n_layers=2, n_heads=4,
                                    attn_kind=kind, causal=True).to(device)
            n_params = sum(p.numel() for p in m.parameters())
            opt = _make_opt("adamw", m.parameters(), best_lr)
            t0 = time.perf_counter()
            for step in range(mqar_steps):
                _set_cosine_lr(opt, best_lr, step, mqar_steps, warmup=80)
                idx = torch.randint(len(x_tr), (64,), generator=gen)
                xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
                logits = m(xb)
                loss = F.cross_entropy(logits.reshape(-1, 128), yb.reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if device.type == "mps":
                torch.mps.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0 / mqar_steps)
            vas.append(_eval_mqar_model(m, x_va, y_va, device))
            ids.append(_eval_mqar_model(m, x_id, y_id, device))
            exs.append(_eval_mqar_model(m, x_ex, y_ex, device))
        row = {"attn_kind": kind, "params": n_params, "best_lr": best_lr,
               "valid": sum(vas) / seeds, "test_id_64": sum(ids) / seeds, "test_id_min": min(ids),
               "test_extrap_128": sum(exs) / seeds, "ms_per_step": round(sum(ms_list) / seeds, 2)}
        results["mqar"].append(row)
        print(f"  {kind:<18s} p={n_params:7d} lr={best_lr:<6g} | valid={row['valid']:6.1%} "
              f"ID(64)={row['test_id_64']:6.1%} (min {row['test_id_min']:5.1%}) "
              f"Extrap(128)={row['test_extrap_128']:6.1%} | {row['ms_per_step']:.1f}ms/st", flush=True)

    # --- A2: ListOps (depth 2-4 ID, depth 5-6 deeper-tree OOD extrapolation) ---
    print("\n=== External Benchmark A2: ListOps (LRA, depth 2-4 ID + depth 5-6 OOD) ===", flush=True)
    lx_tr, ly_tr = make_listops_split(20, 12000, min_depth=2, max_depth=4, max_len=96)
    lx_va, ly_va = make_listops_split(21, 1000, min_depth=2, max_depth=4, max_len=96)
    lx_id, ly_id = make_listops_split(22, 1000, min_depth=2, max_depth=4, max_len=96)
    lx_ood, ly_ood = make_listops_split(23, 1000, min_depth=5, max_depth=6, max_len=160)

    lo_lrs = (5e-4, 1e-3, 3e-3)
    lo_steps = 1500
    for kind in attn_kinds:
        best_lr, best_va = None, -1.0
        for lr in lo_lrs:
            torch.manual_seed(0)
            gen = torch.Generator().manual_seed(0)
            m = SequenceTransformer(len(LISTOPS_VOCAB), 10, d_model=64, n_layers=3, n_heads=4,
                                    attn_kind=kind, causal=False, pool_first=True).to(device)
            opt = _make_opt("adamw", m.parameters(), lr)
            for step in range(lo_steps):
                _set_cosine_lr(opt, lr, step, lo_steps, warmup=100)
                idx = torch.randint(len(lx_tr), (64,), generator=gen)
                xb, yb = lx_tr[idx].to(device), ly_tr[idx].to(device)
                loss = F.cross_entropy(m(xb, pad_mask=(xb == 0)), yb)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            va = _eval_listops_model(m, lx_va, ly_va, device)
            if va > best_va:
                best_va, best_lr = va, lr

        vas, ids, oods, ms_list = [], [], [], []
        n_params = 0
        for s in range(seeds):
            torch.manual_seed(s)
            gen = torch.Generator().manual_seed(s)
            m = SequenceTransformer(len(LISTOPS_VOCAB), 10, d_model=64, n_layers=3, n_heads=4,
                                    attn_kind=kind, causal=False, pool_first=True).to(device)
            n_params = sum(p.numel() for p in m.parameters())
            opt = _make_opt("adamw", m.parameters(), best_lr)
            t0 = time.perf_counter()
            for step in range(lo_steps):
                _set_cosine_lr(opt, best_lr, step, lo_steps, warmup=100)
                idx = torch.randint(len(lx_tr), (64,), generator=gen)
                xb, yb = lx_tr[idx].to(device), ly_tr[idx].to(device)
                loss = F.cross_entropy(m(xb, pad_mask=(xb == 0)), yb)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if device.type == "mps":
                torch.mps.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0 / lo_steps)
            vas.append(_eval_listops_model(m, lx_va, ly_va, device))
            ids.append(_eval_listops_model(m, lx_id, ly_id, device))
            oods.append(_eval_listops_model(m, lx_ood, ly_ood, device))
        row = {"attn_kind": kind, "params": n_params, "best_lr": best_lr,
               "valid": sum(vas) / seeds, "test_id": sum(ids) / seeds, "test_id_min": min(ids),
               "test_ood_depth56": sum(oods) / seeds, "ms_per_step": round(sum(ms_list) / seeds, 2)}
        results["listops"].append(row)
        print(f"  {kind:<18s} p={n_params:7d} lr={best_lr:<6g} | valid={row['valid']:6.1%} "
              f"ID(d2-4)={row['test_id']:6.1%} (min {row['test_id_min']:5.1%}) "
              f"OOD(d5-6)={row['test_ood_depth56']:6.1%} | {row['ms_per_step']:.1f}ms/st", flush=True)

    # --- A3: TinyShakespeare Causal Language Modeling (~800k GPT, block=128) ---
    print("\n=== External Benchmark A3: TinyShakespeare Char-Level Causal GPT (~800k params, L=128) ===", flush=True)
    sh = load_tinyshakespeare()
    V = sh["vocab_size"]
    tr_s, va_s, te_s = sh["train"], sh["valid"], sh["test"]
    lm_lrs = (5e-4, 1e-3, 3e-3)
    lm_steps = 1500
    block = 128
    max_st = len(tr_s) - block - 1

    for kind in attn_kinds:
        best_lr, best_vl = None, 1e9
        for lr in lm_lrs:
            torch.manual_seed(0)
            gen = torch.Generator().manual_seed(0)
            m = SequenceTransformer(V, V, d_model=128, n_layers=4, n_heads=4,
                                    attn_kind=kind, causal=True, dropout=0.1).to(device)
            opt = _make_opt("adamw", m.parameters(), lr)
            for step in range(lm_steps):
                _set_cosine_lr(opt, lr, step, lm_steps, warmup=100)
                starts = torch.randint(0, max_st, (64,), generator=gen)
                xb = torch.stack([tr_s[s:s + block] for s in starts]).to(device)
                yb = torch.stack([tr_s[s + 1:s + block + 1] for s in starts]).to(device)
                loss = F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            vl = _eval_lm_loss(m, va_s, device, block_size=block)
            if vl < best_vl:
                best_vl, best_lr = vl, lr

        vls, tls, ms_list = [], [], []
        n_params = 0
        for s in range(seeds):
            torch.manual_seed(s)
            gen = torch.Generator().manual_seed(s)
            m = SequenceTransformer(V, V, d_model=128, n_layers=4, n_heads=4,
                                    attn_kind=kind, causal=True, dropout=0.1).to(device)
            n_params = sum(p.numel() for p in m.parameters())
            opt = _make_opt("adamw", m.parameters(), best_lr)
            t0 = time.perf_counter()
            for step in range(lm_steps):
                _set_cosine_lr(opt, best_lr, step, lm_steps, warmup=100)
                starts = torch.randint(0, max_st, (64,), generator=gen)
                xb = torch.stack([tr_s[k:k + block] for k in starts]).to(device)
                yb = torch.stack([tr_s[k + 1:k + block + 1] for k in starts]).to(device)
                loss = F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if device.type == "mps":
                torch.mps.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0 / lm_steps)
            vls.append(_eval_lm_loss(m, va_s, device, block_size=block))
            tls.append(_eval_lm_loss(m, te_s, device, block_size=block))
        te_mean = sum(tls) / seeds
        row = {"attn_kind": kind, "params": n_params, "best_lr": best_lr,
               "valid_loss": sum(vls) / seeds, "test_loss": te_mean,
               "test_bpc": te_mean / math.log(2.0), "test_loss_max": max(tls),
               "ms_per_step": round(sum(ms_list) / seeds, 2)}
        results["shakespeare"].append(row)
        print(f"  {kind:<18s} p={n_params:7d} lr={best_lr:<6g} | val_loss={row['valid_loss']:.4f} "
              f"test_loss={row['test_loss']:.4f} (BPC={row['test_bpc']:.3f}) | {row['ms_per_step']:.1f}ms/st", flush=True)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=1))
    return results


# =============================================================================
# Part B: External Optimizer Audit (`RMSModulatedAdam` vs `AdamW` & `Lion`)
# =============================================================================


def run_external_opt_audit(*, device: torch.device, seeds: int = 3, output: Path | None = None) -> dict:
    opts = ("adamw", "lion", "rms_adam", "rms_adamw")
    results: dict = {"device": str(device), "shakespeare_gpt": [], "cifar10_resnet": []}

    # --- B1: TinyShakespeare 800k Causal GPT (cosine + warmup + grad clip) ---
    print("\n=== External Optimizer B1: TinyShakespeare 800k Causal GPT (Cosine + Grad Clip 1.0) ===", flush=True)
    sh = load_tinyshakespeare()
    V = sh["vocab_size"]
    tr_s, va_s, te_s = sh["train"], sh["valid"], sh["test"]
    block, lm_steps = 128, 1500
    max_st = len(tr_s) - block - 1
    lr_grid = {
        "adamw": (5e-4, 1e-3, 3e-3, 6e-3),
        "lion": (1e-4, 3e-4, 1e-3, 3e-3),
        "rms_adam": (1e-4, 3e-4, 1e-3, 3e-3),
        "rms_adamw": (1e-4, 3e-4, 1e-3, 3e-3),
    }
    for opt_n in opts:
        best_lr, best_vl = None, 1e9
        for lr in lr_grid[opt_n]:
            torch.manual_seed(0)
            gen = torch.Generator().manual_seed(0)
            m = SequenceTransformer(V, V, d_model=128, n_layers=4, n_heads=4,
                                    attn_kind="softmax", causal=True, dropout=0.1).to(device)
            opt = _make_opt(opt_n, m.parameters(), lr)
            for step in range(lm_steps):
                _set_cosine_lr(opt, lr, step, lm_steps, warmup=100)
                starts = torch.randint(0, max_st, (64,), generator=gen)
                xb = torch.stack([tr_s[k:k + block] for k in starts]).to(device)
                yb = torch.stack([tr_s[k + 1:k + block + 1] for k in starts]).to(device)
                loss = F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            vl = _eval_lm_loss(m, va_s, device, block_size=block)
            if math.isfinite(vl) and vl < best_vl:
                best_vl, best_lr = vl, lr

        vls, tls = [], []
        for s in range(seeds):
            torch.manual_seed(s)
            gen = torch.Generator().manual_seed(s)
            m = SequenceTransformer(V, V, d_model=128, n_layers=4, n_heads=4,
                                    attn_kind="softmax", causal=True, dropout=0.1).to(device)
            opt = _make_opt(opt_n, m.parameters(), best_lr)
            for step in range(lm_steps):
                _set_cosine_lr(opt, best_lr, step, lm_steps, warmup=100)
                starts = torch.randint(0, max_st, (64,), generator=gen)
                xb = torch.stack([tr_s[k:k + block] for k in starts]).to(device)
                yb = torch.stack([tr_s[k + 1:k + block + 1] for k in starts]).to(device)
                loss = F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            vls.append(_eval_lm_loss(m, va_s, device, block_size=block))
            tls.append(_eval_lm_loss(m, te_s, device, block_size=block))
        te_mean = sum(tls) / seeds
        te_std = math.sqrt(sum((v - te_mean) ** 2 for v in tls) / seeds)
        row = {"opt": opt_n, "best_lr": best_lr, "valid_loss": sum(vls) / seeds,
               "test_loss": te_mean, "test_loss_std": te_std, "test_bpc": te_mean / math.log(2.0)}
        results["shakespeare_gpt"].append(row)
        print(f"  {opt_n:<10s} best_lr={best_lr:<6g} | val_loss={row['valid_loss']:.4f} "
              f"test_loss={te_mean:.4f} ± {te_std:.4f} (BPC={row['test_bpc']:.3f})", flush=True)

    # --- B2: CIFAR-10 ResNet (45k train / 5k valid / 10k test, crop+flip, cosine + grad clip) ---
    print("\n=== External Optimizer B2: CIFAR-10 ResNet (~1.1M params, Crop+Flip, Cosine + Clip 1.0) ===", flush=True)
    cf = load_cifar10()
    cx_tr, cy_tr = cf["train"][0].to(device), cf["train"][1].to(device)
    cx_va, cy_va = cf["valid"]
    cx_te, cy_te = cf["test"]
    cf_steps = 2500  # ~7 epochs x 128 batch on 45k images -> reaches ~86-89% cleanly in ~25s/run on MPS!
    cf_lrs = {
        "adamw": (3e-4, 1e-3, 3e-3, 1e-2),
        "lion": (1e-4, 3e-4, 1e-3, 3e-3),
        "rms_adam": (3e-5, 1e-4, 3e-4, 1e-3),
        "rms_adamw": (3e-5, 1e-4, 3e-4, 1e-3),
    }
    for opt_n in opts:
        best_lr, best_va = None, -1.0
        for lr in cf_lrs[opt_n]:
            torch.manual_seed(0)
            gen = torch.Generator(device=device).manual_seed(0)
            m = SmallResNetCIFAR(width=48).to(device)
            opt = _make_opt(opt_n, m.parameters(), lr)
            for step in range(cf_steps):
                _set_cosine_lr(opt, lr, step, cf_steps, warmup=150)
                idx = torch.randint(len(cy_tr), (128,), generator=gen, device=device)
                xb = _augment_cifar_batch(cx_tr[idx], gen)
                loss = F.cross_entropy(m(xb), cy_tr[idx])
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            va = _eval_cifar_acc(m, cx_va, cy_va, device)
            if va > best_va:
                best_va, best_lr = va, lr

        vas, tes = [], []
        n_params = 0
        for s in range(seeds):
            torch.manual_seed(s)
            gen = torch.Generator(device=device).manual_seed(s)
            m = SmallResNetCIFAR(width=48).to(device)
            n_params = sum(p.numel() for p in m.parameters())
            opt = _make_opt(opt_n, m.parameters(), best_lr)
            for step in range(cf_steps):
                _set_cosine_lr(opt, best_lr, step, cf_steps, warmup=150)
                idx = torch.randint(len(cy_tr), (128,), generator=gen, device=device)
                xb = _augment_cifar_batch(cx_tr[idx], gen)
                loss = F.cross_entropy(m(xb), cy_tr[idx])
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            vas.append(_eval_cifar_acc(m, cx_va, cy_va, device))
            tes.append(_eval_cifar_acc(m, cx_te, cy_te, device))
        te_mean = sum(tes) / seeds
        te_std = math.sqrt(sum((v - te_mean) ** 2 for v in tes) / seeds)
        row = {"opt": opt_n, "params": n_params, "best_lr": best_lr,
               "valid": sum(vas) / seeds, "test": te_mean, "test_std": te_std, "test_min": min(tes)}
        results["cifar10_resnet"].append(row)
        print(f"  {opt_n:<10s} p={n_params:7d} best_lr={best_lr:<6g} | valid={row['valid']:6.2%} "
              f"test={te_mean:6.2%} ± {te_std:4.2%} (min {row['test_min']:6.2%})", flush=True)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=1))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("arch", "opt", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output-arch", type=Path, default=Path("runs/external-tropical.json"))
    parser.add_argument("--output-opt", type=Path, default=Path("runs/external-rms-adam.json"))
    args = parser.parse_args()
    dev = get_device(args.device)
    print(f"Running External Benchmark Audit on device={dev}", flush=True)
    if args.part in ("arch", "both"):
        run_external_arch_audit(device=dev, seeds=args.seeds, output=args.output_arch)
    if args.part in ("opt", "both"):
        run_external_opt_audit(device=dev, seeds=args.seeds, output=args.output_opt)


if __name__ == "__main__":
    main()
