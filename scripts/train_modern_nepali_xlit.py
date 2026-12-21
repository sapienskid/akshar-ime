#!/usr/bin/env python3
"""
Strictly Nepali-Only Modern Character Transformer Trainer (AKNEUR02)
====================================================================
Zero non-Nepali data, zero language tags, zero inference-time bloat.

Architecture (modern 2024-2026 compact seq2seq):
  - Asymmetric encoder-heavy depth (enc=4, dec=2, d=192, h=6, d_ff=512, ~2.98M params, ~2.9 MB INT8)
  - RoPE (Rotary Positional Embeddings, theta=1000.0) on encoder & decoder self-attention
  - Per-head QK-Norm (RMSNorm on Q and K before RoPE/attention, Gemma-2 / Qwen3 style)
  - SwiGLU FFN (silu(w_gate(x)) * w_up(x) -> w_down)
  - Pre-LN RMSNorm throughout

Training techniques (zero inference overhead):
  - Strictly Nepali Aksharantar `nep_train.json` (~2.4M pairs), leak-checked against valid/test NFC native words
  - Phase 1 (full clean Nepali): FP16 Tensor Cores (BF16 on SM>=8), NEFTune embedding noise,
    label smoothing 0.05, AdamW, cosine LR, EMA (decay=0.999)
  - Phase 2 (lexicon-canonicalized Nepali using 700k Nepali corpus frequencies `nepali_freq.tsv.gz`):
    resolves 17.18% conflicting Romans (AK-Freq > Wikidata > IndicCorp, ties broken by corpus freq),
    R-Drop symmetric KL consistency regularization, EMA (0.999), higher AK-Freq/Wikidata upsampling
  - Exports symmetric per-row INT8 weights to `AKNEUR02` binary matching `src/core/neural.rs`.
"""
import argparse
import gzip
import json
import math
import os
import random
import struct
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS = 0, 1, 2
MAGIC = b"AKNEUR02"
VERSION = 2
NEP_URL = "https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/nep.zip"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps) * self.weight.float()).to(x.dtype)


def build_rope_cache(max_len: int, head_dim: int, theta: float, device=None):
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # (max_len, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim), cos/sin: (T, head_dim/2)
    T = x.shape[2]
    half = x.shape[-1] // 2
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_rope: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.dropout = dropout

    def forward(self, q_in, kv_in, cos=None, sin=None, key_padding_mask=None, is_causal=False):
        B, Tq, D = q_in.shape
        Tk = kv_in.shape[1]
        q = self.wq(q_in).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(kv_in).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(kv_in).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.use_rope and cos is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros((B, 1, 1, Tk), device=q.device, dtype=q.dtype)
            attn_mask.masked_fill_(~key_padding_mask.unsqueeze(1).unsqueeze(2), -1e4)
        drop_p = self.dropout if self.training else 0.0
        if is_causal and attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        else:
            if is_causal:
                causal = torch.triu(
                    torch.full((Tq, Tk), -1e4, device=q.device, dtype=q.dtype), diagonal=1
                )
                attn_mask = attn_mask + causal.unsqueeze(0).unsqueeze(0)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        return self.wo(out.transpose(1, 2).contiguous().view(B, Tq, D))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x):
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        if self.training and self.dropout > 0:
            h = F.dropout(h, p=self.dropout)
        return self.w_down(h)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout, use_rope=True)
        self.ln2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, src_valid):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, cos=cos, sin=sin, key_padding_mask=src_valid))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, use_rope=True)
        self.ln2 = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout, use_rope=False)
        self.ln3 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, mem, cos, sin, src_valid):
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, cos=cos, sin=sin, is_causal=True))
        y = y + self.drop(self.cross_attn(self.ln2(y), mem, key_padding_mask=src_valid))
        y = y + self.drop(self.ff(self.ln3(y)))
        return y


class ModernCharTransformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=192, n_heads=6, d_ff=512,
                 enc_layers=4, dec_layers=2, max_src=36, max_tgt=28,
                 rope_theta=1000.0, dropout=0.08, neftune_alpha=5.0):
        super().__init__()
        self.cfg = (d_model, n_heads, d_ff, enc_layers, dec_layers, src_vocab, tgt_vocab, max_src, max_tgt)
        self.rope_theta = float(rope_theta)
        self.neftune_alpha = float(neftune_alpha)
        head_dim = d_model // n_heads
        cos_s, sin_s = build_rope_cache(max_src, head_dim, self.rope_theta)
        cos_t, sin_t = build_rope_cache(max_tgt, head_dim, self.rope_theta)
        self.register_buffer("cos_s", cos_s, persistent=False)
        self.register_buffer("sin_s", sin_s, persistent=False)
        self.register_buffer("cos_t", cos_t, persistent=False)
        self.register_buffer("sin_t", sin_t, persistent=False)

        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(enc_layers)])
        self.enc_ln_f = RMSNorm(d_model)
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(dec_layers)])
        self.dec_ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, tgt_vocab, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def set_dropout(self, p: float):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = p
            elif isinstance(m, (MultiHeadAttention, SwiGLU)):
                m.dropout = p

    def _apply_neftune(self, emb: torch.Tensor) -> torch.Tensor:
        if self.training and self.neftune_alpha > 0.0:
            # Uniform noise scaled by alpha / sqrt(L * D) (Jain et al., ICLR 2024)
            mag = self.neftune_alpha / math.sqrt(emb.shape[1] * emb.shape[2])
            emb = emb + torch.empty_like(emb).uniform_(-mag, mag)
        return emb

    def encode(self, src):
        x = self.emb_drop(self._apply_neftune(self.src_emb(src)))
        src_valid = src != PAD
        for layer in self.enc_layers:
            x = layer(x, self.cos_s, self.sin_s, src_valid)
        return self.enc_ln_f(x), src_valid

    def decode(self, tgt_in, mem, src_valid):
        y = self.emb_drop(self.tgt_emb(tgt_in))
        for layer in self.dec_layers:
            y = layer(y, mem, self.cos_t, self.sin_t, src_valid)
        return self.lm_head(self.dec_ln_f(y))

    def forward(self, src, tgt_in):
        mem, src_valid = self.encode(src)
        return self.decode(tgt_in, mem, src_valid)


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module):
        model.load_state_dict({k: v.to(p.dtype) for (k, v), p in zip(self.shadow.items(), model.state_dict().values())})


def write_f32_vec(f, t: torch.Tensor):
    arr = t.detach().cpu().float().numpy().reshape(-1)
    f.write(struct.pack("<I", arr.size))
    f.write(arr.tobytes())


def write_i8_matrix(f, t: torch.Tensor):
    arr = t.detach().cpu().float().numpy()
    rows, cols = arr.shape
    max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
    f.write(struct.pack("<II", rows, cols))
    f.write(scales.reshape(-1).tobytes())
    f.write(q.tobytes())


def export_int8(model: ModernCharTransformer, src_chars, tgt_chars, path: str):
    model.eval()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<9I", *model.cfg))
        f.write(struct.pack("<f", model.rope_theta))
        for vocab in (src_chars, tgt_chars):
            f.write(struct.pack("<I", len(vocab)))
            for ch in vocab:
                b = ch.encode("utf-8")
                f.write(struct.pack("<B", len(b)))
                f.write(b)
        write_i8_matrix(f, model.src_emb.weight)
        write_i8_matrix(f, model.tgt_emb.weight)
        for layer in model.enc_layers:
            write_f32_vec(f, layer.ln1.weight)
            write_i8_matrix(f, layer.attn.wq.weight)
            write_i8_matrix(f, layer.attn.wk.weight)
            write_i8_matrix(f, layer.attn.wv.weight)
            write_i8_matrix(f, layer.attn.wo.weight)
            write_f32_vec(f, layer.attn.q_norm.weight)
            write_f32_vec(f, layer.attn.k_norm.weight)
            write_f32_vec(f, layer.ln2.weight)
            write_i8_matrix(f, layer.ff.w_gate.weight)
            write_i8_matrix(f, layer.ff.w_up.weight)
            write_i8_matrix(f, layer.ff.w_down.weight)
        write_f32_vec(f, model.enc_ln_f.weight)
        for layer in model.dec_layers:
            write_f32_vec(f, layer.ln1.weight)
            write_i8_matrix(f, layer.self_attn.wq.weight)
            write_i8_matrix(f, layer.self_attn.wk.weight)
            write_i8_matrix(f, layer.self_attn.wv.weight)
            write_i8_matrix(f, layer.self_attn.wo.weight)
            write_f32_vec(f, layer.self_attn.q_norm.weight)
            write_f32_vec(f, layer.self_attn.k_norm.weight)
            write_f32_vec(f, layer.ln2.weight)
            write_i8_matrix(f, layer.cross_attn.wq.weight)
            write_i8_matrix(f, layer.cross_attn.wk.weight)
            write_i8_matrix(f, layer.cross_attn.wv.weight)
            write_i8_matrix(f, layer.cross_attn.wo.weight)
            write_f32_vec(f, layer.cross_attn.q_norm.weight)
            write_f32_vec(f, layer.cross_attn.k_norm.weight)
            write_f32_vec(f, layer.ln3.weight)
            write_i8_matrix(f, layer.ff.w_gate.weight)
            write_i8_matrix(f, layer.ff.w_up.weight)
            write_i8_matrix(f, layer.ff.w_down.weight)
        write_f32_vec(f, model.dec_ln_f.weight)
        write_i8_matrix(f, model.lm_head.weight)
    sz = os.path.getsize(path) / (1024 * 1024)
    print(f"Exported AKNEUR02 INT8 model to {path} ({sz:.2f} MB)", flush=True)


def load_jsonl(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ro = r["english word"].strip().lower()
            dv = unicodedata.normalize("NFC", r["native word"].strip())
            rows.append((ro, dv, r.get("source", "")))
    return rows


def load_freq_map(path: str):
    fm = {}
    if not path or not os.path.exists(path):
        return fm
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                fm[unicodedata.normalize("NFC", parts[0])] = int(parts[1])
    print(f"Loaded {len(fm):,} Nepali corpus frequencies from {path}", flush=True)
    return fm


def load_nepali_train(dl_dir: str, eval_native: set, max_src: int, max_tgt: int):
    os.makedirs(dl_dir, exist_ok=True)
    zp = os.path.join(dl_dir, "nep.zip")
    if not os.path.exists(zp) or os.path.getsize(zp) < 10_000:
        print(f"Downloading {NEP_URL} ...", flush=True)
        urllib.request.urlretrieve(NEP_URL, zp)
    seen = set()
    rows = []
    src_counts = Counter()
    dropped_leak = dropped_bad = 0
    with zipfile.ZipFile(zp) as z:
        with z.open("nep_train.json") as bf:
            for raw_line in bf:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                r = json.loads(line)
                ro = r["english word"].strip().lower()
                dv = unicodedata.normalize("NFC", r["native word"].strip())
                src_tag = r.get("source", "") or "IndicCorp"
                if not ro or not dv or len(ro) >= max_src or len(dv) >= max_tgt - 1:
                    dropped_bad += 1
                    continue
                if not (ro.isascii() and ro.isalpha()):
                    dropped_bad += 1
                    continue
                if not all(0x0900 <= ord(c) <= 0x0963 for c in dv):
                    dropped_bad += 1
                    continue
                if dv in eval_native:
                    dropped_leak += 1
                    continue
                if not (0.5 <= len(ro) / max(len(dv), 1) <= 3.5):
                    dropped_bad += 1
                    continue
                key = (ro, dv)
                if key in seen:
                    continue
                seen.add(key)
                rows.append((ro, dv, src_tag))
                src_counts[src_tag] += 1
    print(f"[nep] total={len(rows):,} leak_drop={dropped_leak:,} bad_drop={dropped_bad:,} {dict(src_counts)}", flush=True)
    return rows


def canonicalize_nepali(rows, freq_map):
    prio = {"AK-Freq": 3, "Wikidata": 2, "AK-Uni": 2, "IndicCorp": 1}
    best = {}
    for ro, dv, st in rows:
        key = (prio.get(st, 0), freq_map.get(dv, 0))
        cur = best.get(ro)
        if cur is None or key > cur[0]:
            best[ro] = (key, (ro, dv, st))
    return [v[1] for v in best.values()]


def encode_pairs(rows, src_stoi, tgt_stoi, ak_up=1, wiki_up=1, uni_up=1):
    out = []
    for ro, dv, st in rows:
        s = bytes([src_stoi[c] for c in ro] + [EOS])
        t = bytes([BOS] + [tgt_stoi[c] for c in dv] + [EOS])
        rep = ak_up if st == "AK-Freq" else (wiki_up if st == "Wikidata" else (uni_up if st == "AK-Uni" else 1))
        for _ in range(rep):
            out.append((s, t))
    return out


def make_batches(pairs, batch_size):
    random.shuffle(pairs)
    bucket = 4096
    batches = []
    for i in range(0, len(pairs), bucket):
        chunk = pairs[i : i + bucket]
        chunk.sort(key=lambda x: (len(x[0]), len(x[1])))
        for j in range(0, len(chunk), batch_size):
            batches.append(chunk[j : j + batch_size])
    random.shuffle(batches)
    return batches


def pack_batch(batch, src_buf, tin_buf, tout_buf, device):
    B = len(batch)
    ms = max(len(x[0]) for x in batch)
    mt = max(len(x[1]) for x in batch) - 1
    src_np = src_buf[:B, :ms]
    tin_np = tin_buf[:B, :mt]
    tout_np = tout_buf[:B, :mt]
    src_np.fill(0)
    tin_np.fill(0)
    tout_np.fill(0)
    for i, (s, t) in enumerate(batch):
        src_np[i, : len(s)] = np.frombuffer(s, dtype=np.uint8)
        ta = np.frombuffer(t, dtype=np.uint8)
        tin_np[i, : len(ta) - 1] = ta[:-1]
        tout_np[i, : len(ta) - 1] = ta[1:]
    pin = device.type == "cuda"
    src, tin, tout = torch.from_numpy(src_np), torch.from_numpy(tin_np), torch.from_numpy(tout_np)
    if pin:
        src, tin, tout = src.pin_memory(), tin.pin_memory(), tout.pin_memory()
    return src.to(device, non_blocking=pin), tin.to(device, non_blocking=pin), tout.to(device, non_blocking=pin)


def rdrop_loss(logits1, logits2, tout, label_smoothing, alpha):
    V = logits1.shape[-1]
    t_flat = tout.reshape(-1)
    mask = t_flat != PAD
    l1 = logits1.reshape(-1, V)[mask].float()
    l2 = logits2.reshape(-1, V)[mask].float()
    tf = t_flat[mask]
    ce = 0.5 * (
        F.cross_entropy(l1, tf, label_smoothing=label_smoothing)
        + F.cross_entropy(l2, tf, label_smoothing=label_smoothing)
    )
    lp1 = F.log_softmax(l1, dim=-1)
    lp2 = F.log_softmax(l2, dim=-1)
    kl = 0.5 * (F.kl_div(lp1, lp2.exp(), reduction="batchmean") + F.kl_div(lp2, lp1.exp(), reduction="batchmean"))
    return ce + alpha * kl


@torch.no_grad()
def greedy_eval(model: ModernCharTransformer, rows, src_stoi, tgt_itos, max_src, max_tgt, device, batch_size=512):
    model.eval()
    by_src = {}
    tot_ok = tot_n = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        src_ids = [[src_stoi[c] for c in rom if c in src_stoi][: max_src - 1] + [EOS] for rom, _, _ in chunk]
        ms = max(len(x) for x in src_ids)
        src = torch.zeros((len(chunk), ms), dtype=torch.long, device=device)
        for i, ids in enumerate(src_ids):
            src[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", enabled=False):
            mem, src_valid = model.encode(src)
            ys = torch.full((len(chunk), 1), BOS, dtype=torch.long, device=device)
            done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for _ in range(max_tgt - 1):
                nxt = model.decode(ys, mem, src_valid)[:, -1, :].argmax(dim=-1)
                nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
                ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
                done |= nxt == EOS
                if done.all():
                    break
        for (_, gold, src_tag), seq in zip(chunk, ys.cpu().tolist()):
            chars = []
            for t in seq[1:]:
                if t in (EOS, PAD):
                    break
                chars.append(tgt_itos[t])
            ok = int("".join(chars) == gold)
            tot_ok += ok
            tot_n += 1
            a, b = by_src.get(src_tag, (0, 0))
            by_src[src_tag] = (a + ok, b + 1)
    return tot_ok / max(tot_n, 1), {k: v[0] / max(v[1], 1) for k, v in sorted(by_src.items())}


def run_eval_both(model, ema, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device):
    raw_acc, raw_src = greedy_eval(model, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device)
    backup = {k: v.clone() for k, v in model.state_dict().items()}
    ema.copy_to(model)
    ema_acc, ema_src = greedy_eval(model, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device)
    if ema_acc >= raw_acc:
        return "EMA", ema_acc, ema_src, True, backup
    model.load_state_dict(backup)
    return "RAW", raw_acc, raw_src, False, backup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", default="valid.jsonl")
    ap.add_argument("--test", default="test.jsonl")
    ap.add_argument("--freq-tsv", default="nepali_freq.tsv.gz")
    ap.add_argument("--dl-dir", default="/content/akshar_dl")
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--rope-theta", type=float, default=1000.0)
    ap.add_argument("--neftune-alpha", type=float, default=5.0)
    ap.add_argument("--phase1-epochs", type=int, default=6)
    ap.add_argument("--phase2-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--p1-lr", type=float, default=2.0e-3)
    ap.add_argument("--p2-lr", type=float, default=5.0e-4)
    ap.add_argument("--rdrop-alpha", type=float, default=0.4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--out", default="akshar_neural_modern.bin")
    ap.add_argument("--ckpt", default="akshar_neural_modern_best.pt")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    # T4 (SM 7.5) emulates bf16 slowly; use native bf16 only on Ampere+ (SM >= 8.0) and fp16 on T4.
    use_bf16 = use_amp and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device: {device} | AMP={use_amp} dtype={amp_dtype}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    valid_rows = load_jsonl(args.valid)
    test_rows = load_jsonl(args.test)
    eval_native = {dv for _, dv, _ in valid_rows} | {dv for _, dv, _ in test_rows}
    freq_map = load_freq_map(args.freq_tsv)

    max_src, max_tgt = 36, 28
    nep_rows = load_nepali_train(args.dl_dir, eval_native, max_src, max_tgt)
    nep_canon = canonicalize_nepali(nep_rows, freq_map)
    print(f"Nepali conflict canonicalization: {len(nep_rows):,} -> {len(nep_canon):,} unique Romans", flush=True)

    src_chars = sorted({c for ro, _, _ in nep_rows for c in ro})
    tgt_chars = sorted({c for _, dv, _ in nep_rows for c in dv})
    src_stoi = {c: i + 3 for i, c in enumerate(src_chars)}
    tgt_stoi = {c: i + 3 for i, c in enumerate(tgt_chars)}
    tgt_itos = {i + 3: c for i, c in enumerate(tgt_chars)}
    print(f"Vocab (strictly Nepali): src={len(src_chars)+3}, tgt={len(tgt_chars)+3}", flush=True)

    p1_pairs = encode_pairs(nep_rows, src_stoi, tgt_stoi, ak_up=8, wiki_up=16, uni_up=4)
    p2_pairs = encode_pairs(nep_canon, src_stoi, tgt_stoi, ak_up=12, wiki_up=24, uni_up=6)
    print(f"Phase 1 (full clean Nepali): {len(p1_pairs):,} | Phase 2 (canonicalized Nepali): {len(p2_pairs):,}", flush=True)

    model = ModernCharTransformer(
        len(src_chars) + 3, len(tgt_chars) + 3,
        args.d_model, args.n_heads, args.d_ff,
        args.enc_layers, args.dec_layers,
        max_src, max_tgt, args.rope_theta, dropout=0.08, neftune_alpha=args.neftune_alpha,
    ).to(device)
    print(f"ModernCharTransformer (RoPE+QKNorm+SwiGLU) params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    ema = EMA(model, decay=args.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    src_buf = np.zeros((args.batch_size, max_src), dtype=np.int64)
    tin_buf = np.zeros((args.batch_size, max_tgt), dtype=np.int64)
    tout_buf = np.zeros((args.batch_size, max_tgt), dtype=np.int64)
    best_valid = -1.0
    best_meta = ""

    # ---- PHASE 1: Full clean Nepali + NEFTune + EMA ----
    print(f"\n=== PHASE 1: Full Clean Nepali + NEFTune({args.neftune_alpha}) + EMA ({args.phase1_epochs} epochs) ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.p1_lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps_per_ep = math.ceil(len(p1_pairs) / args.batch_size)
    total_steps = steps_per_ep * args.phase1_epochs
    warmup = min(1200, max(100, total_steps // 12))
    step = 0

    for ep in range(1, args.phase1_epochs + 1):
        et0 = time.time()
        model.train()
        batches = make_batches(p1_pairs, args.batch_size)
        lsum = 0.0
        for bi, batch in enumerate(batches, 1):
            lr = (args.p1_lr * (step + 1) / warmup) if step < warmup else args.p1_lr * (
                0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min((step - warmup) / max(total_steps - warmup, 1), 1.0)))
            )
            for pg in opt.param_groups:
                pg["lr"] = lr
            src, tin, tout = pack_batch(batch, src_buf, tin_buf, tout_buf, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(src, tin)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tout.reshape(-1),
                                       ignore_index=PAD, label_smoothing=args.label_smoothing)
            if use_amp and not use_bf16:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ema.update(model)
            lsum += loss.item()
            step += 1
            if bi % 600 == 0:
                print(f"  P1 ep {ep} step {bi}/{len(batches)} ({time.time()-et0:5.1f}s) loss={lsum/bi:.4f} lr={lr:.5f}", flush=True)

        tag, vacc, vsrc, used_ema, backup = run_eval_both(model, ema, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device)
        sstr = " ".join(f"{k}:{100*v:.2f}%" for k, v in vsrc.items())
        mark = ""
        if vacc > best_valid:
            best_valid = vacc
            best_meta = f"P1-ep{ep}-{tag}"
            torch.save({"model": model.state_dict(), "src_chars": src_chars, "tgt_chars": tgt_chars, "cfg": model.cfg, "rope_theta": model.rope_theta}, args.ckpt)
            export_int8(model, src_chars, tgt_chars, args.out)
            mark = " <- BEST"
        if used_ema:
            model.load_state_dict(backup)
        print(f"P1 Ep {ep:2d}/{args.phase1_epochs} ({time.time()-et0:5.1f}s) loss={lsum/len(batches):.4f} valid={100*vacc:.2f}%({tag}) [{sstr}]{mark}", flush=True)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.neftune_alpha = 0.0
    model.set_dropout(0.10)
    ema = EMA(model, decay=args.ema_decay)

    # ---- PHASE 2: Lexicon-canonicalized Nepali + R-Drop + EMA ----
    p2_bs = max(256, args.batch_size // 2)
    print(f"\n=== PHASE 2: Canonicalized Nepali + R-Drop(a={args.rdrop_alpha}) + EMA ({args.phase2_epochs} epochs, bs={p2_bs}) ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.p2_lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps_per_ep = math.ceil(len(p2_pairs) / p2_bs)
    total_steps = steps_per_ep * args.phase2_epochs
    warmup = min(800, max(50, total_steps // 15))
    step = 0
    s2_src = np.zeros((p2_bs, max_src), dtype=np.int64)
    s2_tin = np.zeros((p2_bs, max_tgt), dtype=np.int64)
    s2_tout = np.zeros((p2_bs, max_tgt), dtype=np.int64)

    for ep in range(1, args.phase2_epochs + 1):
        et0 = time.time()
        model.train()
        batches = make_batches(p2_pairs, p2_bs)
        lsum = 0.0
        for bi, batch in enumerate(batches, 1):
            lr = (args.p2_lr * (step + 1) / warmup) if step < warmup else args.p2_lr * (
                0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min((step - warmup) / max(total_steps - warmup, 1), 1.0)))
            )
            for pg in opt.param_groups:
                pg["lr"] = lr
            src, tin, tout = pack_batch(batch, s2_src, s2_tin, s2_tout, device)
            opt.zero_grad(set_to_none=True)
            if args.rdrop_alpha > 0.0:
                src2 = torch.cat([src, src], dim=0)
                tin2 = torch.cat([tin, tin], dim=0)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out2 = model(src2, tin2)
                    l1, l2 = out2.chunk(2, dim=0)
                loss = rdrop_loss(l1, l2, tout, args.label_smoothing, args.rdrop_alpha)
            else:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(src, tin)
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tout.reshape(-1),
                                           ignore_index=PAD, label_smoothing=args.label_smoothing)
            if use_amp and not use_bf16:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ema.update(model)
            lsum += loss.item()
            step += 1
            if bi % 1000 == 0:
                print(f"  P2 ep {ep} step {bi}/{len(batches)} ({time.time()-et0:5.1f}s) loss={lsum/bi:.4f} lr={lr:.5f}", flush=True)

        tag, vacc, vsrc, used_ema, backup = run_eval_both(model, ema, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device)
        sstr = " ".join(f"{k}:{100*v:.2f}%" for k, v in vsrc.items())
        mark = ""
        if vacc > best_valid:
            best_valid = vacc
            best_meta = f"P2-ep{ep}-{tag}"
            torch.save({"model": model.state_dict(), "src_chars": src_chars, "tgt_chars": tgt_chars, "cfg": model.cfg, "rope_theta": model.rope_theta}, args.ckpt)
            export_int8(model, src_chars, tgt_chars, args.out)
            mark = " <- BEST"
        if used_ema:
            model.load_state_dict(backup)
        print(f"P2 Ep {ep:2d}/{args.phase2_epochs} ({time.time()-et0:5.1f}s) loss={lsum/len(batches):.4f} valid={100*vacc:.2f}%({tag}) [{sstr}]{mark}", flush=True)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    v_acc, v_src = greedy_eval(model, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device)
    t_acc, t_src = greedy_eval(model, test_rows, src_stoi, tgt_itos, max_src, max_tgt, device)
    print(f"\n=== BEST ({best_meta}) ===")
    print(f"VALID (greedy): {100*v_acc:.2f}% | " + " ".join(f"{k}:{100*v:.2f}%" for k, v in v_src.items()), flush=True)
    print(f"TEST  (greedy): {100*t_acc:.2f}% | " + " ".join(f"{k}:{100*v:.2f}%" for k, v in t_src.items()), flush=True)


if __name__ == "__main__":
    main()
