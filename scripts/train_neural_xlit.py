#!/usr/bin/env python3
"""
Train a compact Nepali-only character-level Encoder-Decoder Transformer
for Roman -> Devanagari transliteration and export symmetric INT8 weights
to a pure-Rust, zero-dependency binary (`data/akshar_neural.bin`).

Format of `data/akshar_neural.bin`:
  magic:   b"AKNEUR01" (8 bytes)
  version: u32 = 1
  config:  8 x u32 (d_model, n_heads, d_ff, enc_layers, dec_layers,
                    src_vocab, tgt_vocab, max_src, max_tgt)  -> 9 x u32!
  src_chars: u32 count + UTF-8 bytes (len-prefixed u8)
  tgt_chars: u32 count + UTF-8 bytes (len-prefixed u8)
  tensors: repeated (rows: u32, cols: u32, scale[rows]: f32, data[rows*cols]: i8)
           in fixed deterministic order matching `src/core/neural.rs`:
           1. src_emb (src_vocab, d_model)
           2. src_pos (max_src, d_model)
           3. tgt_emb (tgt_vocab, d_model)
           4. tgt_pos (max_tgt, d_model)
           5. For each encoder layer:
                ln1 (1, d_model)  [actually stored as f32]
                wq, wk, wv, wo (d_model, d_model)
                ln2 (1, d_model)
                w1 (d_ff, d_model), w2 (d_model, d_ff)
           6. enc_ln_f (1, d_model)
           7. For each decoder layer:
                ln1 (1, d_model)
                swq, swk, swv, swo (d_model, d_model)
                ln2 (1, d_model)
                cwq, cwk, cwv, cwo (d_model, d_model)
                ln3 (1, d_model)
                w1 (d_ff, d_model), w2 (d_model, d_ff)
           8. dec_ln_f (1, d_model)
           9. lm_head (tgt_vocab, d_model)   [untied for max accuracy, or tied]
"""
import argparse
import json
import math
import os
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS = 0, 1, 2
MAGIC = b"AKNEUR01"
VERSION = 1


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_norm = x.float() * torch.rsqrt(var + self.eps)
        return (x_norm * self.weight.float()).to(x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        B, Tq, D = q_in.shape
        Tk = kv_in.shape[1]
        q = self.wq(q_in).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(kv_in).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(kv_in).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, Tk) True where valid, False where PAD
            # Convert to additive mask (B, 1, 1, Tk)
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

        out = out.transpose(1, 2).contiguous().view(B, Tq, D)
        return self.wo(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.w1(x), approximate="tanh")
        if self.training and self.dropout > 0:
            x = F.dropout(x, p=self.dropout)
        return self.w2(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_valid: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), self.ln1(x), key_padding_mask=src_valid))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln3 = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, y: torch.Tensor, mem: torch.Tensor, src_valid: torch.Tensor
    ) -> torch.Tensor:
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, is_causal=True))
        y = y + self.drop(self.cross_attn(self.ln2(y), mem, key_padding_mask=src_valid))
        y = y + self.drop(self.ff(self.ln3(y)))
        return y


class CharTransformer(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 512,
        enc_layers: int = 3,
        dec_layers: int = 3,
        max_src: int = 36,
        max_tgt: int = 28,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.cfg = (
            d_model, n_heads, d_ff, enc_layers, dec_layers,
            src_vocab, tgt_vocab, max_src, max_tgt,
        )
        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.src_pos = nn.Embedding(max_src, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model)
        self.tgt_pos = nn.Embedding(max_tgt, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.enc_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(enc_layers)]
        )
        self.enc_ln_f = RMSNorm(d_model)
        self.dec_layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(dec_layers)]
        )
        self.dec_ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, tgt_vocab, bias=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, Ts = src.shape
        pos = torch.arange(Ts, device=src.device).unsqueeze(0)
        x = self.emb_drop(self.src_emb(src) + self.src_pos(pos))
        src_valid = src != PAD
        for layer in self.enc_layers:
            x = layer(x, src_valid)
        return self.enc_ln_f(x), src_valid

    def decode(
        self, tgt_in: torch.Tensor, mem: torch.Tensor, src_valid: torch.Tensor
    ) -> torch.Tensor:
        B, Tt = tgt_in.shape
        pos = torch.arange(Tt, device=tgt_in.device).unsqueeze(0)
        y = self.emb_drop(self.tgt_emb(tgt_in) + self.tgt_pos(pos))
        for layer in self.dec_layers:
            y = layer(y, mem, src_valid)
        return self.lm_head(self.dec_ln_f(y))

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        mem, src_valid = self.encode(src)
        return self.decode(tgt_in, mem, src_valid)


def write_f32_vec(f, t: torch.Tensor):
    arr = t.detach().cpu().float().numpy().reshape(-1)
    f.write(struct.pack("<I", arr.size))
    f.write(arr.tobytes())


def write_i8_matrix(f, t: torch.Tensor):
    # Symmetric per-row int8 quantization: exact & tiny!
    arr = t.detach().cpu().float().numpy()
    assert arr.ndim == 2
    rows, cols = arr.shape
    max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
    f.write(struct.pack("<II", rows, cols))
    f.write(scales.reshape(-1).tobytes())
    f.write(q.tobytes())


def export_int8(model: CharTransformer, src_chars: list[str], tgt_chars: list[str], path: str):
    model.eval()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<9I", *model.cfg))

        for vocab in (src_chars, tgt_chars):
            f.write(struct.pack("<I", len(vocab)))
            for ch in vocab:
                b = ch.encode("utf-8")
                f.write(struct.pack("<B", len(b)))
                f.write(b)

        write_i8_matrix(f, model.src_emb.weight)
        write_i8_matrix(f, model.src_pos.weight)
        write_i8_matrix(f, model.tgt_emb.weight)
        write_i8_matrix(f, model.tgt_pos.weight)

        for layer in model.enc_layers:
            write_f32_vec(f, layer.ln1.weight)
            write_i8_matrix(f, layer.attn.wq.weight)
            write_i8_matrix(f, layer.attn.wk.weight)
            write_i8_matrix(f, layer.attn.wv.weight)
            write_i8_matrix(f, layer.attn.wo.weight)
            write_f32_vec(f, layer.ln2.weight)
            write_i8_matrix(f, layer.ff.w1.weight)
            write_i8_matrix(f, layer.ff.w2.weight)

        write_f32_vec(f, model.enc_ln_f.weight)

        for layer in model.dec_layers:
            write_f32_vec(f, layer.ln1.weight)
            write_i8_matrix(f, layer.self_attn.wq.weight)
            write_i8_matrix(f, layer.self_attn.wk.weight)
            write_i8_matrix(f, layer.self_attn.wv.weight)
            write_i8_matrix(f, layer.self_attn.wo.weight)
            write_f32_vec(f, layer.ln2.weight)
            write_i8_matrix(f, layer.cross_attn.wq.weight)
            write_i8_matrix(f, layer.cross_attn.wk.weight)
            write_i8_matrix(f, layer.cross_attn.wv.weight)
            write_i8_matrix(f, layer.cross_attn.wo.weight)
            write_f32_vec(f, layer.ln3.weight)
            write_i8_matrix(f, layer.ff.w1.weight)
            write_i8_matrix(f, layer.ff.w2.weight)

        write_f32_vec(f, model.dec_ln_f.weight)
        write_i8_matrix(f, model.lm_head.weight)

    sz = os.path.getsize(path) / (1024 * 1024)
    print(f"Exported INT8 model to {path} ({sz:.2f} MB)")


def load_jsonl(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows.append((r["english word"], r["native word"], r.get("source", "")))
    return rows


@torch.no_grad()
def greedy_eval(
    model: CharTransformer,
    rows,
    src_stoi,
    tgt_itos,
    max_src: int,
    max_tgt: int,
    device,
    batch_size: int = 512,
):
    model.eval()
    by_src = {}
    tot_ok = tot_n = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        src_ids = []
        for rom, _, _ in chunk:
            ids = [src_stoi[c] for c in rom if c in src_stoi][: max_src - 1] + [EOS]
            src_ids.append(ids)
        ms = max(len(x) for x in src_ids)
        src = torch.zeros((len(chunk), ms), dtype=torch.long, device=device)
        for i, ids in enumerate(src_ids):
            src[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", enabled=False):
            mem, src_valid = model.encode(src)
            ys = torch.full((len(chunk), 1), BOS, dtype=torch.long, device=device)
            done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for _ in range(max_tgt - 1):
                logits = model.decode(ys, mem, src_valid)[:, -1, :]
                nxt = logits.argmax(dim=-1)
                nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
                ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
                done |= nxt == EOS
                if done.all():
                    break

        ys_cpu = ys.cpu().tolist()
        for (rom, gold, src_tag), seq in zip(chunk, ys_cpu):
            chars = []
            for tid in seq[1:]:
                if tid == EOS or tid == PAD:
                    break
                chars.append(tgt_itos[tid])
            pred = "".join(chars)
            ok = int(pred == gold)
            tot_ok += ok
            tot_n += 1
            a, b = by_src.get(src_tag, (0, 0))
            by_src[src_tag] = (a + ok, b + 1)

    return tot_ok / max(tot_n, 1), {k: v[0] / max(v[1], 1) for k, v in sorted(by_src.items())}


@torch.no_grad()
def beam_eval(
    model: CharTransformer,
    rows,
    src_stoi,
    tgt_itos,
    max_src: int,
    max_tgt: int,
    device,
    beam: int = 4,
    batch_size: int = 128,
):
    model.eval()
    by_src = {}
    tot_ok = tot_top5 = tot_n = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        src_ids = []
        for rom, _, _ in chunk:
            ids = [src_stoi[c] for c in rom if c in src_stoi][: max_src - 1] + [EOS]
            src_ids.append(ids)
        ms = max(len(x) for x in src_ids)
        B = len(chunk)
        src = torch.zeros((B, ms), dtype=torch.long, device=device)
        for i, ids in enumerate(src_ids):
            src[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", enabled=False):
            mem, src_valid = model.encode(src)
            # Expand by beam
            mem = mem.unsqueeze(1).expand(B, beam, -1, -1).reshape(B * beam, ms, -1)
            src_valid = src_valid.unsqueeze(1).expand(B, beam, -1).reshape(B * beam, ms)
            ys = torch.full((B * beam, 1), BOS, dtype=torch.long, device=device)
            scores = torch.full((B, beam), -1e9, device=device)
            scores[:, 0] = 0.0
            finished = torch.zeros((B, beam), dtype=torch.bool, device=device)

            for step in range(max_tgt - 1):
                logits = model.decode(ys, mem, src_valid)[:, -1, :].float()
                log_p = F.log_softmax(logits, dim=-1).view(B, beam, -1)
                V = log_p.shape[-1]
                # Finished beams can only emit PAD with 0 additional cost
                pad_mask = torch.full((V,), -1e9, device=device)
                pad_mask[PAD] = 0.0
                log_p = torch.where(finished.unsqueeze(-1), pad_mask, log_p)
                total = scores.unsqueeze(-1) + log_p  # (B, beam, V)
                flat = total.view(B, beam * V)
                top_scores, top_idx = torch.topk(flat, beam, dim=-1)
                beam_idx = top_idx // V
                tok_idx = top_idx % V
                # Gather histories
                gather_idx = (
                    (torch.arange(B, device=device).unsqueeze(1) * beam + beam_idx)
                    .reshape(B * beam)
                )
                ys = torch.cat([ys[gather_idx], tok_idx.reshape(B * beam, 1)], dim=1)
                scores = top_scores
                finished = finished.gather(1, beam_idx) | (tok_idx == EOS)
                if finished.all():
                    break

        ys_cpu = ys.view(B, beam, -1).cpu().tolist()
        for (rom, gold, src_tag), beams in zip(chunk, ys_cpu):
            preds = []
            for seq in beams:
                chars = []
                for tid in seq[1:]:
                    if tid == EOS or tid == PAD:
                        break
                    chars.append(tgt_itos[tid])
                preds.append("".join(chars))
            ok1 = int(preds[0] == gold)
            ok5 = int(gold in preds)
            tot_ok += ok1
            tot_top5 += ok5
            tot_n += 1
            a, b, c = by_src.get(src_tag, (0, 0, 0))
            by_src[src_tag] = (a + ok1, b + ok5, c + 1)

    return (
        tot_ok / max(tot_n, 1),
        tot_top5 / max(tot_n, 1),
        {k: (v[0] / max(v[2], 1), v[1] / max(v[2], 1)) for k, v in sorted(by_src.items())},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/pairs/train.jsonl")
    ap.add_argument("--valid", default="data/pairs/valid.jsonl")
    ap.add_argument("--test", default="data/pairs/test.jsonl")
    ap.add_argument("--extra-train", default="", help="Optional auxiliary Devanagari pairs JSONL (e.g. Hindi Aksharantar NEs)")
    ap.add_argument("--extra-max", type=int, default=0, help="Cap auxiliary pairs (0 = all)")
    ap.add_argument("--extra-tag", default="<", help="Single-char prefix tag for auxiliary pairs when --lang-tag is set")
    ap.add_argument("--lang-tag", action="store_true", help="Prefix Nepali rows with '>' and --extra-train rows with --extra-tag")
    ap.add_argument("--canonicalize", choices=["none", "priority"], default="none",
                    help="Optional conflict resolution: 'priority' keeps AK-Freq > Wikidata > IndicCorp per roman")
    ap.add_argument("--freq-tsv", default="", help="Optional word\\tfreq TSV (from lexicon) to break conflict ties by Nepali corpus frequency")
    ap.add_argument("--filter-ratio", action="store_true", help="Drop extreme length-ratio noise rows (<0.5 or >3.5) from train")
    ap.add_argument("--out", default="data/akshar_neural.bin")
    ap.add_argument("--ckpt", default="data/akshar_neural_best.pt")
    ap.add_argument("--resume", default="", help="Optional checkpoint .pt path to resume training state")
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--enc-layers", type=int, default=3)
    ap.add_argument("--dec-layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--amp", action="store_true", help="Enable FP16 AMP (only faster on Tensor-Core GPUs)")
    ap.add_argument("--bf16", action="store_true", help="Enable BF16 AMP (recommended on L4/A100; no GradScaler needed)")
    ap.add_argument("--eval-beam", action="store_true", help="Run slow uncached Python beam_eval at end")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--ak-freq-upsample", type=int, default=6)
    ap.add_argument("--wikidata-upsample", type=int, default=12)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    t0 = time.time()
    raw_train = load_jsonl(args.train)
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    use_fp16 = bool(args.amp and not use_bf16 and device.type == "cuda")
    use_amp = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if args.filter_ratio:
        before = len(raw_train)
        raw_train = [
            r for r in raw_train
            if 0.5 <= (len(r[0]) / max(len(r[1]), 1)) <= 3.5 and 1 <= len(r[0]) <= 30 and 1 <= len(r[1]) <= 22
        ]
        print(f"Ratio filter: {before:,} -> {len(raw_train):,} Nepali rows")

    if args.canonicalize == "priority":
        freq_map = {}
        if args.freq_tsv and os.path.exists(args.freq_tsv):
            with open(args.freq_tsv, encoding="utf-8") as ff:
                for line in ff:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        freq_map[parts[0]] = int(parts[1])
            print(f"Loaded {len(freq_map):,} word frequencies from {args.freq_tsv}")
        prio = {"AK-Freq": 3, "Wikidata": 2, "AK-Uni": 2, "IndicCorp": 1}
        best_by_rom = {}
        for rom, dev, src_tag in raw_train:
            key = (prio.get(src_tag, 0), freq_map.get(dev, 0))
            cur = best_by_rom.get(rom)
            if cur is None or key > cur[0]:
                best_by_rom[rom] = (key, (rom, dev, src_tag))
        before = len(raw_train)
        raw_train = [v[1] for v in best_by_rom.values()]
        print(f"Canonicalized conflicts: {before:,} -> {len(raw_train):,} unique-roman rows")

    if args.max_train > 0 and args.max_train < len(raw_train):
        # Always retain all curated AK-Freq and Wikidata pairs before sampling IndicCorp.
        keep = [r for r in raw_train if r[2] in ("AK-Freq", "Wikidata")]
        other = [r for r in raw_train if r[2] not in ("AK-Freq", "Wikidata")]
        random.shuffle(other)
        raw_train = keep + other[: max(0, args.max_train - len(keep))]
    valid_rows = load_jsonl(args.valid)
    test_rows = load_jsonl(args.test)

    extra_rows = []
    if args.extra_train:
        extra_rows = load_jsonl(args.extra_train)
        if args.filter_ratio:
            extra_rows = [
                r for r in extra_rows
                if 0.5 <= (len(r[0]) / max(len(r[1]), 1)) <= 3.5 and 1 <= len(r[0]) <= 30 and 1 <= len(r[1]) <= 22
            ]
        # Keep only ASCII romans matching target script vocabulary size cleanly.
        nep_tgt_set = {c for _, dev, _ in raw_train for c in dev}
        extra_rows = [
            (r[0].lower(), r[1], r[2])
            for r in extra_rows
            if r[0].isascii() and r[0].isalpha() and all(c in nep_tgt_set for c in r[1])
        ]
        if args.extra_max > 0 and len(extra_rows) > args.extra_max:
            random.shuffle(extra_rows)
            extra_rows = extra_rows[: args.extra_max]
        print(f"Loaded {len(extra_rows):,} auxiliary rows from {args.extra_train}")

    nep_tag = ">" if args.lang_tag else ""
    ext_tag = args.extra_tag if args.lang_tag else ""
    if args.lang_tag:
        raw_train = [(nep_tag + ro, dv, st) for ro, dv, st in raw_train]
        valid_rows = [(nep_tag + ro, dv, st) for ro, dv, st in valid_rows]
        test_rows = [(nep_tag + ro, dv, st) for ro, dv, st in test_rows]
        extra_rows = [(ext_tag + ro, dv, st) for ro, dv, st in extra_rows]

    src_set = sorted({c for rom, _, _ in raw_train for c in rom} | {c for rom, _, _ in extra_rows for c in rom})
    tgt_set = sorted({c for _, dev, _ in raw_train for c in dev})
    src_chars = src_set  # real chars start at index 3
    tgt_chars = tgt_set
    src_stoi = {c: i + 3 for i, c in enumerate(src_chars)}
    tgt_stoi = {c: i + 3 for i, c in enumerate(tgt_chars)}
    tgt_itos = {i + 3: c for i, c in enumerate(tgt_chars)}

    max_src = 36
    max_tgt = 28

    # Encode training pairs with source-aware upsampling (valid/test NEVER touched)
    train_pairs = []
    for rom, dev, src_tag in raw_train:
        if not rom or not dev or len(rom) >= max_src or len(dev) >= max_tgt - 1:
            continue
        s = bytes([src_stoi[c] for c in rom] + [EOS])
        t = bytes([BOS] + [tgt_stoi[c] for c in dev] + [EOS])
        rep = 1
        if src_tag == "AK-Freq":
            rep = args.ak_freq_upsample
        elif src_tag == "Wikidata":
            rep = args.wikidata_upsample
        for _ in range(rep):
            train_pairs.append((s, t))
    for rom, dev, _ in extra_rows:
        if not rom or not dev or len(rom) >= max_src or len(dev) >= max_tgt - 1:
            continue
        s = bytes([src_stoi[c] for c in rom] + [EOS])
        t = bytes([BOS] + [tgt_stoi[c] for c in dev] + [EOS])
        train_pairs.append((s, t))

    print(
        f"Loaded {len(raw_train)} raw -> {len(train_pairs)} upsampled train pairs, "
        f"{len(valid_rows)} valid, {len(test_rows)} test in {time.time() - t0:.1f}s "
        f"(src_vocab={len(src_chars)+3}, tgt_vocab={len(tgt_chars)+3})"
    )

    model = CharTransformer(
        src_vocab=len(src_chars) + 3,
        tgt_vocab=len(tgt_chars) + 3,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        max_src=max_src,
        max_tgt=max_tgt,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} (~{n_params / 1e6:.2f} MB int8)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_pairs) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = min(1000, total_steps // 10)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    best_valid = -1.0
    step = 0
    start_epoch = 1
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if "opt" in ckpt:
                opt.load_state_dict(ckpt["opt"])
            start_epoch = ckpt.get("epoch", 0) + 1
            step = ckpt.get("step", 0)
            best_valid = ckpt.get("best_valid", -1.0)
            print(f"Resumed full state from {args.resume} at epoch {start_epoch} (best_valid={100*best_valid:.2f}%)")
        else:
            model.load_state_dict(ckpt)
            print(f"Loaded model weights from {args.resume}")

    # Reusable batch packing buffers (avoids allocating 3 numpy arrays per step).
    src_buf = np.zeros((args.batch_size, max_src), dtype=np.int64)
    tin_buf = np.zeros((args.batch_size, max_tgt), dtype=np.int64)
    tout_buf = np.zeros((args.batch_size, max_tgt), dtype=np.int64)
    pin = device.type == "cuda"

    for epoch in range(start_epoch, args.epochs + 1):
        et0 = time.time()
        model.train()
        # Length-bucketed shuffling: huge padding reduction & GPU speedup
        random.shuffle(train_pairs)
        bucket = 4096
        batches = []
        for i in range(0, len(train_pairs), bucket):
            chunk = train_pairs[i : i + bucket]
            chunk.sort(key=lambda x: (len(x[0]), len(x[1])))
            for j in range(0, len(chunk), args.batch_size):
                batches.append(chunk[j : j + args.batch_size])
        random.shuffle(batches)

        loss_sum = 0.0
        for b_idx, batch in enumerate(batches, 1):
            lr = lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = lr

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

            src_t = torch.from_numpy(src_np)
            tin_t = torch.from_numpy(tin_np)
            tout_t = torch.from_numpy(tout_np)
            if pin:
                src_t = src_t.pin_memory()
                tin_t = tin_t.pin_memory()
                tout_t = tout_t.pin_memory()
            src = src_t.to(device, non_blocking=pin)
            tin = tin_t.to(device, non_blocking=pin)
            tout = tout_t.to(device, non_blocking=pin)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(src, tin)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    tout.reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=args.label_smoothing,
                )
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            loss_sum += loss.item()
            step += 1
            if b_idx % 500 == 0:
                print(
                    f"  ep {epoch} step {b_idx}/{len(batches)} ({time.time()-et0:5.1f}s) "
                    f"loss={loss_sum/b_idx:.4f} lr={lr:.5f}",
                    flush=True,
                )

        avg_loss = loss_sum / max(len(batches), 1)
        val_acc, val_src = greedy_eval(
            model, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device
        )
        src_str = " ".join(f"{k}:{100*v:.2f}%" for k, v in val_src.items())
        mark = ""
        if val_acc > best_valid:
            best_valid = val_acc
            torch.save(model.state_dict(), args.ckpt)
            export_int8(model, src_chars, tgt_chars, args.out)
            mark = " <- BEST"
        # Save resumable snapshot alongside best weights for Colab disconnect safety.
        resume_path = args.ckpt.replace(".pt", ".last.pt") if args.ckpt.endswith(".pt") else args.ckpt + ".last.pt"
        torch.save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "step": step, "best_valid": best_valid},
            resume_path,
        )
        print(
            f"Epoch {epoch:2d}/{args.epochs} ({time.time()-et0:5.1f}s) "
            f"loss={avg_loss:.4f} valid_greedy={100*val_acc:.2f}% [{src_str}]{mark}",
            flush=True,
        )

    # Final honest evaluation of BEST checkpoint on valid and held-out test (fast greedy in Python;
    # exact INT8 KV-cached beam search runs in Rust via `eval_langs`!).
    if args.eval_beam:
        print("\n=== Loading Best Checkpoint for Final Beam Evaluation ===")
        model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
        v1, v5, vsrc = beam_eval(model, valid_rows, src_stoi, tgt_itos, max_src, max_tgt, device, beam=8)
        print(f"VALID (beam=8): pooled top1={100*v1:.2f}% top8={100*v5:.2f}% | " +
              " ".join(f"{k}:{100*a:.2f}%/{100*b:.2f}%" for k, (a, b) in vsrc.items()))
        t1, t8, tsrc = beam_eval(model, test_rows, src_stoi, tgt_itos, max_src, max_tgt, device, beam=8)
        print(f"TEST  (beam=8): pooled top1={100*t1:.2f}% top8={100*t8:.2f}% | " +
              " ".join(f"{k}:{100*a:.2f}%/{100*b:.2f}%" for k, (a, b) in tsrc.items()))
    else:
        print("\n=== Final Greedy Evaluation of Best Checkpoint ===")
        model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
        t1, tsrc = greedy_eval(model, test_rows, src_stoi, tgt_itos, max_src, max_tgt, device)
        print(f"TEST (greedy): pooled top1={100*t1:.2f}% | " +
              " ".join(f"{k}:{100*v:.2f}%" for k, v in tsrc.items()))


if __name__ == "__main__":
    main()
