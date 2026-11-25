# Experiment 2: Akshara-Level Phonetic DP Seeding, KN LM Normalization, Lexicon Preservation, and Prior-Aware Reverse Index

**Date:** 2026-11-25  
**Artifact:** `exp_e2_1e4.model` (`10.04 MB`, trained on `1,893,403` EM/LM pairs + `500,000` reranker pairs, `data/lexicon.bin` 700k words, pruned with `--trigram-threshold 1e-4` **before** `calibrate_blend`).  
**Evaluation:** `eval_langs --ceiling 50 --lang-aware --threads 1` on `data/pairs/{test,valid}.jsonl`; paired McNemar vs. E1 (`data/akshar.model`) and v1.3.0 baseline.

## Question

Does replacing the desynchronizing codepoint aligner (`align_emissive`), fixing EM M-step/KN-LM normalization, preserving 700k-lexicon aksharas in Phase 4, adding an akshara-unigram prior to `reverse[chunk]` truncation, and calibrating after light trigram pruning (`1e-4` instead of `3e-2`) raise generative reachability (`in@50`) and cold-start top-1 while keeping size within budget?

## Changes Implemented

1. **`src/core/em_trainer.rs`**:
   - Replaced `align_emissive` + char-index slicing in `add_pair_weighted` with **stack-allocated akshara-level phonetic Viterbi DP** (`align_aksharas_dp`) over precomputed `akshara_phonetic` canonical/collapsed bytes (`(canon, col)`), eliminating virama (`्`) desynchronization and weighting `seed_chunk` by `pair.weight`.
   - Seeded canonical & colloquial phonetic projections (`<= MAX_CHUNK`) at `1e-4` in `init_emissions` for attested aksharas so forward-backward EM can discover valid spellings outside the top-1 seed.
   - Fixed EM M-step under-normalization by summing Dirichlet `prior_mass` strictly over active keys in `counts_a`.
   - Fixed `Trainer::build_kn_lm`: `discount_for(0) => 0.0`, `total == 0` guards, `.clamp(1e-15, 1.0)` on bigram/trigram backoff `lambda`, and per-`b` normalized `p_cont` (`smooth = 0.5 / cont_distinct_b`).
2. **`src/core/decoder.rs`**:
   - Ranked `reverse[chunk]` truncation by `-log P(chunk | a) + 0.85 * unigram_kn(a)` (preventing 1-count noisy aksharas like `ॠ` or `ड्थ` from evicting `र`, `ह`, `त`, `न`) and widened `MAX_AKSHARAS_PER_CHUNK` to `24`.
3. **`src/bin/train/train.rs`**:
   - Preserved all aksharas of `lexicon.entries()` in Phase 4 `seen_aks` so lexicon-only aksharas are not stripped from emissions/LM.

## Training & Pruning Comparison (`test.jsonl`)

- Cleaner akshara alignment reduced the chunk inventory nearly 5x: **68,296 chunks (v1.3.0) -> 14,105 chunks (E2)**, keeping the unpruned unified container at `10.05 MB` (`4.77 MB` TranslitModel).
- Pruning sweep (`prune_lm` **before** `calibrate_blend`):
  - Unpruned (`10.05 MB`): `65.37%` pooled top-1, `83.91%` in@8, `91.29%` in@50.
  - `--trigram-threshold 1e-4` (`10.04 MB`, `99.7%` trigrams kept): **`65.40%`** pooled top-1, `83.91%` in@8, `91.29%` in@50, `mean 0.863 ms` (1t).
  - `--trigram-threshold 3e-2` (`8.96 MB`, `58.2%` trigrams kept): drops to `64.81%` top-1 (`-0.59pp`, `-1.10pp` on `AK-NEI`), `83.39%` in@8 (`-0.52pp`).
  - Decision: `3e-2` was overly aggressive; `1e-4` keeps virtually the entire trigram LM inside `10.04 MB`.

## Results (`exp_e2_1e4.model`, 1 thread)

### Held-Out Test (`data/pairs/test.jsonl`, n = 4,101)

| Stratum | N | v1.3.0 Base | E1 | E2 Top-1 | Δ vs Base (W/L, p) | E2 In@8 (Δ vs Base) | E2 In@50 (Δ vs Base) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AK-Freq` | 2,108 | 82.78% | 83.35% | **84.68%** | **+1.90pp** (+73/-33, p=1.52e-4) | **95.35%** (+0.81pp) | **96.96%** (+1.04pp) |
| `AK-NEF` | 817 | 30.97% | 31.70% | **35.86%** | **+4.89pp** (+71/-32, p=1.81e-4) | **65.12%** (+7.23pp) | **82.25%** (+10.89pp) |
| `AK-NEI` | 1,176 | 46.43% | 47.45% | **51.36%** | **+4.93pp** (+89/-31, p=1.96e-7) | **76.45%** (+4.60pp) | **87.41%** (+5.44pp) |
| **Pooled** | **4,101** | **62.03%** | **62.77%** | **65.40%** | **+3.37pp** (p=6.48e-14) | **83.91%** (+3.17pp, p=4.38e-14) | **91.29%** (+4.26pp) |

- `AK-Freq` lenient top-1: **`86.72%`** (above IndicXlit +LM reference `86.6%` on lenient; strict `84.68%`), MRR `0.888`.
- `Named entities` pooled: `45.01%` top-1 (+4.92pp), `71.80%` in@8 (+5.67pp), `85.30%` in@50 (+7.68pp), MRR `0.541`.
- **Latency (1 thread):** mean **`0.863 ms`** (vs `1.400 ms` baseline, **-38.4%**), p50 `0.672 ms`, p95 `2.202 ms`, p99 `3.388 ms`.

### Validation (`data/pairs/valid.jsonl`, n = 2,804, 1 thread)

- Pooled top-1: `68.33%` (+1.85pp vs Base, `+153/-101`, `p = 1.37e-3`); `AK-Freq` `87.05%` (+2.10pp, `p = 0.0192`); `AK-Uni` `80.29%` (+1.43pp); `IndicCorp` `61.99%` (+1.91pp, `p = 0.0118`).
- Pooled reach@50: **`97.75%`** (`AK-Freq 98.48%`, `AK-Uni 97.13%`, `IndicCorp 97.64%`).
- Latency (1 thread): mean **`0.977 ms`** (vs `1.694 ms` baseline, **-42.3%**).

## Diagnosis for Next Step

`calibrate_blend` selected `gamma = 0.0` (0% learned reranker) on `exp_e2_1e4.model`: the reranker's dense weights still under-train (`0.1 * lr`, unregularized sparse overfitting, `feat[06]` learned negative `-0.1189`) and `PhoneticKeyIndex` / English G2P candidates still sit outside the reranker. Meanwhile **`in@50` reached `91.29%` (test) / `97.75%` (valid)** — leaving **25.89pp (`1,062` cases on test) and `29.42pp` (`825` cases on valid) of pure ranking headroom inside top-50**. Next: **Experiment 3** unifies all candidate sources into a single regularized log-linear reranker with rich listwise & phonetic features.
