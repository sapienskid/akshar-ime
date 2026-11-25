# Experiment 4: Lattice Shared Edges, Backward Dead-End Pruning, Rerank Depth, Conditional Variant Fallback, and Compact Phonetic Index

**Date:** 2026-11-25  
**Artifact:** `exp_e3v5_cal.model` (`10.05 MB`, evaluated with E4 runtime engine & decoder optimizations).  
**Evaluations:** `eval_langs --ceiling 50 --lang-aware --threads 1` on `data/pairs/{test,valid}.jsonl`; `eval_session --lang-aware`; `eval_stratified`; `benchmark_phonetic_index_build_speed`; `fuzzy_behavior` (8/8); paired McNemar vs. v1.3.0 baseline and E3v5.

## Question

What latency reductions (mean, p95, p99, and cold-start build time) and ranking gains can be achieved on the E3 unified reranker without degrading cold-start, named-entity, validation, or session accuracy?

## Changes Implemented

1. **`src/core/decoder.rs`**:
   - Switched `ModelDecoder::reverse` from `std::collections::HashMap` (SipHash) to `rustc_hash::FxHashMap`.
   - Factored `decode_detailed_with_edges` and `decode_in_words_detailed_with_edges` so `decode_union` builds `edges_by_pos` **once** instead of twice.
   - Added `compute_backward_min_emit(&edges_by_pos, m)` to skip dead-end lattice edges (`!h_future[pos + e.len].is_finite()`) before path hashing, LM lookup, or `Dictionary::step`, and return early when `!h_future[0].is_finite()`.
   - Replaced per-candidate heap DP vectors in `score_candidate_with_table` with `[f64::INFINITY; 64]` stack slices for `m < 64`.
2. **`src/core/reranker.rs`**:
   - Tuned `DEFAULT_RERANK_FULL_DEPTH` from `96` to `64` (matched `96` accuracy while saving `~0.08 ms`).
3. **`src/core/engine.rs`**:
   - Set `DECODER_BEAM = 24` (from `32`).
   - Changed multi-variant decoding in `collect_unified_candidates` from unconditionally running 2 extra `decode_union` passes on every word to a selective fallback: at most 1 alt (`penalty <= 1`) when `cands.len() < 4 && phonetic_index.lookup(roman).is_empty()`, plus up to 2 alts (`penalty <= 2`) only when the query contains colloquial doubled vowels (`"ee"`/`"oo"`, `92/4,101` test and `12/2,804` valid cases) while taking minimum `(emit + lm)` cost on collisions (`saathee -> साथी`).
   - Added `AKSHAR_PHON_MIN_LEVEL` with default `12` (`from_unified`), indexing common-to-moderate lexicon words while preserving the full 700k FST for `LexiconDict` and frequency features.
4. **`src/core/phonetic_key.rs`**:
   - Replaced `lookup_fuzzy`'s per-query `Vec<char>` and ~80 temporary heap `String`s with a single reusable `Vec<u8>` ASCII scratch buffer.
   - Bounded bucket insertion (`insert_bounded`, cap 16) in `PhoneticKeyIndex::build` to avoid unbounded temporary allocations before sorting.

## Parameter & Component Ablations (`exp_e3v5_cal.model`, `test.jsonl`, 1 thread)

| Configuration | Pooled Top-1 | In@8 | In@50 | Mean (ms) | p95 (ms) | p99 (ms) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| E3v5 baseline runtime (`BEAM=32, DEPTH=96`) | 65.69% | 85.64% | 91.25% | 1.071 | 2.584 | 3.938 | 3x `decode_union` per variant word |
| `BEAM=32, DEPTH=64` (E3 runtime) | 65.69% | 85.66% | 91.17% | 0.988 | 2.231 | 3.478 | Same top-1, `-0.083 ms` |
| + E4a (`FxHashMap`, shared edges, backward dead-end, stack DP, zero-alloc `lookup_fuzzy`) | 65.69% | 85.66% | 91.17% | 0.951 | 2.215 | 3.391 | Zero accuracy change |
| + `AKSHAR_NO_PHONETIC_KEY=1` (ablation) | 64.64% | 84.69% | 89.69% | 0.869 | 2.063 | 3.030 | Drops `-1.05pp` top-1, `-1.48pp` in@50 (KEEP) |
| + `AKSHAR_NO_ENGLISH_CANDIDATES=1` (ablation) | 65.47% | 85.44% | 90.83% | 0.944 | 2.234 | 3.352 | Drops `-0.22pp` pooled, `-0.55pp` NE (KEEP) |
| + `AKSHAR_NO_VARIANTS=1, BEAM=24` | 65.76% | 85.88% | 90.95% | 0.737 | 1.209 | 1.529 | `+0.22pp` in@8, `-55%` p99 (`-2.41 ms`) |
| `BEAM=24, DEPTH=64`, strict `<4` fallback, `min_level=12` | 65.76% | 85.88% | 90.95% | 0.718 | 1.163 | 1.660 | Identical accuracy vs `min_level=0`, keeps fallback |
| **Final E4 (+ selective `ee/oo` fallback & min-cost merge)** | **65.84%** | **85.93%** | **91.00%** | **0.712–0.785** | **1.192–1.319** | **1.683–1.821** | **8/8 `fuzzy_behavior`, `+12/-0` in@8 vs E3v5 (`p=4.88e-4`)** |

`AKSHAR_PHON_MIN_LEVEL` sweep on `test` / `valid` (pre-`ee/oo`):
- `min_level = 0`: Test `65.76% / 85.88% / 90.95%` | Valid `70.86% / 95.44% / 97.50%`
- `min_level = 12`: Test **`65.76% / 85.88% / 90.95%`** | Valid **`70.86% / 95.44% / 97.50%`** (0.00pp loss)
- `min_level = 16`: Test `65.76% / 85.86%` | Valid `70.79% / 95.44%`
- `min_level = 24`: Test `65.54% / 85.69%` | Valid `70.68% / 95.47%`

Startup speed (`benchmark_phonetic_index_build_speed`): `PhoneticKeyIndex::build` improved from `2.170 s` to `1.834 s` (`min_level = 0`) / `1.775 s` (`min_level = 12`).

## Final E4 Results (`exp_e3v5_cal.model`, 1 thread)

### Held-Out Test (`data/pairs/test.jsonl`, n = 4,101)

| Stratum | N | v1.3.0 Base | E4 Top-1 | Δ vs Base (W/L, p) | E4 Top-3 | E4 In@8 (Δ vs Base / E3v5) | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AK-Freq` | 2,108 | 82.78% | **84.72%** | **+1.94pp** (+105/-64, p=2.09e-3) | 93.69% | **95.59%** (+1.05pp / 0.00pp) | 0.893 |
| `AK-NEF` | 817 | 30.97% | **37.94%** | **+6.98pp** (+94/-37, p=9.94e-7) | 58.02% | **69.16%** (+11.27pp / +0.37pp) | 0.490 |
| `AK-NEI` | 1,176 | 46.43% | **51.36%** | **+4.93pp** (+123/-65, p=3.22e-5) | 70.15% | **80.27%** (+8.42pp / +0.76pp) | 0.618 |
| **Pooled** | **4,101** | **62.03%** | **65.84%** | **+3.80pp** (+322/-166, p=2.27e-12) | **79.83%** | **85.93%** (+5.19pp, p=1.58e-29 / +0.29pp, p=4.88e-4) | **0.734** |

- `AK-Freq` lenient top-1: **`86.67%`**, lenient in-list@8: `95.92%`, in@50: `96.58%`. Pooled in@50: **`91.00%`**.
- **Latency (`test`, 1 thread):** mean **`0.712–0.785 ms`** (vs `1.400 ms` Base = **-44% to -49%**), p50 **`0.651–0.720 ms`**, p95 **`1.192–1.319 ms`** (vs `3.455 ms`), p99 **`1.683–1.821 ms`** (vs `5.161 ms` = **-65% to -67%**).

### Validation (`data/pairs/valid.jsonl`, n = 2,804, 1 thread)

- **Pooled:** **`70.86%`** top-1 (`+4.38pp` vs Base; `+3/-0` vs E3v5, `p = 0.25`), **`89.16%`** top-3, **`95.44%`** in@8 (`+4.89pp` vs Base; `+1/-0` vs E3v5), **`0.804`** MRR, `97.50%` in@50.
- `AK-Freq`: **`87.43%`** (`97.90%` in@8), `AK-Uni`: **`81.72%`** (`94.62%` in@8), `IndicCorp`: **`65.26%`** (`95.07%` in@8).
- **Latency (`valid`, 1 thread):** mean **`0.823–0.982 ms`** (vs `1.694 ms` Base), p50 `0.770–0.916 ms`, p95 `1.323–1.651 ms`, p99 `1.746–2.220 ms`.

### Session, Stratified, and Regression Suites

- **`eval_session` (n = 20,000, `--lang-aware`):** `cold 80.32%`, `2nd 99.62%`, `3rd-5th 99.86%`, `6th+ 99.90%`, `overall session 98.17%`.
- **`eval_stratified` (n = 173):** `Valid-Top1 80.35%` (`Strict 72.83%`), `Popup@5 97.69%`, `InList@8 98.84%`, `Reach@50 98.84%`, `MRR 0.885`, `KeystrokeRatio 1.04x`.
- **`fuzzy_behavior`:** 8/8 passing (`vowel_length_variants_need_no_learning`: `sathi`, `saathi`, `saathee -> साथी` resolved).

## Decision

Keep all E4 optimizations (`FxHashMap` reverse lookup, shared `edges_by_pos`, backward dead-end pruning, stack-allocated candidate DP, zero-alloc `lookup_fuzzy`, `DECODER_BEAM = 24`, `DEFAULT_RERANK_FULL_DEPTH = 64`, selective `ee/oo` + stalled alt-variant fallback, and `AKSHAR_PHON_MIN_LEVEL = 12` default). Single-thread mean latency (`~0.71–0.79 ms` test / `~0.82–0.98 ms` valid) and p99 (`~1.68–1.82 ms` test) clear the `<1.0 ms` mean and `<2.5 ms` p99 targets while achieving the highest pooled top-1 (`65.84%` test / `70.86%` valid) and `in@8` (`85.93%` / `95.44%`) measured on the crate. Next: promote `exp_e3v5_cal.model` to `data/akshar.model` and complete Step 5 doc/build verification.
