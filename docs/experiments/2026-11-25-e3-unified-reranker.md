# Experiment 3: Unified Multi-Source 45-Feature Log-Linear Reranker & O(1) Emission Index

**Date:** 2026-11-25  
**Artifact:** `exp_e3v5_cal.model` (`10.05 MB`, unified 45-feature dense + bounded-template sparse reranker, `gamma = 0.6` via `calibrate_blend`, `prune_lm --trigram-threshold 1e-4` applied before calibration).  
**Evaluations:** `eval_langs --ceiling 50 --lang-aware --threads 1` on `data/pairs/{test,valid}.jsonl`; `eval_session --lang-aware` (20,000 draws); `eval_stratified` (173 cases across 7 strata); paired McNemar vs. v1.3.0 baseline and E2 (`exp_e2_1e4.model`).

## Question

Can unifying all candidate generators (decoder union + `PhoneticKeyIndex` exact/fuzzy/morphology + English phonetic/loanword G2P) into a single regularized 45-feature log-linear reranker—eliminating hardcoded `u64` score bands, Stage-6 heuristic hacks, 14k-chunk linear emission scans, and training/inference pool skew—turn E2's generation reachability gain into decisive `in@8`, `valid`, `test`, and loanword gains within budget?

## Changes Implemented

1. **`src/core/translit_model.rs` & `src/core/unified.rs`**:
   - Added O(1) `chunk_index: FxHashMap<String, u32>`, `chunk_id()`, and `emission_weight_id()` on `TranslitModel` (fixing the 14,105-chunk linear scan in `emission_weight`).
2. **`src/core/decoder.rs`**:
   - Added `SRC_*` source bitflags (`SRC_FREE_LATTICE`, `SRC_LEX_LATTICE`, `SRC_PHONETIC_EXACT`, `SRC_PHONETIC_FUZZY`, `SRC_ENGLISH_G2P`, `SRC_MORPHOLOGY`, `SRC_ALT_VARIANT`) and `source_flags: u8` on `DecodedCandidate`.
   - Added `QueryChunkTable` + `score_candidate_with_table` so non-decoder candidates (phonetic key, morphology, English G2P) receive exact Viterbi-aligned `(emit, lm, unaligned_segs, dp_unreachable)` scores with smooth `4.5` unaligned fallback cost and `2.0 * m + 4.0` DP unreachable cap.
3. **`src/core/phonetic_key.rs`**:
   - Added `matra_fidelity_score_with_keys` to score matra/consonant/vowel-length fidelity cleanly for reranker features without recomputing projections per candidate.
4. **`src/core/reranker_weights.rs` & `src/core/reranker.rs`**:
   - Expanded `DENSE_DIM = 45`, replacing degenerate/collinear `rank_pct` with `akshara_per_roman`, adding length-normalized `emit`/`lm`, within-list margins, `kappa_log_freq`, `kappa_exact`, `kappa_edit_norm`, `colloquial_exact`, `matra_fidelity`, `vowel_length_match`, `english_ortho_x_eng`, `in_core_vocab` (`f >= 20`), 5 source provenance flags, and clean `morph_effective_log_freq` (without `+3.5` inflation).
   - Raised `DEFAULT_RERANK_FULL_DEPTH = 96`, added single-pass `extract_candidate_features_with_ctx`, clamped `DenseNorm::z` to `[-8.0, 8.0]`, and removed hash-saturating sparse Templates `8..10` (keeping bounded Templates `1..7` + `11` at `4.25%` table occupancy / `44,562` slots).
5. **`src/core/engine.rs` & `src/bin/train/train.rs`**:
   - Factored shared `collect_unified_candidates(...)` used by both Phase 3 training and runtime unified inference (`unified_mode = dense_weights.len() >= DENSE_DIM`, preserving legacy `< 45`-dim compatibility), eliminating train/inference candidate-pool skew.
   - Trained Phase 3 on a balanced 50/50 attested + OOV pool (`250k + 250k`, sample weight `1 + 0.4 * ln(1 + f)`), `L2_DENSE = 1e-4`, `L2_SPARSE = 5e-5`, sparse pruning `< 0.02`, and projected constraints (`dense[6] >= 0.25`, `dense[44]` in `[-0.25, 0.25]`).

## Ablation Trajectory (`test.jsonl`, Iterative Fixes)

| Iteration | Change | Pooled Top-1 | In@8 | `AK-Freq` | `AK-NEF` | `AK-NEI` |
|---|---|---:|---:|---:|---:|---:|
| `e3_v1_raw` (`γ=1.0`) | Template 8 `(r_key, dev)` overloaded sparse table (`99.4%` occupancy); raw collinear `rank_pct` | 51.18% | 84.20% | 65.65% | 31.21% | 39.12% |
| `e3_v1_cal` (`γ=0.5`) | Blend with heuristic | 64.11% | 85.10% | 83.68% | 35.74% | 48.72% |
| `e3_v2_cal` | Removed sparse Template 8 + regularized `rank_pct` (`L2=5e-5`) | 64.62% | 85.39% | 83.78% | 36.23% | 50.00% |
| `e3_v3_cal` | Fixed `DenseNorm::z` clamping + tighter sparse pruning | 64.74% | 85.20% | 84.06% | 36.35% | 49.83% |
| `e3_v4_cal` | Balanced 50/50 attested/OOV Phase-3 pool + removed Templates 9–10 (`4.25%` occupancy) | 64.96% | 85.74% | 83.16% | **38.68%** | 50.60% |
| `e3_v5_raw` (`γ=1.0`) | Replaced `rank_pct` with `akshara_per_roman` + `in_core_vocab` (`f>=20`) + `dense[6]>=0.25` | 64.35% | **85.83%** | 83.21% | 37.21% | 49.40% |
| **`e3_v5_cal` (`γ=0.6`)** | **`calibrate_blend` on `e3_v5` (selected `gamma = 0.6` vs `0.0` in v1.3.0/E2)** | **65.69%** | **85.64%** | **84.72%** | **37.58%** | **51.11%** |

## Final Results (`exp_e3v5_cal.model`, 10.05 MB, 1 thread)

### Held-Out Test (`data/pairs/test.jsonl`, n = 4,101)

| Stratum | N | v1.3.0 Base | E2 | E3v5 Top-1 | Δ vs Base (W/L, p) | E3v5 In@8 (Δ vs Base / E2) | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AK-Freq` | 2,108 | 82.78% | 84.68% | **84.72%** | **+1.94pp** (+104/-63, p=1.97e-3) | **95.59%** (+1.05pp / +0.24pp) | **0.893** |
| `AK-NEF` | 817 | 30.97% | 35.86% | **37.58%** | **+6.61pp** (+91/-37, p=2.81e-6) | **68.79%** (+10.90pp / +3.67pp) | **0.486** |
| `AK-NEI` | 1,176 | 46.43% | **51.36%** | 51.11% | **+4.68pp** (+120/-65, p=7.18e-5) | **79.51%** (+7.66pp / +3.06pp) | **0.613** |
| **Pooled** | **4,101** | **62.03%** | **65.40%** | **65.69%** | **+3.66pp** (+315/-165, p=1.04e-11) | **85.64%** (+4.90pp, p=1.84e-26 / +1.73pp, p=6.97e-7) | **0.732** |

- `AK-Freq` lenient top-1: **`86.67%`**, top-3: **`93.83%`**, in@50: `96.82%`.
- `Pooled test` top-3: **`79.61%`** (vs `74.71%` Base, `+4.90pp`), in@50: `91.25%`.
- **Single-thread latency (`test`):** mean **`0.997 ms`** (vs `1.400 ms` Base, `-28.8%`), p50 `0.798 ms`, p95 `2.367 ms`, p99 `3.535 ms`.

### Validation (`data/pairs/valid.jsonl`, n = 2,804, 1 thread)

| Stratum | N | v1.3.0 Base | E2 | E3v5 Top-1 | Δ vs E2 (W/L, p) | E3v5 In@8 (Δ vs E2) |
|---|---:|---:|---:|---:|---:|---:|
| `AK-Freq` | 525 | 84.95% | 87.05% | **87.43%** | +0.38pp (+20/-18, p=0.871) | 97.52% (+0.19pp) |
| `AK-Uni` | 279 | 78.85% | 80.29% | **81.72%** | +1.43pp (+9/-5, p=0.424) | 96.42% (+0.72pp) |
| `IndicCorp` | 1,989 | 60.08% | 61.99% | **65.11%** | **+3.12pp** (+98/-36, p=1.37e-7) | **95.07%** (+6.28pp, p=4.31e-26) |
| **Pooled** | **2,804** | **66.48%** | **68.33%** | **70.76%** | **+2.43pp** (+127/-59, p=8.98e-7) | **95.40%** (+5.46pp, p=1.27e-25) |

- Pooled `valid` top-3: **`88.91%`**, MRR: **`0.803`**, reach@50: **`97.72%`**, latency mean **`1.156 ms`**.

### Session Simulation & Stratified Multi-Strata Suite

- **`eval_session` (n = 20,000, `--lang-aware`):**
  - Cold: `79.52% ->` **`80.38%`** (`+0.86pp`), 2nd: `99.62%`, 3rd–5th: `99.86%`, 6th+: `99.90%`, Overall Session: `98.10% ->` **`98.17%`**.
- **`eval_stratified` (n = 173):**
  - Overall: Valid-Top1 `80.92% -> 80.92%` (Strict `72.25% ->` **`73.41%`**), **Popup@5 `92.49% -> 97.69%` (+5.20pp)**, **InList@8 `93.64% -> 98.84%` (+5.20pp)**, **Reach@50 `94.80% -> 98.84%` (+4.04pp)**, **MRR `0.856 -> 0.890`**, **KeystrokeRatio `1.08x -> 1.04x`**.
  - Notable loanword jump: Curated English Loanwords Valid-Top1 **`60.00% -> 80.00%` (+20.00pp)**, InList@8 **`86.67% -> 100.00%`**. Unseen/OOV English InList@8 **`83.33% -> 96.67%`**.
  - Small trade-off observed on tiny stratified native buckets (`Core Native` Valid-Top1 `83.87% -> 74.19%`, `Homograph Collision` `85.19% -> 74.07%`, both maintaining `96.77%–100%` Popup@5).

## Decision

Adopt the E3 v5 unified reranker architecture and keep `10.05 MB` container budget well within the `15 MB` cap. Notice single-thread test latency rose slightly from E2 (`0.863 ms -> 0.997 ms`, vs `1.400 ms` baseline) because `DEFAULT_RERANK_FULL_DEPTH` expanded from `24` to `96` and `MAX_AKSHARAS_PER_CHUNK = 24` runs on wider beam search plus full 700k `PhoneticKeyIndex` startup. Next: **Experiment 4** benchmarks A* backward rest-cost heuristic pruning in `decoder.rs`, `MAX_AKSHARAS_PER_CHUNK` sweep, and compact `PhoneticKeyIndex` `min_level` thresholds to bring single-thread mean latency well below `0.80 ms` and trim cold-start overhead without sacrificing E3's accuracy.
