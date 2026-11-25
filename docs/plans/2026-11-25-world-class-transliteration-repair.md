# World-Class Transliteration Repair & Experiment Roadmap

**Date:** 2026-11-25  
**Scope:** Nepali-only transliteration (`AGENTS.md`), zero neural runtime inference, artifact budget `<= 15 MB` (`~10–13 MB` target), single-thread query latency `< 1.0 ms` mean and `< 2.5 ms` p99, `wasm32-unknown-unknown` compatible.

## 0. Baseline Audit Summary (`v1.3.0`, `data/akshar.model`, 9.61 MB)

Measured via `eval_langs --dataset data/pairs/{test,valid}.jsonl --ceiling 50 --lang-aware --threads 1`:

| Split / Stratum | N | Top-1 | Top-3 | In-List@8 | MRR | Reach@50 | Rank Gap (2–50) | Gen Gap (>50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test` `AK-Freq` | 2,108 | 82.78% | 91.84% | 94.54% | 0.875 | 95.92% | 277 (13.14%) | 86 (4.08%) |
| `test` `AK-NEF` | 817 | 30.97% | 47.98% | 57.89% | 0.405 | 71.36% | 330 (40.39%) | 234 (28.64%) |
| `test` `AK-NEI` | 1,176 | 46.43% | 62.59% | 71.85% | 0.554 | 81.97% | 418 (35.54%) | 212 (18.03%) |
| `test` **Pooled** | **4,101** | **62.03%** | **74.71%** | **80.74%** | **0.689** | **87.03%** | **1,025 (25.00%)** | **532 (12.97%)** |
| `valid` **Pooled** | **2,804** | **66.48%** | **83.17%** | **90.55%** | **0.755** | **95.01%** | **799 (28.50%)** | **140 (4.99%)** |

- **Latency (single-thread `eval_langs`):** `test` mean `1.400 ms` (p50 `1.102`, p95 `3.455`, p99 `5.161`); `valid` mean `1.694 ms` (p50 `1.299`, p95 `4.288`, p99 `5.895`).
- **Key observation:** 1,025 / 4,101 (`25.00%`) of test queries already contain the exact gold Devanagari word in candidates 2–50, while `PhoneticKeyIndex` and English G2P sit in hardcoded `u64` score bands (`350k–665k`) below decoder candidates (`800k`) and never reach the learned reranker.

## 1. Root Faults Identified (Code + Architecture + Docs)

1. **Seeding Aligner & Frozen EM (`alignment.rs`, `em_trainer.rs`):** `align_emissive` drops `Op::InsDev`, desynchronizing akshara slicing on halanta/conjuncts; uniform DP costs bias merges leftward; `e_step_chunk` freezes emission support to broken `seed_counts`; `build_kn_lm` has unnormalized `p_cont` (`sum > 1`) and `lambda == 0` / `±inf` traps; M-step under-normalizes partial Dirichlet prior mass.
2. **Unprioritized Reverse Index & Phase-4 Pruning (`decoder.rs`, `train.rs`):** `reverse[chunk]` truncates at 16 sorted purely by `-log P(chunk | a)`, allowing 1-count noisy aksharas to evict `त/ट/न/इ/ई/अ/आ`; Phase 4 leaves `vocab_freq` empty when `lexicon.is_some()` and wipes lexicon-only aksharas.
3. **Fractured Score Bands & Stage 6 Tie-Breaker Corruption (`engine.rs`):** `PhoneticKeyIndex` and English G2P never go through `rerank_with_norm`; Stage 6 drops negative penalties (`if bonus > 0`), stacks `+360k` boosts above `DEFAULT_USER_TRIE_BASE = 900k`, and enforces broken hardcoded prefix rules (`"ई"/"इ"`).
4. **Severe Training/Inference Skew (`train.rs`, `reranker.rs`, `Makefile`):** `weights.dense` initializes to `0` at `0.1 * lr` against unregularized `2^20` sparse weights (`feat[06] log1p_freq` learned `-0.1645`); `Makefile` runs `prune_lm --trigram-threshold 3e-2` *after* `calibrate_blend`; cascade cutoff (24), `zscore` with synthetic tail values, `gamma` blend, `matra_fidelity_score`, and `qv_alt` mismatches exist only at inference.
5. **Phonetic Key & English G2P Bugs (`phonetic_key.rs`, `multi_key_generator.rs`, `english_phonetic.rs`, `english_loanword_upgrade.rs`):** UTF-8 byte-index panic in `collapse_key`; `"ng" -> 'n'` collapses velar clusters; vowel-less `skeleton` and `व->b/w` pollutes exact `PhoneticKeyIndex`; nukta+matra/halanta bug in `project_devanagari`; `english_phonetic` early-returns on postposition suffixes (`danville`, `google`, `mobile`) before transducing the full English word; `"gl" -> "ग्ला"`; duplicate English G2P calls; dead `prev_word`; `context.rs` gives `0` boost at count 1; `akshar-ime.js` listener leak & unreached `special_token_suggestions` for bracketed tokens.
6. **Latency Bottlenecks:** Startup builds a 700k-entry `FxHashMap` from FST; per-query `OnceLock` absent on several `std::env::var` helpers; multi-variant decoding runs 3 full beam searches + full redundant `PhoneticKey`/`English` scans.
7. **Doc-vs-Code Drift:** `docs/MANUAL.md`, `action_plan.md`, `tests/fuzzy_behavior.rs`, `english_loanword_upgrade.rs`, `packages/engine-wasm/build.sh` reference deleted files (`grammar.rs`, `build.rs`, `examples/`, 10 binaries, `W_DENSE`, MERT, deleted Make targets) and open bugs that were fixed or changed.

## 2. Controlled Experiment Sequence (Strict One-Factor-at-a-Time Validation)

Every experiment saves artifacts to `data/exp_*.model`, evaluates on `valid.jsonl` and `test.jsonl` (`eval_langs --ceiling 50 --lang-aware --threads 1`), runs paired McNemar (`scratch/mcnemar.py`) against the preceding baseline, verifies `eval_session` and `eval_stratified`, and logs results in `docs/experiments/`.

| Exp | Hypothesis & Scope | Primary Metrics / Gate |
|---|---|---|
| **E1: Zero-Retrain Correctness** | Fixing `phonetic_key.rs` (`collapse_key` UTF-8, nukta, remove `"ng"->'n'`, drop `skeleton` from exact index, bucket dedup), `multi_key_generator.rs` (`schwa_dropped`, `'व'`), `english_phonetic.rs` (postposition + `"gl"`), `context.rs` (`log2(c+1)`), `engine.rs` (`lexicon` lang idx, `OnceLock`, `get_suggestions` truncate, Stage 6 `-360k` + `900k` cap + drop broken `"ई"/"इ"` rule), `english_loanword_upgrade.rs` dedup raises `AK-Freq`/`AK-NEF`/`AK-NEI` top-1 & session with zero regression. | Statistically significant `p < 0.05` on pooled or stratum, zero latency regression. |
| **E2: Generative EM, Aligner & Prior Truncation** | Fixing phonetic DP costs & full `align` index tracking in `alignment.rs`/`em_trainer.rs`, EM M-step & KN LM fixes (`p_cont`, `lambda`), Phase-4 lexicon akshara preservation in `train.rs`, and prior-aware `reverse[chunk]` truncation + tuned `trigram-threshold` *before* calibration raises `in@50` (`reach@50`) and generative top-1. | `+in@50` on `valid` and `test`, `<= 15 MB` container. |
| **E3: Unified Multi-Source Log-Linear Reranker** | Merging `decode_union`, `PhoneticKeyIndex` (canonical + morphological + 1-edit phonetic neighbors), and unified English G2P into a single scored pool fed to a regularized dense+sparse reranker (with length-normalized features, listwise margins, aligned matra/vowel-length/sibilant/halant features, `kappa` features, provenance flags, uncorrupted morph freq, and Roman-conditioned sparse templates), trained cleanly on all sources without training/inference skew. | Major jump in pooled top-1 (`+5pp+` target) and `AK-Freq > 86.6%` (IndicXlit+LM reference), beating Stage 6 heuristic standalone. |
| **E4: Latency & Memory Compression + Context** | Caching/indexing optimizations (prefix lattice cache, fast A* / beam pruning, deduped candidate generation, compact lexicon-backed or top-K key index, compact bigram context or PMI table via `set_context_word`) bring single-thread latency `< 1.0 ms` mean / `< 2.5 ms` p99 and startup time down while fitting `<= 15 MB`. | Mean `< 1.0 ms`, size `<= 15 MB`, neutral or positive accuracy delta. |
| **E5: Frontend Fixes & Doc Reconciliation** | Fix `ibus_engine.c` / `akshar-ime.js` listener leak & token boundary handling, reconcile all `MANUAL.md` / `action_plan.md` / `tests/` / `CHANGELOG.md` drift, promote validated model to `data/akshar.model`, pass `make check` (`fmt`, `clippy`, `test`, `check-wasm`). | `make check` exits 0, `tests/accuracy_regression.rs` updated & passing. |
