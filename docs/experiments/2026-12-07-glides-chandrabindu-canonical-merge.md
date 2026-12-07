# Experiment 7: Canonical `decode_union` Merge, Intervocalic `y`-Glide, Chandrabindu & `ह`-Elision Retrieval, and Colloquial Emission Repair

**Date:** 2026-12-07  
**Artifact:** `data/akshar.model` (`v9`, `10.21 MB`, model weights unchanged; runtime changes in `decoder.rs`, `phonetic_key.rs`, `engine.rs`).  
**Baseline:** E6c promoted `data/akshar.model` (`65.86%` pooled / `84.63%` `AK-Freq` / `86.54%` in@8 / `91.54%` reach@50 on `test.jsonl`; `84.97%` Valid-Top1 on `eval_stratified`; `80.67%` cold / `98.20%` overall on `eval_session`).

## Question

Auditing `collect_unified_candidates` and `PhoneticKeyIndex` against `test.jsonl` and everyday colloquial Nepali typing surfaced three runtime defects:
1. **`decode_union` non-canonical akshara splits & lost `in_words` merges (`src/core/decoder.rs`, `src/core/engine.rs`):** `decode_in_words_detailed_with_edges` did not deduplicate by `dev`, and `decode_union` discarded `in_words` whenever `decode_detailed` already emitted `dev`—leaving split-akshara candidates in `cands` with inflated LM costs (e.g. `pratibedan -> प्रतिवेदन` at `ak=6, lm=39.61` vs. canonical `ak=5, lm=12.52`; `bistaarai -> बिस्तारै` at `ak=4, lm=34.17` vs. `ak=3, lm=12.42`; `33` cases in `test.jsonl` with `>5.0` worse `(emit + lm)`).
2. **Missing colloquial phonetic retrieval (`src/core/phonetic_key.rs`):** `PhoneticKeyIndex::build` indexed only `project_colloquial_keys` (capped at `[String; 4]` without per-bucket word deduplication), missing intervocalic `y`-glides before `ए/इ/ई` (`bhayeko -> भएको`, `bhayekale -> भएकाले`, `nabhayera -> नभएर`, `aaye -> आए`, `gaye -> गए`, `liyeko -> लिएको`, `banayeko -> बनाएको`, `gariyeko -> गरिएको`), omitted chandrabindu `ँ` (`naya -> नयाँ`, `thau -> ठाउँ`, `farkada -> फर्कँदा`), and matra-bearing medial `ह`-elision (`aile -> अहिले`, `paile -> पहिले`).
3. **Inflated colloquial emission costs (`src/core/engine.rs`):** Even once surfaced by `PhoneticKeyIndex`, words like `भएको` (`bhayeko`), `आए` (`aaye`), and `काम` (`kaam`) paid `4.5–8.0` emission penalties on raw Roman because `collect_unified_candidates` only ran alt-variants for `ee`/`oo`.

## Changes Implemented

1. **`src/core/decoder.rs`:**
   - Deduplicated `decode_in_words_detailed_with_edges` by `dev` (keeping lowest `emit + lm * lm_weight`).
   - Updated `decode_union` to merge `in_words` by retaining lowest `emit + lm * lm_weight` on `dev` collisions.
2. **`src/core/phonetic_key.rs`:**
   - Replaced `[String; 4]` dedup with `Vec<String>` and added duplicate-word checks in `insert_bounded`.
   - Kept `multi_key_generator::project_colloquial_keys` untouched (preserving `feats[36]` and `em_trainer.rs`) and added retrieval-only `project_index_keys(word, max_lvl)` (startup only):
     - `y`-glide hiatus keys before `ए/इ/ई` (`max_lvl >= 48`, collapsed `len >= 4`),
     - `ँ`-omitted keys (`max_lvl >= 96`, `len >= 4`, plus colloquial `फ->f`/`भ->v`/`व->w` at `max_lvl >= 110`),
     - matra-conditioned medial `ह`-elision (`ह` followed by `ि/ी/े`, `max_lvl >= 115`, `len >= 4`, leaving bare `ह` words like `महान` untouched).
   - Stored per-bucket `levels: Vec<u8>` in `PhoneticBucket` without changing `lookup(&str) -> &[String]`.
3. **`src/core/engine.rs`:**
   - Canonicalized `decode_union` hits with `c.lm > 25.0` via `score_candidate_with_table` when `em + lm < c.emit + c.lm`.
   - Added `colloquial_alt_roman` (`score_candidate_with_table` only, no extra beam search) for `SRC_PHON_EXACT | SRC_MORPH` candidates when Roman contains intervocalic `[aeiou]y[eai]` (`penalty = 0.75, min_emit = 2.5`) or `aa` (`penalty = 1.5, min_emit = 4.5`).

## Results (`data/akshar.model` v9, 1 thread unless noted)

| Suite | Metric | Baseline (E6c) | Updated (E7) | Delta |
| :--- | :--- | ---: | ---: | ---: |
| **`test.jsonl`** (`n=4,101`) | Pooled Top-1 / Top-3 / Top-5 (4t) | 65.86% / 79.81% / — | **65.84%** / **79.93%** / **83.91%** | -0.02pp / +0.12pp / — |
| | In-List@8 / Reach@50 / MRR | 86.54% / 91.54% / 0.735 | **86.71%** / **91.73%** / **0.736** | **+0.17pp / +0.19pp** |
| | `AK-Freq` Top-1 (Lenient) | 84.63% (86.62%) | **84.91%** (**87.00%**) | **+0.28pp (+0.38pp)** |
| | `AK-Freq` Top-3 / Top-5 (4t) / In@8 / In@50 | 93.74% / — / 95.59% / 96.63% | **93.98%** / **95.21%** / **95.83%** / **96.92%** | **+0.24pp / — / +0.24pp / +0.29pp** |
| | `AK-NEF` / `AK-NEI` Top-1 | 38.92% / 50.94% | 38.56% / 50.60% | -0.36pp / -0.34pp |
| | `AK-NEF` / `AK-NEI` In@8 | 71.11% / 81.04% | **71.60%** / 80.87% | +0.49pp / -0.17pp |
| | Latency (1t mean / p99) | 0.873–0.915 / 2.155–2.224 ms | **0.943 / 2.321 ms** | Within <1.0 / <2.5 ms |
| **`valid.jsonl`** (`n=2,804`) | Pooled Top-1 / Top-3 / In@8 / Reach@50 | 70.22% / 88.84% / 95.40% / 97.72% | 69.90% / 88.80% / 95.40% / **97.79%** | -0.32pp / -0.04pp / 0.00pp / +0.07pp |
| **`eval_session`** (`n=20,000`) | Cold / Overall | 80.67% / 98.20% | **80.67% / 98.20%** | 0.00pp |
| **`eval_stratified`** (`n=173`) | Valid-Top1 (Strict) | 84.97% (77.46%) | **85.55% (78.03%)** | **+0.58pp (+0.57pp)** |
| | Popup@5 / InList@8 / Reach@50 / MRR | 98.27% / 98.84% / 98.84% / 0.914 | **98.84%** / 98.84% / **99.42%** / **0.920** | **+0.57pp / 0.00pp / +0.58pp** |

On targeted colloquial prose probes (`bhayeko -> भएको`, `bhayekale -> भएकाले`, `nabhayera -> नभएर`, `aaye -> आए`, `liyeko -> लिएको`, `dekhiye -> देखिए`, `banayeko -> बनाएको`, `gariyeko -> गरिएको`, `kaam -> काम`, `bistaarai -> बिस्तारै`, `ra -> र`), all rank `#1`, while `aile -> अहिले` and `paile -> पहिले` move from ungenerated to `#4`, `thau -> ठाउँ` to `#5`, `naya -> नयाँ` to `#6`, and `pratibedan -> प्रतिवेदन` from `#56` to `#2`.

## Decision

Keep all E7 runtime fixes (`decoder.rs`, `phonetic_key.rs`, `engine.rs`). Remaining top-1 ranking headroom on high-frequency prose homographs (`tara -> तारा`, `naya -> नया`, `agadi -> अगाडी`, `feri -> फेरी`) and named entities stems from frozen Phase-3 reranker weights (`is_decoder = +1.72` vs. `log1p_freq = +0.33`) and requires Phase-3 retraining/calibration plus corpus word-bigram context.
