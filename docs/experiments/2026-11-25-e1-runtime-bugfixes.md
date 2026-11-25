# Experiment 1: Zero-Retrain Runtime, Phonetic-Key, English-G2P, and Stage-6 Bug Fixes

**Date:** 2026-11-25  
**Model:** `data/akshar.model` (v1.3.0, unchanged 9.61 MB) — zero-retrain A/B against baseline runtime.  
**Evaluation:** `eval_langs --ceiling 50 --lang-aware --threads 1` on `data/pairs/{test,valid}.jsonl`; paired McNemar test vs. shipped v1.3.0 baseline.

## Question

What accuracy and latency gains are achieved on the shipped v1.3.0 model purely by fixing runtime code bugs without retraining the container?

## Changes Implemented

1. **`src/core/phonetic_key.rs`**:
   - Rewrote `collapse_key` to operate over filtered ASCII lowercase bytes, eliminating a multi-byte UTF-8 slice panic at char boundaries.
   - Removed `"ng" -> 'n'` folding in `collapse_key` (preserving `"ng"` vs `"n"` so `rangin` no longer collides onto `ranin -> रनिङ्`, while `"ny" -> 'n'` and geminate folding keep `रंग` and `रङ्ग` on `"rang"`).
   - Fixed `project_devanagari` to step past nukta (`\u{093C}`) before inspecting halanta/matra (preventing spurious inherent `'a'` on `ज़ि`, `फ़्ल`) and mapped `ॅ`/`ॉ` (`U+0945`/`U+0949`) in `matra_str`.
   - Fixed `PhoneticKeyIndex::build` to use `project_colloquial_keys` instead of `project_multi_keys` (excluding vowel-less `skeleton` pollution from the exact key buckets) and deduplicate keys per word so a word never consumes multiple slots of a 16-entry bucket.
   - Fixed `strip_roman_suffixes` to deduplicate on `(rsuf, dsuf)` rather than `rsuf` alone (unshadowing `("ta", "त")`).
2. **`src/core/multi_key_generator.rs`**:
   - Fixed inverted word-final condition in `schwa_dropped` (`if i == 0 || is_word_final` -> `if i == 0`) so word-final inherent schwa is dropped rather than retained.
3. **`src/core/english_phonetic.rs`**:
   - Moved full-word `transduce_word(lower)` ahead of Nepali postposition detachment and removed the premature `return results;` on suffix strip (fixing `-le`/`-ma`/`-ko` English words like `danville`, `google`, `mobile`).
   - Fixed `"gl" -> "ग्ला"` typo to `"ग्ल"` at both onset lookup sites.
4. **`src/core/context.rs`**:
   - Changed `(bigram_count as f64).log2() * 10_000.0` to `((bigram_count as f64) + 1.0).log2() * 10_000.0` so count `1` gets a non-zero context boost (`~10,000`).
5. **`src/core/reranker.rs` & `src/core/engine.rs`**:
   - Cached hot-path `std::env::var` helpers (`AKSHAR_BEAM`, `AKSHAR_CACHE_SIZE`, `AKSHAR_USER_TRIE_BASE`, `AKSHAR_FUZZY_BASE`, `AKSHAR_RERANK_DEPTH`) via `OnceLock`.
   - Translated `self.language` through `lexicon.lang_index(&self.langs[idx])` (`lex_lang_idx`) across phonetic/English/Stage-6 lookups.
   - Truncated `special_token_suggestions` return to `count`.
   - Removed duplicate `english_to_devanagari` invocation in `engine.rs` and tracked `eng_cand_set` to avoid 5x redundant G2P re-evaluation in Stage 6 Case C.
   - In Stage 6: handled negative `bonus` values instead of silently dropping them, removed the broken `"ई"/"इ"` prefix rule (`ishtamitra -> ईष्टमित्र`), and compressed promoted scores smoothly below `user_trie_base()` instead of overwriting user-learned words (`>900k`) or collapsing distinct candidates onto a single tie value.

## Results

### Held-Out Test (`data/pairs/test.jsonl`, n = 4,101, 1 thread)

| Stratum | N | Base Top-1 | E1 Top-1 | Δ Top-1 (W/L, p) | Base In@8 | E1 In@8 | Δ In@8 (W/L, p) | Base In@50 | E1 In@50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AK-Freq` | 2,108 | 82.78% | **83.35%** | **+0.57pp** (+16/-4, p=0.0118) | 94.54% | 94.59% | +0.05pp (+4/-3) | 95.92% | 95.92% |
| `AK-NEF` | 817 | 30.97% | **31.70%** | **+0.73pp** (+9/-3, p=0.146) | 57.89% | **59.36%** | **+1.47pp** (+13/-1, p=0.00183) | 71.36% | **71.97%** |
| `AK-NEI` | 1,176 | 46.43% | **47.45%** | **+1.02pp** (+16/-4, p=0.0118) | 71.85% | **72.45%** | +0.60pp (+9/-2, p=0.0654) | 81.97% | **82.48%** |
| **Pooled** | **4,101** | **62.03%** | **62.77%** | **+0.73pp (+41/-11, p=5.78e-5)** | **80.74%** | **81.22%** | **+0.48pp (+26/-6, p=5.35e-4)** | **87.03%** | **87.30%** |

- `AK-Freq` MRR: `0.875 -> 0.880`, lenient top-1: `84.87% -> 85.25%`.
- `Named entities` pooled MRR: `0.493 -> 0.501`, top-1: `40.09% -> 40.99%`.
- **Single-thread latency (`test`):** mean `1.400 -> 1.081 ms` (**-22.8%**), p50 `1.102 -> 0.840 ms`, p95 `3.455 -> 2.742 ms`, p99 `5.161 -> 4.136 ms`.

### Validation (`data/pairs/valid.jsonl`, n = 2,804, 1 thread)

- Pooled top-1: `66.48% -> 66.62%` (`AK-Freq` `84.95% -> 85.71%`, `+4/-0`).
- Pooled reach@50: `95.01% -> 95.04%`.
- Single-thread latency: mean `1.694 -> 1.270 ms` (**-25.0%**), p50 `1.299 -> 0.982 ms`, p95 `4.288 -> 3.283 ms`, p99 `5.895 -> 4.138 ms`.

## Decision

Keep all E1 fixes. Notice that `PhoneticKeyIndex` and English G2P still sit outside the learned reranker in hardcoded `u64` score bands, leaving 1,025/4,101 test gold words ranked in positions 2–50, and generative EM/decoder/pruning defects still leave rare-akshara and conjunct generation impaired. Next: **Experiment 2** repairs generative EM alignment/normalization, reverse-index akshara prior truncation, Phase-4 lexicon preservation, and LM pruning order.
