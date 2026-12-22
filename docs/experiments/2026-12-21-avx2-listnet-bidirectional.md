# Experiment Log: AVX2 SIMD, Bidirectional Noisy-Channel `AKNEUR02`, and Balanced 16-Feature ListNet Fusion

**Date:** 2026-12-21  
**Branch:** `neural-xlit` (strictly Nepali-only scope; zero non-Nepali data, zero language tags)  
**Artifacts:**
- Forward `P(dev | roman)`: `data/akshar_neural.bin` (`data/akshar_neural_modern.bin`, 2.91 MiB INT8, `AKNEUR02`, `enc=4, dec=2, d=192, h=6, d_ff=512`)
- Backward `P(roman | dev)`: `data/akshar_neural_bwd.bin` (1.20 MB INT8, `AKNEUR02`, `enc=3, dec=2, d=128, h=4, d_ff=384`, `src=68` incl. `U+0970..=U+097F` + ZWJ/ZWNJ, trained on Colab T4 FP16 in `22m36s`)
- WFST + 700k FST lexicon: `data/akshar.model` (`v9`, 10.21 MB, promoted and unchanged)

## Changes Applied (EGM Audit Items 1–4)

1. **`src/core/neural.rs` bugs & SIMD speedup:**
   - Runtime-dispatched **AVX2+FMA** `QMatrix::matvec` (scalar fallback on non-AVX2 / `wasm32`).
   - In-place `apply_qk_norm`, single flat `lp_stack` buffer (eliminated 28 heap allocations/query), `EOS`-terminated preference in `decode_beam_with_enc`, and rejecting `> max_tgt - 1` candidates in `score_candidates` instead of silently skipping `P(EOS)`.
   - Measured on pure `AKNEUR02` `beam=4` (`test.jsonl`, `n=4,101`): **`30.90 ms → 3.74 ms` mean (`8.26×` faster, `p50 3.40 ms`, `p99 8.22 ms`)** with exact `0.00%` accuracy parity (`66.72%` / `84.76%` top-4).
   - Measured on hybrid `AKNEUR02 + v9` (`beam=4`, `valid.jsonl`, 1t): **`67.67 ms → 10.79 ms` mean (`6.27×` faster)** with exact `0.00%` parity (`78.17%`).

2. **16-feature bidirectional ListNet reranker (`src/core/engine.rs`, `scripts/fit_fusion_weights.py`):**
   - Replaced the naive 3-term linear combiner (`take(16)`, flat `-4.0` cliff, redundant `exp2+ln` frequency lookup) with a `take(32)` pool + 16 features: forward `nlp`/`nlp_ln`/`margin`/`in_beam`/`rank_inv`, `wf_delta`/`in_wfst`/`wf_rank_inv`, direct `lex_lvl`/`in_lex`, `colloquial_hit`, `eng_ortho` interactions (`eo*in_beam`, `wf_d*(1-eo)`, `nlp_ln*eo`), and top-12 backward `bwd_nlp`/`bwd_nlp_ln` (`AKSHAR_NO_BWD=1` ablatable).
   - Fixed `ctx_winners` hijack (bounded additive bonus strictly inside the fused competitive band instead of `*s = s_top + bonus`).
   - Added `AKSHAR_NEURAL_GATE` confidence gate and SMS colloquial shortcut bypass (`xa->छ`, `vayo->भयो`, `hunxa->हुन्छ`).
   - Fitted strictly on `valid.jsonl` (`2,778` queries with gold in pool, 5-fold CV, balanced source weights `AK-Freq=2.5, AK-Uni=2.0, Wikidata=4.0, IndicCorp=1.0`, `l2=0.0001`):
     - 14-feature fwd-only unweighted CV: `78.98%`
     - 16-feature fwd+bwd unweighted CV: `79.12%`
     - **16-feature fwd+bwd balanced CV: `79.27%` (`AK-Freq: 89.96%`, `AK-Uni: 85.87%`, `IndicCorp: 75.81%`, `Wikidata: 36.36%`)**

3. **Training script audit fixes (`scripts/train_modern_nepali_xlit.py`):**
   - Allows `U+0970..=U+097F` and ZWJ/ZWNJ (`U+200C`/`U+200D`, eyelash-ra `गर्‍यो`).
   - Priority-preserving deduplication (`AK-Freq > Wikidata/AK-Uni > IndicCorp`).
   - Leak guard excludes both eval native words and eval Romans.
   - Non-destructive soft-weighted Phase 2 (preserves valid homographs), balanced `AK-Freq`/`Wikidata` upsampling (`10×`/`10×`), discrete Nepali colloquial/typo Roman augmentation, norm/embedding `weight_decay=0.0`, unpadded non-PAD `NEFTune`, `uint8` batch packing, low Phase-2 label smoothing (`0.01`), NLL-aware checkpoint selection, and `--direction backward`.

4. **Strictly Nepali-only backward `P(roman | dev)` model (`task-854`):**
   - `valid.jsonl` (greedy, Epoch 5 EMA): **`86.38%`** (`nll=0.0601`, `IndicCorp: 88.94%`, `AK-Freq: 82.29%`, `AK-Uni: 77.78%`, `Wikidata: 36.36%`).
   - `test.jsonl` (greedy): `65.47%` (`nll=0.2484`, `AK-Freq: 80.88%`, `AK-NEF: 39.90%`, `AK-NEI: 55.61%`).

## Held-Out Benchmark Comparison (`test.jsonl`, `n=4,101`, 1 thread)

| Model | `AK-Freq` (`2,108`) | `AK-NEF` (`817`) | `AK-NEI` (`1,176`) | Pooled NE (`1,993`) | **Pooled Top-1** | Top-3 | **In@8** | **In@50** | **MRR** | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-neural `v9` (10.21 MB) | 84.91% (`87.05%` len) | 39.53% | 50.51% | 46.01% | 66.01% | 80.10% | 87.05% | 91.78% | 0.746 | **0.868 ms** |
| IndicXlit (ref, 21-lang) | 80.2% / 86.6% (+LM) | — | — | 52.67% | ~66.8% | — | — | — | — | — |
| `AKNEUR02` fwd scalar + `v9` | 84.68% (`86.48%` len) | **53.24%** | 57.91% | 56.00% | 70.74% | **85.30%** | 90.27% | 93.37% | 0.784 | 67.67 → 10.79 ms |
| 14-feat ListNet fwd-only (`beam=6`) | 85.01% (`86.67%` len) | 52.14% | 57.31% | 55.19% | 70.52% | 84.76% | 90.51% | **93.78%** | 0.782 | 13.56 ms |
| 16-feat ListNet fwd+bwd unwtd (`beam=6`) | 84.44% (`86.10%` len) | 52.14% | 57.06% | 55.04% | 70.15% | 84.54% | 90.34% | 93.76% | 0.779 | 24.18 ms |
| **16-feat ListNet fwd+bwd balanced (`beam=6`)** | **85.72% (`87.38%` len)** | 52.63% | **58.50%** | **56.10%** | **71.32%** | 85.15% | **90.71%** | **93.76%** | **0.788** | **23.82 ms** (`p50 21.86`) |

`valid.jsonl` (`n=2,804`, 1 thread): **`78.82%`** pooled (+8.60 pp over `v9`), `AK-Freq: 88.95%`, `AK-Uni: 82.44%`, `IndicCorp: 75.87%`, `Wikidata: 36.36%` (`90.91%` in@8), `in@8: 98.57%`, `in@50: 99.11%`, `MRR: 0.872`.

`eval_stratified` (`n=173`): **`86.13%` Valid-Top1** (`76.88%` strict, `95.95%` Popup@5, `97.69%` InList@8, `99.42%` Reach@50, `MRR 0.914`, `1.04x` KeystrokeRatio). Homograph Collision Guard recovered `81.48% → 85.19%`; Colloquial Social Media recovered `50.00% → 55.00%` (`MRR: 0.654 → 0.680`).

## Remaining Reality Check

- Strictly Nepali-only `AK-Freq` is now **`85.72%` strict / `87.38%` lenient** (above IndicXlit + word LM `86.6%`) with **`97.39%` ceiling@50**. Reaching `90%+` on `AK-Freq` needs either a static Nepali corpus word-bigram context model or retraining the forward model with our newly fixed `train_modern_nepali_xlit.py` (colloquial aug + ZWJ/ZWNJ + soft Phase 2).
- Strictly Nepali-only pooled NE is **`56.10%`** (`+3.43 pp` over IndicXlit's `52.67%`, ceiling@50 **`89.3–90.5%`**); pushing NE into the 70s–80s is bottlenecked by `nep_train.json` having only `2,637` `Wikidata` rows (`0.11%`).
- `AKSHAR_NEURAL_GATE` is implemented and ready; keeping default `0.0` preserves maximum accuracy, while `AKSHAR_NO_BWD=1` drops mean latency from `23.82 ms` to `~13.5 ms` (`beam=4` to `~10.8 ms`).
