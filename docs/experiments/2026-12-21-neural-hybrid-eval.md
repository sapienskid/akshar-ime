# Experiment Log: Compact INT8 Char-Transformer + Hybrid Fusion (E10)

**Date:** 2026-12-21  
**Hardware:** GTX 1650 (4096 MiB, TU117 — no Tensor Cores), CUDA 12.4, 12-core x86-64 CPU.  
**Artifacts:** `data/akshar_neural.bin` (1.19 MB INT8, `d=128, n_heads=4, d_ff=384, enc=3, dec=3`, `1,210,880` params) paired with promoted `data/akshar.model` v9 (`10.21 MB`, 700k FST lexicon).

## Question

Can a compact (~1.2 MB INT8), zero-dependency pure-Rust/WASM character-level Encoder-Decoder Transformer trained on the existing Nepali `train.jsonl` pairs push Akshar's held-out `test.jsonl` pooled Top-1 past 66% — specifically closing the named-entity gap (`AK-NEF` 39.53%, `AK-NEI` 50.51%)?

## Data Audit (`data/pairs/train.jsonl`)

- Total rows: `2,397,403` (`2,175,481` unique Romans, `2,392,252` unique Devanagari)
  - `IndicCorp`: `2,391,227` (99.74%)
  - `AK-Freq`: `3,539` (0.15%)
  - `Wikidata`: `2,637` (0.11%)
- Spelling conflicts: `189,937` unique Romans (`8.73%`) map to 2+ Devanagari variants across `411,859` rows (`17.18%`, e.g., `englandko` has 17 variants, `snapdragon` 13).
- Extreme length-ratio rows (`<0.5` or `>3.5`): `751` (`0.03%`). Non-ASCII Romans: `0`.
- English-signal rows (`f/q/x/z` or `v->भ`): `150,564` (`6.28%`).
- Upstream `data/aksharantar/nep_train.json` still retains `source` and `score` (`null` on `AK-Freq`/`Wikidata`, `[-0.3500, -0.00014]` on `IndicCorp`, `p50=-0.1090`); even `-0.35` rows are mostly valid words with occasional OCR/typos, so hard score filtering was not applied.
- Key bottleneck: `test.jsonl` is **48.6% named entities** (`AK-NEF` 817 + `AK-NEI` 1,176), while `train.jsonl` has only `0.11%` `Wikidata` rows.

## Training Progression (FP32, GTX 1650, `batch=1024`, `--ak-freq-upsample 8 --wikidata-upsample 16`)

`amp=True` was profiled to be **2.7× slower** than FP32 on TU117 (`980.5` vs `363.0 ms/step`), so local training used FP32.

| Epoch | Time | Train Loss | `valid_greedy` | `AK-Freq` | `AK-Uni` | `IndicCorp` | `Wikidata` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 511.2 s | 0.9089 | 56.60% | 64.00% | 61.65% | 54.10% | 27.27% |
| 2 | 465.8 s | 0.5523 | 66.94% | 72.95% | 74.91% | 64.45% | 27.27% |
| 3 | 465.2 s | 0.5263 | **69.22%** | **75.62%** | **77.06%** | **66.62%** | **36.36%** |

Final PyTorch FP32 greedy on `test.jsonl`: pooled `60.77%` (`AK-Freq` `74.86%`, `AK-NEF` `46.39%`, `AK-NEI` `45.49%`).

## Pure Rust INT8 Verification (`eval_neural`, `load=1.9 ms`)

| Config (`test.jsonl`, `n=4,101`) | `AK-Freq` | `AK-NEF` | `AK-NEI` | Pooled Top-1 | Top-4 | MRR | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ep-2 INT8 (`beam=4`) | 73.39% | 44.31% | 43.11% | 58.91% | 80.76% | 0.681 | 17.65 ms |
| Ep-3 INT8 (`beam=1`) | 74.53% | **46.76%** | 45.15% | 60.57% | — | 0.606 | **7.49 ms** |
| Ep-3 INT8 (`beam=4`) | 74.81% | 46.63% | 45.24% | 60.72% | **82.03%** | **0.698** | 16.53 ms |

INT8 quantization drift vs. FP32 greedy: `−0.20 pp` pooled (`60.77% → 60.57%`).

## Prefix-Shared KV Caching Optimization (`src/core/neural.rs`)

Sorting candidates lexicographically in `score_candidates` and rewinding `KvArena` to the longest common prefix produced **0.000 diff** on every `valid.jsonl` metric (`lex=0.40, wfst=0.80`: `74.82%` / `93.37%` / `98.04%` / `MRR 0.844` / `in@50 99.00%`) while cutting 8-thread mean latency from `102.871 ms → 64.094 ms` (**−37.7%**, `1.60×` speedup).

## Hybrid Fusion Sweep (Strictly on `valid.jsonl`, `n=2,804`, `beam=4`, 8 threads)

| Config (`lex_alpha`, `wfst_beta`) | `AK-Freq` | `AK-Uni` | `IndicCorp` | `Wikidata` | Pooled Top-1 | Top-3 | In@8 | In@50 | MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-neural `v9` baseline (1t) | 87.05% | 82.08% | 64.40% | 18.18% | 70.22% | 88.84% | 95.54% | 97.93% | 0.801 |
| `(0.25, 0.15)` | 83.24% | 79.57% | 68.83% | 36.36% | 72.47% | 92.23% | 97.68% | 98.97% | 0.828 |
| `(0.50, 0.40)` | 87.05% | 80.65% | 69.68% | 36.36% | 73.89% | 92.87% | 97.97% | 99.00% | 0.838 |
| `(0.70, 0.50)` | 88.38% | 80.29% | 70.04% | **45.45%** | 74.39% | 93.08% | 98.07% | 99.00% | 0.841 |
| `(0.40, 0.80)` | 86.29% | 81.00% | 71.14% | 36.36% | 74.82% | 93.37% | 98.04% | 99.00% | 0.844 |
| **`(0.60, 1.20)` (selected)** | 88.19% | 81.36% | 71.79% | **36.36%** | 75.68% | 93.51% | **98.07%** | **99.00%** | 0.849 |
| `(0.70, 1.50)` | 88.38% | 82.44% | 71.64% | 36.36% | 75.71% | 93.54% | 97.82% | 99.00% | 0.849 |
| `(1.00, 1.50)` | **89.52%** | 83.15% | 70.14% | **45.45%** | 74.96% | 93.22% | 97.90% | 98.97% | 0.843 |
| `(0.50, 2.00)` | 88.19% | 82.44% | **71.95%** | 27.27% | **75.86%** | 93.47% | 97.68% | **99.00%** | **0.850** |

`(0.60, 1.20)` was selected strictly from `valid.jsonl` to retain `Wikidata 36.36%` and high `in@8 (98.07%)`.

## Held-Out Evaluation (`beam=4, lex_alpha=0.60, wfst_beta=1.20`, 1 thread)

| Split (`test.jsonl`, `n=4,101`) | Non-neural `v9` | Hybrid `v9 + Ep-3 INT8` | Delta |
| :--- | ---: | ---: | ---: |
| `AK-Freq` (`n=2,108`) | **84.91%** | 83.78% (`85.67%` len, `97.34%` in@50) | −1.13 pp |
| `AK-NEF` (`n=817`) | 39.53% | **51.65%** (`82.86%` in@8, `88.49%` in@50) | **+12.12 pp** |
| `AK-NEI` (`n=1,176`) | 50.51% | **57.99%** (`84.78%` in@8, `89.71%` in@50) | **+7.48 pp** |
| Pooled NE (`n=1,993`) | 46.01% | **55.39%** (`83.99%` in@8, `89.21%` in@50) | **+9.38 pp** |
| **Overall pooled (`n=4,101`)** | 66.01% | **69.98%** (`84.42%` top-3, `90.12%` in@8, `93.39%` in@50, MRR `0.777`) | **+3.97 pp** |
| Latency (1 thread) | 0.868 ms mean | 37.524 ms mean (`p50 33.94 ms`, `p95 67.03 ms`, `p99 80.94 ms`) | +36.66 ms |

`eval_stratified` (`n=173`): **89.02% Valid-Top1** (`80.35%` strict, `99.42%` Popup@5 / InList@8 / Reach@50, MRR `0.935`, KeystrokeRatio `1.02x`), up from `85.55%` / `78.03%` strict / `98.84%` Popup@5. Unseen/OOV English reached `100.00%` Valid-Top1 (`90.00%` strict, MRR `1.000`).

(`eval_session` over 20,000 draws was cancelled before completion because single-thread latency at `37.5 ms/draw` takes ~12 minutes; run after Colab `enc=4, dec=2` + gating brings latency down.)

## Decision & Next Steps

1. Updated `neural_fusion_params()` defaults in `src/core/engine.rs` to `(4, 0.60, 1.20)` (optional sidecar `data/akshar_neural.bin`; ablatable with `AKSHAR_NO_NEURAL=1`). Did **not** modify `data/akshar.model` (`v9` remains promoted).
2. Updated `scripts/train_neural_xlit.py` (`--bf16`, `--resume`, reusable batch buffers + `pin_memory`, `--filter-ratio`, `--canonicalize priority`, `--extra-train` + `--lang-tag`) and `scripts/akshar_neural_colab.ipynb` (optional Hindi Aksharantar NE transfer with `>`/`<` language tags, `enc=4, dec=2` asymmetric decoder).
3. **Open trade-off:** Mean desktop latency is `37.52 ms` (scalar x86-64, 1 thread). Next steps to hit **75%+ pooled AND `< 5–8 ms` latency**:
   - Train `enc=4, dec=2, d=192, h=6, ff=512` for 12 epochs on Colab (`T4`/`L4`/`A100`) with Hindi Aksharantar NE transfer (`USE_HINDI_TRANSFER=True`).
   - Add confidence-gated neural invocation (or `beam=2` + pool rescoring) so unambiguous high-frequency native words stay `< 2 ms`.
   - A/B `--canonicalize priority` against default strictly on `valid.jsonl`.
