# Experiment Log: Strictly Nepali-Only Modern Char-Transformer (`AKNEUR02`)

**Date:** 2026-12-21  
**Branch:** `neural-xlit` (strictly Nepali-only scope; zero non-Nepali data, zero language tags)  
**Hardware:** Google Colab Tesla T4 (`FP16` Tensor Cores via `colab` CLI; `1h36m43s` total)  
**Artifacts:** `data/akshar_neural_modern.bin` (**2.91 MiB** / 3.0 MB INT8, `AKNEUR02`, installed at `data/akshar_neural.bin`; previous model backed up to `data/akshar_neural_legacy.bin`). `data/akshar.model` v9 (`10.21 MB`) remains promoted and unchanged.

## Architecture & Training Recipe (`scripts/train_modern_nepali_xlit.py`)

- **Model (`2,984,000` params, `src=29`, `tgt=67`):** asymmetric `enc=4, dec=2, d_model=192, n_heads=6, d_ff=512` (`head_dim=32`).
  - **RoPE** (`theta=1000.0`, split-half) on encoder & decoder self-attention (replaces learned absolute positional tables).
  - **Per-head QK-Norm** (RMSNorm on Q and K before RoPE/attention, Gemma-2/Qwen3 style).
  - **SwiGLU FFN** (`silu(w_gate(x)) * w_up(x) -> w_down`).
  - **Pre-LN RMSNorm** throughout.
- **Data (strictly Nepali, `leak_drop=0` against all 6,692 `valid`/`test` NFC native words):**
  - Phase 1: `2,396,652` clean `nep_train.json` pairs (`AK-Freq: 3,539`, `Wikidata: 2,637`, `IndicCorp: 2,390,476`; `762` invalid/extreme-ratio dropped), upsampled to `2,460,980` (`AK-Freq 8×`, `Wikidata 16×`).
  - Phase 2: conflict-canonicalized Nepali (`2,396,652 → 2,174,842` unique Romans using exported 700k Nepali corpus frequencies `/tmp/nepali_freq.tsv.gz`, `AK-Freq > Wikidata > IndicCorp` + frequency tie-break), upsampled to `2,271,374` (`AK-Freq 12×`, `Wikidata 24×`).
  - Note: `/tmp/nepali_freq.tsv.gz` contains some legacy Preeti-font encoded Latin garbage entries inside the 700k corpus FST; they do not match valid `nep_train.json` Devanagari words during tie-breaking.
- **Optimization:**
  - Phase 1 (6 epochs, `bs=1024`, `lr=2e-3`, `~352 s/epoch`): `FP16` AMP + **NEFTune (`alpha=5.0`)** + label smoothing `0.05` + **EMA (`0.999`)**.
  - Phase 2 (6 epochs, `bs=512`, `lr=5e-4`, `~605 s/epoch`): **R-Drop (`alpha=0.4`)** symmetric KL consistency + **EMA (`0.999`)**.
- **Colab T4 precision note:** PyTorch reported `is_bf16_supported() == True` on Turing SM 7.5, which T4 software-emulates slowly (`~238 ms/step`); switching to SM >= 8.0-only BF16 forced native `FP16` Tensor Cores (`~144 ms/step`).

## Training Curve (`valid.jsonl` greedy, zero lexicon)

| Phase / Epoch | Loss | Best Eval | `valid_greedy` | `AK-Freq` | `AK-Uni` | `IndicCorp` | `Wikidata` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| P1 Ep 1 | 0.8323 | EMA | 62.62% | 68.00% | 69.89% | 60.38% | 27.27% |
| P1 Ep 2 | 0.5249 | EMA | 70.79% | 75.81% | 78.14% | 68.63% | 36.36% |
| P1 Ep 3 | 0.5079 | EMA | 73.57% | 78.86% | 79.21% | 71.59% | 36.36% |
| P1 Ep 4 | 0.4978 | EMA | 75.04% | 79.81% | 81.36% | 73.10% | 36.36% |
| P1 Ep 5 | 0.4904 | EMA | 75.96% | 80.76% | 81.36% | 74.16% | 36.36% |
| P1 Ep 6 | 0.4859 | RAW | 75.96% | 80.00% | 82.44% | 74.21% | 36.36% |
| P2 Ep 4 | 0.4836 | EMA | 76.14% | **81.90%** | 81.72% | 74.06% | 36.36% |
| **P2 Ep 6 (best)** | **0.4796** | **EMA** | **76.25%** | 81.52% | 81.72% | **74.31%** | **36.36%** |

## Pure Rust INT8 Parity (`eval_neural`, `load=2.8–4.9 ms`, zero lexicon)

| Split | PyTorch FP32 Greedy | Pure Rust INT8 `beam=1` | Drift | Pure Rust INT8 `beam=4` |
| :--- | ---: | ---: | ---: | ---: |
| `valid.jsonl` (`n=2,804`) | 76.25% | **76.28%** (`19.46 ms`) | +0.03 pp | — |
| `test.jsonl` pooled (`n=4,101`) | 66.64% | **66.59%** (`16.39 ms`) | −0.05 pp | **66.72%** (`84.76%` top-4, MRR `0.744`, `30.90 ms`) |
| `AK-Freq` (`n=2,108`) | 81.07% | **81.07%** | 0.00 pp | **81.17%** (`92.88%` top-4, MRR `0.863`) |
| `AK-NEF` (`n=817`) | 50.31% | 50.18% | −0.13 pp | **50.43%** (`74.54%` top-4, MRR `0.605`) |
| `AK-NEI` (`n=1,176`) | 52.13% | 52.04% | −0.09 pp | **52.13%** (`77.30%` top-4, MRR `0.627`) |

## Hybrid Fusion Sweep (`valid.jsonl`, `n=2,804`, `beam=4`, 8 threads)

Peaked cleanly at **`(lex_alpha=0.50, wfst_beta=0.80)`**:
- `valid.jsonl`: **`78.17%`** pooled (+7.95 pp over non-neural `v9` `70.22%`), `top3` `95.04%`, `in@8` `98.40%`, `in@50` `99.04%`, `MRR` `0.867` (`AK-Freq: 89.33%`, `AK-Uni: 82.08%`, `IndicCorp: 74.91%`, `Wikidata: 36.36%` / `90.91%` in@8).

## Held-Out Evaluation (`(beam=4, lex_alpha=0.50, wfst_beta=0.80)`, 1 thread)

| Model (`test.jsonl`, `n=4,101`) | `AK-Freq` | `AK-NEF` | `AK-NEI` | Pooled NE | **Pooled Top-1** | Top-3 | In@8 | In@50 | MRR | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-neural `v9` (10.21 MB) | **84.91%** (`87.05%` len) | 39.53% | 50.51% | 46.01% | 66.01% | 80.10% | 87.05% | 91.78% | 0.746 | **0.868 ms** |
| `AKNEUR01` Ep-3 + `v9` (+1.19 MB) | 83.78% (`85.67%` len) | 51.65% | **57.99%** | 55.39% | 69.98% | 84.42% | 90.12% | **93.39%** | 0.777 | 37.52 ms |
| **`AKNEUR02` + `v9` (+2.91 MB)** | **84.68%** (`86.48%` len) | **53.24%** | 57.91% | **56.00%** | **70.74%** | **85.30%** | **90.27%** | **93.37%** | **0.784** | 67.67 ms |

`AKNEUR02 + v9` beats non-neural `v9` by **+4.73 pp** pooled, **+13.71 pp** on `AK-NEF`, **+7.40 pp** on `AK-NEI`, and beats IndicXlit's published Nepali pooled NE (`52.67%`) by **+3.33 pp** — strictly Nepali-only.

`eval_stratified` (`n=173`): **86.13% Valid-Top1** (`77.46%` strict, `95.95%` Popup@5, `98.27%` InList@8, `99.42%` Reach@50, `MRR 0.914`, `1.04x` KeystrokeRatio).
- Wins: Agglutinative Inflected `95.00%` (was `90.00%`), Curated English Loanwords `96.67%` (was `93.33%`), Unseen/OOV English `86.67%` strict (was `80–90%`).
- Regressions vs. `AKNEUR01 + v9`: **Colloquial Social Media** dropped `60.00% → 50.00%` (`Popup@5: 100% → 75%`) and **Homograph Collision Guard** dropped `88.89% → 81.48%` (formal corpus training only; no colloquial chat romanization pairs).

## Open Trade-offs & Next Steps

1. **Latency (`67.67 ms` mean, 1 thread vs. `0.868 ms` non-neural):** Needs confidence-gated neural fallback (skip neural on high-margin FST hits) and/or SIMD INT8 matvec before enabling unconditionally for interactive keystrokes.
2. **Colloquial coverage:** Add a small colloquial Nepali chat/normalization protection band or keep WFST colloquial candidates inside the top-5 popup pool.
3. **`AKNEUR02` defaults updated** in `src/core/engine.rs` (`(4, 0.50, 0.80)`).
