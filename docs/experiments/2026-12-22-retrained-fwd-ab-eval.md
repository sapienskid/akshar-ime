# Experiment Log: Retrained Forward `AKNEUR02` A/B Evaluation

**Date:** 2026-12-22  
**Branch:** `neural-xlit` (strictly Nepali-only scope; zero non-Nepali data, zero language tags)  
**Artifacts compared:**
- **Retrained forward (`data/akshar_neural_fwd_retrained.bin`, promoted to `data/akshar_neural.bin`):** 2.91 MiB (`3.0 MB`) INT8, `AKNEUR02`, `enc=4, dec=2, d=192, h=6, d_ff=512`, `2,984,384` params, `src=29, tgt=68` (adds ZWJ/ZWNJ + `U+0970..=U+097F`), trained on Colab T4 FP16 (`1h23m26s`: P1 6ep `NEFTune=2.0, aug=0.10, ls=0.05` + P2 4ep soft-weighted `R-Drop=0.3, ls=0.01`, best P2-ep3-RAW `valid=76.36% nll=0.0896`).
- **Previous forward (`data/akshar_neural_modern.bin`, kept as backup):** 2.91 MiB INT8, `AKNEUR02`, `2,984,000` params, `src=29, tgt=67`, P1 6ep + P2 6ep hard-canonicalized `R-Drop=0.4` + EMA.
- **Backward (`data/akshar_neural_bwd.bin`, unchanged):** 1.20 MB INT8, `AKNEUR02`, `enc=3, dec=2, d=128, h=4, d_ff=384`.
- **Non-neural baseline (`data/akshar.model`, `v9`, promoted & unchanged):** 10.21 MB.

## Question

Does retraining the strictly Nepali-only forward `AKNEUR02` model with the audit fixes (ZWJ/ZWNJ + `U+0970..=U+097F`, priority-preserving dedup, eval-Roman leak guard, soft-weighted Phase 2, 10% discrete colloquial/typo Roman augmentation, `weight_decay=0.0` on norms/embeddings, non-PAD `NEFTune`, low Phase-2 label smoothing `0.01`, NLL-aware checkpointing) beat `akshar_neural_modern.bin` in pure neural and inside the 16-feature bidirectional ListNet hybrid?

## Method

1. Evaluated pure-neural `eval_neural --beam 4` on `data/pairs/test.jsonl` (`n=4,101`).
2. Dumped 16-feature fusion table strictly on `data/pairs/valid.jsonl` (`2,776` queries with gold in pool, `AKSHAR_NEURAL_BEAM=6`) and fit balanced 5-fold CV ListNet weights (`AK-Freq=2.5, AK-Uni=2.0, Wikidata=4.0, IndicCorp=1.0`, `l2=0.0001`):
   - `CV=79.39%` (`fit=79.65%`, `AK-Freq:89.77%`, `AK-Uni:85.13%`, `IndicCorp:76.14%`, `Wikidata:36.36%`), vs. `79.27%` CV for `akshar_neural_modern.bin`.
   - `AKSHAR_NEURAL_WEIGHTS=0.83835,-0.62609,-0.13516,0.05384,0.16889,-0.44071,1.70105,0.62680,5.51096,0.57879,0.02954,1.81342,1.06627,0.65834,-0.10145,0.56375`
3. Evaluated end-to-end Rust binaries (`eval_langs --ceiling 50 --lang-aware --threads 1` on `valid.jsonl` and `test.jsonl`, plus `eval_stratified`).

## Results

### Pure Neural (`beam=4`, `test.jsonl`, `n=4,101`, no lexicon)

| Model | `AK-Freq` (`2,108`) | `AK-NEF` (`817`) | `AK-NEI` (`1,176`) | **Overall** | Top-4 | MRR | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `akshar_neural_modern.bin` | **81.17%** | **50.43%** | **52.13%** | **66.72%** | — | **0.744** | **3.74 ms** |
| `akshar_neural_fwd_retrained.bin` | 80.69% | **50.43%** | 51.11% | 66.18% | 84.47% | 0.740 | 3.87 ms |

### Hybrid (`beam=6`, 16-feat balanced ListNet, 1 thread)

#### `valid.jsonl` (`n=2,804`)

| Model | `AK-Freq` | `AK-Uni` | `IndicCorp` | `Wikidata` | **Pooled Top-1** | In@8 | In@50 | MRR | Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `akshar_neural_modern.bin` + bwd | **88.95%** | **82.44%** | 75.87% | **36.36%** | 78.82% | **98.57%** | **99.11%** | **0.872** | — |
| `akshar_neural_fwd_retrained.bin` + bwd (`W_NEW`) | 88.76% | 82.08% | **76.02%** | **36.36%** | **78.85%** | 98.32% | 99.07% | 0.871 | 27.98 ms |

*(With the old weights before refitting, retrained scored `78.57%` pooled on `valid.jsonl`.)*

#### `test.jsonl` (`n=4,101`)

| Model | `AK-Freq` (`2,108`) | `AK-NEF` (`817`) | `AK-NEI` (`1,176`) | Pooled NE (`1,993`) | **Pooled Top-1** | Top-3 | **In@8** | In@50 | **MRR** | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-neural `v9` (10.21 MB) | 84.91% (`87.05%` len) | 39.53% | 50.51% | 46.01% | 66.01% | 80.10% | 87.05% | 91.78% | 0.746 | **0.868 ms** |
| `akshar_neural_modern.bin` + bwd | **85.72% (`87.38%` len)** | **52.63%** | 58.50% | 56.10% | **71.32%** | 85.15% | 90.71% | **93.76%** | 0.788 | 23.82 ms |
| **Retrained + bwd (`W_NEW`)** | 85.48% (`87.33%` len) | 52.26% | **58.93%** | **56.20%** | 71.25% | **85.44%** | **91.05%** | 93.71% | **0.789** | 23.71 ms |
| Retrained fwd-only (`AKSHAR_NO_BWD=1`, `W_NEW`) | 85.58% (`87.43%` len) | 51.53% | 58.67% | 55.75% | 71.08% | **85.49%** | **91.10%** | 93.71% | 0.788 | **13.20 ms** |

#### `eval_stratified` (`n=173`)

| Stratum | `n` | Non-neural `v9` | `akshar_neural_modern.bin` + bwd | **Retrained + bwd (`W_NEW`)** |
| :--- | ---: | ---: | ---: | ---: |
| **OVERALL Valid-Top1 (Strict)** | 173 | 85.55% (78.03%) | 86.13% (76.88%) | **90.75% (82.08%)** |
| Popup@5 / InList@8 / Reach@50 | 173 | 98.84% / — / 99.42% | 95.95% / 97.69% / 99.42% | **99.42% / 99.42% / 99.42%** |
| MRR / KeystrokeRatio | 173 | — | 0.914 / 1.04x | **0.949 / 1.02x** |
| 1. Core Native Nepali | 31 | — | — | 87.10% (77.42% strict), 96.77% Popup@5 |
| 2. Agglutinative Inflected | 20 | — | — | 95.00% (85.00% strict), 100.00% Popup@5 |
| 3. Colloquial Social Media | 20 | 60.00% | 55.00% | **80.00%** (70.00% strict), 100.00% Popup@5 |
| 4a. Curated English Loanwords | 30 | — | — | 96.67% (83.33% strict), 100.00% Popup@5 |
| 4b. Unseen/OOV English | 30 | — | — | 93.33% (83.33% strict), 100.00% Popup@5 |
| 5. Homograph Collision Guard | 27 | 88.89% | 85.19% | 85.19% (81.48% strict), 100.00% Popup@5 |
| 6. Time, Units & Acronyms | 15 | — | — | 100.00% |

## Decision

**Promote `akshar_neural_fwd_retrained.bin` to `data/akshar_neural.bin` and update `DEFAULT_NEURAL_FUSION_WEIGHTS` to `W_NEW` on branch `neural-xlit`.** Keep `data/akshar_neural_modern.bin` as backup and keep non-neural `data/akshar.model` (`v9`) promoted and untouched.

Rationale:
- Wins on the selection split `valid.jsonl` (5-fold CV `79.39%` vs. `79.27%`; pooled `78.85%` vs. `78.82%`).
- Statistically tied on `test.jsonl` Top-1 (`71.25%` vs. `71.32%`, 3 words out of `4,101`) while **improving Top-3 (`+0.29 pp`), In@8 (`+0.34 pp`), Pooled NE (`+0.10 pp`), and MRR (`+0.001`)**.
- Decisively improves real-world Nepali typing on `eval_stratified` (**`90.75%` Valid-Top1 / `82.08%` Strict**, **`+4.62 pp` overall**, **`+25.00 pp` Colloquial**, `Popup@5: 99.42%`, `MRR: 0.949`, `KeystrokeRatio: 1.02x`).
- Notably, **`AKSHAR_NO_BWD=1`** with the retrained forward model achieves `71.08%` pooled (`85.58%` `AK-Freq`, `91.10%` In@8) at **`13.20 ms` mean** (`p50 12.11 ms`) — a practical lower-latency mode if ~13 ms is preferred over the extra `+0.45 pp` NE gain from the backward model.
