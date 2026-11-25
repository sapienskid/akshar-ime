# Experiment 5–6: Default Language Unification, English/NE Rules & Sub-Model (`UnifiedModel` v9)

**Date:** 2026-11-25  
**Artifact:** `data/akshar.model` (`v9`, `10.21 MB`, `49` dense features, `0.16 MB` English/NE EM bigram sub-model, `gamma_auto = 0.8`, `gamma_lang = [0.6]`).  
**Baseline:** E4 (`exp_e3v5_cal.model`, `10.05 MB`, `65.84%` top-1 / `85.93%` in@8 / `91.00%` reach@50 on `test.jsonl`).

## Question

On E4, `77%` of all `test.jsonl` misses (`1,079 / 1,401`) sit in named entities (`AK-NEF` `37.94%`, `AK-NEI` `51.36%`), even though `85.10%` of named entities are reachable@50 — and default single-language `make eval` (without `--lang-aware`) still suffered a `-2.17pp` penalty (`63.67%` vs `65.84%`). Can we eliminate the language-blind penalty by default, expand English/NE rule coverage, and train a lightweight specialized English/NE statistical sub-model that breaks NE generation and ranking headroom without degrading native `AK-Freq` (`84.72%`), `<= 15 MB` size, or `< 1 ms` latency?

## Changes Implemented

### E5a — Default Single-Language Unification & English/NE Rule Expansion
1. **`src/core/engine.rs`**: Set `language: (langs.len() == 1).then_some(0)` in `ImeEngine::from_unified` so single-language Nepali containers automatically use the `nep` Daumé residual head (`dense_lang_weights[0]`, `gamma_lang[0]`, and tagged sparse slots) by default without requiring CLI `--lang-aware`.
2. **`src/core/english_phonetic.rs`**:
   - Added `is_english_le_stem` guarding `-lle/-ble/-dle/-gle/-kle/-ple/-tle/-zle/-dale/-vale/-oole` from fake Nepali `-le` postposition splits (`danville -> दानवीलले`).
   - Added Western toponym/surname suffix patterns (`-ville -> भिल`, `-dale -> डेल`, `-vale -> भेल`, `-field`, `-ford`, `-wood`, `-land`, `-stone`, `-bridge`, `-burgh`, `-borough`, `-mond`, `-ton`, `-son`, `-ley`), `VV+C+e` silent-e (`poole -> पूल`, `claire -> क्लेयर`), `"mc" -> "म्याक"`, doubled English consonant collapse (`ll/pp/rr/...`), closed-`u -> अ`, short-`o` before `r`, open-`a -> े` before `C+e/i`, and `oo -> ू` variant.
3. **`src/core/english_loanword_upgrade.rs`**: Expanded `english_orthographic_score` (`'v'`, `'x'`, doubled consonants, English toponyms, `C+V+C+e`), reused `is_english_le_stem`, and ordered full-word English candidates before 2-char suffix splits (`-le`, `-ma`, `-ko`, `-ka`, `-ki`).

### E6 — Compact English/NE Sub-Model (`UnifiedModel` v9, `DENSE_DIM = 49`)
1. **`src/core/unified.rs`**: Added `UNIFIED_VERSION = 9` and `UnifiedModelV9` appending `eng_translit: Option<TranslitModel>` via `EncodedTranslit` (backwards-compatible with v1–v8).
2. **`src/core/decoder.rs`**: Factored `score_aksharas_with_table`; added `eng_emit` & `eng_lm` fields to `DecodedCandidate`.
3. **`src/core/reranker_weights.rs` & `src/core/reranker.rs`**: Expanded `DENSE_DIM = 49` adding within-query relative English margin/advantage features `feats[45..48]`, strictly **query-gated** in E6c to `eng_query = has_eng_model && ctx.eng_ortho >= 0.15`:
   - `45`: `(eng_emit - min_eng_emit) / r_len` (`w = +0.201`)
   - `46`: `(eng_lm - min_eng_lm) / ak_count` (`w = -0.085`)
   - `47`: `(emit - eng_emit) / r_len` (`w = +0.066`)
   - `48`: `feats[47] * eng_ortho` (`w = +0.300`)
4. **`src/core/engine.rs`**: Loaded `eng_decoder` with `beam_width = 8`; in `collect_unified_candidates`, runs `eng_dec.decode_detailed(roman, 8)` when `phon_exact.is_empty() || eng_ortho >= 0.15`, and skips `eng_dec.score_candidate_with_table` entirely when `eng_ortho < 0.15` to keep 1-thread latency `< 0.90 ms`.
5. **`src/bin/train/train.rs`, `calibrate_blend.rs`, `probe_model.rs`**: Added `is_english_ne_pair` (Wikidata + clean English-orthography IndicCorp pairs without Nepali postpositions `-haru/-bata/-sanga/-dekhi/-bhitra/-mathi/-pachhi/-lai`); Phase 1b trains `eng_model` (`53,695` pairs from `em_range`, `2,509` aksharas, `3,985` chunks, bigram-only LM = `0.16 MB`, `2.53 s`); Phase 3 trains on a `50% attested (250k) / 40% native-OOV (200k) / 10% eng/NE (50k)` pool with `LANG_DROPOUT = 0.2`.

## Experiment Progression (`test.jsonl`, `n = 4,101`, 1 thread)

| Iteration | Key Configuration | Pooled@1 | `AK-Freq` | `AK-NEF` | `AK-NEI` | In@8 | In@50 | Mean (ms) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E4 baseline | Default `make eval` (blind `language=None`) | 63.67% | — | — | — | — | — | ~0.75 | Required `--lang-aware` |
| E4 (`--lang-aware`) | Committed v8 model (`exp_e3v5_cal.model`) | 65.84% | **84.72%** | 37.94% | **51.36%** | 85.93% | 91.00% | 0.712–0.785 | Base comparison |
| E5a (v8 model) | Default `language=Some(0)` + G2P/ortho rules | 65.89% | **84.72%** | 38.19% | **51.36%** | 86.03% | 91.15% | ~0.78 | `eval_stratified` 80.92%→83.82% |
| E6a (`cal_nat`, `gamma=0.7`) | Ungated `feats[45..48]`, 40/35/25 pool, `lang_dropout=1.0` | 64.55% | 83.21% | 37.33% | 50.00% | 86.76% | 91.86% | 0.891 | Raw `eng_lm` diluted `feats[5]` (`-1.07→-0.59`); `in@8 +53/-23` |
| E6a (`cal_all`, `gamma=1.0`) | Same E6a weights calibrated on all `valid` | 64.42% | 82.40% | **39.17%** | 49.74% | **86.95%** | **91.90%** | 0.923 | `AK-NEF in@8 +38/-8` (`p=1.90e-5`) |
| E6b (`cal_nat`, `gamma=0.7`) | Gate `eng_ortho>=0.20 \|\| max_log_freq<2.4`, `lang_dropout=1.0` | 64.33% | 83.40% | 36.84% | 49.23% | 86.15% | — | 1.065 | `max_log_freq<2.4` still fired on 70% queries + missing Daumé residual |
| E6c (`cal_all`, `gamma=0.9`) | Relative `eng_ortho>=0.15` gate + `LANG_DROPOUT=0.2` + 50/40/10 | 65.20% | 83.73% | 37.94% | 50.94% | **87.03%** | — | 1.089 | Top-3 `80.52%`, `W/L@8 +56/-15` (`p=2.06e-6`) |
| **E6c Final (`beam=8`, `cal_nat`)** | **Same E6c (`gamma=0.6`), `eng_decoder beam=8`, gated scoring** | **65.86%** | 84.63% | **38.92%** | 50.94% | **86.54%** | **91.54%** | **0.873–0.915** | **Promoted to `data/akshar.model` (`10.21 MB`)** |

## Paired Significance & Auxiliary Benchmarks (Promoted `data/akshar.model` vs. E4)

- **McNemar on `test.jsonl` (n = 4,101, 1 thread):**
  - **Top-1:** `65.84% -> 65.86%` (`+37 / -36`, `p = 1.00`); `AK-NEF` `+0.98pp` (`+15 / -7`, `p = 0.134`), `AK-Freq` `+7 / -9` (`p = 0.804`).
  - **In-List@8:** `85.93% -> 86.54%` (`+0.61pp`, **`+34 / -9`, `p = 2.52e-04`**): `AK-NEF` **`71.11%`** (`+20 / -4`, `p = 1.54e-03`), `AK-NEI` **`81.04%`** (`+12 / -3`, `p = 3.52e-02`).
  - **Top-3:** `79.81%`, **Reach@50:** `91.54%` (`+0.54pp`; Named Entities `85.10% -> 86.15%`), **MRR:** `0.735`.
  - **Latency (1 thread):** `0.873–0.915 ms` mean, `0.791–0.835 ms` p50, `1.512–1.595 ms` p95, `2.155–2.224 ms` p99.
- **`valid.jsonl` (n = 2,804, 1 thread):** `70.22%` pooled Top-1, `88.84%` Top-3, `95.40%` In-List@8, `97.72%` Reach@50, `0.801` MRR; `AK-Freq 86.86%` (`97.90%` in@8), `AK-Uni 81.72%`, `IndicCorp 64.50%` (`94.97%` in@8).
- **`eval_session` (n = 20,000):** Cold **`80.67%`** (`+0.35pp` over E4 `80.32%`), 2nd `99.62%`, overall session **`98.20%`**.
- **`eval_stratified` (n = 173):** Valid-Top1 **`84.97%`** (`Strict 77.46%`, **`+4.62pp`** over E4 `80.35%`), Popup@5 `98.27%`, InList@8 `98.84%`, Reach@50 `98.84%`, MRR **`0.914`**, KeystrokeRatio `1.03x`.

## Key Takeaway & Decision

1. **Daumé residual regularization matters even with one language:** `LANG_DROPOUT = 0.2` produces a genuine regularized residual ensemble (`dense + dense_lang_weights[0]`, `sparse + nep_sparse`); setting `lang_dropout = 1.0` consistently cost `~1.3–1.5pp` on `AK-Freq`.
2. **Never feed raw bigram LM features across non-target queries:** Only query-gated (`eng_ortho >= 0.15`), within-query-relative `eng_translit` margins keep `trigram LM` & `heur_rank` intact on Nepali words while recovering Western/English NE spellings (`summerville`, `vineland`, `provo`, `denver`, `bossier`, `sayreville`, `oakley`).
3. **Promote `exp_e6c_cal_nat.model` (`v9`, `10.21 MB`) to `data/akshar.model`**, keeping `eng_decoder beam = 8` and query-gated scoring.
