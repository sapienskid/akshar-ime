# Experiment 8–9: Phase-3 Reranker Audit, Morphosyntactic Context, and OOV-English Adaptive Blend

**Date:** 2026-12-13  
**Artifact:** `data/akshar.model` (`v9`, `10.21 MB`, weights unchanged; runtime improvements across `context.rs`, `engine.rs`, `reranker.rs`, `english_phonetic.rs`, `english_loanword_upgrade.rs`, `c_api.rs`, `ibus_engine.c`, `wasm.rs`, and `train.rs` sign constraints).  
**Baseline:** E7 (`65.84%` pooled Top-1 / `79.93%` Top-3 / `84.91%` `AK-Freq` / `38.56%` `AK-NEF` / `50.60%` `AK-NEI` / `86.71%` In-List@8 / `91.73%` Reach@50 on `test.jsonl`; `80.67%` cold / `98.20%` overall on `eval_session`; `85.55%` Valid-Top1 on `eval_stratified`; `69.90%` pooled Top-1 on `valid.jsonl`).

## Questions & Findings

1. **Reranker normalization & Phase-3 audit (E8 negative result):**
   - Inspecting `data/akshar.model` via `probe_model --inspect` showed `DenseNorm::z` (`±8.0` clamp) saturating `feat[06]` (`log1p_freq`, `mean=0.121, std=0.683`) above `level >= 65` and `dense_lang_weights[0]` drifting past `train.rs` shared-only constraints (`eff[44] = +1.722`, `eff[45] = +0.206` backwards on `eng_emit`, `eff[47] = -0.004`).
   - Adding `freq_margin` / `rel_log_freq` (`51`–`52` dims) and clamping `eff[44]` (`0.25`–`0.90`) improved `eval_stratified` (up to `87.86%` Valid-Top1 at `70/20/10`) and `AK-NEF`/`AK-NEI` In-List@8 (`86.95%`), because 40% `native-OOV` Phase-3 pairs still pushed frequency features toward their floors, trading `-0.5pp` to `-1.15pp` on `eval_session` cold (`80.67% -> 79.52–80.15%`) and `AK-Freq`. We therefore reverted the `DENSE_DIM > 49` churn and retained `data/akshar.model`'s crisp native priors, keeping monotonic effective-weight bounds (`eff[45] <= -0.05`, `eff[46] <= -0.02`, `eff[47] >= 0.05`, `eff[48] >= 0.15`) in `src/bin/train/train.rs`.
2. **Morphosyntactic & frontend context wiring:**
   - `ImeEngine::prev_word` and `set_context_word` were recorded but never read during suggestion ranking, `reset_learned_state` did not clear `prev_word`, and neither `c_api.rs`/`ibus_engine.c` nor `wasm.rs` invoked `set_context_word`.
   - Added `nepali_context_delta(prev, candidate)` in `src/core/context.rs` for first-person (`म`), second-person (`तिमी`), plural (`हरू`/`हामी`/`तिनीहरू`/`उनीहरू`/`ती`/`यी`), and honorific (`तपाईं`/`उहाँ`/`हजुर`) agreement within `s_top - s <= 0.65`, synced `set_context_word` with `ContextModel::set_prev_word_id` and sentence-boundary clearing (`।`/`?`/`!`/`.`), and wired FFI + IBus + WASM (`confirm` and `setContextWord`). Cold isolated-word benchmarks remain unchanged (`prev_word == None`).
3. **Named-entity / English G2P fixes & OOV-English adaptive blend (E9):**
   - `english_phonetic.rs` mapped word-initial `"er"` / `"ir"` / `"ur"` directly to `"र"` without an initial vowel (`ernst -> रनस्ट` instead of `अरनस्ट`), `transduce_english_stem_fallback` in `english_loanword_upgrade.rs` lacked doubled-consonant collapse (`डानभिलल`, `वेललिङटोन`), and `english_orthographic_score` missed `"mc"` + consonant (`mcdonald`) and `"-son"` / `"-ley"` (`dodson`, `tinley`).
   - Because `eval_langs` showed `gamma = 0.6` is optimal for Nepali and lexicon-attested loanwords (`AK-Freq`, `eval_stratified` 4a) while OOV English/NE queries (`eng_ortho >= 0.20` and `max_log_freq < 2.5`) have zero lexicon frequency guidance inside `heuristic`, `reranker.rs::rerank_with_norm` raises `base_gamma` to `base_gamma.max(0.85)` specifically on un-overridden queries where `base_gamma > 0.0 && ctx.eng_ortho >= 0.20 && ctx.max_log_freq < 2.5`.

## Final Results (`data/akshar.model` v9, 1 thread unless noted)

| Suite | Metric | E7 Baseline | Post-E9 | Delta |
| :--- | :--- | ---: | ---: | ---: |
| **`test.jsonl`** (`n=4,101`) | Pooled Top-1 / Top-3 / Top-5 (4t) | 65.84% / 79.93% / 83.91% | **66.01% / 80.10% / 84.15%** | **+0.17pp / +0.17pp / +0.24pp** |
| | In-List@8 / Reach@50 / MRR | 86.71% / 91.73% / 0.736 | **87.05% / 91.78% / 0.738** | **+0.34pp / +0.05pp** |
| | `AK-Freq` Top-1 (Lenient) | 84.91% (87.00%) | **84.91% (87.05%)** | **0.00pp (+0.05pp)** |
| | `AK-NEF` Top-1 / In@8 / Reach@50 | 38.56% / 71.60% / 84.33% | **39.53% / 72.71% / 84.70%** | **+0.97pp / +1.11pp / +0.37pp** |
| | `AK-NEI` Top-1 / In@8 | 50.60% / 80.87% | 50.51% / **81.29%** | -0.09pp / **+0.42pp** |
| | Named Entities Pooled Top-1 / In@8 | 45.66% / 77.07% | **46.01% / 77.77%** | **+0.35pp / +0.70pp** |
| | Latency (1t mean / p50 / p99) | 0.943 / 0.846 / 2.321 ms | **0.868 / 0.781 / 2.127 ms** | **-0.075 ms faster** |
| **`valid.jsonl`** (`n=2,804`) | Pooled Top-1 / In@8 / Reach@50 / MRR | 69.90% / 95.40% / 97.79% / 0.799 | **70.19% / 95.54% / 97.82% / 0.801** | **+0.29pp / +0.14pp / +0.03pp** |
| **`eval_session`** (`n=20,000`) | Cold / Overall | 80.67% / 98.20% | **80.72% / 98.20%** | **+0.05pp / 0.00pp** |
| **`eval_stratified`** (`n=173`) | Valid-Top1 (Strict) / Reach@50 | 85.55% (78.03%) / 99.42% | **85.55% (78.03%) / 99.42%** | 0.00pp |

## Decision

Promote the morphosyntactic context wiring, English G2P/orthographic fixes, OOV-English adaptive gamma (`eng_ortho >= 0.20 && max_log_freq < 2.5 -> max(0.85)`), `train.rs` monotonic English-feature bounds, and regenerated `packages/engine-wasm/pkg` (`wasm-bindgen 0.2.100`).
