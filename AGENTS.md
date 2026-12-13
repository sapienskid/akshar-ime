# AGENTS.md — Akshar Nepali IME

Rust crate `akshar_ime` (lib entry `src/lib.rs`, public API `ImeEngine::get_suggestions` / `user_confirms`) + C IBus engine (`src/ibus_engine.c`) + browser WASM build (`packages/engine-wasm`, `packages/engine-js`). Module map: `src/core/` (decoder, engine, reranker, LM, unified container, shared lexicon), `src/fuzzy/`, `src/learning.rs`, `src/persistence.rs`, `src/c_api.rs` (native), `src/wasm.rs` (`wasm` feature).

**Scope: Nepali only.** The engine ships one language's priors. The phonetic core is still script-general and `LangCond` still conditions on a language tag, but that tag can only select Nepali, and the pipeline builds a single-language lexicon. Do not reintroduce per-language data paths or multi-language claims — the eight-language edition is retired and its numbers are historical (MANUAL §2.3).

## Commands (use the Makefile, not raw cargo)

- `make release` — builds Rust lib + C IBus engine. `make test` = `cargo test --release` (includes accuracy regression guard). Single test: `cargo test --release <name>`.
- `make check` — **required gate**: `cargo fmt --check` + `cargo clippy --release --all-targets -- -D warnings` + `cargo test --release` + `check-wasm`. Native-green does not imply wasm-green, so `make check-wasm` is not optional. Needs `rustup target add wasm32-unknown-unknown`.
- `make eval [SPLIT=valid|test] [K=8]` — runs the Nepali benchmark (`eval_langs` over `data/pairs/$(SPLIT).jsonl`). `make eval-session` measures cold vs. adaptive-learning session accuracy.
- `make train [PAIRS=500000] [EPOCHS=5]` — trains the engine. Writes `data/akshar.model` directly. `make model` (= `calibrate` then `promote`) calibrates blend weights and fits the size budget.
- `make data-prepare [ASSUME_SOURCE=AK-Freq]` → `make lexicon [LEXICON_ARGS="--max-words 700000"]` → `make train` → `make model` is the full from-scratch sequence; `ASSUME_SOURCE` is a **placeholder label only** — the cleaned splits dropped `source`, so the native/entity split is unrecoverable and every figure on `test.jsonl` is pooled across both. Each step is idempotent and independently re-runnable. Verified end-to-end at `--smoke` scale (`cargo run --release --bin train -- --smoke`, ~6s). **There is no `data-fetch` step** — the corpus and Aksharantar splits are vendored under `data/` (see `data/README.md`).
- `make wasm` — builds the WebAssembly package via `packages/engine-wasm/build.sh`.
- IBus deploy: `sudo make install` then `make restart-ibus` **without sudo**. CI needs `libibus-1.0-dev libjansson-dev` and runs `make release`.

## Data and models — gitignored, absent on fresh clones

- `data/` is fully gitignored (only `data/README.md` tracked). Corpora and model files are not committed; models ship via `make release-upload TAG=vX.Y.Z` (attaches to a GitHub release).
- Data/model absence fallback: when `data/` is missing, `load_model_or_default` starts cleanly with an empty model and `tests/accuracy_regression.rs` skips (does not fail) without model + dataset. (Note: no `build.rs` exists; unified `data/akshar.model` carries all real weights.)
- Never delete or clobber existing datasets in `data/`. Deletions under `data/` are final.

## Gotchas

- Ablation/debug env flags live in `src/core/mod.rs`: `AKSHAR_NO_TRIGRAM`, `AKSHAR_NO_TRIE_UNION`, `AKSHAR_NO_SPARSE`, `AKSHAR_NO_RERANK`, `AKSHAR_NO_VARIANTS`, `AKSHAR_NO_PHONETIC_KEY`, `AKSHAR_NO_MULTI_KEY`, `AKSHAR_NO_ENGLISH_CANDIDATES`, `AKSHAR_NO_EOW`, `AKSHAR_GAMMA`, plus `AKSHAR_BEAM` (default 24), `AKSHAR_CACHE_SIZE`, `AKSHAR_DATA_DIR`, `AKSHAR_RERANK_DEPTH` (default 64), `AKSHAR_PHON_MIN_LEVEL` (default 12), `AKSHAR_USER_TRIE_BASE`, `AKSHAR_FUZZY_BASE` (see `engine.rs`, `reranker.rs`). Score-band order for personal adaptation: user-trie base (900k) > unified reranker (0..800k) > fuzzy base (600k - 150k*d, D18 resolved) > completions (500k).
- Pinned wasm deps: `wasm-bindgen =0.2.100`, `web-sys =0.3.77`; `packages/engine-wasm/build.sh` installs exactly `wasm-bindgen-cli 0.2.100 --locked`. Do not bump one without the other.
- `docs/MANUAL.md` is the source of truth (theory, module map, eval method, defect register §17). Always treat it as pure markdown. Trust `Makefile`/code over prose when they conflict.
- **Log experiments in `docs/experiments/YYYY-MM-DD-<slug>.md`.** Record the question, the method, the numbers, and the decision taken. Cite them from MANUAL rather than restating figures there, so a paper can trace a claim back to the measurement that produced it. If an experiment contradicts something already written in MANUAL, correct MANUAL and say which claim changed — do not quietly overwrite a number.

## Current benchmark & state (2026-12-13, E1–E9 landed)

- Experiment logs: `docs/experiments/2026-11-25-e1-runtime-bugfixes.md`, `e2-em-aligner-kn-reverse-prior.md`, `e3-unified-reranker.md`, `e4-decoder-astar-latency.md`, `2026-11-25-e5-e6-english-ne-submodel.md`, `2026-12-07-glides-chandrabindu-canonical-merge.md`, `2026-12-13-context-english-g2p-oov-blend.md`.
- Promoted Nepali-only `UnifiedModel` v9 (`data/akshar.model`, 10.21 MB, 700k lexicon + 0.16 MB English/NE bigram EM sub-model, 1 thread, default language-aware `nep` head): **66.01% pooled top-1, 80.10% top-3, 84.15% top-5 (4t), 87.05% in-list@8, 91.78% reachable@50, 0.868 ms mean**, `AK-Freq` **84.91%** strict (`87.05%` lenient, `95.83%` in@8, `96.92%` reach@50), `AK-NEF` **39.53%** (`72.71%` in@8), `AK-NEI` **50.51%** (`81.29%` in@8), `valid.jsonl` **70.19% pooled top-1 / 95.54% in-list@8 / 97.82% reach@50**, `eval_session` **80.72% cold / 98.20% overall**, `eval_stratified` **85.55% Valid-Top1** (`78.03%` strict, `98.84%` Popup@5, `99.42%` Reach@50). Historical pre-E1 baseline was 60.35% / 78.32% / 84.00% (v1.3.0 was 62.03% / 80.74% / 87.03%; E4 was 65.84% / 85.93% / 91.00%; E6c was 65.86% / 86.54% / 91.54%; E7 was 65.84% / 86.71% / 91.73%).
- **D25 & D18 are resolved.** Cold-start candidate sources (`decode_union`, `PhoneticKeyIndex`, morphology, English G2P + `eng_translit` sub-model) fuse inside one 49-feature regularized log-linear reranker (`gamma = 0.6`, adaptive `>= 0.85` on OOV English `eng_ortho >= 0.20 && max_log_freq < 2.5`), with backward dead-end lattice pruning, shared edge construction, query-gated English margins (`eng_ortho >= 0.15`), selective `ee/oo` + stalled fallback (`saathee -> साथी`), canonical `decode_union` merge, retrieval-only `y`-glide/chandrabindu/`ह`-elision index keys, `colloquial_alt_roman` emission repair, and morphosyntactic `set_context_word` agreement wired across C/IBus/WASM.
- Remaining error budget on `test.jsonl` (4,101): **8.22% generation gap** (unreachable at 50) and **25.77pp ranking headroom** (top-1 -> reachable@50). Next potential frontier if extending further: factored akshara emissions/LM or static corpus word-bigram context.
