# Akshar Nepali IME

Fast, lightweight, and intelligent phonetic Input Method Engine (IME) for **Nepali**.

Akshar converts Roman-script typing into Devanagari. One unified phonetic transducer, an orthographic syllable language model, and a frequency-ranked lexicon of 700,000 Nepali words. You type `namaste`, it offers `नमस्ते`.

![CI](https://github.com/sapienskid/akshar-ime/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## Scope

**Nepali only.** The engine ships one language's priors. The phonetic core is
still script-general, but the vocabulary, frequency tables and benchmarks are
Nepali's. Earlier versions were multi-language across eight Devanagari
languages; that edition was retired when its per-language corpora were dropped
and it can no longer be rebuilt. `docs/MANUAL.md` §2.3 keeps its numbers,
marked historical.

---

## Key Features

* **No Neural Network at Runtime:** Built on an Expectation-Maximization (EM) source-channel model over orthographic syllables, a modified Kneser-Ney syllable language model, and a linear discriminative reranker. Inference uses position-synchronous beam search and dot products — no GPU, no PyTorch/ONNX runtime.
* **Compact & Fast:** **10.21 MB** unified desktop model (`data/akshar.model` v9) covering 700,000 Nepali words plus a 0.16 MB English/NE bigram sub-model. Mean query latency is **0.87–0.93 ms** on a standard CPU.
* **Adaptive Learning:** The engine learns from user confirmations (`user_confirms`), caching personal vocabulary and frequent spellings.
* **Linux Desktop & WebAssembly:** Native C IBus integration for Linux desktops (`devanagari-smart`) alongside a WebAssembly target for browser integration.

---

## Measured Accuracy

Held-out Aksharantar Nepali test split (`data/pairs/test.jsonl`, 4,101 cases; pooled over common words and named entities — see `data/README.md` and `docs/MANUAL.md` §2.3 for strata details):

| Metric | Result | Description |
| :--- | ---: | :--- |
| **Top-1 (Pooled / `AK-Freq`)** | **66.01% / 84.91%** | First suggestion correct, cold, no memory between queries (`AK-Freq` lenient: **87.05%**) |
| **Top-3 (Pooled / `AK-Freq`)** | **80.10% / 94.02%** | Correct candidate in the top 3 |
| **Top-5 (Pooled / `AK-Freq`)** | **84.15% / 95.26%** | Correct candidate in the top 5 |
| **In-List@8 (Pooled / `AK-Freq`)** | **87.05% / 95.83%** | Correct candidate in the top 8 |
| **Reachable@50 (Pooled / `AK-Freq`)** | **91.78% / 96.92%** | Ceiling for the current candidate generator — see below |
| **Adaptive Session (`eval_session`)** | **80.72% cold / 98.20% overall** | Corpus-frequency-weighted 20,000-draw session (`99.62%` on 2nd encounter) |
| **Stratified Suite (`eval_stratified`)** | **85.55% Valid-Top1** | 173 cases across 7 strata (**78.03%** strict, **98.84%** Popup@5, **99.42%** Reach@50) |

`reachable@50 = 91.78%` is the current ceiling on top-1 without expanding candidate generation: **8.22%** of test queries never surface the target word in the top 50, while **25.77pp is pure ranking headroom**. `docs/MANUAL.md` §2.3 and `docs/experiments/` hold the full per-stratum breakdowns and historical baselines.

> **Branch note (`neural-xlit`):** This branch keeps `data/akshar.model` (`v9`) intact and adds an optional, strictly Nepali-only, pure-Rust INT8 neural sidecar (`src/core/neural.rs`, `AKNEUR02`, 3.0 MB forward + 1.2 MB backward, runtime AVX2+FMA) fused via a balanced 16-feature ListNet reranker. When the sidecar binaries are absent (or `AKSHAR_NO_NEURAL=1`), the engine falls back cleanly to `v9` above. With the sidecar loaded (`beam=6`, 1 thread): `test.jsonl` **71.25%** pooled (**85.48%** `AK-Freq`, **56.20%** NE, **91.05%** In@8, **93.71%** In@50, `23.71 ms`; `AKSHAR_NO_BWD=1`: **71.08%** at `13.20 ms`), `valid.jsonl` **78.85%** pooled, and `eval_stratified` **90.75%** Valid-Top1 (**82.08%** strict, **99.42%** Popup@5, **80.00%** Colloquial). See [`docs/experiments/2026-12-22-retrained-fwd-ab-eval.md`](docs/experiments/2026-12-22-retrained-fwd-ab-eval.md) and prerelease `neural-xlit-2026-12-22`.

---

## Quick Start

### Build & Install (Linux / IBus)

```sh
# 1. Build release artifacts (Rust library + C IBus engine)
make release

# 2. Install to system IBus directories
sudo make install

# 3. Reload your IBus daemon (WITHOUT sudo)
make restart-ibus
```

Then open **Settings > Keyboard > Input Sources** and add
**Nepali — नेपाली (Akshar)**.

> **The engine needs `data/akshar.model` to be useful.** Without it,
> `ImeEngine` falls back to a small built-in default model. Release downloads
> ship the trained model as a separate asset; install it as
> `/usr/share/akshar-ime/akshar.model`, or point `AKSHAR_DATA_DIR` at a
> directory containing it.

### Rust Library Usage

```rust
use akshar_ime::ImeEngine;

let mut engine = ImeEngine::new();

// Transliterate Roman input to Devanagari
let suggestions = engine.get_suggestions("namaste", 5);

// Adaptive learning on user selection
engine.user_confirms("namaste", "नमस्ते");
```

---

## Developer Guide

For prerequisites, environment setup, and coding conventions, see
**[`CONTRIBUTING.md`](CONTRIBUTING.md)**.

### Common Developer Commands

```sh
make release      # Build Rust library and C engine in release mode
make debug        # Fast debug build
make test         # Run test suite and regression guards
make check        # Required gate: cargo fmt + clippy -D warnings + tests + wasm check
make wasm         # Build WebAssembly package
make eval         # Run the Nepali benchmark evaluation
```

### Reproducing the Model from Scratch

The pipeline needs two inputs, both described in
[`data/README.md`](data/README.md): `data/nepali_corpus.txt` (1.80 GB) and
`data/aksharantar/nep_{train,valid,test}.json`. `data/` is gitignored, so place
those two before starting.

```sh
make data-prepare ASSUME_SOURCE=AK-Freq          # -> data/pairs/*.jsonl
make lexicon LEXICON_ARGS="--max-words 700000"   # -> data/lexicon.bin (4.5 MB)
make train                                      # -> data/akshar.model
make model                                      # calibrate + prune (10.21 MB)
make eval SPLIT=test                             # score the benchmark
```

There is no `data-fetch` step: the corpus and the Aksharantar splits are
vendored locally, and the scripts that used to fetch the other seven languages
have been removed.

---

## Documentation

* **[`docs/MANUAL.md`](docs/MANUAL.md)** — mathematical formulations, phonetic algorithms, module architecture, evaluation methodology, and the defect register (§17).
* **[`docs/experiments/`](docs/experiments/)** — dated experiment logs: question, method, numbers, and the decision taken.
* **[`data/README.md`](data/README.md)** — corpus and dataset provenance, sizes, checksums, and what is gitignored.
* **[`CONTRIBUTING.md`](CONTRIBUTING.md)** — developer setup, code standards, and PR workflows.
* **[`CHANGELOG.md`](CHANGELOG.md)** — version history and defect resolutions.

---

## License

MIT.