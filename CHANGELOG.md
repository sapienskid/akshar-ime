# Changelog

## 1.4.0 (Unreleased / 2026-12-13) — Akshara Phonetic EM, Unified 49-Feature Reranker, English/NE Sub-Model (v9), Morphosyntactic Context, & OOV-English Adaptive Blend

### Core & Training Improvements (Experiments E1–E9)

- **Zero-retrain correctness fixes (E1):** Fixed UTF-8 panic in `collapse_key`, preserved `"ng"` vs `"n"`, nukta handling and `ॅ`/`ॉ` in `project_devanagari`, removed vowel-less `skeleton` pollution from `PhoneticKeyIndex::build`, deduplicated `strip_roman_suffixes` by `(rsuf, dsuf)`, fixed inverted word-final schwa rule in `multi_key_generator`, fixed premature postposition return (`google`, `mobile`, `danville`) and `"gl"` typo in `english_phonetic`, fixed `ContextModel` bigram count-1 boost, cached env vars via `OnceLock`, and fixed Stage-6 negative bonus / user-trie band clamping.
- **Akshara-level phonetic DP, KN normalization, & reverse-index prior (E2):** Replaced `align_emissive` in `em_trainer` with stack-allocated akshara phonetic Viterbi DP (`align_aksharas_dp`), seeded colloquial variants cleanly, normalized EM M-step `prior_mass`, fixed Kneser-Ney `discount_for(0)` / clamping / per-`b` `p_cont`, preserved `lexicon.entries()` aksharas in Phase 4 pruning, sorted `reverse[chunk]` truncation by `-log P(chunk | a) + 0.85 * unigram_kn(a)` (`MAX_AKSHARAS_PER_CHUNK = 24`), and set `prune_lm --trigram-threshold 1e-4` **before** `calibrate_blend`.
- **Unified multi-source reranker (E3):** Expanded dense reranker features (length-normalized `emit`/`lm`, margins, `akshara_per_roman` replacing collinear `rank_pct`, `in_core_vocab`, `kappa_exact`, `kappa_edit_norm`, `colloquial_exact`, `matra_fidelity`, `vowel_length_match`, `english_ortho_x_eng`, 5 provenance flags), bounded sparse templates (`1..7` + `11`), O(1) `chunk_id` lookup, `QueryChunkTable` + `score_candidate_with_table`, shared `collect_unified_candidates`, balanced attested/OOV Phase-3 training (`gamma = 0.6`), eliminating cold-start `u64` band cliffs and Stage-6 hacks.
- **Sub-millisecond lattice & frontend hygiene (E4 / Step 5):** Shared `edges_by_pos` + `compute_backward_min_emit` dead-end pruning across `decode_union`, `FxHashMap` reverse lookup, stack-allocated candidate Viterbi DP, zero-alloc ASCII `lookup_fuzzy`, `DECODER_BEAM = 24`, `DEFAULT_RERANK_FULL_DEPTH = 64`, `AKSHAR_PHON_MIN_LEVEL = 12` default, selective `"ee"`/`"oo"` + stalled fallback resolving D25 (`saathee -> साथी`), bracketed special-token wrappers (`"(10am)" -> "(१० AM)"`), and `akshar-ime.js` `keyup` listener cleanup.
- **Default language unification, English/NE rules & `UnifiedModel` v9 sub-model (E5–E6):** Set default `language = Some(0)` for single-language containers (eliminating the `-2.17pp` blind default gap); added `is_english_le_stem` (`-lle/-ble/.../-ville`), Western toponym suffixes (`-ville/-dale/-vale/-field/-ford/-wood/-ton/-son/-ley`), `"mc -> म्याक"`, `VV+C+e` silent-e, doubled English consonant collapse, closed-u/open-a/short-o rules, and expanded `english_orthographic_score`; bumped `UnifiedModel` to v9 appending a `0.16 MB` English/NE bigram EM sub-model (`53,695` clean Wikidata/English pairs, runtime `beam = 8`, scoring gated to `eng_ortho >= 0.15`) and expanded `DENSE_DIM = 49` with query-gated relative English emission/LM margins.
- **Canonical `decode_union` merge, glide/chandrabindu/`ह`-elision retrieval, & colloquial emission repair (E7):** Deduplicated `decode_in_words_detailed_with_edges` by `dev`, updated `decode_union` to merge `in_words` by minimum `(emit + lm * lm_weight)`, added canonical `score_candidate_with_table` repair when `c.lm > 25.0`, fixed `PhoneticKeyIndex::build` `[String; 4]` overflow and duplicate bucket insertions, added retrieval-only `project_index_keys` for intervocalic `y`-glides before `ए/इ/ई` (`bhayeko -> भएको`, `aaye -> आए`), omitted chandrabindu `ँ` (`naya -> नयाँ`, `farkada -> फर्कँदा`), and matra-bearing medial `ह`-elision (`aile -> अहिले`), and added `colloquial_alt_roman` emission repair (`[aeiou]y[eai]` / `aa`) on `SRC_PHON_EXACT | SRC_MORPH` candidates.
- **Morphosyntactic context, English G2P fixes, & OOV-English adaptive blend (E8–E9):** Wired `set_context_word` / `nepali_context_delta` (`म`, `तिमी`, plural `हरू`/`हामी`, honorifics, sentence-boundary clearing) across `engine.rs`, `c_api.rs`, `ibus_engine.c`, and `wasm.rs` (including regenerated `packages/engine-wasm/pkg` with pinned `wasm-bindgen 0.2.100`); fixed word-initial `"er"/"ir"/"ur"` (`ernst -> अरनस्ट`) in `english_phonetic`, collapsed doubled consonants in `transduce_english_stem_fallback`, added `"mc"`/`"-son"`/`"-ley"` orthographic cues, enforced monotonic effective English-feature bounds in `train.rs`, and added query-adaptive OOV-English blend (`eng_ortho >= 0.20 && max_log_freq < 2.5 -> max(0.85)`) in `reranker.rs`.

### Measured Results (`data/akshar.model` v9, 10.21 MB, 1 thread)

- **Held-out Test (`test.jsonl`, n = 4,101):** Pooled Top-1 `62.03% ->` **`66.01%`** (`+3.98pp` vs v1.3.0), Top-3 `74.71% ->` **`80.10%`**, Top-5 **`84.15%`** (4 threads), In-List@8 `80.74% ->` **`87.05%`** (`+6.31pp` vs v1.3.0), Reach@50 `87.03% ->` **`91.78%`**, MRR `0.689 ->` **`0.738`**; `AK-Freq` **`84.91%`** (`87.05%` lenient, `95.26%` top-5, `95.83%` in@8, `96.92%` reach@50), `AK-NEF` **`39.53%`** (`72.71%` in@8), `AK-NEI` **`50.51%`** (`81.29%` in@8), Named Entities Pooled **`46.01%`** (`77.77%` in@8). Single-thread latency: **`0.868 ms`** mean (`p50 0.781 ms`, `p99 2.127 ms`).
- **Validation (`valid.jsonl`, n = 2,804):** Pooled Top-1 **`70.19%`**, Top-3 **`88.84%`**, In-List@8 **`95.54%`**, Reach@50 **`97.82%`**, MRR **`0.801`**; `AK-Freq` **`86.86%`** (`98.10%` in@8), `AK-Uni` **`81.36%`**, `IndicCorp` **`64.50%`** (`95.12%` in@8).
- **`eval_session` (`n=20,000`):** **`80.72%` cold / `99.62%` 2nd / `98.20%` session overall**. **`eval_stratified` (`n=173`):** **`85.55%` Valid-Top1** (`78.03%` strict), **`98.84%` Popup@5**, **`98.84%` InList@8**, **`99.42%` Reach@50**, **`0.920` MRR**.

## 1.3.0 — Code-mixed input, times, units and acronyms

The Nepali decoder is unchanged. This release adds the candidate sources a real
keyboard needs around it, removes one that did not pay for itself, and makes
every new source ablatable from the shipped binary.

### New behaviour

- **Time, units and acronyms.** `10am` → `१० AM`, `5pm` → `५ PM`,
  `10:30am` → `१०:३० AM`, `3kg` → `३ kg`, `2km` → `२ km`; uppercase acronyms
  stay Latin (`NASA` → `NASA`) with a native spelling next in the list.
- **Raw-Latin bypass.** URLs, emails, `@handles` and `#hashtags` pass through
  unchanged instead of being transliterated.
- **Colloquial spellings.** Schwa-dropped and chat-style roman (`xa`, `vayo`,
  `huncha`) project onto the same keys as their standard spellings.
- **Open-vocabulary English and code-mixed input.** Unseen loanwords and
  Nepali-inflected English stems are transduced instead of failing to decode.
- **Multi-key phonetic index.** Alternate roman spellings are indexed alongside
  the canonical keys; `AKSHAR_NO_MULTI_KEY=1` ablates them from the shipped
  binary.

### Tooling

- **`eval_stratified`** — a 173-case harness across seven strata (core native,
  agglutinative, colloquial, curated loanwords, OOV English, homograph guard,
  times/units/acronyms). It reports valid-top-1, strict-top-1, popup@5,
  in-list@8, reach@50, MRR and a keystroke ratio, and is what the stratum table
  below was measured with. The cases are authored alongside the features, so
  that table is in-sample and is not used as the release gate.

### Removed: D25 minimal-pair matra scoring

It shipped with the loanword work and was measured against the same held-out
harness. It cost 0.76pp top-1 and 1.67pp cold-start session accuracy while
moving no curated stratum, so it is gone. `score_minimal_pair_matra` is kept in
`multi_key_generator` for a future rework.

### Measured results

Identical model files on both sides; 4,101 held-out AK rows for `test` and
2,804 for `valid`; paired McNemar tests on per-case ranks.

| Harness | previous | 1.3.0 | Δ |
| :-- | --: | --: | --: |
| test top-1 | 62.16% | 62.20% | +0.04 |
| test in-list@8 | 80.20% | 80.76% | +0.56 (p = 0.008) |
| test MRR | 0.689 | 0.691 | +0.002 |
| valid top-1 | 66.33% | 66.48% | +0.15 |
| valid in-list@8 | 91.41% | 90.48% | −0.93 (p < 0.001) |
| valid MRR | 0.757 | 0.754 | −0.003 |
| session cold | 78.20% | 78.14% | −0.06 |
| session overall | 95.94% | 97.98% | +2.04 |

**The in-list split is a real trade, not noise.** The English candidate path
gains 46 cases and loses 23 on `test`, and loses 33 while gaining 7 on `valid`.
Across the 6,905 held-out rows the net change is −0.04pp, i.e. zero. It is kept
for the capability it adds; `AKSHAR_NO_ENGLISH_CANDIDATES=1` disables it.

Curated strata (in-sample for the new features):

| Stratum | previous | 1.3.0 |
| :-- | --: | --: |
| Overall | 67.63% | 78.61% |
| Time, units, acronyms | 0.00% | 93.33% |
| Colloquial / social | 60.00% | 90.00% |
| Homograph guard | 81.48% | 77.78% |
| OOV English | 70.00% | 73.33% |
| Curated loanwords | 60.00% | 60.00% |
| Core native | 83.87% | 83.87% |

## 1.2.0 — Nepali-only

The eight-language edition is retired. This release rebuilds the project around
a single language and re-establishes a reproducible pipeline end to end.

### Scope: Nepali only

- **One language's priors.** The pipeline builds a single-language lexicon from
  `data/nepali_corpus.txt`; one IBus input source replaces the previous nine;
  `set_language` now accepts only `nep`/`ne`.
- **The other seven languages' corpora are gone**, so their frequency tables
  cannot be rebuilt. Their numbers are retained in `MANUAL.md` §2.3 marked
  historical rather than deleted, so a citation of an earlier snapshot stays
  interpretable.
- **Retiring them cost no Nepali accuracy**: 60.35% top-1 against the retired
  build's 60.40% on the same 4,101 rows. (Superseded below — the figure quoted
  here was measured before the phonetic workstream landed; the shipped artifact
  now measures higher.)

### Pipeline

- The pipeline **ran end to end for the first time in this configuration**:
  `make data-prepare → make lexicon → make train → make model → make eval`.
  `scripts/fetch-data.sh` and `scripts/data-manifest.tsv` are deleted, so the
  broken `make data-fetch` target is gone too; the corpus and Aksharantar
  splits are vendored under `data/` (gitignored).
- `prepare_pairs` probes both split layouts, restricts to Nepali, and
  `--assume-source` fills the `source` field the cleaned copies dropped —
  reporting how many rows it filled rather than assuming silently.
- `build_lexicon` takes a single `--corpus`; every input now honours the
  1-in-200 sentence holdout, which the old IndicCorp path did not.
- Lexicon width raised to **700,000 words** (4.5 MB automaton). Measured against
  300k on the same rows: **+1.34pp top-1, +0.49pp top-5** for +2.45 MB.

### Measured

`nep_test.json`, 4,101 cases, pooled over common words and named entities.

The figures first recorded here predate the phonetic workstream below and are
superseded. Re-measured 2026-10-11 on the artifacts that actually ship, with
`make eval SPLIT=test MODEL=<model>`:

| | v1.1.0 wasm | native container | **wasm (shipped)** |
| :--- | ---: | ---: | ---: |
| top-1 | 60.16% | 62.16% | **62.67%** |
| top-3 | — | — | **75.49%** |
| in-list@8 | 80.30% | 80.20% | **80.88%** |
| lenient top-1 | 62.20% | 63.59% | **64.28%** |
| MRR | 0.677 | 0.689 | **0.696** |
| container | 8.91 MB | 9.61 MB | **10.69 MB** |

One harness, one split, one run each: `nep_test.json`, 4,101 cases, cold,
k=8, 4 threads. The shipped WASM container beats the native one by 0.51pp
top-1; the wasm profile trades 2.45 MB of size for it.

`reachable@50` (84.00%) and query latency (0.836 ms) were measured on the
native container and are not re-measured per artifact; both are recorded in
`MANUAL.md` §evaluation. `MANUAL.md`'s 60.35% baseline is stale by the same
margin as the figure above — the native container measures 62.16%.

### Correctness fixes

- **The AK-Freq evaluator measured nothing and exited 0.** It required the
  `source` field, so every record of the cleaned splits failed to deserialize;
  it then reported "0 cases" and passed CI. `source` is now optional and an
  empty case list aborts.
- **The regression guard was vacuous, then unrepresentative.**
  `tests/accuracy_regression.rs` read a dataset that does not exist, so it
  always skipped; retargeted to the vendored split. Its 400-row sample was a
  *prefix*, and the split is ordered (first half 8.7 codepoints, second half
  6.4), so the prefix read **82.50%** against a true 60.35%. Now an even
  stride, measuring 58.75%.
- **Two prior measurements corrected.** `nep_test.json` is *not* all `AK-Freq` —
  it holds ~1,993 named entities (`स्वीटजरल्याण्ड`, `ब्रह्मा`, `साइड`), so the
  78.32% previously quoted as Nepali top-1 was the 2,108-case **native subset
  only** and was never comparable; pooled, that edition scored 57.25%. And the
  ≤5 MB artifact budget is *not* impossible — that claim was measured against a
  flat word array; the automaton's keys are exactly decodable, so 700k words
  cost 4.5 MB.
- **D25 (open) — the query normalizer is inert for cold start.**
  `expand_query_variants` builds up to 6 spellings but `engine.rs` decodes only
  `variants[0]`, so the expansion only ever feeds the learned trie:
  `saathi` → `साथी` but `saathee` → `साथिए`.

### English G2P: open-vocabulary phonemizer

The single largest change since the entry above, and the reason the WASM
container was retrained.

- **Open-vocabulary English grapheme-to-phoneme.** `src/core/english_phonetic.rs`
  derives phonemes from spelling rules rather than a word list, so English
  words outside any dictionary transliterate: `computer → कम्पुटर`,
  `refrigerator → रेफ्रिजेरेटर`, `government → गभर्नमेन्ट`. The static
  dictionary it replaces was removed, not deprecated.
- **Zero-cost transducer** (`src/core/`): English-to-Devanagari runs as a
  phonemic transducer alongside the decoder, so it adds no latency.
- **Research write-up** in `docs/MANUAL.md`; the design question was settled
  before the code, per the experiment log in `docs/experiments/`.

Verified in a browser against the shipped WASM build — the old binary and the
old model both handle these too, so the phonemizer was never missing from the
published playground. The path that does produce nothing is before the model
has downloaded, when the TypeScript instant transliterator answers instead; it
has a 30-word table and no English G2P, which is expected for a zero-delay
fallback.

### Phonetic retrieval and orthography

- **Zero-allocation phonetic key retrieval** (`src/core/phonetic_key.rs`) with
  in-beam orthographic tie-breaking, so structurally similar candidates are
  ordered correctly rather than by decoder luck.
- **Structural phonetic mismatches resolved against decoder hallucinations** —
  where the phonetic layer disagreed with the decoder, the disagreement was
  traced rather than smoothed over.
- **Plural suffix orthography protected**: `-हरू` is no longer folded into
  `-हरु`.

### Dead code removed

- Compiled-in trained weights and a duplicate four-feature reranker deleted;
  the unified container is the only source of weights (v1–v8 all still load).
- Pruned dead binaries, the grammar module and non-Nepali baggage.

### Release packaging and build

- `make train-wasm` added: it produces `data/akshar_wasm.model`. The WASM
  container is a separate training run (`train -- --wasm`, min_freq 5), not a
  copy of the native one, and there was previously no target for it.
- `make release-upload` now attaches **all seven** artifacts. It attached only
  `akshar.model`, so a release cut with the documented flow carried nothing the
  browser playground serves — akshar.fundaments.work would have kept its
  previous version and appeared to ignore the release.
- `make install` always builds fresh binaries, and drops privileges to
  `SUDO_USER` under `sudo make install`.
- The previous published release shipped **no model**, so a fresh install fell
  back to the small built-in default. The model is uploaded as a release asset
  and the install path is documented.

## Unreleased

### Shared lexicon: compaction, not cross-lingual transfer (measured, 2026-09-22)

The shared automaton (previous entry) could plausibly help a low-resource
language two ways: ranking could leak another language's frequency signal
in, or the dictionary-constrained decode pass could surface a word as
generatable because *some* language attested it, not necessarily the query's
own. The first is impossible by construction (`lexicon.lang_index` resolves
strictly per-language). The second is a real code path
(`LexiconDict::is_word` checks only FST finality, language-blind) — so it
was tested rather than assumed: built an isolated lexicon from only Bodo +
Dogri's text (`examples/swap_lexicon.rs` swaps it into a copy of the shipped
model, EM/LM/reranker weights unchanged), and diffed `eval_langs` against
the shared 8-language original. Bodo's test hit counts were **identical**,
935/2244 top-1 and 1270/2244 in-list@8 either way; Dogri differed by 1 and 4
cases out of 2,000, inside one standard error. `docs/MANUAL.md` §8.7 has
the full ablation and the likely reason (the lexicon's `count >= 2` floor is
low enough that real Bodo vocabulary mostly clears it unassisted). The
"Contribution and prior art" claim (§2.1) is corrected to state plainly what
this does and does not show, rather than leaving the transfer question
open for a reader to assume the favourable answer.

### Multi-language Devanagari support: shared lexicon, language-conditioned ranking (2026-09-22)

The engine served one language's word-frequency priors (Nepali) under a
"language-agnostic" label — the phonetics were script-general, but ranking
was capped by whichever language the shipped vocabulary happened to be built
from. Now genuinely multi-language: Hindi, Marathi, Nepali, Sanskrit,
Konkani, Maithili, Bodo, Dogri, one phonetic engine, one shared ranking
automaton, per-language conditioning. MANUAL.md §2, §8.6, §17.1 have the full
writeup; summary here.

#### Added — the shared lexicon (`src/core/lexicon.rs`, `build_lexicon`)
- One minimal FST across all eight languages' words, keyed one byte per
  Devanagari codepoint, values a de-duplicated palette of per-language
  log-quantised frequency levels. Replaces the single-language
  `HashMap<String, u32>` vocabulary and `WordTrie` at once — same automaton
  is both the ranking frequency source and the decoder's dictionary
  constraint (`Dictionary` trait, `decoder.rs`; `WordCounts` trait,
  `reranker.rs`; both old implementations still work behind the same traits).
- Built from an IndicCorp v2 **sample** per language (~300 MB/language,
  pinned + SHA-256 verified, `scripts/data-manifest.tsv`,
  `make data-fetch`), not the 113 GB full corpus — scoped down mid-session
  after reconsidering the minimalism/accuracy tradeoff.
- Container v8 (`unified.rs`): `lexicon: Option<LexiconData>`, supersedes
  `vocab_freq` when present. v1–v7 files still load.
- Language conditioning via feature augmentation [Daumé III 2007]: shared +
  per-language-tagged sparse features, an 8×29 `dense_lang_weights` offset
  matrix, language dropout in training, per-language `gamma_lang`
  (`calibrate_blend`). `ImeEngine::set_language`/`languages()`.

#### Fixed — three reasons the reranker never measured as beating the heuristic
- **Reranker trained on one language.** Aksharantar's train file is sorted
  by language; `--reranker-pairs 100000` trained on Hindi only, regardless
  of how many languages the EM/LM saw. `prepare_pairs` now shuffles
  (fixed seed) before any pair count is taken.
- **EM/LM memorized the reranker's own eval pairs.** Nothing partitioned
  train from valid/test at the word level. `prepare_pairs` now drops any
  train pair whose native word also appears in valid or test.
- **Dense-feature normalization drifted from training to inference**
  (15–25% scale mismatch after a retrain moved the `emit`/`lm`
  distributions). `train.rs` now recomputes `dense_mean`/`dense_std` via
  Welford's algorithm every run instead of trusting stale v5 constants.

#### Fixed — three more, found auditing the decoder/EM aligner for the above
- **Beam search mixed candidate lengths**, biasing toward short spellings.
  Rewritten position-synchronous (`stacks: Vec<Vec<Hyp>>` by Roman byte
  position). +4.6pp macro in-list@8, no latency cost; beam width halved
  (64→32) afterward with no further loss.
- **`</w>` end-of-word LM signal trained but never charged at decode time**,
  and pruned out of packed containers as apparently unused.
  `TranslitModel::end_weight` now applies it. +1.2pp macro top-1
  (Sanskrit +3.6pp).
- **Sanskrit avagraha (U+093D) and inverted chandrabindu (U+0900) segmented
  as phonetically-emitting aksharas**, corrupting EM alignment for 51,000+
  Sanskrit pairs. Reclassified as combining marks.

#### Added — evaluation
- `eval_langs` (`make eval-langs`): per-language, per-stratum top-1/top-3/
  in-list@k/MRR, `--lang-aware`, `--ceiling n` (generation vs. ranking
  loss), lenient scoring (nukta/chandrabindu/anusvara equivalence classes).
- `eval_session` (new): cold, uniformly-weighted accuracy is the right
  number for cross-paper comparison but understates real use two ways —
  real typing is frequency-weighted, not uniform, and the engine remembers
  corrections (`user_confirms`) that `eval_langs` never exercises.
  Frequency-weighted sampling + a live learning loop, pooled over 8
  languages × 20,000 draws on `data/akshar.model`: cold 73.37%, 2nd
  encounter 99.62%, blended session 97.28% (top-1). Reported as a ceiling
  under a charitable correction-always-lands assumption, not a replacement
  for the cold number.
- `data/pairs/{train,valid,test}.jsonl` (`prepare_pairs`, `make
  data-prepare`): 7,308,261 / 30,565 / 48,277 pairs across 8 languages,
  replacing the single-language `data/aksharantar/*.jsonl` split for all
  multi-language numbers. Per-language counts are far from uniform (Bodo
  34,480 / Dogri 1,276 train pairs vs. 1.2–2.3M for the other six) — both
  languages' `in@50` generation ceiling is measurably lower, a data
  problem `--reranker-pairs` cannot fix.

#### Changed — model size
- Desktop container capped at 24.44 MB (300k-word/language lexicon +
  relative-entropy trigram pruning, `prune_lm`, threshold swept
  empirically rather than reusing the old single-language default) to fit
  a 25 MB budget. Cost of the cap, measured: pooled native top-1 60.69% vs.
  62.61% uncapped/unpruned (−1.9pp for −13 MB).
  Browser: `make web-model` output grew to 23.30 MB / 13.97 MB Brotli
  (~3× the single-language 4.94 MB Brotli baseline) because the shared
  lexicon ships in both containers unchanged; a browser-specific smaller
  lexicon cap is the lever if that needs to come down further and has not
  been built.

#### Docs
- MANUAL.md: multi-language architecture (§2, §8.6), corrected "not yet
  multi-language" scope claims (§17.4), new defect-register entries
  (§17.1, D19–D24), evaluation methodology for the new pipeline and
  `eval_session` (§12), rebuilt Source map (§16) and container-version
  table (§10.2) against the current tree, References additions ([Daumé III
  2007]; FST-transliteration prior art). Also corrected, while verifying
  citations against their actual publications: a reference's title
  ([Kirov et al. 2024] was cited as "...for Input Method Editors"; the
  paper is "Context-aware Transliteration of Romanized South Asian
  Languages") and roughly fifteen `§N` cross-references left pointing at
  the wrong section by an earlier reorganization this changelog does not
  otherwise record — neither audit is claimed exhaustive.

### Sentence context via corpus bigrams
New information, not new parameters: the engine now blends P(cur | prev)
from a pruned corpus bigram table into the pre-squash reranker margin
(engine step 1b). `set_context_word` was an empty stub — `evaluate_sentences`
measured isolated words while claiming context — and is now the context half
of `user_confirms` (sets prev, clears the prev-dependent suggestion cache).

- Table: `build_corpus_bigrams` (`make ctx-model`), count >= 20, current word
  in-vocab; 436k pairs as a gitignored sidecar (`data/corpus_bigrams.bin`).
  Ships outside the container for now (v7 interning to u32 vocab ids is the
  follow-up: ~24 MB string-keyed -> ~5 MB packed).
- Blend, not override: `CorpusCtx::bonus` is the bigram log-ratio vs the top
  candidate at weight `CTX_W = 0.5` (`AKSHAR_CTX_W`, off at 0), applied to the
  top 24 pre-squash, with an abstention rule (no vote unless prev is observed
  with cur or top — otherwise it re-ranks by unigram ratio and regresses).
  `AKSHAR_NO_CORPUS_CTX=1` ablates; no table or empty prev is byte-identical.
- Measured (`make eval-sentences`, 1000 held-out sentences, synthetic
  best-chunk roman): word@1 87.58% -> **88.80% predicted** / 88.86% oracle
  (+1.22pp realistic), sentence-exact 23.70% -> 26.80%. Predicted within
  0.06pp of oracle: error propagation is negligible.
- Cost: +0.12 ms/word on the sentence harness (0.42 -> 0.54 ms); isolated
  AK-Freq unchanged (no prev, no table in that path).
- Harness honesty: `evaluate_sentences --ctx-mode off|oracle|predicted`
  (default off = the old isolated number).

### Joint knob tuning (infrastructure; defaults unchanged)
- New `tune_weights` bin: coordinate descent over `AKSHAR_GAMMA`,
  `AKSHAR_BEAM`, `AKSHAR_RERANK_DEPTH`, `AKSHAR_NO_TRIE_UNION` on valid
  (exact top-1 counts via subprocess env; OnceLock flags can't vary
  in-process), plus a `CTX_W` line search on disjoint sentences.
- Outcome: nothing shipped. Pooled-valid tuning (+3.27pp) cratered test
  native −4.18pp (wrong objective: it robbed the native family for entity
  strata). True top-1 tuning converged to near-defaults (+4 hits valid
  AK-Freq). Baked beam=128/depth=16 experimentally, ship-gate on test traded
  native −5 for entities +9 at ~2x latency — reverted. Lesson recorded in the
  constants' doc comments: valid's strata mix does not transfer; the remaining
  path is conditional-γ per stratum, not better scalars.
- `evaluate_aksharantar` now prints `(top1 h/n, top5 h/n)`; the old bare
  `(h/n)` was top-5 counts and once sent the tuner chasing the wrong metric.
- Conditional frequency-rank blend tried and removed same-day: every
  `AKSHAR_GAMMA_HI` > LO harmed native while pooled rose (constraint held);
  converged to uniform. Reweighting cannot create signal — entities need
  entity features, not weight.

### Morphology union table (infrastructure; nil accuracy on valid)
- `MORPH_SUFFIXES` 34 → 164: Snowball Hindi port (BSD, provenance comments)
  + longest-first ordering (fixes old first-match mis-strips) + consonant
  gate for leading-implicit-a forms (`akshara::is_consonant`); unit-pinned
  (table length, ordering, gate fall-through).
- Measured nil on valid (−5 pooled, noise); ceiling probe caps the track at
  13 rescuable valid-native misses, mostly via the old 34 — Nepali/Marathi
  transcription cancelled on cost/benefit. Table stays as zero-cost gated
  data; future retrains train sparse template 5 on the new firings.

### Attestation-weighted training (flag; killed as ship candidate)

- `train --attestation` (`make train-mid-att`): log-dampened corpus-frequency
  EM/LM pair weights through the pre-existing `add_pair_weighted` path
  (integer weights keep KN valid); reranker sampling uniform; output to a
  non-default artifact only. `train-mid` run: entities +13 combined, native
  −8, pooled +5 (noise) — killed per criterion. Log:
  `plans/archive/2026-09-22-attestation-training.md`.

### Playground: separate self-contained repo (no CDN)

- `apps/playground/` moved OUT to the private repo
  `sapienskid/akshar-playground` (nested here only under gitignored
  `deploy/`): clean editor shell (word/document, copy/download/clear,
  learned-reset; no integration guide, no emojis), engine + wrapper + model
  bundled under `public/` — no CDN, no external requests, no build step.
  Deploys to Cloudflare Workers (`wrangler deploy`) or Pages; verified
  serving locally (all assets 200).
- Main repo keeps the engine (`packages/`) only: `wasm-serve` /
  `playground-build` / `playground-deploy` targets pruned from the
  Makefile; MANUAL deployment chapter + AGENTS.md map updated.

### Correctness fixes + pipeline repair (2026-09-10)

Correctness-first audit: 14 code fixes across the engine, FFI, IBus layer,
trainer, and CI, each logged in `docs/plans/correctness-audit-2026-09-10.md`.
**No accuracy lost** — `make train-mid` retrain reproduces the v1.2.0 model
within bootstrap noise (`make eval`: 80.98/45.32/29.01 vs 81.02/45.75/29.50
on the previous artifact with identical code; pooled CIs overlap).

#### Fixed — engine
- `Trie::get_top_k_suggestions` max-heap inversion returned the wrong k
  (e.g. {3,1} instead of {3,2}); now a `Reverse` min-heap (+ regression test).
- `ModelDecoder::build_edges` byte-slicing panicked on non-ASCII input;
  non-ASCII queries now yield `[]` (+ regression test).
- Reranker ignores non-finite dense weights/features, rejects negative/NaN
  sparse scales, and falls back on NaN `AKSHAR_GAMMA` (also filtered at source).
- Learned-state import now clears the suggestion cache; new
  `ImeEngine::reset_learned_state()` replaces the WASM reset path that
  silently dropped the unified vocab/word-trie/sparse table.

#### Fixed — FFI / IBus
- C API: `static mut` engine → `OnceLock<Mutex<Option<…>>>`; NULL inputs
  yield `"[]"`/no-op instead of UB; no `unwrap()` across `extern "C"`;
  missing/non-UTF8 config dir falls back to an in-memory engine;
  learning persists best-effort on every confirm (a kill no longer loses
  the whole session).
- IBus engine: NULL guards on all suggestion paths, `finalize` frees the
  preedit string and lookup table, UTF-8-safe BackSpace, `g_utf8_strlen`
  cursor position, bounds-checked candidate selection, checked
  `ibus_bus_request_name`.

#### Fixed — training pipeline
- `DenseStats` accumulated z-scores and the pack step overwrote the result
  with stale constants — retrained models were silently decalibrated.
  Now accumulates raw features and packs the fresh statistics
  (emit 5.462±3.283, lm 25.080±6.886 on `train-mid`).
- Full runs consumed every pair and left the dev set empty; the tail is now
  always reserved and best-by-dev packing engaged on `train-mid`
  (batch-2 weights over the overfit final).
- Phase-2 vocabulary now honors the shared `holdout` split (14,465 lines).

#### Docs
- Headline numbers re-measured on the retrained model (README, MANUAL §1,
  `data/README.md`, regenerated `docs/generated/eval.json`); 2026-09-08
  ablation/McNemar tables kept as the dated significance record.
- `AKSHAR_FUZZY_BASE` default corrected to 600,000 (was 50,000 pre-D18).

#### CI
- Now enforces the documented gate: `cargo fmt --check`, release-profile
  clippy/tests with `-D warnings`, and the wasm target check.

## v1.2.0 — 2026-09-08

Engineering-health release: hand-rolled plumbing replaced with maintained
crates, plus an intuitive evaluation harness. **No accuracy change** — every
figure from v1.1.0 reproduced identically (`make eval`: 81.83/47.79/31.21;
`make eval-full`: 61.98%, MRR 0.6906; `make ablate`: all six rows identical).

### Replaced with libraries

- `evaluate` argument parsing → `clap 4` derive (same flags/defaults).
- Bootstrap PRNG (hand-rolled SplitMix64) → `rand_chacha::ChaCha8Rng`
  (seed 42, same protocol; no modulo bias).
- Devanagari classification input → NFC-normalized via
  `unicode-normalization` before the engine's own akshara segmenter.
- Test roman-key index/dedup → `fst::Set`; grapheme CER →
  `unicode-segmentation`; hot buffers → `smallvec`.
- `Trie::find_word_id_by_devanagari` O(n) linear scan → in-memory index
  (on-disk format unchanged, rebuilt on load).
- `criterion` benches added (`benches/decode.rs`); wasm lib check still clean.

### Added

- `make eval-ime`: plain-language report (correct-first-time, visible-in-top-5,
  keystrokes-saved) plus machine JSON at `docs/generated/eval.json`, the single
  source every number in the docs regenerates from.
- Two findings disclosed in the manual: 16 duplicate roman keys in the test set,
  and prefix completion saving only ~2.7% keystrokes.

### Docs

- `data/README.md`: fixed stale container size (30.59 → 11.37 MB) and result
  (82.02/92.17 → 81.83/92.22%); Brotli 4.92 → 4.94 MB.
- `README.md` / `docs/MANUAL.md`: re-verification provenance (2026-09-08),
  honest IndicXlit reranked figures (86.6% native with LM rerank), Nepali-scope
  and IBus-tag disclosures.

## v1.1.0 — 2026-09-06

A correctness, performance, and cross-platform release. Includes native IBus engine, WebAssembly browser build, trained unified models, and source documentation. Every figure below was measured on the 4,101-case Aksharantar test split; see `docs/MANUAL.md` for method.

### Highlights

- **Accuracy Recovery**: Recovered 30.79pp of native top-1 (50.95% → 81.83%).
- **5.2× Faster Decoding**: 3.5 ms → 0.67 ms per query with byte-identical output.
- **WebAssembly Build**: Fully verified browser runtime via `wasm32-unknown-unknown` and JS wrapper (`js/akshar-ime.js`).
- **42-Page Source Manual**: Mathematical, architectural, and evaluation manual (`docs/MANUAL.md` / `AksharIME-Manual.pdf`).

### WebAssembly & Cross-Platform

- Verified WebAssembly compilation target (`wasm32-unknown-unknown`).
- `make check` now runs both `check-native` and `check-wasm` (compiling and linting under `-D warnings`), guaranteeing browser compatibility across releases.
- Clean JS API (`createEngine(model, lexicon, weights)`) for web applications with offline transliteration.

### Fixed — accuracy

- **Recovered 30.79pp of native top-1** (50.95% → 81.83%). The corpus-wide
  SymSpell source scored at 850,000, above the decoder band (`FRESH_SCALE`
  800,000), so any fuzzy hit displaced the reranker's top-1 — and it verified no
  edit distances. Given a fair test (distances verified, per-edit penalty) it
  still cost 9.6pp at a competing band and was byte-identical to being disabled
  at any safe band. Removed.
  Named entities recovered likewise: AK-NEI 25.68 → 47.79%, AK-NEF 20.81 → 31.21%.

### Fixed — training mathematics

- **Modified Kneser-Ney discounts** were clamped to ≤ 0.9/0.9/0.95. Chen-Goodman
  requires `0 ≤ D_i ≤ i`; this corpus yields `D₂ = 1.036`, `D₃ = 1.444`, so both
  were pinned at the ceiling and MKN had degenerated into absolute discounting.
- **Scaled forward-backward in EM.** The old `z < 1e-12` floor sat 296 orders of
  magnitude above the f64 subnormal limit and silently discarded long or
  flat-emission words from training. Now Rabiner-scaled with a per-column
  `1/c_j` posterior correction, covered by three tests including equivalence to
  an unscaled reference.
- **Learning-rate collapse.** The schedule compounded `0.8^(epochs-1) × 0.995`
  *per batch* — 4.4e-9 by batch 36, so `train-full` trained on roughly the first
  500k pairs and no-opped the rest. Now anneals to 10% of the initial rate
  across the whole run. Validated on a 5-batch run.
- **Stale normalisation statistics.** `MEAN_DENSE`/`STD_DENSE` were compiled-in
  constants no training stage refreshed; a retrain moves `lm` by 0.49σ. Container
  **v5** now carries `dense_mean`/`dense_std`. v1–v4 still load.
- Continuation counts key off first insertion, not a non-zero weight.
- Sparse-table quantisation scale from the 99.9th percentile, not a lone outlier.

### Performance

- **3.5 ms → 0.67 ms per query (5.2×), output byte-identical.** `bigram_weight`
  and `trigram_weight` scanned successor rows linearly, ~50,000 scans per query.
  Rows are stored ascending, so this is a binary search.
- O(n) beam pruning via `select_nth_unstable_by`; arena cells materialised only
  for pruning survivors.
- **Cold start 4.35 s → 1.55 s** — `akshara_id` was a linear scan called ~500k
  times at start-up.

### Removed

~1,862 lines, no measurable accuracy change:

- `crf.rs` (702) — never constructed; `DecoderConfig::crf` was always `None`.
- `pair_model.rs` + `finalize_pair` + `pair_transitions` (816) — zero callers,
  never packed into the container.
- `lexicon.rs` + `build_lexicon` (344) — dead by construction; the shipped path
  never loaded one. 0.00pp on every split.

`ImeEngine::from_bytes` and the WASM `createEngine` keep their `lexicon`
parameter as an ignored no-op, so existing JS callers still work.

### Added

- **`docs/MANUAL.md` / `AksharIME-Manual.pdf`** — a 42-page source manual:
  mathematics, architecture, training, evaluation method, ablations with
  McNemar significance, performance, deployment, defect register, roadmap.
- `tests/accuracy_regression.rs` — a 30.8pp regression once shipped through 92
  green unit tests. Now guarded.
- `tests/fuzzy_behavior.rs` — pins fuzzy behaviour and records defect D18.
- Held-out dev monitoring during reranker training, with best-by-dev packing.
- Runtime ablation switches (`core::ablation`) so the ablation table is
  reproducible from the shipped binary.
- `make manual`, `make check`, `make release-check`, `make ablate`,
  `make profile`, `make train-mid`.

### Measured, and honest about it

- The discriminative reranker used alone is **worse** than the 3-parameter
  heuristic (76.47% vs 81.02%). Net contribution +0.81pp.
- 5× more reranker training data changed nothing. Cause: `W_DENSE` has never
  been refit by this pipeline (manual §12.3).
- Modified Kneser-Ney is not measurably better than a single δ = 0.75.
- The 2²⁰ sparse table does nothing on native words (p = 0.851); its value is
  named entities only.
- Defect **D18**: the user fuzzy path is structurally unreachable.

### Known limitations

One language, one test set. Named entities well behind the neural baseline.
Browser profile not re-measured since this release.
