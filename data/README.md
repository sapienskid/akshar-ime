# Nepali Data Root — Provenance, Preparation & Structure

This directory holds the two inputs the engine is built from: a monolingual
Nepali running-text corpus, and the cleaned Aksharantar Roman-to-Nepali
transliteration pair splits. Nothing else is required — `make data-prepare`,
`make lexicon`, `make train`, `make model` run entirely off these two.

All of `data/` is gitignored except this file. The corpus and model are not
committed; models ship via `make release-upload TAG=vX.Y.Z`.

---

## 1. Unified Corpus (`data/nepali_corpus.txt`)

- **File Path:** `data/nepali_corpus.txt`
- **Total Lines:** 6,426,307 lines
- **File Size:** 1.80 GB (1,836.56 MB)
- **Character Encoding:** UTF-8, Unicode NFC normalized
- **Language / Script:** Nepali / Devanagari exclusively
- **Quality Assurance:** **0 Roman/Latin characters** across all 6.42M lines
  (verified via `[a-zA-Z]` regex pass). All English URLs, Latin loanwords,
  English headings, and mixed-script fragments were stripped.

### Provenance

The corpus is a de-duplicated merge of Nepali Wikipedia (CC-BY-SA), CommonCrawl
CC100 Nepali (CC0), a Nepali news crawl from *Gorkhapatra*, *OnlineKhabar*,
*Naya Patrika* and *Kanun Patrika*, AI4Bharat IndicCorp v2 Nepali (CC0), the
Aksharantar Nepali native-word lists, and an expanded morphological word list
(`wnepali-expanded.txt`, from `nepali-wordle/data/raw/`, CC0). The news sources
supply contemporary political, administrative, legal and geographic vocabulary
that encyclopedic text lacks.

### Preparation Pipeline

Applied in this order over every source:

1. **Extraction:** Streamed each source (news articles, the 12 pinned IndicCorp
   v2 Nepali slices, the 3 Aksharantar JSON splits, the morphological word list).
2. **Script purification:** Applied `[a-zA-Z0-9_\-\./@:#]+` regex excision of
   Latin tokens, emails, numbers and URLs, preserving Devanagari letters
   (`U+0900..=U+097F`) and Nepali punctuation (`।`, `,`, `?`).
3. **Whitespace & NFC normalization:** Collapsed internal whitespace;
   NFC-normalized all combining marks, halants and matras.
4. **Validation:** Discarded empty lines, lines with no Devanagari characters,
   and any line retaining a Latin character.
5. **De-duplication:** Identical syndicated news paragraphs collapsed to one.

Consequence for vocabulary size: this corpus yields 3,774,787 distinct
Devanagari tokens; at the `build_lexicon` floor (`--min-count 2`, 1..=24 chars)
3,741,003 survive, and `--max-words` selects the most frequent of those.

---

## 2. Aksharantar Roman-to-Nepali Pairs (`data/aksharantar/`)

- **Upstream URL:** `https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/e418c1fc928d9f5393af33268472cf20c1891be8/nep.zip`
- **Revision:** `e418c1fc928d9f5393af33268472cf20c1891be8`
- **Archive Size:** 70,147,764 bytes (66.9 MB)
- **SHA-256:** `8bdcc5957d701ea36b63c00c713b43bc30902774b70736737d480e77929de92c`
- **License:** CC-BY 4.0 / CC0 (AI4Bharat, IIT Madras)

### Split Breakdown

| Split File | Pairs | Size | Purpose |
| :--- | ---: | ---: | :--- |
| `nep_train.json` | 2,397,414 | 183.5 MB | Transliteration channel / phonetic model training |
| `nep_valid.json` | 2,804 | 214 KB | Hyperparameter tuning and development set |
| `nep_test.json` | 4,101 | 286 KB | Held-out benchmark evaluation (the **AK-Freq** split) |

Every record is a minimal JSON object with the two fields the engine uses:

```json
{"english word": "pariskrit", "native word": "परिस्कृत"}
```

### Fields Removed From Upstream

`unique_identifier`, `source` and `score` were stripped, halving file size
while preserving 100% of the pairs.

- `unique_identifier` — an arbitrary row id (`nep12345`); no algorithmic role.
- `source` — the provenance stratum: `AK-Freq` (human-curated frequent words),
  `AK-Uni` (human-validated crowdsourced), `IndicCorp` (mined by
  back-transliteration), `Wikidata` (mined entities).
- `score` — a *negative* normalized sequence log-likelihood under AI4Bharat's
  neural mining model; meaningful only for that model, not for a
  rule/lexicon-based engine.

### Note on `source` Field

In the current vendored splits under `data/aksharantar/` and derived
`data/pairs/`, the `source` field **is present** on `nep_test.json` /
`test.jsonl` (`AK-Freq`: 2,108, `AK-NEF`: 817, `AK-NEI`: 1,176) and
`nep_valid.json` / `valid.jsonl` (`AK-Freq`: 525, `AK-Uni`: 279,
`IndicCorp`: 1,989, `Wikidata`: 11). If you feed an upstream file that has
stripped `source`, `prepare_pairs --assume-source AK-Freq` fills it as a
placeholder label and reports how many rows were filled.

---

## 3. Derived Artifacts (all gitignored, rebuilt by `make`)

| Path | Built by | Notes |
| :--- | :--- | :--- |
| `data/pairs/{train,valid,test}.jsonl` | `make data-prepare` | 2,397,403 / 2,804 / 4,101 rows |
| `data/lexicon.bin` | `make lexicon` | FST automaton, one byte per Devanagari char |
| `data/akshar.model` | `make train && make model` | The shipped non-neural v9 container (10.21 MB) |
| `data/akshar_neural.bin` | `scripts/train_modern_nepali_xlit.py` | Optional `neural-xlit` branch INT8 forward `P(dev\|roman)` sidecar (`AKNEUR02`, 3.0 MB) |
| `data/akshar_neural_bwd.bin` | `scripts/train_modern_nepali_xlit.py --direction backward` | Optional `neural-xlit` branch INT8 backward `P(roman\|dev)` sidecar (`AKNEUR02`, 1.2 MB) |
| `data/akshar_neural_modern.bin` | `scripts/train_modern_nepali_xlit.py` | Previous forward `AKNEUR02` backup (3.0 MB; PyTorch checkpoints saved as `*_best.pt`) |

Pre-built `neural-xlit` model binaries, PyTorch checkpoints (`*_best.pt`), the promoted `akshar.model` v9, and `SHA256SUMS` are archived on the GitHub prerelease `neural-xlit-2026-12-22`.

`prepare_pairs` normalises every split so training and scoring share one
convention: roman is trimmed and ASCII-lowercased, native is trimmed and
NFC-normalised (Aksharantar stores eyelash-ra as `र` + nukta in Marathi and
Konkani rows, which NFC folds to the single code point `ऱ`). Train rows are
additionally cleaned and de-duplicated — roman must be `a-z` only, native must
be Devanagari letters and signs only (`U+0900..=U+0963`), exact duplicate pairs
are kept once, and **any pair whose native word appears in valid or test is
dropped**, so no evaluation word is ever trained on. Train is shuffled with a
fixed seed, because a "first N rows" sample of a language-sorted upstream file
is a sample of one language.

The lexicon automaton's keys are one byte per Devanagari character and are
exactly decodable back to the surface form, so it doubles as the word store —
no separate surface-form array is kept.

---

## 4. Directory Layout

```
data/
├── README.md               # this file
├── nepali_corpus.txt       # 1.80 GB clean Nepali Devanagari corpus (6,426,307 lines)
└── aksharantar/            # Roman-to-Nepali transliteration pairs
    ├── nep_train.json      # 2,397,414 pairs (183.5 MB)
    ├── nep_valid.json      # 2,804 pairs (214 KB)
    └── nep_test.json       # 4,101 AK-Freq pairs (286 KB)
```

---

## 5. Archival

`data/` is the only copy of the corpus. Archive it off-machine before making
any irreversible change:

```sh
tar -cf - data/nepali_corpus.txt data/aksharantar data/baselines \
        data/akshar.model data/akshar_wasm.model data/README.md \
  | zstd -19 -T0 -o akshar-data-$(date +%F).tar.zst
sha256sum akshar-data-$(date +%F).tar.zst > akshar-data-$(date +%F).tar.zst.sha256
```

Verify the checksum after uploading (object stores have no checksum API you can
query). The project keeps the tarball in a **private** Google Drive folder:
the corpus is a crawl of Nepali news sites and must not be republished.

What is and is not in the archive:

| Kept | Why |
| :-- | :-- |
| `nepali_corpus.txt` | The one input that cannot be regenerated; the source crawl is ad hoc and the news sites are not vendored. |
| `aksharantar/` | Pinned upstream revision. Reproducible in principle, but 184 MB is cheap insurance against the revision disappearing. |
| `baselines/` | The "previous" side of every A/B number. Losing it makes published comparisons unreproducible. |
| `akshar.model`, `akshar_wasm.model` | The shipped artifacts. Seeded training is reproducible in principle, but floats and toolchains still move bits. |

Deliberately excluded: `pairs/`, `lexicon.bin` and any rebuilt model. They are
derived from the rows above by `make data-prepare lexicon train model` with
seed 7.

