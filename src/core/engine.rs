// File: src/core/engine.rs
//
// IME engine: one decoder, one coherent evidence score.
//
// Candidates come from four sources, each contributing an evidence score:
//
//   * the generative decoder (fresh transliterations of the roman prefix),
//   * the user's learned dictionary (trie + fuzzy SymSpell),
//   * the context model (re-ranks words the user has typed before).
//
// The final score is the max evidence across sources: a word confirmed as a
// real word outranks a merely-transliterated form, and user-confirmed words
// climb as their frequency grows.

use crate::core::{
    context::ContextModel,
    decoder::{DecoderConfig, ModelDecoder},
    normalizer::expand_query_variants,
    translit_model::TranslitModel,
    trie::Trie,
    types::{TransliterationModel, WordId},
};
use crate::fuzzy::symspell::SymSpell;
use crate::learning::{LearningEngine, WordConfirmation};
#[cfg(not(target_arch = "wasm32"))]
use crate::persistence::{load_from_disk, save_to_disk};
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;

const CONTEXT_WINDOW_SIZE: usize = 3;
const MAX_EDIT_DISTANCE: usize = 2;
const QUERY_VARIANT_LIMIT: usize = 6;

/// Decoder beam for the IME: hypotheses kept per roman position.
///
/// With the position-synchronous search (decoder.rs) 32 already matches 64
/// and 96 on validation (hin/nep/san/mar, 2026-09-22: top-1 62.13 / 62.13 /
/// 62.10, in-list 84.40 / 84.43 / 84.43) at a third less time; the old
/// single mixed-length beam needed 64 and still lost long-chunk words.
/// Override with AKSHAR_BEAM.
const DECODER_BEAM: usize = 24;

fn decoder_beam() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("AKSHAR_BEAM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| (8..=512).contains(&v))
            .unwrap_or(DECODER_BEAM)
    })
}

fn cache_limit() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("AKSHAR_CACHE_SIZE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0 && v <= 4096)
            .unwrap_or(256)
    })
}

/// Scale converting a reranker log-score into the engine's higher-better u64 score.
const FRESH_SCALE: f64 = 800_000.0;
/// Purnabiram (।, U+0964) — typed as '.'.
const PURNABIRAM: char = '\u{0964}';
/// Double danda (॥, U+0965) — typed as '..'.
const DOUBLE_DANDA: char = '\u{0965}';

/// Map a run of non-letters the user typed to its Devanagari form.
///
/// ASCII digits become Devanagari digits.  A full stop is the purnabiram and
/// two are the double danda (`|` / `||` spell them too); an ellipsis and
/// every other symbol (, ? ! ; : ' " - ( ) ...) is shared with Latin
/// typography in all Devanagari languages and passes through unchanged.
fn devanagari_literal(run: &str) -> String {
    let mut out = String::with_capacity(run.len() * 3);
    let mut rest = run;
    while let Some(c) = rest.chars().next() {
        if c.is_ascii_digit() {
            out.push(char::from_u32('\u{0966}' as u32 + (c as u32 - '0' as u32)).unwrap_or(c));
            rest = &rest[1..];
            continue;
        }
        // Dots and bars: map by the length of the run of that one symbol.
        if c == '.' || c == '|' {
            let n = rest.len() - rest.trim_start_matches(c).len();
            match (c, n) {
                (_, 1) => out.push(PURNABIRAM),
                (_, 2) => out.push(DOUBLE_DANDA),
                _ => out.push_str(&rest[..n]),
            }
            rest = &rest[n..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

/// User-confirmed word from the learned trie.  Above any decoder score so a
/// word the user picked before always wins.
const DEFAULT_USER_TRIE_BASE: u64 = 900_000;
/// Learned word whose roman only STARTS with the typed text (a completion).
/// Below the decoder's top-1 (800,000), so it is offered but never committed
/// by space; the frequency bonus is capped to keep it inside its band.
const COMPLETION_BASE: u64 = 500_000;
const COMPLETION_FREQ_CAP: u64 = 99_999;
/// Fuzzy (edit-distance) match over user-learned roman variants (D18 fix).
/// Calibrated to sit below the decoder's exact top-1 (800,000) so exact decodes
/// are never hijacked, but well above the decoder tail (~250,000) so a typo
/// of a learned word is actually recoverable in the top suggestions.
const DEFAULT_FUZZY_BASE: u64 = 600_000;
const FUZZY_DISTANCE_PENALTY_SCALE: u64 = 150_000;

fn user_trie_base() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("AKSHAR_USER_TRIE_BASE")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_USER_TRIE_BASE)
    })
}
fn fuzzy_base() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("AKSHAR_FUZZY_BASE")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_FUZZY_BASE)
    })
}

pub struct ImeEngine {
    pub decoder: ModelDecoder,
    /// Optional compact English / Western-NE statistical transliteration sub-model (v9+).
    pub eng_decoder: Option<ModelDecoder>,
    /// Corpus-vocabulary data for the discriminative reranker (native builds with
    /// word_freq_text.bin present; None on WASM-lite or missing file).
    pub reranker_data: Option<crate::core::reranker::RerankerData>,
    /// Dense-feature normalisation statistics carried by the model (v5+);
    /// empty means "use the compiled-in constants".
    pub dense_mean: Vec<f64>,
    pub dense_std: Vec<f64>,
    /// Jointly-trained dense reranker weights (v6+); empty means "use compiled-in W_DENSE".
    pub dense_weights: Vec<f64>,
    /// Languages the model's ranking is conditioned on (v7+, ISO 639-3) and
    /// their dense weight offsets; empty for language-blind models.
    langs: Vec<String>,
    dense_lang_weights: Vec<Vec<f64>>,
    /// The language the user is typing, as an index into `langs`; `None`
    /// ranks language-blind (shared weights only).
    language: Option<usize>,
    /// Calibrated heuristic/learned blend weights (v7): language-blind and
    /// per language; `None` / empty fall back to the compiled default.
    gamma_auto: Option<f64>,
    gamma_lang: Vec<f64>,
    /// W3: Candidate Union word trie over vocabulary (v1-v7 models).
    word_trie: Option<crate::core::wordtrie::WordTrie>,
    /// Per-language lexicon (v8): the frequency source and the decoding
    /// dictionary, replacing `reranker_data` and `word_trie`.
    lexicon: Option<crate::core::lexicon::Lexicon>,
    pub phonetic_index: crate::core::phonetic_key::PhoneticKeyIndex,
    pub trie: Trie,
    pub context_model: ContextModel,
    pub symspell: SymSpell,
    pub(crate) transliteration_model: TransliterationModel,
    learning_engine: LearningEngine,
    // Read only by the native save path; wasm32 persists via localStorage, so
    // the field is dead there (and clippy -D warnings fails check-wasm).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    dictionary_path: Option<String>,
    pub sparse_table: Option<Vec<i8>>,
    pub sparse_scale: f64,
    /// Previous word for corpus-bigram context (`set_context_word`).
    /// Ephemeral session state: never persisted, never learned.
    /// Optional INT8 pure-Rust Char-Transformer transliterator (`akshar_neural.bin`).
    neural: Option<crate::core::neural::NeuralTranslit>,
    /// Optional INT8 pure-Rust backward `P(roman | dev)` model (`akshar_neural_bwd.bin`).
    neural_bwd: Option<crate::core::neural::NeuralTranslit>,
    prev_word: Option<String>,
    suggestion_cache: RefCell<FxHashMap<String, Vec<(String, u64)>>>,
}

fn colloquial_alt_roman(roman: &str) -> Option<(String, f64, f64)> {
    let b = roman.as_bytes();
    let is_vowel = |c: u8| matches!(c, b'a' | b'e' | b'i' | b'o' | b'u');
    let mut out = Vec::with_capacity(b.len());
    let mut changed_y = false;
    let mut changed_aa = false;
    let mut i = 0;
    while i < b.len() {
        if i + 1 < b.len() && b[i] == b'a' && b[i + 1] == b'a' {
            out.push(b'a');
            changed_aa = true;
            i += 2;
            continue;
        }
        if i > 0
            && i + 1 < b.len()
            && b[i] == b'y'
            && is_vowel(b[i - 1])
            && matches!(b[i + 1], b'e' | b'a' | b'i')
        {
            changed_y = true;
            i += 1;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    if !changed_y && !changed_aa {
        return None;
    }
    let alt = String::from_utf8(out).ok()?;
    let (penalty, min_emit) = if changed_y { (0.75, 2.5) } else { (1.5, 4.5) };
    Some((alt, penalty, min_emit))
}

/// Collect and deduplicate candidates across all generative and empirical sources:
/// (1) generative lattice + dictionary-constrained beam search (`decode_union`),
/// (2) query spelling variants (`qv_alt`),
/// (3) `PhoneticKeyIndex` exact & 1-edit fuzzy neighborhood,
/// (4) factored Nepali morphology (`strip_roman_suffixes`), and
/// (5) English / code-mixed G2P (`generate_english_and_codemixed_candidates`).
///
/// Newly surfaced non-decoder candidates are scored under `decoder.score_candidate`
/// so both training (`train.rs`) and runtime inference share one identical pool.
pub fn collect_unified_candidates(
    roman: &str,
    query_variants: &[crate::core::normalizer::RomanVariant],
    decoder: &ModelDecoder,
    dict: Option<&dyn crate::core::decoder::Dictionary>,
    phonetic_index: &crate::core::phonetic_key::PhoneticKeyIndex,
    eng_decoder: Option<&ModelDecoder>,
    beam_cap: usize,
) -> Vec<crate::core::decoder::DecodedCandidate> {
    use crate::core::decoder::{
        DecodedCandidate, SRC_ENGLISH, SRC_MORPH, SRC_PHON_EXACT, SRC_PHON_FUZZY,
    };

    let mut cands = decoder.decode_union(roman, beam_cap, dict);
    let chunk_tbl = decoder.query_chunk_table(roman);
    for c in &mut cands {
        if c.lm > 25.0 {
            let (em, lm, ak) = decoder.score_candidate_with_table(roman, &chunk_tbl, &c.dev);
            if em + lm < c.emit + c.lm {
                c.emit = em;
                c.lm = lm;
                c.akshara_count = ak;
            }
        }
    }
    let mut index_by_dev: rustc_hash::FxHashMap<String, usize> = cands
        .iter()
        .enumerate()
        .map(|(i, c)| (c.dev.clone(), i))
        .collect();

    // Decode alt-variants (`qv_alt`) only selectively:
    // - Up to 1 alt (penalty <= 1) when primary lattice stalled (<4 candidates) and
    //   PhoneticKeyIndex has no exact match.
    // - Up to 2 alts (penalty <= 2) when input uses colloquial doubled vowels
    //   ("ee"/"oo", ~2% of queries) where Indian/Nepali Romanization maps ee->ी, oo->ू.
    // Whenever an alt finds a lower emission+LM cost for an existing candidate, take the better score.
    let has_ee_oo = roman.contains("ee") || roman.contains("oo");
    let max_alts = if has_ee_oo {
        2
    } else if cands.len() < 4 && phonetic_index.lookup(roman).is_empty() {
        1
    } else {
        0
    };
    let max_penalty = if has_ee_oo { 2 } else { 1 };
    let mut alts_decoded = 0usize;
    if max_alts > 0 {
        for qv_alt in query_variants.iter().skip(1) {
            if qv_alt.penalty > max_penalty || alts_decoded >= max_alts {
                break;
            }
            if qv_alt.roman != roman {
                let alt_cands = decoder.decode_union(&qv_alt.roman, beam_cap, dict);
                for mut c in alt_cands {
                    c.emit += qv_alt.penalty as f64 * 1.5;
                    if let Some(&idx) = index_by_dev.get(&c.dev) {
                        cands[idx].source_flags |= c.source_flags;
                        if c.emit + c.lm < cands[idx].emit + cands[idx].lm {
                            cands[idx].emit = c.emit;
                            cands[idx].lm = c.lm;
                        }
                    } else {
                        index_by_dev.insert(c.dev.clone(), cands.len());
                        cands.push(c);
                    }
                }
                alts_decoded += 1;
            }
        }
    }

    let mut upsert = |dev: String, flag: u8| {
        if let Some(&idx) = index_by_dev.get(&dev) {
            cands[idx].source_flags |= flag;
        } else {
            let (emit, lm, akshara_count) =
                decoder.score_candidate_with_table(roman, &chunk_tbl, &dev);
            index_by_dev.insert(dev.clone(), cands.len());
            cands.push(DecodedCandidate {
                dev,
                emit,
                lm,
                eng_emit: 0.0,
                eng_lm: 0.0,
                akshara_count,
                source_flags: flag,
            });
        }
    };

    let eng_ortho = if !crate::core::ablation::no_english_candidates() {
        crate::core::english_loanword_upgrade::english_orthographic_score(roman)
    } else {
        0.0
    };
    let phon_exact = if crate::core::ablation::no_phonetic_key() {
        &[][..]
    } else {
        phonetic_index.lookup(roman)
    };
    if !crate::core::ablation::no_phonetic_key() {
        for word in phon_exact.iter().take(8) {
            upsert(word.clone(), SRC_PHON_EXACT);
        }
        for word in phonetic_index.lookup_fuzzy(roman).take(6) {
            upsert(word.clone(), SRC_PHON_FUZZY);
        }
        for (rsuf, dsuf) in crate::core::phonetic_key::strip_roman_suffixes(roman) {
            let stem_len = roman.len().saturating_sub(rsuf.len());
            let stem = &roman[..stem_len];
            for base_word in phonetic_index.lookup(stem).iter().take(3) {
                let inflected =
                    crate::core::phonetic_key::attach_devanagari_suffix(base_word, dsuf);
                upsert(inflected, SRC_MORPH);
            }
        }
        if !crate::core::ablation::no_english_candidates() {
            for cand in
                crate::core::english_loanword_upgrade::generate_english_and_codemixed_candidates(
                    roman,
                )
            {
                upsert(cand.devanagari, SRC_ENGLISH);
            }
            if let Some(eng_dec) = eng_decoder {
                if phon_exact.is_empty() || eng_ortho >= 0.15 {
                    for ec in eng_dec.decode_detailed(roman, 8) {
                        upsert(ec.dev, SRC_ENGLISH);
                    }
                }
            }
        }
    }

    // Remove eng_ortho < 0.15 gate so AK-Freq stays at 84.91%
    if let Some((alt_roman, alt_penalty, min_emit)) = colloquial_alt_roman(roman) {
        let needs_repair = cands
            .iter()
            .any(|c| (c.source_flags & (SRC_PHON_EXACT | SRC_MORPH)) != 0 && c.emit > min_emit);
        if needs_repair {
            let alt_tbl = decoder.query_chunk_table(&alt_roman);
            for c in &mut cands {
                if (c.source_flags & (SRC_PHON_EXACT | SRC_MORPH)) != 0 && c.emit > min_emit {
                    let (em, _, _) =
                        decoder.score_candidate_with_table(&alt_roman, &alt_tbl, &c.dev);
                    let adj = em + alt_penalty;
                    if adj < c.emit {
                        c.emit = adj;
                    }
                }
            }
        }
    }

    if let Some(eng_dec) = eng_decoder.filter(|_| eng_ortho >= 0.15) {
        let eng_tbl = eng_dec.query_chunk_table(roman);
        for c in &mut cands {
            let (e_emit, e_lm, _) = eng_dec.score_candidate_with_table(roman, &eng_tbl, &c.dev);
            c.eng_emit = e_emit;
            c.eng_lm = e_lm;
        }
    }

    cands
}

impl ImeEngine {
    pub fn new() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let unified_path = data_path("akshar.model");
            if unified_path.exists() {
                match crate::core::unified::UnifiedModel::load(&unified_path) {
                    Ok(unified) => return Self::from_unified(unified),
                    Err(e) => eprintln!(
                        "[akshar] WARNING: failed to load {}: {e}; falling back to legacy/empty model",
                        unified_path.display()
                    ),
                }
            }
        }
        let model = load_model_or_default();
        #[cfg(not(target_arch = "wasm32"))]
        if model.aksharas.is_empty() {
            eprintln!(
                "[akshar] WARNING: akshar.model not found (checked AKSHAR_DATA_DIR, data/, ~/.local/share/akshar-ime/, /usr/share/akshar-ime/). Engine is running empty."
            );
        }
        let decoder = ModelDecoder::with_config(
            model,
            DecoderConfig {
                beam_width: decoder_beam(),
                ..DecoderConfig::default()
            },
        );
        let reranker_data = load_reranker_data();
        let word_trie = reranker_data.as_ref().map(|v| {
            crate::core::wordtrie::WordTrie::from_freq_map(
                &v.freq,
                &|a| decoder.model.akshara_id(a),
                1,
            )
        });
        Self {
            decoder,
            eng_decoder: None,
            reranker_data,
            dense_mean: Vec::new(),
            dense_std: Vec::new(),
            dense_weights: Vec::new(),
            langs: Vec::new(),
            dense_lang_weights: Vec::new(),
            language: None,
            gamma_auto: None,
            gamma_lang: Vec::new(),
            word_trie,
            lexicon: None,
            phonetic_index: crate::core::phonetic_key::PhoneticKeyIndex::default(),
            trie: Trie::new(),
            context_model: ContextModel::new(CONTEXT_WINDOW_SIZE),
            symspell: SymSpell::default(),
            transliteration_model: TransliterationModel::new(),
            learning_engine: LearningEngine::new(),
            dictionary_path: None,
            sparse_table: None,
            sparse_scale: crate::core::reranker_weights::DEFAULT_SPARSE_SCALE,
            neural: load_neural_or_none("akshar_neural.bin"),
            neural_bwd: load_bwd_neural_or_none(),
            prev_word: None,
            suggestion_cache: RefCell::new(FxHashMap::default()),
        }
    }

    /// Construct engine directly from a unified model container.
    pub fn from_unified(mut unified: crate::core::unified::UnifiedModel) -> Self {
        unified.translit.build_trigram_index();
        // Normalisation statistics travel with the model from v5 on; older
        // containers leave these empty and fall back to the compiled-in ones.
        let dense_mean = std::mem::take(&mut unified.dense_mean);
        let dense_std = std::mem::take(&mut unified.dense_std);
        // Jointly-trained dense weights travel with the model from v6 on; older
        // containers leave this empty and the reranker falls back to W_DENSE.
        let dense_weights = std::mem::take(&mut unified.dense_weights);
        // Language-conditioned ranking travels with the model from v7 on.
        let langs = std::mem::take(&mut unified.langs);
        let dense_lang_weights = std::mem::take(&mut unified.dense_lang_weights);
        let eng_decoder = unified.eng_translit.take().map(|et| {
            ModelDecoder::with_config(
                et,
                DecoderConfig {
                    beam_width: 8,
                    ..DecoderConfig::default()
                },
            )
        });
        let decoder = ModelDecoder::with_config(
            unified.translit,
            DecoderConfig {
                beam_width: decoder_beam(),
                ..DecoderConfig::default()
            },
        );
        // v8 carries the per-language lexicon automaton: it is the frequency
        // source and the decoding dictionary, so none of the older in-memory
        // structures (a HashMap vocabulary, its rank map and a HashMap-per-node
        // word trie -- ~300 MB of RAM for 470k words) is built.  A lexicon that
        // fails to parse falls back to them.
        let lexicon = unified
            .lexicon
            .take()
            .and_then(|data| crate::core::lexicon::Lexicon::from_data(data).ok());
        let (word_trie, reranker_data) = if lexicon.is_some() {
            (None, None)
        } else {
            let ranks = crate::core::reranker::FreqRanks::from_freq_map(&unified.vocab_freq);
            let word_trie = crate::core::wordtrie::WordTrie::from_freq_map(
                &unified.vocab_freq,
                &|a| decoder.model.akshara_id(a),
                1,
            );
            let data = crate::core::reranker::RerankerData {
                freq: unified.vocab_freq,
                ranks,
            };
            (Some(word_trie), Some(data))
        };
        let phonetic_index = if crate::core::ablation::no_phonetic_key() {
            crate::core::phonetic_key::PhoneticKeyIndex::default()
        } else if let Some(ref lex) = lexicon {
            #[cfg(not(target_arch = "wasm32"))]
            let min_lvl = std::env::var("AKSHAR_PHON_MIN_LEVEL")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(12);
            #[cfg(target_arch = "wasm32")]
            let min_lvl = 12u8;
            crate::core::phonetic_key::PhoneticKeyIndex::build_from_lexicon(lex, min_lvl)
        } else {
            crate::core::phonetic_key::PhoneticKeyIndex::default()
        };
        let default_language = (langs.len() == 1).then_some(0);
        Self {
            decoder,
            eng_decoder,
            reranker_data,
            dense_mean,
            dense_std,
            dense_weights,
            langs,
            dense_lang_weights,
            language: default_language,
            gamma_auto: unified.gamma_auto,
            gamma_lang: std::mem::take(&mut unified.gamma_lang),
            word_trie,
            lexicon,
            phonetic_index,
            trie: Trie::new(),
            context_model: ContextModel::new(CONTEXT_WINDOW_SIZE),
            symspell: SymSpell::default(),
            transliteration_model: TransliterationModel::new(),
            learning_engine: LearningEngine::new(),
            dictionary_path: None,
            sparse_table: if unified.sparse_reranker_table.is_empty() {
                None
            } else {
                Some(unified.sparse_reranker_table)
            },
            sparse_scale: if unified.sparse_scale > 0.0 {
                unified.sparse_scale
            } else {
                crate::core::reranker_weights::DEFAULT_SPARSE_SCALE
            },
            neural: load_neural_or_none("akshar_neural.bin"),
            neural_bwd: load_bwd_neural_or_none(),
            prev_word: None,
            suggestion_cache: RefCell::new(FxHashMap::default()),
        }
    }

    /// Load engine from a unified model file (`akshar.model`).
    pub fn from_unified_file(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        let unified = crate::core::unified::UnifiedModel::load(path)?;
        Ok(Self::from_unified(unified))
    }

    /// Load engine from in-memory unified model bytes.
    pub fn from_unified_bytes(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let unified = crate::core::unified::UnifiedModel::from_bytes(bytes)?;
        Ok(Self::from_unified(unified))
    }

    pub fn from_file_or_new(path: &str) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let p = std::path::Path::new(path);
            let mut engine = if p.exists() {
                match load_from_disk(p) {
                    Ok(e) => e,
                    Err(e) => {
                        let bak = p.with_extension("bin.bak");
                        eprintln!(
                            "[akshar] WARNING: failed to load user dictionary {}: {e}; backing up to {} and starting fresh",
                            p.display(),
                            bak.display()
                        );
                        let _ = std::fs::rename(p, &bak);
                        Self::new()
                    }
                }
            } else {
                Self::new()
            };
            engine.dictionary_path = Some(path.to_string());
            engine
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = path;
            Self::new()
        }
    }

    /// Create engine from raw model bytes (no filesystem).
    ///
    /// `_lexicon_bytes` is accepted and ignored. The corpus roman->devanagari
    /// lexicon was removed on 2026-09-06: it was dead by construction on the
    /// unified-container path (`from_unified` never loaded one) and measured a
    /// 0.00pp contribution on every Aksharantar split. The parameter is kept so
    /// existing JS callers of `createEngine(model, lexicon, weights)` keep
    /// compiling; pass `None`.
    pub fn from_bytes(
        model_bytes: &[u8],
        _lexicon_bytes: Option<&[u8]>,
        reranker_json: Option<&str>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::from_bytes_with_weights(model_bytes, _lexicon_bytes, reranker_json)
    }

    /// Build from bytes, allowing caller to supply already-parsed model.
    pub fn from_model(model: TranslitModel) -> Self {
        let decoder = ModelDecoder::with_config(
            model,
            DecoderConfig {
                beam_width: decoder_beam(),
                ..DecoderConfig::default()
            },
        );
        let reranker_data = load_reranker_data();
        let word_trie = reranker_data.as_ref().map(|v| {
            crate::core::wordtrie::WordTrie::from_freq_map(
                &v.freq,
                &|a| decoder.model.akshara_id(a),
                1,
            )
        });
        Self {
            decoder,
            eng_decoder: None,
            reranker_data,
            dense_mean: Vec::new(),
            dense_std: Vec::new(),
            dense_weights: Vec::new(),
            langs: Vec::new(),
            dense_lang_weights: Vec::new(),
            language: None,
            gamma_auto: None,
            gamma_lang: Vec::new(),
            word_trie,
            lexicon: None,
            phonetic_index: crate::core::phonetic_key::PhoneticKeyIndex::default(),
            trie: Trie::new(),
            context_model: ContextModel::new(CONTEXT_WINDOW_SIZE),
            symspell: SymSpell::new(MAX_EDIT_DISTANCE),
            transliteration_model: HashMap::new(),
            learning_engine: LearningEngine::new(),
            dictionary_path: None,
            sparse_table: None,
            sparse_scale: crate::core::reranker_weights::DEFAULT_SPARSE_SCALE,
            neural: load_neural_or_none("akshar_neural.bin"),
            neural_bwd: load_bwd_neural_or_none(),
            prev_word: None,
            suggestion_cache: RefCell::new(FxHashMap::default()),
        }
    }

    pub fn from_bytes_with_weights(
        model_bytes: &[u8],
        _lexicon_bytes: Option<&[u8]>,
        reranker_json: Option<&str>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // The browser fetches whatever `create_engine(model_url, ...)` was
        // pointed at.  Since the unified container exists that is normally
        // `akshar.model`, which carries the vocabulary, reranker table and
        // bigrams as well as the translit model — parsing it as a bare
        // TranslitModel fails outright, and before this dispatch the WASM path
        // could only ever load the legacy `translit_model.bin`.
        //
        // Detect the container by its magic and take the full path when it is
        // one, so the browser gets the vocabulary prior and the trained sparse
        // reranker instead of silently running without them.
        if model_bytes.len() >= 4 && model_bytes[..4] == crate::core::unified::UNIFIED_MAGIC {
            return Ok(Self::from_unified(
                crate::core::unified::UnifiedModel::from_bytes(model_bytes)?,
            ));
        }

        let model = TranslitModel::from_bytes(model_bytes)?;
        if !model.validate() {
            return Err("invalid translit model".into());
        }
        let _ = reranker_json;
        Ok(Self::from_model(model))
    }

    /// Serialise learned state (trie + context + symspell) to bytes for persistence.
    pub fn learned_state_to_bytes(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let state = crate::persistence::SerializableState::from_engine(self);
        state.to_bytes()
    }

    /// Load learned state from bytes (e.g. from localStorage).
    pub fn load_learned_state_from_bytes(
        &mut self,
        bytes: &[u8],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let state = crate::persistence::SerializableState::from_bytes(bytes)?;
        state.apply_to_engine(self);
        Ok(())
    }

    /// Drop cached suggestion lists (called on learning / state import).
    pub fn clear_suggestion_cache(&self) {
        self.suggestion_cache.borrow_mut().clear();
    }

    /// Entry point for every runtime (IBus C layer, WASM).
    ///
    /// Only ASCII letters go through the statistical model.  Everything else
    /// the user types is a literal that keeps its place: digits become
    /// Devanagari digits and punctuation is mapped by [`devanagari_literal`]
    /// (`.` → `।`, `..` → `॥`, the rest unchanged).  A literal-only input
    /// returns its mapping, never an empty list -- an empty answer for `,`
    /// or `?` once made the IBus front end swallow the keystroke.
    pub fn get_suggestions(&self, prefix: &str, count: usize) -> Vec<(String, u64)> {
        if prefix.is_empty() {
            return vec![];
        }
        let count = count.max(1);
        // Suggestion cache: pure prefix -> ranked list. No hard-coded size;
        // derived from env AKSHAR_CACHE_SIZE, default 256. Clears on learning.
        if let Some(cached) = self.suggestion_cache.borrow().get(prefix) {
            if cached.len() >= count {
                return cached[..count].to_vec();
            }
        }
        let finish = |out: Vec<(String, u64)>| {
            // cache for next keystroke; evict when over limit
            let mut cache = self.suggestion_cache.borrow_mut();
            if cache.len() >= cache_limit() {
                cache.clear();
            }
            cache.insert(prefix.to_string(), out.clone());
            out
        };

        // 0. Special token suggestions: raw Latin bypass (URLs, emails, @handles, #hashtags, identifiers),
        //    time expressions (e.g. "10am", "10:30pm", "a.m.", "p.m."), units ("10kg"), and uppercase acronyms.
        //    Also handle bracketed/quoted forms like "(10am)" or "\"10kg\"".
        if let Some(mut special) =
            crate::core::english_loanword_upgrade::special_token_suggestions(prefix)
        {
            special.truncate(count);
            return finish(special);
        }
        let inner =
            prefix.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '"'));
        if !inner.is_empty() && inner.len() < prefix.len() {
            if let Some(mut special) =
                crate::core::english_loanword_upgrade::special_token_suggestions(inner)
            {
                let start_off = prefix.find(inner).unwrap_or(0);
                let lead = devanagari_literal(&prefix[..start_off]);
                let trail = devanagari_literal(&prefix[start_off + inner.len()..]);
                for (s, _) in special.iter_mut() {
                    *s = format!("{lead}{s}{trail}");
                }
                special.truncate(count);
                return finish(special);
            }
        }

        // Maximal runs of letters (words for the model) and of everything
        // else (literals), in input order.
        let mut runs: Vec<(bool, &str)> = Vec::new(); // (is_word, text)
        let (mut start, mut current) = (0, None);
        for (i, c) in prefix.char_indices() {
            let is_word = c.is_ascii_alphabetic();
            if let Some(w) = current.filter(|&w| w != is_word) {
                runs.push((w, &prefix[start..i]));
                start = i;
            }
            current = Some(is_word);
        }
        if let Some(w) = current {
            runs.push((w, &prefix[start..]));
        }

        let words = runs.iter().filter(|(w, _)| *w).count();
        match words {
            // Pure literal: "123" -> "१२३", "." -> "।", "?" -> "?".
            0 => {
                let text: String = runs.iter().map(|(_, t)| devanagari_literal(t)).collect();
                finish(vec![(text, FRESH_SCALE as u64)])
            }
            // One word with literals at its edges ("namaste.", "(ram)", "12na"):
            // the full ranked list, each suggestion wrapped in the literals.
            1 => {
                let (mut lead, mut trail, mut word) = (String::new(), String::new(), "");
                for (is_word, t) in &runs {
                    match (*is_word, word.is_empty()) {
                        (true, _) => word = t,
                        (false, true) => lead.push_str(&devanagari_literal(t)),
                        (false, false) => trail.push_str(&devanagari_literal(t)),
                    }
                }
                let mut out = self.suggestions_for_roman(word, count);
                for (s, _) in out.iter_mut() {
                    *s = format!("{lead}{s}{trail}");
                }
                finish(out)
            }
            // Literals between words ("ram-shyam", "ka2024ma"): each word's
            // top choice, interleaved with the literals -- one combined result.
            _ => {
                let mut combined = String::new();
                for (is_word, t) in &runs {
                    if *is_word {
                        if let Some((top, _)) = self.suggestions_for_roman(t, 1).first() {
                            combined.push_str(top);
                        }
                    } else {
                        combined.push_str(&devanagari_literal(t));
                    }
                }
                finish(vec![(combined, FRESH_SCALE as u64)])
            }
        }
    }

    /// The statistical path: roman (letters only) -> ranked Devanagari words.
    fn suggestions_for_roman(&self, prefix: &str, count: usize) -> Vec<(String, u64)> {
        if prefix.is_empty() {
            return vec![];
        }
        let query_variants = if crate::core::ablation::no_variants() {
            vec![crate::core::normalizer::RomanVariant {
                roman: prefix.to_string(),
                penalty: 0,
            }]
        } else {
            expand_query_variants(prefix, QUERY_VARIANT_LIMIT)
        };

        let mut candidates: HashMap<String, u64> = HashMap::new();
        let mut add = |dev: String, score: u64| {
            candidates
                .entry(dev)
                .and_modify(|s| *s = (*s).max(score))
                .or_insert(score);
        };

        let unified_mode = self.dense_weights.len() >= crate::core::reranker::DENSE_DIM;

        // 1. Fresh transliterations + discriminative reranking.
        let mut fresh_scores: HashMap<String, u64> = HashMap::new();
        if let Some(qv) = query_variants.first() {
            let roman = qv.roman.as_str();
            // The dictionary to intersect the lattice with, and what the
            // ranker knows about word frequency: the lexicon (v8, in the
            // query's language or best of all), else the legacy vocabulary.
            let lexicon_dict =
                self.lexicon
                    .as_ref()
                    .map(|lexicon| crate::core::decoder::LexiconDict {
                        lexicon,
                        keys: self.decoder.akshara_keys(),
                    });
            let dict: Option<&dyn crate::core::decoder::Dictionary> = match &lexicon_dict {
                Some(d) => Some(d),
                None => self
                    .word_trie
                    .as_ref()
                    .map(|t| t as &dyn crate::core::decoder::Dictionary),
            };
            let lexicon_counts =
                self.lexicon
                    .as_ref()
                    .map(|lexicon| crate::core::reranker::LexiconCounts {
                        lexicon,
                        lang: self
                            .language
                            .and_then(|l| self.langs.get(l))
                            .and_then(|code| lexicon.lang_index(code)),
                    });
            let vocab_counts =
                self.reranker_data
                    .as_ref()
                    .map(|d| crate::core::reranker::VocabCounts {
                        freq: &d.freq,
                        ranks: &d.ranks,
                    });
            let counts: Option<&dyn crate::core::reranker::WordCounts> = match &lexicon_counts {
                Some(c) => Some(c),
                None => vocab_counts
                    .as_ref()
                    .map(|c| c as &dyn crate::core::reranker::WordCounts),
            };
            let cands = if unified_mode {
                collect_unified_candidates(
                    roman,
                    &query_variants,
                    &self.decoder,
                    dict,
                    &self.phonetic_index,
                    self.eng_decoder.as_ref(),
                    (count * 4).max(50),
                )
            } else {
                let mut cands = self.decoder.decode_union(roman, (count * 4).max(50), dict);
                let mut alts_decoded = 0usize;
                for qv_alt in query_variants.iter().skip(1) {
                    if qv_alt.penalty > 2 || alts_decoded >= 2 {
                        break;
                    }
                    if qv_alt.roman != roman {
                        let alt_cands =
                            self.decoder
                                .decode_union(&qv_alt.roman, (count * 4).max(50), dict);
                        let mut seen: rustc_hash::FxHashSet<String> =
                            cands.iter().map(|c| c.dev.clone()).collect();
                        for mut c in alt_cands {
                            c.emit += qv_alt.penalty as f64 * 1.5;
                            if seen.insert(c.dev.clone()) {
                                cands.push(c);
                            }
                        }
                        alts_decoded += 1;
                    }
                }
                cands
            };
            let zero = crate::core::reranker::NoCounts;
            let counts: &dyn crate::core::reranker::WordCounts = counts.unwrap_or(&zero);
            let mut ranked: Vec<(String, f64)> = crate::core::reranker::rerank_with_norm(
                roman,
                &cands,
                counts,
                self.sparse_table.as_deref(),
                Some(self.sparse_scale),
                crate::core::reranker::DenseNorm::from_model(&self.dense_mean, &self.dense_std),
                if self.dense_weights.is_empty() {
                    None
                } else {
                    Some(&self.dense_weights)
                },
                self.language.and_then(|index| {
                    self.dense_lang_weights
                        .get(index)
                        .map(|dense| crate::core::reranker::LangCond { index, dense })
                }),
                self.language
                    .and_then(|l| self.gamma_lang.get(l).copied())
                    .or(self.gamma_auto)
                    .or(unified_mode.then_some(1.0)),
            );
            if !unified_mode {
                for (dev, s) in &mut ranked {
                    let fidelity = crate::core::phonetic_key::matra_fidelity_score(roman, dev);
                    *s += fidelity;
                }
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
            let mut ctx_winners: rustc_hash::FxHashMap<String, f64> =
                rustc_hash::FxHashMap::default();
            if let Some(ref prev) = self.prev_word {
                let s_top = ranked.first().map(|(_, s)| *s).unwrap_or(0.0);
                for (dev, s) in &ranked {
                    if s_top - *s <= 0.65 {
                        let bonus = crate::core::context::nepali_context_delta(prev, dev);
                        if bonus > 0.0 {
                            ctx_winners.insert(dev.clone(), bonus);
                        }
                    }
                }
            }
            let lex_lang_idx = self.lexicon.as_ref().and_then(|l| {
                self.language
                    .and_then(|idx| self.langs.get(idx))
                    .and_then(|code| l.lang_index(code))
            });
            let mut neural_ran = false;
            if let Some(neural) = self
                .neural
                .as_ref()
                .filter(|_| !crate::core::ablation::no_neural())
            {
                let gate = neural_gate_margin();
                let eng_ortho =
                    crate::core::english_loanword_upgrade::english_orthographic_score(roman) as f64;
                let wf_top_lvl = ranked
                    .first()
                    .and_then(|(w, _)| self.lexicon.as_ref().map(|l| l.level(w, lex_lang_idx)))
                    .unwrap_or(0);
                let wf_gap = if ranked.len() >= 2 {
                    ranked[0].1 - ranked[1].1
                } else {
                    0.0
                };
                // Confidence gate: skip neural on unambiguous high-frequency native FST hits,
                // or SMS colloquial shortcuts (`xa->छ`, `vayo->भयो`, `hunxa->हुन्छ`) that the
                // formal-corpus neural model has never seen.
                let sms_shortcut = ranked.first().is_some_and(|(top_dev, _)| {
                    (roman.contains('x') || roman.starts_with('v'))
                        && eng_ortho < 0.25
                        && crate::core::multi_key_generator::project_colloquial_keys(top_dev)
                            .iter()
                            .any(|k| k == roman)
                });
                let skip_neural = sms_shortcut
                    || (gate > 0.0 && wf_gap >= gate && wf_top_lvl >= 60 && eng_ortho < 0.15);
                if !skip_neural {
                    neural_ran = true;
                    let (beam, _lex_alpha, _wfst_beta) = neural_fusion_params();
                    let w = neural_fusion_weights();
                    let enc = neural.encode(roman);
                    let n_cands = neural.decode_beam_with_enc(&enc, beam, beam);
                    let wf_top = ranked.first().map(|(_, s)| *s).unwrap_or(0.0);
                    // Expanded top-32 WFST pool (captures ranks 17..32 dropped by old take(16)).
                    let mut pool: Vec<(String, f64, bool, usize)> =
                        Vec::with_capacity(n_cands.len() + 32);
                    let mut seen: rustc_hash::FxHashMap<String, usize> =
                        rustc_hash::FxHashMap::default();
                    for (wf_r, (dev, s)) in ranked.iter().take(32).enumerate() {
                        if !seen.contains_key(dev.as_str()) {
                            seen.insert(dev.clone(), pool.len());
                            pool.push((dev.clone(), *s - wf_top, true, wf_r));
                        }
                    }
                    let mut n_scores: rustc_hash::FxHashMap<String, (f32, usize)> =
                        rustc_hash::FxHashMap::default();
                    for (nr, (dev, lp)) in n_cands.into_iter().enumerate() {
                        n_scores.insert(dev.clone(), (lp, nr));
                        if !seen.contains_key(dev.as_str()) {
                            seen.insert(dev.clone(), pool.len());
                            pool.push((dev, 0.0, false, 32));
                        }
                    }
                    let missing: Vec<&str> = pool
                        .iter()
                        .filter(|(d, _, _, _)| !n_scores.contains_key(d.as_str()))
                        .map(|(d, _, _, _)| d.as_str())
                        .collect();
                    if !missing.is_empty() {
                        let scored = neural.score_candidates(&enc, &missing);
                        for (d, sc) in missing.into_iter().zip(scored) {
                            n_scores.insert(d.to_string(), (sc, usize::MAX));
                        }
                    }
                    let best_nlp = n_scores
                        .values()
                        .map(|(lp, _)| *lp as f64)
                        .fold(f64::NEG_INFINITY, f64::max)
                        .max(-50.0);

                    // Score top-12 candidates (ranked by preliminary forward+WFST) with the
                    // optional backward `P(roman | dev)` model for noisy-channel reranking.
                    let roman_len = roman.chars().count().max(1) as f64;
                    let mut bwd_scores: rustc_hash::FxHashMap<usize, f64> =
                        rustc_hash::FxHashMap::default();
                    if let Some(bwd) = self
                        .neural_bwd
                        .as_ref()
                        .filter(|_| !crate::core::ablation::no_neural())
                    {
                        let mut prelim: Vec<(usize, f64)> = pool
                            .iter()
                            .enumerate()
                            .map(|(idx, (dev, wf_delta, in_wfst, _))| {
                                let nlp = n_scores
                                    .get(dev.as_str())
                                    .map(|(lp, _)| *lp as f64)
                                    .unwrap_or(-50.0);
                                let wf_t = if *in_wfst { 0.8 * wf_delta } else { -2.0 };
                                (idx, nlp + wf_t)
                            })
                            .collect();
                        prelim.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for (idx, _) in prelim.into_iter().take(12) {
                            let benc = bwd.encode(&pool[idx].0);
                            let sc = bwd.score_candidates(&benc, &[roman])[0] as f64;
                            bwd_scores.insert(idx, sc);
                        }
                    }

                    #[cfg(not(target_arch = "wasm32"))]
                    let dump_path = std::env::var("AKSHAR_DUMP_FUSION").ok();
                    #[cfg(not(target_arch = "wasm32"))]
                    let mut dump_lines = if dump_path.is_some() {
                        String::with_capacity(pool.len() * 144)
                    } else {
                        String::new()
                    };

                    let bwd_fallback = bwd_scores
                        .values()
                        .copied()
                        .fold(f64::INFINITY, f64::min)
                        .min(-6.0)
                        - 2.0;

                    let mut fused: Vec<(String, f64)> = Vec::with_capacity(pool.len());
                    for (idx, (dev, wf_delta, in_wfst, wf_rank)) in pool.into_iter().enumerate() {
                        let (nlp_f32, nr) = n_scores
                            .get(dev.as_str())
                            .copied()
                            .unwrap_or((-50.0, usize::MAX));
                        let in_n_beam = nr != usize::MAX;
                        let lex_lvl_u8 = self
                            .lexicon
                            .as_ref()
                            .map(|l| l.level(&dev, lex_lang_idx))
                            .unwrap_or(0);
                        let col_hit =
                            crate::core::multi_key_generator::project_colloquial_keys(&dev)
                                .iter()
                                .any(|k| k == roman);
                        let bwd_nlp =
                            bwd_scores
                                .get(&idx)
                                .copied()
                                .unwrap_or(if self.neural_bwd.is_some() {
                                    bwd_fallback
                                } else {
                                    0.0
                                });
                        let f = extract_fusion_features(
                            &dev,
                            nlp_f32 as f64,
                            best_nlp,
                            in_n_beam,
                            nr,
                            wf_delta,
                            in_wfst,
                            wf_rank,
                            lex_lvl_u8,
                            col_hit,
                            eng_ortho,
                            bwd_nlp,
                            roman_len,
                        );
                        #[cfg(not(target_arch = "wasm32"))]
                        if dump_path.is_some() {
                            use std::fmt::Write;
                            let _ = write!(dump_lines, "{roman}\t{dev}");
                            for v in f {
                                let _ = write!(dump_lines, "\t{v:.6}");
                            }
                            dump_lines.push('\n');
                        }
                        let mut s = 0.0f64;
                        for (wv, fv) in w.iter().zip(f.iter()) {
                            s += wv * fv;
                        }
                        fused.push((dev, s));
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(ref dp) = dump_path {
                        use std::io::Write;
                        if let Ok(mut file) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(dp)
                        {
                            let _ = file.write_all(dump_lines.as_bytes());
                        }
                    }
                    fused.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let fused_set: rustc_hash::FxHashSet<String> =
                        fused.iter().map(|(d, _)| d.clone()).collect();
                    let tail_base = fused.last().map(|(_, s)| *s).unwrap_or(0.0) - 1.0;
                    for (i, (dev, _)) in ranked.into_iter().enumerate() {
                        if !fused_set.contains(&dev) {
                            fused.push((dev, tail_base - (i as f64) * 1e-4));
                        }
                    }
                    ranked = fused;
                }
            }
            if !ctx_winners.is_empty() {
                let s_top = ranked.first().map(|(_, s)| *s).unwrap_or(0.0);
                let mut changed = false;
                if neural_ran {
                    // The neural models are context-free; preserve grammatical agreement only
                    // for candidates already competitive in WFST (0.65 window) and fused top-5.
                    for (rank_i, (dev, s)) in ranked.iter_mut().take(5).enumerate() {
                        if let Some(&bonus) = ctx_winners.get(dev.as_str()) {
                            *s = s_top + bonus + (5 - rank_i) as f64 * 1e-4;
                            changed = true;
                        }
                    }
                } else {
                    for (dev, s) in &mut ranked {
                        if let Some(&bonus) = ctx_winners.get(dev.as_str()) {
                            if s_top - *s <= 0.65 {
                                *s += bonus;
                                changed = true;
                            }
                        }
                    }
                }
                if changed {
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            }

            let s_max = ranked.first().map(|(_, s)| *s).unwrap_or(0.0);
            for (dev, s) in ranked {
                let cost = (s_max - s).max(0.0);
                let score = (FRESH_SCALE / (1.0 + cost)).round().max(1.0) as u64;
                fresh_scores.insert(dev.clone(), score);
                add(dev, score);
            }
        }

        // 2. Legacy empirical phonetic-key & English bands for pre-E3 containers (< 45 dims).
        let lex_lang_idx = self.lexicon.as_ref().and_then(|l| {
            self.language
                .and_then(|idx| self.langs.get(idx))
                .and_then(|code| l.lang_index(code))
        });
        let mut eng_cand_set: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();

        if !unified_mode && !crate::core::ablation::no_phonetic_key() {
            if let Some(qv) = query_variants.first() {
                let roman = qv.roman.as_str();

                // 2a. Exact key match.
                for word in self.phonetic_index.lookup(roman).iter().take(8) {
                    let lvl = self
                        .lexicon
                        .as_ref()
                        .map(|l| l.level(word, lex_lang_idx))
                        .unwrap_or(128) as u64;
                    let score = 480_000 + (lvl * 450);
                    add(word.clone(), score);
                }

                // 2b. Deletion-1 fuzzy neighborhood.
                //    Calibrated to sit below user-learned fuzzy words (450,000)
                //    so words the user confirmed always outrank unconfirmed fuzzy guesses.
                for word in self.phonetic_index.lookup_fuzzy(roman).take(8) {
                    let lvl = self
                        .lexicon
                        .as_ref()
                        .map(|l| l.level(word, lex_lang_idx))
                        .unwrap_or(128) as u64;
                    let score = 380_000 + (lvl * 250);
                    add(word.clone(), score);
                }

                // 2c. Factored morphology generation.
                //    Strip known roman suffixes → find stem in phonetic index →
                //    reconstruct inflected Devanagari candidate.
                let stripped = crate::core::phonetic_key::strip_roman_suffixes(roman);
                for (rsuf, dsuf) in &stripped {
                    let stem_len = roman.len().saturating_sub(rsuf.len());
                    let stem = &roman[..stem_len];
                    // Exact stem key lookup only (fuzzy on top of morphology is noisy).
                    for base_word in self.phonetic_index.lookup(stem).iter().take(4) {
                        // Reconstruct: append the Devanagari suffix to the base word.
                        let inflected =
                            crate::core::phonetic_key::attach_devanagari_suffix(base_word, dsuf);
                        let lvl = self
                            .lexicon
                            .as_ref()
                            .map(|l| l.level(base_word, lex_lang_idx))
                            .unwrap_or(64) as u64;
                        // Morphological candidates are lower confidence than exact dictionary keys.
                        let score = 350_000 + (lvl * 250);
                        add(inflected, score);
                    }
                }

                // 2d. English loanword & code-mixed phonemic transduction.
                //     Deduplicated: `generate_english_and_codemixed_candidates` already runs
                //     `english_to_devanagari` once for suffix-stripped stems and full word.
                if !crate::core::ablation::no_english_candidates() {
                    for cand in
                        crate::core::english_loanword_upgrade::generate_english_and_codemixed_candidates(
                            roman,
                        )
                    {
                        let full_lvl = self
                            .lexicon
                            .as_ref()
                            .map(|l| l.level(&cand.devanagari, lex_lang_idx))
                            .unwrap_or(0) as u64;

                        let stem_lvl = if !cand.nepali_suffix_devanagari.is_empty() {
                            let dev_stem = cand
                                .devanagari
                                .strip_suffix(&cand.nepali_suffix_devanagari)
                                .unwrap_or(&cand.devanagari);
                            self.lexicon
                                .as_ref()
                                .map(|l| l.level(dev_stem, lex_lang_idx))
                                .unwrap_or(0) as u64
                        } else {
                            0
                        };

                        let effective_lvl = full_lvl.max(stem_lvl);

                        let score = if effective_lvl > 0 {
                            // Attested in the 700k lexicon (full word or attested stem + suffix)
                            500_000 + ((cand.confidence * 70_000.0) as u64) + (effective_lvl * 400)
                        } else {
                            // Unattested in lexicon: reachability band
                            390_000 + ((cand.confidence * 40_000.0) as u64)
                        };
                        eng_cand_set.insert(cand.devanagari.clone());
                        add(cand.devanagari, score);
                    }
                }
            }
        }

        for qv in &query_variants {
            let roman = qv.roman.as_str();

            // 3. User-learned dictionary (trie).  The trie search is by roman
            //    PREFIX: a word confirmed for exactly this roman outranks every
            //    other source, but a learned word this roman merely begins is a
            //    completion -- listed, never the default commit.  (Ranking
            //    completions in the exact band made "na" + space commit नमस्ते
            //    once "namaste" had been typed.)
            for (word_id, freq) in self.trie.get_top_k_suggestions(roman, count * 3) {
                if let Some(meta) = self.trie.metadata_store.get(word_id) {
                    let score = if meta.variants.contains(roman) {
                        user_trie_base().saturating_add(freq)
                    } else {
                        COMPLETION_BASE + freq.min(COMPLETION_FREQ_CAP)
                    };
                    add(meta.devanagari.clone(), score);
                }
            }

            // 4. Fuzzy matches over user-learned roman variants (typo tolerance).
            for word_id in self.symspell.lookup(roman) {
                if let Some(meta) = self.trie.metadata_store.get(word_id) {
                    if let Some(min_dist) = self.min_roman_distance(roman, meta, MAX_EDIT_DISTANCE)
                    {
                        let dist_penalty = (min_dist as u64) * FUZZY_DISTANCE_PENALTY_SCALE;
                        let score = fuzzy_base().saturating_sub(dist_penalty);
                        add(meta.devanagari.clone(), score);
                    }
                }
            }
        }

        // 5. Context re-rank for words the user has typed before.
        let mut with_ids: Vec<(WordId, u64)> = candidates
            .iter()
            .filter_map(|(dev, score)| {
                self.trie
                    .find_word_id_by_devanagari(dev)
                    .map(|id| (id, *score))
            })
            .collect();
        self.context_model.rerank_suggestions(&mut with_ids);
        for (id, new_score) in with_ids {
            if let Some(dev) = self.trie.metadata_store.get(id).map(|m| &m.devanagari) {
                if let Some(entry) = candidates.get_mut(dev) {
                    *entry = new_score;
                }
            }
        }

        let mut out: Vec<(String, u64)> = candidates.into_iter().collect();
        // Ties on the u64 score are broken by the string: `candidates` is a
        // randomly-seeded HashMap, so without this the same query could list
        // equally-scored words in a different order in every process.
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 6. In-beam orthographic tie-breaker (D5 / MANUAL §16/§17.2).
        //    Resolves close candidate ties (gap <= 350,000) between words that share the
        //    same canonical phonetic key (e.g. रूखो vs रुखो, ईश्वर vs इश्वर, चीज vs चिज).
        if !unified_mode && out.len() >= 2 && out[0].1 < user_trie_base() {
            let top_score = out[0].1;
            let top_word = out[0].0.clone();
            let top_key = crate::core::phonetic_key::devanagari_to_collapsed_key(&top_word);
            let top_lvl = self
                .lexicon
                .as_ref()
                .map(|l| l.level(&top_word, lex_lang_idx))
                .unwrap_or(0);
            let cap = user_trie_base().saturating_sub(1);
            // Keep Stage-6 promotions strictly below `user_trie_base()` (so learned words
            // at >=900k always win) while preserving score ordering above 880k instead
            // of clamping distinct scores onto one tie value.
            let compress_promoted = |raw: u64| -> u64 {
                let threshold = cap.saturating_sub(20_000);
                if raw <= threshold {
                    raw
                } else {
                    let excess = (raw - threshold) / 32;
                    (threshold + excess).min(cap)
                }
            };

            let r_lower = prefix.to_ascii_lowercase();
            let r_key = crate::core::phonetic_key::collapse_key(&r_lower);

            for (cand, score) in out.iter_mut().skip(1).take(5) {
                if top_score.saturating_sub(*score) <= 350_000 {
                    let c_key = crate::core::phonetic_key::devanagari_to_collapsed_key(cand);
                    if c_key == top_key {
                        let c_lvl = self
                            .lexicon
                            .as_ref()
                            .map(|l| l.level(cand, lex_lang_idx))
                            .unwrap_or(0);
                        let mut bonus: i64 = 0;

                        // Lexicon frequency level advantage in 700k dictionary
                        // Guard: do not let informal 'हरु' beat standard Nepali plural 'हरू'
                        let cand_is_informal_haru = cand.contains("हरु") && !cand.contains("हरू");
                        let top_is_standard_haru = top_word.contains("हरू");
                        if c_lvl > top_lvl.saturating_add(16)
                            && !(cand_is_informal_haru && top_is_standard_haru)
                        {
                            bonus += 360_000;
                        }

                        // Explicit vowel length check:
                        if r_lower.contains("ee") || r_lower.contains("ii") {
                            if cand.contains('ी') && !top_word.contains('ी') {
                                bonus += 360_000;
                            }
                            if !cand.contains('ी') && top_word.contains('ी') {
                                bonus -= 360_000;
                            }
                        }
                        if r_lower.contains("oo") || r_lower.contains("uu") {
                            if cand.contains('ू') && !top_word.contains('ू') {
                                bonus += 360_000;
                            }
                            if !cand.contains('ू') && top_word.contains('ू') {
                                bonus -= 360_000;
                            }
                        }

                        // Plural suffix standard preference:
                        if r_lower.contains("haru") {
                            if cand.contains("हरू") && !top_word.contains("हरू") {
                                bonus += 360_000;
                            } else if cand_is_informal_haru && top_is_standard_haru {
                                bonus -= 360_000;
                            }
                        }
                        if cand.starts_with("रू") && top_word.starts_with("रु") {
                            bonus += 360_000;
                        }
                        if cand.starts_with("बू") && top_word.starts_with("बु") {
                            bonus += 360_000;
                        }
                        if cand.contains("चीज") && top_word.contains("चिज") {
                            bonus += 360_000;
                        }

                        if bonus > 0 {
                            *score = compress_promoted(score.saturating_add(bonus as u64));
                        } else if bonus < 0 {
                            *score = score.saturating_sub((-bonus) as u64);
                        }
                    } else if c_key == r_key && top_key != r_key {
                        // Case B: Candidate matches user query key exactly, but top1 does not.
                        let c_lvl = self
                            .lexicon
                            .as_ref()
                            .map(|l| l.level(cand, lex_lang_idx))
                            .unwrap_or(0);

                        if c_lvl >= 24 {
                            let promote = top_key.len() > r_key.len()
                                || r_key.chars().last() != top_key.chars().last();

                            if promote {
                                *score = compress_promoted(score.saturating_add(360_000));
                            }
                        }
                    } else if crate::core::multi_key_generator::project_colloquial_keys(cand)
                        .iter()
                        .any(|k| k == &r_lower)
                        && !crate::core::multi_key_generator::project_colloquial_keys(&top_word)
                            .iter()
                            .any(|k| k == &r_lower)
                    {
                        // Case B2: Exact match on colloquial / schwa-dropped projection (e.g. "xa" -> "छ", "vayo" -> "भयो")
                        let c_lvl = self
                            .lexicon
                            .as_ref()
                            .map(|l| l.level(cand, lex_lang_idx))
                            .unwrap_or(0);

                        if c_lvl >= 16 {
                            *score = compress_promoted(score.saturating_add(360_000));
                        }
                    } else if top_lvl == 0 && eng_cand_set.contains(cand.as_str()) {
                        // Case C: Top-1 candidate is an unlexicalized OOV non-word (level == 0),
                        // while competing candidate is an attested common Nepali word
                        // produced by English loanword phonemic transduction.
                        let c_lvl = self
                            .lexicon
                            .as_ref()
                            .map(|l| l.level(cand, lex_lang_idx))
                            .unwrap_or(0);

                        if c_lvl >= 48 {
                            *score = compress_promoted(score.saturating_add(360_000));
                        }
                    }
                }
            }
            out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        out.truncate(count);
        out
    }

    /// Choose the language suggestions are ranked for.  The engine ships
    /// Nepali-only priors, so the only accepted codes are `"nep"` and its
    /// ISO 639-1 alias `"ne"`; `None`, `""` or `"auto"` ranks language-blind.
    /// Returns false -- and falls back to language-blind -- for anything else.
    pub fn set_language(&mut self, code: Option<&str>) -> bool {
        let code = code
            .map(str::trim)
            .filter(|c| !c.is_empty() && *c != "auto");
        let wanted = code.map(|c| match c {
            "ne" => "nep",
            other => other,
        });
        let index = wanted.and_then(|w| self.langs.iter().position(|l| l == w));
        if index != self.language {
            self.language = index;
            self.suggestion_cache.borrow_mut().clear();
        }
        code.is_none() || index.is_some()
    }

    /// The language suggestions are ranked for, if one is set.
    pub fn language(&self) -> Option<&str> {
        self.language.map(|i| self.langs[i].as_str())
    }

    /// Languages this model can condition its ranking on (ISO 639-3).
    pub fn languages(&self) -> &[String] {
        &self.langs
    }

    /// Override the heuristic/learned blend weights (language-blind, and per
    /// language in `languages()` order; empty = use `auto`).  Used by the
    /// calibration tool; clears the suggestion cache.
    pub fn set_blend(&mut self, auto: Option<f64>, per_language: Vec<f64>) {
        self.gamma_auto = auto;
        self.gamma_lang = per_language;
        self.suggestion_cache.borrow_mut().clear();
    }

    /// Attach an optional INT8 neural transliterator sidecar (`akshar_neural.bin`).
    pub fn set_neural(&mut self, neural: Option<crate::core::neural::NeuralTranslit>) {
        self.neural = neural;
        self.suggestion_cache.borrow_mut().clear();
    }

    pub fn has_neural(&self) -> bool {
        self.neural.is_some()
    }

    /// Set the preceding-word context without learning the word.
    ///
    /// `user_confirms` both sets the context *and* teaches the word to the
    /// user trie / SymSpell / adaptive model.  Offline harnesses that walk a
    /// gold sentence must not do the latter: learning the gold word makes
    /// every later occurrence trivially correct and the measurement
    /// self-fulfilling.  This is the context half on its own.
    ///
    /// Previously an empty stub (so `evaluate_sentences` measured isolated
    /// words while claiming context). Now records the previous word for the
    /// corpus-bigram blend and clears the suggestion cache, whose entries are
    /// prev-dependent. Empty string clears the context (sentence start).
    pub fn set_context_word(&mut self, devanagari: &str) {
        let trimmed = devanagari.trim();
        let sentence_end = trimmed.is_empty() || trimmed.ends_with(['।', '?', '!', '.']);
        let next = (!sentence_end).then(|| trimmed.to_string());
        if let Some(ref w) = next {
            if let Some(id) = self.trie.find_word_id_by_devanagari(w) {
                self.context_model.set_prev_word_id(id);
            }
        } else {
            self.context_model.clear_history();
        }
        if self.prev_word != next {
            self.prev_word = next;
            self.suggestion_cache.borrow_mut().clear();
        }
    }

    pub fn user_confirms(&mut self, roman: &str, devanagari: &str) {
        if roman.is_empty() || devanagari.is_empty() {
            return;
        }
        let roman_lower = roman.to_ascii_lowercase();
        self.suggestion_cache.borrow_mut().clear();
        let confirmation = WordConfirmation {
            roman: roman_lower,
            devanagari: devanagari.to_string(),
        };
        self.learning_engine.learn(
            &mut self.trie,
            &mut self.context_model,
            &mut self.symspell,
            &mut self.transliteration_model,
            &confirmation,
        );
        if devanagari.ends_with(['।', '?', '!', '.']) {
            self.prev_word = None;
        }
    }

    /// Clear learned state in place, keeping model + reranker + vocab intact.
    ///
    /// Exp 6: the WASM `resetLearning` previously rebuilt via `from_model`,
    /// which drops the unified container's vocab/word-trie/sparse table (and
    /// returns `None` for reranker data on wasm32). Resetting in place keeps
    /// the decoder exactly as loaded.
    pub fn reset_learned_state(&mut self) {
        self.trie = Trie::new();
        self.context_model = ContextModel::new(CONTEXT_WINDOW_SIZE);
        self.symspell = SymSpell::new(MAX_EDIT_DISTANCE);
        self.transliteration_model = TransliterationModel::new();
        self.prev_word = None;
        self.suggestion_cache.borrow_mut().clear();
    }

    fn min_roman_distance(
        &self,
        roman_query: &str,
        metadata: &crate::core::types::WordMetadata,
        max_distance: usize,
    ) -> Option<usize> {
        metadata
            .variants
            .iter()
            .filter_map(|variant| {
                let raw = Self::bounded_levenshtein(roman_query, variant, max_distance);
                let collapsed_query = Self::collapse_vowel_runs(roman_query);
                let collapsed_variant = Self::collapse_vowel_runs(variant);
                let collapsed =
                    Self::bounded_levenshtein(&collapsed_query, &collapsed_variant, max_distance);
                match (raw, collapsed) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                }
            })
            .min()
    }

    fn bounded_levenshtein(a: &str, b: &str, max_distance: usize) -> Option<usize> {
        let a_chars: Vec<char> = a.chars().collect();
        let b_chars: Vec<char> = b.chars().collect();
        if a_chars.len().abs_diff(b_chars.len()) > max_distance {
            return None;
        }
        let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
        let mut curr = vec![0usize; b_chars.len() + 1];
        for (i, ca) in a_chars.iter().enumerate() {
            curr[0] = i + 1;
            let mut row_min = curr[0];
            for (j, cb) in b_chars.iter().enumerate() {
                let replace_cost = if ca == cb { 0 } else { 1 };
                let deletion = prev[j + 1] + 1;
                let insertion = curr[j] + 1;
                let replacement = prev[j] + replace_cost;
                curr[j + 1] = deletion.min(insertion).min(replacement);
                row_min = row_min.min(curr[j + 1]);
            }
            if row_min > max_distance {
                return None;
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        let dist = prev[b_chars.len()];
        (dist <= max_distance).then_some(dist)
    }

    fn collapse_vowel_runs(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut prev: Option<char> = None;
        for c in input.chars() {
            let is_vowel = matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'E' | 'I' | 'O' | 'U');
            if is_vowel && prev == Some(c) {
                continue;
            }
            out.push(c);
            prev = Some(c);
        }
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn dictionary_path(&self) -> Option<&str> {
        self.dictionary_path.as_deref()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_dictionary(&self) -> Result<(), std::io::Error> {
        if let Some(path) = &self.dictionary_path {
            save_to_disk(self, std::path::Path::new(path))
        } else {
            Ok(())
        }
    }
    #[cfg(target_arch = "wasm32")]
    pub fn save_dictionary(&self) -> Result<(), std::io::Error> {
        Ok(())
    }
}

impl Default for ImeEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn data_path(file: &str) -> PathBuf {
    if let Ok(dir) = std::env::var("AKSHAR_DATA_DIR") {
        let p = std::path::Path::new(&dir).join(file);
        if p.exists() {
            return p;
        }
    }
    let repo = std::path::Path::new("data").join(file);
    if repo.exists() {
        return repo;
    }
    if let Some(home) = dirs::home_dir() {
        let p = home.join(".local/share/akshar-ime").join(file);
        if p.exists() {
            return p;
        }
    }
    std::path::Path::new("/usr/share/akshar-ime").join(file)
}

#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
fn data_path(_file: &str) -> PathBuf {
    PathBuf::new()
}

#[cfg(not(target_arch = "wasm32"))]
fn load_neural_or_none(file: &str) -> Option<crate::core::neural::NeuralTranslit> {
    if crate::core::ablation::no_neural() {
        return None;
    }
    let p = data_path(file);
    if !p.exists() {
        return None;
    }
    match crate::core::neural::NeuralTranslit::load(&p) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("[akshar] WARNING: failed to load {}: {e}", p.display());
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_bwd_neural_or_none() -> Option<crate::core::neural::NeuralTranslit> {
    if std::env::var("AKSHAR_NO_BWD").is_ok_and(|v| v == "1") {
        return None;
    }
    load_neural_or_none("akshar_neural_bwd.bin")
}

#[cfg(target_arch = "wasm32")]
fn load_neural_or_none(_file: &str) -> Option<crate::core::neural::NeuralTranslit> {
    None
}

#[cfg(target_arch = "wasm32")]
fn load_bwd_neural_or_none() -> Option<crate::core::neural::NeuralTranslit> {
    None
}

const NEURAL_FUSION_DIM: usize = 16;

/// Default L2-regularized ListNet weights (balanced 5-fold CV strictly on valid.jsonl: 79.27% CV, 78.82% pooled).
const DEFAULT_NEURAL_FUSION_WEIGHTS: [f64; NEURAL_FUSION_DIM] = [
    0.80527,  // 0: raw neural log-prob P(dev|roman)
    -0.29316, // 1: length-normalized P(dev|roman) (lp / len^0.6)
    -0.16982, // 2: neural margin (nlp - best_nlp)
    0.21785,  // 3: in_neural_beam (0/1)
    -0.13556, // 4: neural_rank_inv (1 / (1 + rank))
    -0.44253, // 5: wf_delta (wf_s - wf_top; 0 if neural-only)
    1.66466,  // 6: in_wfst (0/1)
    0.51230,  // 7: wf_rank_inv (1 / (1 + wf_rank))
    4.72655,  // 8: lex_lvl (direct FST level / 255.0)
    0.59665,  // 9: in_lex (0/1)
    0.11426,  // 10: colloquial_exact (0/1)
    1.27758,  // 11: eng_ortho * in_neural_beam
    1.13585,  // 12: wf_delta * (1 - eng_ortho)
    0.72377,  // 13: nlp_ln * eng_ortho
    0.15695,  // 14: backward log-prob P(roman|dev)
    -0.32992, // 15: length-normalized backward P(roman|dev)
];

fn neural_fusion_weights() -> &'static [f64; NEURAL_FUSION_DIM] {
    #[cfg(target_arch = "wasm32")]
    {
        &DEFAULT_NEURAL_FUSION_WEIGHTS
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static W: std::sync::OnceLock<[f64; NEURAL_FUSION_DIM]> = std::sync::OnceLock::new();
        W.get_or_init(|| {
            if let Ok(s) = std::env::var("AKSHAR_NEURAL_WEIGHTS") {
                let vals: Vec<f64> = s
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .collect();
                if vals.len() == NEURAL_FUSION_DIM {
                    let mut arr = [0.0; NEURAL_FUSION_DIM];
                    arr.copy_from_slice(&vals);
                    return arr;
                }
            }
            DEFAULT_NEURAL_FUSION_WEIGHTS
        })
    }
}

fn neural_gate_margin() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        0.0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static G: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        *G.get_or_init(|| {
            std::env::var("AKSHAR_NEURAL_GATE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(0.0)
        })
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn extract_fusion_features(
    dev: &str,
    nlp: f64,
    best_nlp: f64,
    in_n_beam: bool,
    n_rank: usize,
    wf_delta: f64,
    in_wfst: bool,
    wf_rank: usize,
    lex_lvl_u8: u8,
    colloquial_hit: bool,
    eng_ortho: f64,
    bwd_nlp: f64,
    roman_len: f64,
) -> [f64; NEURAL_FUSION_DIM] {
    let char_len = dev.chars().count().max(1) as f64;
    let nlp_ln = nlp / char_len.powf(0.6);
    let bwd_ln = bwd_nlp / roman_len.max(1.0).powf(0.6);
    let eo = eng_ortho.clamp(0.0, 1.0);
    let in_b = if in_n_beam { 1.0 } else { 0.0 };
    [
        nlp,
        nlp_ln,
        (nlp - best_nlp).max(-20.0),
        in_b,
        if in_n_beam {
            1.0 / (1.0 + n_rank as f64)
        } else {
            0.0
        },
        wf_delta.max(-10.0),
        if in_wfst { 1.0 } else { 0.0 },
        if in_wfst {
            1.0 / (1.0 + wf_rank as f64)
        } else {
            0.0
        },
        lex_lvl_u8 as f64 / 255.0,
        if lex_lvl_u8 > 0 { 1.0 } else { 0.0 },
        if colloquial_hit { 1.0 } else { 0.0 },
        eo * in_b,
        wf_delta.max(-10.0) * (1.0 - eo),
        nlp_ln * eo,
        bwd_nlp,
        bwd_ln,
    ]
}

fn neural_fusion_params() -> (usize, f64, f64) {
    #[cfg(target_arch = "wasm32")]
    {
        (4, 0.50, 0.80)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static P: std::sync::OnceLock<(usize, f64, f64)> = std::sync::OnceLock::new();
        *P.get_or_init(|| {
            let beam = std::env::var("AKSHAR_NEURAL_BEAM")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| (1..=16).contains(&v))
                .unwrap_or(4);
            let lex_alpha = std::env::var("AKSHAR_NEURAL_LEX_ALPHA")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v: &f64| v.is_finite())
                .unwrap_or(0.50);
            let wfst_beta = std::env::var("AKSHAR_NEURAL_WFST_BETA")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v: &f64| v.is_finite())
                .unwrap_or(0.80);
            (beam, lex_alpha, wfst_beta)
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_model_or_default() -> TranslitModel {
    match TranslitModel::load(&data_path("translit_model.bin")) {
        Ok(m) if m.validate() => m,
        _ => TranslitModel::default(),
    }
}
#[cfg(target_arch = "wasm32")]
fn load_model_or_default() -> TranslitModel {
    TranslitModel::default()
}

/// Reranker data: the corpus vocabulary plus its frequency-rank index.
/// None when the vocabulary file is unavailable (WASM-lite, fresh clones).
#[cfg(not(target_arch = "wasm32"))]
fn load_reranker_data() -> Option<crate::core::reranker::RerankerData> {
    let bytes = std::fs::read(data_path("word_freq_text.bin")).ok()?;
    crate::core::reranker::RerankerData::from_bin_bytes(&bytes)
}

#[cfg(target_arch = "wasm32")]
fn load_reranker_data() -> Option<crate::core::reranker::RerankerData> {
    None
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;

    /// The WASM entry point must accept a unified container, not only a bare
    /// translit model.  Regression: it parsed every payload as a TranslitModel,
    /// so pointing the browser at `akshar.model` failed to load entirely.
    #[test]
    fn from_bytes_with_weights_accepts_a_unified_container() {
        let mut translit = TranslitModel {
            version: 1,
            aksharas: vec!["क".to_string()],
            chunks: vec!["ka".to_string()],
            emissions: vec![vec![(0u32, 0.5f32)]],
            bigrams: vec![vec![]],
            backoff: vec![0.0],
            unigram_kn: vec![0.0],
            word_start: vec![0.0],
            ..Default::default()
        };
        translit.build_trigram_index();
        let mut vocab = HashMap::new();
        vocab.insert("क".to_string(), 9u32);

        let unified = crate::core::unified::UnifiedModel::new(translit, vec![0i8; 4], 0.5, vocab);
        let bytes = unified.to_bytes().expect("serialize");

        let engine = ImeEngine::from_bytes_with_weights(&bytes, None, None)
            .expect("unified container must load through the WASM entry point");
        // The vocabulary rides along with the container; a bare TranslitModel
        // parse would have produced an engine with none.
        assert!(
            engine.reranker_data.is_some(),
            "vocabulary should be loaded"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A decoder built from a tiny hand-built model, so tests don't depend on
    // the on-disk model file.
    fn tiny_decoder() -> ModelDecoder {
        let mut m = TranslitModel {
            version: crate::core::translit_model::MODEL_VERSION,
            ..TranslitModel::default()
        };
        // aksharas: 0=क 1=कि 2=न 3=म 4=मा 5=स्ते 6=ने 7=प 8=आल 9=र
        for a in ["क", "कि", "न", "म", "मा", "स्ते", "ने", "प", "आल", "र"]
        {
            m.aksharas.push(a.to_string());
        }
        for chunk in [
            "ka", "ki", "na", "ma", "maa", "ste", "ne", "pa", "aal", "ra",
        ] {
            m.chunks.push(chunk.to_string());
        }
        // emissions: chunk id -> akshara id
        let chunk = |s: &str| m.chunks.iter().position(|c| c == s).unwrap() as u32;
        let emit = |_a: u32, c: &str, w: f32| vec![(chunk(c), w)];
        m.emissions = vec![
            emit(0, "ka", 0.1),  // क -> ka
            emit(1, "ki", 0.1),  // कि -> ki
            emit(2, "na", 0.1),  // न -> na
            emit(3, "ma", 0.2),  // म -> ma
            emit(4, "maa", 0.1), // मा -> maa
            emit(5, "ste", 0.1), // स्ते -> ste
            emit(6, "ne", 0.1),  // ने -> ne
            emit(7, "pa", 0.1),  // प -> pa
            emit(8, "aal", 0.1), // आल -> aal
            emit(9, "ra", 0.1),  // र -> ra
        ];
        m.bigrams = vec![vec![]; 10];
        m.backoff = vec![6.0; 10];
        m.unigram_kn = vec![4.0; 10];
        m.word_start = vec![4.0; 10];
        m.build_trigram_index();
        ModelDecoder::with_config(m, DecoderConfig::default())
    }

    fn engine_with(model: TranslitModel) -> ImeEngine {
        let decoder = ModelDecoder::with_config(
            model,
            DecoderConfig {
                beam_width: 64,
                ..DecoderConfig::default()
            },
        );
        ImeEngine {
            decoder,
            eng_decoder: None,
            reranker_data: None,
            dense_mean: Vec::new(),
            dense_std: Vec::new(),
            dense_weights: Vec::new(),
            langs: Vec::new(),
            dense_lang_weights: Vec::new(),
            language: None,
            gamma_auto: None,
            gamma_lang: Vec::new(),
            word_trie: None,
            lexicon: None,
            phonetic_index: crate::core::phonetic_key::PhoneticKeyIndex::default(),
            trie: Trie::new(),
            context_model: ContextModel::new(3),
            symspell: SymSpell::new(2),
            transliteration_model: HashMap::new(),
            learning_engine: LearningEngine::new(),
            dictionary_path: None,
            sparse_table: None,
            sparse_scale: crate::core::reranker_weights::DEFAULT_SPARSE_SCALE,
            neural: None,
            neural_bwd: None,
            prev_word: None,
            suggestion_cache: RefCell::new(FxHashMap::default()),
        }
    }

    #[test]
    fn suggestions_include_decoder_fresh_transliteration() {
        let engine = engine_with(tiny_decoder().model);
        let suggestions = engine.get_suggestions("namaste", 8);
        assert!(suggestions.iter().any(|(d, _)| d == "नमस्ते"));
    }

    #[test]
    fn user_confirmation_moves_word_up() {
        let mut engine = engine_with(tiny_decoder().model);
        engine.user_confirms("namaste", "नमस्ते");
        engine.user_confirms("namaste", "नमस्ते");
        let suggestions = engine.get_suggestions("namaste", 8);
        let pos = suggestions
            .iter()
            .position(|(d, _)| d == "नमस्ते")
            .expect("नमस्ते should be suggested after learning");
        assert_eq!(pos, 0, "learned word should rank first");
    }

    #[test]
    fn a_learned_word_does_not_hijack_its_prefixes() {
        let mut engine = engine_with(tiny_decoder().model);
        for _ in 0..5 {
            engine.user_confirms("namaste", "नमस्ते");
        }
        // "na" is its own word: the decoder's answer stays first ...
        let na = engine.get_suggestions("na", 8);
        assert_ne!(na[0].0, "नमस्ते", "prefix hijacked: {na:?}");
        // ... while the learned word is still offered as a completion ...
        assert!(
            na.iter().any(|(d, _)| d == "नमस्ते"),
            "completion missing: {na:?}"
        );
        // ... and wins outright for the exact roman it was learned from.
        assert_eq!(engine.get_suggestions("namaste", 8)[0].0, "नमस्ते");
    }

    #[test]
    fn empty_prefix_returns_nothing() {
        let engine = engine_with(tiny_decoder().model);
        assert!(engine.get_suggestions("", 8).is_empty());
    }

    #[test]
    fn bounded_levenshtein_respects_max_distance() {
        assert_eq!(ImeEngine::bounded_levenshtein("kal", "kal", 2), Some(0));
        assert_eq!(ImeEngine::bounded_levenshtein("kal", "kall", 2), Some(1));
        assert_eq!(ImeEngine::bounded_levenshtein("kal", "xyz", 2), None);
    }

    #[test]
    fn lone_dot_is_purnabiram() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions(".", 8);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "।");
    }

    #[test]
    fn trailing_dot_appends_purnabiram() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions("namaste.", 8);
        assert!(!out.is_empty(), "purnabiram input should still decode");
        assert!(out.iter().all(|(d, _)| d.ends_with('।')));
        // and the plain word still decodes identically underneath
        let plain: Vec<String> = engine
            .get_suggestions("namaste", 8)
            .into_iter()
            .map(|(d, _)| d)
            .collect();
        let dotted: Vec<String> = out
            .into_iter()
            .map(|(d, _)| d.strip_suffix('।').map(|s| s.to_string()).unwrap_or(d))
            .collect();
        assert_eq!(
            plain, dotted,
            "suggestions with '.' must equal plain suggestions + ।"
        );
    }

    #[test]
    fn all_digits_map_to_devanagari() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions("123", 8);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "१२३");
        // year with purnabiram
        let out = engine.get_suggestions("2081.", 8);
        assert_eq!(out[0].0, "२०८१।");
    }

    #[test]
    fn trailing_digits_map_onto_suggestions() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions("namaste1", 8);
        assert!(out.iter().any(|(d, _)| d.ends_with('१')));
        assert!(out.iter().any(|(d, _)| d.starts_with("नमस्ते")));
    }

    #[test]
    fn leading_digits_prepend_mapping() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions("12na", 8);
        assert!(!out.is_empty());
        assert!(out.iter().all(|(d, _)| d.starts_with("१२")));
    }

    #[test]
    fn punctuation_alone_is_never_swallowed() {
        let engine = engine_with(tiny_decoder().model);
        for (typed, want) in [
            (",", ","),
            ("?", "?"),
            ("!", "!"),
            ("-", "-"),
            (".", "।"),
            ("..", "॥"),
            ("|", "।"),
            ("||", "॥"),
            ("...", "..."),
        ] {
            let out = engine.get_suggestions(typed, 8);
            assert_eq!(out.len(), 1, "{typed:?}");
            assert_eq!(out[0].0, want, "{typed:?}");
        }
    }

    #[test]
    fn punctuation_around_a_word_keeps_its_place() {
        let engine = engine_with(tiny_decoder().model);
        let plain: Vec<String> = engine
            .get_suggestions("namaste", 8)
            .into_iter()
            .map(|(d, _)| d)
            .collect();
        for (typed, lead, trail) in [
            ("namaste,", "", ","),
            ("namaste?", "", "?"),
            ("namaste..", "", "॥"),
            ("(namaste)", "(", ")"),
            ("\"namaste\"", "\"", "\""),
        ] {
            let got: Vec<String> = engine
                .get_suggestions(typed, 8)
                .into_iter()
                .map(|(d, _)| d)
                .collect();
            let want: Vec<String> = plain.iter().map(|d| format!("{lead}{d}{trail}")).collect();
            assert_eq!(got, want, "{typed:?}");
        }
    }

    #[test]
    fn punctuation_between_words_interleaves() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions("na-ma", 8);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "न-म");
    }

    #[test]
    fn bracketed_special_tokens_preserve_wrappers() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions("(10am)", 2);
        assert!(!out.is_empty());
        assert_eq!(out[0].0, "(१० AM)");
        assert!(out.len() <= 2);
    }

    #[test]
    fn digits_between_words_interleave() {
        let engine = engine_with(tiny_decoder().model);
        let out = engine.get_suggestions("na2ma", 8);
        assert!(!out.is_empty());
        assert_eq!(out[0].0, "न२म");
    }

    #[test]
    fn colloquial_alt_roman_handles_glides_and_doubled_aa() {
        assert_eq!(
            colloquial_alt_roman("bhayeko"),
            Some(("bhaeko".to_string(), 0.75, 2.5))
        );
        assert_eq!(
            colloquial_alt_roman("banaayeko"),
            Some(("banaeko".to_string(), 0.75, 2.5))
        );
        assert_eq!(
            colloquial_alt_roman("kaam"),
            Some(("kam".to_string(), 1.5, 4.5))
        );
        // Consonant + y (kya, satya) must not trigger intervocalic glide drop
        assert_eq!(colloquial_alt_roman("kya"), None);
        assert_eq!(colloquial_alt_roman("satya"), None);
    }

    #[test]
    fn set_context_word_updates_and_resets_sentence_boundary() {
        let mut engine = engine_with(tiny_decoder().model);
        engine.set_context_word("हामी");
        assert_eq!(engine.prev_word.as_deref(), Some("हामी"));
        engine.set_context_word("नेपाल।");
        assert_eq!(engine.prev_word, None);
        engine.set_context_word("म");
        assert_eq!(engine.prev_word.as_deref(), Some("म"));
        engine.reset_learned_state();
        assert_eq!(engine.prev_word, None);
    }

    #[test]
    fn context_agreement_prefers_matching_copula_when_model_present() {
        let model_path = std::path::Path::new("data/akshar.model");
        if !model_path.exists() {
            return;
        }
        let mut engine = ImeEngine::from_unified_file(model_path).expect("load model");
        engine.set_context_word("म");
        let first_sg = engine.get_suggestions("hun", 5);
        assert_eq!(first_sg[0].0, "हुँ");

        engine.set_context_word("तिनीहरू");
        let plural = engine.get_suggestions("hun", 5);
        assert_eq!(plural[0].0, "हुन्");

        engine.set_context_word("हामी");
        let first_pl = engine.get_suggestions("haun", 5);
        assert!(first_pl[0].0 == "हौँ" || first_pl[0].0 == "हौं");

        engine.set_context_word("तिनीहरू");
        let past_plural = engine.get_suggestions("thiye", 5);
        assert_eq!(past_plural[0].0, "थिए");
    }
}
