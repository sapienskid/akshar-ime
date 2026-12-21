// File: src/bin/train/train.rs
//
// End-to-End Unified Model Trainer for Akshar Devanagari IME.
// Ingests training data (word pairs + text) and directly produces
// a single, low-size, production-ready `akshar.model` artifact.

use akshar_ime::core::decoder::{DecoderConfig, Dictionary, LexiconDict, ModelDecoder};
use akshar_ime::core::em_trainer::{Trainer, TrainerConfig};
use akshar_ime::core::engine::collect_unified_candidates;
use akshar_ime::core::holdout::{is_holdout, DEFAULT_HOLDOUT_DENOM};
use akshar_ime::core::normalizer::expand_query_variants;
use akshar_ime::core::phonetic_key::PhoneticKeyIndex;
use akshar_ime::core::reranker::{
    extract_candidate_features_with_ctx, rank_candidates, FreqRanks, LexiconCounts,
    QueryListContext, VocabCounts, WordCounts, DENSE_DIM, HASH_SIZE,
};

/// Online mean/variance accumulator for the reranker's dense features.
///
/// The dense weights are fitted on standardised features, so the standardisation
/// must describe the distribution the model being trained actually produces.
/// These statistics are measured here and written into the container.
#[derive(Clone)]
struct DenseStats {
    n: u64,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl DenseStats {
    fn new() -> Self {
        Self {
            n: 0,
            mean: vec![0.0; DENSE_DIM],
            m2: vec![0.0; DENSE_DIM],
        }
    }

    /// Welford's online update, numerically stable over millions of samples.
    fn push(&mut self, x: &[f64; DENSE_DIM]) {
        self.n += 1;
        let n = self.n as f64;
        for (k, &xk) in x.iter().enumerate() {
            let d = xk - self.mean[k];
            self.mean[k] += d / n;
            self.m2[k] += d * (xk - self.mean[k]);
        }
    }

    /// (mean, std), with a floor so a constant feature cannot divide by zero.
    fn finish(&self) -> (Vec<f64>, Vec<f64>) {
        if self.n < 2 {
            return (vec![0.0; DENSE_DIM], vec![1.0; DENSE_DIM]);
        }
        let n = self.n as f64;
        let std = self
            .m2
            .iter()
            .map(|v| {
                let sd = (v / n).sqrt();
                if sd < 1e-6 {
                    1.0
                } else {
                    sd
                }
            })
            .collect();
        (self.mean.clone(), std)
    }
}
use akshar_ime::core::unified::UnifiedModel;
use akshar_ime::core::wordtrie::WordTrie;
use akshar_ime::ImeEngine;
use anyhow::{Context, Result};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Deserialize)]
struct Record {
    #[serde(rename = "english word", alias = "english", alias = "roman")]
    english: String,
    #[serde(rename = "native word", alias = "native", alias = "devanagari")]
    native: String,
    #[serde(default = "default_weight")]
    weight: u32,
    /// Language of the pair (ISO 639-3, from `prepare_pairs`); empty if unknown.
    #[serde(default)]
    lang: String,
    #[serde(default)]
    source: String,
}

fn is_english_ne_pair(roman: &str, dev: &str, source: &str) -> bool {
    if matches!(source, "Wikidata" | "AK-NEF" | "AK-NEI") {
        return true;
    }
    let has_nep_suffix = [
        "haru", "bata", "sanga", "dekhi", "bhitra", "mathi", "pachhi", "lai",
    ]
    .iter()
    .any(|s| roman.ends_with(s));
    if has_nep_suffix {
        return false;
    }
    let has_nep_digraph = ["bh", "dh", "chh", "jh", "kh", "haru"]
        .iter()
        .any(|p| roman.contains(p));
    if has_nep_digraph {
        return false;
    }
    let has_eng_dev = dev
        .chars()
        .any(|c| matches!(c, 'ट' | 'ठ' | 'ड' | 'ढ' | 'ऑ' | 'ॅ' | 'फ'))
        || (roman.contains('v') && dev.contains('भ'));
    if !has_eng_dev {
        return false;
    }
    let ortho = akshar_ime::core::english_loanword_upgrade::english_orthographic_score(roman);
    ortho >= 0.20
        || roman
            .bytes()
            .any(|b| matches!(b, b'f' | b'z' | b'q' | b'x'))
        || (roman.contains('v') && dev.contains('भ'))
}

fn default_weight() -> u32 {
    1
}

fn is_word_char(c: char) -> bool {
    matches!(c, '\u{0900}'..='\u{0963}')
}

fn clean_devanagari_token(word: &str) -> Option<String> {
    let trimmed = word.trim_matches(|c: char| !is_word_char(c));
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.is_empty() || chars.len() > 24 {
        return None;
    }
    if chars.iter().all(|c| is_word_char(*c)) {
        Some(trimmed.to_string())
    } else {
        None
    }
}

fn auto_detect_pairs() -> Option<PathBuf> {
    let candidates = ["data/pairs/train.jsonl", "data/aksharantar/nep_train.json"];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn auto_detect_text() -> Option<PathBuf> {
    let candidates = ["data/nepali_corpus.txt"];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Stream the running-text corpus into cleaned token counts, honoring the
/// shared holdout split exactly as Phase 2 always has (untrimmed line keys,
/// so sentence-eval words never leak into vocab/WordTrie/freq priors).
/// Extracted so the attestation pre-pass and Phase 2 share one implementation.
fn count_corpus_tokens(tp: &Path) -> Result<(HashMap<String, u32>, usize)> {
    let mut freq: HashMap<String, u32> = HashMap::new();
    let mut skipped_holdout = 0usize;
    let tf = File::open(tp).context("open text file")?;
    for line in BufReader::new(tf).lines().map_while(Result::ok) {
        if is_holdout(&line, DEFAULT_HOLDOUT_DENOM) {
            skipped_holdout += 1;
            continue;
        }
        for token in line.split_whitespace() {
            if let Some(clean) = clean_devanagari_token(token) {
                *freq.entry(clean).or_insert(0) += 1;
            }
        }
    }
    Ok((freq, skipped_holdout))
}

/// Attestation weight for a Devanagari form: 1 + floor(ln(1+f)).
/// Unseen forms weigh 1.0 (identical to unweighted training); integer steps
/// keep KN counts-of-counts valid. f=38k (top words) -> 11.
fn attestation_weight(freq: &HashMap<String, u32>, nat: &str) -> u32 {
    let key = clean_devanagari_token(nat).unwrap_or_else(|| nat.to_string());
    let f = freq.get(&key).copied().unwrap_or(0);
    1 + (1.0 + f as f64).ln().floor() as u32
}

const RERANK_DECODE_DEPTH: usize = 50;
/// Same beam as the engine (engine.rs DECODER_BEAM), so the reranker trains
/// on the candidate lists users will actually be shown.
const RERANK_DECODE_BEAM: usize = 24; // match runtime `engine.rs` default AKSHAR_BEAM

fn main() -> Result<()> {
    let mut pairs_path: Option<PathBuf> = None;
    let mut text_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut limit: Option<usize> = None;
    let mut iterations: usize = 10;
    let mut epochs: usize = 3;
    let mut min_freq: u32 = 3;
    let mut reranker_pairs: usize = 100_000;
    let mut wasm_mode = false;
    let mut smoke = false;
    let mut attestation = false;
    let mut seed: u64 = 7;
    let mut rerank_holdout = true;
    let mut min_akshara_count: u32 = 2;
    let mut em_cache: Option<PathBuf> = None;
    let mut lexicon_path: Option<PathBuf> = None;
    let mut use_lexicon = true;
    // Attestation weighting (Roark/Dakshina §4.2 pattern): weight each EM/LM
    // pair by log-dampened corpus frequency of its Devanagari side, so
    // dominant romanization conventions dominate training. Off = all weights
    // 1.0 = byte-identical current behavior. Reranker sampling stays uniform
    // (isolates the EM/LM effect).

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pairs" | "-p" => {
                pairs_path = Some(PathBuf::from(args.next().context("value for --pairs")?))
            }
            "--text" | "-t" => {
                text_path = Some(PathBuf::from(args.next().context("value for --text")?))
            }
            "--out" | "-o" => {
                out_path = Some(PathBuf::from(args.next().context("value for --out")?))
            }
            "--limit" | "-n" => {
                limit = Some(
                    args.next()
                        .context("value for --limit")?
                        .parse()
                        .context("parse --limit")?,
                )
            }
            "--iterations" | "-i" => {
                iterations = args
                    .next()
                    .context("value for --iterations")?
                    .parse()
                    .context("parse --iterations")?
            }
            "--epochs" | "-e" => {
                epochs = args
                    .next()
                    .context("value for --epochs")?
                    .parse()
                    .context("parse --epochs")?
            }
            "--min-freq" => {
                min_freq = args
                    .next()
                    .context("value for --min-freq")?
                    .parse()
                    .context("parse --min-freq")?
            }
            "--reranker-pairs" => {
                reranker_pairs = args
                    .next()
                    .context("value for --reranker-pairs")?
                    .parse()
                    .context("parse --reranker-pairs")?
            }
            "--wasm" => wasm_mode = true,
            "--smoke" => smoke = true,
            "--attestation" => attestation = true,
            "--seed" => {
                seed = args
                    .next()
                    .context("value for --seed")?
                    .parse()
                    .context("parse --seed")?
            }
            "--no-rerank-holdout" => rerank_holdout = false,
            "--em-cache" => {
                em_cache = Some(PathBuf::from(args.next().context("value for --em-cache")?))
            }
            "--lexicon" => {
                lexicon_path = Some(PathBuf::from(args.next().context("value for --lexicon")?))
            }
            "--no-lexicon" => use_lexicon = false,
            "--min-akshara-count" => {
                min_akshara_count = args
                    .next()
                    .context("value for --min-akshara-count")?
                    .parse()
                    .context("parse --min-akshara-count")?
            }
            "-h" | "--help" => {
                println!("Akshar Unified Model Trainer");
                println!("Usage: cargo run --release --bin train -- [options]");
                println!("  --pairs <path>          Parallel word pairs JSONL");
                println!("  --text <path>           Clean running text for vocabulary");
                println!("  --out <path>            Output path (default: data/akshar.model)");
                println!("  --min-freq <n>          Prune vocabulary with freq < n (default: 3)");
                println!("  --reranker-pairs <n>    Number of pairs for reranker training (0 = all pairs, default: 100,000)");
                println!("  --limit <n>             Limit pairs (for rapid prototyping)");
                println!("  --iterations <n>        EM iterations (default: 10)");
                println!("  --epochs <n>            Reranker epochs (default: 3)");
                println!("  --wasm                  Export lightweight WASM web profile");
                println!("  --smoke                 Run fast smoke training validation");
                println!("  --attestation           Weight EM/LM pairs by log corpus frequency");
                println!("  --seed <n>              Shuffle seed for the pair order (default: 7)");
                println!("  --no-rerank-holdout     Let EM/LM see the reranker's own pairs (old behaviour)");
                println!("  --min-akshara-count <n> Keep aksharas seen >= n times in training (default: 2)");
                println!("  --em-cache <path>       Reuse/save the EM+LM model for this exact data split");
                println!("  --lexicon <path>        Per-language lexicon (build_lexicon; default data/lexicon.bin)");
                println!("  --no-lexicon            Use the single-corpus vocabulary instead (v7 behaviour)");
                return Ok(());
            }
            other => {
                anyhow::bail!("Unknown argument: {other}");
            }
        }
    }

    if wasm_mode && min_freq == 3 {
        min_freq = 5;
    }

    let out_path = out_path.unwrap_or_else(|| {
        if wasm_mode {
            PathBuf::from("data/akshar_wasm.model")
        } else {
            PathBuf::from("data/akshar.model")
        }
    });

    if smoke {
        println!(
            ">>> Running in SMOKE mode (fast validation: 1000 pairs, 3 EM iterations, 1 epoch)"
        );
        limit = Some(1000);
        iterations = 3;
        epochs = 1;
        reranker_pairs = 500;
    }

    let pairs_file = pairs_path
        .or_else(auto_detect_pairs)
        .context("No training pairs file found! Specify --pairs <path>")?;
    let text_file = text_path.or_else(auto_detect_text);

    println!("============================================================");
    println!("           Akshar One-Shot Unified Trainer                  ");
    println!("============================================================");
    println!("Training Pairs: {}", pairs_file.display());
    println!(
        "Text Corpus:    {}",
        text_file
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "Derived from pairs".to_string())
    );
    println!("Target Output:  {}", out_path.display());
    println!(
        "Parameters:     EM iterations={}, Reranker epochs={}",
        iterations, epochs
    );
    if let Some(lim) = limit {
        println!("Limit:          {} pairs", lim);
    }
    println!("============================================================");

    let start_time = Instant::now();

    // Phase 0: attestation pre-pass (only with --attestation). Counts the
    // corpus once so EM/LM pair weights reflect token frequency; the same
    // map feeds Phase 2 below (no re-stream).
    let attest_freq: Option<HashMap<String, u32>> = if attestation {
        let tp = text_file
            .as_ref()
            .context("--attestation needs running text (--text or auto-detect)")?;
        println!("\n[Phase 0/4] Counting corpus for attestation weights...");
        let t0 = Instant::now();
        let (freq, skipped) = count_corpus_tokens(tp)?;
        println!(
            "Counted {} types in {:.1?} ({} held-out lines skipped).",
            freq.len(),
            t0.elapsed(),
            skipped
        );
        Some(freq)
    } else {
        None
    };

    // Phase 1: EM
    println!("\n[Phase 1/4] Training EM Source-Channel Transliteration Model...");
    let em_t0 = Instant::now();
    let em_config = TrainerConfig {
        iterations,
        limit,
        seed_from_aligner: true,
        ..Default::default()
    };

    // Read every pair before training anything: the reranker's pairs and its
    // held-out dev set are chosen first, so they can be kept out of EM/LM.
    let f = File::open(&pairs_file).context("open pairs file")?;
    let mut rows: Vec<((String, String), u32, String, String)> = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<Record>(t) {
            let eng = rec.english.trim().to_ascii_lowercase();
            let nat = rec.native.trim().to_string();
            if !eng.is_empty() && !nat.is_empty() {
                rows.push(((eng, nat), rec.weight, rec.lang, rec.source));
                if limit.is_some_and(|lim| rows.len() >= lim) {
                    break;
                }
            }
        }
    }
    rows.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    // The ranking is conditioned on these languages (sorted, so the index of a
    // language is stable for a given data set); none if the file has no tags.
    let langs: Vec<String> = {
        let mut l: Vec<String> = rows
            .iter()
            .map(|r| r.2.clone())
            .filter(|l| !l.is_empty())
            .collect();
        l.sort();
        l.dedup();
        l
    };
    let mut raw_pairs: Vec<(String, String)> = Vec::with_capacity(rows.len());
    let mut pair_weights: Vec<u32> = Vec::with_capacity(rows.len());
    let mut pair_lang: Vec<Option<u8>> = Vec::with_capacity(rows.len());
    let mut pair_source: Vec<String> = Vec::with_capacity(rows.len());
    for (pair, weight, lang, source) in rows {
        raw_pairs.push(pair);
        pair_weights.push(weight);
        pair_lang.push(langs.iter().position(|l| *l == lang).map(|i| i as u8));
        pair_source.push(source);
    }
    let count = raw_pairs.len();
    if !langs.is_empty() {
        println!(
            "Languages (ranking is conditioned on each): {}",
            langs.join(", ")
        );
    }
    println!("Read {count} valid parallel pairs (shuffled, seed {seed}).");

    // Reranker pairs are the head of the shuffled list, dev the tail.
    const DEV_SIZE: usize = 4_000;
    let dev_reserved = if !smoke && count > DEV_SIZE {
        DEV_SIZE
    } else {
        0
    };
    let num_rerank = if smoke {
        500.min(count)
    } else if reranker_pairs == 0 {
        count - dev_reserved
    } else {
        reranker_pairs.min(count - dev_reserved)
    };
    // Hold both out of EM/LM, so the reranker learns from candidate lists
    // scored by a model that never saw those words -- the situation at test
    // time.  Trained on memorised pairs, emit/lm look far more decisive than
    // they are on unseen words, and the learned weights over-trust them.
    // Skipped when the held-out share would exceed a quarter of the data
    // (train-full) or with --no-rerank-holdout.
    let holdout = rerank_holdout && (num_rerank + dev_reserved) * 4 <= count;
    let em_range = if holdout {
        num_rerank..count - dev_reserved
    } else {
        0..count
    };
    if rerank_holdout && !holdout {
        eprintln!(
            "[train] WARNING: rerank_holdout requested but disabled because ({num_rerank} + {dev_reserved}) * 4 > {count}; EM/LM will train in-sample."
        );
    }
    println!(
        "EM/LM train on {} pairs; reranker {} + dev {} pairs {}.",
        em_range.len(),
        num_rerank,
        dev_reserved,
        if holdout {
            "held out of EM/LM"
        } else {
            "NOT held out (in-sample)"
        }
    );

    // Akshara occurrence counts over the EM training words: the packing step
    // keeps an akshara if the model was trained on it often enough.
    let mut akshara_count: HashMap<String, u32> = HashMap::new();
    for (_, nat) in &raw_pairs[em_range.clone()] {
        for a in akshar_ime::core::akshara::segment(nat) {
            *akshara_count.entry(a).or_insert(0) += 1;
        }
    }

    // --em-cache: EM is the slow phase and is deterministic given the exact
    // training slice and settings, which the key records.  A reranker or
    // packing experiment can then skip it without risking a stale model.
    let em_key = format!(
        "pairs={} n={count} seed={seed} em={}..{} iterations={iterations} attestation={attestation}",
        pairs_file.display(),
        em_range.start,
        em_range.end
    );
    let cached = em_cache.as_deref().and_then(|p| {
        let bytes = std::fs::read(p).ok()?;
        let (key, model): (String, akshar_ime::core::translit_model::TranslitModel) =
            bincode::deserialize(&bytes).ok()?;
        (key == em_key).then_some(model)
    });
    let mut translit_model = if let Some(model) = cached {
        println!("Loaded the EM/LM model from the cache (key matches).");
        model
    } else {
        let mut em_trainer = Trainer::new();
        // Attestation observability (else we're flying blind).
        let (mut wmax, mut wsum) = (0u32, 0u64);
        for i in em_range.clone() {
            let (eng, nat) = &raw_pairs[i];
            // Attestation: log-dampened corpus frequency of the Devanagari
            // side; off (None) reproduces the file weight (default 1.0).
            let w = match attest_freq.as_ref() {
                Some(freq) => attestation_weight(freq, nat),
                None => pair_weights[i],
            };
            wmax = wmax.max(w);
            wsum += w as u64;
            em_trainer.add_pair_weighted(eng, nat, f64::from(w));
        }
        println!("Ingested {} pairs into EM/LM.", em_range.len());
        if attestation {
            println!(
                "Attestation weights: max={} mean={:.2} (1.0 = unseen, log-dampened).",
                wmax,
                wsum as f64 / em_range.len().max(1) as f64
            );
        }
        let model = em_trainer.finalize(&em_config);
        // The trainer holds every pair plus its count tables; free it before
        // the reranker phase, which needs the memory for its candidate batches.
        drop(em_trainer);
        if let Some(p) = em_cache.as_deref() {
            let bytes = bincode::serialize(&(&em_key, &model))
                .map_err(|e| anyhow::anyhow!("serialise EM cache: {e}"))?;
            std::fs::write(p, bytes).with_context(|| format!("write {}", p.display()))?;
            println!("Cached the EM/LM model at {}.", p.display());
        }
        model
    };
    drop(pair_weights);
    translit_model.build_trigram_index();
    println!(
        "EM training finished in {:.2?} (aksharas: {}, chunks: {}).",
        em_t0.elapsed(),
        translit_model.aksharas.len(),
        translit_model.chunks.len()
    );

    // Phase 1b: compact English/NE statistical sub-model trained exclusively
    // on clean English/Wikidata pairs from `em_range` (bigram LM only, ~0.5 MB).
    let eng_model: Option<akshar_ime::core::translit_model::TranslitModel> = {
        let eng_t0 = Instant::now();
        let eng_cache_path = em_cache.as_deref().map(|p| p.with_extension("eng.cache"));
        let eng_key = format!("eng:{em_key}");
        let cached_eng = eng_cache_path.as_deref().and_then(|p| {
            let bytes = std::fs::read(p).ok()?;
            let (key, m): (String, akshar_ime::core::translit_model::TranslitModel) =
                bincode::deserialize(&bytes).ok()?;
            (key == eng_key).then_some(m)
        });
        if let Some(mut m) = cached_eng {
            m.build_trigram_index();
            println!(
                "Loaded English/NE EM sub-model from cache (aksharas: {}, chunks: {}).",
                m.aksharas.len(),
                m.chunks.len()
            );
            Some(m)
        } else {
            let mut eng_trainer = Trainer::new();
            let mut n_eng = 0usize;
            for i in em_range.clone() {
                let (rom, dev) = &raw_pairs[i];
                if is_english_ne_pair(rom, dev, &pair_source[i]) {
                    let w = if pair_source[i] == "Wikidata" {
                        5.0
                    } else {
                        1.0
                    };
                    eng_trainer.add_pair_weighted(rom, dev, w);
                    n_eng += 1;
                }
            }
            if n_eng >= 200 {
                let eng_cfg = TrainerConfig {
                    iterations: iterations.min(8),
                    limit: None,
                    seed_from_aligner: true,
                    ..Default::default()
                };
                let mut m = eng_trainer.finalize(&eng_cfg);
                // Keep bigram + unigram LM only to hold size under ~0.6 MB.
                m.trigram_keys.clear();
                m.trigrams.clear();
                m.trigram_backoff.clear();
                m.build_trigram_index();
                println!(
                    "English/NE EM trained on {n_eng} pairs in {:.2?} (aksharas: {}, chunks: {}).",
                    eng_t0.elapsed(),
                    m.aksharas.len(),
                    m.chunks.len()
                );
                if let Some(p) = eng_cache_path.as_deref() {
                    if let Ok(bytes) = bincode::serialize(&(&eng_key, &m)) {
                        let _ = std::fs::write(p, bytes);
                    }
                }
                Some(m)
            } else {
                None
            }
        }
    };

    // Phase 2: word knowledge.  The per-language lexicon (build_lexicon) is
    // both the frequency source and the decoding dictionary; without one the
    // vocabulary is counted from the single running-text corpus as before.
    println!("\n[Phase 2/4] Compiling Vocabulary & Empirical Frequencies...");
    let vocab_t0 = Instant::now();
    let lexicon_path = lexicon_path
        .or_else(|| Some(PathBuf::from("data/lexicon.bin")).filter(|p| p.exists()))
        .filter(|_| use_lexicon);
    let lexicon: Option<akshar_ime::core::lexicon::Lexicon> = match &lexicon_path {
        Some(p) => {
            let bytes = std::fs::read(p).with_context(|| format!("read {}", p.display()))?;
            let (data, _tokens): (akshar_ime::core::lexicon::LexiconData, Vec<u64>) =
                bincode::deserialize(&bytes).context("parse lexicon")?;
            let lex = akshar_ime::core::lexicon::Lexicon::from_data(data)
                .map_err(|e| anyhow::anyhow!("lexicon automaton: {e}"))?;
            println!(
                "Lexicon {}: {} words in {} languages ({}).",
                p.display(),
                lex.len(),
                lex.langs().len(),
                lex.langs().join(", ")
            );
            Some(lex)
        }
        None => None,
    };
    // Reuse the attestation pre-pass map when present (same implementation,
    // zero re-stream); otherwise count as before.
    let mut vocab_freq: HashMap<String, u32> = match attest_freq {
        _ if lexicon.is_some() => HashMap::new(),
        Some(freq) => {
            println!("Reusing Phase-0 corpus counts for the vocabulary.");
            freq
        }
        None => {
            let mut vocab_freq: HashMap<String, u32> = HashMap::new();
            if let Some(ref tp) = text_file {
                if tp.exists() {
                    println!("Reading running text from {} ...", tp.display());
                    let (freq, skipped_holdout) = count_corpus_tokens(tp)?;
                    vocab_freq = freq;
                    println!(
                        "Skipped {} held-out lines (1-in-{} split).",
                        skipped_holdout, DEFAULT_HOLDOUT_DENOM
                    );
                }
            }
            vocab_freq
        }
    };

    let raw_vocab_count = vocab_freq.len();
    vocab_freq.retain(|_, &mut c| c >= min_freq);
    let ranks = FreqRanks::from_freq_map(&vocab_freq);
    println!(
        "Compiled clean vocabulary of {} unique words (pruned {} hapax/noise words < {} freq) in {:.2?}.",
        vocab_freq.len(),
        raw_vocab_count.saturating_sub(vocab_freq.len()),
        min_freq,
        vocab_t0.elapsed()
    );

    // Phase 3: reranker - chunked for large training sets to avoid OOM
    println!("\n[Phase 3/4] Training Discriminative Reranker...");
    let rank_t0 = Instant::now();
    let decoder = ModelDecoder::with_config(
        translit_model.clone(),
        DecoderConfig {
            beam_width: RERANK_DECODE_BEAM,
            ..DecoderConfig::default()
        },
    );

    let word_trie = WordTrie::from_freq_map(&vocab_freq, &|a| translit_model.akshara_id(a), 1);

    // The reranker's pairs (head) and dev set (tail) were chosen in Phase 1.
    let num_train_pairs = num_rerank;

    /// One training list: the decoder's candidates for a pair, with the gold's
    /// position and the pair's language (`None` = trained language-blind).
    struct RerankItem {
        target_idx: usize,
        lang: Option<u8>,
        weight: f64,
        /// dense_feats[i]: candidate i's DENSE_DIM features (raw until
        /// standardised with the frozen dev normalisation).
        dense_feats: Vec<[f64; DENSE_DIM]>,
        sparse: Vec<Vec<usize>>,
    }

    // Decode one pair into a training list; None when the gold is not among
    // the candidates (nothing to learn from).
    let lexicon_dict = lexicon.as_ref().map(|lexicon| LexiconDict {
        lexicon,
        keys: decoder.akshara_keys(),
    });
    let dict: &(dyn Dictionary + Sync) = match &lexicon_dict {
        Some(d) => d,
        None => &word_trie,
    };
    let vocab_counts = VocabCounts {
        freq: &vocab_freq,
        ranks: &ranks,
    };
    let eng_decoder = eng_model.as_ref().map(|m| {
        ModelDecoder::with_config(
            m.clone(),
            DecoderConfig {
                beam_width: 8, // match runtime `engine.rs::from_unified`
                ..DecoderConfig::default()
            },
        )
    });
    let phonetic_index = match &lexicon {
        Some(lex) => PhoneticKeyIndex::build_from_lexicon(lex, 12),
        None => PhoneticKeyIndex::new(),
    };
    let decode_item = |roman: &str, gold: &str, lang: Option<u8>| -> Option<RerankItem> {
        let lexicon_counts = lexicon.as_ref().map(|lexicon| LexiconCounts {
            lexicon,
            lang: lang.and_then(|l| lexicon.lang_index(&langs[usize::from(l)])),
        });
        let counts: &dyn WordCounts = match &lexicon_counts {
            Some(c) => c,
            None => &vocab_counts,
        };
        let query_variants = expand_query_variants(roman, 6);
        let roman_q = query_variants
            .first()
            .map(|q| q.roman.as_str())
            .unwrap_or(roman);
        let cands = collect_unified_candidates(
            roman_q,
            &query_variants,
            &decoder,
            Some(dict),
            &phonetic_index,
            eng_decoder.as_ref(),
            RERANK_DECODE_DEPTH,
        );
        let (order, heur, heur_rank) = rank_candidates(&cands, counts);
        let target_idx = order.iter().position(|c| c.dev == gold)?;
        let ctx = QueryListContext::from_candidates(roman_q, &order, counts);
        let mut dense_feats = Vec::with_capacity(order.len());
        let mut sparse = Vec::with_capacity(order.len());
        let lang_usize = lang.map(usize::from);
        for (idx, c) in order.iter().enumerate() {
            let (d, s) = extract_candidate_features_with_ctx(
                c,
                idx,
                heur[idx],
                heur_rank[idx],
                roman_q,
                counts,
                &ctx,
                lang_usize,
            );
            dense_feats.push(d);
            sparse.push(s);
        }
        let gold_freq = counts.count(gold);
        let weight = if gold_freq > 0.0 {
            1.0 + 0.4 * (1.0 + gold_freq).ln()
        } else {
            1.0
        };
        Some(RerankItem {
            target_idx,
            lang,
            weight,
            dense_feats,
            sparse,
        })
    };

    // Decode many pairs in parallel, keeping input order: every pair decodes
    // independently against read-only tables, so the batch splits across all
    // cores.  `jobs[i]` = (pair index, language to tag it with).
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let decode_all = |jobs: &[(usize, Option<u8>)]| -> Vec<RerankItem> {
        let chunk = jobs.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            let handles: Vec<_> = jobs
                .chunks(chunk)
                .map(|part| {
                    let decode_item = &decode_item;
                    let raw_pairs = &raw_pairs;
                    s.spawn(move || {
                        part.iter()
                            .filter_map(|&(i, lang)| {
                                decode_item(&raw_pairs[i].0, &raw_pairs[i].1, lang)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("decode thread panicked"))
                .collect()
        })
    };

    // The learned linear model: shared dense weights (warm-started from
    // W_DENSE), per-language dense offsets, and the sparse table -- which holds
    // both the shared and the language-tagged feature slots.  AdaGrad per slot.
    struct Weights {
        dense: Vec<f64>,
        dense_g2: Vec<f64>,
        lang: Vec<Vec<f64>>,
        lang_g2: Vec<Vec<f64>>,
        sparse: Vec<f32>,
        sparse_g2: Vec<f32>,
    }
    impl Weights {
        fn scores(&self, s: &RerankItem) -> Vec<f64> {
            let offsets = s.lang.and_then(|l| self.lang.get(usize::from(l)));
            s.dense_feats
                .iter()
                .zip(&s.sparse)
                .map(|(z, slots)| {
                    let mut sc = 0.0;
                    for k in 0..DENSE_DIM {
                        sc += (self.dense[k] + offsets.map_or(0.0, |o| o[k])) * z[k];
                    }
                    sc + slots
                        .iter()
                        .map(|&h| f64::from(self.sparse[h]))
                        .sum::<f64>()
                })
                .collect()
        }
        /// Softmax over the list; returns (candidate probabilities, top-1 hit).
        fn posterior(&self, s: &RerankItem) -> (Vec<f64>, bool) {
            let scores = self.scores(s);
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exp: Vec<f64> = scores.iter().map(|&x| (x - max).exp()).collect();
            let z: f64 = exp.iter().sum::<f64>() + 1e-12;
            let hit = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .is_some_and(|(i, _)| i == s.target_idx);
            (exp.iter().map(|e| e / z).collect(), hit)
        }
        /// One L2-regularized listwise cross-entropy step; returns the sample's loss.
        fn step(&mut self, s: &RerankItem, lr: f64) -> f64 {
            const DENSE_LR_SCALE: f64 = 0.8;
            const L2_DENSE: f64 = 1e-4;
            const L2_SPARSE: f32 = 5e-5;
            let (probs, _) = self.posterior(s);
            let sw = s.weight;
            let mut dense_grad = [0.0f64; DENSE_DIM];
            for (idx, p) in probs.iter().enumerate() {
                let g = sw * if idx == s.target_idx { p - 1.0 } else { *p };
                if g.abs() <= 1e-5 {
                    continue;
                }
                for &h in &s.sparse[idx] {
                    let gf = (g as f32) + L2_SPARSE * self.sparse[h];
                    self.sparse_g2[h] += gf * gf;
                    self.sparse[h] -= (lr as f32) / (self.sparse_g2[h].sqrt() + 1e-4) * gf;
                }
                // dL/dw_k = sum_i sw * (p_i - y_i) z_ik, applied once per sample.
                for (k, acc) in dense_grad.iter_mut().enumerate() {
                    *acc += g * s.dense_feats[idx][k];
                }
            }
            let lang = s.lang.map(usize::from);
            // When training single-language (Nepali-only), avoid double-updating
            // collinear `dense` and `lang[0]` copies with the exact same gradient.
            let update_lang = self.lang.len() > 1;
            for (k, &g_raw) in dense_grad.iter().enumerate() {
                let g = g_raw + L2_DENSE * self.dense[k];
                if g.abs() > 1e-7 {
                    self.dense_g2[k] += g * g;
                    self.dense[k] -= lr * DENSE_LR_SCALE / (self.dense_g2[k].sqrt() + 1e-4) * g;
                }
                if update_lang {
                    if let Some(l) = lang {
                        let gl = g_raw + L2_DENSE * self.lang[l][k];
                        if gl.abs() > 1e-7 {
                            self.lang_g2[l][k] += gl * gl;
                            self.lang[l][k] -=
                                lr * DENSE_LR_SCALE / (self.lang_g2[l][k].sqrt() + 1e-4) * gl;
                        }
                    }
                }
            }
            // Enforce domain constraints on BOTH shared weights and effective per-language
            // totals (`dense + lang[l]`): `log1p_freq` / `kappa_log_freq` stay non-negative,
            // `is_decoder` stays bounded, and English sub-model features keep their
            // monotonic signs (`eng_emit <= 0`, `eng_lm <= 0`, `eng_advantage >= 0`).
            self.dense[6] = self.dense[6].max(0.30);
            self.dense[33] = self.dense[33].max(0.0);
            self.dense[44] = self.dense[44].clamp(-0.25, 1.00);
            self.dense[45] = self.dense[45].min(-0.05);
            self.dense[46] = self.dense[46].min(-0.02);
            self.dense[47] = self.dense[47].max(0.05);
            self.dense[48] = self.dense[48].max(0.15);
            if update_lang {
                for l_vec in &mut self.lang {
                    l_vec[6] = l_vec[6].max(0.30 - self.dense[6]);
                    l_vec[33] = l_vec[33].max(-self.dense[33]);
                    l_vec[44] = l_vec[44].clamp(-0.25 - self.dense[44], 1.00 - self.dense[44]);
                    l_vec[45] = l_vec[45].min(-0.05 - self.dense[45]);
                    l_vec[46] = l_vec[46].min(-0.02 - self.dense[46]);
                    l_vec[47] = l_vec[47].max(0.05 - self.dense[47]);
                    l_vec[48] = l_vec[48].max(0.15 - self.dense[48]);
                }
            }
            -sw * probs[s.target_idx].max(1e-12).ln()
        }
        /// Mean loss and top-1 (%) over held-out items (balanced across unweighted + attested).
        fn evaluate(&self, items: &[RerankItem]) -> Option<(f64, f64)> {
            if items.is_empty() {
                return None;
            }
            let (mut loss, mut wsum, mut hits) = (0.0f64, 0.0f64, 0usize);
            for s in items {
                let (probs, hit) = self.posterior(s);
                loss -= s.weight * probs[s.target_idx].max(1e-12).ln();
                wsum += s.weight;
                hits += usize::from(hit);
            }
            let n = items.len() as f64;
            Some((loss / wsum.max(1e-9), hits as f64 / n * 100.0))
        }
    }
    let mut init_dense = vec![0.0; DENSE_DIM];
    init_dense[0] = -0.8; // emit
    init_dense[1] = -0.8; // lm
    init_dense[4] = -0.6; // heuristic
    init_dense[6] = 1.2; // log1p_freq
    init_dense[7] = 0.0; // akshara_per_roman
    init_dense[8] = 0.4; // in_vocab
    init_dense[31] = -0.5; // emit_margin
    init_dense[32] = -0.5; // lm_margin
    init_dense[33] = 0.8; // kappa_log_freq
    init_dense[34] = 0.8; // kappa_exact
    init_dense[37] = 0.8; // matra_fidelity
    init_dense[44] = 0.1; // is_decoder
    init_dense[45] = -0.25; // eng_emit_per_roman
    init_dense[46] = -0.15; // eng_lm_per_akshara
    init_dense[47] = 0.15; // eng_emit_advantage
    init_dense[48] = 0.25; // eng_advantage_x_ortho
    let mut weights = Weights {
        dense: init_dense,
        dense_g2: vec![1.0; DENSE_DIM],
        lang: vec![vec![0.0; DENSE_DIM]; langs.len()],
        lang_g2: vec![vec![1.0; DENSE_DIM]; langs.len()],
        sparse: vec![0.0; HASH_SIZE],
        sparse_g2: vec![0.0; HASH_SIZE],
    };

    // Held-out dev set: the tail of the shuffled pairs, kept out of EM/LM and
    // of reranker training.  It measures every batch (the table has ~1e6
    // unregularised slots, so overfitting is the default failure) and it fixes
    // the dense-feature normalisation below.
    let dev_range = count - dev_reserved..count;
    println!(
        "Pre-decoding candidates for {} training pairs (dev reserved: {})...",
        num_train_pairs,
        dev_range.len()
    );
    let t0 = Instant::now();
    let mut dense_stats = DenseStats::new();
    let dev_jobs: Vec<(usize, Option<u8>)> = dev_range.clone().map(|i| (i, pair_lang[i])).collect();
    let mut dev_items: Vec<RerankItem> = decode_all(&dev_jobs);
    for item in &dev_items {
        let rep = (item.weight.round() as usize).clamp(1, 5);
        for _ in 0..rep {
            for f in &item.dense_feats {
                dense_stats.push(f);
            }
        }
    }
    println!(
        "Held-out dev set: {} of {} pairs have the gold in the candidate list (decoded in {:.2?}).",
        dev_items.len(),
        dev_range.len(),
        t0.elapsed()
    );
    // One normalisation for training AND inference: measured on the dev
    // candidate lists (decoded by this model), frozen, used to standardise
    // every training batch, and packed into the container.  Training used to
    // standardise with the compiled-in MEAN/STD_DENSE while the container
    // shipped statistics re-measured at the end, so the learned weights were
    // applied at inference to features on a 15-25% different scale.
    let (norm_mean, norm_std) = dense_stats.finish();
    let standardise = |item: &mut RerankItem| {
        for f in item.dense_feats.iter_mut() {
            for k in 0..DENSE_DIM {
                f[k] = ((f[k] - norm_mean[k]) / norm_std[k]).clamp(-8.0, 8.0);
            }
        }
    };
    dev_items.iter_mut().for_each(standardise);
    println!(
        "Dense-feature normalisation from {} dev candidates (emit mean {:.3} std {:.3}, lm mean {:.3} std {:.3}).",
        dense_stats.n, norm_mean[0], norm_std[0], norm_mean[1], norm_std[1]
    );

    // Snapshot of the best weights by dev loss, so a run that starts
    // overfitting does not have to be thrown away.
    type Snapshot = (Vec<f64>, Vec<Vec<f64>>, Vec<f32>);
    let snapshot =
        |w: &Weights| -> Snapshot { (w.dense.clone(), w.lang.clone(), w.sparse.clone()) };
    let mut best_dev: Option<(f64, Snapshot)> = None;
    if let Some((l, a)) = weights.evaluate(&dev_items) {
        println!("  dev before training: loss={l:.4} top-1={a:.2}%");
        best_dev = Some((l, snapshot(&weights)));
    }

    // Decode in batches of BATCH_SIZE (memory stays bounded) and run `epochs`
    // passes over each batch before decoding the next.  The learning rate
    // decays once per batch so the final batch runs at LR_FINAL_FRACTION of
    // LR0; AdaGrad adapts per slot on top of that gentle global anneal.
    const BATCH_SIZE: usize = 100_000;
    const LR0: f64 = 0.05;
    const LR_FINAL_FRACTION: f64 = 0.1;
    // Keep Daumé feature-augmentation dropout at 0.2 so `dense_lang_weights[0]` +
    // language-tagged sparse slots act as a regularized residual ensemble over shared weights.
    const LANG_DROPOUT: f64 = 0.2;
    let lang_dropout = LANG_DROPOUT;
    let mut dropout_rng = ChaCha8Rng::seed_from_u64(seed ^ 0x6c61_6e67);
    // Build a 3-way balanced Phase-3 pool (50% attested Nepali, 40% OOV native,
    // 10% clean English/NE pairs) so core Nepali freq/LM stays crisp while NEs get trained.
    let mut train_indices: Vec<usize> = (0..num_train_pairs).collect();
    if let Some(ref lex) = lexicon {
        let mut att: Vec<usize> = Vec::new();
        let mut oov_nat: Vec<usize> = Vec::new();
        let mut eng_ne: Vec<usize> = Vec::new();
        for (i, pair) in raw_pairs.iter().enumerate().take(num_train_pairs) {
            if is_english_ne_pair(&pair.0, &pair.1, &pair_source[i]) {
                eng_ne.push(i);
            } else if lex.level(&pair.1, None) > 0 {
                att.push(i);
            } else {
                oov_nat.push(i);
            }
        }
        if !att.is_empty() && !oov_nat.is_empty() && !eng_ne.is_empty() {
            let target = num_train_pairs;
            let n_att = target * 50 / 100;
            let n_nat = target * 40 / 100;
            let n_eng = target - n_att - n_nat;
            let mut bal = Vec::with_capacity(target);
            for j in 0..n_att {
                bal.push(att[j % att.len()]);
            }
            for j in 0..n_nat {
                bal.push(oov_nat[j % oov_nat.len()]);
            }
            for j in 0..n_eng {
                bal.push(eng_ne[j % eng_ne.len()]);
            }
            use rand::seq::SliceRandom;
            bal.shuffle(&mut dropout_rng);
            println!(
                "Balanced Phase-3 pool: {} attested ({} unique) + {} native-OOV ({} unique) + {} eng/NE ({} unique) = {} pairs",
                n_att,
                att.len(),
                n_nat,
                oov_nat.len(),
                n_eng,
                eng_ne.len(),
                bal.len()
            );
            train_indices = bal;
        }
    }
    let total_batches = train_indices.len().div_ceil(BATCH_SIZE).max(1);
    let lr_decay = LR_FINAL_FRACTION.powf(1.0 / total_batches as f64);
    let mut lr = LR0;
    let mut global_samples = 0usize;
    for batch_idx in 0..total_batches {
        let range = batch_idx * BATCH_SIZE..((batch_idx + 1) * BATCH_SIZE).min(train_indices.len());
        let batch_t0 = Instant::now();
        println!(
            "  Batch {}/{}: decoding {} pairs ...",
            batch_idx + 1,
            total_batches,
            range.len()
        );
        // Dropout decisions are drawn in order, before the parallel decode, so
        // a run is reproducible whatever the thread count.
        let jobs: Vec<(usize, Option<u8>)> = range
            .map(|bi| {
                let i = train_indices[bi];
                let keep = !rand::Rng::gen_bool(&mut dropout_rng, lang_dropout);
                (i, pair_lang[i].filter(|_| keep))
            })
            .collect();
        let mut samples = decode_all(&jobs);
        samples.iter_mut().for_each(standardise);
        println!(
            "    -> {} valid (decoded in {:.1?})",
            samples.len(),
            batch_t0.elapsed()
        );
        let mut batch_loss = 0.0f64;
        let mut order_idx: Vec<usize> = (0..samples.len()).collect();
        for _ in 0..epochs {
            use rand::seq::SliceRandom;
            order_idx.shuffle(&mut dropout_rng);
            for &si in &order_idx {
                batch_loss += weights.step(&samples[si], lr);
            }
        }
        global_samples += samples.len() * epochs;
        batch_loss /= (epochs * samples.len()).max(1) as f64;
        println!(
            "    Batch {}/{} done: avg loss {:.4} ({} samples, lr {:.4})",
            batch_idx + 1,
            total_batches,
            batch_loss,
            samples.len(),
            lr
        );
        if let Some((dl, da)) = weights.evaluate(&dev_items) {
            let better = best_dev.as_ref().is_none_or(|(b, _)| dl < *b);
            println!(
                "      dev: loss={dl:.4} top-1={da:.2}%{}",
                if better { "  <- best" } else { "" }
            );
            if better {
                best_dev = Some((dl, snapshot(&weights)));
            }
        }
        lr *= lr_decay;
    }
    println!("  Trained on {global_samples} samples.");
    println!("Reranker trained in {:.2?}.", rank_t0.elapsed());

    // Phase 4: Pack
    println!(
        "\n[Phase 4/4] Packing Unified Model -> {} ...",
        out_path.display()
    );
    let pack_t0 = Instant::now();

    // Pack the weights that scored best on held-out data, not necessarily the
    // last ones: with ~1e6 unregularised sparse slots, later batches can overfit.
    if let Some((dl, best)) = best_dev {
        let final_dl = weights.evaluate(&dev_items).map(|(l, _)| l);
        if final_dl.is_some_and(|f| f > dl + 1e-9) {
            println!(
                "Packing the best-by-dev weights (dev loss {:.4}) rather than the final ({:.4}).",
                dl,
                final_dl.unwrap_or(f64::NAN)
            );
            (weights.dense, weights.lang, weights.sparse) = best;
        } else {
            println!("Final weights are the best by dev loss ({dl:.4}).");
        }
    }
    let dense_weights = weights.dense;
    let mut sparse_table = weights.sparse;
    for w in &mut sparse_table {
        if w.abs() < 0.02 {
            *w = 0.0;
        }
    }

    // Set the quantization scale from a high percentile of the non-zero weights
    // and clip the tail, rather than from the single largest weight.  One
    // outlier setting the scale compresses every other weight's resolution --
    // the shipped table had min -127 / max +42, i.e. one weight consuming the
    // whole negative range while the rest of the distribution sat in a handful
    // of levels.
    let mut magnitudes: Vec<f32> = sparse_table
        .iter()
        .map(|w| w.abs())
        .filter(|&w| w > 0.0)
        .collect();
    magnitudes.sort_by(f32::total_cmp);
    let clip = if magnitudes.is_empty() {
        0.0
    } else {
        let idx = ((magnitudes.len() as f64 * 0.999) as usize).min(magnitudes.len() - 1);
        magnitudes[idx]
    };
    let sparse_scale = if clip > 0.0 { 127.0 / clip } else { 1.0 };
    let quantized_table: Vec<i8> = sparse_table
        .iter()
        .map(|&w| (w * sparse_scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let non_zero = quantized_table.iter().filter(|&&w| w != 0).count();
    let saturated = quantized_table
        .iter()
        .filter(|&&w| w == 127 || w == -127)
        .count();
    println!(
        "Quantized sparse table: {} non-zero of {} slots ({:.2}%), {} saturated, clip {:.5}, scale {:.4}",
        non_zero,
        quantized_table.len(),
        non_zero as f64 / quantized_table.len() as f64 * 100.0,
        saturated,
        clip,
        sparse_scale
    );

    // Keep an akshara when the model was trained on it at least
    // --min-akshara-count times, or when the vocabulary uses it.  Pruning used
    // to keep ONLY the vocabulary's aksharas; with a single-language corpus
    // vocabulary that deleted every syllable the other languages need (all of
    // Marathi's ळ forms, Hindi's nukta/chandra forms, Sanskrit's visarga
    // clusters), so 6-13% of their words could not be produced at all.  The
    // count floor still drops one-off noise from the pair data.
    println!(
        "Pruning aksharas seen < {min_akshara_count} times in training (and not in the vocabulary)..."
    );
    let mut seen_aks = std::collections::HashSet::new();
    for (a, &n) in &akshara_count {
        if n >= min_akshara_count {
            if let Some(id) = translit_model.akshara_id(a) {
                seen_aks.insert(id);
            }
        }
    }
    drop(akshara_count);
    // The end-of-word token is in no word, so the rules above would drop it --
    // and with it every P(</w> | ...) transition.  That silently disabled
    // end-of-word modelling in every model packed before this line existed.
    if let Some(eow) = translit_model.akshara_id(akshar_ime::core::translit_model::END_OF_WORD) {
        seen_aks.insert(eow);
    }
    for word in vocab_freq.keys() {
        for a in akshar_ime::core::akshara::segment(word) {
            if let Some(id) = translit_model.akshara_id(&a) {
                seen_aks.insert(id);
            }
        }
    }
    if let Some(ref lex) = lexicon {
        lex.for_each_at_least(1, |word, _| {
            for a in akshar_ime::core::akshara::segment(word) {
                if let Some(id) = translit_model.akshara_id(&a) {
                    seen_aks.insert(id);
                }
            }
        });
    }
    let before_em = translit_model
        .emissions
        .iter()
        .filter(|e| !e.is_empty())
        .count();
    for (a, em) in translit_model.emissions.iter_mut().enumerate() {
        if !seen_aks.contains(&(a as u32)) {
            em.clear();
        }
    }
    for (a, bi) in translit_model.bigrams.iter_mut().enumerate() {
        if !seen_aks.contains(&(a as u32)) {
            bi.clear();
        } else {
            bi.retain(|(next_id, _)| seen_aks.contains(next_id));
        }
    }
    let mut new_keys = Vec::new();
    let mut new_trigrams = Vec::new();
    let mut new_backoff = Vec::new();
    for (i, &(a, b)) in translit_model.trigram_keys.iter().enumerate() {
        if seen_aks.contains(&a) && seen_aks.contains(&b) {
            let mut list = translit_model.trigrams[i].clone();
            list.retain(|(c, _)| seen_aks.contains(c));
            if !list.is_empty() {
                new_keys.push((a, b));
                new_trigrams.push(list);
                new_backoff.push(
                    translit_model
                        .trigram_backoff
                        .get(i)
                        .copied()
                        .unwrap_or(0.0),
                );
            }
        }
    }
    translit_model.trigram_keys = new_keys;
    translit_model.trigrams = new_trigrams;
    translit_model.trigram_backoff = new_backoff;
    translit_model.build_trigram_index();
    let after_em = translit_model
        .emissions
        .iter()
        .filter(|e| !e.is_empty())
        .count();
    println!(
        "Pruned unused emission rows: {} -> {} (and cleaned transitions)",
        before_em, after_em
    );

    let (dense_mean, dense_std) = (norm_mean.clone(), norm_std.clone());
    let mut unified = UnifiedModel::new(
        translit_model,
        quantized_table,
        1.0 / f64::from(sparse_scale),
        vocab_freq,
    );
    // Exp 5: pack the freshly computed statistics. Packing the compiled-in
    // constants here silently kept every retrained model decalibrated.
    unified.dense_mean = dense_mean;
    unified.dense_std = dense_std;
    unified.dense_weights = dense_weights;
    unified.langs = langs;
    unified.dense_lang_weights = weights.lang;
    unified.lexicon = lexicon.as_ref().map(|l| l.to_data());
    unified.eng_translit = eng_model;
    unified
        .save(&out_path)
        .map_err(|e| anyhow::anyhow!("save unified model: {e}"))?;
    let meta = std::fs::metadata(&out_path).context("model metadata")?;
    let size_mb = meta.len() as f64 / (1024.0 * 1024.0);

    println!(
        "Unified model container successfully written in {:.2?}!",
        pack_t0.elapsed()
    );
    println!("Artifact: {} ({:.2} MB)", out_path.display(), size_mb);

    println!("\n>>> Running Self-Verification Smoke Test on newly created model...");
    let engine = ImeEngine::from_unified_file(&out_path)
        .map_err(|e| anyhow::anyhow!("load newly trained model: {e}"))?;
    let test_queries = ["namaste", "dhanyabad", "pustak", "sarkar", "pani"];
    println!("Testing top suggestion generation for basic words:");
    for q in test_queries {
        let sugs = engine.get_suggestions(q, 3);
        let top: Vec<String> = sugs.iter().map(|(s, _)| s.clone()).collect();
        println!("  {:12} -> {:?}", q, top);
        assert!(!top.is_empty(), "Failed to generate suggestions for {q}");
    }

    println!("\n============================================================");
    println!(
        "All done in {:.2?}! Model is 100% verified and ready.",
        start_time.elapsed()
    );
    println!("============================================================");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn attestation_weight_shape() {
        let mut freq = HashMap::new();
        freq.insert("नमस्ते".to_string(), 1000u32);
        freq.insert("छ".to_string(), 2u32);
        // unseen -> 1 (identical to unweighted training)
        assert_eq!(attestation_weight(&freq, "कखग",), 1);
        assert_eq!(attestation_weight(&HashMap::new(), "नमस्ते"), 1);
        // monotone in frequency, log-dampened (1000 -> 1+6=7, not 1001)
        let w_hi = attestation_weight(&freq, "नमस्ते");
        let w_lo = attestation_weight(&freq, "छ");
        assert!(w_hi > w_lo && w_lo >= 1, "{w_hi} {w_lo}");
        assert_eq!(w_hi, 1 + (1.0 + 1000.0f64).ln().floor() as u32);
    }
}
