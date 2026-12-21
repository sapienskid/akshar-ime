// File: src/core/unified.rs
//
// Unified model container for Akshar Devanagari IME.
// Bundles:
//   1. Transliteration Model (EM emissions + Kneser-Ney syllable LM)
//   2. Sparse Reranker Table (2^20 quantized feature weights)
//   3. Vocabulary Frequency Map (unigram frequencies for reranking & trie)
//
// All packaged into a single binary artifact (`akshar.model`).

use crate::core::codec;
use crate::core::translit_model::TranslitModel;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

pub const UNIFIED_MAGIC: [u8; 4] = *b"AKSH";
/// Container version.
///
///   v1  original bincode blob
///   v2  adds `sparse_scale` (the trainer's measured dequantization scale)
///   v3  n-gram tables stored compactly: CSR + delta varints + an 8-bit
///       codebook per table, via `core::codec`
///   v4  removed word-bigram table (19.5 MB for +0.16pp — not shipped)
///   v5  carries the reranker's dense-feature normalisation statistics
///   v6  adds `dense_weights` (jointly-trained dense reranker weights, 29 elems)
///   v7  adds the language list and per-language dense reranker weights
///       (language-conditioned ranking; see `reranker::LangCond`)
///   v8  adds the per-language lexicon automaton (`core::lexicon`), which
///       replaces `vocab_freq` (left empty) as frequency source and dictionary
///   v9  adds optional compact English/NE `eng_translit` sub-model (`Option<TranslitModel>`)
///
/// v1-v8 still load cleanly. v9 is what `save` writes.
pub const UNIFIED_VERSION: u32 = 9;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct UnifiedModel {
    pub magic: [u8; 4],
    pub version: u32,
    pub translit: TranslitModel,
    pub sparse_reranker_table: Vec<i8>,
    /// Dequantization scale for `sparse_reranker_table`.
    #[serde(default)]
    pub sparse_scale: f64,
    pub vocab_freq: HashMap<String, u32>,
    /// Per-feature mean/std used to standardise the reranker's dense features.
    ///
    /// These MUST travel with the model.  They were previously compiled-in
    /// constants (`MEAN_DENSE`/`STD_DENSE`) that no training stage recomputed,
    /// so retraining the EM/LM shifted the `emit` and `lm` feature
    /// distributions out from under weights fitted on the old ones, silently
    /// decalibrating all 29 dense features.  Empty means "use the compiled-in
    /// constants" (v1-v4 containers).
    #[serde(default)]
    pub dense_mean: Vec<f64>,
    #[serde(default)]
    pub dense_std: Vec<f64>,
    /// Jointly-trained dense reranker weights (one per dense feature, 29 elements).
    /// Empty means "use the compiled-in defaults" (v1-v5 containers).
    #[serde(default)]
    pub dense_weights: Vec<f64>,
    /// Languages the ranking was conditioned on (ISO 639-3 codes, e.g.
    /// "hin", "nep"), indexed by `reranker::LangCond::index`.  Empty for
    /// language-blind models (v1-v6).
    #[serde(default)]
    pub langs: Vec<String>,
    /// Per-language dense weight offsets, `dense_lang_weights[l][k]`, added to
    /// `dense_weights[k]` when the query's language is `langs[l]`.
    #[serde(default)]
    pub dense_lang_weights: Vec<Vec<f64>>,
    /// Heuristic/learned blend weight calibrated on the validation split
    /// (`calibrate_blend`) for language-blind queries; `None` = compiled GAMMA.
    #[serde(default)]
    pub gamma_auto: Option<f64>,
    /// Calibrated blend weight per language (same order as `langs`); empty =
    /// use `gamma_auto`.
    #[serde(default)]
    pub gamma_lang: Vec<f64>,
    /// Per-language word frequencies as one automaton (v8); when present it
    /// supersedes `vocab_freq`.
    #[serde(default)]
    pub lexicon: Option<crate::core::lexicon::LexiconData>,
    /// Optional English / Western named-entity EM + bigram sub-model (v9).
    #[serde(default)]
    pub eng_translit: Option<TranslitModel>,
}

/// The v1 container layout, kept only so existing `akshar.model` files still
/// load. bincode is not self-describing, so a new field cannot simply be
/// added with `#[serde(default)]` — the old byte stream has to be parsed with
/// the exact struct it was written from.
#[allow(dead_code)]
#[derive(Deserialize)]
struct UnifiedModelV1 {
    magic: [u8; 4],
    version: u32,
    translit: TranslitModel,
    sparse_reranker_table: Vec<i8>,
    vocab_freq: HashMap<String, u32>,
    bigrams: Option<HashMap<String, Vec<(String, u32)>>>,
}

impl From<UnifiedModelV1> for UnifiedModel {
    fn from(v1: UnifiedModelV1) -> Self {
        Self {
            magic: v1.magic,
            version: UNIFIED_VERSION,
            translit: v1.translit,
            sparse_reranker_table: v1.sparse_reranker_table,
            sparse_scale: crate::core::reranker_weights::DEFAULT_SPARSE_SCALE,
            vocab_freq: v1.vocab_freq,
            dense_mean: Vec::new(),
            dense_std: Vec::new(),
            dense_weights: Vec::new(),
            langs: Vec::new(),
            dense_lang_weights: Vec::new(),
            gamma_auto: None,
            gamma_lang: Vec::new(),
            lexicon: None,
            eng_translit: None,
        }
    }
}

/// The v2 container layout: the v1 fields plus `sparse_scale`.
#[allow(dead_code)]
#[derive(Deserialize)]
struct UnifiedModelV2 {
    magic: [u8; 4],
    version: u32,
    translit: TranslitModel,
    sparse_reranker_table: Vec<i8>,
    sparse_scale: f64,
    vocab_freq: HashMap<String, u32>,
    bigrams: Option<HashMap<String, Vec<(String, u32)>>>,
}

impl From<UnifiedModelV2> for UnifiedModel {
    fn from(v2: UnifiedModelV2) -> Self {
        Self {
            magic: v2.magic,
            version: UNIFIED_VERSION,
            translit: v2.translit,
            sparse_reranker_table: v2.sparse_reranker_table,
            sparse_scale: v2.sparse_scale,
            vocab_freq: v2.vocab_freq,
            dense_mean: Vec::new(),
            dense_std: Vec::new(),
            dense_weights: Vec::new(),
            langs: Vec::new(),
            dense_lang_weights: Vec::new(),
            gamma_auto: None,
            gamma_lang: Vec::new(),
            lexicon: None,
            eng_translit: None,
        }
    }
}

/// v3 layout (compact codec + bigrams) — still readable, bigrams dropped.
#[allow(dead_code)]
#[derive(Deserialize)]
struct UnifiedModelV3Raw {
    magic: [u8; 4],
    version: u32,
    sparse_scale: f64,
    sparse_reranker_table: Vec<i8>,
    vocab_enc: Vec<u8>,
    bigrams: Option<HashMap<String, Vec<(String, u32)>>>,
    translit_version: u32,
    aksharas: Vec<String>,
    chunks_enc: Vec<u8>,
    trigram_keys_enc: Vec<u8>,
    emissions_enc: Vec<u8>,
    bigrams_lm_enc: Vec<u8>,
    trigrams_enc: Vec<u8>,
    backoff_enc: Vec<u8>,
    unigram_kn_enc: Vec<u8>,
    word_start_enc: Vec<u8>,
    trigram_backoff_enc: Vec<u8>,
}

/// Read the container version without deserializing the body. bincode lays
/// fields out in declaration order with no padding, so the version is the
/// u32 immediately after the 4 magic bytes.
fn peek_version(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 8 || bytes[..4] != UNIFIED_MAGIC {
        return None;
    }
    Some(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
}

impl UnifiedModel {
    pub fn new(
        translit: TranslitModel,
        sparse_reranker_table: Vec<i8>,
        sparse_scale: f64,
        vocab_freq: HashMap<String, u32>,
    ) -> Self {
        Self {
            magic: UNIFIED_MAGIC,
            version: UNIFIED_VERSION,
            translit,
            sparse_reranker_table,
            sparse_scale,
            vocab_freq,
            // Callers that build a container directly get the compiled-in
            // normalisation constants; `train` overwrites these.
            dense_mean: Vec::new(),
            dense_std: Vec::new(),
            dense_weights: Vec::new(),
            langs: Vec::new(),
            dense_lang_weights: Vec::new(),
            gamma_auto: None,
            gamma_lang: Vec::new(),
            lexicon: None,
            eng_translit: None,
        }
    }

    pub fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let version =
            peek_version(bytes).ok_or("Invalid magic header: not an Akshar unified model")?;
        let mut model: Self = match version {
            9 => bincode::deserialize::<UnifiedModelV9>(bytes)?.try_into()?,
            8 => bincode::deserialize::<UnifiedModelV8>(bytes)?.try_into()?,
            7 => bincode::deserialize::<UnifiedModelV7>(bytes)?.try_into()?,
            6 => bincode::deserialize::<UnifiedModelV6>(bytes)?.try_into()?,
            5 => bincode::deserialize::<UnifiedModelV5>(bytes)?.try_into()?,
            4 => bincode::deserialize::<UnifiedModelV4>(bytes)?.try_into()?,
            3 => {
                let raw: UnifiedModelV3Raw = bincode::deserialize(bytes)?;
                // v3 compact encoding — decode via codec, drop bigrams
                let translit = TranslitModel {
                    version: raw.translit_version,
                    aksharas: raw.aksharas,
                    chunks: codec::decode_chunks(&raw.chunks_enc)?,
                    emissions: codec::decode_adjacency(&raw.emissions_enc)?,
                    bigrams: codec::decode_adjacency(&raw.bigrams_lm_enc)?,
                    backoff: codec::decode_weights(&raw.backoff_enc)?,
                    unigram_kn: codec::decode_weights(&raw.unigram_kn_enc)?,
                    word_start: codec::decode_weights(&raw.word_start_enc)?,
                    trigram_keys: codec::decode_pairs(&raw.trigram_keys_enc)?,
                    trigrams: codec::decode_adjacency(&raw.trigrams_enc)?,
                    trigram_backoff: codec::decode_weights(&raw.trigram_backoff_enc)?,
                    trigram_index: Default::default(),
                    akshara_index: Default::default(),
                    chunk_index: Default::default(),
                    eow_id: None,
                };
                let vocab_freq = codec::decode_vocab(&raw.vocab_enc, &translit.aksharas)?;
                Self {
                    magic: raw.magic,
                    version: UNIFIED_VERSION,
                    translit,
                    sparse_reranker_table: raw.sparse_reranker_table,
                    sparse_scale: raw.sparse_scale,
                    vocab_freq,
                    dense_mean: Vec::new(),
                    dense_std: Vec::new(),
                    dense_weights: Vec::new(),
                    langs: Vec::new(),
                    dense_lang_weights: Vec::new(),
                    gamma_auto: None,
                    gamma_lang: Vec::new(),
                    lexicon: None,
                    eng_translit: None,
                }
            }
            2 => bincode::deserialize::<UnifiedModelV2>(bytes)?.into(),
            1 => bincode::deserialize::<UnifiedModelV1>(bytes)?.into(),
            other => return Err(format!("Unsupported model version: {other}").into()),
        };
        if model.magic != UNIFIED_MAGIC {
            return Err("Invalid magic header: not an Akshar unified model".into());
        }
        if !model.validate() {
            return Err("Unified model failed structural validation".into());
        }
        model.translit.build_trigram_index();
        if let Some(ref mut eng) = model.eng_translit {
            eng.build_trigram_index();
        }
        Ok(model)
    }

    pub fn save(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let f = File::create(path)?;
        let mut writer = BufWriter::new(f);
        bincode::serialize_into(&mut writer, &UnifiedModelV9::from(self))?;
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        Ok(bincode::serialize(&UnifiedModelV9::from(self))?)
    }

    pub fn validate(&self) -> bool {
        let tr = &self.translit;
        let parallel_ok = tr.trigram_keys.len() == tr.trigrams.len()
            && tr.trigrams.len() == tr.trigram_backoff.len()
            && self.dense_mean.len() == self.dense_std.len()
            && self
                .dense_lang_weights
                .iter()
                .all(|lw| lw.len() == self.dense_weights.len())
            && self.sparse_scale.is_finite()
            && self.sparse_scale >= 0.0
            && self.eng_translit.as_ref().is_none_or(|eng| eng.validate())
            && self
                .lexicon
                .as_ref()
                .is_none_or(|l| l.langs.len() <= crate::core::lexicon::MAX_LANGS);
        self.magic == UNIFIED_MAGIC
            && (1..=UNIFIED_VERSION).contains(&self.version)
            && tr.validate()
            && parallel_ok
            && !self.sparse_reranker_table.is_empty()
            && (!self.vocab_freq.is_empty() || self.lexicon.is_some())
    }
}

// ---------------------------------------------------------------------------
// v4: compact n-gram encoding (current)
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct UnifiedModelV4 {
    magic: [u8; 4],
    version: u32,
    sparse_scale: f64,
    sparse_reranker_table: Vec<i8>,
    /// Front-coded akshara-id encoding; see codec::encode_vocab.
    vocab_enc: Vec<u8>,
    // Structural parts of the translit model, unchanged.
    translit_version: u32,
    aksharas: Vec<String>,
    chunks_enc: Vec<u8>,
    trigram_keys_enc: Vec<u8>,
    // Compact numeric sections.
    emissions_enc: Vec<u8>,
    bigrams_lm_enc: Vec<u8>,
    trigrams_enc: Vec<u8>,
    backoff_enc: Vec<u8>,
    unigram_kn_enc: Vec<u8>,
    word_start_enc: Vec<u8>,
    trigram_backoff_enc: Vec<u8>,
}

impl From<&UnifiedModel> for UnifiedModelV4 {
    fn from(m: &UnifiedModel) -> Self {
        let t = &m.translit;
        Self {
            magic: UNIFIED_MAGIC,
            version: UNIFIED_VERSION,
            sparse_scale: m.sparse_scale,
            sparse_reranker_table: m.sparse_reranker_table.clone(),
            vocab_enc: codec::encode_vocab(&m.vocab_freq, &t.aksharas),
            translit_version: t.version,
            aksharas: t.aksharas.clone(),
            chunks_enc: codec::encode_chunks(&t.chunks),
            trigram_keys_enc: codec::encode_pairs(&t.trigram_keys),
            emissions_enc: codec::encode_adjacency(&t.emissions),
            bigrams_lm_enc: codec::encode_adjacency(&t.bigrams),
            trigrams_enc: codec::encode_adjacency(&t.trigrams),
            backoff_enc: codec::encode_weights(&t.backoff),
            unigram_kn_enc: codec::encode_weights(&t.unigram_kn),
            word_start_enc: codec::encode_weights(&t.word_start),
            trigram_backoff_enc: codec::encode_weights(&t.trigram_backoff),
        }
    }
}

/// The v5 layout: every v4 field, plus the reranker's dense-feature
/// normalisation statistics, which must be regenerated whenever the EM/LM
/// changes and therefore belong in the model rather than in compiled-in
/// constants.
#[derive(Serialize, Deserialize)]
struct UnifiedModelV5 {
    v4: UnifiedModelV4,
    dense_mean: Vec<f64>,
    dense_std: Vec<f64>,
}

impl From<&UnifiedModel> for UnifiedModelV5 {
    fn from(m: &UnifiedModel) -> Self {
        Self {
            v4: UnifiedModelV4::from(m),
            dense_mean: m.dense_mean.clone(),
            dense_std: m.dense_std.clone(),
        }
    }
}

impl TryFrom<UnifiedModelV5> for UnifiedModel {
    type Error = Box<dyn std::error::Error>;

    fn try_from(v: UnifiedModelV5) -> Result<Self, Self::Error> {
        let mut m = UnifiedModel::try_from(v.v4)?;
        m.dense_mean = v.dense_mean;
        m.dense_std = v.dense_std;
        Ok(m)
    }
}

impl TryFrom<UnifiedModelV4> for UnifiedModel {
    type Error = Box<dyn std::error::Error>;

    fn try_from(v: UnifiedModelV4) -> Result<Self, Self::Error> {
        let translit = TranslitModel {
            version: v.translit_version,
            aksharas: v.aksharas,
            chunks: codec::decode_chunks(&v.chunks_enc)?,
            emissions: codec::decode_adjacency(&v.emissions_enc)?,
            bigrams: codec::decode_adjacency(&v.bigrams_lm_enc)?,
            backoff: codec::decode_weights(&v.backoff_enc)?,
            unigram_kn: codec::decode_weights(&v.unigram_kn_enc)?,
            word_start: codec::decode_weights(&v.word_start_enc)?,
            trigram_keys: codec::decode_pairs(&v.trigram_keys_enc)?,
            trigrams: codec::decode_adjacency(&v.trigrams_enc)?,
            trigram_backoff: codec::decode_weights(&v.trigram_backoff_enc)?,
            trigram_index: Default::default(),
            akshara_index: Default::default(),
            chunk_index: Default::default(),
            eow_id: None,
        };
        let vocab_freq = codec::decode_vocab(&v.vocab_enc, &translit.aksharas)?;
        Ok(Self {
            magic: v.magic,
            version: UNIFIED_VERSION,
            translit,
            sparse_reranker_table: v.sparse_reranker_table,
            sparse_scale: v.sparse_scale,
            vocab_freq,
            dense_mean: Vec::new(),
            dense_std: Vec::new(),
            dense_weights: Vec::new(),
            langs: Vec::new(),
            dense_lang_weights: Vec::new(),
            gamma_auto: None,
            gamma_lang: Vec::new(),
            lexicon: None,
            eng_translit: None,
        })
    }
}

// ---------------------------------------------------------------------------
// v6: v5 fields plus jointly-trained dense reranker weights
// ---------------------------------------------------------------------------

/// The v6 layout: every v5 field, plus the dense reranker weights that are
/// trained jointly with the EM/LM and therefore belong in the model artifact.
#[derive(Serialize, Deserialize)]
struct UnifiedModelV6 {
    v5: UnifiedModelV5,
    dense_weights: Vec<f64>,
}

impl From<&UnifiedModel> for UnifiedModelV6 {
    fn from(m: &UnifiedModel) -> Self {
        Self {
            v5: UnifiedModelV5::from(m),
            dense_weights: m.dense_weights.clone(),
        }
    }
}

impl TryFrom<UnifiedModelV6> for UnifiedModel {
    type Error = Box<dyn std::error::Error>;

    fn try_from(v: UnifiedModelV6) -> Result<Self, Self::Error> {
        let mut m = UnifiedModel::try_from(v.v5)?;
        m.dense_weights = v.dense_weights;
        Ok(m)
    }
}

// ---------------------------------------------------------------------------
// v7: v6 fields plus language-conditioned ranking
// ---------------------------------------------------------------------------

/// The v7 layout: every v6 field, plus the languages the reranker was
/// conditioned on and their dense weight offsets.
#[derive(Serialize, Deserialize)]
struct UnifiedModelV7 {
    v6: UnifiedModelV6,
    langs: Vec<String>,
    dense_lang_weights: Vec<Vec<f64>>,
    gamma_auto: Option<f64>,
    gamma_lang: Vec<f64>,
}

impl From<&UnifiedModel> for UnifiedModelV7 {
    fn from(m: &UnifiedModel) -> Self {
        Self {
            v6: UnifiedModelV6::from(m),
            langs: m.langs.clone(),
            dense_lang_weights: m.dense_lang_weights.clone(),
            gamma_auto: m.gamma_auto,
            gamma_lang: m.gamma_lang.clone(),
        }
    }
}

impl TryFrom<UnifiedModelV7> for UnifiedModel {
    type Error = Box<dyn std::error::Error>;

    fn try_from(v: UnifiedModelV7) -> Result<Self, Self::Error> {
        if v.dense_lang_weights.len() != v.langs.len()
            || !(v.gamma_lang.is_empty() || v.gamma_lang.len() == v.langs.len())
        {
            return Err(format!(
                "v7 container: {} languages but {} weight rows / {} blend weights",
                v.langs.len(),
                v.dense_lang_weights.len(),
                v.gamma_lang.len()
            )
            .into());
        }
        let mut m = UnifiedModel::try_from(v.v6)?;
        m.langs = v.langs;
        m.dense_lang_weights = v.dense_lang_weights;
        m.gamma_auto = v.gamma_auto;
        m.gamma_lang = v.gamma_lang;
        Ok(m)
    }
}

// ---------------------------------------------------------------------------
// v8: v7 fields plus the per-language lexicon automaton
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct UnifiedModelV8 {
    v7: UnifiedModelV7,
    lexicon: Option<crate::core::lexicon::LexiconData>,
}

impl From<&UnifiedModel> for UnifiedModelV8 {
    fn from(m: &UnifiedModel) -> Self {
        Self {
            v7: UnifiedModelV7::from(m),
            lexicon: m.lexicon.clone(),
        }
    }
}

impl TryFrom<UnifiedModelV8> for UnifiedModel {
    type Error = Box<dyn std::error::Error>;

    fn try_from(v: UnifiedModelV8) -> Result<Self, Self::Error> {
        let mut m = UnifiedModel::try_from(v.v7)?;
        m.lexicon = v.lexicon;
        Ok(m)
    }
}

// ---------------------------------------------------------------------------
// v9: v8 fields plus compact English/NE sub-model (`Option<TranslitModel>`)
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct EncodedTranslit {
    version: u32,
    aksharas: Vec<String>,
    chunks_enc: Vec<u8>,
    trigram_keys_enc: Vec<u8>,
    emissions_enc: Vec<u8>,
    bigrams_lm_enc: Vec<u8>,
    trigrams_enc: Vec<u8>,
    backoff_enc: Vec<u8>,
    unigram_kn_enc: Vec<u8>,
    word_start_enc: Vec<u8>,
    trigram_backoff_enc: Vec<u8>,
}

impl From<&TranslitModel> for EncodedTranslit {
    fn from(t: &TranslitModel) -> Self {
        Self {
            version: t.version,
            aksharas: t.aksharas.clone(),
            chunks_enc: codec::encode_chunks(&t.chunks),
            trigram_keys_enc: codec::encode_pairs(&t.trigram_keys),
            emissions_enc: codec::encode_adjacency(&t.emissions),
            bigrams_lm_enc: codec::encode_adjacency(&t.bigrams),
            trigrams_enc: codec::encode_adjacency(&t.trigrams),
            backoff_enc: codec::encode_weights(&t.backoff),
            unigram_kn_enc: codec::encode_weights(&t.unigram_kn),
            word_start_enc: codec::encode_weights(&t.word_start),
            trigram_backoff_enc: codec::encode_weights(&t.trigram_backoff),
        }
    }
}

impl TryFrom<EncodedTranslit> for TranslitModel {
    type Error = Box<dyn std::error::Error>;

    fn try_from(e: EncodedTranslit) -> Result<Self, Self::Error> {
        Ok(TranslitModel {
            version: e.version,
            aksharas: e.aksharas,
            chunks: codec::decode_chunks(&e.chunks_enc)?,
            emissions: codec::decode_adjacency(&e.emissions_enc)?,
            bigrams: codec::decode_adjacency(&e.bigrams_lm_enc)?,
            backoff: codec::decode_weights(&e.backoff_enc)?,
            unigram_kn: codec::decode_weights(&e.unigram_kn_enc)?,
            word_start: codec::decode_weights(&e.word_start_enc)?,
            trigram_keys: codec::decode_pairs(&e.trigram_keys_enc)?,
            trigrams: codec::decode_adjacency(&e.trigrams_enc)?,
            trigram_backoff: codec::decode_weights(&e.trigram_backoff_enc)?,
            trigram_index: Default::default(),
            akshara_index: Default::default(),
            chunk_index: Default::default(),
            eow_id: None,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct UnifiedModelV9 {
    v8: UnifiedModelV8,
    eng_translit: Option<EncodedTranslit>,
}

impl From<&UnifiedModel> for UnifiedModelV9 {
    fn from(m: &UnifiedModel) -> Self {
        Self {
            v8: UnifiedModelV8::from(m),
            eng_translit: m.eng_translit.as_ref().map(EncodedTranslit::from),
        }
    }
}

impl TryFrom<UnifiedModelV9> for UnifiedModel {
    type Error = Box<dyn std::error::Error>;

    fn try_from(v: UnifiedModelV9) -> Result<Self, Self::Error> {
        let mut m = UnifiedModel::try_from(v.v8)?;
        m.eng_translit = match v.eng_translit {
            Some(et) => Some(TranslitModel::try_from(et)?),
            None => None,
        };
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model() -> UnifiedModel {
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
        vocab.insert("क".to_string(), 7u32);
        UnifiedModel::new(translit, vec![1i8, -2, 3], 0.25, vocab)
    }

    #[test]
    fn v7_round_trips_languages_and_v6_loads_language_blind() {
        let mut m = tiny_model();
        m.langs = vec!["hin".into(), "nep".into()];
        m.dense_weights = vec![0.0; 3];
        m.dense_lang_weights = vec![vec![0.5; 3], vec![-0.25; 3]];
        m.gamma_auto = Some(0.6);
        m.gamma_lang = vec![1.0, 0.3];
        let back = UnifiedModel::from_bytes(&m.to_bytes().unwrap()).unwrap();
        assert_eq!(back.langs, m.langs);
        assert_eq!(back.dense_lang_weights, m.dense_lang_weights);
        assert_eq!(back.gamma_auto, Some(0.6));
        assert_eq!(back.gamma_lang, vec![1.0, 0.3]);

        let v6 = bincode::serialize(&UnifiedModelV6 {
            v5: UnifiedModelV5::from(&m),
            dense_weights: vec![1.0; 3],
        })
        .unwrap();
        // The header written by the v4 part says v7; stamp v6 as a v6 writer did.
        let mut v6 = v6;
        v6[4..8].copy_from_slice(&6u32.to_le_bytes());
        let old = UnifiedModel::from_bytes(&v6).unwrap();
        assert!(old.langs.is_empty() && old.dense_lang_weights.is_empty());
        assert_eq!(old.dense_weights, vec![1.0; 3]);
    }

    #[test]
    fn v8_round_trips_the_lexicon() {
        let mut m = tiny_model();
        let lex = crate::core::lexicon::Lexicon::build(
            vec!["hin".into()],
            vec![("क".to_string(), [9, 0, 0, 0, 0, 0, 0, 0])],
        )
        .unwrap();
        m.lexicon = Some(lex.to_data());
        let back = UnifiedModel::from_bytes(&m.to_bytes().unwrap()).unwrap();
        let back = crate::core::lexicon::Lexicon::from_data(back.lexicon.unwrap()).unwrap();
        assert_eq!(back.level("क", Some(0)), 9);
    }

    /// v2 bytes (as written before the compact encoding landed) must still read.
    #[test]
    fn v2_files_still_load() {
        let m = tiny_model();
        let v2_bytes = bincode::serialize(&UnifiedModelV2Ser {
            magic: UNIFIED_MAGIC,
            version: 2,
            translit: m.translit.clone(),
            sparse_reranker_table: m.sparse_reranker_table.clone(),
            sparse_scale: 0.25,
            vocab_freq: m.vocab_freq.clone(),
            bigrams: None,
        })
        .expect("serialize v2");
        let back = UnifiedModel::from_bytes(&v2_bytes).expect("read v2");
        assert_eq!(back.version, UNIFIED_VERSION);
        assert_eq!(back.sparse_scale, 0.25);
        assert_eq!(back.translit.aksharas, vec!["क".to_string()]);
    }

    /// The compact encoding must preserve every id exactly and rebuild the
    /// runtime trigram index, which is `#[serde(skip)]` and so is not carried
    /// by any format.
    #[test]
    fn v3_preserves_ngram_structure() {
        let mut m = tiny_model();
        m.translit.bigrams = vec![vec![(0u32, 1.5f32)]];
        m.translit.trigram_keys = vec![(0, 0)];
        m.translit.trigrams = vec![vec![(0u32, 2.5f32)]];
        m.translit.trigram_backoff = vec![0.75];

        let back = UnifiedModel::from_bytes(&m.to_bytes().expect("serialize")).expect("read");
        assert_eq!(back.version, UNIFIED_VERSION);
        assert_eq!(back.translit.trigram_keys, vec![(0, 0)]);
        assert_eq!(back.translit.emissions[0][0].0, 0);
        assert_eq!(back.translit.bigrams[0][0].0, 0);
        assert_eq!(back.translit.trigrams[0][0].0, 0);
        // Few distinct weights, so quantization is exact here.
        assert_eq!(back.translit.trigrams[0][0].1, 2.5);
        assert_eq!(back.translit.trigram_backoff, vec![0.75]);
        // build_trigram_index must have run during load.
        assert_eq!(back.translit.trigram_index.get(&(0, 0)), Some(&0));
    }

    #[test]
    fn v2_round_trips_through_bytes() {
        let m = tiny_model();
        let bytes = m.to_bytes().expect("serialize");
        let back = UnifiedModel::from_bytes(&bytes).expect("deserialize");
        assert_eq!(back.version, UNIFIED_VERSION);
        assert_eq!(back.sparse_scale, 0.25);
        assert_eq!(back.sparse_reranker_table, vec![1i8, -2, 3]);
        assert_eq!(back.vocab_freq.get("क"), Some(&7));
        assert!(back.validate());
    }

    /// A model read from v1 and written back must come back as valid v2.
    #[test]
    fn v1_upgrades_and_then_round_trips() {
        let m = tiny_model();
        let v1_bytes = bincode::serialize(&UnifiedModelV1Ser {
            magic: UNIFIED_MAGIC,
            version: 1,
            translit: m.translit.clone(),
            sparse_reranker_table: m.sparse_reranker_table.clone(),
            vocab_freq: m.vocab_freq.clone(),
            bigrams: None,
        })
        .expect("serialize v1");

        let upgraded = UnifiedModel::from_bytes(&v1_bytes).expect("read v1");
        assert_eq!(upgraded.version, UNIFIED_VERSION);
        assert_eq!(
            upgraded.sparse_scale,
            crate::core::reranker_weights::DEFAULT_SPARSE_SCALE
        );

        let rewritten = upgraded.to_bytes().expect("serialize v2");
        let back = UnifiedModel::from_bytes(&rewritten).expect("re-read");
        assert_eq!(back.version, UNIFIED_VERSION);
        assert_eq!(back.vocab_freq.get("क"), Some(&7));
    }

    #[test]
    fn rejects_foreign_and_future_files() {
        assert!(UnifiedModel::from_bytes(b"NOPE\x01\x00\x00\x00").is_err());
        let mut future = UNIFIED_MAGIC.to_vec();
        future.extend_from_slice(&99u32.to_le_bytes());
        assert!(UnifiedModel::from_bytes(&future).is_err());
    }

    /// Writer-side mirror of UnifiedModelV2, so the test can produce genuine
    /// v2 bytes (the reader struct is Deserialize-only).
    #[derive(Serialize)]
    struct UnifiedModelV2Ser {
        magic: [u8; 4],
        version: u32,
        translit: TranslitModel,
        sparse_reranker_table: Vec<i8>,
        sparse_scale: f64,
        vocab_freq: HashMap<String, u32>,
        bigrams: Option<HashMap<String, Vec<(String, u32)>>>,
    }

    /// Writer-side mirror of UnifiedModelV1, so the test can produce genuine
    /// v1 bytes (the reader struct is Deserialize-only).
    #[derive(Serialize)]
    struct UnifiedModelV1Ser {
        magic: [u8; 4],
        version: u32,
        translit: TranslitModel,
        sparse_reranker_table: Vec<i8>,
        vocab_freq: HashMap<String, u32>,
        bigrams: Option<HashMap<String, Vec<(String, u32)>>>,
    }
}
