// File: src/core/context.rs
use crate::core::types::WordId;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextModel {
    window_size: usize,
    history: VecDeque<WordId>,
    /// Maps (prev_word_id, current_word_id) -> frequency
    bigrams: HashMap<(WordId, WordId), u64>,
}

impl ContextModel {
    pub fn new(window_size: usize) -> Self {
        Self {
            window_size,
            history: VecDeque::with_capacity(window_size),
            bigrams: HashMap::new(),
        }
    }

    /// Adds a confirmed word to the context history and updates bigram counts.
    /// O(1) amortized complexity.
    pub fn add_word(&mut self, word_id: WordId) {
        if self.window_size == 0 {
            return;
        }
        if let Some(&prev_word_id) = self.history.back() {
            *self.bigrams.entry((prev_word_id, word_id)).or_insert(0) += 1;
        }

        if self.history.len() == self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(word_id);
    }

    /// Clear recent context history (e.g. at sentence boundaries).
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    /// Record the preceding word ID without synthesising a fake bigram count.
    pub fn set_prev_word_id(&mut self, word_id: WordId) {
        if self.window_size == 0 || self.history.back() == Some(&word_id) {
            return;
        }
        if self.history.len() == self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(word_id);
    }

    /// Re-ranks a list of suggestions based on the current context.
    /// Suggestions that form common bigrams with the previous word get a score boost.
    pub fn rerank_suggestions(&self, suggestions: &mut [(WordId, u64)]) {
        const MAX_BIGRAM_BOOST: u64 = 40_000;
        if let Some(&prev_word_id) = self.history.back() {
            for (word_id, score) in suggestions.iter_mut() {
                if let Some(&bigram_count) = self.bigrams.get(&(prev_word_id, *word_id)) {
                    // Smooth log boost capped so completions/fuzzy cannot leapfrog exact/user bands.
                    let boost = (((bigram_count as f64) + 1.0).log2() * 10_000.0) as u64;
                    *score = score.saturating_add(boost.min(MAX_BIGRAM_BOOST));
                }
            }
            // Re-sort the suggestions based on the new boosted scores
            suggestions.sort_by_key(|&(_, score)| std::cmp::Reverse(score));
        }
    }
}

/// Morphosyntactic subject-verb agreement bonus in reranker score units.
///
/// Only applied when `ImeEngine::set_context_word` has recorded a non-empty
/// preceding Devanagari word, keeping cold single-word benchmarks unchanged.
pub fn nepali_context_delta(prev: &str, candidate: &str) -> f64 {
    let p = prev.trim_matches(|c: char| {
        matches!(
            c,
            ',' | '।'
                | '॥'
                | '?'
                | '!'
                | ';'
                | ':'
                | '"'
                | '\''
                | '('
                | ')'
                | '“'
                | '”'
                | '’'
                | '—'
        )
    });
    if p.is_empty() {
        return 0.0;
    }
    if p == "म" || p == "मैले" {
        return match candidate {
            "हुँ" => 0.35,
            "छु" | "थिएँ" | "थेँ" | "भएँ" | "गर्छु" | "गरेँ" | "आएँ" | "गएँ" | "खाएँ" | "पढेँ" => {
                0.30
            }
            _ if candidate.ends_with("छु")
                || candidate.ends_with("थिएँ")
                || candidate.ends_with("थेँ")
                || candidate.ends_with("एँ") =>
            {
                0.25
            }
            _ => 0.0,
        };
    }
    if p == "तिमी" {
        return match candidate {
            "छौ" | "हौ" | "थियौ" | "गर्छौ" | "भयौ" | "गर्यौ" | "आयौ" | "गयौ" => {
                0.30
            }
            _ if candidate.ends_with("छौ")
                || candidate.ends_with("थियौ")
                || candidate.ends_with("यौ") =>
            {
                0.25
            }
            _ => 0.0,
        };
    }
    if p == "हामी" {
        return match candidate {
            "हौँ" | "हौं" => 0.42,
            "छौँ" | "छौं" => 0.35,
            "थियौँ" | "थियौं" => 0.32,
            "गर्छौँ" | "गर्छौं" | "भयौँ" | "भयौं" => 0.30,
            _ if candidate.ends_with("छौँ")
                || candidate.ends_with("छौं")
                || candidate.ends_with("औँ")
                || candidate.ends_with("औं")
                || candidate.ends_with("यौँ")
                || candidate.ends_with("यौं") =>
            {
                0.25
            }
            _ => 0.0,
        };
    }
    let is_third_plural = p.ends_with("हरू")
        || p.ends_with("हरु")
        || matches!(p, "तिनीहरू" | "उनीहरू" | "यिनीहरू" | "ती" | "यी" | "सबै");
    if is_third_plural {
        return match candidate {
            "हुन्" => 0.42,
            "छन्" => 0.35,
            "थिए" => 0.32,
            "गर्छन्" | "भए" | "रहेछन्" => 0.30,
            _ if candidate.ends_with("छन्")
                || candidate.ends_with("नन्")
                || candidate.ends_with("थिए") =>
            {
                0.25
            }
            _ => 0.0,
        };
    }
    if matches!(p, "तपाईं" | "तपाइँ" | "तपाई" | "उहाँ" | "हजुर")
    {
        return match candidate {
            "हुनुहुन्छ" | "गर्नुहुन्छ" | "हुनुहुन्थ्यो" | "थिए" | "भए" => {
                0.30
            }
            _ if candidate.ends_with("नुहुन्छ")
                || candidate.ends_with("नुभयो")
                || candidate.ends_with("नुहुनेछ")
                || candidate.ends_with("नुहुन्थ्यो")
                || candidate.ends_with("नुहोस्")
                || candidate.ends_with("नुहोला")
                || candidate.ends_with("नुस्") =>
            {
                0.30
            }
            _ => 0.0,
        };
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::{nepali_context_delta, ContextModel};

    #[test]
    fn nepali_agreement_disambiguates_copula_and_tense() {
        assert!(nepali_context_delta("म", "हुँ") > nepali_context_delta("म", "हुन"));
        assert!(nepali_context_delta("मैले", "गरेँ") > 0.0);
        assert!(nepali_context_delta("तिमी", "गर्यौ") > 0.0);
        // 1st-person plural "हामी" agrees with हौँ/छौँ/थियौँ/गर्छौँ, NOT 3pl हुन्/छन्/थिए.
        assert!(nepali_context_delta("हामी", "हौँ") > nepali_context_delta("हामी", "हुन्"));
        assert!(nepali_context_delta("हामी", "छौँ") > nepali_context_delta("हामी", "छन्"));
        assert_eq!(nepali_context_delta("हामी", "हुन्"), 0.0);
        assert!(nepali_context_delta("तिनीहरू", "थिए") > nepali_context_delta("तिनीहरू", "थिये"));
        assert!(nepali_context_delta("तिनीहरू", "हुन्") > nepali_context_delta("तिनीहरू", "हुन"));
        assert!(nepali_context_delta("तपाईं", "गर्नुहुन्छ") > 0.0);
        assert!(nepali_context_delta("तपाई", "गर्नुहोस्") > 0.0);
        assert_eq!(nepali_context_delta("तपाईं", "हुन्थ्यो"), 0.0);
        assert_eq!(nepali_context_delta("नेपाल।", "हुन्"), 0.0);
    }

    #[test]
    fn context_model_zero_window_and_boost_cap() {
        let mut cm = ContextModel::new(0);
        cm.add_word(1);
        cm.add_word(2);
        assert!(cm.history.is_empty());

        let mut cm2 = ContextModel::new(3);
        for _ in 0..1000 {
            cm2.add_word(1);
            cm2.add_word(2);
        }
        let mut sugs = vec![(2, 500_000)];
        cm2.rerank_suggestions(&mut sugs);
        assert!(sugs[0].1 <= 540_000);
    }
}
