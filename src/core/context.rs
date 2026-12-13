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
        if let Some(&prev_word_id) = self.history.back() {
            for (word_id, score) in suggestions.iter_mut() {
                if let Some(&bigram_count) = self.bigrams.get(&(prev_word_id, *word_id)) {
                    // Smooth log boost so count == 1 receives a non-zero boost (~10,000).
                    let boost = ((bigram_count as f64) + 1.0).log2() * 10_000.0;
                    *score += boost as u64;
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
    let p = prev.trim_matches(|c: char| matches!(c, ',' | '।' | '?' | '!' | '"' | '\''));
    if p.is_empty() {
        return 0.0;
    }
    if p == "म" {
        return match candidate {
            "हुँ" => 0.35,
            "छु" | "थिएँ" | "थेँ" | "भएँ" | "गर्छु" => 0.30,
            _ if candidate.ends_with("छु")
                || candidate.ends_with("थिएँ")
                || candidate.ends_with("थेँ") =>
            {
                0.25
            }
            _ => 0.0,
        };
    }
    if p == "तिमी" {
        return match candidate {
            "छौ" | "हौ" | "थियौ" | "गर्छौ" | "भयौ" => 0.30,
            _ if candidate.ends_with("छौ") || candidate.ends_with("थियौ") => 0.25,
            _ => 0.0,
        };
    }
    let is_plural = p.ends_with("हरू")
        || p.ends_with("हरु")
        || matches!(
            p,
            "हामी"
                | "तिनीहरू"
                | "उनीहरू"
                | "यिनीहरू"
                | "ती"
                | "यी"
                | "सबै"
        );
    if is_plural {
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
    if matches!(p, "तपाईं" | "तपाइँ" | "उहाँ" | "हजुर") {
        return match candidate {
            "हुनुहुन्छ" | "गर्नुहुन्छ" | "हुन्थ्यो" | "थिए" | "भए" => {
                0.30
            }
            _ if candidate.ends_with("नुहुन्छ")
                || candidate.ends_with("नुभयो")
                || candidate.ends_with("नुहुनेछ")
                || candidate.ends_with("नुहुन्थ्यो") =>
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
    use super::nepali_context_delta;

    #[test]
    fn nepali_agreement_disambiguates_copula_and_tense() {
        assert!(nepali_context_delta("म", "हुँ") > nepali_context_delta("म", "हुन"));
        assert!(nepali_context_delta("हामी", "हुन्") > nepali_context_delta("हामी", "हुन"));
        assert!(nepali_context_delta("तिनीहरू", "थिए") > nepali_context_delta("तिनीहरू", "थिये"));
        assert!(nepali_context_delta("तपाईं", "गर्नुहुन्छ") > 0.0);
        assert_eq!(nepali_context_delta("नेपाल।", "हुन्"), 0.0);
    }
}
