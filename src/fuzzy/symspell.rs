// File: src/fuzzy/symspell.rs
use crate::core::types::WordId;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// A high-performance fuzzy search and spelling correction engine based on the
/// Symmetric Delete (SymSpell) algorithm. It pre-calculates a dictionary of "deletes"
/// for O(1) lookup complexity (relative to dictionary size).
#[derive(Clone, Serialize, Deserialize)]
pub struct SymSpell {
    /// Maps a delete variant (e.g., "namste") to the list of original WordIds
    /// it could have come from (e.g., [id_for_namaste]).
    deletes: HashMap<String, HashSet<WordId>>,
    max_edit_distance: usize,
}

impl Default for SymSpell {
    fn default() -> Self {
        Self::new(2)
    }
}

impl SymSpell {
    pub fn new(max_edit_distance: usize) -> Self {
        Self {
            deletes: HashMap::new(),
            max_edit_distance,
        }
    }

    /// Adds a word to the SymSpell dictionary by generating all its delete variants
    /// up to the configured edit distance and mapping them back to the word's ID.
    /// Complexity: Amortized O(k^2) where k is the word length, due to string operations.
    pub fn add_word(&mut self, word: &str, word_id: WordId) {
        let edits = self.generate_edits(word);
        for edit in edits {
            self.deletes.entry(edit).or_default().insert(word_id);
        }
    }

    /// Looks up a potentially misspelled word by generating its deletes and
    /// finding them in the pre-calculated dictionary.
    /// Complexity: O(k^2) where k is the input length. Crucially, this is
    /// independent of the main dictionary size, making it extremely fast.
    pub fn lookup(&self, input: &str) -> HashSet<WordId> {
        let mut candidates = HashSet::new();
        let edits = self.generate_edits(input);
        for edit in edits {
            if let Some(word_ids) = self.deletes.get(&edit) {
                for &id in word_ids {
                    candidates.insert(id);
                }
            }
        }
        candidates
    }

    pub fn len(&self) -> usize {
        self.deletes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.deletes.is_empty()
    }

    /// Generates all unique non-empty delete variants within the effective edit
    /// distance (distance 0 included). Caps deletions on long words to avoid
    /// unbounded memory growth and restricts short words (<= 4 chars) to dist 1.
    fn generate_edits(&self, word: &str) -> HashSet<String> {
        const MAX_PREFIX_CHARS: usize = 8;
        let mut edits = HashSet::new();
        if word.is_empty() {
            return edits;
        }
        let char_count = word.chars().count();
        edits.insert(word.to_string()); // Distance 0
        if char_count <= 2 || self.max_edit_distance == 0 {
            return edits;
        }

        let effective_dist = if char_count <= 4 {
            self.max_edit_distance.min(1)
        } else {
            self.max_edit_distance
        };
        let mut current_edits = vec![word.to_string()];

        for _ in 0..effective_dist {
            let mut next_edits = HashSet::new();
            for edit in current_edits {
                if edit.chars().count() <= 1 {
                    continue;
                }
                // Delete by Unicode scalar position, capped to a short prefix
                // so very long words do not explode into hundreds of entries.
                for (seen_chars, (i, _)) in edit.char_indices().enumerate() {
                    if seen_chars >= MAX_PREFIX_CHARS {
                        break;
                    }
                    let mut deleted_variant = edit.clone();
                    deleted_variant.remove(i);
                    if !deleted_variant.is_empty() && edits.insert(deleted_variant.clone()) {
                        next_edits.insert(deleted_variant);
                    }
                }
            }
            current_edits = next_edits.into_iter().collect();
        }

        edits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symspell_handles_devanagari_without_utf8_panics() {
        let mut symspell = SymSpell::new(2);
        symspell.add_word("राम", 1);
        let matches = symspell.lookup("राम");
        assert!(matches.contains(&1));
    }
}
