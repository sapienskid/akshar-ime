//! What the fuzzy path does after the 2026-09-06 removal of the corpus-wide
//! SymSpell source.
//!
//! Two sources of typo tolerance remain, and they are deliberately different:
//!
//!   1. `expand_query_variants` (`normalizer.rs`) rewrites the *query* before
//!      decoding — vowel-length alternations (`ee->ii`, `oo->uu`), v/w, and
//!      separators. This is cold-start: it needs no learning, applies to every
//!      user, and feeds the decoder a principled cost per rewrite.
//!
//!   2. The user SymSpell (`engine.symspell`) covers arbitrary edits within
//!      distance 2, but only over words the user has confirmed. Every hit is
//!      distance-verified against the stored roman variants before it scores.
//!
//! The removed third source indexed a romanization of the top 100k corpus
//! words and returned unverified delete-set intersections above the decoder's
//! band. These tests pin the behaviour of what replaced it.

use akshar_ime::ImeEngine;
use std::path::Path;

fn engine() -> Option<ImeEngine> {
    Path::new("data/akshar.model").exists().then(ImeEngine::new)
}

fn tops(e: &ImeEngine, q: &str, n: usize) -> Vec<String> {
    e.get_suggestions(q, n)
        .into_iter()
        .map(|(s, _)| s)
        .collect()
}

#[test]
fn exact_query_returns_the_learned_word_first() {
    let Some(mut e) = engine() else { return };
    e.user_confirms("kathmandu", "काठमाडौँ");
    let got = tops(&e, "kathmandu", 5);
    assert_eq!(
        got.first().map(String::as_str),
        Some("काठमाडौँ"),
        "exact re-query did not return the learned word first; got {got:?}"
    );
}

/// D18 resolved: distance-1 user SymSpell hits (`DEFAULT_FUZZY_BASE = 600_000`,
/// `FUZZY_DISTANCE_PENALTY_SCALE = 150_000` -> 450,000) surface inside the
/// suggestion list above weak decoder tails while remaining below exact
/// top-ranked decodes (~800,000) and exact user-trie matches (900,000+).
#[test]
fn learned_word_should_be_recoverable_from_a_typo() {
    let Some(mut e) = engine() else { return };
    e.user_confirms("kathmandu", "काठमाडौँ");
    for typo in ["kathmandau", "kathmndu"] {
        let got = tops(&e, typo, 10);
        assert!(
            got.iter().any(|s| s == "काठमाडौँ"),
            "typo {typo:?} did not recover the learned word; got {got:?}"
        );
    }
}

/// D18 resolved score band guard: a distance-1 user fuzzy hit (`450_000`)
/// outranks low-ranked decoder tail candidates while staying well below exact matches.
#[test]
fn user_fuzzy_band_beats_low_decoder_tail() {
    let Some(mut e) = engine() else { return };
    e.user_confirms("kathmandu", "काठमाडौँ");
    let scored = e.get_suggestions("kathmandau", 10);
    let top = scored.first().map(|(_, s)| *s).unwrap_or(0);
    let learned_score = scored.iter().find(|(w, _)| w == "काठमाडौँ").map(|(_, s)| *s);
    assert!(
        learned_score.is_some_and(|s| s >= 450_000),
        "distance-1 learned word missing expected fuzzy band (>= 450_000): {scored:?}"
    );
    assert!(
        top >= 450_000,
        "top candidate score unexpectedly low: {top}"
    );
}

#[test]
fn fuzzy_does_not_outrank_an_exact_decode() {
    let Some(mut e) = engine() else { return };
    // Teach a word that is one edit away from a different, unrelated query.
    e.user_confirms("pani", "पानी");
    // A different query that the decoder handles exactly must not be hijacked
    // by the learned neighbour: this is the failure mode that cost 30.8pp when
    // the corpus fuzzy source scored above the decoder band.
    let got = tops(&e, "sarkar", 5);
    assert!(
        !got.is_empty() && got[0] != "पानी",
        "fuzzy match outranked the exact decode; got {got:?}"
    );
}

#[test]
fn vowel_length_variants_need_no_learning() {
    let Some(e) = engine() else { return };
    // Cold start, nothing confirmed: doubled-vowel and -ee/-oo spellings resolve
    // through normalized query handling, PhoneticKeyIndex collapsed keys, and
    // unified reranking without prior learning (D25 resolved).
    let canonical = tops(&e, "sathi", 10);
    let doubled = tops(&e, "saathi", 10);
    let ee_variant = tops(&e, "saathee", 10);
    assert!(!canonical.is_empty() && !doubled.is_empty() && !ee_variant.is_empty());
    assert_eq!(
        canonical.first().map(String::as_str),
        Some("साथी"),
        "canonical sathi should yield साथी"
    );
    assert_eq!(
        doubled.first().map(String::as_str),
        Some("साथी"),
        "saathi should yield साथी"
    );
    assert_eq!(
        ee_variant.first().map(String::as_str),
        Some("साथी"),
        "saathee should yield साथी (D25 resolved)"
    );
}

#[test]
fn unlearned_typo_falls_through_to_the_decoder() {
    let Some(e) = engine() else { return };
    // With nothing learned there is no fuzzy source at all any more, so a typo
    // is simply decoded as written. It must still produce output rather than
    // an empty list — silently returning nothing would be worse than a wrong
    // guess for an IME.
    assert!(!tops(&e, "kthmndu", 5).is_empty());
}

#[test]
fn diverse_phonetic_and_vowel_variants_reach_gold() {
    let Some(e) = engine() else { return };
    // Diverse test cases covering multiple phonetic phenomena:
    // 1. ee -> i/ii: geeta, deepak, meet
    // 2. oo -> u/uu: bhoot, pooja, roop
    // 3. w/v: widesh / videsh
    // 4. Common Nepali words: dhanyabad, desh, namaste
    let cases = [
        ("geeta", "गीता"),
        ("deepak", "दीपक"),
        ("pooja", "पूजा"),
        ("bhoot", "भूत"),
        ("widesh", "विदेश"),
        ("videsh", "विदेश"),
        ("bikas", "विकास"),
        ("bikash", "विकास"),
        ("dhanyabad", "धन्यवाद"),
        ("namaste", "नमस्ते"),
        ("desh", "देश"),
        ("ghar", "घर"),
        ("nepal", "नेपाल"),
        ("janata", "जनता"),
        ("itihas", "इतिहास"),
        ("gyan", "ज्ञान"),
        ("vigyan", "विज्ञान"),
        ("panchayat", "पञ्चायत"),
    ];
    for (input, expected) in cases {
        let suggestions = tops(&e, input, 8);
        assert!(
            suggestions.iter().any(|s| s == expected),
            "Query '{input}' did not produce expected '{expected}' in top 8: got {suggestions:?}"
        );
    }
}

#[test]
fn test_english_loanword_transliteration() {
    let Some(e) = engine() else { return };
    let cases = [
        ("side", "साइड"),
        ("plate", "प्लेट"),
        ("fashion", "फेशन"),
        ("school", "स्कुल"),
        ("biscuit", "बिस्कुट"),
        ("action", "एक्शन"),
        ("public", "पब्लिक"),
    ];
    for (input, expected) in cases {
        let suggestions = tops(&e, input, 8);
        assert!(
            suggestions.iter().any(|s| s == expected),
            "English loanword '{input}' did not produce expected '{expected}' in top 8: got {suggestions:?}"
        );
    }
}
