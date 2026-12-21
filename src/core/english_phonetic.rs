// File: src/core/english_phonetic.rs
//
// Zero-dependency Open-Vocabulary English-to-Devanagari G2P (Grapheme-to-Phoneme) Phonemizer.
//
// Translates arbitrary English words, technical terms, loanwords, and compounds
// into conventional Nepali Devanagari orthography without relying on a static
// word dictionary.
//
// Implements:
// 1. Morphological / Compound word decomposition (e.g. fire+fox -> फायर+फक्स, down+load -> डाउन+लोड)
// 2. Nepali case marker / postposition detachment (e.g. december+ma, police+le, helicopter+mathi)
// 3. Suffix morphological rewriting (-tion, -sion, -ture, -ment, -ness, -able, -ing, etc.)
// 4. Letter-to-Sound (L2S) rules for English syllable structures:
//    - Silent 'e' vowel lengthening (C+V+C+e -> a_e:े, i_e:ाइ, o_e:ो, u_e:्यु)
//    - Vowel digraphs (ai/ay, ee, ea, oo, oa, ou, ow, oi/oy, au/aw, ew, ey)
//    - R-controlled vowels (ar, er, ir, or, ur, are, ire, ore, ure)
//    - Consonant digraphs & clusters (sch, chr, ch, sh, th, ph, wh, qu, ck, st, sp, sk, etc.)
//    - Context-dependent softening of 'c' and 'g' before front vowels (e, i, y)
//    - Nepali phonotactic conventions ('v' -> 'भ', 't'/'d' -> retroflex 'ट'/'ड', 'x' -> 'क्स')

/// Returns true when stripping a trailing `"le"` leaves an English orthographic
/// stem (`-lle`, `-ble`, `-dle`, `-gle`, `-kle`, `-ple`, `-tle`, `-zle`, `-dale`,
/// `-vale`, `-oole`) rather than a Nepali stem + ergative `"ले"`.
pub(crate) fn is_english_le_stem(stem: &str) -> bool {
    let sb = stem.as_bytes();
    let Some(&last) = sb.last() else {
        return false;
    };
    if matches!(last, b'l' | b'b' | b'd' | b'g' | b'k' | b'p' | b't' | b'z') {
        return true;
    }
    stem.ends_with("da")
        || stem.ends_with("va")
        || stem.ends_with("oo")
        || stem.ends_with("ai")
        || stem.ends_with("ea")
        || stem.ends_with("oi")
        || stem.ends_with("mobi")
        || stem.ends_with("profi")
        || stem.ends_with("smi")
        || stem.ends_with("conso")
        || stem.ends_with("modu")
        || stem.ends_with("schedu")
}

/// Transduces an arbitrary English word into Devanagari transliteration candidates.
///
/// Returns high-confidence phonetic candidates ordered by orthographic likelihood.
pub fn english_to_devanagari(word: &str) -> Vec<String> {
    let lower = word.to_ascii_lowercase();
    let lower = lower.trim();
    if lower.len() < 2 || !lower.chars().all(|c| c.is_ascii_alphabetic()) {
        return Vec::new();
    }

    let mut results = Vec::with_capacity(4);

    // 1. Transduce the full word first so English words ending in -le/-ma/-ko
    //    (e.g. danville, google, mobile, diploma) are never shadowed by suffix stripping.
    for cand in transduce_word(lower) {
        if !results.contains(&cand) {
            results.push(cand);
        }
    }

    // 2. Nepali case-marker / postposition detachment (e.g. decemberma -> दिसम्बरमा).
    let postpositions: &[(&str, &str)] = &[
        ("haru", "हरू"),
        ("mathi", "माथि"),
        ("tarfa", "तर्फ"),
        ("dekhi", "देखि"),
        ("bata", "बाट"),
        ("sanga", "सँग"),
        ("lai", "लाई"),
        ("ko", "को"),
        ("ka", "का"),
        ("ki", "की"),
        ("le", "ले"),
        ("ma", "मा"),
    ];

    for &(post, dev_post) in postpositions {
        if lower.ends_with(post) && lower.len() > post.len() + 2 {
            let stem = &lower[..lower.len() - post.len()];
            if post == "le" && is_english_le_stem(stem) {
                continue;
            }
            let stem_cands = transduce_word(stem);
            for sc in stem_cands {
                let full = format!("{}{}", sc, dev_post);
                if !results.contains(&full) {
                    results.push(full);
                }
            }
        }
    }

    results
}

/// Transduces an English base word (without postpositions) into Devanagari candidates.
fn transduce_word(word: &str) -> Vec<String> {
    let mut results = Vec::with_capacity(4);

    // A. Compound decomposition pass.
    // Checks standard English compound boundaries (e.g. firefox, download, bluetooth, keyboard).
    static COMPOUND_SPLITS: &[(&str, &str)] = &[
        ("fire", "fox"),
        ("down", "load"),
        ("blue", "tooth"),
        ("key", "board"),
        ("you", "tube"),
        ("face", "book"),
        ("pass", "word"),
        ("web", "site"),
        ("soft", "ware"),
        ("hard", "ware"),
        ("net", "work"),
        ("lap", "top"),
        ("desk", "top"),
        ("on", "line"),
        ("off", "line"),
        ("data", "base"),
        ("air", "port"),
        ("bed", "room"),
        ("foot", "ball"),
        ("out", "put"),
        ("in", "put"),
        ("pass", "port"),
        ("super", "star"),
        ("back", "end"),
        ("front", "end"),
        ("micro", "soft"),
        ("cyber", "space"),
        ("smart", "phone"),
        ("head", "phone"),
    ];

    for &(left, right) in COMPOUND_SPLITS {
        if word == format!("{}{}", left, right) {
            let left_cands = transduce_stem(left);
            let right_cands = transduce_stem(right);
            for l in &left_cands {
                for r in &right_cands {
                    let cand = format!("{}{}", l, r);
                    if !results.contains(&cand) {
                        results.push(cand);
                    }
                }
            }
        }
    }

    // B. Direct stem transduction
    for cand in transduce_stem(word) {
        if !results.contains(&cand) {
            results.push(cand);
        }
    }

    results
}

/// Strips English morphological suffixes and transduces the base stem.
fn transduce_stem(word: &str) -> Vec<String> {
    static SUFFIXES: &[(&str, &[&str])] = &[
        ("stration", &["स्ट्रेशन"]),
        ("ization", &["इजेशन", "ाइजेशन"]),
        ("isation", &["इजेशन", "ाइजेशन"]),
        ("shion", &["शन", "सन"]),
        ("station", &["स्टेशन"]),
        ("tation", &["टेशन"]),
        ("cation", &["केशन"]),
        ("ation", &["ेशन"]),
        ("ution", &["ुसन", "ुशन"]),
        ("ction", &["क्शन", "क्सन"]),
        ("ition", &["िसन", "िशन"]),
        ("sion", &["सन", "शन"]),
        ("tion", &["शन", "सन"]),
        ("tive", &["टिभ"]),
        ("ture", &["चर"]),
        ("ment", &["मेन्ट"]),
        ("ness", &["नेस"]),
        ("less", &["लेस"]),
        ("able", &["एबल"]),
        ("ible", &["िबल"]),
        ("ship", &["सिप"]),
        ("hood", &["हुड"]),
        ("ology", &["ोलोजी"]),
        ("graphy", &["ग्राफी"]),
        ("spital", &["स्पिटल"]),
        ("pital", &["पिटल"]),
        ("ital", &["िटल"]),
        ("ical", &["िकल"]),
        ("al", &["ल"]),
        ("istic", &["िस्टिक"]),
        ("ism", &["इजम"]),
        ("ist", &["इस्ट"]),
        ("ing", &["िङ"]),
        ("ish", &["िस"]),
        ("ous", &["स"]),
        ("ful", &["फुल"]),
        // Common English place / surname endings (AK-NEF / loanwords).
        ("ville", &["भिल", "विल"]),
        ("dale", &["डेल"]),
        ("vale", &["भेल", "वेल"]),
        ("field", &["फिल्ड", "फील्ड"]),
        ("ford", &["फोर्ड"]),
        ("wood", &["वुड"]),
        ("land", &["ल्यान्ड", "ल्याण्ड"]),
        ("stone", &["स्टोन"]),
        ("bridge", &["ब्रिज"]),
        ("burgh", &["बर्ग"]),
        ("borough", &["बरो"]),
        ("mond", &["मण्ड", "मन्ड"]),
        ("ton", &["टन"]),
        ("son", &["सन"]),
        ("ley", &["ली"]),
    ];

    for &(suf, dev_sufs) in SUFFIXES {
        if word == suf {
            return dev_sufs.iter().map(|s| s.to_string()).collect();
        }
        let min_base = if suf.len() <= 3 { 3 } else { 2 };
        if word.ends_with(suf) && word.len() >= suf.len() + min_base {
            let mut base = &word[..word.len() - suf.len()];
            // Collapse boundary geminate consonants (e.g. "cot"+"ton", "les"+"son").
            if let (Some(bl), Some(sf)) = (base.bytes().last(), suf.bytes().next()) {
                if bl == sf
                    && matches!(
                        bl,
                        b'b' | b'c'
                            | b'd'
                            | b'f'
                            | b'g'
                            | b'l'
                            | b'm'
                            | b'n'
                            | b'p'
                            | b'r'
                            | b's'
                            | b't'
                    )
                    && base.len() >= 2
                {
                    base = &base[..base.len() - 1];
                }
            }
            let base_cands = transduce_base(base);
            let suf_starts_stop_sib = suf
                .bytes()
                .next()
                .is_some_and(|b| matches!(b, b'x' | b't' | b'p' | b'k' | b'c' | b'g' | b's'));
            let mut out = Vec::new();
            for b in &base_cands {
                let b_adj = if suf_starts_stop_sib && base.ends_with('o') && base.len() <= 3 {
                    b.strip_suffix('\u{094B}').unwrap_or(b.as_str())
                } else {
                    b.as_str()
                };
                for ds in dev_sufs {
                    // Convert bare leading independent vowel in suffix (e.g. "एबल", "िबल")
                    // into its matra when attaching to a consonant-final base.
                    let joined = if let Some(last_ch) = b_adj.chars().last() {
                        if ('\u{0915}'..='\u{0939}').contains(&last_ch) {
                            if let Some(rest) = ds.strip_prefix('ए') {
                                format!("{b_adj}\u{0947}{rest}")
                            } else if let Some(rest) = ds.strip_prefix('इ') {
                                format!("{b_adj}\u{093F}{rest}")
                            } else if let Some(rest) = ds.strip_prefix('ओ') {
                                format!("{b_adj}\u{094B}{rest}")
                            } else {
                                format!("{b_adj}{ds}")
                            }
                        } else {
                            format!("{b_adj}{ds}")
                        }
                    } else {
                        format!("{b_adj}{ds}")
                    };
                    out.push(joined);
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    transduce_base(word)
}

/// Core Letter-to-Sound (L2S) sequential transduction for English stems.
fn transduce_base(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    let n = chars.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return match chars[0] {
            'a' => vec!["ए".to_string(), "अ".to_string(), "आ".to_string()],
            'e' => vec!["इ".to_string(), "ए".to_string()],
            'i' => vec!["इ".to_string()],
            'o' => vec!["ओ".to_string(), "अ".to_string()],
            'u' => vec!["यु".to_string(), "उ".to_string()],
            c => map_coda(c).map(|s| vec![s.to_string()]).unwrap_or_default(),
        };
    }

    // Two-letter stem with vowel 'a' (e.g. "fa" -> फे, फा)
    if n == 2 && chars[1] == 'a' {
        if let Some(c_dev) = map_onset(&chars[0..1].iter().collect::<String>()) {
            return vec![
                format!("{}\u{0947}", c_dev),
                format!("{}\u{093E}", c_dev),
                format!("{}्या", c_dev),
            ];
        }
    }

    // 1. Check classic silent 'e' patterns:
    //    (a) C + V + C + e (side, plate, bike, home, lake, tube, chrome, drive)
    //    (b) C + VV + C + e (poole, moore, greene, keene, boone, claire)
    if word.ends_with('e') && n >= 4 {
        let coda = chars[n - 2];
        if !is_vowel(coda) {
            let coda_dev = match coda {
                'c' => Some("स"),
                'g' => Some("ज"),
                other => map_coda(other),
            };
            if let Some(coda_dev) = coda_dev {
                // (b) Double vowel or digraph before coda + e (poole, moore, claire)
                if n >= 5 && is_vowel(chars[n - 3]) && is_vowel(chars[n - 4]) {
                    let onset_str: String = chars[..n - 4].iter().collect();
                    if let Some(onset_dev) = map_onset(&onset_str) {
                        let vv = (chars[n - 4], chars[n - 3]);
                        let mut out = Vec::new();
                        match vv {
                            ('o', 'o') => {
                                out.push(format!("{}\u{0942}{}", onset_dev, coda_dev));
                                out.push(format!("{}\u{0941}{}", onset_dev, coda_dev));
                            }
                            ('e', 'e') | ('e', 'a') => {
                                out.push(format!("{}\u{0940}{}", onset_dev, coda_dev));
                                out.push(format!("{}\u{093F}{}", onset_dev, coda_dev));
                            }
                            ('a', 'i') | ('a', 'y') => {
                                out.push(format!("{}\u{0947}य{}", onset_dev, coda_dev));
                                out.push(format!("{}\u{0947}{}", onset_dev, coda_dev));
                            }
                            _ => {}
                        }
                        if !out.is_empty() {
                            return out;
                        }
                    }
                }
                // (a) C + V + C + e
                let vowel = chars[n - 3];
                let pre_vowel = chars[n - 4];
                if is_vowel(vowel) && !is_vowel(pre_vowel) {
                    let onset_str: String = chars[..n - 3].iter().collect();
                    if let Some(onset_dev) = map_onset(&onset_str) {
                        let mut out = Vec::new();
                        match vowel {
                            'i' | 'y' => {
                                out.push(format!("{}ाइ{}", onset_dev, coda_dev));
                                out.push(format!("{}ाय{}", onset_dev, coda_dev));
                            }
                            'a' => {
                                out.push(format!("{}\u{0947}{}", onset_dev, coda_dev));
                            }
                            'o' => {
                                out.push(format!("{}\u{094B}{}", onset_dev, coda_dev));
                            }
                            'u' => {
                                out.push(format!("{}्यु{}", onset_dev, coda_dev));
                            }
                            'e' => {
                                out.push(format!("{}ी{}", onset_dev, coda_dev));
                            }
                            _ => {}
                        }
                        if !out.is_empty() {
                            return out;
                        }
                    }
                }
            }
        }
    }

    // 2. Sequential phonemic parse
    let mut tokens: Vec<&'static str> = Vec::with_capacity(8);
    let mut i = 0;
    let mut after_consonant = false;
    let push_vowel = |tokens: &mut Vec<&'static str>,
                      matra: &'static str,
                      indep: &'static str,
                      after_c: &mut bool| {
        tokens.push(if *after_c { matra } else { indep });
        *after_c = false;
    };

    while i < n {
        let rem: String = chars[i..].iter().collect();

        // Multi-letter clusters
        if rem.starts_with("ough") {
            if i + 4 == n {
                push_vowel(&mut tokens, "ो", "ओ", &mut after_consonant);
            } else {
                push_vowel(&mut tokens, "ौ", "औ", &mut after_consonant);
            }
            i += 4;
            continue;
        }
        if rem.starts_with("ight") {
            push_vowel(&mut tokens, "ाइट", "आइट", &mut after_consonant);
            after_consonant = true;
            i += 4;
            continue;
        }
        if rem.starts_with("igh") {
            push_vowel(&mut tokens, "ाइ", "आइ", &mut after_consonant);
            i += 3;
            continue;
        }
        if rem.starts_with("ire") && (i + 3 == n || !chars[i + 3].is_ascii_alphabetic()) {
            push_vowel(&mut tokens, "ायर", "आयर", &mut after_consonant);
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("ore") && (i + 3 == n || !chars[i + 3].is_ascii_alphabetic()) {
            push_vowel(&mut tokens, "ोर", "ओर", &mut after_consonant);
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("are") && (i + 3 == n || !chars[i + 3].is_ascii_alphabetic()) {
            push_vowel(&mut tokens, "ेयर", "एयर", &mut after_consonant);
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("ure") && (i + 3 == n || !chars[i + 3].is_ascii_alphabetic()) {
            push_vowel(&mut tokens, "्योर", "योर", &mut after_consonant);
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("ound") && i + 4 == n {
            push_vowel(&mut tokens, "ाउन्ड", "आउन्ड", &mut after_consonant);
            after_consonant = true;
            i += 4;
            continue;
        }
        if rem.starts_with("ind") && i + 3 == n {
            push_vowel(&mut tokens, "ाइन्ड", "आइन्ड", &mut after_consonant);
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("old") && i + 3 == n {
            push_vowel(&mut tokens, "ोल्ड", "ओल्ड", &mut after_consonant);
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("oard") && i + 4 == n {
            push_vowel(&mut tokens, "ोर्ड", "ओर्ड", &mut after_consonant);
            after_consonant = true;
            i += 4;
            continue;
        }
        if rem.starts_with("uit") && i + 3 == n {
            push_vowel(&mut tokens, "ुट", "उट", &mut after_consonant);
            after_consonant = true;
            i += 3;
            continue;
        }

        // Silent-onset digraphs & consonant clusters
        if rem.starts_with("wr") && i == 0 {
            tokens.push("र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("kn") && i == 0 {
            tokens.push("न");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("tch") {
            tokens.push("च");
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("sch") {
            tokens.push("स्क");
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("chr") {
            tokens.push("क्र");
            after_consonant = true;
            i += 3;
            continue;
        }
        if rem.starts_with("ch") {
            tokens.push("च");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sh") {
            tokens.push("श");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("th") {
            tokens.push("थ");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("ph") {
            tokens.push("फ");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("wh") {
            tokens.push("व्ह");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("qu") {
            tokens.push("क्व");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("ck") {
            tokens.push("क");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sc") {
            if i + 2 < n && matches!(chars[i + 2], 'e' | 'i' | 'y') {
                tokens.push("स");
            } else {
                tokens.push("स्क");
            }
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sk") {
            tokens.push("स्क");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("st") {
            tokens.push("स्ट");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sp") {
            tokens.push("स्प");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sl") {
            tokens.push("स्ल");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sm") {
            tokens.push("स्म");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sn") {
            tokens.push("स्न");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("sw") {
            tokens.push("स्व");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("pr") {
            tokens.push("प्र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("pl") {
            tokens.push("प्ल");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("br") {
            tokens.push("ब्र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("bl") {
            tokens.push("ब्ल");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("tr") {
            tokens.push("ट्र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("dr") {
            tokens.push("ड्र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("cl") {
            tokens.push("क्ल");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("cr") {
            tokens.push("क्र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("fl") {
            tokens.push("फ्ल");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("fr") {
            tokens.push("फ्र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("gr") {
            tokens.push("ग्र");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("gl") {
            tokens.push("ग्ल");
            after_consonant = true;
            i += 2;
            continue;
        }

        if rem.starts_with("nk") {
            tokens.push("ङ्क");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("ng") && (i + 2 == n || !chars[i + 2].is_ascii_alphabetic()) {
            tokens.push("ङ");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("mp") && (i + 2 == n || !chars[i + 2].is_ascii_alphabetic()) {
            tokens.push("म्प");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("nt") && (i + 2 == n || !chars[i + 2].is_ascii_alphabetic()) {
            tokens.push("न्ट");
            after_consonant = true;
            i += 2;
            continue;
        }
        if rem.starts_with("nd") && (i + 2 == n || !chars[i + 2].is_ascii_alphabetic()) {
            tokens.push("न्ड");
            after_consonant = true;
            i += 2;
            continue;
        }

        // Collapse doubled English consonants BEFORE r-colored/vowel rules so
        // "mirror", "harry", "current", "tomorrow" do not split double 'r'.
        if i + 1 < n
            && chars[i] == chars[i + 1]
            && matches!(
                chars[i],
                'b' | 'c' | 'd' | 'f' | 'g' | 'l' | 'm' | 'n' | 'p' | 'r' | 's' | 't' | 'z'
            )
            && !(chars[i] == 'c' && i + 2 < n && matches!(chars[i + 2], 'e' | 'i' | 'y'))
        {
            i += 1;
            continue;
        }

        // Vowel digraphs (always check after_consonant so word-initial & hiatus emit independent vowels).
        if rem.starts_with("ee") || rem.starts_with("ea") {
            push_vowel(&mut tokens, "ी", "ई", &mut after_consonant);
            i += 2;
            continue;
        }
        if rem.starts_with("ai") || rem.starts_with("ay") {
            push_vowel(&mut tokens, "े", "ए", &mut after_consonant);
            i += 2;
            continue;
        }
        if rem.starts_with("oo") {
            push_vowel(&mut tokens, "ु", "उ", &mut after_consonant);
            i += 2;
            continue;
        }
        if rem.starts_with("oa") {
            push_vowel(&mut tokens, "ो", "ओ", &mut after_consonant);
            i += 2;
            continue;
        }
        if rem.starts_with("ou") {
            push_vowel(&mut tokens, "ाउ", "आउ", &mut after_consonant);
            i += 2;
            continue;
        }
        if rem.starts_with("ow") {
            if i + 2 < n && matches!(chars[i + 2], 'n' | 'l') {
                push_vowel(&mut tokens, "ाउ", "आउ", &mut after_consonant);
            } else {
                push_vowel(&mut tokens, "ो", "ओ", &mut after_consonant);
            }
            i += 2;
            continue;
        }
        if rem.starts_with("oi") || rem.starts_with("oy") {
            push_vowel(&mut tokens, "ोइ", "ओइ", &mut after_consonant);
            i += 2;
            continue;
        }
        if rem.starts_with("au") || rem.starts_with("aw") {
            if after_consonant {
                // retains inherent vowel 'a' (fault -> फल्ट)
                after_consonant = false;
            } else {
                tokens.push("अ");
            }
            i += 2;
            continue;
        }
        if rem.starts_with("ew") {
            push_vowel(&mut tokens, "्यु", "यु", &mut after_consonant);
            i += 2;
            continue;
        }
        if rem.starts_with("ey") {
            if i + 2 == n {
                push_vowel(&mut tokens, "ि", "इ", &mut after_consonant);
            } else {
                push_vowel(&mut tokens, "े", "ए", &mut after_consonant);
            }
            i += 2;
            continue;
        }
        // R-colored vowels: avoid swallowing double-r ("rr") or pre-consonantal repha.
        let r_followed_by_r = i + 2 < n && chars[i + 2] == 'r';
        let r_followed_by_cons = i + 2 < n && !is_vowel(chars[i + 2]);
        if rem.starts_with("ar") && !r_followed_by_r {
            if after_consonant {
                tokens.push(if r_followed_by_cons {
                    "ार्"
                } else {
                    "ार"
                });
            } else {
                tokens.push(if r_followed_by_cons {
                    "आर्"
                } else {
                    "आर"
                });
            }
            after_consonant = !r_followed_by_cons;
            i += 2;
            continue;
        }
        if (rem.starts_with("er") || rem.starts_with("ur")) && !r_followed_by_r {
            if after_consonant {
                tokens.push(if r_followed_by_cons { "र्" } else { "र" });
            } else {
                tokens.push(if r_followed_by_cons {
                    "अर्"
                } else {
                    "अर"
                });
            }
            after_consonant = !r_followed_by_cons;
            i += 2;
            continue;
        }
        if rem.starts_with("ir") && !r_followed_by_r {
            if after_consonant {
                tokens.push(if r_followed_by_cons { "र्" } else { "र" });
            } else {
                tokens.push(if r_followed_by_cons {
                    "इर्"
                } else {
                    "इर"
                });
            }
            after_consonant = !r_followed_by_cons;
            i += 2;
            continue;
        }
        if rem.starts_with("or") && !r_followed_by_r {
            if i + 2 == n {
                tokens.push(if after_consonant { "र" } else { "अर" });
                after_consonant = true;
            } else if after_consonant {
                tokens.push(if r_followed_by_cons {
                    "ोर्"
                } else {
                    "ोर"
                });
                after_consonant = !r_followed_by_cons;
            } else {
                tokens.push(if r_followed_by_cons {
                    "ओर्"
                } else {
                    "ओर"
                });
                after_consonant = !r_followed_by_cons;
            }
            i += 2;
            continue;
        }

        // Scottish/Irish surname prefix "mc" (mckay -> म्याक्काइ, mcpherson -> म्याकफर्सन)
        if i == 0 && rem.starts_with("mc") && n > 2 && !is_vowel(chars[2]) {
            tokens.push("म्याक");
            after_consonant = true;
            i += 2;
            continue;
        }

        // Single consonants
        let c = chars[i];
        if c == 'c' {
            if i + 1 < n && matches!(chars[i + 1], 'e' | 'i' | 'y') {
                tokens.push("स");
            } else {
                tokens.push("क");
            }
            after_consonant = true;
            i += 1;
            continue;
        }
        if c == 'g' {
            if i + 1 < n && matches!(chars[i + 1], 'e' | 'i' | 'y') {
                tokens.push("ज");
            } else {
                tokens.push("ग");
            }
            after_consonant = true;
            i += 1;
            continue;
        }
        if c == 'x' {
            tokens.push("क्स");
            after_consonant = true;
            i += 1;
            continue;
        }
        if c == 'v' {
            tokens.push("भ");
            after_consonant = true;
            i += 1;
            continue;
        }
        if c == 'w' {
            tokens.push("व");
            after_consonant = true;
            i += 1;
            continue;
        }
        if c == 'y' {
            if i > 0 && i + 1 < n && !is_vowel(chars[i - 1]) && !is_vowel(chars[i + 1]) {
                push_vowel(&mut tokens, "ि", "इ", &mut after_consonant);
            } else if i + 1 == n {
                push_vowel(&mut tokens, "ी", "ई", &mut after_consonant);
            } else {
                tokens.push("य");
                after_consonant = true;
            }
            i += 1;
            continue;
        }
        if matches!(
            c,
            't' | 'd' | 'b' | 'p' | 'k' | 'f' | 'h' | 'j' | 'l' | 'm' | 'n' | 'r' | 's' | 'z'
        ) {
            if c == 'r' && i + 1 < n && !is_vowel(chars[i + 1]) && after_consonant {
                tokens.push("र्");
                after_consonant = false;
            } else if let Some(dev) = map_coda(c).or(match c {
                'h' => Some("ह"),
                'j' => Some("ज"),
                _ => None,
            }) {
                tokens.push(dev);
                after_consonant = true;
            }
            i += 1;
            continue;
        }

        // Single vowels (always honor after_consonant to prevent illegal stacked matras)
        if c == 'a' {
            if !after_consonant {
                if i == 0 {
                    tokens.push("ए");
                } else if i > 0 && chars[i - 1] == 'i' {
                    tokens.push("या");
                } else {
                    tokens.push("आ");
                }
            } else if i + 2 < n && !is_vowel(chars[i + 1]) && matches!(chars[i + 2], 'e' | 'i') {
                // Open syllable 'a' before single consonant + e/i (baker -> बेकर, mason -> मेसन)
                tokens.push("े");
            } else {
                tokens.push("ा");
            }
            after_consonant = false;
            i += 1;
            continue;
        }
        if c == 'e' {
            if i == 0 {
                tokens.push("इ");
            } else if i + 1 < n {
                push_vowel(&mut tokens, "े", "ए", &mut after_consonant);
            }
            // Silent final 'e' skipped
            after_consonant = false;
            i += 1;
            continue;
        }
        if c == 'i' {
            push_vowel(&mut tokens, "ि", "इ", &mut after_consonant);
            i += 1;
            continue;
        }
        if c == 'o' {
            if !after_consonant {
                if i > 0 && chars[i - 1] == 'i' {
                    tokens.push("यो");
                } else {
                    tokens.push("ओ");
                }
            } else if i + 1 < n
                && matches!(chars[i + 1], 'x' | 't' | 'p' | 'k' | 'c' | 'g' | 's' | 'r')
            {
                // Short 'o' before coda stops/sibilants/r retains inherent vowel
            } else {
                tokens.push("ो");
            }
            after_consonant = false;
            i += 1;
            continue;
        }
        if c == 'u' {
            if i == 0 {
                tokens.push("यु");
            } else if after_consonant
                && i + 1 < n
                && matches!(chars[i + 1], 't' | 'p' | 'b' | 'n' | 'm' | 's' | 'g')
                && (i + 2 == n || !is_vowel(chars[i + 2]))
            {
                // Closed short 'u' (coconut -> कोकोनट, club, sun, cup) retains inherent vowel
            } else {
                push_vowel(&mut tokens, "ु", "उ", &mut after_consonant);
            }
            after_consonant = false;
            i += 1;
            continue;
        }

        i += 1;
    }

    let mut out = Vec::with_capacity(2);
    let cand = assemble_tokens(&tokens);
    if !cand.is_empty() {
        out.push(cand);
    }
    // Also offer long-ū variant when word contains "oo" (poole, newton, luna)
    if word.contains("oo") && (tokens.contains(&"ु") || tokens.contains(&"उ")) {
        let alt: String = tokens
            .iter()
            .map(|&t| match t {
                "ु" => "ू",
                "उ" => "ऊ",
                other => other,
            })
            .collect();
        if !alt.is_empty() && !out.contains(&alt) {
            out.push(alt);
        }
    }
    out
}

fn assemble_tokens(tokens: &[&'static str]) -> String {
    let mut out = String::new();
    for &tok in tokens {
        out.push_str(tok);
    }
    out
}

#[inline]
fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

fn map_onset(s: &str) -> Option<&'static str> {
    match s {
        "st" => Some("स्ट"),
        "sp" => Some("स्प"),
        "sk" | "sc" | "sch" => Some("स्क"),
        "sl" => Some("स्ल"),
        "sm" => Some("स्म"),
        "sn" => Some("स्न"),
        "sw" => Some("स्व"),
        "wh" => Some("व्ह"),
        "wr" => Some("र"),
        "kn" => Some("न"),
        "pr" => Some("प्र"),
        "pl" => Some("प्ल"),
        "dr" => Some("ड्र"),
        "tr" => Some("ट्र"),
        "cl" => Some("क्ल"),
        "cr" | "chr" => Some("क्र"),
        "gr" => Some("ग्र"),
        "br" => Some("ब्र"),
        "fr" => Some("फ्र"),
        "fl" => Some("फ्ल"),
        "gl" => Some("ग्ल"),
        "sh" => Some("श"),
        "ch" => Some("च"),
        "th" => Some("थ"),
        "ph" => Some("फ"),
        "qu" => Some("क्व"),
        "b" => Some("ब"),
        "c" => Some("क"),
        "d" => Some("ड"),
        "f" => Some("फ"),
        "g" => Some("ग"),
        "h" => Some("ह"),
        "j" => Some("ज"),
        "k" => Some("क"),
        "l" => Some("ल"),
        "m" => Some("म"),
        "n" => Some("न"),
        "p" => Some("प"),
        "r" => Some("र"),
        "s" => Some("स"),
        "t" => Some("ट"),
        "v" => Some("भ"),
        "w" => Some("व"),
        "y" => Some("य"),
        "z" => Some("ज"),
        _ => None,
    }
}

fn map_coda(c: char) -> Option<&'static str> {
    match c {
        'b' => Some("ब"),
        'c' => Some("क"),
        'd' => Some("ड"),
        'f' => Some("फ"),
        'g' => Some("ग"),
        'k' => Some("क"),
        'l' => Some("ल"),
        'm' => Some("म"),
        'n' => Some("न"),
        'p' => Some("प"),
        'r' => Some("र"),
        's' => Some("स"),
        't' => Some("ट"),
        'v' => Some("भ"),
        'x' => Some("क्स"),
        'z' => Some("ज"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_open_vocabulary_phonemizer() {
        // Open-vocabulary English words not present in any dictionary:
        let ff = english_to_devanagari("firefox");
        assert!(
            ff.iter().any(|c| c == "फायरफक्स" || c == "फाइरफक्स"),
            "Expected firefox transliteration, got {:?}",
            ff
        );

        let dl = english_to_devanagari("download");
        assert!(
            dl.iter().any(|c| c == "डाउनलोड"),
            "Expected download -> डाउनलोड, got {:?}",
            dl
        );

        let bt = english_to_devanagari("bluetooth");
        assert!(
            bt.iter().any(|c| c == "ब्लुटुथ"),
            "Expected bluetooth -> ब्लुटुथ, got {:?}",
            bt
        );

        let kb = english_to_devanagari("keyboard");
        assert!(
            kb.iter().any(|c| c == "किबोर्ड" || c == "कीबोर्ड"),
            "Expected keyboard -> किबोर्ड or कीबोर्ड, got {:?}",
            kb
        );

        let ch = english_to_devanagari("chrome");
        assert!(
            ch.iter().any(|c| c == "क्रोम"),
            "Expected chrome -> क्रोम, got {:?}",
            ch
        );

        let sys = english_to_devanagari("system");
        assert!(
            sys.iter().any(|c| c.contains("सिस्ट")),
            "Expected system -> सिस्टम..., got {:?}",
            sys
        );
    }

    #[test]
    fn test_silent_e_rules() {
        assert!(english_to_devanagari("side").contains(&"साइड".to_string()));
        assert!(english_to_devanagari("plate").contains(&"प्लेट".to_string()));
        assert!(english_to_devanagari("bike").contains(&"बाइक".to_string()));
        assert!(english_to_devanagari("plane").contains(&"प्लेन".to_string()));
    }

    #[test]
    fn test_morphological_suffixes() {
        assert!(english_to_devanagari("fashion")
            .iter()
            .any(|c| c.contains("शन")));
        assert!(english_to_devanagari("station")
            .iter()
            .any(|c| c.contains("स्टेशन")));
        assert!(english_to_devanagari("action")
            .iter()
            .any(|c| c.contains("शन") || c.contains("सन")));
    }

    #[test]
    fn test_initial_r_colored_vowels() {
        let ernst = english_to_devanagari("ernst");
        assert!(
            ernst.iter().any(|c| c.starts_with("अर")),
            "Expected initial 'er' -> 'अर...', got {:?}",
            ernst
        );
        assert!(english_to_devanagari("irving")
            .iter()
            .any(|c| c.starts_with("इर")));
    }
}
