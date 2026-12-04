//! Supertonic 3 text preparation, chunking and latent plumbing.
//!
//! Everything here is pure — no weights, no ONNX Runtime — so it is
//! unit-tested without a model. Ported from the MIT-licensed Supertonic
//! reference port (`supertone-oss-archive/supertonic`,
//! `rust/src/helper.rs`), with two deliberate changes:
//!
//! - chunk limits count **characters**, not bytes: German umlauts and the
//!   NFKD combining marks the model wants are multi-byte, so a byte limit
//!   would silently cut German text to half the length it cuts English;
//! - splitting never emits a chunk over the limit (the reference leaves an
//!   over-long word as an over-long chunk, which the text encoder accepts
//!   but the duration predictor then times badly).
//!
//! The text prep itself is the reference pipeline, unchanged: NFKD, strip
//! emoji, normalise dashes/quotes/brackets, collapse whitespace, append a
//! period when there is no terminal punctuation, wrap in `<lang>…</lang>`.
//! NFKD is not an accident of the port — the unicode indexer has entries
//! for the decomposed (combining) forms, and the vendored audio samples
//! were generated with it.

use super::SUPERTONIC3_LANGS;
use crate::error::Result;
use anyhow::anyhow;
use ndarray::Array3;
use rand::Rng;
use rand_distr::{Distribution, Normal};
use regex::Regex;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

/// Sentence-ending punctuation the duration predictor was trained on,
/// followed by an optional closing quote/bracket.
static PATTERNS: LazyLock<Patterns> = LazyLock::new(|| Patterns {
    emoji: Regex::new(concat!(
        r"[\x{1F600}-\x{1F64F}\x{1F300}-\x{1F5FF}\x{1F680}-\x{1F6FF}",
        r"\x{1F700}-\x{1F77F}\x{1F780}-\x{1F7FF}\x{1F800}-\x{1F8FF}",
        r"\x{1F900}-\x{1F9FF}\x{1FA00}-\x{1FA6F}\x{1FA70}-\x{1FAFF}",
        r"\x{2600}-\x{26FF}\x{2700}-\x{27BF}\x{1F1E6}-\x{1F1FF}]+"
    ))
    .expect("emoji range"),
    space_before_punct: Regex::new(r" ([,.!?;:'])").expect("punctuation spacing"),
    whitespace: Regex::new(r"\s+").expect("whitespace"),
    paragraph: Regex::new(r"\n\s*\n").expect("paragraph break"),
    terminal: Regex::new(r#"[.!?;:,'"“”‘’)\]…。」』】〉》›»]$"#).expect("terminal punctuation"),
});

struct Patterns {
    emoji: Regex,
    space_before_punct: Regex,
    whitespace: Regex,
    paragraph: Regex,
    terminal: Regex,
}

/// Word abbreviations that end in a period but not a sentence.
const ABBREVIATIONS: &[&str] = &[
    "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Sr.", "Jr.", "St.", "Ave.", "Rd.", "Blvd.", "Dept.",
    "Inc.", "Ltd.", "Co.", "Corp.", "etc.", "vs.", "i.e.", "e.g.", "Ph.D.",
];

/// Fail loudly on an unknown language code, listing what the model speaks.
pub(crate) fn validate_lang(lang: &str) -> Result<()> {
    if SUPERTONIC3_LANGS.contains(&lang) {
        return Ok(());
    }
    Err(anyhow!(
        "unknown language '{lang}' — Supertonic 3 speaks {:?}",
        SUPERTONIC3_LANGS
    ))
}

/// Normalise text and wrap it in the model's language tag.
///
/// Mirrors the reference port step for step, and is the only place the
/// language tag enters the model: the tag is not a separate input.
pub fn preprocess_text(text: &str, lang: &str) -> Result<String> {
    validate_lang(lang)?;

    let mut text: String = text.nfkd().collect();
    text = PATTERNS.emoji.replace_all(&text, "").to_string();

    // Dashes, quotes, brackets and symbols the acoustic model was not
    // trained on (the indexer maps them to -1 otherwise).
    const REPLACEMENTS: &[(&str, &str)] = &[
        ("–", "-"),  // en dash
        ("‑", "-"),  // non-breaking hyphen
        ("—", "-"),  // em dash
        ("_", " "),  // underscore
        ("\u{201C}", "\""),
        ("\u{201D}", "\""),
        ("\u{2018}", "'"),
        ("\u{2019}", "'"),
        ("´", "'"),
        ("`", "'"),
        ("[", " "),
        ("]", " "),
        ("|", " "),
        ("/", " "),
        ("#", " "),
        ("→", " "),
        ("←", " "),
    ];
    for (from, to) in REPLACEMENTS {
        text = text.replace(from, to);
    }
    for symbol in ["♥", "☆", "♡", "©", "\\"] {
        text = text.replace(symbol, "");
    }
    for (from, to) in [
        ("@", " at "),
        ("e.g.,", "for example, "),
        ("i.e.,", "that is, "),
    ] {
        text = text.replace(from, to);
    }

    text = PATTERNS.space_before_punct.replace_all(&text, "$1").to_string();
    for (doubled, single) in [("\"\"", "\""), ("''", "'"), ("``", "`")] {
        while text.contains(doubled) {
            text = text.replace(doubled, single);
        }
    }
    text = PATTERNS.whitespace.replace_all(&text, " ").to_string();
    text = text.trim().to_string();

    if !text.is_empty() && !PATTERNS.terminal.is_match(&text) {
        text.push('.');
    }
    Ok(format!("<{lang}>{text}</{lang}>"))
}

/// Split text into model-sized chunks, counting characters.
///
/// Paragraphs first, then sentences (abbreviation-aware), then commas,
/// then words. Empty or whitespace-only input yields no chunks; a chunk is
/// never longer than `max_chars` characters, so `chunk_text(t, 0)` is empty
/// rather than unbounded.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }

    let mut chunks: Vec<String> = Vec::new();
    for para in PATTERNS.paragraph.split(text) {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        if char_len(para) <= max_chars {
            chunks.push(para.to_string());
            continue;
        }
        let mut current = String::new();
        for sentence in split_sentences(para) {
            let sentence = sentence.trim();
            if sentence.is_empty() {
                continue;
            }
            if char_len(sentence) > max_chars {
                flush(&mut chunks, &mut current);
                split_oversized(sentence, max_chars, &mut chunks);
                continue;
            }
            if !current.is_empty() && char_len(&current) + 1 + char_len(sentence) > max_chars {
                flush(&mut chunks, &mut current);
            }
            append(&mut current, sentence);
        }
        flush(&mut chunks, &mut current);
    }
    chunks
}

/// Codepoints → indexer ids. Out-of-range codepoints (emoji beyond the
/// BMP, unassigned ranges) map to -1, the model's "ignore" id.
pub(crate) fn text_ids(text: &str, indexer: &[i64]) -> Vec<i64> {
    text.chars()
        .map(|c| {
            let cp = c as usize;
            if cp < indexer.len() {
                indexer[cp]
            } else {
                -1
            }
        })
        .collect()
}

/// `[B, 1, max_len]` float mask of ones up to each length.
pub(crate) fn length_to_mask(lengths: &[usize], max_len: Option<usize>) -> Array3<f32> {
    let max_len = max_len.unwrap_or_else(|| lengths.iter().copied().max().unwrap_or(0));
    let mut mask = Array3::<f32>::zeros((lengths.len(), 1, max_len));
    for (b, &len) in lengths.iter().enumerate() {
        for t in 0..len.min(max_len) {
            mask[[b, 0, t]] = 1.0;
        }
    }
    mask
}

/// Sample the initial noisy latent (standard normal, then masked) plus the
/// mask itself. The latent frame count is `ceil(wav_len / (base_chunk *
/// compress))`, the same arithmetic the vocoder undoes.
pub(crate) fn sample_noisy_latent<R: Rng + ?Sized>(
    duration: &[f32],
    sample_rate: u32,
    base_chunk_size: usize,
    chunk_compress: usize,
    latent_dim: usize,
    rng: &mut R,
) -> (Array3<f32>, Array3<f32>) {
    let max_dur = duration.iter().copied().fold(0.0f32, f32::max);
    let wav_lengths: Vec<usize> = duration
        .iter()
        .map(|&d| (d * sample_rate as f32) as usize)
        .collect();
    let chunk_size = base_chunk_size * chunk_compress;
    let latent_len = ((max_dur * sample_rate as f32) as usize).div_ceil(chunk_size);
    let latent_dim_val = latent_dim * chunk_compress;

    let normal = Normal::new(0.0f32, 1.0).expect("unit normal");
    let mut noisy = Array3::<f32>::zeros((duration.len(), latent_dim_val, latent_len));
    for b in 0..duration.len() {
        for d in 0..latent_dim_val {
            for t in 0..latent_len {
                noisy[[b, d, t]] = normal.sample(rng);
            }
        }
    }

    let latent_lengths: Vec<usize> = wav_lengths
        .iter()
        .map(|&len| len.div_ceil(chunk_size))
        .collect();
    let mask = length_to_mask(&latent_lengths, Some(latent_len));
    for b in 0..duration.len() {
        for d in 0..latent_dim_val {
            for t in 0..latent_len {
                noisy[[b, d, t]] *= mask[[b, 0, t]];
            }
        }
    }
    (noisy, mask)
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn append(current: &mut String, piece: &str) {
    if !current.is_empty() {
        current.push(' ');
    }
    current.push_str(piece);
}

fn flush(out: &mut Vec<String>, current: &mut String) {
    let done = current.trim().to_string();
    if !done.is_empty() {
        out.push(done);
    }
    current.clear();
}

/// Split on sentence boundaries, keeping trailing whitespace out of the
/// result. A boundary is `.!?` followed by whitespace (or end of text) and
/// not preceded by a known abbreviation or a single initial.
fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !matches!(c, '.' | '!' | '?') {
            continue;
        }
        let mut end = i + c.len_utf8();
        let mut spaced = false;
        while let Some(&(k, next)) = chars.peek() {
            if !next.is_whitespace() {
                break;
            }
            spaced = true;
            end = k + next.len_utf8();
            chars.next();
        }
        let at_end = chars.peek().is_none();
        if !(spaced || at_end) || is_abbreviation(&text[start..=i]) {
            continue;
        }
        let sentence = text[start..end].trim();
        if !sentence.is_empty() {
            out.push(sentence.to_string());
        }
        start = end;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    if out.is_empty() {
        out.push(text.trim().to_string());
    }
    out
}

fn is_abbreviation(head: &str) -> bool {
    let word = head.rsplit(char::is_whitespace).next().unwrap_or(head);
    ABBREVIATIONS.contains(&word) || is_initial(word)
}

/// `z.`, `B.`, `F.` — a lone capital and its period, the German/English
/// convention for initials, never a sentence end.
fn is_initial(word: &str) -> bool {
    let mut it = word.chars();
    matches!(
        (it.next(), it.next(), it.next()),
        (Some(c), Some('.'), None) if c.is_uppercase()
    )
}

/// A sentence over the limit: pack comma-delimited clauses, and pack words
/// inside a clause that is still too long.
fn split_oversized(sentence: &str, max_chars: usize, out: &mut Vec<String>) {
    let mut current = String::new();
    for clause in comma_clauses(sentence) {
        if char_len(&clause) > max_chars {
            flush(out, &mut current);
            pack_words(&clause, max_chars, out);
            continue;
        }
        if !current.is_empty() && char_len(&current) + 1 + char_len(&clause) > max_chars {
            flush(out, &mut current);
        }
        append(&mut current, &clause);
    }
    flush(out, &mut current);
}

/// Split after each comma, keeping the comma on the clause it belongs to.
fn comma_clauses(sentence: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in sentence.chars() {
        current.push(c);
        if c == ',' {
            let clause = current.trim();
            if !clause.is_empty() {
                out.push(clause.to_string());
            }
            current.clear();
        }
    }
    let clause = current.trim();
    if !clause.is_empty() {
        out.push(clause.to_string());
    }
    out
}

fn pack_words(text: &str, max_chars: usize, out: &mut Vec<String>) {
    let mut current = String::new();
    for word in text.split_whitespace() {
        if char_len(word) > max_chars {
            flush(out, &mut current);
            let mut piece = String::new();
            for c in word.chars() {
                if char_len(&piece) == max_chars {
                    out.push(std::mem::take(&mut piece));
                }
                piece.push(c);
            }
            if !piece.is_empty() {
                out.push(piece);
            }
            continue;
        }
        if !current.is_empty() && char_len(&current) + 1 + char_len(word) > max_chars {
            flush(out, &mut current);
        }
        append(&mut current, word);
    }
    flush(out, &mut current);
    if out.is_empty() && !text.trim().is_empty() {
        out.push(text.trim().to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    // ---- preprocess_text --------------------------------------------------

    #[test]
    fn preprocess_wraps_in_language_tag_and_keeps_terminal_punctuation() {
        assert_eq!(
            preprocess_text("Guten Morgen!", "de").unwrap(),
            "<de>Guten Morgen!</de>"
        );
        assert_eq!(
            preprocess_text("Good morning", "en").unwrap(),
            "<en>Good morning.</en>"
        );
    }

    #[test]
    fn preprocess_normalises_dashes_quotes_brackets_and_symbols() {
        let out = preprocess_text("Er sagte – “Hallo” [leise] / #1 @ home.", "de").unwrap();
        // One exact expectation covers the whole replacement table: dash →
        // hyphen, curly quotes → ASCII, brackets/slash/hash → spaces,
        // "@" → " at ", and the spaces those leave behind get collapsed.
        assert_eq!(out, "<de>Er sagte - \"Hallo\" leise 1 at home.</de>");
    }

    #[test]
    fn preprocess_collapses_whitespace_and_strips_emoji() {
        let out = preprocess_text("Hallo \n\n   Welt 😀 FERTIG", "de").unwrap();
        assert_eq!(out, "<de>Hallo Welt FERTIG.</de>");
    }

    #[test]
    fn preprocess_keeps_umlauts_as_decomposed_marks() {
        // NFKD turns "ü" into "u" + combining diaeresis: two codepoints,
        // both of which the indexer knows.
        let out = preprocess_text("Grüße", "de").unwrap();
        let inner = out.trim_start_matches("<de>").trim_end_matches("</de>");
        assert!(inner.contains("u\u{0308}"), "{out}");
        // G r u ◌̈ ß e + the appended period.
        assert_eq!(inner.chars().count(), 7, "{out}");
    }

    #[test]
    fn preprocess_empty_text_is_only_the_tag_pair() {
        assert_eq!(preprocess_text("   ", "en").unwrap(), "<en></en>");
    }

    #[test]
    fn preprocess_rejects_unknown_language_and_lists_valid_codes() {
        let err = preprocess_text("hello", "xx").unwrap_err().to_string();
        assert!(err.contains("unknown language 'xx'"), "{err}");
        assert!(err.contains("\"de\""), "{err}");
        assert!(err.contains("\"na\""), "{err}");
    }

    // ---- chunk_text -------------------------------------------------------

    #[test]
    fn chunk_short_text_is_one_chunk() {
        assert_eq!(
            chunk_text("Der Hund läuft.", 300),
            vec!["Der Hund läuft.".to_string()]
        );
    }

    #[test]
    fn chunk_empty_text_is_no_chunks() {
        assert!(chunk_text("", 300).is_empty());
        assert!(chunk_text("  \n\n ", 300).is_empty());
        assert!(chunk_text("anything", 0).is_empty());
    }

    #[test]
    fn chunk_splits_paragraphs_before_sentences() {
        let text = "Erster Absatz.\n\nZweiter Absatz.";
        assert_eq!(
            chunk_text(text, 300),
            vec!["Erster Absatz.".to_string(), "Zweiter Absatz.".to_string()]
        );
    }

    #[test]
    fn chunk_packs_sentences_up_to_the_limit() {
        let text = "Eins. Zwei. Drei. Vier.";
        assert_eq!(chunk_text(text, 12), vec!["Eins. Zwei.".to_string(), "Drei. Vier.".to_string()]);
    }

    #[test]
    fn chunk_does_not_split_at_abbreviations() {
        // 53 chars, limit 40: the two real sentences must land in two
        // chunks. Splitting at "Dr." or at the initial "B." would make
        // three.
        let text = "Prof. Dr. Müller kam um z. B. zehn. Er ging wieder.";
        let chunks = chunk_text(text, 40);
        assert_eq!(chunks.len(), 2, "{chunks:?}");
        assert_eq!(chunks[0], "Prof. Dr. Müller kam um z. B. zehn.");
        assert_eq!(chunks[1], "Er ging wieder.");
    }

    #[test]
    fn chunk_counts_characters_not_bytes_for_german() {
        // 300 umlauts = 600 bytes, 300 chars: exactly at the limit.
        let text = "ä".repeat(300);
        assert_eq!(chunk_text(&text, 300).len(), 1);
        // 301 chars splits even though it is still well under 300 "letters"
        // by any other measure.
        assert!(chunk_text(&"ä".repeat(301), 300).len() > 1);
    }

    #[test]
    fn chunk_never_exceeds_the_limit() {
        let text = "Ein sehr langer Satz, der immer weiter läuft und läuft, ohne Punkt, \
                    dafür aber mit vielen Wörtern und noch mehr Wörtern und einem \
                    übermäßiglangenwortohneleerzeichenundohneendeundohnekomma."
            .to_string();
        for max in [20, 40, 60, 120] {
            for chunk in chunk_text(&text, max) {
                assert!(
                    chunk.chars().count() <= max,
                    "max={max}: {chunk:?} has {}",
                    chunk.chars().count()
                );
            }
            assert!(!chunk_text(&text, max).is_empty(), "max={max}");
        }
    }

    #[test]
    fn chunk_splits_on_commas_before_words() {
        let text = "Wir gehen heute in den Park, dann essen wir etwas, und danach schlafen wir.";
        let chunks = chunk_text(text, 40);
        assert!(chunks.len() > 1, "{chunks:?}");
        for chunk in &chunks {
            assert!(chunk.chars().count() <= 40, "{chunk:?}");
        }
        // Comma retention: the clause boundary keeps its punctuation.
        assert!(chunks.iter().any(|c| c.contains(',')), "{chunks:?}");
    }

    #[test]
    fn chunk_long_english_sentence_splits_without_losing_words() {
        let text = "This morning I took a walk in the park, and the sound of the birds \
                    and the breeze was so pleasant that I stopped for a long time just \
                    to listen, and then I went home.";
        let chunks = chunk_text(text, 60);
        assert!(chunks.len() > 1, "{chunks:?}");
        let rejoined: String = chunks.join(" ");
        for word in text.split_whitespace() {
            assert!(rejoined.contains(word.trim_end_matches(',')), "lost {word:?}");
        }
    }

    // ---- ids / masks / latents -------------------------------------------

    #[test]
    fn text_ids_map_codepoints_and_sentinel_out_of_range() {
        // The indexer is addressed by codepoint, like the reference port.
        let mut indexer = vec![-1i64; 200];
        indexer[97] = 10; // 'a'
        indexer[98] = 11; // 'b'
        indexer[32] = 7; // ' '
        assert_eq!(text_ids("ab", &indexer), vec![10, 11]);
        assert_eq!(text_ids("a b", &indexer), vec![10, 7, 11]);
        // Unmapped codepoints inside the table keep its -1 …
        assert_eq!(text_ids("a\u{3}", &indexer), vec![10, -1]);
        // … and codepoints past the table map to -1 too.
        assert_eq!(text_ids("\u{1F600}", &indexer), vec![-1]);
    }

    #[test]
    fn length_to_mask_pads_to_the_longest() {
        let mask = length_to_mask(&[3, 1], None);
        assert_eq!(mask.shape(), &[2, 1, 3]);
        assert_eq!(mask[[0, 0, 0]], 1.0);
        assert_eq!(mask[[0, 0, 2]], 1.0);
        assert_eq!(mask[[1, 0, 0]], 1.0);
        assert_eq!(mask[[1, 0, 1]], 0.0);
        assert_eq!(mask[[1, 0, 2]], 0.0);
    }

    #[test]
    fn noisy_latent_shape_follows_the_vocoder_arithmetic() {
        // 1 s at 44100 Hz, 512 * 6 = 3072 samples per latent frame → 15.
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (latent, mask) = sample_noisy_latent(&[1.0], 44100, 512, 6, 24, &mut rng);
        assert_eq!(latent.shape(), &[1, 144, 15]);
        assert_eq!(mask.shape(), &[1, 1, 15]);
        assert!(mask.iter().all(|&m| m == 1.0));
        assert!(latent.iter().all(|v| v.is_finite()));
        assert!(latent.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn noisy_latent_mask_zeroes_padding_frames() {
        // 0.1 s = 4410 samples → 2 latent frames; 0.01 s → 1 frame.
        // Batched, the longest wins and the short row is masked off.
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let (latent, mask) = sample_noisy_latent(&[0.1, 0.01], 44100, 512, 6, 24, &mut rng);
        assert_eq!(latent.shape(), &[2, 144, 2]);
        assert_eq!(mask[[1, 0, 1]], 0.0);
        for d in 0..144 {
            assert_eq!(latent[[1, d, 1]], 0.0);
        }
    }

    #[test]
    fn noisy_latent_is_reproducible_from_a_seed() {
        let mut a = rand::rngs::StdRng::seed_from_u64(42);
        let mut b = rand::rngs::StdRng::seed_from_u64(42);
        let (x, _) = sample_noisy_latent(&[0.5], 44100, 512, 6, 24, &mut a);
        let (y, _) = sample_noisy_latent(&[0.5], 44100, 512, 6, 24, &mut b);
        assert_eq!(x, y);
    }
}
