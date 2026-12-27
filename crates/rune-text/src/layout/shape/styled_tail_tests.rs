//! Streamed styled paragraphs must lay out exactly as the same text laid out once, and must do so
//! by continuing the last layout rather than starting over.

use std::rc::Rc;

use rune_core::tok::TextStyle;

use super::super::incremental::tests::assert_layout_0ulp;
use crate::{Alignment, BrokenParagraph, FontConfig, Keep, Span, TextInput, TextSystem};

const WORDS: &[&str] = &[
    "the", "quick", "session", "AV", "To", "office", "affine", "fjord", "(see", "note)", "well-known",
    "3.14", "don’t", "“quoted”", "wait—what", "a/b/c", "https://example.com/a-b?c=d", "e.g.", "x", "!=",
    "->", "Ta,", "1,000", "supercalifragilisticexpialidocious",
];

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn fonts() -> TextSystem {
    TextSystem::with_config(FontConfig::new().system_fonts(false))
}

fn style(size: f32) -> TextStyle {
    TextStyle::new(size, 440.0).lh(size * 1.5)
}

fn lay(ts: &mut TextSystem, text: &str, spans: &[Span], st: TextStyle, scale: f32, width: Option<f32>, anywhere: bool) -> Rc<BrokenParagraph> {
    let spec = TextInput { wrap_anywhere: anywhere, ..TextInput::plain(text, spans, st) };
    ts.layout_input(&spec, scale, width, Alignment::Start, Keep::Cached)
}

/// The tables the shared comparison leaves out: which span and style every cluster belongs to.
fn assert_same_styles(label: &str, a: &BrokenParagraph, b: &BrokenParagraph) {
    let (a, b) = (&a.shaped, &b.shaped);
    assert_eq!(a.text_len, b.text_len, "{label}: text_len");
    assert_eq!(a.span_metrics, b.span_metrics, "{label}: span_metrics");
    assert_eq!(a.span_flags, b.span_flags, "{label}: span_flags");
    for s in 0..a.span_metrics.len() as u32 {
        assert_eq!(a.caller_span_id(s), b.caller_span_id(s), "{label}: caller span of style {s}");
    }
    for (ri, (x, y)) in a.runs.iter().zip(&b.runs).enumerate() {
        assert_eq!(
            (x.byte_range(), x.cluster_range(), x.glyph_start, x.glyph_end, x.span_id, x.flags, x.synth_bold),
            (y.byte_range(), y.cluster_range(), y.glyph_start, y.glyph_end, y.span_id, y.flags, y.synth_bold),
            "{label}: run {ri}",
        );
        let (f, g) = (&a.faces[x.face_id as usize], &b.faces[y.face_id as usize]);
        assert_eq!((f.blob.id(), f.index), (g.blob.id(), g.index), "{label}: run {ri} face");
        assert_eq!(a.font_metrics[x.metrics_index as usize], b.font_metrics[y.metrics_index as usize], "{label}: run {ri} metrics");
        assert_eq!(a.run_coords(ri), b.run_coords(ri), "{label}: run {ri} coords");
        for c in x.cluster_range() {
            assert_eq!(a.cluster_style_index(ri, c), b.cluster_style_index(ri, c), "{label}: cluster {c} style");
        }
    }
}

fn push_word(text: &mut String, spans: &mut Vec<Span>, rng: &mut Rng) {
    if rng.below(12) == 0 {
        // Markdown's inline code: isolated smaller monospace between small spaces.
        text.push('\u{2066}');
        for (piece, size, mono) in [
            ("\u{202f}\u{202f}\u{2066}", 9.6, false), ("let x = f(1)", 12.6, true), ("\u{2069}\u{202f}\u{202f}", 9.6, false),
        ] {
            let at = text.len();
            text.push_str(piece);
            spans.push(Span { mono, size: Some(size), ..Span::new(at, text.len()) });
        }
        text.push_str("\u{2069} ");
        return;
    }
    let start = text.len();
    text.push_str(WORDS[rng.below(WORDS.len())]);
    let span = Span::new(start, text.len());
    match rng.below(9) {
        0 => spans.push(span.mono()),
        1 => spans.push(span.weight(670.0)),
        2 => spans.push(span.italic()),
        3 => spans.push(Span { underline: Some(rune_core::Color::WHITE), ..span }),
        _ => {}
    }
    text.push(' ');
}

#[test]
fn streamed_styled_text_matches_a_whole_layout_exactly() {
    let mut hits = 0;
    for case in 0..24u64 {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (case * 0x1234_5677 + 1));
        let (scale, width) = ([1.0, 1.5, 2.0, 2.75][case as usize % 4], [Some(300.0), Some(904.7539), None][case as usize % 3]);
        let (st, anywhere) = (style([13.0, 15.0, 16.0][rng.below(3)]), case % 2 == 0);
        let (mut ts, mut text, mut spans) = (fonts(), String::new(), Vec::new());
        while text.len() < 1200 {
            push_word(&mut text, &mut spans, &mut rng);
        }
        for step in 0..30 {
            match rng.below(8) {
                // Markdown takes back an unfinished marker and restyles the last words.
                0 => {
                    let cut = text.floor_char_boundary(text.len() - 1 - rng.below(40));
                    text.truncate(cut);
                    spans.retain(|s| (s.start as usize) < cut);
                    if let Some(s) = spans.last_mut() { s.end = s.end.min(cut as u32); }
                }
                1 => if let Some(s) = spans.last_mut() { s.mono = !s.mono; },
                _ => for _ in 0..1 + rng.below(40) { push_word(&mut text, &mut spans, &mut rng); },
            }
            let label = format!("case {case} step {step} len {}", text.len());
            let grown = lay(&mut ts, &text, &spans, st, scale, width, anywhere);
            let whole = lay(&mut fonts(), &text, &spans, st, scale, width, anywhere);
            assert_same_styles(&label, &grown, &whole);
            assert_layout_0ulp(&label, &grown, &whole, &text, st.size * scale);
        }
        hits += ts.styled_tail.hits;
    }
    assert!(hits > 24 * 30 / 2, "only {hits} of {} layouts continued the last one", 24 * 30);
}

#[test]
fn a_change_that_is_not_local_is_laid_out_whole() {
    let mut rng = Rng(7);
    let (mut text, mut spans) = (String::new(), Vec::new());
    while text.len() < 3000 { push_word(&mut text, &mut spans, &mut rng); }
    let st = style(15.0);
    for (what, next) in [
        ("right-to-left", format!("{text}שלום עולם")), ("CJK", format!("{text}日本語の文章")), ("newline", format!("{text}\nnext")),
        ("early edit", format!("zz{text}")),
    ] {
        let mut ts = fonts();
        let moved: Vec<Span> = spans.iter().map(|s| {
            let by = if what == "early edit" { 2 } else { 0 };
            Span { start: s.start + by, end: s.end + by, ..*s }
        }).collect();
        lay(&mut ts, &text, &spans, st, 2.0, Some(600.0), true);
        let grown = lay(&mut ts, &next, &moved, st, 2.0, Some(600.0), true);
        let whole = lay(&mut fonts(), &next, &moved, st, 2.0, Some(600.0), true);
        assert_eq!(ts.styled_tail.hits, 0, "{what}");
        assert_layout_0ulp(what, &grown, &whole, &next, 30.0);
    }
}

#[test]
fn secret_short_and_plain_text_is_not_remembered() {
    let mut rng = Rng(11);
    let (mut text, mut spans) = (String::new(), Vec::new());
    while text.len() < 2000 { push_word(&mut text, &mut spans, &mut rng); }
    let (st, mut ts) = (style(15.0), fonts());
    lay(&mut ts, &text[..text.floor_char_boundary(900)], &spans[..2], st, 1.0, Some(400.0), false);
    lay(&mut ts, &text, &[], st, 1.0, Some(400.0), false);
    ts.layout_input(&TextInput { redacted: true, ..TextInput::plain(&text, &spans, st) }, 1.0, Some(400.0), Alignment::Start, Keep::Cached);
    ts.layout_input(&TextInput::plain(&text, &spans, st), 1.0, Some(400.0), Alignment::Start, Keep::Secret);
    assert_eq!(ts.styled_tail.held(), 0);
}
