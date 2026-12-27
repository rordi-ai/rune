//! Continues a long styled paragraph from its last layout when text is added at the end (a streamed
//! reply with bold and code words): only the last few styled words and what follows are shaped, by
//! the ordinary cold path, then joined to the kept prefix at a style boundary.
//!
//! Shaping never crosses a style boundary, so the join needs no contextual-font proof. The tail
//! starts one boundary earlier than the join, giving line breaking its context, and the overlap is
//! compared cluster by cluster. Anything unusual falls back to laying the whole paragraph out.

#![forbid(unsafe_code)]

use std::rc::Rc;

use rune_core::tok::Family;
use rune_core::zeroize::Zeroizing;

use crate::engine::breaker::splice::{IncrementalBreakDiff, rebreak_incremental_from, scan_broken_top2};
use crate::engine::incremental::{TailJoin, run_starting_at, splice_tail};
use crate::engine::shaped::ShapedParagraph;
use crate::engine::{Alignment, BaseDirection, BrokenParagraph};
use crate::layout::cache::CacheLease;
use crate::layout::id::LayoutId;
use crate::paragraphs::{Top2Width, common_start};
use crate::{CodeBlockLayout, Keep, Span, TextInput, TextSystem};

use super::incremental::{IncrementalConfigKey, build_incremental_break_params};
use super::{line_break, prepare};

/// Below this a whole layout is about as cheap as a join.
const MIN_BYTES: usize = 1024;
const MAX_BYTES: usize = 256 * 1024;
const SLOTS: usize = 2;
/// Bytes before the first change that may still change: its word, and a break that depends on it.
const EDIT_PAD: usize = 32;
/// The join sits at least this far before `EDIT_PAD`, so the overlap is never empty.
const AGREE_BYTES: usize = 16;
/// Text the tail holds before the join, for line breaking.
const LEAD_BYTES: usize = 24;
/// A tail longer than this and than half the paragraph is not worth joining.
const MAX_TAIL_BACK: usize = 4096;

/// The part of a [`Span`] that shaping reads.
#[derive(Clone, Copy, PartialEq)]
struct ShapeSpan {
    start: u32,
    end: u32,
    weight: Option<u32>,
    size: Option<u32>,
    mono: bool,
    italic: bool,
}

struct Slot {
    config: IncrementalConfigKey,
    text: Zeroizing<String>,
    spans: Vec<ShapeSpan>,
    key: u64,
    layout_id: LayoutId,
    top2: Option<[Top2Width; 2]>,
}

/// The last styled paragraphs worth continuing, bounded in entries and bytes and counted in
/// `rune.text.caches`. Never holds a layout, only which one it describes.
#[derive(Default)]
pub(crate) struct StyledTailCache {
    slots: [Option<Box<Slot>>; SLOTS],
    next: usize,
    lease: CacheLease,
    #[cfg(test)]
    pub(super) hits: usize,
}

impl StyledTailCache {
    pub(crate) fn clear(&mut self) {
        self.slots = Default::default();
        self.next = 0;
        self.lease.set(0);
    }

    fn sync(&mut self) {
        let bytes = self.slots.iter().flatten().map(|s| {
            std::mem::size_of::<Slot>() + s.text.capacity() + s.spans.capacity() * std::mem::size_of::<ShapeSpan>()
        });
        self.lease.set(bytes.sum());
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> usize { self.slots.iter().flatten().count() }
}

/// What the layout entry point resolved about a paragraph, beyond its `TextInput`.
#[derive(Clone, Copy)]
pub(super) struct Mode {
    pub(super) scale: f32,
    pub(super) max_width: Option<f32>,
    pub(super) align: Alignment,
    pub(super) keep: Keep,
    pub(super) no_wrap_analysis: bool,
    pub(super) allow_keyboard_route: bool,
    pub(super) byte_order: bool,
    pub(super) base: BaseDirection,
    pub(super) cache: bool,
    pub(super) plain_single: bool,
    /// False for secret or unstamped layouts, extras, blocks, `fit` and `pretty`.
    pub(super) eligible: bool,
    pub(super) shape_key: u64,
    pub(super) key: u64,
    pub(super) generation: u32,
}

/// The spans that shape, when they are sorted, disjoint and on character boundaries.
fn shape_spans(text: &str, spans: &[Span]) -> Option<Vec<ShapeSpan>> {
    let mut out = Vec::with_capacity(spans.len());
    let mut end = 0;
    for s in spans.iter().filter(|s| s.start < s.end && s.affects_shaping()) {
        if s.size.is_some_and(|z| !z.is_finite() || z <= 0.0)
            || s.start < end
            || s.end as usize > text.len()
            || !text.is_char_boundary(s.start as usize)
            || !text.is_char_boundary(s.end as usize)
        {
            return None;
        }
        end = s.end;
        out.push(ShapeSpan { start: s.start, end, weight: s.weight.map(f32::to_bits), size: s.size.map(f32::to_bits), mono: s.mono, italic: s.italic });
    }
    (!out.is_empty() && out.len() as u32 <= crate::layout::mono_cells::INK_SPAN_MASK).then_some(out)
}

/// Text whose shaping and breaking depend only on what is near it.
fn local_text(text: &str) -> bool {
    let scan = prepare::TextScanFlags::scan(text);
    scan.is_ascii_or_ext_punct
        && !scan.has_ctrl
        && !scan.has_newline
        && !scan.has_para_break
        && scan.first_tab.is_none()
        && !scan.may_have_guarded_symbol
}

/// Picks `(tail_start, seam)`: the last style boundary far enough before `changed`, and an earlier
/// one with a space between them. `spans` are those entirely before the change. Both lie where
/// styled text meets unstyled, never between touching spans, so a code word keeps its padding.
/// The join is where `old` started a new run, so text on either side was shaped apart.
fn choose_seam(text: &str, old: &ShapedParagraph, spans: &[ShapeSpan], changed: usize) -> Option<(usize, usize)> {
    let latest = changed.checked_sub(EDIT_PAD + AGREE_BYTES)?;
    let mut edges = (0..spans.len()).rev().flat_map(|i| {
        let (s, next, prev) = (spans[i], spans.get(i + 1), i.checked_sub(1).map(|p| spans[p]));
        [
            next.is_none_or(|n| n.start != s.end).then_some(s.end as usize),
            prev.is_none_or(|p| p.end != s.start).then_some(s.start as usize),
        ]
    }).flatten();
    let seam = edges.find(|&e| e <= latest && run_starting_at(old, e).is_some())?;
    let reach = tail_reach(old, spans);
    let start = edges.find(|&e| {
        e <= reach && e + LEAD_BYTES <= seam && text.as_bytes()[e..seam].contains(&b' ')
    })?;
    // An isolate opened just before the tail gives its text another bidi level; take it along.
    let start = text[..start].trim_end_matches(['\u{2066}', '\u{2067}', '\u{2068}']).len();
    (changed - start <= MAX_TAIL_BACK.max(changed / 2)).then_some((start, seam))
}

/// Monospace and letter-spaced text anywhere changes how the rest is fitted and shaped, so when the
/// kept spans have some, the tail must include the last of each.
fn tail_reach(old: &ShapedParagraph, kept: &[ShapeSpan]) -> usize {
    let mono = kept.iter().rev().find(|s| s.mono);
    let spaced = (0..old.span_metrics.len()).rev()
        .filter(|&s| old.span_metrics[s].letter_spacing != 0.0)
        .find_map(|s| kept.get((old.caller_span_id(s as u32) as usize).checked_sub(1)?));
    [mono, spaced].into_iter().flatten().map(|s| s.start as usize).min().unwrap_or(usize::MAX)
}

impl TextSystem {
    fn styled_tail_input(&self, spec: &TextInput<'_>, m: &Mode) -> bool {
        m.eligible
            && (MIN_BYTES..=MAX_BYTES).contains(&spec.content.len())
            && !spec.spans.is_empty()
            && spec.span_styles.is_empty()
            && spec.inline_boxes.is_empty()
            && spec.line_layouts.is_empty()
            && spec.code_block == CodeBlockLayout::DEFAULT
            && spec.style.size > 0.0
            && !matches!(spec.style.family, Family::Mono | Family::SystemMono)
            && m.base != BaseDirection::Rtl
            && self.font_state.script_fallbacks.is_empty()
            // Windows picks system weights and synthetic bold per paragraph.
            && !(cfg!(target_os = "windows") && !self.font_state.font_files.is_empty())
    }

    fn styled_tail_config(&self, spec: &TextInput<'_>, m: &Mode) -> IncrementalConfigKey {
        IncrementalConfigKey::build(
            self.shaped_epoch, self.font_state.family_features_hash, spec, m.scale, m.base,
            m.byte_order, m.no_wrap_analysis, m.allow_keyboard_route,
            spec.language.or(self.font_state.language),
        )
    }

    /// Remembers a whole layout so the paragraph can be continued.
    pub(super) fn record_styled_tail(&mut self, spec: &TextInput<'_>, m: &Mode, layout: &BrokenParagraph) {
        if !self.styled_tail_input(spec, m) || !local_text(spec.content) {
            return;
        }
        let (Some(spans), Some(layout_id)) =
            (shape_spans(spec.content, spec.spans), crate::layout::id::of(layout))
        else {
            return;
        };
        let config = self.styled_tail_config(spec, m);
        let slot = Slot {
            config,
            text: Zeroizing::new(spec.content.to_owned()),
            spans,
            key: m.key,
            layout_id,
            top2: m.max_width.filter(|w| w.is_finite() && *w >= 0.0).map(|_| scan_broken_top2(layout)),
        };
        // The same paragraph after a miss replaces itself, so two that alternate both stay.
        let head = &spec.content.as_bytes()[..MIN_BYTES];
        let cache = &mut self.styled_tail;
        let same = cache.slots.iter().position(|s| {
            s.as_deref().is_some_and(|s| s.config == slot.config && s.text.as_bytes().starts_with(head))
        });
        let at = same.or_else(|| cache.slots.iter().position(Option::is_none)).unwrap_or(cache.next);
        cache.slots[at] = Some(Box::new(slot));
        cache.next = (at + 1) % SLOTS;
        cache.sync();
    }

    /// Lays `spec` out by continuing a remembered layout, or `None` to lay it out whole.
    pub(super) fn try_layout_styled_tail(
        &mut self, spec: &TextInput<'_>, m: &Mode, prev: Option<&BrokenParagraph>,
    ) -> Option<Rc<BrokenParagraph>> {
        if self.styled_tail.slots.iter().all(Option::is_none) || !self.styled_tail_input(spec, m) {
            return None;
        }
        let text = spec.content;
        let config = self.styled_tail_config(spec, m);
        let head = &text.as_bytes()[..MIN_BYTES];
        let at = self.styled_tail.slots.iter().position(|s| {
            s.as_deref().is_some_and(|s| s.config == config && s.text.as_bytes().starts_with(head))
        })?;
        let spans = shape_spans(text, spec.spans)?;
        let slot = self.styled_tail.slots[at].as_deref()?;
        let held;
        let old: &BrokenParagraph = if let Some(p) = prev.filter(|p| crate::layout::id::of(p) == Some(slot.layout_id)) {
            p
        } else {
            held = Rc::clone(&self.layouts.get(&slot.key).filter(|_| m.cache)?.value);
            (crate::layout::id::of(&held) == Some(slot.layout_id)).then_some(&*held)?
        };
        let same_spans = slot.spans.iter().zip(&spans).take_while(|(a, b)| a == b).count();
        let changed = [slot.spans.get(same_spans), spans.get(same_spans)].into_iter().flatten()
            .map(|s| s.start as usize)
            .fold(common_start(slot.text.as_bytes(), text.as_bytes()), usize::min);
        let (tail_start, seam) = choose_seam(text, &old.shaped, &spans[..same_spans], changed)?;
        let tail_text = &text[tail_start..];
        if !local_text(tail_text) {
            return None;
        }
        let before = spans.partition_point(|s| (s.start as usize) < tail_start);
        let tail_spans: Vec<Span> = spans[before..].iter().map(|s| Span {
            start: s.start - tail_start as u32,
            end: s.end - tail_start as u32,
            weight: s.weight.map(f32::from_bits),
            size: s.size.map(f32::from_bits),
            mono: s.mono,
            italic: s.italic,
            ..Span::default()
        }).collect();
        let tail_spec = TextInput {
            content: tail_text, spans: &tail_spans, shape_key: None, text_indent: 0.0,
            hanging_indent: crate::HangingIndent::None, ..*spec
        };
        let (old_len, old_top2) = (slot.text.len(), slot.top2);
        // Unstamped, so this neither remembers the tail nor continues anything.
        let tail = self.layout_input_mode(
            &tail_spec, m.scale, None, Alignment::Start, Keep::Owned, m.no_wrap_analysis, false,
            m.allow_keyboard_route,
        );
        let join = TailJoin { tail_start, seam, agree_end: changed - EDIT_PAD, spans_before: before as u32 };
        let joined = splice_tail(&old.shaped, &tail.shaped, join)?;
        drop(tail);

        let diff = IncrementalBreakDiff {
            diff_start_byte: seam,
            diff_end_old_byte: old_len,
            diff_end_new_byte: text.len(),
            byte_delta: text.len() as isize - old_len as isize,
            cluster_delta: joined.cluster_delta,
            run_delta: joined.run_delta,
        };
        let (mut layout, recycled_cap, _) = self.layouts.take_recycled(text.len(), m.keep == Keep::Owned);
        let target = Rc::get_mut(&mut layout).expect("exclusive BrokenParagraph");
        let broken = build_incremental_break_params(&joined.shaped, text, spec, m.scale, m.max_width, m.align)
            .and_then(|params| rebreak_incremental_from(
                old, target, &joined.shaped, diff, &params, old_top2,
                &mut self.engine_scratch.breaker_scratch,
            ));
        let top2 = if let Some(out) = broken {
            Some(out.top2)
        } else {
            line_break::break_new(
                &mut self.engine_scratch, target, joined.shaped, text, spec.blocks, spec.code_block,
                spec.text_indent, spec.hanging_indent, spec.line_layouts, false, spec.style.size,
                m.scale, m.max_width, spec.wrap_anywhere, false, &[], None, m.align,
            );
            m.max_width.filter(|w| w.is_finite() && *w >= 0.0).map(|_| scan_broken_top2(target))
        };
        // No break interval: it reads the whole paragraph and the next update replaces it. A later
        // resize records one when it breaks the paragraph again.
        let finished = self.finish_cold_layout(
            layout, recycled_cap, text, m.max_width, m.keep, true, m.plain_single, false,
            spec.wrap_anywhere, m.cache, m.shape_key, m.key, m.generation,
        );
        let cache = &mut self.styled_tail;
        if let (Some(slot), Some(id)) = (cache.slots[at].as_deref_mut(), crate::layout::id::of(&finished)) {
            let keep = common_start(slot.text.as_bytes(), text.as_bytes());
            let keep = (0..=keep).rev().find(|&i| text.is_char_boundary(i) && slot.text.is_char_boundary(i)).unwrap_or(0);
            slot.text.truncate(keep);
            slot.text.push_str(&text[keep..]);
            (slot.spans, slot.key, slot.layout_id, slot.top2) = (spans, m.key, id, top2);
        } else {
            cache.slots[at] = None;
        }
        cache.next = (at + 1) % SLOTS;
        cache.sync();
        #[cfg(test)]
        { cache.hits += 1; }
        Some(finished)
    }
}

#[cfg(test)]
#[path = "styled_tail_tests.rs"]
mod tests;
