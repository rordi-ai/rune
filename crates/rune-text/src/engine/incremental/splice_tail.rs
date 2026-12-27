//! Joins the kept prefix of one [`ShapedParagraph`] to a separately shaped tail of the same
//! paragraph at a style boundary, where shaping never reaches across.

#![forbid(unsafe_code)]

use std::sync::Arc;

use super::super::shaped::{L1_ENTRY_INDEX_MASK, L1_ENTRY_X9_BIT, ShapedParagraph, ShapedRare};
use super::super::spans::SpanStyleMetrics;
use super::splice::{RunEmitter, lookup_ligature_advance};

/// Where a tail meets the paragraph it continues.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TailJoin {
    /// Byte in the whole paragraph where the tail's text starts.
    pub(crate) tail_start: usize,
    /// Byte in the whole paragraph where `old` hands over to the tail; a style boundary in both.
    pub(crate) seam: usize,
    /// `old` and the tail must agree on every cluster from `seam` up to here.
    pub(crate) agree_end: usize,
    /// Layout-affecting spans that end at or before `tail_start`.
    pub(crate) spans_before: u32,
}

#[derive(Debug)]
pub(crate) struct TailSplice {
    pub(crate) shaped: Arc<ShapedParagraph>,
    pub(crate) cluster_delta: isize,
    pub(crate) run_delta: isize,
}

/// The run starting exactly at `byte`: text on either side of it was shaped apart.
pub(crate) fn run_starting_at(p: &ShapedParagraph, byte: usize) -> Option<usize> {
    let ri = p.runs.partition_point(|r| (r.byte_start as usize) < byte);
    (p.runs.get(ri)?.byte_start as usize == byte).then_some(ri)
}

fn joinable(p: &ShapedParagraph) -> bool {
    !p.clusters.is_empty()
        && !p.base_level.is_rtl()
        && p.para_base_levels.is_empty()
        && p.inline_boxes.is_empty()
        && p.logical_items().is_empty()
        && p.runs.iter().all(|r| !r.is_rtl())
        && p.run_style_indices.len() == p.runs.len()
        && p.span_metrics.len() == p.span_flags.len()
}

/// Letter spacing on any style switches the default style's ligature features.
fn spaced(metrics: &[SpanStyleMetrics]) -> bool {
    metrics.iter().any(|m| m.letter_spacing != 0.0)
}

fn clusters_agree(
    old: &ShapedParagraph, tail: &ShapedParagraph, (or, oc): (usize, usize), (tr, tc): (usize, usize),
    tail_start: usize,
) -> bool {
    let (a, b) = (old.clusters[oc], tail.clusters[tc]);
    if a.byte_start as usize != b.byte_start as usize + tail_start
        || old.cluster_byte_len(oc) != tail.cluster_byte_len(tc)
        || a.flags != b.flags
        || a.advance.to_bits() != b.advance.to_bits()
        || a.is_inline_glyph() != b.is_inline_glyph()
        || old.l1_class(oc) != tail.l1_class(tc)
        || lookup_ligature_advance(old.ligature_advances(), oc).map(f32::to_bits)
            != lookup_ligature_advance(tail.ligature_advances(), tc).map(f32::to_bits)
    {
        return false;
    }
    if a.is_inline_glyph() {
        if a.glyph_data != b.glyph_data {
            return false;
        }
    } else {
        let (n, m) = (old.cluster_glyph_len(oc), tail.cluster_glyph_len(tc));
        let (s, t) = (a.glyph_data as usize, b.glyph_data as usize);
        if n != m || old.glyphs[s..s + n] != tail.glyphs[t..t + m] {
            return false;
        }
    }
    let (r, q) = (&old.runs[or], &tail.runs[tr]);
    let (f, g) = (&old.faces[r.face_id as usize], &tail.faces[q.face_id as usize]);
    let (si, ti) = (old.cluster_style_index(or, oc) as usize, tail.cluster_style_index(tr, tc) as usize);
    r.font_size.to_bits() == q.font_size.to_bits()
        && r.mono_shift_px.to_bits() == q.mono_shift_px.to_bits()
        && r.synth_bold == q.synth_bold
        && r.bidi_level == q.bidi_level
        && f.blob.id() == g.blob.id()
        && f.index == g.index
        && f.synthesis == g.synthesis
        && old.font_metrics[r.metrics_index as usize] == tail.font_metrics[q.metrics_index as usize]
        && old.run_coords(or) == tail.run_coords(tr)
        && old.span_metrics.get(si) == tail.span_metrics.get(ti)
        && old.span_flags.get(si) == tail.span_flags.get(ti)
}

/// Joins `old[..seam]` to `tail[seam..]`. `None` when the two disagree anywhere they overlap up to
/// `join.agree_end`, or either holds something a join cannot carry (right-to-left text, boxes).
pub(crate) fn splice_tail(
    old: &ShapedParagraph, tail: &ShapedParagraph, join: TailJoin,
) -> Option<TailSplice> {
    if !joinable(old)
        || !joinable(tail)
        || old.quantize != tail.quantize
        || old.base_level != tail.base_level
        || old.span_metrics.first() != tail.span_metrics.first()
        || old.span_flags.first() != tail.span_flags.first()
        || spaced(&old.span_metrics) != spaced(&tail.span_metrics)
    {
        return None;
    }
    let old_ri = run_starting_at(old, join.seam)?;
    let tail_ri = run_starting_at(tail, join.seam.checked_sub(join.tail_start)?)?;
    let (old_ci, tail_ci) =
        (old.runs[old_ri].cluster_start as usize, tail.runs[tail_ri].cluster_start as usize);

    let (mut or, mut tr) = (old_ri, tail_ri);
    let (mut oc, mut tc) = (old_ci, tail_ci);
    while oc < old.clusters.len() && (old.clusters[oc].byte_start as usize) < join.agree_end {
        if tc >= tail.clusters.len() {
            return None;
        }
        while old.runs[or].cluster_end as usize <= oc { or += 1; }
        while tail.runs[tr].cluster_end as usize <= tc { tr += 1; }
        if !clusters_agree(old, tail, (or, oc), (tr, tc), join.tail_start) {
            return None;
        }
        (oc, tc) = (oc + 1, tc + 1);
    }

    let old_glyphs = old.runs[old_ri].glyph_start as usize;
    let tail_glyphs = tail.runs[tail_ri].glyph_start as usize;
    let total_clusters = old_ci + tail.clusters.len() - tail_ci;
    let total_glyphs = old_glyphs + tail.glyphs.len() - tail_glyphs;
    let text_len = u32::try_from(join.tail_start + tail.text_len as usize).ok()?;
    let _ = (u32::try_from(total_clusters).ok()?, u32::try_from(total_glyphs).ok()?);
    if total_clusters > L1_ENTRY_INDEX_MASK as usize {
        return None;
    }
    let byte_shift = join.tail_start as u32;
    let cluster = |c: u32| c - tail_ci as u32 + old_ci as u32;
    let glyph = |g: u32| g - tail_glyphs as u32 + old_glyphs as u32;

    // Styles are numbered in text order, so the prefix uses a leading slice of `old`'s table and the
    // tail's styles from the seam on follow it. Style 0 is the paragraph's own in both.
    let (old_csi, tail_csi) = (old.cluster_style_indices(), tail.cluster_style_indices());
    let kept = old.run_style_indices[..old_ri].iter()
        .chain(old_csi.get(..old_ci).unwrap_or(&[]))
        .copied().max().unwrap_or(0);
    let first = tail.run_style_indices[tail_ri..].iter()
        .chain(tail_csi.get(tail_ci..).unwrap_or(&[]))
        .copied().filter(|&s| s != 0).min();
    let style = |s: u32| match first { Some(f) if s != 0 => s - f + kept + 1, _ => 0 };
    let tail_styles = first.map_or(tail.span_metrics.len(), |f| f as usize);
    let span_id = |id: u32| if id == 0 { 0 } else { id + join.spans_before };
    let kept_len = kept as usize + 1;
    let mut span_metrics = Vec::with_capacity(kept_len + tail.span_metrics.len() - tail_styles.min(tail.span_metrics.len()));
    span_metrics.extend_from_slice(old.span_metrics.get(..kept_len)?);
    span_metrics.extend_from_slice(tail.span_metrics.get(tail_styles..)?);
    let mut span_flags = Vec::with_capacity(span_metrics.len());
    span_flags.extend_from_slice(old.span_flags.get(..kept_len)?);
    span_flags.extend_from_slice(tail.span_flags.get(tail_styles..)?);
    let mut style_span_ids: Vec<u32> = (0..kept_len as u32).map(|s| old.caller_span_id(s))
        .chain((tail_styles as u32..tail.span_metrics.len() as u32).map(|s| span_id(tail.caller_span_id(s))))
        .collect();
    if style_span_ids.iter().enumerate().all(|(i, &id)| id as usize == i) {
        style_span_ids = Vec::new();
    }

    let mut clusters = Vec::with_capacity(total_clusters);
    clusters.extend_from_slice(&old.clusters[..old_ci]);
    clusters.extend(tail.clusters[tail_ci..].iter().map(|&c| {
        let mut c = c;
        c.byte_start += byte_shift;
        if !c.is_inline_glyph() {
            c.glyph_data = glyph(c.glyph_data);
        }
        c
    }));
    let mut glyphs = Vec::with_capacity(total_glyphs);
    glyphs.extend_from_slice(&old.glyphs[..old_glyphs]);
    glyphs.extend_from_slice(&tail.glyphs[tail_glyphs..]);

    let mut emitter = RunEmitter::from_old(old, old_ri + tail.runs.len() - tail_ri);
    for (ri, run) in old.runs[..old_ri].iter().enumerate() {
        emitter.push_verbatim(*run, old.run_style_indices[ri], old.run_coords(ri));
    }
    for (ri, run) in tail.runs.iter().enumerate().skip(tail_ri) {
        let mut r = *run;
        r.byte_start += byte_shift;
        r.byte_end += byte_shift;
        r.cluster_start = cluster(r.cluster_start);
        r.cluster_end = cluster(r.cluster_end);
        r.glyph_start = glyph(r.glyph_start);
        r.glyph_end = glyph(r.glyph_end);
        r.span_id = span_id(r.span_id);
        r.face_id = emitter.intern_face(&tail.faces[run.face_id as usize]);
        r.metrics_index = emitter.intern_metrics(tail.font_metrics[run.metrics_index as usize]);
        emitter.push_verbatim(r, style(tail.run_style_indices[ri]), tail.run_coords(ri));
    }

    let cluster_style_indices = if old_csi.is_empty() && tail_csi.is_empty() {
        Vec::new()
    } else {
        let mut csi = Vec::with_capacity(total_clusters);
        for (ri, run) in old.runs[..old_ri].iter().enumerate() {
            csi.extend(run.cluster_range().map(|c| old.cluster_style_index(ri, c)));
        }
        for (ri, run) in tail.runs.iter().enumerate().skip(tail_ri) {
            csi.extend(run.cluster_range().map(|c| style(tail.cluster_style_index(ri, c))));
        }
        if csi.len() != total_clusters {
            return None;
        }
        csi
    };
    let l1_index = |e: &u32| (e & L1_ENTRY_INDEX_MASK) as usize;
    let l1_resettable_clusters = old.l1_resettable_clusters().iter().copied()
        .filter(|e| l1_index(e) < old_ci)
        .chain(tail.l1_resettable_clusters().iter().filter(|e| l1_index(e) >= tail_ci)
            .map(|&e| cluster(e & L1_ENTRY_INDEX_MASK) | (e & L1_ENTRY_X9_BIT)))
        .collect();

    let (cluster_delta, run_delta) = (
        total_clusters as isize - old.clusters.len() as isize,
        emitter.runs.len() as isize - old.runs.len() as isize,
    );
    let pairs = |a: &[(u32, u32)], b: &[(u32, u32)]| join_table(a, b, old_ci, tail_ci);
    let shaped = Arc::new(ShapedParagraph {
        text_len,
        base_level: old.base_level,
        quantize: old.quantize,
        has_notdef: old.has_notdef || tail.has_notdef,
        clusters,
        glyphs,
        span_metrics,
        span_flags,
        style_span_ids,
        para_base_levels: Vec::new(),
        isolate_events: join_table(&old.isolate_events, &tail.isolate_events, old_ci, tail_ci),
        inline_boxes: Vec::new(),
        l1_resettable_clusters,
        rare: ShapedRare {
            cluster_style_indices,
            ligature_advances: join_table(old.ligature_advances(), tail.ligature_advances(), old_ci, tail_ci),
            large_cluster_byte_lens: pairs(old.large_cluster_byte_lens(), tail.large_cluster_byte_lens()),
            large_cluster_glyph_lens: pairs(old.large_cluster_glyph_lens(), tail.large_cluster_glyph_lens()),
            large_run_coords: emitter.large_run_coords,
            logical_items: Vec::new(),
        }
        .into_non_empty_box(),
        runs: emitter.runs,
        run_style_indices: emitter.run_style_indices,
        faces: emitter.faces,
        font_metrics: emitter.font_metrics,
        normalized_coords: emitter.normalized_coords,
    });
    Some(TailSplice { shaped, cluster_delta, run_delta })
}

/// Joins two tables sorted by cluster index at the seam.
fn join_table<T: Copy>(old: &[(u32, T)], tail: &[(u32, T)], old_ci: usize, tail_ci: usize) -> Vec<(u32, T)> {
    old.iter().copied().take_while(|&(c, _)| (c as usize) < old_ci)
        .chain(tail.iter().filter(|&&(c, _)| c as usize >= tail_ci)
            .map(|&(c, v)| (c - tail_ci as u32 + old_ci as u32, v)))
        .collect()
}
