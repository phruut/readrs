//! Port of util.py:extract_text_and_bounds — reconstructs reading-order text
//! with dynamic column/line detection, plus a bounds map.

use crate::ocr::OcrResult;

/// Cap on spaces inserted between two items on one monospace line.
const MAX_COLUMN_GAP: usize = 256;
/// Longer items belong to prose, not a key/value table band.
const MAX_TABLE_ITEM_CHARS: usize = 32;
/// A band with more items than this is prose rather than a small table.
const MAX_TABLE_ITEMS: usize = 64;
/// Fraction of a band's rows that must align before two bands are merged.
const MIN_ROW_ALIGN_FRACTION: f64 = 0.6;
/// Single characters outside this set are candidates for icon filtering.
const REAL_SINGLE_CHARS: &str = "{}[]()<>.,;:!?+-*/=_|\\\"'#$%^&@~`";

/// One bounds entry. The Python dict keys (`topLeftCoord`, ...) are built
/// by hand in `bindings.rs`; no serde derive is needed for that.
pub struct Bound {
    pub top_left: [i32; 2],
    pub bottom_right: [i32; 2],
    pub text: String,
    pub confidence: f32,
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn stdev(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 2 {
        return 0.0;
    }
    let m = mean(v);
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n as f64 - 1.0);
    var.sqrt()
}

/// Returns (full_text, bounds map keyed by original index).
pub fn extract_text_and_bounds(results: &[OcrResult]) -> (String, Vec<(usize, Bound)>) {
    let bounds: Vec<(usize, Bound)> = results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            (
                i,
                Bound {
                    top_left: [r.box4[0], r.box4[1]],
                    bottom_right: [r.box4[2], r.box4[3]],
                    text: r.text.clone(),
                    confidence: r.score,
                },
            )
        })
        .collect();

    // Empty reads stay in bounds but must not shift column/line statistics.
    let nonempty: Vec<usize> = results
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.text.trim().is_empty())
        .map(|(i, _)| i)
        .collect();
    // boxes as (x1,y1,x2,y2)
    let boxes: Vec<(f64, f64, f64, f64)> = nonempty
        .iter()
        .map(|&i| {
            let r = &results[i];
            (
                r.box4[0] as f64,
                r.box4[1] as f64,
                r.box4[2] as f64,
                r.box4[3] as f64,
            )
        })
        .collect();
    if boxes.is_empty() {
        return (String::new(), bounds);
    }

    // dynamic thresholds
    let mut heights: Vec<f64> = boxes
        .iter()
        .map(|b| b.3 - b.1)
        .filter(|&h| h > 0.0)
        .collect();
    let widths: Vec<f64> = boxes
        .iter()
        .map(|b| b.2 - b.0)
        .filter(|&w| w > 0.0)
        .collect();
    let y_threshold = if heights.is_empty() {
        20.0
    } else {
        median(&mut heights) * 0.8
    };
    let x_gap_threshold = if widths.is_empty() {
        50.0
    } else {
        mean(&widths) * 0.5
    };

    // centers
    let centers: Vec<f64> = boxes.iter().map(|b| (b.0 + b.2) / 2.0).collect();

    // column detection
    let mut unique_centers: Vec<f64> = centers.clone();
    unique_centers.sort_by(|a, b| a.total_cmp(b));
    unique_centers.dedup();

    let column_assignments: Vec<Vec<usize>> = if unique_centers.len() <= 1 {
        vec![(0..boxes.len()).collect()]
    } else {
        let diffs: Vec<f64> = (0..unique_centers.len() - 1)
            .map(|i| unique_centers[i + 1] - unique_centers[i])
            .collect();
        let gap_threshold = if diffs.is_empty() {
            100.0
        } else {
            mean(&diffs) + 2.0 * stdev(&diffs)
        };
        // group unique centers into columns
        let mut columns: Vec<Vec<f64>> = Vec::new();
        let mut current = vec![unique_centers[0]];
        for i in 0..diffs.len() {
            if diffs[i] > gap_threshold {
                columns.push(current.clone());
                current = vec![unique_centers[i + 1]];
            } else {
                current.push(unique_centers[i + 1]);
            }
        }
        columns.push(current);
        let col_boundaries: Vec<f64> = columns.iter().map(|c| mean(c)).collect();
        let assignment_boundaries: Vec<f64> = (1..col_boundaries.len())
            .map(|i| (col_boundaries[i - 1] + col_boundaries[i]) / 2.0)
            .collect();
        let mut assigns: Vec<Vec<usize>> = vec![Vec::new(); col_boundaries.len()];
        for (j, &center) in centers.iter().enumerate() {
            let mut assigned = 0usize;
            for (k, &boundary) in assignment_boundaries.iter().enumerate() {
                if center > boundary {
                    assigned = k + 1;
                } else {
                    break;
                }
            }
            assigns[assigned].push(j);
        }
        assigns
    };

    // items per column: (y1, x1, text, box)
    struct Item {
        y1: f64,
        x1: f64,
        text: String,
        x2: f64,
    }
    let mut column_items: Vec<Vec<Item>> = Vec::new();
    for indices in &column_assignments {
        if indices.is_empty() {
            continue;
        }
        let mut items: Vec<Item> = indices
            .iter()
            .map(|&j| Item {
                y1: boxes[j].1,
                x1: boxes[j].0,
                text: results[nonempty[j]].text.clone(),
                x2: boxes[j].2,
            })
            .collect();
        items.sort_by(|a, b| a.y1.total_cmp(&b.y1).then(a.x1.total_cmp(&b.x1)));
        column_items.push(items);
    }

    // sort columns left to right by avg x1; compute each mean once
    let mut keyed: Vec<(f64, Vec<Item>)> = column_items
        .into_iter()
        .map(|items| {
            let mean_x = items.iter().map(|i| i.x1).sum::<f64>() / items.len() as f64;
            (mean_x, items)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let column_items: Vec<Vec<Item>> = keyed.into_iter().map(|(_, items)| items).collect();

    let mut full_text_parts: Vec<String> = Vec::new();
    for items in &column_items {
        let mut current_line: Vec<String> = Vec::new();
        let mut prev_y: Option<f64> = None;
        let mut prev_x_end: Option<f64> = None;
        for it in items {
            let ts = it.text.trim();
            if ts.is_empty() {
                continue;
            }
            let box_width = it.x2 - it.x1;
            if prev_y.is_none() || (it.y1 - prev_y.unwrap()).abs() > y_threshold {
                if !current_line.is_empty() {
                    full_text_parts.push(current_line.join(" "));
                }
                current_line = vec![ts.to_string()];
                prev_x_end = Some(it.x1 + box_width);
            } else {
                let current_x_start = it.x1;
                if prev_x_end.is_some() && current_x_start - prev_x_end.unwrap() < x_gap_threshold {
                    current_line.push(ts.to_string());
                    prev_x_end = Some(prev_x_end.unwrap().max(it.x1 + box_width));
                } else {
                    if !current_line.is_empty() {
                        full_text_parts.push(current_line.join(" "));
                    }
                    current_line = vec![ts.to_string()];
                    prev_x_end = Some(it.x1 + box_width);
                }
            }
            prev_y = Some(it.y1);
        }
        if !current_line.is_empty() {
            full_text_parts.push(current_line.join(" "));
        }
        full_text_parts.push(String::new());
    }

    // clean excessive empty lines
    let joined = full_text_parts.join("\n");
    let mut cleaned: Vec<String> = Vec::new();
    let mut prev_empty = false;
    for line in joined.split('\n') {
        if !line.trim().is_empty() {
            cleaned.push(line.to_string());
            prev_empty = false;
        } else if !prev_empty {
            cleaned.push(line.to_string());
            prev_empty = true;
        }
    }
    let full_text = cleaned.join("\n").trim().to_string();
    (full_text, bounds)
}

struct It {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    text: String,
}

fn y_center(it: &It) -> f64 {
    (it.y1 + it.y2) / 2.0
}

/// A single character is treated as icon noise only when it is both small next
/// to the page's median geometry and isolated on its row. Real cells and code
/// punctuation are always kept, even when isolated.
fn is_tiny_isolated_icon(it: &It, index: usize, all: &[It], cw: f64, mh: f64, gap: f64) -> bool {
    if it.text.chars().count() != 1 {
        return false;
    }
    let ch = it.text.chars().next().unwrap_or('\0');
    if ch.is_alphanumeric() || REAL_SINGLE_CHARS.contains(ch) {
        return false;
    }
    if it.x2 - it.x1 >= cw * 0.6 || it.y2 - it.y1 >= mh * 0.6 {
        return false;
    }
    let yc = y_center(it);
    !all.iter().enumerate().any(|(j, other)| {
        if j == index || (y_center(other) - yc).abs() > mh * 0.7 {
            return false;
        }
        let gap_x = if it.x2 <= other.x1 {
            other.x1 - it.x2
        } else if other.x2 <= it.x1 {
            it.x1 - other.x2
        } else {
            0.0
        };
        gap_x <= gap
    })
}

fn y_extent(items: &[&It]) -> (f64, f64) {
    let lo = items.iter().map(|it| it.y1).fold(f64::INFINITY, f64::min);
    let hi = items
        .iter()
        .map(|it| it.y2)
        .fold(f64::NEG_INFINITY, f64::max);
    (lo, hi)
}

fn rows_aligned(left: &[&It], right: &[&It], mh: f64) -> bool {
    if right.is_empty() {
        return false;
    }
    let tol = mh * 0.7;
    let matched = right
        .iter()
        .filter(|it| {
            let y = y_center(it);
            left.iter().any(|other| (y_center(other) - y).abs() <= tol)
        })
        .count();
    (matched as f64) >= (right.len() as f64) * MIN_ROW_ALIGN_FRACTION
}

/// Two side-by-side bands form a key/value table when their vertical extents
/// overlap, their rows line up, and neither looks like prose.
fn should_merge_rows(left: &[&It], right: &[&It], mh: f64) -> bool {
    if left.is_empty()
        || right.is_empty()
        || left.len() > MAX_TABLE_ITEMS
        || right.len() > MAX_TABLE_ITEMS
    {
        return false;
    }
    if left
        .iter()
        .chain(right.iter())
        .any(|it| it.text.chars().count() > MAX_TABLE_ITEM_CHARS)
    {
        return false;
    }
    let (llo, lhi) = y_extent(left);
    let (rlo, rhi) = y_extent(right);
    let smaller = (lhi - llo).min(rhi - rlo);
    if smaller <= 0.0 {
        return false;
    }
    let overlap = lhi.min(rhi) - llo.max(rlo);
    overlap >= smaller * 0.5 && rows_aligned(left, right, mh)
}

/// Lay one band (or a merged table group) out as monospace rows.
fn render_block(items: &[&It], cw: f64, mh: f64) -> String {
    if items.is_empty() {
        return String::new();
    }
    let region_left = items.iter().map(|it| it.x1).fold(f64::INFINITY, f64::min);
    let mut bitems: Vec<&It> = items.to_vec();
    bitems.sort_by(|a, b| {
        y_center(a)
            .total_cmp(&y_center(b))
            .then(a.x1.total_cmp(&b.x1))
    });
    let mut rows: Vec<Vec<&It>> = Vec::new();
    let mut cur_row: Vec<&It> = Vec::new();
    let mut cur_yc = f64::NAN;
    for it in bitems {
        let yc = y_center(it);
        if cur_yc.is_nan() || (yc - cur_yc).abs() <= mh * 0.7 {
            cur_yc = if cur_yc.is_nan() {
                yc
            } else {
                cur_yc * 0.5 + yc * 0.5
            };
            cur_row.push(it);
        } else {
            rows.push(std::mem::take(&mut cur_row));
            cur_row.push(it);
            cur_yc = yc;
        }
    }
    if !cur_row.is_empty() {
        rows.push(cur_row);
    }

    let mut lines: Vec<String> = Vec::new();
    let mut prev_bottom: Option<f64> = None;
    for mut row in rows {
        row.sort_by(|a, b| a.x1.total_cmp(&b.x1));
        let top = row.iter().map(|it| it.y1).fold(f64::INFINITY, f64::min);
        let bottom = row.iter().map(|it| it.y2).fold(f64::NEG_INFINITY, f64::max);
        if let Some(pb) = prev_bottom {
            if top - pb > mh * 1.2 {
                lines.push(String::new());
            }
        }
        let mut line = String::new();
        let mut cur_len: usize = 0;
        for it in &row {
            let col = (((it.x1 - region_left) / cw).round() as i64).max(0) as usize;
            // Bound the gap so a far-right x1 cannot allocate an unbounded run.
            let col = col.min(cur_len.saturating_add(MAX_COLUMN_GAP));
            if col < cur_len + 1 {
                line.push(' ');
                cur_len += 1;
            } else {
                for _ in 0..(col - cur_len) {
                    line.push(' ');
                }
                cur_len = col;
            }
            line.push_str(&it.text);
            cur_len += it.text.chars().count();
        }
        lines.push(line.trim_end().to_string());
        prev_bottom = Some(bottom);
    }
    // strip the common leading indent so the band starts at column 0
    let min_indent = lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.chars().take_while(|c| *c == ' ').count())
        .min()
        .unwrap_or(0);
    if min_indent > 0 {
        for l in lines.iter_mut() {
            if !l.trim().is_empty() {
                *l = l.chars().skip(min_indent).collect();
            }
        }
    }
    lines.join("\n")
}

/// Spatial "structured" reconstruction: reads content left-to-right, top-to-bottom
/// while preserving the visual layout — vertical whitespace gaps split the page
/// into columns/panes (read left band fully, then the next), and within each band
/// rows are laid out as a monospace grid so indentation and aligned sub-columns
/// (e.g. key/value tables, tree nesting) are kept. Side-by-side bands that look
/// like a short key/value table are merged into one row-aligned grid. Tiny,
/// isolated icon glyphs are dropped; real cells and code punctuation are kept.
pub fn structured_text(results: &[OcrResult]) -> String {
    // 1) build the item list from every non-empty read first, then drop only
    // tiny isolated icon-like glyphs (single chars are not dropped wholesale).
    let all: Vec<It> = results
        .iter()
        .filter_map(|r| {
            let s = r.text.trim();
            if s.is_empty() {
                return None;
            }
            Some(It {
                x1: r.box4[0] as f64,
                y1: r.box4[1] as f64,
                x2: r.box4[2] as f64,
                y2: r.box4[3] as f64,
                text: s.to_string(),
            })
        })
        .collect();
    if all.is_empty() {
        return String::new();
    }

    // character-width and line-height estimates from all non-empty items
    let mut cws: Vec<f64> = all
        .iter()
        .filter(|it| it.x2 > it.x1)
        .map(|it| (it.x2 - it.x1) / it.text.chars().count() as f64)
        .collect();
    let cw = if cws.is_empty() {
        8.0
    } else {
        median(&mut cws)
    }
    .max(4.0);
    let mut hs: Vec<f64> = all
        .iter()
        .filter(|it| it.y2 > it.y1)
        .map(|it| it.y2 - it.y1)
        .collect();
    let mh = if hs.is_empty() { 12.0 } else { median(&mut hs) };

    let gap_thresh = (4.0 * cw).max(40.0);
    let items: Vec<&It> = all
        .iter()
        .enumerate()
        .filter(|(i, it)| !is_tiny_isolated_icon(it, *i, &all, cw, mh, gap_thresh))
        .map(|(_, it)| it)
        .collect();
    if items.is_empty() {
        return String::new();
    }

    // 2) vertical cut into bands via whitespace gaps in the x-projection
    let mut intervals: Vec<(f64, f64)> = items.iter().map(|it| (it.x1, it.x2)).collect();
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (a, b) in intervals {
        if let Some(last) = merged.last_mut() {
            if a <= last.1 {
                last.1 = last.1.max(b);
                continue;
            }
        }
        merged.push((a, b));
    }
    let mut bands_x: Vec<(f64, f64)> = Vec::new();
    let mut cur_lo = merged[0].0;
    let mut cur_hi = merged[0].1;
    for w in merged.windows(2) {
        let (prev, nxt) = (w[0], w[1]);
        if nxt.0 - prev.1 > gap_thresh {
            bands_x.push((cur_lo, cur_hi));
            cur_lo = nxt.0;
            cur_hi = nxt.1;
        } else {
            cur_hi = cur_hi.max(nxt.1);
        }
    }
    bands_x.push((cur_lo, cur_hi));

    let bands: Vec<Vec<&It>> = bands_x
        .iter()
        .map(|band| {
            items
                .iter()
                .filter(|it| {
                    let cx = (it.x1 + it.x2) / 2.0;
                    cx >= band.0 - 1.0 && cx <= band.1 + 1.0
                })
                .copied()
                .collect()
        })
        .filter(|band: &Vec<&It>| !band.is_empty())
        .collect();

    // 3) merge side-by-side bands that look like a key/value table. Prose
    // bands keep the original pane-major order.
    let mut groups: Vec<Vec<&It>> = Vec::new();
    for band in bands {
        if let Some(last) = groups.last_mut() {
            if should_merge_rows(last.as_slice(), band.as_slice(), mh) {
                last.extend(band);
                continue;
            }
        }
        groups.push(band);
    }

    let blocks: Vec<String> = groups.iter().map(|g| render_block(g, cw, mh)).collect();
    blocks.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(text: &str, box4: [i32; 4]) -> OcrResult {
        OcrResult {
            text: text.to_string(),
            score: 1.0,
            box4,
        }
    }

    #[test]
    fn wide_table_rows_are_merged() {
        let results = vec![
            r("Setting", [40, 40, 300, 72]),
            r("Value", [820, 40, 980, 72]),
            r("max_connections", [40, 100, 340, 132]),
            r("128", [820, 100, 900, 132]),
            r("timeout", [40, 160, 240, 192]),
            r("30", [820, 160, 880, 192]),
        ];
        let out = structured_text(&results);
        assert!(
            out.lines()
                .any(|l| l.contains("Setting") && l.contains("Value")),
            "header row should be row-aligned: {out:?}"
        );
        assert!(
            out.lines()
                .any(|l| l.contains("max_connections") && l.contains("128")),
            "value row should be row-aligned: {out:?}"
        );
    }

    #[test]
    fn two_column_prose_stays_pane_major() {
        let left1 = "Left column paragraph one with enough words to flow as prose text.";
        let left2 = "Left column paragraph two with enough words to flow as prose text.";
        let right1 = "Right column paragraph one with enough words to flow as prose text.";
        let right2 = "Right column paragraph two with enough words to flow as prose text.";
        let results = vec![
            r(left1, [40, 40, 560, 72]),
            r(left2, [40, 140, 560, 172]),
            r(right1, [820, 40, 1340, 72]),
            r(right2, [820, 140, 1340, 172]),
        ];
        let out = structured_text(&results);
        let i1 = out.find(left1).expect("left1 missing");
        let i2 = out.find(left2).expect("left2 missing");
        let j1 = out.find(right1).expect("right1 missing");
        let j2 = out.find(right2).expect("right2 missing");
        assert!(
            i1 < i2 && i2 < j1 && j1 < j2,
            "prose must stay pane-major: {out:?}"
        );
    }

    #[test]
    fn single_char_cells_and_braces_are_kept() {
        let results = vec![
            r("Setting", [40, 40, 300, 72]),
            r("Value", [820, 40, 980, 72]),
            r("retries", [40, 100, 240, 132]),
            r("5", [820, 100, 848, 132]),
            r("level", [40, 160, 240, 192]),
            r("A", [820, 160, 852, 192]),
            r("brace_open", [40, 220, 300, 252]),
            r("{", [820, 220, 844, 252]),
            r("brace_close", [40, 280, 320, 312]),
            r("}", [820, 280, 846, 312]),
        ];
        let out = structured_text(&results);
        for needle in ["5", "A", "{", "}"] {
            assert!(
                out.lines().any(|l| l.contains(needle)),
                "single char {needle:?} was dropped: {out:?}"
            );
        }
        let (text, bounds) = extract_text_and_bounds(&results);
        assert!(text.contains('5'));
        assert_eq!(bounds.len(), results.len());
    }

    #[test]
    fn tiny_isolated_glyph_is_dropped() {
        let results = vec![
            r("Setting", [40, 40, 300, 72]),
            r("arrow", [820, 100, 900, 132]),
            r("→", [820, 160, 824, 165]),
        ];
        let out = structured_text(&results);
        assert!(
            !out.contains('→'),
            "tiny isolated icon should be filtered: {out:?}"
        );
    }

    #[test]
    fn median_handles_nan_without_panic() {
        let mut v = [f64::NAN, 2.0, 1.0];
        let m = median(&mut v);
        assert!(m.is_finite() && m == 2.0, "unexpected median: {m}");
        let results = vec![
            r("Setting", [i32::MIN / 2, 40, 300, 72]),
            r("Value", [820, 40, i32::MAX / 2, 72]),
        ];
        let (text, bounds) = extract_text_and_bounds(&results);
        assert_eq!(bounds.len(), 2);
        assert!(!text.is_empty());
    }

    fn column_pair() -> Vec<OcrResult> {
        let mut v = Vec::new();
        for (i, y) in [40, 140, 240, 340].iter().enumerate() {
            let x = 90 + i as i32 * 10;
            v.push(r(&format!("L{i}"), [x, *y, x + 20, *y + 30]));
        }
        for (i, y) in [90, 190, 290, 390].iter().enumerate() {
            let x = 490 + i as i32 * 10;
            v.push(r(&format!("R{i}"), [x, *y, x + 20, *y + 30]));
        }
        v
    }

    #[test]
    fn empty_reads_do_not_shift_columns() {
        let (base, _) = extract_text_and_bounds(&column_pair());
        let mut with_empty = column_pair();
        with_empty.push(r("  ", [280, 20, 320, 50]));
        let (got, bounds) = extract_text_and_bounds(&with_empty);
        assert_eq!(got, base, "empty reads changed column detection");
        assert_eq!(
            bounds.len(),
            with_empty.len(),
            "bounds must keep empty reads"
        );
    }

    #[test]
    fn gap_is_capped() {
        // A wide bridge item keeps both rows in one band while making cw small;
        // the far item's target column would otherwise create ~10k spaces.
        let bridge = "x".repeat(10_001);
        let results = vec![
            r(&bridge, [0, 0, 100_010, 30]),
            r("CD", [100_000, 100, 100_020, 130]),
        ];
        let out = structured_text(&results);
        let line = out
            .lines()
            .find(|l| l.contains("CD"))
            .expect("far item missing");
        assert!(
            line.chars().count() <= 300,
            "unbounded gap: {} chars",
            line.chars().count()
        );
    }
}
