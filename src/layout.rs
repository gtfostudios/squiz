//! Pure-Rust document layout analysis: recursive XY-Cut multi-column reading order
//! and native column-aligned GFM table detection.
//!
//! Shared by both `pdf.rs` (PDFium text runs) and `ocr_engine.rs` (recognized OCR boxes).

/// A positioned text element in top-down page coordinates (`y1 < y2`, `x1 < x2`).
#[derive(Debug, Clone)]
pub struct LayoutBox {
    pub id: usize,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl LayoutBox {
    #[inline]
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    #[inline]
    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    #[inline]
    pub fn y_mid(&self) -> f32 {
        (self.y1 + self.y2) * 0.5
    }
}

/// Partition boxes into reading-order groups (columns/regions) using recursive XY-Cut
/// whitespace-gutter detection.
///
/// When `single_column` is true, returns all box IDs in a single group sorted top-to-bottom.
/// Otherwise, splits horizontally across wide vertical whitespace gutters (leaving full-width
/// header/footer banners intact above/below the column split).
pub fn segment_reading_order(boxes: &[LayoutBox], single_column: bool) -> Vec<Vec<usize>> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let all_ids: Vec<usize> = (0..boxes.len()).collect();
    if single_column || boxes.len() < 4 {
        return vec![all_ids];
    }

    let mut heights: Vec<f32> = boxes.iter().map(LayoutBox::height).collect();
    heights.sort_by(|a, b| a.total_cmp(b));
    let median_h = heights[heights.len() / 2].max(8.0);

    let mut groups: Vec<Vec<usize>> = Vec::new();
    xy_cut_recursive(boxes, &all_ids, median_h, 0, &mut groups);
    groups
}

fn xy_cut_recursive(
    boxes: &[LayoutBox],
    indices: &[usize],
    median_h: f32,
    depth: usize,
    out: &mut Vec<Vec<usize>>,
) {
    if indices.len() < 4 || depth >= 4 {
        out.push(indices.to_vec());
        return;
    }

    // 1. Compute region bounding box
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &i in indices {
        let b = &boxes[i];
        min_x = min_x.min(b.x1);
        max_x = max_x.max(b.x2);
        min_y = min_y.min(b.y1);
        max_y = max_y.max(b.y2);
    }
    let region_w = max_x - min_x;
    if region_w < median_h * 10.0 {
        out.push(indices.to_vec());
        return;
    }

    // 2. First check for a clean full-region vertical whitespace gutter,
    //    unless the region is a row-aligned table that should stay intact for GFM recovery.
    if let Some(split_x) = find_vertical_gutter(boxes, indices, min_x, max_x, median_h) {
        if !looks_like_aligned_table(boxes, indices, split_x, min_x, max_x, median_h) {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for &i in indices {
                if (boxes[i].x1 + boxes[i].x2) * 0.5 < split_x {
                    left.push(i);
                } else {
                    right.push(i);
                }
            }
            if left.len() >= 2 && right.len() >= 2 {
                xy_cut_recursive(boxes, &left, median_h, depth + 1, out);
                xy_cut_recursive(boxes, &right, median_h, depth + 1, out);
                return;
            }
        }
    }

    // 3. Otherwise, peel off full-width horizontal bands (e.g. a title banner above 2 columns)
    //    and re-try vertical column splitting on each vertical band.
    if let Some((split_y, top, bottom)) =
        find_horizontal_band_split(boxes, indices, min_x, max_x, median_h)
    {
        let _ = split_y;
        xy_cut_recursive(boxes, &top, median_h, depth + 1, out);
        xy_cut_recursive(boxes, &bottom, median_h, depth + 1, out);
        return;
    }

    out.push(indices.to_vec());
}

/// Find the widest empty vertical gutter strictly inside the middle 70% of `[min_x, max_x]`
/// that cleanly separates >= 2 multi-line column clusters without slicing through any box.
fn find_vertical_gutter(
    boxes: &[LayoutBox],
    indices: &[usize],
    min_x: f32,
    max_x: f32,
    median_h: f32,
) -> Option<f32> {
    let region_w = max_x - min_x;
    // Merge x-intervals of all boxes in this region
    let mut intervals: Vec<(f32, f32)> = indices
        .iter()
        .map(|&i| (boxes[i].x1, boxes[i].x2))
        .collect();
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut merged: Vec<(f32, f32)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + 1.0 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    if merged.len() < 2 {
        return None;
    }

    let min_gutter = (median_h * 1.6).max(16.0);
    let left_bound = min_x + region_w * 0.15;
    let right_bound = max_x - region_w * 0.15;

    let mut best_gap = 0.0f32;
    let mut best_mid = None;

    for pair in merged.windows(2) {
        let gap_start = pair[0].1;
        let gap_end = pair[1].0;
        let gap = gap_end - gap_start;
        let mid = (gap_start + gap_end) * 0.5;
        if gap >= min_gutter && mid >= left_bound && mid <= right_bound && gap > best_gap {
            // Verify both sides have at least 2 distinct vertical lines (avoids splitting a 1-line table)
            let left_lines = count_distinct_lines(boxes, indices, |b| b.x2 <= mid);
            let right_lines = count_distinct_lines(boxes, indices, |b| b.x1 >= mid);
            if left_lines >= 2 && right_lines >= 2 {
                best_gap = gap;
                best_mid = Some(mid);
            }
        }
    }

    best_mid
}

/// Detect whether a region with a vertical gutter is actually a row-aligned table rather than
/// multi-column flowing prose. Prevents XY-Cut from slicing wide-gutter PDF tables vertically.
fn looks_like_aligned_table(
    boxes: &[LayoutBox],
    indices: &[usize],
    split_x: f32,
    min_x: f32,
    max_x: f32,
    median_h: f32,
) -> bool {
    let region_w = max_x - min_x;
    if region_w <= 1.0 || indices.len() < 4 {
        return false;
    }

    // 1. Group boxes into horizontal visual rows by baseline proximity
    let mut sorted: Vec<&LayoutBox> = indices.iter().map(|&i| &boxes[i]).collect();
    sorted.sort_by(|a, b| a.y_mid().total_cmp(&b.y_mid()).then_with(|| a.x1.total_cmp(&b.x1)));

    let y_tol = (median_h * 0.5).max(4.0);
    let mut rows: Vec<Vec<&LayoutBox>> = Vec::new();
    for b in sorted {
        if let Some(last) = rows.last_mut() {
            if (b.y_mid() - last[0].y_mid()).abs() <= y_tol {
                last.push(b);
                continue;
            }
        }
        rows.push(vec![b]);
    }
    if rows.len() < 2 {
        return false;
    }

    // 2. Measure cross-gutter baseline synchronization and cell compactness
    let col_gap_thresh = (median_h * 1.6).max(16.0);
    let mut shared_rows = 0usize;
    let mut total_cell_w = 0.0f32;
    let mut cell_widths: Vec<f32> = Vec::new();
    let mut row_bands: Vec<(f32, f32)> = Vec::new();

    for row in &rows {
        let mut r = row.clone();
        r.sort_by(|a, b| a.x1.total_cmp(&b.x1));
        let has_left = r.iter().any(|b| b.x2 <= split_x);
        let has_right = r.iter().any(|b| b.x1 >= split_x);
        if !(has_left && has_right) {
            continue;
        }
        shared_rows += 1;

        // Merge closely spaced words on the same row into logical cell spans
        let mut cells: Vec<(f32, f32)> = Vec::new();
        for b in r {
            if let Some(last) = cells.last_mut() {
                if b.x1 - last.1 < col_gap_thresh {
                    last.1 = last.1.max(b.x2);
                    continue;
                }
            }
            cells.push((b.x1, b.x2));
        }

        for &(cx1, cx2) in &cells {
            let cw = (cx2 - cx1).max(0.0);
            total_cell_w += cw;
            cell_widths.push(cw);
            if let Some(band) = row_bands
                .iter_mut()
                .find(|(bx1, bx2)| cx1 <= *bx2 + 12.0 && cx2 >= *bx1 - 12.0)
            {
                band.0 = band.0.min(cx1);
                band.1 = band.1.max(cx2);
            } else {
                row_bands.push((cx1, cx2));
            }
        }
    }

    if shared_rows < 2 || cell_widths.is_empty() {
        return false;
    }
    let sync_ratio = shared_rows as f32 / rows.len() as f32;
    if sync_ratio < 0.65 {
        return false;
    }

    // Merge overlapping column X-bands across shared rows
    row_bands.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged_bands: Vec<(f32, f32)> = Vec::new();
    for (s, e) in row_bands {
        if let Some(last) = merged_bands.last_mut() {
            if s <= last.1 + 8.0 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged_bands.push((s, e));
    }

    cell_widths.sort_by(|a, b| a.total_cmp(b));
    let median_cell_w = cell_widths[cell_widths.len() / 2];
    let avg_fill_ratio = (total_cell_w / shared_rows as f32) / region_w;

    // 3. Distinguish tables from 2-column flowing prose:
    //    - 3..=12 aligned column bands with compact cells/whitespace are tables.
    //    - 2 aligned column bands are tables when cells are short or sparse (filled <= 65%
    //      or median cell width <= 10 * median_h), unlike wide wrapped prose columns (~75-90% fill).
    if (3..=12).contains(&merged_bands.len()) {
        return avg_fill_ratio <= 0.72 || median_cell_w <= median_h * 12.0;
    }
    merged_bands.len() == 2 && (avg_fill_ratio <= 0.65 || median_cell_w <= median_h * 10.0)
}

/// Find a horizontal split that separates full-width banner/header blocks from multi-column body blocks.
fn find_horizontal_band_split(
    boxes: &[LayoutBox],
    indices: &[usize],
    min_x: f32,
    max_x: f32,
    median_h: f32,
) -> Option<(f32, Vec<usize>, Vec<usize>)> {
    let region_w = max_x - min_x;
    let mid_x = min_x + region_w * 0.5;

    // Identify boxes that span across the center (wider than 55% of region or crossing center)
    let mut y_intervals: Vec<(f32, f32, bool)> = indices
        .iter()
        .map(|&i| {
            let b = &boxes[i];
            let spans_center = b.x1 < mid_x && b.x2 > mid_x && b.width() > region_w * 0.35;
            (b.y1, b.y2, spans_center)
        })
        .collect();
    y_intervals.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Only attempt horizontal band peeling if at least one box spans center AND others do not
    if !y_intervals.iter().any(|x| x.2) || y_intervals.iter().all(|x| x.2) {
        return None;
    }

    // Look for a clean Y gap between a center-spanning band and a non-spanning band
    let mut cur_max_y = y_intervals[0].1;
    let mut cur_has_span = y_intervals[0].2;

    for &(y1, y2, spans) in y_intervals.iter().skip(1) {
        if y1 >= cur_max_y - (median_h * 0.15) && spans != cur_has_span {
            let split_y = (cur_max_y + y1) * 0.5;
            let mut top = Vec::new();
            let mut bottom = Vec::new();
            for &i in indices {
                if boxes[i].y_mid() < split_y {
                    top.push(i);
                } else {
                    bottom.push(i);
                }
            }
            if !top.is_empty() && !bottom.is_empty() {
                return Some((split_y, top, bottom));
            }
        }
        cur_max_y = cur_max_y.max(y2);
        cur_has_span = cur_has_span || spans;
    }

    None
}

fn count_distinct_lines<F>(boxes: &[LayoutBox], indices: &[usize], pred: F) -> usize
where
    F: Fn(&LayoutBox) -> bool,
{
    let mut ys: Vec<f32> = indices
        .iter()
        .map(|&i| &boxes[i])
        .filter(|b| pred(b))
        .map(LayoutBox::y_mid)
        .collect();
    if ys.is_empty() {
        return 0;
    }
    ys.sort_by(|a, b| a.total_cmp(b));
    let mut lines = 1usize;
    let mut last_y = ys[0];
    for y in ys.into_iter().skip(1) {
        if (y - last_y).abs() > 6.0 {
            lines += 1;
            last_y = y;
        }
    }
    lines
}

/// A cell span on a single visual line (used for native PDF table recovery).
#[derive(Debug, Clone)]
pub struct LineCell {
    pub x1: f32,
    pub x2: f32,
    pub text: String,
}

/// Group horizontally separated spans on a line into candidate table cells.
/// Two runs belong to different cells when the gap between them exceeds `col_gap_thresh`.
pub fn split_line_into_cells(runs: &[(f32, f32, &str)], col_gap_thresh: f32) -> Vec<LineCell> {
    if runs.is_empty() {
        return Vec::new();
    }
    let mut cells: Vec<LineCell> = Vec::new();
    for &(x1, x2, text) in runs {
        if let Some(last) = cells.last_mut() {
            if x1 - last.x2 < col_gap_thresh {
                if !last.text.is_empty() && !text.is_empty() {
                    last.text.push(' ');
                }
                last.text.push_str(text);
                last.x2 = last.x2.max(x2);
                continue;
            }
        }
        cells.push(LineCell {
            x1,
            x2,
            text: text.to_string(),
        });
    }
    cells
}

/// Check if a sequence of multi-cell rows shares aligned column X-bands and render as a GFM table.
/// Returns `None` if fewer than 2 rows or columns do not align consistently.
pub fn try_render_aligned_table(rows: &[Vec<LineCell>]) -> Option<String> {
    if rows.len() < 2 {
        return None;
    }
    let max_cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if !(2..=12).contains(&max_cols) {
        return None;
    }

    // Build column X-intervals from rows that have >= 2 cells
    let mut col_bands: Vec<(f32, f32)> = Vec::new();
    for row in rows {
        for cell in row {
            if let Some(band) = col_bands
                .iter_mut()
                .find(|(bx1, bx2)| cell.x1 <= *bx2 + 12.0 && cell.x2 >= *bx1 - 12.0)
            {
                band.0 = band.0.min(cell.x1);
                band.1 = band.1.max(cell.x2);
            } else {
                col_bands.push((cell.x1, cell.x2));
            }
        }
    }
    col_bands.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Merge any bands that overlapped after expansion
    let mut merged_bands: Vec<(f32, f32)> = Vec::new();
    for (s, e) in col_bands {
        if let Some(last) = merged_bands.last_mut() {
            if s <= last.1 + 8.0 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged_bands.push((s, e));
    }

    let ncols = merged_bands.len();
    if !(2..=12).contains(&ncols) {
        return None;
    }

    // Map each row's cells into the aligned column slots
    let mut grid: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    for row in rows {
        let mut grid_row = vec![String::new(); ncols];
        for cell in row {
            let mid = (cell.x1 + cell.x2) * 0.5;
            let col_idx = merged_bands
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = ((a.0 + a.1) * 0.5 - mid).abs();
                    let db = ((b.0 + b.1) * 0.5 - mid).abs();
                    da.total_cmp(&db)
                })
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            if !grid_row[col_idx].is_empty() {
                grid_row[col_idx].push(' ');
            }
            grid_row[col_idx].push_str(cell.text.trim());
        }
        grid.push(grid_row);
    }

    Some(crate::office::render_markdown_table(&grid))
}

/// Join wrapped paragraph lines while repairing line-break hyphenation (`docu-` + `ment` -> `document`).
/// Preserves real compound prefixes (`self-`, `open-`, `well-`, `multi-`, etc.) and numeric ranges.
pub fn join_paragraph_lines(lines: &[String]) -> String {
    const KEEP_HYPHEN_PREFIXES: &[&str] = &[
        "anti", "auto", "co", "cross", "e", "ex", "full", "half", "high", "in", "inter", "long",
        "low", "mid", "mini", "multi", "non", "off", "on", "open", "out", "over", "post", "pre",
        "re", "real", "self", "semi", "short", "single", "sub", "super", "two", "ultra", "under",
        "well", "zero",
    ];

    let mut out = String::new();
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if out.is_empty() {
            out.push_str(trimmed);
            continue;
        }

        if out.ends_with('-') && !out.ends_with("--") {
            let before_hyphen = &out[..out.len() - 1];
            let last_word = before_hyphen
                .rsplit(|c: char| !c.is_alphabetic())
                .next()
                .unwrap_or("");
            let next_starts_lower = trimmed
                .chars()
                .next()
                .map(|c| c.is_ascii_lowercase())
                .unwrap_or(false);
            let is_alpha_word =
                last_word.len() >= 2 && last_word.chars().all(|c| c.is_ascii_alphabetic());

            if is_alpha_word && next_starts_lower {
                if KEEP_HYPHEN_PREFIXES.contains(&last_word.to_ascii_lowercase().as_str()) {
                    // Keep the hyphen and join directly (`open-` + `source` -> `open-source`)
                    out.push_str(trimmed);
                } else {
                    out.pop();
                    out.push_str(trimmed);
                }
            } else {
                out.push(' ');
                out.push_str(trimmed);
            }
        } else {
            out.push(' ');
            out.push_str(trimmed);
        }
    }
    out
}

/// Normalize a candidate header/footer line for cross-page frequency matching
/// (collapses whitespace and replaces digits with `#`, so `Page 1 of 12` matches `Page 2 of 12`).
fn normalize_running_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut prev_space = true;
    let mut prev_digit = false;
    for ch in line.trim().chars() {
        if ch.is_ascii_digit() {
            if !prev_digit {
                out.push('#');
                prev_digit = true;
            }
            prev_space = false;
        } else if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
            prev_digit = false;
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
            prev_digit = false;
        }
    }
    out.trim().to_string()
}

/// Detect and strip repeated running headers and footers across multi-page documents (>= 3 pages).
/// Any first or last block matching >= 60% of pages (and <= 120 chars) is removed.
/// Returns the total number of stripped header/footer occurrences.
pub fn strip_running_headers_footers(pages: &mut [String]) -> usize {
    if pages.len() < 3 {
        return 0;
    }
    let threshold = ((pages.len() as f32) * 0.6).ceil() as usize;
    let threshold = threshold.max(3);

    let mut header_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut footer_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();

    for page in pages.iter() {
        let blocks: Vec<&str> = page
            .split("\n\n")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if blocks.is_empty() {
            continue;
        }
        if let Some(first) = blocks.first() {
            if first.len() <= 120 && !first.starts_with('|') {
                let norm = normalize_running_line(first);
                if !norm.is_empty() {
                    *header_counts.entry(norm).or_insert(0) += 1;
                }
            }
        }
        if blocks.len() >= 2 {
            if let Some(last) = blocks.last() {
                if last.len() <= 120 && !last.starts_with('|') {
                    let norm = normalize_running_line(last);
                    if !norm.is_empty() {
                        *footer_counts.entry(norm).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    let mut stripped = 0usize;
    for page in pages.iter_mut() {
        let mut blocks: Vec<&str> = page
            .split("\n\n")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if blocks.is_empty() {
            continue;
        }
        let mut changed = false;
        if let Some(&first) = blocks.first() {
            let norm = normalize_running_line(first);
            if header_counts.get(&norm).copied().unwrap_or(0) >= threshold {
                blocks.remove(0);
                stripped += 1;
                changed = true;
            }
        }
        if let Some(&last) = blocks.last() {
            let norm = normalize_running_line(last);
            if footer_counts.get(&norm).copied().unwrap_or(0) >= threshold {
                blocks.pop();
                stripped += 1;
                changed = true;
            }
        }
        if changed {
            *page = blocks.join("\n\n");
        }
    }
    stripped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xy_cut_separates_two_columns_below_full_width_title() {
        let boxes = vec![
            // Full-width title banner at top
            LayoutBox {
                id: 0,
                x1: 70.0,
                y1: 40.0,
                x2: 520.0,
                y2: 60.0,
            },
            // Left column (2 lines)
            LayoutBox {
                id: 1,
                x1: 70.0,
                y1: 90.0,
                x2: 260.0,
                y2: 102.0,
            },
            LayoutBox {
                id: 2,
                x1: 70.0,
                y1: 110.0,
                x2: 260.0,
                y2: 122.0,
            },
            // Right column (2 lines)
            LayoutBox {
                id: 3,
                x1: 320.0,
                y1: 90.0,
                x2: 520.0,
                y2: 102.0,
            },
            LayoutBox {
                id: 4,
                x1: 320.0,
                y1: 110.0,
                x2: 520.0,
                y2: 122.0,
            },
        ];
        let groups = segment_reading_order(&boxes, false);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0], vec![0]);
        assert_eq!(groups[1], vec![1, 2]);
        assert_eq!(groups[2], vec![3, 4]);
    }

    #[test]
    fn aligned_table_renders_gfm() {
        let r1 = split_line_into_cells(
            &[
                (50.0, 110.0, "Region"),
                (200.0, 240.0, "Units"),
                (340.0, 400.0, "Revenue"),
            ],
            20.0,
        );
        let r2 = split_line_into_cells(
            &[
                (50.0, 90.0, "APAC"),
                (200.0, 245.0, "14200"),
                (340.0, 395.0, "842000"),
            ],
            20.0,
        );
        let md = try_render_aligned_table(&[r1, r2]).expect("must detect 3-col table");
        assert!(md.contains("| Region | Units | Revenue |"));
        assert!(md.contains("| APAC | 14200 | 842000 |"));
    }

    #[test]
    fn repairs_line_wrap_hyphenation_without_breaking_compounds() {
        let joined = join_paragraph_lines(&[
            "Deterministic docu-".to_string(),
            "mentation for open-".to_string(),
            "source engines.".to_string(),
        ]);
        assert_eq!(
            joined,
            "Deterministic documentation for open-source engines."
        );

        let compound = join_paragraph_lines(&["well-".to_string(), "known tool".to_string()]);
        assert_eq!(compound, "well-known tool");

        let double_dash = join_paragraph_lines(&["foo --".to_string(), "bar".to_string()]);
        assert_eq!(double_dash, "foo -- bar");
    }

    #[test]
    fn strips_repeated_running_headers_and_footers() {
        let mut pages = vec![
            "Annual Technical Report\n\nBody of page one.\n\nPage 1 of 4".to_string(),
            "Annual Technical Report\n\nBody of page two.\n\nPage 2 of 4".to_string(),
            "Annual Technical Report\n\nBody of page three.\n\nPage 3 of 4".to_string(),
            "Annual Technical Report\n\nBody of page four.\n\nPage 4 of 4".to_string(),
        ];
        let count = strip_running_headers_footers(&mut pages);
        assert_eq!(count, 8);
        assert_eq!(pages[0], "Body of page one.");
        assert_eq!(pages[3], "Body of page four.");
    }

    #[test]
    fn table_guard_keeps_wide_gutter_three_col_table_intact() {
        // Mirrors a real PDF page with a short heading above a 3-column wide-gutter table
        let boxes = vec![
            LayoutBox { id: 0, x1: 72.0, y1: 40.0, x2: 195.0, y2: 56.0 },
            // Row 1: Region | Units | Revenue
            LayoutBox { id: 1, x1: 72.0, y1: 80.0, x2: 108.0, y2: 91.0 },
            LayoutBox { id: 2, x1: 200.0, y1: 80.0, x2: 228.0, y2: 91.0 },
            LayoutBox { id: 3, x1: 330.0, y1: 80.0, x2: 374.0, y2: 91.0 },
            // Row 2: APAC | 14200 | 842000
            LayoutBox { id: 4, x1: 72.0, y1: 100.0, x2: 102.0, y2: 111.0 },
            LayoutBox { id: 5, x1: 200.0, y1: 100.0, x2: 232.0, y2: 111.0 },
            LayoutBox { id: 6, x1: 330.0, y1: 100.0, x2: 368.0, y2: 111.0 },
            // Row 3: EMEA | 11950 | 715500
            LayoutBox { id: 7, x1: 72.0, y1: 120.0, x2: 104.0, y2: 131.0 },
            LayoutBox { id: 8, x1: 200.0, y1: 120.0, x2: 232.0, y2: 131.0 },
            LayoutBox { id: 9, x1: 330.0, y1: 120.0, x2: 368.0, y2: 131.0 },
        ];
        let groups = segment_reading_order(&boxes, false);
        assert_eq!(groups.len(), 1, "wide-gutter table must not be split into columns: {groups:?}");
    }

    #[test]
    fn table_guard_keeps_wide_gutter_two_col_key_value_table_intact() {
        let boxes = vec![
            LayoutBox { id: 0, x1: 50.0, y1: 80.0, x2: 130.0, y2: 91.0 },
            LayoutBox { id: 1, x1: 360.0, y1: 80.0, x2: 410.0, y2: 91.0 },
            LayoutBox { id: 2, x1: 50.0, y1: 100.0, x2: 125.0, y2: 111.0 },
            LayoutBox { id: 3, x1: 360.0, y1: 100.0, x2: 415.0, y2: 111.0 },
            LayoutBox { id: 4, x1: 50.0, y1: 120.0, x2: 135.0, y2: 131.0 },
            LayoutBox { id: 5, x1: 360.0, y1: 120.0, x2: 405.0, y2: 131.0 },
        ];
        let groups = segment_reading_order(&boxes, false);
        assert_eq!(groups.len(), 1, "wide-gutter 2-col table must stay intact: {groups:?}");
    }
}
