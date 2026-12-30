//! Token-lean AI-compact CLI output renderers (`--ai`) following the
//! GTFO Agent-Readable CLI Output Standard v1.0 (`@squiz` header + `#section[shown/total]` TSV +
//! optional `> omitted=N next="..."` receipt, zero ANSI, single-line sanitization).

use std::fmt::Write as _;

use crate::pages::word_count;
use crate::types::DocumentOutput;

/// Default row cap in `--ai` mode (`--top 0` disables capping).
pub const DEFAULT_AI_TOP: usize = 25;

/// Resolve the effective row limit for `--ai` tables (`Some(0)` means uncapped).
#[inline]
pub fn effective_top(top: Option<usize>, total: usize) -> usize {
    match top {
        Some(0) => total,
        Some(n) => n.min(total),
        None => DEFAULT_AI_TOP.min(total),
    }
}

#[inline]
fn finite_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Strips ANSI CSI/OSC escape sequences and collapses `\t`, `\r`, `\n`, and control bytes
/// into a single ASCII space so untrusted document text or paths can never spoof TSV columns
/// or inject terminal chrome.
pub fn sanitize_single_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut last_was_space = false;

    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
            if !out.is_empty() && !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
            continue;
        }

        if ch == '\t' || ch == '\r' || ch == '\n' || ch.is_control() || ch == ' ' {
            if !out.is_empty() && !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        } else {
            out.push(ch);
            last_was_space = false;
        }
    }

    while out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Sanitizes a TSV cell and applies 60/40 middle-truncation (`head~tail`) if it exceeds `max_chars`.
/// Empty cells emit `-`.
pub fn format_tsv_cell(raw: &str, max_chars: usize) -> String {
    let clean = sanitize_single_line(raw);
    if clean.is_empty() {
        return "-".to_string();
    }
    middle_truncate_clean(&clean, max_chars)
}

/// Sanitizes a `@squiz` scalar token (`k=v`) by replacing whitespace with `_` and applying
/// 60/40 middle-truncation (`head~tail`). Empty values emit `-`.
pub fn format_scalar(raw: &str, max_chars: usize) -> String {
    let clean = sanitize_single_line(raw);
    if clean.is_empty() {
        return "-".to_string();
    }
    let no_spaces = clean.replace(' ', "_");
    middle_truncate_clean(&no_spaces, max_chars)
}

fn middle_truncate_clean(clean: &str, max_chars: usize) -> String {
    let total = clean.chars().count();
    if total <= max_chars {
        return clean.to_string();
    }
    if max_chars == 0 {
        return String::new();
    }
    if max_chars == 1 {
        return "~".to_string();
    }
    let budget = max_chars - 1;
    let head_len = (budget * 6) / 10;
    let tail_len = budget - head_len;
    let skip_len = total - head_len - tail_len;

    let mut out = String::with_capacity(max_chars + 4);
    let mut iter = clean.chars();
    for _ in 0..head_len {
        if let Some(ch) = iter.next() {
            out.push(ch);
        }
    }
    out.push('~');
    for ch in iter.skip(skip_len) {
        out.push(ch);
    }
    out
}

/// Format a single-line stderr error in `--ai` mode (`!err squiz: <cause> [hint: <fix>]`).
pub fn format_ai_error(cause: &str, hint: Option<&str>) -> String {
    let clean_cause = format_tsv_cell(cause, 240);
    match hint.map(sanitize_single_line).filter(|h| !h.is_empty()) {
        Some(h) => format!(
            "!err squiz: {clean_cause} [hint: {}]",
            middle_truncate_clean(&h, 120)
        ),
        None => format!("!err squiz: {clean_cause}"),
    }
}

/// Render `squiz init --ai` single-line receipt.
pub fn render_init_ai(out_path: &str, bytes: usize) -> String {
    format!(
        "@squiz cmd=init status=ok out={} bytes={}\n",
        format_scalar(out_path, 96),
        bytes
    )
}

/// Render `squiz status --ai` from the daemon `/health` JSON response.
pub fn render_status_ai(v: &serde_json::Value) -> String {
    let ok = v["ok"].as_bool().unwrap_or(false);
    let status = v["status"].as_str().unwrap_or("unknown");
    let service = v["service"].as_str().unwrap_or("-");
    let engine = v["engine"].as_str().unwrap_or("-");
    let compute = v["compute"].as_str().unwrap_or("-");
    let models_loaded = v["ocr_models_loaded"].as_bool().unwrap_or(false);
    let active_jobs = v["active_jobs"].as_u64().unwrap_or(0);
    let uptime_s = finite_f64(v["uptime_seconds"].as_f64().unwrap_or(0.0));
    let max_file_bytes = v["max_file_bytes"].as_u64().unwrap_or(0);
    let max_mib = max_file_bytes as f64 / (1024.0 * 1024.0);
    let max_pages = v["max_pdf_pages"].as_u64().unwrap_or(0);

    format!(
        "@squiz cmd=status ok={} status={} service={} engine={} compute={} models_loaded={} active_jobs={} uptime_s={:.1} max_mib={:.1} max_pages={}\n",
        ok,
        format_scalar(status, 24),
        format_scalar(service, 24),
        format_scalar(engine, 48),
        format_scalar(compute, 48),
        u8::from(models_loaded),
        active_jobs,
        uptime_s,
        max_mib,
        max_pages,
    )
}

/// Single test fixture result for `squiz selftest --ai`.
#[derive(Debug, Clone)]
pub struct SelftestAiRow {
    pub source: &'static str,
    pub file: String,
    pub status: &'static str,
    pub pages: usize,
    pub words: usize,
    pub method: String,
    pub ms: u64,
    pub detail: String,
}

/// Render `squiz selftest --ai` output.
pub fn render_selftest_ai(
    local_dir: &str,
    elapsed_ms: u64,
    rows: &[SelftestAiRow],
    top: Option<usize>,
) -> String {
    let mut out = String::with_capacity(512);
    let passed = rows.iter().filter(|r| r.status == "PASS").count();
    let failed = rows.len().saturating_sub(passed);
    let overall = if failed == 0 { "pass" } else { "fail" };

    let _ = writeln!(
        out,
        "@squiz cmd=selftest status={} passed={} failed={} total={} ms={} local_dir={}",
        overall,
        passed,
        failed,
        rows.len(),
        elapsed_ms,
        format_scalar(local_dir, 96)
    );

    if !rows.is_empty() {
        let shown = effective_top(top, rows.len());
        let _ = writeln!(
            out,
            "#tests[{shown}/{}]\tsource\tfile\tstatus\tpages\twords\tmethod\tms\tdetail",
            rows.len()
        );
        for r in rows.iter().take(shown) {
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.source,
                format_tsv_cell(&r.file, 64),
                r.status,
                r.pages,
                r.words,
                format_tsv_cell(&r.method, 24),
                r.ms,
                format_tsv_cell(&r.detail, 80),
            );
        }
        let omitted = rows.len().saturating_sub(shown);
        if omitted > 0 {
            let _ = writeln!(
                out,
                "> omitted={omitted} next=\"squiz selftest --ai --top {}\"",
                rows.len()
            );
        }
    }

    out
}

/// Render single-file `squiz convert <file> --ai` telemetry + bounded pages/TOC/chunks/boxes tables.
#[allow(clippy::too_many_arguments)]
pub fn render_convert_ai(
    filename: &str,
    input_bytes: usize,
    sha256: &str,
    res: &DocumentOutput,
    latency_ms: u64,
    include_chunks: bool,
    include_boxes: bool,
    top: Option<usize>,
) -> String {
    let mut out = String::with_capacity(1024);
    let chars = res.markdown.chars().count();
    let words = word_count(&res.markdown);
    let input_kib = input_bytes as f64 / 1024.0;
    let conf_str = res
        .avg_confidence
        .map(|c| format!("{:.2}", finite_f64(c)))
        .unwrap_or_else(|| "-".to_string());
    let short_sha: String = sha256.chars().take(12).collect();
    let title_str = res
        .title
        .as_deref()
        .map(|t| format_scalar(t, 64))
        .unwrap_or_else(|| "-".to_string());
    let file_scalar = format_scalar(filename, 64);

    // 1. Single-line `@squiz` document summary header
    let _ = writeln!(
        out,
        "@squiz cmd=convert file={} ext={} method={} pages={}/{} input_kib={:.1} chars={} words={} conf={} ms={} sha256={} title={}",
        file_scalar,
        format_scalar(&res.detected_ext, 16),
        format_scalar(&res.method, 24),
        res.processed_pages,
        res.total_pages,
        input_kib,
        chars,
        words,
        conf_str,
        latency_ms,
        if short_sha.is_empty() { "-" } else { &short_sha },
        title_str,
    );

    // 2. Bounded per-page telemetry table
    if !res.pages.is_empty() {
        let total_pages = res.pages.len();
        let shown = effective_top(top, total_pages);
        let _ = writeln!(
            out,
            "#pages[{shown}/{total_pages}]\tpage\tmethod\twords\tchars\tconf\tpreview"
        );
        for p in res.pages.iter().take(shown) {
            let p_conf = p
                .confidence
                .map(|c| format!("{:.2}", finite_f64(c)))
                .unwrap_or_else(|| "-".to_string());
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}",
                p.page,
                format_tsv_cell(&p.method, 24),
                p.words,
                p.chars,
                p_conf,
                format_tsv_cell(&p.markdown, 96),
            );
        }
        let omitted = total_pages.saturating_sub(shown);
        if omitted > 0 {
            let _ = writeln!(
                out,
                "> omitted={omitted} next=\"squiz convert {file_scalar} --ai --top {total_pages}\""
            );
        }
    }

    // 3. Heading TOC table when headings exist
    let toc = scribbly_md::extract_toc(&res.markdown);
    if !toc.is_empty() {
        let total_toc = toc.len();
        let shown = effective_top(top, total_toc);
        let _ = writeln!(out, "#toc[{shown}/{total_toc}]\tlevel\theading");
        for entry in toc.iter().take(shown) {
            let _ = writeln!(
                out,
                "h{}\t{}",
                entry.level,
                format_tsv_cell(&entry.text, 80)
            );
        }
        let omitted = total_toc.saturating_sub(shown);
        if omitted > 0 {
            let _ = writeln!(
                out,
                "> omitted={omitted} next=\"squiz convert {file_scalar} --ai --top {total_toc}\""
            );
        }
    }

    // 4. Optional RAG chunks table (`--chunks`)
    if include_chunks {
        let chunks = scribbly_md::chunk_markdown(&res.markdown, 1200);
        if !chunks.is_empty() {
            let total_chunks = chunks.len();
            let shown = effective_top(top, total_chunks);
            let _ = writeln!(
                out,
                "#chunks[{shown}/{total_chunks}]\tidx\tchars\theading\tpreview"
            );
            for ch in chunks.iter().take(shown) {
                let heading = ch.heading_path.join(" > ");
                let _ = writeln!(
                    out,
                    "{}\t{}\t{}\t{}",
                    ch.index,
                    ch.char_len,
                    format_tsv_cell(&heading, 48),
                    format_tsv_cell(&ch.plain_text, 96),
                );
            }
            let omitted = total_chunks.saturating_sub(shown);
            if omitted > 0 {
                let _ = writeln!(
                    out,
                    "> omitted={omitted} next=\"squiz convert {file_scalar} --ai --chunks --top {total_chunks}\""
                );
            }
        }
    }

    // 5. Optional OCR bounding boxes table (`--boxes`)
    if include_boxes {
        let mut flat_boxes: Vec<(usize, &crate::types::OcrBoxOut)> = Vec::new();
        for p in &res.pages {
            if let Some(ref boxes) = p.boxes {
                for b in boxes {
                    flat_boxes.push((p.page, b));
                }
            }
        }
        if !flat_boxes.is_empty() {
            let total_boxes = flat_boxes.len();
            let shown = effective_top(top, total_boxes);
            let _ = writeln!(
                out,
                "#boxes[{shown}/{total_boxes}]\tpage\tconf\tbbox_px\ttext"
            );
            for &(page, b) in flat_boxes.iter().take(shown) {
                let _ = writeln!(
                    out,
                    "{}\t{:.2}\t{:.0},{:.0},{:.0},{:.0}\t{}",
                    page,
                    finite_f64(f64::from(b.confidence)),
                    finite_f64(f64::from(b.x1)),
                    finite_f64(f64::from(b.y1)),
                    finite_f64(f64::from(b.x2)),
                    finite_f64(f64::from(b.y2)),
                    format_tsv_cell(&b.text, 64),
                );
            }
            let omitted = total_boxes.saturating_sub(shown);
            if omitted > 0 {
                let _ = writeln!(
                    out,
                    "> omitted={omitted} next=\"squiz convert {file_scalar} --ai --boxes --top {total_boxes}\""
                );
            }
        }
    }

    out
}

/// Per-file outcome row for batch `squiz convert <dir> --out-dir <out> --ai`.
#[derive(Debug, Clone)]
pub struct BatchAiRow {
    pub file: String,
    pub status: &'static str,
    pub ext: String,
    pub pages: usize,
    pub words: usize,
    pub ms: u64,
    pub detail: String,
}

/// Render batch directory conversion summary in `--ai` mode.
#[allow(clippy::too_many_arguments)]
pub fn render_convert_batch_ai(
    src_dir: &str,
    out_dir: &str,
    workers: usize,
    converted: usize,
    cached: usize,
    unsupported: usize,
    failed: usize,
    elapsed_ms: u64,
    rows: &[BatchAiRow],
    top: Option<usize>,
) -> String {
    let mut out = String::with_capacity(512);
    let total = rows.len();
    let overall = if failed == 0 { "ok" } else { "fail" };

    let _ = writeln!(
        out,
        "@squiz cmd=convert-batch status={} dir={} out_dir={} workers={} total={} converted={} cached={} unsupported={} failed={} ms={}",
        overall,
        format_scalar(src_dir, 64),
        format_scalar(out_dir, 64),
        workers,
        total,
        converted,
        cached,
        unsupported,
        failed,
        elapsed_ms,
    );

    if !rows.is_empty() {
        let shown = effective_top(top, total);
        let _ = writeln!(
            out,
            "#files[{shown}/{total}]\tfile\tstatus\text\tpages\twords\tms\tdetail"
        );
        for r in rows.iter().take(shown) {
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                format_tsv_cell(&r.file, 64),
                r.status,
                format_tsv_cell(&r.ext, 16),
                r.pages,
                r.words,
                r.ms,
                format_tsv_cell(&r.detail, 80),
            );
        }
        let omitted = total.saturating_sub(shown);
        if omitted > 0 {
            let _ = writeln!(
                out,
                "> omitted={omitted} next=\"squiz convert {} --out-dir {} --ai --top {total}\"",
                format_scalar(src_dir, 48),
                format_scalar(out_dir, 48),
            );
        }
    }

    out
}

/// Artifact row for `squiz setup --ai`.
#[derive(Debug, Clone)]
pub struct SetupArtifactAiRow {
    pub kind: &'static str,
    pub name: String,
    pub sha256_pinned: bool,
    pub status: &'static str,
    pub url: String,
}

/// Render `squiz setup --ai` output (`--dry-run` or apply).
#[allow(clippy::too_many_arguments)]
pub fn render_setup_ai(
    dry_run: bool,
    os: &str,
    arch: &str,
    lang: &str,
    dir: &str,
    ort_version: &str,
    pdfium_version: &str,
    rows: &[SetupArtifactAiRow],
) -> String {
    let mut out = String::with_capacity(512);
    let _ = writeln!(
        out,
        "@squiz cmd=setup mode={} os={} arch={} lang={} dir={} ort={} pdfium={} artifacts={}",
        if dry_run { "dry-run" } else { "apply" },
        format_scalar(os, 24),
        format_scalar(arch, 24),
        format_scalar(lang, 24),
        format_scalar(dir, 64),
        format_scalar(ort_version, 24),
        format_scalar(pdfium_version, 32),
        rows.len(),
    );

    if !rows.is_empty() {
        let total = rows.len();
        let _ = writeln!(
            out,
            "#artifacts[{total}/{total}]\tkind\tname\tpin\tstatus\turl"
        );
        for r in rows {
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}",
                r.kind,
                format_tsv_cell(&r.name, 32),
                if r.sha256_pinned {
                    "sha256"
                } else {
                    "unpinned"
                },
                r.status,
                format_tsv_cell(&r.url, 96),
            );
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{OcrBoxOut, PageResult};

    fn assert_tsv_well_formed(output: &str) {
        assert!(
            !output.contains('\x1b'),
            "output must not contain ANSI escapes"
        );
        let mut expected_cols: Option<usize> = None;
        for line in output.lines() {
            if line.starts_with('@') || line.starts_with('>') {
                expected_cols = None;
                continue;
            }
            if let Some(rest) = line.strip_prefix('#') {
                let mut parts = rest.split('\t');
                let _header_meta = parts.next().expect("section header");
                let cols = parts.count();
                assert!(
                    cols > 0,
                    "schema header must have tab-delimited columns: {line}"
                );
                expected_cols = Some(cols);
                continue;
            }
            if let Some(cols) = expected_cols {
                assert_eq!(
                    line.split('\t').count(),
                    cols,
                    "data row column count mismatch: {line}"
                );
            }
        }
    }

    #[test]
    fn sanitizes_control_bytes_tabs_newlines_ansi_and_empty_cells() {
        let raw = "\x1b[33mWARN\x1b[0m\tfoo\r\nbar\x00\x07baz";
        assert_eq!(format_tsv_cell(raw, 128), "WARN foo bar baz");
        assert_eq!(format_tsv_cell("", 32), "-");
        assert_eq!(format_tsv_cell(" \t\r\n\x00 ", 32), "-");
    }

    #[test]
    fn middle_truncates_60_40_head_tilde_tail() {
        let s = "/home/operator/documents/2026/quarterly/financial-statement-final.pdf";
        let cut = format_tsv_cell(s, 30);
        assert_eq!(cut.chars().count(), 30);
        let (head, tail) = cut.split_once('~').expect("middle tilde");
        assert_eq!(head.chars().count(), 17);
        assert_eq!(tail.chars().count(), 12);
        assert!(head.starts_with("/home/operator/do"));
        assert!(tail.ends_with("nt-final.pdf"));
    }

    #[test]
    fn formats_single_line_ai_stderr_error() {
        let err = format_ai_error(
            "\x1b[31mFailed\x1b[0m reading\tfile.pdf\r\npermission denied",
            Some("check --lib-dir\npath"),
        );
        assert!(!err.contains('\n'));
        assert!(!err.contains('\t'));
        assert!(!err.contains('\x1b'));
        assert_eq!(
            err,
            "!err squiz: Failed reading file.pdf permission denied [hint: check --lib-dir path]"
        );
    }

    #[test]
    fn renders_status_and_init_receipts() {
        let health = serde_json::json!({
            "ok": true,
            "status": "ok",
            "service": "squiz",
            "engine": "pdfium+onnx-ppocr",
            "compute": "cpu/xnnpack (avx2)",
            "ocr_models_loaded": true,
            "active_jobs": 2,
            "uptime_seconds": 123.456,
            "max_file_bytes": 52_428_800,
            "max_pdf_pages": 250
        });
        let status_out = render_status_ai(&health);
        assert_eq!(
            status_out,
            "@squiz cmd=status ok=true status=ok service=squiz engine=pdfium+onnx-ppocr compute=cpu/xnnpack_(avx2) models_loaded=1 active_jobs=2 uptime_s=123.5 max_mib=50.0 max_pages=250\n"
        );
        let init_out = render_init_ai("/tmp/squiz.toml", 2048);
        assert_eq!(
            init_out,
            "@squiz cmd=init status=ok out=/tmp/squiz.toml bytes=2048\n"
        );
    }

    #[test]
    fn renders_convert_ai_with_truncation_omission_toc_chunks_and_boxes() {
        let pages: Vec<PageResult> = (1..=30)
            .map(|p| PageResult {
                page: p,
                method: "native_pdf".to_string(),
                chars: 120,
                words: 20,
                confidence: Some(0.9876),
                markdown: format!("# Section {p}\nBody\ttext for page {p}"),
                boxes: if p == 1 {
                    Some(vec![OcrBoxOut {
                        text: "Header\tline\n1".to_string(),
                        x1: 10.4,
                        y1: 20.6,
                        x2: 100.2,
                        y2: 40.9,
                        confidence: 0.964,
                    }])
                } else {
                    None
                },
            })
            .collect();
        let combined_md = pages
            .iter()
            .map(|p| p.markdown.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let doc = DocumentOutput {
            markdown: combined_md,
            pages,
            total_pages: 30,
            processed_pages: 30,
            method: "native_pdf".to_string(),
            avg_confidence: Some(0.9876),
            detected_ext: ".pdf".to_string(),
            title: Some("Annual\nReport\t2026".to_string()),
        };

        let capped = render_convert_ai(
            "annual report.pdf",
            20_480,
            "abcdef1234567890",
            &doc,
            42,
            true,
            true,
            None,
        );
        assert_tsv_well_formed(&capped);
        assert!(capped.starts_with(
            "@squiz cmd=convert file=annual_report.pdf ext=.pdf method=native_pdf pages=30/30 input_kib=20.0 "
        ));
        assert!(capped.contains("conf=0.99 ms=42 sha256=abcdef123456 title=Annual_Report_2026\n"));
        assert!(capped.contains("#pages[25/30]\tpage\tmethod\twords\tchars\tconf\tpreview\n"));
        assert!(
            capped.contains("> omitted=5 next=\"squiz convert annual_report.pdf --ai --top 30\"\n")
        );
        assert!(capped.contains("#toc[25/30]\tlevel\theading\n"));
        assert!(capped.contains("#chunks["));
        assert!(capped.contains("#boxes[1/1]\tpage\tconf\tbbox_px\ttext\n"));
        assert!(capped.contains("1\t0.96\t10,21,100,41\tHeader line 1\n"));

        // `--top 0` disables cap
        let uncapped = render_convert_ai(
            "annual.pdf",
            20_480,
            "abcdef1234567890",
            &doc,
            42,
            false,
            false,
            Some(0),
        );
        assert_tsv_well_formed(&uncapped);
        assert!(uncapped.contains("#pages[30/30]\tpage\tmethod\twords\tchars\tconf\tpreview\n"));
        assert!(!uncapped.contains("> omitted="));
    }

    #[test]
    fn renders_empty_batch_selftest_and_setup_receipts() {
        let empty_batch = render_convert_batch_ai("./docs", "./out", 4, 0, 0, 0, 0, 3, &[], None);
        assert_eq!(
            empty_batch,
            "@squiz cmd=convert-batch status=ok dir=./docs out_dir=./out workers=4 total=0 converted=0 cached=0 unsupported=0 failed=0 ms=3\n"
        );

        let empty_self = render_selftest_ai("local-tests", 1, &[], None);
        assert_eq!(
            empty_self,
            "@squiz cmd=selftest status=pass passed=0 failed=0 total=0 ms=1 local_dir=local-tests\n"
        );

        let batch_rows: Vec<BatchAiRow> = (0..4)
            .map(|i| BatchAiRow {
                file: format!("dir/doc_{i}.html"),
                status: if i == 3 { "FAIL" } else { "OK" },
                ext: ".html".to_string(),
                pages: 1,
                words: 15,
                ms: 2,
                detail: if i == 3 {
                    "bad\tinput\nerror".to_string()
                } else {
                    String::new()
                },
            })
            .collect();
        let batch_out =
            render_convert_batch_ai("./docs", "./out", 2, 3, 0, 0, 1, 12, &batch_rows, Some(2));
        assert_tsv_well_formed(&batch_out);
        assert!(batch_out.contains("#files[2/4]\tfile\tstatus\text\tpages\twords\tms\tdetail\n"));
        assert!(batch_out.contains("dir/doc_0.html\tOK\t.html\t1\t15\t2\t-\n"));
        assert!(batch_out
            .contains("> omitted=2 next=\"squiz convert ./docs --out-dir ./out --ai --top 4\"\n"));

        let setup_out = render_setup_ai(
            true,
            "linux",
            "aarch64",
            "en",
            "/opt/squiz",
            "1.31.1",
            "chromium/8230",
            &[SetupArtifactAiRow {
                kind: "lib",
                name: "libonnxruntime.so".to_string(),
                sha256_pinned: true,
                status: "planned",
                url: "https://example.com/ort.tgz".to_string(),
            }],
        );
        assert_tsv_well_formed(&setup_out);
        assert!(setup_out.contains("#artifacts[1/1]\tkind\tname\tpin\tstatus\turl\n"));
    }
}
