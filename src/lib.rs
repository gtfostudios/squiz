//! `squiz` library crate — embeddable Rust local OCR and document-to-Markdown engine.

#![forbid(unsafe_code)]

pub mod ai_render;
pub mod cli;
pub mod config;
#[allow(dead_code)]
pub(crate) mod config_audit;
#[allow(dead_code)]
pub(crate) mod config_paths;
pub mod fetcher;
pub mod html;
pub mod layout;
pub mod mcp;
pub mod ocr_engine;
pub mod office;
pub mod pages;
pub mod pdf;
#[cfg(feature = "dinkypdf-backend")]
pub mod pdf_dinkypdf;
pub mod server;
pub mod types;

use sha2::{Digest, Sha256};

use crate::html::convert_html_bytes;
use crate::ocr_engine::SquizOcr;
use crate::office::convert_office_bytes;
use crate::pages::{
    clean_markdown, detect_extension, word_count, HTML_EXTS, IMAGE_EXTS, OFFICE_EXTS, TEXT_EXTS,
};
use crate::pdf::PdfEngine;
use crate::types::{
    ConvertMetadata, ConvertMode, ConvertResponse, DocumentOutput, PageResult, SquizError,
};

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Escape a value for safe inclusion inside a double-quoted YAML scalar string.
fn yaml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let normalized = s.replace("\r\n", " ");
    for ch in normalized.chars() {
        match ch {
            '\r' | '\n' => out.push(' '),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Format YAML frontmatter block prepended to Markdown when `--frontmatter` is enabled.
pub fn format_yaml_frontmatter(
    filename: &str,
    detected_ext: &str,
    method: &str,
    pages: usize,
    words: usize,
    title: Option<&str>,
    sha256: Option<&str>,
) -> String {
    let mut lines = vec!["---".to_string()];
    if let Some(t) = title.filter(|s| !s.trim().is_empty()) {
        lines.push(format!("title: \"{}\"", yaml_escape(t.trim())));
    }
    lines.push(format!("filename: \"{}\"", yaml_escape(filename)));
    lines.push(format!("format: \"{}\"", yaml_escape(detected_ext)));
    lines.push(format!("method: \"{}\"", yaml_escape(method)));
    lines.push(format!("pages: {pages}"));
    lines.push(format!("words: {words}"));
    if let Some(h) = sha256 {
        lines.push(format!("sha256: \"{}\"", yaml_escape(h)));
    }
    lines.push("---".to_string());
    lines.join("\n")
}

#[allow(clippy::too_many_arguments)]
pub fn run_conversion(
    raw: Vec<u8>,
    filename: &str,
    content_type: Option<&str>,
    mode: ConvertMode,
    page_spec: Option<String>,
    base_url: Option<&str>,
    max_file_bytes: usize,
    single_column: bool,
    include_boxes: bool,
    ocr: &SquizOcr,
    pdf: &PdfEngine,
) -> Result<DocumentOutput, SquizError> {
    if raw.is_empty() {
        return Err(SquizError::bad_request("Input file is empty."));
    }
    if raw.len() > max_file_bytes {
        return Err(SquizError::payload_too_large(format!(
            "File exceeds maximum size of {max_file_bytes} bytes."
        )));
    }

    let ext = detect_extension(filename, content_type, &raw);
    let ext_s = ext.as_str();

    if ext_s == ".pdf" {
        return pdf.convert_pdf_bytes(raw, mode, page_spec, single_column, include_boxes);
    }
    if IMAGE_EXTS.contains(&ext_s) {
        return ocr.convert_image_bytes(&raw, ext_s, single_column, include_boxes);
    }
    if HTML_EXTS.contains(&ext_s) {
        let (md, title) = convert_html_bytes(&raw, base_url);
        let chars = md.chars().count();
        let words = word_count(&md);
        return Ok(DocumentOutput {
            markdown: md.clone(),
            pages: vec![PageResult {
                page: 1,
                method: "html_markdown".to_string(),
                chars,
                words,
                confidence: None,
                markdown: md,
                boxes: None,
            }],
            total_pages: 1,
            processed_pages: 1,
            method: "html_markdown".to_string(),
            avg_confidence: None,
            detected_ext: ext,
            title: Some(title),
        });
    }
    if OFFICE_EXTS.contains(&ext_s) {
        return convert_office_bytes(&raw, ext_s);
    }
    if TEXT_EXTS.contains(&ext_s) {
        let text = match std::str::from_utf8(&raw) {
            Ok(s) => s.to_string(),
            Err(_) => raw.iter().map(|&b| b as char).collect(),
        };
        let md = clean_markdown(&text);
        let chars = md.chars().count();
        let words = word_count(&md);
        return Ok(DocumentOutput {
            markdown: md.clone(),
            pages: vec![PageResult {
                page: 1,
                method: "plain_text".to_string(),
                chars,
                words,
                confidence: None,
                markdown: md,
                boxes: None,
            }],
            total_pages: 1,
            processed_pages: 1,
            method: "plain_text".to_string(),
            avg_confidence: None,
            detected_ext: ext,
            title: None,
        });
    }

    Err(SquizError::unsupported_media(format!(
        "Unsupported file format ({ext})"
    )))
}

#[allow(clippy::too_many_arguments)]
pub fn build_response(
    url: Option<String>,
    filename: String,
    input_bytes: usize,
    sha256: Option<String>,
    res: DocumentOutput,
    latency_ms: u64,
    include_pages: bool,
    include_chunks: bool,
    include_plain_text: bool,
    chunk_max_chars: usize,
) -> ConvertResponse {
    let chars = res.markdown.chars().count();
    let words = word_count(&res.markdown);
    let toc_entries = scribbly_md::extract_toc(&res.markdown);
    let toc = if toc_entries.is_empty() {
        None
    } else {
        Some(toc_entries)
    };
    let plain_text = if include_plain_text {
        Some(scribbly_md::extract_plain_text(&res.markdown))
    } else {
        None
    };
    let chunks = if include_chunks {
        Some(scribbly_md::chunk_markdown(&res.markdown, chunk_max_chars))
    } else {
        None
    };

    ConvertResponse {
        ok: true,
        url,
        filename,
        detected_ext: res.detected_ext,
        method: res.method,
        text: res.markdown.clone(),
        markdown: res.markdown,
        metadata: ConvertMetadata {
            total_pages: res.total_pages,
            processed_pages: res.processed_pages,
            input_bytes,
            chars,
            words,
            avg_confidence: res.avg_confidence,
            title: res.title,
            author: None,
            sha256,
        },
        latency_ms,
        pages: if include_pages { Some(res.pages) } else { None },
        toc,
        plain_text,
        chunks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaml_frontmatter_escapes_quotes_backslashes_and_newlines() {
        let fm = format_yaml_frontmatter(
            "report\"1.pdf",
            ".pdf",
            "native_pdf",
            2,
            150,
            Some("Line A\r\nLine \"B\" \\ C"),
            Some("abc123"),
        );
        assert!(fm.contains("title: \"Line A Line \\\"B\\\" \\\\ C\""));
        assert!(fm.contains("filename: \"report\\\"1.pdf\""));
        assert!(!fm.contains("Line A\nLine"));
    }
}
