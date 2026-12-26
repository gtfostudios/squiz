//! Page selection parsing, extension/magic-byte detection, and Markdown normalization.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const IMAGE_EXTS: &[&str] = &[
    ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp",
];
pub const OFFICE_EXTS: &[&str] = &[
    ".csv", ".docx", ".eml", ".epub", ".odp", ".ods", ".odt", ".pptx", ".rtf", ".tsv", ".xls",
    ".xlsx", ".zip",
];
pub const HTML_EXTS: &[&str] = &[".htm", ".html", ".xhtml"];
pub const TEXT_EXTS: &[&str] = &[
    ".cfg",
    ".ini",
    ".json",
    ".log",
    ".markdown",
    ".md",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
];

pub fn supported_formats_map() -> BTreeMap<&'static str, Vec<&'static str>> {
    let mut m = BTreeMap::new();
    m.insert("pdf", vec![".pdf"]);
    m.insert("image", IMAGE_EXTS.to_vec());
    m.insert("office", OFFICE_EXTS.to_vec());
    m.insert("web", HTML_EXTS.to_vec());
    m.insert("text", TEXT_EXTS.to_vec());
    m
}

/// Parse 1-based page spec like `"1-3,5,8-10"` into sorted 0-based page indices.
pub fn parse_page_selection(
    spec: Option<&str>,
    total_pages: usize,
    max_pages: usize,
) -> Vec<usize> {
    if total_pages == 0 {
        return Vec::new();
    }
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return (0..total_pages.min(max_pages)).collect();
    };

    let mut selected = BTreeSet::new();
    for part in raw.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        if let Some((a, b)) = token.split_once('-') {
            if let (Ok(s), Ok(e)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                let start = s.max(1);
                let end = e.min(total_pages);
                if start <= end {
                    for p in start..=end {
                        selected.insert(p - 1);
                    }
                }
            }
        } else if let Ok(p) = token.parse::<usize>() {
            if p >= 1 && p <= total_pages {
                selected.insert(p - 1);
            }
        }
    }

    if selected.is_empty() {
        return (0..total_pages.min(max_pages)).collect();
    }
    selected.into_iter().take(max_pages).collect()
}

/// Clean and repair extracted OCR/document Markdown using `scribbly-md`
/// (repairs ragged GFM tables, heading spacing, CRLF, excessive blank lines, and unclosed fences).
pub fn clean_markdown(input: &str) -> String {
    scribbly_md::normalize_markdown(input)
}

pub fn detect_extension(filename: &str, content_type: Option<&str>, raw: &[u8]) -> String {
    if let Some(ext) = Path::new(filename).extension().and_then(|e| e.to_str()) {
        let lower = ext.trim().to_ascii_lowercase();
        if !lower.is_empty() && lower != "bin" {
            return format!(".{lower}");
        }
    }

    // Magic-byte sniffing for extensionless uploads and `.bin` payloads
    if raw.len() >= 4 && &raw[..4] == b"%PDF" {
        return ".pdf".to_string();
    }
    if raw.len() >= 8 && &raw[..8] == b"\x89PNG\r\n\x1a\n" {
        return ".png".to_string();
    }
    if raw.len() >= 3 && &raw[..3] == b"\xff\xd8\xff" {
        return ".jpg".to_string();
    }
    if raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WEBP" {
        return ".webp".to_string();
    }
    if raw.len() >= 4 && (&raw[..4] == b"II*\x00" || &raw[..4] == b"MM\x00*") {
        return ".tiff".to_string();
    }
    if raw.len() >= 6 && (&raw[..6] == b"GIF87a" || &raw[..6] == b"GIF89a") {
        return ".gif".to_string();
    }
    if raw.len() >= 2 && &raw[..2] == b"BM" {
        return ".bmp".to_string();
    }
    if raw.len() >= 5 && &raw[..5] == b"{\\rtf" {
        return ".rtf".to_string();
    }
    if raw.len() >= 4 && &raw[..4] == b"PK\x03\x04" {
        return ".zip".to_string();
    }

    if let Some(ct_raw) = content_type {
        let ct = ct_raw
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match ct.as_str() {
            "text/html" | "application/xhtml+xml" => return ".html".to_string(),
            "application/pdf" => return ".pdf".to_string(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => {
                return ".docx".to_string()
            }
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => {
                return ".xlsx".to_string()
            }
            "application/vnd.openxmlformats-officedocument.presentationml.presentation" => {
                return ".pptx".to_string()
            }
            "text/csv" => return ".csv".to_string(),
            "text/tab-separated-values" => return ".tsv".to_string(),
            _ => {
                if let Some(exts) = mime_guess::get_mime_extensions_str(&ct) {
                    if let Some(first) = exts.first() {
                        return format!(".{}", first.to_ascii_lowercase());
                    }
                }
            }
        }
    }

    // Fallback: HTML sniff
    let prefix = std::str::from_utf8(&raw[..raw.len().min(512)])
        .unwrap_or("")
        .to_ascii_lowercase();
    if prefix.contains("<!doctype html") || prefix.contains("<html") {
        return ".html".to_string();
    }

    ".txt".to_string()
}

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_page_selection() {
        assert_eq!(parse_page_selection(None, 5, 120), vec![0, 1, 2, 3, 4]);
        assert_eq!(
            parse_page_selection(Some("1-3,5,99"), 6, 120),
            vec![0, 1, 2, 4]
        );
        assert_eq!(parse_page_selection(Some("bad"), 3, 120), vec![0, 1, 2]);
    }

    #[test]
    fn test_clean_markdown() {
        assert_eq!(clean_markdown("a\r\n\r\n\r\nb\n"), "a\n\nb");
    }
}
