//! Pure-Rust Office, Email, E-book & Archive Converters
//! (DOCX, ODT, ODP, XLSX/XLS/ODS, PPTX, EPUB, EML, CSV/TSV, RTF, ZIP).

use std::io::Cursor;

use calamine::{open_workbook_auto_from_rs, Data, Reader};
use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;
use sqwsh::zip_mem::{read_zip_entry_bounded, read_zip_matching_bounded, ZipMemLimits};

use crate::html::convert_html_bytes;
use crate::pages::{clean_markdown, word_count};
use crate::types::{ConversionResult, OcrError, PageResult};

pub fn convert_office_bytes(raw: &[u8], ext: &str) -> Result<ConversionResult, OcrError> {
    let md = match ext {
        ".docx" => parse_docx(raw)?,
        ".odt" => parse_odt(raw)?,
        ".odp" => parse_odp(raw)?,
        ".xlsx" | ".xls" | ".ods" => parse_spreadsheet(raw)?,
        ".pptx" => parse_pptx(raw)?,
        ".epub" => parse_epub(raw)?,
        ".eml" => parse_eml(raw),
        ".zip" => parse_zip_archive(raw)?,
        ".csv" => parse_delimited(raw, b',')?,
        ".tsv" => parse_delimited(raw, b'\t')?,
        ".rtf" => parse_rtf(raw),
        _ => {
            return Err(OcrError::unsupported_media(format!(
                "Unsupported office format ({ext})"
            )))
        }
    };

    let md = clean_markdown(&md);
    let chars = md.chars().count();
    let words = word_count(&md);
    Ok(ConversionResult {
        markdown: md.clone(),
        pages: vec![PageResult {
            page: 1,
            method: format!("rust_{}", ext.trim_start_matches('.')),
            chars,
            words,
            confidence: None,
            markdown: md,
            boxes: None,
        }],
        total_pages: 1,
        processed_pages: 1,
        method: format!("rust_{}", ext.trim_start_matches('.')),
        avg_confidence: None,
        detected_ext: ext.to_string(),
        title: None,
    })
}

fn parse_docx(raw: &[u8]) -> Result<String, OcrError> {
    // 1. Open OOXML ZIP archive via sqwsh bomb-capped reader and extract word/document.xml
    let xml_bytes = read_zip_entry_bounded(raw, "word/document.xml", ZipMemLimits::default())
        .map_err(|e| OcrError::bad_request(format!("Invalid or unsafe DOCX archive: {e}")))?;

    // 2. Stream XML to emit headings, bullet lists, paragraphs, and Markdown tables
    let mut reader = XmlReader::from_reader(xml_bytes.as_slice());
    reader.config_mut().trim_text(false);

    let mut out_blocks: Vec<String> = Vec::new();
    let mut in_table = false;
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut current_cell_paras: Vec<String> = Vec::new();

    let mut in_para = false;
    let mut para_text = String::new();
    let mut para_style = String::new();
    let mut is_list_item = false;
    let mut in_text = false;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                match name {
                    b"tbl" => {
                        in_table = true;
                        table_rows.clear();
                    }
                    b"tr" if in_table => {
                        current_row.clear();
                    }
                    b"tc" if in_table => {
                        current_cell_paras.clear();
                    }
                    b"p" => {
                        in_para = true;
                        para_text.clear();
                        para_style.clear();
                        is_list_item = false;
                    }
                    b"numPr" if in_para => {
                        is_list_item = true;
                    }
                    b"t" if in_para => {
                        in_text = true;
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                match name {
                    b"pStyle" if in_para => {
                        for attr in e.attributes().flatten() {
                            if local_name(attr.key.as_ref()) == b"val" {
                                if let Ok(v) = attr.unescape_value() {
                                    para_style = v.into_owned();
                                }
                            }
                        }
                    }
                    b"br" if in_para => para_text.push('\n'),
                    b"tab" if in_para => para_text.push(' '),
                    b"numPr" if in_para => is_list_item = true,
                    _ => {}
                }
            }
            Ok(Event::Text(e)) if in_text => {
                if let Ok(t) = e.unescape() {
                    para_text.push_str(&t);
                }
            }
            Ok(Event::End(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                match name {
                    b"t" => in_text = false,
                    b"p" if in_para => {
                        in_para = false;
                        let trimmed = para_text.trim();
                        if !trimmed.is_empty() {
                            if in_table {
                                current_cell_paras.push(trimmed.replace('\n', " "));
                            } else {
                                out_blocks.push(format_docx_paragraph(
                                    trimmed,
                                    &para_style,
                                    is_list_item,
                                ));
                            }
                        }
                    }
                    b"tc" if in_table => {
                        current_row.push(current_cell_paras.join(" "));
                    }
                    b"tr" if in_table => {
                        if !current_row.is_empty() {
                            table_rows.push(std::mem::take(&mut current_row));
                        }
                    }
                    b"tbl" if in_table => {
                        in_table = false;
                        if !table_rows.is_empty() {
                            out_blocks.push(render_markdown_table(&table_rows));
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(OcrError::bad_request(format!("Malformed DOCX XML: {e}"))),
            _ => {}
        }
        buf.clear();
    }

    Ok(out_blocks.join("\n\n"))
}

fn format_docx_paragraph(text: &str, style: &str, is_list: bool) -> String {
    let lower = style.to_ascii_lowercase();
    if lower == "title" || lower == "heading1" || lower == "heading 1" {
        return format!("# {text}");
    }
    if lower == "subtitle" || lower == "heading2" || lower == "heading 2" {
        return format!("## {text}");
    }
    if lower == "heading3" || lower == "heading 3" {
        return format!("### {text}");
    }
    if lower.starts_with("heading") {
        return format!("#### {text}");
    }
    if is_list || lower.contains("list") || lower.contains("bullet") {
        return format!("- {text}");
    }
    text.to_string()
}

fn parse_spreadsheet(raw: &[u8]) -> Result<String, OcrError> {
    let mut wb = open_workbook_auto_from_rs(Cursor::new(raw))
        .map_err(|e| OcrError::bad_request(format!("Invalid spreadsheet: {e}")))?;
    let sheet_names: Vec<String> = wb.sheet_names().to_vec();
    let mut sections: Vec<String> = Vec::new();

    for name in sheet_names {
        if let Ok(range) = wb.worksheet_range(&name) {
            let mut rows: Vec<Vec<String>> = Vec::new();
            for r in range.rows() {
                let cells: Vec<String> = r.iter().map(format_cell).collect();
                if cells.iter().any(|c| !c.is_empty()) {
                    rows.push(cells);
                }
            }
            if !rows.is_empty() {
                sections.push(format!("## {name}\n\n{}", render_markdown_table(&rows)));
            }
        }
    }

    Ok(sections.join("\n\n"))
}

fn format_cell(cell: &Data) -> String {
    match cell {
        Data::Empty => String::new(),
        Data::String(s) => s.trim().to_string(),
        Data::Int(i) => i.to_string(),
        Data::Float(f) => {
            if (f.fract()).abs() < 1e-9 && f.abs() < 1e15 {
                format!("{}", *f as i64)
            } else {
                format!("{f}")
            }
        }
        Data::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_string(),
        Data::DateTime(dt) => format!("{dt}"),
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => format!("{e:?}"),
    }
}

fn parse_pptx(raw: &[u8]) -> Result<String, OcrError> {
    let entries = read_zip_matching_bounded(
        raw,
        |name| {
            name.strip_prefix("ppt/slides/slide")
                .and_then(|rest| rest.strip_suffix(".xml"))
                .is_some_and(|num_str| num_str.parse::<usize>().is_ok())
        },
        ZipMemLimits::default(),
    )
    .map_err(|e| OcrError::bad_request(format!("Invalid or unsafe PPTX archive: {e}")))?;

    let mut slide_entries: Vec<(usize, Vec<u8>)> = entries
        .into_iter()
        .filter_map(|(name, bytes)| {
            let num = name
                .strip_prefix("ppt/slides/slide")?
                .strip_suffix(".xml")?
                .parse::<usize>()
                .ok()?;
            Some((num, bytes))
        })
        .collect();
    slide_entries.sort_by_key(|(num, _)| *num);

    let mut slides_md: Vec<String> = Vec::new();
    for (num, xml_bytes) in slide_entries {
        let paras = extract_drawingml_paragraphs(&xml_bytes);
        if paras.is_empty() {
            continue;
        }
        let mut lines = Vec::new();
        lines.push(format!("<!-- Slide {num} -->"));
        for (idx, p) in paras.into_iter().enumerate() {
            if idx == 0 {
                lines.push(format!("# {p}"));
            } else {
                lines.push(format!("- {p}"));
            }
        }
        slides_md.push(lines.join("\n"));
    }

    Ok(slides_md.join("\n\n---\n\n"))
}

fn extract_drawingml_paragraphs(xml: &[u8]) -> Vec<String> {
    let mut reader = XmlReader::from_reader(xml);
    reader.config_mut().trim_text(false);
    let mut paras = Vec::new();
    let mut cur = String::new();
    let mut in_p = false;
    let mut in_t = false;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match local_name(e.name().as_ref()) {
                b"p" => {
                    in_p = true;
                    cur.clear();
                }
                b"t" if in_p => in_t = true,
                _ => {}
            },
            Ok(Event::Text(e)) if in_t => {
                if let Ok(t) = e.unescape() {
                    cur.push_str(&t);
                }
            }
            Ok(Event::End(e)) => match local_name(e.name().as_ref()) {
                b"t" => in_t = false,
                b"p" if in_p => {
                    in_p = false;
                    let t = cur.trim();
                    if !t.is_empty() {
                        paras.push(t.to_string());
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    paras
}

fn parse_epub(raw: &[u8]) -> Result<String, OcrError> {
    let mut entries = read_zip_matching_bounded(
        raw,
        |name| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".xhtml") || lower.ends_with(".html") || lower.ends_with(".htm")
        },
        ZipMemLimits::default(),
    )
    .map_err(|e| OcrError::bad_request(format!("Invalid or unsafe EPUB archive: {e}")))?;
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut chapters = Vec::new();
    for (_name, bytes) in entries {
        let (md, _) = convert_html_bytes(&bytes, None);
        if !md.is_empty() {
            chapters.push(md);
        }
    }
    Ok(chapters.join("\n\n---\n\n"))
}

fn parse_delimited(raw: &[u8], delimiter: u8) -> Result<String, OcrError> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(delimiter)
        .from_reader(Cursor::new(raw));
    let mut rows: Vec<Vec<String>> = Vec::new();
    for rec in rdr.records().flatten() {
        let row: Vec<String> = rec.iter().map(|c| c.trim().to_string()).collect();
        if row.iter().any(|c| !c.is_empty()) {
            rows.push(row);
        }
    }
    Ok(render_markdown_table(&rows))
}

fn parse_rtf(raw: &[u8]) -> String {
    // Lightweight RTF plain-text stripper for legacy `.rtf` files
    let s = String::from_utf8_lossy(raw);
    let mut out = String::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut skip_group_depth: i32 = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if skip_group_depth > 0 {
                    skip_group_depth += 1;
                } else if s[i..].starts_with("{\\fonttbl")
                    || s[i..].starts_with("{\\colortbl")
                    || s[i..].starts_with("{\\stylesheet")
                    || s[i..].starts_with("{\\*")
                {
                    skip_group_depth = 1;
                }
                i += 1;
            }
            b'}' => {
                if skip_group_depth > 0 {
                    skip_group_depth -= 1;
                }
                i += 1;
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                if bytes[i] == b'\\' || bytes[i] == b'{' || bytes[i] == b'}' {
                    if skip_group_depth == 0 {
                        out.push(bytes[i] as char);
                    }
                    i += 1;
                } else if bytes[i] == b'\'' && i + 2 < bytes.len() {
                    if skip_group_depth == 0 {
                        if let Ok(val) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                            out.push(val as char);
                        }
                    }
                    i += 3;
                } else {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    let word = &s[start..i];
                    if i < bytes.len() && (bytes[i] == b'-' || bytes[i].is_ascii_digit()) {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    if i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                    if skip_group_depth == 0 {
                        if word == "par" || word == "line" {
                            out.push('\n');
                        } else if word == "tab" {
                            out.push('\t');
                        }
                    }
                }
            }
            b'\r' | b'\n' => i += 1,
            c => {
                if skip_group_depth == 0 {
                    out.push(c as char);
                }
                i += 1;
            }
        }
    }
    out
}

pub fn render_markdown_table(rows: &[Vec<String>]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if cols == 0 {
        return String::new();
    }

    let sanitize = |cell: &str| {
        cell.replace('|', "\\|")
            .replace('\n', " ")
            .trim()
            .to_string()
    };
    let mut lines = Vec::with_capacity(rows.len() + 1);

    let header: Vec<String> = (0..cols)
        .map(|c| rows[0].get(c).map(|s| sanitize(s)).unwrap_or_default())
        .collect();
    lines.push(format!("| {} |", header.join(" | ")));
    lines.push(format!("| {} |", vec!["---"; cols].join(" | ")));

    for row in rows.iter().skip(1) {
        let cells: Vec<String> = (0..cols)
            .map(|c| row.get(c).map(|s| sanitize(s)).unwrap_or_default())
            .collect();
        lines.push(format!("| {} |", cells.join(" | ")));
    }
    lines.join("\n")
}

fn local_name(raw: &[u8]) -> &[u8] {
    raw.rsplit(|&b| b == b':').next().unwrap_or(raw)
}

/// Pure-Rust OpenDocument Text (`.odt`) parser via `sqwsh` bounded ZIP + `quick-xml`.
fn parse_odt(raw: &[u8]) -> Result<String, OcrError> {
    let xml_bytes = read_zip_entry_bounded(raw, "content.xml", ZipMemLimits::default())
        .map_err(|e| OcrError::bad_request(format!("Invalid or unsafe ODT archive: {e}")))?;

    let mut reader = XmlReader::from_reader(xml_bytes.as_slice());
    reader.config_mut().trim_text(false);
    let mut blocks: Vec<String> = Vec::new();
    let mut buf = Vec::new();
    let mut cur = String::new();
    let mut in_block = false;
    let mut heading_level: usize = 0;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                if name == b"h" {
                    in_block = true;
                    cur.clear();
                    heading_level = 1;
                    for attr in e.attributes().flatten() {
                        if local_name(attr.key.as_ref()) == b"outline-level" {
                            if let Ok(v) = attr.unescape_value() {
                                heading_level = v.parse::<usize>().unwrap_or(1).clamp(1, 6);
                            }
                        }
                    }
                } else if name == b"p" {
                    in_block = true;
                    cur.clear();
                    heading_level = 0;
                }
            }
            Ok(Event::Text(e)) if in_block => {
                if let Ok(t) = e.unescape() {
                    cur.push_str(&t);
                }
            }
            Ok(Event::End(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                if (name == b"h" || name == b"p") && in_block {
                    in_block = false;
                    let t = cur.trim();
                    if !t.is_empty() {
                        if heading_level > 0 {
                            blocks.push(format!("{} {t}", "#".repeat(heading_level)));
                        } else {
                            blocks.push(t.to_string());
                        }
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(OcrError::bad_request(format!("Malformed ODT XML: {e}"))),
            _ => {}
        }
        buf.clear();
    }
    Ok(blocks.join("\n\n"))
}

/// Pure-Rust OpenDocument Presentation (`.odp`) parser via `sqwsh` bounded ZIP + `quick-xml`.
fn parse_odp(raw: &[u8]) -> Result<String, OcrError> {
    let xml_bytes = read_zip_entry_bounded(raw, "content.xml", ZipMemLimits::default())
        .map_err(|e| OcrError::bad_request(format!("Invalid or unsafe ODP archive: {e}")))?;

    let mut reader = XmlReader::from_reader(xml_bytes.as_slice());
    reader.config_mut().trim_text(false);
    let mut slides: Vec<String> = Vec::new();
    let mut slide_lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut in_page = false;
    let mut in_p = false;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match local_name(e.name().as_ref()) {
                b"page" => {
                    in_page = true;
                    slide_lines.clear();
                }
                b"p" if in_page => {
                    in_p = true;
                    cur.clear();
                }
                _ => {}
            },
            Ok(Event::Text(e)) if in_p => {
                if let Ok(t) = e.unescape() {
                    cur.push_str(&t);
                }
            }
            Ok(Event::End(e)) => match local_name(e.name().as_ref()) {
                b"p" if in_p => {
                    in_p = false;
                    let t = cur.trim();
                    if !t.is_empty() {
                        slide_lines.push(t.to_string());
                    }
                }
                b"page" if in_page => {
                    in_page = false;
                    if !slide_lines.is_empty() {
                        let num = slides.len() + 1;
                        let mut lines = vec![format!("<!-- Slide {num} -->")];
                        for (idx, line) in slide_lines.iter().enumerate() {
                            if idx == 0 {
                                lines.push(format!("# {line}"));
                            } else {
                                lines.push(format!("- {line}"));
                            }
                        }
                        slides.push(lines.join("\n"));
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(e) => return Err(OcrError::bad_request(format!("Malformed ODP XML: {e}"))),
            _ => {}
        }
        buf.clear();
    }
    Ok(slides.join("\n\n---\n\n"))
}

/// Lightweight RFC 5322 `.eml` email-to-Markdown parser (headers + plain/HTML body).
fn parse_eml(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    let normalized = text.replace("\r\n", "\n");
    let (header_block, body_raw) = normalized
        .split_once("\n\n")
        .unwrap_or((normalized.as_str(), ""));

    let mut subject = String::new();
    let mut from = String::new();
    let mut to = String::new();
    let mut date = String::new();
    let mut content_type = String::new();

    for line in header_block.lines() {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match kl.as_str() {
                "subject" => subject = val.to_string(),
                "from" => from = val.to_string(),
                "to" => to = val.to_string(),
                "date" => date = val.to_string(),
                "content-type" => content_type = val.to_ascii_lowercase(),
                _ => {}
            }
        }
    }

    let mut out = Vec::new();
    if !subject.is_empty() {
        out.push(format!("# {subject}"));
    }
    let mut meta = Vec::new();
    if !from.is_empty() {
        meta.push(format!("- **From:** {from}"));
    }
    if !to.is_empty() {
        meta.push(format!("- **To:** {to}"));
    }
    if !date.is_empty() {
        meta.push(format!("- **Date:** {date}"));
    }
    if !meta.is_empty() {
        out.push(meta.join("\n"));
    }

    let body = if content_type.contains("text/html") {
        convert_html_bytes(body_raw.as_bytes(), None).0
    } else {
        body_raw.trim().to_string()
    };
    if !body.is_empty() {
        out.push(body);
    }
    out.join("\n\n")
}

/// Sanitize an untrusted archive entry name before emitting it in Markdown headings.
/// Strips path-traversal segments (`../`, `./`), leading slashes, control chars, and leading `#`.
pub(crate) fn sanitize_archive_heading(name: &str) -> String {
    let cleaned_chars: String = name
        .replace('\\', "/")
        .chars()
        .filter(|c| !c.is_control())
        .collect();
    let safe_segs: Vec<&str> = cleaned_chars
        .split('/')
        .map(str::trim)
        .filter(|seg| !seg.is_empty() && *seg != "." && *seg != "..")
        .collect();
    let joined = safe_segs.join("/");
    let trimmed = joined.trim_start_matches('#').trim();
    if trimmed.is_empty() {
        "entry".to_string()
    } else {
        trimmed.replace('#', "\\#")
    }
}

/// Bomb-capped `.zip` archive converter: extracts supported document entries and joins as Markdown.
fn parse_zip_archive(raw: &[u8]) -> Result<String, OcrError> {
    let mut entries = read_zip_matching_bounded(
        raw,
        |name| {
            let lower = name.to_ascii_lowercase();
            !name.ends_with('/')
                && !lower.starts_with("__macosx/")
                && (lower.ends_with(".md")
                    || lower.ends_with(".txt")
                    || lower.ends_with(".csv")
                    || lower.ends_with(".tsv")
                    || lower.ends_with(".html")
                    || lower.ends_with(".htm")
                    || lower.ends_with(".json")
                    || lower.ends_with(".docx")
                    || lower.ends_with(".odt")
                    || lower.ends_with(".odp")
                    || lower.ends_with(".pptx")
                    || lower.ends_with(".xlsx")
                    || lower.ends_with(".eml"))
        },
        ZipMemLimits::default(),
    )
    .map_err(|e| OcrError::bad_request(format!("Invalid or unsafe ZIP archive: {e}")))?;

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut sections = Vec::new();
    for (name, bytes) in entries.into_iter().take(64) {
        let safe_name = sanitize_archive_heading(&name);
        let lower = name.to_ascii_lowercase();
        let parsed: Result<String, OcrError> =
            if lower.ends_with(".html") || lower.ends_with(".htm") {
                Ok(convert_html_bytes(&bytes, None).0)
            } else if lower.ends_with(".docx") {
                parse_docx(&bytes)
            } else if lower.ends_with(".odt") {
                parse_odt(&bytes)
            } else if lower.ends_with(".odp") {
                parse_odp(&bytes)
            } else if lower.ends_with(".pptx") {
                parse_pptx(&bytes)
            } else if lower.ends_with(".xlsx") {
                parse_spreadsheet(&bytes)
            } else if lower.ends_with(".csv") {
                parse_delimited(&bytes, b',')
            } else if lower.ends_with(".tsv") {
                parse_delimited(&bytes, b'\t')
            } else if lower.ends_with(".eml") {
                Ok(parse_eml(&bytes))
            } else {
                Ok(String::from_utf8_lossy(&bytes).trim().to_string())
            };
        match parsed {
            Ok(body) => {
                let cleaned = clean_markdown(&body);
                if !cleaned.is_empty() {
                    sections.push(format!("## {safe_name}\n\n{cleaned}"));
                }
            }
            Err(err) => {
                let note = err.detail.replace("-->", "").replace(['\r', '\n'], " ");
                sections.push(format!(
                    "## {safe_name}\n\n<!-- Skipped {safe_name}: {note} -->"
                ));
            }
        }
    }
    Ok(sections.join("\n\n---\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_eml_headers_and_body() {
        let raw = b"From: alice@example.com\r\nTo: bob@example.com\r\nSubject: Weekly Sync\r\nDate: Fri, 26 Dec 2026 08:00:00 +0000\r\n\r\nHello team,\r\nAll benchmarks passed.";
        let md = parse_eml(raw);
        assert!(md.contains("# Weekly Sync"));
        assert!(md.contains("alice@example.com"));
        assert!(md.contains("All benchmarks passed."));
    }

    #[test]
    fn sanitizes_archive_entry_headings() {
        assert_eq!(
            sanitize_archive_heading("../../etc/passwd\n# injected"),
            "etc/passwd\\# injected"
        );
        assert_eq!(sanitize_archive_heading("/docs/./note.md"), "docs/note.md");
    }
}
