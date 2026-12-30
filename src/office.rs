//! Pure-Rust Office, Email, E-book & Archive Converters
//! (DOCX, ODT, ODP, XLSX/XLS/ODS, PPTX, EPUB, EML, CSV/TSV, RTF, ZIP).

use std::io::Cursor;

use calamine::{open_workbook_auto_from_rs, Data, Reader};
use mail_parser::{Address, MessageParser, MimeHeaders};
use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;
use sqwsh::zip_mem::{read_zip_entry_bounded, read_zip_matching_bounded, ZipMemLimits};

use crate::html::convert_html_bytes;
use crate::pages::{clean_markdown, word_count};
use crate::types::{DocumentOutput, SquizError, PageResult};

pub fn convert_office_bytes(raw: &[u8], ext: &str) -> Result<DocumentOutput, SquizError> {
    let md = match ext {
        ".docx" => parse_docx(raw)?,
        ".odt" => parse_odt(raw)?,
        ".odp" => parse_odp(raw)?,
        ".xlsx" | ".xls" | ".ods" => parse_spreadsheet(raw)?,
        ".pptx" => parse_pptx(raw)?,
        ".epub" => parse_epub(raw)?,
        ".eml" => parse_eml(raw)?,
        ".zip" => parse_zip_archive(raw)?,
        ".csv" => parse_delimited(raw, b',')?,
        ".tsv" => parse_delimited(raw, b'\t')?,
        ".rtf" => parse_rtf(raw),
        _ => {
            return Err(SquizError::unsupported_media(format!(
                "Unsupported office format ({ext})"
            )))
        }
    };

    let md = clean_markdown(&md);
    let chars = md.chars().count();
    let words = word_count(&md);
    Ok(DocumentOutput {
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

fn parse_docx(raw: &[u8]) -> Result<String, SquizError> {
    // 1. Open OOXML ZIP archive via sqwsh bomb-capped reader and extract word/document.xml
    let xml_bytes = read_zip_entry_bounded(raw, "word/document.xml", ZipMemLimits::default())
        .map_err(|e| SquizError::bad_request(format!("Invalid or unsafe DOCX archive: {e}")))?;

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
            Err(e) => return Err(SquizError::bad_request(format!("Malformed DOCX XML: {e}"))),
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

fn parse_spreadsheet(raw: &[u8]) -> Result<String, SquizError> {
    let mut wb = open_workbook_auto_from_rs(Cursor::new(raw))
        .map_err(|e| SquizError::bad_request(format!("Invalid spreadsheet: {e}")))?;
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

fn parse_pptx(raw: &[u8]) -> Result<String, SquizError> {
    let entries = read_zip_matching_bounded(
        raw,
        |name| {
            name.strip_prefix("ppt/slides/slide")
                .and_then(|rest| rest.strip_suffix(".xml"))
                .is_some_and(|num_str| num_str.parse::<usize>().is_ok())
        },
        ZipMemLimits::default(),
    )
    .map_err(|e| SquizError::bad_request(format!("Invalid or unsafe PPTX archive: {e}")))?;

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

fn parse_epub(raw: &[u8]) -> Result<String, SquizError> {
    let mut entries = read_zip_matching_bounded(
        raw,
        |name| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".xhtml") || lower.ends_with(".html") || lower.ends_with(".htm")
        },
        ZipMemLimits::default(),
    )
    .map_err(|e| SquizError::bad_request(format!("Invalid or unsafe EPUB archive: {e}")))?;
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

fn parse_delimited(raw: &[u8], delimiter: u8) -> Result<String, SquizError> {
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
/// Supports headings, paragraphs, list items, inline whitespace tags, and GFM tables.
fn parse_odt(raw: &[u8]) -> Result<String, SquizError> {
    const MAX_COL_REPEAT: usize = 64;
    const MAX_ROW_REPEAT: usize = 16;

    let xml_bytes = read_zip_entry_bounded(raw, "content.xml", ZipMemLimits::default())
        .map_err(|e| SquizError::bad_request(format!("Invalid or unsafe ODT archive: {e}")))?;

    let mut reader = XmlReader::from_reader(xml_bytes.as_slice());
    reader.config_mut().trim_text(false);
    let mut blocks: Vec<String> = Vec::new();
    let mut buf = Vec::new();

    // Paragraph / heading / list state
    let mut cur = String::new();
    let mut in_block = false;
    let mut heading_level: usize = 0;
    let mut in_list_item = false;
    let mut list_item_emitted = false;

    // Table state (outermost table renders as GFM; LibreOffice repeat attributes are safely capped)
    let mut table_depth: usize = 0;
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut in_row = false;
    let mut row_repeat: usize = 1;
    let mut cur_row: Vec<String> = Vec::new();
    let mut in_cell = false;
    let mut cell_repeat: usize = 1;
    let mut cur_cell = String::new();

    let parse_repeat_attr = |e: &quick_xml::events::BytesStart<'_>, attr_local: &[u8], cap: usize| {
        for attr in e.attributes().flatten() {
            if local_name(attr.key.as_ref()) == attr_local {
                if let Ok(v) = attr.unescape_value() {
                    return v.parse::<usize>().unwrap_or(1).clamp(1, cap);
                }
            }
        }
        1
    };

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                match name {
                    b"table" => {
                        table_depth += 1;
                        if table_depth == 1 {
                            table_rows.clear();
                        }
                    }
                    b"table-row" if table_depth == 1 => {
                        in_row = true;
                        cur_row.clear();
                        row_repeat = parse_repeat_attr(&e, b"number-rows-repeated", MAX_ROW_REPEAT);
                    }
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        in_cell = true;
                        cur_cell.clear();
                        cell_repeat =
                            parse_repeat_attr(&e, b"number-columns-repeated", MAX_COL_REPEAT);
                    }
                    b"list-item" if table_depth == 0 => {
                        in_list_item = true;
                        list_item_emitted = false;
                    }
                    b"h" => {
                        if table_depth == 0 {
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
                        } else if in_cell && !cur_cell.trim_end().is_empty() {
                            cur_cell.push(' ');
                        }
                    }
                    b"p" => {
                        if table_depth == 0 {
                            in_block = true;
                            cur.clear();
                            heading_level = 0;
                        } else if in_cell && !cur_cell.trim_end().is_empty() {
                            cur_cell.push(' ');
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                match name {
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        let rep =
                            parse_repeat_attr(&e, b"number-columns-repeated", MAX_COL_REPEAT);
                        for _ in 0..rep {
                            cur_row.push(String::new());
                        }
                    }
                    b"s" => {
                        let count = parse_repeat_attr(&e, b"c", 8);
                        let target = if in_cell {
                            Some(&mut cur_cell)
                        } else if in_block {
                            Some(&mut cur)
                        } else {
                            None
                        };
                        if let Some(dst) = target {
                            for _ in 0..count {
                                dst.push(' ');
                            }
                        }
                    }
                    b"tab" | b"line-break" => {
                        if in_cell {
                            cur_cell.push(' ');
                        } else if in_block {
                            cur.push(' ');
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(e)) => {
                if in_cell {
                    if let Ok(t) = e.unescape() {
                        cur_cell.push_str(&t);
                    }
                } else if in_block {
                    if let Ok(t) = e.unescape() {
                        cur.push_str(&t);
                    }
                }
            }
            Ok(Event::End(e)) => {
                let qn = e.name();
                let name = local_name(qn.as_ref());
                match name {
                    b"h" | b"p" if table_depth == 0 && in_block => {
                        in_block = false;
                        let t = cur.trim();
                        if !t.is_empty() {
                            if heading_level > 0 {
                                blocks.push(format!("{} {t}", "#".repeat(heading_level)));
                            } else if in_list_item && !list_item_emitted {
                                blocks.push(format!("- {t}"));
                                list_item_emitted = true;
                            } else {
                                blocks.push(t.to_string());
                            }
                        }
                    }
                    b"list-item" if table_depth == 0 => {
                        in_list_item = false;
                        list_item_emitted = false;
                    }
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_cell => {
                        in_cell = false;
                        let cell_text = cur_cell.split_whitespace().collect::<Vec<_>>().join(" ");
                        for _ in 0..cell_repeat {
                            cur_row.push(cell_text.clone());
                        }
                    }
                    b"table-row" if table_depth == 1 && in_row => {
                        in_row = false;
                        // Strip LibreOffice trailing empty filler cells while keeping interior empty cells
                        while cur_row.last().is_some_and(|c| c.is_empty()) {
                            cur_row.pop();
                        }
                        if !cur_row.is_empty() {
                            for _ in 0..row_repeat {
                                table_rows.push(cur_row.clone());
                            }
                        }
                    }
                    b"table" if table_depth > 0 => {
                        table_depth -= 1;
                        if table_depth == 0 && !table_rows.is_empty() {
                            let md = render_markdown_table(&table_rows);
                            if !md.is_empty() {
                                blocks.push(md);
                            }
                            table_rows.clear();
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(SquizError::bad_request(format!("Malformed ODT XML: {e}"))),
            _ => {}
        }
        buf.clear();
    }
    Ok(blocks.join("\n\n"))
}

/// Pure-Rust OpenDocument Presentation (`.odp`) parser via `sqwsh` bounded ZIP + `quick-xml`.
fn parse_odp(raw: &[u8]) -> Result<String, SquizError> {
    let xml_bytes = read_zip_entry_bounded(raw, "content.xml", ZipMemLimits::default())
        .map_err(|e| SquizError::bad_request(format!("Invalid or unsafe ODP archive: {e}")))?;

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
            Err(e) => return Err(SquizError::bad_request(format!("Malformed ODP XML: {e}"))),
            _ => {}
        }
        buf.clear();
    }
    Ok(slides.join("\n\n---\n\n"))
}

/// Full RFC 5322 / 2045 / 2047 / 2231 `.eml` parser backed by `mail-parser`.
/// Supports multipart/mixed + multipart/alternative, RFC 2047 encoded headers,
/// quoted-printable/base64 decoding, calendar `.ics` invites, and bounded attachment conversion.
fn parse_eml(raw: &[u8]) -> Result<String, SquizError> {
    const MAX_ATTACHMENTS: usize = 16;
    const MAX_ATTACHMENT_BYTES: usize = 10 * 1024 * 1024;
    const MAX_ICS_BYTES: usize = 256 * 1024;

    let message = MessageParser::default()
        .parse(raw)
        .ok_or_else(|| SquizError::bad_request("Malformed RFC 5322 email"))?;

    let mut out = Vec::new();

    // 1. Headers
    if let Some(subject) = message.subject().map(str::trim).filter(|s| !s.is_empty()) {
        out.push(format!("# {subject}"));
    }

    let mut meta = Vec::new();
    if let Some(from) = format_address_list(message.from()) {
        meta.push(format!("- **From:** {from}"));
    }
    if let Some(to) = format_address_list(message.to()) {
        meta.push(format!("- **To:** {to}"));
    }
    if let Some(cc) = format_address_list(message.cc()) {
        meta.push(format!("- **Cc:** {cc}"));
    }
    if let Some(dt) = message.date() {
        meta.push(format!("- **Date:** {}", dt.to_rfc3339()));
    }
    if !meta.is_empty() {
        out.push(meta.join("\n"));
    }

    // 2. Primary body (prefer decoded text/plain; fall back to HTML converted to Markdown)
    let body = if let Some(txt) = message.body_text(0) {
        let t = txt.trim();
        if !t.is_empty() {
            t.to_string()
        } else if let Some(html) = message.body_html(0) {
            convert_html_bytes(html.as_bytes(), None).0
        } else {
            String::new()
        }
    } else if let Some(html) = message.body_html(0) {
        convert_html_bytes(html.as_bytes(), None).0
    } else {
        String::new()
    };
    if !body.is_empty() {
        out.push(body);
    }

    // 3. Attachments & calendar invites (bounded by count and size; zero base64 round-trip)
    let mut binary_summary = Vec::new();
    for part in message.attachments().take(MAX_ATTACHMENTS) {
        let bytes = part.contents();
        if bytes.is_empty() || bytes.len() > MAX_ATTACHMENT_BYTES {
            continue;
        }
        let ct = part.content_type();
        let mime_str = match ct {
            Some(c) => match c.subtype() {
                Some(sub) => format!("{}/{sub}", c.ctype()).to_ascii_lowercase(),
                None => c.ctype().to_ascii_lowercase(),
            },
            None => gander_mime::sniff_mime(bytes).to_string(),
        };

        if mime_str == "text/calendar" && bytes.len() <= MAX_ICS_BYTES {
            let ics = String::from_utf8_lossy(bytes).trim().to_string();
            if !ics.is_empty() {
                out.push(format!("## Calendar Invite\n\n```ics\n{ics}\n```"));
            }
            continue;
        }

        let raw_name = part.attachment_name().unwrap_or("attachment");
        let safe_name = sanitize_archive_heading(raw_name);
        let lower_ext = std::path::Path::new(&safe_name)
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| format!(".{}", s.to_ascii_lowercase()))
            .unwrap_or_default();

        let effective_ext = if !lower_ext.is_empty() && lower_ext != ".bin" {
            lower_ext
        } else {
            let sniffed = gander_mime::sniff_info(bytes);
            if sniffed.extension.is_empty() {
                String::new()
            } else {
                format!(".{}", sniffed.extension)
            }
        };

        let converted = convert_embedded_entry(&effective_ext, &mime_str, bytes);
        match converted {
            Some(Ok(md)) => {
                let cleaned = clean_markdown(&md);
                if !cleaned.is_empty() {
                    out.push(format!("## Attachment: {safe_name}\n\n{cleaned}"));
                }
            }
            Some(Err(err)) => {
                let note = err.detail.replace("-->", "").replace(['\r', '\n'], " ");
                out.push(format!(
                    "## Attachment: {safe_name}\n\n<!-- Skipped {safe_name}: {note} -->"
                ));
            }
            None => {
                binary_summary.push(format!(
                    "- `{safe_name}` ({mime_str}, {} bytes)",
                    bytes.len()
                ));
            }
        }
    }

    if !binary_summary.is_empty() {
        out.push(format!("## Attachments\n\n{}", binary_summary.join("\n")));
    }

    Ok(out.join("\n\n"))
}

fn format_address_list(addr: Option<&Address<'_>>) -> Option<String> {
    let list = addr?.as_list()?;
    let formatted: Vec<String> = list
        .iter()
        .filter_map(|a| {
            let email = a.address()?.trim();
            if email.is_empty() {
                return None;
            }
            match a.name().map(str::trim).filter(|n| !n.is_empty()) {
                Some(name) => Some(format!("{name} <{email}>")),
                None => Some(email.to_string()),
            }
        })
        .collect();
    if formatted.is_empty() {
        None
    } else {
        Some(formatted.join(", "))
    }
}

fn convert_embedded_entry(ext: &str, mime: &str, bytes: &[u8]) -> Option<Result<String, SquizError>> {
    if ext == ".html" || ext == ".htm" || ext == ".xhtml" || mime == "text/html" {
        return Some(Ok(convert_html_bytes(bytes, None).0));
    }
    if ext == ".docx" {
        return Some(parse_docx(bytes));
    }
    if ext == ".odt" {
        return Some(parse_odt(bytes));
    }
    if ext == ".odp" {
        return Some(parse_odp(bytes));
    }
    if ext == ".pptx" {
        return Some(parse_pptx(bytes));
    }
    if ext == ".xlsx" || ext == ".xls" || ext == ".ods" {
        return Some(parse_spreadsheet(bytes));
    }
    if ext == ".csv" || mime == "text/csv" {
        return Some(parse_delimited(bytes, b','));
    }
    if ext == ".tsv" || mime == "text/tab-separated-values" {
        return Some(parse_delimited(bytes, b'\t'));
    }
    if ext == ".rtf" {
        return Some(Ok(parse_rtf(bytes)));
    }
    if ext == ".md" || ext == ".txt" || ext == ".json" || ext == ".log" || mime == "text/plain" {
        return Some(Ok(String::from_utf8_lossy(bytes).trim().to_string()));
    }
    None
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
fn parse_zip_archive(raw: &[u8]) -> Result<String, SquizError> {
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
    .map_err(|e| SquizError::bad_request(format!("Invalid or unsafe ZIP archive: {e}")))?;

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut sections = Vec::new();
    for (name, bytes) in entries.into_iter().take(64) {
        let safe_name = sanitize_archive_heading(&name);
        let lower = name.to_ascii_lowercase();
        let parsed: Result<String, SquizError> =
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
                parse_eml(&bytes)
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
        let raw = b"From: Alice <alice@example.com>\r\nTo: bob@example.com\r\nSubject: Weekly Sync\r\nDate: Fri, 26 Dec 2026 08:00:00 +0000\r\n\r\nHello team,\r\nAll benchmarks passed.";
        let md = parse_eml(raw).expect("valid plain eml");
        assert!(md.contains("# Weekly Sync"));
        assert!(md.contains("Alice <alice@example.com>"));
        assert!(md.contains("All benchmarks passed."));
    }

    #[test]
    fn parses_multipart_eml_rfc2047_qp_html_and_csv_attachment() {
        use base64::Engine as _;
        let html_b64 = base64::engine::general_purpose::STANDARD
            .encode("<p>HTML <strong>fallback</strong> body</p>");
        let csv_b64 = base64::engine::general_purpose::STANDARD
            .encode("region,units\nAPAC,14200\nEMEA,11950\n");
        let subject_b64 =
            base64::engine::general_purpose::STANDARD.encode("Quarterly Report — Summary");
        let raw = format!(
            "From: Ops <ops@example.com>\r\n\
To: team@example.com\r\n\
Subject: =?UTF-8?B?{subject_b64}?=\r\n\
MIME-Version: 1.0\r\n\
Content-Type: multipart/mixed; boundary=\"mix\"\r\n\
\r\n\
--mix\r\n\
Content-Type: multipart/alternative; boundary=\"alt\"\r\n\
\r\n\
--alt\r\n\
Content-Type: text/plain; charset=utf-8\r\n\
Content-Transfer-Encoding: quoted-printable\r\n\
\r\n\
Caf=C3=A9 sales are up 12%.\r\n\
--alt\r\n\
Content-Type: text/html; charset=utf-8\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{html_b64}\r\n\
--alt--\r\n\
--mix\r\n\
Content-Type: text/csv; name=\"sales.csv\"\r\n\
Content-Disposition: attachment; filename=\"sales.csv\"\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{csv_b64}\r\n\
--mix--\r\n"
        );
        let md = parse_eml(raw.as_bytes()).expect("valid multipart eml");
        assert!(md.contains("# Quarterly Report — Summary"), "md={md}");
        assert!(md.contains("Café sales are up 12%."), "md={md}");
        assert!(md.contains("## Attachment: sales.csv"), "md={md}");
        assert!(md.contains("| region | units |"), "md={md}");
        assert!(md.contains("| APAC | 14200 |"), "md={md}");
    }

    #[test]
    fn sanitizes_archive_entry_headings() {
        assert_eq!(
            sanitize_archive_heading("../../etc/passwd\n# injected"),
            "etc/passwd\\# injected"
        );
        assert_eq!(sanitize_archive_heading("/docs/./note.md"), "docs/note.md");
    }

    #[test]
    fn parses_odt_headings_lists_and_tables_with_repeat_guard() {
        use std::io::Write as _;
        let content_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
  <office:body>
    <office:text>
      <text:h text:outline-level="1">Quarterly<text:s/>Summary</text:h>
      <text:list>
        <text:list-item><text:p>First item</text:p></text:list-item>
        <text:list-item><text:p>Second item</text:p></text:list-item>
      </text:list>
      <table:table table:name="Metrics">
        <table:table-row>
          <table:table-cell><text:p>Region</text:p></table:table-cell>
          <table:table-cell><text:p>Units</text:p></table:table-cell>
          <table:table-cell><text:p>Notes</text:p></table:table-cell>
          <table:table-cell table:number-columns-repeated="1024"/>
        </table:table-row>
        <table:table-row>
          <table:table-cell><text:p>APAC</text:p></table:table-cell>
          <table:table-cell/>
          <table:table-cell><text:p>Line A</text:p><text:p>Line B</text:p></table:table-cell>
        </table:table-row>
        <table:table-row table:number-rows-repeated="100">
          <table:table-cell table:number-columns-repeated="1024"/>
        </table:table-row>
      </table:table>
    </office:text>
  </office:body>
</office:document-content>"#;
        // Build a minimal stored ZIP in-memory (no external zip-writer dep required)
        let mut zip_bytes = Vec::new();
        let name = b"content.xml";
        let data = content_xml.as_bytes();
        // Minimal CRC32 (IEEE 802.3)
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        crc = !crc;
        let len = data.len() as u32;
        let nlen = name.len() as u16;
        // Local file header
        let _ = zip_bytes.write_all(&0x0403_4B50u32.to_le_bytes());
        let _ = zip_bytes.write_all(&20u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&crc.to_le_bytes());
        let _ = zip_bytes.write_all(&len.to_le_bytes());
        let _ = zip_bytes.write_all(&len.to_le_bytes());
        let _ = zip_bytes.write_all(&nlen.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(name);
        let _ = zip_bytes.write_all(data);
        let cd_off = zip_bytes.len() as u32;
        // Central directory header
        let _ = zip_bytes.write_all(&0x0201_4B50u32.to_le_bytes());
        let _ = zip_bytes.write_all(&20u16.to_le_bytes());
        let _ = zip_bytes.write_all(&20u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&crc.to_le_bytes());
        let _ = zip_bytes.write_all(&len.to_le_bytes());
        let _ = zip_bytes.write_all(&len.to_le_bytes());
        let _ = zip_bytes.write_all(&nlen.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u32.to_le_bytes());
        let _ = zip_bytes.write_all(&0u32.to_le_bytes());
        let _ = zip_bytes.write_all(name);
        let cd_size = zip_bytes.len() as u32 - cd_off;
        // End of central directory
        let _ = zip_bytes.write_all(&0x0605_4B50u32.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());
        let _ = zip_bytes.write_all(&1u16.to_le_bytes());
        let _ = zip_bytes.write_all(&1u16.to_le_bytes());
        let _ = zip_bytes.write_all(&cd_size.to_le_bytes());
        let _ = zip_bytes.write_all(&cd_off.to_le_bytes());
        let _ = zip_bytes.write_all(&0u16.to_le_bytes());

        let md = parse_odt(&zip_bytes).expect("valid odt with table");
        assert!(md.contains("# Quarterly Summary"), "md={md}");
        assert!(md.contains("- First item"), "md={md}");
        assert!(md.contains("| Region | Units | Notes |"), "md={md}");
        assert!(md.contains("| APAC |  | Line A Line B |"), "md={md}");
        // Ensure the 1024 repeated empty filler cells did NOT explode column count
        assert_eq!(
            md.lines()
                .find(|l| l.starts_with("| Region"))
                .unwrap()
                .matches('|')
                .count(),
            4
        );
    }
}
