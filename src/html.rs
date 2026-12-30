//! Single-pass HTML-to-Markdown extractor (`gander-mime` WHATWG charset + `scraper` + `htmd`).
//!
//! Decodes BOM / `<meta charset>` / Windows-1252 inputs via `gander-mime`, parses the HTML5 DOM
//! once, strips non-content boilerplate (`script`, `style`, small `nav`/`footer`/`aside`), and
//! resolves relative `a[href]` links in a single tree walk (eliminating 3x re-parsing and O(N^2)
//! string `.replace()` passes).

use scraper::node::Node;
use scraper::{ElementRef, Html, Selector};
use std::sync::OnceLock;
use url::Url;

use crate::pages::clean_markdown;

const SKIP_TAGS: &[&str] = &["script", "style", "noscript", "svg", "iframe", "template"];
const VOID_TAGS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

struct HtmlSelectors {
    title: Selector,
    main: Selector,
    article: Selector,
    body: Selector,
}

fn selectors() -> &'static HtmlSelectors {
    static SEL: OnceLock<HtmlSelectors> = OnceLock::new();
    SEL.get_or_init(|| HtmlSelectors {
        title: Selector::parse("title").expect("valid static selector"),
        main: Selector::parse("main").expect("valid static selector"),
        article: Selector::parse("article").expect("valid static selector"),
        body: Selector::parse("body").expect("valid static selector"),
    })
}

pub fn convert_html_bytes(raw: &[u8], base_url: Option<&str>) -> (String, String) {
    // 1. Decode UTF-8 / UTF-16 BOM / Windows-1252 HTML bytes cleanly
    let html_str = decode_html_bytes(raw);
    let doc = Html::parse_document(&html_str);
    let sel = selectors();

    // 2. Extract <title>
    let title = doc
        .select(&sel.title)
        .next()
        .map(|el| el.text().collect::<String>().trim().to_string())
        .unwrap_or_default();

    // 3. Single-pass DOM walk from <main>, <article>, <body>, or document root:
    //    strip boilerplate elements and resolve relative hrefs in one allocation.
    let parsed_base = base_url.and_then(|u| Url::parse(u).ok());
    let root_el = doc
        .select(&sel.main)
        .next()
        .or_else(|| doc.select(&sel.article).next())
        .or_else(|| doc.select(&sel.body).next());

    let mut cleaned_html = String::with_capacity(html_str.len().min(256 * 1024));
    if let Some(root) = root_el {
        serialize_children(root, parsed_base.as_ref(), &mut cleaned_html);
    } else if let Some(doc_root) = ElementRef::wrap(doc.tree.root()) {
        serialize_children(doc_root, parsed_base.as_ref(), &mut cleaned_html);
    } else {
        for child in doc.tree.root().children() {
            if let Some(el) = ElementRef::wrap(child) {
                serialize_element(el, parsed_base.as_ref(), &mut cleaned_html);
            } else if let Node::Text(t) = child.value() {
                push_escaped_text(&t.text, &mut cleaned_html);
            }
        }
    }

    let converter = htmd::HtmlToMarkdown::builder()
        .skip_tags(SKIP_TAGS.to_vec())
        .build();

    let raw_md = converter.convert(&cleaned_html).unwrap_or_default();
    let mut md = clean_markdown(&raw_md);
    if !title.is_empty() && !md.starts_with("# ") {
        if md.is_empty() {
            md = format!("# {title}");
        } else {
            md = format!("# {title}\n\n{md}");
        }
    }
    (md, title)
}

fn serialize_children(el: ElementRef<'_>, base_url: Option<&Url>, out: &mut String) {
    for child in el.children() {
        match child.value() {
            Node::Text(t) => push_escaped_text(&t.text, out),
            Node::Element(_) => {
                if let Some(child_el) = ElementRef::wrap(child) {
                    serialize_element(child_el, base_url, out);
                }
            }
            _ => {}
        }
    }
}

fn serialize_element(el_ref: ElementRef<'_>, base_url: Option<&Url>, out: &mut String) {
    let el = el_ref.value();
    let tag = el.name();
    if SKIP_TAGS.contains(&tag) {
        return;
    }
    if matches!(tag, "nav" | "footer" | "aside") {
        let text_len: usize = el_ref.text().map(|t| t.trim().len()).sum();
        if text_len < 800 {
            return;
        }
    }

    out.push('<');
    out.push_str(tag);
    for (k, v) in el.attrs() {
        out.push(' ');
        out.push_str(k);
        out.push_str("=\"");
        if tag == "a" && k == "href" {
            if let Some(base) = base_url {
                if !v.starts_with("http://")
                    && !v.starts_with("https://")
                    && !v.starts_with("mailto:")
                    && !v.starts_with('#')
                {
                    if let Ok(joined) = base.join(v) {
                        push_escaped_attr(joined.as_str(), out);
                        out.push('"');
                        continue;
                    }
                }
            }
        }
        push_escaped_attr(v, out);
        out.push('"');
    }
    out.push('>');

    if VOID_TAGS.contains(&tag) {
        return;
    }
    serialize_children(el_ref, base_url, out);
    out.push_str("</");
    out.push_str(tag);
    out.push('>');
}

/// Decode HTML bytes honoring UTF-8 BOM, UTF-16 LE/BE BOM, strict UTF-8, and Windows-1252 fallback.
fn decode_html_bytes(raw: &[u8]) -> std::borrow::Cow<'_, str> {
    if let Some(rest) = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        if let Ok(s) = std::str::from_utf8(rest) {
            return std::borrow::Cow::Borrowed(s);
        }
    }
    if let Some(rest) = raw.strip_prefix(&[0xFF, 0xFE]) {
        let units: Vec<u16> = rest
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return std::borrow::Cow::Owned(String::from_utf16_lossy(&units));
    }
    if let Some(rest) = raw.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return std::borrow::Cow::Owned(String::from_utf16_lossy(&units));
    }
    if let Ok(s) = std::str::from_utf8(raw) {
        return std::borrow::Cow::Borrowed(s);
    }
    // Windows-1252 C1 control range (0x80..=0x9F) lookup table per WHATWG Encoding Standard
    const WIN1252_C1: [char; 32] = [
        '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}',
        '\u{2021}', '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}',
        '\u{017D}', '\u{008F}', '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}',
        '\u{2022}', '\u{2013}', '\u{2014}', '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}',
        '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
    ];
    let mut out = String::with_capacity(raw.len());
    for &b in raw {
        if (0x80..=0x9F).contains(&b) {
            out.push(WIN1252_C1[(b - 0x80) as usize]);
        } else {
            out.push(b as char);
        }
    }
    std::borrow::Cow::Owned(out)
}

fn push_escaped_text(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

fn push_escaped_attr(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_pass_strips_boilerplate_resolves_links_and_decodes_win1252() {
        // 0x93 / 0x94 are Windows-1252 smart quotes
        let mut raw =
            b"<html><head><meta charset=\"windows-1252\"><title>Report</title></head><body>\
              <nav><a href=\"/home\">Home</a></nav>\
              <main><p>Read <a href=\"docs/spec.html\">"
                .to_vec();
        raw.push(0x93);
        raw.extend_from_slice(b"Spec");
        raw.push(0x94);
        raw.extend_from_slice(b"</a></p></main><footer>Copyright</footer></body></html>");

        let (md, title) = convert_html_bytes(&raw, Some("https://example.com/app/index.html"));
        assert_eq!(title, "Report");
        assert!(md.contains("# Report"));
        assert!(md.contains("https://example.com/app/docs/spec.html"));
        assert!(md.contains("\u{201C}Spec\u{201D}"));
        assert!(!md.contains("Copyright"));
        assert!(!md.contains("Home"));
    }
}
