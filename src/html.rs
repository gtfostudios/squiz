//! Pure-Rust HTML-to-Markdown extractor (`scraper` + `htmd`).
//! Strips non-content boilerplate (`script`, `style`, small `nav`/`footer`/`aside`) and resolves relative links.

use scraper::{Html, Selector};
use url::Url;

use crate::pages::clean_markdown;

pub fn convert_html_bytes(raw: &[u8], base_url: Option<&str>) -> (String, String) {
    let html_str = String::from_utf8_lossy(raw);
    let doc = Html::parse_document(&html_str);

    // 1. Extract <title>
    let title = Selector::parse("title")
        .ok()
        .and_then(|sel| doc.select(&sel).next())
        .map(|el| el.text().collect::<String>().trim().to_string())
        .unwrap_or_default();

    // 2. Prefer <main>, then <article>, then <body>, else full document
    let root_html = ["main", "article", "body"]
        .iter()
        .find_map(|tag| {
            Selector::parse(tag)
                .ok()
                .and_then(|sel| doc.select(&sel).next())
                .map(|el| el.inner_html())
        })
        .unwrap_or_else(|| html_str.into_owned());

    // 3. Filter noisy boilerplate tags & resolve relative hrefs before Markdown conversion
    let cleaned_html = strip_boilerplate_and_resolve(&root_html, base_url);

    let converter = htmd::HtmlToMarkdown::builder()
        .skip_tags(vec![
            "script", "style", "noscript", "svg", "iframe", "template",
        ])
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

fn strip_boilerplate_and_resolve(fragment_html: &str, base_url: Option<&str>) -> String {
    let mut out = fragment_html.to_string();

    // Remove small <nav>, <footer>, <aside> blocks (< 800 chars of visible text)
    let frag = Html::parse_fragment(&out);
    if let Ok(sel) = Selector::parse("nav, footer, aside") {
        let mut to_remove: Vec<String> = Vec::new();
        for el in frag.select(&sel) {
            let text_len: usize = el.text().map(|t| t.trim().len()).sum();
            if text_len < 800 {
                to_remove.push(el.html());
            }
        }
        for snippet in to_remove {
            out = out.replacen(&snippet, "", 1);
        }
    }

    if let Some(base_str) = base_url {
        if let Ok(base) = Url::parse(base_str) {
            let frag2 = Html::parse_fragment(&out);
            if let Ok(a_sel) = Selector::parse("a[href]") {
                let mut replacements: Vec<(String, String)> = Vec::new();
                for el in frag2.select(&a_sel) {
                    if let Some(href) = el.value().attr("href") {
                        if !href.starts_with("http://")
                            && !href.starts_with("https://")
                            && !href.starts_with("mailto:")
                            && !href.starts_with('#')
                        {
                            if let Ok(joined) = base.join(href) {
                                replacements.push((
                                    format!("href=\"{href}\""),
                                    format!("href=\"{joined}\""),
                                ));
                            }
                        }
                    }
                }
                for (from, to) in replacements {
                    out = out.replace(&from, &to);
                }
            }
        }
    }

    out
}
