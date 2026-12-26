//! PDF-to-Markdown and scanned-PDF rasterization via dynamically loaded `libpdfium.so` (`pdfium-render`).
//! Owns a dedicated single-thread PDFium actor (zero `unsafe Send`) for thread-safe native text layout
//! reconstruction and zero-PNG-round-trip RGB rasterization into `OcrEngine`.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::thread;

use image::RgbImage;
use pdfium_render::prelude::*;

use crate::ocr_engine::OcrEngine;
use crate::pages::{clean_markdown, parse_page_selection, round2, word_count};
use crate::types::{ConversionResult, ConvertMode, OcrError, PageResult};

struct PdfRequest {
    raw: Vec<u8>,
    mode: ConvertMode,
    page_spec: Option<String>,
    reply: mpsc::Sender<Result<ConversionResult, OcrError>>,
}

pub struct PdfEngine {
    tx: mpsc::Sender<PdfRequest>,
}

impl PdfEngine {
    /// Spawn the dedicated PDFium worker thread. Initializes `libpdfium.so` lazily on first PDF.
    pub fn spawn(
        lib_dir: PathBuf,
        max_pdf_pages: usize,
        ocr_dpi: u16,
        ocr_engine: Arc<OcrEngine>,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<PdfRequest>();
        thread::Builder::new()
            .name("pdfium-worker".to_string())
            .spawn(move || {
                let mut pdfium: Option<Pdfium> = None;
                while let Ok(req) = rx.recv() {
                    if pdfium.is_none() {
                        match load_pdfium(&lib_dir) {
                            Ok(p) => pdfium = Some(p),
                            Err(e) => {
                                let _ = req.reply.send(Err(e));
                                continue;
                            }
                        }
                    }
                    let res = match pdfium.as_ref() {
                        Some(p) => process_pdf(
                            p,
                            &req.raw,
                            req.mode,
                            req.page_spec.as_deref(),
                            max_pdf_pages,
                            ocr_dpi,
                            &ocr_engine,
                        ),
                        None => Err(OcrError::internal("PDFium failed to initialize")),
                    };
                    let _ = req.reply.send(res);
                }
            })
            .unwrap_or_else(|e| panic!("failed spawning pdfium worker thread: {e}"));

        Self { tx }
    }

    pub fn convert_pdf_bytes(
        &self,
        raw: Vec<u8>,
        mode: ConvertMode,
        page_spec: Option<String>,
    ) -> Result<ConversionResult, OcrError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(PdfRequest {
                raw,
                mode,
                page_spec,
                reply: reply_tx,
            })
            .map_err(|_| OcrError::internal("PDFium worker thread stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| OcrError::internal("PDFium worker dropped reply"))?
    }
}

fn load_pdfium(lib_dir: &PathBuf) -> Result<Pdfium, OcrError> {
    let bindings = Pdfium::bind_to_library(Pdfium::pdfium_platform_library_name_at_path(lib_dir))
        .or_else(|_| Pdfium::bind_to_system_library())
        .map_err(|e| {
            OcrError::internal(format!(
                "Failed loading libpdfium.so from {}: {e}",
                lib_dir.display()
            ))
        })?;
    Ok(Pdfium::new(bindings))
}

fn process_pdf(
    pdfium: &Pdfium,
    raw: &[u8],
    mode: ConvertMode,
    page_spec: Option<&str>,
    max_pdf_pages: usize,
    ocr_dpi: u16,
    ocr_engine: &OcrEngine,
) -> Result<ConversionResult, OcrError> {
    // 1. Load PDF from memory slice
    let doc = pdfium
        .load_pdf_from_byte_slice(raw, None)
        .map_err(|e| OcrError::bad_request(format!("Failed parsing PDF: {e}")))?;

    let total_pages = doc.pages().len() as usize;
    let selected = parse_page_selection(page_spec, total_pages, max_pdf_pages);

    let mut pages_out: Vec<PageResult> = Vec::with_capacity(selected.len());
    let mut used_methods: BTreeSet<&'static str> = BTreeSet::new();
    let mut confidences: Vec<f64> = Vec::new();

    // 2. Process each selected page via native layout extraction or rasterized OCR
    for idx in selected {
        let page = doc.pages().get(idx as u16).map_err(|e| {
            OcrError::internal(format!("Failed accessing PDF page {}: {e}", idx + 1))
        })?;

        let native_text = page
            .text()
            .map(|t| t.all().trim().to_string())
            .unwrap_or_default();

        let needs_ocr = mode == ConvertMode::Ocr
            || (mode == ConvertMode::Auto && native_text.chars().count() < 30);

        let (page_md, conf, method) = if needs_ocr {
            let rgb = rasterize_page(&page, ocr_dpi)?;
            let (md, c) = ocr_engine.ocr_rgb_image(&rgb)?;
            let md = clean_markdown(&md);
            if let Some(val) = c {
                confidences.push(val);
            }
            (md, c, "ocr_pdf")
        } else {
            let structured = extract_structured_page_markdown(&page);
            let md = if structured.is_empty() {
                clean_markdown(&native_text)
            } else {
                clean_markdown(&structured)
            };
            (md, None, "native_pdf")
        };

        used_methods.insert(method);
        let chars = page_md.chars().count();
        let words = word_count(&page_md);
        pages_out.push(PageResult {
            page: idx + 1,
            method: method.to_string(),
            chars,
            words,
            confidence: conf,
            markdown: page_md,
        });
    }

    // 3. Join pages with clean Markdown page separators
    let full_md = if pages_out.len() == 1 {
        pages_out[0].markdown.clone()
    } else {
        pages_out
            .iter()
            .map(|p| {
                if p.markdown.is_empty() {
                    format!("<!-- Page {} (no text) -->", p.page)
                } else {
                    format!("<!-- Page {} -->\n\n{}", p.page, p.markdown)
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n---\n\n")
    };
    let full_md = clean_markdown(&full_md);

    let overall_method = if used_methods.len() > 1 {
        "hybrid_pdf"
    } else {
        used_methods.iter().next().copied().unwrap_or("native_pdf")
    };
    let avg_conf = if confidences.is_empty() {
        None
    } else {
        Some(round2(
            confidences.iter().sum::<f64>() / confidences.len() as f64,
        ))
    };

    Ok(ConversionResult {
        markdown: full_md,
        processed_pages: pages_out.len(),
        pages: pages_out,
        total_pages,
        method: overall_method.to_string(),
        avg_confidence: avg_conf,
        detected_ext: ".pdf".to_string(),
        title: None,
    })
}

fn rasterize_page(page: &PdfPage<'_>, dpi: u16) -> Result<RgbImage, OcrError> {
    let scale = dpi as f32 / 72.0;
    let target_w = ((page.width().value * scale).round() as i32).clamp(64, 3200);
    let target_h = ((page.height().value * scale).round() as i32).clamp(64, 3200);

    let render_cfg = PdfRenderConfig::new()
        .set_target_width(target_w)
        .set_maximum_height(target_h)
        .render_form_data(true)
        .render_annotations(true);

    let bitmap = page
        .render_with_config(&render_cfg)
        .map_err(|e| OcrError::internal(format!("PDFium rasterize error: {e}")))?;
    Ok(bitmap.as_image().into_rgb8())
}

#[derive(Debug)]
struct TextRun {
    text: String,
    x: f32,
    y_top: f32, // PDF coordinates inverted so 0 is top of page
    font_size: f32,
    is_bold: bool,
}

/// Fast native PDF layout-to-Markdown reconstructor using PDFium text segments & font metrics.
/// Emits `#`/`##`/`###` headings by relative font size, preserves paragraphs, lists, and aligned rows.
fn extract_structured_page_markdown(page: &PdfPage<'_>) -> String {
    let Ok(page_text) = page.text() else {
        return String::new();
    };
    let page_h = page.height().value;

    // 1. Collect text runs with top-down Y coordinates and font size/weight
    let mut runs: Vec<TextRun> = Vec::new();
    let mut font_sizes: Vec<f32> = Vec::new();

    for seg in page_text.segments().iter() {
        let txt = seg.text();
        let trimmed = txt.trim();
        if trimmed.is_empty() {
            continue;
        }
        let bounds = seg.bounds();
        let y_top = (page_h - bounds.top().value).max(0.0);
        let x = bounds.left().value;

        let mut fsize = (bounds.top().value - bounds.bottom().value).abs().max(6.0);
        let mut is_bold = false;
        if let Ok(chars) = seg.chars() {
            if let Some(ch) = chars.iter().find(|c| {
                c.unicode_char()
                    .map(|u| !u.is_whitespace())
                    .unwrap_or(false)
            }) {
                let s = ch.unscaled_font_size().value;
                if s > 3.0 {
                    fsize = s;
                }
                let fname = ch.font_name().to_ascii_lowercase();
                is_bold =
                    fname.contains("bold") || fname.contains("heavy") || fname.contains("black");
            }
        }
        font_sizes.push(fsize);
        runs.push(TextRun {
            text: trimmed.to_string(),
            x,
            y_top,
            font_size: fsize,
            is_bold,
        });
    }

    if runs.is_empty() {
        return String::new();
    }

    // 2. Estimate median body font size for heading detection
    font_sizes.sort_by(|a, b| a.total_cmp(b));
    let body_size = font_sizes[font_sizes.len() / 2].max(8.0);

    // 3. Group runs into visual lines (sorted top-to-bottom, then left-to-right)
    runs.sort_by(|a, b| {
        a.y_top
            .total_cmp(&b.y_top)
            .then_with(|| a.x.total_cmp(&b.x))
    });

    let mut lines: Vec<Vec<TextRun>> = Vec::new();
    for r in runs {
        let fits_last = if let Some(last) = lines.last() {
            let ref_y = last[0].y_top;
            let ref_sz = last[0].font_size;
            (r.y_top - ref_y).abs() <= (ref_sz * 0.45).max(3.5)
        } else {
            false
        };
        if fits_last {
            if let Some(last) = lines.last_mut() {
                last.push(r);
            }
        } else {
            lines.push(vec![r]);
        }
    }

    // 4. Render lines into Markdown blocks (headings, bullets, paragraphs)
    let mut blocks: Vec<String> = Vec::new();
    let mut cur_para: Vec<String> = Vec::new();
    let mut prev_y: Option<f32> = None;
    let mut prev_sz: f32 = body_size;

    let flush_para = |cur: &mut Vec<String>, out: &mut Vec<String>| {
        if !cur.is_empty() {
            out.push(cur.join(" "));
            cur.clear();
        }
    };

    for mut line in lines {
        line.sort_by(|a, b| a.x.total_cmp(&b.x));
        let y_top = line[0].y_top;
        let max_sz = line.iter().map(|r| r.font_size).fold(0.0f32, f32::max);
        let all_bold = line.iter().all(|r| r.is_bold);

        // Preserve horizontal column gaps when a line has multiple spaced cells
        let mut line_text = String::new();
        for (i, run) in line.iter().enumerate() {
            if i > 0 {
                line_text.push(' ');
            }
            line_text.push_str(&run.text);
        }
        let line_text = line_text.trim();
        if line_text.is_empty() {
            continue;
        }

        let is_h1 = max_sz >= body_size * 1.45 && line_text.len() <= 140;
        let is_h2 = !is_h1 && max_sz >= body_size * 1.20 && line_text.len() <= 140;
        let is_h3 =
            !is_h1 && !is_h2 && all_bold && max_sz >= body_size * 1.05 && line_text.len() <= 90;
        let is_bullet = line_text.starts_with('•')
            || line_text.starts_with("▪ ")
            || line_text.starts_with("- ")
            || line_text.starts_with("* ");

        if is_h1 || is_h2 || is_h3 {
            flush_para(&mut cur_para, &mut blocks);
            let prefix = if is_h1 {
                "# "
            } else if is_h2 {
                "## "
            } else {
                "### "
            };
            blocks.push(format!("{prefix}{line_text}"));
            prev_y = Some(y_top);
            prev_sz = max_sz;
            continue;
        }

        if is_bullet {
            flush_para(&mut cur_para, &mut blocks);
            let stripped = line_text
                .trim_start_matches('•')
                .trim_start_matches('▪')
                .trim_start_matches('-')
                .trim_start_matches('*')
                .trim();
            blocks.push(format!("- {stripped}"));
            prev_y = Some(y_top);
            prev_sz = max_sz;
            continue;
        }

        if let Some(py) = prev_y {
            let dy = y_top - py;
            if dy > (prev_sz * 1.65).max(18.0) {
                flush_para(&mut cur_para, &mut blocks);
            }
        }
        cur_para.push(line_text.to_string());
        prev_y = Some(y_top);
        prev_sz = max_sz;
    }

    flush_para(&mut cur_para, &mut blocks);
    blocks.join("\n\n")
}
