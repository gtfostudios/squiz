//! Pure-Rust DinkyPdf PDF backend (`--features dinkypdf-backend`).
//!
//! Multi-thread safe (`Send + Sync`, zero single-threaded C actor mutex, zero `libpdfium.so`
//! runtime dependency). Extracts positioned [`dinkypdf_ir::LayoutSpan`] geometry directly into
//! `squiz`'s shared XY-Cut + GFM table pipeline and rasterizes scanned pages via
//! [`dinkypdf_ir::render_page_rgb`] into [`crate::ocr_engine::SquizOcr`].

use std::collections::BTreeSet;
use std::sync::{mpsc, Arc};
use std::thread;

use image::RgbImage;
use dinkypdf_core::{ParseMode, ParseOptions, PdfDoc, SourceBytes};
use dinkypdf_ir::{extract_page_layout, render_page_rgb, PageLayoutData};

use crate::ocr_engine::SquizOcr;
use crate::pages::{clean_markdown, parse_page_selection, word_count};
use crate::pdf::{finalize_pdf_document, layout_runs_to_markdown, PdfBackend, TextRun};
use crate::types::{ConvertMode, DocumentOutput, OcrBoxOut, PageResult, SquizError};

/// Maximum rendered pixel edge length when rasterizing oversized pages for OCR (matches PDFium cap).
const MAX_OCR_RENDER_PX: f32 = 3200.0;

/// Pure-Rust, thread-safe PDF backend powered by `dinkypdf-core` and `dinkypdf-ir`.
pub struct DinkyPdfBackend {
    max_pdf_pages: usize,
    ocr_dpi: u16,
    ocr_engine: Arc<SquizOcr>,
}

impl DinkyPdfBackend {
    pub fn new(max_pdf_pages: usize, ocr_dpi: u16, ocr_engine: Arc<SquizOcr>) -> Self {
        Self {
            max_pdf_pages,
            ocr_dpi,
            ocr_engine,
        }
    }
}

impl PdfBackend for DinkyPdfBackend {
    fn name(&self) -> &'static str {
        "dinkypdf"
    }

    fn convert_pdf_bytes(
        &self,
        raw: Vec<u8>,
        mode: ConvertMode,
        page_spec: Option<String>,
        single_column: bool,
        include_boxes: bool,
    ) -> Result<DocumentOutput, SquizError> {
        // 1. Parse PDF with lenient real-world recovery while retaining all safety limits
        let parse_opts = ParseOptions {
            mode: ParseMode::LenientRecovery,
            ..ParseOptions::default()
        };
        let doc = PdfDoc::open_with_options(SourceBytes::from_vec(raw), &parse_opts)
            .map_err(|e| SquizError::bad_request(format!("Failed parsing PDF: {e}")))?;

        let (total_pages, doc_title) = match doc.summary() {
            Ok(summary) => {
                let title = summary
                    .metadata
                    .get("Title")
                    .map(|t| t.trim().to_string())
                    .filter(|s| !s.is_empty());
                (summary.page_count as usize, title)
            }
            Err(_) => {
                let count = doc
                    .pages()
                    .map_err(|e| SquizError::bad_request(format!("Failed reading PDF pages: {e}")))?
                    .len();
                (count, None)
            }
        };

        let selected = parse_page_selection(page_spec.as_deref(), total_pages, self.max_pdf_pages);

        // 2. First pass: extract native layout spans & classify digital vs scanned pages
        let mut page_slots: Vec<Option<PageResult>> = vec![None; selected.len()];
        let mut ocr_jobs: Vec<(usize, usize, f32)> = Vec::new(); // (slot_idx, page_idx, max_dim_pt)
        let mut used_methods: BTreeSet<&'static str> = BTreeSet::new();

        for (slot_idx, &idx) in selected.iter().enumerate() {
            let layout = extract_page_layout(&doc, idx).map_err(|e| {
                SquizError::internal(format!("Failed extracting PDF page {} layout: {e}", idx + 1))
            })?;

            let max_dim_pt = layout.width_pt.max(layout.height_pt);
            let native_chars: usize = layout
                .spans
                .iter()
                .map(|s| s.text.trim().chars().count())
                .sum();
            let has_large_image = layout.has_large_image || layout.image_coverage_ratio >= 0.25;
            let needs_ocr = mode == ConvertMode::Ocr
                || (mode == ConvertMode::Auto
                    && (native_chars < 30 || (native_chars < 200 && has_large_image)));

            if needs_ocr {
                ocr_jobs.push((slot_idx, idx, max_dim_pt));
            } else {
                let md = page_layout_to_markdown(&layout, single_column);
                used_methods.insert("native_pdf");
                let chars = md.chars().count();
                let words = word_count(&md);
                page_slots[slot_idx] = Some(PageResult {
                    page: idx + 1,
                    method: "native_pdf".to_string(),
                    chars,
                    words,
                    confidence: None,
                    markdown: md,
                    boxes: None,
                });
            }
        }

        // 3. Process OCR pages: pipeline pure-Rust rasterization (page N+1) with ONNX inference (page N)
        let mut confidences: Vec<f64> = Vec::new();
        if ocr_jobs.len() >= 2 {
            used_methods.insert("ocr_pdf");
            let job_count = ocr_jobs.len();
            let ocr_engine = Arc::clone(&self.ocr_engine);
            let ocr_dpi = self.ocr_dpi;
            let ocr_results =
                thread::scope(|scope| -> Result<Vec<(usize, PageResult)>, SquizError> {
                    let (tx, rx) = mpsc::sync_channel::<(usize, usize, RgbImage)>(2);
                    let consumer =
                        scope.spawn(move || -> Result<Vec<(usize, PageResult)>, SquizError> {
                            let mut done = Vec::with_capacity(job_count);
                            while let Ok((slot_idx, page_idx, rgb)) = rx.recv() {
                                let (md, conf, boxes) =
                                    ocr_engine.ocr_rgb_image(&rgb, single_column)?;
                                let md = clean_markdown(&md);
                                let chars = md.chars().count();
                                let words = word_count(&md);
                                done.push((
                                    slot_idx,
                                    PageResult {
                                        page: page_idx + 1,
                                        method: "ocr_pdf".to_string(),
                                        chars,
                                        words,
                                        confidence: conf,
                                        markdown: md,
                                        boxes: if include_boxes { Some(boxes) } else { None },
                                    },
                                ));
                            }
                            Ok(done)
                        });

                    let mut raster_err: Option<SquizError> = None;
                    for &(slot_idx, page_idx, max_dim_pt) in &ocr_jobs {
                        match rasterize_page_dinkypdf(&doc, page_idx, ocr_dpi, max_dim_pt) {
                            Ok(rgb) => {
                                if tx.send((slot_idx, page_idx, rgb)).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                raster_err = Some(e);
                                break;
                            }
                        }
                    }
                    drop(tx);

                    let consumer_res = consumer
                        .join()
                        .map_err(|_| SquizError::internal("PDF OCR pipeline worker panicked"))??;
                    if let Some(err) = raster_err {
                        return Err(err);
                    }
                    Ok(consumer_res)
                })?;

            for (slot_idx, pr) in ocr_results {
                if let Some(c) = pr.confidence {
                    confidences.push(c);
                }
                page_slots[slot_idx] = Some(pr);
            }
        } else if let Some(&(slot_idx, page_idx, max_dim_pt)) = ocr_jobs.first() {
            used_methods.insert("ocr_pdf");
            let rgb = rasterize_page_dinkypdf(&doc, page_idx, self.ocr_dpi, max_dim_pt)?;
            let (md, conf, boxes): (String, Option<f64>, Vec<OcrBoxOut>) =
                self.ocr_engine.ocr_rgb_image(&rgb, single_column)?;
            let md = clean_markdown(&md);
            if let Some(c) = conf {
                confidences.push(c);
            }
            let chars = md.chars().count();
            let words = word_count(&md);
            page_slots[slot_idx] = Some(PageResult {
                page: page_idx + 1,
                method: "ocr_pdf".to_string(),
                chars,
                words,
                confidence: conf,
                markdown: md,
                boxes: if include_boxes { Some(boxes) } else { None },
            });
        }

        let pages_out: Vec<PageResult> = page_slots.into_iter().flatten().collect();
        Ok(finalize_pdf_document(
            pages_out,
            total_pages,
            &used_methods,
            &confidences,
            doc_title,
        ))
    }
}

/// Convert `dinkypdf_ir::PageLayoutData` spans into normalized Markdown via `squiz`'s shared
/// XY-Cut + GFM table layout pipeline.
fn page_layout_to_markdown(layout: &PageLayoutData, single_column: bool) -> String {
    let mut fallback_parts: Vec<&str> = Vec::with_capacity(layout.spans.len());
    let mut runs: Vec<TextRun> = Vec::with_capacity(layout.spans.len());

    for span in &layout.spans {
        let trimmed = span.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        fallback_parts.push(trimmed);

        if !span.x.is_finite() || !span.y.is_finite() {
            continue;
        }
        let width = if span.width.is_finite() {
            span.width.max(1.0)
        } else {
            1.0
        };
        let height = if span.height.is_finite() {
            span.height.max(1.0)
        } else {
            1.0
        };
        let x1 = span.x;
        let x2 = (span.x + width).max(x1 + 1.0);
        let y_top = span.y.max(0.0);
        let y_bottom = (y_top + height).max(y_top + 1.0);
        let font_size = if span.font_size.is_finite() && span.font_size > 3.0 {
            span.font_size
        } else {
            height.abs().max(6.0)
        };

        runs.push(TextRun {
            text: trimmed.to_string(),
            x1,
            x2,
            y_top,
            y_bottom,
            font_size,
            is_bold: span.is_bold,
        });
    }

    let structured = layout_runs_to_markdown(runs, single_column);
    if structured.is_empty() {
        clean_markdown(&fallback_parts.join(" "))
    } else {
        clean_markdown(&structured)
    }
}

/// Rasterize a single page via `dinkypdf_ir::render_page_rgb`, capping effective DPI so oversized
/// blueprint pages stay within `MAX_OCR_RENDER_PX` on their longest edge.
fn rasterize_page_dinkypdf(
    doc: &PdfDoc,
    page_idx: usize,
    dpi: u16,
    max_dim_pt: f32,
) -> Result<RgbImage, SquizError> {
    let mut effective_dpi = f32::from(dpi).clamp(72.0, 600.0);
    if max_dim_pt > 1.0 {
        let cap_dpi = (MAX_OCR_RENDER_PX * 72.0) / max_dim_pt;
        if effective_dpi > cap_dpi {
            effective_dpi = cap_dpi.max(36.0);
        }
    }

    let (w, h, rgb) = render_page_rgb(doc, page_idx, effective_dpi).map_err(|e| {
        SquizError::internal(format!(
            "DinkyPdf rasterize error on page {}: {e}",
            page_idx + 1
        ))
    })?;
    if w == 0 || h == 0 {
        return Err(SquizError::internal("DinkyPdf returned empty RGB image"));
    }
    RgbImage::from_raw(w, h, rgb)
        .ok_or_else(|| SquizError::internal("DinkyPdf returned mismatched RGB buffer length"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AppConfig, PdfBackendKind};
    use crate::pdf::PdfEngine;
    use dinkypdf_core::{PdfDict, PdfObject, PdfStream, PdfVersion};
    use std::path::PathBuf;

    fn build_synthetic_pdf_bytes() -> Vec<u8> {
        let mut doc = PdfDoc::new_empty(PdfVersion::V1_7);

        let f_reg = doc.next_obj_id();
        let mut f1 = PdfDict::new();
        f1.insert("Type", PdfObject::name("Font"));
        f1.insert("Subtype", PdfObject::name("Type1"));
        f1.insert("BaseFont", PdfObject::name("Helvetica"));
        doc.set_object(f_reg, PdfObject::Dict(f1));

        let f_bold = doc.next_obj_id();
        let mut f2 = PdfDict::new();
        f2.insert("Type", PdfObject::name("Font"));
        f2.insert("Subtype", PdfObject::name("Type1"));
        f2.insert("BaseFont", PdfObject::name("Helvetica-Bold"));
        doc.set_object(f_bold, PdfObject::Dict(f2));

        let content = "\
            BT /F2 20 Tf 50 740 Td (DinkyPdf Quarterly Report) Tj ET\n\
            BT /F1 11 Tf 50 700 Td (Pure Rust PDF extraction produces structured Markdown cleanly.) Tj ET\n\
            BT /F2 11 Tf 50 660 Td (Item) Tj 180 0 Td (Status) Tj ET\n\
            BT /F1 11 Tf 50 642 Td (Parser) Tj 180 0 Td (Ready) Tj ET\n";
        let cid = doc.next_obj_id();
        let mut sdict = PdfDict::new();
        sdict.insert("Length", PdfObject::Int(content.len() as i64));
        doc.set_object(
            cid,
            PdfObject::Stream(PdfStream {
                dict: sdict,
                data: content.as_bytes().to_vec(),
            }),
        );

        let mut fonts = PdfDict::new();
        fonts.insert("F1", PdfObject::Ref(f_reg));
        fonts.insert("F2", PdfObject::Ref(f_bold));
        let mut res = PdfDict::new();
        res.insert("Font", PdfObject::Dict(fonts));

        let pid = doc.next_obj_id();
        doc.set_object(pid, PdfObject::Null);
        let pages_id = doc.next_obj_id();
        doc.set_object(pages_id, PdfObject::Null);
        let cat_id = doc.next_obj_id();
        doc.set_object(cat_id, PdfObject::Null);
        let info_id = doc.next_obj_id();

        let mut pdict = PdfDict::new();
        pdict.insert("Type", PdfObject::name("Page"));
        pdict.insert("Parent", PdfObject::Ref(pages_id));
        pdict.insert(
            "MediaBox",
            PdfObject::Array(vec![
                PdfObject::Real(0.0),
                PdfObject::Real(0.0),
                PdfObject::Real(612.0),
                PdfObject::Real(792.0),
            ]),
        );
        pdict.insert("Resources", PdfObject::Dict(res));
        pdict.insert("Contents", PdfObject::Ref(cid));
        doc.set_object(pid, PdfObject::Dict(pdict));

        let mut pages = PdfDict::new();
        pages.insert("Type", PdfObject::name("Pages"));
        pages.insert("Count", PdfObject::Int(1));
        pages.insert("Kids", PdfObject::Array(vec![PdfObject::Ref(pid)]));
        doc.set_object(pages_id, PdfObject::Dict(pages));

        let mut cat = PdfDict::new();
        cat.insert("Type", PdfObject::name("Catalog"));
        cat.insert("Pages", PdfObject::Ref(pages_id));
        doc.set_object(cat_id, PdfObject::Dict(cat));

        let mut info = PdfDict::new();
        info.insert("Title", PdfObject::String(b"DinkyPdf Smoke Doc".to_vec()));
        doc.set_object(info_id, PdfObject::Dict(info));

        doc.trailer.insert("Root", PdfObject::Ref(cat_id));
        doc.trailer.insert("Info", PdfObject::Ref(info_id));
        doc.to_bytes().expect("serialize synthetic PDF")
    }

    #[test]
    fn dinkypdf_backend_extracts_heading_paragraph_table_and_title() {
        let pdf_bytes = build_synthetic_pdf_bytes();
        let cfg = AppConfig::load(None, None, None, None, None).unwrap();
        let ocr = Arc::new(SquizOcr::new(cfg.ocr_cfg));
        let engine = PdfEngine::with_backend(
            PdfBackendKind::DinkyPdf,
            PathBuf::from("/nonexistent/lib"),
            10,
            150,
            ocr,
        );

        let out = engine
            .convert_pdf_bytes(pdf_bytes, ConvertMode::Fast, None, false, false)
            .expect("dinkypdf conversion must succeed");

        assert_eq!(out.total_pages, 1);
        assert_eq!(out.processed_pages, 1);
        assert_eq!(out.method, "native_pdf");
        assert_eq!(out.title.as_deref(), Some("DinkyPdf Smoke Doc"));
        assert!(
            out.markdown.contains("# DinkyPdf Quarterly Report"),
            "missing heading:\n{}",
            out.markdown
        );
        assert!(
            out.markdown.contains("Pure Rust PDF extraction"),
            "missing paragraph:\n{}",
            out.markdown
        );
        assert!(
            out.markdown.contains("| Item | Status |"),
            "missing table header:\n{}",
            out.markdown
        );
        assert!(
            out.markdown.contains("| Parser | Ready |"),
            "missing table row:\n{}",
            out.markdown
        );
    }

    #[test]
    fn auto_mode_falls_back_to_dinkypdf_when_pdfium_absent() {
        let pdf_bytes = build_synthetic_pdf_bytes();
        let cfg = AppConfig::load(None, None, None, None, None).unwrap();
        let ocr = Arc::new(SquizOcr::new(cfg.ocr_cfg));
        let engine = PdfEngine::with_backend(
            PdfBackendKind::Auto,
            PathBuf::from("/nonexistent/lib-dir-for-test"),
            10,
            150,
            ocr,
        );

        let out = engine
            .convert_pdf_bytes(pdf_bytes, ConvertMode::Fast, None, false, false)
            .expect("auto mode must succeed via dinkypdf when libpdfium.so is absent");
        assert!(out.markdown.contains("DinkyPdf Quarterly Report"));
    }

    #[test]
    fn dinkypdf_rasterize_produces_rgb_and_caps_oversized_pages() {
        let pdf_bytes = build_synthetic_pdf_bytes();
        let doc = PdfDoc::open_bytes(pdf_bytes).expect("open synthetic pdf");

        // Normal Letter page (792 pt tall) at 72 DPI -> ~612x792 RGB image
        let img = rasterize_page_dinkypdf(&doc, 0, 72, 792.0).expect("rasterize at 72 dpi");
        assert!(img.width() >= 600 && img.width() <= 620, "w={}", img.width());
        assert!(img.height() >= 780 && img.height() <= 800, "h={}", img.height());

        // Simulated oversized blueprint (4000 pt) requested at 300 DPI must cap effective DPI
        let capped = rasterize_page_dinkypdf(&doc, 0, 300, 4000.0).expect("rasterize capped");
        assert!(
            capped.width() <= MAX_OCR_RENDER_PX as u32 && capped.height() <= MAX_OCR_RENDER_PX as u32,
            "capped dims exceeded limit: {}x{}",
            capped.width(),
            capped.height()
        );
    }
}
