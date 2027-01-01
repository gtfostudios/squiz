//! PDF-to-Markdown and scanned-PDF rasterization behind a pluggable [`PdfBackend`] architecture.
//!
//! - [`PdfiumBackend`]: default dynamically loaded `libpdfium.so` (`pdfium-render`) backend running
//!   inside a dedicated single-thread actor (zero `unsafe Send`).
//! - `DinkyPdfBackend` (`--features dinkypdf-backend`, in [`crate::pdf_dinkypdf`]): pure-Rust,
//!   multi-thread-safe PDF parser, layout extractor, and analytic CPU rasterizer with zero native
//!   shared-library requirement.
//!
//! Both backends feed the shared [`layout_runs_to_markdown`] (XY-Cut reading order + aligned GFM
//! table reconstruction) and [`finalize_pdf_document`] (running header/footer stripping + page join)
//! pipeline so Markdown output stays consistent across backends.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, OnceLock};
use std::thread;

use image::RgbImage;
use pdfium_render::prelude::*;

use crate::config::PdfBackendKind;
use crate::layout::{
    join_paragraph_lines, segment_reading_order, split_line_into_cells,
    strip_running_headers_footers, try_render_aligned_table, LayoutBox, LineCell,
};
use crate::ocr_engine::SquizOcr;
use crate::pages::{clean_markdown, parse_page_selection, round2, word_count};
#[cfg(feature = "dinkypdf-backend")]
use crate::pdf_dinkypdf::DinkyPdfBackend;
use crate::types::{ConvertMode, DocumentOutput, OcrBoxOut, PageResult, SquizError};

/// Common contract implemented by PDF parsing, layout extraction, and OCR rasterization backends.
pub trait PdfBackend: Send + Sync {
    fn name(&self) -> &'static str;

    fn convert_pdf_bytes(
        &self,
        raw: Vec<u8>,
        mode: ConvertMode,
        page_spec: Option<String>,
        single_column: bool,
        include_boxes: bool,
    ) -> Result<DocumentOutput, SquizError>;
}

struct PdfRequest {
    raw: Vec<u8>,
    mode: ConvertMode,
    page_spec: Option<String>,
    single_column: bool,
    include_boxes: bool,
    reply: mpsc::Sender<Result<DocumentOutput, SquizError>>,
}

/// Dynamically loaded `libpdfium.so` backend owning a lazy single-threaded worker actor.
pub struct PdfiumBackend {
    lib_dir: PathBuf,
    max_pdf_pages: usize,
    ocr_dpi: u16,
    ocr_engine: Arc<SquizOcr>,
    tx: OnceLock<Result<mpsc::Sender<PdfRequest>, String>>,
}

impl PdfiumBackend {
    /// Create a lazy PDFium backend handle. The dedicated worker thread and `libpdfium.so`
    /// are only initialized on the first PDF request (zero thread/RAM cost for non-PDF runs).
    pub fn new(
        lib_dir: PathBuf,
        max_pdf_pages: usize,
        ocr_dpi: u16,
        ocr_engine: Arc<SquizOcr>,
    ) -> Self {
        Self {
            lib_dir,
            max_pdf_pages,
            ocr_dpi,
            ocr_engine,
            tx: OnceLock::new(),
        }
    }

    fn sender(&self) -> Result<&mpsc::Sender<PdfRequest>, SquizError> {
        let res = self.tx.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<PdfRequest>();
            let lib_dir = self.lib_dir.clone();
            let max_pdf_pages = self.max_pdf_pages;
            let ocr_dpi = self.ocr_dpi;
            let ocr_engine = Arc::clone(&self.ocr_engine);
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
                                req.single_column,
                                req.include_boxes,
                                &ocr_engine,
                            ),
                            None => Err(SquizError::internal("PDFium failed to initialize")),
                        };
                        let _ = req.reply.send(res);
                    }
                })
                .map_err(|e| format!("failed spawning pdfium worker thread: {e}"))?;
            Ok(tx)
        });
        res.as_ref().map_err(|e| SquizError::internal(e.clone()))
    }
}

impl PdfBackend for PdfiumBackend {
    fn name(&self) -> &'static str {
        "pdfium"
    }

    fn convert_pdf_bytes(
        &self,
        raw: Vec<u8>,
        mode: ConvertMode,
        page_spec: Option<String>,
        single_column: bool,
        include_boxes: bool,
    ) -> Result<DocumentOutput, SquizError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.sender()?
            .send(PdfRequest {
                raw,
                mode,
                page_spec,
                single_column,
                include_boxes,
                reply: reply_tx,
            })
            .map_err(|_| SquizError::internal("PDFium worker thread stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| SquizError::internal("PDFium worker dropped reply"))?
    }
}

/// Top-level PDF engine dispatcher routing between [`PdfiumBackend`] and opt-in `DinkyPdfBackend`.
pub struct PdfEngine {
    backend_kind: PdfBackendKind,
    #[cfg(feature = "dinkypdf-backend")]
    lib_dir: PathBuf,
    pdfium: PdfiumBackend,
    #[cfg(feature = "dinkypdf-backend")]
    dinkypdf: DinkyPdfBackend,
    #[cfg(feature = "dinkypdf-backend")]
    auto_pdfium_available: OnceLock<bool>,
}

impl PdfEngine {
    /// Create a lazy PDF engine handle using `PdfBackendKind::Auto` (preserves public library API).
    pub fn spawn(
        lib_dir: PathBuf,
        max_pdf_pages: usize,
        ocr_dpi: u16,
        ocr_engine: Arc<SquizOcr>,
    ) -> Self {
        Self::with_backend(
            PdfBackendKind::Auto,
            lib_dir,
            max_pdf_pages,
            ocr_dpi,
            ocr_engine,
        )
    }

    /// Create a lazy PDF engine handle with an explicit [`PdfBackendKind`] selection policy.
    pub fn with_backend(
        backend_kind: PdfBackendKind,
        lib_dir: PathBuf,
        max_pdf_pages: usize,
        ocr_dpi: u16,
        ocr_engine: Arc<SquizOcr>,
    ) -> Self {
        #[cfg(feature = "dinkypdf-backend")]
        let dinkypdf = DinkyPdfBackend::new(max_pdf_pages, ocr_dpi, Arc::clone(&ocr_engine));
        #[cfg(feature = "dinkypdf-backend")]
        let lib_dir_copy = lib_dir.clone();

        let pdfium = PdfiumBackend::new(lib_dir, max_pdf_pages, ocr_dpi, ocr_engine);

        Self {
            backend_kind,
            #[cfg(feature = "dinkypdf-backend")]
            lib_dir: lib_dir_copy,
            pdfium,
            #[cfg(feature = "dinkypdf-backend")]
            dinkypdf,
            #[cfg(feature = "dinkypdf-backend")]
            auto_pdfium_available: OnceLock::new(),
        }
    }

    /// Configured backend selection mode (`auto`, `pdfium`, or `dinkypdf`).
    pub fn backend_kind(&self) -> PdfBackendKind {
        self.backend_kind
    }

    #[cfg(feature = "dinkypdf-backend")]
    fn has_pdfium(&self) -> bool {
        *self
            .auto_pdfium_available
            .get_or_init(|| probe_pdfium_available(&self.lib_dir))
    }

    /// Resolve the active [`PdfBackend`] for this engine according to [`PdfBackendKind`] and build features.
    fn resolve_backend(&self) -> Result<&dyn PdfBackend, SquizError> {
        match self.backend_kind {
            PdfBackendKind::Pdfium => Ok(&self.pdfium),
            PdfBackendKind::DinkyPdf => {
                #[cfg(feature = "dinkypdf-backend")]
                {
                    Ok(&self.dinkypdf)
                }
                #[cfg(not(feature = "dinkypdf-backend"))]
                {
                    Err(SquizError::bad_request(
                        "DinkyPdf PDF backend is not enabled in this build. Rebuild squiz with `--features dinkypdf-backend`, or use `--pdf-backend pdfium` / `--pdf-backend auto`.",
                    ))
                }
            }
            PdfBackendKind::Auto => {
                #[cfg(feature = "dinkypdf-backend")]
                {
                    if self.has_pdfium() {
                        Ok(&self.pdfium)
                    } else {
                        Ok(&self.dinkypdf)
                    }
                }
                #[cfg(not(feature = "dinkypdf-backend"))]
                {
                    Ok(&self.pdfium)
                }
            }
        }
    }

    pub fn convert_pdf_bytes(
        &self,
        raw: Vec<u8>,
        mode: ConvertMode,
        page_spec: Option<String>,
        single_column: bool,
        include_boxes: bool,
    ) -> Result<DocumentOutput, SquizError> {
        let backend = self.resolve_backend()?;
        backend.convert_pdf_bytes(raw, mode, page_spec, single_column, include_boxes)
    }
}

#[cfg(feature = "dinkypdf-backend")]
fn probe_pdfium_available(lib_dir: &PathBuf) -> bool {
    let local_lib = Pdfium::pdfium_platform_library_name_at_path(lib_dir);
    if Pdfium::bind_to_library(&local_lib).is_ok() {
        return true;
    }
    Pdfium::bind_to_system_library().is_ok()
}

fn load_pdfium(lib_dir: &PathBuf) -> Result<Pdfium, SquizError> {
    let bindings = Pdfium::bind_to_library(Pdfium::pdfium_platform_library_name_at_path(lib_dir))
        .or_else(|_| Pdfium::bind_to_system_library())
        .map_err(|e| {
            SquizError::internal(format!(
                "Failed loading libpdfium.so from {}: {e}",
                lib_dir.display()
            ))
        })?;
    Ok(Pdfium::new(bindings))
}

#[allow(clippy::too_many_arguments)]
fn process_pdf(
    pdfium: &Pdfium,
    raw: &[u8],
    mode: ConvertMode,
    page_spec: Option<&str>,
    max_pdf_pages: usize,
    ocr_dpi: u16,
    single_column: bool,
    include_boxes: bool,
    ocr_engine: &SquizOcr,
) -> Result<DocumentOutput, SquizError> {
    // 1. Load PDF from memory slice
    let doc = pdfium
        .load_pdf_from_byte_slice(raw, None)
        .map_err(|e| SquizError::bad_request(format!("Failed parsing PDF: {e}")))?;

    let total_pages = doc.pages().len() as usize;
    let selected = parse_page_selection(page_spec, total_pages, max_pdf_pages);
    let doc_title = doc
        .metadata()
        .get(PdfDocumentMetadataTagType::Title)
        .map(|t| t.value().trim().to_string())
        .filter(|s| !s.is_empty());

    // 2. First pass: classify pages (native text vs scanned OCR) so we can pipeline multi-page OCR
    let mut page_slots: Vec<Option<PageResult>> = vec![None; selected.len()];
    let mut ocr_jobs: Vec<(usize, usize)> = Vec::new(); // (slot_idx, page_idx)
    let mut used_methods: BTreeSet<&'static str> = BTreeSet::new();

    for (slot_idx, &idx) in selected.iter().enumerate() {
        let page = doc.pages().get(idx as u16).map_err(|e| {
            SquizError::internal(format!("Failed accessing PDF page {}: {e}", idx + 1))
        })?;

        let native_text = page
            .text()
            .map(|t| t.all().trim().to_string())
            .unwrap_or_default();

        let native_len = native_text.chars().count();
        let needs_ocr = mode == ConvertMode::Ocr
            || (mode == ConvertMode::Auto
                && (native_len < 30 || (native_len < 200 && page_has_large_image(&page))));

        if needs_ocr {
            ocr_jobs.push((slot_idx, idx));
        } else {
            let structured = extract_structured_page_markdown(&page, single_column);
            let md = if structured.is_empty() {
                clean_markdown(&native_text)
            } else {
                clean_markdown(&structured)
            };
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

    // 3. Process OCR pages: pipeline PDFium rasterization (page N+1) with ONNX inference (page N)
    let mut confidences: Vec<f64> = Vec::new();
    if ocr_jobs.len() >= 2 {
        used_methods.insert("ocr_pdf");
        let job_count = ocr_jobs.len();
        let ocr_results = thread::scope(|scope| -> Result<Vec<(usize, PageResult)>, SquizError> {
            let (tx, rx) = mpsc::sync_channel::<(usize, usize, RgbImage)>(2);
            let consumer = scope.spawn(move || -> Result<Vec<(usize, PageResult)>, SquizError> {
                let mut done = Vec::with_capacity(job_count);
                while let Ok((slot_idx, page_idx, rgb)) = rx.recv() {
                    let (md, conf, boxes) = ocr_engine.ocr_rgb_image(&rgb, single_column)?;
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
            for &(slot_idx, page_idx) in &ocr_jobs {
                let page = match doc.pages().get(page_idx as u16) {
                    Ok(p) => p,
                    Err(e) => {
                        raster_err = Some(SquizError::internal(format!(
                            "Failed accessing PDF page {}: {e}",
                            page_idx + 1
                        )));
                        break;
                    }
                };
                match rasterize_page(&page, ocr_dpi) {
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
    } else if let Some(&(slot_idx, page_idx)) = ocr_jobs.first() {
        used_methods.insert("ocr_pdf");
        let page = doc.pages().get(page_idx as u16).map_err(|e| {
            SquizError::internal(format!("Failed accessing PDF page {}: {e}", page_idx + 1))
        })?;
        let rgb = rasterize_page(&page, ocr_dpi)?;
        let (md, conf, boxes): (String, Option<f64>, Vec<OcrBoxOut>) =
            ocr_engine.ocr_rgb_image(&rgb, single_column)?;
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

/// Finalize per-page results into a normalized [`DocumentOutput`]: strips repeated running
/// headers/footers on multi-page PDFs (`>= 3` pages), joins pages with Markdown markers,
/// and computes overall conversion method and mean OCR confidence.
pub(crate) fn finalize_pdf_document(
    mut pages_out: Vec<PageResult>,
    total_pages: usize,
    used_methods: &BTreeSet<&'static str>,
    confidences: &[f64],
    doc_title: Option<String>,
) -> DocumentOutput {
    // 1. Strip repeated running headers/footers across multi-page PDFs (>= 3 pages)
    if pages_out.len() >= 3 {
        let mut page_mds: Vec<String> = pages_out.iter().map(|p| p.markdown.clone()).collect();
        if strip_running_headers_footers(&mut page_mds) > 0 {
            for (pr, new_md) in pages_out.iter_mut().zip(page_mds) {
                pr.chars = new_md.chars().count();
                pr.words = word_count(&new_md);
                pr.markdown = new_md;
            }
        }
    }

    // 2. Join pages with clean Markdown page separators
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

    DocumentOutput {
        markdown: full_md,
        processed_pages: pages_out.len(),
        pages: pages_out,
        total_pages,
        method: overall_method.to_string(),
        avg_confidence: avg_conf,
        detected_ext: ".pdf".to_string(),
        title: doc_title,
    }
}

/// Returns `true` when a PDF page contains an embedded raster image covering >= 25% of page area.
/// Used in `auto` mode so pages with a text header/footer plus a scanned image still trigger OCR.
fn page_has_large_image(page: &PdfPage<'_>) -> bool {
    let page_area = (page.width().value * page.height().value).max(1.0);
    let min_area = page_area * 0.25;
    for obj in page.objects().iter() {
        if obj.object_type() == PdfPageObjectType::Image {
            if let Ok(bounds) = obj.bounds() {
                let area = bounds.width().value.abs() * bounds.height().value.abs();
                if area >= min_area {
                    return true;
                }
            }
        }
    }
    false
}

fn rasterize_page(page: &PdfPage<'_>, dpi: u16) -> Result<RgbImage, SquizError> {
    let scale = dpi as f32 / 72.0;
    let target_w = ((page.width().value * scale).round() as i32).clamp(64, 3200);
    let target_h = ((page.height().value * scale).round() as i32).clamp(64, 3200);

    // Render directly into 3-byte RGB8 (BGR + reverse_byte_order) to avoid the
    // BGRA -> RGBA -> RGB8 triple-allocation (~51 MiB transient churn per 220 DPI A4 page).
    let render_cfg = PdfRenderConfig::new()
        .set_target_width(target_w)
        .set_maximum_height(target_h)
        .set_format(PdfBitmapFormat::BGR)
        .set_reverse_byte_order(true)
        .render_form_data(true)
        .render_annotations(true);

    let bitmap = page
        .render_with_config(&render_cfg)
        .map_err(|e| SquizError::internal(format!("PDFium rasterize error: {e}")))?;
    let w = bitmap.width() as u32;
    let h = bitmap.height() as u32;
    if w == 0 || h == 0 {
        return Err(SquizError::internal("PDFium returned empty bitmap"));
    }

    let raw = bitmap.as_raw_bytes();
    let row_bytes = (w as usize) * 3;
    let stride = raw.len() / (h as usize);
    if stride == row_bytes && raw.len() == row_bytes * (h as usize) {
        // Zero-copy fast path when PDFium's 4-byte aligned stride matches width * 3
        RgbImage::from_raw(w, h, raw)
            .ok_or_else(|| SquizError::internal("Failed constructing zero-copy RGB bitmap"))
    } else if stride >= row_bytes && raw.len() >= stride * (h as usize) {
        // Strip 1..=3 alignment pad bytes per row in a single tight pass
        let mut packed = Vec::with_capacity(row_bytes * (h as usize));
        for y in 0..(h as usize) {
            let start = y * stride;
            packed.extend_from_slice(&raw[start..start + row_bytes]);
        }
        RgbImage::from_raw(w, h, packed)
            .ok_or_else(|| SquizError::internal("Failed constructing packed RGB bitmap"))
    } else {
        // Safe fallback if a PDFium build ignores BGR format
        Ok(bitmap.as_image().into_rgb8())
    }
}

/// Positioned text run in top-down page coordinates (`y_top < y_bottom`, `x1 < x2`).
#[derive(Debug)]
pub(crate) struct TextRun {
    pub text: String,
    pub x1: f32,
    pub x2: f32,
    pub y_top: f32,
    pub y_bottom: f32,
    pub font_size: f32,
    pub is_bold: bool,
}

/// Fast native PDF layout-to-Markdown reconstructor using PDFium text segments & font metrics.
fn extract_structured_page_markdown(page: &PdfPage<'_>, single_column: bool) -> String {
    let Ok(page_text) = page.text() else {
        return String::new();
    };
    let page_h = page.height().value;

    let mut runs: Vec<TextRun> = Vec::new();
    for seg in page_text.segments().iter() {
        let txt = seg.text();
        let trimmed = txt.trim();
        if trimmed.is_empty() {
            continue;
        }
        let bounds = seg.bounds();
        let y_top = (page_h - bounds.top().value).max(0.0);
        let y_bottom = (page_h - bounds.bottom().value).max(y_top + 1.0);
        let x1 = bounds.left().value;
        let x2 = bounds.right().value.max(x1 + 1.0);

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
        runs.push(TextRun {
            text: trimmed.to_string(),
            x1,
            x2,
            y_top,
            y_bottom,
            font_size: fsize,
            is_bold,
        });
    }

    layout_runs_to_markdown(runs, single_column)
}

/// Shared native PDF layout-to-Markdown reconstructor used by both [`PdfiumBackend`] and
/// `DinkyPdfBackend`. Supports multi-column XY-Cut reading order, native aligned GFM tables,
/// `#`/`##`/`###` headings, bullet lists, and paragraph grouping.
pub(crate) fn layout_runs_to_markdown(runs: Vec<TextRun>, single_column: bool) -> String {
    if runs.is_empty() {
        return String::new();
    }

    // 1. Estimate median body font size for heading detection
    let mut font_sizes: Vec<f32> = runs.iter().map(|r| r.font_size).collect();
    font_sizes.sort_by(|a, b| a.total_cmp(b));
    let body_size = font_sizes[font_sizes.len() / 2].max(8.0);

    // 2. Segment runs into reading-order column regions (unless single_column or tabular)
    let layout_boxes: Vec<LayoutBox> = runs
        .iter()
        .enumerate()
        .map(|(id, r)| LayoutBox {
            id,
            x1: r.x1,
            y1: r.y_top,
            x2: r.x2,
            y2: r.y_bottom,
        })
        .collect();
    let regions = segment_reading_order(&layout_boxes, single_column);

    let mut all_blocks: Vec<String> = Vec::new();
    for region_ids in regions {
        let mut region_runs: Vec<&TextRun> = region_ids.iter().map(|&i| &runs[i]).collect();
        region_runs.sort_by(|a, b| {
            a.y_top
                .total_cmp(&b.y_top)
                .then_with(|| a.x1.total_cmp(&b.x1))
        });

        // 3. Group runs into visual lines
        let mut lines: Vec<Vec<&TextRun>> = Vec::new();
        for r in region_runs {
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

        render_region_lines(lines, body_size, &mut all_blocks);
    }

    all_blocks.join("\n\n")
}

fn render_region_lines(lines: Vec<Vec<&TextRun>>, body_size: f32, blocks: &mut Vec<String>) {
    let mut cur_para: Vec<String> = Vec::new();
    let mut table_buf: Vec<Vec<LineCell>> = Vec::new();
    let mut prev_y: Option<f32> = None;
    let mut prev_sz: f32 = body_size;

    let flush_para = |cur: &mut Vec<String>, out: &mut Vec<String>| {
        if !cur.is_empty() {
            out.push(join_paragraph_lines(cur));
            cur.clear();
        }
    };

    let flush_table = |tbuf: &mut Vec<Vec<LineCell>>, out: &mut Vec<String>| {
        if tbuf.is_empty() {
            return;
        }
        if let Some(md_table) = try_render_aligned_table(tbuf) {
            out.push(md_table);
        } else {
            for row in tbuf.iter() {
                let text = row
                    .iter()
                    .map(|c| c.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                if !text.trim().is_empty() {
                    out.push(text);
                }
            }
        }
        tbuf.clear();
    };

    let col_gap_thresh = (body_size * 1.6).max(16.0);

    for mut line in lines {
        line.sort_by(|a, b| a.x1.total_cmp(&b.x1));
        let y_top = line[0].y_top;
        let max_sz = line.iter().map(|r| r.font_size).fold(0.0f32, f32::max);
        let all_bold = line.iter().all(|r| r.is_bold);

        // Check if this line splits into 2+ horizontally separated table cells
        let cell_inputs: Vec<(f32, f32, &str)> =
            line.iter().map(|r| (r.x1, r.x2, r.text.as_str())).collect();
        let cells = split_line_into_cells(&cell_inputs, col_gap_thresh);
        if cells.len() >= 2 && max_sz < body_size * 1.35 {
            flush_para(&mut cur_para, blocks);
            table_buf.push(cells);
            prev_y = Some(y_top);
            prev_sz = max_sz;
            continue;
        } else if !table_buf.is_empty() {
            flush_table(&mut table_buf, blocks);
        }

        let line_text = line
            .iter()
            .map(|r| r.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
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
            flush_para(&mut cur_para, blocks);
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
            flush_para(&mut cur_para, blocks);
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
                flush_para(&mut cur_para, blocks);
            }
        }
        cur_para.push(line_text.to_string());
        prev_y = Some(y_top);
        prev_sz = max_sz;
    }

    flush_table(&mut table_buf, blocks);
    flush_para(&mut cur_para, blocks);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "dinkypdf-backend"))]
    use crate::config::AppConfig;

    #[test]
    fn layout_runs_reconstructs_heading_paragraph_and_gfm_table() {
        let runs = vec![
            TextRun {
                text: "Annual Report".into(),
                x1: 50.0,
                x2: 260.0,
                y_top: 40.0,
                y_bottom: 62.0,
                font_size: 20.0,
                is_bold: true,
            },
            TextRun {
                text: "Summary line one.".into(),
                x1: 50.0,
                x2: 200.0,
                y_top: 90.0,
                y_bottom: 102.0,
                font_size: 11.0,
                is_bold: false,
            },
            TextRun {
                text: "Metric".into(),
                x1: 50.0,
                x2: 110.0,
                y_top: 130.0,
                y_bottom: 142.0,
                font_size: 11.0,
                is_bold: true,
            },
            TextRun {
                text: "Value".into(),
                x1: 220.0,
                x2: 280.0,
                y_top: 130.0,
                y_bottom: 142.0,
                font_size: 11.0,
                is_bold: true,
            },
            TextRun {
                text: "Latency".into(),
                x1: 50.0,
                x2: 110.0,
                y_top: 148.0,
                y_bottom: 160.0,
                font_size: 11.0,
                is_bold: false,
            },
            TextRun {
                text: "12 ms".into(),
                x1: 220.0,
                x2: 280.0,
                y_top: 148.0,
                y_bottom: 160.0,
                font_size: 11.0,
                is_bold: false,
            },
        ];
        let md = layout_runs_to_markdown(runs, false);
        assert!(md.contains("# Annual Report"), "got:\n{md}");
        assert!(md.contains("Summary line one."), "got:\n{md}");
        assert!(md.contains("| Metric | Value |"), "got:\n{md}");
        assert!(md.contains("| Latency | 12 ms |"), "got:\n{md}");
    }

    #[cfg(not(feature = "dinkypdf-backend"))]
    #[test]
    fn dinkypdf_backend_request_errors_helpfully_without_feature() {
        let cfg = AppConfig::load(None, None, None, None, None).unwrap();
        let ocr = Arc::new(SquizOcr::new(cfg.ocr_cfg));
        let engine = PdfEngine::with_backend(
            PdfBackendKind::DinkyPdf,
            PathBuf::from("/nonexistent/lib"),
            10,
            150,
            ocr,
        );
        let err = engine
            .convert_pdf_bytes(b"%PDF-1.7\n".to_vec(), ConvertMode::Auto, None, false, false)
            .expect_err("must fail without dinkypdf-backend feature");
        assert!(
            err.detail.contains("--features dinkypdf-backend"),
            "unexpected error detail: {}",
            err.detail
        );
    }
}
