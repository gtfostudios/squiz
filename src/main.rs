//! `squiz` - Standalone Rust local OCR and document-to-Markdown engine.
//!
//! Supports both one-shot CLI conversion (`squiz convert <file>`) and a low-memory
//! loopback HTTP API daemon (`squiz serve`, default `127.0.0.1:8083`) exposing
//! `/health`, `/formats`, `/convert`, and `/convert-url`.
//!
//! Engines:
//! - PDF (native text + scanned OCR fallback): `pdfium-render` (`libpdfium.so`)
//! - Image OCR (PNG/JPG/WebP/TIFF/BMP/GIF): ONNX Runtime (`ort`) + PP-OCRv4 Det / PP-OCRv5 Rec
//! - Office & web documents: `calamine`, `quick-xml`, `sqwsh` (zip-reader), `htmd`, `scraper`
//! - Markdown normalization, TOC & RAG chunking: `scribbly-md`

mod cli;
mod config;
mod fetcher;
mod html;
mod ocr_engine;
mod office;
mod pages;
mod pdf;
mod types;

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, Multipart, Request, State};
use axum::http::header::CONTENT_TYPE;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use clap::Parser;
use reqwest::Client;
use serde::Deserialize;
use tokio::sync::Semaphore;

use crate::cli::{run_convert_cli, run_init, run_selftest, run_setup, run_status, Cli, Commands};
use crate::config::AppConfig;
use crate::fetcher::{build_safe_http_client, fetch_public_url};
use crate::html::convert_html_bytes;
use crate::ocr_engine::OcrEngine;
use crate::office::convert_office_bytes;
use crate::pages::{
    clean_markdown, detect_extension, supported_formats_map, word_count, HTML_EXTS, IMAGE_EXTS,
    OFFICE_EXTS, TEXT_EXTS,
};
use crate::pdf::PdfEngine;
use crate::types::{
    ConversionResult, ConvertMetadata, ConvertMode, ConvertResponse, FormatsResponse,
    HealthResponse, OcrError, PageResult,
};

struct AppState {
    started_at: Instant,
    max_file_bytes: usize,
    max_pdf_pages: usize,
    compute_label: String,
    active_jobs: AtomicUsize,
    job_semaphore: Semaphore,
    ocr: Arc<OcrEngine>,
    pdf: Arc<PdfEngine>,
    http_client: Client,
}

struct ActiveJobGuard<'a> {
    counter: &'a AtomicUsize,
}

impl<'a> ActiveJobGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}

impl Drop for ActiveJobGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Deserialize)]
struct Base64ConvertPayload {
    file_base64: Option<String>,
    filename: Option<String>,
    mode: Option<String>,
    pages: Option<String>,
    include_pages: Option<bool>,
    include_chunks: Option<bool>,
    include_plain_text: Option<bool>,
    chunk_max_chars: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct UrlConvertPayload {
    url: Option<String>,
    mode: Option<String>,
    pages: Option<String>,
    include_pages: Option<bool>,
    include_chunks: Option<bool>,
    include_plain_text: Option<bool>,
    chunk_max_chars: Option<usize>,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let cfg_path = cli.config.as_deref();

    let result: Result<(), String> = match cli.command {
        None => match AppConfig::load(cfg_path, None, None, None, None) {
            Ok(cfg) => run_server(cfg).await,
            Err(e) => Err(e),
        },
        Some(Commands::Serve {
            host,
            port,
            lib_dir,
            models_dir,
        }) => match AppConfig::load(
            cfg_path,
            host.as_deref(),
            port,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        ) {
            Ok(cfg) => run_server(cfg).await,
            Err(e) => Err(e),
        },
        Some(Commands::Convert {
            file,
            mode,
            pages,
            json,
            chunks,
            plain_text,
            out,
            lib_dir,
            models_dir,
        }) => match AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        ) {
            Ok(cfg) => run_convert_cli(
                &cfg,
                &file,
                &mode,
                pages,
                json,
                chunks,
                plain_text,
                out.as_deref(),
            ),
            Err(e) => Err(e),
        },
        Some(Commands::Setup {
            dir,
            skip_libs,
            skip_models,
            dry_run,
            force,
        }) => run_setup(&dir, skip_libs, skip_models, dry_run, force).await,
        Some(Commands::Init { output, force }) => run_init(&output, force),
        Some(Commands::Selftest {
            dir,
            lib_dir,
            models_dir,
        }) => match AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        ) {
            Ok(cfg) => run_selftest(&cfg, &dir),
            Err(e) => Err(e),
        },
        Some(Commands::Status { url, json }) => run_status(&url, json).await,
    };

    if let Err(err) = result {
        eprintln!("[squiz] Error: {err}");
        std::process::exit(1);
    }
}

async fn run_server(cfg: AppConfig) -> Result<(), String> {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let ocr = Arc::new(OcrEngine::new(cfg.ocr_cfg.clone()));
    let pdf = Arc::new(PdfEngine::spawn(
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));
    let http_client =
        build_safe_http_client().map_err(|e| format!("HTTP client error: {}", e.detail))?;

    let state = Arc::new(AppState {
        started_at: Instant::now(),
        max_file_bytes: cfg.max_file_bytes,
        max_pdf_pages: cfg.max_pdf_pages,
        compute_label: format!("CPU ({}, {} cores)", std::env::consts::ARCH, cpus),
        active_jobs: AtomicUsize::new(0),
        job_semaphore: Semaphore::new(cfg.max_concurrent),
        ocr: Arc::clone(&ocr),
        pdf,
        http_client,
    });

    // Background idle model unloader so low-RAM hosts reclaim ONNX memory between sporadic jobs
    if cfg.idle_unload_secs > 0 {
        let ocr_bg = Arc::clone(&ocr);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(30));
            loop {
                ticker.tick().await;
                if ocr_bg.maybe_unload_idle() {
                    eprintln!("[squiz] Unloaded idle ONNX sessions to reclaim RAM");
                }
            }
        });
    }

    // Allow headroom for base64 (+33%) + multipart headers while strictly enforcing max_file_bytes in handlers
    let body_limit = (cfg.max_file_bytes * 4) / 3 + (4 * 1024 * 1024);

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/formats", get(formats_handler))
        .route("/convert", post(convert_handler))
        .route("/convert-url", post(convert_url_handler))
        .layer(DefaultBodyLimit::max(body_limit))
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .map_err(|e| format!("Invalid bind address {}:{}: {e}", cfg.host, cfg.port))?;

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    eprintln!("[squiz] Rust OCR engine listening on http://{addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| format!("Server error: {e}"))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let uptime = (state.started_at.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    Json(HealthResponse {
        ok: true,
        status: "online",
        service: "squiz.service",
        engine: "Rust (PDFium + PP-OCRv4 Det + PP-OCRv5 English Rec + Calamine/QuickXML/HTMD)",
        compute: state.compute_label.clone(),
        max_file_bytes: state.max_file_bytes,
        max_pdf_pages: state.max_pdf_pages,
        uptime_seconds: uptime,
        active_jobs: state.active_jobs.load(Ordering::Relaxed),
        ocr_models_loaded: state.ocr.is_loaded(),
    })
}

async fn formats_handler(State(state): State<Arc<AppState>>) -> Json<FormatsResponse> {
    Json(FormatsResponse {
        ok: true,
        max_file_bytes: state.max_file_bytes,
        max_pdf_pages: state.max_pdf_pages,
        formats: supported_formats_map(),
    })
}

struct ParsedConvertInput {
    raw: Vec<u8>,
    filename: String,
    content_type: Option<String>,
    mode: ConvertMode,
    page_spec: Option<String>,
    include_pages: bool,
    include_chunks: bool,
    include_plain_text: bool,
    chunk_max_chars: usize,
}

async fn convert_handler(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Result<Json<ConvertResponse>, OcrError> {
    let started = Instant::now();
    let _job_guard = ActiveJobGuard::enter(&state.active_jobs);

    let ct = req
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    // 1. Parse either multipart/form-data (`file`) or application/json (`file_base64`)
    let ParsedConvertInput {
        raw,
        filename,
        content_type: file_ct,
        mode,
        page_spec,
        include_pages,
        include_chunks,
        include_plain_text,
        chunk_max_chars,
    } = if ct.starts_with("multipart/form-data") {
        let multipart = axum::extract::FromRequest::from_request(req, &state)
            .await
            .map_err(|e| OcrError::bad_request(format!("Invalid multipart payload: {e}")))?;
        parse_multipart(multipart, state.max_file_bytes).await?
    } else if ct.contains("application/json") {
        let Json(body): Json<Base64ConvertPayload> =
            axum::extract::FromRequest::from_request(req, &state)
                .await
                .map_err(|e| OcrError::bad_request(format!("Invalid JSON payload: {e}")))?;
        parse_base64_payload(body, state.max_file_bytes)?
    } else {
        return Err(OcrError::bad_request(
            "Provide multipart `file` or JSON `file_base64`.",
        ));
    };

    // 2. Acquire bounded concurrency slot before running CPU/memory-heavy parsing/OCR
    let _permit = state
        .job_semaphore
        .acquire()
        .await
        .map_err(|_| OcrError::internal("Concurrency semaphore closed"))?;

    let input_len = raw.len();
    let fname_clone = filename.clone();
    let ocr = Arc::clone(&state.ocr);
    let pdf = Arc::clone(&state.pdf);
    let max_bytes = state.max_file_bytes;

    let res = tokio::task::spawn_blocking(move || {
        run_conversion(
            raw,
            &fname_clone,
            file_ct.as_deref(),
            mode,
            page_spec,
            None,
            max_bytes,
            &ocr,
            &pdf,
        )
    })
    .await
    .map_err(|e| OcrError::internal(format!("Conversion task join error: {e}")))??;

    let latency_ms = started.elapsed().as_millis() as u64;
    Ok(Json(build_response(
        None,
        filename,
        input_len,
        res,
        latency_ms,
        include_pages,
        include_chunks,
        include_plain_text,
        chunk_max_chars,
    )))
}

async fn convert_url_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<UrlConvertPayload>,
) -> Result<Json<ConvertResponse>, OcrError> {
    let started = Instant::now();
    let _job_guard = ActiveJobGuard::enter(&state.active_jobs);

    let raw_url = body.url.as_deref().unwrap_or("").trim().to_string();
    if raw_url.is_empty() {
        return Err(OcrError::bad_request("Missing required `url` parameter."));
    }

    let mode = ConvertMode::parse(body.mode.as_deref().unwrap_or("auto"));
    let page_spec = body.pages;
    let include_pages = body.include_pages.unwrap_or(true);
    let include_chunks = body.include_chunks.unwrap_or(false);
    let include_plain_text = body.include_plain_text.unwrap_or(false);
    let chunk_max_chars = body.chunk_max_chars.unwrap_or(1200);

    // 1. Fetch remote document safely with SSRF DNS-hook protection
    let (final_url, filename, content_type, raw) =
        fetch_public_url(&state.http_client, &raw_url, state.max_file_bytes).await?;

    // 2. Acquire concurrency permit & convert
    let _permit = state
        .job_semaphore
        .acquire()
        .await
        .map_err(|_| OcrError::internal("Concurrency semaphore closed"))?;

    let input_len = raw.len();
    let fname_clone = filename.clone();
    let base_url_clone = final_url.clone();
    let ocr = Arc::clone(&state.ocr);
    let pdf = Arc::clone(&state.pdf);
    let max_bytes = state.max_file_bytes;

    let res = tokio::task::spawn_blocking(move || {
        run_conversion(
            raw,
            &fname_clone,
            Some(&content_type),
            mode,
            page_spec,
            Some(&base_url_clone),
            max_bytes,
            &ocr,
            &pdf,
        )
    })
    .await
    .map_err(|e| OcrError::internal(format!("Conversion task join error: {e}")))??;

    let latency_ms = started.elapsed().as_millis() as u64;
    Ok(Json(build_response(
        Some(final_url),
        filename,
        input_len,
        res,
        latency_ms,
        include_pages,
        include_chunks,
        include_plain_text,
        chunk_max_chars,
    )))
}

async fn parse_multipart(
    mut multipart: Multipart,
    max_file_bytes: usize,
) -> Result<ParsedConvertInput, OcrError> {
    let mut raw: Option<Vec<u8>> = None;
    let mut filename = "upload".to_string();
    let mut content_type: Option<String> = None;
    let mut mode = ConvertMode::Auto;
    let mut page_spec: Option<String> = None;
    let mut include_pages = true;
    let mut include_chunks = false;
    let mut include_plain_text = false;
    let mut chunk_max_chars = 1200usize;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| OcrError::bad_request(format!("Malformed multipart field: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    if !fname.is_empty() {
                        filename = fname.to_string();
                    }
                }
                content_type = field.content_type().map(|s| s.to_string());
                let mut buf = Vec::new();
                while let Some(chunk) = field
                    .chunk()
                    .await
                    .map_err(|e| OcrError::bad_request(format!("Upload read failed: {e}")))?
                {
                    if buf.len() + chunk.len() > max_file_bytes {
                        return Err(OcrError::payload_too_large(format!(
                            "File exceeds maximum size of {max_file_bytes} bytes."
                        )));
                    }
                    buf.extend_from_slice(&chunk);
                }
                raw = Some(buf);
            }
            "mode" => {
                if let Ok(t) = field.text().await {
                    mode = ConvertMode::parse(&t);
                }
            }
            "pages" => {
                if let Ok(t) = field.text().await {
                    if !t.trim().is_empty() {
                        page_spec = Some(t);
                    }
                }
            }
            "include_pages" => {
                if let Ok(t) = field.text().await {
                    let lower = t.trim().to_ascii_lowercase();
                    include_pages = !matches!(lower.as_str(), "0" | "false" | "no");
                }
            }
            "include_chunks" => {
                if let Ok(t) = field.text().await {
                    let lower = t.trim().to_ascii_lowercase();
                    include_chunks = matches!(lower.as_str(), "1" | "true" | "yes");
                }
            }
            "include_plain_text" => {
                if let Ok(t) = field.text().await {
                    let lower = t.trim().to_ascii_lowercase();
                    include_plain_text = matches!(lower.as_str(), "1" | "true" | "yes");
                }
            }
            "chunk_max_chars" => {
                if let Ok(t) = field.text().await {
                    if let Ok(v) = t.trim().parse::<usize>() {
                        chunk_max_chars = v.clamp(200, 16_000);
                    }
                }
            }
            _ => {}
        }
    }

    let bytes = raw
        .ok_or_else(|| OcrError::bad_request("Missing `file` upload or `file_base64` payload."))?;
    Ok(ParsedConvertInput {
        raw: bytes,
        filename,
        content_type,
        mode,
        page_spec,
        include_pages,
        include_chunks,
        include_plain_text,
        chunk_max_chars,
    })
}

fn parse_base64_payload(
    body: Base64ConvertPayload,
    max_file_bytes: usize,
) -> Result<ParsedConvertInput, OcrError> {
    let raw_b64 = body.file_base64.unwrap_or_default();
    let b64 = match raw_b64.split_once(',') {
        Some((_, after)) => after,
        None => raw_b64.as_str(),
    }
    .trim();

    if b64.is_empty() {
        return Err(OcrError::bad_request(
            "Missing `file` upload or `file_base64` payload.",
        ));
    }

    let max_b64_len = (max_file_bytes * 4) / 3 + 64;
    if b64.len() > max_b64_len {
        return Err(OcrError::payload_too_large(format!(
            "File exceeds maximum size of {max_file_bytes} bytes."
        )));
    }

    let decoded = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|_| OcrError::bad_request("Invalid base64 payload."))?;
    if decoded.len() > max_file_bytes {
        return Err(OcrError::payload_too_large(format!(
            "File exceeds maximum size of {max_file_bytes} bytes."
        )));
    }

    let filename = body
        .filename
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "document.bin".to_string());
    let mode = ConvertMode::parse(body.mode.as_deref().unwrap_or("auto"));
    let include_pages = body.include_pages.unwrap_or(true);
    let include_chunks = body.include_chunks.unwrap_or(false);
    let include_plain_text = body.include_plain_text.unwrap_or(false);
    let chunk_max_chars = body.chunk_max_chars.unwrap_or(1200);

    Ok(ParsedConvertInput {
        raw: decoded,
        filename,
        content_type: None,
        mode,
        page_spec: body.pages,
        include_pages,
        include_chunks,
        include_plain_text,
        chunk_max_chars,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_conversion(
    raw: Vec<u8>,
    filename: &str,
    content_type: Option<&str>,
    mode: ConvertMode,
    page_spec: Option<String>,
    base_url: Option<&str>,
    max_file_bytes: usize,
    ocr: &OcrEngine,
    pdf: &PdfEngine,
) -> Result<ConversionResult, OcrError> {
    if raw.is_empty() {
        return Err(OcrError::bad_request("Input file is empty."));
    }
    if raw.len() > max_file_bytes {
        return Err(OcrError::payload_too_large(format!(
            "File exceeds maximum size of {max_file_bytes} bytes."
        )));
    }

    let ext = detect_extension(filename, content_type, &raw);
    let ext_s = ext.as_str();

    if ext_s == ".pdf" {
        return pdf.convert_pdf_bytes(raw, mode, page_spec);
    }
    if IMAGE_EXTS.contains(&ext_s) {
        return ocr.convert_image_bytes(&raw, ext_s);
    }
    if HTML_EXTS.contains(&ext_s) {
        let (md, title) = convert_html_bytes(&raw, base_url);
        let chars = md.chars().count();
        let words = word_count(&md);
        return Ok(ConversionResult {
            markdown: md.clone(),
            pages: vec![PageResult {
                page: 1,
                method: "html_markdown".to_string(),
                chars,
                words,
                confidence: None,
                markdown: md,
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
        return Ok(ConversionResult {
            markdown: md.clone(),
            pages: vec![PageResult {
                page: 1,
                method: "plain_text".to_string(),
                chars,
                words,
                confidence: None,
                markdown: md,
            }],
            total_pages: 1,
            processed_pages: 1,
            method: "plain_text".to_string(),
            avg_confidence: None,
            detected_ext: ext,
            title: None,
        });
    }

    Err(OcrError::unsupported_media(format!(
        "Unsupported file format ({ext})"
    )))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_response(
    url: Option<String>,
    filename: String,
    input_bytes: usize,
    res: ConversionResult,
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
        },
        latency_ms,
        pages: if include_pages { Some(res.pages) } else { None },
        toc,
        plain_text,
        chunks,
    }
}
