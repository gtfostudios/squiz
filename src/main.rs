//! `squiz` binary entrypoint — CLI, loopback HTTP API daemon, and stdio MCP server.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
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

use squiz::cli::{
    run_convert_cli, run_init, run_selftest, run_setup, run_status, Cli, Commands, ConvertCliOpts,
};
use squiz::config::AppConfig;
use squiz::fetcher::{build_safe_http_client, fetch_public_url};
use squiz::mcp::run_mcp_stdio;
use squiz::ocr_engine::OcrEngine;
use squiz::pages::supported_formats_map;
use squiz::pdf::PdfEngine;
use squiz::types::{ConvertMode, ConvertResponse, FormatsResponse, HealthResponse, OcrError};
use squiz::{build_response, run_conversion, sha256_hex};

struct AppState {
    started_at: Instant,
    max_file_bytes: usize,
    max_pdf_pages: usize,
    compute_label: String,
    active_jobs: AtomicUsize,
    job_semaphore: Semaphore,
    ocr: Arc<OcrEngine>,
    pdf: Arc<PdfEngine>,
    http_client: OnceLock<Result<Client, String>>,
}

impl AppState {
    fn get_http_client(&self) -> Result<&Client, OcrError> {
        let res = self
            .http_client
            .get_or_init(|| build_safe_http_client().map_err(|e| e.detail));
        res.as_ref().map_err(|msg| OcrError::internal(msg.clone()))
    }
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
    include_boxes: Option<bool>,
    single_column: Option<bool>,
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
    include_boxes: Option<bool>,
    single_column: Option<bool>,
    chunk_max_chars: Option<usize>,
}

fn build_tokio_runtime() -> Result<tokio::runtime::Runtime, String> {
    // Lean 2-worker async runtime for loopback HTTP/MCP/setup (avoids 4-32 idle worker threads)
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("Failed initializing Tokio runtime: {e}"))
}

fn main() {
    let cli = Cli::parse();
    let cfg_path = cli.config.as_deref();

    let result: Result<(), String> = match cli.command {
        None => AppConfig::load(cfg_path, None, None, None, None)
            .and_then(|cfg| build_tokio_runtime()?.block_on(run_server(cfg))),
        Some(Commands::Serve {
            host,
            port,
            lib_dir,
            models_dir,
        }) => AppConfig::load(
            cfg_path,
            host.as_deref(),
            port,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        )
        .and_then(|cfg| build_tokio_runtime()?.block_on(run_server(cfg))),
        Some(Commands::Convert {
            file,
            mode,
            pages,
            json,
            chunks,
            plain_text,
            boxes,
            frontmatter,
            single_column,
            out,
            out_dir,
            incremental,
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
                &ConvertCliOpts {
                    mode_raw: mode,
                    pages,
                    as_json: json,
                    include_chunks: chunks,
                    include_plain_text: plain_text,
                    include_boxes: boxes,
                    frontmatter,
                    single_column,
                    out_path: out,
                    out_dir,
                    incremental,
                },
            ),
            Err(e) => Err(e),
        },
        Some(Commands::Setup {
            dir,
            lang,
            skip_libs,
            skip_models,
            dry_run,
            force,
        }) => build_tokio_runtime().and_then(|rt| {
            rt.block_on(run_setup(
                &dir,
                &lang,
                skip_libs,
                skip_models,
                dry_run,
                force,
            ))
        }),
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
        Some(Commands::Status { url, json }) => {
            build_tokio_runtime().and_then(|rt| rt.block_on(run_status(&url, json)))
        }
        Some(Commands::Mcp {
            lib_dir,
            models_dir,
        }) => AppConfig::load(
            cfg_path,
            None,
            None,
            lib_dir.as_deref(),
            models_dir.as_deref(),
        )
        .and_then(|cfg| build_tokio_runtime()?.block_on(run_mcp_stdio(cfg))),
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
    let state = Arc::new(AppState {
        started_at: Instant::now(),
        max_file_bytes: cfg.max_file_bytes,
        max_pdf_pages: cfg.max_pdf_pages,
        compute_label: format!("CPU ({}, {} cores)", std::env::consts::ARCH, cpus),
        active_jobs: AtomicUsize::new(0),
        job_semaphore: Semaphore::new(cfg.max_concurrent),
        ocr: Arc::clone(&ocr),
        pdf,
        http_client: OnceLock::new(),
    });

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
        engine: "Rust (PDFium + PP-OCRv4/v5 Rotated-Quad OCR + XY-Cut Layout + Office/Email/HTML)",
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
    include_boxes: bool,
    single_column: bool,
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

    let ParsedConvertInput {
        raw,
        filename,
        content_type: file_ct,
        mode,
        page_spec,
        include_pages,
        include_chunks,
        include_plain_text,
        include_boxes,
        single_column,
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

    let _permit = state
        .job_semaphore
        .acquire()
        .await
        .map_err(|_| OcrError::internal("Concurrency semaphore closed"))?;

    let input_len = raw.len();
    let sha = sha256_hex(&raw);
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
            single_column,
            include_boxes,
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
        Some(sha),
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
    let include_boxes = body.include_boxes.unwrap_or(false);
    let single_column = body.single_column.unwrap_or(false);
    let chunk_max_chars = body.chunk_max_chars.unwrap_or(1200);

    let http_client = state.get_http_client()?;
    let (final_url, filename, content_type, raw) =
        fetch_public_url(http_client, &raw_url, state.max_file_bytes).await?;

    let _permit = state
        .job_semaphore
        .acquire()
        .await
        .map_err(|_| OcrError::internal("Concurrency semaphore closed"))?;

    let input_len = raw.len();
    let sha = sha256_hex(&raw);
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
            single_column,
            include_boxes,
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
        Some(sha),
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
    let mut include_boxes = false;
    let mut single_column = false;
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
            "include_boxes" => {
                if let Ok(t) = field.text().await {
                    let lower = t.trim().to_ascii_lowercase();
                    include_boxes = matches!(lower.as_str(), "1" | "true" | "yes");
                }
            }
            "single_column" => {
                if let Ok(t) = field.text().await {
                    let lower = t.trim().to_ascii_lowercase();
                    single_column = matches!(lower.as_str(), "1" | "true" | "yes");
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
        include_boxes,
        single_column,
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
    let include_boxes = body.include_boxes.unwrap_or(false);
    let single_column = body.single_column.unwrap_or(false);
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
        include_boxes,
        single_column,
        chunk_max_chars,
    })
}
