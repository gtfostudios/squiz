//! Single-file and parallel directory batch conversion CLI handlers.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::config::AppConfig;
use crate::ocr_engine::OcrEngine;
use crate::pages::word_count;
use crate::pdf::PdfEngine;
use crate::types::ConvertMode;
use crate::{build_response, format_yaml_frontmatter, run_conversion, sha256_hex};

#[derive(Debug, Clone)]
pub struct ConvertCliOpts {
    pub mode_raw: String,
    pub pages: Option<String>,
    pub as_json: bool,
    pub include_chunks: bool,
    pub include_plain_text: bool,
    pub include_boxes: bool,
    pub frontmatter: bool,
    pub single_column: bool,
    pub out_path: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub incremental: bool,
    pub jobs: Option<usize>,
    pub strict: bool,
}

pub fn run_convert_cli(
    cfg: &AppConfig,
    target: &Path,
    opts: &ConvertCliOpts,
) -> Result<(), String> {
    if target.is_dir() {
        return run_batch_convert_dir(cfg, target, opts);
    }

    let started = Instant::now();
    let raw =
        std::fs::read(target).map_err(|e| format!("Failed reading {}: {e}", target.display()))?;
    let filename = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("document.bin")
        .to_string();
    let mode = ConvertMode::parse(&opts.mode_raw);

    let ocr = Arc::new(OcrEngine::new(cfg.ocr_cfg.clone()));
    let pdf = Arc::new(PdfEngine::spawn(
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));

    let input_len = raw.len();
    let sha = sha256_hex(&raw);
    let res = run_conversion(
        raw,
        &filename,
        None,
        mode,
        opts.pages.clone(),
        None,
        cfg.max_file_bytes,
        opts.single_column,
        opts.include_boxes,
        &ocr,
        &pdf,
    )
    .map_err(|e| e.detail)?;

    let latency_ms = started.elapsed().as_millis() as u64;
    let payload = render_output_payload(&filename, input_len, &sha, res, latency_ms, opts)?;

    if let Some(dest) = opts.out_path.as_deref() {
        std::fs::write(dest, &payload)
            .map_err(|e| format!("Failed writing {}: {e}", dest.display()))?;
        eprintln!(
            "Converted {} -> {} ({} ms)",
            target.display(),
            dest.display(),
            latency_ms
        );
    } else {
        println!("{payload}");
    }
    Ok(())
}

fn render_output_payload(
    filename: &str,
    input_len: usize,
    sha: &str,
    res: crate::types::ConversionResult,
    latency_ms: u64,
    opts: &ConvertCliOpts,
) -> Result<String, String> {
    if opts.as_json {
        let resp = build_response(
            None,
            filename.to_string(),
            input_len,
            Some(sha.to_string()),
            res,
            latency_ms,
            true,
            opts.include_chunks,
            opts.include_plain_text,
            1200,
        );
        serde_json::to_string_pretty(&resp).map_err(|e| format!("JSON serialize error: {e}"))
    } else if opts.frontmatter {
        let words = word_count(&res.markdown);
        let fm = format_yaml_frontmatter(
            filename,
            &res.detected_ext,
            &res.method,
            res.processed_pages,
            words,
            res.title.as_deref(),
            Some(sha),
        );
        Ok(format!("{fm}\n\n{}", res.markdown))
    } else {
        Ok(res.markdown)
    }
}

fn run_batch_convert_dir(
    cfg: &AppConfig,
    src_dir: &Path,
    opts: &ConvertCliOpts,
) -> Result<(), String> {
    let out_dir = opts
        .out_dir
        .clone()
        .or_else(|| opts.out_path.clone())
        .ok_or_else(|| {
            "Batch directory conversion requires `--out-dir <DIR>` (or `-o <DIR>`).".to_string()
        })?;
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed creating {}: {e}", out_dir.display()))?;

    let out_canon = std::fs::canonicalize(&out_dir).ok();
    let mut files = Vec::new();
    collect_files_recursive(src_dir, out_canon.as_deref(), &mut files)?;
    files.sort();

    let default_jobs = std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2);
    let jobs = opts
        .jobs
        .unwrap_or(default_jobs)
        .max(1)
        .min(files.len().max(1));

    let mut batch_ocr_cfg = cfg.ocr_cfg.clone();
    batch_ocr_cfg.lifecycle = squiz_hw::LifecycleMode::OneShotCli;
    batch_ocr_cfg.expected_frames = files.len().min(u32::MAX as usize) as u32;
    let ocr = Arc::new(OcrEngine::new(batch_ocr_cfg));
    let pdf = Arc::new(PdfEngine::spawn(
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));
    let mode = ConvertMode::parse(&opts.mode_raw);

    let queue = Mutex::new(VecDeque::from(files));
    let converted = AtomicUsize::new(0);
    let skipped = AtomicUsize::new(0);
    let unsupported = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);

    let batch_start = Instant::now();
    // Office/HTML/EML/ZIP jobs run across `jobs` threads in parallel while OcrEngine's mutex bounds ONNX RAM.
    thread::scope(|scope| {
        for _ in 0..jobs {
            let queue = &queue;
            let converted = &converted;
            let skipped = &skipped;
            let unsupported = &unsupported;
            let failed = &failed;
            let ocr = Arc::clone(&ocr);
            let pdf = Arc::clone(&pdf);
            let out_dir = &out_dir;

            scope.spawn(move || loop {
                let path = match queue.lock() {
                    Ok(mut q) => q.pop_front(),
                    Err(_) => break,
                };
                let Some(path) = path else { break };

                let rel = path.strip_prefix(src_dir).unwrap_or(&path);
                let ext_out = if opts.as_json { "json" } else { "md" };
                let mut dest = out_dir.join(rel);
                let stem = dest
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("output")
                    .to_string();
                dest.set_file_name(format!("{stem}.{ext_out}"));

                let raw = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("  [FAIL] {}: {e}", rel.display());
                        failed.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                let sha = sha256_hex(&raw);
                let hash_path = dest.with_extension(format!("{ext_out}.sha256"));
                if opts.incremental
                    && dest.is_file()
                    && std::fs::read_to_string(&hash_path)
                        .map(|s| s.trim() == sha)
                        .unwrap_or(false)
                {
                    skipped.fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                let filename = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("document.bin")
                    .to_string();
                let input_len = raw.len();
                let t0 = Instant::now();
                match run_conversion(
                    raw,
                    &filename,
                    None,
                    mode,
                    opts.pages.clone(),
                    None,
                    cfg.max_file_bytes,
                    opts.single_column,
                    opts.include_boxes,
                    &ocr,
                    &pdf,
                ) {
                    Ok(res) => {
                        let dt = t0.elapsed().as_millis() as u64;
                        if let Some(parent) = dest.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        let payload = match render_output_payload(
                            &filename, input_len, &sha, res, dt, opts,
                        ) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("  [FAIL] {}: {e}", rel.display());
                                failed.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        };
                        if let Err(e) = std::fs::write(&dest, payload) {
                            eprintln!("  [FAIL] {}: write error: {e}", rel.display());
                            failed.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if opts.incremental {
                            let _ = std::fs::write(&hash_path, &sha);
                        }
                        converted.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => {
                        if e.status == axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE
                            && !opts.strict
                        {
                            unsupported.fetch_add(1, Ordering::Relaxed);
                            eprintln!("  [SKIP] {} ({})", rel.display(), e.detail);
                        } else {
                            eprintln!("  [FAIL] {}: {}", rel.display(), e.detail);
                            failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });

    let c = converted.load(Ordering::Relaxed);
    let s = skipped.load(Ordering::Relaxed);
    let u = unsupported.load(Ordering::Relaxed);
    let f = failed.load(Ordering::Relaxed);
    eprintln!(
        "Batch complete ({jobs} workers): {c} converted, {s} cached, {u} unsupported skipped, {f} failed in {} ms",
        batch_start.elapsed().as_millis()
    );
    if f > 0 {
        Err(format!("{f} file(s) failed in batch conversion"))
    } else {
        Ok(())
    }
}

fn collect_files_recursive(
    dir: &Path,
    exclude_dir: Option<&Path>,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if let Some(ex) = exclude_dir {
        if std::fs::canonicalize(dir).ok().as_deref() == Some(ex) {
            return Ok(());
        }
    }
    for entry_res in
        std::fs::read_dir(dir).map_err(|e| format!("Failed reading {}: {e}", dir.display()))?
    {
        let entry = entry_res.map_err(|e| format!("Dir entry error: {e}"))?;
        let path = entry.path();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_files_recursive(&path, exclude_dir, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}
