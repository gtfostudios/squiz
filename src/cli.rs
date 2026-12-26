//! CLI subcommands for `squiz` (`serve`, `convert`, `setup`, `init`, `selftest`, `status`).

use clap::{Parser, Subcommand};
use flate2::read::GzDecoder;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::config::{render_commented_toml, AppConfig};
use crate::ocr_engine::OcrEngine;
use crate::pdf::PdfEngine;
use crate::types::ConvertMode;
use crate::{build_response, run_conversion};

pub const ORT_VERSION: &str = "1.31.1";

#[derive(Debug, Parser)]
#[command(
    name = "squiz",
    version,
    about = "Standalone Rust local OCR and document-to-Markdown engine (ONNX PP-OCRv4/v5 + PDFium + Office/HTML)"
)]
pub struct Cli {
    /// Optional path to a `squiz.toml` configuration file
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Run the loopback HTTP API server (`/health`, `/formats`, `/convert`, `/convert-url`)
    Serve {
        /// Override bind host (default: 127.0.0.1)
        #[arg(long)]
        host: Option<String>,
        /// Override bind port (default: 8083)
        #[arg(long)]
        port: Option<u16>,
        /// Override shared library directory (`libonnxruntime.so`, `libpdfium.so`)
        #[arg(long)]
        lib_dir: Option<PathBuf>,
        /// Override ONNX models directory (`det.onnx`, `rec.onnx`, `dict.txt`)
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },

    /// Convert a local file (PDF, image, DOCX/XLSX/PPTX/EPUB/CSV/RTF, HTML, TXT) to Markdown
    Convert {
        /// Path to the file to convert
        file: PathBuf,
        /// Conversion mode for PDFs: auto (native text + OCR fallback), fast (native only), ocr (force OCR)
        #[arg(long, default_value = "auto")]
        mode: String,
        /// Optional PDF page selection (e.g. "1-3,5")
        #[arg(long)]
        pages: Option<String>,
        /// Output full structured JSON response instead of raw Markdown
        #[arg(long)]
        json: bool,
        /// Include RAG text chunks in JSON output
        #[arg(long)]
        chunks: bool,
        /// Include plain-text rendering in JSON output
        #[arg(long)]
        plain_text: bool,
        /// Write output to a file path instead of stdout
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Override shared library directory
        #[arg(long)]
        lib_dir: Option<PathBuf>,
        /// Override ONNX models directory
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },

    /// Download official ONNX Runtime, PDFium, and PP-OCRv4/v5 English models into a target directory
    Setup {
        /// Target installation base directory (creates `lib/` and `models/` inside)
        #[arg(long, default_value = "/opt/squiz")]
        dir: PathBuf,
        /// Skip downloading `libonnxruntime.so` and `libpdfium.so`
        #[arg(long)]
        skip_libs: bool,
        /// Skip downloading ONNX OCR model weights and dictionary
        #[arg(long)]
        skip_models: bool,
        /// Print planned downloads and target paths without writing files
        #[arg(long)]
        dry_run: bool,
        /// Overwrite existing files even if already present
        #[arg(long)]
        force: bool,
    },

    /// Generate a thoroughly commented `squiz.toml` configuration file
    Init {
        /// Target file path (default: ./squiz.toml)
        #[arg(short, long, default_value = "squiz.toml")]
        output: PathBuf,
        /// Overwrite an existing file
        #[arg(long)]
        force: bool,
    },

    /// Run conversion self-tests on built-in synthetic fixtures and any files in a gitignored `local-tests/` folder
    Selftest {
        /// Directory containing optional local user test documents (gitignored by default)
        #[arg(long, default_value = "local-tests")]
        dir: PathBuf,
        /// Override shared library directory
        #[arg(long)]
        lib_dir: Option<PathBuf>,
        /// Override ONNX models directory
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },

    /// Query health and supported formats from a running `squiz` daemon
    Status {
        /// Base URL of a running `squiz` daemon
        #[arg(long, default_value = "http://127.0.0.1:8083")]
        url: String,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
}

pub fn run_init(output: &Path, force: bool) -> Result<(), String> {
    if output.exists() && !force {
        return Err(format!(
            "{} already exists (pass --force to overwrite).",
            output.display()
        ));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(output, render_commented_toml())
        .map_err(|e| format!("Failed writing {}: {e}", output.display()))?;
    println!("Wrote commented config to {}", output.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_convert_cli(
    cfg: &AppConfig,
    file: &Path,
    mode_raw: &str,
    pages: Option<String>,
    as_json: bool,
    include_chunks: bool,
    include_plain_text: bool,
    out_path: Option<&Path>,
) -> Result<(), String> {
    let started = Instant::now();
    let raw = std::fs::read(file).map_err(|e| format!("Failed reading {}: {e}", file.display()))?;
    let filename = file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("document.bin")
        .to_string();
    let mode = ConvertMode::parse(mode_raw);

    let ocr = Arc::new(OcrEngine::new(cfg.ocr_cfg.clone()));
    let pdf = Arc::new(PdfEngine::spawn(
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));

    let input_len = raw.len();
    let res = run_conversion(
        raw,
        &filename,
        None,
        mode,
        pages,
        None,
        cfg.max_file_bytes,
        &ocr,
        &pdf,
    )
    .map_err(|e| e.detail)?;

    let latency_ms = started.elapsed().as_millis() as u64;
    let payload = if as_json {
        let resp = build_response(
            None,
            filename,
            input_len,
            res,
            latency_ms,
            true,
            include_chunks,
            include_plain_text,
            1200,
        );
        serde_json::to_string_pretty(&resp).map_err(|e| format!("JSON serialize error: {e}"))?
    } else {
        res.markdown
    };

    if let Some(dest) = out_path {
        std::fs::write(dest, &payload)
            .map_err(|e| format!("Failed writing {}: {e}", dest.display()))?;
        eprintln!(
            "Converted {} -> {} ({} ms)",
            file.display(),
            dest.display(),
            latency_ms
        );
    } else {
        println!("{payload}");
    }
    Ok(())
}

pub fn run_selftest(cfg: &AppConfig, local_dir: &Path) -> Result<(), String> {
    let ocr = Arc::new(OcrEngine::new(cfg.ocr_cfg.clone()));
    let pdf = Arc::new(PdfEngine::spawn(
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));

    let mut passed = 0usize;
    let mut failed = 0usize;

    // 1. Always run built-in deterministic synthetic fixtures (zero external files required)
    let builtins: [(&str, &[u8], &str); 3] = [
        (
            "synthetic-sample.html",
            b"<html><head><title>Sample Report</title></head><body><h1>Quarterly Summary</h1><p>Pure Rust conversion works offline.</p></body></html>",
            "Quarterly Summary",
        ),
        (
            "synthetic-data.csv",
            b"item,qty,unit\nApples,12,box\nOranges,8,crate\n",
            "Apples",
        ),
        (
            "synthetic-note.txt",
            b"Line one of plain text.\n\nLine two after paragraph break.\n",
            "Line one of plain text.",
        ),
    ];

    println!("=== Built-in Synthetic Fixtures ===");
    for (name, bytes, needle) in builtins {
        let t0 = Instant::now();
        match run_conversion(
            bytes.to_vec(),
            name,
            None,
            ConvertMode::Auto,
            None,
            None,
            cfg.max_file_bytes,
            &ocr,
            &pdf,
        ) {
            Ok(res) if res.markdown.contains(needle) => {
                passed += 1;
                println!(
                    "  [PASS] {:<28} method={:<14} words={:<5} ({} ms)",
                    name,
                    res.method,
                    res.pages.iter().map(|p| p.words).sum::<usize>(),
                    t0.elapsed().as_millis()
                );
            }
            Ok(_) => {
                failed += 1;
                eprintln!("  [FAIL] {name}: expected text '{needle}' not found in output");
            }
            Err(e) => {
                failed += 1;
                eprintln!("  [FAIL] {name}: {}", e.detail);
            }
        }
    }

    // 2. Discover and run any user-supplied private files inside gitignored `local-tests/`
    if local_dir.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(local_dir)
            .map_err(|e| format!("Failed reading {}: {e}", local_dir.display()))?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| {
                p.is_file()
                    && !p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .starts_with('.')
            })
            .collect();
        files.sort();

        if files.is_empty() {
            println!(
                "\n=== Local Tests ({}) ===\n  (empty — drop private PDFs/images/docs here to benchmark locally; gitignored)",
                local_dir.display()
            );
        } else {
            println!("\n=== Local Tests ({}) ===", local_dir.display());
            for path in files {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("file")
                    .to_string();
                let t0 = Instant::now();
                let raw = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        failed += 1;
                        eprintln!("  [FAIL] {name}: read error: {e}");
                        continue;
                    }
                };
                match run_conversion(
                    raw,
                    &name,
                    None,
                    ConvertMode::Auto,
                    None,
                    None,
                    cfg.max_file_bytes,
                    &ocr,
                    &pdf,
                ) {
                    Ok(res) => {
                        passed += 1;
                        let words: usize = res.pages.iter().map(|p| p.words).sum();
                        println!(
                            "  [PASS] {:<28} pages={:<3} method={:<14} words={:<6} ({} ms)",
                            name,
                            res.processed_pages,
                            res.method,
                            words,
                            t0.elapsed().as_millis()
                        );
                    }
                    Err(e) => {
                        failed += 1;
                        eprintln!("  [FAIL] {name}: {}", e.detail);
                    }
                }
            }
        }
    } else {
        println!(
            "\nTip: Create `{}` (gitignored) and drop private PDFs, scans, or Office files into it to run local real-world tests.",
            local_dir.display()
        );
    }

    println!("\nSummary: {passed} passed, {failed} failed.");
    if failed > 0 {
        Err(format!("{failed} selftest(s) failed"))
    } else {
        Ok(())
    }
}

pub async fn run_status(base_url: &str, as_json: bool) -> Result<(), String> {
    let base = base_url.trim_end_matches('/');
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let resp = client
        .get(format!("{base}/health"))
        .send()
        .await
        .map_err(|e| format!("Failed connecting to {base}/health: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Failed reading response body: {e}"))?;
    if !status.is_success() {
        return Err(format!("Daemon returned HTTP {status}: {text}"));
    }

    if as_json {
        println!("{text}");
        return Ok(());
    }

    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("Invalid JSON from daemon: {e}"))?;
    println!(
        "Status       : {}",
        v["status"].as_str().unwrap_or("unknown")
    );
    println!("Service      : {}", v["service"].as_str().unwrap_or("-"));
    println!("Engine       : {}", v["engine"].as_str().unwrap_or("-"));
    println!("Compute      : {}", v["compute"].as_str().unwrap_or("-"));
    println!(
        "Models loaded: {}",
        v["ocr_models_loaded"].as_bool().unwrap_or(false)
    );
    println!("Active jobs  : {}", v["active_jobs"].as_u64().unwrap_or(0));
    println!(
        "Uptime       : {:.1}s",
        v["uptime_seconds"].as_f64().unwrap_or(0.0)
    );
    Ok(())
}

#[derive(Debug, Clone)]
pub struct SetupPlan {
    pub ort_url: String,
    pub pdfium_url: String,
    pub model_downloads: Vec<(&'static str, &'static str)>,
}

pub fn build_setup_plan_for_arch(arch: &str) -> Result<SetupPlan, String> {
    let (ort_arch, pdfium_arch) = match arch {
        "x86_64" => ("x64", "x64"),
        "aarch64" => ("aarch64", "arm64"),
        other => {
            return Err(format!(
                "Unsupported CPU architecture '{other}' for automated Linux downloads (supported: x86_64, aarch64)."
            ));
        }
    };

    Ok(SetupPlan {
        ort_url: format!(
            "https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-linux-{ort_arch}-{ORT_VERSION}.tgz"
        ),
        pdfium_url: format!(
            "https://github.com/bblanchon/pdfium-binaries/releases/latest/download/pdfium-linux-{pdfium_arch}.tgz"
        ),
        model_downloads: vec![
            (
                "det.onnx",
                "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
            ),
            (
                "rec.onnx",
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx",
            ),
            (
                "dict.txt",
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt",
            ),
            (
                "cls.onnx",
                "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv3/ch_ppocr_mobile_v2.0_cls_train.onnx",
            ),
        ],
    })
}

pub async fn run_setup(
    base_dir: &Path,
    skip_libs: bool,
    skip_models: bool,
    dry_run: bool,
    force: bool,
) -> Result<(), String> {
    let plan = build_setup_plan_for_arch(std::env::consts::ARCH)?;
    let lib_dir = base_dir.join("lib");
    let models_dir = base_dir.join("models");

    println!("squiz setup (arch={})", std::env::consts::ARCH);
    println!("  lib_dir   : {}", lib_dir.display());
    println!("  models_dir: {}", models_dir.display());

    if dry_run {
        println!("\n[DRY RUN] Planned downloads:");
        if !skip_libs {
            println!("  - ONNX Runtime -> {}", plan.ort_url);
            println!("  - PDFium       -> {}", plan.pdfium_url);
        }
        if !skip_models {
            for (name, url) in &plan.model_downloads {
                println!("  - {name:<12} -> {url}");
            }
        }
        return Ok(());
    }

    if !skip_libs {
        std::fs::create_dir_all(&lib_dir)
            .map_err(|e| format!("Failed creating {}: {e}", lib_dir.display()))?;
    }
    if !skip_models {
        std::fs::create_dir_all(&models_dir)
            .map_err(|e| format!("Failed creating {}: {e}", models_dir.display()))?;
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .user_agent("squiz-setup/0.2")
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    if !skip_libs {
        let ort_so = lib_dir.join("libonnxruntime.so");
        if force || !ort_so.exists() {
            println!("Downloading ONNX Runtime v{ORT_VERSION}...");
            let bytes = download_bytes(&client, &plan.ort_url).await?;
            extract_so_from_tgz(&bytes, "libonnxruntime.so.", &lib_dir, "libonnxruntime.so")?;
            println!("  Installed {}", ort_so.display());
        } else {
            println!(
                "  Skipping ONNX Runtime (already present at {})",
                ort_so.display()
            );
        }

        let pdfium_so = lib_dir.join("libpdfium.so");
        if force || !pdfium_so.exists() {
            println!("Downloading PDFium...");
            let bytes = download_bytes(&client, &plan.pdfium_url).await?;
            extract_so_from_tgz(&bytes, "libpdfium.so", &lib_dir, "libpdfium.so")?;
            println!("  Installed {}", pdfium_so.display());
        } else {
            println!(
                "  Skipping PDFium (already present at {})",
                pdfium_so.display()
            );
        }
    }

    if !skip_models {
        for (name, url) in &plan.model_downloads {
            let dest = models_dir.join(name);
            if !force && dest.exists() {
                println!("  Skipping {name} (already present)");
                continue;
            }
            println!("Downloading {name}...");
            let bytes = download_bytes(&client, url).await?;
            atomic_write(&dest, &bytes)?;
            println!(
                "  Installed {} ({:.2} MiB)",
                dest.display(),
                bytes.len() as f64 / 1_048_576.0
            );
        }
    }

    println!(
        "\nSetup complete! Test with: squiz selftest --lib-dir {} --models-dir {}",
        lib_dir.display(),
        models_dir.display()
    );
    Ok(())
}

async fn download_bytes(client: &reqwest::Client, url: &str) -> Result<Vec<u8>, String> {
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Download failed ({url}): {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "Download returned HTTP {} for {url}",
            resp.status()
        ));
    }
    resp.bytes()
        .await
        .map(|b| b.to_vec())
        .map_err(|e| format!("Download body error ({url}): {e}"))
}

fn extract_so_from_tgz(
    tgz_bytes: &[u8],
    name_prefix: &str,
    dest_dir: &Path,
    dest_filename: &str,
) -> Result<(), String> {
    let gz = GzDecoder::new(tgz_bytes);
    let mut archive = tar::Archive::new(gz);
    let entries = archive
        .entries()
        .map_err(|e| format!("Failed reading tar.gz entries: {e}"))?;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("Tar entry error: {e}"))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry
            .path()
            .map_err(|e| format!("Tar path error: {e}"))?
            .into_owned();
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if fname == name_prefix || fname.starts_with(name_prefix) {
            let mut out = Vec::new();
            entry
                .read_to_end(&mut out)
                .map_err(|e| format!("Failed extracting {fname}: {e}"))?;
            let target = dest_dir.join(dest_filename);
            atomic_write(&target, &out)?;
            return Ok(());
        }
    }

    Err(format!(
        "Archive did not contain a file matching '{name_prefix}'"
    ))
}

fn atomic_write(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = dest.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("Failed writing {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, dest)
        .map_err(|e| format!("Failed moving {} to {}: {e}", tmp.display(), dest.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_plan_supports_x86_64_and_aarch64() {
        let x64 = build_setup_plan_for_arch("x86_64").expect("x86_64 plan");
        assert!(x64.ort_url.contains("linux-x64"));
        assert!(x64.pdfium_url.contains("linux-x64"));
        assert_eq!(x64.model_downloads.len(), 4);

        let arm = build_setup_plan_for_arch("aarch64").expect("aarch64 plan");
        assert!(arm.ort_url.contains("linux-aarch64"));
        assert!(arm.pdfium_url.contains("linux-arm64"));

        assert!(build_setup_plan_for_arch("mips64").is_err());
    }
}
