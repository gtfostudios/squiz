//! CLI subcommands for `squiz` (`serve`, `convert`, `setup`, `init`, `selftest`, `status`, `mcp`).

mod convert;
mod selftest;
mod setup;

pub use convert::{run_convert_cli, ConvertCliOpts};
pub use selftest::run_selftest;
pub use setup::{
    build_setup_plan, run_setup, verify_sha256, SetupPlan, ORT_VERSION, PDFIUM_VERSION,
};

use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::ai_render::{render_init_ai, render_status_ai};
use crate::config::render_commented_toml;

#[derive(Debug, Parser)]
#[command(
    name = "squiz",
    version,
    about = "Standalone Rust local OCR and document-to-Markdown engine (ONNX PP-OCRv4/v5/v6 + PDFium + Office/Email/HTML)"
)]
pub struct Cli {
    /// Optional path to a `squiz.toml` configuration file
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// Emit token-lean AI-compact output (`@squiz` header + schema-once TSV tables, zero ANSI)
    #[arg(long, global = true)]
    pub ai: bool,

    /// PDF parsing & rasterization backend: auto, pdfium, or dinkypdf (env: SQUIZ_PDF_BACKEND)
    #[arg(long, global = true, value_name = "BACKEND")]
    pub pdf_backend: Option<String>,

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

    /// Convert a local file or directory of files (PDF, image, Office, email, e-book, HTML, ZIP) to Markdown
    Convert {
        /// Path to a file or directory to convert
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
        /// Include per-line OCR bounding boxes in JSON output
        #[arg(long)]
        boxes: bool,
        /// Prepend YAML metadata frontmatter to Markdown output
        #[arg(long)]
        frontmatter: bool,
        /// Disable multi-column XY-Cut reading order (useful for wide receipts or tables)
        #[arg(long)]
        single_column: bool,
        /// Write single-file output to a file path instead of stdout
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Output directory when converting a folder in batch mode
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Skip unchanged files in batch mode using SHA-256 sidecar hashes
        #[arg(long)]
        incremental: bool,
        /// Worker thread count for batch directory conversion (default: min(CPUs, 4))
        #[arg(short = 'j', long)]
        jobs: Option<usize>,
        /// Fail batch directory conversion if any unsupported file format is encountered
        #[arg(long)]
        strict: bool,
        /// Maximum rows per table in `--ai` mode (default: 25; `0` = all)
        #[arg(long)]
        top: Option<usize>,
        /// Override shared library directory
        #[arg(long)]
        lib_dir: Option<PathBuf>,
        /// Override ONNX models directory
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },

    /// Download official ONNX Runtime, PDFium, and PP-OCRv4/v5/v6 models into a target directory
    Setup {
        /// Target installation base directory (creates `lib/` and `models/` inside)
        #[arg(long, default_value = "/opt/squiz")]
        dir: PathBuf,
        /// OCR recognition language pack: en (default), latin, cjk, cyrillic, arabic, v6 (unified 50-language PP-OCRv6)
        #[arg(long, default_value = "en")]
        lang: String,
        /// Skip downloading ONNX Runtime and PDFium shared libraries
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
        /// Allow unpinned non-English model files without a compiled SHA-256 digest
        #[arg(long)]
        allow_unverified: bool,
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
        /// Maximum rows per table in `--ai` mode (default: 25; `0` = all)
        #[arg(long)]
        top: Option<usize>,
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

    /// Run a lightweight stdio JSON-RPC 2.0 MCP server (`convert_file`, `convert_url`, `list_formats`)
    Mcp {
        /// Restrict `convert_file` to paths inside these root directories (repeatable)
        #[arg(long = "root")]
        roots: Vec<PathBuf>,
        /// Override shared library directory
        #[arg(long)]
        lib_dir: Option<PathBuf>,
        /// Override ONNX models directory
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
}

pub fn run_init(output: &Path, force: bool, as_ai: bool) -> Result<(), String> {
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
    let rendered = render_commented_toml();
    let bytes = rendered.len();
    std::fs::write(output, rendered)
        .map_err(|e| format!("Failed writing {}: {e}", output.display()))?;
    if as_ai {
        print!("{}", render_init_ai(&output.display().to_string(), bytes));
    } else {
        println!("Wrote commented config to {}", output.display());
    }
    Ok(())
}

pub async fn run_status(base_url: &str, as_json: bool, as_ai: bool) -> Result<(), String> {
    if as_json && as_ai {
        return Err("--ai and --json cannot be combined (pass either --ai or --json)".to_string());
    }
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
    if as_ai {
        print!("{}", render_status_ai(&v));
        return Ok(());
    }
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
