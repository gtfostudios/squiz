//! Typed TOML + environment configuration for `squiz`.
//!
//! Precedence (highest wins):
//! 1. CLI flags (`--host`, `--port`, `--lib-dir`, `--models-dir`)
//! 2. `SQUIZ_*` environment variables (with `OCR_*` fallback for existing systemd drop-ins)
//! 3. TOML config file (`--config`, `./squiz.toml`, or `/etc/squiz/config.toml`)
//! 4. Built-in safe defaults (`127.0.0.1:8083`, `/opt/squiz/{lib,models}`)

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::config_audit::audit_toml_keys;
use crate::config_paths::discover_config_file;
use crate::ocr_engine::{ExecutionProviderChoice, SquizOcrConfig, QuantizedPolicy};
use squiz_hw::{LifecycleMode, SandboxMode};

const KNOWN_CONFIG_KEYS: &[&str] = &[
    "server.host",
    "server.port",
    "paths.lib_dir",
    "paths.models_dir",
    "limits.max_file_bytes",
    "limits.max_pdf_pages",
    "limits.max_concurrent",
    "ocr.threads",
    "ocr.dpi",
    "ocr.det_limit_side",
    "ocr.use_angle_cls",
    "ocr.idle_unload_secs",
    "ocr.prefer_quantized",
    "ocr.quantized",
    "ocr.execution_provider",
    "pdf.backend",
    "security.sandbox",
];

pub const DEFAULT_SYSTEM_CONFIG: &str = "/etc/squiz/config.toml";
pub const DEFAULT_LIB_DIR: &str = "/opt/squiz/lib";
pub const DEFAULT_MODELS_DIR: &str = "/opt/squiz/models";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PdfBackendKind {
    /// Use PDFium when `libpdfium.so` is available; fall back to pure-Rust DinkyPdf when built with `dinkypdf-backend`.
    #[default]
    Auto,
    /// Require the dynamically loaded PDFium backend (`libpdfium.so`).
    Pdfium,
    /// Require the pure-Rust DinkyPdf backend (requires `--features dinkypdf-backend`).
    DinkyPdf,
}

impl PdfBackendKind {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "pdfium" => Ok(Self::Pdfium),
            "dinkypdf" => Ok(Self::DinkyPdf),
            other => Err(format!(
                "Invalid pdf.backend '{other}': expected one of auto, pdfium, dinkypdf"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Pdfium => "pdfium",
            Self::DinkyPdf => "dinkypdf",
        }
    }
}

impl std::fmt::Display for PdfBackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FileConfig {
    pub server: ServerConfig,
    pub paths: PathsConfig,
    pub limits: LimitsConfig,
    pub ocr: OcrSectionConfig,
    pub pdf: PdfSectionConfig,
    pub security: SecuritySectionConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PdfSectionConfig {
    /// PDF engine backend ("auto", "pdfium", or "dinkypdf").
    pub backend: String,
}

impl Default for PdfSectionConfig {
    fn default() -> Self {
        Self {
            backend: "auto".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SecuritySectionConfig {
    /// Kernel confinement mode for `serve`/`mcp` ("off", "auto", or "strict").
    pub sandbox: String,
}

impl Default for SecuritySectionConfig {
    fn default() -> Self {
        Self {
            sandbox: "off".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PathsConfig {
    pub lib_dir: String,
    pub models_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LimitsConfig {
    pub max_file_bytes: usize,
    pub max_pdf_pages: usize,
    pub max_concurrent: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OcrSectionConfig {
    pub threads: usize,
    pub dpi: u16,
    pub det_limit_side: u32,
    pub use_angle_cls: bool,
    pub idle_unload_secs: u64,
    pub prefer_quantized: bool,
    pub quantized: String,
    pub execution_provider: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8083,
        }
    }
}

impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            lib_dir: DEFAULT_LIB_DIR.to_string(),
            models_dir: DEFAULT_MODELS_DIR.to_string(),
        }
    }
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_file_bytes: 25 * 1024 * 1024,
            max_pdf_pages: 120,
            max_concurrent: 2,
        }
    }
}

impl Default for OcrSectionConfig {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // Cap default ONNX intra-op pool at 8 threads: small PP-OCR CNNs regress 1.3x-2.2x
        // from thread-barrier contention on 16-32+ logical-core/hybrid CPUs; explicit
        // `ocr.threads` / `SQUIZ_THREADS` can still override upward.
        Self {
            threads: cpus.clamp(1, 8),
            dpi: 220,
            det_limit_side: 960,
            use_angle_cls: false,
            idle_unload_secs: 600,
            prefer_quantized: false,
            quantized: "off".to_string(),
            execution_provider: "auto".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub max_file_bytes: usize,
    pub max_pdf_pages: usize,
    pub ocr_dpi: u16,
    pub max_concurrent: usize,
    pub idle_unload_secs: u64,
    pub pdf_backend: PdfBackendKind,
    pub sandbox_mode: SandboxMode,
    pub ocr_cfg: SquizOcrConfig,
}

fn parse_sandbox_mode(raw: &str) -> Result<SandboxMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "none" | "false" | "0" => Ok(SandboxMode::Off),
        "auto" | "on" | "true" | "1" => Ok(SandboxMode::Auto),
        "strict" => Ok(SandboxMode::Strict),
        other => Err(format!(
            "Invalid security.sandbox '{other}': expected one of off, auto, strict"
        )),
    }
}

impl AppConfig {
    /// Load configuration from optional TOML file, then overlay `SQUIZ_*` env vars.
    pub fn load(
        config_path: Option<&Path>,
        host_override: Option<&str>,
        port_override: Option<u16>,
        lib_dir_override: Option<&Path>,
        models_dir_override: Option<&Path>,
    ) -> Result<Self, String> {
        let cwd = std::env::current_dir().ok();
        let mut fc = if let Some(source) =
            discover_config_file("squiz", config_path, cwd.as_deref())
        {
            let p = source.path();
            let raw = std::fs::read_to_string(p)
                .map_err(|e| format!("Failed reading config {}: {e}", p.display()))?;
            for unk in audit_toml_keys(&raw, KNOWN_CONFIG_KEYS) {
                if let Some(sugg) = unk.suggestion {
                    eprintln!(
                        "[squiz] Warning: unknown config key '{}' at {}:{} (did you mean '{}'?)",
                        unk.path,
                        p.display(),
                        unk.line,
                        sugg
                    );
                } else {
                    eprintln!(
                        "[squiz] Warning: unknown config key '{}' at {}:{}",
                        unk.path,
                        p.display(),
                        unk.line
                    );
                }
            }
            toml::from_str::<FileConfig>(&raw)
                .map_err(|e| format!("Invalid TOML in {}: {e}", p.display()))?
        } else {
            FileConfig::default()
        };

        // Apply environment variable overrides (`SQUIZ_*`, falling back to legacy `OCR_*`)
        if let Some(v) = env_opt2("SQUIZ_HOST", "OCR_HOST") {
            fc.server.host = v;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_PORT", "OCR_PORT") {
            let port = u16::try_from(v)
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("Invalid port value {v}: must be in 1..=65535"))?;
            fc.server.port = port;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_MAX_FILE_BYTES", "OCR_MAX_FILE_BYTES") {
            fc.limits.max_file_bytes = v;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_MAX_PDF_PAGES", "OCR_MAX_PDF_PAGES") {
            fc.limits.max_pdf_pages = v;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_MAX_CONCURRENT", "OCR_MAX_CONCURRENT") {
            fc.limits.max_concurrent = v;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_THREADS", "OCR_THREADS")
            .or_else(|| env_usize_opt("OMP_NUM_THREADS"))
        {
            fc.ocr.threads = v;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_DPI", "OCR_DPI") {
            let dpi =
                u16::try_from(v).map_err(|_| format!("Invalid DPI value {v}: must fit in u16"))?;
            fc.ocr.dpi = dpi;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_DET_LIMIT_SIDE", "OCR_DET_LIMIT_SIDE") {
            let side = u32::try_from(v)
                .map_err(|_| format!("Invalid det_limit_side value {v}: must fit in u32"))?;
            fc.ocr.det_limit_side = side;
        }
        if let Some(v) = env_opt2("SQUIZ_USE_ANGLE_CLS", "OCR_USE_ANGLE_CLS") {
            fc.ocr.use_angle_cls = matches!(v.as_str(), "1" | "true" | "yes" | "on");
        }
        if let Some(v) = env_opt2("SQUIZ_QUANTIZED", "OCR_QUANTIZED") {
            fc.ocr.quantized = v.clone();
            fc.ocr.prefer_quantized = matches!(v.as_str(), "1" | "true" | "yes" | "on");
        }
        if let Some(v) = env_opt2("SQUIZ_EXECUTION_PROVIDER", "SQUIZ_EP") {
            fc.ocr.execution_provider = v;
        }
        if let Some(v) = env_opt("SQUIZ_PDF_BACKEND") {
            fc.pdf.backend = v;
        }
        if let Some(v) = env_opt("SQUIZ_SANDBOX") {
            fc.security.sandbox = v;
        }
        if let Some(v) = env_usize_opt2("SQUIZ_IDLE_UNLOAD_SECS", "OCR_IDLE_UNLOAD_SECS") {
            fc.ocr.idle_unload_secs = v as u64;
        }
        if let Some(v) = env_opt2("SQUIZ_LIB_DIR", "OCR_LIB_DIR") {
            fc.paths.lib_dir = v;
        }
        if let Some(v) = env_opt2("SQUIZ_MODELS_DIR", "OCR_MODELS_DIR") {
            fc.paths.models_dir = v;
        }

        // Apply explicit CLI overrides
        if let Some(h) = host_override {
            fc.server.host = h.to_string();
        }
        if let Some(p) = port_override {
            fc.server.port = p;
        }
        let mut lib_dir = lib_dir_override
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(&fc.paths.lib_dir));
        let mut models_dir = models_dir_override
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(&fc.paths.models_dir));

        // Helpful fallback: if default /opt/squiz does not exist, check ~/.local/share/squiz
        if lib_dir_override.is_none()
            && env_opt2("SQUIZ_LIB_DIR", "OCR_LIB_DIR").is_none()
            && !lib_dir.exists()
            && fc.paths.lib_dir == DEFAULT_LIB_DIR
        {
            if let Some(home) = user_share_dir() {
                let candidate = home.join("lib");
                if candidate.exists() {
                    lib_dir = candidate;
                }
            }
        }
        if models_dir_override.is_none()
            && env_opt2("SQUIZ_MODELS_DIR", "OCR_MODELS_DIR").is_none()
            && !models_dir.exists()
            && fc.paths.models_dir == DEFAULT_MODELS_DIR
        {
            if let Some(home) = user_share_dir() {
                let candidate = home.join("models");
                if candidate.exists() {
                    models_dir = candidate;
                }
            }
        }

        let execution_provider = ExecutionProviderChoice::parse(&fc.ocr.execution_provider)?;
        let pdf_backend = PdfBackendKind::parse(&fc.pdf.backend)?;
        let sandbox_mode = parse_sandbox_mode(&fc.security.sandbox)?;
        let quantized_policy = if fc.ocr.prefer_quantized {
            QuantizedPolicy::On
        } else {
            QuantizedPolicy::parse(&fc.ocr.quantized)
        };

        Ok(Self {
            host: fc.server.host,
            port: fc.server.port,
            max_file_bytes: fc.limits.max_file_bytes.max(1024),
            max_pdf_pages: fc.limits.max_pdf_pages.max(1),
            ocr_dpi: fc.ocr.dpi.clamp(72, 600),
            max_concurrent: fc.limits.max_concurrent.max(1),
            idle_unload_secs: fc.ocr.idle_unload_secs,
            pdf_backend,
            sandbox_mode,
            ocr_cfg: SquizOcrConfig {
                lib_dir,
                models_dir,
                threads: fc.ocr.threads.max(1),
                det_limit_side: fc.ocr.det_limit_side.clamp(320, 2560),
                use_angle_cls: fc.ocr.use_angle_cls,
                idle_unload_secs: fc.ocr.idle_unload_secs,
                prefer_quantized: fc.ocr.prefer_quantized,
                quantized_policy,
                execution_provider,
                lifecycle: LifecycleMode::OneShotCli,
                expected_frames: 1,
            },
        })
    }

    /// Apply an explicit CLI `--pdf-backend` override onto the loaded configuration.
    pub fn with_pdf_backend_override(mut self, raw: Option<&str>) -> Result<Self, String> {
        if let Some(v) = raw {
            self.pdf_backend = PdfBackendKind::parse(v)?;
        }
        Ok(self)
    }
}

pub fn user_share_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .map(|base| base.join("squiz"))
}

/// Render a thoroughly commented `squiz.toml` configuration file.
pub fn render_commented_toml() -> String {
    r#"# =============================================================================
# squiz - Configuration File (`squiz.toml`)
# =============================================================================
# Precedence: CLI flags > `SQUIZ_*` (or legacy `OCR_*`) env vars > this file > defaults.
#
# Quick start:
#   squiz setup --dir ~/.local/share/squiz   # Download ONNX Runtime, PDFium & models
#   squiz convert document.pdf               # One-shot CLI conversion to Markdown
#   squiz serve --config squiz.toml          # Start local HTTP API daemon
# =============================================================================

[server]
# Bind address for the HTTP API (`/health`, `/formats`, `/convert`, `/convert-url`).
# Keep on loopback (`127.0.0.1` or `::1`) unless fronted by an authenticated reverse proxy.
host = "127.0.0.1"
port = 8083

[paths]
# Directory holding dynamically loaded `libonnxruntime.so` and `libpdfium.so`.
# Run `squiz setup --dir /opt/squiz` (or `~/.local/share/squiz`) to populate.
lib_dir = "/opt/squiz/lib"

# Directory holding PP-OCRv4/v5 ONNX models (`det.onnx`, `rec.onnx`, `dict.txt`, optional `cls.onnx`).
models_dir = "/opt/squiz/models"

[limits]
# Maximum accepted input size in bytes (default: 25 MiB).
max_file_bytes = 26214400

# Maximum PDF pages processed per request (default: 120).
max_pdf_pages = 120

# Maximum concurrent conversion jobs (bounds peak RAM on low-memory SBCs).
max_concurrent = 2

[ocr]
# Intra-op CPU threads for ONNX Runtime inference (default: 4 or host CPU count).
threads = 4

# Rasterization DPI when OCRing scanned PDF pages (220 is sharp & fast; 300 for tiny print).
dpi = 220

# Maximum side length (px) for text-box detection resizing (higher = finer small text, more RAM).
det_limit_side = 960

# Enable optional 180-degree textline orientation classifier (`cls.onnx`).
use_angle_cls = false

# Automatically unload ONNX sessions from RAM after N idle seconds (0 = keep loaded forever).
idle_unload_secs = 600

# Opt-in to INT8 quantized models (`rec_int8.onnx` / `det_int8.onnx`) on VNNI/KleidiAI CPUs (default: false; FP32 is faster on stock ARM64).
prefer_quantized = false

# Smart INT8 policy ("off", "on", or "auto" = enable INT8 only when AVX-VNNI / AVX-512 is detected).
quantized = "off"

# ONNX Runtime execution provider ("auto", "cpu", "cuda", "xnnpack", "openvino", "directml").
# "auto" obeys the Headless GPU Cold-Start Crossover Law: CPU SIMD for one-shot CLI, GPU/OpenVINO/DirectML in persistent daemons.
execution_provider = "auto"

[pdf]
# PDF parsing & rasterization backend ("auto", "pdfium", or "dinkypdf").
# "auto" uses PDFium when `libpdfium.so` is present, falling back to pure-Rust DinkyPdf if built with `--features dinkypdf-backend`.
backend = "auto"

[security]
# Optional Linux Landlock + W^X seccomp-bpf kernel self-sandbox for `serve` and `mcp` ("off", "auto", or "strict").
sandbox = "off"
"#
    .to_string()
}

fn env_opt(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn env_opt2(primary: &str, fallback: &str) -> Option<String> {
    env_opt(primary).or_else(|| env_opt(fallback))
}

fn env_usize_opt(key: &str) -> Option<usize> {
    env_opt(key).and_then(|s| s.parse::<usize>().ok())
}

fn env_usize_opt2(primary: &str, fallback: &str) -> Option<usize> {
    env_usize_opt(primary).or_else(|| env_usize_opt(fallback))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commented_example_toml_parses_cleanly() {
        let raw = render_commented_toml();
        let parsed: FileConfig = toml::from_str(&raw).expect("example TOML must parse");
        assert_eq!(parsed.server.host, "127.0.0.1");
        assert_eq!(parsed.server.port, 8083);
        assert_eq!(parsed.paths.lib_dir, DEFAULT_LIB_DIR);
        assert_eq!(parsed.paths.models_dir, DEFAULT_MODELS_DIR);
        assert_eq!(parsed.limits.max_pdf_pages, 120);
        assert_eq!(parsed.ocr.dpi, 220);
        assert_eq!(parsed.pdf.backend, "auto");
    }

    #[test]
    fn parses_pdf_backend_kind_values() {
        assert_eq!(PdfBackendKind::parse("auto").unwrap(), PdfBackendKind::Auto);
        assert_eq!(
            PdfBackendKind::parse("PDFIUM").unwrap(),
            PdfBackendKind::Pdfium
        );
        assert_eq!(
            PdfBackendKind::parse("dinkypdf").unwrap(),
            PdfBackendKind::DinkyPdf
        );
        assert!(PdfBackendKind::parse("unknown").is_err());
    }

    #[test]
    fn rejects_out_of_range_port_env() {
        // Test via explicit helper so parallel unit tests never race on process env vars
        let parse_port = |v: usize| -> Result<u16, String> {
            u16::try_from(v)
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("Invalid port value {v}: must be in 1..=65535"))
        };
        assert_eq!(parse_port(8083).unwrap(), 8083);
        assert!(parse_port(0).is_err());
        assert!(parse_port(70_000).is_err());
    }
}
