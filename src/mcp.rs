//! Hardened async stdio JSON-RPC 2.0 MCP server (`squiz mcp`).
//!
//! Exposes three local tools to AI agents over async stdin/stdout without extra runtime bloat:
//! - `convert_file`: Convert a local document or image path (optionally confined via `--root`).
//! - `convert_url`: Fetch a public HTTP(S) URL with SSRF protection (lazy TLS client).
//! - `list_formats`: Return supported file formats and active limits.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::config::AppConfig;
use crate::fetcher::{build_safe_http_client, fetch_public_url};
use crate::ocr_engine::SquizOcr;
use crate::pages::supported_formats_map;
use crate::pdf::PdfEngine;
use crate::types::ConvertMode;
use crate::{build_response, run_conversion};

/// Verify `path` resides inside at least one configured `--root` directory after canonicalization.
fn resolve_allowed_path(path_str: &str, allowed_roots: &[PathBuf]) -> Result<PathBuf, String> {
    let raw_path = Path::new(path_str);
    let canon = std::fs::canonicalize(raw_path)
        .map_err(|e| format!("Failed resolving {}: {e}", raw_path.display()))?;
    if allowed_roots.is_empty() {
        return Ok(canon);
    }
    if allowed_roots.iter().any(|root| canon.starts_with(root)) {
        Ok(canon)
    } else {
        Err(format!(
            "Access denied: {} is outside allowed --root directories",
            raw_path.display()
        ))
    }
}

pub async fn run_mcp_stdio(cfg: AppConfig, raw_roots: Vec<PathBuf>) -> Result<(), String> {
    let mut allowed_roots = Vec::with_capacity(raw_roots.len());
    for root in raw_roots {
        let canon = std::fs::canonicalize(&root)
            .map_err(|e| format!("Invalid --root directory {}: {e}", root.display()))?;
        allowed_roots.push(canon);
    }

    if cfg.sandbox_mode != squiz_hw::SandboxMode::Off {
        let mut policy = squiz_hw::SandboxPolicy::standard(cfg.sandbox_mode)
            .allow_rx(&cfg.ocr_cfg.lib_dir)
            .allow_ro(&cfg.ocr_cfg.models_dir)
            .allow_tcp_ports([80, 443]);
        for root in &allowed_roots {
            policy = policy.allow_ro(root);
        }
        if cfg!(feature = "gpu")
            && cfg.ocr_cfg.execution_provider != crate::ocr_engine::ExecutionProviderChoice::Cpu
        {
            policy = policy.enforce_wx_seccomp(false);
        }
        let _ = squiz_hw::apply_sandbox(&policy)
            .map_err(|e| format!("Failed applying kernel sandbox: {e}"))?;
    }

    let mut ocr_cfg = cfg.ocr_cfg.clone();
    ocr_cfg.lifecycle = squiz_hw::LifecycleMode::PersistentDaemon;
    let ocr = Arc::new(SquizOcr::new(ocr_cfg));
    let pdf = Arc::new(PdfEngine::with_backend(
        cfg.pdf_backend,
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));
    let http_client: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = tokio::io::stdout();

    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                write_json_line(&mut stdout, &err).await?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);

        // Notifications (including `notifications/initialized`) require no response
        if method == "notifications/initialized" {
            continue;
        }
        let Some(req_id) = id else {
            continue;
        };

        let resp = match method {
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {}
            }),
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "squiz",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "convert_file",
                            "description": "Convert a local PDF, image, Office doc, email, e-book, or HTML file to clean Markdown.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "path": { "type": "string", "description": "Path to the local file" },
                                    "mode": { "type": "string", "enum": ["auto", "fast", "ocr"], "default": "auto" },
                                    "pages": { "type": "string", "description": "Optional 1-based page spec, e.g. '1-3,5'" },
                                    "single_column": { "type": "boolean", "default": false },
                                    "include_chunks": { "type": "boolean", "default": false }
                                },
                                "required": ["path"]
                            }
                        },
                        {
                            "name": "convert_url",
                            "description": "Fetch a public HTTP(S) document with SSRF protection and convert to Markdown.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "url": { "type": "string", "description": "Public http:// or https:// URL" },
                                    "mode": { "type": "string", "enum": ["auto", "fast", "ocr"], "default": "auto" }
                                },
                                "required": ["url"]
                            }
                        },
                        {
                            "name": "list_formats",
                            "description": "Return all supported file extensions and active size/page limits.",
                            "inputSchema": { "type": "object", "properties": {} }
                        }
                    ]
                }
            }),
            "tools/call" => {
                let tool = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                handle_tool_call(tool, &args, &cfg, &allowed_roots, &ocr, &pdf, &http_client)
                    .await
                    .map(|text| {
                        json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{ "type": "text", "text": text }]
                            }
                        })
                    })
                    .unwrap_or_else(|err| {
                        json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "isError": true,
                                "content": [{ "type": "text", "text": err }]
                            }
                        })
                    })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }),
        };

        write_json_line(&mut stdout, &resp).await?;
    }

    Ok(())
}

async fn write_json_line(stdout: &mut tokio::io::Stdout, value: &Value) -> Result<(), String> {
    let mut line = serde_json::to_vec(value).map_err(|e| format!("JSON encode error: {e}"))?;
    line.push(b'\n');
    stdout
        .write_all(&line)
        .await
        .map_err(|e| format!("stdout write error: {e}"))?;
    stdout
        .flush()
        .await
        .map_err(|e| format!("stdout flush error: {e}"))
}

async fn handle_tool_call(
    tool: &str,
    args: &Value,
    cfg: &AppConfig,
    allowed_roots: &[PathBuf],
    ocr: &Arc<SquizOcr>,
    pdf: &Arc<PdfEngine>,
    http_client: &OnceLock<Result<reqwest::Client, String>>,
) -> Result<String, String> {
    match tool {
        "list_formats" => serde_json::to_string_pretty(&json!({
            "formats": supported_formats_map(),
            "max_file_bytes": cfg.max_file_bytes,
            "max_pdf_pages": cfg.max_pdf_pages
        }))
        .map_err(|e| e.to_string()),
        "convert_file" => {
            let path_str = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "Missing required argument `path`".to_string())?;
            let path = resolve_allowed_path(path_str, allowed_roots)?;
            let raw = std::fs::read(&path)
                .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("document.bin")
                .to_string();
            let mode =
                ConvertMode::parse(args.get("mode").and_then(Value::as_str).unwrap_or("auto"));
            let pages = args.get("pages").and_then(Value::as_str).map(String::from);
            let single_col = args
                .get("single_column")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let include_chunks = args
                .get("include_chunks")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let input_len = raw.len();
            let sha = crate::sha256_hex(&raw);
            let ocr_clone = Arc::clone(ocr);
            let pdf_clone = Arc::clone(pdf);
            let max_bytes = cfg.max_file_bytes;
            let fname_clone = filename.clone();
            let res = tokio::task::spawn_blocking(move || {
                run_conversion(
                    raw,
                    &fname_clone,
                    None,
                    mode,
                    pages,
                    None,
                    max_bytes,
                    single_col,
                    false,
                    &ocr_clone,
                    &pdf_clone,
                )
            })
            .await
            .map_err(|e| format!("Conversion task failed: {e}"))?
            .map_err(|e| e.detail)?;
            if include_chunks {
                let resp = build_response(
                    None,
                    filename,
                    input_len,
                    Some(sha),
                    res,
                    0,
                    true,
                    true,
                    false,
                    1200,
                );
                serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
            } else {
                Ok(res.markdown)
            }
        }
        "convert_url" => {
            let url = args
                .get("url")
                .and_then(Value::as_str)
                .ok_or_else(|| "Missing required argument `url`".to_string())?;
            let mode =
                ConvertMode::parse(args.get("mode").and_then(Value::as_str).unwrap_or("auto"));
            let client = http_client
                .get_or_init(|| build_safe_http_client().map_err(|e| e.detail))
                .as_ref()
                .map_err(Clone::clone)?;
            let (final_url, filename, content_type, raw) =
                fetch_public_url(client, url, cfg.max_file_bytes)
                    .await
                    .map_err(|e| e.detail)?;
            let ocr_clone = Arc::clone(ocr);
            let pdf_clone = Arc::clone(pdf);
            let max_bytes = cfg.max_file_bytes;
            let res = tokio::task::spawn_blocking(move || {
                run_conversion(
                    raw,
                    &filename,
                    Some(&content_type),
                    mode,
                    None,
                    Some(&final_url),
                    max_bytes,
                    false,
                    false,
                    &ocr_clone,
                    &pdf_clone,
                )
            })
            .await
            .map_err(|e| format!("Conversion task failed: {e}"))?
            .map_err(|e| e.detail)?;
            Ok(res.markdown)
        }
        other => Err(format!("Unknown tool: {other}")),
    }
}
