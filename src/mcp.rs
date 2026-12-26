//! Lightweight stdio JSON-RPC 2.0 MCP server (`squiz mcp`).
//!
//! Exposes three local tools to AI agents over stdin/stdout without extra runtime bloat:
//! - `convert_file`: Convert a local document or image path to Markdown/JSON.
//! - `convert_url`: Fetch a public HTTP(S) URL with SSRF protection and convert to Markdown.
//! - `list_formats`: Return supported file formats and active limits.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::config::AppConfig;
use crate::fetcher::{build_safe_http_client, fetch_public_url};
use crate::ocr_engine::OcrEngine;
use crate::pages::supported_formats_map;
use crate::pdf::PdfEngine;
use crate::types::ConvertMode;
use crate::{build_response, run_conversion};

pub async fn run_mcp_stdio(cfg: AppConfig) -> Result<(), String> {
    let ocr = Arc::new(OcrEngine::new(cfg.ocr_cfg.clone()));
    let pdf = Arc::new(PdfEngine::spawn(
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));
    let http_client =
        build_safe_http_client().map_err(|e| format!("HTTP client error: {}", e.detail))?;

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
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
                let _ = writeln!(stdout, "{err}");
                let _ = stdout.flush();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);

        // Notifications (no id) require no response
        let Some(req_id) = id else {
            continue;
        };

        let resp = match method {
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
                handle_tool_call(tool, &args, &cfg, &ocr, &pdf, &http_client)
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

        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }

    Ok(())
}

async fn handle_tool_call(
    tool: &str,
    args: &Value,
    cfg: &AppConfig,
    ocr: &Arc<OcrEngine>,
    pdf: &Arc<PdfEngine>,
    http_client: &reqwest::Client,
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
            let path = Path::new(path_str);
            let raw = std::fs::read(path)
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
            let res = run_conversion(
                raw,
                &filename,
                None,
                mode,
                pages,
                None,
                cfg.max_file_bytes,
                single_col,
                false,
                ocr,
                pdf,
            )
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
            let (final_url, filename, content_type, raw) =
                fetch_public_url(http_client, url, cfg.max_file_bytes)
                    .await
                    .map_err(|e| e.detail)?;
            let res = run_conversion(
                raw,
                &filename,
                Some(&content_type),
                mode,
                None,
                Some(&final_url),
                cfg.max_file_bytes,
                false,
                false,
                ocr,
                pdf,
            )
            .map_err(|e| e.detail)?;
            Ok(res.markdown)
        }
        other => Err(format!("Unknown tool: {other}")),
    }
}
