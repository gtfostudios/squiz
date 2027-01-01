//! Integration tests covering HTTP routes, document formats, SSRF defenses, and `squiz mcp`.
//!
//! Runs 100% offline using an ephemeral loopback socket (`127.0.0.1:0`) and synthetic
//! in-memory fixtures (no ONNX models or PDFium required).

use std::io::Write;
use std::process::{Command, Stdio};

use base64::Engine as _;
use serde_json::{json, Value};

use squiz::config::AppConfig;
use squiz::server::build_router;

/// Minimal pure-Rust IEEE CRC-32 so tests construct valid ZIP archives with zero extra dev-deps.
fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Build a valid uncompressed (method 0) ZIP archive from `(entry_name, content)` pairs.
fn build_stored_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in files {
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let len = data.len() as u32;
        let offset = out.len() as u32;

        // Local file header
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression (stored)
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(b"PK\x01\x02");
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // compression
        central.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk number
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes()); // disk num
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

async fn spawn_test_server(max_file_bytes: usize) -> String {
    let mut cfg = AppConfig::load(None, Some("127.0.0.1"), Some(0), None, None).unwrap();
    cfg.max_file_bytes = max_file_bytes;
    cfg.idle_unload_secs = 0;

    let (app, _ocr) = build_router(&cfg);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

async fn post_json(client: &reqwest::Client, url: &str, payload: &Value) -> reqwest::Response {
    client
        .post(url)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(payload).unwrap())
        .send()
        .await
        .unwrap()
}

async fn read_json(resp: reqwest::Response) -> Value {
    let txt = resp.text().await.unwrap();
    serde_json::from_str(&txt).unwrap_or_else(|e| panic!("invalid JSON ({e}): {txt}"))
}

fn synthetic_docx() -> Vec<u8> {
    let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Integration Report</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Key</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Val</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Alpha</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>42</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
    build_stored_zip(&[("word/document.xml", xml)])
}

fn synthetic_odt() -> Vec<u8> {
    let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
  <office:body><office:text>
    <text:h text:outline-level="1">ODT Title</text:h>
    <text:p>OpenDocument paragraph works.</text:p>
  </office:text></office:body>
</office:document-content>"#;
    build_stored_zip(&[("content.xml", xml)])
}

fn synthetic_odp() -> Vec<u8> {
    let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
  <office:body><office:presentation>
    <draw:page><text:p>Slide Deck Heading</text:p><text:p>Bullet point one</text:p></draw:page>
  </office:presentation></office:body>
</office:document-content>"#;
    build_stored_zip(&[("content.xml", xml)])
}

fn synthetic_pptx() -> Vec<u8> {
    let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree><p:sp><p:txBody>
    <a:p><a:r><a:t>PPTX Heading</a:t></a:r></a:p>
    <a:p><a:r><a:t>PPTX Bullet</a:t></a:r></a:p>
  </p:txBody></p:sp></p:spTree></p:cSld>
</p:sld>"#;
    build_stored_zip(&[("ppt/slides/slide1.xml", xml)])
}

fn synthetic_epub() -> Vec<u8> {
    let ch = br#"<html><head><title>Ch1</title></head><body><h1>Chapter One</h1><p>EPUB body.</p></body></html>"#;
    build_stored_zip(&[("OEBPS/ch1.xhtml", ch)])
}

fn synthetic_multipart_eml() -> Vec<u8> {
    let csv_b64 = base64::engine::general_purpose::STANDARD.encode("name,score\nAda,99\n");
    format!(
        "From: sender@example.com\r\n\
To: team@example.com\r\n\
Subject: Weekly Digest\r\n\
MIME-Version: 1.0\r\n\
Content-Type: multipart/mixed; boundary=\"bnd\"\r\n\
\r\n\
--bnd\r\n\
Content-Type: text/plain; charset=utf-8\r\n\
\r\n\
Summary attached.\r\n\
--bnd\r\n\
Content-Type: text/csv; name=\"scores.csv\"\r\n\
Content-Disposition: attachment; filename=\"scores.csv\"\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{csv_b64}\r\n\
--bnd--\r\n"
    )
    .into_bytes()
}

async fn post_base64(client: &reqwest::Client, base: &str, name: &str, bytes: &[u8]) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    let resp = post_json(
        client,
        &format!("{base}/convert"),
        &json!({
            "file_base64": b64,
            "filename": name,
            "include_chunks": true,
            "include_plain_text": true
        }),
    )
    .await;
    assert_eq!(
        resp.status().as_u16(),
        200,
        "failed converting {name}: {:?}",
        resp.text().await
    );
    read_json(resp).await
}

#[tokio::test]
async fn http_health_and_formats_endpoints() {
    let base = spawn_test_server(25 * 1024 * 1024).await;
    let client = reqwest::Client::new();

    let health_resp = client.get(format!("{base}/health")).send().await.unwrap();
    let health = read_json(health_resp).await;
    assert_eq!(health["ok"], true);
    assert_eq!(health["status"], "online");

    let formats_resp = client.get(format!("{base}/formats")).send().await.unwrap();
    let formats = read_json(formats_resp).await;
    assert_eq!(formats["ok"], true);
    let office = formats["formats"]["office"].as_array().unwrap();
    for ext in [
        ".csv", ".docx", ".eml", ".epub", ".odp", ".ods", ".odt", ".pptx", ".rtf", ".tsv", ".xls",
        ".xlsx", ".zip",
    ] {
        assert!(
            office.iter().any(|v| v.as_str() == Some(ext)),
            "missing office ext {ext}"
        );
    }
}

#[tokio::test]
async fn http_convert_supports_office_eml_zip_and_multipart() {
    let base = spawn_test_server(25 * 1024 * 1024).await;
    let client = reqwest::Client::new();

    let docx = post_base64(&client, &base, "r.docx", &synthetic_docx()).await;
    assert!(docx["markdown"]
        .as_str()
        .unwrap()
        .contains("# Integration Report"));
    assert!(docx["markdown"]
        .as_str()
        .unwrap()
        .contains("| Alpha | 42 |"));
    assert!(docx["chunks"].as_array().is_some());
    assert!(docx["plain_text"].as_str().is_some());
    assert_eq!(docx["metadata"]["sha256"].as_str().unwrap().len(), 64);

    let odt = post_base64(&client, &base, "d.odt", &synthetic_odt()).await;
    assert!(odt["markdown"].as_str().unwrap().contains("# ODT Title"));

    let odp = post_base64(&client, &base, "s.odp", &synthetic_odp()).await;
    assert!(odp["markdown"]
        .as_str()
        .unwrap()
        .contains("# Slide Deck Heading"));

    let pptx = post_base64(&client, &base, "p.pptx", &synthetic_pptx()).await;
    assert!(pptx["markdown"]
        .as_str()
        .unwrap()
        .contains("# PPTX Heading"));

    let epub = post_base64(&client, &base, "b.epub", &synthetic_epub()).await;
    assert!(epub["markdown"].as_str().unwrap().contains("# Chapter One"));

    let eml = post_base64(&client, &base, "m.eml", &synthetic_multipart_eml()).await;
    let eml_md = eml["markdown"].as_str().unwrap();
    assert!(eml_md.contains("# Weekly Digest"));
    assert!(eml_md.contains("| Ada | 99 |"));

    let zip_bytes = build_stored_zip(&[
        ("../../evil#name.txt", b"should be blocked"),
        ("docs/#injected.txt", b"safe inside zip"),
        ("docs/table.csv", b"col1,col2\nfoo,bar\n"),
    ]);
    let zip_res = post_base64(&client, &base, "bundle.zip", &zip_bytes).await;
    let zip_md = zip_res["markdown"].as_str().unwrap();
    assert!(!zip_md.contains("../"), "traversal leaked: {zip_md}");
    assert!(
        !zip_md.contains("should be blocked"),
        "zip-slip entry should be blocked by sqwsh: {zip_md}"
    );
    assert!(
        zip_md.contains("safe inside zip"),
        "missing safe zip entry: {zip_md}"
    );
    assert!(zip_md.contains("docs/\\#injected.txt"), "md={zip_md}");
    assert!(zip_md.contains("| foo | bar |"));

    // Raw RFC 7578 multipart upload (avoids adding reqwest/multipart feature to release binary)
    let boundary = "squiztestboundary";
    let body = format!(
        "--{boundary}\r\n\
Content-Disposition: form-data; name=\"single_column\"\r\n\r\n\
1\r\n\
--{boundary}\r\n\
Content-Disposition: form-data; name=\"file\"; filename=\"data.csv\"\r\n\
Content-Type: text/csv\r\n\r\n\
a,b\n1,2\n\r\n\
--{boundary}--\r\n"
    );
    let mp_resp = client
        .post(format!("{base}/convert"))
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(mp_resp.status().as_u16(), 200);
    let mp_json = read_json(mp_resp).await;
    assert!(mp_json["markdown"].as_str().unwrap().contains("| 1 | 2 |"));
}

#[tokio::test]
async fn http_convert_enforces_error_contracts() {
    let base = spawn_test_server(1024).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/convert");

    // Invalid base64 -> 400
    let bad_b64 = post_json(
        &client,
        &url,
        &json!({"file_base64": "!!!not-base64!!!", "filename": "x.txt"}),
    )
    .await;
    assert_eq!(bad_b64.status().as_u16(), 400);

    // Empty payload -> 400
    let empty = post_json(
        &client,
        &url,
        &json!({"file_base64": "", "filename": "x.txt"}),
    )
    .await;
    assert_eq!(empty.status().as_u16(), 400);

    // Oversized -> 413
    let big_b64 = base64::engine::general_purpose::STANDARD.encode(vec![b'a'; 2048]);
    let big = post_json(
        &client,
        &url,
        &json!({"file_base64": big_b64, "filename": "big.txt"}),
    )
    .await;
    assert_eq!(big.status().as_u16(), 413);

    // Unsupported extension -> 415
    let bin_b64 = base64::engine::general_purpose::STANDARD.encode(b"random bytes");
    let unsup = post_json(
        &client,
        &url,
        &json!({"file_base64": bin_b64, "filename": "file.xyzunknown"}),
    )
    .await;
    assert_eq!(unsup.status().as_u16(), 415);
}

#[tokio::test]
async fn http_convert_url_blocks_ssrf_targets() {
    let base = spawn_test_server(25 * 1024 * 1024).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/convert-url");

    for blocked in [
        "http://127.0.0.1:8083/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:127.0.0.1]/",
        "http://localhost/secret",
        "http://printer.lan/status",
    ] {
        let resp = post_json(&client, &url, &json!({"url": blocked})).await;
        assert_eq!(
            resp.status().as_u16(),
            403,
            "expected 403 SSRF block for {blocked}"
        );
    }

    let bad_scheme = post_json(&client, &url, &json!({"url": "file:///etc/passwd"})).await;
    assert_eq!(bad_scheme.status().as_u16(), 400);
}

#[test]
fn mcp_stdio_round_trip() {
    let bin = env!("CARGO_BIN_EXE_squiz");
    let mut tmp = std::env::temp_dir();
    tmp.push(format!("squiz-mcp-test-{}.html", std::process::id()));
    std::fs::write(&tmp, "<html><body><h1>MCP Works</h1></body></html>").unwrap();

    let requests = format!(
        "{}\n{}\n{}\n{}\n",
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"list_formats","arguments":{}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"convert_file","arguments":{"path":tmp.to_string_lossy()}}}),
    );

    let mut child = Command::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn squiz mcp");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(requests.as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait squiz mcp");
    let _ = std::fs::remove_file(&tmp);

    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON-RPC line"))
        .collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "squiz");
    assert!(lines[1]["result"]["tools"].as_array().unwrap().len() >= 3);
    assert!(lines[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains(".eml"));
    assert!(lines[3]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("# MCP Works"));
}

#[test]
fn mcp_root_confinement_and_ping() {
    let bin = env!("CARGO_BIN_EXE_squiz");
    let dir = std::env::temp_dir().join(format!("squiz-mcp-root-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ok_file = dir.join("ok.txt");
    std::fs::write(&ok_file, "inside allowed root").unwrap();
    let escape = dir.join("../escape.txt");
    std::fs::write(&escape, "outside root").unwrap();

    let requests = format!(
        "{}\n{}\n{}\n{}\n{}\n",
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
        json!({"jsonrpc":"2.0","id":2,"method":"ping","params":{}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"convert_file","arguments":{"path":ok_file.to_string_lossy()}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"convert_file","arguments":{"path":escape.to_string_lossy()}}}),
    );

    let mut child = Command::new(bin)
        .args(["mcp", "--root", &dir.to_string_lossy()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn squiz mcp --root");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(requests.as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait squiz mcp --root");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&escape);

    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON-RPC line"))
        .collect();
    // Notification emits no response: ids 1, 2, 3, 4
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[1]["result"], json!({}));
    assert!(lines[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("inside allowed root"));
    assert_eq!(lines[3]["result"]["isError"], true);
    assert!(lines[3]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("Access denied"));
}

#[test]
fn cli_parallel_batch_incremental_and_skip_unsupported() {
    let bin = env!("CARGO_BIN_EXE_squiz");
    let root = std::env::temp_dir().join(format!("squiz-batch-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src");
    let out_dir = root.join("out");
    std::fs::create_dir_all(&src).unwrap();

    std::fs::write(
        src.join("a.html"),
        "<html><body><h1>Alpha</h1></body></html>",
    )
    .unwrap();
    std::fs::write(src.join("b.csv"), "k,v\nx,1\n").unwrap();
    std::fs::write(src.join("ignore.xyzunknown"), "skip me").unwrap();

    // First run: converts 2, skips 1 unsupported, exits 0
    let r1 = Command::new(bin)
        .args([
            "convert",
            &src.to_string_lossy(),
            "--out-dir",
            &out_dir.to_string_lossy(),
            "--incremental",
            "-j",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        r1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    let err1 = String::from_utf8_lossy(&r1.stderr);
    assert!(err1.contains("2 converted"), "err1={err1}");
    assert!(err1.contains("1 unsupported skipped"), "err1={err1}");
    assert!(out_dir.join("a.html.md").is_file());
    assert!(out_dir.join("b.csv.md").is_file());

    // Second run: hits SHA-256 cache for both files
    let r2 = Command::new(bin)
        .args([
            "convert",
            &src.to_string_lossy(),
            "--out-dir",
            &out_dir.to_string_lossy(),
            "--incremental",
            "-j",
            "2",
        ])
        .output()
        .unwrap();
    assert!(r2.status.success());
    let err2 = String::from_utf8_lossy(&r2.stderr);
    assert!(err2.contains("0 converted"), "err2={err2}");
    assert!(err2.contains("2 cached"), "err2={err2}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_ai_mode_selftest_convert_batch_setup_and_errors() {
    let bin = env!("CARGO_BIN_EXE_squiz");

    // 1. `squiz selftest --ai --top 2` emits `@squiz`, bounded `#tests[2/4]`, and omission receipt
    let self_out = Command::new(bin)
        .args([
            "selftest",
            "--ai",
            "--top",
            "2",
            "--dir",
            "/nonexistent-dir-squiz",
        ])
        .output()
        .unwrap();
    assert!(
        self_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&self_out.stderr)
    );
    let self_stdout = String::from_utf8(self_out.stdout).unwrap();
    assert!(self_stdout.starts_with("@squiz cmd=selftest status=pass passed=4 failed=0 total=4 "));
    assert!(self_stdout
        .contains("#tests[2/4]\tsource\tfile\tstatus\tpages\twords\tmethod\tms\tdetail\n"));
    assert!(self_stdout.contains("> omitted=2 next=\"squiz selftest --ai --top 4\"\n"));
    assert!(!self_stdout.contains('\x1b'));

    // 2. `squiz setup --dry-run --ai` emits `@squiz cmd=setup` + `#artifacts`
    let setup_out = Command::new(bin)
        .args(["setup", "--dry-run", "--ai", "--dir", "/tmp/squiz-ai-dry"])
        .output()
        .unwrap();
    assert!(setup_out.status.success());
    let setup_stdout = String::from_utf8(setup_out.stdout).unwrap();
    assert!(setup_stdout.starts_with("@squiz cmd=setup mode=dry-run "));
    assert!(setup_stdout.contains("#artifacts[6/6]\tkind\tname\tpin\tstatus\turl\n"));

    // 3. `squiz convert <file> --ai` and batch `squiz convert <dir> --out-dir <out> --ai --top 1`
    let root = std::env::temp_dir().join(format!("squiz-ai-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src");
    let out_dir = root.join("out");
    std::fs::create_dir_all(&src).unwrap();
    let html_path = src.join("report.html");
    std::fs::write(
        &html_path,
        "<html><head><title>Q4\tSummary</title></head><body><h1>Revenue</h1><p>Steady growth.</p><h2>Notes</h2><p>Clean output.</p></body></html>",
    )
    .unwrap();
    std::fs::write(src.join("table.csv"), "a,b\n1,2\n").unwrap();

    let conv_out = Command::new(bin)
        .args(["convert", &html_path.to_string_lossy(), "--ai", "--chunks"])
        .output()
        .unwrap();
    assert!(conv_out.status.success());
    let conv_stdout = String::from_utf8(conv_out.stdout).unwrap();
    assert!(conv_stdout.starts_with(
        "@squiz cmd=convert file=report.html ext=.html method=html_markdown pages=1/1 "
    ));
    assert!(conv_stdout.contains("title=Q4_Summary\n"));
    assert!(conv_stdout.contains("#pages[1/1]\tpage\tmethod\twords\tchars\tconf\tpreview\n"));
    assert!(conv_stdout.contains("#toc[2/2]\tlevel\theading\n"));
    assert!(conv_stdout.contains("#chunks["));

    let batch_out = Command::new(bin)
        .args([
            "convert",
            &src.to_string_lossy(),
            "--out-dir",
            &out_dir.to_string_lossy(),
            "--ai",
            "--top",
            "1",
        ])
        .output()
        .unwrap();
    assert!(batch_out.status.success());
    let batch_stdout = String::from_utf8(batch_out.stdout).unwrap();
    assert!(batch_stdout.starts_with("@squiz cmd=convert-batch status=ok "));
    assert!(batch_stdout.contains("#files[1/2]\tfile\tstatus\text\tpages\twords\tms\tdetail\n"));
    assert!(batch_stdout.contains("> omitted=1 next="));
    assert!(out_dir.join("report.html.md").is_file());
    assert!(out_dir.join("table.csv.md").is_file());

    // 4. `--ai` errors emit single-line `!err squiz:` on stderr
    let err_out = Command::new(bin)
        .args(["convert", "/nonexistent-squiz-file.pdf", "--ai"])
        .output()
        .unwrap();
    assert!(!err_out.status.success());
    let err_stderr = String::from_utf8(err_out.stderr).unwrap();
    assert_eq!(err_stderr.lines().count(), 1);
    assert!(err_stderr.starts_with("!err squiz: "));

    let conflict_out = Command::new(bin)
        .args(["convert", &html_path.to_string_lossy(), "--ai", "--json"])
        .output()
        .unwrap();
    assert!(!conflict_out.status.success());
    let conflict_stderr = String::from_utf8(conflict_out.stderr).unwrap();
    assert_eq!(conflict_stderr.lines().count(), 1);
    assert!(conflict_stderr.starts_with("!err squiz: --ai and --json cannot be combined"));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_pdf_backend_flag_and_env_validation() {
    let bin = env!("CARGO_BIN_EXE_squiz");
    let root = std::env::temp_dir().join(format!("squiz-backend-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let pdf_path = root.join("sample.pdf");
    std::fs::write(&pdf_path, b"%PDF-1.7\n%%EOF\n").unwrap();

    // 1. Invalid `--pdf-backend` value is rejected clearly
    let bad_flag = Command::new(bin)
        .args([
            "convert",
            &pdf_path.to_string_lossy(),
            "--pdf-backend",
            "bogus",
        ])
        .output()
        .unwrap();
    assert!(!bad_flag.status.success());
    let bad_stderr = String::from_utf8_lossy(&bad_flag.stderr);
    assert!(
        bad_stderr.contains("Invalid pdf.backend"),
        "unexpected stderr: {bad_stderr}"
    );

    // 2. Invalid `SQUIZ_PDF_BACKEND` env var is rejected clearly
    let bad_env = Command::new(bin)
        .env("SQUIZ_PDF_BACKEND", "nope")
        .args(["convert", &pdf_path.to_string_lossy()])
        .output()
        .unwrap();
    assert!(!bad_env.status.success());
    let bad_env_stderr = String::from_utf8_lossy(&bad_env.stderr);
    assert!(
        bad_env_stderr.contains("Invalid pdf.backend"),
        "unexpected stderr: {bad_env_stderr}"
    );

    // 3. Requesting `--pdf-backend dinkypdf` without the feature explains how to enable it
    #[cfg(not(feature = "dinkypdf-backend"))]
    {
        let pb_out = Command::new(bin)
            .args([
                "convert",
                &pdf_path.to_string_lossy(),
                "--pdf-backend",
                "dinkypdf",
            ])
            .output()
            .unwrap();
        assert!(!pb_out.status.success());
        let pb_stderr = String::from_utf8_lossy(&pb_out.stderr);
        assert!(
            pb_stderr.contains("--features dinkypdf-backend"),
            "unexpected stderr: {pb_stderr}"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}
