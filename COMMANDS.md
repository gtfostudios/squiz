# CLI & HTTP API Reference

## Global Flags

| Flag | Description |
| :--- | :--- |
| `--config <PATH>` | Path to a `squiz.toml` config file (auto-discovers `./squiz.toml` and `/etc/squiz/config.toml` when omitted) |
| `--ai` | Emit agent-compact `@squiz` header + schema-once TSV tables (zero ANSI, single-line `!err squiz:` on stderr) |
| `-h, --help` | Print help |
| `-V, --version` | Print version |

## Subcommands

### `squiz convert <FILE>`

Convert a local PDF, image, Office document, e-book, HTML file, or plain text file directly to Markdown without running a daemon.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode <MODE>` | `auto` | PDF mode: `auto` (native text with per-page OCR fallback), `fast` (native text only), `ocr` (force OCR on every page) |
| `--pages <SPEC>` | all | 1-based page range selector, e.g. `"1-3,5,8-10"` |
| `--json` | `false` | Emit structured JSON response instead of raw Markdown |
| `--chunks` | `false` | Include heading-aware RAG chunks in `--json` output |
| `--plain-text` | `false` | Include plain-text extraction in `--json` output |
| `--boxes` | `false` | Include per-line OCR bounding boxes in `--json` output |
| `--frontmatter` | `false` | Prepend YAML metadata frontmatter (title, format, pages, words, sha256) |
| `--single-column` | `false` | Disable multi-column XY-Cut reading order (useful for wide receipts or tables) |
| `-o, --out <PATH>` | stdout | Write single-file output to a file path |
| `--out-dir <DIR>` | none | Output directory when converting a folder in batch mode |
| `--incremental` | `false` | Skip unchanged files in batch mode using SHA-256 sidecar hashes |
| `-j, --jobs <N>` | `min(CPUs, 4)` | Worker thread count for batch directory conversion |
| `--strict` | `false` | Fail batch directory conversion if any unsupported file format is encountered (otherwise skipped) |
| `--top <N>` | `25` (`--ai`) | Maximum rows per table in `--ai` mode (`0` shows all rows) |
| `--lib-dir <DIR>` | config | Override shared library directory (`libonnxruntime.so`, `libpdfium.so`) |
| `--models-dir <DIR>` | config | Override ONNX models directory |

Examples:

```bash
squiz convert invoice.pdf
squiz convert scan.pdf --mode ocr --pages 1-5 --json --chunks -o scan.json
squiz convert report.docx -o report.md
```

### `squiz serve`

Run the loopback HTTP API server. Invoking `squiz` with no subcommand also runs `serve`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host <IP>` | `127.0.0.1` | Bind host |
| `--port <PORT>` | `8083` | Bind port |
| `--lib-dir <DIR>` | config | Override shared library directory |
| `--models-dir <DIR>` | config | Override ONNX models directory |

### `squiz setup`

Download and unpack pinned ONNX Runtime (`1.31.1`), PDFium (`chromium/8230`), and PP-OCRv4/v5 models (`det.onnx`, `rec.onnx`, `dict.txt`, `cls.onnx`) for Linux `x86_64` or `aarch64`. Pinned artifacts (`libonnxruntime.so`, `libpdfium.so`, `det.onnx`, `cls.onnx`, and English `rec.onnx` / `dict.txt`) are verified against compiled SHA-256 digests before extraction or writing to disk.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--dir <DIR>` | `/opt/squiz` | Base directory (creates `lib/` and `models/` subdirectories) |
| `--lang <LANG>` | `en` | OCR recognition language pack: `en`, `latin`, `cjk`, `cyrillic`, `arabic` |
| `--skip-libs` | `false` | Skip downloading `libonnxruntime.so` and `libpdfium.so` |
| `--skip-models` | `false` | Skip downloading ONNX model weights and dictionary |
| `--dry-run` | `false` | Print planned URLs and target paths without writing files |
| `--force` | `false` | Overwrite existing files |
| `--allow-unverified` | `false` | Allow unpinned non-English `rec.onnx` and `dict.txt` files without a compiled SHA-256 digest |

### `squiz init`

Write a commented `squiz.toml` configuration template.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --output <PATH>` | `squiz.toml` | Output file path |
| `--force` | `false` | Overwrite an existing file |

### `squiz selftest`

Run built-in deterministic synthetic fixtures (HTML, CSV, plain text) plus any user-supplied private files placed inside a gitignored `local-tests/` folder.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--dir <DIR>` | `local-tests` | Optional local folder containing private test documents |
| `--top <N>` | `25` (`--ai`) | Maximum rows per table in `--ai` mode (`0` shows all rows) |
| `--lib-dir <DIR>` | config | Override shared library directory |
| `--models-dir <DIR>` | config | Override ONNX models directory |

### `squiz status`

Query `/health` on a running `squiz serve` daemon.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--url <URL>` | `http://127.0.0.1:8083` | Base URL of a running daemon |
| `--json` | `false` | Print raw JSON response |

### `squiz mcp`

Run a lightweight async stdio JSON-RPC 2.0 MCP server exposing `convert_file`, `convert_url`, and `list_formats` to AI agents (also handles `notifications/initialized` and `ping`).

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--root <DIR>` | unrestricted | Repeatable directory allowlist confining `convert_file` after canonicalization |
| `--lib-dir <DIR>` | config | Override shared library directory |
| `--models-dir <DIR>` | config | Override ONNX models directory |

```bash
squiz mcp --root ~/docs --lib-dir ~/.local/share/squiz/lib --models-dir ~/.local/share/squiz/models
```

---

## HTTP API Reference

### `GET /health`

Returns service status, active engine summary, host CPU architecture, configured byte/page limits, uptime, active job count, and whether ONNX models are currently resident in RAM (`ocr_models_loaded`).

### `GET /formats`

Returns the map of supported extensions grouped by category (`pdf`, `image`, `office`, `web`, `text`) along with active `max_file_bytes` and `max_pdf_pages` limits.

### `POST /convert`

Accepts either `multipart/form-data` or `application/json`:

- **Multipart fields:** `file` (required), `mode` (`auto|fast|ocr`), `pages`, `include_pages` (`true|false`), `include_chunks` (`true|false`), `include_plain_text` (`true|false`), `chunk_max_chars` (200 to 16000, default 1200).
- **JSON fields:** `file_base64` (required, optional `data:...;base64,` prefix accepted), `filename`, `mode`, `pages`, `include_pages`, `include_chunks`, `include_plain_text`, `chunk_max_chars`.

```bash
curl -s -F "file=@sample.pdf" -F "mode=auto" http://127.0.0.1:8083/convert | jq -r '.markdown'
```

### `POST /convert-url`

Fetches a public `http://` or `https://` document with SSRF DNS-hook validation and converts it to Markdown.

```bash
curl -s -X POST http://127.0.0.1:8083/convert-url \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com/report.pdf","mode":"auto","include_chunks":true}'
```
