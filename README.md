# squiz

A standalone, privacy-first Rust OCR and document-to-Markdown engine. Point `squiz` at a PDF, scanned receipt, photo, Office document, e-book, or web page and get clean Markdown, a heading table of contents, plain text, and RAG chunks from a single 10.8 MiB binary.

Named after the Australian slang *"have a squiz"* (take a close look).

**Current status:** Pre-1.0 (`v0.4.8`) | **License:** Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)

[Install](INSTALL.md) | [Commands & API](COMMANDS.md) | [Benchmarks](BENCHMARKS.md) | [Security](SECURITY.md) | [Roadmap](TODO.md) | [Changelog](CHANGELOG.md)

---

## Why We Built It

Running a Python FastAPI + PyMuPDF + RapidOCR + MarkItDown + pandas sidecar on a small Linux box or single-board computer eats 400 to 900 MiB of RAM even while sitting idle, drags in a sprawling virtualenv, and slowly leaks RSS across mixed image dimensions. We wanted one native binary that could run either as a zero-daemon CLI (`squiz convert`) or a hardened loopback HTTP daemon (`squiz serve`).

We built `squiz` around three practical goals:

- **Tiny idle footprint:** Dynamically load ONNX Runtime (`libonnxruntime.so`) and PDFium (`libpdfium.so`) only when needed, disable ONNX CPU arena hoarding, and automatically unload idle ONNX sessions after a configurable timeout (`idle_unload_secs = 600`).
- **100% local and private:** Zero cloud OCR APIs. Documents, invoices, and scans never leave your machine.
- **Broad format coverage in pure Rust:** Handle Office docs, e-books, spreadsheets, HTML, and plain text natively, falling back to PDFium and PP-OCRv4/v5/v6 ONNX inference for PDFs and images.

---

## Measured Numbers

Measured on a Raspberry Pi 5 (ARM Cortex-A76 `aarch64`, 4 cores, Linux 7.0) and an Intel Core i9-14900K `x86_64` workstation with `squiz v0.4.7` (`cargo build --profile release-dist`, `lto = "fat"`, Landlock ABI v7 + W^X seccomp active).

| Metric | `MarkItDown 0.1.10` / Python OCR Sidecar | `squiz v0.4.7` (Raspberry Pi 5) | `squiz v0.4.7` (`x86_64` AVX-VNNI) |
| :--- | :--- | :--- | :--- |
| Idle daemon RAM (`VmRSS`) | 400 to 900 MiB (typical OCR sidecar) | **10.6 MiB** (3 threads) | **7.9 MiB** (3 threads) |
| Warm OCR RAM (`VmRSS` / `VmHWM`) | 600 to 1,200+ MiB (typical OCR sidecar) | **80.2 MiB / 122.4 MiB** (8 threads) | **109.9 MiB / 129.5 MiB** (12 threads) |
| Installed binary size | 600+ MiB virtualenv | **10.8 MiB** (`aarch64` stripped) | **12.9 MiB** (`x86_64` stripped) |
| Clean & 6-deg tilted PNG OCR | ~700 to 1,200 ms | **521 ms warm** / **1.000 Token-F1** | **54.7 ms warm** / **1.000 Token-F1** |
| Full-page A4 scan (warm, 240 words) | ~12 to 25 s | **10.3 s** (98.74% conf) | **572 ms** (98.74% conf) |
| 5-page RGB scanned PDF (`--mode ocr`) | ~20 to 45 s | **10.6 s** (0.9524 F1, 260.6 MiB) | **899 ms** (0.9524 F1, 287.8 MiB) |
| Digital PDF (cold CLI, 5-run median) | 765 to 820 ms / 103 MiB | **20.2 to 21.9 ms / 11.2 MiB** | **3.5 to 4.0 ms / 10.2 MiB** |
| DOCX / PPTX / EPUB / EML / CSV / HTML | 764 to 1,456 ms / 103 MiB | **4.2 to 6.0 ms / 5.9 to 6.8 MiB** | **1.4 to 1.5 ms / 6.7 to 7.7 MiB** |
| 30-file mixed batch (`-j 4` cold / cached) | ~25 s cold CLI | **8.7 ms cold / 6.1 ms cached** | **2.9 ms cold / 1.9 ms cached** |

*(One honest trade-off: `squiz` runs CPU-only ONNX Runtime by default and uses geometric column clustering rather than a heavy neural table-transformer model, so deeply merged irregular tables and dense academic papers with nested LaTeX math still favor GPU VLM or TableFormer pipelines.)*

See [BENCHMARKS.md](BENCHMARKS.md) for hardware specs, cold vs. warm timings, and reproduction commands.

---

## Quickstart

### 0. Install via APT (Debian / Ubuntu, `arm64` & `amd64`)

```bash
curl -fsSL https://apt.gtfostudios.com/gtfo-archive-keyring.gpg \
  | sudo tee /usr/share/keyrings/gtfo-archive-keyring.gpg >/dev/null
sudo tee /etc/apt/sources.list.d/gtfo.sources >/dev/null <<'EOF'
Types: deb
URIs: https://apt.gtfostudios.com/
Suites: stable
Components: main
Signed-By: /usr/share/keyrings/gtfo-archive-keyring.gpg
EOF
sudo chmod 0644 /usr/share/keyrings/gtfo-archive-keyring.gpg /etc/apt/sources.list.d/gtfo.sources
sudo apt-get update && sudo apt-get install -y squiz
```

This installs `/usr/bin/squiz`, `/etc/squiz/config.toml`, and `squiz.service`. Prebuilt `.deb` and `.rpm` packages are also attached to [GitHub Releases](https://github.com/gtfostudios/squiz/releases).

### 1. Build from Source

```bash
git clone https://github.com/gtfostudios/squiz.git
cd squiz
cargo build --release
```

### 2. Download Runtime Libraries and OCR Models

Runtime shared libraries (`libonnxruntime.so`, `libpdfium.so`) and PP-OCRv4/v5 English models are excluded from Git. Install them into `~/.local/share/squiz` (or `/opt/squiz` with `sudo`) in one command:

```bash
# Preview URLs and destination paths first
./target/release/squiz setup --dir ~/.local/share/squiz --dry-run

# Download and unpack ONNX Runtime, PDFium, and PP-OCRv4/v5 models
./target/release/squiz setup --dir ~/.local/share/squiz
```

### 3. Convert Files or Directories from the CLI (No Daemon Needed)

```bash
# Convert a PDF, image scan, DOCX, ODT, XLSX, PPTX, EML, EPUB, ZIP, or HTML file to Markdown
squiz convert invoice.pdf --frontmatter

# Force OCR on a scanned PDF and emit structured JSON with RAG chunks and bounding boxes
squiz convert scan.pdf --mode ocr --pages 1-5 --json --chunks --boxes -o scan.json

# Inspect a document or batch directory with agent-compact `@squiz` + TSV summaries (`--ai`)
squiz convert invoice.pdf --ai --top 25
squiz selftest --ai

# Batch-convert an entire folder in parallel with SHA-256 incremental skip caching
squiz convert ./docs --out-dir ./markdown --frontmatter --incremental -j 4

# Expose squiz directly to AI agents as a root-confined stdio MCP server
squiz mcp --root ./docs
```

Passing `--ai` to `convert`, `selftest`, `status`, `setup`, or `init` emits a single-line `@squiz` summary header with explicit units, schema-once `#section[shown/total]` TSV tables capped by `--top <N>` (default `25`, `0` for all), explicit `> omitted=N next="..."` receipts when clipped, zero ANSI escapes, and single-line `!err squiz:` errors on stderr while keeping default Markdown/human output and `--json` unchanged.

### 4. Run as a Loopback HTTP Daemon

```bash
# Generate a commented squiz.toml
squiz init --output squiz.toml

# Start loopback HTTP API (default 127.0.0.1:8083)
squiz serve --config squiz.toml

# Check live health
squiz status
```

```bash
curl -s -F "file=@sample.pdf" -F "mode=auto" http://127.0.0.1:8083/convert | jq -r '.markdown'
```

See [COMMANDS.md](COMMANDS.md) for all CLI flags and HTTP endpoints, and [INSTALL.md](INSTALL.md) for systemd setup and environment variables.

---

## Supported Formats

- **PDF (`.pdf`):** Native text extraction with XY-Cut multi-column reading order, table-first aligned GFM table recovery, line-wrap de-hyphenation, cross-page running header/footer stripping, and hybrid object-level image OCR (triggers OCR when sparse-text pages contain large embedded raster images) via `pdfium-render`, plus pipelined multi-page OCR fallback (`--mode auto | fast | ocr`).
- **Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tiff`, `.tif`, `.bmp`, `.gif`):** EXIF-aware decoding, multi-frame GIF support (up to 30 frames), pure-Rust minimum-area oriented bounding boxes + 4-point bilinear warp for tilted scans, PP-OCRv4/v6 text detection, optional 180-degree angle classification, and multi-language PP-OCRv5/v6 recognition (`--lang en|latin|cjk|cyrillic|arabic|v6`).
- **Office, Email, E-books, and Archives (`.docx`, `.odt`, `.odp`, `.xlsx`, `.xls`, `.ods`, `.pptx`, `.epub`, `.eml`, `.zip`, `.csv`, `.tsv`, `.rtf`):** Pure-Rust parsers (`calamine`, `quick-xml` with DOCX and ODT GFM table recovery, `csv`, `mail-parser` for multipart RFC 5322/2047 `.eml` with bounded attachment extraction) backed by [`sqwsh`](https://github.com/gtfostudios/sqwsh)'s ZIP-bomb-bounded archive reader and [`gander-mime`](https://github.com/gtfostudios/gander-mime) container sniffing.
- **Web and Text (`.html`, `.htm`, `.xhtml`, `.txt`, `.md`, `.json`, `.xml`, `.yaml`, `.yml`, `.ini`, `.cfg`, `.log`):** Boilerplate-stripped HTML conversion (`scraper` + `htmd`) and Markdown normalization, TOC extraction, plain-text extraction, and RAG chunking via [`scribbly-md`](https://github.com/gtfostudios/scribbly-md).
- **Agent & Library Integrations:** Embeddable Rust `rlib` crate (`src/lib.rs`), stdio JSON-RPC 2.0 MCP server (`squiz mcp`), YAML frontmatter (`--frontmatter`), per-line OCR bounding boxes (`--boxes`), and SSRF-hardened URL fetching (`POST /convert-url`).

---

## Testing & Verification

| Suite | Command | Coverage |
| :--- | :--- | :--- |
| Rust unit & integration tests | `cargo test --workspace` | 42 tests: config, SIMD vision kernels, router, sandbox, layout, table guard, hyphenation, headers/footers, geometry, warp, CTC decode, ODT tables, MIME sniffing, multipart EML, YAML escaping, setup SHA-256 pinning, SSRF, HTTP routes, parallel batch CLI, and confined stdio MCP |
| Built-in CLI fixtures | `squiz selftest` | Deterministic HTML, CSV, and plain-text conversion (plus any private docs in gitignored `local-tests/`) |
| Strict Clippy & format | `cargo fmt --check && cargo clippy --all-targets -- -D warnings` | Zero compiler or lint warnings |

To test against your own real PDFs, receipts, or scans without risking committing personal files to Git, drop them into `local-tests/` (already gitignored) and run `squiz selftest --dir local-tests`.

---

## Help Us Test & License

`squiz` is pre-1.0 (`v0.4.8`). If you run into a PDF layout edge case, an OCR misread, or a platform quirk on your hardware, please open an issue with your OS/arch, `squiz --version`, and a non-sensitive sample file.

For security reports, see [SECURITY.md](SECURITY.md). Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
