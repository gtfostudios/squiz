# squiz

A standalone, privacy-first Rust OCR and document-to-Markdown engine. Point `squiz` at a PDF, scanned receipt, photo, Office document, e-book, or web page and get clean Markdown, a heading table of contents, plain text, and RAG chunks from a single 10.6 MiB binary.

Named after the Australian slang *"have a squiz"* (take a close look).

**Current status:** Pre-1.0 (`v0.2.0`) | **License:** Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)

[Install](INSTALL.md) | [Commands & API](COMMANDS.md) | [Benchmarks](BENCHMARKS.md) | [Security](SECURITY.md) | [Roadmap](TODO.md) | [Changelog](CHANGELOG.md)

---

## Why We Built It

Running a Python FastAPI + PyMuPDF + RapidOCR + MarkItDown + pandas sidecar on a small Linux box or single-board computer eats 400 to 900 MiB of RAM even while sitting idle, drags in a sprawling virtualenv, and slowly leaks RSS across mixed image dimensions. We wanted one native binary that could run either as a zero-daemon CLI (`squiz convert`) or a hardened loopback HTTP daemon (`squiz serve`).

We built `squiz` around three practical goals:

- **Tiny idle footprint:** Dynamically load ONNX Runtime (`libonnxruntime.so`) and PDFium (`libpdfium.so`) only when needed, disable ONNX CPU arena hoarding, and automatically unload idle ONNX sessions after a configurable timeout (`idle_unload_secs = 600`).
- **100% local and private:** Zero cloud OCR APIs. Documents, invoices, and scans never leave your machine.
- **Broad format coverage in pure Rust:** Handle Office docs, e-books, spreadsheets, HTML, and plain text natively, falling back to PDFium and PP-OCRv4/v5 ONNX inference for PDFs and images.

---

## Measured Numbers

Measured on a Raspberry Pi 5 (ARM Cortex-A76 `aarch64`, 4 cores, Linux 7.0) with `squiz v0.2.0` (`cargo build --release`).

| Metric | Typical Python OCR Sidecar | `squiz` (Rust) | Result |
| :--- | :--- | :--- | :--- |
| Idle daemon RAM (`VmRSS`) | 400 to 900 MiB | **18.8 MiB** | 20x to 45x lower idle RAM |
| Warm OCR RAM (`VmRSS` / peak `VmHWM`) | 600 to 1,200+ MiB | **88.3 MiB / 103.9 MiB** | Bounded memory, auto-unloads when idle |
| Installed binary size | 600+ MiB virtualenv | **10.6 MiB** (+ ~46 MiB libs/models) | Single stripped ELF binary |
| Warm image OCR (800x200 PNG, CPU) | ~700 to 1,200 ms | **607 ms** (99.1% confidence) | Fast CPU inference on 4 ARM cores |
| HTML / CSV / TXT conversion | 15 to 80 ms | **< 1 ms** | Native Rust parsers, zero Python startup |

*(One honest trade-off: `squiz` currently ships English PP-OCRv5 recognition weights by default and uses axis-aligned bounding-box crops rather than four-point perspective warping. If you need CJK/Arabic OCR or heavily skewed camera-angle receipts right now, see the roadmap in [TODO.md](TODO.md).)*

See [BENCHMARKS.md](BENCHMARKS.md) for hardware specs, cold vs. warm timings, and reproduction commands.

---

## Quickstart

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

### 3. Convert Files from the CLI (No Daemon Needed)

```bash
# Convert a PDF, image scan, DOCX, XLSX, PPTX, EPUB, or HTML file to Markdown
squiz convert invoice.pdf

# Force OCR on a scanned PDF and emit structured JSON with RAG chunks
squiz convert scan.pdf --mode ocr --pages 1-5 --json --chunks -o scan.json
```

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

- **PDF (`.pdf`):** Fast native text extraction with heading/paragraph reconstruction via `pdfium-render`, plus automatic per-page OCR fallback for scanned pages (`--mode auto | fast | ocr`).
- **Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tiff`, `.tif`, `.bmp`, `.gif`):** EXIF-aware decoding, multi-frame GIF support (up to 30 frames), SIMD Lanczos3 resizing, PP-OCRv4 DBNet text detection, optional 180-degree angle classification, and PP-OCRv5 English recognition.
- **Office and E-books (`.docx`, `.xlsx`, `.xls`, `.ods`, `.pptx`, `.epub`, `.csv`, `.tsv`, `.rtf`):** Pure-Rust parsers (`calamine`, `quick-xml`, `csv`) backed by [`sqwsh`](https://github.com/gtfostudios/sqwsh)'s ZIP-bomb-bounded archive reader.
- **Web and Text (`.html`, `.htm`, `.xhtml`, `.txt`, `.md`, `.json`, `.xml`, `.yaml`, `.yml`, `.ini`, `.cfg`, `.log`):** Boilerplate-stripped HTML conversion (`scraper` + `htmd`) and Markdown normalization, TOC extraction, plain-text extraction, and RAG chunking via [`scribbly-md`](https://github.com/gtfostudios/scribbly-md).
- **SSRF-hardened URL fetching (`POST /convert-url`):** Blocks loopback, RFC 1918, link-local, CGNAT, and bogon IPs inside a custom DNS resolver hook at connect time with a 5-hop redirect cap.

---

## Testing & Verification

| Suite | Command | Coverage |
| :--- | :--- | :--- |
| Rust unit tests | `cargo test` | TOML config round-trip, page range parser, Markdown normalization, arch setup plans, SSRF IPv4/IPv6/bogon filter |
| Built-in CLI fixtures | `squiz selftest` | Deterministic HTML, CSV, and plain-text conversion (plus any private docs in gitignored `local-tests/`) |
| Strict Clippy & format | `cargo fmt --check && cargo clippy --all-targets -- -D warnings` | Zero compiler or lint warnings |

To test against your own real PDFs, receipts, or scans without risking committing personal files to Git, drop them into `local-tests/` (already gitignored) and run `squiz selftest --dir local-tests`.

---

## Help Us Test & License

`squiz` is pre-1.0 (`v0.2.0`). If you run into a PDF layout edge case, an OCR misread, or a platform quirk on your hardware, please open an issue with your OS/arch, `squiz --version`, and a non-sensitive sample file.

For security reports, see [SECURITY.md](SECURITY.md). Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
