# Changelog

All notable changes to `squiz` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2026-12-26

### Changed
- **Lazy `PdfEngine` worker & `reqwest::Client` initialization:** Avoids spawning the PDFium thread on non-PDF CLI runs and avoids allocating TLS root stores until `/convert-url` is called, cutting idle daemon RSS from `18.8 MiB` to `15.2 MiB` (5 threads) and trimming Office/HTML CLI latency by ~20%.
- **ONNX Runtime CPU tuning & buffer reuse:** Disabled ORT intra/inter-op spin-wait (`allow_spinning = 0`), replaced the separate DBNet `mask` allocation with a single reused `visited` bitmap + reused BFS/boundary scratch buffers, unrolled the 3-channel bilinear warp, and tightened CPU recognition mini-batch padding (`1.35x` max width spread). Cuts warm PNG OCR latency by **23%** (`607 ms` -> `466 ms`) and cold CLI OCR by **35%**.

## [0.3.0] - 2026-12-26

### Added
- **Pure-Rust 4-point rotated OCR warp (`src/ocr_engine.rs`):** Rotating-calipers `minAreaRect` + oriented DBNet quad unclipping + bilinear perspective warp (zero OpenCV), lifting 6-degree tilted scan accuracy from `0.000` to `1.000` Token-F1.
- **Multi-column XY-Cut layout & native PDF table recovery (`src/layout.rs`, `src/pdf.rs`):** Recursive whitespace-gutter column splitting shared by PDF and OCR pipelines (`--single-column` opt-out) plus column-aligned GFM Markdown table reconstruction.
- **Pipelined multi-page PDF OCR (`src/pdf.rs`):** Bounded 2-slot `sync_channel` overlaps PDFium page rasterization with ONNX Runtime inference on multi-page scanned PDFs.
- **Expanded pure-Rust formats (`src/office.rs`):** Added `.odt`, `.odp`, `.eml`, and bomb-capped `.zip` archive conversion.
- **Agent & RAG ergonomics:** Added `--frontmatter` (YAML metadata with SHA-256), `--boxes` (per-line OCR bounding boxes in JSON), batch directory mode (`squiz convert <dir> --out-dir <out> --incremental`), multi-language packs (`squiz setup --lang en|latin|cjk|cyrillic|arabic`), embedded ONNX dictionary metadata fallback, `squiz mcp` stdio JSON-RPC 2.0 server, and embeddable `src/lib.rs` (`rlib`).
- **Reproducible synthetic benchmark suite (`benchmarks/run_bench.py`):** Zero-private-data generator and runner measuring latency, Token-F1 accuracy, and 2-column reading order.

## [0.2.0] - 2026-12-26

### Added
- **Standalone CLI (`clap`):**
  - `squiz serve` (also the default when invoked with no subcommand) to run the loopback Axum HTTP API daemon.
  - `squiz convert <FILE>` for zero-daemon local CLI document and image conversion to Markdown (`--mode auto|fast|ocr`, `--pages`, `--json`, `--chunks`, `--plain-text`, `--out`).
  - `squiz setup` pure-Rust bootstrapper (`reqwest` + `flate2` + `tar`) that downloads and unpacks ONNX Runtime, PDFium (`x86_64` and `aarch64`), and PP-OCRv4/v5 English models (`--dry-run`, `--skip-libs`, `--skip-models`, `--force`).
  - `squiz init` to generate a commented `squiz.toml` configuration file.
  - `squiz selftest` to run built-in synthetic fixtures plus any private user files placed in the gitignored `local-tests/` folder.
  - `squiz status` to query `/health` on a running daemon.
- **Typed TOML configuration (`src/config.rs`):** Supports `squiz.toml` with `CLI > SQUIZ_* (or OCR_*) env > TOML > defaults` precedence and automatic `~/.local/share/squiz` fallback when `/opt/squiz` is absent.
- **Hardened packaging and documentation:** Added `config/squiz.example.toml`, hardened `deploy/squiz.service`, dual `MIT OR Apache-2.0` licensing, `INSTALL.md`, `BENCHMARKS.md`, `COMMANDS.md`, `SECURITY.md`, and `TODO.md`.
- **Self-contained SSRF bogon classifier:** Inlined RFC-strict IPv4/IPv6 and IPv4-mapped private/bogon filtering with unit tests directly in `src/fetcher.rs`.

### Changed
- Named the public release **`squiz`** with default paths at `/opt/squiz/{lib,models}`, `/etc/squiz/config.toml`, and `~/.local/share/squiz`.
- Switched Markdown normalization/TOC/chunking to public [`scribbly-md`](https://github.com/gtfostudios/scribbly-md) and bomb-capped ZIP reading to public [`sqwsh`](https://github.com/gtfostudios/sqwsh).

## [0.1.0] - 2026-12-24

### Added
- Initial pure-Rust OCR and document-to-Markdown HTTP engine (`/health`, `/formats`, `/convert`, `/convert-url`) replacing Python FastAPI + PyMuPDF + RapidOCR + MarkItDown stacks.
- Native PDF extraction and scanned-page rasterization via `pdfium-render` (`libpdfium.so`) on a dedicated single-thread actor.
- EXIF-aware image OCR via `ort` dynamic ONNX Runtime loading with PP-OCRv4 detection, PP-OCRv5 English recognition, arena-disabled CPU EP, and automatic idle session unloading.
- Pure-Rust Office, e-book, and web parsers (`calamine`, `quick-xml`, bounded ZIP reader, `htmd`, `scraper`), DNS-hook SSRF-hardened URL fetching, and Markdown normalization, TOC, and RAG chunking.
