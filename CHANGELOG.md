# Changelog

All notable changes to `squiz` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
