# Changelog

All notable changes to `squiz` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Agent-Compact CLI Output (`--ai`, `--top`, `src/ai_render.rs`):** Added global `--ai` across CLI inspection and summary subcommands (`convert`, `selftest`, `status`, `setup`, `init`) plus `--top <N>` (default `25`, `0` for all) on `convert` and `selftest`. Emits single-line `@squiz` scalar headers with explicit units, schema-once `#pages`, `#toc`, `#chunks`, `#boxes`, `#files`, `#tests`, and `#artifacts` TSV tables, 60/40 middle-truncation (`head~tail`), `> omitted=N next="..."` truncation receipts, single-line sanitization with `-` for empty cells, zero ANSI chrome, and single-line `!err squiz:` stderr errors while preserving default Markdown/human and `--json` output and `#![forbid(unsafe_code)]`.

## [0.4.8] - 2026-12-30

### Added
- **Table-first layout guard before XY-Cut (`src/layout.rs`):** Detects row-aligned wide-gutter PDF tables before splitting vertical whitespace gutters so 2- and 3+ column tables render as GFM automatically without needing `--single-column`, while preserving multi-column prose reading order.
- **ODT table & list rendering (`src/office.rs`):** Added OpenDocument Text (`<table:table>`, `<table:table-row>`, `<table:table-cell>`) GFM table recovery with bounded LibreOffice `number-columns-repeated` / `number-rows-repeated` trailing-filler guards, plus `<text:list-item>` and inline whitespace (`<text:s>`, `<text:tab>`, `<text:line-break>`) handling.
- **PP-OCRv6 unified 50-language pack (`--lang v6`, `src/cli/setup.rs`, `src/ocr_engine/`):** Added SHA-256 pinned downloads for official `PaddlePaddle/PP-OCRv6_small_det_onnx` and `PaddlePaddle/PP-OCRv6_small_rec_onnx` weights, automatic `character_dict` extraction from pinned `inference.yml` into `dict.txt`, and dynamic ONNX first-input-name resolution instead of hardcoded `"x"`.
- **Windows `x86_64` `setup` & DirectML execution provider (`Cargo.toml`, `src/cli/setup.rs`, `src/ocr_engine/mod.rs`, `crates/squiz-hw/src/router.rs`):** Added pinned `windows/x86_64` `setup` support (`onnxruntime-win-x64-1.31.1.zip` extracted via `sqwsh`'s bomb-capped ZIP reader and `pdfium-win-x64.tgz`), `onnxruntime.dll` resolution on Windows, and opt-in `--features directml` / `execution_provider = "directml"` with mandatory sequential execution and CPU fallback.

### Changed
- **Pinned SHA-256 digests for all language packs (`src/cli/setup.rs`):** Added compiled SHA-256 digests for `latin`, `cjk`, `cyrillic`, and `arabic` model files so `--allow-unverified` is no longer required for any built-in pack.
- **Native `squiz` library API & internal OCR naming (`src/types.rs`, `src/ocr_engine/`):** Renamed the public `rlib` types to `squiz`-native identifiers (`SquizOcr`, `SquizOcrConfig`, `SquizError`, `DocumentOutput`) and renamed internal OCR geometry, detection, and orientation helpers and constants (`fit_oriented_bounds`, `expand_oriented_quad`, `extract_text_quads`, `classify_orientation`, `DETECT_*`, `RECOGNIZE_*`, `ORIENT_*`) to keep the codebase's naming self-contained while preserving CLI, config, MCP, and HTTP compatibility.

### Fixed
- **Cyrillic language pack URL (`src/cli/setup.rs`):** Fixed `--lang cyrillic` to point at `languages/eslav/{rec.onnx,dict.txt}` in `monkt/paddleocr-onnx` (previously 404 on `/languages/cyrillic/`).

## [0.4.7] - 2026-12-29

### Added
- **Runtime-dispatched SIMD vision kernels (`crates/squiz-hw`):** Added a quarantined workspace crate with `OnceLock<CpuCaps>` runtime ISA detection across AVX2+FMA, SSSE3, ARM64 NEON (`vld3q_u8`), and scalar fallback for RGB-to-BGR NCHW tensor packing, 64-pixel bitmask thresholding, and CTC greedy argmax, while enforcing `#![forbid(unsafe_code)]` on the main `squiz` crate.
- **Workload-aware ONNX execution providers & INT8 policy (`src/ocr_engine/mod.rs`, `src/config.rs`):** Added `ocr.execution_provider` (`auto`, `cpu`, `cuda`, `xnnpack`, `openvino` with `--features gpu`), `ocr.quantized` (`off`, `on`, `auto` for AVX-VNNI/AVX-512), and live ISA plus active EP reporting in `/health`.
- **Optional Linux kernel self-sandbox (`[security] sandbox`, `SQUIZ_SANDBOX`):** Added Landlock (up to ABI v7, including read-execute rules for lazy `dlopen` of `libonnxruntime.so` and `libpdfium.so`) plus W^X `seccomp-bpf` confinement for `squiz serve` and `squiz mcp`.
- **TOML v1.1 & XDG config discovery (`src/config_paths.rs`, `src/config_audit.rs`):** Upgraded to `toml` 1.x (TOML v1.1), added `~/.config/squiz/config.toml` discovery, and added Levenshtein key-typo warnings on startup.

### Changed
- **Fused perspective warp & zero-copy ONNX / PDFium pipeline (`src/ocr_engine/warp.rs`, `src/ocr_engine/detect.rs`, `src/ocr_engine/recognize.rs`, `src/pdf.rs`):** Fused 4-point quad crop, height-48 resize, and vertical-strip rotation into a single Q16.16 fixed-point DDA pass; switched PDFium to direct BGR24 rasterization (zero-copy when stride matches `w * 3`); reused one persistent `Vec<f32>` tensor scratch buffer via `TensorRef::from_array_view`; and dropped the ONNX mutex before Markdown reconstruction. Cuts 5-page RGB scanned PDF latency on Raspberry Pi 5 nearly in half (`20.1 s` to `10.6 s`) and cuts warm daemon RSS from `99.7 MiB` to `80.2 MiB`.
- **Capped default ONNX intra-op pool (`src/config.rs`):** Default `ocr.threads` now caps at `min(host CPUs, 8)` (overridable via `ocr.threads` / `SQUIZ_THREADS`), preventing intra-op thread-barrier regression on 16 to 32+ logical-core workstations (1.6x to 2.4x faster OCR on Intel Core i9-14900K, unchanged on 4 to 8 core hosts).
- **Single-pass HTML DOM serialization (`src/html.rs`):** Replaced triple-pass HTML parsing and repeated string scans with a single `scraper` DOM walk plus UTF-8/UTF-16 BOM and Windows-1252 decoding.
- **Hardware SHA-256 ASM, `fast_image_resize 6`, `sqwsh v0.9.5`, `gander-mime v0.5.3` (`Cargo.toml`, `src/cli/setup.rs`, `src/pages.rs`):** Enabled `sha2/asm`, replaced `flate2` with bomb-capped `sqwsh::http::HttpDecoder`, removed `mime_guess`, and added `[profile.release-dist]` (`lto = "fat"`, `panic = "abort"`, `strip = true`), shrinking the stripped `aarch64` binary from `11.8 MiB` to `10.8 MiB`.

### Fixed
- **Pinned `cls.onnx` SHA-256 digest (`src/cli/setup.rs`):** Updated the pinned SHA-256 hash for `SWHL/RapidOCR/PP-OCRv3/ch_ppocr_mobile_v2.0_cls_train.onnx` to match its HuggingFace LFS digest so fresh `squiz setup` installs verify cleanly.

## [0.4.6] - 2026-12-28

### Changed
- **Upgraded `scribbly-md` dependency (`v0.4.1` to `v0.5.0`):** Picks up CommonMark/GFM `<img title>` preservation, `memchr` fast paths, the tight-list event ordering fix, and removes unused app-specific parsing overhead from the Markdown normalization, TOC, plain-text, and RAG chunking pipeline.
- **Rebuilt Linux packages (`dist/`):** Refreshed `v0.4.6` `arm64` and `amd64` `.deb` and `.rpm` packages via `nfpm` with `/etc/squiz/config.toml` at mode `0644`.

## [0.4.5] - 2026-12-28

### Added
- **Expanded reproducible benchmark suite (`benchmarks/run_bench.py`):** Added native PDF table check, 5-page RGB scanned PDF (`--mode ocr`), A4 15-line scan, multipart `.eml` with CSV attachment, spec-valid OOXML/EPUB generators, 30-file mixed batch (`-j 4` + `--incremental`), `/usr/bin/time -v` MaxRSS and CPU time reporting, `--compare-markitdown`, and `--json-out`.

### Changed
- **Documentation reconciliation (`README.md`, `BENCHMARKS.md`, `INSTALL.md`, `TODO.md`):** Updated all docs to `v0.4.5` with fresh ARM Cortex-A76 numbers (`11.8 MiB` binary, `10.2 MiB` idle daemon RSS, `424 ms` warm PNG OCR, `9.3 ms` 30-file parallel batch, head-to-head cold-CLI comparison vs `MarkItDown 0.1.10`), documented the XY-Cut wide-gutter table trade-off (`--single-column`), and documented pinned `setup` versions plus `SQUIZ_QUANTIZED`.
- **Refreshed Linux packages (`dist/`):** Rebuilt `v0.4.5` `arm64` `.deb` and `.rpm` packages via `nfpm` with `/etc/squiz/config.toml` at mode `0644`.

## [0.4.4] - 2026-12-28

### Added
- **Pinned runtime & model SHA-256 verification (`src/cli/setup.rs`):** Pinned `PDFIUM_VERSION` to `chromium/8230` alongside `ORT_VERSION` (`1.31.1`), added compiled SHA-256 digests for `x86_64`/`aarch64` ONNX Runtime and PDFium archives plus `det.onnx`, `cls.onnx`, and English `rec.onnx` / `dict.txt`, and refused unpinned non-English model files unless `--allow-unverified` is passed.
- **Parallel batch conversion & unsupported-file skipping (`src/cli/convert.rs`):** Added a `std::thread::scope` worker pool (`-j/--jobs`, default `min(CPUs, 4)`) so Office/HTML/EML/ZIP conversions run concurrently while `OcrEngine`'s mutex bounds ONNX RAM. Unsupported extensions are skipped with a warning by default unless `--strict` is set.
- **MCP root confinement & protocol completeness (`src/mcp.rs`):** Added repeatable `--root <DIR>` canonicalized path confinement on `convert_file`, switched stdio handling to async Tokio `stdin`/`stdout`, initialized the SSRF-safe HTTP client lazily on first `convert_url`, and handled `notifications/initialized` and `ping`.
- **Integration & unit tests (`tests/integration.rs`, `src/cli/setup.rs`):** Added tests for SHA-256 mismatch and unpinned rejection, MCP `--root` confinement plus `ping`, and parallel batch `--incremental` conversion with unsupported-file skipping.

## [0.4.3] - 2026-12-28

### Added
- **End-to-end integration test suite (`tests/integration.rs`):** Exercises `/health`, `/formats`, `/convert` (multipart + JSON base64 across DOCX, ODT, ODP, PPTX, EPUB, multipart EML with CSV attachment, nested ZIP traversal sanitization), HTTP error contracts (`400`/`413`/`415`), `/convert-url` SSRF defenses, and `squiz mcp` stdio JSON-RPC round-trips.
- **Extra unit tests:** Added tests for pure-Rust bilinear warp rectification (`src/ocr_engine/warp.rs`) and CTC greedy repeat/blank collapsing (`src/ocr_engine/recognize.rs`).

### Changed
- **Modularized codebase:** Split `src/ocr_engine.rs` into `src/ocr_engine/{mod,geometry,warp,detect,recognize}.rs`, split `src/cli.rs` into `src/cli/{mod,convert,setup,selftest}.rs`, and extracted the HTTP router into `src/server.rs` (exported via `squiz::server::build_router`), leaving `src/main.rs` lean.

## [0.4.2] - 2026-12-28

### Added
- **Full RFC 5322/MIME email parsing (`mail-parser`, `src/office.rs`):** Replaces the naive line-splitting `.eml` parser with real `multipart/mixed` and `multipart/alternative` support, RFC 2047 encoded headers, quoted-printable and base64 decoding, calendar `.ics` invites, and bounded conversion of supported document/text/CSV/HTML attachments (up to 16 parts, 10 MiB each, zero base64 round-trip).
- **Hardened MIME & container sniffing (`gander-mime v0.4.0`, `src/pages.rs`):** Replaces the hand-rolled magic-byte ladder with `gander-mime`'s O(1) jump-table sniffer and bounded ZIP local-header peeker so extensionless `.docx`/`.xlsx`/`.pptx`/`.odt`/`.ods`/`.odp`/`.epub` uploads resolve accurately instead of defaulting to generic `.zip`.

## [0.4.1] - 2026-12-28

### Fixed
- **Compound hyphen preservation (`src/layout.rs`):** Fixed `join_paragraph_lines()` so kept prefixes like `open-` + `source` join cleanly as `open-source` instead of inserting a bogus space (`open- source`).
- **Packaged daemon config permissions (`packaging/nfpm.yaml`, `packaging/squiz.service`):** Changed `/etc/squiz/config.toml` from `0640` to `0644` so `DynamicUser=yes` can read the config file after `.deb`/`.rpm` install, and aligned optional `IPAddressDeny=` comments with `deploy/squiz.service`.
- **YAML frontmatter escaping (`src/lib.rs`):** Escaped backslashes, double quotes, newlines, and control characters in frontmatter scalars.
- **Bounds-checked env var parsing (`src/config.rs`):** Replaced unchecked `as u16`/`as u32` casts for `SQUIZ_PORT`, `SQUIZ_DPI`, and `SQUIZ_DET_LIMIT_SIDE` with `try_from` validation.
- **Archive heading sanitization & error visibility (`src/office.rs`):** Sanitized ZIP entry names against path traversal and heading injection, added `.odp` support inside ZIP archives, and replaced silent `.unwrap_or_default()` error swallowing with explicit inline skip comments.

### Changed
- **Reproducible pins & unwind safety (`Cargo.toml`):** Pinned `scribbly-md` to `v0.4.1` and `sqwsh` to `v0.9.0`, kept `lto = "fat"`, and removed `panic = "abort"` so `rlib` callers and Axum worker tasks isolate panics safely.

## [0.4.0] - 2026-12-26

### Added
- **Line-wrap de-hyphenation (`src/layout.rs`):** Joins broken words across wrapped PDF and OCR lines (`docu-` + `ment` -> `document`) while preserving real compound prefixes (`open-source`, `well-known`, `multi-`, etc.).
- **Cross-page running header & footer stripping (`src/layout.rs`, `src/pdf.rs`):** Automatically detects and removes repeating headers and page-number footers across multi-page PDFs (3+ pages, >= 60% frequency).
- **Hybrid object-level PDF OCR routing (`src/pdf.rs`):** In `auto` mode, inspects PDFium page objects and triggers OCR when a sparse-text page (< 200 chars) contains a large embedded raster image (>= 25% of page area).
- **Opt-in INT8 quantized model support (`scripts/quantize_models.py`, `SQUIZ_QUANTIZED=1`):** Loads `rec_int8.onnx` / `det_int8.onnx` when enabled (default `false` after ARM64 benchmarks proved FP32 is 18% to 25% faster and more accurate than dynamic INT8 on stock ARMv8.2-A CPUs).

## [0.3.2] - 2026-12-26

### Changed
- **Zero-Tokio sync CLI & lean 2-worker daemon (`src/main.rs`):** `squiz convert`, `init`, and `selftest` run synchronously with zero Tokio runtime overhead (~2x faster Office/HTML/CSV CLI latency at 3.0 to 3.4 ms; 10.0 ms digital PDFs), while `squiz serve` uses 2 Tokio worker threads, cutting idle daemon RSS to **12.1 MiB** (3 threads).
- **Shared ONNX global thread pool (`src/ocr_engine.rs`):** `det`, `rec`, and `cls` now share a single `GlobalThreadPoolOptions` pool with `spin_control(false)` and hardware `flush_to_zero()`, cutting warm daemon thread count from 13 to 8 and warm RSS from 117.2 MiB to **95.8 MiB**.
- **Wide-line GEMM batching & persistent `Resizer` (`src/ocr_engine.rs`):** Reused one `fast_image_resize::Resizer` + pixel scratch buffer across all crops and enabled 4-line batching for wide A4 lines (`<= 1600 px`, `1.25x` spread), cutting full-page 15-line A4 scan latency by **2.2x** (`12.8 s` -> `5.77 s`) and warm clean PNG OCR to **447 ms**.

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
