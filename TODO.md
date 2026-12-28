# Roadmap & TODO

`squiz` is pre-1.0 (`v0.4.5`). Core PDF (single/multi-column + native GFM tables), rotated-quad image OCR, Office/Email/Archive, HTML, parallel batch CLI, pinned setup downloads, loopback HTTP daemon, and confined async stdio MCP workflows are working and tested.

## Planned

- **Table-first layout guard before XY-Cut:** Detect multi-column aligned PDF tables before splitting vertical whitespace gutters so wide-gutter tables emit GFM without needing `--single-column`.
- **Optional GPU execution providers:** Compile-time feature flags for CUDA / CoreML / DirectML via `ort` for desktop workstations.
- **macOS and Windows `setup` targets:** Automated `libonnxruntime` and `pdfium` archive URLs for `macos-aarch64`, `macos-x86_64`, and `windows-x64`.
- **SHA-256 digests for non-English language packs:** Pin checksums for `latin`, `cjk`, `cyrillic`, and `arabic` model files so `--allow-unverified` is no longer needed for them.
- **PP-OCRv6 unified multilingual pack:** Add `--lang v6` once stable ONNX mirrors settle.
- **Richer ODF fidelity:** ODT table rendering.

## Intentionally Out of Scope

- **Cloud OCR fallbacks:** `squiz` is strictly local. Documents never leave your machine unless you explicitly pass a remote URL to `/convert-url`.
- **Built-in user authentication / multi-tenancy:** Keep the HTTP daemon simple on loopback (`127.0.0.1`) and delegate TLS/auth to a reverse proxy when needed.
- **Lossy document editing or PDF generation:** `squiz` is a read-only extraction and conversion engine (input document to clean Markdown, plain text, TOC, and RAG chunks).
