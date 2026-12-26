# Roadmap & TODO

`squiz` is pre-1.0 (`v0.3.0`). Core PDF (single/multi-column + native GFM tables), rotated-quad image OCR, Office/Email/Archive, HTML, batch CLI, loopback HTTP daemon, and stdio MCP workflows are working and tested.

## Planned

- **Optional GPU execution providers:** Compile-time feature flags for CUDA / CoreML / DirectML via `ort` for desktop workstations.
- **macOS and Windows `setup` targets:** Automated `libonnxruntime` and `pdfium` archive URLs for `macos-aarch64`, `macos-x86_64`, and `windows-x64`.
- **SHA-256 verification in `squiz setup`:** Pin checksums for ONNX Runtime releases and model weights.
- **PP-OCRv6 unified multilingual pack:** Add `--lang v6` once stable ONNX mirrors settle.
- **Richer email & ODF fidelity:** Multipart MIME attachment extraction (`.eml` -> nested PDF/DOCX conversion) and ODT table rendering.

## Intentionally Out of Scope

- **Cloud OCR fallbacks:** `squiz` is strictly local. Documents never leave your machine unless you explicitly pass a remote URL to `/convert-url`.
- **Built-in user authentication / multi-tenancy:** Keep the HTTP daemon simple on loopback (`127.0.0.1`) and delegate TLS/auth to a reverse proxy when needed.
- **Lossy document editing or PDF generation:** `squiz` is a read-only extraction and conversion engine (input document to clean Markdown, plain text, TOC, and RAG chunks).
