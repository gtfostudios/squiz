# Roadmap & TODO

`squiz` is pre-1.0 (`v0.4.7+`). Core PDF (single/multi-column + table-first GFM recovery), rotated-quad image OCR (PP-OCRv4/v5 and unified 50-language PP-OCRv6), Office/ODF tables/Email/Archive, HTML, parallel batch CLI, SHA-256 pinned Linux and Windows `setup` downloads, optional CUDA/OpenVINO/XNNPACK/DirectML execution providers, loopback HTTP daemon, and confined async stdio MCP workflows are working and tested.

## Planned

- **macOS CoreML execution provider:** Compile-time feature flag for CoreML via `ort` on Apple Silicon and Intel Macs.
- **macOS `setup` targets:** Automated `libonnxruntime` and `pdfium` archive URLs and SHA-256 digests for `macos-aarch64` and `macos-x86_64`.

## Intentionally Out of Scope

- **Cloud OCR fallbacks:** `squiz` is strictly local. Documents never leave your machine unless you explicitly pass a remote URL to `/convert-url`.
- **Built-in user authentication / multi-tenancy:** Keep the HTTP daemon simple on loopback (`127.0.0.1`) and delegate TLS/auth to a reverse proxy when needed.
- **Lossy document editing or PDF generation:** `squiz` is a read-only extraction and conversion engine (input document to clean Markdown, plain text, TOC, and RAG chunks).
