# Roadmap & TODO

`squiz` is pre-1.0 (`v0.2.0`). Core PDF, image OCR, Office, HTML, CLI, and loopback HTTP daemon workflows are working and tested.

## Planned

- **Non-English recognition packs:** Optional `squiz setup --lang <code|latin|cjk>` to fetch additional PP-OCRv5 language recognition models and dictionaries.
- **Rotated / skewed text boxes:** Perspective four-point warp (`minAreaRect`) for angled receipts and phone photos in addition to axis-aligned crops.
- **PDF table geometry recovery:** Detect multi-column ruled tables in native PDFs and emit GFM Markdown tables directly.
- **Optional GPU execution providers:** Compile-time feature flags for CUDA / CoreML / DirectML via `ort` for desktop workstations.
- **macOS and Windows `setup` targets:** Automated `libonnxruntime` and `pdfium` archive URLs for `macos-aarch64`, `macos-x86_64`, and `windows-x64`.
- **SHA-256 verification in `squiz setup`:** Pin checksums for ONNX Runtime releases and model weights.

## Intentionally Out of Scope

- **Cloud OCR fallbacks:** `squiz` is strictly local. Documents never leave your machine unless you explicitly pass a remote URL to `/convert-url`.
- **Built-in user authentication / multi-tenancy:** Keep the HTTP daemon simple on loopback (`127.0.0.1`) and delegate TLS/auth to a reverse proxy when needed.
- **Lossy document editing or PDF generation:** `squiz` is a read-only extraction and conversion engine (input document to clean Markdown, plain text, TOC, and RAG chunks).
