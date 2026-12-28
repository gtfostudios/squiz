# Security Policy

## Threat Model

`squiz` processes untrusted documents (PDFs, images, OOXML archives, HTML, and remote URLs) on local hosts and small servers. The security design focuses on six boundaries:

1. **Loopback-only HTTP by default:** `squiz serve` binds to `127.0.0.1:8083`. It does not implement user authentication; if you expose it beyond loopback, put an authenticated reverse proxy in front of it.
2. **SSRF defense on `POST /convert-url`:**
   - Only `http://` and `https://` schemes are allowed.
   - `localhost`, `localhost.localdomain`, `*.local`, and `*.lan` hostnames are rejected.
   - Every resolved IP address is validated inside a custom `reqwest::dns::Resolve` hook at connect time (eliminating DNS-rebinding TOCTOU).
   - Private and bogon ranges are blocked: RFC 1918, loopback (`127.0.0.0/8`, `::1`), link-local (`169.254.0.0/16`, `fe80::/10`), CGNAT (`100.64.0.0/10`), `0.0.0.0/8`, documentation/benchmark ranges (`192.0.2.0/24`, `198.18.0.0/15`, `2001:db8::/32`), multicast, reserved (`240.0.0.0/4`), IPv6 ULA (`fc00::/7`), and IPv4-mapped IPv6 equivalents (`::ffff:127.0.0.1`, `::ffff:192.168.0.0/16`).
   - Redirects are handled manually with a 5-hop cap, re-validating every redirect target.
   - Responses are streamed with a hard `max_file_bytes` ceiling.
3. **ZIP-bomb and archive hardening:** DOCX, PPTX, and EPUB inputs are unpacked in memory through [`sqwsh`](https://github.com/gtfostudios/sqwsh)'s bounded ZIP reader (`ZipMemLimits`), capping uncompressed entry size and total extracted bytes before XML parsing.
4. **Resource and memory bounds:**
   - Upload size is capped at both the HTTP body layer and parser layer (`max_file_bytes`, default 25 MiB).
   - PDF processing is capped by `max_pdf_pages` (default 120) and multi-frame GIFs are capped at 30 frames.
   - Images wider or taller than 3200 px are resized before OCR inference.
   - Concurrent conversion jobs are bounded by a Tokio semaphore (`max_concurrent`, default 2).
   - The included [`deploy/squiz.service`](deploy/squiz.service) runs with `DynamicUser=yes`, `ProtectSystem=strict`, `ProtectHome=true`, `PrivateDevices=true`, `NoNewPrivileges=true`, `MemoryMax=768M`, and `SystemCallFilter=@system-service`.
5. **SHA-256 verification in `squiz setup`:**
   - `ORT_VERSION` (`1.31.1`) and `PDFIUM_VERSION` (`chromium/8230`) release URLs are pinned rather than floating on `latest`.
   - Downloaded `libonnxruntime.so`, `libpdfium.so`, `det.onnx`, `cls.onnx`, and English `rec.onnx` / `dict.txt` archives are verified against compiled SHA-256 digests before extraction or disk write.
   - Checksum mismatches always fail. Unpinned non-English `rec.onnx` / `dict.txt` packs are refused unless you explicitly pass `--allow-unverified`.
6. **Optional root confinement in `squiz mcp`:**
   - Pass one or more `--root <DIR>` flags to restrict `convert_file` to canonicalized paths inside those directories (rejecting `../` traversal and symlink escapes outside the allowed roots).
   - The MCP server also initializes its outbound SSRF-safe HTTP client lazily, so local-only agent sessions never touch network TLS roots unless `convert_url` is called.

## External Native Libraries

PDF rendering (`libpdfium.so`) and neural inference (`libonnxruntime.so`) run in-process via dynamic FFI (`pdfium-render` and `ort`). Because PDFium and ONNX Runtime are C/C++ libraries, keep them updated by re-running `squiz setup --force` periodically, and run the daemon under the hardened systemd unit (or a container) when processing untrusted files.

## Reporting a Vulnerability

Please report security issues privately using GitHub Security Advisories on [gtfostudios/squiz](https://github.com/gtfostudios/squiz/security/advisories/new) instead of opening a public issue. Include a minimal reproduction file or request payload and your `squiz --version` output.
