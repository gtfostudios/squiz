# Installing `squiz`

`squiz` compiles to a single native binary and dynamically loads ONNX Runtime (`libonnxruntime.so`) and PDFium (`libpdfium.so`) at runtime when you process images or PDFs. Office, HTML, CSV, RTF, and plain-text conversions work with zero shared libraries installed.

## 1. Prerequisites

- Rust 1.82 or newer (`cargo`, `rustc`)
- Linux (`x86_64` or `aarch64`) or Windows (`x86_64`) for automated `squiz setup` downloads of ONNX Runtime and PDFium

## 2. Build from Source

```bash
git clone https://github.com/gtfostudios/squiz.git
cd squiz
cargo build --release
# Optional GPU execution providers:
#   Linux CUDA/OpenVINO : cargo build --release --features gpu
#   Windows DirectML    : cargo build --release --features directml
```

The release binary is written to `target/release/squiz`.

To install it system-wide:

```bash
sudo install -m 0755 target/release/squiz /usr/local/bin/squiz
```

## 3. Download Runtime Libraries and OCR Models

Runtime shared libraries (`libonnxruntime.so`, `libpdfium.so`, about 33 MiB) and PP-OCRv4/v5 English ONNX weights (about 13 MiB) are intentionally excluded from Git.

For a per-user install (no root required):

```bash
# Preview URLs and destination paths first
squiz setup --dir ~/.local/share/squiz --dry-run

# Download and verify pinned ONNX Runtime (1.31.1), PDFium (chromium/8230), and PP-OCRv4/v5 models
squiz setup --dir ~/.local/share/squiz

# Or install the unified 50-language PP-OCRv6 Small pack
squiz setup --dir ~/.local/share/squiz --lang v6
```

All built-in downloads (`libonnxruntime.so` / `onnxruntime.dll`, `libpdfium.so` / `pdfium.dll`, and every language pack: `en`, `latin`, `cjk`, `cyrillic`, `arabic`, `v6`) are verified against compiled SHA-256 digests before extraction.

When `/opt/squiz` does not exist, `squiz` automatically checks `~/.local/share/squiz/{lib,models}` (or `$XDG_DATA_HOME/squiz`).

For a system-wide daemon install:

```bash
sudo squiz setup --dir /opt/squiz
```

## 4. Configuration

Generate a commented config file:

```bash
squiz init --output squiz.toml
```

Configuration precedence (highest wins):
1. CLI flags (`--host`, `--port`, `--lib-dir`, `--models-dir`)
2. `SQUIZ_*` environment variables (legacy `OCR_*` variables are also accepted as a fallback)
3. TOML config file (`--config`, `./squiz.toml`, or `/etc/squiz/config.toml`)
4. Built-in defaults (`127.0.0.1:8083`, `/opt/squiz/{lib,models}` with `~/.local/share/squiz` fallback)

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SQUIZ_HOST` | `127.0.0.1` | HTTP bind host |
| `SQUIZ_PORT` | `8083` | HTTP bind port |
| `SQUIZ_LIB_DIR` | `/opt/squiz/lib` | Directory containing `libonnxruntime.so` and `libpdfium.so` |
| `SQUIZ_MODELS_DIR` | `/opt/squiz/models` | Directory containing `det.onnx`, `rec.onnx`, `dict.txt`, optional `cls.onnx` |
| `SQUIZ_MAX_FILE_BYTES` | `26214400` | Maximum accepted input size in bytes (25 MiB) |
| `SQUIZ_MAX_PDF_PAGES` | `120` | Maximum PDF pages processed per request |
| `SQUIZ_MAX_CONCURRENT` | `2` | Maximum concurrent conversion jobs |
| `SQUIZ_THREADS` | `min(CPUs, 8)` | ONNX Runtime intra-op CPU threads (also falls back to `OMP_NUM_THREADS`) |
| `SQUIZ_DPI` | `220` | Rasterization DPI for scanned PDF pages (72 to 600) |
| `SQUIZ_DET_LIMIT_SIDE` | `960` | Longest side limit in px for text detection (320 to 2560) |
| `SQUIZ_USE_ANGLE_CLS` | `false` | Enable optional 180-degree textline orientation classifier (`cls.onnx`) |
| `SQUIZ_QUANTIZED` | `false` | Opt in to dynamic INT8 `rec_int8.onnx` / `det_int8.onnx` models when present (FP32 stays default on ARM64) |
| `SQUIZ_IDLE_UNLOAD_SECS` | `600` | Idle seconds before unloading ONNX sessions from RAM (`0` disables unloading) |

## 5. Systemd Daemon Setup

A hardened `DynamicUser=yes` unit is included at [`deploy/squiz.service`](deploy/squiz.service):

```bash
sudo install -m 0755 target/release/squiz /usr/local/bin/squiz
sudo squiz setup --dir /opt/squiz
sudo install -D -m 0644 config/squiz.example.toml /etc/squiz/config.toml
sudo install -m 0644 deploy/squiz.service /etc/systemd/system/squiz.service
sudo systemctl daemon-reload
sudo systemctl enable --now squiz.service
squiz status
```

## 6. Uninstall / Rollback

```bash
sudo systemctl disable --now squiz.service
sudo rm -f /etc/systemd/system/squiz.service /usr/local/bin/squiz
sudo rm -rf /etc/squiz /opt/squiz
sudo systemctl daemon-reload
```
