# Benchmarks

All measurements below were collected on a Raspberry Pi 5 (ARM Cortex-A76 `aarch64`, 4 cores, Linux 7.0) with `squiz v0.4.5` compiled via `cargo build --release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).

## Test Environment

| Component | Version / Spec |
| :--- | :--- |
| CPU | ARM Cortex-A76, 4 cores (`aarch64`) |
| OS | Linux 7.0 (`aarch64`), Python 3.14.4 |
| `squiz` binary | `v0.4.5`, 11.8 MiB stripped (`12,391,896` bytes) |
| ONNX Runtime | `1.31.1` (`libonnxruntime.so`, CPU EP, `arena_allocator = false`, `memory_pattern = false`, 4 intra-op threads) |
| OCR models | PP-OCRv4 detection (`det.onnx`) + PP-OCRv5 English recognition (`rec.onnx` + `dict.txt`, FP32 default) |
| PDF engine | PDFium (`chromium/8230`, `libpdfium.so`, dynamically loaded via `pdfium-render`) |
| Comparison target | `markitdown 0.1.10` (`[pdf,docx,pptx]`, `onnxruntime 1.32.0`, `pdfplumber 0.11.11`, `pypdfium2 5.16.1`) |

## Daemon Footprint and Warm OCR Latency

Measured against `squiz serve` bound to loopback with `/proc/$PID/status`:

| Workload | Metric | Measured Result |
| :--- | :--- | :--- |
| Binary size | Stripped release ELF (`aarch64`) | **11.8 MiB** (`12,391,896` bytes) |
| Daemon idle (`squiz serve`) | Resident RAM (`VmRSS` / `VmHWM`) before first OCR | **10.2 MiB** (`10,412 kB`, 3 threads) |
| First OCR request (cold models) | 800x200 PNG, 2 lines (`libonnxruntime.so` + model load + inference) | **752 ms** (99.27% avg confidence) |
| Warm OCR request (median) | 800x200 PNG, 2 lines (runs: 439, 419, 424 ms) | **424 ms** (99.27% avg confidence) |
| Warm tilted OCR request | 900x260 PNG rotated 6 degrees (3 lines, 4-point warp) | **904 to 1,117 ms** (99.67% avg confidence) |
| Daemon warm (after clean + skew) | `VmRSS` / peak `VmHWM` | **99.7 MiB** / **127.5 MiB** (8 threads) |
| Full-page A4 scan (warm, 240 words) | 1654x2339 PNG, 15 full-width lines | **11,127 ms** (98.74% avg confidence) |
| Daemon warm (after A4 scan) | `VmRSS` / peak `VmHWM` | **149.5 MiB** / **191.6 MiB** (8 threads) |

## Head-to-Head Cold CLI: `squiz v0.4.5` vs `MarkItDown 0.1.10`

Each tool ran as a fresh subprocess on the same synthetic files (5 runs per fixture, medians reported, CPU time and MaxRSS captured with `/usr/bin/time -v`). Because `/usr/bin/time -v` reports CPU time in `0.01 s` increments, sub-10 ms `squiz` runs appear as `0.0 ms`.

| Fixture | `squiz` Median | `squiz` MaxRSS | `MarkItDown` Median | `MarkItDown` CPU | `MarkItDown` MaxRSS | Speed / RAM Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `digital_single.pdf` | **10.5 ms** | **11.3 MiB** | 765.4 ms | 1,180.0 ms | 103.0 MiB | 72.9x faster, 9.1x less RAM |
| `digital_twocol.pdf` | **10.3 ms** | **11.3 MiB** | 775.3 ms | 1,190.0 ms | 103.2 MiB | 75.3x faster, 9.1x less RAM |
| `digital_table.pdf` | **10.5 ms** | **11.3 MiB** | 820.3 ms | 1,220.0 ms | 102.8 MiB | 78.1x faster, 9.1x less RAM |
| `sample.docx` | **4.2 ms** | **6.3 MiB** | 778.5 ms | 1,190.0 ms | 103.3 MiB | 185x faster, 16.4x less RAM |
| `sample.pptx` | **4.3 ms** | **6.2 MiB** | 767.2 ms | 1,180.0 ms | 104.1 MiB | 178x faster, 16.8x less RAM |
| `sample.epub` | **4.4 ms** | **6.8 MiB** | 804.9 ms | 1,170.0 ms | 103.3 MiB | 183x faster, 15.2x less RAM |
| `sample_multipart.eml` | **4.5 ms** | **6.3 MiB** | 763.5 ms | 1,180.0 ms | 103.4 MiB | 170x faster, 16.4x less RAM |
| `sample_200rows.csv` | **4.9 ms** | **6.1 MiB** | 1,455.8 ms | 1,570.0 ms | 103.0 MiB | 297x faster, 16.9x less RAM |
| `article.html` | **4.6 ms** | **6.7 MiB** | 943.7 ms | 1,290.0 ms | 103.3 MiB | 205x faster, 15.4x less RAM |

*(One honest trade-off: cold CLI benchmarks include Python interpreter and `magika`/`onnxruntime` import overhead on every MarkItDown invocation, so a long-lived Python worker avoids much of that startup tax. Even so, `squiz` avoids loading ONNX Runtime at all for digital documents and stays near 6 to 11 MiB per run instead of holding 103+ MiB.)*

Structural checks on `squiz v0.4.5`:
- `digital_twocol.pdf` (XY-Cut multi-column reading order): **Pass**
- `sample_multipart.eml` (HTML body + CSV attachment): **Pass**
- `digital_table.pdf` (3-column wide-gutter native table): splits into 3 vertical columns under default XY-Cut; **Pass** with `--single-column` (outputs aligned GFM table `| Region | Units | Revenue |`).

## OCR and Parallel Batch Suite (`benchmarks/run_bench.py`)

Cold CLI invocations on the Raspberry Pi 5 (3 runs per image fixture; 1 cold run for the 5-page RGB scanned PDF and 30-file batch passes):

| Fixture | Median ms | CPU ms | MaxRSS MiB | Token-F1 | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `clean_report.png` (900x260, 3 lines) | **1,220.3** | 3,160.0 | **98.3** | **1.000** | OK |
| `skewed_invoice.png` (6 deg tilt, 4-point warp) | **1,527.5** | 4,310.0 | **113.6** | **1.000** | OK |
| `a4_15lines.png` (1654x2339, 240 words) | **10,046.2** | 27,770.0 | **176.3** | **1.000** | OK |
| `scanned_5pages.pdf` (5x 1200x1600 RGB, `--mode ocr`) | **20,081.4** | 20,630.0 | **274.9** | **0.9524** | OK |
| `batch_30_j4_cold` (30 mixed Office/HTML/CSV/EML, `-j 4`) | **9.3** | 10.0 | **15.5** | - | OK |
| `batch_30_j4_cached` (SHA-256 `--incremental` re-run) | **6.4** | 0.0 | **13.9** | - | OK |

Note: `scanned_5pages.pdf` Token-F1 is `0.9524` because `squiz` emits `<!-- Page N -->` separators in Markdown, which count as extra tokens in the naive bag-of-words scorer.

## Why Memory Stays Bounded

`squiz` avoids the steady 400 to 900 MiB RAM footprint typical of Python FastAPI + PyMuPDF + RapidOCR + MarkItDown sidecars in three ways:

- **Lazy dynamic loading:** `libonnxruntime.so` and `libpdfium.so` load only when an image or PDF arrives, and the SSRF-safe TLS HTTP client initializes only on `convert-url`. Idle daemons sit at **10.2 MiB RSS** (3 threads).
- **No ONNX arena hoarding:** CPU sessions disable `arena_allocator` and `memory_pattern` and share one global thread pool with `spin_control(false)` and `flush_to_zero()`.
- **Idle session unloading:** After `idle_unload_secs` (default 600 seconds), ONNX sessions drop automatically so memory returns to the OS between bursts.

## FP32 vs. Dynamic INT8 Quantization (ARM64 Receipt)

We tested dynamically quantizing `rec.onnx` (`Conv` + `MatMul` + `Gemm`, `QUInt8` via `scripts/quantize_models.py`) on the Raspberry Pi 5 (ARM Cortex-A76, stock ONNX Runtime 1.31.1 CPU EP):

| Model | On-Disk Size | Warm Clean PNG | Warm 6-deg Skew PNG | Warm 15-Line A4 Scan | Peak RSS (`VmHWM`) |
| :--- | ---: | :--- | :--- | :--- | ---: |
| **FP32 `rec.onnx` (default)** | 7.47 MiB | **541 ms** (99.3% conf) | **1,214 ms** (99.7% conf) | **7,474 ms** (180/180 words, 98.8%) | **181.4 MiB** |
| Dynamic INT8 `rec_int8.onnx` | **1.98 MiB** | 641 ms (97.6% conf) | 1,506 ms (83.3% conf) | 9,364 ms (157/180 words, 96.4%) | 184.6 MiB |

Dynamic INT8 shrinks the model file by 3.77x (useful on storage-constrained devices or x86_64 AVX-512 VNNI / KleidiAI builds), but on stock ARM64 CPUs the runtime `DynamicQuantizeLinear` + `ConvInteger` overhead makes it 18% to 25% slower and hurts accuracy on tilted text. `squiz` therefore keeps FP32 as the default (`prefer_quantized = false`) and lets you opt in via `SQUIZ_QUANTIZED=1` if your CPU benefits.

## Reproduce Locally

```bash
cargo build --release
squiz setup --dir ~/.local/share/squiz

# 1. Run built-in fixtures (and any private files placed in gitignored local-tests/)
./target/release/squiz selftest

# 2. Run the synthetic suite (optionally compare against MarkItDown in a temp venv)
python3 benchmarks/run_bench.py --bin ./target/release/squiz \
  --lib-dir ~/.local/share/squiz/lib --models-dir ~/.local/share/squiz/models \
  --runs 5 --ocr-runs 3
```
