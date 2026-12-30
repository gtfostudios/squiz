# Benchmarks

All measurements below were collected with `squiz v0.4.7` compiled via `cargo build --profile release-dist` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = true`). We test on two machines: a **Raspberry Pi 5** (ARM Cortex-A76 `aarch64`, 4 cores, Linux 7.0) and an **x86_64 Linux workstation** (Intel Core i9-14900K, AVX-VNNI, 8 default ONNX intra-op threads).

## Test Environments

| Component | Raspberry Pi 5 (`aarch64`) | x86_64 Workstation (`x86_64`) |
| :--- | :--- | :--- |
| CPU | ARM Cortex-A76, 4 cores (`aarch64-neon-dotprod`) | Intel Core i9-14900K, 32 logical cores (`x86_64-avx-vnni`) |
| OS | Linux 7.0 (`aarch64`), Python 3.14.4 | Linux (`x86_64`), Python 3.14 |
| `squiz` binary (`v0.4.7`) | **10.8 MiB** stripped (`11,343,424` bytes) | **12.9 MiB** stripped (`13,559,768` bytes) |
| ONNX Runtime | `1.31.1` (`libonnxruntime.so`, CPU EP, 4 threads) | `1.31.1` (`libonnxruntime.so`, CPU EP, 8 default threads) |
| OCR models | PP-OCRv4 detection (`det.onnx`) + PP-OCRv5 English recognition (`rec.onnx` + `dict.txt`, FP32) | Same |
| PDF engine | PDFium (`chromium/8230`, `libpdfium.so`, direct BGR rasterization) | Same |
| Kernel sandbox | Linux Landlock ABI v7 + W^X seccomp (`SQUIZ_SANDBOX=auto`) | Same |

---

## Raspberry Pi 5 (`aarch64`): Daemon Footprint and Warm OCR Latency

Measured on a Raspberry Pi 5 against `squiz serve` bound to loopback with `SQUIZ_SANDBOX=auto` and `/proc/$PID/status` (`/health` reports `aarch64 (aarch64-neon-dotprod, 16B SIMD, 4 logical cores) | EP: CPU`):

| Workload | Metric | `squiz v0.4.7` (Raspberry Pi 5) |
| :--- | :--- | :--- |
| Binary size | Stripped `release-dist` ELF (`aarch64`) | **10.8 MiB** (`11,343,424` bytes) |
| Daemon idle (`squiz serve`) | Resident RAM (`VmRSS` / `VmHWM`) before first OCR | **10.6 MiB** (`10,904 kB`, 3 threads) |
| First OCR request (cold models) | 800x200 PNG, 2 lines (`dlopen` + model load + inference) | **836.0 ms** (99.82% avg confidence) |
| Warm OCR request (median of 3) | 800x200 PNG, 2 lines (runs: 520.8, 534.8, 515.0 ms) | **520.8 ms** (99.82% avg confidence) |
| Warm tilted OCR request (median of 3) | 900x260 PNG rotated 6 degrees (fused 4-point warp) | **1,077.3 ms** (99.64% avg confidence) |
| Daemon warm (after clean + skew) | `VmRSS` / peak `VmHWM` | **80.2 MiB** / **122.4 MiB** (8 threads) |
| Full-page A4 scan (warm, 240 words) | 1654x2339 PNG, 15 full-width lines | **10,332.8 ms** (98.74% avg confidence) |
| Daemon warm (after A4 scan) | `VmRSS` / peak `VmHWM` | **142.5 MiB** / **199.1 MiB** (8 threads) |

## Raspberry Pi 5 (`aarch64`): Cold CLI and Parallel Batch Suite

Measured on the Raspberry Pi 5 via `benchmarks/run_bench.py` (5 runs per fast fixture, 3 runs per OCR fixture, `/usr/bin/time -v` MaxRSS and CPU time):

| Fixture | Median ms | CPU ms | MaxRSS MiB | Token-F1 | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `digital_single.pdf` | **20.2** | 10.0 | **11.1** | - | OK |
| `digital_twocol.pdf` | **21.9** | 10.0 | **11.2** | - | OK |
| `digital_table.pdf` | **21.1** | 10.0 | **11.2** | - | OK |
| `sample.docx` | **6.0** | 0.0 | **6.3** | - | OK |
| `sample.pptx` | **4.7** | 0.0 | **6.1** | - | OK |
| `sample.epub` | **4.3** | 0.0 | **6.8** | - | OK |
| `sample_multipart.eml` | **4.2** | 0.0 | **6.3** | - | OK |
| `sample_200rows.csv` | **4.7** | 0.0 | **5.9** | - | OK |
| `article.html` | **4.4** | 0.0 | **6.6** | - | OK |
| `clean_report.png` (900x260, 3 lines) | **1,306.5** | 3,360.0 | **97.6** | **1.000** | OK |
| `skewed_invoice.png` (6 deg tilt, fused 4-pt warp) | **1,788.3** | 4,590.0 | **114.0** | **1.000** | OK |
| `a4_15lines.png` (1654x2339, 240 words) | **12,174.1** | 36,290.0 | **173.1** | **1.000** | OK |
| `scanned_5pages.pdf` (5x 1200x1600 RGB, `--mode ocr`) | **10,588.8** | 32,540.0 | **260.6** | **0.952** | OK |
| `batch_30_j4_cold` (30 mixed Office/HTML/CSV/EML, `-j 4`) | **8.7** | 10.0 | **15.5** | - | OK |
| `batch_30_j4_cached` (SHA-256 ASM `--incremental` re-run) | **6.1** | 0.0 | **14.0** | - | OK |

Compared to `v0.4.5` on the same Raspberry Pi 5, `v0.4.7` cuts the 5-page scanned RGB PDF nearly in half (`20,081 ms` down to **`10,589 ms`**, `-14.3 MiB` peak RSS) through direct BGR PDFium rasterization, NEON `vld3q_u8` RGB-to-BGR NCHW packing, fused Q16.16 perspective crop/resize/rotate, and zero-copy ONNX tensor scratch buffers. The stripped `aarch64` binary also drops by 1.0 MiB (`11.8 MiB` down to `10.8 MiB`), and warm daemon RSS after clean plus skewed OCR drops from `99.7 MiB` to `80.2 MiB`.

*(One honest trade-off: single-image OCR latency on a 4-core ARM Cortex-A76 is still dominated by ONNX Runtime's FP32 convolution kernels rather than Rust pre/post-processing, so small single-image timings move modestly compared to multi-page scanned PDFs where PDFium and buffer churn were a large share of total time.)*

Note: `scanned_5pages.pdf` Token-F1 is `0.9524` because `squiz` emits `<!-- Page N -->` separators in Markdown, which count as extra tokens in the naive bag-of-words scorer.

---

## x86_64 Workstation (`Intel Core i9-14900K`, AVX-VNNI)

Measured with `squiz v0.4.7` (`12.9 MiB` stripped `release-dist` ELF, default 8 ONNX intra-op threads, `SQUIZ_SANDBOX=auto`). `/health` reports `x86_64 (x86_64-avx-vnni, 32B SIMD, 32 logical cores) | EP: CPU`.

### Warm Daemon (`squiz serve`)

| Workload | Metric | Measured (`v0.4.7`, 8T default) |
| :--- | :--- | :--- |
| Daemon idle (`squiz serve`) | Resident RAM (`VmRSS` / `VmHWM`) | **7.9 MiB** (`8,088 kB`, 3 threads) |
| First OCR request (cold models) | 800x200 PNG, 2 lines | **196.4 ms** (99.82% avg confidence) |
| Warm OCR request (median of 3) | 800x200 PNG, 2 lines (runs: 60.5, 53.9, 54.7 ms) | **54.7 ms** (99.82% avg confidence) |
| Warm tilted OCR request (median of 3) | 900x260 PNG rotated 6 degrees (fused 4-pt warp) | **85.1 ms** (99.64% avg confidence) |
| Daemon warm (after clean + skew) | `VmRSS` / peak `VmHWM` | **109.9 MiB** / **129.5 MiB** (12 threads) |
| Full-page A4 scan (warm, 240 words) | 1654x2339 PNG, 15 full-width lines | **571.8 ms** (98.74% avg confidence) |
| Daemon warm (after A4 scan) | `VmRSS` / peak `VmHWM` | **141.0 MiB** / **199.0 MiB** (12 threads) |

### Cold CLI and Parallel Batch Suite (`x86_64`)

| Fixture | Median ms | CPU ms | MaxRSS MiB | Token-F1 | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `digital_single.pdf` | **4.0** | 0.0 | **10.2** | - | OK |
| `digital_twocol.pdf` | **3.5** | 0.0 | **10.2** | - | OK |
| `digital_table.pdf` | **3.5** | 0.0 | **10.1** | - | OK |
| `sample.docx` | **1.5** | 0.0 | **7.2** | - | OK |
| `sample.pptx` | **1.4** | 0.0 | **7.0** | - | OK |
| `sample.epub` | **1.5** | 0.0 | **7.7** | - | OK |
| `sample_multipart.eml` | **1.4** | 0.0 | **7.2** | - | OK |
| `sample_200rows.csv` | **1.5** | 0.0 | **6.7** | - | OK |
| `article.html` | **1.5** | 0.0 | **7.3** | - | OK |
| `clean_report.png` (900x260, 3 lines) | **225.2** | 360.0 | **104.0** | **1.000** | OK |
| `skewed_invoice.png` (6 deg tilt, fused 4-pt warp) | **248.1** | 440.0 | **122.0** | **1.000** | OK |
| `a4_15lines.png` (1654x2339, 240 words) | **627.4** | 2,290.0 | **212.8** | **1.000** | OK |
| `scanned_5pages.pdf` (5x 1200x1600 RGB, `--mode ocr`) | **898.8** | 2,800.0 | **287.8** | **0.952** | OK |
| `batch_30_j4_cold` (30 mixed Office/HTML/CSV/EML, `-j 4`) | **2.9** | 0.0 | **8.0** | - | OK |
| `batch_30_j4_cached` (SHA-256 ASM `--incremental` re-run) | **1.9** | 0.0 | **6.2** | - | OK |

### Why Default `ocr.threads` Caps at 8

On high-core-count hybrid x86_64 CPUs, handing ONNX Runtime all 32 logical threads actually hurts PP-OCR latency due to intra-op barrier synchronization across P-cores, E-cores, and SMT threads. Sweeping `SQUIZ_THREADS` on the Intel Core i9-14900K (warm daemon, CPU EP) confirmed the sweet spot:

| `SQUIZ_THREADS` | Warm Clean PNG | Warm A4 Scan | Daemon Threads |
| :--- | ---: | ---: | ---: |
| `4` | **46.8 ms** | 722.0 ms | 8 |
| **`8` (default cap)** | **56.3 ms** | **637.6 ms** | 12 |
| `12` | 74.5 ms | 617.5 ms | 16 |
| `16` | 83.0 ms | 620.2 ms | 20 |
| `32` (uncapped) | 121.7 ms | 823.0 ms | 36 |

`squiz v0.4.7` therefore defaults to `min(host CPUs, 8)` (unchanged on 4-core and 8-core systems, 1.3x to 2.2x faster on 16 to 32+ logical-core workstations), while explicit `ocr.threads` or `SQUIZ_THREADS` still overrides to any value.

*(One honest trade-off: the stock Linux `x64` archive downloaded by `squiz setup` ships ONNX Runtime's CPU execution provider only. Using `execution_provider = "cuda"` or `"openvino"` requires building with `--features gpu` and pointing `paths.lib_dir` at a GPU-enabled `libonnxruntime.so`.)*

---

## Head-to-Head Cold CLI: `squiz` vs `MarkItDown 0.1.10` (Raspberry Pi 5)

Recorded on the Raspberry Pi 5 (ARM Cortex-A76, 4 cores, Linux 7.0) with each tool run as a fresh subprocess on the same synthetic files (5 runs per fixture, medians reported, CPU time and MaxRSS captured with `/usr/bin/time -v`). Because `/usr/bin/time -v` reports CPU time in `0.01 s` increments, sub-10 ms `squiz` runs appear as `0.0 ms`.

| Fixture | `squiz v0.4.7` Median | `squiz` MaxRSS | `MarkItDown 0.1.10` Median | `MarkItDown` CPU | `MarkItDown` MaxRSS | Speed / RAM Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `digital_single.pdf` | **20.2 ms** | **11.1 MiB** | 765.4 ms | 1,180.0 ms | 103.0 MiB | 37.9x faster, 9.3x less RAM |
| `digital_twocol.pdf` | **21.9 ms** | **11.2 MiB** | 775.3 ms | 1,190.0 ms | 103.2 MiB | 35.4x faster, 9.2x less RAM |
| `digital_table.pdf` | **21.1 ms** | **11.2 MiB** | 820.3 ms | 1,220.0 ms | 102.8 MiB | 38.9x faster, 9.2x less RAM |
| `sample.docx` | **6.0 ms** | **6.3 MiB** | 778.5 ms | 1,190.0 ms | 103.3 MiB | 130x faster, 16.4x less RAM |
| `sample.pptx` | **4.7 ms** | **6.1 MiB** | 767.2 ms | 1,180.0 ms | 104.1 MiB | 163x faster, 17.1x less RAM |
| `sample.epub` | **4.3 ms** | **6.8 MiB** | 804.9 ms | 1,170.0 ms | 103.3 MiB | 187x faster, 15.2x less RAM |
| `sample_multipart.eml` | **4.2 ms** | **6.3 MiB** | 763.5 ms | 1,180.0 ms | 103.4 MiB | 182x faster, 16.4x less RAM |
| `sample_200rows.csv` | **4.7 ms** | **5.9 MiB** | 1,455.8 ms | 1,570.0 ms | 103.0 MiB | 310x faster, 17.5x less RAM |
| `article.html` | **4.4 ms** | **6.6 MiB** | 943.7 ms | 1,290.0 ms | 103.3 MiB | 214x faster, 15.7x less RAM |

*(One honest trade-off: cold CLI benchmarks include Python interpreter and `magika`/`onnxruntime` import overhead on every MarkItDown invocation, so a long-lived Python worker avoids much of that startup tax. Even so, `squiz` avoids loading ONNX Runtime at all for digital documents and stays near 6 to 11 MiB per run instead of holding 103+ MiB.)*

Structural checks on `squiz v0.4.7` (both Raspberry Pi 5 and `x86_64`):
- `digital_twocol.pdf` (XY-Cut multi-column reading order): **Pass**
- `sample_multipart.eml` (HTML body + CSV attachment): **Pass**
- `digital_table.pdf` (3-column wide-gutter native table): splits into 3 vertical columns under default XY-Cut; **Pass** with `--single-column` (outputs aligned GFM table `| Region | Units | Revenue |`).

---

## Why Memory Stays Bounded

`squiz` avoids the steady 400 to 900 MiB RAM footprint typical of Python FastAPI + PyMuPDF + RapidOCR + MarkItDown sidecars in four ways:

- **Lazy dynamic loading:** `libonnxruntime.so` and `libpdfium.so` load only when an image or PDF arrives, and the SSRF-safe TLS HTTP client initializes only on `convert-url`. Idle daemons sit at **10.6 MiB RSS** on Raspberry Pi 5 and **7.9 MiB RSS** on `x86_64` (3 threads).
- **No ONNX arena hoarding:** CPU sessions disable `arena_allocator` and `memory_pattern` and share one global thread pool with `spin_control(false)` and `flush_to_zero()`.
- **Zero-copy tensor scratch and direct BGR PDFium:** Detection and recognition reuse one persistent `Vec<f32>` tensor buffer via `TensorRef::from_array_view`, and PDFium renders straight into BGR24 without intermediate BGRA/RGBA frame copies.
- **Idle session unloading:** After `idle_unload_secs` (default 600 seconds), ONNX sessions drop automatically so memory returns to the OS between bursts.

## FP32 vs. Dynamic INT8 Quantization (Raspberry Pi 5 Receipt)

We tested dynamically quantizing `rec.onnx` (`Conv` + `MatMul` + `Gemm`, `QUInt8` via `scripts/quantize_models.py`) on the Raspberry Pi 5 (ARM Cortex-A76, stock ONNX Runtime 1.31.1 CPU EP):

| Model | On-Disk Size | Warm Clean PNG | Warm 6-deg Skew PNG | Warm 15-Line A4 Scan | Peak RSS (`VmHWM`) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **FP32 `rec.onnx` (default)** | 7.47 MiB | **541 ms** (99.3% conf) | **1,214 ms** (99.7% conf) | **7,474 ms** (180/180 words, 98.8%) | **181.4 MiB** |
| Dynamic INT8 `rec_int8.onnx` | **1.98 MiB** | 641 ms (97.6% conf) | 1,506 ms (83.3% conf) | 9,364 ms (157/180 words, 96.4%) | 184.6 MiB |

Dynamic INT8 shrinks the model file by 3.77x (useful on storage-constrained devices or x86_64 AVX-VNNI / AVX-512 builds), but on stock ARM64 CPUs the runtime `DynamicQuantizeLinear` + `ConvInteger` overhead makes it 18% to 25% slower and hurts accuracy on tilted text. `squiz` therefore keeps FP32 as the default (`quantized = "off"`) and supports `quantized = "auto"` (enables INT8 only when AVX-VNNI or AVX-512 is detected) or `SQUIZ_QUANTIZED=1`.

## Reproduce Locally

```bash
cargo build --profile release-dist
./target/release-dist/squiz setup --dir ~/.local/share/squiz

# 1. Run built-in fixtures (and any private files placed in gitignored local-tests/)
./target/release-dist/squiz selftest --lib-dir ~/.local/share/squiz/lib --models-dir ~/.local/share/squiz/models

# 2. Run the synthetic suite (optionally compare against MarkItDown in a temp venv)
python3 benchmarks/run_bench.py --bin ./target/release-dist/squiz \
  --lib-dir ~/.local/share/squiz/lib --models-dir ~/.local/share/squiz/models \
  --runs 5 --ocr-runs 3
```
