# Benchmarks

All measurements below were collected on a Raspberry Pi 5 (ARM Cortex-A76 `aarch64`, 4 cores, Linux 7.0) with `squiz v0.3.2` compiled via `cargo build --release` (`opt-level = 3`, `lto = "thin"`, `strip = "symbols"`).

## Test Environment

| Component | Version / Spec |
| :--- | :--- |
| CPU | ARM Cortex-A76, 4 cores (`aarch64`) |
| OS | Linux 7.0 (`aarch64`) |
| `squiz` binary | `v0.2.0`, 10.6 MiB stripped (`11,148,128` bytes) |
| ONNX Runtime | `libonnxruntime.so` (CPU EP, `arena_allocator = false`, `memory_pattern = false`, 4 intra-op threads) |
| OCR models | PP-OCRv4 detection (`det.onnx`) + PP-OCRv5 English recognition (`rec.onnx` + `dict.txt`) |
| PDF engine | PDFium (`libpdfium.so`, dynamically loaded via `pdfium-render`) |

## Measured Footprint and Latency

| Workload | Metric | Measured Result |
| :--- | :--- | :--- |
| Binary size | Stripped release ELF (`aarch64`) | **10.6 MiB** (`11,148,128` bytes) |
| Daemon idle (`squiz serve`) | Resident RAM (`VmRSS`) before first OCR | **12.1 MiB** (`12,356 kB`, 3 threads) |
| Daemon warm (after clean + skewed OCR runs) | Resident RAM (`VmRSS`) / Peak (`VmHWM`) | **95.8 MiB** / **125.7 MiB** (8 threads) |
| First OCR request (cold models) | 800x200 PNG, 2 lines of text (`libonnxruntime.so` + model load + inference) | **808 ms** (99.3% avg confidence) |
| Warm OCR request (median) | 800x200 PNG, 2 lines of text (runs: 447, 455 ms) | **447 ms** (99.3% avg confidence) |
| Warm tilted OCR request | 900x260 PNG rotated 6 degrees (3 lines, 4-point warp) | **953 ms** (99.7% avg confidence) |
| Full-page A4 scan (warm) | 1654x2339 PNG, 15 full-width lines (180 words) | **5,769 ms** (98.8% avg confidence, 132 MiB RSS) |
| Built-in HTML / CSV / TXT fixtures | `squiz selftest` per-file conversion | **< 1 ms** (`0 ms` reported) |

## Comparison Against Typical Python OCR Sidecars

Typical Python FastAPI + PyMuPDF + RapidOCR + MarkItDown + pandas/openpyxl sidecars hold 400 to 900 MiB of resident RAM once loaded, require a 600+ MiB virtualenv on disk, and often grow in RSS across mixed image dimensions because ONNX Runtime's default CPU memory arena retains high-water allocations.

`squiz` avoids that pattern in three ways:

- **Lazy dynamic loading:** `libonnxruntime.so` and `libpdfium.so` are only loaded when an image or PDF arrives. Idle daemons sit at 18.8 MiB RSS.
- **No ONNX arena hoarding:** CPU sessions disable `arena_allocator` and `memory_pattern`, keeping warm RSS around 88 to 92 MiB across repeated runs.
- **Idle session unloading:** After `idle_unload_secs` (default 600 seconds), ONNX sessions drop automatically so memory returns to the OS between bursts.

## Synthetic 6-Tier Benchmark (`benchmarks/run_bench.py`, `v0.2.0` vs `v0.3.2`)

Cold CLI invocations per file (3 runs each, ARM Cortex-A76 `aarch64`, 4 cores):

| Fixture | `v0.2.0` Median | `v0.3.2` Median | `v0.2.0` Accuracy / Check | `v0.3.2` Accuracy / Check |
| :--- | ---: | ---: | :--- | :--- |
| `digital_single.pdf` | 11.8 ms | **10.0 ms** | Pass | Pass |
| `digital_twocol.pdf` | 11.6 ms | **10.1 ms** | Reading order: **Fail** | Reading order: **Pass** (XY-Cut) |
| `sample.docx` | 6.1 ms | **3.3 ms** | Pass | Pass |
| `sample.pptx` | 5.2 ms | **3.0 ms** | Pass | Pass |
| `sample.epub` | 5.3 ms | **3.2 ms** | Pass | Pass |
| `sample_200rows.csv` | 5.2 ms | **3.4 ms** | Pass | Pass |
| `article.html` | 5.1 ms | **3.2 ms** | Pass | Pass |
| `clean_report.png` | 1,069 ms | **1,154 ms** *(447 ms warm)* | `1.000` Token-F1 | `1.000` Token-F1 |
| `skewed_invoice.png` (6 deg tilt) | 670 ms | **1,480 ms** *(953 ms warm)* | `0.000` Token-F1 | **`1.000` Token-F1** (4-point warp) |

Reproduce anytime with:

```bash
python3 benchmarks/run_bench.py --bin ./target/release/squiz \
  --lib-dir ~/.local/share/squiz/lib --models-dir ~/.local/share/squiz/models
```

## FP32 vs. Dynamic INT8 Quantization (Honest ARM64 Receipt)

We tested dynamically quantizing `rec.onnx` (`Conv` + `MatMul` + `Gemm`, `QUInt8` via `scripts/quantize_models.py`) on the Raspberry Pi 5 (ARM Cortex-A76, stock ONNX Runtime 1.31.1 CPU EP):

| Model | On-Disk Size | Warm Clean PNG | Warm 6-deg Skew PNG | Warm 15-Line A4 Scan | Peak RSS (`VmHWM`) |
| :--- | ---: | :--- | :--- | :--- | ---: |
| **FP32 `rec.onnx` (default)** | 7.47 MiB | **541 ms** (99.3% conf) | **1,214 ms** (99.7% conf) | **7,474 ms** (180/180 words, 98.8%) | **181.4 MiB** |
| Dynamic INT8 `rec_int8.onnx` | **1.98 MiB** | 641 ms (97.6% conf) | 1,506 ms (83.3% conf) | 9,364 ms (157/180 words, 96.4%) | 184.6 MiB |

Dynamic INT8 shrinks the model file by 3.77x (useful on storage-constrained embedded devices or x86_64 AVX-512 VNNI / KleidiAI builds), but on stock ARM64 CPUs the runtime `DynamicQuantizeLinear` + `ConvInteger` overhead makes it 18% to 25% slower and hurts accuracy on tilted text. `squiz` therefore keeps FP32 as the default (`prefer_quantized = false`) and lets you opt in via `SQUIZ_QUANTIZED=1` if your CPU benefits.

## Reproduce Locally

```bash
cargo build --release
squiz setup --dir ~/.local/share/squiz

# 1. Run built-in fixtures (and any private files placed in gitignored local-tests/)
./target/release/squiz selftest

# 2. Measure daemon idle RSS and OCR latency on a synthetic PNG
./target/release/squiz serve --host 127.0.0.1 --port 18083 &
PID=$!
sleep 1
grep -E 'VmRSS|VmHWM' /proc/$PID/status

magick -size 800x200 xc:white -fill black -pointsize 36 -gravity center \
  -annotate 0 "Quarterly Revenue Report 2026\nTotal Units Sold: 48,920" /tmp/squiz-bench.png

for i in 1 2 3 4; do
  curl -s -F "file=@/tmp/squiz-bench.png" http://127.0.0.1:18083/convert | jq '{latency_ms, conf: .metadata.avg_confidence}'
done

grep -E 'VmRSS|VmHWM' /proc/$PID/status
kill $PID
```
