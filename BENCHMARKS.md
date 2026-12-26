# Benchmarks

All measurements below were collected on a Raspberry Pi 5 (ARM Cortex-A76 `aarch64`, 4 cores, Linux 7.0) with `squiz v0.2.0` compiled via `cargo build --release` (`opt-level = 3`, `lto = "thin"`, `strip = "symbols"`).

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
| Daemon idle (`squiz serve`) | Resident RAM (`VmRSS`) before first OCR | **18.8 MiB** (`19,264 kB`) |
| Daemon warm (after 4 OCR runs) | Resident RAM (`VmRSS`) / Peak (`VmHWM`) | **88.3 MiB** / **103.9 MiB** |
| First OCR request (cold models) | 800x200 PNG, 2 lines of text (`libonnxruntime.so` + model load + inference) | **858 ms** (99.1% avg confidence) |
| Warm OCR request (median of 3) | 800x200 PNG, 2 lines of text (runs: 590, 607, 619 ms) | **607 ms** (99.1% avg confidence) |
| Built-in HTML / CSV / TXT fixtures | `squiz selftest` per-file conversion | **< 1 ms** (`0 ms` reported) |

## Comparison Against Typical Python OCR Sidecars

Typical Python FastAPI + PyMuPDF + RapidOCR + MarkItDown + pandas/openpyxl sidecars hold 400 to 900 MiB of resident RAM once loaded, require a 600+ MiB virtualenv on disk, and often grow in RSS across mixed image dimensions because ONNX Runtime's default CPU memory arena retains high-water allocations.

`squiz` avoids that pattern in three ways:

- **Lazy dynamic loading:** `libonnxruntime.so` and `libpdfium.so` are only loaded when an image or PDF arrives. Idle daemons sit at 18.8 MiB RSS.
- **No ONNX arena hoarding:** CPU sessions disable `arena_allocator` and `memory_pattern`, keeping warm RSS around 88 to 92 MiB across repeated runs.
- **Idle session unloading:** After `idle_unload_secs` (default 600 seconds), ONNX sessions drop automatically so memory returns to the OS between bursts.

## Synthetic 6-Tier Benchmark (`benchmarks/run_bench.py`, `v0.2.0` vs `v0.3.0`)

Cold CLI invocations per file (3 runs each, ARM Cortex-A76 `aarch64`, 4 cores):

| Fixture | `v0.2.0` Median | `v0.3.0` Median | `v0.2.0` Accuracy / Check | `v0.3.0` Accuracy / Check |
| :--- | ---: | ---: | :--- | :--- |
| `digital_single.pdf` | 11.8 ms | 12.7 ms | Pass | Pass |
| `digital_twocol.pdf` | 11.6 ms | 12.6 ms | Reading order: **Fail** | Reading order: **Pass** (XY-Cut) |
| `sample.docx` | 6.1 ms | 6.2 ms | Pass | Pass |
| `sample.pptx` | 5.2 ms | 6.2 ms | Pass | Pass |
| `sample.epub` | 5.3 ms | 5.9 ms | Pass | Pass |
| `sample_200rows.csv` | 5.2 ms | 6.2 ms | Pass | Pass |
| `article.html` | 5.1 ms | 6.6 ms | Pass | Pass |
| `clean_report.png` | 1,069 ms | 2,069 ms *(cold)* | `1.000` Token-F1 | `1.000` Token-F1 |
| `skewed_invoice.png` (6 deg tilt) | 670 ms | 2,251 ms *(cold)* | `0.000` Token-F1 | **`1.000` Token-F1** (4-point warp) |

Reproduce anytime with:

```bash
python3 benchmarks/run_bench.py --bin ./target/release/squiz \
  --lib-dir ~/.local/share/squiz/lib --models-dir ~/.local/share/squiz/models
```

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
