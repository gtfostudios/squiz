#!/usr/bin/env bash
# A/B Benchmark & Accuracy Comparison: `squiz --pdf-backend dinkypdf` vs `--pdf-backend pdfium`.
#
# Measures wall-clock latency (ms), peak child RSS (MiB), extracted word count, and
# normalized Markdown token overlap (Jaccard & F1) across real-world local PDFs.
#
# Usage:
#   ./scripts/bench_pdf_backends.sh [OPTIONS] [PDF_FILE ...]
#
# Options:
#   --bin <PATH>      Use an existing squiz binary (built with `--features dinkypdf-backend`)
#   --lib-dir <DIR>   Directory containing `libpdfium.so` (auto-detected if omitted)
#   --mode <MODE>     Conversion mode: fast (default, isolates native PDF path) or auto
#   --pages <SPEC>    Optional page spec (e.g. "1-5")
#   --no-build        Skip `cargo build --release --features dinkypdf-backend`

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SQUIZ_BIN=""
LIB_DIR=""
MODE="fast"
PAGE_SPEC=""
DO_BUILD=1
PDF_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bin)
            SQUIZ_BIN="$2"
            DO_BUILD=0
            shift 2
            ;;
        --lib-dir)
            LIB_DIR="$2"
            shift 2
            ;;
        --mode)
            MODE="$2"
            shift 2
            ;;
        --pages)
            PAGE_SPEC="$2"
            shift 2
            ;;
        --no-build)
            DO_BUILD=0
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            PDF_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ -z "${SQUIZ_BIN}" ]]; then
    if [[ "${DO_BUILD}" -eq 1 ]]; then
        echo "[bench] Building squiz (--release --features dinkypdf-backend)..." >&2
        cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release --features dinkypdf-backend
    fi
    SQUIZ_BIN="${REPO_ROOT}/target/release/squiz"
fi

if [[ ! -x "${SQUIZ_BIN}" ]]; then
    echo "[bench] Error: squiz binary not found or not executable at ${SQUIZ_BIN}" >&2
    exit 1
fi

if [[ -z "${LIB_DIR}" ]]; then
    for cand in "${HOME}/.local/share/squiz/lib" "/opt/squiz/lib"; do
        if [[ -f "${cand}/libpdfium.so" ]]; then
            LIB_DIR="${cand}"
            break
        fi
    done
fi

HAS_PDFIUM=0
if [[ -n "${LIB_DIR}" && -f "${LIB_DIR}/libpdfium.so" ]]; then
    HAS_PDFIUM=1
elif ldconfig -p 2>/dev/null | grep -q "libpdfium\.so"; then
    HAS_PDFIUM=1
fi

if [[ ${#PDF_ARGS[@]} -eq 0 && -n "${SQUIZ_PDF_CORPUS_DIR:-}" && -d "${SQUIZ_PDF_CORPUS_DIR}" ]]; then
    while IFS= read -r -d '' p; do
        PDF_ARGS+=("$p")
    done < <(find "${SQUIZ_PDF_CORPUS_DIR}" -maxdepth 3 -type f -name '*.pdf' -print0 | sort -z | head -z -n 10)
fi

if [[ ${#PDF_ARGS[@]} -eq 0 ]]; then
    echo "[bench] Error: no PDF files found. Pass PDF paths as arguments or set SQUIZ_PDF_CORPUS_DIR." >&2
    exit 1
fi

python3 - "${SQUIZ_BIN}" "${LIB_DIR}" "${HAS_PDFIUM}" "${MODE}" "${PAGE_SPEC}" "${PDF_ARGS[@]}" <<'PYEOF'
import collections
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time

squiz_bin = sys.argv[1]
lib_dir = sys.argv[2]
has_pdfium = sys.argv[3] == "1"
mode = sys.argv[4]
page_spec = sys.argv[5]
pdfs = sys.argv[6:]
gnu_time = shutil.which("/usr/bin/time")

TOKEN_RE = re.compile(r"[a-z0-9]+")

def tokenize(md: str):
    return TOKEN_RE.findall(md.lower())

def token_overlap(md_a: str, md_b: str):
    toks_a = tokenize(md_a)
    toks_b = tokenize(md_b)
    if not toks_a and not toks_b:
        return 1.0, 1.0
    if not toks_a or not toks_b:
        return 0.0, 0.0
    set_a, set_b = set(toks_a), set(toks_b)
    jaccard = len(set_a & set_b) / max(1, len(set_a | set_b))
    ca, cb = collections.Counter(toks_a), collections.Counter(toks_b)
    inter = sum((ca & cb).values())
    f1 = (2.0 * inter) / max(1, len(toks_a) + len(toks_b))
    return jaccard, f1

def run_backend(backend: str, pdf_path: str):
    cmd = [squiz_bin, "convert", pdf_path, "--mode", mode, "--pdf-backend", backend]
    if page_spec:
        cmd.extend(["--pages", page_spec])
    if lib_dir:
        cmd.extend(["--lib-dir", lib_dir])

    # Use GNU `/usr/bin/time -f %M` when present so reported peak RSS reflects `squiz` alone
    # rather than inheriting the parent Python interpreter's fork high-water mark.
    rss_file = None
    exec_cmd = cmd
    if gnu_time:
        fd, rss_file = tempfile.mkstemp(prefix="squiz_rss_")
        os.close(fd)
        exec_cmd = [gnu_time, "-f", "%M", "-o", rss_file, "--", *cmd]

    t0 = time.perf_counter()
    proc = subprocess.Popen(exec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout_chunks = []
    stderr_chunks = []
    # Drain pipes before wait4 to avoid pipe buffer deadlocks on large Markdown outputs.
    assert proc.stdout is not None and proc.stderr is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, stdout_chunks)
    sel.register(proc.stderr, selectors.EVENT_READ, stderr_chunks)
    while sel.get_map():
        for key, _ in sel.select():
            chunk = os.read(key.fd, 65536)
            if not chunk:
                sel.unregister(key.fileobj)
            else:
                key.data.append(chunk)
    _, status, rusage = os.wait4(proc.pid, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    proc.stdout.close()
    proc.stderr.close()

    rss_kib = float(rusage.ru_maxrss)
    if rss_file:
        try:
            raw_rss = open(rss_file, "r", encoding="utf-8").read().strip().splitlines()
            if raw_rss and raw_rss[-1].isdigit():
                rss_kib = float(raw_rss[-1])
        finally:
            try:
                os.unlink(rss_file)
            except OSError:
                pass

    exit_code = os.waitstatus_to_exitcode(status)
    stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
    rss_mib = rss_kib / 1024.0  # Linux ru_maxrss / GNU time %M are in KiB
    words = len(stdout_text.split())
    return {
        "ok": exit_code == 0,
        "code": exit_code,
        "ms": elapsed_ms,
        "rss_mib": rss_mib,
        "words": words,
        "md": stdout_text,
        "err": stderr_text.splitlines()[-1] if stderr_text else "",
    }

print(f"squiz A/B PDF Backend Benchmark (mode={mode}, pdfium={'available' if has_pdfium else 'absent'})")
print(f"Binary : {squiz_bin}")
if lib_dir:
    print(f"LibDir : {lib_dir}")
print()

if has_pdfium:
    print("| PDF | PB ms | PDFium ms | Speedup | PB RSS (MiB) | PDFium RSS (MiB) | PB Words | PDFium Words | Jaccard | Token F1 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
else:
    print("| PDF | PB ms | PB RSS (MiB) | PB Words | Status |")
    print("|---|---:|---:|---:|---|")

pb_total_ms = 0.0
pf_total_ms = 0.0
pb_ok = 0
pf_ok = 0
jaccards = []
f1s = []

for pdf in pdfs:
    name = os.path.basename(pdf)
    pb = run_backend("dinkypdf", pdf)
    if pb["ok"]:
        pb_ok += 1
        pb_total_ms += pb["ms"]

    if has_pdfium:
        pf = run_backend("pdfium", pdf)
        if pf["ok"]:
            pf_ok += 1
            pf_total_ms += pf["ms"]
        if pb["ok"] and pf["ok"]:
            jac, f1 = token_overlap(pb["md"], pf["md"])
            jaccards.append(jac)
            f1s.append(f1)
            speedup = f"{pf['ms'] / max(pb['ms'], 0.01):.2f}x"
            print(
                f"| {name} | {pb['ms']:.1f} | {pf['ms']:.1f} | {speedup} | "
                f"{pb['rss_mib']:.1f} | {pf['rss_mib']:.1f} | "
                f"{pb['words']} | {pf['words']} | {jac:.3f} | {f1:.3f} |"
            )
        else:
            pb_s = f"{pb['ms']:.1f}" if pb["ok"] else f"ERR({pb['code']})"
            pf_s = f"{pf['ms']:.1f}" if pf["ok"] else f"ERR({pf['code']})"
            print(
                f"| {name} | {pb_s} | {pf_s} | - | "
                f"{pb['rss_mib']:.1f} | {pf['rss_mib']:.1f} | "
                f"{pb['words']} | {pf['words']} | - | - |"
            )
            if not pb["ok"]:
                print(f"  [dinkypdf err] {name}: {pb['err']}", file=sys.stderr)
            if not pf["ok"]:
                print(f"  [pdfium err] {name}: {pf['err']}", file=sys.stderr)
    else:
        status = "OK" if pb["ok"] else f"ERR({pb['code']}): {pb['err']}"
        print(f"| {name} | {pb['ms']:.1f} | {pb['rss_mib']:.1f} | {pb['words']} | {status} |")

print()
if has_pdfium:
    avg_jac = sum(jaccards) / max(1, len(jaccards))
    avg_f1 = sum(f1s) / max(1, len(f1s))
    ratio = pf_total_ms / max(pb_total_ms, 0.01) if pb_ok and pf_ok else 0.0
    print(
        f"Summary: {len(pdfs)} PDFs | dinkypdf ok={pb_ok}/{len(pdfs)} ({pb_total_ms:.1f} ms) | "
        f"pdfium ok={pf_ok}/{len(pdfs)} ({pf_total_ms:.1f} ms) | aggregate speedup={ratio:.2f}x | "
        f"mean Jaccard={avg_jac:.3f} | mean Token F1={avg_f1:.3f}"
    )
else:
    print(f"Summary: {len(pdfs)} PDFs | dinkypdf ok={pb_ok}/{len(pdfs)} ({pb_total_ms:.1f} ms)")
PYEOF
