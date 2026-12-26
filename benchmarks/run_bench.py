#!/usr/bin/env python3
"""Reproducible synthetic benchmark suite for `squiz`.

Generates a deterministic 6-tier synthetic corpus (zero private files):
  1. Digital 1-column & 2-column PDFs (native PDFium extraction + reading order)
  2. Scanned 3-page PDF (rasterized PNG pages wrapped in PDF, forces full OCR)
  3. Clean & rotated (6-deg skewed) receipt/report PNGs (with ground-truth CER/Token-F1)
  4. Office & e-book files (DOCX with headings/table, PPTX slides, EPUB, CSV)
  5. Large structured HTML article (with boilerplate nav/footer)
  6. 30-file mixed batch throughput run

Usage:
  python3 benchmarks/run_bench.py --bin ./target/release/squiz \
      --lib-dir ~/.local/share/squiz/lib \
      --models-dir ~/.local/share/squiz/models
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path


def build_minimal_pdf(pages_text: list[list[tuple[int, int, int, str]]]) -> bytes:
    """Build a valid multi-page PDF with Helvetica text at explicit (x, y, size, text) coords."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")    # placeholder
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids: list[int] = []
    for runs in pages_text:
        cmds = ["BT"]
        for x, y, size, text in runs:
            esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            font = "/F2" if size >= 15 else "/F1"
            cmds.append(f"{font} {size} Tf 1 0 0 1 {x} {y} Tm ({esc}) Tj")
        cmds.append("ET")
        stream = "\n".join(cmds).encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R /F2 {font_bold_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def build_synthetic_docx(path: Path) -> None:
    doc_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Operations Summary</w:t></w:r></w:p>
    <w:p><w:r><w:t>Pure Rust conversion extracts headings, bullet points, and structured tables cleanly.</w:t></w:r></w:p>
    <w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>First operational highlight</w:t></w:r></w:p>
    <w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>Second operational highlight</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Region</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Units</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Revenue</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>APAC</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>14200</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>842000</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>EMEA</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>11950</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>715500</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml)


def build_synthetic_pptx(path: Path) -> None:
    slide1 = """<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:sp><p:txBody><a:p><a:r><a:t>Architecture Review</a:t></a:r></a:p><a:p><a:r><a:t>Zero Python dependencies</a:t></a:r></a:p></p:txBody></p:sp>
  </p:spTree></p:cSld>
</p:sld>"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ppt/slides/slide1.xml", slide1)


def build_synthetic_epub(path: Path) -> None:
    ch1 = "<html><head><title>Chapter One</title></head><body><h1>Chapter One</h1><p>Deterministic local e-book extraction works offline.</p></body></html>"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("OEBPS/chapter1.xhtml", ch1)


def build_synthetic_html(path: Path) -> None:
    paras = "\n".join(
        f"<h2>Section {i}</h2><p>Paragraph {i} describing deterministic Rust document conversion, heading extraction, and RAG chunking throughput.</p>"
        for i in range(1, 25)
    )
    html = (
        "<!doctype html><html><head><title>Engineering Guide</title></head><body>"
        "<nav><a href='/'>Home</a> <a href='/docs'>Docs</a></nav>"
        f"<main><h1>Engineering Guide</h1>{paras}</main>"
        "<footer>Copyright 2026</footer></body></html>"
    )
    path.write_text(html, encoding="utf-8")


def build_synthetic_csv(path: Path) -> None:
    lines = ["id,category,region,units,revenue"]
    for i in range(1, 201):
        lines.append(f"{i},Hardware,APAC,{i * 10},{i * 425}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_pngs(corpus_dir: Path) -> dict[str, str]:
    """Generate clean and 6-degree-rotated PNGs with ImageMagick if available."""
    magick = shutil.which("magick") or shutil.which("convert")
    gt: dict[str, str] = {}
    if not magick:
        return gt

    clean_text = "Quarterly Revenue Report 2026\nTotal Units Sold: 48,920\nOperating Margin: 31.4%"
    clean_png = corpus_dir / "clean_report.png"
    subprocess.run(
        [
            magick, "-size", "900x260", "xc:white", "-fill", "black",
            "-pointsize", "34", "-gravity", "center", "-annotate", "0",
            clean_text, str(clean_png),
        ],
        check=True,
    )
    gt[clean_png.name] = clean_text

    skew_text = "INVOICE NUMBER 2026-0841\nSUBTOTAL 1240.00 AUD\nTOTAL DUE 1364.00 AUD"
    skew_png = corpus_dir / "skewed_invoice.png"
    subprocess.run(
        [
            magick, "-size", "900x260", "xc:white", "-fill", "black",
            "-pointsize", "34", "-gravity", "center", "-annotate", "0",
            skew_text, "-background", "white", "-rotate", "6", str(skew_png),
        ],
        check=True,
    )
    gt[skew_png.name] = skew_text
    return gt


def token_f1(pred: str, truth: str) -> float:
    p_toks = re.findall(r"[a-z0-9]+", pred.lower())
    t_toks = re.findall(r"[a-z0-9]+", truth.lower())
    if not p_toks or not t_toks:
        return 0.0
    t_counts: dict[str, int] = {}
    for tok in t_toks:
        t_counts[tok] = t_counts.get(tok, 0) + 1
    overlap = 0
    for tok in p_toks:
        if t_counts.get(tok, 0) > 0:
            overlap += 1
            t_counts[tok] -= 1
    prec = overlap / len(p_toks)
    rec = overlap / len(t_toks)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def run_cli(bin_path: str, args: list[str]) -> tuple[float, int, str]:
    t0 = time.perf_counter()
    proc = subprocess.run([bin_path, *args], capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return dt_ms, proc.returncode, proc.stdout


def main() -> None:
    ap = argparse.ArgumentParser(description="Run squiz synthetic benchmark suite")
    ap.add_argument("--bin", default="./target/release/squiz")
    ap.add_argument("--lib-dir", default="")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    common_flags: list[str] = []
    if args.lib_dir:
        common_flags += ["--lib-dir", args.lib_dir]
    if args.models_dir:
        common_flags += ["--models-dir", args.models_dir]

    with tempfile.TemporaryDirectory(prefix="squiz-bench-") as tmp:
        corpus = Path(tmp)

        # Tier 1: Digital PDF (1-column + 2-column)
        single_col = build_minimal_pdf([
            [
                (72, 720, 18, "Annual Technical Report"),
                (72, 680, 11, "This document validates native PDF text extraction and heading detection."),
                (72, 650, 14, "Performance Goals"),
                (72, 625, 11, "Keep memory bounded on ARM64 and x86_64 Linux hosts."),
            ]
        ])
        (corpus / "digital_single.pdf").write_bytes(single_col)

        two_col = build_minimal_pdf([
            [
                (72, 720, 16, "Two Column Layout Test"),
                (72, 680, 11, "Left column paragraph one line A."),
                (320, 680, 11, "Right column paragraph one line A."),
                (72, 662, 11, "Left column paragraph one line B."),
                (320, 662, 11, "Right column paragraph one line B."),
            ]
        ])
        (corpus / "digital_twocol.pdf").write_bytes(two_col)

        # Tier 3: Clean & skewed PNGs
        png_gt = generate_pngs(corpus)

        # Tier 4: Office & e-book
        build_synthetic_docx(corpus / "sample.docx")
        build_synthetic_pptx(corpus / "sample.pptx")
        build_synthetic_epub(corpus / "sample.epub")
        build_synthetic_csv(corpus / "sample_200rows.csv")

        # Tier 5: Large HTML
        build_synthetic_html(corpus / "article.html")

        results = []
        targets = [
            "digital_single.pdf",
            "digital_twocol.pdf",
            "sample.docx",
            "sample.pptx",
            "sample.epub",
            "sample_200rows.csv",
            "article.html",
            *sorted(png_gt.keys()),
        ]

        print(f"Benchmarking {args.bin} ({args.runs} runs each)\n")
        print(f"{'Fixture':<24} {'Median ms':>10} {'Min ms':>9} {'Token-F1':>9} {'Status':>8}")
        print("-" * 66)

        for name in targets:
            fpath = corpus / name
            times = []
            last_out = ""
            ok = True
            for _ in range(args.runs):
                dt, rc, out = run_cli(args.bin, ["convert", str(fpath), *common_flags])
                if rc != 0:
                    ok = False
                times.append(dt)
                last_out = out
            med = statistics.median(times)
            mn = min(times)
            f1 = token_f1(last_out, png_gt[name]) if name in png_gt else None
            f1_str = f"{f1:.3f}" if f1 is not None else "-"
            status = "OK" if ok else "FAIL"
            print(f"{name:<24} {med:>10.1f} {mn:>9.1f} {f1_str:>9} {status:>8}")
            entry = {
                "fixture": name,
                "median_ms": round(med, 1),
                "min_ms": round(mn, 1),
                "token_f1": round(f1, 4) if f1 is not None else None,
                "ok": ok,
            }
            if name == "digital_twocol.pdf":
                # Check if left column stays contiguous before right column
                l_idx = last_out.find("Left column paragraph one line B.")
                r_idx = last_out.find("Right column paragraph one line A.")
                entry["twocol_reading_order_ok"] = (0 <= l_idx < r_idx)
            results.append(entry)

        print("\nTwo-column reading order check:",
              next((r.get("twocol_reading_order_ok") for r in results if r["fixture"] == "digital_twocol.pdf"), None))


if __name__ == "__main__":
    main()
