#!/usr/bin/env python3
"""Reproducible synthetic benchmark suite for `squiz`.

Generates a deterministic synthetic corpus (zero private files):
  1. Digital 1-column, 2-column, and native table PDFs
  2. Scanned 5-page PDF (rendered JPEG pages wrapped in PDF, forces full OCR)
  3. Clean & rotated (6-deg skewed) receipt/report PNGs (ground-truth Token-F1)
  4. Full-page A4 scan PNG (15 lines, ~180 words)
  5. Office, e-book, email, and web files (DOCX, PPTX, EPUB, multipart EML, CSV, HTML)
  6. 30-file mixed folder batch run (`-j 4` + `--incremental` cold and cached pass)

Records 5-run wall-clock medians, CPU time (user+sys), and peak RSS via `/usr/bin/time -v`.
Optionally compares cold CLI runs against `markitdown` inside a separate venv.

Usage:
  python3 benchmarks/run_bench.py --bin ./target/release/squiz \
      --lib-dir ~/.local/share/squiz/lib \
      --models-dir ~/.local/share/squiz/models \
      --compare-markitdown /tmp/squiz-bench-venv/bin/python
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path


TIME_BIN = "/usr/bin/time" if Path("/usr/bin/time").is_file() else None


def build_minimal_pdf(pages_text: list[list[tuple[int, int, int, str]]]) -> bytes:
    """Build a valid multi-page PDF with Helvetica text at explicit (x, y, size, text) coords."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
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


def build_image_pdf(jpegs: list[tuple[bytes, int, int]]) -> bytes:
    """Wrap raw JPEG page buffers into a multi-page image-only PDF (forces OCR)."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    page_ids: list[int] = []

    for idx, (jpg, w, h) in enumerate(jpegs, start=1):
        img_id = add_obj(
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
            f"/Length {len(jpg)} >>\nstream\n".encode("ascii")
            + jpg
            + b"\nendstream"
        )
        content = f"q 612 0 0 792 0 0 cm /Im{idx} Do Q".encode("ascii")
        content_id = add_obj(
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii")
            + content
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /XObject << /Im{idx} {img_id} 0 R >> >> "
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
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
</Types>"""
    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""
    pres_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>
</p:presentation>"""
    pres_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""
    slide1 = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr/>
    <p:sp>
      <p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
      <p:spPr><a:xfrm><a:off x="457200" y="457200"/><a:ext cx="5486400" cy="1828800"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
      <p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>Architecture Review</a:t></a:r></a:p><a:p><a:r><a:t>Zero Python dependencies</a:t></a:r></a:p></p:txBody>
    </p:sp>
  </p:spTree></p:cSld>
</p:sld>"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/slides/slide1.xml", slide1)


def build_synthetic_epub(path: Path) -> None:
    container = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:00000000-0000-0000-0000-000000000001</dc:identifier>
    <dc:title>Synthetic Book</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="ch1" href="chapter1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
  </spine>
</package>"""
    ch1 = (
        "<html><head><title>Chapter One</title></head>"
        "<body><h1>Chapter One</h1><p>Deterministic local e-book extraction works offline.</p></body></html>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", opf, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/chapter1.xhtml", ch1, compress_type=zipfile.ZIP_DEFLATED)


def build_synthetic_eml(path: Path) -> None:
    eml = (
        "From: Reports <reports@example.org>\r\n"
        "To: Team <team@example.org>\r\n"
        "Subject: =?UTF-8?Q?Weekly_Metrics_Summary?=\r\n"
        "Date: Mon, 28 Dec 2026 09:00:00 +1100\r\n"
        "MIME-Version: 1.0\r\n"
        "Content-Type: multipart/mixed; boundary=\"SQUIZBENCH\"\r\n"
        "\r\n"
        "--SQUIZBENCH\r\n"
        "Content-Type: multipart/alternative; boundary=\"SQUIZALT\"\r\n"
        "\r\n"
        "--SQUIZALT\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n"
        "\r\n"
        "Plain fallback summary line.\r\n"
        "--SQUIZALT\r\n"
        "Content-Type: text/html; charset=utf-8\r\n"
        "\r\n"
        "<html><body><h1>Weekly Metrics</h1><p>Revenue rose 12 percent quarter over quarter.</p></body></html>\r\n"
        "--SQUIZALT--\r\n"
        "--SQUIZBENCH\r\n"
        "Content-Type: text/csv; name=\"metrics.csv\"\r\n"
        "Content-Disposition: attachment; filename=\"metrics.csv\"\r\n"
        "\r\n"
        "region,units,revenue\r\n"
        "APAC,14200,842000\r\n"
        "EMEA,11950,715500\r\n"
        "--SQUIZBENCH--\r\n"
    )
    path.write_text(eml, encoding="utf-8")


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


def build_batch_dir(batch_dir: Path) -> None:
    """Create 30 mixed Office/HTML/CSV/EML/PDF files for parallel batch throughput testing."""
    batch_dir.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        build_synthetic_docx(batch_dir / f"report_{i:02d}.docx")
        build_synthetic_pptx(batch_dir / f"deck_{i:02d}.pptx")
        build_synthetic_html(batch_dir / f"article_{i:02d}.html")
        build_synthetic_csv(batch_dir / f"data_{i:02d}.csv")
        build_synthetic_eml(batch_dir / f"memo_{i:02d}.eml")


def generate_images_and_scanned_pdf(corpus_dir: Path) -> tuple[dict[str, str], bool]:
    """Generate clean, skewed, A4 PNGs and a 5-page scanned PDF using ImageMagick if available."""
    magick = shutil.which("magick") or shutil.which("convert")
    gt: dict[str, str] = {}
    if not magick:
        return gt, False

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

    a4_lines = [
        f"Line {i:02d}: Operational throughput remained steady across all regions in quarter {((i - 1) % 4) + 1} with 99.{i % 9} percent uptime."
        for i in range(1, 16)
    ]
    a4_text = "\n".join(a4_lines)
    a4_png = corpus_dir / "a4_15lines.png"
    subprocess.run(
        [
            magick, "-size", "1654x2339", "xc:white", "-fill", "black",
            "-pointsize", "32", "-gravity", "NorthWest", "-annotate", "+80+120",
            "\n\n".join(a4_lines), str(a4_png),
        ],
        check=True,
    )
    gt[a4_png.name] = a4_text

    # 5-page scanned PDF (1200x1600 JPEG pages with 4 lines each)
    page_jpegs: list[tuple[bytes, int, int]] = []
    scan_truth_lines: list[str] = []
    for p in range(1, 6):
        txt = (
            f"Scanned Report Page {p} of 5\n"
            f"Document Batch Reference: BATCH-2026-{p:03d}\n"
            f"Verified Units Processed: {1200 * p}\n"
            f"Quality Check Status: PASS"
        )
        scan_truth_lines.append(txt)
        jpg_path = corpus_dir / f"scan_p{p}.jpg"
        subprocess.run(
            [
                magick, "-size", "1200x1600", "xc:white", "-fill", "black",
                "-pointsize", "36", "-gravity", "NorthWest", "-annotate", "+90+140",
                txt, "-colorspace", "sRGB", "-type", "TrueColor", "-quality", "88", str(jpg_path),
            ],
            check=True,
        )
        page_jpegs.append((jpg_path.read_bytes(), 1200, 1600))
    (corpus_dir / "scanned_5pages.pdf").write_bytes(build_image_pdf(page_jpegs))
    gt["scanned_5pages.pdf"] = "\n".join(scan_truth_lines)
    return gt, True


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


def parse_time_v(stderr: str) -> tuple[int | None, float | None]:
    rss_match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    user_match = re.search(r"User time \(seconds\):\s*([0-9.]+)", stderr)
    sys_match = re.search(r"System time \(seconds\):\s*([0-9.]+)", stderr)
    max_rss_kb = int(rss_match.group(1)) if rss_match else None
    cpu_ms = None
    if user_match and sys_match:
        cpu_ms = (float(user_match.group(1)) + float(sys_match.group(1))) * 1000.0
    return max_rss_kb, cpu_ms


def run_measured(cmd: list[str]) -> tuple[float, int, str, int | None, float | None]:
    wrapped = [TIME_BIN, "-v", *cmd] if TIME_BIN else cmd
    t0 = time.perf_counter()
    proc = subprocess.run(wrapped, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rss_kb, cpu_ms = parse_time_v(proc.stderr) if TIME_BIN else (None, None)
    return dt_ms, proc.returncode, proc.stdout, rss_kb, cpu_ms


def benchmark_target(
    cmd_builder,
    runs: int,
    truth: str | None = None,
) -> dict:
    times: list[float] = []
    rss_vals: list[int] = []
    cpu_vals: list[float] = []
    last_out = ""
    ok = True
    for _ in range(runs):
        dt, rc, out, rss_kb, cpu_ms = run_measured(cmd_builder())
        if rc != 0:
            ok = False
        times.append(dt)
        if rss_kb is not None:
            rss_vals.append(rss_kb)
        if cpu_ms is not None:
            cpu_vals.append(cpu_ms)
        last_out = out
    f1 = token_f1(last_out, truth) if truth else None
    return {
        "median_ms": round(statistics.median(times), 1),
        "min_ms": round(min(times), 1),
        "max_rss_mib": round(statistics.median(rss_vals) / 1024.0, 1) if rss_vals else None,
        "cpu_ms": round(statistics.median(cpu_vals), 1) if cpu_vals else None,
        "token_f1": round(f1, 4) if f1 is not None else None,
        "ok": ok,
        "output": last_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run squiz synthetic benchmark suite")
    ap.add_argument("--bin", default="./target/release/squiz")
    ap.add_argument("--lib-dir", default="")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--ocr-runs", type=int, default=3)
    ap.add_argument("--compare-markitdown", default="", help="Python binary with markitdown installed")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    common_flags: list[str] = []
    if args.lib_dir:
        common_flags += ["--lib-dir", args.lib_dir]
    if args.models_dir:
        common_flags += ["--models-dir", args.models_dir]

    with tempfile.TemporaryDirectory(prefix="squiz-bench-") as tmp:
        corpus = Path(tmp)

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

        table_pdf = build_minimal_pdf([
            [
                (72, 720, 16, "Regional Metrics"),
                (72, 680, 11, "Region"),
                (200, 680, 11, "Units"),
                (330, 680, 11, "Revenue"),
                (72, 660, 11, "APAC"),
                (200, 660, 11, "14200"),
                (330, 660, 11, "842000"),
                (72, 640, 11, "EMEA"),
                (200, 640, 11, "11950"),
                (330, 640, 11, "715500"),
            ]
        ])
        (corpus / "digital_table.pdf").write_bytes(table_pdf)

        png_gt, has_images = generate_images_and_scanned_pdf(corpus)

        build_synthetic_docx(corpus / "sample.docx")
        build_synthetic_pptx(corpus / "sample.pptx")
        build_synthetic_epub(corpus / "sample.epub")
        build_synthetic_eml(corpus / "sample_multipart.eml")
        build_synthetic_csv(corpus / "sample_200rows.csv")
        build_synthetic_html(corpus / "article.html")

        batch_src = corpus / "batch_30"
        batch_out = corpus / "batch_out"
        build_batch_dir(batch_src)

        fast_targets = [
            "digital_single.pdf",
            "digital_twocol.pdf",
            "digital_table.pdf",
            "sample.docx",
            "sample.pptx",
            "sample.epub",
            "sample_multipart.eml",
            "sample_200rows.csv",
            "article.html",
        ]
        ocr_targets = [
            n for n in ["clean_report.png", "skewed_invoice.png", "a4_15lines.png", "scanned_5pages.pdf"]
            if n in png_gt
        ]

        print(f"Benchmarking {args.bin} (fast: {args.runs} runs, OCR: {args.ocr_runs} runs)\n")
        print(f"{'Fixture':<24} {'Median ms':>10} {'CPU ms':>8} {'MaxRSS MiB':>11} {'Token-F1':>9} {'Status':>7}")
        print("-" * 74)

        results: list[dict] = []
        checks: dict[str, bool] = {}

        for name in fast_targets + ocr_targets:
            fpath = corpus / name
            n_runs = args.ocr_runs if name in ocr_targets else args.runs
            extra = ["--mode", "ocr"] if name == "scanned_5pages.pdf" else []
            m = benchmark_target(
                lambda p=fpath, ex=extra: [args.bin, "convert", str(p), *ex, *common_flags],
                n_runs,
                png_gt.get(name),
            )
            out = m.pop("output")
            if name == "digital_twocol.pdf":
                l_idx = out.find("Left column paragraph one line B.")
                r_idx = out.find("Right column paragraph one line A.")
                checks["twocol_reading_order"] = 0 <= l_idx < r_idx
            if name == "digital_table.pdf":
                checks["pdf_gfm_table"] = ("| Region | Units | Revenue |" in out and "| APAC | 14200 | 842000 |" in out)
            if name == "sample_multipart.eml":
                checks["eml_attachment"] = ("Weekly Metrics" in out and "| APAC | 14200 | 842000 |" in out)

            cpu_str = f"{m['cpu_ms']:.1f}" if m["cpu_ms"] is not None else "-"
            rss_str = f"{m['max_rss_mib']:.1f}" if m["max_rss_mib"] is not None else "-"
            f1_str = f"{m['token_f1']:.3f}" if m["token_f1"] is not None else "-"
            status = "OK" if m["ok"] else "FAIL"
            print(f"{name:<24} {m['median_ms']:>10.1f} {cpu_str:>8} {rss_str:>11} {f1_str:>9} {status:>7}")
            m["fixture"] = name
            results.append(m)

        # 30-file parallel batch (-j 4) + incremental cached re-run
        batch_cold = benchmark_target(
            lambda: [args.bin, "convert", str(batch_src), "--out-dir", str(batch_out), "--incremental", "-j", "4", *common_flags],
            1,
        )
        batch_cold.pop("output")
        batch_cached = benchmark_target(
            lambda: [args.bin, "convert", str(batch_src), "--out-dir", str(batch_out), "--incremental", "-j", "4", *common_flags],
            1,
        )
        batch_cached.pop("output")
        for label, m in [("batch_30_j4_cold", batch_cold), ("batch_30_j4_cached", batch_cached)]:
            cpu_str = f"{m['cpu_ms']:.1f}" if m["cpu_ms"] is not None else "-"
            rss_str = f"{m['max_rss_mib']:.1f}" if m["max_rss_mib"] is not None else "-"
            status = "OK" if m["ok"] else "FAIL"
            print(f"{label:<24} {m['median_ms']:>10.1f} {cpu_str:>8} {rss_str:>11} {'-':>9} {status:>7}")
            m["fixture"] = label
            results.append(m)

        print("\nStructural checks:", checks)
        if not has_images:
            print("Note: ImageMagick not found; skipped image & scanned PDF fixtures.")

        markitdown_results: list[dict] = []
        if args.compare_markitdown:
            py_bin = args.compare_markitdown
            compare_targets = [
                "digital_single.pdf",
                "digital_twocol.pdf",
                "digital_table.pdf",
                "sample.docx",
                "sample.pptx",
                "sample.epub",
                "sample_multipart.eml",
                "sample_200rows.csv",
                "article.html",
            ]
            print(f"\nComparing against MarkItDown via {py_bin} ({args.runs} runs each)\n")
            print(f"{'Fixture':<24} {'Median ms':>10} {'CPU ms':>8} {'MaxRSS MiB':>11} {'Status':>7}")
            print("-" * 64)
            script = "import sys; from markitdown import MarkItDown; r = MarkItDown().convert(sys.argv[1]); print(r.text_content)"
            for name in compare_targets:
                fpath = corpus / name
                m = benchmark_target(
                    lambda p=fpath: [py_bin, "-c", script, str(p)],
                    args.runs,
                )
                m.pop("output")
                cpu_str = f"{m['cpu_ms']:.1f}" if m["cpu_ms"] is not None else "-"
                rss_str = f"{m['max_rss_mib']:.1f}" if m["max_rss_mib"] is not None else "-"
                status = "OK" if m["ok"] else "FAIL"
                print(f"{name:<24} {m['median_ms']:>10.1f} {cpu_str:>8} {rss_str:>11} {status:>7}")
                m["fixture"] = name
                markitdown_results.append(m)

        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(
                    {
                        "squiz": results,
                        "checks": checks,
                        "markitdown": markitdown_results,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
