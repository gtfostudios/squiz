//! Synthetic self-test runner plus optional local document smoke checks.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::ai_render::{render_selftest_ai, SelftestAiRow};
use crate::config::AppConfig;
use crate::ocr_engine::SquizOcr;
use crate::pdf::PdfEngine;
use crate::run_conversion;
use crate::types::ConvertMode;

pub fn run_selftest(
    cfg: &AppConfig,
    local_dir: &Path,
    as_ai: bool,
    top: Option<usize>,
) -> Result<(), String> {
    let suite_start = Instant::now();
    let ocr = Arc::new(SquizOcr::new(cfg.ocr_cfg.clone()));
    let pdf = Arc::new(PdfEngine::with_backend(
        cfg.pdf_backend,
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut ai_rows: Vec<SelftestAiRow> = Vec::new();

    // 1. Built-in deterministic synthetic fixtures (zero external files required)
    let builtins: [(&str, &[u8], &str); 4] = [
        (
            "synthetic-sample.html",
            b"<html><head><title>Sample Report</title></head><body><h1>Quarterly Summary</h1><p>Pure Rust conversion works offline.</p></body></html>",
            "Quarterly Summary",
        ),
        (
            "synthetic-data.csv",
            b"item,qty,unit\nApples,12,box\nOranges,8,crate\n",
            "Apples",
        ),
        (
            "synthetic-note.txt",
            b"Line one of plain text.\n\nLine two after paragraph break.\n",
            "Line one of plain text.",
        ),
        (
            "synthetic-mail.eml",
            b"From: sender@example.com\r\nSubject: Status Update\r\n\r\nAll systems nominal.",
            "Status Update",
        ),
    ];

    if !as_ai {
        println!("=== Built-in Synthetic Fixtures ===");
    }
    for (name, bytes, needle) in builtins {
        let t0 = Instant::now();
        match run_conversion(
            bytes.to_vec(),
            name,
            None,
            ConvertMode::Auto,
            None,
            None,
            cfg.max_file_bytes,
            false,
            false,
            &ocr,
            &pdf,
        ) {
            Ok(res) if res.markdown.contains(needle) => {
                passed += 1;
                let words = res.pages.iter().map(|p| p.words).sum::<usize>();
                let ms = t0.elapsed().as_millis() as u64;
                if as_ai {
                    ai_rows.push(SelftestAiRow {
                        source: "builtin",
                        file: name.to_string(),
                        status: "PASS",
                        pages: res.processed_pages,
                        words,
                        method: res.method,
                        ms,
                        detail: String::new(),
                    });
                } else {
                    println!(
                        "  [PASS] {:<28} method={:<14} words={:<5} ({} ms)",
                        name, res.method, words, ms
                    );
                }
            }
            Ok(res) => {
                failed += 1;
                let ms = t0.elapsed().as_millis() as u64;
                let detail = format!("expected text '{needle}' not found in output");
                if as_ai {
                    ai_rows.push(SelftestAiRow {
                        source: "builtin",
                        file: name.to_string(),
                        status: "FAIL",
                        pages: res.processed_pages,
                        words: res.pages.iter().map(|p| p.words).sum::<usize>(),
                        method: res.method,
                        ms,
                        detail,
                    });
                } else {
                    eprintln!("  [FAIL] {name}: {detail}");
                }
            }
            Err(e) => {
                failed += 1;
                let ms = t0.elapsed().as_millis() as u64;
                if as_ai {
                    ai_rows.push(SelftestAiRow {
                        source: "builtin",
                        file: name.to_string(),
                        status: "FAIL",
                        pages: 0,
                        words: 0,
                        method: String::new(),
                        ms,
                        detail: e.detail,
                    });
                } else {
                    eprintln!("  [FAIL] {name}: {}", e.detail);
                }
            }
        }
    }

    // 2. Discover and run any user-supplied private files inside gitignored `local-tests/`
    if local_dir.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(local_dir)
            .map_err(|e| format!("Failed reading {}: {e}", local_dir.display()))?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| {
                p.is_file()
                    && !p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .starts_with('.')
            })
            .collect();
        files.sort();

        if files.is_empty() {
            if !as_ai {
                println!(
                    "\n=== Local Tests ({}) ===\n  (empty - drop private PDFs/images/docs here to benchmark locally; gitignored)",
                    local_dir.display()
                );
            }
        } else {
            if !as_ai {
                println!("\n=== Local Tests ({}) ===", local_dir.display());
            }
            for path in files {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("file")
                    .to_string();
                let t0 = Instant::now();
                let raw = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        failed += 1;
                        let ms = t0.elapsed().as_millis() as u64;
                        if as_ai {
                            ai_rows.push(SelftestAiRow {
                                source: "local",
                                file: name,
                                status: "FAIL",
                                pages: 0,
                                words: 0,
                                method: String::new(),
                                ms,
                                detail: format!("read error: {e}"),
                            });
                        } else {
                            eprintln!("  [FAIL] {name}: read error: {e}");
                        }
                        continue;
                    }
                };
                match run_conversion(
                    raw,
                    &name,
                    None,
                    ConvertMode::Auto,
                    None,
                    None,
                    cfg.max_file_bytes,
                    false,
                    false,
                    &ocr,
                    &pdf,
                ) {
                    Ok(res) => {
                        passed += 1;
                        let words: usize = res.pages.iter().map(|p| p.words).sum();
                        let ms = t0.elapsed().as_millis() as u64;
                        if as_ai {
                            ai_rows.push(SelftestAiRow {
                                source: "local",
                                file: name,
                                status: "PASS",
                                pages: res.processed_pages,
                                words,
                                method: res.method,
                                ms,
                                detail: String::new(),
                            });
                        } else {
                            println!(
                                "  [PASS] {:<28} pages={:<3} method={:<14} words={:<6} ({} ms)",
                                name, res.processed_pages, res.method, words, ms
                            );
                        }
                    }
                    Err(e) => {
                        failed += 1;
                        let ms = t0.elapsed().as_millis() as u64;
                        if as_ai {
                            ai_rows.push(SelftestAiRow {
                                source: "local",
                                file: name,
                                status: "FAIL",
                                pages: 0,
                                words: 0,
                                method: String::new(),
                                ms,
                                detail: e.detail,
                            });
                        } else {
                            eprintln!("  [FAIL] {name}: {}", e.detail);
                        }
                    }
                }
            }
        }
    } else if !as_ai {
        println!(
            "\nTip: Create `{}` (gitignored) and drop private PDFs, scans, or Office files into it to run local real-world tests.",
            local_dir.display()
        );
    }

    if as_ai {
        print!(
            "{}",
            render_selftest_ai(
                &local_dir.display().to_string(),
                suite_start.elapsed().as_millis() as u64,
                &ai_rows,
                top,
            )
        );
    } else {
        println!("\nSummary: {passed} passed, {failed} failed.");
    }
    if failed > 0 {
        Err(format!("{failed} selftest(s) failed"))
    } else {
        Ok(())
    }
}
