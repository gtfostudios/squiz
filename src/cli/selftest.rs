//! Synthetic self-test runner plus optional local document smoke checks.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::config::AppConfig;
use crate::ocr_engine::OcrEngine;
use crate::pdf::PdfEngine;
use crate::run_conversion;
use crate::types::ConvertMode;

pub fn run_selftest(cfg: &AppConfig, local_dir: &Path) -> Result<(), String> {
    let ocr = Arc::new(OcrEngine::new(cfg.ocr_cfg.clone()));
    let pdf = Arc::new(PdfEngine::spawn(
        cfg.ocr_cfg.lib_dir.clone(),
        cfg.max_pdf_pages,
        cfg.ocr_dpi,
        Arc::clone(&ocr),
    ));

    let mut passed = 0usize;
    let mut failed = 0usize;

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

    println!("=== Built-in Synthetic Fixtures ===");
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
                println!(
                    "  [PASS] {:<28} method={:<14} words={:<5} ({} ms)",
                    name,
                    res.method,
                    res.pages.iter().map(|p| p.words).sum::<usize>(),
                    t0.elapsed().as_millis()
                );
            }
            Ok(_) => {
                failed += 1;
                eprintln!("  [FAIL] {name}: expected text '{needle}' not found in output");
            }
            Err(e) => {
                failed += 1;
                eprintln!("  [FAIL] {name}: {}", e.detail);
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
            println!(
                "\n=== Local Tests ({}) ===\n  (empty - drop private PDFs/images/docs here to benchmark locally; gitignored)",
                local_dir.display()
            );
        } else {
            println!("\n=== Local Tests ({}) ===", local_dir.display());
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
                        eprintln!("  [FAIL] {name}: read error: {e}");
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
                        println!(
                            "  [PASS] {:<28} pages={:<3} method={:<14} words={:<6} ({} ms)",
                            name,
                            res.processed_pages,
                            res.method,
                            words,
                            t0.elapsed().as_millis()
                        );
                    }
                    Err(e) => {
                        failed += 1;
                        eprintln!("  [FAIL] {name}: {}", e.detail);
                    }
                }
            }
        }
    } else {
        println!(
            "\nTip: Create `{}` (gitignored) and drop private PDFs, scans, or Office files into it to run local real-world tests.",
            local_dir.display()
        );
    }

    println!("\nSummary: {passed} passed, {failed} failed.");
    if failed > 0 {
        Err(format!("{failed} selftest(s) failed"))
    } else {
        Ok(())
    }
}
