//! Runtime downloader for pinned ONNX Runtime, PDFium, and PP-OCRv4/v5/v6 language models
//! with SHA-256 verification before extracting or writing to disk.

use bytes::BytesMut;
use sqwsh::http::{HttpDecodeLimits, HttpDecoder, HttpEncoding};
use sqwsh::zip_mem::{read_zip_matching_bounded, ZipMemLimits};
use std::io::{Cursor, Read};
use std::path::Path;
use std::time::Duration;

use crate::ai_render::{render_setup_ai, SetupArtifactAiRow};
use crate::sha256_hex;

pub const ORT_VERSION: &str = "1.31.1";
pub const PDFIUM_VERSION: &str = "chromium/8230";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveFormat {
    Tgz,
    Zip,
}

#[derive(Debug, Clone)]
pub struct DownloadSpec {
    pub name: &'static str,
    pub url: String,
    pub sha256: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct SetupPlan {
    pub ort: DownloadSpec,
    pub ort_archive: ArchiveFormat,
    pub ort_entry_prefix: &'static str,
    pub pdfium: DownloadSpec,
    pub pdfium_archive: ArchiveFormat,
    pub pdfium_entry_prefix: &'static str,
    pub model_downloads: Vec<DownloadSpec>,
    /// True when the `dict.txt` download points at a PaddleOCR `inference.yml` whose
    /// `character_dict:` list must be extracted into newline-delimited `dict.txt`.
    pub extract_dict_from_yml: bool,
}

pub fn build_setup_plan(arch: &str, lang: &str) -> Result<SetupPlan, String> {
    build_setup_plan_for_os(std::env::consts::OS, arch, lang)
}

pub fn build_setup_plan_for_os(os: &str, arch: &str, lang: &str) -> Result<SetupPlan, String> {
    let (
        ort_name,
        ort_url,
        ort_sha,
        ort_archive,
        ort_entry_prefix,
        pdfium_name,
        pdfium_url,
        pdfium_sha,
        pdfium_archive,
        pdfium_entry_prefix,
    ) = match (os, arch) {
        ("linux", "x86_64") => (
            "libonnxruntime.so",
            format!(
                "https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-linux-x64-{ORT_VERSION}.tgz"
            ),
            "c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9",
            ArchiveFormat::Tgz,
            "libonnxruntime.so.",
            "libpdfium.so",
            format!(
                "https://github.com/bblanchon/pdfium-binaries/releases/download/{PDFIUM_VERSION}/pdfium-linux-x64.tgz"
            ),
            "c6574db9540041abed514ec5ab51a764a281b9c36bee764b81397ac39ead63a8",
            ArchiveFormat::Tgz,
            "libpdfium.so",
        ),
        ("linux", "aarch64") => (
            "libonnxruntime.so",
            format!(
                "https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-linux-aarch64-{ORT_VERSION}.tgz"
            ),
            "5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78",
            ArchiveFormat::Tgz,
            "libonnxruntime.so.",
            "libpdfium.so",
            format!(
                "https://github.com/bblanchon/pdfium-binaries/releases/download/{PDFIUM_VERSION}/pdfium-linux-arm64.tgz"
            ),
            "2aa7b6864f8640a3d529ccbb9658c57c43a95eb311e0e6eafcf663dd44ae5842",
            ArchiveFormat::Tgz,
            "libpdfium.so",
        ),
        ("windows", "x86_64") => (
            "onnxruntime.dll",
            format!(
                "https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-win-x64-{ORT_VERSION}.zip"
            ),
            "5869e26bb25314375f2d5ef1877e3ea06b1543d6c710e6e4a1ec2f7177ab4b2c",
            ArchiveFormat::Zip,
            "onnxruntime.dll",
            "pdfium.dll",
            format!(
                "https://github.com/bblanchon/pdfium-binaries/releases/download/{PDFIUM_VERSION}/pdfium-win-x64.tgz"
            ),
            "87e9e231c61305fb571cd18e2fa19f9d95a2f3604bd2214a82153da9bfaebdfa",
            ArchiveFormat::Tgz,
            "pdfium.dll",
        ),
        (other_os, other_arch) => {
            return Err(format!(
                "Unsupported platform '{other_os}/{other_arch}' for automated setup downloads (supported: linux/x86_64, linux/aarch64, windows/x86_64)."
            ));
        }
    };

    let (det_url, det_sha, rec_url, rec_sha, dict_url, dict_sha, extract_dict_from_yml) =
        match lang.trim().to_ascii_lowercase().as_str() {
            "en" | "english" => (
                "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                Some("d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx",
                Some("4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt",
                Some("e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6"),
                false,
            ),
            "latin" => (
                "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                Some("d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/rec.onnx",
                Some("614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/dict.txt",
                Some("3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff"),
                false,
            ),
            "cjk" | "ch" | "chinese" => (
                "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                Some("d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/rec.onnx",
                Some("26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/dict.txt",
                Some("d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"),
                false,
            ),
            "cyrillic" | "eslav" => (
                "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                Some("d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/eslav/rec.onnx",
                Some("dc6bf0e855247decce214ba6dae5bc135fa0ad725a5918a7fcfb59fad6c9cdee"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/eslav/dict.txt",
                Some("3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb"),
                false,
            ),
            "arabic" => (
                "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                Some("d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/arabic/rec.onnx",
                Some("7982d371612785238fd99080cff36354deaec84fdc6ff7da9c82af4243fa0c9a"),
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/arabic/dict.txt",
                Some("637c27c88512c22089bef927b34ada08f748dc132ac70facd68d8202384c2726"),
                false,
            ),
            "v6" | "ppocrv6" | "multilingual" => (
                "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx",
                Some("d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"),
                "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.onnx",
                Some("5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"),
                "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.yml",
                Some("ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1"),
                true,
            ),
            other => {
                return Err(format!(
                    "Unsupported language pack '{other}' (supported: en, latin, cjk, cyrillic, arabic, v6)."
                ));
            }
        };

    let models = vec![
        DownloadSpec {
            name: "det.onnx",
            url: det_url.to_string(),
            sha256: det_sha,
        },
        DownloadSpec {
            name: "rec.onnx",
            url: rec_url.to_string(),
            sha256: rec_sha,
        },
        DownloadSpec {
            name: "cls.onnx",
            url: "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv3/ch_ppocr_mobile_v2.0_cls_train.onnx".to_string(),
            sha256: Some("70581b300b83babd9e0dd1d7d74c5b006869e8796da277a70c2e405bf9d77c82"),
        },
        DownloadSpec {
            name: "dict.txt",
            url: dict_url.to_string(),
            sha256: dict_sha,
        },
    ];

    Ok(SetupPlan {
        ort: DownloadSpec {
            name: ort_name,
            url: ort_url,
            sha256: Some(ort_sha),
        },
        ort_archive,
        ort_entry_prefix,
        pdfium: DownloadSpec {
            name: pdfium_name,
            url: pdfium_url,
            sha256: Some(pdfium_sha),
        },
        pdfium_archive,
        pdfium_entry_prefix,
        model_downloads: models,
        extract_dict_from_yml,
    })
}

/// Verify downloaded bytes against an optional pinned SHA-256 hex digest.
/// Rejects checksum mismatches unconditionally; rejects unpinned artifacts unless `allow_unverified` is set.
pub fn verify_sha256(
    name: &str,
    bytes: &[u8],
    expected: Option<&str>,
    allow_unverified: bool,
) -> Result<(), String> {
    match expected {
        Some(want) => {
            let got = sha256_hex(bytes);
            if got.eq_ignore_ascii_case(want) {
                Ok(())
            } else {
                Err(format!(
                    "SHA-256 mismatch for {name}: expected {want}, got {got}"
                ))
            }
        }
        None if allow_unverified => {
            eprintln!("  [WARN] Skipping SHA-256 verification for unpinned artifact {name}");
            Ok(())
        }
        None => Err(format!(
            "No pinned SHA-256 digest for {name} (re-run with --allow-unverified to accept unpinned language pack files)"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn run_setup(
    base_dir: &Path,
    lang: &str,
    skip_libs: bool,
    skip_models: bool,
    dry_run: bool,
    force: bool,
    allow_unverified: bool,
    as_ai: bool,
) -> Result<(), String> {
    let plan = build_setup_plan(std::env::consts::ARCH, lang)?;
    let lib_dir = base_dir.join("lib");
    let models_dir = base_dir.join("models");

    if dry_run {
        if as_ai {
            let mut rows = Vec::new();
            if !skip_libs {
                rows.push(SetupArtifactAiRow {
                    kind: "lib",
                    name: plan.ort.name.to_string(),
                    sha256_pinned: plan.ort.sha256.is_some(),
                    status: "planned",
                    url: plan.ort.url.clone(),
                });
                rows.push(SetupArtifactAiRow {
                    kind: "lib",
                    name: plan.pdfium.name.to_string(),
                    sha256_pinned: plan.pdfium.sha256.is_some(),
                    status: "planned",
                    url: plan.pdfium.url.clone(),
                });
            }
            if !skip_models {
                for spec in &plan.model_downloads {
                    rows.push(SetupArtifactAiRow {
                        kind: "model",
                        name: spec.name.to_string(),
                        sha256_pinned: spec.sha256.is_some(),
                        status: "planned",
                        url: spec.url.clone(),
                    });
                }
            }
            print!(
                "{}",
                render_setup_ai(
                    true,
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    lang,
                    &base_dir.display().to_string(),
                    ORT_VERSION,
                    PDFIUM_VERSION,
                    &rows,
                )
            );
            return Ok(());
        }

        println!(
            "squiz setup (arch={}, lang={}, pdfium={PDFIUM_VERSION})",
            std::env::consts::ARCH,
            lang
        );
        println!("  lib_dir   : {}", lib_dir.display());
        println!("  models_dir: {}", models_dir.display());
        println!("\n[DRY RUN] Planned downloads:");
        if !skip_libs {
            println!("  - ONNX Runtime -> {}", plan.ort.url);
            println!("  - PDFium       -> {}", plan.pdfium.url);
        }
        if !skip_models {
            for spec in &plan.model_downloads {
                let tag = if spec.sha256.is_some() {
                    "sha256-pinned"
                } else {
                    "unpinned"
                };
                println!("  - {:<12} [{tag}] -> {}", spec.name, spec.url);
            }
        }
        return Ok(());
    }

    if !as_ai {
        println!(
            "squiz setup (arch={}, lang={}, pdfium={PDFIUM_VERSION})",
            std::env::consts::ARCH,
            lang
        );
        println!("  lib_dir   : {}", lib_dir.display());
        println!("  models_dir: {}", models_dir.display());
    }

    if !skip_libs {
        std::fs::create_dir_all(&lib_dir)
            .map_err(|e| format!("Failed creating {}: {e}", lib_dir.display()))?;
    }
    if !skip_models {
        std::fs::create_dir_all(&models_dir)
            .map_err(|e| format!("Failed creating {}: {e}", models_dir.display()))?;
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .user_agent("squiz-setup/0.4")
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut ai_rows = Vec::new();

    if !skip_libs {
        let ort_dest = lib_dir.join(plan.ort.name);
        if force || !ort_dest.exists() {
            if !as_ai {
                println!("Downloading ONNX Runtime v{ORT_VERSION}...");
            }
            let bytes = download_bytes(&client, &plan.ort.url).await?;
            verify_sha256(plan.ort.name, &bytes, plan.ort.sha256, allow_unverified)?;
            extract_lib_from_archive(
                plan.ort_archive,
                &bytes,
                plan.ort_entry_prefix,
                &lib_dir,
                plan.ort.name,
            )?;
            if !as_ai {
                println!("  Installed {} (SHA-256 verified)", ort_dest.display());
            }
            ai_rows.push(SetupArtifactAiRow {
                kind: "lib",
                name: plan.ort.name.to_string(),
                sha256_pinned: plan.ort.sha256.is_some(),
                status: "installed",
                url: plan.ort.url.clone(),
            });
        } else {
            if !as_ai {
                println!(
                    "  Skipping ONNX Runtime (already present at {})",
                    ort_dest.display()
                );
            }
            ai_rows.push(SetupArtifactAiRow {
                kind: "lib",
                name: plan.ort.name.to_string(),
                sha256_pinned: plan.ort.sha256.is_some(),
                status: "present",
                url: plan.ort.url.clone(),
            });
        }

        let pdfium_dest = lib_dir.join(plan.pdfium.name);
        if force || !pdfium_dest.exists() {
            if !as_ai {
                println!("Downloading PDFium ({PDFIUM_VERSION})...");
            }
            let bytes = download_bytes(&client, &plan.pdfium.url).await?;
            verify_sha256(
                plan.pdfium.name,
                &bytes,
                plan.pdfium.sha256,
                allow_unverified,
            )?;
            extract_lib_from_archive(
                plan.pdfium_archive,
                &bytes,
                plan.pdfium_entry_prefix,
                &lib_dir,
                plan.pdfium.name,
            )?;
            if !as_ai {
                println!("  Installed {} (SHA-256 verified)", pdfium_dest.display());
            }
            ai_rows.push(SetupArtifactAiRow {
                kind: "lib",
                name: plan.pdfium.name.to_string(),
                sha256_pinned: plan.pdfium.sha256.is_some(),
                status: "installed",
                url: plan.pdfium.url.clone(),
            });
        } else {
            if !as_ai {
                println!(
                    "  Skipping PDFium (already present at {})",
                    pdfium_dest.display()
                );
            }
            ai_rows.push(SetupArtifactAiRow {
                kind: "lib",
                name: plan.pdfium.name.to_string(),
                sha256_pinned: plan.pdfium.sha256.is_some(),
                status: "present",
                url: plan.pdfium.url.clone(),
            });
        }
    }

    if !skip_models {
        for spec in &plan.model_downloads {
            let dest = models_dir.join(spec.name);
            if !force && dest.exists() {
                if !as_ai {
                    println!("  Skipping {} (already present)", spec.name);
                }
                ai_rows.push(SetupArtifactAiRow {
                    kind: "model",
                    name: spec.name.to_string(),
                    sha256_pinned: spec.sha256.is_some(),
                    status: "present",
                    url: spec.url.clone(),
                });
                continue;
            }
            if !as_ai {
                println!("Downloading {}...", spec.name);
            }
            let bytes = download_bytes(&client, &spec.url).await?;
            verify_sha256(spec.name, &bytes, spec.sha256, allow_unverified)?;
            if spec.name == "dict.txt" && plan.extract_dict_from_yml {
                let yml = std::str::from_utf8(&bytes)
                    .map_err(|e| format!("Invalid UTF-8 in inference.yml: {e}"))?;
                let dict_text = extract_paddle_yml_dict(yml)?;
                atomic_write(&dest, dict_text.as_bytes())?;
                if !as_ai {
                    println!(
                        "  Installed {} ({} tokens extracted from inference.yml)",
                        dest.display(),
                        dict_text.lines().count()
                    );
                }
            } else {
                atomic_write(&dest, &bytes)?;
                if !as_ai {
                    println!(
                        "  Installed {} ({:.2} MiB)",
                        dest.display(),
                        bytes.len() as f64 / 1_048_576.0
                    );
                }
            }
            ai_rows.push(SetupArtifactAiRow {
                kind: "model",
                name: spec.name.to_string(),
                sha256_pinned: spec.sha256.is_some(),
                status: "installed",
                url: spec.url.clone(),
            });
        }
    }

    if as_ai {
        print!(
            "{}",
            render_setup_ai(
                false,
                std::env::consts::OS,
                std::env::consts::ARCH,
                lang,
                &base_dir.display().to_string(),
                ORT_VERSION,
                PDFIUM_VERSION,
                &ai_rows,
            )
        );
    } else {
        println!(
            "\nSetup complete! Test with: squiz selftest --lib-dir {} --models-dir {}",
            lib_dir.display(),
            models_dir.display()
        );
    }
    Ok(())
}

async fn download_bytes(client: &reqwest::Client, url: &str) -> Result<Vec<u8>, String> {
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Download failed ({url}): {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "Download returned HTTP {} for {url}",
            resp.status()
        ));
    }
    resp.bytes()
        .await
        .map(|b| b.to_vec())
        .map_err(|e| format!("Download body error ({url}): {e}"))
}

fn extract_lib_from_archive(
    format: ArchiveFormat,
    archive_bytes: &[u8],
    name_prefix: &str,
    dest_dir: &Path,
    dest_filename: &str,
) -> Result<(), String> {
    match format {
        ArchiveFormat::Tgz => {
            extract_so_from_tgz(archive_bytes, name_prefix, dest_dir, dest_filename)
        }
        ArchiveFormat::Zip => {
            extract_lib_from_zip(archive_bytes, name_prefix, dest_dir, dest_filename)
        }
    }
}

fn extract_lib_from_zip(
    zip_bytes: &[u8],
    name_prefix: &str,
    dest_dir: &Path,
    dest_filename: &str,
) -> Result<(), String> {
    // Bomb-capped ZIP extraction via `sqwsh` (avoids adding an extra zip crate for Windows archives)
    let limits = ZipMemLimits {
        max_entry_bytes: 256 * 1024 * 1024,
        max_total_bytes: 256 * 1024 * 1024,
        max_entries: 4096,
        max_ratio: 100.0,
    };
    let needle = name_prefix.to_ascii_lowercase();
    let entries = read_zip_matching_bounded(
        zip_bytes,
        |entry_path| {
            let fname = entry_path.rsplit(['/', '\\']).next().unwrap_or(entry_path);
            let lower = fname.to_ascii_lowercase();
            lower == needle || lower.starts_with(&needle)
        },
        limits,
    )
    .map_err(|e| format!("Failed reading zip archive: {e}"))?;

    let (_, bytes) = entries
        .into_iter()
        .next()
        .ok_or_else(|| format!("Zip archive did not contain a file matching '{name_prefix}'"))?;
    let target = dest_dir.join(dest_filename);
    atomic_write(&target, &bytes)
}

/// Extract newline-delimited `dict.txt` tokens from a PP-OCRv6 `inference.yml` `character_dict:` list.
pub fn extract_paddle_yml_dict(yml: &str) -> Result<String, String> {
    let mut in_dict = false;
    let mut out = String::new();
    let mut count = 0usize;

    for raw_line in yml.lines() {
        let trimmed = raw_line.trim();
        if !in_dict {
            if trimmed == "character_dict:" {
                in_dict = true;
            }
            continue;
        }
        if let Some(rest) = raw_line.strip_prefix("  - ") {
            let token = unquote_yaml_scalar(rest);
            out.push_str(&token);
            out.push('\n');
            count += 1;
        } else if !raw_line.starts_with("  ") && !trimmed.is_empty() {
            break;
        }
    }

    if count == 0 {
        return Err("No `character_dict:` entries found in inference.yml".to_string());
    }
    Ok(out)
}

fn unquote_yaml_scalar(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return raw[1..raw.len() - 1].replace("''", "'");
    }
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        let inner = &raw[1..raw.len() - 1];
        let mut s = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('"') => s.push('"'),
                    Some('\\') => s.push('\\'),
                    Some('n') => s.push('\n'),
                    Some('t') => s.push('\t'),
                    Some(other) => {
                        s.push('\\');
                        s.push(other);
                    }
                    None => s.push('\\'),
                }
            } else {
                s.push(c);
            }
        }
        return s;
    }
    raw.to_string()
}

fn extract_so_from_tgz(
    tgz_bytes: &[u8],
    name_prefix: &str,
    dest_dir: &Path,
    dest_filename: &str,
) -> Result<(), String> {
    // Bomb-capped gzip decompression via `sqwsh` (uses `zlib-rs` with hardware CRC/CLMUL)
    let limits = HttpDecodeLimits {
        max_output_bytes: 256 * 1024 * 1024,
        max_ratio: 100.0,
        ratio_grace_bytes: 16 * 1024 * 1024,
    };
    let mut decoder = HttpDecoder::new(HttpEncoding::Gzip, limits)
        .map_err(|e| format!("Failed initializing gzip decoder: {e}"))?;
    let mut tar_bytes = BytesMut::with_capacity(tgz_bytes.len().saturating_mul(2));
    for chunk in tgz_bytes.chunks(64 * 1024) {
        decoder
            .push_chunk(chunk, &mut tar_bytes)
            .map_err(|e| format!("Failed decompressing tar.gz archive: {e}"))?;
    }
    decoder
        .finish(&mut tar_bytes)
        .map_err(|e| format!("Failed finishing tar.gz decompression: {e}"))?;

    let mut archive = tar::Archive::new(Cursor::new(tar_bytes.as_ref()));
    let entries = archive
        .entries()
        .map_err(|e| format!("Failed reading tar.gz entries: {e}"))?;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("Tar entry error: {e}"))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry
            .path()
            .map_err(|e| format!("Tar path error: {e}"))?
            .into_owned();
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if fname == name_prefix || fname.starts_with(name_prefix) {
            let mut out = Vec::new();
            entry
                .read_to_end(&mut out)
                .map_err(|e| format!("Failed extracting {fname}: {e}"))?;
            let target = dest_dir.join(dest_filename);
            atomic_write(&target, &out)?;
            return Ok(());
        }
    }

    Err(format!(
        "Archive did not contain a file matching '{name_prefix}'"
    ))
}

fn atomic_write(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = dest.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("Failed writing {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, dest)
        .map_err(|e| format!("Failed moving {} to {}: {e}", tmp.display(), dest.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_plan_pins_urls_and_hashes() {
        for lang in ["en", "latin", "cjk", "cyrillic", "arabic", "v6"] {
            let x64 = build_setup_plan_for_os("linux", "x86_64", lang).expect("linux x64 plan");
            assert!(x64.ort.url.contains("linux-x64"));
            assert!(x64.ort.sha256.is_some());
            assert!(x64.pdfium.url.contains(PDFIUM_VERSION));
            assert!(x64.pdfium.url.contains("linux-x64"));
            assert!(x64.pdfium.sha256.is_some());
            assert_eq!(x64.model_downloads.len(), 4);
            assert!(
                x64.model_downloads.iter().all(|m| m.sha256.is_some()),
                "every file in lang '{lang}' must have a pinned SHA-256"
            );
        }

        let arm_cyr =
            build_setup_plan_for_os("linux", "aarch64", "cyrillic").expect("arm cyrillic");
        assert!(arm_cyr.ort.url.contains("linux-aarch64"));
        assert!(arm_cyr.pdfium.url.contains("linux-arm64"));
        assert!(arm_cyr.model_downloads[1].url.contains("/eslav/rec.onnx"));

        let v6 = build_setup_plan_for_os("linux", "x86_64", "v6").expect("v6 plan");
        assert!(v6.extract_dict_from_yml);
        assert!(v6.model_downloads[0]
            .url
            .contains("PP-OCRv6_small_det_onnx"));
        assert!(v6.model_downloads[1]
            .url
            .contains("PP-OCRv6_small_rec_onnx"));

        let win = build_setup_plan_for_os("windows", "x86_64", "en").expect("win x64 plan");
        assert_eq!(win.ort.name, "onnxruntime.dll");
        assert_eq!(win.ort_archive, ArchiveFormat::Zip);
        assert!(win.ort.url.contains("onnxruntime-win-x64"));
        assert_eq!(win.pdfium.name, "pdfium.dll");
        assert_eq!(win.pdfium_archive, ArchiveFormat::Tgz);
        assert!(win.pdfium.url.contains("pdfium-win-x64.tgz"));

        assert!(build_setup_plan_for_os("linux", "mips64", "en").is_err());
        assert!(build_setup_plan_for_os("macos", "aarch64", "en").is_err());
        assert!(build_setup_plan_for_os("linux", "x86_64", "klingon").is_err());
    }

    #[test]
    fn extracts_ppocrv6_yaml_character_dict() {
        let sample = "\
PostProcess:
  name: CTCLabelDecode
  character_dict:
  - '!'
  - '\"'
  - ''''
  - A
  - 中
NextSection:
  foo: bar
";
        let dict = extract_paddle_yml_dict(sample).expect("parse character_dict");
        assert_eq!(dict, "!\n\"\n'\nA\n中\n");
    }

    #[test]
    fn verify_sha256_enforces_digests_and_unpinned_policy() {
        let payload = b"squiz checksum test";
        let good = sha256_hex(payload);
        assert!(verify_sha256("test.bin", payload, Some(&good), false).is_ok());
        assert!(verify_sha256("test.bin", b"tampered", Some(&good), true).is_err());
        assert!(verify_sha256("lang.onnx", payload, None, false).is_err());
        assert!(verify_sha256("lang.onnx", payload, None, true).is_ok());
    }
}
