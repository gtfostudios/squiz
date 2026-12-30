//! Runtime downloader for pinned ONNX Runtime, PDFium, and PP-OCRv4/v5 language models
//! with SHA-256 verification before extracting or writing to disk.

use bytes::BytesMut;
use sqwsh::http::{HttpDecodeLimits, HttpDecoder, HttpEncoding};
use std::io::{Cursor, Read};
use std::path::Path;
use std::time::Duration;

use crate::sha256_hex;

pub const ORT_VERSION: &str = "1.31.1";
pub const PDFIUM_VERSION: &str = "chromium/8230";

#[derive(Debug, Clone)]
pub struct DownloadSpec {
    pub name: &'static str,
    pub url: String,
    pub sha256: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct SetupPlan {
    pub ort: DownloadSpec,
    pub pdfium: DownloadSpec,
    pub model_downloads: Vec<DownloadSpec>,
}

pub fn build_setup_plan(arch: &str, lang: &str) -> Result<SetupPlan, String> {
    let (ort_arch, ort_sha, pdfium_arch, pdfium_sha) = match arch {
        "x86_64" => (
            "x64",
            "c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9",
            "x64",
            "c6574db9540041abed514ec5ab51a764a281b9c36bee764b81397ac39ead63a8",
        ),
        "aarch64" => (
            "aarch64",
            "5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78",
            "arm64",
            "2aa7b6864f8640a3d529ccbb9658c57c43a95eb311e0e6eafcf663dd44ae5842",
        ),
        other => {
            return Err(format!(
                "Unsupported CPU architecture '{other}' for automated Linux downloads (supported: x86_64, aarch64)."
            ));
        }
    };

    let (rec_url, rec_sha, dict_url, dict_sha) = match lang.trim().to_ascii_lowercase().as_str() {
        "en" | "english" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx",
            Some("4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7"),
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt",
            Some("e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6"),
        ),
        "latin" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/rec.onnx",
            None,
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/dict.txt",
            None,
        ),
        "cjk" | "ch" | "chinese" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/rec.onnx",
            None,
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/dict.txt",
            None,
        ),
        "cyrillic" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/cyrillic/rec.onnx",
            None,
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/cyrillic/dict.txt",
            None,
        ),
        "arabic" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/arabic/rec.onnx",
            None,
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/arabic/dict.txt",
            None,
        ),
        other => {
            return Err(format!(
                "Unsupported language pack '{other}' (supported: en, latin, cjk, cyrillic, arabic)."
            ));
        }
    };

    let models = vec![
        DownloadSpec {
            name: "det.onnx",
            url: "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx".to_string(),
            sha256: Some("d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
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
            name: "libonnxruntime.so",
            url: format!(
                "https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-linux-{ort_arch}-{ORT_VERSION}.tgz"
            ),
            sha256: Some(ort_sha),
        },
        pdfium: DownloadSpec {
            name: "libpdfium.so",
            url: format!(
                "https://github.com/bblanchon/pdfium-binaries/releases/download/{PDFIUM_VERSION}/pdfium-linux-{pdfium_arch}.tgz"
            ),
            sha256: Some(pdfium_sha),
        },
        model_downloads: models,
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

pub async fn run_setup(
    base_dir: &Path,
    lang: &str,
    skip_libs: bool,
    skip_models: bool,
    dry_run: bool,
    force: bool,
    allow_unverified: bool,
) -> Result<(), String> {
    let plan = build_setup_plan(std::env::consts::ARCH, lang)?;
    let lib_dir = base_dir.join("lib");
    let models_dir = base_dir.join("models");

    println!(
        "squiz setup (arch={}, lang={}, pdfium={PDFIUM_VERSION})",
        std::env::consts::ARCH,
        lang
    );
    println!("  lib_dir   : {}", lib_dir.display());
    println!("  models_dir: {}", models_dir.display());

    if dry_run {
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

    if !skip_libs {
        let ort_so = lib_dir.join("libonnxruntime.so");
        if force || !ort_so.exists() {
            println!("Downloading ONNX Runtime v{ORT_VERSION}...");
            let bytes = download_bytes(&client, &plan.ort.url).await?;
            verify_sha256(plan.ort.name, &bytes, plan.ort.sha256, allow_unverified)?;
            extract_so_from_tgz(&bytes, "libonnxruntime.so.", &lib_dir, "libonnxruntime.so")?;
            println!("  Installed {} (SHA-256 verified)", ort_so.display());
        } else {
            println!(
                "  Skipping ONNX Runtime (already present at {})",
                ort_so.display()
            );
        }

        let pdfium_so = lib_dir.join("libpdfium.so");
        if force || !pdfium_so.exists() {
            println!("Downloading PDFium ({PDFIUM_VERSION})...");
            let bytes = download_bytes(&client, &plan.pdfium.url).await?;
            verify_sha256(
                plan.pdfium.name,
                &bytes,
                plan.pdfium.sha256,
                allow_unverified,
            )?;
            extract_so_from_tgz(&bytes, "libpdfium.so", &lib_dir, "libpdfium.so")?;
            println!("  Installed {} (SHA-256 verified)", pdfium_so.display());
        } else {
            println!(
                "  Skipping PDFium (already present at {})",
                pdfium_so.display()
            );
        }
    }

    if !skip_models {
        for spec in &plan.model_downloads {
            let dest = models_dir.join(spec.name);
            if !force && dest.exists() {
                println!("  Skipping {} (already present)", spec.name);
                continue;
            }
            println!("Downloading {}...", spec.name);
            let bytes = download_bytes(&client, &spec.url).await?;
            verify_sha256(spec.name, &bytes, spec.sha256, allow_unverified)?;
            atomic_write(&dest, &bytes)?;
            println!(
                "  Installed {} ({:.2} MiB)",
                dest.display(),
                bytes.len() as f64 / 1_048_576.0
            );
        }
    }

    println!(
        "\nSetup complete! Test with: squiz selftest --lib-dir {} --models-dir {}",
        lib_dir.display(),
        models_dir.display()
    );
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
        let x64 = build_setup_plan("x86_64", "en").expect("x86_64 plan");
        assert!(x64.ort.url.contains("linux-x64"));
        assert!(x64.ort.sha256.is_some());
        assert!(x64.pdfium.url.contains(PDFIUM_VERSION));
        assert!(x64.pdfium.url.contains("linux-x64"));
        assert!(x64.pdfium.sha256.is_some());
        assert_eq!(x64.model_downloads.len(), 4);
        assert!(x64.model_downloads.iter().all(|m| m.sha256.is_some()));

        let arm_latin = build_setup_plan("aarch64", "latin").expect("aarch64 latin plan");
        assert!(arm_latin.ort.url.contains("linux-aarch64"));
        assert!(arm_latin.pdfium.url.contains("linux-arm64"));
        assert!(arm_latin.model_downloads[1].url.contains("/latin/"));
        assert!(arm_latin.model_downloads[1].sha256.is_none());

        assert!(build_setup_plan("mips64", "en").is_err());
        assert!(build_setup_plan("x86_64", "klingon").is_err());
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
