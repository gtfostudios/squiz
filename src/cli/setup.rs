//! Runtime downloader for ONNX Runtime, PDFium, and PP-OCRv4/v5 language models.

use flate2::read::GzDecoder;
use std::io::Read;
use std::path::Path;
use std::time::Duration;

pub const ORT_VERSION: &str = "1.31.1";

#[derive(Debug, Clone)]
pub struct SetupPlan {
    pub ort_url: String,
    pub pdfium_url: String,
    pub model_downloads: Vec<(&'static str, &'static str)>,
}

pub fn build_setup_plan(arch: &str, lang: &str) -> Result<SetupPlan, String> {
    let (ort_arch, pdfium_arch) = match arch {
        "x86_64" => ("x64", "x64"),
        "aarch64" => ("aarch64", "arm64"),
        other => {
            return Err(format!(
                "Unsupported CPU architecture '{other}' for automated Linux downloads (supported: x86_64, aarch64)."
            ));
        }
    };

    let (rec_url, dict_url) = match lang.trim().to_ascii_lowercase().as_str() {
        "en" | "english" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx",
            Some("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt"),
        ),
        "latin" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/rec.onnx",
            Some("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/dict.txt"),
        ),
        "cjk" | "ch" | "chinese" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/rec.onnx",
            Some("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/dict.txt"),
        ),
        "cyrillic" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/cyrillic/rec.onnx",
            Some("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/cyrillic/dict.txt"),
        ),
        "arabic" => (
            "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/arabic/rec.onnx",
            Some("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/arabic/dict.txt"),
        ),
        other => {
            return Err(format!(
                "Unsupported language pack '{other}' (supported: en, latin, cjk, cyrillic, arabic)."
            ));
        }
    };

    let mut models = vec![
        (
            "det.onnx",
            "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
        ),
        ("rec.onnx", rec_url),
        (
            "cls.onnx",
            "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv3/ch_ppocr_mobile_v2.0_cls_train.onnx",
        ),
    ];
    if let Some(d_url) = dict_url {
        models.push(("dict.txt", d_url));
    }

    Ok(SetupPlan {
        ort_url: format!(
            "https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-linux-{ort_arch}-{ORT_VERSION}.tgz"
        ),
        pdfium_url: format!(
            "https://github.com/bblanchon/pdfium-binaries/releases/latest/download/pdfium-linux-{pdfium_arch}.tgz"
        ),
        model_downloads: models,
    })
}

pub async fn run_setup(
    base_dir: &Path,
    lang: &str,
    skip_libs: bool,
    skip_models: bool,
    dry_run: bool,
    force: bool,
) -> Result<(), String> {
    let plan = build_setup_plan(std::env::consts::ARCH, lang)?;
    let lib_dir = base_dir.join("lib");
    let models_dir = base_dir.join("models");

    println!(
        "squiz setup (arch={}, lang={})",
        std::env::consts::ARCH,
        lang
    );
    println!("  lib_dir   : {}", lib_dir.display());
    println!("  models_dir: {}", models_dir.display());

    if dry_run {
        println!("\n[DRY RUN] Planned downloads:");
        if !skip_libs {
            println!("  - ONNX Runtime -> {}", plan.ort_url);
            println!("  - PDFium       -> {}", plan.pdfium_url);
        }
        if !skip_models {
            for (name, url) in &plan.model_downloads {
                println!("  - {name:<12} -> {url}");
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
            let bytes = download_bytes(&client, &plan.ort_url).await?;
            extract_so_from_tgz(&bytes, "libonnxruntime.so.", &lib_dir, "libonnxruntime.so")?;
            println!("  Installed {}", ort_so.display());
        } else {
            println!(
                "  Skipping ONNX Runtime (already present at {})",
                ort_so.display()
            );
        }

        let pdfium_so = lib_dir.join("libpdfium.so");
        if force || !pdfium_so.exists() {
            println!("Downloading PDFium...");
            let bytes = download_bytes(&client, &plan.pdfium_url).await?;
            extract_so_from_tgz(&bytes, "libpdfium.so", &lib_dir, "libpdfium.so")?;
            println!("  Installed {}", pdfium_so.display());
        } else {
            println!(
                "  Skipping PDFium (already present at {})",
                pdfium_so.display()
            );
        }
    }

    if !skip_models {
        for (name, url) in &plan.model_downloads {
            let dest = models_dir.join(name);
            if !force && dest.exists() {
                println!("  Skipping {name} (already present)");
                continue;
            }
            println!("Downloading {name}...");
            let bytes = download_bytes(&client, url).await?;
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
    let gz = GzDecoder::new(tgz_bytes);
    let mut archive = tar::Archive::new(gz);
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
    fn setup_plan_supports_arches_and_languages() {
        let x64 = build_setup_plan("x86_64", "en").expect("x86_64 plan");
        assert!(x64.ort_url.contains("linux-x64"));
        assert!(x64.pdfium_url.contains("linux-x64"));
        assert_eq!(x64.model_downloads.len(), 4);

        let arm_latin = build_setup_plan("aarch64", "latin").expect("aarch64 latin plan");
        assert!(arm_latin.ort_url.contains("linux-aarch64"));
        assert!(arm_latin.pdfium_url.contains("linux-arm64"));
        assert!(arm_latin.model_downloads[1].1.contains("/latin/"));

        assert!(build_setup_plan("mips64", "en").is_err());
        assert!(build_setup_plan("x86_64", "klingon").is_err());
    }
}
