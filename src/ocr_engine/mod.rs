//! Local PP-OCRv4/v5/v6 ONNX inference engine with pure-Rust rotated-box perspective warping.
//!
//! Uses `ort` (`load-dynamic`) with `chunks_exact(3)` autovectorizable RGB->NCHW tensor prep,
//! SIMD resizing (`fast_image_resize`), rotating-calipers `minAreaRect` + 4-point bilinear
//! warp for tilted/skewed scans (zero OpenCV), aspect-ratio-sorted batch recognition,
//! whitespace-gutter reading-order reconstruction, and automatic idle session unloading.

mod detect;
mod geometry;
mod recognize;
mod warp;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use fast_image_resize as fr;
use image::RgbImage;
use ort::environment::{Environment, GlobalThreadPoolOptions};
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;

use crate::layout::{join_paragraph_lines, segment_reading_order, LayoutBox};
use crate::pages::{clean_markdown, round2, word_count};
use crate::types::{ConversionResult, OcrBoxOut, OcrError, PageResult};

use self::detect::run_detection;
use self::recognize::{run_angle_cls, run_recognition};
use self::warp::{decode_image_frames, extract_quad_crop, resize_rgb};

pub(crate) const MAX_IMAGE_SIDE: u32 = 3200;
pub(crate) const DET_THRESH: f32 = 0.3;
pub(crate) const DET_BOX_THRESH: f32 = 0.5;
pub(crate) const DET_UNCLIP_RATIO: f32 = 1.6;
pub(crate) const DET_MAX_CANDIDATES: usize = 1000;
pub(crate) const REC_IMG_H: u32 = 48;
pub(crate) const REC_MAX_W: u32 = 3200;
pub(crate) const REC_MIN_SCORE: f32 = 0.5;
pub(crate) const CLS_IMG_H: u32 = 48;
pub(crate) const CLS_IMG_W: u32 = 192;
pub(crate) const CLS_THRESH: f32 = 0.9;

#[derive(Debug, Clone)]
pub struct OcrEngineConfig {
    pub lib_dir: PathBuf,
    pub models_dir: PathBuf,
    pub threads: usize,
    pub det_limit_side: u32,
    pub use_angle_cls: bool,
    pub idle_unload_secs: u64,
    pub prefer_quantized: bool,
}

pub(crate) struct ScratchBuffers {
    pub visited: Vec<u8>,
    pub queue: Vec<usize>,
    pub boundary: Vec<(f32, f32)>,
    pub resizer: fr::Resizer,
    pub resize_buf: Vec<u8>,
}

impl ScratchBuffers {
    fn new() -> Self {
        Self {
            visited: Vec::new(),
            queue: Vec::with_capacity(512),
            boundary: Vec::with_capacity(256),
            resizer: fr::Resizer::new(),
            resize_buf: Vec::new(),
        }
    }
}

struct LoadedModels {
    det: Session,
    cls: Option<Session>,
    rec: Session,
    vocab: Vec<String>,
    scratch: ScratchBuffers,
}

pub struct OcrEngine {
    cfg: OcrEngineConfig,
    models: Mutex<Option<LoadedModels>>,
    loaded_flag: AtomicBool,
    last_used_epoch: AtomicU64,
}

#[derive(Debug, Clone)]
struct RecognizedBox {
    text: String,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    y_mid: f32,
    h: f32,
    conf: f32,
}

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

impl OcrEngine {
    pub fn new(cfg: OcrEngineConfig) -> Self {
        Self {
            cfg,
            models: Mutex::new(None),
            loaded_flag: AtomicBool::new(false),
            last_used_epoch: AtomicU64::new(0),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded_flag.load(Ordering::Relaxed)
    }

    /// Unload ONNX sessions if idle past `idle_unload_secs`, freeing model and arena RAM.
    pub fn maybe_unload_idle(&self) -> bool {
        if self.cfg.idle_unload_secs == 0 || !self.is_loaded() {
            return false;
        }
        let last = self.last_used_epoch.load(Ordering::Relaxed);
        if last == 0 {
            return false;
        }
        let now = unix_now();
        if now.saturating_sub(last) < self.cfg.idle_unload_secs {
            return false;
        }
        if let Ok(mut guard) = self.models.try_lock() {
            if guard.is_some() {
                *guard = None;
                self.loaded_flag.store(false, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    pub fn convert_image_bytes(
        &self,
        raw: &[u8],
        ext: &str,
        single_column: bool,
        include_boxes: bool,
    ) -> Result<ConversionResult, OcrError> {
        let frames = decode_image_frames(raw, ext)?;
        let total_frames = frames.len().max(1);
        let max_frames = frames.len().min(30);

        let mut pages_out = Vec::with_capacity(max_frames);
        let mut confs = Vec::new();

        for (i, rgb) in frames.into_iter().take(max_frames).enumerate() {
            let (md, conf, boxes) = self.ocr_rgb_image(&rgb, single_column)?;
            let md = clean_markdown(&md);
            if let Some(c) = conf {
                confs.push(c);
            }
            let chars = md.chars().count();
            let words = word_count(&md);
            pages_out.push(PageResult {
                page: i + 1,
                method: "ocr_image".to_string(),
                chars,
                words,
                confidence: conf,
                markdown: md,
                boxes: if include_boxes { Some(boxes) } else { None },
            });
        }

        let full_md = if pages_out.len() == 1 {
            pages_out[0].markdown.clone()
        } else {
            pages_out
                .iter()
                .map(|p| p.markdown.as_str())
                .collect::<Vec<_>>()
                .join("\n\n---\n\n")
        };
        let full_md = clean_markdown(&full_md);
        let avg_conf = if confs.is_empty() {
            None
        } else {
            Some(round2(confs.iter().sum::<f64>() / confs.len() as f64))
        };

        Ok(ConversionResult {
            markdown: full_md,
            processed_pages: pages_out.len(),
            pages: pages_out,
            total_pages: total_frames,
            method: "ocr_image".to_string(),
            avg_confidence: avg_conf,
            detected_ext: ext.to_string(),
            title: None,
        })
    }

    /// Run PP-OCR detection + 4-point perspective crop + optional angle cls + recognition on an RGB image.
    pub fn ocr_rgb_image(
        &self,
        input_rgb: &RgbImage,
        single_column: bool,
    ) -> Result<(String, Option<f64>, Vec<OcrBoxOut>), OcrError> {
        // 1. Guard oversized images against RAM spikes using SIMD-accelerated Lanczos3 resize
        let owned_scaled;
        let img = if input_rgb.width().max(input_rgb.height()) > MAX_IMAGE_SIDE {
            let scale = MAX_IMAGE_SIDE as f32 / input_rgb.width().max(input_rgb.height()) as f32;
            let nw = ((input_rgb.width() as f32 * scale).round() as u32).max(1);
            let nh = ((input_rgb.height() as f32 * scale).round() as u32).max(1);
            owned_scaled = resize_rgb(input_rgb, nw, nh, fr::FilterType::Lanczos3)?;
            &owned_scaled
        } else {
            input_rgb
        };

        // 2. Acquire/lazy-load ONNX sessions
        self.last_used_epoch.store(unix_now(), Ordering::Relaxed);
        let mut guard = self
            .models
            .lock()
            .map_err(|_| OcrError::internal("OCR engine lock poisoned"))?;
        if guard.is_none() {
            *guard = Some(self.load_models()?);
            self.loaded_flag.store(true, Ordering::Relaxed);
        }
        let models = guard
            .as_mut()
            .ok_or_else(|| OcrError::internal("OCR models unavailable"))?;

        // 3. Detect oriented 4-point text regions with PP-OCRv4 DBNet
        let quads = run_detection(
            &mut models.det,
            &mut models.scratch,
            img,
            self.cfg.det_limit_side,
        )?;
        if quads.is_empty() {
            self.last_used_epoch.store(unix_now(), Ordering::Relaxed);
            return Ok((String::new(), None, Vec::new()));
        }

        // 4. Rectify each tilted quad via pure-Rust 4-point perspective warp (or fast axis-aligned crop)
        let mut crops: Vec<(usize, RgbImage)> = Vec::with_capacity(quads.len());
        for (idx, q) in quads.iter().enumerate() {
            if let Some(mut crop) = extract_quad_crop(img, q) {
                // Rotate tall vertical text strips 90 deg CCW for horizontal recognition
                if crop.height() as f32 >= crop.width() as f32 * 1.5 {
                    crop = image::imageops::rotate270(&crop);
                }
                crops.push((idx, crop));
            }
        }

        // 5. Optional 180-degree orientation classifier
        if let Some(cls_sess) = models.cls.as_mut() {
            run_angle_cls(cls_sess, &mut models.scratch, &mut crops)?;
        }

        // 6. Aspect-ratio-sorted mini-batch PP-OCRv5/v6 recognition
        let rec_results =
            run_recognition(&mut models.rec, &models.vocab, &mut models.scratch, &crops)?;
        self.last_used_epoch.store(unix_now(), Ordering::Relaxed);

        let mut recognized = Vec::with_capacity(rec_results.len());
        let mut out_boxes = Vec::with_capacity(rec_results.len());
        for (orig_idx, text, conf) in rec_results {
            if text.is_empty() || conf < REC_MIN_SCORE {
                continue;
            }
            let q = &quads[orig_idx];
            out_boxes.push(OcrBoxOut {
                text: text.clone(),
                x1: q.x1,
                y1: q.y1,
                x2: q.x2,
                y2: q.y2,
                confidence: (conf * 1000.0).round() / 1000.0,
            });
            recognized.push(RecognizedBox {
                text,
                x1: q.x1,
                y1: q.y1,
                x2: q.x2,
                y2: q.y2,
                y_mid: (q.y1 + q.y2) * 0.5,
                h: (q.y2 - q.y1).max(1.0),
                conf,
            });
        }

        if recognized.is_empty() {
            return Ok((String::new(), None, Vec::new()));
        }

        // 7. Reconstruct reading-order lines & paragraphs (multi-column aware)
        let (md, avg_conf) = reconstruct_markdown(recognized, single_column);
        Ok((md, avg_conf, out_boxes))
    }

    fn load_models(&self) -> Result<LoadedModels, OcrError> {
        let lib_path = resolve_ort_lib(&self.cfg.lib_dir)?;
        let threads = self.cfg.threads;
        let env_res = ORT_ENV.get_or_init(|| {
            // Load libonnxruntime.so BEFORE constructing GlobalThreadPoolOptions (load-dynamic FFI)
            let builder = ort::init_from(&lib_path).map_err(|e| {
                format!("Failed loading ONNX Runtime ({}): {e}", lib_path.display())
            })?;
            let pool = GlobalThreadPoolOptions::default()
                .with_intra_threads(threads)
                .map_err(|e| format!("ORT global intra_threads error: {e}"))?
                .with_inter_threads(1)
                .map_err(|e| format!("ORT global inter_threads error: {e}"))?
                .with_spin_control(false)
                .map_err(|e| format!("ORT global spin_control error: {e}"))?
                .with_flush_to_zero()
                .map_err(|e| format!("ORT global flush_to_zero error: {e}"))?;
            builder
                .with_name("squiz")
                .with_global_thread_pool(pool)
                .build()
                .map_err(|e| format!("Failed building ONNX Environment: {e}"))
        });
        let env = match env_res {
            Ok(e) => e,
            Err(msg) => return Err(OcrError::internal(msg.clone())),
        };

        let det_path = resolve_model_file(
            &self.cfg.models_dir,
            "det_int8.onnx",
            "det.onnx",
            self.cfg.prefer_quantized,
        );
        let rec_path = resolve_model_file(
            &self.cfg.models_dir,
            "rec_int8.onnx",
            "rec.onnx",
            self.cfg.prefer_quantized,
        );
        let cls_path = self.cfg.models_dir.join("cls.onnx");
        let dict_path = self.cfg.models_dir.join("dict.txt");

        let det = build_session(env, &det_path)?;
        let rec = build_session(env, &rec_path)?;
        let cls = if self.cfg.use_angle_cls && cls_path.exists() {
            Some(build_session(env, &cls_path)?)
        } else {
            None
        };

        // Load dictionary from dict.txt, or fall back to ONNX embedded `character` metadata (PP-OCRv5/v6)
        let dict_raw = if dict_path.exists() {
            std::fs::read_to_string(&dict_path).map_err(|e| {
                OcrError::internal(format!("Failed reading {}: {e}", dict_path.display()))
            })?
        } else if let Ok(meta) = rec.metadata() {
            meta.custom("character").ok_or_else(|| {
                OcrError::internal(format!(
                    "Neither {} nor embedded ONNX `character` metadata found",
                    dict_path.display()
                ))
            })?
        } else {
            return Err(OcrError::internal(format!(
                "Missing dictionary file {}",
                dict_path.display()
            )));
        };

        let mut vocab = Vec::with_capacity(450);
        // Index 0 = CTC blank, 1..=N = dict lines, N+1 = space (`use_space_char=True`)
        vocab.push(String::new());
        for line in dict_raw.lines() {
            vocab.push(line.to_string());
        }
        vocab.push(" ".to_string());

        Ok(LoadedModels {
            det,
            cls,
            rec,
            vocab,
            scratch: ScratchBuffers::new(),
        })
    }
}

fn build_session(env: &Environment, path: &Path) -> Result<Session, OcrError> {
    // Share the single ONNX global thread pool across det/rec/cls (halves thread count & glibc arenas)
    // and disable CPU memory arena hoarding so variable-shape OCR tensors return to the OS.
    Session::builder(env)
        .map_err(|e| OcrError::internal(format!("ORT session builder error: {e}")))?
        .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(|e| OcrError::internal(format!("ORT CPU EP error: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| OcrError::internal(format!("ORT opt level error: {e}")))?
        .with_memory_pattern(false)
        .map_err(|e| OcrError::internal(format!("ORT memory_pattern error: {e}")))?
        .with_config_entry("session.set_denormal_as_zero", "1")
        .map_err(|e| OcrError::internal(format!("ORT denormal config error: {e}")))?
        .commit_from_file(path)
        .map_err(|e| OcrError::internal(format!("Failed loading ONNX {}: {e}", path.display())))
}

fn resolve_model_file(dir: &Path, int8_name: &str, fp32_name: &str, prefer_int8: bool) -> PathBuf {
    if prefer_int8 {
        let q = dir.join(int8_name);
        if q.exists() {
            return q;
        }
    }
    dir.join(fp32_name)
}

fn resolve_ort_lib(lib_dir: &Path) -> Result<PathBuf, OcrError> {
    let candidates = [
        lib_dir.join("libonnxruntime.so"),
        lib_dir.join("libonnxruntime.so.1"),
        PathBuf::from("/usr/lib/libonnxruntime.so"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    Err(OcrError::internal(format!(
        "libonnxruntime.so not found in {}",
        lib_dir.display()
    )))
}

fn reconstruct_markdown(boxes: Vec<RecognizedBox>, single_column: bool) -> (String, Option<f64>) {
    let conf_sum: f64 = boxes.iter().map(|b| b.conf as f64).sum();
    let avg_conf = round2((conf_sum / boxes.len() as f64) * 100.0);

    // 1. Segment into reading-order column regions via XY-Cut whitespace gutters
    let layout_boxes: Vec<LayoutBox> = boxes
        .iter()
        .enumerate()
        .map(|(id, b)| LayoutBox {
            id,
            x1: b.x1,
            y1: b.y1,
            x2: b.x2,
            y2: b.y2,
        })
        .collect();
    let regions = segment_reading_order(&layout_boxes, single_column);

    let mut all_paragraphs: Vec<String> = Vec::new();
    for region_ids in regions {
        let mut region_boxes: Vec<&RecognizedBox> = region_ids.iter().map(|&i| &boxes[i]).collect();
        region_boxes.sort_by(|a, b| {
            a.y_mid
                .total_cmp(&b.y_mid)
                .then_with(|| a.x1.total_cmp(&b.x1))
        });

        let mut lines: Vec<Vec<&RecognizedBox>> = Vec::new();
        for b in region_boxes {
            let fits_last = if let Some(last_line) = lines.last() {
                let n = last_line.len() as f32;
                let avg_mid = last_line.iter().map(|x| x.y_mid).sum::<f32>() / n;
                let avg_h = last_line.iter().map(|x| x.h).sum::<f32>() / n;
                (b.y_mid - avg_mid).abs() <= (avg_h * 0.6).max(8.0)
            } else {
                false
            };
            if fits_last {
                if let Some(last_line) = lines.last_mut() {
                    last_line.push(b);
                }
            } else {
                lines.push(vec![b]);
            }
        }

        let mut rendered_lines: Vec<(f32, f32, String)> = Vec::with_capacity(lines.len());
        for mut line in lines {
            line.sort_by(|a, b| a.x1.total_cmp(&b.x1));
            let y_top = line.iter().map(|b| b.y1).fold(f32::INFINITY, f32::min);
            let avg_h = line.iter().map(|b| b.h).sum::<f32>() / line.len() as f32;
            let text = line
                .into_iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            rendered_lines.push((y_top, avg_h, text));
        }

        let mut current_para: Vec<String> = Vec::new();
        let mut prev_y: Option<f32> = None;
        let mut prev_h: Option<f32> = None;

        for (y_top, h, text) in rendered_lines {
            if let (Some(py), Some(ph)) = (prev_y, prev_h) {
                let gap = y_top - (py + ph);
                if gap > (ph * 0.9).max(14.0) && !current_para.is_empty() {
                    all_paragraphs.push(join_paragraph_lines(&current_para));
                    current_para.clear();
                }
            }
            current_para.push(text);
            prev_y = Some(y_top);
            prev_h = Some(h);
        }
        if !current_para.is_empty() {
            all_paragraphs.push(join_paragraph_lines(&current_para));
        }
    }

    let md = all_paragraphs
        .into_iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");

    (md, Some(avg_conf))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
