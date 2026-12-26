//! Local English PP-OCRv4 (det) + Mobile Cls + PP-OCRv5 (English rec) ONNX inference engine.
//! Uses `ort` (`load-dynamic`) with zero-copy RGB->NCHW tensor prep, SIMD resizing (`fast_image_resize`),
//! aspect-ratio-sorted batch recognition, and automatic idle session unloading to save RAM.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use fast_image_resize as fr;
use image::codecs::gif::GifDecoder;
use image::{AnimationDecoder, DynamicImage, ImageDecoder, ImageReader, RgbImage};
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::pages::{clean_markdown, round2, word_count};
use crate::types::{ConversionResult, OcrError, PageResult};

const MAX_IMAGE_SIDE: u32 = 3200;
const DET_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.5;
const DET_UNCLIP_X: f32 = 1.6;
const DET_UNCLIP_Y: f32 = 1.5;
const DET_MAX_CANDIDATES: usize = 1000;
const REC_IMG_H: u32 = 48;
const REC_MAX_W: u32 = 3200;
const REC_MIN_SCORE: f32 = 0.5;
const CLS_IMG_H: u32 = 48;
const CLS_IMG_W: u32 = 192;
const CLS_THRESH: f32 = 0.9;

#[derive(Debug, Clone)]
pub struct OcrEngineConfig {
    pub lib_dir: PathBuf,
    pub models_dir: PathBuf,
    pub threads: usize,
    pub det_limit_side: u32,
    pub use_angle_cls: bool,
    pub idle_unload_secs: u64,
}

struct LoadedModels {
    det: Session,
    cls: Option<Session>,
    rec: Session,
    vocab: Vec<String>,
}

pub struct OcrEngine {
    cfg: OcrEngineConfig,
    models: Mutex<Option<LoadedModels>>,
    loaded_flag: AtomicBool,
    last_used_epoch: AtomicU64,
}

#[derive(Debug, Clone)]
struct TextBox {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

#[derive(Debug, Clone)]
struct RecognizedBox {
    text: String,
    x: f32,
    y: f32,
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

    pub fn convert_image_bytes(&self, raw: &[u8], ext: &str) -> Result<ConversionResult, OcrError> {
        let frames = decode_image_frames(raw, ext)?;
        let total_frames = frames.len().max(1);
        let max_frames = frames.len().min(30);

        let mut pages_out = Vec::with_capacity(max_frames);
        let mut confs = Vec::new();

        for (i, rgb) in frames.into_iter().take(max_frames).enumerate() {
            let (md, conf) = self.ocr_rgb_image(&rgb)?;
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

    /// Run PP-OCRv4 detection + optional angle cls + PP-OCRv5 English recognition on an RGB image.
    pub fn ocr_rgb_image(&self, input_rgb: &RgbImage) -> Result<(String, Option<f64>), OcrError> {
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

        // 3. Detect text regions with PP-OCRv4 DBNet
        let boxes = run_detection(&mut models.det, img, self.cfg.det_limit_side)?;
        if boxes.is_empty() {
            self.last_used_epoch.store(unix_now(), Ordering::Relaxed);
            return Ok((String::new(), None));
        }

        // 4. Crop regions directly from full-res RGB image (no PNG round-trip)
        let mut crops: Vec<(usize, RgbImage)> = Vec::with_capacity(boxes.len());
        for (idx, b) in boxes.iter().enumerate() {
            let x1 = (b.x1.floor() as i32 - 2).clamp(0, img.width() as i32 - 1) as u32;
            let y1 = (b.y1.floor() as i32 - 2).clamp(0, img.height() as i32 - 1) as u32;
            let x2 = (b.x2.ceil() as i32 + 2).clamp(1, img.width() as i32) as u32;
            let y2 = (b.y2.ceil() as i32 + 2).clamp(1, img.height() as i32) as u32;
            if x2 <= x1 + 1 || y2 <= y1 + 1 {
                continue;
            }
            let cw = x2 - x1;
            let ch = y2 - y1;
            let mut crop = image::imageops::crop_imm(img, x1, y1, cw, ch).to_image();
            // Rotate tall vertical text strips 90 deg CCW for horizontal recognition
            if ch as f32 >= cw as f32 * 1.5 {
                crop = image::imageops::rotate270(&crop);
            }
            crops.push((idx, crop));
        }

        // 5. Optional 180-degree orientation classifier
        if let Some(cls_sess) = models.cls.as_mut() {
            run_angle_cls(cls_sess, &mut crops)?;
        }

        // 6. Aspect-ratio-sorted mini-batch English PP-OCRv5 recognition
        let rec_results = run_recognition(&mut models.rec, &models.vocab, &crops)?;
        self.last_used_epoch.store(unix_now(), Ordering::Relaxed);

        let mut recognized = Vec::with_capacity(rec_results.len());
        for (orig_idx, text, conf) in rec_results {
            if text.is_empty() || conf < REC_MIN_SCORE {
                continue;
            }
            let b = &boxes[orig_idx];
            recognized.push(RecognizedBox {
                text,
                x: b.x1,
                y: b.y1,
                y_mid: (b.y1 + b.y2) * 0.5,
                h: (b.y2 - b.y1).max(1.0),
                conf,
            });
        }

        if recognized.is_empty() {
            return Ok((String::new(), None));
        }

        // 7. Reconstruct reading-order lines & paragraphs
        Ok(reconstruct_markdown(recognized))
    }

    fn load_models(&self) -> Result<LoadedModels, OcrError> {
        let lib_path = resolve_ort_lib(&self.cfg.lib_dir)?;
        let env_res = ORT_ENV.get_or_init(|| {
            ort::init_from(&lib_path)
                .map_err(|e| format!("Failed loading ONNX Runtime ({}): {e}", lib_path.display()))?
                .with_name("squiz")
                .build()
                .map_err(|e| format!("Failed building ONNX Environment: {e}"))
        });
        let env = match env_res {
            Ok(e) => e,
            Err(msg) => return Err(OcrError::internal(msg.clone())),
        };

        let det_path = self.cfg.models_dir.join("det.onnx");
        let rec_path = self.cfg.models_dir.join("rec.onnx");
        let cls_path = self.cfg.models_dir.join("cls.onnx");
        let dict_path = self.cfg.models_dir.join("dict.txt");

        let det = build_session(env, &det_path, self.cfg.threads)?;
        let rec = build_session(env, &rec_path, self.cfg.threads)?;
        let cls = if self.cfg.use_angle_cls && cls_path.exists() {
            Some(build_session(env, &cls_path, self.cfg.threads)?)
        } else {
            None
        };

        let dict_raw = std::fs::read_to_string(&dict_path).map_err(|e| {
            OcrError::internal(format!("Failed reading {}: {e}", dict_path.display()))
        })?;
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
        })
    }
}

fn build_session(env: &Environment, path: &Path, threads: usize) -> Result<Session, OcrError> {
    // Disable CPU memory arena and dynamic memory pattern so variable-shape OCR tensors return to OS
    // immediately instead of retaining 500+ MB across diverse document dimensions.
    Session::builder(env)
        .map_err(|e| OcrError::internal(format!("ORT session builder error: {e}")))?
        .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(|e| OcrError::internal(format!("ORT CPU EP error: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| OcrError::internal(format!("ORT opt level error: {e}")))?
        .with_intra_threads(threads)
        .map_err(|e| OcrError::internal(format!("ORT intra_threads error: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| OcrError::internal(format!("ORT inter_threads error: {e}")))?
        .with_memory_pattern(false)
        .map_err(|e| OcrError::internal(format!("ORT memory_pattern error: {e}")))?
        .with_config_entry("session.set_denormal_as_zero", "1")
        .map_err(|e| OcrError::internal(format!("ORT denormal config error: {e}")))?
        .commit_from_file(path)
        .map_err(|e| OcrError::internal(format!("Failed loading ONNX {}: {e}", path.display())))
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

fn decode_image_frames(raw: &[u8], ext: &str) -> Result<Vec<RgbImage>, OcrError> {
    if ext == ".gif" {
        if let Ok(dec) = GifDecoder::new(Cursor::new(raw)) {
            let mut frames = Vec::new();
            for f in dec.into_frames().take(30).flatten() {
                frames.push(DynamicImage::ImageRgba8(f.into_buffer()).into_rgb8());
            }
            if !frames.is_empty() {
                return Ok(frames);
            }
        }
    }

    // Apply EXIF orientation before converting to RGB8 (matches Pillow ImageOps.exif_transpose)
    let reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(|e| OcrError::bad_request(format!("Invalid image stream: {e}")))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| OcrError::bad_request(format!("Failed decoding image: {e}")))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| OcrError::bad_request(format!("Failed reading image pixels: {e}")))?;
    dyn_img.apply_orientation(orientation);
    Ok(vec![dyn_img.into_rgb8()])
}

fn resize_rgb(
    src: &RgbImage,
    dst_w: u32,
    dst_h: u32,
    filter: fr::FilterType,
) -> Result<RgbImage, OcrError> {
    if src.width() == dst_w && src.height() == dst_h {
        return Ok(src.clone());
    }
    let src_view =
        fr::images::ImageRef::new(src.width(), src.height(), src.as_raw(), fr::PixelType::U8x3)
            .map_err(|e| OcrError::internal(format!("fast_image_resize src error: {e}")))?;
    let mut dst_buf = vec![0u8; (dst_w as usize) * (dst_h as usize) * 3];
    let mut dst_view =
        fr::images::Image::from_slice_u8(dst_w, dst_h, &mut dst_buf, fr::PixelType::U8x3)
            .map_err(|e| OcrError::internal(format!("fast_image_resize dst error: {e}")))?;
    let mut resizer = fr::Resizer::new();
    let options = fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(filter));
    resizer
        .resize(&src_view, &mut dst_view, Some(&options))
        .map_err(|e| OcrError::internal(format!("fast_image_resize failed: {e}")))?;
    RgbImage::from_raw(dst_w, dst_h, dst_buf)
        .ok_or_else(|| OcrError::internal("Failed constructing resized RGB image"))
}

fn run_detection(
    det: &mut Session,
    img: &RgbImage,
    limit_side: u32,
) -> Result<Vec<TextBox>, OcrError> {
    // 1. Scale down longest side to `limit_side` (multiple of 32) so DBNet stays fast and low-RAM
    let orig_w = img.width();
    let orig_h = img.height();
    let max_dim = orig_w.max(orig_h);
    let ratio = if max_dim > limit_side {
        limit_side as f32 / max_dim as f32
    } else {
        1.0
    };
    let det_w = ((((orig_w as f32 * ratio) / 32.0).round() as u32).max(1)) * 32;
    let det_h = ((((orig_h as f32 * ratio) / 32.0).round() as u32).max(1)) * 32;

    let resized = resize_rgb(img, det_w, det_h, fr::FilterType::Bilinear)?;

    // 2. Pack NCHW f32 tensor (ImageNet mean/std in BGR order, matching PaddleOCR DBNet)
    let hw = (det_w as usize) * (det_h as usize);
    let mut tensor_data = vec![0.0f32; 3 * hw];
    let raw = resized.as_raw();
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    for i in 0..hw {
        let r = raw[i * 3] as f32 / 255.0;
        let g = raw[i * 3 + 1] as f32 / 255.0;
        let b = raw[i * 3 + 2] as f32 / 255.0;
        // BGR channel order
        tensor_data[i] = (b - MEAN[0]) / STD[0];
        tensor_data[hw + i] = (g - MEAN[1]) / STD[1];
        tensor_data[2 * hw + i] = (r - MEAN[2]) / STD[2];
    }

    let input_tensor =
        Tensor::from_array(([1usize, 3, det_h as usize, det_w as usize], tensor_data))
            .map_err(|e| OcrError::internal(format!("Det tensor error: {e}")))?;
    let outputs = det
        .run(ort::inputs!["x" => input_tensor])
        .map_err(|e| OcrError::internal(format!("Det inference error: {e}")))?;

    let (shape, prob_map) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| OcrError::internal(format!("Det output extract error: {e}")))?;

    let out_h = shape[2] as usize;
    let out_w = shape[3] as usize;

    // 3. Extract connected components above DET_THRESH and unclip bounding boxes back to original coords
    let boxes = extract_dbnet_boxes(prob_map, out_w, out_h, orig_w as f32, orig_h as f32);
    Ok(boxes)
}

fn extract_dbnet_boxes(prob: &[f32], w: usize, h: usize, orig_w: f32, orig_h: f32) -> Vec<TextBox> {
    let n = w * h;
    if prob.len() < n || w == 0 || h == 0 {
        return Vec::new();
    }

    // Threshold without vertical dilation so tightly spaced paragraph lines never merge into 2-line blobs
    let mut mask = vec![0u8; n];
    for i in 0..n {
        if prob[i] > DET_THRESH {
            mask[i] = 1;
        }
    }

    let mut visited = vec![0u8; n];
    let mut queue: Vec<usize> = Vec::with_capacity(512);
    let mut boxes: Vec<TextBox> = Vec::new();

    let scale_x = orig_w / w as f32;
    let scale_y = orig_h / h as f32;

    for start in 0..n {
        if mask[start] == 0 || visited[start] != 0 {
            continue;
        }
        visited[start] = 1;
        queue.clear();
        queue.push(start);

        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        let mut head = 0usize;

        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            let y = idx / w;
            let x = idx % w;

            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }

            // 4-connected neighbors
            if x > 0 {
                let nb = idx - 1;
                if mask[nb] != 0 && visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }
            if x + 1 < w {
                let nb = idx + 1;
                if mask[nb] != 0 && visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }
            if y > 0 {
                let nb = idx - w;
                if mask[nb] != 0 && visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }
            if y + 1 < h {
                let nb = idx + w;
                if mask[nb] != 0 && visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }
        }

        let bw = (max_x - min_x + 1) as f32;
        let bh = (max_y - min_y + 1) as f32;
        if bw < 3.0 || bh < 3.0 {
            continue;
        }

        // Fast box confidence score: mean probability inside the bounding box
        let mut score_sum = 0.0f32;
        let mut score_cnt = 0u32;
        for yy in min_y..=max_y {
            let row = yy * w;
            for xx in min_x..=max_x {
                score_sum += prob[row + xx];
                score_cnt += 1;
            }
        }
        let box_score = if score_cnt > 0 {
            score_sum / score_cnt as f32
        } else {
            0.0
        };
        if box_score < DET_BOX_THRESH {
            continue;
        }

        // DBNet unclip expansion: d = area * unclip_ratio / perimeter (slightly tighter vertically)
        let area = bw * bh;
        let perim = 2.0 * (bw + bh);
        let dx = (area * DET_UNCLIP_X) / perim;
        let dy = (area * DET_UNCLIP_Y) / perim;

        let x1 = ((min_x as f32 - dx).max(0.0)) * scale_x;
        let y1 = ((min_y as f32 - dy).max(0.0)) * scale_y;
        let x2 = ((max_x as f32 + 1.0 + dx).min(w as f32)) * scale_x;
        let y2 = ((max_y as f32 + 1.0 + dy).min(h as f32)) * scale_y;

        if (x2 - x1) >= 4.0 && (y2 - y1) >= 4.0 {
            boxes.push(TextBox { x1, y1, x2, y2 });
            if boxes.len() >= DET_MAX_CANDIDATES {
                break;
            }
        }
    }

    boxes
}

fn run_angle_cls(cls: &mut Session, crops: &mut [(usize, RgbImage)]) -> Result<(), OcrError> {
    const CLS_BATCH: usize = 16;
    let hw = (CLS_IMG_W as usize) * (CLS_IMG_H as usize);

    for chunk in crops.chunks_mut(CLS_BATCH) {
        let bs = chunk.len();
        let mut data = vec![0.0f32; bs * 3 * hw];

        for (b, (_, crop)) in chunk.iter().enumerate() {
            let ratio = crop.width() as f32 / crop.height().max(1) as f32;
            let resized_w = ((CLS_IMG_H as f32 * ratio).ceil() as u32).clamp(1, CLS_IMG_W);
            let resized = resize_rgb(crop, resized_w, CLS_IMG_H, fr::FilterType::Bilinear)?;
            let raw = resized.as_raw();
            let base = b * 3 * hw;

            for y in 0..CLS_IMG_H as usize {
                for x in 0..resized_w as usize {
                    let src_idx = (y * resized_w as usize + x) * 3;
                    let dst_idx = y * CLS_IMG_W as usize + x;
                    let r = (raw[src_idx] as f32 / 255.0 - 0.5) / 0.5;
                    let g = (raw[src_idx + 1] as f32 / 255.0 - 0.5) / 0.5;
                    let bl = (raw[src_idx + 2] as f32 / 255.0 - 0.5) / 0.5;
                    data[base + dst_idx] = bl;
                    data[base + hw + dst_idx] = g;
                    data[base + 2 * hw + dst_idx] = r;
                }
            }
        }

        let tensor = Tensor::from_array(([bs, 3, CLS_IMG_H as usize, CLS_IMG_W as usize], data))
            .map_err(|e| OcrError::internal(format!("Cls tensor error: {e}")))?;
        let outputs = cls
            .run(ort::inputs!["x" => tensor])
            .map_err(|e| OcrError::internal(format!("Cls inference error: {e}")))?;
        let (_, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| OcrError::internal(format!("Cls extract error: {e}")))?;

        for (b, (_, crop)) in chunk.iter_mut().enumerate() {
            let p0 = probs.get(b * 2).copied().unwrap_or(1.0);
            let p180 = probs.get(b * 2 + 1).copied().unwrap_or(0.0);
            if p180 > p0 && p180 >= CLS_THRESH {
                *crop = image::imageops::rotate180(crop);
            }
        }
    }

    Ok(())
}

fn run_recognition(
    rec: &mut Session,
    vocab: &[String],
    crops: &[(usize, RgbImage)],
) -> Result<Vec<(usize, String, f32)>, OcrError> {
    // 1. Sort crop indices by target width so adaptive mini-batches minimize zero-padding & peak tensor RAM
    let mut items: Vec<(usize, u32)> = crops
        .iter()
        .enumerate()
        .map(|(i, (_, crop))| {
            let ratio = crop.width() as f32 / crop.height().max(1) as f32;
            let tw = ((REC_IMG_H as f32 * ratio).ceil() as u32).clamp(16, REC_MAX_W);
            (i, tw)
        })
        .collect();
    items.sort_by_key(|&(_, tw)| tw);

    let mut results = Vec::with_capacity(crops.len());

    // 2. Partition into width-aware mini-batches (narrow<=640: 6, medium<=1400: 2, wide>1400: 1)
    let mut cursor = 0usize;
    while cursor < items.len() {
        let first_w = items[cursor].1;
        let cap = if first_w <= 640 {
            6
        } else if first_w <= 1400 {
            2
        } else {
            1
        };
        let mut end = (cursor + 1).min(items.len());
        while end < items.len() && (end - cursor) < cap {
            // Avoid mixing a 2x wider crop into a narrow mini-batch
            if items[end].1 > first_w.saturating_mul(2).max(256) {
                break;
            }
            end += 1;
        }
        let batch = &items[cursor..end];
        cursor = end;

        let bs = batch.len();
        let batch_max_w = batch.iter().map(|&(_, tw)| tw).max().unwrap_or(32).max(32);
        // Align batch width to multiple of 4 for NEON vector efficiency
        let pad_w = batch_max_w.div_ceil(4) * 4;
        let hw = (pad_w as usize) * (REC_IMG_H as usize);
        let mut data = vec![0.0f32; bs * 3 * hw];

        for (b, &(ci, tw)) in batch.iter().enumerate() {
            let crop = &crops[ci].1;
            let resized = resize_rgb(crop, tw, REC_IMG_H, fr::FilterType::Bilinear)?;
            let raw = resized.as_raw();
            let base = b * 3 * hw;

            for y in 0..REC_IMG_H as usize {
                let row_dst = y * pad_w as usize;
                let row_src = y * tw as usize;
                for x in 0..tw as usize {
                    let s = (row_src + x) * 3;
                    let d = row_dst + x;
                    let r = (raw[s] as f32 / 255.0 - 0.5) / 0.5;
                    let g = (raw[s + 1] as f32 / 255.0 - 0.5) / 0.5;
                    let bl = (raw[s + 2] as f32 / 255.0 - 0.5) / 0.5;
                    data[base + d] = bl;
                    data[base + hw + d] = g;
                    data[base + 2 * hw + d] = r;
                }
            }
        }

        let tensor = Tensor::from_array(([bs, 3, REC_IMG_H as usize, pad_w as usize], data))
            .map_err(|e| OcrError::internal(format!("Rec tensor error: {e}")))?;
        let outputs = rec
            .run(ort::inputs!["x" => tensor])
            .map_err(|e| OcrError::internal(format!("Rec inference error: {e}")))?;

        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| OcrError::internal(format!("Rec extract error: {e}")))?;

        let seq_len = shape[1] as usize;
        let num_classes = shape[2] as usize;

        for (b, &(ci, _)) in batch.iter().enumerate() {
            let orig_box_idx = crops[ci].0;
            let sample_offset = b * seq_len * num_classes;
            let (text, conf) = ctc_greedy_decode(
                &logits[sample_offset..sample_offset + seq_len * num_classes],
                seq_len,
                num_classes,
                vocab,
            );
            results.push((orig_box_idx, text, conf));
        }
    }

    Ok(results)
}

fn ctc_greedy_decode(
    sample: &[f32],
    seq_len: usize,
    num_classes: usize,
    vocab: &[String],
) -> (String, f32) {
    let mut out = String::new();
    let mut conf_sum = 0.0f32;
    let mut conf_cnt = 0u32;
    let mut prev_idx = 0usize;

    for t in 0..seq_len {
        let row = &sample[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        if best_idx != 0 && best_idx != prev_idx && best_idx < vocab.len() {
            out.push_str(&vocab[best_idx]);
            conf_sum += best_val;
            conf_cnt += 1;
        }
        prev_idx = best_idx;
    }

    let trimmed = out.trim().to_string();
    let avg_conf = if conf_cnt > 0 {
        (conf_sum / conf_cnt as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (trimmed, avg_conf)
}

fn reconstruct_markdown(mut boxes: Vec<RecognizedBox>) -> (String, Option<f64>) {
    let conf_sum: f64 = boxes.iter().map(|b| b.conf as f64).sum();
    let avg_conf = round2((conf_sum / boxes.len() as f64) * 100.0);

    // 1. Sort top-to-bottom then left-to-right and cluster into visual lines
    boxes.sort_by(|a, b| {
        a.y_mid
            .total_cmp(&b.y_mid)
            .then_with(|| a.x.total_cmp(&b.x))
    });

    let mut lines: Vec<Vec<RecognizedBox>> = Vec::new();
    for b in boxes {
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

    // 2. Sort words left-to-right on each line
    let mut rendered_lines: Vec<(f32, f32, String)> = Vec::with_capacity(lines.len());
    for mut line in lines {
        line.sort_by(|a, b| a.x.total_cmp(&b.x));
        let y_top = line.iter().map(|b| b.y).fold(f32::INFINITY, f32::min);
        let avg_h = line.iter().map(|b| b.h).sum::<f32>() / line.len() as f32;
        let text = line
            .into_iter()
            .map(|b| b.text)
            .collect::<Vec<_>>()
            .join(" ");
        rendered_lines.push((y_top, avg_h, text));
    }

    // 3. Group lines into paragraphs separated by larger vertical gaps
    let mut paragraphs: Vec<String> = Vec::new();
    let mut current_para: Vec<String> = Vec::new();
    let mut prev_y: Option<f32> = None;
    let mut prev_h: Option<f32> = None;

    for (y_top, h, text) in rendered_lines {
        if let (Some(py), Some(ph)) = (prev_y, prev_h) {
            let gap = y_top - (py + ph);
            if gap > (ph * 0.9).max(14.0) && !current_para.is_empty() {
                paragraphs.push(current_para.join(" "));
                current_para.clear();
            }
        }
        current_para.push(text);
        prev_y = Some(y_top);
        prev_h = Some(h);
    }
    if !current_para.is_empty() {
        paragraphs.push(current_para.join(" "));
    }

    let md = paragraphs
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
