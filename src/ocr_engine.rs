//! Local PP-OCRv4/v5/v6 ONNX inference engine with pure-Rust rotated-box perspective warping.
//!
//! Uses `ort` (`load-dynamic`) with `chunks_exact(3)` autovectorizable RGB->NCHW tensor prep,
//! SIMD resizing (`fast_image_resize`), rotating-calipers `minAreaRect` + 4-point homography
//! warp for tilted/skewed scans (zero OpenCV), aspect-ratio-sorted batch recognition,
//! whitespace-gutter reading-order reconstruction, and automatic idle session unloading.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use fast_image_resize as fr;
use image::codecs::gif::GifDecoder;
use image::{AnimationDecoder, DynamicImage, ImageDecoder, ImageReader, RgbImage};
use ort::environment::{Environment, GlobalThreadPoolOptions};
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::layout::{join_paragraph_lines, segment_reading_order, LayoutBox};
use crate::pages::{clean_markdown, round2, word_count};
use crate::types::{ConversionResult, OcrBoxOut, OcrError, PageResult};

const MAX_IMAGE_SIDE: u32 = 3200;
const DET_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.5;
const DET_UNCLIP_RATIO: f32 = 1.6;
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
    pub prefer_quantized: bool,
}

struct ScratchBuffers {
    visited: Vec<u8>,
    queue: Vec<usize>,
    boundary: Vec<(f32, f32)>,
    resizer: fr::Resizer,
    resize_buf: Vec<u8>,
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

/// Oriented 4-point quadrilateral in `[tl, tr, br, bl]` order (original image coordinates).
#[derive(Debug, Clone)]
struct OrientedQuad {
    pts: [(f32, f32); 4],
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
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

    // Apply EXIF orientation before converting to RGB8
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

/// Resize an RGB image directly into a reusable scratch buffer using a persistent `fr::Resizer`.
fn resize_rgb_into<'a>(
    resizer: &mut fr::Resizer,
    buf: &'a mut Vec<u8>,
    src: &'a RgbImage,
    dst_w: u32,
    dst_h: u32,
    filter: fr::FilterType,
) -> Result<&'a [u8], OcrError> {
    if src.width() == dst_w && src.height() == dst_h {
        return Ok(src.as_raw().as_slice());
    }
    let src_view =
        fr::images::ImageRef::new(src.width(), src.height(), src.as_raw(), fr::PixelType::U8x3)
            .map_err(|e| OcrError::internal(format!("fast_image_resize src error: {e}")))?;
    let needed = (dst_w as usize) * (dst_h as usize) * 3;
    buf.resize(needed, 0);
    let mut dst_view = fr::images::Image::from_slice_u8(dst_w, dst_h, buf, fr::PixelType::U8x3)
        .map_err(|e| OcrError::internal(format!("fast_image_resize dst error: {e}")))?;
    let options = fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(filter));
    resizer
        .resize(&src_view, &mut dst_view, Some(&options))
        .map_err(|e| OcrError::internal(format!("fast_image_resize failed: {e}")))?;
    Ok(buf.as_slice())
}

fn run_detection(
    det: &mut Session,
    scratch: &mut ScratchBuffers,
    img: &RgbImage,
    limit_side: u32,
) -> Result<Vec<OrientedQuad>, OcrError> {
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

    let resized_raw = resize_rgb_into(
        &mut scratch.resizer,
        &mut scratch.resize_buf,
        img,
        det_w,
        det_h,
        fr::FilterType::Bilinear,
    )?;

    // 2. Pack NCHW f32 tensor (ImageNet mean/std in BGR order) using autovectorizable chunks_exact(3)
    let hw = (det_w as usize) * (det_h as usize);
    let mut tensor_data = vec![0.0f32; 3 * hw];
    let (ch_b, rest) = tensor_data.split_at_mut(hw);
    let (ch_g, ch_r) = rest.split_at_mut(hw);
    const INV255: f32 = 1.0 / 255.0;
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];
    for (i, px) in resized_raw.chunks_exact(3).enumerate() {
        ch_b[i] = (px[2] as f32 * INV255 - MEAN[0]) * INV_STD[0];
        ch_g[i] = (px[1] as f32 * INV255 - MEAN[1]) * INV_STD[1];
        ch_r[i] = (px[0] as f32 * INV255 - MEAN[2]) * INV_STD[2];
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

    // 3. Extract oriented 4-point quads via connected components + rotating-calipers minAreaRect
    Ok(extract_dbnet_quads(
        prob_map,
        out_w,
        out_h,
        orig_w as f32,
        orig_h as f32,
        scratch,
    ))
}

fn extract_dbnet_quads(
    prob: &[f32],
    w: usize,
    h: usize,
    orig_w: f32,
    orig_h: f32,
    scratch: &mut ScratchBuffers,
) -> Vec<OrientedQuad> {
    let n = w * h;
    if prob.len() < n || w == 0 || h == 0 {
        return Vec::new();
    }

    // Reuse a single visited bitmap (zero separate mask allocation)
    scratch.visited.clear();
    scratch.visited.resize(n, 0);
    let visited = &mut scratch.visited;
    let queue = &mut scratch.queue;
    let boundary = &mut scratch.boundary;
    let mut quads: Vec<OrientedQuad> = Vec::new();

    let scale_x = orig_w / w as f32;
    let scale_y = orig_h / h as f32;

    for start in 0..n {
        if prob[start] <= DET_THRESH || visited[start] != 0 {
            continue;
        }
        visited[start] = 1;
        queue.clear();
        boundary.clear();
        queue.push(start);

        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        let mut score_sum = 0.0f32;
        let mut head = 0usize;

        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            let y = idx / w;
            let x = idx % w;
            score_sum += prob[idx];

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

            let mut is_border = x == 0 || x + 1 == w || y == 0 || y + 1 == h;
            if x > 0 {
                let nb = idx - 1;
                if prob[nb] <= DET_THRESH {
                    is_border = true;
                } else if visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }
            if x + 1 < w {
                let nb = idx + 1;
                if prob[nb] <= DET_THRESH {
                    is_border = true;
                } else if visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }
            if y > 0 {
                let nb = idx - w;
                if prob[nb] <= DET_THRESH {
                    is_border = true;
                } else if visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }
            if y + 1 < h {
                let nb = idx + w;
                if prob[nb] <= DET_THRESH {
                    is_border = true;
                } else if visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push(nb);
                }
            }

            if is_border {
                boundary.push((x as f32 + 0.5, y as f32 + 0.5));
            }
        }

        let bw = (max_x - min_x + 1) as f32;
        let bh = (max_y - min_y + 1) as f32;
        if bw < 3.0 || bh < 3.0 || queue.len() < 9 {
            continue;
        }

        // Component mean probability score (tighter than full AABB mean for tilted lines!)
        let box_score = score_sum / queue.len() as f32;
        if box_score < DET_BOX_THRESH {
            continue;
        }

        // Fit minimum-area oriented rectangle via convex hull + rotating calipers, then unclip
        let rect = min_area_rect(boundary);
        let unclipped = unclip_oriented_rect(rect, DET_UNCLIP_RATIO);
        let ordered = order_quad_points(unclipped);

        let mut pts = [(0.0f32, 0.0f32); 4];
        let mut qx1 = f32::INFINITY;
        let mut qy1 = f32::INFINITY;
        let mut qx2 = f32::NEG_INFINITY;
        let mut qy2 = f32::NEG_INFINITY;
        for (i, (px, py)) in ordered.into_iter().enumerate() {
            let sx = (px * scale_x).clamp(0.0, orig_w - 1.0);
            let sy = (py * scale_y).clamp(0.0, orig_h - 1.0);
            pts[i] = (sx, sy);
            qx1 = qx1.min(sx);
            qy1 = qy1.min(sy);
            qx2 = qx2.max(sx);
            qy2 = qy2.max(sy);
        }

        let edge_w = dist(pts[0], pts[1]).max(dist(pts[2], pts[3]));
        let edge_h = dist(pts[0], pts[3]).max(dist(pts[1], pts[2]));
        if edge_w >= 4.0 && edge_h >= 4.0 {
            quads.push(OrientedQuad {
                pts,
                x1: qx1,
                y1: qy1,
                x2: qx2,
                y2: qy2,
            });
            if quads.len() >= DET_MAX_CANDIDATES {
                break;
            }
        }
    }

    quads
}

#[derive(Debug, Clone, Copy)]
struct OrientedRect {
    cx: f32,
    cy: f32,
    ux: f32,
    uy: f32,
    half_w: f32,
    half_h: f32,
}

/// Andrew's monotone chain convex hull + edge-aligned minimum-area bounding rectangle.
fn min_area_rect(points: &[(f32, f32)]) -> OrientedRect {
    let hull = convex_hull(points);
    if hull.len() < 3 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(x, y) in points {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        return OrientedRect {
            cx: (min_x + max_x) * 0.5,
            cy: (min_y + max_y) * 0.5,
            ux: 1.0,
            uy: 0.0,
            half_w: ((max_x - min_x) * 0.5).max(1.0),
            half_h: ((max_y - min_y) * 0.5).max(1.0),
        };
    }

    let mut best_area = f32::INFINITY;
    let mut best = OrientedRect {
        cx: 0.0,
        cy: 0.0,
        ux: 1.0,
        uy: 0.0,
        half_w: 1.0,
        half_h: 1.0,
    };

    for i in 0..hull.len() {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % hull.len()];
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-4 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &(x, y) in &hull {
            let u = x * ux + y * uy;
            let v = x * vx + y * vy;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }

        let w = (max_u - min_u).max(1.0);
        let h = (max_v - min_v).max(1.0);
        let area = w * h;
        if area < best_area {
            best_area = area;
            let cu = (min_u + max_u) * 0.5;
            let cv = (min_v + max_v) * 0.5;
            best = OrientedRect {
                cx: cu * ux + cv * vx,
                cy: cu * uy + cv * vy,
                ux,
                uy,
                half_w: w * 0.5,
                half_h: h * 0.5,
            };
        }
    }

    best
}

fn convex_hull(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }

    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| -> f32 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };

    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Expand an oriented rectangle outward by DBNet distance `d = area * unclip_ratio / perimeter`.
fn unclip_oriented_rect(r: OrientedRect, unclip_ratio: f32) -> [(f32, f32); 4] {
    let w = r.half_w * 2.0;
    let h = r.half_h * 2.0;
    let area = w * h;
    let perim = 2.0 * (w + h);
    let d = if perim > 1e-4 {
        (area * unclip_ratio) / perim
    } else {
        1.0
    };
    let hw = r.half_w + d;
    let hh = r.half_h + d;
    let vx = -r.uy;
    let vy = r.ux;

    [
        (r.cx - hw * r.ux - hh * vx, r.cy - hw * r.uy - hh * vy),
        (r.cx + hw * r.ux - hh * vx, r.cy + hw * r.uy - hh * vy),
        (r.cx + hw * r.ux + hh * vx, r.cy + hw * r.uy + hh * vy),
        (r.cx - hw * r.ux + hh * vx, r.cy - hw * r.uy + hh * vy),
    ]
}

/// Order 4 quad corners clockwise as `[top-left, top-right, bottom-right, bottom-left]`.
fn order_quad_points(mut pts: [(f32, f32); 4]) -> [(f32, f32); 4] {
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let (tl, bl) = if pts[0].1 <= pts[1].1 {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[2].1 <= pts[3].1 {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };
    [tl, tr, br, bl]
}

#[inline]
fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

/// Extract a rectified horizontal RGB crop from an oriented 4-point quad using bilinear sampling.
/// Falls back to a fast direct axis-aligned crop when the box is nearly horizontal (< 1.5 deg tilt).
fn extract_quad_crop(img: &RgbImage, q: &OrientedQuad) -> Option<RgbImage> {
    let [tl, tr, br, bl] = q.pts;
    let dst_w = dist(tl, tr).max(dist(bl, br)).round() as u32;
    let dst_h = dist(tl, bl).max(dist(tr, br)).round() as u32;
    if dst_w < 2 || dst_h < 2 {
        return None;
    }

    // Fast path for axis-aligned horizontal boxes (< ~2 deg tilt avoids bilinear resampling)
    let dy_top = (tr.1 - tl.1).abs();
    let dx_top = (tr.0 - tl.0).abs().max(1.0);
    if dy_top / dx_top < 0.035 && (bl.0 - tl.0).abs() / (bl.1 - tl.1).abs().max(1.0) < 0.035 {
        let x1 = (q.x1.floor() as i32 - 2).clamp(0, img.width() as i32 - 1) as u32;
        let y1 = (q.y1.floor() as i32 - 2).clamp(0, img.height() as i32 - 1) as u32;
        let x2 = (q.x2.ceil() as i32 + 2).clamp(1, img.width() as i32) as u32;
        let y2 = (q.y2.ceil() as i32 + 2).clamp(1, img.height() as i32) as u32;
        if x2 <= x1 + 1 || y2 <= y1 + 1 {
            return None;
        }
        return Some(image::imageops::crop_imm(img, x1, y1, x2 - x1, y2 - y1).to_image());
    }

    // Bilinear quad-to-rectangle warp: P(u, v) = (1-v)*((1-u)*tl + u*tr) + v*((1-u)*bl + u*br)
    // Exact for any affine / rotated rectangle and avoids matrix singularities.
    let src_w = img.width() as i32;
    let src_h = img.height() as i32;
    let src_raw = img.as_raw();
    let mut dst_buf = vec![0u8; (dst_w as usize) * (dst_h as usize) * 3];

    let inv_w = if dst_w > 1 {
        1.0 / (dst_w - 1) as f32
    } else {
        0.0
    };
    let inv_h = if dst_h > 1 {
        1.0 / (dst_h - 1) as f32
    } else {
        0.0
    };

    for y in 0..dst_h {
        let v = y as f32 * inv_h;
        let omv = 1.0 - v;
        let lx = omv * tl.0 + v * bl.0;
        let ly = omv * tl.1 + v * bl.1;
        let rx = omv * tr.0 + v * br.0;
        let ry = omv * tr.1 + v * br.1;
        let row_off = (y as usize) * (dst_w as usize) * 3;

        for x in 0..dst_w {
            let u = x as f32 * inv_w;
            let sx = lx + u * (rx - lx);
            let sy = ly + u * (ry - ly);

            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let cx0 = x0.clamp(0, src_w - 1) as usize;
            let cx1 = (x0 + 1).clamp(0, src_w - 1) as usize;
            let cy0 = y0.clamp(0, src_h - 1) as usize;
            let cy1 = (y0 + 1).clamp(0, src_h - 1) as usize;

            let i00 = (cy0 * src_w as usize + cx0) * 3;
            let i10 = (cy0 * src_w as usize + cx1) * 3;
            let i01 = (cy1 * src_w as usize + cx0) * 3;
            let i11 = (cy1 * src_w as usize + cx1) * 3;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let d = row_off + (x as usize) * 3;
            dst_buf[d] = (src_raw[i00] as f32 * w00
                + src_raw[i10] as f32 * w10
                + src_raw[i01] as f32 * w01
                + src_raw[i11] as f32 * w11)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst_buf[d + 1] = (src_raw[i00 + 1] as f32 * w00
                + src_raw[i10 + 1] as f32 * w10
                + src_raw[i01 + 1] as f32 * w01
                + src_raw[i11 + 1] as f32 * w11)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst_buf[d + 2] = (src_raw[i00 + 2] as f32 * w00
                + src_raw[i10 + 2] as f32 * w10
                + src_raw[i01 + 2] as f32 * w01
                + src_raw[i11 + 2] as f32 * w11)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    RgbImage::from_raw(dst_w, dst_h, dst_buf)
}

fn run_angle_cls(
    cls: &mut Session,
    scratch: &mut ScratchBuffers,
    crops: &mut [(usize, RgbImage)],
) -> Result<(), OcrError> {
    const CLS_BATCH: usize = 16;
    let hw = (CLS_IMG_W as usize) * (CLS_IMG_H as usize);

    for chunk in crops.chunks_mut(CLS_BATCH) {
        let bs = chunk.len();
        let mut data = vec![0.0f32; bs * 3 * hw];

        for (b, (_, crop)) in chunk.iter().enumerate() {
            let ratio = crop.width() as f32 / crop.height().max(1) as f32;
            let resized_w = ((CLS_IMG_H as f32 * ratio).ceil() as u32).clamp(1, CLS_IMG_W);
            let raw = resize_rgb_into(
                &mut scratch.resizer,
                &mut scratch.resize_buf,
                crop,
                resized_w,
                CLS_IMG_H,
                fr::FilterType::Bilinear,
            )?;
            let base = b * 3 * hw;

            for y in 0..CLS_IMG_H as usize {
                let src_row = &raw[y * resized_w as usize * 3..(y + 1) * resized_w as usize * 3];
                let dst_row = y * CLS_IMG_W as usize;
                for (x, px) in src_row.chunks_exact(3).enumerate() {
                    let dst_idx = dst_row + x;
                    data[base + dst_idx] = px[2] as f32 * (2.0 / 255.0) - 1.0;
                    data[base + hw + dst_idx] = px[1] as f32 * (2.0 / 255.0) - 1.0;
                    data[base + 2 * hw + dst_idx] = px[0] as f32 * (2.0 / 255.0) - 1.0;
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
    scratch: &mut ScratchBuffers,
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

    // 2. Batch similar-width lines (spread <= 1.25x) so GEMM amortizes rec.onnx weight loads across lines
    let mut cursor = 0usize;
    while cursor < items.len() {
        let first_w = items[cursor].1;
        let cap = if first_w <= 640 {
            6
        } else if first_w <= 1600 {
            4
        } else {
            2
        };
        let mut end = (cursor + 1).min(items.len());
        while end < items.len() && (end - cursor) < cap {
            if (items[end].1 as f32) > (first_w as f32 * 1.25).max(160.0) {
                break;
            }
            end += 1;
        }
        let batch = &items[cursor..end];
        cursor = end;

        let bs = batch.len();
        let batch_max_w = batch.iter().map(|&(_, tw)| tw).max().unwrap_or(32).max(32);
        let pad_w = batch_max_w.div_ceil(4) * 4;
        let hw = (pad_w as usize) * (REC_IMG_H as usize);
        let mut data = vec![0.0f32; bs * 3 * hw];

        for (b, &(ci, tw)) in batch.iter().enumerate() {
            let crop = &crops[ci].1;
            let raw = resize_rgb_into(
                &mut scratch.resizer,
                &mut scratch.resize_buf,
                crop,
                tw,
                REC_IMG_H,
                fr::FilterType::Bilinear,
            )?;
            let base = b * 3 * hw;

            for y in 0..REC_IMG_H as usize {
                let src_row = &raw[y * tw as usize * 3..(y + 1) * tw as usize * 3];
                let row_dst = y * pad_w as usize;
                for (x, px) in src_row.chunks_exact(3).enumerate() {
                    let d = row_dst + x;
                    data[base + d] = px[2] as f32 * (2.0 / 255.0) - 1.0;
                    data[base + hw + d] = px[1] as f32 * (2.0 / 255.0) - 1.0;
                    data[base + 2 * hw + d] = px[0] as f32 * (2.0 / 255.0) - 1.0;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_area_rect_fits_tilted_strip_tightly() {
        // Points along a 10-degree tilted 100x10 rectangle
        let angle = 10.0_f32.to_radians();
        let (ca, sa) = (angle.cos(), angle.sin());
        let mut pts = Vec::new();
        for x in [0.0f32, 100.0] {
            for y in [0.0f32, 10.0] {
                pts.push((x * ca - y * sa, x * sa + y * ca));
            }
        }
        let r = min_area_rect(&pts);
        let area = (r.half_w * 2.0) * (r.half_h * 2.0);
        // True area is 1000; axis-aligned bbox area would be ~2700
        assert!(
            area < 1050.0,
            "expected tight oriented area ~1000, got {area}"
        );
    }
}
