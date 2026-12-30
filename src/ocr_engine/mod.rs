//! Local PP-OCRv4/v5/v6 ONNX inference engine with pure-Rust rotated-box perspective warping.
//!
//! Uses `ort` (`load-dynamic`) with `chunks_exact(3)` autovectorizable RGB->NCHW tensor prep,
//! SIMD resizing (`fast_image_resize`), pure-Rust oriented bounding-box fitting and 4-point
//! bilinear warp for tilted/skewed scans, aspect-ratio-sorted batch recognition,
//! whitespace-gutter reading-order reconstruction, and automatic idle session unloading.

mod detect;
mod geometry;
mod recognize;
mod warp;

#[cfg(feature = "xnnpack")]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use fast_image_resize as fr;
use image::RgbImage;
use ort::environment::{Environment, GlobalThreadPoolOptions};
#[cfg(feature = "cuda")]
use ort::ep::ArenaExtendStrategy;
#[cfg(any(
    feature = "cuda",
    feature = "openvino",
    feature = "xnnpack",
    all(feature = "directml", target_os = "windows")
))]
use ort::ep::ExecutionProvider;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use squiz_hw::{
    cpu_caps, probe_gpu_availability, ExecutionBackend, LifecycleMode, WorkloadProfile,
    WorkloadRouter,
};

use crate::layout::{join_paragraph_lines, segment_reading_order, LayoutBox};
use crate::pages::{clean_markdown, round2, word_count};
use crate::types::{DocumentOutput, OcrBoxOut, SquizError, PageResult};

use self::detect::run_detection;
use self::recognize::{classify_orientation, run_recognition};
use self::warp::{decode_image_frames, extract_quad_crop_for_rec, resize_rgb};

pub(crate) const MAX_IMAGE_SIDE: u32 = 3200;
pub(crate) const DETECT_PIXEL_THRESH: f32 = 0.3;
pub(crate) const DETECT_REGION_SCORE_MIN: f32 = 0.5;
pub(crate) const DETECT_QUAD_EXPANSION: f32 = 1.6;
pub(crate) const DETECT_MAX_REGIONS: usize = 1000;
pub(crate) const RECOGNIZE_STRIP_HEIGHT: u32 = 48;
pub(crate) const RECOGNIZE_MAX_WIDTH: u32 = 3200;
pub(crate) const RECOGNIZE_MIN_CONFIDENCE: f32 = 0.5;
pub(crate) const ORIENT_INPUT_HEIGHT: u32 = 48;
pub(crate) const ORIENT_INPUT_WIDTH: u32 = 192;
pub(crate) const ORIENT_FLIP_CONFIDENCE: f32 = 0.9;

/// Preferred ONNX Runtime execution provider policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProviderChoice {
    /// Enforce the Headless GPU Cold-Start Crossover Law via `squiz_hw::WorkloadRouter`:
    /// stay on CPU SIMD for one-shot CLI turns; escalate to CUDA/OpenVINO/XNNPACK in
    /// persistent daemons or large multi-page batches when available, with silent CPU fallback.
    #[default]
    Auto,
    /// Force ONNX Runtime CPU execution provider.
    Cpu,
    /// Prefer NVIDIA CUDA execution provider (falls back to CPU if unavailable).
    Cuda,
    /// Prefer XNNPACK execution provider (falls back to CPU if unavailable).
    Xnnpack,
    /// Prefer Intel OpenVINO execution provider (falls back to CPU if unavailable).
    OpenVino,
    /// Prefer Windows DirectML execution provider (falls back to CPU if unavailable).
    DirectMl,
}

impl ExecutionProviderChoice {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda),
            "xnnpack" => Ok(Self::Xnnpack),
            "openvino" | "ov" => Ok(Self::OpenVino),
            "directml" | "dml" => Ok(Self::DirectMl),
            other => Err(format!(
                "Invalid execution_provider '{other}': expected one of auto, cpu, cuda, xnnpack, openvino, directml"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Xnnpack => "xnnpack",
            Self::OpenVino => "openvino",
            Self::DirectMl => "directml",
        }
    }
}

/// INT8 model selection policy (`det_int8.onnx` / `rec_int8.onnx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantizedPolicy {
    /// Always prefer FP32 (fastest & highest accuracy on stock ARM64 and non-VNNI CPUs).
    #[default]
    Off,
    /// Always prefer INT8 quantized models when present.
    On,
    /// Automatically prefer INT8 only on CPUs with hardware VNNI (`AVX-VNNI` / `AVX-512`).
    Auto,
}

impl QuantizedPolicy {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "1" | "true" | "yes" | "on" => Self::On,
            _ => Self::Off,
        }
    }

    pub fn should_use_int8(self) -> bool {
        match self {
            Self::Off => false,
            Self::On => true,
            Self::Auto => {
                let caps = cpu_caps();
                caps.avx_vnni || caps.avx512f
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SquizOcrConfig {
    pub lib_dir: PathBuf,
    pub models_dir: PathBuf,
    pub threads: usize,
    pub det_limit_side: u32,
    pub use_angle_cls: bool,
    pub idle_unload_secs: u64,
    pub prefer_quantized: bool,
    pub quantized_policy: QuantizedPolicy,
    pub execution_provider: ExecutionProviderChoice,
    pub lifecycle: LifecycleMode,
    pub expected_frames: u32,
}

pub(crate) struct ScratchBuffers {
    pub mask_words: Vec<u64>,
    pub queue: Vec<(u16, u16)>,
    pub boundary: Vec<(f32, f32)>,
    pub resizer: fr::Resizer,
    pub resize_buf: Vec<u8>,
    pub tensor_buf: Vec<f32>,
}

impl ScratchBuffers {
    fn new() -> Self {
        Self {
            mask_words: Vec::new(),
            queue: Vec::with_capacity(512),
            boundary: Vec::with_capacity(256),
            resizer: fr::Resizer::new(),
            resize_buf: Vec::new(),
            tensor_buf: Vec::new(),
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

pub struct SquizOcr {
    cfg: SquizOcrConfig,
    models: Mutex<Option<LoadedModels>>,
    loaded_flag: AtomicBool,
    last_used_epoch: AtomicU64,
    active_ep_label: Mutex<&'static str>,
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

impl SquizOcr {
    pub fn new(cfg: SquizOcrConfig) -> Self {
        let initial_ep = preview_ep_label(&cfg);
        Self {
            cfg,
            models: Mutex::new(None),
            loaded_flag: AtomicBool::new(false),
            last_used_epoch: AtomicU64::new(0),
            active_ep_label: Mutex::new(initial_ep),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded_flag.load(Ordering::Relaxed)
    }

    /// Human-readable hardware & execution provider summary for `/health` and diagnostics.
    pub fn compute_label(&self) -> String {
        let ep = self
            .active_ep_label
            .lock()
            .map(|g| *g)
            .unwrap_or("CPU");
        format!("{} | EP: {ep}", cpu_caps())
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
    ) -> Result<DocumentOutput, SquizError> {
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

        Ok(DocumentOutput {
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
    ) -> Result<(String, Option<f64>, Vec<OcrBoxOut>), SquizError> {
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
            .map_err(|_| SquizError::internal("OCR engine lock poisoned"))?;
        if guard.is_none() {
            *guard = Some(self.load_models()?);
            self.loaded_flag.store(true, Ordering::Relaxed);
        }
        let models = guard
            .as_mut()
            .ok_or_else(|| SquizError::internal("OCR models unavailable"))?;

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

        // 4. Rectify each tilted quad via fused perspective warp -> RECOGNIZE_STRIP_HEIGHT
        let mut crops: Vec<(usize, RgbImage)> = Vec::with_capacity(quads.len());
        for (idx, q) in quads.iter().enumerate() {
            if let Some(crop) =
                extract_quad_crop_for_rec(img, q, RECOGNIZE_STRIP_HEIGHT, RECOGNIZE_MAX_WIDTH)
            {
                crops.push((idx, crop));
            }
        }

        // 5. Optional 180-degree orientation classifier
        if let Some(cls_sess) = models.cls.as_mut() {
            classify_orientation(cls_sess, &mut models.scratch, &mut crops)?;
        }

        // 6. Aspect-ratio-sorted mini-batch PP-OCRv5/v6 recognition
        let rec_results =
            run_recognition(&mut models.rec, &models.vocab, &mut models.scratch, &crops)?;
        self.last_used_epoch.store(unix_now(), Ordering::Relaxed);
        // Release ONNX mutex before layout reconstruction so concurrent requests aren't blocked on CPU layout work
        drop(guard);

        let mut recognized = Vec::with_capacity(rec_results.len());
        let mut out_boxes = Vec::with_capacity(rec_results.len());
        for (orig_idx, text, conf) in rec_results {
            if text.is_empty() || conf < RECOGNIZE_MIN_CONFIDENCE {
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

    fn load_models(&self) -> Result<LoadedModels, SquizError> {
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
            Err(msg) => return Err(SquizError::internal(msg.clone())),
        };

        let use_int8 = self.cfg.prefer_quantized || self.cfg.quantized_policy.should_use_int8();
        let det_path = resolve_model_file(&self.cfg.models_dir, "det_int8.onnx", "det.onnx", use_int8);
        let rec_path = resolve_model_file(&self.cfg.models_dir, "rec_int8.onnx", "rec.onnx", use_int8);
        let cls_path = self.cfg.models_dir.join("cls.onnx");
        let dict_path = self.cfg.models_dir.join("dict.txt");

        let (det, active_ep) = build_session(env, &det_path, &self.cfg)?;
        let (rec, _) = build_session(env, &rec_path, &self.cfg)?;
        let cls = if self.cfg.use_angle_cls && cls_path.exists() {
            Some(build_session(env, &cls_path, &self.cfg)?.0)
        } else {
            None
        };
        if let Ok(mut ep_guard) = self.active_ep_label.lock() {
            *ep_guard = active_ep;
        }

        // Load dictionary from dict.txt, or fall back to ONNX embedded `character` metadata (PP-OCRv5/v6)
        let dict_raw = if dict_path.exists() {
            std::fs::read_to_string(&dict_path).map_err(|e| {
                SquizError::internal(format!("Failed reading {}: {e}", dict_path.display()))
            })?
        } else if let Ok(meta) = rec.metadata() {
            meta.custom("character").ok_or_else(|| {
                SquizError::internal(format!(
                    "Neither {} nor embedded ONNX `character` metadata found",
                    dict_path.display()
                ))
            })?
        } else {
            return Err(SquizError::internal(format!(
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

/// Estimate the initial EP label before `libonnxruntime.so` is lazily loaded.
fn preview_ep_label(cfg: &SquizOcrConfig) -> &'static str {
    let gpu = probe_gpu_availability();
    match cfg.execution_provider {
        ExecutionProviderChoice::Cpu => "CPU",
        ExecutionProviderChoice::Cuda => {
            if gpu.nvidia_or_dxg {
                "CUDA (lazy)"
            } else {
                "CPU (CUDA requested, no GPU node)"
            }
        }
        ExecutionProviderChoice::Xnnpack => "XNNPACK (lazy)",
        ExecutionProviderChoice::OpenVino => "OpenVINO (lazy)",
        ExecutionProviderChoice::DirectMl => {
            if gpu.directml_available {
                "DirectML (lazy)"
            } else {
                "CPU (DirectML requested, unavailable on host)"
            }
        }
        ExecutionProviderChoice::Auto => {
            let decision = route_ocr_workload(cfg);
            match decision.backend {
                ExecutionBackend::GpuCompute if gpu.nvidia_or_dxg => "CUDA (auto, lazy)",
                ExecutionBackend::GpuCompute if gpu.directml_available => "DirectML (auto, lazy)",
                ExecutionBackend::GpuCompute if gpu.drm_render_node => "OpenVINO (auto, lazy)",
                _ => "CPU SIMD (auto)",
            }
        }
    }
}

/// Evaluate the Headless GPU Cold-Start Crossover Law via `squiz_hw::WorkloadRouter`.
fn route_ocr_workload(cfg: &SquizOcrConfig) -> squiz_hw::RouteDecision {
    let router = WorkloadRouter::host();
    let frames = cfg.expected_frames.max(1);
    let side = u64::from(cfg.det_limit_side.max(640));
    let pixels_per_frame = side.saturating_mul(side);
    // PP-OCRv4 DBNet + PP-OCRv5/v6 Rec executes ~2.5-6 GFLOPs per page; persistent daemons
    // amortize driver init across requests so we give them high op count when GPU is present.
    let estimated_ops = match cfg.lifecycle {
        LifecycleMode::PersistentDaemon => 2_500_000_000u64,
        LifecycleMode::OneShotCli => u64::from(frames).saturating_mul(2_500_000_000u64),
    };
    let total_pixels = match cfg.lifecycle {
        LifecycleMode::PersistentDaemon => pixels_per_frame.saturating_mul(24),
        LifecycleMode::OneShotCli => pixels_per_frame.saturating_mul(u64::from(frames)),
    };
    router.select(WorkloadProfile {
        total_pixels,
        frame_count: frames,
        estimated_ops,
        transfer_bytes: pixels_per_frame.saturating_mul(3),
        lifecycle: cfg.lifecycle,
        gpu_backend_compiled: cfg!(any(
            feature = "cuda",
            feature = "openvino",
            all(feature = "directml", target_os = "windows")
        )),
    })
}

fn try_build_directml_ep(dml_available: bool) -> Option<ep::ExecutionProviderDispatch> {
    #[cfg(all(feature = "directml", target_os = "windows"))]
    {
        if dml_available && ep::DirectML::is_available().unwrap_or(false) {
            return Some(ep::DirectML::default().build());
        }
    }
    let _ = dml_available;
    None
}

fn try_build_cuda_ep(gpu_available: bool) -> Option<ep::ExecutionProviderDispatch> {
    #[cfg(feature = "cuda")]
    {
        if gpu_available && ep::CUDA::is_available().unwrap_or(false) {
            return Some(
                ep::CUDA::default()
                    .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
                    .with_tf32(true)
                    .build(),
            );
        }
    }
    let _ = gpu_available;
    None
}

fn try_build_openvino_ep(threads: usize) -> Option<ep::ExecutionProviderDispatch> {
    #[cfg(feature = "openvino")]
    {
        if ep::OpenVINO::is_available().unwrap_or(false) {
            return Some(
                ep::OpenVINO::default()
                    .with_num_threads(threads.max(1))
                    .build(),
            );
        }
    }
    let _ = threads;
    None
}

fn try_build_xnnpack_ep(threads: usize) -> Option<ep::ExecutionProviderDispatch> {
    #[cfg(feature = "xnnpack")]
    {
        if ep::XNNPACK::is_available().unwrap_or(false) {
            let t = NonZeroUsize::new(threads.max(1)).unwrap_or(NonZeroUsize::MIN);
            return Some(ep::XNNPACK::default().with_intra_op_num_threads(t).build());
        }
    }
    let _ = threads;
    None
}

fn build_session(
    env: &Environment,
    path: &Path,
    cfg: &SquizOcrConfig,
) -> Result<(Session, &'static str), SquizError> {
    let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
    let gpu = probe_gpu_availability();

    // Decide execution provider list obeying the Headless GPU Cold-Start Crossover Law
    let (providers, ep_label, use_xnnpack_threads, require_sequential_exec) =
        match cfg.execution_provider {
            ExecutionProviderChoice::Cpu => (vec![cpu_ep], "CPU", false, false),
            ExecutionProviderChoice::Cuda => {
                if let Some(cuda_ep) = try_build_cuda_ep(gpu.nvidia_or_dxg) {
                    (vec![cuda_ep, cpu_ep], "CUDA", false, false)
                } else {
                    eprintln!(
                        "[squiz] CUDA EP unavailable (build with `--features gpu` and GPU ONNX Runtime library); falling back to CPU"
                    );
                    (vec![cpu_ep], "CPU (CUDA fallback)", false, false)
                }
            }
            ExecutionProviderChoice::Xnnpack => {
                if let Some(xnn) = try_build_xnnpack_ep(cfg.threads) {
                    (vec![xnn, cpu_ep], "XNNPACK", true, false)
                } else {
                    (vec![cpu_ep], "CPU (XNNPACK fallback)", false, false)
                }
            }
            ExecutionProviderChoice::OpenVino => {
                if let Some(ov) = try_build_openvino_ep(cfg.threads) {
                    (vec![ov, cpu_ep], "OpenVINO", false, false)
                } else {
                    (vec![cpu_ep], "CPU (OpenVINO fallback)", false, false)
                }
            }
            ExecutionProviderChoice::DirectMl => {
                if let Some(dml) = try_build_directml_ep(gpu.directml_available) {
                    (vec![dml, cpu_ep], "DirectML", false, true)
                } else {
                    eprintln!(
                        "[squiz] DirectML EP unavailable (requires Windows build with `--features directml` and DirectML onnxruntime.dll); falling back to CPU"
                    );
                    (vec![cpu_ep], "CPU (DirectML fallback)", false, false)
                }
            }
            ExecutionProviderChoice::Auto => {
                let decision = route_ocr_workload(cfg);
                match decision.backend {
                    ExecutionBackend::GpuCompute if gpu.nvidia_or_dxg => {
                        if let Some(cuda_ep) = try_build_cuda_ep(true) {
                            (vec![cuda_ep, cpu_ep], "CUDA", false, false)
                        } else {
                            (vec![cpu_ep], "CPU", false, false)
                        }
                    }
                    ExecutionBackend::GpuCompute if gpu.directml_available => {
                        if let Some(dml) = try_build_directml_ep(true) {
                            (vec![dml, cpu_ep], "DirectML", false, true)
                        } else {
                            (vec![cpu_ep], "CPU", false, false)
                        }
                    }
                    ExecutionBackend::GpuCompute if gpu.drm_render_node => {
                        if let Some(ov) = try_build_openvino_ep(cfg.threads) {
                            (vec![ov, cpu_ep], "OpenVINO", false, false)
                        } else {
                            (vec![cpu_ep], "CPU", false, false)
                        }
                    }
                    _ => {
                        // On ARMv8.2 DotProd (e.g. Cortex-A76), opt into XNNPACK when compiled into libonnxruntime.so
                        if cpu_caps().neon_dotprod {
                            if let Some(xnn) = try_build_xnnpack_ep(cfg.threads) {
                                (vec![xnn, cpu_ep], "XNNPACK", true, false)
                            } else {
                                (vec![cpu_ep], "CPU", false, false)
                            }
                        } else {
                            (vec![cpu_ep], "CPU", false, false)
                        }
                    }
                }
            }
        };

    // Share the single ONNX global thread pool across det/rec/cls (halves thread count & glibc arenas)
    // and disable CPU memory arena hoarding so variable-shape OCR tensors return to the OS.
    let mut builder = Session::builder(env)
        .map_err(|e| SquizError::internal(format!("ORT session builder error: {e}")))?
        .with_execution_providers(providers)
        .map_err(|e| SquizError::internal(format!("ORT EP error: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| SquizError::internal(format!("ORT opt level error: {e}")))?
        .with_memory_pattern(false)
        .map_err(|e| SquizError::internal(format!("ORT memory_pattern error: {e}")))?
        .with_config_entry("session.set_denormal_as_zero", "1")
        .map_err(|e| SquizError::internal(format!("ORT denormal config error: {e}")))?;

    if require_sequential_exec {
        // ONNX Runtime DirectML requires sequential execution + disabled memory pattern
        builder = builder
            .with_parallel_execution(false)
            .map_err(|e| SquizError::internal(format!("ORT parallel_execution error: {e}")))?;
    }

    if use_xnnpack_threads {
        // Avoid threadpool contention when XNNPACK owns its own intra-op threadpool
        builder = builder
            .with_intra_op_spinning(false)
            .map_err(|e| SquizError::internal(format!("ORT intra_op_spinning error: {e}")))?
            .with_intra_threads(1)
            .map_err(|e| SquizError::internal(format!("ORT intra_threads error: {e}")))?;
    }

    let session = builder
        .commit_from_file(path)
        .map_err(|e| SquizError::internal(format!("Failed loading ONNX {}: {e}", path.display())))?;
    Ok((session, ep_label))
}

/// Resolve the first ONNX graph input tensor name (defaults to `"x"` for PP-OCR models).
pub(crate) fn first_input_name(session: &Session) -> String {
    session
        .inputs()
        .first()
        .map(|outlet| outlet.name().to_string())
        .unwrap_or_else(|| "x".to_string())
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

fn resolve_ort_lib(lib_dir: &Path) -> Result<PathBuf, SquizError> {
    #[cfg(target_os = "windows")]
    let candidates = [
        lib_dir.join("onnxruntime.dll"),
        PathBuf::from("onnxruntime.dll"),
    ];
    #[cfg(not(target_os = "windows"))]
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
    Err(SquizError::internal(format!(
        "ONNX Runtime shared library not found in {}",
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
