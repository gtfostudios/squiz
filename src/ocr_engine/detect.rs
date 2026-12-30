//! PP-OCRv4 text detection and connected-component oriented-quad extraction.

use fast_image_resize as fr;
use image::RgbImage;
use ort::session::Session;
use ort::value::TensorRef;

use super::geometry::{
    dist, expand_oriented_quad, fit_oriented_bounds, order_quad_points, OrientedQuad,
};
use super::warp::resize_rgb_into;
use super::{
    first_input_name, ScratchBuffers, DETECT_MAX_REGIONS, DETECT_PIXEL_THRESH,
    DETECT_QUAD_EXPANSION, DETECT_REGION_SCORE_MIN,
};
use crate::types::SquizError;

pub(crate) fn run_detection(
    det: &mut Session,
    scratch: &mut ScratchBuffers,
    img: &RgbImage,
    limit_side: u32,
) -> Result<Vec<OrientedQuad>, SquizError> {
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

    // 2. Pack NCHW f32 tensor (ImageNet mean/std in BGR order) via runtime-dispatched SIMD (`squiz-hw`)
    let hw = (det_w as usize) * (det_h as usize);
    let tensor_len = 3 * hw;
    if scratch.tensor_buf.len() < tensor_len {
        scratch.tensor_buf.resize(tensor_len, 0.0);
    }
    let tensor_slice = &mut scratch.tensor_buf[..tensor_len];
    let (ch_b, rest) = tensor_slice.split_at_mut(hw);
    let (ch_g, ch_r) = rest.split_at_mut(hw);
    // Pre-folded affine constants: (px / 255.0 - mean) / std == px * scale + bias
    const SCALE_BGR: [f32; 3] = [
        1.0 / (255.0 * 0.229),
        1.0 / (255.0 * 0.224),
        1.0 / (255.0 * 0.225),
    ];
    const BIAS_BGR: [f32; 3] = [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225];
    squiz_hw::rgb_u8_to_bgr_nchw_f32(resized_raw, ch_b, ch_g, ch_r, SCALE_BGR, BIAS_BGR);

    let input_name = first_input_name(det);
    let input_tensor = TensorRef::from_array_view((
        [1usize, 3, det_h as usize, det_w as usize],
        &*tensor_slice,
    ))
    .map_err(|e| SquizError::internal(format!("Det tensor error: {e}")))?;
    let outputs = det
        .run(ort::inputs![input_name.as_str() => input_tensor])
        .map_err(|e| SquizError::internal(format!("Det inference error: {e}")))?;

    let (shape, prob_map) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| SquizError::internal(format!("Det output extract error: {e}")))?;

    let out_h = shape[2] as usize;
    let out_w = shape[3] as usize;

    // 3. Extract oriented 4-point quads via connected components + minimum-area OBB fitting
    Ok(extract_text_quads(
        prob_map,
        out_w,
        out_h,
        orig_w as f32,
        orig_h as f32,
        scratch,
    ))
}

fn extract_text_quads(
    prob: &[f32],
    w: usize,
    h: usize,
    orig_w: f32,
    orig_h: f32,
    scratch: &mut ScratchBuffers,
) -> Vec<OrientedQuad> {
    let n = w * h;
    if prob.len() < n || w == 0 || h == 0 || w > u16::MAX as usize || h > u16::MAX as usize {
        return Vec::new();
    }

    // 1. SIMD-threshold `prob > DETECT_PIXEL_THRESH` into a packed u64 bitmask (8x smaller than Vec<u8>)
    let word_count = n.div_ceil(64);
    if scratch.mask_words.len() < word_count {
        scratch.mask_words.resize(word_count, 0);
    }
    let mask_words = &mut scratch.mask_words[..word_count];
    squiz_hw::threshold_f32_gt_bitmask(&prob[..n], DETECT_PIXEL_THRESH, mask_words);

    let queue = &mut scratch.queue;
    let boundary = &mut scratch.boundary;
    let mut quads: Vec<OrientedQuad> = Vec::new();

    let scale_x = orig_w / w as f32;
    let scale_y = orig_h / h as f32;

    // 2. Scan 64 pixels per cycle via `trailing_zeros()`, clearing visited bits directly in `mask_words`
    for word_idx in 0..word_count {
        while mask_words[word_idx] != 0 {
            let bit = mask_words[word_idx].trailing_zeros() as usize;
            mask_words[word_idx] &= !(1u64 << bit);
            let start = (word_idx << 6) | bit;
            if start >= n {
                break;
            }
            let sy = (start / w) as u16;
            let sx = (start % w) as u16;

            queue.clear();
            boundary.clear();
            queue.push((sx, sy));

            let mut min_x = sx as usize;
            let mut max_x = sx as usize;
            let mut min_y = sy as usize;
            let mut max_y = sy as usize;
            let mut score_sum = 0.0f32;
            let mut head = 0usize;

            while head < queue.len() {
                let (xu, yu) = queue[head];
                head += 1;
                let x = xu as usize;
                let y = yu as usize;
                let idx = y * w + x;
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
                    let bit_m = 1u64 << (nb & 63);
                    if (mask_words[nb >> 6] & bit_m) != 0 {
                        mask_words[nb >> 6] &= !bit_m;
                        queue.push((xu - 1, yu));
                    } else if prob[nb] <= DETECT_PIXEL_THRESH {
                        is_border = true;
                    }
                }
                if x + 1 < w {
                    let nb = idx + 1;
                    let bit_m = 1u64 << (nb & 63);
                    if (mask_words[nb >> 6] & bit_m) != 0 {
                        mask_words[nb >> 6] &= !bit_m;
                        queue.push((xu + 1, yu));
                    } else if prob[nb] <= DETECT_PIXEL_THRESH {
                        is_border = true;
                    }
                }
                if y > 0 {
                    let nb = idx - w;
                    let bit_m = 1u64 << (nb & 63);
                    if (mask_words[nb >> 6] & bit_m) != 0 {
                        mask_words[nb >> 6] &= !bit_m;
                        queue.push((xu, yu - 1));
                    } else if prob[nb] <= DETECT_PIXEL_THRESH {
                        is_border = true;
                    }
                }
                if y + 1 < h {
                    let nb = idx + w;
                    let bit_m = 1u64 << (nb & 63);
                    if (mask_words[nb >> 6] & bit_m) != 0 {
                        mask_words[nb >> 6] &= !bit_m;
                        queue.push((xu, yu + 1));
                    } else if prob[nb] <= DETECT_PIXEL_THRESH {
                        is_border = true;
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

            // Component mean probability score (tighter than full AABB mean for tilted lines)
            let box_score = score_sum / queue.len() as f32;
            if box_score < DETECT_REGION_SCORE_MIN {
                continue;
            }

            let rect = fit_oriented_bounds(boundary);
            let expanded = expand_oriented_quad(rect, DETECT_QUAD_EXPANSION);
            let ordered = order_quad_points(expanded);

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
                if quads.len() >= DETECT_MAX_REGIONS {
                    return quads;
                }
            }
        }
    }

    quads
}
