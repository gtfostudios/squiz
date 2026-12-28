//! PP-OCRv4 DBNet text detection and connected-component oriented-quad extraction.

use fast_image_resize as fr;
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;

use super::geometry::{dist, min_area_rect, order_quad_points, unclip_oriented_rect, OrientedQuad};
use super::warp::resize_rgb_into;
use super::{ScratchBuffers, DET_BOX_THRESH, DET_MAX_CANDIDATES, DET_THRESH, DET_UNCLIP_RATIO};
use crate::types::OcrError;

pub(crate) fn run_detection(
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

        // Component mean probability score (tighter than full AABB mean for tilted lines)
        let box_score = score_sum / queue.len() as f32;
        if box_score < DET_BOX_THRESH {
            continue;
        }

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
