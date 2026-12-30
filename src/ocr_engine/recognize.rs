//! PP-OCR angle classification, aspect-ratio-sorted batch recognition, and CTC greedy decoding.

use fast_image_resize as fr;
use image::RgbImage;
use ort::session::Session;
use ort::value::TensorRef;

use super::warp::resize_rgb_into;
use super::{
    first_input_name, ScratchBuffers, ORIENT_FLIP_CONFIDENCE, ORIENT_INPUT_HEIGHT,
    ORIENT_INPUT_WIDTH, RECOGNIZE_MAX_WIDTH, RECOGNIZE_STRIP_HEIGHT,
};
use crate::types::SquizError;

pub(crate) fn classify_orientation(
    cls: &mut Session,
    scratch: &mut ScratchBuffers,
    crops: &mut [(usize, RgbImage)],
) -> Result<(), SquizError> {
    const ORIENT_BATCH_SIZE: usize = 16;
    let hw = (ORIENT_INPUT_WIDTH as usize) * (ORIENT_INPUT_HEIGHT as usize);
    let input_name = first_input_name(cls);

    for chunk in crops.chunks_mut(ORIENT_BATCH_SIZE) {
        let bs = chunk.len();
        let tensor_len = bs * 3 * hw;
        if scratch.tensor_buf.len() < tensor_len {
            scratch.tensor_buf.resize(tensor_len, 0.0);
        }
        let data = &mut scratch.tensor_buf[..tensor_len];
        data.fill(0.0);

        for (b, (_, crop)) in chunk.iter().enumerate() {
            let ratio = crop.width() as f32 / crop.height().max(1) as f32;
            let resized_w =
                ((ORIENT_INPUT_HEIGHT as f32 * ratio).ceil() as u32).clamp(1, ORIENT_INPUT_WIDTH);
            let raw = resize_rgb_into(
                &mut scratch.resizer,
                &mut scratch.resize_buf,
                crop,
                resized_w,
                ORIENT_INPUT_HEIGHT,
                fr::FilterType::Bilinear,
            )?;
            let base = b * 3 * hw;
            let (ch_b, rest) = data[base..base + 3 * hw].split_at_mut(hw);
            let (ch_g, ch_r) = rest.split_at_mut(hw);
            const NORM_SCALE: [f32; 3] = [2.0 / 255.0; 3];
            const NORM_BIAS: [f32; 3] = [-1.0; 3];
            let rw = resized_w as usize;
            let cw = ORIENT_INPUT_WIDTH as usize;
            for y in 0..ORIENT_INPUT_HEIGHT as usize {
                let src_row = &raw[y * rw * 3..(y + 1) * rw * 3];
                let dst_row = y * cw;
                squiz_hw::rgb_u8_to_bgr_nchw_f32(
                    src_row,
                    &mut ch_b[dst_row..dst_row + rw],
                    &mut ch_g[dst_row..dst_row + rw],
                    &mut ch_r[dst_row..dst_row + rw],
                    NORM_SCALE,
                    NORM_BIAS,
                );
            }
        }

        let tensor = TensorRef::from_array_view((
            [bs, 3, ORIENT_INPUT_HEIGHT as usize, ORIENT_INPUT_WIDTH as usize],
            &*data,
        ))
        .map_err(|e| SquizError::internal(format!("Orientation tensor error: {e}")))?;
        let outputs = cls
            .run(ort::inputs![input_name.as_str() => tensor])
            .map_err(|e| SquizError::internal(format!("Orientation inference error: {e}")))?;
        let (_, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| SquizError::internal(format!("Orientation extract error: {e}")))?;

        for (b, (_, crop)) in chunk.iter_mut().enumerate() {
            let p0 = probs.get(b * 2).copied().unwrap_or(1.0);
            let p180 = probs.get(b * 2 + 1).copied().unwrap_or(0.0);
            if p180 > p0 && p180 >= ORIENT_FLIP_CONFIDENCE {
                *crop = image::imageops::rotate180(crop);
            }
        }
    }

    Ok(())
}

pub(crate) fn run_recognition(
    rec: &mut Session,
    vocab: &[String],
    scratch: &mut ScratchBuffers,
    crops: &[(usize, RgbImage)],
) -> Result<Vec<(usize, String, f32)>, SquizError> {
    // 1. Sort crop indices by target width so adaptive mini-batches minimize zero-padding & peak tensor RAM
    let mut items: Vec<(usize, u32)> = crops
        .iter()
        .enumerate()
        .map(|(i, (_, crop))| {
            let ratio = crop.width() as f32 / crop.height().max(1) as f32;
            let tw = ((RECOGNIZE_STRIP_HEIGHT as f32 * ratio).ceil() as u32)
                .clamp(16, RECOGNIZE_MAX_WIDTH);
            (i, tw)
        })
        .collect();
    items.sort_by_key(|&(_, tw)| tw);

    let mut results = Vec::with_capacity(crops.len());
    let input_name = first_input_name(rec);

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
        let hw = (pad_w as usize) * (RECOGNIZE_STRIP_HEIGHT as usize);
        let tensor_len = bs * 3 * hw;
        if scratch.tensor_buf.len() < tensor_len {
            scratch.tensor_buf.resize(tensor_len, 0.0);
        }
        let data = &mut scratch.tensor_buf[..tensor_len];
        data.fill(0.0);

        for (b, &(ci, tw)) in batch.iter().enumerate() {
            let crop = &crops[ci].1;
            let raw = resize_rgb_into(
                &mut scratch.resizer,
                &mut scratch.resize_buf,
                crop,
                tw,
                RECOGNIZE_STRIP_HEIGHT,
                fr::FilterType::Bilinear,
            )?;
            let base = b * 3 * hw;
            let (ch_b, rest) = data[base..base + 3 * hw].split_at_mut(hw);
            let (ch_g, ch_r) = rest.split_at_mut(hw);
            const NORM_SCALE: [f32; 3] = [2.0 / 255.0; 3];
            const NORM_BIAS: [f32; 3] = [-1.0; 3];
            let tw_u = tw as usize;
            let pw_u = pad_w as usize;
            for y in 0..RECOGNIZE_STRIP_HEIGHT as usize {
                let src_row = &raw[y * tw_u * 3..(y + 1) * tw_u * 3];
                let row_dst = y * pw_u;
                squiz_hw::rgb_u8_to_bgr_nchw_f32(
                    src_row,
                    &mut ch_b[row_dst..row_dst + tw_u],
                    &mut ch_g[row_dst..row_dst + tw_u],
                    &mut ch_r[row_dst..row_dst + tw_u],
                    NORM_SCALE,
                    NORM_BIAS,
                );
            }
        }

        let tensor = TensorRef::from_array_view((
            [bs, 3, RECOGNIZE_STRIP_HEIGHT as usize, pad_w as usize],
            &*data,
        ))
        .map_err(|e| SquizError::internal(format!("Rec tensor error: {e}")))?;
        let outputs = rec
            .run(ort::inputs![input_name.as_str() => tensor])
            .map_err(|e| SquizError::internal(format!("Rec inference error: {e}")))?;

        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| SquizError::internal(format!("Rec extract error: {e}")))?;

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
        let (best_idx, best_val) = squiz_hw::argmax_f32(row).unwrap_or((0, f32::NEG_INFINITY));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_greedy_decode_collapses_repeats_and_blanks() {
        let vocab = vec!["".to_string(), "h".to_string(), "i".to_string()];
        // Sequence: [h, h, blank, i, i] -> "hi"
        let logits = [
            0.1, 0.9, 0.0, // h
            0.1, 0.8, 0.1, // h (repeat collapsed)
            0.9, 0.0, 0.1, // blank
            0.0, 0.1, 0.9, // i
            0.1, 0.1, 0.8, // i (repeat collapsed)
        ];
        let (text, conf) = ctc_greedy_decode(&logits, 5, 3, &vocab);
        assert_eq!(text, "hi");
        assert!((conf - 0.9).abs() < 1e-4);
    }
}
