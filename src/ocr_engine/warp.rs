//! Image decoding, SIMD resizing, and pure-Rust 4-point bilinear perspective warping.

use std::io::Cursor;

use fast_image_resize as fr;
use image::codecs::gif::GifDecoder;
use image::{AnimationDecoder, DynamicImage, ImageDecoder, ImageReader, RgbImage};

use super::geometry::{dist, OrientedQuad};
use crate::types::OcrError;

pub(crate) fn decode_image_frames(raw: &[u8], ext: &str) -> Result<Vec<RgbImage>, OcrError> {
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

pub(crate) fn resize_rgb(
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
pub(crate) fn resize_rgb_into<'a>(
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

/// Extract a rectified horizontal RGB crop from an oriented 4-point quad using bilinear sampling.
/// Falls back to a fast direct axis-aligned crop when the box is nearly horizontal (< ~2 deg tilt).
pub(crate) fn extract_quad_crop(img: &RgbImage, q: &OrientedQuad) -> Option<RgbImage> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn bilinear_warp_rectifies_tilted_white_bar() {
        // Draw a 10-deg tilted white strip inside a black 120x80 image
        let mut img = RgbImage::from_pixel(120, 80, Rgb([0, 0, 0]));
        let angle = 10.0_f32.to_radians();
        let (ca, sa) = (angle.cos(), angle.sin());
        let (cx, cy) = (60.0f32, 40.0f32);
        for y in 0..80 {
            for x in 0..120 {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let u = dx * ca + dy * sa;
                let v = -dx * sa + dy * ca;
                if u.abs() <= 30.0 && v.abs() <= 5.0 {
                    img.put_pixel(x, y, Rgb([255, 255, 255]));
                }
            }
        }
        let corner = |u: f32, v: f32| (cx + u * ca - v * sa, cy + u * sa + v * ca);
        let tl = corner(-26.0, -3.0);
        let tr = corner(26.0, -3.0);
        let br = corner(26.0, 3.0);
        let bl = corner(-26.0, 3.0);
        let quad = OrientedQuad {
            pts: [tl, tr, br, bl],
            x1: tl.0.min(bl.0),
            y1: tl.1.min(tr.1),
            x2: tr.0.max(br.0),
            y2: bl.1.max(br.1),
        };
        let crop = extract_quad_crop(&img, &quad).expect("warp crop");
        assert!(crop.width() >= 50);
        assert!(crop.height() >= 5);
        // Interior pixels of the rectified crop should be bright white
        let center_px = crop.get_pixel(crop.width() / 2, crop.height() / 2);
        assert!(
            center_px[0] > 240 && center_px[1] > 240 && center_px[2] > 240,
            "expected white center pixel, got {:?}",
            center_px
        );
    }
}
