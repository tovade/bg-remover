//! Image decoding and the model's pre/post-processing, as written in `models/MODEL_SPEC.md`.
//!
//! The resize functions match OpenCV's `INTER_AREA` (downscale) and `INTER_LINEAR` (upscale, half-pixel
//! centres) on float images, which the Python reference (`ml/src/logo_matting/onnx_infer.py`) uses.

use std::path::Path;

use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};

/// A float image in planar layout (all of channel 0, then channel 1, …): what the model takes and gives.
#[derive(Clone, Debug)]
pub struct Planar {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

impl Planar {
    pub fn new(channels: usize, height: usize, width: usize) -> Self {
        Self { channels, height, width, data: vec![0.0; channels * height * width] }
    }

    pub fn plane(&self, c: usize) -> &[f32] {
        let n = self.height * self.width;
        &self.data[c * n..(c + 1) * n]
    }
}

/// Decodes a file, applying the EXIF orientation (phone and camera JPEGs).
pub fn load(path: &Path) -> Result<DynamicImage, String> {
    let reader = ImageReader::open(path).map_err(|e| e.to_string())?;
    decode(reader.with_guessed_format().map_err(|e| e.to_string())?)
}

/// Decodes bytes (e.g. pasted from the clipboard), applying the EXIF orientation.
pub fn load_bytes(bytes: &[u8]) -> Result<DynamicImage, String> {
    let reader = ImageReader::new(std::io::Cursor::new(bytes));
    decode(reader.with_guessed_format().map_err(|e| e.to_string())?)
}

fn decode<R: std::io::BufRead + std::io::Seek>(reader: ImageReader<R>) -> Result<DynamicImage, String> {
    let mut decoder = reader.into_decoder().map_err(|e| format!("Unsupported or broken image: {e}"))?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    Ok(img)
}

/// 8-bit RGB with any transparency flattened onto white (as training and evaluation do).
pub fn flatten_on_white(img: &DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let mut out = RgbImage::new(rgba.width(), rgba.height());
    for (o, p) in out.pixels_mut().zip(rgba.pixels()) {
        let a = p[3] as f32 / 255.0;
        for c in 0..3 {
            o[c] = (p[c] as f32 * a + 255.0 * (1.0 - a)).round() as u8;
        }
    }
    out
}

/// RGB in [0, 1], planar: the model's input layout.
pub fn to_planar(rgb: &RgbImage) -> Planar {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let mut p = Planar::new(3, h, w);
    let n = h * w;
    for (i, px) in rgb.pixels().enumerate() {
        for c in 0..3 {
            p.data[c * n + i] = px[c] as f32 / 255.0;
        }
    }
    p
}

/// The size the network runs at: unchanged, or scaled down so the long side is `max_side`.
/// Rounds half to even, like Python's `round`, so both sides pick the same size.
pub fn fit_size(height: usize, width: usize, max_side: usize) -> (usize, usize) {
    let scale = (max_side as f64 / height.max(width) as f64).min(1.0);
    let r = |x: usize| ((x as f64 * scale).round_ties_even() as usize).max(1);
    (r(height), r(width))
}

/// Per output index: the input indices it covers and their weights (summing to 1).
fn area_weights(src: usize, dst: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let (lo, hi) = (d as f64 * scale, (d as f64 + 1.0) * scale);
            let mut taps = Vec::new();
            let mut s = lo.floor() as usize;
            while (s as f64) < hi && s < src {
                let overlap = (hi.min(s as f64 + 1.0) - lo.max(s as f64)).max(0.0);
                if overlap > 1e-9 {
                    taps.push((s, (overlap / scale) as f32));
                }
                s += 1;
            }
            taps
        })
        .collect()
}

/// Downscale with an area (box) filter: each output pixel is the mean of the input area it covers.
pub fn resize_area(src: &Planar, height: usize, width: usize) -> Planar {
    let (wx, wy) = (area_weights(src.width, width), area_weights(src.height, height));
    let mut tmp = Planar::new(src.channels, src.height, width);
    for c in 0..src.channels {
        let plane = src.plane(c);
        for y in 0..src.height {
            let row = &plane[y * src.width..(y + 1) * src.width];
            for (x, taps) in wx.iter().enumerate() {
                tmp.data[(c * src.height + y) * width + x] = taps.iter().map(|&(s, w)| row[s] * w).sum();
            }
        }
    }
    let mut out = Planar::new(src.channels, height, width);
    for c in 0..src.channels {
        for (y, taps) in wy.iter().enumerate() {
            let o = (c * height + y) * width;
            for &(s, w) in taps {
                let r = (c * src.height + s) * width;
                for x in 0..width {
                    out.data[o + x] += tmp.data[r + x] * w;
                }
            }
        }
    }
    out
}

/// For each output index: the two input indices and the weight of the second (half-pixel centres,
/// clamped at the borders, like OpenCV).
fn linear_taps(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5).max(0.0);
            let i = (f.floor() as usize).min(src - 1);
            let j = (i + 1).min(src - 1);
            (i, j, (f - i as f64) as f32)
        })
        .collect()
}

/// Bilinear resize with half-pixel centres (`align_corners = false`). Used to upscale the model output.
pub fn resize_linear(src: &Planar, height: usize, width: usize) -> Planar {
    let (tx, ty) = (linear_taps(src.width, width), linear_taps(src.height, height));
    let mut out = Planar::new(src.channels, height, width);
    for c in 0..src.channels {
        let plane = src.plane(c);
        for (y, &(y0, y1, fy)) in ty.iter().enumerate() {
            let (r0, r1) = (&plane[y0 * src.width..], &plane[y1 * src.width..]);
            let o = (c * height + y) * width;
            for (x, &(x0, x1, fx)) in tx.iter().enumerate() {
                let top = r0[x0] + (r0[x1] - r0[x0]) * fx;
                let bottom = r1[x0] + (r1[x1] - r1[x0]) * fx;
                out.data[o + x] = (top + (bottom - top) * fy).clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// `src` grown to `height` × `width` at the bottom and right, repeating the last row and column (the
/// model's own padding, "replicate").
pub fn pad_replicate(src: &Planar, height: usize, width: usize) -> Planar {
    assert!(height >= src.height && width >= src.width);
    let mut out = Planar::new(src.channels, height, width);
    for c in 0..src.channels {
        let plane = src.plane(c);
        for y in 0..height {
            let row = &plane[y.min(src.height - 1) * src.width..][..src.width];
            let dst = &mut out.data[(c * height + y) * width..][..width];
            dst[..src.width].copy_from_slice(row);
            dst[src.width..].fill(row[src.width - 1]);
        }
    }
    out
}

/// The top-left `height` × `width` of `src`.
pub fn crop(src: &Planar, height: usize, width: usize) -> Planar {
    crop_at(src, 0, 0, height, width)
}

/// The `height` × `width` of `src` starting at row `top`, column `left`.
pub fn crop_at(src: &Planar, top: usize, left: usize, height: usize, width: usize) -> Planar {
    assert!(top + height <= src.height && left + width <= src.width);
    let mut out = Planar::new(src.channels, height, width);
    for c in 0..src.channels {
        for y in 0..height {
            let from = (c * src.height + top + y) * src.width + left;
            out.data[(c * height + y) * width..][..width].copy_from_slice(&src.data[from..from + width]);
        }
    }
    out
}

/// Padding `(top, bottom, left, right)` that grows an `height` × `width` network input to at least
/// `min_side` on each side, centred. Matches `centre_pad` in `ml/src/logo_matting/onnx_infer.py`.
pub fn centre_pad(height: usize, width: usize, min_side: usize) -> (usize, usize, usize, usize) {
    let (py, px) = (min_side.saturating_sub(height), min_side.saturating_sub(width));
    (py / 2, py - py / 2, px / 2, px - px / 2)
}

/// `src` with `top`/`bottom` rows and `left`/`right` columns added, repeating the edge pixels.
pub fn pad_around(src: &Planar, top: usize, bottom: usize, left: usize, right: usize) -> Planar {
    let (height, width) = (src.height + top + bottom, src.width + left + right);
    let mut out = Planar::new(src.channels, height, width);
    for c in 0..src.channels {
        let plane = src.plane(c);
        for y in 0..height {
            let sy = y.saturating_sub(top).min(src.height - 1);
            let row = &plane[sy * src.width..][..src.width];
            let dst = &mut out.data[(c * height + y) * width..][..width];
            dst[..left].fill(row[0]);
            dst[left..left + src.width].copy_from_slice(row);
            dst[left + src.width..].fill(row[src.width - 1]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_size_matches_python() {
        assert_eq!(fit_size(500, 300, 1024), (500, 300));
        assert_eq!(fit_size(2048, 1000, 1024), (1024, 500));
        assert_eq!(fit_size(3000, 7, 1024), (1024, 2));
        // 5 * 0.5 = 2.5 rounds to 2 (half to even), as Python's round does
        assert_eq!(fit_size(2048, 5, 1024), (1024, 2));
    }

    #[test]
    fn area_halving_averages_2x2_blocks() {
        let src = Planar { channels: 1, height: 2, width: 4, data: vec![0.0, 1.0, 0.2, 0.4, 1.0, 0.0, 0.6, 0.8] };
        let out = resize_area(&src, 1, 2);
        assert!((out.data[0] - 0.5).abs() < 1e-6 && (out.data[1] - 0.5).abs() < 1e-6, "{:?}", out.data);
    }

    #[test]
    fn area_non_integer_scale_keeps_the_mean() {
        let data: Vec<f32> = (0..7 * 5).map(|i| (i % 7) as f32 / 6.0).collect();
        let src = Planar { channels: 1, height: 5, width: 7, data };
        let out = resize_area(&src, 3, 3);
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!((mean(&out.data) - mean(&src.data)).abs() < 1e-5);
    }

    #[test]
    fn linear_upscale_matches_opencv_on_a_ramp() {
        // cv2.resize(np.float32([[0, 1]]), (4, 1), interpolation=cv2.INTER_LINEAR) → [0, .25, .75, 1]
        let src = Planar { channels: 1, height: 1, width: 2, data: vec![0.0, 1.0] };
        let out = resize_linear(&src, 1, 4);
        for (a, b) in out.data.iter().zip([0.0, 0.25, 0.75, 1.0]) {
            assert!((a - b).abs() < 1e-6, "{:?}", out.data);
        }
    }

    #[test]
    fn transparent_pixels_become_white() {
        let img = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(1, 1, image::Rgba([0, 0, 0, 0])));
        assert_eq!(flatten_on_white(&img).get_pixel(0, 0).0, [255, 255, 255]);
    }
    #[test]
    fn pad_then_crop_round_trips() {
        let src = Planar { channels: 2, height: 2, width: 3, data: (0..12).map(|v| v as f32).collect() };
        let big = pad_replicate(&src, 4, 5);
        // Channel 0: rows [0 1 2], [3 4 5]; the last row and column repeat.
        assert_eq!(&big.data[..20], &[0., 1., 2., 2., 2., 3., 4., 5., 5., 5., 3., 4., 5., 5., 5., 3., 4., 5., 5., 5.]);
        assert_eq!(crop(&big, 2, 3).data, src.data);
    }
    #[test]
    fn centred_padding_matches_python_and_round_trips() {
        assert_eq!(centre_pad(96, 260, 512), (208, 208, 126, 126));
        assert_eq!(centre_pad(101, 512, 512), (205, 206, 0, 0));
        assert_eq!(centre_pad(600, 700, 512), (0, 0, 0, 0));
        let src = Planar { channels: 1, height: 2, width: 2, data: vec![1., 2., 3., 4.] };
        let big = pad_around(&src, 1, 0, 1, 1);
        assert_eq!(big.data, vec![1., 1., 2., 2., 1., 1., 2., 2., 3., 3., 4., 4.]);
        assert_eq!(crop_at(&big, 1, 1, 2, 2).data, src.data);
    }
}
