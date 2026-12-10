//! Turns the model's output into the final cut-out, with the user's adjustments.

use image::{RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::imaging::{Planar, resize_area};
use crate::touchup::{self, Stroke};

/// The user's adjustments. Defaults leave the model's result untouched.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    /// Use the model's cleaned colours at the edges (no background fringe) instead of the original pixels.
    pub clean_edges: bool,
    /// 0–0.5: alpha below this becomes 0 (removes faint haze, shadows, glows).
    pub remove_faint: f32,
    /// 0–0.5: alpha above 1 − this becomes 1 (makes semi-transparent logo parts solid).
    pub solidify: f32,
    /// Softens the outline: blur radius in pixels of the full-size image.
    pub feather: f32,
    /// Crop to the logo, then add `padding` transparent pixels on each side.
    pub trim: bool,
    pub padding: u32,
    /// SVG export: the most colours to keep (0 = all of them).
    pub svg_colors: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            clean_edges: true,
            remove_faint: 0.0,
            solidify: 0.0,
            feather: 0.0,
            trim: false,
            padding: 0,
            svg_colors: 0,
        }
    }
}

/// One image's model output plus its original pixels, all the same size.
pub struct Cutout {
    pub alpha: Vec<f32>,
    /// The model's foreground colours (background removed from the edges).
    pub fg: RgbImage,
    /// The original pixels (transparency flattened onto white).
    pub original: RgbImage,
}

/// Below this share of opaque pixels a result counts as "almost nothing kept": the model may have
/// taken the logo for background (`docs/RESULTS.md`, "Small images"), so the app says so.
pub const NEARLY_EMPTY: f32 = 0.001;

impl Cutout {
    /// Whether the model kept almost nothing (under [`NEARLY_EMPTY`] of the pixels at least half opaque).
    pub fn nearly_empty(&self) -> bool {
        let kept = self.alpha.iter().filter(|&&a| a >= 0.5).count();
        (kept as f32) < NEARLY_EMPTY * self.alpha.len() as f32
    }

    /// From the model's output (4 × H × W, full size) and the original image.
    pub fn new(matte: &Planar, original: RgbImage) -> Self {
        let n = matte.height * matte.width;
        let mut fg = RgbImage::new(matte.width as u32, matte.height as u32);
        for (i, px) in fg.pixels_mut().enumerate() {
            for c in 0..3 {
                px[c] = to_u8(matte.data[(c + 1) * n + i]);
            }
        }
        Self { alpha: matte.plane(0).to_vec(), fg, original }
    }

    pub fn width(&self) -> u32 {
        self.fg.width()
    }

    pub fn height(&self) -> u32 {
        self.fg.height()
    }

    /// A smaller copy for fast previews (area filter), or `None` if it already fits.
    pub fn downscaled(&self, max_side: u32) -> Option<Cutout> {
        let (w, h) = (self.width() as usize, self.height() as usize);
        let (nh, nw) = crate::imaging::fit_size(h, w, max_side as usize);
        if (nh, nw) == (h, w) {
            return None;
        }
        let mut p = Planar::new(7, h, w);
        let n = h * w;
        p.data[..n].copy_from_slice(&self.alpha);
        for (i, (f, o)) in self.fg.pixels().zip(self.original.pixels()).enumerate() {
            for c in 0..3 {
                p.data[(1 + c) * n + i] = f[c] as f32 / 255.0;
                p.data[(4 + c) * n + i] = o[c] as f32 / 255.0;
            }
        }
        let s = resize_area(&p, nh, nw);
        let m = nh * nw;
        let rgb = |base: usize| {
            RgbImage::from_fn(nw as u32, nh as u32, |x, y| {
                let i = y as usize * nw + x as usize;
                image::Rgb([0, 1, 2].map(|c| to_u8(s.data[(base + c) * m + i])))
            })
        };
        Some(Cutout { alpha: s.data[..m].to_vec(), fg: rgb(1), original: rgb(4) })
    }
}

fn to_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The final RGBA image. `scale` is this cut-out's size relative to the full image (< 1 for previews),
/// so pixel-sized settings (feather, padding) and touch-up strokes look the same in the preview as in
/// the export.
/// The alpha after the faint/solidify sliders and the touch-ups, before feathering: what the user
/// accepted as right. Also returns the touch-up mask (see `touchup::mask`).
fn corrected(cut: &Cutout, s: &Settings, scale: f32, edits: &[Stroke]) -> (Vec<f32>, Option<Vec<f32>>) {
    let (w, h) = (cut.width() as usize, cut.height() as usize);
    let lo = s.remove_faint.clamp(0.0, 0.5);
    let hi = (1.0 - s.solidify.clamp(0.0, 0.5)).max(lo + 0.01);
    let mut alpha: Vec<f32> = cut.alpha.iter().map(|&a| ((a - lo) / (hi - lo)).clamp(0.0, 1.0)).collect();
    // Touch-up wins over the model and the sliders: kept areas become solid, removed ones empty.
    let edit = touchup::mask(edits, w, h, scale);
    if let Some(m) = &edit {
        for (a, &m) in alpha.iter_mut().zip(m) {
            *a = if m > 0.0 { *a + (1.0 - *a) * m } else { *a * (1.0 + m) };
        }
    }
    (alpha, edit)
}

/// The alpha after the sliders and touch-ups, without feather or trim (for bad-result reports).
pub fn adjusted_alpha(cut: &Cutout, s: &Settings, scale: f32, edits: &[Stroke]) -> Vec<f32> {
    corrected(cut, s, scale, edits).0
}

pub fn render(cut: &Cutout, s: &Settings, scale: f32, edits: &[Stroke]) -> RgbaImage {
    let (w, h) = (cut.width() as usize, cut.height() as usize);
    let (mut alpha, edit) = corrected(cut, s, scale, edits);
    let sigma = s.feather * scale;
    if sigma > 0.05 {
        alpha = gaussian_blur(&alpha, w, h, sigma);
    }

    let colours = if s.clean_edges { &cut.fg } else { &cut.original };
    let mut out = RgbaImage::new(w as u32, h as u32);
    for (i, (px, c)) in out.pixels_mut().zip(colours.pixels()).enumerate() {
        let a = to_u8(alpha[i]);
        // Where the user kept something the model dropped, its cleaned colour means nothing: use the
        // original pixel.
        let mut c = *c;
        if let Some(m) = edit.as_ref().map(|m| m[i]).filter(|&m| m > 0.0) {
            let o = cut.original.get_pixel((i % w) as u32, (i / w) as u32);
            for k in 0..3 {
                c[k] = (c[k] as f32 + (o[k] as f32 - c[k] as f32) * m).round() as u8;
            }
        }
        // Fully transparent pixels get black: smaller files, no hidden colours.
        *px = if a == 0 { image::Rgba([0, 0, 0, 0]) } else { image::Rgba([c[0], c[1], c[2], a]) };
    }
    if s.trim { trim(&out, (s.padding as f32 * scale).round() as u32) } else { out }
}

/// Crops to the non-transparent pixels and adds a transparent margin.
fn trim(img: &RgbaImage, padding: u32) -> RgbaImage {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] > 0 {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    if x0 == u32::MAX {
        return img.clone(); // nothing left: keep the canvas rather than return an empty image
    }
    let (cw, ch) = (x1 - x0 + 1, y1 - y0 + 1);
    let mut out = RgbaImage::new(cw + 2 * padding, ch + 2 * padding);
    image::imageops::replace(&mut out, &image::imageops::crop_imm(img, x0, y0, cw, ch).to_image(), padding as i64, padding as i64);
    out
}

fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil() as isize;
    let kernel: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = kernel.iter().sum();
    let kernel: Vec<f32> = kernel.iter().map(|k| k / sum).collect();
    let pass = |src: &[f32], horizontal: bool| {
        let mut out = vec![0.0; src.len()];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (k, &kv) in kernel.iter().enumerate() {
                    let d = k as isize - r;
                    let (sx, sy) = if horizontal {
                        ((x as isize + d).clamp(0, w as isize - 1) as usize, y)
                    } else {
                        (x, (y as isize + d).clamp(0, h as isize - 1) as usize)
                    };
                    acc += src[sy * w + sx] * kv;
                }
                out[y * w + x] = acc;
            }
        }
        out
    };
    pass(&pass(src, true), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cutout(alpha: Vec<f32>, w: u32, h: u32) -> Cutout {
        Cutout {
            alpha,
            fg: RgbImage::from_pixel(w, h, image::Rgb([200, 10, 10])),
            original: RgbImage::from_pixel(w, h, image::Rgb([90, 90, 90])),
        }
    }

    #[test]
    fn defaults_keep_the_model_result() {
        let c = cutout(vec![0.0, 0.5, 1.0, 0.002], 4, 1);
        let out = render(&c, &Settings::default(), 1.0, &[]);
        let a: Vec<u8> = out.pixels().map(|p| p[3]).collect();
        assert_eq!(a, vec![0, 128, 255, 1]);
        assert_eq!(out.get_pixel(0, 0).0, [0, 0, 0, 0]); // transparent → black
        assert_eq!(out.get_pixel(2, 0).0, [200, 10, 10, 255]); // cleaned colours
    }

    #[test]
    fn flags_results_that_keep_almost_nothing() {
        let mut a = vec![0.0; 10_000];
        assert!(cutout(a.clone(), 100, 100).nearly_empty());
        a[..9].fill(1.0); // 0.09%
        assert!(cutout(a.clone(), 100, 100).nearly_empty());
        a[..10].fill(1.0); // 0.1%
        assert!(!cutout(a, 100, 100).nearly_empty());
    }

    #[test]
    fn faint_and_solidify_stretch_alpha() {
        let c = cutout(vec![0.05, 0.5, 0.95], 3, 1);
        let s = Settings { remove_faint: 0.1, solidify: 0.1, ..Settings::default() };
        let a: Vec<u8> = render(&c, &s, 1.0, &[]).pixels().map(|p| p[3]).collect();
        assert_eq!(a, vec![0, 128, 255]);
    }

    #[test]
    fn original_colours_when_clean_edges_is_off() {
        let c = cutout(vec![1.0], 1, 1);
        let s = Settings { clean_edges: false, ..Settings::default() };
        assert_eq!(render(&c, &s, 1.0, &[]).get_pixel(0, 0).0, [90, 90, 90, 255]);
    }

    #[test]
    fn trim_crops_to_the_logo_with_padding() {
        let mut alpha = vec![0.0; 10 * 8];
        alpha[3 * 10 + 4] = 1.0; // one opaque pixel at (4, 3)
        alpha[5 * 10 + 6] = 1.0; // and at (6, 5)
        let s = Settings { trim: true, padding: 2, ..Settings::default() };
        let out = render(&cutout(alpha, 10, 8), &s, 1.0, &[]);
        assert_eq!(out.dimensions(), (3 + 4, 3 + 4));
        assert_eq!(out.get_pixel(2, 2)[3], 255);
        assert_eq!(out.get_pixel(0, 0)[3], 0);
    }

    #[test]
    fn feather_softens_a_hard_edge() {
        let alpha: Vec<f32> = (0..20).map(|x| if x < 10 { 0.0 } else { 1.0 }).collect();
        let s = Settings { feather: 2.0, ..Settings::default() };
        let a: Vec<u8> = render(&cutout(alpha, 20, 1), &s, 1.0, &[]).pixels().map(|p| p[3]).collect();
        assert!(a[9] > 0 && a[10] < 255 && a[0] == 0 && a[19] == 255, "{a:?}");
    }

    #[test]
    fn touch_up_keeps_and_removes() {
        // The model kept the left half only.
        let alpha: Vec<f32> = (0..20 * 10).map(|i| if i % 20 < 10 { 1.0 } else { 0.0 }).collect();
        let keep = Stroke { keep: true, radius: 2.0, points: vec![[15.0, 5.0]] };
        let remove = Stroke { keep: false, radius: 2.0, points: vec![[5.0, 5.0]] };
        let out = render(&cutout(alpha, 20, 10), &Settings::default(), 1.0, &[keep, remove]);
        // Kept: solid, with the original colour (the model's colour is meaningless there).
        assert_eq!(out.get_pixel(15, 5).0, [90, 90, 90, 255]);
        // Removed: empty.
        assert_eq!(out.get_pixel(5, 5)[3], 0);
        // Untouched pixels keep the model's result.
        assert_eq!(out.get_pixel(1, 1).0, [200, 10, 10, 255]);
        assert_eq!(out.get_pixel(18, 1)[3], 0);
    }

    #[test]
    fn preview_copy_is_smaller_and_keeps_the_mean() {
        let c = cutout((0..64 * 32).map(|i| (i % 2) as f32).collect(), 64, 32);
        let small = c.downscaled(16).unwrap();
        assert_eq!((small.width(), small.height()), (16, 8));
        assert!(small.alpha.iter().all(|&a| (a - 0.5).abs() < 1e-5));
        assert!(c.downscaled(64).is_none());
    }
}
