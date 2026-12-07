//! SVG export: traces the cut-out into flat-colour vector shapes with vtracer.
//!
//! SVG paths have hard edges, so the alpha becomes a yes/no at 50%. Semi-transparent parts of a logo
//! (glass, shadows) come out solid; "Remove faint pixels" drops them first if they shouldn't.

use image::imageops::{self, FilterType};
use image::{Rgba, RgbaImage};
use vtracer::{ColorImage, Config, Hierarchical, Preset};

/// Alpha at or above this is part of a shape; below it is empty.
const SOLID: u8 = 128;

/// Small images are traced at up to this size (long side), upsampled smoothly first. Hairlines and small
/// text survive the 50% cut that way, and the curves follow the sub-pixel edge instead of the pixel grid.
const TRACE_SIDE: u32 = 1024;
const MAX_UPSCALE: u32 = 4;

/// `img` scaled by `k` with a bilinear filter on premultiplied colour, so fully transparent pixels
/// (stored black) don't darken the edges.
fn upsample(img: &RgbaImage, k: u32) -> RgbaImage {
    let premul = RgbaImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        let a = p[3] as u16;
        Rgba([(p[0] as u16 * a / 255) as u8, (p[1] as u16 * a / 255) as u8, (p[2] as u16 * a / 255) as u8, p[3]])
    });
    let mut big = imageops::resize(&premul, img.width() * k, img.height() * k, FilterType::Triangle);
    for p in big.pixels_mut() {
        let a = p[3] as u16;
        if a > 0 {
            for c in 0..3 {
                p[c] = (p[c] as u16 * 255 / a).min(255) as u8;
            }
        }
    }
    big
}

/// The traced SVG, the same size as `img`. `colors` limits the palette (0 = keep every colour; logos
/// with gradients or anti-aliasing trace cleaner with a small limit).
pub fn to_svg(img: &RgbaImage, colors: u32) -> Result<String, String> {
    let (w, h) = img.dimensions();
    let k = (TRACE_SIDE / w.max(h).max(1)).clamp(1, MAX_UPSCALE);
    let big;
    let img = if k > 1 {
        big = upsample(img, k);
        &big
    } else {
        img
    };
    let (bw, bh) = img.dimensions();
    // A 1 px transparent frame: vtracer only treats transparency as "nothing here" when the rows it
    // samples are transparent enough, and the frame's top and bottom rows guarantee that.
    let (pw, ph) = (bw as usize + 2, bh as usize + 2);
    let mut pixels = vec![0u8; pw * ph * 4];
    let mut any = false;
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] >= SOLID {
            let i = ((y as usize + 1) * pw + x as usize + 1) * 4;
            pixels[i..i + 3].copy_from_slice(&p.0[..3]);
            pixels[i + 3] = 255;
            any = true;
        }
    }
    if !any {
        return Err("The cut-out is empty: there is nothing to trace.".into());
    }

    let mut cfg = Config::from_preset(Preset::Poster);
    // The mosaic keeps holes (the inside of an "O" stays transparent) and leaves no seams between
    // neighbouring colours. The stacked mode would paint the "O" solid.
    cfg.hierarchical = Hierarchical::Cutout;
    cfg.path_precision = Some(1);
    if colors > 0 {
        cfg.max_colors = Some(colors as usize);
    }
    let image = ColorImage { pixels, width: pw, height: ph };
    let svg = cfg.build().and_then(|p| p.to_svg(&image)).map_err(|e| format!("Could not trace the logo: {e}"))?;

    // Crop the frame away again, and show the traced (possibly upsampled) drawing at the original size.
    let framed = format!("width=\"{pw}\" height=\"{ph}\">");
    let cropped = format!("width=\"{w}\" height=\"{h}\" viewBox=\"1 1 {bw} {bh}\">");
    if !svg.contains(&framed) {
        return Err("Could not trace the logo: unexpected SVG header.".into());
    }
    Ok(svg.replacen(&framed, &cropped, 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use resvg::{tiny_skia, usvg};

    /// Draws the SVG back into pixels.
    fn rasterize(svg: &str, w: u32, h: u32) -> RgbaImage {
        let tree = usvg::Tree::from_str(svg, &usvg::Options::default()).unwrap();
        let mut pixmap = tiny_skia::Pixmap::new(w, h).unwrap();
        resvg::render(&tree, tiny_skia::Transform::default(), &mut pixmap.as_mut());
        // tiny-skia stores premultiplied alpha; fine for a coverage test on solid shapes.
        RgbaImage::from_raw(w, h, pixmap.take()).unwrap()
    }

    /// A blue ring (with a transparent hole) and a red square on a transparent canvas.
    fn logo() -> RgbaImage {
        RgbaImage::from_fn(120, 80, |x, y| {
            let (dx, dy) = (x as f32 - 40.0, y as f32 - 40.0);
            let r = (dx * dx + dy * dy).sqrt();
            if (18.0..30.0).contains(&r) {
                Rgba([20, 60, 200, 255])
            } else if (80..110).contains(&x) && (25..55).contains(&y) {
                Rgba([220, 30, 30, 255])
            } else {
                Rgba([0, 0, 0, 0])
            }
        })
    }

    #[test]
    fn traces_shapes_colours_and_holes() {
        let img = logo();
        let svg = to_svg(&img, 0).unwrap();
        assert!(svg.contains("width=\"120\" height=\"80\" viewBox=\"1 1 480 320\""), "header: {}", &svg[..200]);
        let out = rasterize(&svg, 120, 80);

        let mut wrong = 0;
        for (x, y, p) in img.enumerate_pixels() {
            let q = out.get_pixel(x, y);
            if (p[3] >= SOLID) != (q[3] >= SOLID) {
                wrong += 1;
            }
        }
        // Only edge pixels may differ: curve fitting smooths the pixel staircase.
        assert!(wrong < 120 * 80 / 50, "{wrong} pixels differ in coverage");

        // The hole of the ring stays transparent; the shapes keep their colours.
        assert_eq!(out.get_pixel(40, 40)[3], 0);
        assert_eq!(out.get_pixel(5, 5)[3], 0);
        let ring = out.get_pixel(40, 16);
        assert!(ring[2] > 150 && ring[0] < 60, "ring colour {ring:?}");
        let square = out.get_pixel(95, 40);
        assert!(square[0] > 180 && square[2] < 60, "square colour {square:?}");
    }

    #[test]
    fn limits_the_palette() {
        // Six bands of clearly different colours.
        let bands = [[230, 40, 40], [40, 200, 60], [40, 60, 220], [240, 200, 30], [150, 40, 190], [20, 20, 20]];
        let img = RgbaImage::from_fn(96, 32, |x, _| {
            let [r, g, b] = bands[(x / 16) as usize];
            Rgba([r, g, b, 255])
        });
        let fills = |svg: &str| {
            let mut f: Vec<&str> = svg.split("fill=\"").skip(1).filter_map(|s| s.split('"').next()).collect();
            f.sort();
            f.dedup();
            f.len()
        };
        let all = fills(&to_svg(&img, 0).unwrap());
        let few = fills(&to_svg(&img, 3).unwrap());
        assert!(few <= 3 && few < all, "{few} colours with a limit of 3, {all} without");
    }

    #[test]
    fn empty_cut_out_is_an_error() {
        let img = RgbaImage::from_pixel(10, 10, Rgba([255, 255, 255, 40]));
        assert!(to_svg(&img, 0).is_err());
    }
}
