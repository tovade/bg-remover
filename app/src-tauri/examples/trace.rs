//! SVG export on the golden cut-outs: time, file size, and how well the traced shapes cover the
//! cut-out (pixels whose solid/empty state differs, after rendering the SVG back).
//!
//!     cargo run --release --example trace -- [out_dir]

use std::time::Instant;

use image::{Rgba, RgbaImage};
use logo_bg_remover_lib::vector::to_svg;
use resvg::{tiny_skia, usvg};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let golden = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/golden");
    let out_dir = std::env::args().nth(1);
    for case in ["flat", "gradient", "bg_inside", "low_contrast", "textured", "resized"] {
        let alpha = image::open(format!("{golden}/{case}.alpha.png"))?.to_luma16();
        let fg = image::open(format!("{golden}/{case}.fg.png"))?.to_rgb8();
        let img = RgbaImage::from_fn(fg.width(), fg.height(), |x, y| {
            let c = fg.get_pixel(x, y);
            let a = (alpha.get_pixel(x, y)[0] as f32 / 257.0).round() as u8;
            Rgba([c[0], c[1], c[2], a])
        });
        for colors in [0, 8] {
            let t0 = Instant::now();
            let svg = to_svg(&img, colors)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let tree = usvg::Tree::from_str(&svg, &usvg::Options::default())?;
            let mut pixmap = tiny_skia::Pixmap::new(img.width(), img.height()).unwrap();
            resvg::render(&tree, tiny_skia::Transform::default(), &mut pixmap.as_mut());
            let solid = img.pixels().filter(|p| p[3] >= 128).count().max(1);
            let wrong = img
                .pixels()
                .zip(pixmap.pixels())
                .filter(|(p, q)| (p[3] >= 128) != (q.alpha() >= 128))
                .count();
            println!(
                "{case:>13} {:>4}x{:<4} colours {:>3}: {ms:>5.0} ms, {:>6.1} KB, coverage error {:.1}% of the logo",
                img.width(),
                img.height(),
                if colors == 0 { "all".to_string() } else { colors.to_string() },
                svg.len() as f64 / 1024.0,
                100.0 * wrong as f64 / solid as f64
            );
            if let Some(dir) = &out_dir {
                std::fs::write(format!("{dir}/{case}_{colors}.svg"), &svg)?;
                pixmap.save_png(format!("{dir}/{case}_{colors}.svg.png"))?;
                img.save(format!("{dir}/{case}.cutout.png"))?;
            }
        }
    }
    Ok(())
}
