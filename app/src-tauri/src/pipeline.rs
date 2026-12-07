//! Image in, model output out: the pre- and post-processing steps of `models/MODEL_SPEC.md`.

use image::RgbImage;

use crate::imaging::{Planar, fit_size, resize_area, resize_linear, to_planar};
use crate::inference::Engine;

/// Long side the network runs at (`max_side` in the model metadata). 512 costs 2 MAE points.
pub const MAX_SIDE: usize = 1024;

/// Runs the model on an 8-bit RGB image (transparency already flattened onto white). Returns the
/// model output at the image's full size: 4 × H × W, alpha then foreground RGB, in [0, 1].
pub fn predict(engine: &Engine, rgb: &RgbImage) -> Result<Planar, String> {
    let input = to_planar(rgb);
    let (h, w) = (input.height, input.width);
    let (th, tw) = fit_size(h, w, MAX_SIDE);
    if (th, tw) == (h, w) {
        return engine.run(&input);
    }
    let small = engine.run(&resize_area(&input, th, tw))?;
    Ok(resize_linear(&small, h, w))
}
