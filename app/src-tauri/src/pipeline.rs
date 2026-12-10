//! Image in, model output out: the pre- and post-processing steps of `models/MODEL_SPEC.md`.

use image::RgbImage;

use crate::imaging::{Planar, centre_pad, crop_at, fit_size, pad_around, resize_area, resize_linear, to_planar};
use crate::inference::Engine;

/// Long side the network runs at (`max_side` in the model metadata). 512 costs 2 MAE points.
pub const MAX_SIDE: usize = 1024;

/// Shortest side the network sees: smaller inputs are padded up to it, centred, edge pixels repeated.
/// The model is trained on 512² crops; without this it can drop small, tightly cropped logos whole
/// (`docs/RESULTS.md`, "Small images").
pub const MIN_SIDE: usize = 512;

/// Runs the model on an 8-bit RGB image (transparency already flattened onto white). Returns the
/// model output at the image's full size: 4 × H × W, alpha then foreground RGB, in [0, 1].
pub fn predict(engine: &Engine, rgb: &RgbImage) -> Result<Planar, String> {
    let input = to_planar(rgb);
    let (h, w) = (input.height, input.width);
    let (th, tw) = fit_size(h, w, MAX_SIDE);
    if (th, tw) == (h, w) {
        return run_padded(engine, &input);
    }
    let small = run_padded(engine, &resize_area(&input, th, tw))?;
    Ok(resize_linear(&small, h, w))
}

/// `engine.run`, with sides under `MIN_SIDE` padded up to it and the padding cropped off again.
fn run_padded(engine: &Engine, input: &Planar) -> Result<Planar, String> {
    let (top, bottom, left, right) = centre_pad(input.height, input.width, MIN_SIDE);
    if top + bottom + left + right == 0 {
        return engine.run(input);
    }
    let out = engine.run(&pad_around(input, top, bottom, left, right))?;
    Ok(crop_at(&out, top, left, input.height, input.width))
}
