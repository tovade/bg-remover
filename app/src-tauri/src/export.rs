//! From an image to a saved cut-out: shared by the app (saving, folder batches) and the command-line tool.

use std::path::{Path, PathBuf};

use image::{DynamicImage, ImageFormat, RgbaImage};

use crate::imaging;
use crate::inference::Engine;
use crate::pipeline::predict;
use crate::postprocess::{Cutout, Settings};
use crate::vector;

/// The image files a folder is searched for.
pub const IMAGE_EXTENSIONS: [&str; 6] = ["png", "jpg", "jpeg", "webp", "bmp", "gif"];

/// The output formats, by the name the UI and the CLI use.
pub fn extension(format: &str) -> Option<&'static str> {
    match format.to_ascii_lowercase().as_str() {
        "png" => Some("png"),
        "webp" => Some("webp"),
        "svg" => Some("svg"),
        _ => None,
    }
}

/// Runs the model on `img` (transparency flattened onto white first).
pub fn cut_out(engine: &Engine, img: &DynamicImage) -> Result<Cutout, String> {
    let rgb = imaging::flatten_on_white(img);
    Ok(Cutout::new(&predict(engine, &rgb)?, rgb))
}

/// Saves `img` in the format its extension names: .svg (traced), .webp (lossless) or .png.
pub fn save(img: &RgbaImage, path: &Path, settings: &Settings) -> Result<(), String> {
    let failed = |e: &dyn std::fmt::Display| format!("Could not save {}: {e}", path.display());
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("svg") => std::fs::write(path, vector::to_svg(img, settings.svg_colors)?).map_err(|e| failed(&e)),
        Some("webp") => img.save_with_format(path, ImageFormat::WebP).map_err(|e| failed(&e)),
        _ => img.save_with_format(path, ImageFormat::Png).map_err(|e| failed(&e)),
    }
}

/// Images directly inside `dir` (not in subfolders), sorted by name.
pub fn images_in(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("Could not read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_image(p))
        .collect();
    files.sort();
    Ok(files)
}

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}
