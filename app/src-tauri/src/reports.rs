//! "Report a bad result": saves an image the model got wrong, with the user's corrections, on this
//! computer only, for `ml/scripts/import_reports.py` to turn into training and test data.
//!
//! One folder per image, named after a hash of its pixels (reporting it again updates it):
//!
//! - `input.png`: the image the model saw, at full size (transparency flattened onto white)
//! - `model_alpha.png`: the model's transparency, 16-bit, before any adjustment
//! - `corrected_alpha.png`: 16-bit, after the sliders and touch-ups (feather and trim left out): what
//!   the user accepted as right. Only when something was corrected.
//! - `painted.png`: 8-bit, where the user painted (255 = brushed), and `strokes.json`. Only with strokes.
//! - `meta.json`: see [`Meta`].

use std::path::{Path, PathBuf};

use image::{GrayImage, ImageBuffer, Luma};
use serde::Serialize;

use crate::postprocess::{Cutout, Settings, adjusted_alpha};
use crate::touchup::{self, Stroke};

pub const FORMAT: &str = "logo-bg-report/1";

/// Why the result is bad, as the user picked it. Free text is in `note`.
pub const REASONS: [&str; 5] = ["background_left", "logo_removed", "holes_filled", "edges", "other"];

/// Which model made the result.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ModelInfo {
    pub version: Option<String>,
    pub precision: Option<String>,
    pub device: Option<String>,
    pub fast: bool,
}

#[derive(Serialize)]
struct Meta<'a> {
    format: &'static str,
    /// Seconds since 1970 (UTC).
    time: u64,
    app_version: &'static str,
    /// The file name the image was opened from.
    name: &'a str,
    width: u32,
    height: u32,
    reason: Option<&'a str>,
    note: &'a str,
    model: &'a ModelInfo,
    settings: &'a Settings,
    strokes: usize,
    /// Whether `corrected_alpha.png` exists.
    corrected: bool,
    /// Share of the image the user painted over.
    painted_share: f32,
}

pub struct Report<'a> {
    pub name: &'a str,
    pub reason: Option<&'a str>,
    pub note: &'a str,
    pub settings: &'a Settings,
    pub model: &'a ModelInfo,
}

#[derive(Debug)]
pub struct Saved {
    pub dir: PathBuf,
    /// The image had been reported before: its folder was replaced.
    pub updated: bool,
}

/// FNV-1a over the size and pixels: the same image always gets the same folder.
fn image_id(cut: &Cutout) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let size = [cut.width().to_le_bytes(), cut.height().to_le_bytes()].concat();
    for &b in size.iter().chain(cut.original.as_raw()) {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn alpha16(alpha: &[f32], w: u32, h: u32) -> ImageBuffer<Luma<u16>, Vec<u16>> {
    let px = alpha.iter().map(|a| (a.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
    ImageBuffer::from_raw(w, h, px).expect("alpha has w × h values")
}

/// Saves a report under `root`.
pub fn save(root: &Path, cut: &Cutout, edits: &[Stroke], report: &Report) -> Result<Saved, String> {
    if let Some(r) = report.reason.filter(|r| !REASONS.contains(r)) {
        return Err(format!("Unknown reason '{r}'"));
    }
    let dir = root.join(image_id(cut));
    let updated = dir.exists();
    if updated {
        std::fs::remove_dir_all(&dir).map_err(|e| format!("Could not replace {}: {e}", dir.display()))?;
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    let failed = |file: &str, e: &dyn std::fmt::Display| format!("Could not save {file}: {e}");
    let (w, h) = (cut.width(), cut.height());

    cut.original.save(dir.join("input.png")).map_err(|e| failed("input.png", &e))?;
    alpha16(&cut.alpha, w, h).save(dir.join("model_alpha.png")).map_err(|e| failed("model_alpha.png", &e))?;

    let s = report.settings;
    let corrected = !edits.is_empty() || s.remove_faint > 0.0 || s.solidify > 0.0;
    if corrected {
        let a = adjusted_alpha(cut, s, 1.0, edits);
        alpha16(&a, w, h).save(dir.join("corrected_alpha.png")).map_err(|e| failed("corrected_alpha.png", &e))?;
    }
    let mut painted_share = 0.0;
    if let Some(m) = touchup::mask(edits, w as usize, h as usize, 1.0) {
        let px: Vec<u8> = m.iter().map(|v| (v.abs() * 255.0).round() as u8).collect();
        painted_share = m.iter().filter(|v| v.abs() > 0.5).count() as f32 / m.len() as f32;
        GrayImage::from_raw(w, h, px)
            .expect("mask has w × h values")
            .save(dir.join("painted.png"))
            .map_err(|e| failed("painted.png", &e))?;
        let json = serde_json::to_string(edits).map_err(|e| failed("strokes.json", &e))?;
        std::fs::write(dir.join("strokes.json"), json).map_err(|e| failed("strokes.json", &e))?;
    }

    let meta = Meta {
        format: FORMAT,
        time: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        app_version: env!("CARGO_PKG_VERSION"),
        name: report.name,
        width: w,
        height: h,
        reason: report.reason,
        note: report.note.trim(),
        model: report.model,
        settings: s,
        strokes: edits.len(),
        corrected,
        painted_share,
    };
    let json = serde_json::to_string_pretty(&meta).map_err(|e| failed("meta.json", &e))?;
    std::fs::write(dir.join("meta.json"), json).map_err(|e| failed("meta.json", &e))?;
    Ok(Saved { dir, updated })
}

/// How many reports `root` holds.
pub fn count(root: &Path) -> usize {
    std::fs::read_dir(root)
        .map(|it| it.filter_map(Result::ok).filter(|e| e.path().join("meta.json").is_file()).count())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imaging::Planar;
    use image::RgbImage;

    fn cutout() -> Cutout {
        // 20 × 10: the left half is logo (alpha 1), the right half background.
        let (w, h) = (20, 10);
        let mut data = vec![0.0f32; 4 * w * h];
        for y in 0..h {
            for x in 0..w / 2 {
                data[y * w + x] = 1.0;
            }
        }
        let matte = Planar { channels: 4, data, height: h, width: w };
        Cutout::new(&matte, RgbImage::from_pixel(w as u32, h as u32, image::Rgb([200, 30, 30])))
    }

    fn temp_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("logo-bg-reports-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    fn read16(path: &Path) -> Vec<u16> {
        image::open(path).unwrap().to_luma16().into_raw()
    }

    #[test]
    fn saves_corrections_and_updates_in_place() {
        let root = temp_root("save");
        let cut = cutout();
        let model = ModelInfo { version: Some("0.1.0".into()), ..Default::default() };
        let settings = Settings::default();
        // Remove a dab inside the logo half.
        let strokes = vec![Stroke { keep: false, radius: 2.0, points: vec![[4.0, 5.0]] }];
        let report = Report { name: "logo.png", reason: Some("logo_removed"), note: " note ", settings: &settings, model: &model };

        let saved = save(&root, &cut, &strokes, &report).unwrap();
        assert!(!saved.updated);
        for f in ["input.png", "model_alpha.png", "corrected_alpha.png", "painted.png", "strokes.json", "meta.json"] {
            assert!(saved.dir.join(f).is_file(), "{f} missing");
        }
        let model_a = read16(&saved.dir.join("model_alpha.png"));
        let fixed = read16(&saved.dir.join("corrected_alpha.png"));
        let at = |x: usize, y: usize| y * 20 + x;
        assert_eq!(model_a[at(4, 5)], 65535);
        assert_eq!(fixed[at(4, 5)], 0, "the removed dab is transparent");
        assert_eq!(fixed[at(9, 0)], 65535, "away from the dab the logo stays");
        assert_eq!(fixed[at(15, 5)], 0);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(saved.dir.join("meta.json")).unwrap()).unwrap();
        assert_eq!(meta["format"], FORMAT);
        assert_eq!(meta["reason"], "logo_removed");
        assert_eq!(meta["note"], "note");
        assert_eq!(meta["strokes"], 1);
        assert_eq!(meta["model"]["version"], "0.1.0");

        // The same image again, now without strokes: same folder, stale correction files gone.
        let again = save(&root, &cut, &[], &Report { reason: None, ..report }).unwrap();
        assert!(again.updated);
        assert_eq!(again.dir, saved.dir);
        assert!(!again.dir.join("corrected_alpha.png").exists());
        assert!(!again.dir.join("painted.png").exists());
        assert_eq!(count(&root), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn rejects_unknown_reasons() {
        let root = temp_root("reason");
        let (settings, model) = (Settings::default(), ModelInfo::default());
        let report = Report { name: "x", reason: Some("nope"), note: "", settings: &settings, model: &model };
        assert!(save(&root, &cutout(), &[], &report).is_err());
        assert_eq!(count(&root), 0);
    }
}
