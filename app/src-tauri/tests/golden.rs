//! The app's full pipeline (decode → resize → model → resize back) against the golden images in
//! `models/golden/`, made by the Python reference. Needs the exported fp32 model (skipped otherwise).

use std::path::{Path, PathBuf};

use logo_bg_remover_lib::imaging;
use logo_bg_remover_lib::inference::{Engine, Processor};
use logo_bg_remover_lib::pipeline::predict;

fn models() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

#[test]
fn pipeline_matches_the_python_reference() {
    let fp32 = models().join("logo_matting.onnx");
    if !fp32.is_file() {
        return eprintln!("{} missing, skipping", fp32.display());
    }
    // The goldens are the fp32 model on the CPU: compare like with like.
    let engine = Engine::with_files(fp32.clone(), fp32).unwrap();
    engine.set_processor(Processor::Cpu);

    let dir = models().join("golden");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json")).unwrap()).unwrap();
    for case in meta["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let img = imaging::load(&dir.join(format!("{name}.png"))).unwrap();
        let out = predict(&engine, &imaging::flatten_on_white(&img)).unwrap();
        let (alpha, fg) = (read(&dir, name, "alpha", 1), read(&dir, name, "fg", 3));
        let n = out.height * out.width;
        assert_eq!(alpha.len(), n, "{name}: size");

        let mut diffs: Vec<f32> = (0..n).map(|i| (out.data[i] - alpha[i]).abs()).collect();
        for i in 0..n {
            for c in 0..3 {
                diffs.push((out.data[(c + 1) * n + i] - fg[i * 3 + c]).abs());
            }
        }
        let max = diffs.iter().cloned().fold(0.0, f32::max);
        let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
        let tol = &case["tolerance"];
        eprintln!("{name}: max {max:.4}, mean {mean:.5}");
        assert!(max <= tol["max_abs"].as_f64().unwrap() as f32, "{name}: max diff {max}");
        assert!(mean <= tol["mean_abs"].as_f64().unwrap() as f32, "{name}: mean diff {mean}");
    }
}

/// Interleaved values in [0, 1] from a golden PNG (any bit depth).
fn read(dir: &Path, name: &str, kind: &str, channels: usize) -> Vec<f32> {
    let img = image::open(dir.join(format!("{name}.{kind}.png"))).unwrap();
    if channels == 1 { img.to_luma32f().into_raw() } else { img.into_rgb32f().into_raw() }
}
