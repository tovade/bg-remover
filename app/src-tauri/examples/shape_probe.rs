//! Does DirectML pay extra for an input size it hasn't seen yet? Runs a list of sizes on one fresh session
//! and prints each run's time. `--fix HxW` sets ONNX Runtime's free-dimension override, fixing the
//! session's input size up front.
//!
//!     cargo run --release --example shape_probe -- <model.onnx> [--fix 1024x1024] 512x512 512x512 ...

use std::time::Instant;

use ort::ep::{self, directml::PerformancePreference};
use ort::session::Session;
use ort::value::Tensor;

fn size(s: &str) -> (usize, usize) {
    let (h, w) = s.split_once('x').expect("HxW");
    (h.parse().unwrap(), w.parse().unwrap())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("model path");
    let mut rest: Vec<String> = args.collect();
    let fix = rest.iter().position(|a| a == "--fix").map(|i| {
        let v = size(&rest[i + 1]);
        rest.drain(i..i + 2);
        v
    });

    let env = ort::init().with_name("shape-probe").build()?;
    let dml =
        ep::DirectML::default().with_performance_preference(PerformancePreference::HighPerformance);
    let mut b = Session::builder(&env)?;
    if let Some((h, w)) = fix {
        b = b
            .with_dimension_override("height", h as i64)
            .map_err(|e| e.to_string())?
            .with_dimension_override("width", w as i64)
            .map_err(|e| e.to_string())?;
    }
    let t0 = Instant::now();
    let mut s = b
        .with_execution_providers([dml.build().error_on_failure()])
        .map_err(|e| e.to_string())?
        .commit_from_file(&path)?;
    println!("load {:.0} ms (fix {fix:?})", t0.elapsed().as_secs_f64() * 1000.0);

    for (h, w) in rest.iter().map(|s| size(s)) {
        let input = vec![0.5f32; 3 * h * w];
        let t = Tensor::from_array(([1usize, 3, h, w], input.into_boxed_slice()))?;
        let t0 = Instant::now();
        let out = s.run(ort::inputs!["image" => t])?;
        let (_, data) = out["matte"].try_extract_tensor::<f32>()?;
        assert_eq!(data.len(), 4 * h * w);
        println!("{h:>4}x{w:<4} {:>6.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(())
}
