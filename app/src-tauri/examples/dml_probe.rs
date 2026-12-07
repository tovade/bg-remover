//! Times one model file at one size on DirectML, to investigate DirectML speed.
//!
//!     cargo run --release --example dml_probe -- <model.onnx> <side> [--verbose]
//!
//! `--verbose` makes ONNX Runtime log where each node runs (DirectML or CPU fallback).

use std::time::Instant;

use ort::ep::{self, directml::PerformancePreference};
use ort::session::Session;
use ort::value::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let side: usize = args[1].parse()?;
    let verbose = args.iter().any(|a| a == "--verbose");

    let mut init = ort::init().with_name("dml-probe");
    if verbose {
        init = init.with_logger(std::sync::Arc::new(|_level, _cat, _id, _loc, msg: &str| {
            eprintln!("{msg}")
        }));
    }
    let env = init.build()?;
    let mut b = Session::builder(&env)?;
    if verbose {
        b = b
            .with_log_level(ort::logging::LogLevel::Verbose)
            .map_err(|e| e.to_string())?;
    }
    let dml =
        ep::DirectML::default().with_performance_preference(PerformancePreference::HighPerformance);
    let mut s = b
        .with_execution_providers([dml.build().error_on_failure()])
        .map_err(|e| e.to_string())?
        .commit_from_file(path)?;

    let input = vec![0.5f32; 3 * side * side];
    let mut times = Vec::new();
    for i in 0..12 {
        let t = Tensor::from_array(([1usize, 3, side, side], input.clone().into_boxed_slice()))?;
        let t0 = Instant::now();
        let out = s.run(ort::inputs!["image" => t])?;
        let (_, data) = out["matte"].try_extract_tensor::<f32>()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(data.len(), 4 * side * side);
        if i >= 2 {
            times.push(ms);
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{path} at {side}²: median {:.0} ms, best {:.0} ms",
        times[times.len() / 2],
        times[0]
    );
    Ok(())
}
