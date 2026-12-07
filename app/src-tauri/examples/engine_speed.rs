//! The app's real inference path (`pipeline::predict` with the bundled fp16/int8 pair) on the golden
//! images, in turn, a few rounds: logos of different sizes, as in a batch. Prints the time per image.
//!
//!     cargo run --release --example engine_speed [-- --cpu | --fast]

use std::time::Instant;

use logo_bg_remover_lib::imaging;
use logo_bg_remover_lib::inference::{Engine, Processor};
use logo_bg_remover_lib::pipeline::predict;

const CASES: [&str; 6] = ["flat", "gradient", "bg_inside", "low_contrast", "textured", "resized"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
    let engine = Engine::new(std::path::Path::new(root))?;
    if std::env::args().any(|a| a == "--cpu") {
        engine.set_processor(Processor::Cpu);
    }
    engine.set_fast(std::env::args().any(|a| a == "--fast"));
    let images: Vec<_> = CASES
        .iter()
        .map(|c| imaging::flatten_on_white(&imaging::load(format!("{root}/golden/{c}.png").as_ref()).unwrap()))
        .collect();

    let t0 = Instant::now();
    predict(&engine, &images[0])?;
    let s = engine.status();
    println!("first image (loads the model): {:.0} ms on {:?}", t0.elapsed().as_secs_f64() * 1000.0, s.device);

    // Round 1 meets every size for the first time; on DirectML their fixed-size sessions are then built
    // in the background, so wait a moment before the next rounds.
    let mut times = vec![];
    for round in 1..=3 {
        let mut line = format!("round {round}:");
        for img in &images {
            let t = Instant::now();
            predict(&engine, img)?;
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            line += &format!("  {}x{} {ms:.0}", img.width(), img.height());
            if round > 1 {
                times.push(ms);
            }
        }
        println!("{line} (ms)");
        if round == 1 {
            std::thread::sleep(std::time::Duration::from_secs(4));
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("rounds 2-3: median {:.0} ms, max {:.0} ms per image", times[times.len() / 2], times[times.len() - 1]);

    // How far this runtime's alpha is from the reference (fp32, Python) goldens.
    for (case, img) in CASES.iter().zip(&images) {
        let golden = image::open(format!("{root}/golden/{case}.alpha.png"))?.to_luma16();
        let out = predict(&engine, img)?;
        let diffs: Vec<f32> =
            out.plane(0).iter().zip(golden.pixels()).map(|(a, g)| (a - g[0] as f32 / 65535.0).abs()).collect();
        let max = diffs.iter().cloned().fold(0.0, f32::max);
        let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
        println!("  {case:>13}: alpha vs golden max {max:.3}, mean {mean:.4}");
    }
    Ok(())
}
