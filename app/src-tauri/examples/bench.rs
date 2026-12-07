//! Benchmarks the exported models in the app's own runtime (ort + DirectML / CPU) and checks each
//! variant's output against the golden images.
//!
//!     cargo run --release --example bench                  # all variants, DirectML and CPU
//!     cargo run --release --example bench -- ../../models   # another models folder
//!     cargo run --release --example bench -- --check-only   # golden check only, no timing
//!
//! Golden check: inputs that need no resizing go straight into the model, so this compares the model
//! file + runtime only (the app's resize code is tested in Phase 5).

use std::path::{Path, PathBuf};
use std::time::Instant;

use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use ort::value::Tensor;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Golden {
    name: String,
    width: usize,
    height: usize,
    /// (1, 3, H, W) RGB in [0, 1].
    input: Vec<f32>,
    /// (4, H, W): alpha then foreground RGB (16-bit alpha PNG, 8-bit colour PNG).
    expected: Vec<f32>,
}

fn load_goldens(dir: &Path) -> Res<Vec<Golden>> {
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json"))?)?;
    let mut out = Vec::new();
    for case in meta["cases"].as_array().ok_or("golden.json: no cases")? {
        if case["resized"].as_bool().unwrap_or(false) {
            continue;
        }
        let name = case["name"].as_str().unwrap_or_default().to_string();
        let rgb = image::open(dir.join(format!("{name}.png")))?.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let alpha = image::open(dir.join(format!("{name}.alpha.png")))?.to_luma32f();
        let fg = image::open(dir.join(format!("{name}.fg.png")))?.into_rgb32f();

        let mut input = vec![0f32; 3 * h * w];
        let mut expected = vec![0f32; 4 * h * w];
        for (i, p) in rgb.pixels().enumerate() {
            for c in 0..3 {
                input[c * h * w + i] = p[c] as f32 / 255.0;
                expected[(c + 1) * h * w + i] = fg.as_raw()[i * 3 + c];
            }
            expected[i] = alpha.as_raw()[i];
        }
        out.push(Golden {
            name,
            width: w,
            height: h,
            input,
            expected,
        });
    }
    Ok(out)
}

fn run(session: &mut Session, input: &[f32], h: usize, w: usize) -> Res<Vec<f32>> {
    let tensor = Tensor::from_array(([1usize, 3, h, w], input.to_vec().into_boxed_slice()))?;
    let outputs = session.run(ort::inputs!["image" => tensor])?;
    let (_, data) = outputs["matte"].try_extract_tensor::<f32>()?;
    Ok(data.to_vec())
}

#[derive(Clone, Copy, PartialEq)]
enum Runtime {
    /// DirectML on the adapter Windows lists first: on laptops often the integrated GPU.
    DirectMLDefault,
    /// DirectML on the adapter Windows calls high-performance: the discrete GPU if there is one.
    DirectMLFast,
    Cpu,
}

impl Runtime {
    fn label(self) -> &'static str {
        match self {
            Runtime::DirectMLDefault => "DirectML, default GPU",
            Runtime::DirectMLFast => "DirectML, high-performance GPU",
            Runtime::Cpu => "CPU",
        }
    }
}

fn session(env: &ort::environment::Environment, path: &Path, rt: Runtime) -> Res<Session> {
    let mut b = Session::builder(env)?;
    let dml = match rt {
        Runtime::DirectMLDefault => Some(ep::DirectML::default()),
        Runtime::DirectMLFast => Some(
            ep::DirectML::default()
                .with_performance_preference(ep::directml::PerformancePreference::HighPerformance),
        ),
        Runtime::Cpu => None,
    };
    if let Some(dml) = dml {
        b = b
            .with_execution_providers([dml.build().error_on_failure()])
            .map_err(|e| e.to_string())?;
    }
    Ok(b.commit_from_file(path)?)
}

fn median_ms(session: &mut Session, side: usize, iters: usize) -> Res<f64> {
    // A flat mid-grey image: speed doesn't depend on content.
    let input = vec![0.5f32; 3 * side * side];
    for _ in 0..2 {
        run(session, &input, side, side)?; // warm-up (DirectML compiles shaders per shape)
    }
    let mut t = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        run(session, &input, side, side)?;
        t.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(t[t.len() / 2])
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check_only = args.iter().any(|a| a == "--check-only");
    let dir = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let goldens = load_goldens(&dir.join("golden"))?;
    let env = ort::init().with_name("logo-bench").build()?;
    println!(
        "Models: {} | DirectML available: {} | {} golden images",
        dir.display(),
        ep::DirectML::is_available().unwrap_or(false),
        goldens.len()
    );
    println!();
    // Alpha over every pixel; colour only where the logo is (alpha > 0.5): elsewhere it is undefined.
    println!(
        "| variant | runtime | alpha max abs | alpha mean abs ×1000 | colour max abs (logo) | 512² ms | 1024² ms | 2048² ms |"
    );
    println!("|---|---|---|---|---|---|---|---|");

    for variant in ["logo_matting", "logo_matting_fp16", "logo_matting_int8"] {
        let path = dir.join(format!("{variant}.onnx"));
        if !path.is_file() {
            continue;
        }
        for rt in [
            Runtime::DirectMLDefault,
            Runtime::DirectMLFast,
            Runtime::Cpu,
        ] {
            let (label, gpu) = (rt.label(), rt != Runtime::Cpu);
            let mut s = match session(&env, &path, rt) {
                Ok(s) => s,
                Err(e) => {
                    println!("| {variant} | {label} | failed to load: {e} | | | | | |");
                    continue;
                }
            };
            let (mut a_max, mut a_sum, mut n, mut fg_max) = (0f32, 0f64, 0usize, 0f32);
            let mut worst = String::new();
            for g in &goldens {
                let out = run(&mut s, &g.input, g.height, g.width)?;
                let hw = g.height * g.width;
                for i in 0..hw {
                    let d = (out[i] - g.expected[i]).abs();
                    if d > a_max {
                        a_max = d;
                        worst = g.name.clone();
                    }
                    a_sum += d as f64;
                    if g.expected[i] > 0.5 {
                        for c in 1..4 {
                            fg_max = fg_max.max((out[c * hw + i] - g.expected[c * hw + i]).abs());
                        }
                    }
                }
                n += hw;
            }
            let iters = if gpu { 20 } else { 5 };
            let mut times = Vec::new();
            for side in if check_only {
                vec![]
            } else {
                vec![512, 1024, 2048]
            } {
                // int8/fp32 on the CPU at 2048² is slow: fewer runs.
                let it = if side == 2048 && !gpu { 3 } else { iters };
                times.push(match median_ms(&mut s, side, it) {
                    Ok(ms) => format!("{ms:.0}"),
                    Err(e) => format!("error: {e}"),
                });
            }
            if check_only {
                times = vec!["–".into(); 3];
            }
            println!(
                "| {variant} | {label} | {a_max:.4} ({worst}) | {:.3} | {fg_max:.4} | {} |",
                a_sum / n as f64 * 1000.0,
                times.join(" | ")
            );
        }
    }
    Ok(())
}
