//! The command-line tool: the app's background removal, for scripts.
//!
//!     logo-bg-cli <file or folder>... [options]
//!
//! Run with --help for the options.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use logo_bg_remover_lib::benchmark;
use logo_bg_remover_lib::export::{cut_out, extension, images_in, is_image, save};
use logo_bg_remover_lib::gpu;
use logo_bg_remover_lib::imaging;
use logo_bg_remover_lib::inference::Processor;
use logo_bg_remover_lib::load_engine;
use logo_bg_remover_lib::postprocess::{Settings, render};

const HELP: &str = "\
Removes the background from logos.

Usage: logo-bg-cli <file or folder>... [options]
       logo-bg-cli benchmark [options]   Time this PC's graphics cards and processor (--help for more)

A folder means the images directly inside it, except earlier results (<name>-transparent.*).
Without --out, each cut-out is saved next to its image as <name>-transparent.<format>.

Options:
  -o, --out <folder>        Save the cut-outs in this folder, as <name>.<format>
  -f, --format <format>     png (default), webp (lossless) or svg
      --colors <n>          SVG: keep at most n colours (default: all)
      --remove-faint <0-50> Drop pixels fainter than this many percent (haze, shadows, glows)
      --solidify <0-50>     Make pixels more opaque than 100 minus this percent fully opaque
      --feather <px>        Soften the outline by this many pixels
      --trim                Crop to the logo
      --padding <px>        With --trim: transparent margin around the logo
      --keep-edge-colours   Keep the original edge colours (no clean-up of the old background)
      --cpu                 Run on the processor, not the graphics card
      --gpu <name>          Run on the graphics card whose name contains <name>
      --fast                On the graphics card: 4-8x faster after the first logo of each size,
                            slightly less accurate on logos with background-coloured inner parts
      --list-gpus           List the graphics cards and exit
  -q, --quiet               Only print errors
  -h, --help                Show this help

The model files are looked up in the 'models' folder next to this program; set LOGO_MODEL_PATH to
use one specific .onnx file.";

struct Args {
    inputs: Vec<PathBuf>,
    out: Option<PathBuf>,
    ext: &'static str,
    settings: Settings,
    processor: Option<Processor>,
    fast: bool,
    quiet: bool,
}

fn number(flag: &str, value: Option<String>) -> Result<f32, String> {
    value
        .ok_or_else(|| format!("{flag} needs a value"))?
        .parse()
        .map_err(|_| format!("{flag} needs a number"))
}

/// `Ok(None)`: the run is done (help or GPU list printed).
fn parse() -> Result<Option<Args>, String> {
    let mut a = Args {
        inputs: vec![],
        out: None,
        ext: "png",
        settings: Settings::default(),
        processor: None,
        fast: false,
        quiet: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(None);
            }
            "--list-gpus" => {
                for g in gpu::adapters().into_iter().filter(|g| !g.software) {
                    println!("[{}] {} ({} MB)", g.index, g.name, g.vram_mb);
                }
                return Ok(None);
            }
            "-o" | "--out" => a.out = Some(it.next().ok_or("--out needs a folder")?.into()),
            "-f" | "--format" => {
                let f = it.next().ok_or("--format needs png, webp or svg")?;
                a.ext = extension(&f).ok_or_else(|| format!("Unknown format '{f}': use png, webp or svg"))?;
            }
            "--colors" | "--colours" => a.settings.svg_colors = number(&arg, it.next())? as u32,
            "--remove-faint" => a.settings.remove_faint = number(&arg, it.next())?.clamp(0.0, 50.0) / 100.0,
            "--solidify" => a.settings.solidify = number(&arg, it.next())?.clamp(0.0, 50.0) / 100.0,
            "--feather" => a.settings.feather = number(&arg, it.next())?.max(0.0),
            "--trim" => a.settings.trim = true,
            "--padding" => a.settings.padding = number(&arg, it.next())?.max(0.0) as u32,
            "--keep-edge-colours" | "--keep-edge-colors" => a.settings.clean_edges = false,
            "--cpu" => a.processor = Some(Processor::Cpu),
            "--gpu" => {
                let want = it.next().ok_or("--gpu needs (part of) a graphics card's name")?.to_lowercase();
                let g = gpu::adapters()
                    .into_iter()
                    .find(|g| !g.software && g.name.to_lowercase().contains(&want))
                    .ok_or_else(|| format!("No graphics card matches '{want}' (see --list-gpus)"))?;
                a.processor = Some(Processor::Gpu { luid: g.luid, name: g.name });
            }
            "--fast" => a.fast = true,
            "-q" | "--quiet" => a.quiet = true,
            s if s.starts_with('-') => return Err(format!("Unknown option {s} (see --help)")),
            _ => a.inputs.push(arg.into()),
        }
    }
    if a.inputs.is_empty() {
        return Err("No images given (see --help)".into());
    }
    Ok(Some(a))
}

/// Every image to process: files as given, folders expanded.
fn collect(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut files = vec![];
    for p in inputs {
        if p.is_dir() {
            // Skip this tool's own earlier output, so running it twice on a folder doesn't stack up.
            let earlier = |f: &PathBuf| f.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("-transparent"));
            files.extend(images_in(p)?.into_iter().filter(|f| !earlier(f)));
        } else if p.is_file() {
            if !is_image(p) {
                return Err(format!("{} is not a supported image (png, jpg, webp, bmp, gif)", p.display()));
            }
            files.push(p.clone());
        } else {
            return Err(format!("{} does not exist", p.display()));
        }
    }
    Ok(files)
}

fn output_path(file: &Path, out: Option<&Path>, ext: &str) -> PathBuf {
    let stem = file.file_stem().unwrap_or_default().to_string_lossy();
    match out {
        Some(dir) => dir.join(format!("{stem}.{ext}")),
        None => file.with_file_name(format!("{stem}-transparent.{ext}")),
    }
}

fn run() -> Result<bool, String> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    if all.first().map(String::as_str) == Some("benchmark") {
        return benchmark::run_cli(&all[1..]);
    }
    let Some(args) = parse()? else { return Ok(true) };
    let files = collect(&args.inputs)?;
    if files.is_empty() {
        return Err("No images found".into());
    }
    if let Some(dir) = &args.out {
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    }

    let install_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    let engine = load_engine(install_dir).map_err(|e| format!("Could not start ONNX Runtime: {e}"))?;
    if let Some(p) = args.processor.clone() {
        engine.set_processor(p);
    }
    engine.set_fast(args.fast);

    let mut failed = 0;
    for (i, file) in files.iter().enumerate() {
        let t0 = Instant::now();
        let target = output_path(file, args.out.as_deref(), args.ext);
        let result = imaging::load(file)
            .and_then(|img| cut_out(&engine, &img))
            .and_then(|cut| save(&render(&cut, &args.settings, 1.0, &[]), &target, &args.settings));
        match result {
            Ok(()) => {
                if !args.quiet {
                    println!(
                        "[{}/{}] {} -> {} ({} ms)",
                        i + 1,
                        files.len(),
                        file.display(),
                        target.display(),
                        t0.elapsed().as_millis()
                    );
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("[{}/{}] {}: {e}", i + 1, files.len(), file.display());
            }
        }
        if i == 0 && !args.quiet {
            let s = engine.status();
            if let Some(device) = s.device {
                println!("    running on {device}{}", s.note.map(|n| format!(" ({n})")).unwrap_or_default());
            }
        }
    }
    if !args.quiet || failed > 0 {
        println!("{} of {} saved", files.len() - failed, files.len());
    }
    Ok(failed == 0)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}
