//! `logo-bg-cli benchmark`: times the model on every processor of this PC, checks that each one gives
//! the right output, and writes a JSON report to bring back (`ml/scripts/hardware_table.py` turns the
//! reports into the hardware table in `docs/RESULTS.md`).
//!
//! Each device runs in a worker process of its own (this program, `benchmark --worker …`): a driver that
//! crashes or hangs takes down only its own measurement, and the memory peaks are per device.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::gpu::{self, Adapter, AdapterDetails};
use crate::imaging;
use crate::inference::{Engine, Processor, Provider};
use crate::pipeline::predict;
use crate::sysinfo::{self, Cpu, Power, WindowsVersion};
use crate::{load_engine, models_dir};

pub const HELP: &str = "\
Times background removal on this PC's graphics cards and processor, checks that each gives the right
result, and saves a report (benchmark-<cpu>-<gpu>-<date>.json) to send back.

Usage: logo-bg-cli benchmark [options]

Plug the laptop in and close other heavy programs (games, video, many browser tabs) first.
It takes a few minutes; --quick takes about one.

Options:
      --quick            1024 px only, fewer rounds
      --device <n|cpu>   Only this graphics card (its number in the list) or the processor; repeatable
      --rounds <n>       Timed rounds per size (default 10, --quick 5), after 2 warm-up rounds
  -o, --out <folder>     Where to save the report
                         (default: %LOCALAPPDATA%\\com.logobgremover.app\\benchmarks)
  -h, --help             Show this help

The report holds the Windows version, the processor, the amount of RAM, the graphics cards and their
drivers, whether the laptop ran on battery, and the timings. No user name, PC name or files.";

/// Square test images: the app's typical logo sizes. Inputs under 512 are padded up to 512 before the
/// network (`pipeline::MIN_SIDE`), as in the app, so 256 times that padding plus a 512² run.
const SIZES: [usize; 3] = [256, 512, 1024];
const WARMUP: usize = 2;
const DEFAULT_ROUNDS: usize = 10;
const QUICK_ROUNDS: usize = 5;
/// Marks the worker's result on its standard output.
const RESULT_TAG: &str = "BENCHMARK-RUN ";
/// A worker taking longer than this is stuck (a hung driver): it is stopped and its device marked failed.
const WORKER_TIMEOUT: Duration = Duration::from_secs(15 * 60);

/// Golden check, per image: the model's alpha against the fp32 reference (`models/golden/`), as the
/// mean difference and the IoU of the logo masks (alpha > 0.5). The logos cover only 1–14% of each
/// image, so a mean difference alone would let an empty result through; the IoU of one is ~0.
/// Measured on an RTX 5070 and Intel graphics (fp16): mean ≤ 0.0007, IoU ≥ 0.99. The CPU runs fp32,
/// the reference itself. int8 (no longer shipped, model v0.1.0) needed looser limits: mean ≤ 0.012,
/// IoU ≥ 0.92 on v0.1.0, and v0.2.0's int8 reached IoU 0.67 on low_contrast.
fn limits(precision: Option<&str>) -> (f32, f32) {
    match precision {
        Some("int8") => (0.04, 0.75),
        _ => (0.01, 0.95),
    }
}
/// The first logo after loading: a size that is never timed. DirectML runs fp16 several times faster
/// on the first input size a session sees, and the app meets a new size with almost every logo.
const FIRST_LOGO: (usize, usize) = (900, 500);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// The app's default.
    Normal,
    /// "Faster on the graphics card" (fixed-size fp16 sessions on DirectML).
    Fast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Ok,
    /// Ran, but the output does not match the reference: not timed.
    WrongOutput,
    /// Did not load, crashed or hung.
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SizeTime {
    /// Width and height of the square test image.
    pub size: usize,
    pub median_ms: f64,
    pub max_ms: f64,
    pub rounds: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseCheck {
    pub name: String,
    pub alpha_mean_abs: f32,
    /// Intersection over union of the logo masks (alpha > 0.5).
    pub mask_iou: f32,
    pub passed: bool,
}

/// One device in one mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Run {
    /// Index into `pc.adapters`; `None` for the CPU.
    pub adapter: Option<u32>,
    pub device: String,
    pub mode: Mode,
    pub outcome: Outcome,
    pub error: Option<String>,
    pub note: Option<String>,
    pub model_version: Option<String>,
    pub precision: Option<String>,
    /// Creating the ONNX Runtime session.
    pub load_ms: Option<f64>,
    /// The first logo after loading (DirectML compiles its shaders then).
    pub first_image_ms: Option<f64>,
    pub times: Vec<SizeTime>,
    /// Peak RAM of the worker process.
    pub peak_ram_mb: Option<u64>,
    /// Peak memory on the graphics card (its own + borrowed RAM), above what was in use before.
    pub peak_gpu_mb: Option<u64>,
    /// Empty when the golden images were missing or made for another model (see `note`).
    pub golden: Vec<CaseCheck>,
}

impl Run {
    fn new(adapter: Option<u32>, device: String, mode: Mode) -> Self {
        Run {
            adapter,
            device,
            mode,
            outcome: Outcome::Ok,
            error: None,
            note: None,
            model_version: None,
            precision: None,
            load_ms: None,
            first_image_ms: None,
            times: vec![],
            peak_ram_mb: None,
            peak_gpu_mb: None,
            golden: vec![],
        }
    }

    fn failed(mut self, error: String) -> Self {
        self.outcome = Outcome::Failed;
        self.error = Some(error);
        self
    }

    /// "fp16", "fp16 fast", "fp32".
    fn mode_label(&self) -> String {
        let precision = self.precision.clone().unwrap_or_else(|| if self.adapter.is_some() { "fp16" } else { "fp32" }.into());
        match self.mode {
            Mode::Normal => precision,
            Mode::Fast => format!("{precision} fast"),
        }
    }

    fn median_at(&self, size: usize) -> Option<f64> {
        self.times.iter().find(|t| t.size == size).map(|t| t.median_ms)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pc {
    pub windows: WindowsVersion,
    pub cpu: Cpu,
    pub ram_mb: u64,
    pub power: Power,
    pub adapters: Vec<AdapterDetails>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub sizes: Vec<usize>,
    pub warmup_rounds: usize,
    pub rounds: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub format: u32,
    pub app_version: String,
    pub created_utc: String,
    pub pc: Pc,
    /// Power status when the last device finished (the laptop may have been unplugged midway).
    pub power_at_end: Power,
    pub settings: Settings,
    pub runs: Vec<Run>,
    /// Index into `runs`: what the app's Automatic setting uses on this PC.
    pub automatic: Option<usize>,
    /// Index into `runs`: the fastest run with the right output, at the largest size.
    pub fastest: Option<usize>,
    /// The same without "Faster on the graphics card" (off by default in the app).
    pub fastest_default: Option<usize>,
}

impl Report {
    fn largest_size(&self) -> usize {
        self.settings.sizes.iter().copied().max().unwrap_or(1024)
    }

    /// What Automatic does: the high-performance GPU with the default settings, the CPU if that GPU
    /// fails to load. A GPU with wrong output is still what it picks: the app can't tell. `None` when
    /// the device it picks was left out (`--device`).
    fn pick_automatic(&self) -> Option<usize> {
        let gpu = self
            .pc
            .adapters
            .iter()
            .find(|a| a.high_performance)
            .or_else(|| self.pc.adapters.iter().find(|a| !a.software))
            .map(|a| a.index);
        let find = |adapter: Option<u32>| self.runs.iter().position(|r| r.adapter == adapter && r.mode == Mode::Normal);
        match gpu.map(|g| find(Some(g))) {
            Some(Some(i)) if self.runs[i].outcome != Outcome::Failed => Some(i),
            Some(None) => None,
            _ => find(None),
        }
    }

    fn pick_fastest(&self, include_fast: bool) -> Option<usize> {
        let size = self.largest_size();
        self.runs
            .iter()
            .enumerate()
            .filter(|(_, r)| r.outcome == Outcome::Ok && (include_fast || r.mode == Mode::Normal))
            .filter_map(|(i, r)| r.median_at(size).map(|ms| (i, ms)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DeviceChoice {
    Gpu(u32),
    Cpu,
}

struct Options {
    sizes: Vec<usize>,
    rounds: usize,
    devices: Vec<DeviceChoice>,
    out: Option<PathBuf>,
}

/// `args`: what follows `benchmark` on the command line. `Ok(false)`: the report was written, but no
/// device gave correct results.
pub fn run_cli(args: &[String]) -> Result<bool, String> {
    if let Some(i) = args.iter().position(|a| a == "--worker") {
        return worker_cli(&args[i + 1..]);
    }
    let mut quick = false;
    let mut rounds = None;
    let mut devices = vec![];
    let mut out = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(true);
            }
            "--quick" => quick = true,
            "--rounds" => {
                let n: usize = it.next().and_then(|v| v.parse().ok()).ok_or("--rounds needs a number")?;
                rounds = Some(n.clamp(1, 1000));
            }
            "--device" => {
                let v = it.next().ok_or("--device needs a number from the list, or cpu")?;
                devices.push(if v.eq_ignore_ascii_case("cpu") {
                    DeviceChoice::Cpu
                } else {
                    DeviceChoice::Gpu(v.parse().map_err(|_| format!("--device {v}: use a number from the list, or cpu"))?)
                });
            }
            "-o" | "--out" => out = Some(PathBuf::from(it.next().ok_or("--out needs a folder")?)),
            s => return Err(format!("Unknown benchmark option {s} (see logo-bg-cli benchmark --help)")),
        }
    }
    let options = Options {
        sizes: if quick { vec![1024] } else { SIZES.to_vec() },
        rounds: rounds.unwrap_or(if quick { QUICK_ROUNDS } else { DEFAULT_ROUNDS }),
        devices,
        out,
    };
    benchmark(&options)
}

fn benchmark(options: &Options) -> Result<bool, String> {
    let adapters = gpu::adapters();
    let pc = Pc {
        windows: sysinfo::windows(),
        cpu: sysinfo::cpu(),
        ram_mb: sysinfo::ram_mb(),
        power: sysinfo::power(),
        adapters: gpu::details(),
    };
    for d in &options.devices {
        if let DeviceChoice::Gpu(n) = d {
            if !adapters.iter().any(|a| a.index == *n && !a.software) {
                return Err(format!("There is no graphics card {n} (see the list: logo-bg-cli --list-gpus)"));
            }
        }
    }
    print_pc(&pc);

    let wanted = |d: DeviceChoice| options.devices.is_empty() || options.devices.contains(&d);
    let mut jobs: Vec<(Option<&Adapter>, Mode)> = vec![];
    for a in adapters.iter().filter(|a| !a.software && wanted(DeviceChoice::Gpu(a.index))) {
        jobs.push((Some(a), Mode::Normal));
        jobs.push((Some(a), Mode::Fast));
    }
    if wanted(DeviceChoice::Cpu) {
        jobs.push((None, Mode::Normal));
    }

    let started = Instant::now();
    let mut runs = vec![];
    for (i, (adapter, mode)) in jobs.iter().enumerate() {
        let what = match (adapter, mode) {
            (Some(a), Mode::Normal) => format!("{} (graphics card {})", a.name, a.index),
            (Some(a), Mode::Fast) => format!("{} (graphics card {}), \"Faster on the graphics card\"", a.name, a.index),
            (None, _) => format!("{} (processor)", pc.cpu.name),
        };
        println!("\n[{}/{}] {what}", i + 1, jobs.len());
        runs.push(spawn_worker(*adapter, *mode, options));
    }

    let mut report = Report {
        format: 1,
        app_version: env!("CARGO_PKG_VERSION").into(),
        created_utc: utc_now(),
        pc,
        power_at_end: sysinfo::power(),
        settings: Settings { sizes: options.sizes.clone(), warmup_rounds: WARMUP, rounds: options.rounds },
        runs,
        automatic: None,
        fastest: None,
        fastest_default: None,
    };
    report.automatic = report.pick_automatic();
    report.fastest = report.pick_fastest(true);
    report.fastest_default = report.pick_fastest(false);

    println!("\nDone in {:.0} s.", started.elapsed().as_secs_f64());
    print_summary(&report);
    let path = save_report(&report, options.out.as_deref())?;
    println!("\nSaved {}", path.display());
    if let Some(dir) = path.parent() {
        println!("Open the folder with:  explorer \"{}\"", dir.display());
    }
    println!("Please send this file back. It holds no user name, PC name or files.");
    Ok(report.runs.iter().any(|r| r.outcome == Outcome::Ok))
}

fn print_pc(pc: &Pc) {
    let w = &pc.windows;
    println!("Logo BG Remover hardware benchmark (app {})", env!("CARGO_PKG_VERSION"));
    println!();
    println!("Windows:  {}{} (build {})", w.name, w.release.as_ref().map(|r| format!(" {r}")).unwrap_or_default(), w.build);
    let c = &pc.cpu;
    let hybrid = match (c.performance_cores, c.efficient_cores) {
        (Some(p), Some(e)) => format!(", {p} performance + {e} efficient"),
        _ => String::new(),
    };
    println!("CPU:      {} ({} cores, {} threads{hybrid})", c.name, c.cores, c.threads);
    println!("RAM:      {:.1} GB", pc.ram_mb as f64 / 1024.0);
    println!("Power:    {}", pc.power.label());
    println!("Graphics:");
    for a in &pc.adapters {
        let kind = match (a.software, a.integrated) {
            (true, _) => "software, skipped".to_string(),
            (_, Some(true)) => "integrated".into(),
            (_, Some(false)) => "separate".into(),
            (_, None) => "type unknown".into(),
        };
        println!(
            "  [{}] {} ({kind}{}; {:.1} GB own, {:.1} GB shared; driver {})",
            a.index,
            a.name,
            if a.high_performance { ", Windows' high-performance choice" } else { "" },
            a.dedicated_mb as f64 / 1024.0,
            a.shared_mb as f64 / 1024.0,
            a.driver.as_deref().unwrap_or("unknown")
        );
    }
    if pc.power == Power::OnBattery {
        println!("\nWARNING: running on battery. Laptops slow down a lot on battery: plug it in and start again");
        println!("for results that can be compared (the report notes it either way).");
    }
    println!("\nKeep other heavy programs closed while this runs.");
}

fn print_summary(report: &Report) {
    let sizes = &report.settings.sizes;
    println!(
        "\nMilliseconds per logo, median / slowest of {} rounds. \"First\" = loading the model + the first logo.\n",
        report.settings.rounds
    );
    let mut header = format!("  {:<40} {:<10} {:>8}", "Device", "Model", "First");
    for s in sizes {
        header += &format!(" {:>13}", format!("{s} px"));
    }
    header += &format!(" {:>9}  Output", "Memory");
    println!("{header}");
    for (i, r) in report.runs.iter().enumerate() {
        let mark = if Some(i) == report.automatic { "*" } else { " " };
        let first = match (r.load_ms, r.first_image_ms) {
            (Some(a), Some(b)) => format!("{:.1} s", (a + b) / 1000.0),
            _ => "-".into(),
        };
        let mut line = format!("{mark} {:<40} {:<10} {first:>8}", truncate(&r.device, 40), r.mode_label());
        for &s in sizes {
            let cell = r.times.iter().find(|t| t.size == s).map_or("-".into(), |t| format!("{:.0} / {:.0}", t.median_ms, t.max_ms));
            line += &format!(" {cell:>13}");
        }
        let memory = r.peak_gpu_mb.or(if r.adapter.is_none() { r.peak_ram_mb } else { None });
        line += &format!(" {:>9}", memory.map_or("-".into(), |m| format!("{m} MB")));
        line += match r.outcome {
            Outcome::Ok => "  ok",
            Outcome::WrongOutput => "  WRONG OUTPUT",
            Outcome::Failed => "  FAILED",
        };
        println!("{line}");
    }
    println!("  (Memory: on the graphics card for GPUs, RAM for the processor. * = what Automatic uses.)");
    for r in report.runs.iter().filter(|r| r.error.is_some() || r.note.is_some()) {
        if let Some(e) = &r.error {
            println!("  {} ({}): {e}", r.device, r.mode_label());
        }
        if let Some(n) = &r.note {
            println!("  {} ({}): note: {n}", r.device, r.mode_label());
        }
    }

    let size = report.largest_size();
    let describe = |i: usize| {
        let r = &report.runs[i];
        let speed = r.median_at(size).map(|ms| format!(", {ms:.0} ms per {size} px logo")).unwrap_or_default();
        format!("{} ({}){speed}", r.device, r.mode_label())
    };
    println!();
    match report.automatic {
        Some(i) => {
            let warn = match report.runs[i].outcome {
                Outcome::WrongOutput => "  <- gives WRONG OUTPUT on this PC",
                _ => "",
            };
            println!("Automatic uses:      {}{warn}", describe(i));
        }
        None => println!("Automatic uses:      (not measured in this run)"),
    }
    match report.fastest_default {
        Some(i) => println!("Fastest (default):   {}", describe(i)),
        None => println!("Fastest (default):   none gave correct results"),
    }
    if let Some(i) = report.fastest.filter(|&i| Some(i) != report.fastest_default) {
        println!("Fastest overall:     {}", describe(i));
    }
    if report.power_at_end != report.pc.power {
        println!("Power changed during the run: {} at the start, {} at the end.", report.pc.power.label(), report.power_at_end.label());
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.into() } else { s.chars().take(n - 1).collect::<String>() + "…" }
}

/// Where reports go without `--out`: `%LOCALAPPDATA%\com.logobgremover.app\benchmarks`, the app's
/// local data folder (Tauri's `app_local_data_dir`). Always writable, wherever the program was started
/// from (a double-click starts it in the install folder, an admin terminal in System32). The current
/// folder if `LOCALAPPDATA` is not set.
pub fn default_report_dir() -> Result<PathBuf, String> {
    match std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        Some(local) => Ok(PathBuf::from(local).join(APP_IDENTIFIER).join("benchmarks")),
        None => std::env::current_dir().map_err(|e| e.to_string()),
    }
}

/// `identifier` in `tauri.conf.json`.
const APP_IDENTIFIER: &str = "com.logobgremover.app";

/// `benchmark-<cpu>-<gpu>-<date>.json` in `out` (default: `default_report_dir`), numbered if it exists.
fn save_report(report: &Report, out: Option<&Path>) -> Result<PathBuf, String> {
    let gpu = report
        .pc
        .adapters
        .iter()
        .find(|a| a.high_performance)
        .or_else(|| report.pc.adapters.iter().find(|a| !a.software))
        .map_or("no-gpu".to_string(), |a| slug(&a.name));
    let stem = format!("benchmark-{}-{gpu}-{}", slug(&report.pc.cpu.name), &report.created_utc[..10]);
    let dir = match out {
        Some(d) => d.to_path_buf(),
        None => default_report_dir()?,
    };
    std::fs::create_dir_all(&dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    // Error messages can quote file paths, which hold the user name.
    let mut report = report.clone();
    let hide = private_words();
    for r in &mut report.runs {
        for text in [&mut r.error, &mut r.note].into_iter().flatten() {
            *text = scrub(text, &hide);
        }
    }
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    let mut path = dir.join(format!("{stem}.json"));
    for n in 2.. {
        if !path.exists() {
            break;
        }
        path = dir.join(format!("{stem}-{n}.json"));
    }
    std::fs::write(&path, json).map_err(|e| format!("Could not save {}: {e} (try --out <folder>)", path.display()))?;
    Ok(std::path::absolute(&path).unwrap_or(path))
}

/// What identifies the person or the PC, with what to show instead: the profile folder (paths), then
/// the user and PC names wherever else they appear.
fn private_words() -> Vec<(String, &'static str)> {
    let mut out = vec![];
    for (var, shown) in [("USERPROFILE", "%USERPROFILE%"), ("USERNAME", "<user>"), ("COMPUTERNAME", "<pc>")] {
        if let Ok(v) = std::env::var(var).map(|v| v.trim().to_string()) {
            if v.len() >= 3 {
                out.push((v.replace('\\', "/"), shown));
                out.push((v, shown));
            }
        }
    }
    out
}

/// Replaces the words, ignoring ASCII case, in one pass from the left (earlier words win where two
/// start at the same place). Replacements are never searched again, so "%USERPROFILE%" stays whole
/// for a user called "user".
fn scrub(text: &str, words: &[(String, &str)]) -> String {
    // ASCII lower-casing keeps byte offsets, so positions in `lower` are positions in `text`.
    let lower = text.to_ascii_lowercase();
    let words: Vec<(String, &str)> = words.iter().map(|(w, s)| (w.to_ascii_lowercase(), *s)).collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if let Some((w, shown)) = words.iter().find(|(w, _)| !w.is_empty() && lower[i..].starts_with(w.as_str())) {
            out += shown;
            i += w.len();
        } else {
            let c = text[i..].chars().next().unwrap();
            out.push(c);
            i += c.len_utf8();
        }
    }
    out
}

/// "Intel(R) Core(TM) Ultra 9 275HX" → "intel-core-ultra-9-275hx".
fn slug(name: &str) -> String {
    let mut s = name.to_lowercase();
    for noise in ["(r)", "(tm)", "(c)", "®", "™"] {
        s = s.replace(noise, " ");
    }
    // "… CPU @ 2.60GHz" on older Intel names.
    if let Some(i) = s.find(" @ ") {
        s.truncate(i);
    }
    let words: Vec<String> = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty() && *w != "cpu" && *w != "processor")
        .map(String::from)
        .collect();
    let mut out = String::new();
    for w in words {
        if out.len() + w.len() + 1 > 40 {
            break;
        }
        if !out.is_empty() {
            out.push('-');
        }
        out += &w;
    }
    if out.is_empty() { "unknown".into() } else { out }
}

/// "2026-12-08T14:03:00Z", without a date library.
fn utc_now() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rem) = ((secs / 86400) as i64, secs % 86400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem / 60 % 60, rem % 60)
}

// ---------------------------------------------------------------------------------------------------
// The parent side of a worker.

fn spawn_worker(adapter: Option<&Adapter>, mode: Mode, options: &Options) -> Run {
    let device = adapter.map_or_else(|| sysinfo::cpu().name, |a| a.name.clone());
    let blank = Run::new(adapter.map(|a| a.index), device, mode);
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => return blank.failed(format!("could not find this program: {e}")),
    };
    let sizes: Vec<String> = options.sizes.iter().map(|s| s.to_string()).collect();
    let mut child = match Command::new(exe)
        .arg("benchmark")
        .arg("--worker")
        .arg(adapter.map_or("cpu".to_string(), |a| a.index.to_string()))
        .arg(if mode == Mode::Fast { "fast" } else { "normal" })
        .arg(sizes.join(","))
        .arg(options.rounds.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return blank.failed(format!("could not start the test process: {e}")),
    };

    let stdout = child.stdout.take().unwrap();
    let result = std::thread::spawn(move || {
        BufReader::new(stdout).lines().map_while(Result::ok).find_map(|l| l.strip_prefix(RESULT_TAG).map(String::from))
    });
    // Progress lines, shown as they come; the last few explain a crash.
    let stderr = child.stderr.take().unwrap();
    let tail = Arc::new(Mutex::new(VecDeque::new()));
    let progress = {
        let tail = Arc::clone(&tail);
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                println!("    {line}");
                let mut t = tail.lock().unwrap();
                t.push_back(line);
                if t.len() > 4 {
                    t.pop_front();
                }
            }
        })
    };

    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.elapsed() > WORKER_TIMEOUT => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(_) => break None,
        }
    };
    let _ = progress.join();
    let line = result.join().ok().flatten();
    match (line.and_then(|l| serde_json::from_str::<Run>(&l).ok()), status) {
        (Some(run), _) => run,
        (None, None) => blank.failed(format!("stopped after {} minutes without finishing (the driver may have hung)", WORKER_TIMEOUT.as_secs() / 60)),
        (None, Some(status)) => {
            let code = status.code().map_or("none".into(), |c| format!("{c} (0x{:08X})", c as u32));
            let last: Vec<String> = tail.lock().unwrap().iter().cloned().collect();
            blank.failed(format!("the test process crashed, exit code {code}. Last output: {}", last.join(" | ")))
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// The worker: one device, one mode.

/// `--worker <gpu index|cpu> <normal|fast> <sizes> <rounds>`
fn worker_cli(args: &[String]) -> Result<bool, String> {
    let [device, mode, sizes, rounds] = args else { return Err("worker: bad arguments".into()) };
    let adapter_index = if device == "cpu" { None } else { Some(device.parse::<u32>().map_err(|e| e.to_string())?) };
    let mode = if mode == "fast" { Mode::Fast } else { Mode::Normal };
    let sizes: Vec<usize> = sizes.split(',').filter_map(|s| s.parse().ok()).collect();
    let rounds: usize = rounds.parse().map_err(|_| "worker: bad rounds")?;
    let run = worker(adapter_index, mode, &sizes, rounds);
    println!("{RESULT_TAG}{}", serde_json::to_string(&run).map_err(|e| e.to_string())?);
    Ok(true)
}

fn worker(adapter_index: Option<u32>, mode: Mode, sizes: &[usize], rounds: usize) -> Run {
    let adapter = adapter_index.and_then(|i| gpu::adapters().into_iter().find(|a| a.index == i));
    let device = adapter.as_ref().map_or_else(|| sysinfo::cpu().name, |a| a.name.clone());
    let mut run = Run::new(adapter_index, device, mode);
    if adapter_index.is_some() && adapter.is_none() {
        return run.failed("the graphics card is gone".into());
    }
    let sampler = adapter.as_ref().map(|a| GpuSampler::start(a.luid.clone()));
    if let Err(e) = measure(&mut run, adapter.as_ref(), mode, sizes, rounds) {
        run.outcome = Outcome::Failed;
        run.error = Some(e);
    }
    run.peak_gpu_mb = sampler.and_then(GpuSampler::stop);
    run.peak_ram_mb = sysinfo::peak_ram_mb();
    run
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn measure(run: &mut Run, adapter: Option<&Adapter>, mode: Mode, sizes: &[usize], rounds: usize) -> Result<(), String> {
    let install_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    let engine = load_engine(install_dir.clone()).map_err(|e| format!("could not start ONNX Runtime: {e}"))?;
    engine.set_processor(match adapter {
        Some(a) => Processor::Gpu { luid: a.luid.clone(), name: a.name.clone() },
        None => Processor::Cpu,
    });
    engine.set_fast(mode == Mode::Fast);

    let t = Instant::now();
    let status = engine.status();
    run.load_ms = Some(ms(t));
    if let Some(e) = status.error {
        return Err(e);
    }
    run.model_version = status.model_version.clone();
    run.precision = status.precision.clone();
    if adapter.is_some() && status.provider != Some(Provider::DirectML) {
        return Err(status.note.unwrap_or_else(|| "the graphics card could not be used".into()));
    }
    if mode == Mode::Fast && !status.fast_available {
        return Err("\"Faster on the graphics card\" needs the fp16 model on the graphics card".into());
    }
    let file = Path::new(&status.model_path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    eprintln!("model {file} (v{}) loaded in {:.0} ms", run.model_version.as_deref().unwrap_or("?"), run.load_ms.unwrap());

    let t = Instant::now();
    predict(&engine, &test_image(FIRST_LOGO.0, FIRST_LOGO.1))?;
    run.first_image_ms = Some(ms(t));
    eprintln!("first logo ({}×{} px): {:.0} ms", FIRST_LOGO.0, FIRST_LOGO.1, run.first_image_ms.unwrap());

    let golden_dir = models_dir(install_dir).join("golden");
    match load_goldens(&golden_dir, run.model_version.as_deref()) {
        Ok(goldens) => {
            for (name, rgb, alpha) in goldens {
                let out = predict_settled(&engine, mode, &rgb)?;
                run.golden.push(compare(&name, out.plane(0), &alpha, limits(run.precision.as_deref())));
            }
            let worst = run.golden.iter().max_by(|a, b| a.alpha_mean_abs.total_cmp(&b.alpha_mean_abs)).unwrap();
            let failed: Vec<&str> = run.golden.iter().filter(|c| !c.passed).map(|c| c.name.as_str()).collect();
            if !failed.is_empty() {
                run.outcome = Outcome::WrongOutput;
                let iou = run.golden.iter().map(|c| c.mask_iou).fold(1.0, f32::min);
                eprintln!(
                    "WRONG OUTPUT on {} (mean alpha difference up to {:.3}, mask IoU down to {iou:.2}): not timed",
                    failed.join(", "),
                    worst.alpha_mean_abs
                );
                return Ok(());
            }
            eprintln!(
                "output matches the reference ({} images, worst mean alpha difference {:.4} on {})",
                run.golden.len(),
                worst.alpha_mean_abs,
                worst.name
            );
        }
        Err(note) => {
            eprintln!("output not checked: {note}");
            run.note = Some(format!("output not checked: {note}"));
        }
    }

    for &size in sizes {
        let img = test_image(size, size);
        if mode == Mode::Fast {
            predict(&engine, &img)?;
            wait_for_fixed_sessions(&engine);
        }
        for _ in 0..WARMUP {
            predict(&engine, &img)?;
        }
        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t = Instant::now();
            predict(&engine, &img)?;
            times.push(ms(t));
        }
        times.sort_by(f64::total_cmp);
        let st = SizeTime { size, median_ms: times[times.len() / 2], max_ms: times[times.len() - 1], rounds };
        eprintln!("{size} px: median {:.0} ms, slowest {:.0} ms", st.median_ms, st.max_ms);
        run.times.push(st);
    }
    if mode == Mode::Fast && engine.fixed_sessions_state().1 {
        run.note = Some("a fixed-size session could not be built: some sizes ran on the normal session".into());
    }
    Ok(())
}

/// In fast mode a size's first image runs on the normal session while its fixed-size session is built:
/// run, wait for the build, run again, so the output is the fixed session's.
fn predict_settled(engine: &Engine, mode: Mode, rgb: &RgbImage) -> Result<imaging::Planar, String> {
    let out = predict(engine, rgb)?;
    if mode == Mode::Normal {
        return Ok(out);
    }
    wait_for_fixed_sessions(engine);
    predict(engine, rgb)
}

fn wait_for_fixed_sessions(engine: &Engine) {
    let t = Instant::now();
    while engine.fixed_sessions_state().0 && t.elapsed() < Duration::from_secs(120) {
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A plain logo on white: a ring, a bar and some text-like strokes. Speed does not depend on the
/// content; this only keeps the pre- and post-processing realistic.
fn test_image(width: usize, height: usize) -> RgbImage {
    let (w, h) = (width as f32, height as f32);
    RgbImage::from_fn(width as u32, height as u32, |x, y| {
        let (x, y) = (x as f32 / w, y as f32 / h);
        let r = ((x - 0.35).powi(2) + (y - 0.4).powi(2)).sqrt();
        if (0.15..0.22).contains(&r) {
            Rgb([200, 30, 40])
        } else if (0.6..0.9).contains(&x) && (0.3..0.36).contains(&y) {
            Rgb([20, 40, 120])
        } else if (0.15..0.85).contains(&x) && (0.72..0.78).contains(&y) && ((x * 40.0) as i32) % 3 != 0 {
            Rgb([30, 30, 30])
        } else {
            Rgb([255, 255, 255])
        }
    })
}

type GoldenCase = (String, RgbImage, Vec<f32>);

fn load_goldens(dir: &Path, model_version: Option<&str>) -> Result<Vec<GoldenCase>, String> {
    let meta: serde_json::Value = std::fs::read_to_string(dir.join("golden.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .ok_or_else(|| format!("no golden images in {}", dir.display()))?;
    let made_for = meta["model_version"].as_str().unwrap_or("?");
    if model_version.is_some_and(|v| v != made_for) {
        return Err(format!("the golden images are for model v{made_for}, this is v{}", model_version.unwrap()));
    }
    let mut out = vec![];
    for case in meta["cases"].as_array().ok_or("golden.json has no cases")? {
        let name = case["name"].as_str().unwrap_or_default().to_string();
        let img = imaging::load(&dir.join(format!("{name}.png")))?;
        let alpha = image::open(dir.join(format!("{name}.alpha.png"))).map_err(|e| format!("{name}: {e}"))?.to_luma32f();
        out.push((name, imaging::flatten_on_white(&img), alpha.into_raw()));
    }
    if out.is_empty() {
        return Err("golden.json has no cases".into());
    }
    Ok(out)
}

/// `limits`: (largest mean alpha difference, smallest mask IoU) that still passes.
fn compare(name: &str, alpha: &[f32], expected: &[f32], (max_mean, min_iou): (f32, f32)) -> CaseCheck {
    if alpha.len() != expected.len() || alpha.is_empty() {
        return CaseCheck { name: name.into(), alpha_mean_abs: 1.0, mask_iou: 0.0, passed: false };
    }
    let (mut sum, mut both, mut either) = (0f64, 0usize, 0usize);
    for (&a, &e) in alpha.iter().zip(expected) {
        let a = if a.is_finite() { a } else { -1.0 }; // NaN: a broken driver, wrong either way
        sum += (a - e).abs().min(1.0) as f64;
        let (logo, want) = (a > 0.5, e > 0.5);
        both += (logo && want) as usize;
        either += (logo || want) as usize;
    }
    let mean = (sum / alpha.len() as f64) as f32;
    let mask_iou = if either == 0 { 1.0 } else { both as f32 / either as f32 };
    CaseCheck { name: name.into(), alpha_mean_abs: mean, mask_iou, passed: mean <= max_mean && mask_iou >= min_iou }
}

/// Polls this process's memory use on one graphics card while the worker runs.
struct GpuSampler {
    stop: Arc<AtomicBool>,
    handle: std::thread::JoinHandle<Option<u64>>,
}

impl GpuSampler {
    fn start(luid: String) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            let probe = gpu::memory_probe(&luid)?;
            let base = probe()?;
            let mut peak = base;
            while !flag.load(Ordering::Relaxed) {
                if let Some(used) = probe() {
                    peak = peak.max(used);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Some(peak.saturating_sub(base))
        });
        GpuSampler { stop, handle }
    }

    fn stop(self) -> Option<u64> {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.join().ok().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs_are_short_and_plain() {
        assert_eq!(slug("Intel(R) Core(TM) Ultra 9 275HX"), "intel-core-ultra-9-275hx");
        assert_eq!(slug("Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz"), "intel-core-i5-8250u");
        assert_eq!(slug("AMD Ryzen 7 7840U w/ Radeon 780M Graphics"), "amd-ryzen-7-7840u-w-radeon-780m-graphics");
        assert_eq!(slug("NVIDIA GeForce RTX 5070 Laptop GPU"), "nvidia-geforce-rtx-5070-laptop-gpu");
        assert_eq!(slug("®™"), "unknown");
    }

    #[test]
    fn private_words_are_hidden() {
        let words = vec![
            (r"C:\Users\Jo Smith".to_string(), "%USERPROFILE%"),
            ("C:/Users/Jo Smith".to_string(), "%USERPROFILE%"),
            ("Jo Smith".to_string(), "<user>"),
            ("DESKTOP-ABC".to_string(), "<pc>"),
        ];
        assert_eq!(
            scrub(r"Load model from c:\users\jo smith\AppData\m.onnx failed on desktop-abc (C:/Users/Jo Smith/x)", &words),
            r"Load model from %USERPROFILE%\AppData\m.onnx failed on <pc> (%USERPROFILE%/x)"
        );
        assert_eq!(scrub("jo smith", &words), "<user>");
        // A user called "user": the profile folder goes first, and replacements are not searched again.
        let words = [("C:/Users/user".to_string(), "%USERPROFILE%"), ("user".to_string(), "<user>")];
        assert_eq!(scrub("C:/Users/user/a, user, Ü", &words), "%USERPROFILE%/a, <user>, Ü");
    }

    #[test]
    fn utc_dates() {
        let now = utc_now();
        assert_eq!(now.len(), 20);
        assert!(now.starts_with("20") && now.ends_with('Z'));
    }

    #[test]
    fn garbage_output_fails_the_check() {
        // A small logo, as in the goldens: 3% of the image.
        let expected: Vec<f32> = (0..1000).map(|i| if i < 30 { 1.0 } else { 0.0 }).collect();
        for precision in [Some("fp16"), Some("fp32"), Some("int8")] {
            let lim = limits(precision);
            assert!(compare("same", &expected, &expected, lim).passed);
            let mut near = expected.clone();
            near[29] = 0.6;
            near[30] = 0.3;
            assert!(compare("near", &near, &expected, lim).passed);
            assert!(!compare("empty", &vec![0.0; 1000], &expected, lim).passed, "{precision:?}");
            assert!(!compare("full", &vec![1.0; 1000], &expected, lim).passed);
            assert!(!compare("nan", &vec![f32::NAN; 1000], &expected, lim).passed);
            assert!(!compare("size", &expected[..10], &expected, lim).passed);
        }
    }

    fn run(adapter: Option<u32>, mode: Mode, outcome: Outcome, ms: f64) -> Run {
        let mut r = Run::new(adapter, "x".into(), mode);
        r.outcome = outcome;
        r.times.push(SizeTime { size: 1024, median_ms: ms, max_ms: ms, rounds: 1 });
        r
    }

    fn report(runs: Vec<Run>, high_performance: u32) -> Report {
        let adapter = |index: u32| AdapterDetails {
            index,
            name: format!("gpu {index}"),
            vendor_id: "0x8086".into(),
            dedicated_mb: 128,
            shared_mb: 8000,
            driver: None,
            integrated: Some(true),
            software: false,
            high_performance: index == high_performance,
        };
        Report {
            format: 1,
            app_version: "0".into(),
            created_utc: utc_now(),
            pc: Pc {
                windows: sysinfo::windows(),
                cpu: sysinfo::cpu(),
                ram_mb: 0,
                power: Power::Unknown,
                adapters: vec![adapter(0), adapter(1)],
            },
            power_at_end: Power::Unknown,
            settings: Settings { sizes: vec![1024], warmup_rounds: 2, rounds: 1 },
            runs,
            automatic: None,
            fastest: None,
            fastest_default: None,
        }
    }

    #[test]
    fn automatic_and_fastest_follow_the_app() {
        let runs = vec![
            run(Some(0), Mode::Normal, Outcome::Ok, 300.0),
            run(Some(0), Mode::Fast, Outcome::Ok, 50.0),
            run(Some(1), Mode::Normal, Outcome::WrongOutput, 10.0),
            run(None, Mode::Normal, Outcome::Ok, 200.0),
        ];
        let r = report(runs.clone(), 1);
        // The high-performance GPU, even with wrong output: the app can't tell.
        assert_eq!(r.pick_automatic(), Some(2));
        assert_eq!(r.pick_fastest(true), Some(1));
        assert_eq!(r.pick_fastest(false), Some(3));

        // A GPU that fails to load: Automatic falls back to the CPU.
        let mut runs = runs;
        runs[2].outcome = Outcome::Failed;
        assert_eq!(report(runs.clone(), 1).pick_automatic(), Some(3));

        // The GPU Automatic picks was not measured (--device): unknown, not the CPU.
        runs.remove(2);
        assert_eq!(report(runs, 1).pick_automatic(), None);
    }
}
