//! ONNX Runtime engine: loads the logo matting model on the chosen processor and runs it.
//!
//! The input/output contract is `models/MODEL_SPEC.md`; pre/post-processing lives in `imaging.rs`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ort::environment::Environment;
use crate::imaging::{crop, pad_replicate};
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::gpu;
use crate::imaging::Planar;

/// fp16 runs fastest on GPUs, at the same quality as fp32. The CPU gets fp32: int8 is ~40% faster
/// there but, from model v0.2.0 on, loses quality on bg_inside logos (docs/RESULTS.md, model v0.2.0).
pub const GPU_MODEL_FILE: &str = "logo_matting_fp16.onnx";
pub const CPU_MODEL_FILE: &str = "logo_matting.onnx";
/// The input/output contract this app implements (`models/MODEL_SPEC.md`). Models carry theirs in
/// their metadata; one with another contract is refused rather than run with the wrong maths.
pub const CONTRACT: &str = "logo-matting/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Provider {
    DirectML,
    Cpu,
}

/// Where the user wants the model to run (Settings → Processor).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Processor {
    /// The high-performance GPU, or the CPU if that fails.
    #[default]
    Auto,
    /// One adapter, by LUID (stable) with its name (to show if it disappears).
    Gpu { luid: String, name: String },
    Cpu,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub ort_api_version: u32,
    pub directml_available: bool,
    pub model_path: String,
    pub model_found: bool,
    pub processor: Processor,
    /// Set once the model is loaded.
    pub provider: Option<Provider>,
    /// The adapter's name, or "CPU".
    pub device: Option<String>,
    pub model_version: Option<String>,
    pub precision: Option<String>,
    /// Why the engine isn't on the processor the user chose (e.g. the GPU is gone).
    pub note: Option<String>,
    pub error: Option<String>,
    /// The "faster on the graphics card" setting.
    pub fast: bool,
    /// Whether it applies to the processor in use (DirectML with the fp16 file).
    pub fast_available: bool,
}

/// "Faster on the graphics card": DirectML runs the fp16 model 4–8× faster with a session made for one
/// fixed input size (`docs/RESULTS.md`, "fp16 on DirectML"). Inputs are then padded up to a multiple of
/// `FIXED_STEP` (the way the model pads anyway: edge pixels repeated at the bottom and right), run on a
/// session for that size, and cropped back. On v2 this costs 0.1 MAE overall (5.5 → 5.6) but 1.8 on
/// logos with background-coloured inner parts (17.0 → 18.8), so it is opt-in. One fixed 1024² canvas
/// for everything cost 4.7 MAE.
pub fn fixed_size(h: usize, w: usize) -> (usize, usize) {
    (h.div_ceil(FIXED_STEP) * FIXED_STEP, w.div_ceil(FIXED_STEP) * FIXED_STEP)
}
const FIXED_STEP: usize = 256;
/// Fixed-size sessions kept loaded. Up to 1024 px there are 16 sizes; each session takes ~0.8 s to create.
const MAX_FIXED_SESSIONS: usize = 6;

/// Fixed-size sessions, built in the background: a size's first image runs on the normal session while
/// its fixed session is created, and later images of that size use it.
#[derive(Default)]
struct FixedSessions {
    /// Bumped when the processor changes, so builds for the old one are thrown away.
    generation: u64,
    /// Most recently used last.
    ready: Vec<((usize, usize), Session)>,
    building: Vec<(usize, usize)>,
    /// A build failed: stop trying (the normal session still works).
    failed: bool,
}

struct Loaded {
    session: Session,
    /// On DirectML with the fp16 file: the provider settings, to create fixed-size sessions with.
    fixed_dml: Option<ep::DirectML>,
    provider: Provider,
    device: String,
    path: PathBuf,
    model_version: Option<String>,
    precision: Option<String>,
    note: Option<String>,
}

pub struct Engine {
    env: Environment,
    /// Used with DirectML.
    gpu_model: PathBuf,
    /// Used on the CPU (or when the GPU file is missing).
    cpu_model: PathBuf,
    processor: Mutex<Processor>,
    loaded: Mutex<Option<Loaded>>,
    fixed: Arc<Mutex<FixedSessions>>,
    fast: AtomicBool,
}

impl Engine {
    /// The standard pair of model files in `dir`.
    pub fn new(dir: &Path) -> ort::Result<Self> {
        Self::with_files(dir.join(GPU_MODEL_FILE), dir.join(CPU_MODEL_FILE))
    }

    /// Explicit files: pass the same file twice to use one model everywhere.
    pub fn with_files(gpu_model: PathBuf, cpu_model: PathBuf) -> ort::Result<Self> {
        let env = ort::init().with_name("logo-bg-remover").build()?;
        Ok(Self {
            env,
            gpu_model,
            cpu_model,
            processor: Mutex::new(Processor::Auto),
            loaded: Mutex::new(None),
            fixed: Arc::default(),
            fast: AtomicBool::new(false),
        })
    }

    /// Switches processor. The model reloads on next use (~1 s).
    pub fn set_processor(&self, processor: Processor) {
        let mut p = self.processor.lock().unwrap();
        if *p != processor {
            *p = processor;
            *self.loaded.lock().unwrap() = None;
            let mut f = self.fixed.lock().unwrap();
            *f = FixedSessions { generation: f.generation + 1, ..FixedSessions::default() };
        }
    }

    /// Turns the fixed-size sessions ("faster on the graphics card") on or off.
    pub fn set_fast(&self, on: bool) {
        self.fast.store(on, Ordering::SeqCst);
    }

    /// Fixed-size sessions: (any still being built, a build failed). The benchmark waits for builds
    /// so it times the fixed session, not the first-image fallback.
    pub fn fixed_sessions_state(&self) -> (bool, bool) {
        let f = self.fixed.lock().unwrap();
        (!f.building.is_empty(), f.failed)
    }

    fn model_found(&self) -> bool {
        self.gpu_model.is_file() || self.cpu_model.is_file()
    }

    /// The preferred file if it exists, else the other one.
    fn file(&self, gpu: bool) -> PathBuf {
        let (a, b) = if gpu { (&self.gpu_model, &self.cpu_model) } else { (&self.cpu_model, &self.gpu_model) };
        if a.is_file() { a.clone() } else { b.clone() }
    }

    fn load(&self, path: &Path, dml: Option<ep::DirectML>) -> Result<Session, String> {
        build_session(&self.env, path, dml, None)
    }

    /// Loads the model on the chosen processor if it isn't loaded yet. A GPU that fails or is gone falls
    /// back (chosen GPU → automatic → CPU), and `note` says why.
    fn ensure_loaded<'a>(&self, guard: &'a mut Option<Loaded>) -> Result<&'a mut Loaded, String> {
        if guard.is_none() {
            *guard = Some(self.load_for(&self.processor.lock().unwrap().clone())?);
        }
        Ok(guard.as_mut().unwrap())
    }

    fn load_for(&self, processor: &Processor) -> Result<Loaded, String> {
        if !self.model_found() {
            return Err(format!("Model not found at {}", self.gpu_model.display()));
        }
        let try_gpu = |adapter: Option<gpu::Adapter>, dml: ep::DirectML| {
            self.load(&self.file(true), Some(dml.clone()))
                .map(|s| (s, adapter.map_or_else(|| "GPU".to_string(), |a| a.name), dml))
        };
        let (attempt, mut note) = match processor {
            Processor::Cpu => (None, None),
            Processor::Gpu { luid, name } => match gpu::adapters().into_iter().find(|a| &a.luid == luid) {
                Some(a) => {
                    let id = a.index as i32;
                    (Some(try_gpu(Some(a), ep::DirectML::default().with_device_id(id))), None)
                }
                None => (
                    Some(try_gpu(gpu::high_performance(), high_performance_dml())),
                    Some(format!("{name} was not found; using the automatic choice.")),
                ),
            },
            Processor::Auto => (Some(try_gpu(gpu::high_performance(), high_performance_dml())), None),
        };
        let gpu_session = match attempt {
            Some(Ok(found)) => Some(found),
            Some(Err(e)) => {
                note = Some(format!("The GPU could not be used ({e}); running on the CPU."));
                None
            }
            None => None,
        };

        let (session, provider, device, path, dml) = match gpu_session {
            Some((s, device, dml)) => (s, Provider::DirectML, device, self.file(true), Some(dml)),
            None => {
                let path = self.file(false);
                (self.load(&path, None)?, Provider::Cpu, "CPU".to_string(), path, None)
            }
        };
        let meta = session.metadata().map_err(|e| e.to_string())?;
        let contract = meta.custom("contract");
        if contract.as_deref() != Some(CONTRACT) {
            return Err(format!(
                "Model contract is {}, this app needs {CONTRACT}",
                contract.as_deref().unwrap_or("missing")
            ));
        }
        let (model_version, precision) = (meta.custom("model_version"), meta.custom("precision"));
        drop(meta);
        let fixed_dml = dml.filter(|_| precision.as_deref() == Some("fp16"));
        Ok(Loaded { session, fixed_dml, provider, device, path, model_version, precision, note })
    }

    /// Runs the model on a 3 × H × W image in [0, 1]. Returns 4 × H × W: alpha, then foreground RGB.
    pub fn run(&self, input: &Planar) -> Result<Planar, String> {
        assert_eq!(input.channels, 3);
        let mut guard = self.loaded.lock().map_err(|e| e.to_string())?;
        let loaded = self.ensure_loaded(&mut guard)?;
        let (h, w) = (input.height, input.width);
        if let Some(dml) = loaded.fixed_dml.clone().filter(|_| self.fast.load(Ordering::SeqCst)) {
            let size = fixed_size(h, w);
            let mut cache = self.fixed.lock().unwrap();
            if let Some(i) = cache.ready.iter().position(|(s, _)| *s == size) {
                let entry = cache.ready.remove(i);
                cache.ready.push(entry);
                let session = &mut cache.ready.last_mut().unwrap().1;
                let out = run_session(session, &pad_replicate(input, size.0, size.1))?;
                return Ok(crop(&out, h, w));
            }
            if !cache.failed && !cache.building.contains(&size) {
                cache.building.push(size);
                let (env, path, generation, cache) =
                    (self.env.clone(), loaded.path.clone(), cache.generation, Arc::clone(&self.fixed));
                std::thread::spawn(move || {
                    let built = build_session(&env, &path, Some(dml), Some(size));
                    let mut c = cache.lock().unwrap();
                    if c.generation != generation {
                        return; // the processor changed meanwhile
                    }
                    c.building.retain(|s| *s != size);
                    match built {
                        Ok(session) => {
                            if c.ready.len() >= MAX_FIXED_SESSIONS {
                                c.ready.remove(0);
                            }
                            c.ready.push((size, session));
                        }
                        Err(e) => {
                            eprintln!("fixed-size session for {size:?} failed ({e}); staying with the normal one");
                            c.failed = true;
                        }
                    }
                });
            }
        }
        run_session(&mut loaded.session, input)
    }

    pub fn status(&self) -> EngineStatus {
        let mut guard = self.loaded.lock().unwrap();
        let error = self.ensure_loaded(&mut guard).err();
        let loaded = guard.as_ref();
        EngineStatus {
            ort_api_version: ort::MINOR_VERSION,
            directml_available: ep::DirectML::is_available().unwrap_or(false),
            // The file in use, or (before loading) the one the GPU would use.
            model_path: loaded.map_or(&self.gpu_model, |l| &l.path).display().to_string(),
            model_found: self.model_found(),
            processor: self.processor.lock().unwrap().clone(),
            provider: loaded.map(|l| l.provider),
            device: loaded.map(|l| l.device.clone()),
            model_version: loaded.and_then(|l| l.model_version.clone()),
            precision: loaded.and_then(|l| l.precision.clone()),
            note: loaded.and_then(|l| l.note.clone()),
            error,
            fast: self.fast.load(Ordering::SeqCst),
            fast_available: loaded.is_some_and(|l| l.fixed_dml.is_some()),
        }
    }
}

/// `size`: fix the input's height and width (ONNX Runtime's free-dimension override).
fn build_session(
    env: &Environment,
    path: &Path,
    dml: Option<ep::DirectML>,
    size: Option<(usize, usize)>,
) -> Result<Session, String> {
    let mut b = Session::builder(env).map_err(|e| e.to_string())?;
    if let Some((h, w)) = size {
        b = b
            .with_dimension_override("height", h as i64)
            .and_then(|b| b.with_dimension_override("width", w as i64))
            .map_err(|e| e.to_string())?;
    }
    if let Some(dml) = dml {
        b = b.with_execution_providers([dml.build().error_on_failure()]).map_err(|e| e.to_string())?;
    }
    b.commit_from_file(path).map_err(|e| e.to_string())
}

fn run_session(session: &mut Session, input: &Planar) -> Result<Planar, String> {
    let (h, w) = (input.height, input.width);
    let tensor =
        Tensor::from_array(([1usize, 3, h, w], input.data.clone().into_boxed_slice())).map_err(|e| e.to_string())?;
    let outputs = session.run(ort::inputs!["image" => tensor]).map_err(|e| e.to_string())?;
    let (_, data) = outputs["matte"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    if data.len() != 4 * h * w {
        return Err(format!("Model returned {} values, expected {}", data.len(), 4 * h * w));
    }
    Ok(Planar { channels: 4, height: h, width: w, data: data.to_vec() })
}

/// Asks Windows for the high-performance GPU: the discrete one on laptops that also have an integrated
/// GPU (DirectML's plain default is whichever adapter Windows lists first).
fn high_performance_dml() -> ep::DirectML {
    ep::DirectML::default().with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_sizes_round_up_to_the_step() {
        assert_eq!(fixed_size(200, 267), (256, 512));
        assert_eq!(fixed_size(1024, 768), (1024, 768));
        assert_eq!(fixed_size(1, 1025), (256, 1280));
    }

    #[test]
    fn missing_model_is_reported_not_fatal() {
        let engine = Engine::new(Path::new("does/not/exist")).unwrap();
        let status = engine.status();
        assert!(!status.model_found);
        assert!(status.provider.is_none());
        assert!(status.error.unwrap().contains("Model not found"));
    }

    fn models() -> Option<PathBuf> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        dir.join(GPU_MODEL_FILE).is_file().then_some(dir)
    }

    /// Needs the exported models in `models/` (skipped otherwise).
    #[test]
    fn picks_the_file_for_the_processor() {
        let Some(dir) = models() else { return eprintln!("no models, skipping") };
        let engine = Engine::new(&dir).unwrap();
        let status = engine.status();
        eprintln!("{status:#?}");
        assert!(status.error.is_none(), "{:?}", status.error);
        assert!(status.model_version.is_some());
        let expected = match status.provider {
            Some(Provider::DirectML) => ("fp16", GPU_MODEL_FILE),
            _ => ("fp32", CPU_MODEL_FILE),
        };
        assert_eq!(status.precision.as_deref(), Some(expected.0));
        assert!(status.model_path.ends_with(expected.1), "{}", status.model_path);

        engine.set_processor(Processor::Cpu);
        let status = engine.status();
        assert_eq!((status.provider, status.precision.as_deref()), (Some(Provider::Cpu), Some("fp32")));

        engine.set_processor(Processor::Gpu { luid: "gone".into(), name: "Old GPU".into() });
        let status = engine.status();
        assert!(status.error.is_none());
        if status.provider == Some(Provider::DirectML) {
            assert!(status.note.unwrap().contains("Old GPU was not found"));
        }
    }

    #[test]
    fn runs_any_size() {
        let Some(dir) = models() else { return eprintln!("no models, skipping") };
        let engine = Engine::new(&dir).unwrap();
        let mut input = Planar::new(3, 45, 70);
        input.data.fill(1.0); // plain white: background
        let out = engine.run(&input).unwrap();
        assert_eq!((out.channels, out.height, out.width), (4, 45, 70));
        assert!(out.plane(0).iter().all(|&a| a < 0.5), "white should be background");
    }
}
