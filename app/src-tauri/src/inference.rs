//! ONNX Runtime engine: loads the logo matting model and picks GPU (DirectML) or CPU.
//!
//! Pre/post-processing (Phase 5) follows `models/MODEL_SPEC.md`.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use serde::Serialize;

/// fp16 runs fastest on GPUs; int8 runs fastest on CPUs (docs/RESULTS.md, Phase 4 benchmark).
/// Both give the same quality.
pub const GPU_MODEL_FILE: &str = "logo_matting_fp16.onnx";
pub const CPU_MODEL_FILE: &str = "logo_matting_int8.onnx";
/// The input/output contract this app implements (`models/MODEL_SPEC.md`). Models carry theirs in
/// their metadata; one with another contract is refused rather than run with the wrong maths.
pub const CONTRACT: &str = "logo-matting/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Provider {
    DirectML,
    Cpu,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub ort_api_version: u32,
    pub directml_available: bool,
    pub model_path: String,
    pub model_found: bool,
    /// Set once the model is loaded.
    pub provider: Option<Provider>,
    pub model_version: Option<String>,
    pub precision: Option<String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub error: Option<String>,
}

struct Loaded {
    session: Session,
    provider: Provider,
    path: PathBuf,
    model_version: Option<String>,
    precision: Option<String>,
}

pub struct Engine {
    env: Environment,
    /// Used with DirectML.
    gpu_model: PathBuf,
    /// Used when DirectML is unavailable (or the GPU file is missing).
    cpu_model: PathBuf,
    loaded: Mutex<Option<Loaded>>,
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
            loaded: Mutex::new(None),
        })
    }

    fn model_found(&self) -> bool {
        self.gpu_model.is_file() || self.cpu_model.is_file()
    }

    /// Loads a model if none is loaded yet: the GPU file on DirectML first, the CPU file on the CPU as
    /// fallback. Either file can stand in for the other if only one exists.
    fn ensure_loaded(&self) -> Result<(), String> {
        let mut guard = self.loaded.lock().map_err(|e| e.to_string())?;
        if guard.is_some() {
            return Ok(());
        }
        if !self.model_found() {
            return Err(format!("Model not found at {}", self.gpu_model.display()));
        }
        let pick = |preferred: &PathBuf, other: &PathBuf| {
            if preferred.is_file() {
                preferred.clone()
            } else {
                other.clone()
            }
        };
        let (gpu_path, cpu_path) = (
            pick(&self.gpu_model, &self.cpu_model),
            pick(&self.cpu_model, &self.gpu_model),
        );

        let gpu = Session::builder(&self.env)
            .and_then(|b| {
                // High-performance: the discrete GPU on laptops that also have an integrated one
                // (DirectML's default is whichever adapter Windows lists first).
                let dml = ep::DirectML::default().with_performance_preference(
                    ep::directml::PerformancePreference::HighPerformance,
                );
                b.with_execution_providers([dml.build().error_on_failure()])
                    .map_err(Into::into)
            })
            .and_then(|mut b| b.commit_from_file(&gpu_path));

        let (session, provider, path) = match gpu {
            Ok(session) => (session, Provider::DirectML, gpu_path),
            Err(gpu_err) => {
                eprintln!("DirectML unavailable, falling back to CPU: {gpu_err}");
                let session = Session::builder(&self.env)
                    .and_then(|mut b| b.commit_from_file(&cpu_path))
                    .map_err(|e| e.to_string())?;
                (session, Provider::Cpu, cpu_path)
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
        *guard = Some(Loaded {
            session,
            provider,
            path,
            model_version,
            precision,
        });
        Ok(())
    }

    pub fn status(&self) -> EngineStatus {
        let error = self.ensure_loaded().err();
        let guard = self.loaded.lock().ok();
        let loaded = guard.as_ref().and_then(|g| g.as_ref());
        let names = |outlets: &[ort::value::Outlet]| {
            outlets
                .iter()
                .map(|o| format!("{}: {}", o.name(), o.dtype()))
                .collect()
        };

        EngineStatus {
            ort_api_version: ort::MINOR_VERSION,
            directml_available: ep::DirectML::is_available().unwrap_or(false),
            // The file in use, or (before loading) the one the GPU would use.
            model_path: loaded
                .map_or(&self.gpu_model, |l| &l.path)
                .display()
                .to_string(),
            model_found: self.model_found(),
            provider: loaded.map(|l| l.provider),
            model_version: loaded.and_then(|l| l.model_version.clone()),
            precision: loaded.and_then(|l| l.precision.clone()),
            inputs: loaded
                .map(|l| names(l.session.inputs()))
                .unwrap_or_default(),
            outputs: loaded
                .map(|l| names(l.session.outputs()))
                .unwrap_or_default(),
            error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_model_is_reported_not_fatal() {
        let engine = Engine::new(Path::new("does/not/exist")).unwrap();
        let status = engine.status();
        assert!(!status.model_found);
        assert!(status.provider.is_none());
        assert!(status.error.unwrap().contains("Model not found"));
    }

    /// Run with `LOGO_TEST_MODELS=<models folder> cargo test -- --nocapture`.
    #[test]
    fn loads_model_when_provided() {
        let Ok(dir) = std::env::var("LOGO_TEST_MODELS") else {
            eprintln!("LOGO_TEST_MODELS not set, skipping");
            return;
        };
        let status = Engine::new(Path::new(&dir)).unwrap().status();
        eprintln!("{status:#?}");
        assert!(status.error.is_none(), "{:?}", status.error);
        assert!(status.provider.is_some());
        assert!(status.model_version.is_some());
        let expected = match status.provider {
            Some(Provider::DirectML) => ("fp16", GPU_MODEL_FILE),
            _ => ("int8", CPU_MODEL_FILE),
        };
        assert_eq!(status.precision.as_deref(), Some(expected.0));
        assert!(
            status.model_path.ends_with(expected.1),
            "{}",
            status.model_path
        );
    }
}
