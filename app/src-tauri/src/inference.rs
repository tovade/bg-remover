//! ONNX Runtime engine: loads the logo matting model and picks GPU (DirectML) or CPU.
//!
//! Pre/post-processing is added in Phase 5, once `models/MODEL_SPEC.md` is fixed (Phase 4).

use std::path::PathBuf;
use std::sync::Mutex;

use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use serde::Serialize;

pub const MODEL_FILE: &str = "logo_matting.onnx";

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
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub error: Option<String>,
}

struct Loaded {
    session: Session,
    provider: Provider,
}

pub struct Engine {
    env: Environment,
    model_path: PathBuf,
    loaded: Mutex<Option<Loaded>>,
}

impl Engine {
    pub fn new(model_path: PathBuf) -> ort::Result<Self> {
        let env = ort::init().with_name("logo-bg-remover").build()?;
        Ok(Self { env, model_path, loaded: Mutex::new(None) })
    }

    /// Loads the model if it exists and isn't loaded yet: DirectML first, CPU as fallback.
    fn ensure_loaded(&self) -> Result<(), String> {
        let mut guard = self.loaded.lock().map_err(|e| e.to_string())?;
        if guard.is_some() {
            return Ok(());
        }
        if !self.model_path.is_file() {
            return Err(format!("Model not found at {}", self.model_path.display()));
        }

        let gpu = Session::builder(&self.env)
            .and_then(|b| {
                b.with_execution_providers([ep::DirectML::default().build().error_on_failure()])
                    .map_err(Into::into)
            })
            .and_then(|mut b| b.commit_from_file(&self.model_path));

        let loaded = match gpu {
            Ok(session) => Loaded { session, provider: Provider::DirectML },
            Err(gpu_err) => {
                eprintln!("DirectML unavailable, falling back to CPU: {gpu_err}");
                let session = Session::builder(&self.env)
                    .and_then(|mut b| b.commit_from_file(&self.model_path))
                    .map_err(|e| e.to_string())?;
                Loaded { session, provider: Provider::Cpu }
            }
        };
        *guard = Some(loaded);
        Ok(())
    }

    pub fn status(&self) -> EngineStatus {
        let error = self.ensure_loaded().err();
        let guard = self.loaded.lock().ok();
        let loaded = guard.as_ref().and_then(|g| g.as_ref());
        let names = |outlets: &[ort::value::Outlet]| {
            outlets.iter().map(|o| format!("{}: {}", o.name(), o.dtype())).collect()
        };

        EngineStatus {
            ort_api_version: ort::MINOR_VERSION,
            directml_available: ep::DirectML::is_available().unwrap_or(false),
            model_path: self.model_path.display().to_string(),
            model_found: self.model_path.is_file(),
            provider: loaded.map(|l| l.provider),
            inputs: loaded.map(|l| names(l.session.inputs())).unwrap_or_default(),
            outputs: loaded.map(|l| names(l.session.outputs())).unwrap_or_default(),
            error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_model_is_reported_not_fatal() {
        let engine = Engine::new(PathBuf::from("does/not/exist.onnx")).unwrap();
        let status = engine.status();
        assert!(!status.model_found);
        assert!(status.provider.is_none());
        assert!(status.error.unwrap().contains("Model not found"));
    }

    /// Run with `LOGO_TEST_MODEL=<path to any .onnx> cargo test -- --nocapture`.
    #[test]
    fn loads_model_when_provided() {
        let Ok(path) = std::env::var("LOGO_TEST_MODEL") else {
            eprintln!("LOGO_TEST_MODEL not set, skipping");
            return;
        };
        let status = Engine::new(PathBuf::from(path)).unwrap().status();
        eprintln!("{status:#?}");
        assert!(status.error.is_none(), "{:?}", status.error);
        assert!(status.provider.is_some());
    }
}
