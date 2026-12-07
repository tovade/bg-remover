mod inference;

use std::path::PathBuf;
use std::sync::Arc;

use inference::{Engine, EngineStatus};
use tauri::Manager;

/// The engine with the model files. `LOGO_MODEL_PATH` (one .onnx file, used on GPU and CPU) overrides
/// everything. Debug builds read the repo's `models/` folder; release builds read the bundled resources.
fn engine(app: &tauri::App) -> ort::Result<Engine> {
    if let Ok(p) = std::env::var("LOGO_MODEL_PATH") {
        return Engine::with_files(PathBuf::from(&p), PathBuf::from(p));
    }
    let dir = if cfg!(debug_assertions) {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
    } else {
        app.path()
            .resource_dir()
            .map(|d| d.join("models"))
            .unwrap_or_else(|_| PathBuf::from("models"))
    };
    Engine::new(&dir)
}

#[tauri::command]
async fn engine_status(engine: tauri::State<'_, Arc<Engine>>) -> Result<EngineStatus, String> {
    let engine = Arc::clone(&engine);
    // Loading a model can take a moment: keep it off the async runtime.
    tauri::async_runtime::spawn_blocking(move || engine.status())
        .await
        .map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let engine = engine(app)?;
            app.manage(Arc::new(engine));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![engine_status])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
