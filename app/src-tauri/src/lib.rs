mod inference;

use std::path::PathBuf;
use std::sync::Arc;

use inference::{Engine, EngineStatus, MODEL_FILE};
use tauri::Manager;

/// Where the ONNX model lives. `LOGO_MODEL_PATH` overrides everything.
/// Debug builds read the repo's `models/` folder; release builds read the bundled resources.
fn model_path(app: &tauri::App) -> PathBuf {
    if let Ok(p) = std::env::var("LOGO_MODEL_PATH") {
        return PathBuf::from(p);
    }
    if cfg!(debug_assertions) {
        return PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models").join(MODEL_FILE);
    }
    app.path()
        .resource_dir()
        .map(|d| d.join("models").join(MODEL_FILE))
        .unwrap_or_else(|_| PathBuf::from(MODEL_FILE))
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
            let engine = Engine::new(model_path(app))?;
            app.manage(Arc::new(engine));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![engine_status])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
