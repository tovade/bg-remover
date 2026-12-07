pub mod export;
pub mod gpu;
pub mod imaging;
pub mod inference;
pub mod pipeline;
pub mod postprocess;
pub mod touchup;
pub mod vector;

mod commands;

use std::path::PathBuf;
use std::sync::Arc;

use commands::AppState;
use inference::Engine;
use tauri::Manager;

/// The engine with the model files. `LOGO_MODEL_PATH` (one .onnx file, used on GPU and CPU) overrides
/// everything. Debug builds read the repo's `models/` folder; release builds read `models/` in
/// `install_dir` (where the installer puts the bundled resources, next to the exe).
pub fn load_engine(install_dir: Option<PathBuf>) -> ort::Result<Engine> {
    if let Ok(p) = std::env::var("LOGO_MODEL_PATH") {
        return Engine::with_files(PathBuf::from(&p), PathBuf::from(p));
    }
    let dir = if cfg!(debug_assertions) {
        // app/src-tauri → repo root, spelled without ".." so the path reads cleanly in Settings.
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        manifest.ancestors().nth(2).unwrap_or(&manifest).join("models")
    } else {
        install_dir.unwrap_or_default().join("models")
    };
    Engine::new(&dir)
}

fn engine(app: &tauri::App) -> ort::Result<Engine> {
    load_engine(app.path().resource_dir().ok())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            app.manage(Arc::new(AppState::new(engine(app)?)));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::engine_status,
            commands::list_processors,
            commands::set_processor,
            commands::set_fast,
            commands::add_image,
            commands::add_image_bytes,
            commands::remove_image,
            commands::render_preview,
            commands::trace_preview,
            commands::set_edits,
            commands::export_image,
            commands::process_folder,
            commands::cancel_batch,
            commands::count_images,
            commands::is_folder,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
