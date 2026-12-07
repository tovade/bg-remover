//! The commands the UI calls. Heavy work runs on blocking threads, off the async runtime.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use image::{ImageFormat, RgbaImage};
use serde::Serialize;
use tauri::ipc::{InvokeBody, Request, Response};
use tauri::{AppHandle, Emitter, State};

use crate::gpu::{self, Adapter};
use crate::imaging;
use crate::inference::{Engine, EngineStatus, Processor};
use crate::pipeline::predict;
use crate::postprocess::{Cutout, Settings, render};

/// Previews are rendered from a copy at most this big: slider changes stay instant on huge images.
const PREVIEW_SIDE: u32 = 1600;
/// What batch processing picks up from a folder.
pub const IMAGE_EXTENSIONS: [&str; 6] = ["png", "jpg", "jpeg", "webp", "bmp", "gif"];

struct Item {
    full: Cutout,
    /// A smaller copy for previews, if the image is bigger than `PREVIEW_SIDE`.
    preview: Option<Cutout>,
}

pub struct AppState {
    pub engine: Arc<Engine>,
    items: Mutex<HashMap<u32, Arc<Item>>>,
    next_id: AtomicU32,
    cancel: Arc<AtomicBool>,
    batch_running: Arc<AtomicBool>,
}

impl AppState {
    pub fn new(engine: Engine) -> Self {
        Self {
            engine: Arc::new(engine),
            items: Mutex::new(HashMap::new()),
            next_id: AtomicU32::new(1),
            cancel: Arc::new(AtomicBool::new(false)),
            batch_running: Arc::new(AtomicBool::new(false)),
        }
    }

    fn item(&self, id: u32) -> Result<Arc<Item>, String> {
        self.items.lock().unwrap().get(&id).cloned().ok_or_else(|| "That image is no longer open.".into())
    }
}

type AppStateRef<'a> = State<'a, Arc<AppState>>;

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn engine_status(state: AppStateRef<'_>) -> Result<EngineStatus, String> {
    let engine = Arc::clone(&state.engine);
    blocking(move || Ok(engine.status())).await
}

/// The PC's real GPUs (software renderers left out).
#[tauri::command]
pub fn list_processors() -> Vec<Adapter> {
    gpu::adapters().into_iter().filter(|a| !a.software).collect()
}

/// Switches processor and loads the model there; the status says where it ended up.
#[tauri::command]
pub async fn set_processor(state: AppStateRef<'_>, processor: Processor) -> Result<EngineStatus, String> {
    let engine = Arc::clone(&state.engine);
    blocking(move || {
        engine.set_processor(processor);
        Ok(engine.status())
    })
    .await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ItemInfo {
    id: u32,
    name: String,
    width: u32,
    height: u32,
    /// Time for decoding + model + upscaling.
    ms: u64,
}

fn add(state: &AppState, img: image::DynamicImage, name: String, t0: Instant) -> Result<ItemInfo, String> {
    let rgb = imaging::flatten_on_white(&img);
    let matte = predict(&state.engine, &rgb)?;
    let full = Cutout::new(&matte, rgb);
    let preview = full.downscaled(PREVIEW_SIDE);
    let info = ItemInfo { id: 0, name, width: full.width(), height: full.height(), ms: t0.elapsed().as_millis() as u64 };
    let id = state.next_id.fetch_add(1, Ordering::Relaxed);
    state.items.lock().unwrap().insert(id, Arc::new(Item { full, preview }));
    Ok(ItemInfo { id, ..info })
}

/// Opens an image file and removes its background.
#[tauri::command]
pub async fn add_image(state: AppStateRef<'_>, path: String) -> Result<ItemInfo, String> {
    let state = Arc::clone(&state);
    blocking(move || {
        let t0 = Instant::now();
        let path = PathBuf::from(path);
        let name = path.file_name().map_or("image".into(), |n| n.to_string_lossy().into_owned());
        add(&state, imaging::load(&path)?, name, t0)
    })
    .await
}

/// The same for image bytes (pasted from the clipboard). Send the bytes as the raw body and the name in
/// an `x-name` header.
#[tauri::command]
pub async fn add_image_bytes(state: AppStateRef<'_>, request: Request<'_>) -> Result<ItemInfo, String> {
    let InvokeBody::Raw(bytes) = request.body() else {
        return Err("Expected raw image bytes".into());
    };
    let bytes = bytes.clone();
    let name = request.headers().get("x-name").and_then(|v| v.to_str().ok()).unwrap_or("Pasted image").to_string();
    let state = Arc::clone(&state);
    blocking(move || {
        let t0 = Instant::now();
        add(&state, imaging::load_bytes(&bytes)?, name, t0)
    })
    .await
}

#[tauri::command]
pub fn remove_image(state: AppStateRef<'_>, id: u32) {
    state.items.lock().unwrap().remove(&id);
}

/// A preview as raw bytes: width and height (u32, little-endian), then RGBA pixels.
/// `view`: "result" (the cut-out) or "original".
#[tauri::command]
pub async fn render_preview(
    state: AppStateRef<'_>,
    id: u32,
    settings: Settings,
    view: String,
) -> Result<Response, String> {
    let item = state.item(id)?;
    blocking(move || {
        let cut = item.preview.as_ref().unwrap_or(&item.full);
        let scale = cut.width() as f32 / item.full.width() as f32;
        let img = if view == "original" {
            RgbaImage::from_fn(cut.width(), cut.height(), |x, y| {
                let p = cut.original.get_pixel(x, y);
                image::Rgba([p[0], p[1], p[2], 255])
            })
        } else {
            render(cut, &settings, scale)
        };
        let mut out = Vec::with_capacity(8 + img.as_raw().len());
        out.extend_from_slice(&img.width().to_le_bytes());
        out.extend_from_slice(&img.height().to_le_bytes());
        out.extend_from_slice(img.as_raw());
        Ok(Response::new(out))
    })
    .await
}

fn save(img: &RgbaImage, path: &Path) -> Result<(), String> {
    let format = match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("webp") => ImageFormat::WebP, // lossless
        _ => ImageFormat::Png,
    };
    img.save_with_format(path, format).map_err(|e| format!("Could not save {}: {e}", path.display()))
}

/// Saves the full-size cut-out. The format follows the extension (.png or .webp).
#[tauri::command]
pub async fn export_image(state: AppStateRef<'_>, id: u32, settings: Settings, path: String) -> Result<(), String> {
    let item = state.item(id)?;
    blocking(move || save(&render(&item.full, &settings, 1.0), Path::new(&path))).await
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct BatchProgress {
    done: usize,
    total: usize,
    current: String,
    failed: Vec<String>,
    finished: bool,
    cancelled: bool,
    output: String,
}

/// Images directly inside `dir` (not in subfolders), sorted by name.
pub fn images_in(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("Could not read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        })
        .collect();
    files.sort();
    Ok(files)
}

/// Removes the background of every image in `input`, saving to `output` as `format` ("png" or "webp").
/// Returns the number of images; progress arrives as `batch-progress` events.
#[tauri::command]
pub fn process_folder(
    app: AppHandle,
    state: AppStateRef<'_>,
    input: String,
    output: String,
    settings: Settings,
    format: String,
) -> Result<usize, String> {
    if state.batch_running.swap(true, Ordering::SeqCst) {
        return Err("A folder is already being processed.".into());
    }
    let files = match images_in(Path::new(&input)) {
        Ok(f) => f,
        Err(e) => {
            state.batch_running.store(false, Ordering::SeqCst);
            return Err(e);
        }
    };
    let total = files.len();
    let (engine, cancel, running) = (Arc::clone(&state.engine), Arc::clone(&state.cancel), Arc::clone(&state.batch_running));
    cancel.store(false, Ordering::SeqCst);
    let ext = if format == "webp" { "webp" } else { "png" };
    std::thread::spawn(move || {
        let out_dir = PathBuf::from(&output);
        let mut p = BatchProgress { done: 0, total, current: String::new(), failed: vec![], finished: false, cancelled: false, output };
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            p.failed.push(format!("{}: {e}", out_dir.display()));
            finish(&app, &mut p, &running);
            return;
        }
        for file in &files {
            if cancel.load(Ordering::SeqCst) {
                p.cancelled = true;
                break;
            }
            let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
            p.current = name.clone();
            let _ = app.emit("batch-progress", &p);
            let result = imaging::load(file).and_then(|img| {
                let rgb = imaging::flatten_on_white(&img);
                let cut = Cutout::new(&predict(&engine, &rgb)?, rgb);
                let stem = file.file_stem().unwrap_or_default().to_string_lossy();
                save(&render(&cut, &settings, 1.0), &out_dir.join(format!("{stem}.{ext}")))
            });
            if let Err(e) = result {
                p.failed.push(format!("{name}: {e}"));
            }
            p.done += 1;
        }
        finish(&app, &mut p, &running);
    });
    Ok(total)
}

fn finish(app: &AppHandle, p: &mut BatchProgress, running: &AtomicBool) {
    p.finished = true;
    p.current.clear();
    let _ = app.emit("batch-progress", &*p);
    running.store(false, Ordering::SeqCst);
}

#[tauri::command]
pub fn cancel_batch(state: AppStateRef<'_>) {
    state.cancel.store(true, Ordering::SeqCst);
}

/// How many images `process_folder` would pick up.
#[tauri::command]
pub fn count_images(dir: String) -> Result<usize, String> {
    Ok(images_in(Path::new(&dir))?.len())
}

/// Whether a dropped path is a folder (offered for batch processing) rather than an image.
#[tauri::command]
pub fn is_folder(path: String) -> bool {
    Path::new(&path).is_dir()
}
