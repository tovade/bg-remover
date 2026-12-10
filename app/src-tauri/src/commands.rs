//! The commands the UI calls. Heavy work runs on blocking threads, off the async runtime.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use image::RgbaImage;
use serde::Serialize;
use tauri::ipc::{InvokeBody, Request, Response};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::gpu::{self, Adapter};
use crate::imaging;
use crate::inference::{Engine, EngineStatus, Processor};
use crate::export::{cut_out, extension, images_in, save};
use crate::postprocess::{Cutout, Settings, render};
use crate::reports::{self, ModelInfo, Report};
use crate::touchup::Stroke;
use crate::vector;

/// Previews are rendered from a copy at most this big: slider changes stay instant on huge images.
const PREVIEW_SIDE: u32 = 1600;

struct Item {
    /// The file name it was opened from.
    name: String,
    full: Cutout,
    /// A smaller copy for previews, if the image is bigger than `PREVIEW_SIDE`.
    preview: Option<Cutout>,
    /// Touch-up strokes, in full-image pixels.
    edits: Mutex<Vec<Stroke>>,
}

impl Item {
    fn edits(&self) -> Vec<Stroke> {
        self.edits.lock().unwrap().clone()
    }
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

/// "Faster on the graphics card" on or off.
#[tauri::command]
pub async fn set_fast(state: AppStateRef<'_>, on: bool) -> Result<EngineStatus, String> {
    let engine = Arc::clone(&state.engine);
    blocking(move || {
        engine.set_fast(on);
        Ok(engine.status())
    })
    .await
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
    /// The model kept almost nothing: likely a wrong result, the UI says so.
    nearly_empty: bool,
}

fn add(state: &AppState, img: image::DynamicImage, name: String, t0: Instant) -> Result<ItemInfo, String> {
    let full = cut_out(&state.engine, &img)?;
    let preview = full.downscaled(PREVIEW_SIDE);
    let info = ItemInfo {
        id: 0,
        name: name.clone(),
        width: full.width(),
        height: full.height(),
        ms: t0.elapsed().as_millis() as u64,
        nearly_empty: full.nearly_empty(),
    };
    let id = state.next_id.fetch_add(1, Ordering::Relaxed);
    state.items.lock().unwrap().insert(id, Arc::new(Item { name, full, preview, edits: Mutex::new(Vec::new()) }));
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

/// Replaces the image's touch-up strokes (the UI keeps the list, for undo).
#[tauri::command]
pub fn set_edits(state: AppStateRef<'_>, id: u32, strokes: Vec<Stroke>) -> Result<(), String> {
    *state.item(id)?.edits.lock().unwrap() = strokes;
    Ok(())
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
            render(cut, &settings, scale, &item.edits())
        };
        let mut out = Vec::with_capacity(8 + img.as_raw().len());
        out.extend_from_slice(&img.width().to_le_bytes());
        out.extend_from_slice(&img.height().to_le_bytes());
        out.extend_from_slice(img.as_raw());
        Ok(Response::new(out))
    })
    .await
}

/// Saves the full-size cut-out. The format follows the extension (.png, .webp or .svg).
#[tauri::command]
pub async fn export_image(state: AppStateRef<'_>, id: u32, settings: Settings, path: String) -> Result<(), String> {
    let item = state.item(id)?;
    blocking(move || save(&render(&item.full, &settings, 1.0, &item.edits()), Path::new(&path), &settings)).await
}

/// The preview traced to SVG, to show what an SVG export will look like.
#[tauri::command]
pub async fn trace_preview(state: AppStateRef<'_>, id: u32, settings: Settings) -> Result<String, String> {
    let item = state.item(id)?;
    blocking(move || {
        let cut = item.preview.as_ref().unwrap_or(&item.full);
        let scale = cut.width() as f32 / item.full.width() as f32;
        vector::to_svg(&render(cut, &settings, scale, &item.edits()), settings.svg_colors)
    })
    .await
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct BatchProgress {
    done: usize,
    total: usize,
    current: String,
    failed: Vec<String>,
    /// Saved, but the model kept almost nothing: worth a look.
    nearly_empty: Vec<String>,
    finished: bool,
    cancelled: bool,
    output: String,
}

/// Removes the background of every image in `input`, saving to `output` as `format` ("png", "webp" or
/// "svg").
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
    let ext = extension(&format).unwrap_or("png");
    std::thread::spawn(move || {
        let out_dir = PathBuf::from(&output);
        let mut p = BatchProgress { done: 0, total, current: String::new(), failed: vec![], nearly_empty: vec![], finished: false, cancelled: false, output };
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
                let cut = cut_out(&engine, &img)?;
                let stem = file.file_stem().unwrap_or_default().to_string_lossy();
                save(&render(&cut, &settings, 1.0, &[]), &out_dir.join(format!("{stem}.{ext}")), &settings)?;
                Ok(cut.nearly_empty())
            });
            match result {
                Ok(true) => p.nearly_empty.push(name),
                Ok(false) => {}
                Err(e) => p.failed.push(format!("{name}: {e}")),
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

fn reports_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?.join("reports");
    std::fs::create_dir_all(&dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    Ok(dir)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReportsInfo {
    /// Where reports are kept.
    dir: String,
    count: usize,
    /// The report just saved, and whether it replaced an earlier one of the same image.
    saved: Option<String>,
    updated: bool,
}

/// Saves the image, the model's result and the user's corrections as a bad-result report.
#[tauri::command]
pub async fn report_result(
    app: AppHandle,
    state: AppStateRef<'_>,
    id: u32,
    settings: Settings,
    reason: Option<String>,
    note: String,
) -> Result<ReportsInfo, String> {
    let item = state.item(id)?;
    let engine = Arc::clone(&state.engine);
    let root = reports_dir(&app)?;
    blocking(move || {
        let s = engine.status();
        let model = ModelInfo { version: s.model_version, precision: s.precision, device: s.device, fast: s.fast };
        let report = Report { name: &item.name, reason: reason.as_deref(), note: &note, settings: &settings, model: &model };
        let saved = reports::save(&root, &item.full, &item.edits(), &report)?;
        Ok(ReportsInfo {
            dir: root.display().to_string(),
            count: reports::count(&root),
            saved: Some(saved.dir.display().to_string()),
            updated: saved.updated,
        })
    })
    .await
}

/// Where reports are kept, and how many there are.
#[tauri::command]
pub fn reports_info(app: AppHandle) -> Result<ReportsInfo, String> {
    let root = reports_dir(&app)?;
    Ok(ReportsInfo { dir: root.display().to_string(), count: reports::count(&root), saved: None, updated: false })
}

/// Whether a dropped path is a folder (offered for batch processing) rather than an image.
#[tauri::command]
pub fn is_folder(path: String) -> bool {
    Path::new(&path).is_dir()
}
