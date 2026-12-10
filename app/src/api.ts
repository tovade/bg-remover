/** Typed wrappers around the Rust commands in src-tauri/src/commands.rs. */
import { invoke } from "@tauri-apps/api/core";

/** Mirrors `Settings` in postprocess.rs. */
export type Settings = {
  cleanEdges: boolean;
  removeFaint: number;
  solidify: number;
  feather: number;
  trim: boolean;
  padding: number;
  /** SVG export: the most colours to keep (0 = all). */
  svgColors: number;
};

export const DEFAULT_SETTINGS: Settings = {
  cleanEdges: true,
  removeFaint: 0,
  solidify: 0,
  feather: 0,
  trim: false,
  padding: 0,
  svgColors: 0,
};

/** Mirrors `Stroke` in touchup.rs: a touch-up brush stroke in full-image pixels. */
export type Stroke = { keep: boolean; radius: number; points: [number, number][] };

/** Mirrors `Processor` in inference.rs. */
export type Processor =
  | { kind: "auto" }
  | { kind: "gpu"; luid: string; name: string }
  | { kind: "cpu" };

export type EngineStatus = {
  ortApiVersion: number;
  directmlAvailable: boolean;
  modelPath: string;
  modelFound: boolean;
  processor: Processor;
  provider: "DirectML" | "Cpu" | null;
  device: string | null;
  modelVersion: string | null;
  precision: string | null;
  note: string | null;
  error: string | null;
  /** "Faster on the graphics card" is on. */
  fast: boolean;
  /** It applies to the processor in use (a graphics card with the fp16 model). */
  fastAvailable: boolean;
};

export type Adapter = { index: number; name: string; luid: string; vramMb: number; software: boolean };

export type ItemInfo = {
  id: number;
  name: string;
  width: number;
  height: number;
  ms: number;
  /** The model kept almost nothing: likely a wrong result. */
  nearlyEmpty: boolean;
};

export type BatchProgress = {
  done: number;
  total: number;
  current: string;
  failed: string[];
  /** Saved, but the model kept almost nothing. */
  nearlyEmpty: string[];
  finished: boolean;
  cancelled: boolean;
  output: string;
};

export type View = "result" | "original";

export const engineStatus = () => invoke<EngineStatus>("engine_status");
export const listProcessors = () => invoke<Adapter[]>("list_processors");
export const setProcessor = (processor: Processor) => invoke<EngineStatus>("set_processor", { processor });
export const setFast = (on: boolean) => invoke<EngineStatus>("set_fast", { on });

/** Why a result is bad (the report's `reason`). */
export const REPORT_REASONS = [
  { id: "background_left", label: "Background left behind" },
  { id: "logo_removed", label: "Parts of the logo removed" },
  { id: "holes_filled", label: "Holes filled in", detail: "Gaps inside letters or shapes kept opaque." },
  { id: "edges", label: "Rough or tinted edges" },
  { id: "other", label: "Something else" },
] as const;

export type ReportsInfo = { dir: string; count: number; saved: string | null; updated: boolean };

/** Saves the image, the model's result and the touch-ups as a bad-result report, on this computer. */
export const reportResult = (id: number, settings: Settings, reason: string | null, note: string) =>
  invoke<ReportsInfo>("report_result", { id, settings, reason, note });
export const reportsInfo = () => invoke<ReportsInfo>("reports_info");

export const addImage = (path: string) => invoke<ItemInfo>("add_image", { path });
export const addImageBytes = (bytes: Uint8Array, name: string) =>
  invoke<ItemInfo>("add_image_bytes", bytes, { headers: { "x-name": name } });
export const setEdits = (id: number, strokes: Stroke[]) => invoke<void>("set_edits", { id, strokes });
export const removeImage = (id: number) => invoke<void>("remove_image", { id });

/** The preview as ImageData (the command sends width, height, then RGBA bytes). */
export async function renderPreview(id: number, settings: Settings, view: View): Promise<ImageData> {
  const buf = await invoke<ArrayBuffer>("render_preview", { id, settings, view });
  const head = new DataView(buf, 0, 8);
  const w = head.getUint32(0, true);
  const h = head.getUint32(4, true);
  return new ImageData(new Uint8ClampedArray(buf, 8, w * h * 4), w, h);
}

/** The preview traced to SVG, drawn back into pixels: what an SVG export will look like. */
export async function tracePreview(id: number, settings: Settings): Promise<ImageData> {
  const svg = await invoke<string>("trace_preview", { id, settings });
  const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(img, 0, 0);
    return ctx.getImageData(0, 0, c.width, c.height);
  } finally {
    URL.revokeObjectURL(url);
  }
}

export const exportImage = (id: number, settings: Settings, path: string) =>
  invoke<void>("export_image", { id, settings, path });

export const processFolder = (input: string, output: string, settings: Settings, format: string) =>
  invoke<number>("process_folder", { input, output, settings, format });
export const cancelBatch = () => invoke<void>("cancel_batch");
export const countImages = (dir: string) => invoke<number>("count_images", { dir });
export const isFolder = (path: string) => invoke<boolean>("is_folder", { path });

/** Last-used choices, kept between sessions. */
export function loadSaved<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    const value = JSON.parse(raw);
    // Objects: fill in fields added since the value was saved.
    return typeof fallback === "object" && fallback !== null ? { ...fallback, ...value } : value;
  } catch {
    return fallback;
  }
}

export function save(key: string, value: unknown) {
  localStorage.setItem(key, JSON.stringify(value));
}
