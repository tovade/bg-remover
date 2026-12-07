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
};

export const DEFAULT_SETTINGS: Settings = {
  cleanEdges: true,
  removeFaint: 0,
  solidify: 0,
  feather: 0,
  trim: false,
  padding: 0,
};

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
};

export type Adapter = { index: number; name: string; luid: string; vramMb: number; software: boolean };

export type ItemInfo = { id: number; name: string; width: number; height: number; ms: number };

export type BatchProgress = {
  done: number;
  total: number;
  current: string;
  failed: string[];
  finished: boolean;
  cancelled: boolean;
  output: string;
};

export type View = "result" | "original";

export const engineStatus = () => invoke<EngineStatus>("engine_status");
export const listProcessors = () => invoke<Adapter[]>("list_processors");
export const setProcessor = (processor: Processor) => invoke<EngineStatus>("set_processor", { processor });

export const addImage = (path: string) => invoke<ItemInfo>("add_image", { path });
export const addImageBytes = (bytes: Uint8Array, name: string) =>
  invoke<ItemInfo>("add_image_bytes", bytes, { headers: { "x-name": name } });
export const removeImage = (id: number) => invoke<void>("remove_image", { id });

/** The preview as ImageData (the command sends width, height, then RGBA bytes). */
export async function renderPreview(id: number, settings: Settings, view: View): Promise<ImageData> {
  const buf = await invoke<ArrayBuffer>("render_preview", { id, settings, view });
  const head = new DataView(buf, 0, 8);
  const w = head.getUint32(0, true);
  const h = head.getUint32(4, true);
  return new ImageData(new Uint8ClampedArray(buf, 8, w * h * 4), w, h);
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
