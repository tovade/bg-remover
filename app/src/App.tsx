import { useCallback, useEffect, useRef, useState } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open, save as saveDialog } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import {
  addImage,
  addImageBytes,
  DEFAULT_SETTINGS,
  exportImage,
  isFolder,
  loadSaved,
  removeImage,
  renderPreview,
  reportResult,
  save,
  setEdits,
  tracePreview,
  setFast,
  setProcessor,
  type EngineStatus,
  type ItemInfo,
  type Processor,
  type Settings,
  type Stroke,
} from "./api";
import { Stage, type Backdrop, type Mode, type Tool } from "./Stage";
import { AdjustPanel } from "./Panels";
import { BatchDialog, ReportDialog, SettingsDialog } from "./Dialogs";
import "./App.css";

const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "bmp", "gif"];

/** An image in the list: being processed, failed, or ready (with its info from Rust). */
type Entry = {
  key: number;
  name: string;
  info?: ItemInfo;
  error?: string;
  thumb?: string;
  strokes?: Stroke[];
  /** How many strokes it had when last reported (so the same fix isn't offered twice). */
  reported?: number;
};

type Notice = { text: string; kind: "info" | "error"; reveal?: string; action?: { label: string; run: () => void } };

let nextKey = 1;

function thumbnail(data: ImageData): string {
  const c = document.createElement("canvas");
  c.width = data.width;
  c.height = data.height;
  c.getContext("2d")!.putImageData(data, 0, 0);
  const s = Math.min(1, 112 / Math.max(data.width, data.height));
  const t = document.createElement("canvas");
  t.width = Math.max(1, Math.round(data.width * s));
  t.height = Math.max(1, Math.round(data.height * s));
  t.getContext("2d")!.drawImage(c, 0, 0, t.width, t.height);
  return t.toDataURL();
}

function stem(name: string) {
  return name.replace(/\.[^.]+$/, "");
}

export default function App() {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [settings, setSettings] = useState<Settings>(() => loadSaved("settings", DEFAULT_SETTINGS));
  const [mode, setMode] = useState<Mode>(() => loadSaved<Mode>("mode", "result"));
  const [backdrop, setBackdrop] = useState<Backdrop>(() => loadSaved<Backdrop>("backdrop", "checker"));
  const [customColor, setCustomColor] = useState(() => loadSaved("customColor", "#0098d8"));
  const [format, setFormat] = useState(() => loadSaved("format", "png"));
  const [processor, setProcessorState] = useState<Processor>(() =>
    loadSaved<Processor>("processor", { kind: "auto" }),
  );
  const [fast, setFastState] = useState(() => loadSaved("fast", false));
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [switching, setSwitching] = useState(true);
  const [result, setResult] = useState<ImageData | null>(null);
  const [tool, setTool] = useState<Tool>("off");
  const [brush, setBrush] = useState(() => loadSaved("brush", 16));
  const [original, setOriginal] = useState<ImageData | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [dialog, setDialog] = useState<
    null | { kind: "settings" } | { kind: "report" } | { kind: "batch"; input: string | null }
  >(null);
  const [keepTouchups, setKeepTouchups] = useState(() => loadSaved("keepTouchups", false));
  const [dropping, setDropping] = useState(false);

  useEffect(() => save("settings", settings), [settings]);
  useEffect(() => save("mode", mode), [mode]);
  useEffect(() => save("backdrop", backdrop), [backdrop]);
  useEffect(() => save("customColor", customColor), [customColor]);
  useEffect(() => save("format", format), [format]);
  useEffect(() => save("brush", brush), [brush]);
  useEffect(() => save("keepTouchups", keepTouchups), [keepTouchups]);

  // Load the model on the saved processor at start-up.
  useEffect(() => {
    setFast(fast)
      .then(() => setProcessor(processor))
      .then(setStatus)
      .catch((e) => setNotice({ text: String(e), kind: "error" }))
      .finally(() => setSwitching(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const chooseProcessor = async (p: Processor) => {
    setProcessorState(p);
    save("processor", p);
    setSwitching(true);
    try {
      setStatus(await setProcessor(p));
    } catch (e) {
      setNotice({ text: String(e), kind: "error" });
    } finally {
      setSwitching(false);
    }
  };

  const chooseFast = async (on: boolean) => {
    setFastState(on);
    save("fast", on);
    try {
      setStatus(await setFast(on));
    } catch (e) {
      setNotice({ text: String(e), kind: "error" });
    }
  };

  const current = entries.find((e) => e.key === selected);
  const currentId = current?.info?.id;
  const strokes = current?.strokes;

  // Touch-up: the strokes live here (for undo) and are sent to Rust, which paints them into the result.
  const updateStrokes = useCallback(
    async (next: Stroke[]) => {
      if (!current?.info) return;
      try {
        await setEdits(current.info.id, next);
        setEntries((es) => es.map((e) => (e.key === current.key ? { ...e, strokes: next } : e)));
      } catch (err) {
        setNotice({ text: String(err), kind: "error" });
      }
    },
    [current],
  );
  const addStroke = (s: Stroke) => updateStrokes([...(strokes ?? []), s]);
  const undoStroke = useCallback(() => {
    if (strokes?.length) updateStrokes(strokes.slice(0, -1));
  }, [strokes, updateStrokes]);

  // Images are processed one at a time, in the order they were added.
  const queue = useRef<Promise<void>>(Promise.resolve());
  // `show`: select it now (the first image of each open, drop or paste), so new logos come into view.
  const enqueue = useCallback((name: string, run: () => Promise<ItemInfo>, show: boolean) => {
    const key = nextKey++;
    setEntries((es) => [...es, { key, name }]);
    setSelected((s) => (show ? key : (s ?? key)));
    queue.current = queue.current.then(async () => {
      try {
        const info = await run();
        setEntries((es) => es.map((e) => (e.key === key ? { ...e, info } : e)));
        if (info.nearlyEmpty) {
          setNotice({
            text: `Almost nothing of ${name} was kept. If the logo is there, paint it back with Keep.`,
            kind: "info",
            action: {
              label: "Report a bad result",
              run: () => {
                setSelected(key);
                setDialog({ kind: "report" });
              },
            },
          });
        }
      } catch (err) {
        setEntries((es) => es.map((e) => (e.key === key ? { ...e, error: String(err) } : e)));
      }
    });
  }, []);

  const addPaths = useCallback(
    async (paths: string[]) => {
      let first = true;
      for (const path of paths) {
        if (await isFolder(path)) {
          setDialog({ kind: "batch", input: path });
          continue;
        }
        const name = path.split(/[\\/]/).pop() ?? path;
        enqueue(name, () => addImage(path), first);
        first = false;
      }
    },
    [enqueue],
  );

  const openFiles = useCallback(async () => {
    const picked = await open({
      multiple: true,
      title: "Open logos",
      filters: [{ name: "Images", extensions: IMAGE_EXTENSIONS }],
    });
    if (picked) addPaths(Array.isArray(picked) ? picked : [picked]);
  }, [addPaths]);

  // Drag and drop from Explorer (files, or a folder for batch processing).
  useEffect(() => {
    const un = getCurrentWebview().onDragDropEvent((e) => {
      if (e.payload.type === "enter" || e.payload.type === "over") setDropping(true);
      else if (e.payload.type === "leave") setDropping(false);
      else if (e.payload.type === "drop") {
        setDropping(false);
        addPaths(e.payload.paths);
      }
    });
    return () => {
      un.then((f) => f());
    };
  }, [addPaths]);

  // Paste an image (Ctrl+V), e.g. a screenshot or a logo copied from a browser.
  const pastedCount = useRef(0);
  useEffect(() => {
    const onPaste = async (e: ClipboardEvent) => {
      let first = true;
      for (const item of Array.from(e.clipboardData?.items ?? [])) {
        const file = item.kind === "file" ? item.getAsFile() : null;
        if (file && file.type.startsWith("image/")) {
          const bytes = new Uint8Array(await file.arrayBuffer());
          const name = `Pasted image ${++pastedCount.current}`;
          enqueue(name, () => addImageBytes(bytes, name), first);
          first = false;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [enqueue]);

  // Re-render the preview when the image or the adjustments change. While one render runs, later
  // changes collapse into one follow-up render, so dragging a slider never piles up work.
  const pending = useRef<{ id: number; settings: Settings; vector: boolean } | null>(null);
  const busy = useRef(false);
  const pump = useCallback(async () => {
    if (busy.current || !pending.current) return;
    busy.current = true;
    const job = pending.current;
    pending.current = null;
    try {
      // With SVG chosen, the preview shows the traced shapes, so what you see is what you save.
      const data = job.vector ? await tracePreview(job.id, job.settings) : await renderPreview(job.id, job.settings, "result");
      setResult(data);
      setEntries((es) => es.map((e) => (e.info?.id === job.id && !e.thumb ? { ...e, thumb: thumbnail(data) } : e)));
    } catch (err) {
      setNotice({ text: String(err), kind: "error" });
    } finally {
      busy.current = false;
      if (pending.current) pump();
    }
  }, []);

  useEffect(() => {
    if (currentId === undefined) return;
    // While touching up, show the whole canvas (no trim) so strokes land where they are painted.
    const s = tool === "off" ? settings : { ...settings, trim: false };
    pending.current = { id: currentId, settings: s, vector: format === "svg" };
    pump();
  }, [currentId, settings, format, tool, strokes, pump]);

  useEffect(() => {
    setResult(null);
    setOriginal(null);
    if (currentId !== undefined) {
      renderPreview(currentId, DEFAULT_SETTINGS, "original")
        .then(setOriginal)
        .catch(() => {});
    }
  }, [currentId]);

  const remove = useCallback(
    (key: number) => {
      const e = entries.find((x) => x.key === key);
      if (e?.info) removeImage(e.info.id);
      const rest = entries.filter((x) => x.key !== key);
      setEntries(rest);
      if (selected === key) {
        const i = entries.findIndex((x) => x.key === key);
        setSelected(rest[Math.min(i, rest.length - 1)]?.key ?? null);
      }
    },
    [entries, selected],
  );

  // Bad-result reports: kept on this computer for training the next model (ml/scripts/import_reports.py).
  const report = useCallback(
    async (reason: string | null, note: string): Promise<string | null> => {
      if (!current?.info) return null;
      const r = await reportResult(current.info.id, settings, reason, note);
      const n = current.strokes?.length ?? 0;
      setEntries((es) => es.map((e) => (e.key === current.key ? { ...e, reported: n } : e)));
      return `${r.updated ? "Report updated" : "Report saved"}, ${r.count} on this computer`;
    },
    [current, settings],
  );

  const saveCurrent = useCallback(async () => {
    if (!current?.info) return;
    const ext = format === "webp" || format === "svg" ? format : "png";
    const path = await saveDialog({
      title: "Save cut-out",
      defaultPath: `${stem(current.name)}-transparent.${ext}`,
      filters: [{ name: ext.toUpperCase(), extensions: [ext] }],
    });
    if (!path) return;
    try {
      await exportImage(current.info.id, settings, path);
      const saved = `Saved ${path.split(/[\\/]/).pop()}`;
      const n = current.strokes?.length ?? 0;
      if (n === 0 || current.reported === n) {
        setNotice({ text: saved, kind: "info", reveal: path });
      } else if (keepTouchups) {
        await report(null, "");
        setNotice({ text: `${saved}. Touch-ups kept for training.`, kind: "info", reveal: path });
      } else {
        const keep = () =>
          report(null, "")
            .then((text) => text && setNotice({ text, kind: "info" }))
            .catch((e) => setNotice({ text: String(e), kind: "error" }));
        setNotice({ text: saved, kind: "info", reveal: path, action: { label: "Keep the fix for training", run: keep } });
      }
    } catch (e) {
      setNotice({ text: String(e), kind: "error" });
    }
  }, [current, format, settings, keepTouchups, report]);

  // Keyboard: Ctrl+O open, Ctrl+S save, Delete closes the selected image, ↑/↓ move through the list.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (dialog || (e.target as HTMLElement).closest("input, textarea")) return;
      if (e.ctrlKey && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undoStroke();
      } else if (e.key === "Escape" && tool !== "off") {
        setTool("off");
      } else if (e.ctrlKey && e.key.toLowerCase() === "o") {
        e.preventDefault();
        openFiles();
      } else if (e.ctrlKey && e.key.toLowerCase() === "s") {
        e.preventDefault();
        saveCurrent();
      } else if (e.key === "Delete" && selected !== null) {
        remove(selected);
      } else if ((e.key === "ArrowDown" || e.key === "ArrowUp") && entries.length) {
        const i = entries.findIndex((x) => x.key === selected);
        const j = Math.min(entries.length - 1, Math.max(0, i + (e.key === "ArrowDown" ? 1 : -1)));
        setSelected(entries[j].key);
        e.preventDefault();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dialog, entries, openFiles, remove, saveCurrent, selected, tool, undoStroke]);

  const statusText = switching
    ? "Loading the model…"
    : status?.error
      ? null
      : status?.device
        ? `Running on ${status.device}`
        : "—";

  return (
    <div className={`app ${dropping ? "dropping" : ""}`}>
      <header className="toolbar">
        <div className="actions">
          <button className="primary" onClick={openFiles}>
            Open logos…
          </button>
          <button onClick={() => setDialog({ kind: "batch", input: null })}>Process a folder…</button>
        </div>
        <h1>Logo Background Remover</h1>
        <button onClick={() => setDialog({ kind: "settings" })}>Settings</button>
      </header>

      <nav className="panel list" aria-label="Open images">
        {entries.length === 0 ? (
          <p className="list-empty">Opened logos appear here.</p>
        ) : (
          <ul>
            {entries.map((e) => (
              <li key={e.key} className={e.key === selected ? "selected" : ""}>
                <button className="entry" onClick={() => setSelected(e.key)} aria-current={e.key === selected}>
                  <span className="thumb">{e.thumb ? <img src={e.thumb} alt="" /> : null}</span>
                  <span className="entry-text">
                    <span className="entry-name">{e.name}</span>
                    <span className={`entry-meta ${e.error ? "error" : ""}`}>
                      {e.error
                        ? "Could not be opened"
                        : e.info
                          ? `${e.info.width} × ${e.info.height}`
                          : "Removing background…"}
                    </span>
                  </span>
                </button>
                <button className="icon remove" onClick={() => remove(e.key)} aria-label={`Close ${e.name}`}>
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}
      </nav>

      <main className="workspace">
        {current?.info ? (
          <Stage
            result={result}
            original={original}
            mode={mode}
            backdrop={backdrop}
            customColor={customColor}
            busy={!result}
            caption={format === "svg" ? "Vector preview" : undefined}
            tool={tool}
            brush={brush}
            imageSize={[current.info.width, current.info.height]}
            onStroke={addStroke}
          />
        ) : current?.error ? (
          <div className="empty">
            <h2>{current.name} could not be opened</h2>
            <p>{current.error}</p>
          </div>
        ) : current ? (
          <div className="empty">
            <div className="spinner" aria-hidden />
            <p>Removing the background from {current.name}…</p>
          </div>
        ) : (
          <div className="empty drop-target">
            <h2>Drop logos here</h2>
            <p>
              Or paste one with Ctrl+V, or{" "}
              <button className="link" onClick={openFiles}>
                open files
              </button>
              . Drop a folder to process all of it.
            </p>
            {status && !status.modelFound && <p className="error">No model found at {status.modelPath}.</p>}
          </div>
        )}
      </main>

      <AdjustPanel
        settings={settings}
        onChange={setSettings}
        onReset={() => setSettings(DEFAULT_SETTINGS)}
        mode={mode}
        onMode={setMode}
        tool={tool}
        onTool={(t) => {
          setTool(t);
          if (t !== "off") setMode("result");
        }}
        brush={brush}
        onBrush={setBrush}
        strokeCount={strokes?.length ?? 0}
        onUndo={undoStroke}
        onClearStrokes={() => updateStrokes([])}
        backdrop={backdrop}
        onBackdrop={setBackdrop}
        customColor={customColor}
        onCustomColor={setCustomColor}
        format={format}
        onFormat={setFormat}
        onSave={saveCurrent}
        canSave={!!current?.info}
        onReport={() => setDialog({ kind: "report" })}
      />

      <footer className="statusbar">
        <span className="cell">{statusText ?? <span className="error">{status?.error}</span>}</span>
        {status?.modelVersion && (
          <span className="cell">
            Model {status.modelVersion}, {status.precision}
          </span>
        )}
        {current?.info && (
          <span className="cell">
            {current.info.width} × {current.info.height} px in {current.info.ms} ms
          </span>
        )}
        {notice && (
          <span className={`cell notice ${notice.kind}`} role="status">
            {notice.text}
            {notice.action && (
              <button className="link" onClick={notice.action.run}>
                {notice.action.label}
              </button>
            )}
            {notice.reveal && (
              <button className="link" onClick={() => revealItemInDir(notice.reveal!)}>
                Show in folder
              </button>
            )}
            <button className="icon" onClick={() => setNotice(null)} aria-label="Dismiss">
              ×
            </button>
          </span>
        )}
      </footer>

      {dialog?.kind === "settings" && (
        <SettingsDialog
          status={status}
          processor={processor}
          switching={switching}
          onProcessor={chooseProcessor}
          fast={fast}
          onFast={chooseFast}
          keepTouchups={keepTouchups}
          onKeepTouchups={setKeepTouchups}
          onClose={() => setDialog(null)}
        />
      )}
      {dialog?.kind === "report" && current?.info && (
        <ReportDialog
          name={current.name}
          strokeCount={strokes?.length ?? 0}
          onReport={async (reason, note) => {
            const text = await report(reason, note);
            if (text) setNotice({ text, kind: "info" });
            setDialog(null);
          }}
          onClose={() => setDialog(null)}
        />
      )}
      {dialog?.kind === "batch" && (
        <BatchDialog
          initialInput={dialog.input}
          settings={settings}
          format={format}
          onClose={() => setDialog(null)}
        />
      )}
    </div>
  );
}
