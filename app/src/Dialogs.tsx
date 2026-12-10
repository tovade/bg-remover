import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { listen } from "@tauri-apps/api/event";
import {
  cancelBatch,
  countImages,
  listProcessors,
  processFolder,
  REPORT_REASONS,
  reportsInfo,
  type ReportsInfo,
  type Adapter,
  type BatchProgress,
  type EngineStatus,
  type Processor,
  type Settings,
} from "./api";
import { Modal } from "./Panels";

function sameProcessor(a: Processor, b: Processor) {
  return a.kind === b.kind && (a.kind !== "gpu" || (b.kind === "gpu" && a.luid === b.luid));
}

function vram(mb: number) {
  return mb >= 1024 ? `${(mb / 1024).toFixed(0)} GB` : `${mb} MB`;
}

type SettingsProps = {
  status: EngineStatus | null;
  processor: Processor;
  switching: boolean;
  onProcessor: (p: Processor) => void;
  fast: boolean;
  onFast: (on: boolean) => void;
  keepTouchups: boolean;
  onKeepTouchups: (on: boolean) => void;
  onClose: () => void;
};

/** Settings → which processor runs the model. */
export function SettingsDialog(props: SettingsProps) {
  const { status, processor, switching, onProcessor, fast, onFast, onClose } = props;
  const [adapters, setAdapters] = useState<Adapter[]>([]);
  const [reports, setReports] = useState<ReportsInfo | null>(null);
  useEffect(() => {
    listProcessors().then(setAdapters).catch(() => setAdapters([]));
    reportsInfo().then(setReports).catch(() => setReports(null));
  }, []);

  const options: { p: Processor; label: string; detail: string }[] = [
    {
      p: { kind: "auto" },
      label: "Automatic",
      detail: "The fastest graphics card, or the processor if it can't be used.",
    },
    ...adapters.map((a) => ({
      p: { kind: "gpu", luid: a.luid, name: a.name } as Processor,
      label: a.name,
      // Built-in graphics report only a small reserved slice; they borrow system memory.
      detail:
        a.vramMb < 1024
          ? "Built-in graphics, shares the computer's memory."
          : `Graphics card, ${vram(a.vramMb)} of video memory.`,
    })),
    {
      p: { kind: "cpu" },
      label: "Processor only (CPU)",
      detail: "Slower, but leaves the graphics card free for games and video.",
    },
  ];

  return (
    <Modal title="Settings" onClose={onClose}>
      <fieldset className="choices" disabled={switching}>
        <legend>Run the model on</legend>
        {options.map((o) => (
          <label key={o.p.kind === "gpu" ? o.p.luid : o.p.kind} className="choice">
            <input
              type="radio"
              name="processor"
              checked={sameProcessor(processor, o.p)}
              onChange={() => onProcessor(o.p)}
            />
            <span>
              {o.label}
              <span className="hint">{o.detail}</span>
            </span>
          </label>
        ))}
      </fieldset>
      <label className="choice">
        <input type="checkbox" checked={fast} onChange={(e) => onFast(e.target.checked)} />
        <span>
          Faster on the graphics card
          <span className="hint">
            {status && !status.fastAvailable && !switching
              ? "Only applies when the model runs on a graphics card."
              : "Up to 8× faster after the first logo of each size. Slightly less accurate on logos whose inner parts have the background's colour."}
          </span>
        </span>
      </label>
      <div className="engine-line" aria-live="polite">
        {switching && "Loading the model…"}
        {!switching && status?.error && <span className="error">{status.error}</span>}
        {!switching && status && !status.error && (
          <>
            Running on <strong>{status.device ?? "—"}</strong>
            {status.note && <span className="note">{status.note}</span>}
          </>
        )}
      </div>
      {status?.modelVersion && (
        <p className="fine">
          Model {status.modelVersion} ({status.precision}), {status.modelPath}
        </p>
      )}
      <fieldset className="choices">
        <legend>Bad results</legend>
        <label className="choice">
          <input
            type="checkbox"
            checked={props.keepTouchups}
            onChange={(e) => props.onKeepTouchups(e.target.checked)}
          />
          <span>
            Keep my touch-ups for training
            <span className="hint">
              When you save a touched-up image, the image and your fix are kept on this computer to train the next
              model. Nothing is sent anywhere.
            </span>
          </span>
        </label>
      </fieldset>
      {reports && (
        <p className="fine">
          {reports.count === 1 ? "1 report" : `${reports.count} reports`} on this computer.{" "}
          <button className="link" onClick={() => revealItemInDir(reports.dir)}>
            Show folder
          </button>
        </p>
      )}
    </Modal>
  );
}

type ReportProps = {
  name: string;
  strokeCount: number;
  onReport: (reason: string | null, note: string) => Promise<void>;
  onClose: () => void;
};

/** Report a bad result: kept on this computer, to train and test the next model. */
export function ReportDialog({ name, strokeCount, onReport, onClose }: ReportProps) {
  const [reason, setReason] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      await onReport(reason, note);
    } catch (e) {
      setError(String(e));
      setBusy(false);
    }
  };

  return (
    <Modal title="Report a bad result" onClose={onClose}>
      <p className="fine">
        Saves {name}, the model's result and your touch-ups on this computer, to train and test the next model.
        Nothing is sent anywhere.
      </p>
      <fieldset className="choices" disabled={busy}>
        <legend>What went wrong?</legend>
        {REPORT_REASONS.map((r) => (
          <label key={r.id} className="choice">
            <input type="radio" name="reason" checked={reason === r.id} onChange={() => setReason(r.id)} />
            <span>
              {r.label}
              {"detail" in r && <span className="hint">{r.detail}</span>}
            </span>
          </label>
        ))}
      </fieldset>
      <label className="control">
        <span className="control-head">
          <span>Note (optional)</span>
        </span>
        <textarea rows={2} value={note} onChange={(e) => setNote(e.target.value)} disabled={busy} />
      </label>
      <p className={strokeCount > 0 ? "fine" : "fine tip"}>
        {strokeCount > 0
          ? `Includes your ${strokeCount === 1 ? "touch-up stroke" : `${strokeCount} touch-up strokes`}: they show the model what it should have done.`
          : "Tip: paint the fix with Keep or Remove first. Then the report shows the model what it should have done, and can be used for training, not just testing."}
      </p>
      {error && <p className="error">{error}</p>}
      <footer>
        <button onClick={onClose} disabled={busy}>
          Cancel
        </button>
        <button className="primary" onClick={submit} disabled={busy}>
          Save report
        </button>
      </footer>
    </Modal>
  );
}

type BatchProps = {
  initialInput: string | null;
  settings: Settings;
  format: string;
  onClose: () => void;
};

function joinPath(dir: string, name: string) {
  return dir.replace(/[\\/]+$/, "") + "\\" + name;
}

/** Process a whole folder with the current adjustments, saving next to the originals. */
export function BatchDialog({ initialInput, settings, format, onClose }: BatchProps) {
  const [input, setInput] = useState<string | null>(initialInput);
  const [output, setOutput] = useState<string | null>(initialInput ? joinPath(initialInput, "transparent") : null);
  const [count, setCount] = useState<number | null>(null);
  const [progress, setProgress] = useState<BatchProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const running = progress !== null && !progress.finished;

  useEffect(() => {
    setCount(null);
    if (input) countImages(input).then(setCount).catch((e) => setError(String(e)));
  }, [input]);

  useEffect(() => {
    const un = listen<BatchProgress>("batch-progress", (e) => setProgress(e.payload));
    return () => {
      un.then((f) => f());
    };
  }, []);

  const pickInput = async () => {
    const dir = await open({ directory: true, title: "Folder with logos" });
    if (typeof dir === "string") {
      setInput(dir);
      setOutput(joinPath(dir, "transparent"));
      setProgress(null);
    }
  };
  const pickOutput = async () => {
    const dir = await open({ directory: true, title: "Save the cut-outs in" });
    if (typeof dir === "string") setOutput(dir);
  };
  const start = async () => {
    if (!input || !output) return;
    setError(null);
    try {
      const total = await processFolder(input, output, settings, format);
      setProgress({ done: 0, total, current: "", failed: [], nearlyEmpty: [], finished: total === 0, cancelled: false, output });
    } catch (e) {
      setError(String(e));
    }
  };
  const close = () => {
    if (running) cancelBatch();
    onClose();
  };

  const pct = progress && progress.total ? (progress.done / progress.total) * 100 : 0;

  return (
    <Modal title="Process a folder" onClose={close}>
      <div className="batch-paths">
        <span className="hint">From</span>
        <span className="path">{input ?? "No folder chosen"}</span>
        <button onClick={pickInput} disabled={running}>
          {input ? "Change…" : "Choose…"}
        </button>
        <span className="hint">To</span>
        <span className="path">{output ?? "—"}</span>
        <button onClick={pickOutput} disabled={running || !input}>
          Change…
        </button>
      </div>
      <p className="fine">
        {count === null
          ? "Images directly in the folder are processed; subfolders are skipped."
          : `${count} image${count === 1 ? "" : "s"} found. They are saved as ${format.toUpperCase()} with the current adjustments. Files with the same name are replaced.`}
      </p>

      {progress && (
        <div className="progress" aria-live="polite">
          <div className="bar">
            <span style={{ width: `${pct}%` }} />
          </div>
          <p>
            {progress.finished
              ? progress.cancelled
                ? `Stopped after ${progress.done} of ${progress.total}.`
                : `Done: ${progress.done - progress.failed.length} of ${progress.total} saved.`
              : `${progress.done} of ${progress.total}: ${progress.current}`}
          </p>
          {progress.nearlyEmpty.length > 0 && (
            <details>
              <summary>
                {progress.nearlyEmpty.length === 1
                  ? "1 came out almost empty"
                  : `${progress.nearlyEmpty.length} came out almost empty`}
                : check {progress.nearlyEmpty.length === 1 ? "it" : "them"}
              </summary>
              <ul>
                {progress.nearlyEmpty.map((f) => (
                  <li key={f}>{f}</li>
                ))}
              </ul>
            </details>
          )}
          {progress.failed.length > 0 && (
            <details>
              <summary>{progress.failed.length} could not be processed</summary>
              <ul>
                {progress.failed.map((f) => (
                  <li key={f}>{f}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
      {error && <p className="error">{error}</p>}

      <footer>
        {running ? (
          <button onClick={() => cancelBatch()}>Stop</button>
        ) : progress?.finished ? (
          <>
            <button onClick={() => revealItemInDir(progress.output)}>Show in folder</button>
            <button className="primary" onClick={close}>
              Done
            </button>
          </>
        ) : (
          <button className="primary" onClick={start} disabled={!input || !output || !count}>
            Process {count ?? ""} image{count === 1 ? "" : "s"}
          </button>
        )}
      </footer>
    </Modal>
  );
}
