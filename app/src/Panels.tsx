import { useEffect, useRef } from "react";
import type { Settings } from "./api";
import type { Backdrop, Mode, Tool } from "./Stage";

type SliderProps = {
  label: string;
  hint: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  scale?: number;
  onChange: (v: number) => void;
};

function Slider({ label, hint, value, min, max, step, unit, scale = 1, onChange }: SliderProps) {
  return (
    <label className="control">
      <span className="control-head">
        <span>{label}</span>
        <output>
          {Math.round(value * scale * 10) / 10}
          {unit}
        </output>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        onDoubleClick={() => onChange(min)}
      />
      <span className="hint">{hint}</span>
    </label>
  );
}

type AdjustProps = {
  settings: Settings;
  onChange: (s: Settings) => void;
  onReset: () => void;
  mode: Mode;
  onMode: (m: Mode) => void;
  tool: Tool;
  onTool: (t: Tool) => void;
  brush: number;
  onBrush: (b: number) => void;
  strokeCount: number;
  onUndo: () => void;
  onClearStrokes: () => void;
  backdrop: Backdrop;
  onBackdrop: (b: Backdrop) => void;
  customColor: string;
  onCustomColor: (c: string) => void;
  format: string;
  onFormat: (f: string) => void;
  onSave: () => void;
  canSave: boolean;
  onReport: () => void;
};

const MODES: { id: Mode; label: string }[] = [
  { id: "result", label: "Result" },
  { id: "compare", label: "Compare" },
  { id: "original", label: "Original" },
];

const TOOLS: { id: Tool; label: string }[] = [
  { id: "off", label: "Off" },
  { id: "keep", label: "Keep" },
  { id: "remove", label: "Remove" },
];

const BACKDROPS: { id: Backdrop; label: string }[] = [
  { id: "checker", label: "Transparent" },
  { id: "white", label: "White" },
  { id: "black", label: "Black" },
];

const FORMATS = [
  { id: "png", label: "PNG", title: "Pixels with transparency" },
  { id: "webp", label: "WebP", title: "Lossless WebP: smaller than PNG" },
  { id: "svg", label: "SVG", title: "Vector shapes: sharp at any size" },
];

const SVG_COLORS = [0, 16, 8, 4, 2];

/** The right-hand panel: how to look at the result, how to adjust it, and saving it. */
export function AdjustPanel(p: AdjustProps) {
  const set = (patch: Partial<Settings>) => p.onChange({ ...p.settings, ...patch });
  const s = p.settings;
  return (
    <aside className="panel adjust">
      <section>
        <h2>View</h2>
        <div className="segmented" role="radiogroup" aria-label="View">
          {MODES.map((m) => (
            <button key={m.id} role="radio" aria-checked={p.mode === m.id} onClick={() => p.onMode(m.id)}>
              {m.label}
            </button>
          ))}
        </div>
        <div className="proof-strip" role="radiogroup" aria-label="Background">
          {BACKDROPS.map((b) => (
            <button
              key={b.id}
              role="radio"
              aria-checked={p.backdrop === b.id}
              className={`swatch ${b.id}`}
              title={b.label}
              aria-label={b.label}
              onClick={() => p.onBackdrop(b.id)}
            />
          ))}
          <label
            className={`swatch custom ${p.backdrop === "custom" ? "on" : ""}`}
            title="Your colour"
            style={{ background: p.customColor }}
          >
            <input
              type="color"
              value={p.customColor}
              aria-label="Your background colour"
              onChange={(e) => {
                p.onCustomColor(e.target.value);
                p.onBackdrop("custom");
              }}
              onClick={() => p.onBackdrop("custom")}
            />
          </label>
        </div>
      </section>

      <section>
        <div className="section-head">
          <h2>Adjust</h2>
          <button className="link" onClick={p.onReset}>
            Reset
          </button>
        </div>
        <label className="toggle">
          <input type="checkbox" checked={s.cleanEdges} onChange={(e) => set({ cleanEdges: e.target.checked })} />
          <span>
            Clean edge colours
            <span className="hint">Removes the old background's tint from anti-aliased edges.</span>
          </span>
        </label>
        <Slider
          label="Remove faint pixels"
          hint="Drops haze, soft shadows and glows."
          value={s.removeFaint}
          min={0}
          max={0.5}
          step={0.01}
          unit="%"
          scale={100}
          onChange={(v) => set({ removeFaint: v })}
        />
        <Slider
          label="Solidify"
          hint="Makes see-through parts of the logo fully opaque."
          value={s.solidify}
          min={0}
          max={0.5}
          step={0.01}
          unit="%"
          scale={100}
          onChange={(v) => set({ solidify: v })}
        />
        <Slider
          label="Feather"
          hint="Softens the outline."
          value={s.feather}
          min={0}
          max={6}
          step={0.25}
          unit=" px"
          onChange={(v) => set({ feather: v })}
        />
        <label className="toggle">
          <input type="checkbox" checked={s.trim} onChange={(e) => set({ trim: e.target.checked })} />
          <span>
            Trim to logo
            <span className="hint">Crops away the empty canvas around it.</span>
          </span>
        </label>
        {s.trim && (
          <Slider
            label="Margin"
            hint="Transparent space kept around the logo."
            value={s.padding}
            min={0}
            max={200}
            step={2}
            unit=" px"
            onChange={(v) => set({ padding: v })}
          />
        )}
      </section>

      <section>
        <div className="section-head">
          <h2>Touch up</h2>
          {p.strokeCount > 0 && (
            <span className="head-actions">
              <button className="link" onClick={p.onUndo} title="Ctrl+Z">
                Undo
              </button>
              <button className="link" onClick={p.onClearStrokes}>
                Clear
              </button>
            </span>
          )}
        </div>
        <div className="segmented" role="radiogroup" aria-label="Touch-up brush">
          {TOOLS.map((t) => (
            <button key={t.id} role="radio" aria-checked={p.tool === t.id} onClick={() => p.onTool(t.id)}>
              {t.label}
            </button>
          ))}
        </div>
        {p.tool !== "off" && (
          <Slider
            label="Brush size"
            hint="Paint over what the model got wrong. Esc puts the brush away."
            value={p.brush}
            min={2}
            max={80}
            step={1}
            unit=" px"
            onChange={p.onBrush}
          />
        )}
        {p.tool === "off" && <span className="hint">Paint the logo back in, or erase leftovers.</span>}
        <button className="link report-link" onClick={p.onReport} disabled={!p.canSave}>
          Report a bad result…
        </button>
      </section>

      <section className="save">
        <h2>Save</h2>
        <div className="segmented" role="radiogroup" aria-label="File format">
          {FORMATS.map((f) => (
            <button key={f.id} role="radio" aria-checked={p.format === f.id} onClick={() => p.onFormat(f.id)} title={f.title}>
              {f.label}
            </button>
          ))}
        </div>
        {p.format === "svg" && (
          <label className="control">
            <span className="control-head">
              <span>Colours</span>
            </span>
            <select value={s.svgColors} onChange={(e) => set({ svgColors: Number(e.target.value) })}>
              {SVG_COLORS.map((n) => (
                <option key={n} value={n}>
                  {n === 0 ? "All colours" : `At most ${n}`}
                </option>
              ))}
            </select>
            <span className="hint">
              The logo is traced into shapes. Soft edges become sharp, and see-through parts become solid.
            </span>
          </label>
        )}
        <button className="primary" onClick={p.onSave} disabled={!p.canSave}>
          Save cut-out…
        </button>
      </section>
    </aside>
  );
}

/** A modal built on <dialog>: Esc and focus handling come from the browser. */
export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: React.ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (d && !d.open) d.showModal();
  }, []);
  return (
    <dialog ref={ref} className="modal" onClose={onClose} aria-label={title}>
      <header>
        <h2>{title}</h2>
        <button className="icon" onClick={onClose} aria-label="Close">
          ×
        </button>
      </header>
      {children}
    </dialog>
  );
}
