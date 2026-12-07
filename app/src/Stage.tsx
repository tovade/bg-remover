import { useEffect, useRef, useState } from "react";
import type { Stroke } from "./api";

export type Mode = "result" | "original" | "compare";
export type Backdrop = "checker" | "white" | "black" | "custom";
/** The touch-up brush: off, paint the logo back in, or erase. */
export type Tool = "off" | "keep" | "remove";

const BRUSH_COLOURS = { keep: "rgba(0, 152, 216, 0.55)", remove: "rgba(226, 54, 54, 0.55)" };

type Props = {
  result: ImageData | null;
  original: ImageData | null;
  mode: Mode;
  backdrop: Backdrop;
  customColor: string;
  busy: boolean;
  /** A note on what the result shows, e.g. that it is the traced vector. */
  caption?: string;
  tool: Tool;
  /** Brush radius in screen pixels. */
  brush: number;
  /** The full image's size: strokes are sent in its pixels. */
  imageSize: [number, number];
  onStroke: (s: Stroke) => void;
};

function draw(canvas: HTMLCanvasElement | null, data: ImageData | null) {
  if (!canvas || !data) return;
  canvas.width = data.width;
  canvas.height = data.height;
  canvas.getContext("2d")!.putImageData(data, 0, 0);
}

/** The preview: the cut-out on the chosen backdrop, the original, or both split by a draggable line. */
export function Stage(props: Props) {
  const { result, original, mode, backdrop, customColor, busy, caption, tool, brush, imageSize, onStroke } = props;
  const resultRef = useRef<HTMLCanvasElement>(null);
  const originalRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const [split, setSplit] = useState(50);
  const [actualSize, setActualSize] = useState(false);
  const [room, setRoom] = useState({ w: 0, h: 0 });
  const paintRef = useRef<HTMLCanvasElement>(null);
  const stroke = useRef<[number, number][] | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const painting = tool !== "off" && mode === "result";

  // The stroke being painted, drawn on a layer over the result until it's sent off.
  const drawStroke = (pts: [number, number][], rect: DOMRect) => {
    const c = paintRef.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(rect.width * dpr);
    c.height = Math.round(rect.height * dpr);
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, c.width, c.height);
    if (tool === "off" || !pts.length) return;
    const k = (rect.width / imageSize[0]) * dpr; // image px → canvas px
    ctx.strokeStyle = ctx.fillStyle = BRUSH_COLOURS[tool];
    ctx.lineWidth = brush * 2 * dpr;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(pts[0][0] * k, pts[0][1] * k);
    for (const p of pts.slice(1)) ctx.lineTo(p[0] * k, p[1] * k);
    if (pts.length === 1) ctx.lineTo(pts[0][0] * k + 0.01, pts[0][1] * k);
    ctx.stroke();
  };

  const toImage = (e: React.PointerEvent, rect: DOMRect): [number, number] => [
    ((e.clientX - rect.left) / rect.width) * imageSize[0],
    ((e.clientY - rect.top) / rect.height) * imageSize[1],
  ];

  const paintDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const rect = e.currentTarget.getBoundingClientRect();
    stroke.current = [toImage(e, rect)];
    drawStroke(stroke.current, rect);
  };
  const paintMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    setCursor({ x: e.clientX - rect.left, y: e.clientY - rect.top });
    if (!stroke.current) return;
    stroke.current.push(toImage(e, rect));
    drawStroke(stroke.current, rect);
  };
  const paintUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pts = stroke.current;
    stroke.current = null;
    if (!pts || tool === "off") return;
    const rect = e.currentTarget.getBoundingClientRect();
    onStroke({ keep: tool === "keep", radius: (brush / rect.width) * imageSize[0], points: pts });
  };

  // Clear the painted stroke once the new result (with it) has arrived.
  useEffect(() => {
    const c = paintRef.current;
    if (c && !stroke.current) c.getContext("2d")?.clearRect(0, 0, c.width, c.height);
  }, [result]);

  // The space available for the image, to fit it without distortion.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setRoom({ w: width, h: height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => draw(resultRef.current, result), [result, mode]);
  useEffect(() => draw(originalRef.current, original), [original, mode]);

  const dragSplit = (e: React.PointerEvent) => {
    const frame = frameRef.current;
    if (!frame) return;
    const move = (ev: PointerEvent) => {
      const r = frame.getBoundingClientRect();
      setSplit(Math.min(100, Math.max(0, ((ev.clientX - r.left) / r.width) * 100)));
    };
    move(e.nativeEvent);
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  const nudgeSplit = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowLeft") setSplit((s) => Math.max(0, s - 5));
    if (e.key === "ArrowRight") setSplit((s) => Math.min(100, s + 5));
  };

  const size = result ?? original;
  const fit = size ? Math.min(room.w / size.width, room.h / size.height) : 1;
  const scale = actualSize ? 1 : fit;
  const backdropStyle = backdrop === "custom" ? { background: customColor } : undefined;

  return (
    <div className={`stage ${actualSize ? "actual" : "fit"}`} ref={stageRef}>
      {size && (
        <div
          className="frame"
          ref={frameRef}
          style={{ width: Math.round(size.width * scale), height: Math.round(size.height * scale) }}
          onDoubleClick={() => !painting && setActualSize((a) => !a)}
          title={painting ? undefined : actualSize ? "Double-click to fit" : "Double-click for actual size"}
        >
          <span className="mark tl" />
          <span className="mark tr" />
          <span className="mark bl" />
          <span className="mark br" />
          {mode !== "result" && <canvas ref={originalRef} className="layer" />}
          {mode !== "original" && (
            <div
              className={`layer backdrop ${backdrop}`}
              style={{ ...backdropStyle, clipPath: mode === "compare" ? `inset(0 0 0 ${split}%)` : undefined }}
            >
              <canvas ref={resultRef} className="layer" />
            </div>
          )}
          {mode === "compare" && (
            <div
              className="split"
              style={{ left: `${split}%` }}
              onPointerDown={dragSplit}
              onKeyDown={nudgeSplit}
              role="slider"
              tabIndex={0}
              aria-label="Compare original and result"
              aria-valuenow={Math.round(split)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span className="split-label left">Original</span>
              <span className="split-label right">Result</span>
            </div>
          )}
          {painting && (
            <>
              <canvas
                ref={paintRef}
                className="layer paint"
                onPointerDown={paintDown}
                onPointerMove={paintMove}
                onPointerUp={paintUp}
                onPointerCancel={paintUp}
                onPointerLeave={() => setCursor(null)}
                aria-label={tool === "keep" ? "Paint to keep" : "Paint to remove"}
              />
              {cursor && (
                <span
                  className={`brush-cursor ${tool}`}
                  style={{ left: cursor.x, top: cursor.y, width: brush * 2, height: brush * 2 }}
                />
              )}
            </>
          )}
          {busy ? <div className="working">Updating…</div> : caption && mode !== "original" && <div className="working">{caption}</div>}
        </div>
      )}
    </div>
  );
}
