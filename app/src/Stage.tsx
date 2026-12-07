import { useEffect, useRef, useState } from "react";

export type Mode = "result" | "original" | "compare";
export type Backdrop = "checker" | "white" | "black" | "custom";

type Props = {
  result: ImageData | null;
  original: ImageData | null;
  mode: Mode;
  backdrop: Backdrop;
  customColor: string;
  busy: boolean;
};

function draw(canvas: HTMLCanvasElement | null, data: ImageData | null) {
  if (!canvas || !data) return;
  canvas.width = data.width;
  canvas.height = data.height;
  canvas.getContext("2d")!.putImageData(data, 0, 0);
}

/** The preview: the cut-out on the chosen backdrop, the original, or both split by a draggable line. */
export function Stage({ result, original, mode, backdrop, customColor, busy }: Props) {
  const resultRef = useRef<HTMLCanvasElement>(null);
  const originalRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const [split, setSplit] = useState(50);
  const [actualSize, setActualSize] = useState(false);
  const [room, setRoom] = useState({ w: 0, h: 0 });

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
          onDoubleClick={() => setActualSize((a) => !a)}
          title={actualSize ? "Double-click to fit" : "Double-click for actual size"}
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
          {busy && <div className="working">Updating…</div>}
        </div>
      )}
    </div>
  );
}
