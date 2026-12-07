import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import "./App.css";

/** Mirrors `EngineStatus` in src-tauri/src/inference.rs. */
type EngineStatus = {
  ortApiVersion: number;
  directmlAvailable: boolean;
  modelPath: string;
  modelFound: boolean;
  provider: "DirectML" | "Cpu" | null;
  modelVersion: string | null;
  precision: string | null;
  inputs: string[];
  outputs: string[];
  error: string | null;
};

export default function App() {
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  useEffect(() => {
    invoke<EngineStatus>("engine_status").then(setStatus).catch((e) => setFailure(String(e)));
  }, []);

  return (
    <main className="shell">
      <header>
        <h1>Logo BG Remover</h1>
        <p className="muted">Drop-in UI arrives in Phase 5. This screen checks the inference engine.</p>
      </header>

      <section className="card">
        <h2>Engine</h2>
        {failure && <p className="bad">{failure}</p>}
        {!status && !failure && <p className="muted">Checking…</p>}
        {status && (
          <dl>
            <dt>ONNX Runtime API</dt>
            <dd>1.{status.ortApiVersion}</dd>
            <dt>DirectML (GPU)</dt>
            <dd className={status.directmlAvailable ? "good" : "bad"}>
              {status.directmlAvailable ? "available" : "not available"}
            </dd>
            <dt>Model</dt>
            <dd className={status.modelFound ? "good" : "warn"}>
              {status.modelFound ? "found" : "not trained yet"}
              <code>{status.modelPath}</code>
            </dd>
            {status.provider && (
              <>
                <dt>Model version</dt>
                <dd>
                  {status.modelVersion ?? "unknown"}
                  {status.precision && <span className="muted"> ({status.precision})</span>}
                </dd>
                <dt>Running on</dt>
                <dd className="good">{status.provider === "Cpu" ? "CPU" : "GPU (DirectML)"}</dd>
                <dt>Inputs / outputs</dt>
                <dd>
                  <code>{[...status.inputs, "→", ...status.outputs].join("  ")}</code>
                </dd>
              </>
            )}
            {status.error && status.modelFound && (
              <>
                <dt>Error</dt>
                <dd className="bad">{status.error}</dd>
              </>
            )}
          </dl>
        )}
      </section>
    </main>
  );
}
