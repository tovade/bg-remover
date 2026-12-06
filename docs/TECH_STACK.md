# Tech stack options

> **Decision (2026-12-06):** Option A, **Tauri 2 + React + TypeScript + Rust `ort`**. Model budget ≤ 15 M parameters.

The project has two halves:

1. **Training (ML)**: Python + PyTorch, whichever app stack is chosen. It's already scaffolded in `ml/`.
2. **Desktop app**: runs the trained model on the user's machine. This is the choice to make.

## The key point about performance

The model is exported to **ONNX** and run with **ONNX Runtime (ORT)**. ORT is a native C++ library that every
option below calls into. So **inference speed is almost the same across all stacks**. What sets the speed is:

| Factor | Typical impact |
|---|---|
| Model size (MobileNet vs ConvNeXt vs Swin encoder) | 5–20× |
| Execution provider (GPU via DirectML/CUDA vs CPU) | 10–50× |
| Inference resolution (512² vs 1024² is 4× the pixels) | ~4× |
| Precision (FP32 → FP16 on GPU, INT8 on CPU) | 1.5–3× |
| UI framework (Tauri vs Electron vs Qt) | < 5% of inference time |

The stacks do differ in **installer size, RAM, startup time, developer experience and how hard packaging is**.

### Ballpark model cost at 1024×1024 (rough estimates, to be measured in Phase 4)

| Model | Params | ONNX size | Laptop CPU | RTX 5070 Laptop (DirectML/CUDA) |
|---|---|---|---|---|
| U-Net + MobileNetV3 encoder | ~5–7 M | ~25 MB FP32 / ~7 MB INT8 | ~0.2–0.6 s | ~10–30 ms |
| U-Net + EfficientNet-B3 / ConvNeXt-T | ~15–35 M | ~60–140 MB | ~1–3 s | ~30–80 ms |
| BiRefNet-lite style (Swin-T), fine-tuned | ~45 M | ~180 MB | ~3–6 s | ~80–200 ms |

For logos (flat colours, sharp edges) a small encoder plus a good edge refinement stage is usually enough. Start small.

---

## Option A: Tauri 2 + TypeScript UI + Rust (`ort` crate) ⭐ recommended

The UI is a web frontend (Svelte or React) in the OS webview (WebView2 on Windows). Inference and image I/O run in Rust.

| | |
|---|---|
| Installer | **~15–30 MB** + model (ORT + DirectML DLLs ~30 MB) |
| Idle RAM | **~60–120 MB** |
| Cold start | < 1 s |
| Inference | Native ORT: **DirectML** (any DX12 GPU: NVIDIA/AMD/Intel), CUDA, CPU fallback |
| Image ops | `image` + `fast_image_resize` crates (SIMD, fast) |
| Bonus | `vtracer` (Rust) gives native logo → **SVG** vectorisation, a strong fit for this app |
| Cross-platform | Windows, macOS (CoreML EP), Linux |

**Pros:** smallest, fastest and leanest app. Everything stays in native code. Packaging (MSI/NSIS) and auto-update are built in. Rust and Node are already installed.
**Cons:** two languages (Rust + TS). Pre/post-processing has to be re-implemented in Rust, so you need parity tests against Python. Rust has a learning curve if it's new to you.

## Option B: Electron + TypeScript + `onnxruntime-node`

| | |
|---|---|
| Installer | ~100–150 MB + model |
| Idle RAM | ~200–350 MB |
| Cold start | 1–2 s |
| Inference | Native ORT via Node (CPU, DirectML on Windows, CUDA on Linux). Same speed as A |
| Image ops | `sharp` (libvips, very fast) |

**Pros:** one language (TypeScript) for the whole app. The biggest ecosystem and the easiest UI work. Very mature.
**Cons:** heavy installer and RAM use. Pre/post-processing is still a reimplementation in TS.

## Option C: Python + PySide6 (Qt) + `onnxruntime`

| | |
|---|---|
| Installer | ~120–250 MB (Qt + Python runtime, packaged with Nuitka or PyInstaller) |
| Idle RAM | ~120–200 MB |
| Cold start | 2–5 s (worse with one-file builds) |
| Inference | Native ORT (`onnxruntime-directml` / `onnxruntime-gpu`). Same speed |
| Image ops | NumPy/OpenCV |

**Pros:** **one language across training and app.** It can import the exact pre/post-processing code from `ml/`, so it can't drift from training. Fastest route to a working MVP.
**Cons:** packaging Python is the weak spot: big builds, antivirus false positives with PyInstaller, slow startup. Qt UIs take more effort to make look modern. Don't ship PyTorch itself (it would add 2+ GB). Ship ORT only.

## Option D: Web UI (Tauri/Electron) + Python sidecar (FastAPI)

**Pros:** reuses Python code and gets a modern UI.
**Cons:** two runtimes, the biggest install, process lifecycle and port handling, slower startup. Only worth it if the app must run PyTorch itself (e.g. fine-tuning on-device). **Not recommended.**

## Option E: .NET (Avalonia or WinUI 3) + `Microsoft.ML.OnnxRuntime.DirectML`

| | |
|---|---|
| Installer | ~60–100 MB self-contained |
| Idle RAM | ~80–150 MB |
| Inference | First-class ORT + DirectML support (Microsoft maintains both) |

**Pros:** excellent Windows performance and tooling. Strongly typed. Avalonia is cross-platform.
**Cons:** the .NET SDK isn't installed. WinUI 3 is Windows-only. Smaller ecosystem for image tooling (no vtracer equivalent).

---

## Summary

| | A: Tauri | B: Electron | C: PySide6 | D: Sidecar | E: .NET |
|---|---|---|---|---|---|
| Inference speed | ●●●●● | ●●●●● | ●●●●● | ●●●●○ | ●●●●● |
| Installer size | ●●●●● | ●●○○○ | ●●○○○ | ●○○○○ | ●●●○○ |
| RAM / startup | ●●●●● | ●●○○○ | ●●●○○ | ●●○○○ | ●●●●○ |
| Time to MVP | ●●●○○ | ●●●●○ | ●●●●● | ●●●○○ | ●●●○○ |
| Code reuse with training | ●●○○○ | ●●○○○ | ●●●●● | ●●●●● | ●●○○○ |
| Packaging pain (more dots = less) | ●●●●○ | ●●●●○ | ●●○○○ | ●○○○○ | ●●●●○ |

**Recommendation:** **Option A (Tauri 2 + Svelte/React + Rust `ort`)** for the best final product: small, fast, native GPU through DirectML, with native SVG export.
**Choose C (PySide6)** instead if you'd rather stay in Python and get a working tool sooner, and accept a bigger, slower-starting app.

Whichever you choose, the model contract stays the same (ONNX file, fixed pre/post-processing spec), so the app can be rewritten later without retraining.
