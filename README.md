# Logo background remover

A desktop app that removes backgrounds from logos with a custom model trained locally.

- **Plan:** [docs/PLAN.md](docs/PLAN.md)
- **Tech stack options:** [docs/TECH_STACK.md](docs/TECH_STACK.md)

## Layout

| Folder | Contents |
|---|---|
| `ml/` | Python training pipeline: synthetic data, training, evaluation, ONNX export |
| `models/` | Exported ONNX models (git-ignored) + model spec |
| `app/` | Tauri 2 desktop app: React + TS UI, Rust backend running ONNX Runtime |

## Training environment setup

Needs [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and the CUDA 13.0 PyTorch wheels.

```powershell
cd ml
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Running the app (dev)

Needs Node, Rust (MSVC toolchain), and Visual Studio Build Tools. ONNX Runtime is downloaded automatically on the first build.

```powershell
cd app
npm install
npm run tauri dev
```

In dev builds the app looks for the model at `models/logo_matting.onnx`. Set `LOGO_MODEL_PATH` to point it elsewhere.

Rust tests (pass any `.onnx` file to also test model loading on the GPU):

```powershell
cd app/src-tauri
$env:LOGO_TEST_MODEL = "C:\path\to\model.onnx"; cargo test -- --nocapture
```
