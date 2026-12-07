"""ONNX export: dynamic sizes, parity with PyTorch, metadata and the reference pre/post-processing."""

import importlib.util
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from logo_matting.methods import get_method, method_label
from logo_matting.model import ModelConfig, build_model
from logo_matting.onnx_infer import OnnxPredictor, fit_size

SCRIPT = Path(__file__).parents[1] / "scripts" / "export_onnx.py"


@pytest.fixture(scope="module")
def export():
    spec = importlib.util.spec_from_file_location("export_onnx", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_onnx(export, tmp_path_factory):
    torch.manual_seed(0)
    model = build_model(ModelConfig(encoder="tu-regnety_002", decoder_channels=[32, 16, 16, 8, 8],
                                    pretrained=False, head_channels=8)).eval()
    path = tmp_path_factory.mktemp("onnx") / "tiny.onnx"
    export.export_fp32(model, path)
    return model, path


def test_export_matches_pytorch_at_any_size(export, tiny_onnx):
    model, path = tiny_onnx
    worst = export.check_parity(model, path)  # raises if over tolerance
    assert set(worst) == {f"{h}x{w}" for h, w in export.PARITY_SIZES}


def test_export_is_one_self_contained_file(tiny_onnx):
    _, path = tiny_onnx
    assert not list(path.parent.glob("*.data"))
    m = onnx.load(str(path))
    assert [i.name for i in m.graph.input] == ["image"]
    assert [o.name for o in m.graph.output] == ["matte"]


def test_metadata_is_written(export, tiny_onnx, tmp_path):
    _, path = tiny_onnx
    copy = tmp_path / "m.onnx"
    copy.write_bytes(path.read_bytes())
    export.set_metadata(copy, {"model_version": "9.9.9", "contract": export.CONTRACT})
    props = {p.key: p.value for p in onnx.load(str(copy)).metadata_props}
    assert props == {"model_version": "9.9.9", "contract": "logo-matting/1"}


def test_fit_size():
    assert fit_size(500, 300, 1024) == (500, 300)  # never scaled up
    assert fit_size(2048, 1000, 1024) == (1024, 500)
    assert fit_size(3000, 7, 1024) == (1024, 2)


def test_predictor_returns_input_size_when_resizing(tiny_onnx):
    _, path = tiny_onnx
    pred = OnnxPredictor(path, max_side=64)
    alpha, fg = pred(np.random.default_rng(0).random((150, 97, 3), dtype=np.float32))
    assert alpha.shape == (150, 97) and fg.shape == (150, 97, 3)
    assert 0 <= alpha.min() and alpha.max() <= 1


def test_onnx_file_is_an_evaluation_method(tiny_onnx):
    _, path = tiny_onnx
    method = get_method(str(path), max_side=128)
    alpha, _ = method(np.full((40, 60, 3), 0.5, np.float32))
    assert alpha.shape == (40, 60)
    assert method_label(str(path)) == "tiny"
