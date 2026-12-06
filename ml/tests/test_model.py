import numpy as np
import pytest
import torch

from logo_matting.infer import Predictor
from logo_matting.losses import matting_loss
from logo_matting.model import ModelConfig, build_model, count_params


@pytest.fixture(scope="module")
def tiny():
    return build_model(ModelConfig(encoder="tu-regnety_002", decoder_channels=[32, 16, 16, 8, 8],
                                   pretrained=False, head_channels=8))


def test_output_shape_for_any_size(tiny):
    out = tiny.eval()(torch.rand(2, 3, 75, 130))  # not a multiple of 32
    assert out.shape == (2, 4, 75, 130)
    assert 0 <= out.min() and out.max() <= 1


def test_parameter_budget_is_enforced():
    with pytest.raises(ValueError, match="budget"):
        build_model(ModelConfig(encoder="tu-regnety_016", pretrained=False, max_params_m=5))


def test_candidates_fit_their_budgets():
    small = build_model(ModelConfig(encoder="tu-regnety_016", pretrained=False, max_params_m=15))
    big = build_model(ModelConfig(encoder="tu-regnety_032", pretrained=False, max_params_m=25))
    assert count_params(small) < 15e6 < count_params(big) < 25e6


def test_loss_is_zero_for_a_perfect_prediction():
    a = torch.rand(2, 1, 64, 64)
    fg = torch.rand(2, 3, 64, 64)
    loss, parts = matting_loss(torch.cat([a, fg], 1), a, fg)
    assert float(loss) == pytest.approx(0, abs=1e-6)
    assert set(parts) == {"alpha", "lap", "grad", "comp", "fg"}


def test_loss_penalises_fringe_colour():
    a = torch.full((1, 1, 32, 32), 0.5)
    fg = torch.zeros(1, 3, 32, 32)
    good, _ = matting_loss(torch.cat([a, fg], 1), a, fg)
    bad, _ = matting_loss(torch.cat([a, fg + 0.5], 1), a, fg)
    assert bad > good


def test_predictor_returns_numpy_at_input_size(tiny):
    pred = Predictor(tiny, device="cpu", max_side=64)
    alpha, fg = pred(np.random.rand(90, 120, 3).astype(np.float32))  # downscaled inside, scaled back
    assert alpha.shape == (90, 120) and fg.shape == (90, 120, 3)
