import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from _register_raev2_diffusers import register_raev2_diffusers

register_raev2_diffusers()

from raev2_diffusers.models.transformers.transformer_ddt import DiTwDDTHead
from raev2_diffusers.schedulers.scheduling_flow_match_rae import RAEV2FlowMatchScheduler, RAEV2Transport


class _CondArch:
    num_t_tokens = 2
    num_c_tokens = 4


def test_ddt_transformer_forward():
    model = DiTwDDTHead(
        input_size=4,
        patch_size=[1, 1],
        in_channels=8,
        hidden_size=[32, 48],
        depth=[2, 1],
        num_heads=[4, 4],
        num_classes=10,
        condition_type="label",
        context_dim=8,
        cond_arch=_CondArch(),
    )
    latents = torch.randn(2, 8, 4, 4)
    output = model(latents, torch.tensor([0.8, 0.4]), context=torch.tensor([1, 2]))
    assert output.shape == latents.shape


def test_flow_match_scheduler_step():
    scheduler = RAEV2FlowMatchScheduler(prediction="velocity")
    output = scheduler.step(
        torch.full((1, 4, 2, 2), 2.0),
        torch.tensor([1.0]),
        torch.ones(1, 4, 2, 2),
        torch.tensor([0.5]),
    )
    assert torch.allclose(output.prev_sample, torch.zeros(1, 4, 2, 2))


def test_transport_velocity_prediction():
    transport = RAEV2Transport(prediction="velocity")
    output = transport.convert_model_pred(
        torch.ones(2, 3, 1, 1),
        torch.zeros(2, 3, 1, 1),
        torch.tensor([0.5, 0.5]),
    )
    assert torch.allclose(output, torch.ones(2, 3, 1, 1))


if __name__ == "__main__":
    test_ddt_transformer_forward()
    test_flow_match_scheduler_step()
    test_transport_velocity_prediction()
    print("all tests passed")
