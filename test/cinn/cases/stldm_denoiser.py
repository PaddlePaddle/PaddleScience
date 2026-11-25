"""STLDM latent denoiser at the official HKO model's full latent resolution."""

import paddle
from cases import _common as C

from ppsci.arch.stldm import LatentDenoiser

EXAMPLE = "stldm"
NOTE = "Full-size denoiser component only; synthetic fixed inputs, not end-to-end DDIM or task accuracy."
BATCH_SIZE = 1
LEARNING_RATE = 1e-4


def build_model():
    return LatentDenoiser()


def build_batch():
    return (
        {
            "latent": C.randn([BATCH_SIZE, 20, 32, 32, 32]),
            "time": C.randint([BATCH_SIZE], high=50),
            "condition": C.randn([BATCH_SIZE * 20, 32, 32, 32]),
        },
        {"output": C.randn([BATCH_SIZE, 20, 32, 32, 32])},
    )


def forward(model, inputs):
    return {"output": model(inputs["latent"], inputs["time"], inputs["condition"])}


def compute_loss(model, inputs, labels):
    return paddle.nn.functional.mse_loss(
        forward(model, inputs)["output"], labels["output"]
    )
