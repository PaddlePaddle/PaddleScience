"""Weather RF's full-width factorized space/time Transformer block."""

import paddle
from cases import _common as C

from ppsci.arch.weather_rf import VideoBlock
from ppsci.arch.weather_rf import position_grid

EXAMPLE = "weather_rf"
NOTE = (
    "One RF VideoBlock at the official width/head/conditioning sizes, on a small "
    "token grid. Covers spatial/temporal attention, 3D RoPE, AdaRMSNorm and FFN; "
    "synthetic fixed inputs, no checkpoint, encoder/decoder or Euler sampling. "
    "Zero-initialized residual projections are randomized to exercise attention "
    "in inference and its gradients from the first step. Not SEVIR task accuracy."
)
BATCH_SIZE = 1
LEARNING_RATE = 1e-5
IMAGE_SIZE = (4, 16, 16)
WIDTH = 1024
CONDITION_WIDTH = 512


def build_model():
    model = VideoBlock(WIDTH, 64, CONDITION_WIDTH)
    # Otherwise the reference initialization makes the block an identity map.
    for projection in (
        model.self_attn.spatial_out_proj,
        model.self_attn.temporal_out_proj,
        model.ff.down_proj,
    ):
        paddle.nn.initializer.Normal(std=0.01)(projection.weight)
    return model


def build_batch():
    frames, height, width = IMAGE_SIZE
    tokens = frames * height * width
    return (
        {
            "tokens": C.randn([BATCH_SIZE, tokens, WIDTH]),
            "position": position_grid(
                paddle.zeros([BATCH_SIZE, 1, frames, height, width])
            ).flatten(1, 3),
            "condition": C.randn([BATCH_SIZE, CONDITION_WIDTH]),
        },
        {"output": C.randn([BATCH_SIZE, tokens, WIDTH])},
    )


def forward(model, inputs):
    return {
        "output": model(
            inputs["tokens"], inputs["position"], inputs["condition"], IMAGE_SIZE
        )
    }


def compute_loss(model, inputs, labels):
    return C.data_loss(forward(model, inputs), labels)
