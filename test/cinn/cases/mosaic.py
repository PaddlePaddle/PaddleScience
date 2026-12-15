"""Mosaic spherical encoder/decoder with both sparse and dense attention."""

import paddle
from cases import _common as C

from ppsci.arch.mosaic import Mosaic

EXAMPLE = "mosaic"
NOTE = (
    "Reduced HEALPix grid and channels; complete Mosaic forward/backward with "
    "interpolation, RoPE, sparse/dense attention and explicit fixed noise. "
    "Synthetic data, no checkpoint; this checks compiler behavior, not ERA5 skill."
)
BATCH_SIZE = 1
LEARNING_RATE = 1e-4


def build_model():
    stage = dict(
        nside=2,
        dim=32,
        num_heads=4,
        block_attn_size=4,
        sparse_block_size=4,
        sparse_block_count=2,
        encoder_depth=2,
        decoder_depth=2,
        mlp_ratio=2,
        gqa_ratio=2,
    )
    config = dict(
        dim=32,
        num_heads=4,
        k_neighbors=3,
        qk_norm=False,
        rope=True,
        rope_theta=10000,
        sparse_every=2,
        variables=["u", "v"],
        static_variables=["orography"],
        qkv_compress_ratio=1,
        cg_stage_cfgs=[stage],
        bottleneck_cfg=dict(
            nside=1,
            dim=64,
            num_heads=4,
            block_attn_size=4,
            sparse_block_size=4,
            sparse_block_count=2,
            depth=1,
            mlp_ratio=2,
            gqa_ratio=2,
        ),
        num_history_steps=2,
        noise_dim=8,
    )
    return Mosaic(config, num_noise_samples=1)


def prepare(model):
    longitude = paddle.arange(4, dtype="float32") * 90
    latitude = paddle.to_tensor([-60, 0, 60], dtype="float32")
    model.initialize_static_vars(paddle.zeros([4, 3, 1]), longitude, latitude)
    model.initialize_interpolation(longitude, latitude)


def build_batch():
    return (
        {
            "state": C.randn([BATCH_SIZE, 1, 2, 4, 3, 2]),
            "time": C.uniform([BATCH_SIZE, 1, 2]),
            "noise": C.randn([BATCH_SIZE, 8]),
        },
        {"forecast": C.randn([BATCH_SIZE, 1, 4, 3, 2])},
    )


def compute_loss(model, inputs, labels):
    return C.data_loss(model(inputs), labels)
