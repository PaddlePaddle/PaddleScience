"""AuroraPretrained's full Swin backbone (examples/aurora/conf/aurora.yaml)."""
import paddle
from cases import _common as C

from ppsci.arch.aurora.model import swin3d

EXAMPLE = "aurora"
NOTE = (
    "full AuroraPretrained Swin encoder/decoder backbone; synthetic latent tokens "
    "for a 16x32 grid, four latent levels and a six-hour lead time; MSE on backbone "
    "outputs; excludes Batch preprocessing, Perceiver encoder and forecast decoder, "
    "which the existing example keeps eager"
)
BATCH_SIZE = 1
LEARNING_RATE = 1e-5
EMBED_DIM = 512
PATCH_RES = (4, 4, 8)
NUM_TOKENS = PATCH_RES[0] * PATCH_RES[1] * PATCH_RES[2]


def build_model():
    return swin3d.Swin3DTransformerBackbone(
        embed_dim=EMBED_DIM,
        encoder_depths=(6, 10, 8),
        encoder_num_heads=(8, 16, 32),
        decoder_depths=(8, 10, 6),
        decoder_num_heads=(32, 16, 8),
        window_size=(2, 6, 12),
        use_lora=False,
    )


def prepare(model):
    # The fixed six-hour lead time is valid; tensor-valued checks cannot be traced.
    swin3d.lead_time_expansion.assert_range = False


def build_batch():
    return (
        {
            "tokens": C.randn([BATCH_SIZE, NUM_TOKENS, EMBED_DIM]),
            "lead_times": paddle.full([BATCH_SIZE], 6.0, dtype="float32"),
        },
        {"output": C.randn([BATCH_SIZE, NUM_TOKENS, 2 * EMBED_DIM])},
    )


def forward(model, inputs):
    return {
        "output": model(
            inputs["tokens"],
            lead_times=inputs["lead_times"],
            rollout_step=0,
            patch_res=PATCH_RES,
        )
    }


def compute_loss(model, inputs, labels):
    return C.data_loss(forward(model, inputs), labels)
