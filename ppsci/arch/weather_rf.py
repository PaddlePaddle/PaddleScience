"""Weather RF: frame-wise FREUD and latent rectified flow nowcasting.

Originally developed by Johannes Schusterbauer, Jannik Wiese, Nick Stracke,
Timy Phan, Björn Ommer / Ludwig-Maximilians-Universität München (CompVis).
Based on Probabilistic Precipitation Nowcasting with Rectified Flow Transformers,
CVPR 2026, https://arxiv.org/abs/2605.31204.

Derived from CompVis/weather-rf original_model at 0d81a468299aa631d10feb55a52d170cf5881290.
Use is limited to personal/scientific non-commercial research; see the original license preserved below.
"""

# # LICENSE FOR PERSONAL AND SCIENTIFIC NON-COMMERCIAL RESEARCH PURPOSES
# (hereinafter referred to as „License“)
#
# Ludwig-Maximilians-Universität München, Akademiestraße 7, 80799 Munich, Germany (“Licensor”), is a leading research university in Europe and has developed the software „Weather RF“ as part of its activities. The Licensor has the rights to use the aforementioned software. The Licensor is willing to grant limited rights, under certain conditions including – but not limited to – attribution as set out in Sections 3.5 and 3.6 below, to use the software for scientific or personal non-commercial research only; the use for other purposes is subject to a further license agreement with the Licensor.
#
#
# ## 1 Definitions
#
# „Licensee“ means the individual or legal entity exercising permissions granted by this License.
#
# „Object Code“ is the intermediate result of a compiler or translation process of the Source Code of the Software.
#
# „Software“ means the computer program made available by the Licensor in the repository under „https://github.com/CompVis/weather-rf" in Object or Source Code form.
#
# „Source Code“ means the code of the Software in the version of the programming language(s).
#
#
# ## 2 Conclusion of this license agreement
#
# The conclusion of this license agreement is a prerequisite for the granting of the rights of use in accordance with Section 3 below. Without the acceptance of these license conditions, the use of the Software or parts thereof is prohibited. By downloading the Software or parts thereof, the license conditions are deemed to have been accepted by the Licensee.
#
#
# ## 3 License / rights of use
#
# **3.1**
# Subject to the terms and conditions of this License, the Licensee’s acceptance of the terms of this License and the Licensee’s compliance with the provisions of this License, the Licensor hereby grants the Licensee the worldwide, perpetual, non-exclusive, sublicensable within the limits of Section 3.3 below, non-transferable and royalty-free right, limited in terms of content for the purposes of personal or scientific non-commercial research purposes, including the right to internal testing, evaluation and reproduction of the Software, to use the Software on Licensee's computers, i.e. to store and load it permanently or temporarily, to display it and to run it, even to the extent that duplications are necessary for this purpose. For avoidance of doubt, no rights of use for any commercial purposes (including commercial research) are granted under this License.
#
# **3.2**
# The Licensee is – within the purposes in Section 3.1 above – entitled to modify the Software, including, but not limited to modifications made to the Software by the Licensee such as implementing new modules and functionalities.
#
# **3.3**
# Licensee shall be allowed to reproduce and distribute copies of the modified or unmodified Software (in Source Code or in Object Code form) and grant usage rights (sublicensing) to third parties, however always limited to the scope and purposes under Section 3.1 above and the further obligations defined in Sections 3.5 and 3.6 below.
#
# **3.4**
# No further rights of use, especially not right for exploitation are granted to the Licensee. The Licensor shall retain all intellectual property rights, including software and know-how, unless expressly licensed hereunder. The Licensee agrees to refrain from any further use or commercialization of the Software not permitted by the license granted herein.
#
# **3.5**
# The Licensee shall not remove, alter, obscure, or otherwise modify any copyright notices, author attributions, license references, or other proprietary markings contained in or accompanying the Software. Any distribution of the Software, whether in original or modified form, shall be accompanied by a clear and prominent attribution to the original author(s) in the following form:
#
# *"Originally developed by [Author / Institution]. Based on the methods described in: [Full Citation of Paper] (available at: [DOI / URL])."*
#
# The attribution requirement shall apply equally to any derivative works, integrations, or other adaptations of the Software, regardless of the extent of modification. Where no associated publication exists, attribution shall be made to the original author(s) as indicated in the copyright notice of the Software. The Licensee shall ensure that any person or entity to whom the Software is made accessible — whether by distribution, sublicensing, provision of access, or any other means — is bound by obligations equivalent to those set out in this Section 3.5. The Licensee shall not make the Software accessible to any third party unless such third party has agreed to be bound by such obligations prior to receiving access.
#
# **3.6**
# If the Licensee distributes, makes available to third parties or otherwise publishes results or works generated with or based on the Software (such as scientific publications, papers, presentations, each of them or together: “Publications”), the Publications shall include a standard citation indicating the use of the Software and the Licensor. If the Software itself is mentioned in Publications, the mention shall include the full name of the Software and a reference to the Licensor.
#
# **3.7**
# For any use of the Software beyond the scope of the rights granted under this Section 3 of the License, including in particular any commercial use or exploitation, the Licensee shall contact the Licensor by e-mail at the following address: license.compvis@ifi.lmu.de The Licensor will consider requests for extended or commercial use rights on a case-by-case basis and in its own discretion. No such additional rights are granted unless confirmed in writing by the Licensor.
#
#
# ## 4 Liability, Warranty
#
# **4.1**
# Except in cases of intentional and grossly negligent conduct, the Licensor, its legal representatives, trustees, officers and employees shall not be liable for direct or indirect, material or immaterial loss or damage of any kind arising from the License or the use of the Software; this applies, among other things, but not exclusively, to loss of goodwill, loss of production, computer failures or errors, loss of data or economic loss or damage, even if the Licensor has been notified of the possibility of such loss or damage.
#
# **4.2**
# Irrespective of clause 4.1, the Licensor shall only be liable within the scope of statutory product liability to the extent that the respective provisions are applicable to the Software.
#
# **4.3**
# The Licensee indemnifies the Licensor against any claims of third parties, including related costs such as reasonable lawyers' fees and court costs, asserted against the Licensor in connection with the Licensee's exercise of the license or due to a culpable breach of the terms of this License by the Licensee.
#
#
# ## 5 Limited warranty
#
# This License is granted free of charge and thus constitutes a gift. Accordingly, any warranty is excluded;  liability for fraudulent concealment of a defect in accordance with the statutory provisions shall remain unaffected. The Software is a work in progress. The Software is not complete and may therefore contain errors ("bugs"), as is inherent in this type of development. The Licensor assumes no warranty for the usability or performance of the Software.
#
#
# ## 6 No Trademarks
#
# This License does not grant permission to use the trade names, trademarks, service marks or product names of the Licensor.
#
#
# ## 7 Termination for Breach / Unauthorized Use
#
# **7.1**
# The rights of use granted under Section 3 of this License are granted subject to the Licensee's continued compliance with all terms and conditions set forth herein. Any breach of the Licensee's obligations under this License, including in particular any use of the Software beyond the scope permitted under Section 3, shall cause the rights of use granted hereunder to terminate automatically and without notice, effective as of the date on which such breach first occurred.
#
# **7.2**
# Upon termination of the rights of use pursuant to Section 7.1, the Licensee shall immediately cease all use of the Software, delete or destroy all copies in its possession or control, and, upon request, confirm such deletion or destruction to the Licensor in writing.
#
# **7.3**
# The Licensor's statutory rights and remedies, including claims for injunctive relief, damages, and the removal or recall of infringing copies pursuant to applicable law, shall remain unaffected by the termination of the rights of use under this Section.
#
# **7.4**
# The termination of the rights of use pursuant to Section 7.1 shall not affect any rights previously sub-licensed to third parties in accordance with Section 3.3, provided that such third parties are in full compliance with the obligations of this License at the time of termination.
#
#
# ## 8 Applicable Law / Venue
#
# The laws of the Federal Republic of Germany apply without reference to the conflict of law provisions and excluding the United Nations Convention on Contracts for the International Sale of Goods (CISG). If the Licensee is not a consumer in terms of applicable law, the courts of Munich are hereby agreed as exclusive venue for all disputes arising from or connected with the License.

import math

import paddle
from paddle import nn
from paddle.nn import functional as F

from ppsci.arch import base


class RMSNorm(nn.Layer):
    def __init__(self, width):
        super().__init__()
        self.scale = self.create_parameter(
            [width], default_initializer=nn.initializer.Constant(1)
        )

    def forward(self, x):
        factor = self.scale.astype("float32") * paddle.rsqrt(
            paddle.mean(x.astype("float32").square(), axis=-1, keepdim=True) + 1e-6
        )
        return x * factor.astype(x.dtype)


class AxialRoPE2D(nn.Layer):
    def __init__(self, dim, heads):
        super().__init__()
        count = heads * dim // 4
        frequencies = paddle.linspace(
            math.log(math.pi), math.log(10 * math.pi), count + 1
        )[:-1].exp()
        frequencies = (
            paddle.stack([frequencies] * 2)
            .reshape([2, dim // 4, heads])
            .transpose([0, 2, 1])
        )
        self.register_buffer("freqs", frequencies)

    def forward(self, pos):
        return paddle.concat(
            [
                pos[..., None, :1] * self.freqs[0].astype(pos.dtype),
                pos[..., None, 1:2] * self.freqs[1].astype(pos.dtype),
            ],
            axis=-1,
        )

    @staticmethod
    def apply_rotary(x, theta):
        dtype = x.dtype
        count = theta.shape[-1]
        left, right = x[..., :count].astype("float32"), x[
            ..., count : 2 * count
        ].astype("float32")
        theta = theta.astype("float32")
        return paddle.concat(
            [
                (left * theta.cos() - right * theta.sin()).astype(dtype),
                (right * theta.cos() + left * theta.sin()).astype(dtype),
                x[..., 2 * count :],
            ],
            axis=-1,
        )


class EncoderAttention(nn.Layer):
    def __init__(self, width, head_width, neighborhood):
        super().__init__()
        self.head_width = head_width
        self.heads = width // head_width
        self.neighborhood = neighborhood
        self.norm = RMSNorm(width)
        self.qkv_proj = nn.Linear(width, 3 * width, bias_attr=False)
        self.scale = self.create_parameter(
            [self.heads], default_initializer=nn.initializer.Constant(10)
        )
        self.pos_emb = AxialRoPE2D(head_width // 2, self.heads)
        self.out_proj = nn.Linear(width, width, bias_attr=False)
        nn.initializer.Constant(0)(self.out_proj.weight)

    def forward(self, x, pos):
        residual = x
        batch, length, width = x.shape
        qkv = self.qkv_proj(self.norm(x)).reshape(
            [batch, length, 3, self.heads, self.head_width]
        )
        q, k, v = paddle.unstack(qkv, axis=2)
        factor = self.scale.astype("float32").sqrt().reshape([1, 1, self.heads, 1])
        q = q * (
            factor
            * paddle.rsqrt(
                q.astype("float32").square().sum(axis=-1, keepdim=True) + 1e-6
            )
        ).astype(q.dtype)
        k = k * (
            factor
            * paddle.rsqrt(
                k.astype("float32").square().sum(axis=-1, keepdim=True) + 1e-6
            )
        ).astype(k.dtype)
        theta = self.pos_emb(pos.astype(q.dtype))
        q, k = self.pos_emb.apply_rotary(q, theta), self.pos_emb.apply_rotary(k, theta)
        if self.neighborhood:
            # Original Torch CUDA code supplies BLHD to a BHLD operator.
            # Verified against the pinned Torch 2.5.1 GPU probe and encoder.
            # For the encoder's square grid, the first head indices all share
            # a clamped 7x7 neighborhood, so all head-to-head entries are valid.
            q, k, v = (value.transpose([0, 2, 1, 3]) for value in (q, k, v))
        attended = F.scaled_dot_product_attention(
            q, k, v, scale=1.0, training=self.training, backend="math"
        )
        if self.neighborhood:
            attended = attended.transpose([0, 2, 1, 3])
        return residual + self.out_proj(attended.reshape([batch, length, width]))


class SwiGLU(nn.Linear):
    def __init__(self, width, hidden):
        super().__init__(width, hidden * 2, bias_attr=False)

    def forward(self, x):
        value, gate = paddle.chunk(super().forward(x), 2, axis=-1)
        return value * F.silu(gate)


class FeedForward(nn.Layer):
    def __init__(self, width):
        super().__init__()
        self.norm = RMSNorm(width)
        self.up_proj = SwiGLU(width, 3 * width)
        self.down_proj = nn.Linear(3 * width, width, bias_attr=False)
        nn.initializer.Constant(0)(self.down_proj.weight)

    def forward(self, x):
        return x + self.down_proj(self.up_proj(self.norm(x)))


class EncoderBlock(nn.Layer):
    def __init__(self, width, head_width, neighborhood=False):
        super().__init__()
        self.self_attn = EncoderAttention(width, head_width, neighborhood)
        self.ff = FeedForward(width)

    def forward(self, x, pos):
        return self.ff(self.self_attn(x, pos))


class TokenMerge2D(nn.Layer):
    def __init__(self, in_features, out_features, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(
            in_features * patch_size**2, out_features, bias_attr=False
        )

    def patches(self, x):
        batch, height, width, channels = x.shape
        patch = self.patch_size
        return x.reshape(
            [batch, height // patch, patch, width // patch, patch, channels]
        ).transpose([0, 1, 3, 2, 4, 5])

    def forward(self, x):
        patches = self.patches(x)
        return self.proj(patches.flatten(start_axis=3))

    def downscale_pos(self, pos):
        return self.patches(pos).mean(axis=[3, 4])


class SimpleProj(nn.Layer):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(384, 4, bias_attr=False)

    def forward(self, x):
        return self.proj(x)


class FreudEncoder(nn.Layer):
    def __init__(self):
        super().__init__()
        self.merges = nn.LayerList([TokenMerge2D(1, 96, 4)])
        self.down_levels = nn.LayerList(
            [nn.LayerList([EncoderBlock(96, 32, True) for _ in range(2)])]
        )
        self.mid_merge = TokenMerge2D(96, 384, 2)
        self.mid_level = nn.LayerList([EncoderBlock(384, 64) for _ in range(4)])
        self.mid_split = SimpleProj()

    def forward(self, video):
        batch, channels, frames, height, width = video.shape
        x = video.transpose([0, 2, 3, 4, 1]).reshape(
            [batch * frames, height, width, channels]
        )
        aspect = width / height
        y = paddle.linspace(-min(1, 1 / aspect), min(1, 1 / aspect), height + 1)
        z = paddle.linspace(-min(1, aspect), min(1, aspect), width + 1)
        pos = paddle.stack(
            paddle.meshgrid((y[:-1] + y[1:]) / 2, (z[:-1] + z[1:]) / 2), axis=-1
        )
        pos = pos.unsqueeze(0).expand([batch * frames, height, width, 2])
        for merge, blocks in [
            (self.merges[0], self.down_levels[0]),
            (self.mid_merge, self.mid_level),
        ]:
            x, pos = merge(x), merge.downscale_pos(pos)
            shape = x.shape
            x, pos_flat = x.flatten(1, 2), pos.flatten(1, 2)
            for layer in blocks:
                x = layer(x, pos_flat)
            x = x.reshape(shape)
        x = self.mid_split(x)
        x = x.reshape([batch, frames, x.shape[1], x.shape[2], 4]).transpose(
            [0, 4, 1, 2, 3]
        )
        return x.tanh()


def zero_linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features, bias_attr=False)
    nn.initializer.Constant(0)(layer.weight)
    return layer


def position_grid(video):
    batch, _, frames, height, width = video.shape
    aspect = width / height
    y = paddle.linspace(-min(1, 1 / aspect), min(1, 1 / aspect), height + 1)
    x = paddle.linspace(-min(1, aspect), min(1, aspect), width + 1)
    grid = paddle.stack(
        paddle.meshgrid(
            paddle.arange(frames, dtype="float32"),
            (y[:-1] + y[1:]) / 2,
            (x[:-1] + x[1:]) / 2,
        ),
        axis=-1,
    )
    return grid.unsqueeze(0).expand([batch, frames, height, width, 3])


class AdaRMSNorm(nn.Layer):
    def __init__(self, width, condition_width):
        super().__init__()
        self.linear = zero_linear(condition_width, width)

    def forward(self, x, condition):
        scale = self.linear(condition).unsqueeze(1) + 1
        factor = scale.astype("float32") * paddle.rsqrt(
            x.astype("float32").square().mean(axis=-1, keepdim=True) + 1e-6
        )
        return x * factor.astype(x.dtype)


class AxialRoPE3D(nn.Layer):
    apply_rotary = staticmethod(AxialRoPE2D.apply_rotary)

    def __init__(self, dim, heads):
        super().__init__()
        count = heads * dim // 4
        spatial = paddle.linspace(math.log(math.pi), math.log(10 * math.pi), count + 1)[
            :-1
        ].exp()
        self.register_buffer(
            "spatial_freqs",
            paddle.stack([spatial] * 2)
            .reshape([2, dim // 4, heads])
            .transpose([0, 2, 1]),
        )
        temporal = 1.0 / (10000 ** (paddle.arange(count, dtype="float32") / count))
        self.register_buffer(
            "temporal_freqs", temporal.reshape([dim // 4, heads]).transpose([1, 0])
        )

    def forward(self, pos):
        return paddle.concat(
            [
                pos[..., None, :1] * self.temporal_freqs.astype(pos.dtype),
                pos[..., None, 1:2] * self.spatial_freqs[0].astype(pos.dtype),
                pos[..., None, 2:3] * self.spatial_freqs[1].astype(pos.dtype),
            ],
            axis=-1,
        )


class FactorizedAttention(nn.Layer):
    def __init__(self, width, head_width, condition_width, neighborhood=False):
        super().__init__()
        self.head_width = head_width
        self.heads = width // head_width
        self.neighborhood = neighborhood
        self.norm = AdaRMSNorm(width, condition_width)
        self.qkv_proj = nn.Linear(width, width * 3, bias_attr=False)
        self.scale = self.create_parameter(
            [self.heads], default_initializer=nn.initializer.Constant(10)
        )
        self.pos_emb = AxialRoPE3D(head_width // 2, self.heads)
        self.out_proj = zero_linear(width, width)
        # Preserve official shared aliases and checkpoint schema.
        self.spatial_qkv_proj = self.qkv_proj
        self.spatial_norm = self.norm
        self.spatial_out_proj = self.out_proj
        self.temporal_qkv_proj = nn.Linear(width, width * 3, bias_attr=False)
        self.temporal_norm = AdaRMSNorm(width, condition_width)
        self.temporal_out_proj = zero_linear(width, width)
        if neighborhood:
            # Local branch skips attention; freeze unused projections so DDP
            # does not see trainable parameters without gradients while keeping
            # published checkpoint keys intact.
            self.qkv_proj.weight.stop_gradient = True
            self.temporal_qkv_proj.weight.stop_gradient = True
            self.scale.stop_gradient = True

    def attend(self, x, pos, projection):
        batch, length, width = x.shape
        q, k, v = paddle.unstack(
            projection(x).reshape([batch, length, 3, self.heads, self.head_width]),
            axis=2,
        )
        factor = self.scale.astype("float32").sqrt().reshape([1, 1, self.heads, 1])
        q = q * (
            factor
            * paddle.rsqrt(
                q.astype("float32").square().sum(axis=-1, keepdim=True) + 1e-6
            )
        ).astype(q.dtype)
        k = k * (
            factor
            * paddle.rsqrt(
                k.astype("float32").square().sum(axis=-1, keepdim=True) + 1e-6
            )
        ).astype(k.dtype)
        # In the original factorized block positions retain FP32 even under AMP.
        theta = self.pos_emb(pos)
        q, k = self.pos_emb.apply_rotary(q, theta), self.pos_emb.apply_rotary(k, theta)
        return F.scaled_dot_product_attention(
            q, k, v, scale=1.0, training=self.training
        ).reshape([batch, length, width])

    def forward(self, x, pos, condition, image_size):
        frames, height, width = image_size
        batch, _, channels = x.shape
        # The original Torch-2.5.1 CUDA local branch discards attention results.
        # Retain the trained computation, verified by the original GPU probe.
        if self.neighborhood:
            x = x + self.spatial_out_proj(self.spatial_norm(x, condition))
            return x + self.temporal_out_proj(self.temporal_norm(x, condition))
        grid = x.reshape([batch, frames, height, width, channels])
        positions = pos.reshape([batch, frames, height, width, 3])
        spatial = grid.reshape([batch * frames, height * width, channels])
        spatial_pos = positions.reshape([batch * frames, height * width, 3])
        spatial_condition = (
            condition.unsqueeze(1)
            .expand([batch, frames, condition.shape[-1]])
            .reshape([batch * frames, -1])
        )
        spatial = spatial + self.spatial_out_proj(
            self.attend(
                self.spatial_norm(spatial, spatial_condition),
                spatial_pos,
                self.spatial_qkv_proj,
            )
        )
        temporal = (
            spatial.reshape([batch, frames, height, width, channels])
            .transpose([0, 2, 3, 1, 4])
            .reshape([batch * height * width, frames, channels])
        )
        temporal_pos = positions.transpose([0, 2, 3, 1, 4]).reshape(
            [batch * height * width, frames, 3]
        )
        temporal_condition = (
            condition.unsqueeze(1)
            .expand([batch, height * width, condition.shape[-1]])
            .reshape([batch * height * width, -1])
        )
        temporal = temporal + self.temporal_out_proj(
            self.attend(
                self.temporal_norm(temporal, temporal_condition),
                temporal_pos,
                self.temporal_qkv_proj,
            )
        )
        return (
            temporal.reshape([batch, height, width, frames, channels])
            .transpose([0, 3, 1, 2, 4])
            .reshape([batch, frames * height * width, channels])
        )


class ConditionalFeedForward(nn.Layer):
    def __init__(self, width, condition_width):
        super().__init__()
        self.norm = AdaRMSNorm(width, condition_width)
        self.up_proj = SwiGLU(width, width * 3)
        self.down_proj = zero_linear(width * 3, width)

    def forward(self, x, condition):
        return x + self.down_proj(self.up_proj(self.norm(x, condition)))


class VideoBlock(nn.Layer):
    def __init__(self, width, head_width, condition_width, neighborhood=False):
        super().__init__()
        self.self_attn = FactorizedAttention(
            width, head_width, condition_width, neighborhood
        )
        self.ff = ConditionalFeedForward(width, condition_width)

    def forward(self, x, pos, condition, image_size):
        return self.ff(self.self_attn(x, pos, condition, image_size), condition)


class TokenMerge3D(nn.Layer):
    def __init__(self, in_features, out_features, patch_size, condition_features=0):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(
            in_features * math.prod(patch_size) + condition_features,
            out_features,
            bias_attr=False,
        )

    def patches(self, x):
        batch, frames, height, width, channels = x.shape
        pt, ph, pw = self.patch_size
        return x.reshape(
            [batch, frames // pt, pt, height // ph, ph, width // pw, pw, channels]
        ).transpose([0, 1, 3, 5, 2, 4, 6, 7])

    def downscale_pos(self, pos):
        return self.patches(pos).mean(axis=[4, 5, 6])

    def forward(self, x, condition_tokens=None):
        x = self.patches(x).flatten(start_axis=4)
        if condition_tokens is not None:
            x = paddle.concat([x, condition_tokens], axis=-1)
        return self.proj(x)


class TokenSplit3D(nn.Layer):
    def __init__(self, in_features, out_features, patch_size, last=False):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(
            in_features, out_features * math.prod(patch_size), bias_attr=False
        )
        if last:
            self.norm = RMSNorm(in_features)
        else:
            self.fac = self.create_parameter(
                [1], default_initializer=nn.initializer.Constant(0.5)
            )

    def forward(self, x, skip=None):
        if hasattr(self, "norm"):
            x = self.norm(x)
        batch, frames, height, width, _ = x.shape
        pt, ph, pw = self.patch_size
        x = (
            self.proj(x)
            .reshape([batch, frames, height, width, pt, ph, pw, -1])
            .transpose([0, 1, 4, 2, 5, 3, 6, 7])
            .reshape([batch, frames * pt, height * ph, width * pw, -1])
        )
        if skip is not None:
            # paddle.lerp does not differentiate its weight argument.
            x = skip + self.fac.astype(x.dtype) * (x - skip)
        return x


class VideoTransformer(nn.Layer):
    def __init__(self, forecast=False):
        super().__init__()
        self.merges = nn.LayerList([] if forecast else [TokenMerge3D(1, 96, (1, 4, 4))])
        self.down_levels = nn.LayerList(
            []
            if forecast
            else [nn.LayerList([VideoBlock(96, 32, 384, True) for _ in range(2)])]
        )
        self.mid_merge = (
            TokenMerge3D(4, 1024, (1, 2, 2))
            if forecast
            else TokenMerge3D(96, 384, (1, 2, 2), 4)
        )
        self.mid_level = nn.LayerList(
            [VideoBlock(1024, 64, 512) for _ in range(24)]
            if forecast
            else [VideoBlock(384, 64, 384) for _ in range(12)]
        )
        self.mid_split = (
            TokenSplit3D(1024, 4, (1, 2, 2), True)
            if forecast
            else TokenSplit3D(384, 96, (1, 2, 2))
        )
        self.splits = nn.LayerList(
            [] if forecast else [TokenSplit3D(96, 1, (1, 4, 4), True)]
        )
        self.up_levels = nn.LayerList(
            []
            if forecast
            else [nn.LayerList([VideoBlock(96, 32, 384, True) for _ in range(2)])]
        )
        self.forecast = forecast

    @staticmethod
    def level(x, pos, blocks, condition):
        shape = x.shape
        x, positions = x.flatten(1, 3), pos.flatten(1, 3)
        for block in blocks:
            x = block(x, positions, condition, shape[1:4])
        return x.reshape(shape)

    def forward(self, video, condition, condition_tokens=None):
        pos = position_grid(video)
        x = video.transpose([0, 2, 3, 4, 1])
        if not self.forecast:
            x = self.merges[0](x)
            pos = self.merges[0].downscale_pos(pos)
            x = self.level(x, pos, self.down_levels[0], condition)
        skip = x
        x = self.mid_merge(x, condition_tokens)
        mid_pos = self.mid_merge.downscale_pos(pos)
        x = self.level(x, mid_pos, self.mid_level, condition)
        x = self.mid_split(x, None if self.forecast else skip)
        if not self.forecast:
            x = self.level(x, pos, self.up_levels[0], condition)
            x = self.splits[0](x)
        return x.transpose([0, 4, 1, 2, 3])


class GEGLU(nn.Linear):
    def __init__(self, width, hidden):
        super().__init__(width, 2 * hidden, bias_attr=False)

    def forward(self, x):
        value, gate = paddle.chunk(super().forward(x), 2, axis=-1)
        return value * F.gelu(gate)


class MappingBlock(nn.Layer):
    def __init__(self, width):
        super().__init__()
        self.norm = RMSNorm(width)
        self.up_proj = GEGLU(width, width * 3)
        self.down_proj = zero_linear(width * 3, width)

    def forward(self, x):
        return x + self.down_proj(self.up_proj(self.norm(x)))


class MappingNetwork(nn.Layer):
    def __init__(self, width, depth):
        super().__init__()
        self.in_norm = RMSNorm(width)
        self.blocks = nn.LayerList([MappingBlock(width) for _ in range(depth)])
        self.out_norm = RMSNorm(width)

    def forward(self, x):
        x = self.in_norm(x)
        for block in self.blocks:
            x = block(x)
        return self.out_norm(x)


class FourierFeatures(nn.Layer):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("weight", paddle.randn([width // 2, 1]))

    def forward(self, x):
        frequencies = (2 * math.pi * x) @ self.weight.transpose([1, 0])
        return paddle.concat([frequencies.cos(), frequencies.sin()], axis=-1)


def check_video(video):
    if (
        video.ndim != 5
        or video.shape[1] != 1
        or video.shape[2] < 2
        or video.shape[3] != video.shape[4]
        or video.shape[3] < 64
        or video.shape[3] % 16
    ):
        raise ValueError("Expected [B,1,T,H,H], T >= 2, H >= 64 and divisible by 16")


class Freud(base.Arch):
    """FREUD autoencoder with a frame-wise encoder and a video RF decoder.

    Inputs are normalized to [-1, 1] with shape [B,1,T,H,H]. In training mode
    forward returns a per-sample ``loss``. In eval mode it returns reconstruction.
    Optional encoder_noise, decoder_noise and time tensors allow fixed draws.
    """

    def __init__(
        self, input_keys=("video",), output_keys=("prediction",), sample_steps=10
    ):
        super().__init__()
        if len(input_keys) != 1 or len(output_keys) != 1 or sample_steps < 1:
            raise ValueError("One input/output key and positive sample_steps required")
        self.input_keys = tuple(input_keys)
        self.output_keys = tuple(output_keys)
        self.sample_steps = sample_steps
        self.encoder = FreudEncoder()
        self.unet = VideoTransformer()
        self.time_emb = FourierFeatures(384)
        self.time_in_proj = nn.Linear(384, 384, bias_attr=False)
        self.mapping = MappingNetwork(384, 2)

    def encode(self, video, noise=None, reg_weight=1e-3):
        latent = self.encoder(video)
        if reg_weight:
            latent = latent + reg_weight * (
                paddle.randn_like(latent) if noise is None else noise
            )
        return latent

    def conditioning(self, time):
        return self.mapping(self.time_in_proj(self.time_emb(time.unsqueeze(-1))))

    def velocity(self, video, time, latent):
        return self.unet(
            video, self.conditioning(time), latent.transpose([0, 2, 3, 4, 1])
        )

    def decode(self, latent, noise, sample_steps=10):
        if sample_steps < 1:
            raise ValueError("sample_steps must be positive")
        x = noise
        dt = paddle.full([x.shape[0], 1, 1, 1, 1], 1.0 / sample_steps, dtype=x.dtype)
        for step in range(sample_steps, 0, -1):
            time = paddle.full([x.shape[0]], step / sample_steps, dtype=x.dtype)
            x = x - dt * self.velocity(x, time, latent)
        return x

    def training_loss(self, video, noise=None, time=None, encoder_noise=None):
        noise = paddle.randn_like(video) if noise is None else noise
        time = (
            paddle.rand([video.shape[0]], dtype=video.dtype) if time is None else time
        )
        latent = self.encode(video, encoder_noise)
        t = time.reshape([-1, 1, 1, 1, 1])
        velocity = self.velocity((1 - t) * video + t * noise, time, latent)
        reconstruction = (noise - video - velocity).square().mean(axis=[1, 2, 3, 4])
        deviation = (latent - latent.mean(axis=[3, 4], keepdim=True)).abs()
        outliers = (
            F.relu(deviation - 3 * latent.std(axis=[3, 4], keepdim=True, unbiased=True))
            .mean(axis=[3, 4])
            .sum(axis=[1, 2])
        )
        return reconstruction + 1e5 * outliers

    def _forward(self, inputs):
        video = inputs[self.input_keys[0]]
        check_video(video)
        if self.training:
            return {
                "loss": self.training_loss(
                    video,
                    inputs.get("decoder_noise"),
                    inputs.get("time"),
                    inputs.get("encoder_noise"),
                )
            }
        with paddle.no_grad():
            latent = self.encode(video, inputs.get("encoder_noise"))
            noise = inputs.get("decoder_noise")
            noise = paddle.randn_like(video) if noise is None else noise
            return {self.output_keys[0]: self.decode(latent, noise, self.sample_steps)}

    def forward(self, inputs):
        if self._input_transform is not None:
            inputs = self._input_transform(inputs)
        outputs = self._forward(inputs)
        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs


class WeatherRF(base.Arch):
    """Latent rectified flow for precipitation nowcasting.

    ``video`` is [B,1,T,H,H] in [-1,1]. During inference only the first
    ``context_frames`` are observed; remaining input frames may be zero.
    Prediction contains all T frames. Training returns a per-sample ``loss``
    using the original random conditioning scheme and frozen FREUD weights.
    Optional noise/time/condition_mask tensors support deterministic draws.
    """

    def __init__(
        self,
        input_keys=("video",),
        output_keys=("prediction",),
        context_frames=12,
        sample_steps=25,
        decoder_steps=10,
        max_conditional_frames=13,
        prob_unconditional=0.25,
    ):
        super().__init__()
        if len(input_keys) != 1 or len(output_keys) != 1:
            raise ValueError("Exactly one input and output key required")
        if (
            min(sample_steps, decoder_steps, max_conditional_frames) < 1
            or context_frames < 0
        ):
            raise ValueError(
                "Positive sampling steps/max conditions and nonnegative context required"
            )
        if not 0 <= prob_unconditional <= 1:
            raise ValueError("prob_unconditional must be in [0,1]")
        self.input_keys, self.output_keys = tuple(input_keys), tuple(output_keys)
        self.context_frames = context_frames
        self.sample_steps, self.decoder_steps = sample_steps, decoder_steps
        self.max_conditional_frames = max_conditional_frames
        self.prob_unconditional = prob_unconditional
        self.first_stage = Freud()
        self.unet = VideoTransformer(forecast=True)
        self.mapping = MappingNetwork(512, 3)
        self.time_emb = FourierFeatures(512)
        self.time_in_proj = nn.Linear(512, 512, bias_attr=False)
        self.m_norm = 0.0295775
        self.std_norm = 0.508012
        for parameter in self.first_stage.parameters():
            parameter.stop_gradient = True
        self.first_stage.eval()

    def conditioning(self, time):
        return self.mapping(self.time_in_proj(self.time_emb(time.unsqueeze(-1))))

    def velocity(self, latent, time):
        return self.unet(latent, self.conditioning(time))

    def encode(self, video, encoder_noise=None):
        with paddle.no_grad():
            latent = self.first_stage.encode(video, encoder_noise)
        return (latent - self.m_norm) / self.std_norm

    def sample_latent(self, latent, condition_mask, sample_steps=25):
        if sample_steps < 1:
            raise ValueError("sample_steps must be positive")
        mask = condition_mask[:, None, :, None, None].astype(latent.dtype)
        dt = paddle.full(
            [latent.shape[0], 1, 1, 1, 1], 1.0 / sample_steps, dtype=latent.dtype
        )
        for step in range(sample_steps, 0, -1):
            time = paddle.full(
                [latent.shape[0]], step / sample_steps, dtype=latent.dtype
            )
            latent = latent - dt * self.velocity(latent, time) * (1 - mask)
        return latent

    def _forecast(
        self,
        video,
        condition_mask,
        encoder_noise,
        latent_noise,
        decoder_noise,
        sample_steps=25,
        decoder_steps=10,
    ):
        with paddle.no_grad():
            mask = condition_mask[:, None, :, None, None].astype(video.dtype)
            encoded = self.encode(video, encoder_noise)
            initial = paddle.where(mask.astype("bool"), encoded, latent_noise)
            latent = self.sample_latent(initial, condition_mask, sample_steps)
            return self.first_stage.decode(
                latent * self.std_norm + self.m_norm, decoder_noise, decoder_steps
            ).clip(-1, 1)

    def training_loss(
        self,
        video,
        condition_mask=None,
        encoder_noise=None,
        latent_noise=None,
        time=None,
    ):
        encoded = self.encode(video, encoder_noise)
        if condition_mask is None:
            batch, _, frames, _, _ = encoded.shape
            max_cond = max(1, min(self.max_conditional_frames, frames - 1))
            # Upstream draws counts in [0,max_cond), then samples a subset
            # without replacement; a separate Bernoulli draw is unconditional.
            counts = paddle.randint(0, max_cond, [batch, 1])
            ranks = paddle.argsort(
                paddle.argsort(paddle.rand([batch, frames]), axis=1), axis=1
            )
            condition_mask = (ranks < counts) & (
                paddle.rand([batch, 1]) >= self.prob_unconditional
            )
        latent_noise = (
            paddle.randn_like(encoded) if latent_noise is None else latent_noise
        )
        time = (
            paddle.rand([video.shape[0]], dtype=video.dtype) if time is None else time
        )
        mask = condition_mask[:, None, :, None, None].astype(encoded.dtype)
        noise = paddle.where(mask.astype("bool"), encoded, latent_noise)
        t = time.reshape([-1, 1, 1, 1, 1])
        velocity = self.velocity((1 - t) * encoded + t * noise, time) * (1 - mask)
        return (noise - encoded - velocity).square().mean(axis=[1, 2, 3, 4])

    def _forward(self, inputs):
        video = inputs[self.input_keys[0]]
        check_video(video)
        if self.training:
            return {
                "loss": self.training_loss(
                    video,
                    inputs.get("condition_mask"),
                    inputs.get("encoder_noise"),
                    inputs.get("latent_noise"),
                    inputs.get("time"),
                )
            }
        if self.context_frames >= video.shape[2]:
            raise ValueError("context_frames must leave at least one forecast frame")
        mask = inputs.get("condition_mask")
        if mask is None:
            mask = (paddle.arange(video.shape[2]) < self.context_frames)[None].expand(
                [video.shape[0], -1]
            )
        latent_shape = [
            video.shape[0],
            4,
            video.shape[2],
            video.shape[3] // 8,
            video.shape[4] // 8,
        ]
        encoder_noise = inputs.get("encoder_noise")
        if encoder_noise is None:
            encoder_noise = paddle.randn(latent_shape, dtype=video.dtype)
        latent_noise = inputs.get("latent_noise")
        if latent_noise is None:
            latent_noise = paddle.randn(latent_shape, dtype=video.dtype)
        decoder_noise = inputs.get("decoder_noise")
        if decoder_noise is None:
            decoder_noise = paddle.randn_like(video)
        return {
            self.output_keys[0]: self._forecast(
                video,
                mask,
                encoder_noise,
                latent_noise,
                decoder_noise,
                self.sample_steps,
                self.decoder_steps,
            )
        }

    def forward(self, inputs):
        if self._input_transform is not None:
            inputs = self._input_transform(inputs)
        outputs = self._forward(inputs)
        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs

    def train(self):
        super().train()
        self.first_stage.eval()
