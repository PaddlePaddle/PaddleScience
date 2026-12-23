# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spatio-temporal latent diffusion for precipitation nowcasting.

Adapted from https://github.com/sqfoo/stldm_official.

MIT License

Copyright (c) 2025 sqfoo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math

import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ppsci.arch import base
from ppsci.arch.paddle_timm.drop import DropPath


def _init_conv(layer):
    if isinstance(layer, (nn.Conv2D, nn.Conv2DTranspose)):
        # Match the source's default conv initialization. A larger variance
        # overflows exp(log_var / 2) when training the full model from scratch.
        bound = 1.0 / math.sqrt(np.prod(layer.weight.shape[1:]))
        nn.initializer.Uniform(-bound, bound)(layer.weight)
        if layer.bias is not None:
            nn.initializer.Uniform(-bound, bound)(layer.bias)


class BasicConv2D(nn.Layer):
    """Spatial convolution with the official VAE's normalization and activation."""

    def __init__(self, in_channels, out_channels, stride, transpose=False):
        super().__init__()
        if transpose and stride != 1:
            self.conv = nn.Conv2DTranspose(
                in_channels, out_channels, 3, stride, 1, output_padding=stride // 2
            )
        else:
            self.conv = nn.Conv2D(in_channels, out_channels, 3, stride, 1)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ConvSC(nn.Layer):
    def __init__(self, in_channels, out_channels, stride, transpose=False):
        super().__init__()
        self.conv = BasicConv2D(in_channels, out_channels, stride, transpose)

    def forward(self, x):
        return self.conv(x)


class Encoder(nn.Layer):
    def __init__(self, in_channels, hidden_channels, depth):
        super().__init__()
        strides = [1, 2] * (depth // 2)
        self.enc = nn.Sequential(
            ConvSC(in_channels, hidden_channels, strides[0]),
            *[ConvSC(hidden_channels, hidden_channels, s) for s in strides[1:]],
            nn.Conv2D(hidden_channels, 2 * hidden_channels, 3, padding=1),
        )

    def forward(self, x):
        return paddle.chunk(self.enc(x), 2, axis=1)


class Decoder(nn.Layer):
    def __init__(self, hidden_channels, out_channels, depth, last_activation):
        super().__init__()
        strides = list(reversed([1, 2] * (depth // 2)))
        self.dec = nn.Sequential(
            nn.Conv2D(hidden_channels, hidden_channels, 3, padding=1),
            *[ConvSC(hidden_channels, hidden_channels, s, True) for s in strides],
        )
        self.readout = nn.Conv2D(hidden_channels, out_channels, 1)
        self.last = nn.Sigmoid() if last_activation == "sigmoid" else nn.Identity()

    def forward(self, x):
        return self.last(self.readout(self.dec(x)))


class VAE(nn.Layer):
    """Convolutional VAE used by STLDM, with optional explicit sampling noise."""

    def __init__(self, in_channels, hidden_channels, depth, last_activation="sigmoid"):
        super().__init__()
        if depth < 2 or depth % 2:
            raise ValueError("VAE depth must be a positive even integer >= 2.")
        if hidden_channels % 2:
            raise ValueError("VAE hidden_channels must be divisible by 2.")
        if last_activation not in ("sigmoid", "none"):
            raise ValueError("last_activation must be 'sigmoid' or 'none'.")
        self.encoder = Encoder(in_channels, hidden_channels, depth)
        self.decoder = Decoder(hidden_channels, in_channels, depth, last_activation)
        self.apply(_init_conv)

    @staticmethod
    def sample_from_standard_normal(mean, log_var, noise=None):
        if noise is None:
            noise = paddle.randn_like(mean)
        return mean + paddle.exp(0.5 * log_var) * noise

    @staticmethod
    def kl_from_standard_normal(mean, log_var):
        return 0.5 * (log_var.exp() + mean.square() - 1.0 - log_var).mean()

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, noise=None):
        mean, log_var = self.encode(x)
        return self.decode(self.sample_from_standard_normal(mean, log_var, noise))


class AttentionModule(nn.Layer):
    """Gated large-kernel spatial attention in the SimVP translator."""

    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2D(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2D(dim, dim, 7, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv2D(dim, 2 * dim, 1)

    def forward(self, x):
        features, gate = paddle.chunk(
            self.conv1(self.conv_spatial(self.conv0(x))), 2, axis=1
        )
        return F.sigmoid(gate) * features


class SpatialAttention(nn.Layer):
    def __init__(self, dim):
        super().__init__()
        self.proj_1 = nn.Conv2D(dim, dim, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule(dim)
        self.proj_2 = nn.Conv2D(dim, dim, 1)

    def forward(self, x):
        return x + self.proj_2(
            self.spatial_gating_unit(self.activation(self.proj_1(x)))
        )


class DWConv(nn.Layer):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2D(dim, dim, 3, padding=1, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class MixMlp(nn.Layer):
    def __init__(self, dim, hidden_dim, drop):
        super().__init__()
        self.fc1 = nn.Conv2D(dim, hidden_dim, 1)
        self.dwconv = DWConv(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2D(hidden_dim, dim, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class GASubBlock(nn.Layer):
    def __init__(self, dim, mlp_ratio, drop, drop_path):
        super().__init__()
        self.norm1 = nn.BatchNorm2D(dim, momentum=0.9, epsilon=1e-5)
        self.attn = SpatialAttention(dim)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.BatchNorm2D(dim, momentum=0.9, epsilon=1e-5)
        self.mlp = MixMlp(dim, int(dim * mlp_ratio), drop)
        self.layer_scale_1 = self.create_parameter(
            [dim], default_initializer=nn.initializer.Constant(1e-2)
        )
        self.layer_scale_2 = self.create_parameter(
            [dim], default_initializer=nn.initializer.Constant(1e-2)
        )
        # Match the original translator's fan-out convolution initialization.
        for layer in self.sublayers():
            if isinstance(layer, nn.Conv2D):
                fan_out = (
                    np.prod(layer._kernel_size) * layer._out_channels / layer._groups
                )
                nn.initializer.Normal(std=math.sqrt(2.0 / fan_out))(layer.weight)
                if layer.bias is not None:
                    nn.initializer.Constant(0.0)(layer.bias)

    def forward(self, x):
        x = x + self.drop_path(
            self.layer_scale_1.reshape([1, -1, 1, 1]) * self.attn(self.norm1(x))
        )
        return x + self.drop_path(
            self.layer_scale_2.reshape([1, -1, 1, 1]) * self.mlp(self.norm2(x))
        )


class MetaBlock(nn.Layer):
    def __init__(self, in_channels, out_channels, mlp_ratio, drop, drop_path):
        super().__init__()
        self.block = GASubBlock(in_channels, mlp_ratio, drop, drop_path)
        self.reduction = (
            nn.Conv2D(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.reduction.apply(_init_conv)

    def forward(self, x):
        return self.reduction(self.block(x))


class MidMetaNet(nn.Layer):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_channels,
        depth,
        mlp_ratio=8.0,
        drop=0.0,
        drop_path=0.0,
    ):
        super().__init__()
        if depth < 2 or mlp_ratio <= 1:
            raise ValueError("Translator depth must be >= 2 and mlp_ratio > 1.")
        rates = np.linspace(1e-2, drop_path, depth).tolist()
        channels = [in_channels] + [hidden_channels] * (depth - 1) + [out_channels]
        self.enc = nn.Sequential(
            *[
                MetaBlock(
                    channels[i],
                    channels[i + 1],
                    mlp_ratio,
                    drop,
                    rates[i] if i < depth - 1 else drop_path,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        return self.enc(x.reshape([b, t * c, h, w])).reshape([b, -1, c, h, w])


class PredictionBackbone(nn.Layer):
    """VAE and SimVP translator that produce the diffusion conditioning."""

    def __init__(
        self,
        shape_in,
        shape_out,
        hidden_spatial=32,
        hidden_temporal=512,
        spatial_depth=4,
        temporal_depth=8,
        mlp_ratio=8.0,
        drop=0.0,
        drop_path=0.0,
        last_activation="sigmoid",
    ):
        super().__init__()
        if tuple(shape_in[1:]) != tuple(shape_out[1:]):
            raise ValueError("Input and output frames must have the same C, H, W.")
        factor = 2 ** (spatial_depth // 2)
        if any(size % factor for size in shape_in[2:]):
            raise ValueError(
                "Frame height and width must be divisible by the VAE scale factor."
            )
        self.shape_in = tuple(shape_in)
        self.shape_out = tuple(shape_out)
        self.vae = VAE(shape_in[1], hidden_spatial, spatial_depth, last_activation)
        self.hid = MidMetaNet(
            shape_in[0] * hidden_spatial,
            2 * shape_out[0] * hidden_spatial,
            hidden_temporal,
            temporal_depth,
            mlp_ratio,
            drop,
            drop_path,
        )

    def forward(self, frames, encoder_noise=None, translator_noise=None):
        b, t, c, h, w = frames.shape
        mean, log_var = self.vae.encode(frames.reshape([b * t, c, h, w]))
        z = self.vae.sample_from_standard_normal(mean, log_var, encoder_noise)
        _, latent_c, latent_h, latent_w = z.shape
        z = z.reshape([b, t, latent_c, latent_h, latent_w])
        mean, log_var = paddle.chunk(self.hid(z), 2, axis=1)
        latent = self.vae.sample_from_standard_normal(mean, log_var, translator_noise)
        shape = [b * self.shape_out[0], latent_c, latent_h, latent_w]
        prediction = self.vae.decode(latent.reshape(shape))
        return prediction.reshape([b, *self.shape_out]), mean.reshape(shape)


class ChannelNorm(nn.Layer):
    """Official dimension-1 normalization, including its temporal use for 5D input.

    The learned gain broadcasts on the channel axis. For 5D temporal attention,
    the original normalizes over time, not over channels; keep this behavior
    for compatibility with the published checkpoint.
    """

    def __init__(self, dim):
        super().__init__()
        self.g = self.create_parameter(
            [1, dim, 1, 1], default_initializer=nn.initializer.Constant(1.0)
        )

    def forward(self, x):
        eps = 1e-5 if x.dtype == paddle.float32 else 1e-3
        variance = paddle.var(x, axis=1, unbiased=False, keepdim=True)
        mean = paddle.mean(x, axis=1, keepdim=True)
        return (x - mean) * paddle.rsqrt(variance + eps) * self.g


class PreNorm(nn.Layer):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = ChannelNorm(dim)

    def forward(self, x):
        return self.fn(self.norm(x))


class Residual(nn.Layer):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class Block(nn.Layer):
    def __init__(self, dim, dim_out, groups):
        super().__init__()
        self.proj = nn.Conv2D(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups if dim_out % groups == 0 else 1, dim_out)
        self.act = nn.Silu()

    def forward(self, x, scale_shift=None):
        x = self.norm(self.proj(x))
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResnetBlock(nn.Layer):
    def __init__(self, dim, dim_out, time_dim=None, groups=8):
        super().__init__()
        self.mlp = (
            nn.Sequential(nn.Silu(), nn.Linear(time_dim, 2 * dim_out))
            if time_dim is not None
            else None
        )
        self.block1 = Block(dim, dim_out, groups)
        self.block2 = Block(dim_out, dim_out, groups)
        self.res_conv = nn.Conv2D(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if self.mlp is not None and time_emb is not None:
            scale_shift = paddle.chunk(self.mlp(time_emb)[:, :, None, None], 2, axis=1)
        return self.block2(self.block1(x, scale_shift)) + self.res_conv(x)


class LinearSpatialAttention(nn.Layer):
    def __init__(self, dim, patch_size, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.patch_size = patch_size
        self.heads = heads
        self.dim_head = dim_head
        self.to_qkv = nn.Conv2D(dim, 3 * heads * dim_head, 1, bias_attr=False)
        self.to_out = nn.Sequential(
            nn.Conv2D(heads * dim_head, dim, 1), ChannelNorm(dim)
        )

    def forward(self, x):
        b, _, h, w = x.shape
        p = self.patch_size
        nh, nw = h // p, w // p
        q, k, v = [
            tensor.reshape([b, self.heads, self.dim_head, nh, p, nw, p])
            .transpose([0, 1, 3, 5, 2, 4, 6])
            .reshape([b, self.heads * nh * nw, self.dim_head, p * p])
            for tensor in paddle.chunk(self.to_qkv(x), 3, axis=1)
        ]
        q = F.softmax(q, axis=-2) * self.scale
        k = F.softmax(k, axis=-1)
        context = paddle.matmul(k, v, transpose_y=True)
        out = paddle.matmul(context, q, transpose_x=True)
        out = out.reshape([b, self.heads, nh, nw, self.dim_head, p, p])
        out = out.transpose([0, 1, 4, 2, 5, 3, 6]).reshape([b, -1, h, w])
        return self.to_out(out)


class QuadraticSpatialAttention(nn.Layer):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        self.dim_head = dim_head
        self.to_qkv = nn.Conv2D(dim, 3 * heads * dim_head, 1, bias_attr=False)
        self.to_out = nn.Sequential(nn.Conv2D(heads * dim_head, dim, 1))

    def forward(self, x):
        b, _, h, w = x.shape
        q, k, v = [
            tensor.reshape([b, self.heads, self.dim_head, h * w])
            for tensor in paddle.chunk(self.to_qkv(x), 3, axis=1)
        ]
        attention = F.softmax(
            paddle.matmul(q * self.scale, k, transpose_x=True), axis=-1
        )
        out = paddle.matmul(v, attention, transpose_y=True)
        return self.to_out(out.reshape([b, -1, h, w]))


class TemporalAttention(nn.Layer):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        self.dim_head = dim_head
        self.to_k = nn.Linear(dim, heads * dim_head, bias_attr=False)
        self.to_q = nn.Linear(dim, heads * dim_head, bias_attr=False)
        self.to_v = nn.Linear(dim, heads * dim_head, bias_attr=False)
        self.to_out = nn.Linear(heads * dim_head, dim)

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.transpose([0, 3, 4, 1, 2]).reshape([b, h * w, t, c])
        q, k, v = [
            layer(x)
            .reshape([b, h * w, t, self.heads, self.dim_head])
            .transpose([0, 1, 3, 2, 4])
            for layer in (self.to_q, self.to_k, self.to_v)
        ]
        attention = F.softmax(
            paddle.matmul(q * self.scale, k, transpose_y=True), axis=-1
        )
        out = paddle.matmul(attention, v).transpose([0, 1, 3, 2, 4])
        out = self.to_out(out.reshape([b, h * w, t, -1]))
        return out.reshape([b, h, w, t, c]).transpose([0, 3, 4, 1, 2])


class SinusoidalPosEmb(nn.Layer):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        frequencies = paddle.exp(
            paddle.arange(half, dtype="float32") * (-math.log(10000) / (half - 1))
        )
        embeddings = x[:, None].astype("float32") * frequencies[None, :]
        return paddle.concat([embeddings.sin(), embeddings.cos()], axis=-1)


class TimeMLP(nn.Layer):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, 4 * dim),
        )

    def forward(self, x):
        return self.mlp(x)


def spatial_attention(dim, patch_size, heads, dim_head):
    attention = (
        QuadraticSpatialAttention(dim, heads, dim_head)
        if patch_size is None
        else LinearSpatialAttention(dim, patch_size, heads, dim_head)
    )
    return Residual(PreNorm(dim, attention))


def temporal_attention(dim, heads, dim_head):
    return Residual(PreNorm(dim, TemporalAttention(dim, heads, dim_head)))


class DownBlock(nn.Layer):
    def __init__(
        self, dim, out_dim, time_dim, is_last, patch_size, groups, heads, dim_head
    ):
        super().__init__()
        self.block1 = ResnetBlock(2 * dim, dim, time_dim, groups)
        self.attn_spatial = spatial_attention(dim, patch_size, heads, dim_head)
        self.block2 = ResnetBlock(dim, dim, groups=groups)
        self.attn_temporal = temporal_attention(dim, heads, dim_head)
        self.last = (
            nn.Conv2D(dim, out_dim, 3, padding=1)
            if is_last
            else nn.Conv2D(dim, out_dim, 4, stride=2, padding=1)
        )

    def forward(self, x, time, cond):
        b, t, c, h, w = x.shape
        x = x.reshape([b * t, c, h, w])
        if cond is None:
            cond = paddle.zeros_like(x)
        time = time[:, None, :].tile([1, t, 1]).reshape([b * t, -1])
        x = self.block1(paddle.concat([x, cond], axis=1), time)
        spatial = self.attn_spatial(x)
        x = self.block2(spatial, time)
        temporal = self.attn_temporal(x.reshape([b, t, c, h, w]))
        temporal = temporal.reshape([b * t, c, h, w])
        out = self.last(temporal)
        return out.reshape([b, t, *out.shape[1:]]), spatial, temporal


class MidBlock(nn.Layer):
    def __init__(self, dim, time_dim, groups, heads, dim_head):
        super().__init__()
        self.block1 = ResnetBlock(dim, dim, time_dim, groups)
        self.qattn_spatial = spatial_attention(dim, None, heads, dim_head)
        self.block2 = ResnetBlock(dim, dim, time_dim, groups)
        self.qattn_time = temporal_attention(dim, heads, dim_head)
        self.block3 = ResnetBlock(dim, dim, time_dim, groups)

    def forward(self, x, time):
        b, t, c, h, w = x.shape
        time = time[:, None, :].tile([1, t, 1]).reshape([b * t, -1])
        x = self.block1(x.reshape([b * t, c, h, w]), time)
        x = self.block2(self.qattn_spatial(x), time)
        x = self.qattn_time(x.reshape([b, t, c, h, w])).reshape([b * t, c, h, w])
        return self.block3(x, time).reshape([b, t, c, h, w])


class UpBlock(nn.Layer):
    def __init__(
        self,
        dim,
        skip_dim,
        out_dim,
        time_dim,
        is_last,
        patch_size,
        groups,
        heads,
        dim_head,
    ):
        super().__init__()
        self.up = (
            nn.Conv2D(dim, dim, 3, padding=1)
            if is_last
            else nn.Conv2DTranspose(dim, dim, 4, stride=2, padding=1)
        )
        self.attn_spatial = spatial_attention(dim, patch_size, heads, dim_head)
        self.block1 = ResnetBlock(dim + skip_dim, dim, time_dim, groups)
        self.attn_temporal = temporal_attention(dim, heads, dim_head)
        self.block2 = ResnetBlock(dim + skip_dim, out_dim, time_dim, groups)

    def forward(self, x, time, spatial_skip, temporal_skip):
        b, t, c, h, w = x.shape
        time = time[:, None, :].tile([1, t, 1]).reshape([b * t, -1])
        x = self.up(x.reshape([b * t, c, h, w]))
        _, c, h, w = x.shape
        x = self.attn_temporal(x.reshape([b, t, c, h, w])).reshape([b * t, c, h, w])
        x = self.block1(paddle.concat([x, temporal_skip], axis=1), time)
        x = self.attn_spatial(x)
        x = self.block2(paddle.concat([x, spatial_skip], axis=1), time)
        return x.reshape([b, t, *x.shape[1:]])


class LatentDenoiser(nn.Layer):
    def __init__(
        self,
        in_channels=32,
        channel_multipliers=(1, 2, 4, 8),
        patch_size=16,
        groups=8,
        heads=4,
        dim_head=32,
        base_channels=64,
    ):
        super().__init__()
        self.time_mlp = TimeMLP(base_channels)
        channels = [in_channels] + [base_channels * m for m in channel_multipliers]
        depth = len(channel_multipliers)
        patches = (
            [None] * depth
            if patch_size is None
            else [patch_size // 2**i for i in range(depth)]
        )
        if patch_size is not None and any(p < 1 for p in patches):
            raise ValueError("patch_size is too small for the denoiser depth.")
        self.downs = nn.LayerList(
            [
                DownBlock(
                    channels[i],
                    channels[i + 1],
                    4 * base_channels,
                    i == depth - 1,
                    patches[i],
                    groups,
                    heads,
                    dim_head,
                )
                for i in range(depth)
            ]
        )
        self.ups = nn.LayerList(
            [
                UpBlock(
                    channels[i + 1],
                    channels[i],
                    channels[i],
                    4 * base_channels,
                    i == depth - 1,
                    patches[i],
                    groups,
                    heads,
                    dim_head,
                )
                for i in reversed(range(depth))
            ]
        )
        self.conditions = nn.LayerList(
            [
                nn.Conv2D(channels[i], channels[i + 1], 4, stride=2, padding=1)
                for i in range(depth)
            ]
        )
        if self.conditions:
            # Keep the deepest condition conv registered for published checkpoint
            # compatibility, but freeze it because forward never consumes its output.
            for param in self.conditions[-1].parameters():
                param.stop_gradient = True
        self.mid = MidBlock(channels[-1], 4 * base_channels, groups, heads, dim_head)

    def forward(self, x, time, conds=None, condition_mask=None):
        time = self.time_mlp(time)
        skips = []
        for i, down in enumerate(self.downs):
            # Mask at every resolution: masking only the initial conditioning
            # would leave biases from subsequent convolutions in the CFG path.
            condition = conds
            if condition is not None and condition_mask is not None:
                condition = condition * condition_mask
            x, spatial, temporal = down(x, time, condition)
            skips.append((spatial, temporal))
            if conds is not None and i < len(self.downs) - 1:
                conds = self.conditions[i](conds)
        x = self.mid(x, time)
        for up in self.ups:
            x = up(x, time, *skips.pop())
        return x


def extract(values, time, ndim):
    return paddle.gather(values, time).reshape([-1] + [1] * (ndim - 1))


class STLDM(base.Arch):
    """Spatio-temporal latent diffusion model for radar nowcasting.

    Frames use layout [batch, time, channel, height, width] and the
    normalization used by the corresponding checkpoint. The default shape
    and network sizes match the official HKO 128x128 checkpoint.

    An additional ``target`` tensor in the input dictionary requests the four
    joint-training losses instead of a forecast. This permits standard
    SupervisedConstraint / FunctionalLoss training and forecast validation
    with the same model and checkpoint. The target is a future radar sequence.

    Args:
        input_keys (tuple): Input frame key. Defaults to ("input",).
        output_keys (tuple): Prediction key and, optionally, backbone prediction
            key. Defaults to ("prediction",).
        shape_in (tuple): Input sequence shape (T, C, H, W).
        shape_out (tuple): Output sequence shape (T, C, H, W).
        hidden_spatial (int): VAE latent channels. Defaults to 32.
        hidden_temporal (int): Translator hidden channels. Defaults to 512.
        spatial_depth (int): Even VAE depth. Defaults to 4.
        temporal_depth (int): Translator depth. Defaults to 8.
        channel_multipliers (tuple): Denoiser channel multipliers.
        base_channels (int): Denoiser base width. Defaults to 64.
        patch_size (int | None): Linear spatial attention patch size, or None
            for quadratic attention. Defaults to 16.
        groups (int): Denoiser GroupNorm groups. Defaults to 8.
        heads (int): Attention heads. Defaults to 4.
        dim_head (int): Attention head dimension. Defaults to 32.
        mlp_ratio (float): Translator MLP expansion. Defaults to 8.0.
        drop (float): Translator dropout. Defaults to 0.0.
        drop_path (float): Translator final stochastic depth rate. Defaults to 0.0.
        last_activation (str): VAE decoder activation, "sigmoid" or "none".
        timesteps (int): Diffusion training timesteps. Defaults to 50.
        sampling_timesteps (int): DDIM steps used by forward. Defaults to 20.
        objective (str): Diffusion objective, "pred_v", "pred_noise" or "pred_x0".
        beta_schedule (str): "sigmoid", "cosine" or "linear".
        guidance_strength (float | None): Official CFG coefficient s in
            (1+s)*conditional - s*unconditional. None disables CFG.
        ddim_sampling_eta (float): DDIM stochasticity. Defaults to 0.0.
    """

    def __init__(
        self,
        input_keys=("input",),
        output_keys=("prediction",),
        shape_in=(5, 1, 128, 128),
        shape_out=(20, 1, 128, 128),
        hidden_spatial=32,
        hidden_temporal=512,
        spatial_depth=4,
        temporal_depth=8,
        channel_multipliers=(1, 2, 4, 8),
        base_channels=64,
        patch_size=16,
        groups=8,
        heads=4,
        dim_head=32,
        mlp_ratio=8.0,
        drop=0.0,
        drop_path=0.0,
        last_activation="sigmoid",
        timesteps=50,
        sampling_timesteps=20,
        objective="pred_v",
        beta_schedule="sigmoid",
        guidance_strength=1.0,
        ddim_sampling_eta=0.0,
    ):
        super().__init__()
        if len(input_keys) != 1 or len(output_keys) not in (1, 2):
            raise ValueError("STLDM expects one input key and one or two output keys.")
        if objective not in ("pred_v", "pred_noise", "pred_x0"):
            raise ValueError("Unknown diffusion objective: " + objective)
        if not 1 <= sampling_timesteps <= timesteps:
            raise ValueError("sampling_timesteps must be in [1, timesteps].")
        if base_channels < 4 or base_channels % 2:
            raise ValueError("base_channels must be even and >= 4.")
        if not 0 <= ddim_sampling_eta <= 1:
            raise ValueError("ddim_sampling_eta must be in [0, 1].")
        self.input_keys = tuple(input_keys)
        self.output_keys = tuple(output_keys)
        self.num_timesteps = timesteps
        self.sampling_timesteps = sampling_timesteps
        self.objective = objective
        self.guidance_strength = guidance_strength
        self.ddim_sampling_eta = ddim_sampling_eta
        self.backbone = PredictionBackbone(
            shape_in,
            shape_out,
            hidden_spatial,
            hidden_temporal,
            spatial_depth,
            temporal_depth,
            mlp_ratio,
            drop,
            drop_path,
            last_activation,
        )
        self.diff_unet = LatentDenoiser(
            hidden_spatial,
            channel_multipliers,
            patch_size,
            groups,
            heads,
            dim_head,
            base_channels,
        )
        latent_shape = [s // 2 ** (spatial_depth // 2) for s in shape_in[2:]]
        scale = 2 ** (len(channel_multipliers) - 1)
        if any(size % scale for size in latent_shape):
            raise ValueError(
                "Latent resolution must be divisible by the denoiser scale factor."
            )
        if patch_size is not None and any(size % patch_size for size in latent_shape):
            raise ValueError("Latent resolution must be divisible by patch_size.")
        self._register_schedule(timesteps, beta_schedule)

    def _register_schedule(self, steps, schedule):
        time = np.linspace(0, 1, steps + 1, dtype="float64")
        if schedule == "sigmoid":
            # Endpoints are FP32 scalars in the published implementation.
            start = np.float32(1 / (1 + np.exp(3.0)))
            end = np.float32(1 / (1 + np.exp(-3.0)))
            alpha = (end - 1 / (1 + np.exp(-(time * 6 - 3)))) / (end - start)
            alpha = alpha / alpha[0]
            betas = np.clip(1 - alpha[1:] / alpha[:-1], 0, 0.999)
        elif schedule == "cosine":
            alpha = np.cos((time + 0.008) / 1.008 * np.pi * 0.5) ** 2
            alpha /= alpha[0]
            betas = np.clip(1 - alpha[1:] / alpha[:-1], 0, 0.999)
        elif schedule == "linear":
            betas = np.linspace(1000 / steps * 0.0001, 1000 / steps * 0.02, steps)
        else:
            raise ValueError("Unknown beta schedule: " + schedule)
        if not np.all((betas > 0) & (betas < 1)):
            raise ValueError("Schedule betas must be in (0, 1); increase timesteps.")
        alphas = 1 - betas
        cumulative = np.cumprod(alphas)
        previous = np.concatenate([np.ones(1), cumulative[:-1]])
        posterior = betas * (1 - previous) / (1 - cumulative)
        snr = cumulative / (1 - cumulative)
        weights = {
            "pred_noise": np.ones_like(snr),
            "pred_x0": snr,
            "pred_v": snr / (snr + 1),
        }
        buffers = {
            "betas": betas,
            "alphas_cumprod": cumulative,
            "alphas_cumprod_prev": previous,
            "sqrt_alphas_cumprod": np.sqrt(cumulative),
            "sqrt_one_minus_alphas_cumprod": np.sqrt(1 - cumulative),
            "log_one_minus_alphas_cumprod": np.log(1 - cumulative),
            "sqrt_recip_alphas_cumprod": np.sqrt(1 / cumulative),
            "sqrt_recipm1_alphas_cumprod": np.sqrt(1 / cumulative - 1),
            "posterior_variance": posterior,
            "posterior_log_variance_clipped": np.log(np.maximum(posterior, 1e-20)),
            "posterior_mean_coef1": betas * np.sqrt(previous) / (1 - cumulative),
            "posterior_mean_coef2": (1 - previous) * np.sqrt(alphas) / (1 - cumulative),
            "loss_weight": weights[self.objective],
        }
        for name, value in buffers.items():
            self.register_buffer(name, paddle.to_tensor(value.astype("float32")))

    def model_predictions(self, x, time, cond):
        output = self.diff_unet(x, time, cond)
        if self.guidance_strength is not None:
            unconditional = self.diff_unet(x, time)
            output = output + self.guidance_strength * (output - unconditional)
        alpha = extract(self.sqrt_alphas_cumprod, time, x.ndim)
        sigma = extract(self.sqrt_one_minus_alphas_cumprod, time, x.ndim)
        if self.objective == "pred_v":
            start = alpha * x - sigma * output
        elif self.objective == "pred_x0":
            start = output
        else:
            start = (x - sigma * output) / alpha
        noise = (
            extract(self.sqrt_recip_alphas_cumprod, time, x.ndim) * x - start
        ) / extract(self.sqrt_recipm1_alphas_cumprod, time, x.ndim)
        if self.objective == "pred_noise":
            noise = output
        return noise, start

    def compute_losses(
        self,
        frames,
        targets,
        time=None,
        noise=None,
        condition_mask=None,
        backbone_noises=None,
        reconstruction_noise=None,
    ):
        """Official joint VAE, translator, diffusion and prior objectives.

        Optional noise tensors and timesteps make comparisons reproducible
        across frameworks. Conditioning dropout is sampled once per batch,
        as in the reference implementation.
        """
        if frames.ndim != 5 or tuple(frames.shape[1:]) != self.backbone.shape_in:
            raise ValueError("Expected frames with shape [B, *shape_in].")
        if targets.ndim != 5 or tuple(targets.shape[1:]) != self.backbone.shape_out:
            raise ValueError("Expected targets with shape [B, *shape_out].")
        if targets.shape[0] != frames.shape[0]:
            raise ValueError("Input and target batch sizes must match.")
        batch = frames.shape[0]
        if backbone_noises is None:
            backbone_noises = (None,) * 4
        _, cond = self.backbone(frames, *backbone_noises[:2])
        latent_shape = [batch, self.backbone.shape_out[0], *cond.shape[1:]]
        latent, _ = self.backbone.vae.encode(targets.reshape([-1, *targets.shape[2:]]))
        latent = latent.reshape(latent_shape)
        clean = latent.detach()
        if time is None:
            time = paddle.randint(0, self.num_timesteps, [batch], dtype="int64")
        if noise is None:
            noise = paddle.randn_like(clean)
        if condition_mask is None:
            condition_mask = (paddle.rand([1]) < 0.85).astype(cond.dtype)
        alpha = extract(self.sqrt_alphas_cumprod, time, clean.ndim)
        sigma = extract(self.sqrt_one_minus_alphas_cumprod, time, clean.ndim)
        noisy = alpha * clean + sigma * noise
        prediction = self.diff_unet(noisy, time, cond, condition_mask)
        if self.objective == "pred_v":
            target = alpha * noise - sigma * clean
        elif self.objective == "pred_x0":
            target = clean
        else:
            target = noise
        diffusion = F.mse_loss(prediction, target, reduction="none")
        diffusion = diffusion.mean(axis=list(range(1, diffusion.ndim)))
        diffusion = (diffusion * paddle.gather(self.loss_weight, time)).mean()
        prediction, _ = self.backbone(frames, *backbone_noises[2:])
        backbone_loss = F.mse_loss(prediction, targets)
        sequence = paddle.concat([frames, targets], axis=1)
        sequence = sequence.reshape([-1, *frames.shape[2:]])
        mean, log_var = self.backbone.vae.encode(sequence)
        reconstruction = self.backbone.vae.decode(
            self.backbone.vae.sample_from_standard_normal(
                mean, log_var, reconstruction_noise
            )
        )
        reconstruction_loss = F.mse_loss(reconstruction, sequence)
        reconstruction_loss += 1e-6 * self.backbone.vae.kl_from_standard_normal(
            mean, log_var
        )
        prior_mean = self.sqrt_alphas_cumprod[-1] * latent
        prior_log_var = 2 * paddle.log(self.sqrt_one_minus_alphas_cumprod[-1])
        prior_loss = self.backbone.vae.kl_from_standard_normal(
            prior_mean, prior_log_var
        )
        return {
            "recon_loss": reconstruction_loss,
            "mu_loss": backbone_loss,
            "diff_loss": diffusion,
            "prior_loss": prior_loss,
        }

    def ddim_sample(
        self,
        shape,
        cond,
        initial_noise=None,
        sampling_noises=None,
        return_all_timesteps=False,
    ):
        # The reference constructs this linspace in FP32 and truncates to int.
        times = (
            np.linspace(
                -1, self.num_timesteps - 1, self.sampling_timesteps + 1, dtype="float32"
            )
            .astype("int64")[::-1]
            .tolist()
        )
        x = paddle.randn(shape) if initial_noise is None else initial_noise
        history = [x] if return_all_timesteps else None
        for i, (time, next_time) in enumerate(zip(times[:-1], times[1:])):
            noise, start = self.model_predictions(
                x, paddle.full([shape[0]], time, dtype="int64"), cond
            )
            if next_time < 0:
                x = start
            else:
                alpha = self.alphas_cumprod[time]
                alpha_next = self.alphas_cumprod[next_time]
                sigma = self.ddim_sampling_eta * paddle.sqrt(
                    (1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)
                )
                coefficient = paddle.sqrt(1 - alpha_next - sigma.square())
                x = start * paddle.sqrt(alpha_next) + coefficient * noise
                if self.ddim_sampling_eta:
                    step_noise = (
                        paddle.randn_like(x)
                        if sampling_noises is None
                        else sampling_noises[i]
                    )
                    x = x + sigma * step_noise
            if history is not None:
                history.append(x)
        return paddle.stack(history, axis=1) if history is not None else x

    @paddle.no_grad()
    def sample(
        self,
        frames,
        encoder_noise=None,
        translator_noise=None,
        initial_noise=None,
        sampling_noises=None,
    ):
        if frames.ndim != 5 or tuple(frames.shape[1:]) != self.backbone.shape_in:
            raise ValueError("Expected frames with shape [B, *shape_in].")
        baseline, cond = self.backbone(frames, encoder_noise, translator_noise)
        batch = frames.shape[0]
        shape = [batch, self.backbone.shape_out[0], *cond.shape[1:]]
        latent = self.ddim_sample(shape, cond, initial_noise, sampling_noises)
        frames = self.backbone.vae.decode(latent.reshape([-1, *cond.shape[1:]]))
        return frames.reshape([batch, *self.backbone.shape_out]), baseline

    def forward(self, x):
        if self._input_transform is not None:
            x = self._input_transform(x)
        if "target" in x:
            out = self.compute_losses(x[self.input_keys[0]], x["target"])
        else:
            prediction, baseline = self.sample(
                x[self.input_keys[0]],
                x.get("encoder_noise"),
                x.get("translator_noise"),
                x.get("initial_noise"),
                x.get("sampling_noises"),
            )
            out = {self.output_keys[0]: prediction}
            if len(self.output_keys) == 2:
                out[self.output_keys[1]] = baseline
        if self._output_transform is not None:
            out = self._output_transform(x, out)
        return out
