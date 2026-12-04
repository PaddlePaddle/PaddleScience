from __future__ import annotations

from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F


class DeterministicBackbone(nn.Layer):
    def __init__(
        self,
        *,
        n_features: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        horizon_steps: int = 4,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.d_model = int(d_model)
        self.horizon_steps = int(horizon_steps)

        self.input_proj = nn.Linear(self.n_features, self.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            normalize_before=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(num_layers))

        self.head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 2 * self.horizon_steps),
        )

    def forward(self, x: paddle.Tensor) -> Tuple[paddle.Tensor, paddle.Tensor]:
        h = self.input_proj(x)
        h = self.encoder(h)
        h_last = h[:, -1, :]
        y = self.head(h_last).reshape([x.shape[0], self.horizon_steps, 2])
        return y, h_last


class GeometryHead(nn.Layer):
    def __init__(self, *, d_model: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), 3),
        )

    def forward(self, h: paddle.Tensor) -> paddle.Tensor:
        p = self.net(h)
        l11_raw = p[:, 0]
        l21 = p[:, 1]
        l22_raw = p[:, 2]

        l11 = F.softplus(l11_raw, beta=1.0) + 1e-6
        l22 = F.softplus(l22_raw, beta=1.0) + 1e-6
        zeros = paddle.zeros_like(l11)
        l = paddle.stack(
            [paddle.stack([l11, zeros], axis=-1), paddle.stack([l21, l22], axis=-1)],
            axis=-2,
        )
        sigma = paddle.matmul(l, paddle.transpose(l, [0, 2, 1]))
        det = paddle.clamp(paddle.linalg.det(sigma), min=1e-12)
        sigma_tilde = sigma / paddle.sqrt(det).reshape([-1, 1, 1])
        return sigma_tilde


class GeometryHeadMulti(nn.Layer):
    def __init__(self, *, d_model: int, horizon_steps: int, hidden: int = 128) -> None:
        super().__init__()
        self.horizon_steps = int(horizon_steps)
        self.net = nn.Sequential(
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), 3 * self.horizon_steps),
        )

    def forward(self, h: paddle.Tensor) -> paddle.Tensor:
        p = self.net(h).reshape([h.shape[0], self.horizon_steps, 3])
        l11_raw = p[:, :, 0]
        l21 = p[:, :, 1]
        l22_raw = p[:, :, 2]

        l11 = F.softplus(l11_raw, beta=1.0) + 1e-6
        l22 = F.softplus(l22_raw, beta=1.0) + 1e-6
        zeros = paddle.zeros_like(l11)
        l = paddle.stack(
            [paddle.stack([l11, zeros], axis=-1), paddle.stack([l21, l22], axis=-1)],
            axis=-2,
        )
        sigma = paddle.matmul(l, paddle.transpose(l, [0, 1, 3, 2]))
        det = paddle.clamp(paddle.linalg.det(sigma), min=1e-12)
        sigma_tilde = sigma / paddle.sqrt(det).reshape([h.shape[0], self.horizon_steps, 1, 1])
        return sigma_tilde


def path_mse_loss(y_true: paddle.Tensor, y_pred: paddle.Tensor) -> paddle.Tensor:
    return paddle.mean((y_true - y_pred) ** 2)


def geo_nll_loss(residual: paddle.Tensor, sigma_tilde: paddle.Tensor) -> paddle.Tensor:
    inv = paddle.linalg.inv(sigma_tilde)
    r = residual.unsqueeze(-2)
    out = paddle.matmul(paddle.matmul(r, inv), paddle.transpose(r, [0, 2, 1])).squeeze(-1).squeeze(-1)
    return paddle.mean(out)


def geo_nll_loss_multi(residual: paddle.Tensor, sigma_tilde: paddle.Tensor) -> paddle.Tensor:
    if residual.ndim != 3:
        raise ValueError("residual must be (B, H, 2)")
    if sigma_tilde.ndim != 4:
        raise ValueError("sigma_tilde must be (B, H, 2, 2)")
    inv = paddle.linalg.inv(sigma_tilde)
    r = residual.unsqueeze(-2)
    out = paddle.matmul(paddle.matmul(r, inv), paddle.transpose(r, [0, 1, 3, 2])).squeeze(-1).squeeze(-1)
    return paddle.mean(out)


@paddle.no_grad()
def anisotropic_residual(residual: paddle.Tensor, sigma_tilde: paddle.Tensor) -> paddle.Tensor:
    inv = paddle.linalg.inv(sigma_tilde)
    r = residual.unsqueeze(-2)
    val = paddle.matmul(paddle.matmul(r, inv), paddle.transpose(r, [0, 2, 1])).squeeze(-1).squeeze(-1)
    return paddle.sqrt(paddle.clamp(val, min=0.0))


@paddle.no_grad()
def anisotropic_residual_multi(residual: paddle.Tensor, sigma_tilde: paddle.Tensor) -> paddle.Tensor:
    if residual.ndim != 3:
        raise ValueError("residual must be (B, H, 2)")
    if sigma_tilde.ndim != 4:
        raise ValueError("sigma_tilde must be (B, H, 2, 2)")
    inv = paddle.linalg.inv(sigma_tilde)
    r = residual.unsqueeze(-2)
    val = paddle.matmul(paddle.matmul(r, inv), paddle.transpose(r, [0, 1, 3, 2])).squeeze(-1).squeeze(-1)
    return paddle.sqrt(paddle.clamp(val, min=0.0))


@dataclass
class ACIState:
    alpha_t: float
    q_t: float


class ConformalScalerACI:
    def __init__(
        self,
        *,
        alpha: float = 0.1,
        eta: float = 0.01,
        window: int = 2048,
        initial_q: float = 1.0,
        alpha_min: float | None = None,
        alpha_max: float | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        if eta <= 0:
            raise ValueError("eta must be > 0")
        if window < 10:
            raise ValueError("window must be >= 10")

        self.alpha = float(alpha)
        self.eta = float(eta)
        self.window = int(window)

        a_min = float(alpha_min) if alpha_min is not None else 1e-4
        a_max = float(alpha_max) if alpha_max is not None else 0.9999
        if not (0.0 < a_min < 1.0) or not (0.0 < a_max < 1.0):
            raise ValueError("alpha_min/alpha_max must be in (0, 1)")
        if a_min >= a_max:
            raise ValueError("alpha_min must be < alpha_max")
        self.alpha_min = float(np.clip(a_min, 1e-4, 0.9999))
        self.alpha_max = float(np.clip(a_max, 1e-4, 0.9999))

        from collections import deque

        self.scores: Deque[float] = deque(maxlen=self.window)
        self.state = ACIState(alpha_t=float(alpha), q_t=float(initial_q))

    def update(self, r_t: float) -> ACIState:
        err_t = 1.0 if float(r_t) > float(self.state.q_t) else 0.0
        alpha_next = float(self.state.alpha_t + self.eta * (self.alpha - err_t))
        alpha_next = float(np.clip(alpha_next, float(self.alpha_min), float(self.alpha_max)))

        self.scores.append(float(r_t))

        if len(self.scores) < 2:
            q_next = float(self.state.q_t)
        else:
            q_next = float(np.quantile(np.asarray(self.scores, dtype=np.float64), 1.0 - alpha_next))
            q_next = max(q_next, 1e-6)

        self.state = ACIState(alpha_t=alpha_next, q_t=q_next)
        return self.state

    def ellipse_params(self, *, center_xy: np.ndarray, sigma_tilde: np.ndarray) -> Dict[str, np.ndarray]:
        c = np.asarray(center_xy, dtype=np.float64).reshape(2)
        s = np.asarray(sigma_tilde, dtype=np.float64).reshape(2, 2)
        return {"center": c, "sigma_tilde": s, "q": np.asarray(self.state.q_t, dtype=np.float64)}

    def contains(self, *, y_xy: np.ndarray, center_xy: np.ndarray, sigma_tilde: np.ndarray) -> bool:
        y = np.asarray(y_xy, dtype=np.float64).reshape(2)
        c = np.asarray(center_xy, dtype=np.float64).reshape(2)
        s = np.asarray(sigma_tilde, dtype=np.float64).reshape(2, 2)
        inv = np.linalg.inv(s)
        d = y - c
        val = float(d.T @ inv @ d)
        return val <= float(self.state.q_t**2)


class ConformalScalerACIMulti:
    def __init__(
        self,
        *,
        horizon_steps: int,
        alpha: float = 0.1,
        eta: float = 0.01,
        window: int = 2048,
        initial_q: float = 1.0,
    ) -> None:
        self.horizon_steps = int(horizon_steps)
        self.scalers = [
            ConformalScalerACI(alpha=alpha, eta=eta, window=window, initial_q=initial_q)
            for _ in range(self.horizon_steps)
        ]

    def update(self, r_t: np.ndarray) -> Tuple[ACIState, ...]:
        r = np.asarray(r_t, dtype=np.float64).reshape(self.horizon_steps)
        states = []
        for h in range(self.horizon_steps):
            states.append(self.scalers[h].update(float(r[h])))
        return tuple(states)

    def q(self) -> np.ndarray:
        return np.asarray([s.state.q_t for s in self.scalers], dtype=np.float64)

    def alpha_t(self) -> np.ndarray:
        return np.asarray([s.state.alpha_t for s in self.scalers], dtype=np.float64)
