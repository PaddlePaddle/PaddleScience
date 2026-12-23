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
#
# refs:
#   - https://github.com/pytorch/pytorch/blob/main/torch/optim/lbfgs.py
#   - https://github.com/PaddlePaddle/Paddle/blob/develop/python/paddle/optimizer/lbfgs.py

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import NoReturn

import paddle
from packaging import version
from paddle.base import framework
from paddle.optimizer import Optimizer
from paddle.optimizer.lr import LRScheduler

if TYPE_CHECKING:
    from collections.abc import Sequence

    from paddle import Tensor


__all__ = ["LBFGS"]

# Paddle PR #75717 (commit a02d1aa31f, 2025-10-13) switched 1D CUDA paddle.dot
# from non-deterministic Eigen atomicAdd reduction to cuBLAS CUDOT, first
# released in Paddle 3.3.0 (not present in 3.2.x).
_MIN_CUBLAS_DOT_VERSION = version.Version("3.3.0.dev20251014")


def _has_cublas_dot() -> bool:
    """Return True when the installed Paddle build includes deterministic cuBLAS dot."""
    return version.Version(paddle.__version__) >= _MIN_CUBLAS_DOT_VERSION


_USE_PADDLE_DOT = _has_cublas_dot()


def _dot(x: Tensor, y: Tensor) -> Tensor:
    """Compute 1D inner product using paddle.dot when deterministic cuBLAS dot is available."""
    if _USE_PADDLE_DOT:
        return paddle.dot(x, y)
    return (x * y).sum(axis=-1)


def _cubic_interpolate(x1, f1, g1, x2, f2, g2, bounds=None):
    """Compute cubic interpolation minimizer between (x1, f1, g1) and (x2, f2, g2)."""
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    else:
        xmin_bound, xmax_bound = (x1, x2) if x1 <= x2 else (x2, x1)

    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1**2 - g1 * g2
    if d2_square >= 0:
        d2 = d2_square.sqrt()
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(min_pos, xmin_bound), xmax_bound)
    else:
        return (xmin_bound + xmax_bound) / 2.0


def _strong_wolfe(
    obj_func,
    x,
    t,
    d,
    f,
    g,
    gtd,
    c1=1e-4,
    c2=0.9,
    tolerance_change=1e-9,
    max_ls=25,
):
    """Perform strong Wolfe line search with bracketing and cubic-interpolation zoom."""
    d_norm = d.abs().max()
    g = g.clone()
    # Evaluate objective and gradient using initial step
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = _dot(g_new, d)

    # Bracket an interval containing a point satisfying the Wolfe criteria
    t_prev, f_prev, g_prev, gtd_prev = 0, f, g, gtd
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [g_prev, g_new.clone()]
            bracket_gtd = [gtd_prev, gtd_new]
            break

        if abs(gtd_new) <= -c2 * gtd:
            bracket = [t]
            bracket_f = [f_new]
            bracket_g = [g_new]
            done = True
            break

        if gtd_new >= 0:
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [g_prev, g_new.clone()]
            bracket_gtd = [gtd_prev, gtd_new]
            break

        # Interpolate
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate(
            t_prev,
            f_prev,
            gtd_prev,
            t,
            f_new,
            gtd_new,
            bounds=(min_step, max_step),
        )

        # Next step
        t_prev = tmp
        f_prev = f_new
        g_prev = g_new.clone()
        gtd_prev = gtd_new
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = _dot(g_new, d)
        ls_iter += 1

    # Reached max number of iterations (or non-positive budget)
    if ls_iter >= max_ls:
        bracket = [0, t]
        bracket_f = [f, f_new]
        bracket_g = [g, g_new]

    # Zoom phase: refine bracket until Wolfe conditions hold or budget ends
    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break

        t = _cubic_interpolate(
            bracket[0],
            bracket_f[0],
            bracket_gtd[0],
            bracket[1],
            bracket_f[1],
            bracket_gtd[1],
        )

        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                if abs(t - max(bracket)) < abs(t - min(bracket)):
                    t = max(bracket) - eps
                else:
                    t = min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False

        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = _dot(g_new, d)
        ls_iter += 1

        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]:
            bracket[high_pos] = t
            bracket_f[high_pos] = f_new
            bracket_g[high_pos] = g_new.clone()
            bracket_gtd[high_pos] = gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos] = bracket[low_pos]
                bracket_f[high_pos] = bracket_f[low_pos]
                bracket_g[high_pos] = bracket_g[low_pos]
                bracket_gtd[high_pos] = bracket_gtd[low_pos]

            bracket[low_pos] = t
            bracket_f[low_pos] = f_new
            bracket_g[low_pos] = g_new.clone()
            bracket_gtd[low_pos] = gtd_new

    t = bracket[low_pos]
    f_new = bracket_f[low_pos]
    g_new = bracket_g[low_pos]
    return f_new, g_new, t, ls_func_evals


class LBFGS(Optimizer):
    """L-BFGS quasi-Newton optimizer aligned with PyTorch ``torch.optim.LBFGS``.

    Args:
        learning_rate (float | LRScheduler, optional): Learning rate.
            Defaults to 1.0.
        max_iter (int, optional): Maximum number of iterations per optimization
            step. Defaults to 20.
        max_eval (int | None, optional): Maximum number of function evaluations
            per optimization step. Defaults to None (uses ``max_iter * 5 // 4``).
        tolerance_grad (float, optional): Termination tolerance on first-order
            optimality. Defaults to 1e-7.
        tolerance_change (float, optional): Termination tolerance on function
            value or parameter changes. Defaults to 1e-9.
        history_size (int, optional): Update history size. Defaults to 100.
        line_search_fn (str | None, optional): Either ``'strong_wolfe'`` or
            ``None``. Defaults to None.
        parameters (Sequence[Tensor] | Sequence[dict] | None, optional):
            Parameters to optimize. Defaults to None.
        maximize (bool, optional): Maximize the objective instead of minimizing.
            Defaults to False.
        name (str | None, optional): Optional optimizer name. Defaults to None.
    """

    def __init__(
        self,
        learning_rate: float | LRScheduler = 1.0,
        max_iter: int = 20,
        max_eval: int | None = None,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        history_size: int = 100,
        line_search_fn: str | None = None,
        parameters: Sequence[Tensor] | Sequence[dict[str, Any]] | None = None,
        maximize: bool = False,
        name: str | None = None,
    ) -> None:
        if isinstance(learning_rate, LRScheduler):
            init_lr: float | LRScheduler = learning_rate
        else:
            init_lr = float(learning_rate)
            if not 0.0 <= init_lr:
                raise ValueError(f"Invalid learning rate: {learning_rate}")

        if max_eval is None:
            max_eval = max_iter * 5 // 4

        self.max_iter = max_iter
        self.max_eval = max_eval
        self.tolerance_grad = tolerance_grad
        self.tolerance_change = tolerance_change
        self.history_size = history_size
        self.line_search_fn = line_search_fn
        self.maximize = maximize

        # Reject multi-group or per-group option dicts before super().__init__
        # mutates parameter optimize_attr/regularizer fields.
        if parameters is not None and not isinstance(parameters, (paddle.Tensor, dict)):
            parameters = list(parameters)
            if parameters and isinstance(parameters[0], dict):
                if len(parameters) != 1 or set(parameters[0].keys()) != {"params"}:
                    raise ValueError(
                        "LBFGS doesn't support per-parameter options (parameter groups)"
                    )

        self.state: dict[str, Any] = {}

        super().__init__(
            learning_rate=init_lr,
            parameters=parameters,
            name=name,
        )

        if self._parameter_list is None:
            self._params: list[Tensor] = []
        elif self._parameter_list and isinstance(self._parameter_list[0], dict):
            self._params = list(self._param_groups[0]["params"])
        else:
            self._params = list(self._parameter_list)

    @framework.non_static_only
    def clear_grad(self, set_to_zero: bool = True) -> None:
        """Clear gradients for all managed parameters, including empty parameter lists."""
        for p in self._params:
            if not p.stop_gradient:
                p.clear_gradient(set_to_zero)

    def state_dict(self) -> dict[str, Any]:
        """Return the optimizer state dictionary (including LR scheduler state if used)."""
        state_dict: dict[str, Any] = {"state": dict(self.state)}
        if isinstance(self._learning_rate, LRScheduler):
            state_dict["LR_Scheduler"] = self._learning_rate.state_dict()
        return state_dict

    def set_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state (and LR scheduler state if present)."""
        if isinstance(self._learning_rate, LRScheduler):
            lr_state_dict = state_dict.get("LR_Scheduler")
            if lr_state_dict is not None:
                self._learning_rate.set_state_dict(lr_state_dict)

        target_place = self._params[0].place if self._params else None

        def _restore_tensor(t: Tensor) -> Tensor:
            detached = t.detach()
            if target_place is not None and detached.place != target_place:
                return detached.to(target_place)
            return detached.clone()

        restored: dict[str, Any] = {}
        for k, v in state_dict.get("state", {}).items():
            if isinstance(v, paddle.Tensor):
                restored[k] = _restore_tensor(v)
            elif isinstance(v, list):
                restored[k] = [
                    _restore_tensor(item) if isinstance(item, paddle.Tensor) else item
                    for item in v
                ]
            else:
                restored[k] = v
        self.state = restored

    load_state_dict = set_state_dict

    def _gather_flat_grad(self) -> Tensor:
        views = []
        for p in self._params:
            if p.grad is None:
                view = paddle.zeros_like(p).reshape([-1])
            elif p.grad.is_selected_rows():
                raise TypeError("LBFGS does not support SelectedRows sparse gradients.")
            else:
                view = p.grad.reshape([-1])
            if paddle.is_complex(view):
                view = paddle.as_real(view).reshape([-1])
            views.append(view)
        flat_grad = paddle.concat(views, axis=0)
        if self.maximize:
            flat_grad = flat_grad.neg()
        return flat_grad

    def _add_grad(self, step_size: float | Tensor, update: Tensor) -> None:
        offset = 0
        for p in self._params:
            target = paddle.as_real(p) if paddle.is_complex(p) else p
            numel = math.prod(target.shape)
            target.add_(
                update[offset : offset + numel].reshape(target.shape) * step_size
            )
            offset += numel
        expected = math.prod(update.shape)
        if offset != expected:
            raise AssertionError(f"Expected offset {offset} to equal {expected}")

    def _clone_param(self) -> list[Tensor]:
        return [p.clone() for p in self._params]

    def _set_param(self, params_data: list[Tensor]) -> None:
        for p, pdata in zip(self._params, params_data):
            paddle.assign(pdata, p)

    def _directional_evaluate(
        self,
        closure: Callable[[], Tensor],
        x: list[Tensor],
        alpha: float | Tensor,
        d: Tensor,
    ) -> tuple[float, Tensor]:
        self._add_grad(alpha, d)
        loss = float(closure())
        if self.maximize:
            loss = -loss
        flat_grad = self._gather_flat_grad()
        self._set_param(x)
        return loss, flat_grad

    @framework.non_static_only
    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        """Perform a single optimization step.

        Args:
            closure (Callable[[], Tensor]): A closure that reevaluates the model
                and returns the loss.

        Returns:
            Tensor: The initial loss returned by ``closure`` before updates.
        """
        with paddle.no_grad():
            closure = paddle.enable_grad()(closure)

            if len(self._params) == 0:
                return closure()

            lr = float(self.get_lr())
            max_iter = self.max_iter
            max_eval = self.max_eval
            tolerance_grad = self.tolerance_grad
            tolerance_change = self.tolerance_change
            line_search_fn = self.line_search_fn
            history_size = self.history_size
            maximize = self.maximize

            state = self.state
            state.setdefault("func_evals", 0)
            state.setdefault("n_iter", 0)

            # Evaluate initial f(x) and df/dx
            orig_loss = closure()
            loss = -float(orig_loss) if maximize else float(orig_loss)
            current_evals = 1
            state["func_evals"] += 1

            flat_grad = self._gather_flat_grad()
            opt_cond = (
                math.prod(flat_grad.shape) == 0
                or flat_grad.abs().max() <= tolerance_grad
            )

            if opt_cond:
                return orig_loss

            # Tensors cached in state
            d = state.get("d")
            alpha = state.get("alpha")
            old_yk = state.get("old_yk")
            old_sk = state.get("old_sk")
            ro = state.get("ro")
            H_diag = state.get("H_diag")
            prev_flat_grad = state.get("prev_flat_grad")
            prev_loss = state.get("prev_loss")

            n_iter = 0
            while n_iter < max_iter:
                n_iter += 1
                state["n_iter"] += 1

                # Compute L-BFGS search direction
                if state["n_iter"] == 1:
                    d = flat_grad.neg()
                    old_yk = []
                    old_sk = []
                    ro = []
                    H_diag = 1
                else:
                    y = flat_grad.subtract(prev_flat_grad)
                    s = d * alpha
                    ys = _dot(y, s)
                    if ys > 1e-10:
                        if len(old_yk) == history_size:
                            old_yk.pop(0)
                            old_sk.pop(0)
                            ro.pop(0)

                        old_yk.append(y)
                        old_sk.append(s)
                        ro.append(1.0 / ys)
                        H_diag = ys / _dot(y, y)

                    num_old = len(old_yk)
                    if "al" not in state:
                        state["al"] = [None] * history_size
                    al = state["al"]

                    q = flat_grad.neg()
                    for i in range(num_old - 1, -1, -1):
                        al[i] = _dot(old_sk[i], q) * ro[i]
                        q.add_(old_yk[i] * (-al[i]))

                    # d and r alias the same tensor so in-place updates on r update d.
                    d = r = q * H_diag
                    for i in range(num_old):
                        be_i = _dot(old_yk[i], r) * ro[i]
                        r.add_(old_sk[i] * (al[i] - be_i))

                if prev_flat_grad is None:
                    prev_flat_grad = flat_grad.clone()
                else:
                    paddle.assign(flat_grad, prev_flat_grad)
                prev_loss = loss

                # Compute initial step length
                if state["n_iter"] == 1:
                    alpha = min(1.0, 1.0 / flat_grad.abs().sum()) * lr
                else:
                    alpha = lr

                gtd = _dot(flat_grad, d)
                if gtd > -tolerance_change:
                    break

                # Line search or fixed step
                ls_func_evals = 0
                if line_search_fn is not None:
                    if line_search_fn != "strong_wolfe":
                        raise RuntimeError("only 'strong_wolfe' is supported")
                    x_init = self._clone_param()

                    def obj_func(x, t, direction):
                        return self._directional_evaluate(closure, x, t, direction)

                    loss, flat_grad, alpha, ls_func_evals = _strong_wolfe(
                        obj_func,
                        x_init,
                        alpha,
                        d,
                        loss,
                        flat_grad,
                        gtd,
                        max_ls=max_eval - current_evals,
                    )
                    self._add_grad(alpha, d)
                    opt_cond = flat_grad.abs().max() <= tolerance_grad
                else:
                    self._add_grad(alpha, d)
                    if n_iter != max_iter:
                        loss_tensor = closure()
                        loss = -float(loss_tensor) if maximize else float(loss_tensor)
                        flat_grad = self._gather_flat_grad()
                        opt_cond = flat_grad.abs().max() <= tolerance_grad
                        ls_func_evals = 1

                current_evals += ls_func_evals
                state["func_evals"] += ls_func_evals

                # Check termination conditions in PyTorch's exact order
                if n_iter == max_iter:
                    break

                if current_evals >= max_eval:
                    break

                if opt_cond:
                    break

                if (d * alpha).abs().max() <= tolerance_change:
                    break

                if abs(loss - prev_loss) < tolerance_change:
                    break

            state["d"] = d
            state["alpha"] = alpha
            state["old_yk"] = old_yk
            state["old_sk"] = old_sk
            state["ro"] = ro
            state["H_diag"] = H_diag
            state["prev_flat_grad"] = prev_flat_grad
            state["prev_loss"] = prev_loss

        return orig_loss

    def minimize(
        self, loss, startup_program=None, parameters=None, no_grad_set=None
    ) -> NoReturn:
        """Raise NotImplementedError because LBFGS requires ``step(closure)``."""
        raise NotImplementedError(
            "LBFGS optimizer does not support minimize(); call step(closure) instead."
        )
