# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Taylor-mode(jet) forward differentiation.

A `Jet` carries a tensor together with its normalized Taylor coefficients along
several input directions, so derivatives such as `u__t`, `u__x__x__x__x` and the
mixed `u__x__x__y__y` can be computed in one forward pass instead of nested
`paddle.grad` calls. Pure derivatives use the coordinate axes; mixed ones are read
from jets along a few more directions, see `Plan`. Gradients w.r.t. parameters are
still computed by ordinary reverse mode on the returned tensors.
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
import paddle

__all__ = [
    "Jet",
    "Plan",
    "make_plan",
    "make_jets",
    "extract",
    "linear",
    "matmul",
    "add",
    "sub",
    "mul",
    "scale",
    "concat",
    "tanh",
    "sigmoid",
    "silu",
    "sin_cos",
    "sin",
    "cos",
    "activation",
    "is_supported_activation",
    "period_embedding",
    "fourier_embedding",
]


class Jet:
    r"""Truncated Taylor expansion of a tensor along several input directions.

    Formally, let $f:\mathbb{R}^m\to\mathbb{R}^F$ be a tensor-valued function,
    $x_n$ be the n-th point in a batch of $N$ points, and $v_d$ be the d-th input
    direction. The normalized Taylor coefficients are

    $$
    C_{k,d,n,j}
    = \frac{1}{k!}
    \left.\left(\frac{d}{dt}\right)^k f_j(x_n + t v_d)\right|_{t=0},
    $$

    so the Taylor expansion along direction $v_d$ is

    $$
    f_j(x_n + t v_d)
    = \sum_{k=0}^{K} C_{k,d,n,j} t^k + O(t^{K+1}).
    $$

    Here, $K$ is the highest propagated order. `coeffs[k][d, n, j]` corresponds to
    $C_{k,d,n,j}$. `coeffs[0]` is the function value itself, with
    `coeffs[0][n, j]` corresponding to $f_j(x_n)$; it has no direction axis
    because the same value is shared by all directions.

    The shapes and indices have the following meanings:

    - `coeffs[0]`: shape $[N, F]$, where $N$ is the number of input points in the
      batch and $F$ is the number of output features of $f$.
    - `coeffs[k]` for $k \geq 1$: shape $[D_k, N, F]$. Index $d$ selects the
      direction, $n$ selects the input point, and $j$ selects the output feature.
    - $D_k$ = `sizes[k]` is the number of directions that carry order $k$ or higher,
      i.e. $D_k = |\{d:\mathrm{order}(v_d) \geq k\}|$. Directions are sorted by
      descending order, so the directions needed at order $k$ occupy indices
      $0$ through $D_k-1$. Thus `sizes = (1, D_1, ..., D_K)` and
      $D_1 \geq D_2 \geq \cdots \geq D_K$.

    For example, let $f(x, y) = x^2 + xy$, evaluate it at $(x, y) = (1, 2)$, and
    propagate to order 2 along $v_0 = (1, 0)$ and $v_1 = (0, 1)$. In this example,
    $N = 1$, $F = 1$, and both directions are used at orders 1 and 2:

    $$
    f(1 + t, 2) = 3 + 4t + t^2, \qquad f(1, 2 + t) = 3 + t.
    $$

    Therefore, `sizes = (1, 2, 2)`, and the coefficients are

        coeffs[0] = [[3.]]                  # shape [1, 1]
        coeffs[1] = [[[4.]], [[1.]]]        # shape [2, 1, 1]: D_1 = 2 directions
        coeffs[2] = [[[1.]], [[0.]]]        # shape [2, 1, 1]: D_2 = 2 directions

    Args:
        coeffs (List[paddle.Tensor]): Taylor coefficients from order 0 to $K$.
        sizes (Tuple[int, ...]): Number of directions for each order, sizes[0] is 1.

    Examples:
        >>> import paddle
        >>> from ppsci.autodiff import jet
        >>> x = paddle.rand([4, 1])
        >>> jets, plan = jet.make_jets({"x": x}, {"x": 2})
        >>> print(jets["x"].order)
        2
        >>> print(list(jets["x"].coeffs[0].shape))
        [4, 1]
        >>> print(list(jets["x"].coeffs[1].shape))
        [1, 4, 1]
    """

    def __init__(self, coeffs: List["paddle.Tensor"], sizes: Tuple[int, ...]):
        self.coeffs = coeffs
        self.sizes = sizes

    @property
    def order(self) -> int:
        return len(self.coeffs) - 1

    def _get(self, k: int, num: int) -> "paddle.Tensor":
        """Return k-th coefficient of the first `num` directions, order 0 broadcasts."""
        if k == 0 or self.sizes[k] == num:
            return self.coeffs[k]
        return self.coeffs[k][:num]


JetLike = Union[Jet, "paddle.Tensor", float]


class Plan:
    r"""Directions to propagate jets along, and how to read derivatives from them.

    A pure derivative along coordinate axis $e_i$ is read directly from the
    normalized Taylor coefficient $c_k(e_i)$:

    $$
    \frac{\partial^k u}{\partial x_i^k} = k! c_k(e_i).
    $$

    For a mixed derivative, let $\alpha=(\alpha_1,\ldots,\alpha_m)$ be a
    multi-index with $|\alpha|=\alpha_1+\cdots+\alpha_m=k$, and define
    $v^\alpha=\prod_i v_i^{\alpha_i}$, $\alpha!=\prod_i\alpha_i!$, and
    $\partial^\alpha u=\partial_{x_1}^{\alpha_1}\cdots\partial_{x_m}^{\alpha_m}u$.
    The normalized order-$k$ coefficient along a unit direction $v$ is

    $$
    c_k(v) = \sum_{|\alpha|=k} \frac{v^\alpha}{\alpha!}\partial^\alpha u.
    $$

    For example, when $k=2$ and the input variables are $x$ and $y$,

    $$
    c_2(v) = \frac{v_x^2}{2}u_{xx} + v_xv_yu_{xy} + \frac{v_y^2}{2}u_{yy}.
    $$

    A named mixed partial is isolated by a weighted sum of coefficients along
    enough directions:

    $$
    \partial^\alpha u = \sum_d w_{\alpha,d} c_k(v_d),
    $$

    where $w_{\alpha,d}$ are the weights stored in `reads`. For the involved
    variables, the directions are chosen from

    $$
    \left\{ \frac{g}{\lVert g\rVert_2} :
    g\in\mathbb{Z}_{\geq 0}^m,\ g_1+\cdots+g_m=K \right\},
    $$

    which includes the coordinate axes and gives a solvable linear system. Use
    `make_plan` to build a plan. For example, `u__x__x__y__y` corresponds to
    $\partial_x^2\partial_y^2u$ with $k=4$ and is read by combining the
    fourth-order coefficients along these directions.

    Args:
        directions (List[Dict[str, float]]): Unit direction of each jet over input
            keys, sorted by descending order.
        orders (List[int]): Highest Taylor order carried along each direction.
        reads (List[Tuple[str, int, Tuple[Tuple[int, float], ...]]]): Name suffix of
            each derivative(e.g. "__x__x__y__y"), its order k and the (direction
            index, weight) pairs. The derivative is the weighted sum of the k-th
            normalized Taylor coefficients along those directions.

    Examples:
        >>> from ppsci.autodiff import jet
        >>> plan = jet.make_plan([("x", "x", "y", "y")])
        >>> print(plan)
        Plan(directions: 5, orders: [4, 4, 4, 4, 4])
        >>> print(len(plan.suffixes))
        14
        >>> print("__x__x__y__y" in plan.suffixes)
        True
    """

    def __init__(
        self,
        directions: List[Dict[str, float]],
        orders: List[int],
        reads: List[Tuple[str, int, Tuple[Tuple[int, float], ...]]],
    ):
        self.directions = directions
        self.orders = orders
        self.reads = reads
        self.sizes = tuple(
            [1] + [sum(o >= k for o in orders) for k in range(1, max(orders) + 1)]
        )

    @property
    def suffixes(self) -> List[str]:
        """Name suffixes of all derivatives given by `extract`."""
        return [suffix for suffix, _, _ in self.reads]

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(directions: {len(self.directions)}, "
            f"orders: {self.orders})"
        )


def _multi_indices(m: int, k: int) -> List[Tuple[int, ...]]:
    """All tuples of m non-negative integers summing to k, in a fixed order."""
    out = []
    for combo in itertools.combinations_with_replacement(range(m), k):
        counts = [0] * m
        for i in combo:
            counts[i] += 1
        out.append(tuple(counts))
    return out


def _monomial(
    direction: Dict[str, float], names: Sequence[str], counts: Sequence[int]
) -> float:
    """v^a / a! of a direction v and a multi-index a over `names`."""
    value = 1.0
    for name, c in zip(names, counts):
        value *= direction.get(name, 0.0) ** c / math.factorial(c)
    return value


def _suffix(names: Sequence[str], counts: Sequence[int]) -> str:
    """Name suffix of a derivative, e.g. "__x__x__y" for counts (2, 1) of (x, y)."""
    return "".join(f"__{name}" * c for name, c in zip(names, counts))


@functools.lru_cache(maxsize=None)
def _make_plan_cached(
    pure: Tuple[Tuple[str, int], ...], mixed: Tuple[Tuple[Tuple[str, ...], int], ...]
) -> Plan:
    directions: List[Dict[str, float]] = []
    orders: List[int] = []
    index: Dict[Tuple[Tuple[str, float], ...], int] = {}

    def add(direction: Dict[str, float], order: int) -> int:
        direction = {n: v for n, v in direction.items() if v != 0.0}
        key = tuple(sorted((n, round(v, 12)) for n, v in direction.items()))
        if key not in index:
            index[key] = len(directions)
            directions.append(direction)
            orders.append(order)
        i = index[key]
        orders[i] = max(orders[i], order)
        return i

    axis: Dict[str, int] = {}
    for name, order in pure:
        axis[name] = add({name: 1.0}, order)

    # (suffix, order, ((direction index, weight), ...)) of every mixed derivative
    mixed_reads = []
    for names, order in mixed:
        m = len(names)
        # directions g / |g| over all g >= 0 with g_1 + ... + g_m = order
        group = []
        for g in _multi_indices(m, order):
            norm = math.sqrt(sum(c * c for c in g))
            group.append(add({n: c / norm for n, c in zip(names, g)}, order))
        for name in names:
            axis[name] = add({name: 1.0}, order)
        for k in range(2, order + 1):
            alphas = _multi_indices(m, k)
            # the k-th coefficient along v is sum_a v^a / a! * d^a u
            mat = np.array(
                [[_monomial(directions[d], names, a) for a in alphas] for d in group]
            )
            inv = np.linalg.pinv(mat)
            for row, a in enumerate(alphas):
                if sum(c > 0 for c in a) < 2:
                    continue  # pure ones are read from the coordinate axes
                weights = tuple(
                    (d, float(w)) for d, w in zip(group, inv[row]) if abs(w) > 1e-12
                )
                mixed_reads.append((_suffix(names, a), k, weights))

    # pure derivatives up to the order carried along each axis, d^k u = k! * c_k
    reads = []
    for name, i in sorted(axis.items()):
        for k in range(1, orders[i] + 1):
            reads.append((f"__{name}" * k, k, ((i, float(math.factorial(k))),)))
    seen = {suffix for suffix, _, _ in reads}
    for suffix, k, weights in mixed_reads:
        if suffix not in seen:
            seen.add(suffix)
            reads.append((suffix, k, weights))

    # directions sorted by descending order, as required by `Jet`
    perm = sorted(range(len(directions)), key=lambda i: -orders[i])
    new_index = {old: new for new, old in enumerate(perm)}
    return Plan(
        [directions[i] for i in perm],
        [orders[i] for i in perm],
        [
            (suffix, k, tuple((new_index[d], w) for d, w in weights))
            for suffix, k, weights in reads
        ],
    )


def make_plan(derivatives: Union[Dict[str, int], Sequence[Tuple[str, ...]]]) -> Plan:
    """Build a `Plan` for the requested derivatives.

    Args:
        derivatives (Union[Dict[str, int], Sequence[Tuple[str, ...]]]): Either the
            highest pure order of each input key, e.g. {"t": 1, "x": 2}, or the
            derivatives themselves as tuples of input keys in the order of
            `ppsci.lambdify` names, e.g. [("t",), ("x", "x", "y", "y")] for
            `u__t` and `u__x__x__y__y`.

    Returns:
        Plan: Directions and reads. A mixed derivative of order K over variables
            (x_1, ..., x_m) also gives all mixed ones of order 2..K over the same
            variables, and the pure ones up to order K along their axes.

    Examples:
        >>> from ppsci.autodiff import jet
        >>> plan = jet.make_plan({"x": 2})
        >>> print(plan.directions)
        [{'x': 1.0}]
        >>> print(plan.suffixes)
        ['__x', '__x__x']

        >>> plan = jet.make_plan([("x", "x", "y", "y")])
        >>> print(len(plan.directions))
        5
    """
    if isinstance(derivatives, dict):
        items = [(name,) * order for name, order in derivatives.items()]
    else:
        items = [tuple(item) for item in derivatives]
    pure: Dict[str, int] = {}
    mixed: Dict[Tuple[str, ...], int] = {}
    for item in items:
        if len(item) == 0:
            continue
        if len(set(item)) == 1:
            pure[item[0]] = max(pure.get(item[0], 0), len(item))
        else:
            # keep the order of first appearance, which is the order used in names
            names = tuple(dict.fromkeys(item))
            mixed[names] = max(mixed.get(names, 0), len(item))
    if not pure and not mixed:
        raise ValueError("No derivative is given to make a jet plan.")
    return _make_plan_cached(
        tuple(sorted(pure.items(), key=lambda kv: (-kv[1], kv[0]))),
        tuple(sorted(mixed.items())),
    )


def make_jets(
    inputs: Dict[str, "paddle.Tensor"],
    directions: Union[Dict[str, int], Sequence[Tuple[str, ...]], Plan],
) -> Tuple[Dict[str, Jet], Plan]:
    """Build input jets along the directions of a `Plan`.

    This initializes primal values and their tangent (direction) coefficients;
    it is unrelated to random-number seeding.

    Args:
        inputs (Dict[str, paddle.Tensor]): Input tensors with shape [N, 1].
        directions (Union[Dict[str, int], Sequence[Tuple[str, ...]], Plan]): The
            derivatives to take, e.g. {"t": 1, "x": 2} for `u__t` and `u__x__x`,
            or [("x", "x", "y", "y")] for `u__x__x__y__y`, see `make_plan`.

    Returns:
        Tuple[Dict[str, Jet], Plan]: Input jets and the plan which should be
            passed to `extract`.

    Examples:
        >>> import paddle
        >>> from ppsci.autodiff import jet
        >>> x = paddle.rand([4, 1])
        >>> jets, plan = jet.make_jets({"x": x}, {"x": 2})
        >>> print(len(jets["x"].coeffs))
        3
        >>> print(plan.suffixes)
        ['__x', '__x__x']
    """
    plan = directions if isinstance(directions, Plan) else make_plan(directions)
    for direction in plan.directions:
        for name in direction:
            if name not in inputs:
                raise KeyError(f"Direction '{name}' is not in inputs {tuple(inputs)}.")
    sizes = plan.sizes

    jets = {}
    for key, x in inputs.items():
        zero = paddle.zeros_like(x)
        coeffs = [x]
        # d(input)/d(direction) is the component of the direction on this input
        first = []
        for direction in plan.directions[: sizes[1]]:
            c = direction.get(key, 0.0)
            first.append(zero if c == 0.0 else paddle.full_like(x, c))
        coeffs.append(paddle.stack(first))
        for k in range(2, len(sizes)):
            coeffs.append(paddle.stack([zero] * sizes[k]))
        # NOTE: jets follow x.stop_gradient. A matmul input mixing grad and no-grad
        # parts breaks the double backward in Paddle, which runs when a reverse-mode
        # derivative is taken on jet outputs
        for c in coeffs[1:]:
            c.stop_gradient = x.stop_gradient
        jets[key] = Jet(coeffs, sizes)
    return jets, plan


def extract(jet: Jet, keys: Sequence[str], plan: Plan) -> Dict[str, "paddle.Tensor"]:
    """Convert output jet into named tensors, e.g. {"u": ..., "u__x__x__y__y": ...}.

    Args:
        jet (Jet): Output jet with F == len(keys).
        keys (Sequence[str]): Output names of each feature column.
        plan (Plan): Plan returned by `make_jets`.

    Returns:
        Dict[str, paddle.Tensor]: Value and all derivatives of the plan, named in
            the same way as `ppsci.lambdify`.

    Examples:
        >>> import paddle
        >>> from ppsci.autodiff import jet
        >>> x = paddle.rand([4, 1])
        >>> x.stop_gradient = False
        >>> jets, plan = jet.make_jets({"x": x}, {"x": 2})
        >>> y = jet.tanh(jets["x"])
        >>> out = jet.extract(y, ["u"], plan)
        >>> print(sorted(out))
        ['u', 'u__x', 'u__x__x']

        >>> # same result as nested reverse mode
        >>> u = paddle.tanh(x)
        >>> du_dx = paddle.grad(u, x, create_graph=True)[0]
        >>> print(bool((out["u__x"] - du_dx).abs().max() < 1e-5))
        True
    """
    out = {}
    single_key = len(keys) == 1 and jet.coeffs[0].shape[-1] == 1
    if single_key:
        # Avoid a no-op feature slice for an output already shaped [N, 1].
        out[keys[0]] = jet.coeffs[0]
    else:
        for i, key in enumerate(keys):
            out[key] = jet.coeffs[0][:, i : i + 1]
    for suffix, k, weights in plan.reads:
        value = None
        for d, w in weights:
            term = jet.coeffs[k][d] if w == 1.0 else jet.coeffs[k][d] * w
            value = term if value is None else value + term
        if single_key:
            out[keys[0] + suffix] = value
        else:
            for i, key in enumerate(keys):
                out[key + suffix] = value[:, i : i + 1]
    return out


def _new(a: Jet, coeffs: List["paddle.Tensor"]) -> Jet:
    return Jet(coeffs, a.sizes)


def matmul(
    a: Jet, weight: "paddle.Tensor", bias: Optional["paddle.Tensor"] = None
) -> Jet:
    """Linear map on every coefficient, computed by one matmul.

    Args:
        a (Jet): Input jet.
        weight (paddle.Tensor): Weight with shape [F_in, F_out].
        bias (Optional[paddle.Tensor]): Bias with shape [F_out], only added on the
            value. Defaults to None.

    Returns:
        Jet: Output jet.
    """
    stacked = paddle.concat([a.coeffs[0].unsqueeze(0)] + a.coeffs[1:], axis=0)
    # use a 2-D matmul, the decomposed(prim) grad of a batched matmul is much
    # slower under CINN
    out = stacked.reshape([-1, stacked.shape[-1]]) @ weight
    out = out.reshape([sum(a.sizes), -1, weight.shape[-1]])
    coeffs = paddle.split(out, list(a.sizes), axis=0)
    coeffs[0] = coeffs[0].squeeze(0)
    if bias is not None:
        coeffs[0] = coeffs[0] + bias
    return _new(a, coeffs)


def linear(a: Jet, layer: paddle.nn.Layer) -> Jet:
    """Apply nn.Linear / WeightNormLinear / RandomWeightFactorization on jet."""
    if isinstance(layer, paddle.nn.Linear):
        weight = layer.weight
    elif type(layer).__name__ == "WeightNormLinear":
        norm = layer.weight_v.norm(p=2, axis=0, keepdim=True)
        weight = layer.weight_g * layer.weight_v / norm
    elif type(layer).__name__ == "RandomWeightFactorization":
        weight = layer.weight_g * layer.weight_v
    else:
        raise NotImplementedError(f"Jet is not supported for {type(layer).__name__}.")
    return matmul(a, weight, layer.bias)


def add(a: JetLike, b: JetLike) -> Jet:
    """a + b, at least one of them should be Jet."""
    if not isinstance(a, Jet):
        a, b = b, a
    if not isinstance(b, Jet):
        return _new(a, [a.coeffs[0] + b] + a.coeffs[1:])
    return _new(a, [x + y for x, y in zip(a.coeffs, b.coeffs)])


def sub(a: Jet, b: Jet) -> Jet:
    """a - b."""
    return _new(a, [x - y for x, y in zip(a.coeffs, b.coeffs)])


def scale(a: Jet, factor: Union["paddle.Tensor", float]) -> Jet:
    """a * factor, where factor is a scalar or a tensor broadcastable to [N, F]."""
    return _new(a, [c * factor for c in a.coeffs])


def mul(a: Jet, b: Jet) -> Jet:
    """Elementwise a * b by Cauchy product of Taylor coefficients."""
    if a is b:
        return _new(
            a,
            [a.coeffs[0] * a.coeffs[0]]
            + [_self_product(a.coeffs, k) for k in range(1, a.order + 1)],
        )
    coeffs = [a.coeffs[0] * b.coeffs[0]]
    for k in range(1, a.order + 1):
        num = a.sizes[k]
        acc = a._get(0, num) * b._get(k, num) + a._get(k, num) * b._get(0, num)
        for j in range(1, k):
            acc = acc + a._get(j, num) * b._get(k - j, num)
        coeffs.append(acc)
    return _new(a, coeffs)


def concat(jets: Sequence[Jet], axis: int = -1) -> Jet:
    """Concatenate jets along feature axis."""
    if len(jets) == 1:
        return jets[0]
    return _new(
        jets[0],
        [
            paddle.concat([j.coeffs[k] for j in jets], axis=axis)
            for k in range(jets[0].order + 1)
        ],
    )


def _chain(z: Jet, y0: "paddle.Tensor", dy_fn) -> Jet:
    """Taylor coefficients of y = f(z) given y' = g * z'.

    Uses y_k = (1/k) * sum_{j=1..k} j * z_j * g_{k-j}, where `dy_fn(y, g, k)`
    returns g_k from coefficients y[0..k] (and g[0..k-1]).
    """
    y, g = [y0], [dy_fn([y0], [], 0)]
    for k in range(1, z.order + 1):
        num = z.sizes[k]
        acc = z._get(k, num) * g[0] * float(k)
        for j in range(1, k):
            acc = acc + z._get(j, num) * _prefix(g[k - j], num) * float(j)
        y.append(acc * (1.0 / k))
        if k < z.order:
            g.append(dy_fn(y, g, k))
    return _new(z, y)


def _prefix(c: "paddle.Tensor", num: int) -> "paddle.Tensor":
    """Slice first `num` directions of a coefficient with shape [D, N, F]."""
    return c if c.shape[0] == num else c[:num]


def _self_product(y: List["paddle.Tensor"], k: int) -> "paddle.Tensor":
    """k-th coefficient of y * y with leading direction prefix of y[k]."""
    num = y[k].shape[0]
    acc = y[0] * y[k] * 2.0
    for i in range(1, (k + 1) // 2):
        acc = acc + _prefix(y[i], num) * _prefix(y[k - i], num) * 2.0
    if k % 2 == 0 and k > 0:
        acc = acc + _prefix(y[k // 2], num) * _prefix(y[k // 2], num)
    return acc


def tanh(z: Jet) -> Jet:
    """y = tanh(z), y' = (1 - y^2) * z'."""

    def dy_fn(y, g, k):
        return 1.0 - y[0] * y[0] if k == 0 else -_self_product(y, k)

    return _chain(z, paddle.tanh(z.coeffs[0]), dy_fn)


def sigmoid(z: Jet) -> Jet:
    """y = sigmoid(z), y' = (y - y^2) * z'."""

    def dy_fn(y, g, k):
        return y[0] - y[0] * y[0] if k == 0 else y[k] - _self_product(y, k)

    return _chain(z, paddle.nn.functional.sigmoid(z.coeffs[0]), dy_fn)


def silu(z: Jet) -> Jet:
    """y = z * sigmoid(z), by the Cauchy product of the jets of both factors."""
    return mul(z, sigmoid(z))


def sin_cos(z: Jet) -> Tuple[Jet, Jet]:
    """(sin(z), cos(z)), using sin' = cos * z' and cos' = -sin * z'."""
    s, c = [paddle.sin(z.coeffs[0])], [paddle.cos(z.coeffs[0])]
    for k in range(1, z.order + 1):
        num = z.sizes[k]
        acc_s = z._get(k, num) * c[0] * float(k)
        acc_c = z._get(k, num) * s[0] * float(k)
        for j in range(1, k):
            zj = z._get(j, num) * float(j)
            acc_s = acc_s + zj * _prefix(c[k - j], num)
            acc_c = acc_c + zj * _prefix(s[k - j], num)
        s.append(acc_s * (1.0 / k))
        c.append(acc_c * (-1.0 / k))
    return _new(z, s), _new(z, c)


def sin(z: Jet) -> Jet:
    return sin_cos(z)[0]


def cos(z: Jet) -> Jet:
    return sin_cos(z)[1]


def activation(z: Jet, layer: paddle.nn.Layer) -> Jet:
    """Apply activation layer of `ppsci.arch.activation` on jet."""
    name = type(layer).__name__
    if name == "Tanh":
        return tanh(z)
    if name == "Sigmoid":
        return sigmoid(z)
    if name == "Silu":
        return silu(z)
    if name == "Sin":
        return sin(z)
    if name == "Cos":
        return cos(z)
    if name == "Siren":
        return sin(scale(z, float(layer.w0)))
    if name == "Identity":
        return z
    raise NotImplementedError(f"Jet is not supported for activation {name}.")


def is_supported_activation(layer: paddle.nn.Layer) -> bool:
    """Whether `activation` supports given activation layer."""
    return type(layer).__name__ in (
        "Tanh",
        "Sigmoid",
        "Silu",
        "Sin",
        "Cos",
        "Siren",
        "Identity",
    )


def period_embedding(x: Dict[str, Jet], layer: paddle.nn.Layer) -> Dict[str, Jet]:
    """Apply `ppsci.arch.mlp.PeriodEmbedding` on dict of jets."""
    y = dict(x)
    for k, w in layer.freqs_dict.items():
        s, c = sin_cos(scale(x[k], w))
        y[k] = concat([c, s], axis=-1)
    return y


def fourier_embedding(x: Jet, layer: paddle.nn.Layer) -> Jet:
    """Apply `ppsci.arch.mlp.FourierEmbedding` on jet."""
    s, c = sin_cos(matmul(x, layer.kernel))
    return concat([c, s], axis=-1)
