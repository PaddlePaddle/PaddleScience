# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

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
Sympy to python function conversion module
"""

from __future__ import annotations

import os
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import paddle
import sympy as sp
from paddle import nn
from typing_extensions import TypeAlias

from ppsci import arch
from ppsci import equation
from ppsci.autodiff import hessian
from ppsci.autodiff import jacobian
from ppsci.autodiff import jet
from ppsci.utils import logger

__all__ = [
    "lambdify",
    "_cvt_to_key",
]


DATA_DICT: TypeAlias = Dict[str, paddle.Tensor]

SYMPY_BUILTIN_FUNC: TypeAlias = Union[
    sp.sin,
    sp.sinh,
    sp.asin,
    sp.cos,
    sp.acos,
    sp.cosh,
    sp.tan,
    sp.atan,
    sp.atan2,
    sp.acosh,
    sp.asinh,
    sp.tanh,
    sp.atanh,
    sp.erf,
    sp.loggamma,
    sp.exp,
    sp.Pow,
    sp.log,
    sp.Max,
    sp.Min,
    sp.Abs,
    sp.Heaviside,
    sp.sign,
    sp.ceiling,
    sp.floor,
    sp.Add,
    sp.Mul,
]

SYMPY_TO_PADDLE = {
    sp.sin: paddle.sin,
    sp.sinh: paddle.sinh,
    sp.asin: paddle.asin,
    sp.cos: paddle.cos,
    sp.acos: paddle.acos,
    sp.cosh: paddle.cosh,
    sp.tan: paddle.tan,
    sp.atan: paddle.atan,
    sp.atan2: paddle.atan2,
    sp.acosh: paddle.acosh,
    sp.asinh: paddle.asinh,
    sp.tanh: paddle.tanh,
    sp.atanh: paddle.atanh,
    sp.erf: paddle.erf,
    sp.loggamma: paddle.lgamma,
    sp.exp: paddle.exp,
    sp.Pow: paddle.pow,
    sp.log: paddle.log,
    sp.Max: paddle.maximum,
    sp.Min: paddle.minimum,
    sp.Abs: paddle.abs,
    sp.Heaviside: paddle.heaviside,
    sp.sign: paddle.sign,
    sp.ceiling: paddle.ceil,
    sp.floor: paddle.floor,
    # NOTE: sp.Add and sp.Mul is not included here for un-alignment with paddle
    # and are implemented manually in 'OperatorNode._add_operator_func' and
    # 'OperatorNode._mul_operator_func'
}


def _cvt_to_key(expr: sp.Basic) -> str:
    """Convert sympy expression to a string key, mainly as retrieval key in dict.

    Args:
        expr (sp.Basic): Sympy expression.

    Returns:
        str: Converted string key.
    """
    if isinstance(expr, sp.Function) and str(expr.func) == equation.DETACH_FUNC_NAME:
        return f"{_cvt_to_key(expr.args[0])}_{equation.DETACH_FUNC_NAME}"

    if isinstance(expr, (sp.Symbol, sp.core.function.UndefinedFunction, sp.Function)):
        # use name of custom function(e.g. "f") instead of itself(e.g. "f(x, y)")
        # for simplicity.
        if hasattr(expr, "name"):
            return expr.name
        else:
            return str(expr)
    elif isinstance(expr, sp.Derivative):
        # convert "Derivative(u(x,y),(x,2),(y,2))" to "u__x__x__y__y"
        expr_str = expr.args[0].name
        for symbol, order in expr.args[1:]:
            expr_str += f"__{symbol}" * order
        return expr_str
    else:
        return str(expr)


class Node(nn.Layer):
    """The base class of the node in expression tree.

    Args:
        expr (sp.Basic): Sympy expression.
    """

    def __init__(self, expr: sp.Basic):
        super().__init__()
        self.expr = expr
        self.key = _cvt_to_key(self.expr)

    def forward(self, **kwargs):
        raise NotImplementedError("Node.forward is not implemented")

    def __str__(self):
        return (
            f"{self.__class__.__name__}(expr: {self.expr}, "
            f"expr_type: {type(self.expr)})"
        )

    def __repr__(self):
        return f"{self.__class__.__name__}(expr: {self.expr})"


class DetachNode(Node):
    """Class for detach operation in converted expression tree.

    Args:
        expr (sp.Basic): Sympy expression.
    """

    def __init__(self, expr: sp.Basic):
        super().__init__(expr)
        self.child = _cvt_to_key(self.expr.args[0])

    def forward(self, data_dict: DATA_DICT):
        if self.key in data_dict:
            return data_dict

        data_dict[self.key] = data_dict[self.child].detach()
        return data_dict


class OperatorNode(Node):
    """Class for operator node in converted expression tree.

    Args:
        expr (SYMPY_BUILTIN_FUNC): Sympy expression.
    """

    def __init__(
        self,
        expr: SYMPY_BUILTIN_FUNC,
    ):
        super().__init__(expr)
        # preprocess children's key instead of processing at run-time in forward
        # which can reduce considerable overhead of time for calling "_cvt_to_key"
        self.children = [_cvt_to_key(arg) for arg in self.expr.args]

        if self.expr.func == sp.Add:
            self._apply_func = self._add_operator_func
        elif self.expr.func == sp.Mul:
            self._apply_func = self._mul_operator_func
            # split numeric coefficient(e.g. -0.02 in "-0.02*u_xx") as python float,
            # which is cheaper to multiply than a 0-d tensor
            coeff, factors = self.expr.as_coeff_mul(rational=False)
            self._coeff = float(coeff)
            self.children = [_cvt_to_key(arg) for arg in factors]
        elif (
            self.expr.func == sp.Pow
            and self.expr.exp.is_Integer
            and 2 <= int(self.expr.exp) <= 4
        ):
            # compute small integer power(e.g. u**3) by repeated multiplication,
            # which is slightly more accurate than paddle.pow
            self._apply_func = self._mul_operator_func
            self._coeff = 1.0
            self.children = [_cvt_to_key(self.expr.base)] * int(self.expr.exp)
        elif self.expr.func == sp.Heaviside:
            self._apply_func = self._heaviside_operator_func
        elif self.expr.func == sp.Min:
            self._apply_func = self._minimum_operator_func
        elif self.expr.func == sp.Max:
            self._apply_func = self._maximum_operator_func
        else:
            self._apply_func = self._vanilla_operator_func
            self._auxiliary_func = SYMPY_TO_PADDLE[self.expr.func]

    def forward(self, data_dict: DATA_DICT):
        # use cache
        if self.key in data_dict:
            return data_dict

        return self._apply_func(data_dict)

    def _add_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        data_dict[self.key] = data_dict[self.children[0]]
        for p in self.children[1:]:
            data_dict[self.key] += data_dict[p]
        return data_dict

    def _mul_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        data_dict[self.key] = data_dict[self.children[0]]
        for child in self.children[1:]:
            data_dict[self.key] *= data_dict[child]
        if self._coeff != 1.0:
            data_dict[self.key] *= self._coeff
        return data_dict

    def _heaviside_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        x = data_dict[self.children[0]]
        y = (
            data_dict[self.children[1]].astype(x.dtype)
            if len(self.children) > 1
            else paddle.full([], 0.5, dtype=x.dtype)
        )
        data_dict[self.key] = paddle.heaviside(x, y)
        return data_dict

    def _minimum_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        data_dict[self.key] = paddle.minimum(
            data_dict[self.children[0]], data_dict[self.children[1]]
        )
        for i in range(2, len(self.children)):
            data_dict[self.key] = paddle.minimum(
                data_dict[self.key],
                data_dict[self.children[i]],
            )
        return data_dict

    def _maximum_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        data_dict[self.key] = paddle.maximum(
            data_dict[self.children[0]], data_dict[self.children[1]]
        )
        for i in range(2, len(self.children)):
            data_dict[self.key] = paddle.maximum(
                data_dict[self.key],
                data_dict[self.children[i]],
            )
        return data_dict

    def _vanilla_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        data_dict[self.key] = self._auxiliary_func(
            *tuple(data_dict[child] for child in self.children)
        )
        return data_dict


class DerivativeNode(Node):
    """Class for operator node in converted expression tree.

    Args:
        expr (sp.Derivative): Sympy derivative expression.
        create_graph (bool, optional): Whether to create the gradient graphs of
            the computing process. When it is True, higher order derivatives are
            supported to compute; when it is False, the gradient graphs of the
            computing process would be discarded. Defaults to True.
        retain_graph (Optional[bool]): Whether to retain the forward graph which
            is used to calculate the gradient. When it is True, the graph would
            be retained, in which way users can calculate backward twice for the
            same graph. When it is False, the graph would be freed. Defaults to None,
            which means it is equal to `create_graph`.
    """

    def __init__(
        self,
        expr: sp.Derivative,
        create_graph: bool = True,
        retain_graph: Optional[bool] = None,
    ):
        super().__init__(expr)
        # preprocess children's key instead of processing at run-time in forward
        # which can reduce considerable overhead of time for calling "_cvt_to_key"
        self.children = [_cvt_to_key(self.expr.args[0])] + [
            (_cvt_to_key(arg), int(order)) for (arg, order) in self.expr.args[1:]
        ]
        self._total_order = sum(order for _, order in self.children[1:])
        self.create_graph = create_graph
        self.retain_graph = retain_graph
        self._apply_func = self._derivate_operator_func
        self.merged = False

    def forward(self, data_dict: DATA_DICT):
        # use cache
        if self.key in data_dict and not (
            self.create_graph
            and data_dict[self.key].stop_gradient
            and self.children[0] in data_dict
            and not data_dict[self.children[0]].stop_gradient
        ):
            return data_dict

        return self._apply_func(data_dict)

    def _derivate_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        # NOTE: Derivative of 'sdf' function will not be executed here, which is already
        # generated in 'data_dict' during points sampling using discrete difference
        # method(see also: ppsci/geometry/geometry.py: Geometry.sdf_derivatives),
        # such as 'sdf__x', 'sdf__y'.
        data_dict[self.key] = data_dict[self.children[0]]
        remaining = self._total_order
        for child, order in self.children[1:]:
            if order & 1:
                remaining -= 1
                data_dict[self.key] = jacobian(
                    data_dict[self.key],
                    data_dict[child],
                    create_graph=True if remaining > 0 else self.create_graph,
                    retain_graph=True if remaining > 0 else self.retain_graph,
                )
                order -= 1
            for _ in range(0, order, 2):
                remaining -= 2
                data_dict[self.key] = hessian(
                    data_dict[self.key],
                    data_dict[child],
                    create_graph=True if remaining > 0 else self.create_graph,
                    retain_graph=True if remaining > 0 else self.retain_graph,
                )
                order -= 2
        return data_dict


class FusedDerivativeNode(nn.Layer):
    """Class for fused DerivativeNode.

    Args:
        f_x_tuples (List[Tuple[Union[sp.Function, sp.Derivative], sp.Symbol]]):
            indicate all derivatives of a function in list of tuples. e.g.
            [(func1, var1), (func1, var2), (func1, var3), ...].
        create_graph (bool, optional): Whether to create the gradient graphs of
            the computing process. When it is True, higher order derivatives are
            supported to compute; when it is False, the gradient graphs of the
            computing process would be discarded. Defaults to True.
        retain_graph (Optional[bool]): Whether to retain the forward graph which
            is used to calculate the gradient. When it is True, the graph would
            be retained, in which way users can calculate backward twice for the
            same graph. When it is False, the graph would be freed. Defaults to None,
            which means it is equal to `create_graph`.
    """

    def __init__(
        self,
        f_x_tuples: List[Tuple[Union[sp.Function, sp.Derivative], sp.Symbol]],
        create_graph: bool = True,
        retain_graph: Optional[bool] = None,
    ):
        super().__init__()
        self.expr: List[sp.Derivative] = [f.diff(x) for f, x in f_x_tuples]
        # store keys as an immutable tuple: they are only iterated in forward, and
        # a tuple avoids accidental mutation while being marginally cheaper to
        # allocate/access than a list.
        self.key: Tuple[str, ...] = tuple(_cvt_to_key(expr) for expr in self.expr)
        self.create_graph = create_graph
        self.retain_graph = retain_graph

        # preprocess children's key instead of processing at run-time in forward
        # which can reduce considerable overhead of time for calling "_cvt_to_key"
        self.y_key: str = _cvt_to_key(f_x_tuples[0][0])
        self.children: List[str] = [_cvt_to_key(x) for _, x in f_x_tuples]
        self._apply_func = self._parallel_derivate_operator_func

    def forward(self, data_dict: DATA_DICT):
        # use cache
        # NOTE: avoid comprehensions (fail with "argument of type 'cell' is not
        # iterable" under to_static on Python 3.11) and avoid `return` inside
        # `for ... else:` (rejected by Paddle's SingleReturnTransformer under
        # full_graph=True).
        all_cached = True
        for key in self.key:
            if key not in data_dict or (
                self.create_graph and data_dict[key].stop_gradient
            ):
                all_cached = False
                break
        if all_cached:
            return data_dict

        return self._apply_func(data_dict)

    def _parallel_derivate_operator_func(self, data_dict: DATA_DICT) -> DATA_DICT:
        # NOTE: Derivative of 'sdf' function will not be executed here, which is already
        # generated in 'data_dict' during points sampling using discrete difference
        # method(see also: ppsci/geometry/geometry.py: Geometry.sdf_derivatives),
        # such as 'sdf__x', 'sdf__y'.
        y_data: paddle.Tensor = data_dict[self.y_key]
        xs_data: List[paddle.Tensor] = [data_dict[x_key] for x_key in self.children]
        y_wrt_xs_grad: List[paddle.Tensor] = jacobian(
            y_data,
            xs_data,
            create_graph=self.create_graph,
            retain_graph=self.retain_graph,
        )
        for i, key in enumerate(self.key):
            data_dict[key] = y_wrt_xs_grad[i]
        return data_dict

    def __str__(self):
        return (
            f"{self.__class__.__name__}(expr: {self.expr}, "
            f"expr_type: {type(self.expr)})"
        )

    def __repr__(self):
        return f"{self.__class__.__name__}(expr: {self.expr})"


class LayerNode(Node):
    """Class for layer node in converted expression tree.

    Args:
        expr (sp.core.function.UndefinedFunction): Sympy expression.
        model (arch.Arch): NN model for computing forward result in this node.
    """

    def __init__(
        self,
        expr: sp.core.function.UndefinedFunction,
        model: arch.Arch,
    ):
        super().__init__(expr)
        self.model = model

    def forward(self, data_dict: DATA_DICT) -> DATA_DICT:
        # use cache
        if self.key in data_dict:
            return data_dict

        output_dict = self.model(data_dict)
        data_dict.update(output_dict)

        return data_dict


class JetNode(nn.Layer):
    """Class for computing outputs of a model and their derivatives w.r.t. model
    inputs in one Taylor-mode(jet) forward pass, see `ppsci.autodiff.jet`.

    Pure derivatives(e.g. `u__x__x__x__x`) are propagated along the coordinate axes,
    mixed ones(e.g. `u__x__x__y__y`) are read from jets along a few more directions.

    It is put before other nodes, so the following `LayerNode`, `DerivativeNode` and
    `FusedDerivativeNode` will hit the cache instead of calling the model or
    `paddle.grad`. As it also gives the model outputs, `ExpressionSolver` calls it
    in place of the plain model forward, see `ppsci.utils.expression`.

    Args:
        model (arch.Arch): Model which supports `forward_jet`, such as MLP and PirateNet.
        derivatives (Sequence[Tuple[str, ...]]): Derivatives as tuples of input keys,
            e.g. [("t",), ("x", "x", "y", "y")] for `u__t` and `u__x__x__y__y`.
    """

    def __init__(self, model: arch.Arch, derivatives: Sequence[Tuple[str, ...]]):
        super().__init__()
        self.model = model
        self.plan = jet.make_plan(derivatives)
        # model outputs and their derivatives, e.g. ("u", "u__t", "u__x", "u__x__x")
        self.key: Tuple[str, ...] = tuple(model.output_keys) + tuple(
            out_key + suffix
            for out_key in model.output_keys
            for suffix in self.plan.suffixes
        )

    def forward(self, data_dict: DATA_DICT) -> DATA_DICT:
        # use cache, see FusedDerivativeNode.forward for the loop style
        all_cached = True
        for key in self.key:
            if key not in data_dict:
                all_cached = False
                break
        if all_cached:
            return data_dict

        input_dict = {}
        for key in self.model.input_keys:
            input_dict[key] = data_dict[key]

        output_dict = self.model.forward_jet(input_dict, self.plan)

        for key, value in output_dict.items():
            # keep tensors already in data_dict, such as model outputs
            if key not in data_dict:
                data_dict[key] = value

        return data_dict

    def __repr__(self):
        return f"{self.__class__.__name__}({self.plan})"


class ConstantNode(Node):
    """Class for constant variable node in converted expression tree.

    Args:
        expr (Union[sp.Number, sp.NumberSymbol]): Number expression.
    """

    def __init__(self, expr: Union[sp.Number, sp.NumberSymbol]):
        super().__init__(expr)
        if (
            self.expr.is_Float
            or self.expr.is_Integer
            or self.expr.is_Boolean
            or self.expr.is_Rational
            or isinstance(self.expr, sp.core.numbers.NumberSymbol)
        ):
            self.expr = float(self.expr)
        else:
            raise TypeError(
                f"expr({expr}) should be Float/Integer/Boolean/Rational, "
                f"but got {type(self.expr)}"
            )
        self.expr = paddle.to_tensor(self.expr)

    def forward(self, data_dict: DATA_DICT) -> DATA_DICT:
        # use cache
        if self.key in data_dict:
            return data_dict

        data_dict[self.key] = self.expr
        return data_dict

    def __str__(self):
        return (
            f"{self.__class__.__name__}(expr: {float(self.expr)}, "
            f"expr_type: {type(self.expr)})"
        )


class ParameterNode(Node):
    """Class for constant variable node in converted expression tree.

    Args:
        expr (sp.Symbol): Parameter expression.
        parameter (paddle.framework.io.EagerParamBase): Parameter tensor.
    """

    def __init__(self, expr: sp.Symbol, parameter: paddle.framework.io.EagerParamBase):
        super().__init__(expr)
        self.parameter = parameter

    def forward(self, data_dict: DATA_DICT) -> DATA_DICT:
        data_dict[self.key] = self.parameter
        return data_dict


class ComposedNode(nn.Layer):
    """
    Compose list of several callable objects together.
    """

    def __init__(self, callable_nodes: List[Node]):
        super().__init__()
        assert len(callable_nodes)
        self.callable_nodes = nn.LayerList(callable_nodes)

    def forward(self, data_dict: DATA_DICT) -> paddle.Tensor:
        # call all callable_nodes in order
        for i, func in enumerate(self.callable_nodes):
            data_dict = func(data_dict)

        # return result of last node(root node) for target
        return data_dict[self.callable_nodes[-1].key]


def _post_traverse(cur_node: sp.Basic, nodes: List[sp.Basic]) -> List[sp.Basic]:
    """Traverse sympy expression tree in post-order.

    Args:
        cur_node (sp.Basic): Sympy expression of current node.
        nodes (List[sp.Basic]): Node list storing all tree nodes in post-order.

    Returns:
        List[sp.Basic]: Node list storing all tree nodes in post-order.
    """
    # traverse into sub-nodes
    if isinstance(cur_node, sp.Function):
        for arg in cur_node.args:
            nodes = _post_traverse(arg, nodes)
        nodes.append(cur_node)
    elif isinstance(cur_node, sp.Derivative):
        nodes = _post_traverse(cur_node.args[0], nodes)
        nodes.append(cur_node)
    elif isinstance(cur_node, sp.Symbol):
        nodes.append(cur_node)
        return nodes
    elif isinstance(cur_node, sp.Number):
        nodes.append(cur_node)
    else:
        for arg in cur_node.args:
            nodes = _post_traverse(arg, nodes)
        nodes.append(cur_node)
    return nodes


def _visualize_graph(nodes: List[sp.Basic], graph_filename: str):
    try:
        import pygraphviz
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Please install pygraphviz by steps below:\n"
            "1. apt-get install graphviz graphviz-dev\n"
            "2. python -m pip install pygraphviz"
        ) from e

    SYMPY_BUILTIN_NAME = {
        sp.sin: "sin",
        sp.sinh: "sinh",
        sp.asin: "asin",
        sp.cos: "cos",
        sp.acos: "acos",
        sp.cosh: "cosh",
        sp.tan: "tan",
        sp.atan: "atan",
        sp.atan2: "atan2",
        sp.acosh: "acosh",
        sp.asinh: "asinh",
        sp.tanh: "tanh",
        sp.atanh: "atanh",
        sp.erf: "erf",
        sp.loggamma: "loggamma",
        sp.exp: "exp",
        sp.Pow: "Pow",
        sp.log: "log",
        sp.Max: "Max",
        sp.Min: "Min",
        sp.Abs: "Abs",
        sp.Heaviside: "Heaviside",
        sp.sign: "sign",
        sp.ceiling: "ceiling",
        sp.floor: "floor",
        sp.Add: "Add",
        sp.Mul: "Mul",
    }
    naming_counter = {k: 0 for k in SYMPY_BUILTIN_NAME}

    def get_operator_name(node: sp.Function):
        ret = f"{SYMPY_BUILTIN_NAME[node.func]}_{naming_counter[node.func]}"
        naming_counter[node.func] += 1
        return ret

    graph = pygraphviz.AGraph(directed=True, rankdir="TB")
    C_FUNC = "#9196f1"  # purple color function node
    C_DATA = "#feb64d"  # orange color for data node
    C_EDGE = "#000000"  # black color for edge

    def add_edge(u: str, v: str, u_color: str = C_DATA, v_color: str = C_DATA):
        """Add an edge from `u` to `v`.

        Args:
            u (str): Name of begin node u.
            v (str): Name of end node v.
            u_color (str, optional): Color of node u. Defaults to '#feb64d'.
            v_color (str, optional): Color of node v. Defaults to '#feb64d'.
        """
        graph.add_node(u, style="filled", shape="ellipse", color=u_color)
        graph.add_node(v, style="filled", shape="ellipse", color=v_color)
        graph.add_edge(u, v, color=C_EDGE, style="solid", penwidth=0.5, arrowsize=0.5)

    for node in nodes:
        if isinstance(node, tuple(SYMPY_BUILTIN_NAME.keys())):
            operator_str = get_operator_name(node)
            for arg in node.args:
                add_edge(_cvt_to_key(arg), operator_str, v_color=C_FUNC)
            add_edge(operator_str, _cvt_to_key(node), u_color=C_FUNC)
        elif isinstance(node, sp.Function):
            for arg in node.args:
                add_edge(_cvt_to_key(arg), str(node), v_color=C_FUNC)
            add_edge(str(node), _cvt_to_key(node), u_color=C_FUNC)
        elif isinstance(node, sp.Derivative):
            add_edge(str(node), _cvt_to_key(node), u_color=C_FUNC)
            add_edge(_cvt_to_key(node.args[0]), str(node), v_color=C_FUNC)
            for arg in node.args[1:]:
                add_edge(_cvt_to_key(arg[0]), str(node), v_color=C_FUNC)

    # export graph to image
    graph.layout()
    image_path = f"{graph_filename}.png"
    dot_path = f"{graph_filename}.dot"
    if len(os.path.dirname(image_path)):
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
    graph.draw(image_path, prog="dot")
    graph.write(dot_path)
    logger.message(
        f"Computational graph has been written to: {image_path} and {dot_path}, "
        "which can be visualized at: https://dreampuf.github.io/GraphvizOnline/"
    )


def _fuse_derivative_nodes(
    derivative_exprs: List[sp.Derivative],
    create_graph: bool = True,
    retain_graph: Optional[bool] = None,
) -> List[FusedDerivativeNode]:
    """Merge derivative nodes and return in list of FusedDerivativeNode after merger.

    Args:
        derivative_exprs (List[sp.Derivative]): Derivatives sympy expression of same
            function, e.g. [Derivative(u(x,y), x), Derivative(u(x,y), y)]
        create_graph (bool, optional): Whether to create the gradient graphs of
            the computing process. Forwarded to each ``FusedDerivativeNode`` so
            that the fused path honors the same flag as the non-fused path.
            Defaults to True.
        retain_graph (Optional[bool]): Whether to retain the forward graph which
            is used to calculate the gradient. Forwarded to each
            ``FusedDerivativeNode``. Defaults to None.

    Returns:
        List[FusedDerivativeNode]: List of FusedDerivativeNode converting from mergeable
            derivatives.
    """

    class DerivativeTrie:
        """Trie for unrolling derivative."""

        def __init__(self, expr: sp.Basic):
            self.expr: sp.Basic = expr
            self.next: Dict["sp.Symbol", "DerivativeTrie"] = {}

    # unroll derivative expressions into a trie structure
    trie_root = DerivativeTrie(derivative_exprs[0].args[0])
    for derivative_expr in derivative_exprs:
        cur_node = trie_root
        for (child, order) in derivative_expr.args[1:]:
            for _ in range(order):
                if child not in cur_node.next:
                    cur_node.next[child] = DerivativeTrie(cur_node.expr.diff(child))
                cur_node = cur_node.next[child]

    def dfs_trie(
        node: DerivativeTrie, fused_derivative_nodes: List[FusedDerivativeNode]
    ) -> None:
        if node.next:
            has_grandchildren = any(child.next for child in node.next.values())
            fused_derivative_nodes.append(
                FusedDerivativeNode(
                    [(node.expr, name) for name in node.next],
                    create_graph=True if has_grandchildren else create_graph,
                    retain_graph=True if has_grandchildren else retain_graph,
                )
            )
        for child in node.next:
            dfs_trie(node.next[child], fused_derivative_nodes)

    # walk on derivative trie in pre-order and log fusable nodes
    fused_derivative_nodes: List[FusedDerivativeNode] = []
    dfs_trie(trie_root, fused_derivative_nodes)

    return fused_derivative_nodes


# jet is only used when the highest derivative order of a model reaches this value,
# reverse mode is usually faster for 1st and 2nd order derivatives
_JET_MIN_ORDER = 3


def _jet_supported(model: arch.Arch) -> Tuple[bool, str]:
    """Whether `model` can compute derivatives by jet, and why it cannot.

    Args:
        model (arch.Arch): Model used in expressions.

    Returns:
        Tuple[bool, str]: Whether jet is supported, and the reason if it is not.
    """
    if not hasattr(model, "jet_supported"):
        return False, "it has no jet_supported method"
    result = model.jet_supported()
    # a model may report only whether it is supported, without giving a reason
    return (result, "") if isinstance(result, bool) else result


def _insert_jet_nodes(
    exprs: List[sp.Basic],
    callable_nodes_group: List[List[nn.Layer]],
    models: Tuple[arch.Arch, ...],
) -> None:
    """Prepend JetNode to each group of callable nodes which needs derivatives of
    model outputs w.r.t. model inputs, only for models whose highest derivative
    order is at least `_JET_MIN_ORDER`. Both pure(e.g. `u__x__x`) and mixed(e.g.
    `u__x__x__y__y`) derivatives are computed by jet.

    All groups share one JetNode for each model, so the derivatives are computed
    only once when the groups are called with the same data_dict.

    Args:
        exprs (List[sp.Basic]): Sympy expression of each group.
        callable_nodes_group (List[List[nn.Layer]]): Callable nodes of each group,
            which will be modified in-place.
        models (Tuple[arch.Arch, ...]): Models used in expressions.
    """
    # requested derivatives of each model as tuples of input keys, in the order
    # of the names given by `_cvt_to_key`, e.g. ("x", "x", "y", "y")
    derivatives: List[Dict[Tuple[str, ...], None]] = [{} for _ in models]
    used: List[List[int]] = [[] for _ in exprs]
    # index of the models which cannot use jet, mapped to the reason
    unsupported: Dict[int, str] = {}
    for gid, single_expr in enumerate(exprs):
        for item in single_expr.atoms(sp.Derivative):
            # derivatives of composite expressions(e.g. (nu * u__x).diff(x)) are
            # left to reverse mode
            if not isinstance(item.args[0], sp.Function):
                continue
            func_name = str(item.args[0].func)
            variables = tuple(
                var.name for var, order in item.args[1:] for _ in range(int(order))
            )
            for mid, model in enumerate(models):
                if model is None or func_name not in model.output_keys:
                    continue
                if any(name not in model.input_keys for name in variables):
                    break
                supported, reason = _jet_supported(model)
                if not supported:
                    unsupported[mid] = reason
                    break
                derivatives[mid][variables] = None
                if mid not in used[gid]:
                    used[gid].append(mid)
                break

    for mid in sorted(unsupported):
        logger.warning(
            f"{type(models[mid]).__name__} does not support jet({unsupported[mid]}), "
            "its derivatives are still computed by reverse mode."
        )

    jet_nodes = {}
    for mid, model in enumerate(models):
        if not derivatives[mid]:
            continue
        max_order = max(len(item) for item in derivatives[mid])
        min_deriv_order = getattr(model, "jet_min_deriv_order", _JET_MIN_ORDER)
        if max_order < min_deriv_order:
            logger.message(
                f"Skip jet for {type(model).__name__} as its highest derivative "
                f"order({max_order}) < {min_deriv_order}, reverse mode is used."
            )
            continue
        jet_nodes[mid] = JetNode(model, list(derivatives[mid]))
        names = sorted("__".join(item) for item in derivatives[mid])
        logger.message(
            f"Use jet for derivatives of {type(model).__name__}: {names}, "
            f"{len(jet_nodes[mid].plan.directions)} direction(s)"
        )

    for gid, mids in enumerate(used):
        callable_nodes_group[gid] = [
            jet_nodes[mid] for mid in sorted(mids) if mid in jet_nodes
        ] + callable_nodes_group[gid]


def lambdify(
    expr: Union[sp.Basic, List[sp.Basic]],
    models: Optional[Union[arch.Arch, Tuple[arch.Arch, ...]]] = None,
    extra_parameters: Optional[Sequence[paddle.Tensor]] = None,
    graph_filename: Optional[str] = None,
    create_graph: bool = True,
    retain_graph: Optional[bool] = None,
    fuse_derivative: bool = False,
    jet: bool = False,
) -> Union[ComposedNode, List[ComposedNode]]:
    """Convert sympy expression to callable function.

    Args:
        expr (Union[sp.Basic, List[sp.Basic]]): Sympy expression(s) to be converted.
            Will return callable functions in list if multiple expressions are given,
            else return one single callable function.
        models (Optional[Union[arch.Arch, Tuple[arch.Arch, ...]]]): Model(s) for
            computing forward result in `LayerNode`.
        extra_parameters (Optional[Sequence[paddle.Tensor]]): Extra learnable parameters.
            Defaults to None.
        graph_filename (Optional[str]): Save computational graph to `graph_filename.png`
            for given `expr`, if `graph_filename` is not None and a valid string,
            such as 'momentum_x'. Defaults to None.
        create_graph (bool, optional): Whether to create the gradient graphs of
            the computing process. When it is True, higher order derivatives are
            supported to compute. When it is False, the gradient graphs of the
            computing process would be discarded. Defaults to True.
        retain_graph (Optional[bool]): Whether to retain the forward graph which
            is used to calculate the gradient. When it is True, the graph would
            be retained, in which way users can calculate backward twice for the
            same graph. When it is False, the graph would be freed. Defaults to None,
            which means it is equal to `create_graph`.
        fuse_derivative (bool, optional): Whether to fuse the derivative nodes.
            For example, if `expr` is 'Derivative(u, x) + Derivative(u, y)'
            It will compute grad(u, x) + grad(u, y) if fuse_derivative=False,
            else will compute sum(grad(u, [x, y])) if fuse_derivative=True as is more
            efficient in backward-graph. Defaults to False, as it is experimental so not
            enabled by default if used independently.
        jet (bool, optional): Whether to compute derivatives of model outputs
            w.r.t. model inputs, both pure(e.g. 'u__x__x__x__x') and mixed(e.g.
            'u__x__x__y__y') ones, by Taylor-mode forward differentiation in one
            pass(see `ppsci.autodiff.jet`) instead of nested `paddle.grad`. Only
            applied to models whose `jet_supported()` returns True(e.g. MLP,
            ModifiedMLP, PirateNet and SPINN) and whose highest derivative order
            reaches `model.jet_min_deriv_order`(defaults to 3, since reverse mode
            is usually faster for lower orders on dense nets). Other derivatives
            still use reverse mode. Defaults to False.

    Returns:
        Union[ComposedNode, List[ComposedNode]]: Callable object(s) for computing expr
            with necessary input(s) data in dict given.

    Examples:
        >>> import paddle
        >>> import ppsci
        >>> import sympy as sp

        >>> a, b, c, x, y = sp.symbols("a b c x y")
        >>> u = sp.Function("u")(x, y)
        >>> v = sp.Function("v")(x, y)
        >>> z = -a + b * (c ** 2) + u * v + 2.3

        >>> model = ppsci.arch.MLP(("x", "y"), ("u", "v"), 4, 16)

        >>> batch_size = 13
        >>> a_tensor = paddle.randn([batch_size, 1])
        >>> b_tensor = paddle.randn([batch_size, 1])
        >>> c_tensor = paddle.randn([batch_size, 1])
        >>> x_tensor = paddle.randn([batch_size, 1])
        >>> y_tensor = paddle.randn([batch_size, 1])

        >>> model_output_dict = model({"x": x_tensor, "y": y_tensor})
        >>> u_tensor, v_tensor = model_output_dict["u"], model_output_dict["v"]

        >>> z_tensor_manually = (
        ...     -a_tensor + b_tensor * (c_tensor ** 2)
        ...     + u_tensor * v_tensor + 2.3
        ... )
        >>> z_tensor_sympy = ppsci.lambdify(z, model)(
        ...     {
        ...         "a": a_tensor,
        ...         "b": b_tensor,
        ...         "c": c_tensor,
        ...         "x": x_tensor,
        ...         "y": y_tensor,
        ...     }
        ... )

        >>> paddle.allclose(z_tensor_manually, z_tensor_sympy).item()
        True
    """
    if not extra_parameters:
        extra_parameters = ()

    # Unwrap DataParallel so JetNode and LayerNode inspect and call the underlying
    # arch directly: DataParallel hides `jet_supported`/`forward_jet` and its
    # dygraph-only `forward` fails during `paddle.jit.to_static` tracing.
    if models is None:
        models = ()
    if isinstance(models, paddle.DataParallel):
        models = models._layers
    if isinstance(models, arch.ModelList):
        models = tuple(models.model_list[i] for i in range(len(models.model_list)))
    if not isinstance(models, (tuple, list)):
        models = (models,)
    models = tuple(
        model._layers if isinstance(model, paddle.DataParallel) else model
        for model in models
        if model is not None
    )

    def _expr_to_callable_nodes(
        single_expr: sp.Basic, graph_filename_: Optional[str] = None
    ) -> List[Node]:
        """Convert sympy expression to a sequence of nodes in topologic order.

        Args:
            single_expr (sp.Basic): Single sympy expression, such as "a+b*c".
            graph_filename_ (Optional[str]): Save computational graph to
                `/path/to/graph_filename.png` for given `expr`, if `graph_filename` is not
                None and a valid string, such as 'momentum_x'. Defaults to None.

        Returns:
            List[Node]: Sequence of callable nodes.
        """
        # NOTE: Those simplify methods may complicate given expr instead, so not use here
        # simplify expression to reduce nodes in tree
        # expr = sp.nsimplify(expr)
        # expr = sp.expand(expr)
        # expr = sp.simplify(expr)

        # remove 1.0 from sympy expression tree
        single_expr = single_expr.subs(1.0, 1)

        # convert sympy expression tree to list of nodes in post-order
        sympy_nodes: List[sp.Basic] = []
        sympy_nodes = _post_traverse(single_expr, sympy_nodes)

        # remove unnecessary symbol nodes already in input dict(except for parameter symbol)
        _parameter_names = tuple(param.name for param in extra_parameters)
        sympy_nodes = [
            node
            for node in sympy_nodes
            if (not node.is_Symbol) or (_cvt_to_key(node) in _parameter_names)
        ]

        # remove duplicated node(s) with topological order kept
        sympy_nodes = list(dict.fromkeys(sympy_nodes))

        # convert sympy node to callable node
        callable_nodes = []
        for i, node in enumerate(sympy_nodes):
            if isinstance(
                node, tuple(SYMPY_TO_PADDLE.keys()) + (sp.Add, sp.Mul, sp.Derivative)
            ):
                if isinstance(node, sp.Derivative):
                    callable_nodes.append(
                        DerivativeNode(node, create_graph, retain_graph)
                    )
                else:
                    callable_nodes.append(OperatorNode(node))
            elif isinstance(node, sp.Function):
                if str(node.func) == equation.DETACH_FUNC_NAME:
                    callable_nodes.append(DetachNode(node))
                    logger.debug(f"Detected detach node {node}")
                else:
                    match_index = None
                    for j, model in enumerate(models):
                        if str(node.func) in model.output_keys:
                            callable_nodes.append(
                                LayerNode(
                                    node,
                                    model,
                                )
                            )
                            if match_index is not None:
                                raise ValueError(
                                    f"Name of function: '{node}' should be unique along given"
                                    f" models, but got same output_key: '{str(node.func)}' "
                                    f"in given models[{match_index}] and models[{j}]."
                                )
                            match_index = j
                    # NOTE: Skip 'sdf' function, which should be already generated in
                    # given data_dict
                    if match_index is None and str(node.func) != "sdf":
                        raise ValueError(
                            f"Node {node} can not match any model in given model(s)."
                        )
            elif node.is_Number or node.is_NumberSymbol:
                callable_nodes.append(ConstantNode(node))
            elif isinstance(node, sp.Symbol):
                callable_nodes.append(
                    ParameterNode(
                        node,
                        *[
                            param
                            for param in extra_parameters
                            if param.name == node.name
                        ],
                    )
                )
            else:
                raise NotImplementedError(
                    f"The node {node} is not supported in lambdify."
                )

        # NOTE: visualize computational graph using 'pygraphviz'
        if isinstance(graph_filename, str):
            _visualize_graph(sympy_nodes, os.path.join(graph_filename, graph_filename_))

        return callable_nodes

    if isinstance(expr, sp.Basic):
        callable_nodes_group = [_expr_to_callable_nodes(expr, "expr")]
    else:
        callable_nodes_group = [
            _expr_to_callable_nodes(expr_i, f"expr_{i}")
            for i, expr_i in enumerate(expr)
        ]

    # [Optional] Fused derivatives nodes that with same function to be differentiated
    while fuse_derivative:
        candidate_pos: List[Tuple[int, int]] = []  # [(group_id, node_id), ...]

        # use 4-nested for-loop to find all potential mergeable derivative nodes
        for i in range(len(callable_nodes_group)):
            for j in range(len(callable_nodes_group[i])):
                # skip non-derivative node
                if not isinstance(callable_nodes_group[i][j], DerivativeNode):
                    continue
                # skip sdf function since it is always already given in data_dict
                if callable_nodes_group[i][j].expr.args[0].name == "sdf":
                    continue
                # skip merged node
                if callable_nodes_group[i][j].merged:
                    continue

                candidate_pos = [[i, j]]
                for ii in range(len(callable_nodes_group)):
                    for jj in range(len(callable_nodes_group[ii])):
                        # skip non-derivative node
                        if not isinstance(callable_nodes_group[ii][jj], DerivativeNode):
                            continue

                        # skip same node
                        if i == ii and j == jj:
                            continue
                        # skip merged node
                        if callable_nodes_group[ii][jj].merged:
                            continue

                        # has same function item
                        if (
                            callable_nodes_group[i][j].expr.args[0]
                            == callable_nodes_group[ii][jj].expr.args[0]
                        ):
                            candidate_pos.append([ii, jj])

                if len(candidate_pos) > 1:
                    break
            if len(candidate_pos) > 1:
                break

        # merge all candidate nodes into one or more FusedDerivativeNode node
        if len(candidate_pos) > 1:
            fused_node_seq = _fuse_derivative_nodes(
                [callable_nodes_group[gid][nid].expr for gid, nid in candidate_pos],
                create_graph=create_graph,
                retain_graph=retain_graph,
            )
            assert isinstance(
                fused_node_seq, list
            ), "'fused_node_seq' should be list of 'FusedDerivativeNode'"
            gid0, nid0 = candidate_pos[0]
            logger.debug(
                f"Fused {len(candidate_pos)} derivatives nodes: "
                f"{[callable_nodes_group[i][j].expr for i, j in candidate_pos]} into"
                f" {len(fused_node_seq)} fuse node sequence: {fused_node_seq} at position: ([{gid0}][{nid0}])"
            )

            # mark merged node
            for i, (gid, nid) in enumerate(candidate_pos):
                assert isinstance(callable_nodes_group[gid][nid], DerivativeNode)
                callable_nodes_group[gid][nid].merged = True

            # replace first mergeable node with fused node sequence(packed in list)
            # then mask the rest merged node to None(except [gid0, nid0])
            for i, (gid, nid) in enumerate(candidate_pos[1:]):
                # keep the end node of each group to avoid generating empty callable
                # node sequence, this will not effect performance since cache strategy
                # in Node.forward
                if nid != len(callable_nodes_group[gid]) - 1:
                    callable_nodes_group[gid][nid] = None

            if nid0 == len(callable_nodes_group[gid0]) - 1:
                callable_nodes_group[gid0].insert(nid0, fused_node_seq)
            else:
                callable_nodes_group[gid0][nid0] = fused_node_seq

            # re-organize callable_nodes_group, remove None element and unpack list
            for i in range(len(callable_nodes_group)):
                tmp = []
                for j in range(len(callable_nodes_group[i])):
                    if isinstance(
                        callable_nodes_group[i][j], (Node, FusedDerivativeNode)
                    ):
                        tmp.append(callable_nodes_group[i][j])
                    elif isinstance(callable_nodes_group[i][j], list) and isinstance(
                        callable_nodes_group[i][j][0], FusedDerivativeNode
                    ):
                        tmp.extend(callable_nodes_group[i][j])
                    else:
                        assert (
                            callable_nodes_group[i][j] is None
                        ), f"Unexpected element: {callable_nodes_group[i][j]}"
                callable_nodes_group[i] = tmp
        else:
            # exit while loop if no more fused
            break

    # [Optional] Compute pure derivatives by jet before other nodes
    if jet:
        _insert_jet_nodes(
            [expr] if isinstance(expr, sp.Basic) else list(expr),
            callable_nodes_group,
            models,
        )

    # Compose callable nodes into one callable object
    if isinstance(expr, sp.Basic):
        return ComposedNode(callable_nodes_group[0])
    else:
        return [ComposedNode(callable_nodes) for callable_nodes in callable_nodes_group]
