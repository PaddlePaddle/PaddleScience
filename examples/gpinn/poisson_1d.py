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

# Reference: https://github.com/lu-group/gpinn/blob/main/src/poisson_1d.py

from os import path as osp

import hydra
import numpy as np
import paddle
import sympy as sp
from matplotlib import pyplot as plt
from omegaconf import DictConfig

import ppsci
from ppsci.autodiff import jacobian


class gPINN1D(ppsci.equation.PDE):
    def __init__(self, invar: str, trial_solution: sp.Basic):
        """Residuals of the 1D Poisson equation, differentiated from `trial_solution`.

        Args:
            invar (str): Name of the independent variable.
            trial_solution (sp.Basic): Trial solution as a sympy expression of the
                independent variable and the model output, e.g.
                `x + sp.tanh(x) * sp.tanh(sp.pi - x) * u`, with `u` the model output.
        """
        super().__init__()
        x = self.create_symbols(invar)

        # The residuals differentiate the trial solution rather than the model output
        # directly. Its derivatives of the model output stay at order <= 3, so jet can
        # be used, and the trial solution is not needed as an output transform.
        dy_xx = trial_solution.diff(x, 2)
        dy_xxx = trial_solution.diff(x, 3)

        f = 8 * sp.sin(8 * x)
        for i in range(1, 5):
            f += i * sp.sin(i * x)

        df_x = (
            sp.cos(x)
            + 4 * sp.cos(2 * x)
            + 9 * sp.cos(3 * x)
            + 16 * sp.cos(4 * x)
            + 64 * sp.cos(8 * x)
        )

        self.add_equation("res1", -dy_xx - f)
        self.add_equation("res2", -dy_xxx - df_x)


def trial_solution(invar: str, outvar: str) -> sp.Basic:
    """Trial solution u = x + tanh(x) * tanh(pi - x) * N(x), with N the model output.

    It enforces u(0) = 0 and u(pi) = pi for any N, so no boundary constraint is
    needed. Written as a sympy expression it can be differentiated by
    `gPINN1D` and evaluated by `lambdify` on its own.
    """
    x = sp.symbols(invar)
    n = sp.Function(outvar)(x)
    return x + sp.tanh(x) * sp.tanh(sp.pi - x) * n


def train(cfg: DictConfig):
    # set model
    model = ppsci.arch.MLP(**cfg.MODEL)

    invar: str = cfg.MODEL.input_keys[0]
    outvar: str = cfg.MODEL.output_keys[0]

    # set trial solution, which the model output is only one term of
    u_trial = trial_solution(invar, outvar)

    # set equation
    equation = {"gPINN": gPINN1D(invar, u_trial)}

    # set geometry
    geom = {"line": ppsci.geometry.Interval(0, np.pi)}

    # set dataloader config
    train_dataloader_cfg = {
        "dataset": "IterableNamedArrayDataset",
        "iters_per_epoch": cfg.TRAIN.iters_per_epoch,
    }

    # set constraint
    pde_constraint = ppsci.constraint.InteriorConstraint(
        equation["gPINN"].equations,
        {"res1": 0, "res2": 0},
        geom["line"],
        {**train_dataloader_cfg, "batch_size": cfg.NPOINT_PDE},
        ppsci.loss.MSELoss("mean", weight={"res2": 0.01}),
        evenly=True,
        name="EQ",
    )
    # wrap constraints together
    constraint = {
        pde_constraint.name: pde_constraint,
    }

    # set optimizer
    optimizer = ppsci.optimizer.Adam(0.001)(model)

    # set validator
    def u_solution(in_):
        x = in_[invar]
        sol = x + 1 / 8 * np.sin(8 * x)
        for i in range(1, 5):
            sol += 1 / i * np.sin(i * x)
        return sol

    l2rel_validator = ppsci.validate.GeometryValidator(
        {outvar: u_trial},
        {outvar: u_solution},
        geom["line"],
        {
            "dataset": "NamedArrayDataset",
            "total_size": cfg.NPOINT_PDE_EVAL,
            "batch_size": cfg.EVAL.batch_size,
            "sampler": {"name": "BatchSampler"},
        },
        ppsci.loss.MSELoss("mean"),
        evenly=True,
        metric={f"L2Rel({outvar})": ppsci.metric.L2Rel()},
        name="L2Rel",
    )
    validator = {l2rel_validator.name: l2rel_validator}

    # initialize solver
    solver = ppsci.solver.Solver(
        model,
        constraint,
        optimizer=optimizer,
        equation=equation,
        geom=geom,
        validator=validator,
        cfg=cfg,
    )
    # train model
    solver.train()
    # evaluate after finished training
    solver.eval()

    # visualize prediction for outvar
    # `predict` calls its expressions directly, so convert the trial solution once
    u_trial_func = ppsci.lambdify(u_trial, model)
    x = geom["line"].uniform_points(1000)
    plt.figure()
    plt.plot(x, u_solution({invar: x}), label="Exact", color="black")
    plt.plot(
        x,
        solver.predict({invar: x}, return_numpy=True, expr_dict={outvar: u_trial_func})[
            outvar
        ],
        label="gPINN, w = 0.01",
        color="red",
        linestyle="dashed",
    )
    plt.legend(frameon=False)
    plt.xlabel(invar)
    plt.ylabel(outvar)

    x = geom["line"].uniform_points(15, boundary=False)
    plt.plot(x, u_solution({invar: x}), color="black", marker="o", linestyle="none")
    # save visualization result for prediction of outvar
    plt.savefig(osp.join(cfg.output_dir, f"pred_{outvar}.png"))
    plt.clf()

    # visualize prediction for du/dx
    x = geom["line"].uniform_points(1000)
    plt.figure()

    def du_x(x: np.ndarray) -> np.ndarray:
        return (
            1
            + np.cos(x)
            + np.cos(2 * x)
            + np.cos(3 * x)
            + np.cos(4 * x)
            + np.cos(8 * x)
        )

    plt.plot(x, du_x(x), label="Exact", color="black")
    plt.plot(
        x,
        solver.predict(
            {invar: x},
            return_numpy=True,
            expr_dict={
                f"d{outvar}d{invar}": lambda out: jacobian(
                    u_trial_func(out), out[invar]
                )
            },
            no_grad=False,
        )[f"d{outvar}d{invar}"],
        label="gPINN, w = 0.01",
        color="red",
        linestyle="dashed",
    )
    x = geom["line"].uniform_points(15, boundary=False)
    plt.plot(x, du_x(x), color="black", marker="o", linestyle="none")
    plt.legend(frameon=False)
    plt.xlabel(invar)
    plt.ylabel(outvar)
    # save visualization result of prediction 'du/dx'
    plt.savefig(osp.join(cfg.output_dir, f"pred_d{outvar}d{invar}.png"))


def evaluate(cfg: DictConfig):
    # set model
    model = ppsci.arch.MLP(**cfg.MODEL)

    invar: str = cfg.MODEL.input_keys[0]
    outvar: str = cfg.MODEL.output_keys[0]

    # set trial solution, which the model output is only one term of
    u_trial = trial_solution(invar, outvar)

    # set geometry
    geom = {"line": ppsci.geometry.Interval(0, np.pi)}

    # set validator
    def u_solution(in_):
        x = in_[invar]
        sol = x + 1 / 8 * np.sin(8 * x)
        for i in range(1, 5):
            sol += 1 / i * np.sin(i * x)
        return sol

    l2rel_validator = ppsci.validate.GeometryValidator(
        {outvar: u_trial},
        {outvar: u_solution},
        geom["line"],
        {
            "dataset": "NamedArrayDataset",
            "total_size": cfg.NPOINT_PDE_EVAL,
            "batch_size": cfg.EVAL.batch_size,
            "sampler": {"name": "BatchSampler"},
        },
        ppsci.loss.MSELoss("mean"),
        evenly=True,
        metric={f"L2Rel({outvar})": ppsci.metric.L2Rel()},
        name="L2Rel",
    )
    validator = {l2rel_validator.name: l2rel_validator}

    # initialize solver
    solver = ppsci.solver.Solver(
        model,
        geom=geom,
        validator=validator,
        cfg=cfg,
    )
    # evaluate after finished training
    solver.eval()

    # visualize prediction for outvar
    # `predict` calls its expressions directly, so convert the trial solution once
    u_trial_func = ppsci.lambdify(u_trial, model)
    x = geom["line"].uniform_points(1000)
    plt.figure()
    plt.plot(x, u_solution({invar: x}), label="Exact", color="black")
    plt.plot(
        x,
        solver.predict({invar: x}, return_numpy=True, expr_dict={outvar: u_trial_func})[
            outvar
        ],
        label="gPINN, w = 0.01",
        color="red",
        linestyle="dashed",
    )
    plt.legend(frameon=False)
    plt.xlabel(invar)
    plt.ylabel(outvar)

    x = geom["line"].uniform_points(15, boundary=False)
    plt.plot(x, u_solution({invar: x}), color="black", marker="o", linestyle="none")
    # save visualization result for prediction of outvar
    plt.savefig(osp.join(cfg.output_dir, f"pred_{outvar}.png"))
    plt.clf()

    # visualize prediction for du/dx
    x = geom["line"].uniform_points(1000)
    plt.figure()

    def du_x(x):
        return (
            1
            + np.cos(x)
            + np.cos(2 * x)
            + np.cos(3 * x)
            + np.cos(4 * x)
            + np.cos(8 * x)
        )

    plt.plot(x, du_x(x), label="Exact", color="black")
    plt.plot(
        x,
        solver.predict(
            {invar: x},
            return_numpy=True,
            expr_dict={
                f"d{outvar}d{invar}": lambda out: jacobian(
                    u_trial_func(out), out[invar]
                )
            },
            no_grad=False,
        )[f"d{outvar}d{invar}"],
        label="gPINN, w = 0.01",
        color="red",
        linestyle="dashed",
    )
    x = geom["line"].uniform_points(15, boundary=False)
    plt.plot(x, du_x(x), color="black", marker="o", linestyle="none")
    plt.legend(frameon=False)
    plt.xlabel(invar)
    plt.ylabel(outvar)
    # save visualization result of prediction 'du/dx'
    plt.savefig(osp.join(cfg.output_dir, f"pred_d{outvar}d{invar}.png"))


def export(cfg: DictConfig):
    # set model
    model = ppsci.arch.MLP(**cfg.MODEL)
    invar: str = cfg.MODEL.input_keys[0]
    outvar: str = cfg.MODEL.output_keys[0]

    # Include the parameter-free trial solution so the static model returns physical u.
    def output_transform(in_, out):
        x = in_[invar]
        return {outvar: x + paddle.tanh(x) * paddle.tanh(np.pi - x) * out[outvar]}

    model.register_output_transform(output_transform)

    # initialize solver
    solver = ppsci.solver.Solver(
        model,
        cfg=cfg,
    )

    # export model
    from paddle.static import InputSpec

    input_spec = [
        {key: InputSpec([None, 1], "float32", name=key) for key in model.input_keys},
    ]
    solver.export(input_spec, cfg.INFER.export_path)


def inference(cfg: DictConfig):
    from deploy.python_infer import GeneralPredictor

    invar: str = cfg.MODEL.input_keys[0]
    outvar: str = cfg.MODEL.output_keys[0]

    # set geometry
    geom = {"line": ppsci.geometry.Interval(0, np.pi)}
    input_dict = {invar: geom["line"].uniform_points(cfg.INFER.total_size)}

    predictor = GeneralPredictor(cfg)
    output_dict = predictor.predict(input_dict, cfg.INFER.batch_size)

    # The export-time output transform already returns the physical trial solution.
    output_dict = {
        store_key: output_dict[infer_key]
        for store_key, infer_key in zip(cfg.MODEL.output_keys, output_dict.keys())
    }
    np.savez(
        osp.join(cfg.output_dir, f"infer_{outvar}.npz"), **input_dict, **output_dict
    )

    def u_solution(in_):
        x = in_[invar]
        sol = x + 1 / 8 * np.sin(8 * x)
        for i in range(1, 5):
            sol += 1 / i * np.sin(i * x)
        return sol

    x = input_dict[invar]
    plt.figure()
    plt.plot(x, u_solution(input_dict), label="Exact", color="black")
    plt.plot(
        x,
        output_dict[outvar],
        label="gPINN, w = 0.01",
        color="red",
        linestyle="dashed",
    )
    plt.legend(frameon=False)
    plt.xlabel(invar)
    plt.ylabel(outvar)

    x = geom["line"].uniform_points(15, boundary=False)
    plt.plot(x, u_solution({invar: x}), color="black", marker="o", linestyle="none")
    plt.savefig(osp.join(cfg.output_dir, f"pred_{outvar}.png"))
    plt.clf()


@hydra.main(version_base=None, config_path="./conf", config_name="poisson_1d.yaml")
def main(cfg: DictConfig):
    if cfg.mode == "train":
        train(cfg)
    elif cfg.mode == "eval":
        evaluate(cfg)
    elif cfg.mode == "export":
        export(cfg)
    elif cfg.mode == "infer":
        inference(cfg)
    else:
        raise ValueError(
            f"cfg.mode should in ['train', 'eval', 'export', 'infer'], but got '{cfg.mode}'"
        )


if __name__ == "__main__":
    main()
