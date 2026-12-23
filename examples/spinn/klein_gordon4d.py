"""
4D (3D + time) Klein-Gordon equation solved with SPINN.

Reference: https://github.com/stnamjef/SPINN

Verified metrics (20 epochs, 20,000 steps, nt=24, nc=24, 25^4 eval grid on A100):
- `python klein_gordon4d.py cuda_graph=1`:
  l2_err = 3.2491e-03, rmse = 2.4652e-03
- `python klein_gordon4d.py cinn=1 jet=1 cuda_graph=1`:
  l2_err = 3.2004e-03, rmse = 2.4283e-03
"""

from os import path as osp

import hydra
import numpy as np
import paddle
import sympy as sp
from omegaconf import DictConfig

import ppsci
from ppsci.utils import logger

dtype = paddle.get_default_dtype()


def save_result(filename, x, y, z, u_pred_slice, u_ref_slice):
    """Save the final time slice (x, y, z) to a VTU file."""
    xm, ym, zm = np.meshgrid(x[:, 0], y[:, 0], z[:, 0], indexing="ij")
    ppsci.visualize.save_vtu_from_dict(
        filename,
        {
            "x": xm.reshape(-1, 1),
            "y": ym.reshape(-1, 1),
            "z": zm.reshape(-1, 1),
            "u_pred": u_pred_slice.reshape(-1, 1),
            "u_ref": u_ref_slice.reshape(-1, 1),
        },
        ("x", "y", "z"),
        ("u_pred", "u_ref"),
    )


def _klein_gordon4d_exact_u(k, t, x, y, z):
    tm, xm, ym, zm = np.meshgrid(
        t[:, 0], x[:, 0], y[:, 0], z[:, 0], indexing="ij", sparse=True
    )
    u = (xm + ym + zm) * np.cos(k * tm) + xm * ym * zm * np.sin(k * tm)
    return u.astype(dtype)[..., None]


def _klein_gordon4d_source_term(k, t, x, y, z):
    u_gt = _klein_gordon4d_exact_u(k, t, x, y, z)
    # u_tt - u_xx - u_yy - u_zz + u^2 = -k^2 * u + u^2
    return (u_gt**2 - (k**2) * u_gt).astype(dtype)


class KleinGordon4DSampler:
    """Resampling generator for 4D (t, x, y, z) SPINN interior, IC, and BC grids."""

    def __init__(self, k: float, t_max: float, nt: int, nc: int, resample_freq: int):
        self.k = k
        self.t_max = t_max
        self.nt = nt
        self.nc = nc
        self.resample_freq = resample_freq
        self.iter = 0
        self._gen()

    def _gen(self):
        tc = np.random.uniform(0.0, self.t_max, [self.nt, 1]).astype(dtype)
        xc, yc, zc = (
            np.random.uniform(-1.0, 1.0, [self.nc, 1]).astype(dtype) for _ in range(3)
        )
        self._interior = {
            "t": tc,
            "x": xc,
            "y": yc,
            "z": zc,
            "fc": _klein_gordon4d_source_term(self.k, tc, xc, yc, zc),
        }

        xi, yi, zi = np.meshgrid(
            xc[:, 0], yc[:, 0], zc[:, 0], indexing="ij", sparse=True
        )
        self._ic = {
            "t": np.zeros([1, 1], dtype=dtype),
            "x": xc,
            "y": yc,
            "z": zc,
            "ui": (xi + yi + zi).astype(dtype)[None, ..., None],
            "uti": (self.k * xi * yi * zi).astype(dtype)[None, ..., None],
        }

        # 6 spatial boundary faces: x = +-1, y = +-1, z = +-1
        self._bcs = []
        for axis in range(3):
            for val in (1.0, -1.0):
                coords = [xc, yc, zc]
                coords[axis] = np.asarray([[val]], dtype=dtype)
                xb, yb, zb = coords
                self._bcs.append(
                    {
                        "t": tc,
                        "x": xb,
                        "y": yb,
                        "z": zb,
                        "ub": _klein_gordon4d_exact_u(self.k, tc, xb, yb, zb),
                    }
                )

    def interior_input(self):
        self.iter += 1
        if self.iter % self.resample_freq == 0:
            self._gen()
        return self._interior

    def ic_input(self):
        return self._ic

    def bc_input(self, idx: int):
        return self._bcs[idx]


def generate_test_klein_gordon4d(k: float, t_max: float, nt_test: int, nc_test: int):
    t = np.linspace(0.0, t_max, nt_test, dtype=dtype).reshape(-1, 1)
    x = np.linspace(-1.0, 1.0, nc_test, dtype=dtype).reshape(-1, 1)
    y, z = x.copy(), x.copy()
    return t, x, y, z, _klein_gordon4d_exact_u(k, t, x, y, z)


def _evaluate_and_save(cfg: DictConfig, predict_fn):
    t, x, y, z, u_gt = generate_test_klein_gordon4d(
        cfg.k, cfg.t_max, cfg.EVAL.nt, cfg.EVAL.nc
    )
    u_pred = predict_fn({"t": t, "x": x, "y": y, "z": z})
    l2_err = np.linalg.norm(u_pred - u_gt) / np.linalg.norm(u_gt)
    rmse = np.sqrt(np.mean((u_pred - u_gt) ** 2))
    logger.message(f"l2_err = {l2_err:.4e}, rmse = {rmse:.4e}")
    save_result(
        osp.join(cfg.output_dir, "klein_gordon4d_t_final.vtu"),
        x,
        y,
        z,
        u_pred[-1],
        u_gt[-1],
    )


def train(cfg: DictConfig):
    # set model
    model = ppsci.arch.SPINN(**cfg.MODEL)

    # set equation
    if cfg.jet:
        t, x, y, z = sp.symbols("t x y z")
        u = sp.Function("u")(t, x, y, z)
        pde_expr = {
            "klein_gordon": u.diff(t, 2)
            - u.diff(x, 2)
            - u.diff(y, 2)
            - u.diff(z, 2)
            + u**2
        }
        ic_expr = {"u": u, "u_t": u.diff(t)}
        equation = None
    else:
        equation = {"KleinGordon": ppsci.equation.KleinGordon(3, model)}
        pde_expr = equation["KleinGordon"].equations
        ic_expr = {"u": lambda out: out["u"], "u_t": equation["KleinGordon"].u_t}

    # set data sampler
    sampler = KleinGordon4DSampler(
        k=cfg.k,
        t_max=cfg.t_max,
        nt=cfg.TRAIN.nt,
        nc=cfg.TRAIN.nc,
        resample_freq=cfg.TRAIN.resample_freq,
    )

    pde_constraint = ppsci.constraint.SupervisedConstraint(
        {
            "dataset": {
                "name": "ContinuousNamedArrayDataset",
                "input": sampler.interior_input,
                "label": lambda batch: {"klein_gordon": batch["fc"]},
            },
        },
        output_expr=pde_expr,
        loss=ppsci.loss.MSELoss("mean"),
        name="PDE",
    )

    ic_constraint = ppsci.constraint.SupervisedConstraint(
        {
            "dataset": {
                "name": "ContinuousNamedArrayDataset",
                "input": sampler.ic_input,
                "label": lambda batch: {"u": batch["ui"], "u_t": batch["uti"]},
            },
        },
        output_expr=ic_expr,
        loss=ppsci.loss.MSELoss("mean"),
        name="IC",
    )

    constraint = {
        pde_constraint.name: pde_constraint,
        ic_constraint.name: ic_constraint,
    }

    for i in range(6):
        bc_constraint_i = ppsci.constraint.SupervisedConstraint(
            {
                "dataset": {
                    "name": "ContinuousNamedArrayDataset",
                    "input": lambda idx=i: sampler.bc_input(idx),
                    "label": lambda batch: {"u": batch["ub"]},
                },
            },
            output_expr={"u": lambda out: out["u"]},
            loss=ppsci.loss.MSELoss("mean"),
            name=f"BC{i}",
        )
        constraint[bc_constraint_i.name] = bc_constraint_i

    # set optimizer
    lr_scheduler = ppsci.optimizer.lr_scheduler.ExponentialDecay(
        **cfg.TRAIN.lr_scheduler
    )()
    optimizer = ppsci.optimizer.Adam(lr_scheduler)(model)

    # initialize solver
    solver = ppsci.solver.Solver(
        model,
        constraint,
        optimizer=optimizer,
        equation=equation,
        cfg=cfg,
    )
    # train model
    solver.train()

    # evaluate after training
    _evaluate_and_save(
        cfg, lambda inp: solver.predict(inp, batch_size=None, return_numpy=True)["u"]
    )


def evaluate(cfg: DictConfig):
    # set model
    model = ppsci.arch.SPINN(**cfg.MODEL)
    solver = ppsci.solver.Solver(model, cfg=cfg)
    _evaluate_and_save(
        cfg, lambda inp: solver.predict(inp, batch_size=None, return_numpy=True)["u"]
    )


def export(cfg: DictConfig):
    # set model
    model = ppsci.arch.SPINN(**cfg.MODEL)
    solver = ppsci.solver.Solver(model, cfg=cfg)

    from paddle.static import InputSpec

    input_spec = [
        {key: InputSpec([None, 1], "float32", name=key) for key in model.input_keys},
    ]
    solver.export(input_spec, cfg.INFER.export_path, with_onnx=False)


def inference(cfg: DictConfig):
    from deploy.python_infer import GeneralPredictor

    predictor = GeneralPredictor(cfg)
    _evaluate_and_save(
        cfg,
        lambda inp: dict(
            zip(cfg.MODEL.output_keys, predictor.predict(inp, batch_size=None).values())
        )["u"],
    )


@hydra.main(version_base=None, config_path="./conf", config_name="klein_gordon4d.yaml")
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
            f"cfg.mode must be in ['train', 'eval', 'export', 'infer'], "
            f"but got '{cfg.mode}'."
        )


if __name__ == "__main__":
    main()
