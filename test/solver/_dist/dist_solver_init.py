"""Runs inside `paddle.distributed.launch`; exercises Solver's DDP branches."""

import sys

import numpy as np
import paddle
import paddle.distributed as dist

import ppsci


def main():
    paddle.seed(42)
    model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 8)
    sched = ppsci.optimizer.lr_scheduler.Constant(learning_rate=1e-2)
    optimizer = ppsci.optimizer.Adam(sched)(model)
    constraint = ppsci.constraint.InteriorConstraint(
        {"u": lambda out: out["u"]},
        {"u": 0},
        ppsci.geometry.Rectangle((0.0, 0.0), (1.0, 1.0)),
        {"dataset": "IterableNamedArrayDataset", "iters_per_epoch": 1, "batch_size": 8},
        ppsci.loss.MSELoss("mean"),
        name="EQ",
    )
    solver = ppsci.solver.Solver(
        model,
        {"EQ": constraint},
        output_dir="/tmp/dist_solver_init",
        optimizer=optimizer,
        epochs=1,
        iters_per_epoch=1,
        log_freq=100,
        device="gpu",
    )

    # `fleet.init` ran, the model is DataParallel and exposes arch attributes
    assert dist.get_world_size() == 2, dist.get_world_size()
    assert isinstance(solver.model, paddle.DataParallel), type(solver.model)
    assert tuple(solver.model.input_keys) == ("x", "y")
    assert tuple(solver.model.output_keys) == ("u",)
    assert solver.world_size == 2

    solver.train()
    print(f"RANK{dist.get_rank()}_OK steps={solver.global_step}", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
