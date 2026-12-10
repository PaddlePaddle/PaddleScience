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

from pathlib import Path

import hydra
import numpy as np
import paddle
from omegaconf import DictConfig

import ppsci

LOSS_KEYS = ("recon_loss", "mu_loss", "diff_loss", "prior_loss")


def joint_loss(output, label=None, weight=None):
    return {key: output[key] for key in LOSS_KEYS}


def evaluate(cfg, model):
    validator = ppsci.validate.SupervisedValidator(
        {
            "dataset": {
                "name": "NPZDataset",
                "file_path": cfg.DATA.eval_path,
                "input_keys": tuple(cfg.MODEL.input_keys),
                "label_keys": tuple(cfg.MODEL.output_keys),
                "alias_dict": {cfg.MODEL.output_keys[0]: "target"},
            },
            "batch_size": cfg.EVAL.batch_size,
            "num_workers": cfg.DATA.num_workers,
        },
        ppsci.loss.MSELoss(),
        metric={"MSE": ppsci.metric.MSE()},
        name="Radar",
    )
    solver = ppsci.solver.Solver(
        model,
        output_dir=cfg.output_dir,
        validator={validator.name: validator},
        pretrained_model_path=cfg.EVAL.pretrained_model_path,
        eval_with_no_grad=True,
        seed=cfg.seed,
    )
    solver.eval()


def train(cfg, model):
    constraint = ppsci.constraint.SupervisedConstraint(
        {
            "dataset": {
                "name": "NPZDataset",
                "file_path": cfg.DATA.train_path,
                "input_keys": (*cfg.MODEL.input_keys, "target"),
                "label_keys": (),
            },
            "batch_size": cfg.TRAIN.batch_size,
            "sampler": {"name": "BatchSampler", "shuffle": True, "drop_last": False},
            "num_workers": cfg.DATA.num_workers,
        },
        ppsci.loss.FunctionalLoss(joint_loss),
        output_expr={key: (lambda out, key=key: out[key]) for key in LOSS_KEYS},
        name="Radar",
    )
    optimizer = ppsci.optimizer.Adam(
        cfg.TRAIN.learning_rate, grad_clip=paddle.nn.ClipGradByGlobalNorm(1.0)
    )(model)
    steps = cfg.TRAIN.iters_per_epoch or len(constraint.data_loader)
    solver = ppsci.solver.Solver(
        model,
        {constraint.name: constraint},
        cfg.output_dir,
        optimizer,
        epochs=cfg.TRAIN.epochs,
        iters_per_epoch=steps,
        save_freq=cfg.TRAIN.save_freq,
        log_freq=cfg.log_freq,
        seed=cfg.seed,
        pretrained_model_path=cfg.TRAIN.pretrained_model_path,
        checkpoint_path=cfg.TRAIN.checkpoint_path,
    )
    solver.train()


def inference(cfg, model):
    data = ppsci.utils.reader.load_npz_file(
        cfg.DATA.infer_path, tuple(cfg.MODEL.input_keys)
    )
    solver = ppsci.solver.Solver(
        model,
        output_dir=cfg.output_dir,
        pretrained_model_path=cfg.INFER.pretrained_model_path,
        seed=cfg.seed,
    )
    prediction = solver.predict(
        data, batch_size=cfg.INFER.batch_size, return_numpy=True
    )
    output = Path(cfg.output_dir) / "prediction.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **prediction)
    ppsci.utils.logger.info(f"Forecast saved to {output}")


@hydra.main(version_base=None, config_path="conf", config_name="stldm_hko.yaml")
def main(cfg: DictConfig):
    ppsci.utils.misc.set_random_seed(cfg.seed)
    path_key = {"train": "train_path", "eval": "eval_path", "infer": "infer_path"}
    if cfg.mode not in path_key:
        raise ValueError(f"Unsupported mode {cfg.mode}; choose train, eval or infer.")
    if not cfg.DATA[path_key[cfg.mode]]:
        raise ValueError(f"Set DATA.{path_key[cfg.mode]} to a prepared NPZ file.")
    if (
        cfg.mode in ("eval", "infer")
        and not cfg[cfg.mode.upper()].pretrained_model_path
    ):
        raise ValueError(
            f"Set {cfg.mode.upper()}.pretrained_model_path to Paddle weights."
        )
    model_options = dict(cfg.MODEL)
    model_options.update(cfg.SAMPLING)
    model = ppsci.arch.STLDM(**model_options)
    if cfg.mode == "train":
        train(cfg, model)
    elif cfg.mode == "eval":
        evaluate(cfg, model)
    elif cfg.mode == "infer":
        inference(cfg, model)
    else:
        raise ValueError(f"Unsupported mode {cfg.mode}; choose train, eval or infer.")


if __name__ == "__main__":
    main()
