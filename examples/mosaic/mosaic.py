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

"""Train, evaluate and infer Mosaic with the PaddleScience Solver."""

import json
from pathlib import Path

import hydra
import numpy as np
import paddle
from data_utils import flatten_noise
from data_utils import load_data
from lora import adapter_state
from lora import inject_lora
from lora import load_adapter
from losses import variable_weights
from losses import weighted_loss
from model_utils import initialize_model
from omegaconf import DictConfig
from rollout import forecast_rollout
from rollout import validate_era5_sequence

import ppsci


def build_model(cfg, config):
    pretrained_path = cfg.MODEL.pretrained_model_path
    uses_adapter = cfg.MODEL.adapter_path or (
        cfg.mode == "train" and cfg.TRAIN.lora_rank
    )
    if not pretrained_path and (cfg.mode != "train" or uses_adapter):
        raise ValueError("Evaluation, inference and LoRA require pretrained weights")
    # Initialize geometry and optional base weights before transferring to GPU.
    paddle.set_device("cpu")
    ppsci.utils.misc.set_random_seed(cfg.seed)
    model = initialize_model(config, cfg.DATA.static_path)
    if pretrained_path:
        state = paddle.load(pretrained_path)
        expected = model.state_dict()
        if set(state) != set(expected) or any(
            state[key].shape != expected[key].shape for key in expected
        ):
            raise ValueError("Paddle weights do not match the model and geometry")
        model.set_state_dict(state)
        del state, expected
    manifest = None
    if cfg.MODEL.adapter_path:
        directory = Path(cfg.MODEL.adapter_path)
        manifest = json.loads((directory / "adapter_config.json").read_text())
        if inject_lora(model, manifest["rank"], manifest["alpha"]) != manifest:
            raise ValueError("LoRA manifest does not match the model")
        load_adapter(model, directory / "adapter.pdparams")
    elif cfg.mode == "train" and cfg.TRAIN.lora_rank:
        manifest = inject_lora(model, cfg.TRAIN.lora_rank, cfg.TRAIN.lora_alpha)
    model.register_input_transform(flatten_noise)
    if cfg.mode == "train":
        model.num_noise_samples = cfg.TRAIN.members
        model.set_recompute(cfg.TRAIN.recompute)
    elif cfg.mode == "eval":
        model.num_noise_samples = cfg.EVAL.members
    model.to(device=cfg.device)
    paddle.set_device(cfg.device)
    ppsci.utils.misc.set_random_seed(cfg.seed)
    return model, manifest


def dataloader(cfg, inputs, labels, train=False):
    options = cfg.TRAIN if train else cfg.EVAL
    return {
        "dataset": {
            "name": "NamedArrayDataset",
            "input": inputs,
            "label": labels,
        },
        "batch_size": options.batch_size,
        "num_workers": cfg.DATA.num_workers,
        "sampler": {"name": "BatchSampler", "shuffle": train, "drop_last": False},
    }


def latitude_weights(latitude):
    weights = np.cos(np.deg2rad(latitude.astype("float64")))
    if weights.sum() <= 0:
        raise ValueError("Latitude weights must have a positive sum")
    return (weights / weights.mean()).astype("float32")


def loss_function(config, latitude, kind):
    weights = paddle.to_tensor(
        latitude_weights(latitude)[:, None]
        * variable_weights(config["variables"])[None]
    )[None, None, None]

    def loss(output, label, weight=None):
        return {
            "forecast": weighted_loss(
                output["forecast"], label["forecast"], weights, kind
            )
        }

    return ppsci.loss.FunctionalLoss(loss)


def train(cfg, model, config, inputs, labels, data, manifest):
    constraint = ppsci.constraint.SupervisedConstraint(
        dataloader(cfg, inputs, labels, train=True),
        loss_function(config, data["latitude"], cfg.TRAIN.loss),
        name="ERA5",
    )
    optimizer = ppsci.optimizer.SGD(cfg.TRAIN.learning_rate)(model)
    solver = ppsci.solver.Solver(
        model,
        constraint={constraint.name: constraint},
        output_dir=cfg.output_dir,
        optimizer=optimizer,
        epochs=cfg.TRAIN.epochs,
        iters_per_epoch=cfg.TRAIN.iters_per_epoch,
        save_freq=cfg.TRAIN.save_freq,
        log_freq=cfg.log_freq,
        seed=cfg.seed,
        checkpoint_path=cfg.TRAIN.checkpoint_path,
    )
    solver.train()
    if solver.rank == 0:
        output = Path(cfg.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        if manifest:
            paddle.save(adapter_state(model), str(output / "adapter.pdparams"))
            (output / "adapter_config.json").write_text(json.dumps(manifest, indent=2))
        else:
            paddle.save(model.state_dict(), str(output / "model.pdparams"))
            (output / "config.json").write_text(json.dumps(config, indent=2))
        (output / "training.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "data": str(Path(cfg.DATA.train_path).resolve()),
                    "sample_indices": list(
                        range(
                            cfg.DATA.start_index,
                            cfg.DATA.start_index + len(inputs["state"]),
                        )
                    ),
                    "loss_type": cfg.TRAIN.loss,
                    "ensemble_members": cfg.TRAIN.members,
                    "epochs": cfg.TRAIN.epochs,
                },
                indent=2,
            )
        )


def evaluate(cfg, model, config, inputs, labels, data, std):
    lat = paddle.to_tensor(latitude_weights(data["latitude"]))[
        None, None, None, :, None
    ]
    scale = paddle.to_tensor(std)

    def rmse(output, label):
        error = (
            output["forecast"].mean(axis=1, keepdim=True) - label["forecast"]
        ) * scale
        values = ((error.square() * lat).mean(axis=(0, 1, 2, 3))).sqrt()
        return {name: values[i] for i, name in enumerate(config["variables"])}

    validator = ppsci.validate.SupervisedValidator(
        dataloader(cfg, inputs, labels),
        loss_function(config, data["latitude"], "mse"),
        metric={"RMSE": ppsci.metric.FunctionalMetric(rmse)},
        name="ERA5",
    )
    solver = ppsci.solver.Solver(
        model,
        output_dir=cfg.output_dir,
        validator={validator.name: validator},
        eval_with_no_grad=True,
        seed=cfg.seed,
        log_freq=cfg.log_freq,
    )
    _, metrics = solver.eval()
    if solver.rank == 0:
        output = Path(cfg.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "evaluation.json").write_text(json.dumps(metrics, indent=2))


def inference(cfg, model, config, inputs, labels, data, mean, std):
    steps = cfg.INFER.rollout_steps
    solver = ppsci.solver.Solver(model, output_dir=cfg.output_dir, seed=cfg.seed)
    if steps == 1:
        normalized = solver.predict(
            inputs, batch_size=cfg.INFER.batch_size, return_numpy=True
        )["forecast"]
        target = labels["forecast"] * std + mean
    else:
        index = cfg.DATA.start_index
        validate_era5_sequence(data, index, steps)

        def predict(history, phase, noise):
            return solver.predict(
                {
                    "state": history[:, None],
                    "time": phase[:, None],
                    "noise": noise[:, None],
                },
                batch_size=cfg.INFER.batch_size,
                return_numpy=True,
            )["forecast"]

        normalized = forecast_rollout(
            predict,
            data["state"][index : index + 1],
            data["time"][index : index + 1],
            mean,
            std,
            config["noise_dim"],
            cfg.seed,
            steps,
        )
        target = data["target"][index : index + steps][None]
    if not np.isfinite(normalized).all():
        raise ValueError("Non-finite forecast")
    forecast = normalized * std + mean
    error = (forecast - target).astype("float64")
    weights = latitude_weights(data["latitude"])[None, None, None, :, None]
    rmse = np.sqrt(np.mean(error**2 * weights, axis=(0, 1, 2, 3)))
    if solver.rank == 0:
        output = Path(cfg.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        np.savez(
            output / "prediction.npz",
            forecast=forecast,
            normalized=normalized,
            longitude=data["longitude"],
            latitude=data["latitude"],
        )
        report = {
            "data_path": str(Path(cfg.DATA.infer_path).resolve()),
            "sample_index": cfg.DATA.start_index,
            "sample_count": len(forecast),
            "rollout_steps": steps,
            "seed": cfg.seed,
            "amp_dtype": "float32",
            "shape": list(forecast.shape),
            "area_weighted_rmse": dict(zip(config["variables"], map(float, rmse))),
        }
        (output / "inference.json").write_text(json.dumps(report, indent=2))
        ppsci.utils.logger.info(f"Forecast saved to {output / 'prediction.npz'}")


@hydra.main(version_base=None, config_path="conf", config_name="mosaic.yaml")
def main(cfg: DictConfig):
    if cfg.mode not in ("train", "eval", "infer"):
        raise ValueError("Choose mode=train, eval or infer")
    if cfg.TRAIN.members < 1 or cfg.EVAL.members < 1:
        raise ValueError("Ensemble members must be positive")
    if cfg.mode == "train" and cfg.TRAIN.loss not in ("mse", "mae", "crps"):
        raise ValueError("TRAIN.loss must be mse, mae or crps")
    if cfg.mode == "train" and cfg.TRAIN.loss == "crps" and cfg.TRAIN.members < 2:
        raise ValueError("Fair CRPS requires TRAIN.members>=2")
    if cfg.INFER.rollout_steps < 1:
        raise ValueError("INFER.rollout_steps must be positive")
    if (
        cfg.mode == "infer"
        and cfg.INFER.rollout_steps > 1
        and cfg.DATA.num_samples != 1
    ):
        raise ValueError("Set DATA.num_samples=1 for autoregressive inference")
    config = json.loads(Path(cfg.MODEL.config_path).read_text())
    inputs, labels, data, mean, std = load_data(cfg, config)
    model, manifest = build_model(cfg, config)
    if cfg.mode == "train":
        train(cfg, model, config, inputs, labels, data, manifest)
    elif cfg.mode == "eval":
        evaluate(cfg, model, config, inputs, labels, data, std)
    else:
        inference(cfg, model, config, inputs, labels, data, mean, std)


if __name__ == "__main__":
    main()
