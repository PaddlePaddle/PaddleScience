"""Weather RF training and forecasting with standard PaddleScience components.

Model license and attribution: ../../ppsci/arch/weather_rf.py.
"""

from pathlib import Path

import hydra
import metrics
import numpy as np
import paddle
from omegaconf import DictConfig
from omegaconf import OmegaConf

import ppsci


def dataset_config(cfg, path, training=False):
    return {
        "dataset": {
            "name": "NPZDataset",
            "file_path": path,
            "input_keys": tuple(cfg.MODEL.input_keys),
            "label_keys": () if training else tuple(cfg.MODEL.output_keys),
            "alias_dict": {} if training else {cfg.MODEL.output_keys[0]: "target"},
        },
        "batch_size": cfg.TRAIN.batch_size if training else cfg.EVAL.batch_size,
        "num_workers": cfg.DATA.num_workers,
        "sampler": {"name": "BatchSampler", "shuffle": training, "drop_last": False},
    }


def train(cfg, model):
    constraint = ppsci.constraint.SupervisedConstraint(
        dataset_config(cfg, cfg.DATA.train_path, training=True),
        ppsci.loss.FunctionalLoss(
            lambda output, *args: {"flow_loss": output["loss"].mean()}
        ),
        output_expr={"loss": lambda output: output["loss"]},
        name="Radar",
    )
    optimizer = ppsci.optimizer.Adam(
        cfg.TRAIN.learning_rate,
        grad_clip=paddle.nn.ClipGradByGlobalNorm(cfg.TRAIN.grad_clip),
    )(model)
    solver = ppsci.solver.Solver(
        model,
        {constraint.name: constraint},
        cfg.output_dir,
        optimizer,
        epochs=cfg.TRAIN.epochs,
        iters_per_epoch=cfg.TRAIN.iters_per_epoch or len(constraint.data_loader),
        save_freq=cfg.TRAIN.save_freq,
        log_freq=cfg.log_freq,
        seed=cfg.seed,
        device=cfg.device,
        pretrained_model_path=cfg.TRAIN.pretrained_model_path,
        checkpoint_path=cfg.TRAIN.checkpoint_path,
    )
    solver.train()


def evaluate(cfg, model):
    key = cfg.MODEL.output_keys[0]
    start = cfg.MODEL.context_frames if cfg.MODEL.name == "WeatherRF" else 0
    validator = ppsci.validate.SupervisedValidator(
        dataset_config(cfg, cfg.DATA.eval_path),
        ppsci.loss.MSELoss(),
        output_expr={key: lambda output: output[key][:, :, start:]},
        metric={
            "SEVIR": ppsci.metric.FunctionalMetric(
                lambda output, label: {
                    name: paddle.to_tensor(value)
                    for name, value in metrics.evaluate_arrays(
                        label[key].numpy(), output[key].numpy()
                    )["metrics"].items()
                    if value is not None
                }
            )
        },
        name="Radar",
    )
    solver = ppsci.solver.Solver(
        model,
        output_dir=cfg.output_dir,
        validator={validator.name: validator},
        pretrained_model_path=cfg.EVAL.pretrained_model_path,
        seed=cfg.seed,
        device=cfg.device,
        eval_with_no_grad=True,
    )
    solver.eval()


def inference(cfg, model):
    inputs = ppsci.utils.reader.load_npz_file(
        cfg.DATA.infer_path, tuple(cfg.MODEL.input_keys)
    )
    solver = ppsci.solver.Solver(
        model,
        output_dir=cfg.output_dir,
        pretrained_model_path=cfg.INFER.pretrained_model_path,
        device=cfg.device,
        seed=cfg.seed,
    )
    if cfg.INFER.ensemble_size < 1:
        raise ValueError("INFER.ensemble_size must be positive")
    members = [
        solver.predict(inputs, batch_size=cfg.INFER.batch_size, return_numpy=True)
        for _ in range(cfg.INFER.ensemble_size)
    ]
    prediction = (
        members[0]
        if len(members) == 1
        else {
            key: np.stack([member[key] for member in members], axis=1)
            for key in members[0]
        }
    )
    output = Path(cfg.output_dir) / "prediction.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **prediction)
    ppsci.utils.logger.info(f"Saved prediction to {output}")


@hydra.main(version_base=None, config_path="conf", config_name="weather_rf_sevir.yaml")
def main(cfg: DictConfig):
    if cfg.mode not in ("train", "eval", "infer"):
        raise ValueError("Choose mode=train, eval or infer")
    if not cfg.DATA[f"{cfg.mode}_path"]:
        raise ValueError(f"Set DATA.{cfg.mode}_path to a prepared NPZ file")
    if cfg.mode != "train" and not cfg[cfg.mode.upper()].pretrained_model_path:
        raise ValueError(
            f"Set {cfg.mode.upper()}.pretrained_model_path to Paddle weights"
        )
    if cfg.mode == "train" and cfg.use_cinn:
        raise ValueError("use_cinn is currently supported for eval/infer")
    ppsci.utils.misc.set_random_seed(cfg.seed)
    paddle.set_device(cfg.device)
    model = ppsci.arch.build_model(OmegaConf.to_container(cfg.MODEL, resolve=True))
    if cfg.mode == "train" and cfg.MODEL.name == "WeatherRF":
        if cfg.TRAIN.first_stage_path:
            ppsci.utils.save_load.load_pretrain(
                model.first_stage, cfg.TRAIN.first_stage_path
            )
        elif not (cfg.TRAIN.pretrained_model_path or cfg.TRAIN.checkpoint_path):
            raise ValueError(
                "RF training requires trained FREUD weights or an RF checkpoint"
            )
    if cfg.use_cinn:
        strategy = paddle.static.BuildStrategy()
        strategy.build_cinn_pass = True
        model.unet = paddle.jit.to_static(
            model.unet, build_strategy=strategy, full_graph=True
        )
    {"train": train, "eval": evaluate, "infer": inference}[cfg.mode](cfg, model)


if __name__ == "__main__":
    main()
