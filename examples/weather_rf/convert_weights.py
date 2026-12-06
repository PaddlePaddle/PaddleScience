"""Export official Weather RF weights to NPZ, then convert them to Paddle.

Run `export` in a PyTorch environment and `convert` in a PaddleScience environment.
The official weights remain subject to their original model-card license.
"""

import argparse
from pathlib import Path

import numpy as np


def export(args):
    import torch

    state = torch.load(args.source, map_location="cpu", weights_only=True)
    arrays = {}
    for name, value in state.items():
        name = ".".join(part for part in name.split(".") if part != "_orig_mod")
        if name in arrays:
            raise ValueError(f"Duplicate checkpoint key: {name}")
        arrays[name] = value.detach().float().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    print(f"Exported {len(arrays)} tensors to {args.output}")


def convert(args):
    import paddle

    import ppsci

    paddle.set_device("cpu")
    model = ppsci.arch.WeatherRF() if args.model == "weather_rf" else ppsci.arch.Freud()
    expected = model.state_dict()
    layers = dict(model.named_sublayers(remove_duplicate=False))
    converted, aliases = {}, {}
    with np.load(args.source, allow_pickle=False) as arrays:
        if set(arrays.files) != set(expected):
            raise ValueError(
                f"Checkpoint keys differ: {set(arrays.files) ^ set(expected)}"
            )
        for name, target in expected.items():
            value = arrays[name]
            parent, field = name.rsplit(".", 1)
            if field == "weight" and isinstance(layers[parent], paddle.nn.Linear):
                value = value.T
            if list(value.shape) != list(target.shape) or not np.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint tensor: {name}")
            if id(target) in aliases:
                if not np.array_equal(converted[aliases[id(target)]].numpy(), value):
                    raise ValueError(f"Inconsistent shared checkpoint tensor: {name}")
            else:
                aliases[id(target)] = name
            converted[name] = paddle.to_tensor(value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(converted, str(args.output))
    print(f"Converted {len(converted)} tensors to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "convert"):
        command = commands.add_parser(name)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "convert":
            command.add_argument(
                "--model", choices=("weather_rf", "freud"), default="weather_rf"
            )
    args = parser.parse_args()
    suffix = ".npz" if args.command == "export" else ".pdparams"
    if args.output.suffix != suffix:
        parser.error(f"Output must end in {suffix}")
    {"export": export, "convert": convert}[args.command](args)


if __name__ == "__main__":
    main()
