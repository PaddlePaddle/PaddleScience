"""Convert SEVIR test indices or training-catalog windows to NPZDataset inputs."""

import argparse
from itertools import islice
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def training_entries(catalog, test_index):
    """Match the reference's VIL event filtering and 25 sliding training windows."""
    test_ids = {line.split(",")[2] for line in test_index.read_text().splitlines()}
    data = pd.read_csv(
        catalog,
        usecols=["id", "img_type", "file_name", "file_index"],
        dtype={"id": str},
    )
    data = data.loc[(data["img_type"] == "vil") & ~data["id"].isin(test_ids)]
    data = data.loc[~data["id"].duplicated(keep=False)].sort_values("id")
    for row in data.itertuples(index=False):
        for start in range(49 - 25 + 1):
            yield Path(row.file_name).name, int(row.file_index), row.id, start


def evaluation_entries(index):
    for line in index.read_text().splitlines():
        filename, event_index, event_id, start_type = line.strip().split(",")
        yield filename, int(event_index), event_id, {0: 0, 1: 12, 2: 24}[
            int(start_type)
        ]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", type=Path)
    source.add_argument("--catalog", type=Path)
    parser.add_argument("--test-index", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("freud", "rf"), default="rf")
    parser.add_argument("--mode", choices=("train", "eval"), default="eval")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--context-frames", type=int, default=12)
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 1 or not 0 <= args.context_frames < 25:
        parser.error(
            "Nonnegative offset, positive limit and context in [0,25) required"
        )
    if args.catalog is not None:
        if args.mode != "train" or args.test_index is None:
            parser.error("--catalog requires --mode train and --test-index")
        entries = training_entries(args.catalog, args.test_index)
    else:
        if args.test_index is not None:
            parser.error("--test-index is used with --catalog")
        entries = evaluation_entries(args.index)
    entries = list(islice(entries, args.offset, args.offset + args.limit))
    if len(entries) != args.limit:
        parser.error("Requested selection exceeds the index")
    videos = []
    for filename, event_index, event_id, start in entries:
        matches = list(args.data_dir.rglob(filename))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one local file named {filename}")
        with h5py.File(matches[0], "r") as archive:
            actual_id = archive["id"][int(event_index)]
            actual_id = (
                actual_id.decode() if isinstance(actual_id, bytes) else str(actual_id)
            )
            if actual_id != event_id:
                raise ValueError(f"SEVIR event mismatch: {actual_id} != {event_id}")
            raw = archive["vil"][int(event_index), :, :, start : start + 25]
        if raw.shape != (384, 384, 25) or raw.dtype != np.uint8:
            raise ValueError("Expected 25 frames of SEVIR VIL uint8 at 384x384")
        video = (raw.astype(np.float64) / (255.0 + 1e-10) * 2 - 1).astype(np.float32)
        videos.append(video.transpose(2, 0, 1)[None])
    video = np.stack(videos)
    values = {"video": video}
    if args.mode == "eval":
        start = args.context_frames if args.stage == "rf" else 0
        values["target"] = video[:, :, start:].copy()
        if args.stage == "rf":
            video[:, :, start:] = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **values)
    print(f"Saved {len(video)} samples to {args.output}")


if __name__ == "__main__":
    main()
