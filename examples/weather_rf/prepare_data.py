"""Convert selected official SEVIR index entries into NPZDataset inputs."""

import argparse
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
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
    entries = args.index.read_text().splitlines()[
        args.offset : args.offset + args.limit
    ]
    if len(entries) != args.limit:
        parser.error("Requested selection exceeds the index")
    videos = []
    for entry in entries:
        filename, event_index, event_id, start_type = entry.strip().split(",")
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
            start = {0: 0, 1: 12, 2: 24}[int(start_type)]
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
