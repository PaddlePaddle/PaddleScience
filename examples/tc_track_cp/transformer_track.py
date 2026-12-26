import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import paddle
from paddle import nn
from paddle.io import DataLoader, Dataset


@dataclass
class FeatureScaler:
    mean: List[float]
    std: List[float]

    def transform(self, x: np.ndarray) -> np.ndarray:
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        std = np.where(std == 0, 1.0, std)
        z = (x - mean) / std
        z = np.where(np.isfinite(z), z, 0.0).astype(np.float32)
        return z

    @staticmethod
    def fit(x: np.ndarray) -> "FeatureScaler":
        xx = np.asarray(x, dtype=np.float64)
        mean = np.nanmean(xx, axis=0)
        std = np.nanstd(xx, axis=0)
        std = np.where(std == 0, 1.0, std)
        return FeatureScaler(mean=mean.astype(np.float32).tolist(), std=std.astype(np.float32).tolist())


class Track24Dataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        seq_len: int = 1,
        horizon_steps: int = 4,
        scaler: Optional[FeatureScaler] = None,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1")

        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.horizon_steps = horizon_steps
        self.scaler = scaler

        self._x: List[np.ndarray] = []
        self._y: List[np.ndarray] = []

        required = {"storm_id", "init_time", "lat", "lon"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        # Ensure time ordering within each storm.
        d = df.copy()
        d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
        d = d.dropna(subset=["init_time"])
        d = d.sort_values(["storm_id", "init_time"]).reset_index(drop=True)

        for _, g in d.groupby("storm_id", sort=False):
            g = g.reset_index(drop=True)
            n = len(g)
            max_i = n - 1 - horizon_steps
            if max_i < (seq_len - 1):
                continue

            feat = g[feature_cols].to_numpy(dtype=np.float32)
            tgt = g[["lon", "lat"]].to_numpy(dtype=np.float32)

            for i in range(seq_len - 1, max_i + 1):
                x_seq = feat[i - seq_len + 1 : i + 1]
                y = tgt[i + horizon_steps]
                if not np.isfinite(x_seq).all():
                    continue
                if not np.isfinite(y).all():
                    continue
                self._x.append(x_seq)
                self._y.append(y)

        if len(self._x) == 0:
            raise ValueError("No samples constructed. Check seq_len/horizon_steps and data availability.")

    def __len__(self) -> int:
        return len(self._x)

    def __getitem__(self, idx: int) -> Tuple[paddle.Tensor, paddle.Tensor]:
        x = self._x[idx]
        if self.scaler is not None:
            x = self.scaler.transform(x)
        y = self._y[idx]
        return paddle.to_tensor(x), paddle.to_tensor(y)


class PositionalEncoding(nn.Layer):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = paddle.zeros(max_len, d_model)
        position = paddle.arange(0, max_len, dtype=paddle.float32).unsqueeze(1)
        div_term = paddle.exp(paddle.arange(0, d_model, 2, dtype=paddle.float32) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = paddle.sin(position * div_term)
        pe[:, 1::2] = paddle.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistable=False)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        # x: (B, T, D)
        t = x.shape[1]
        return x + self.pe[:, :t]


class TrackTransformer(nn.Layer):
    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = PositionalEncoding(d_model=d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            normalize_before=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

    def forward(self, x: paddle.Tensor, *, return_hidden: bool = False):
        # x: (B, T, F)
        h = self.input_proj(x)
        h = self.pos_enc(h)
        h = self.encoder(h)
        h_last = h[:, -1, :]
        y = self.head(h_last)  # (B, 2) => [lon, lat] for prediction horizon
        if return_hidden:
            return y, h_last, h
        return y


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    paddle.seed(seed)


def infer_feature_columns(df: pd.DataFrame) -> List[str]:
    # Base: current position must be included.
    base = ["lat", "lon"]

    # Prefer explicit environment vars at t0.
    t0_cols = [c for c in df.columns if c.endswith("_t0")]

    # Also include obvious current-state numeric vars if present.
    extra = [c for c in ["intensity", "init_mslp"] if c in df.columns]

    cols = base + extra + t0_cols

    # Keep numeric only and keep order.
    numeric = set(df.select_dtypes(include=[np.number]).columns)
    cols = [c for c in cols if c in numeric]

    # Deduplicate while preserving order.
    seen = set()
    out = []
    for c in cols:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def split_by_year(df: pd.DataFrame, val_year: Optional[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
    d = d.dropna(subset=["init_time"])

    if val_year is None:
        years = sorted(d["init_time"].dt.year.unique().tolist())
        if len(years) == 0:
            raise ValueError("No valid years found in init_time")
        val_year = years[-1]

    train = d[d["init_time"].dt.year != val_year].copy()
    val = d[d["init_time"].dt.year == val_year].copy()
    return train, val


def train(
    data_csv: Path,
    out_dir: Path,
    seq_len: int,
    batch_size: int,
    lr: float,
    epochs: int,
    d_model: int,
    nhead: int,
    num_layers: int,
    seed: int,
    device: str,
    val_year: Optional[int],
    horizon_steps: int,
) -> None:
    from .transformer_estimator import TransformerTrackEstimator

    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_csv)

    est = TransformerTrackEstimator(
        seq_len=seq_len,
        horizon_steps=horizon_steps,
        batch_size=batch_size,
        lr=lr,
        epochs=epochs,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        seed=seed,
        device=device,
    )
    est.fit(df, val_year=val_year, verbose=True)

    pred_hours = horizon_steps * 6
    model_prefix = f"transformer_track{pred_hours:03d}h"
    best_path = out_dir / f"{model_prefix}.pdparams"

    est.save(best_path)

    if est.scaler is None or est.feature_cols is None:
        raise RuntimeError("Unexpected: estimator missing scaler/feature_cols after fit")

    with open(out_dir / f"{model_prefix}_scaler.json", "w", encoding="utf-8") as f:
        json.dump(asdict(est.scaler), f)

    with open(out_dir / f"{model_prefix}_features.json", "w", encoding="utf-8") as f:
        json.dump(est.feature_cols, f)

    print(f"saved: {best_path}")


def load_model(ckpt_path: Path, device: str) -> Tuple[TrackTransformer, List[str], FeatureScaler, int]:
    if str(device).startswith("cuda"):
        device = str(device).replace("cuda", "gpu", 1)
    paddle.set_device(device)
    ckpt = paddle.load(str(ckpt_path))
    feature_cols = ckpt["feature_cols"]
    scaler = FeatureScaler(**ckpt["scaler"])
    seq_len = int(ckpt.get("seq_len", 1))

    model = TrackTransformer(
        n_features=len(feature_cols),
        d_model=int(ckpt.get("d_model", 128)),
        nhead=int(ckpt.get("nhead", 8)),
        num_layers=int(ckpt.get("num_layers", 4)),
    )
    model.set_state_dict(ckpt["model_state"])
    model.eval()
    return model, feature_cols, scaler, seq_len


def predict_one(
    ckpt_path: Path,
    data_csv: Path,
    storm_id: str,
    init_time: str,
    device: str,
) -> Dict[str, float]:
    from .transformer_estimator import TransformerTrackEstimator

    df = pd.read_csv(data_csv)

    est = TransformerTrackEstimator.load(ckpt_path, device=device)
    return est.predict_one_from_dataframe(df, storm_id=storm_id, init_time=init_time)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data_csv", type=str, default=str(Path("data") / "data_processed.csv"))
    p_train.add_argument("--out_dir", type=str, default=str(Path("models")))
    p_train.add_argument("--seq_len", type=int, default=1)
    p_train.add_argument("--horizon_steps", type=int, default=4, help="Number of 6-hour steps to predict ahead (default: 4 = 24h)")
    p_train.add_argument("--batch_size", type=int, default=512)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--d_model", type=int, default=128)
    p_train.add_argument("--nhead", type=int, default=8)
    p_train.add_argument("--num_layers", type=int, default=4)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", type=str, default="gpu" if paddle.device.is_compiled_with_cuda() else "cpu")
    p_train.add_argument("--val_year", type=int, default=None)

    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--ckpt", type=str, default=str(Path("models") / "transformer_track24.pdparams"))
    p_pred.add_argument("--data_csv", type=str, default=str(Path("data") / "data_processed.csv"))
    p_pred.add_argument("--storm_id", type=str, required=True)
    p_pred.add_argument("--init_time", type=str, required=True)
    p_pred.add_argument("--device", type=str, default="gpu" if paddle.device.is_compiled_with_cuda() else "cpu")

    args = p.parse_args()

    if args.cmd == "train":
        train(
            data_csv=Path(args.data_csv),
            out_dir=Path(args.out_dir),
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            lr=args.lr,
            epochs=args.epochs,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            seed=args.seed,
            device=args.device,
            val_year=args.val_year,
            horizon_steps=args.horizon_steps,
        )
    elif args.cmd == "predict":
        out = predict_one(
            ckpt_path=Path(args.ckpt),
            data_csv=Path(args.data_csv),
            storm_id=args.storm_id,
            init_time=args.init_time,
            device=args.device,
        )
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
