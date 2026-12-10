from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import paddle
from paddle import nn
from paddle.io import DataLoader, Dataset

from .transformer_track import (
    FeatureScaler,
    Track24Dataset,
    TrackTransformer,
    infer_feature_columns,
    set_seed,
    split_by_year,
)


class _TransformerTrackEstimatorBase:
    def __init__(
        self,
        *,
        seq_len: int = 1,
        horizon_steps: int = 4,
        batch_size: int = 512,
        lr: float = 1e-3,
        epochs: int = 100,
        weight_decay: float = 1e-2,
        use_onecycle: bool = True,
        auto_loss_weights: bool = True,
        loss_w_lon: float = 1.0,
        loss_w_lat: float = 1.0,
        max_loss_weight_ratio: float = 20.0,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        seed: int = 42,
        device: Optional[str] = None,
        grad_clip_norm: float = 1.0,
        motion_reg_weight: float = 0.0,
    ) -> None:
        if device is None:
            device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
        if str(device).startswith("cuda"):
            device = str(device).replace("cuda", "gpu", 1)
        paddle.set_device(str(device))

        self.seq_len = int(seq_len)
        self.horizon_steps = int(horizon_steps)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.use_onecycle = bool(use_onecycle)
        self.auto_loss_weights = bool(auto_loss_weights)
        self.loss_w_lon = float(loss_w_lon)
        self.loss_w_lat = float(loss_w_lat)
        self.max_loss_weight_ratio = float(max_loss_weight_ratio)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.seed = int(seed)
        self.device = str(device)
        self.grad_clip_norm = float(grad_clip_norm)
        self.motion_reg_weight = float(motion_reg_weight)

        self.model: Optional[TrackTransformer] = None
        self.feature_cols: Optional[List[str]] = None
        self.scaler: Optional[FeatureScaler] = None
        self.history_: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        self.best_val_loss_: Optional[float] = None
        self.target_mean_: Optional[np.ndarray] = None
        self.target_std_: Optional[np.ndarray] = None


class _TruthDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        feature_cols: List[str],
        seq_len: int,
        horizon_hours: int,
        scaler: Optional[FeatureScaler],
        keep_meta: bool,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if horizon_hours < 1:
            raise ValueError("horizon_hours must be >= 1")

        self.feature_cols = list(feature_cols)
        self.seq_len = int(seq_len)
        self.horizon_hours = int(horizon_hours)
        self.scaler = scaler
        self.keep_meta = bool(keep_meta)

        self.lon_col = f"lon_truth_{self.horizon_hours:03d}h"
        self.lat_col = f"lat_truth_{self.horizon_hours:03d}h"

        required = {"storm_id", "init_time", "lat", self.lon_col, self.lat_col} | set(self.feature_cols)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        d = df.copy()
        d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
        d = d.dropna(subset=["init_time", self.lon_col, self.lat_col])
        d = d.sort_values(["storm_id", "init_time"]).reset_index(drop=True)

        self._x: List[np.ndarray] = []
        self._y: List[np.ndarray] = []

        self._storm_id: List[str] = []
        self._init_time: List[pd.Timestamp] = []
        self._storm_name: List[Optional[str]] = []
        self._basin: List[Optional[str]] = []
        self._lat0: List[Optional[float]] = []
        self._lon0: List[Optional[float]] = []
        self._lat0_train: List[float] = []
        self._lon0_train: List[float] = []
        self._ref_dlon: List[float] = []
        self._ref_dlat: List[float] = []
        self._lat6: List[Optional[float]] = []
        self._lon6: List[Optional[float]] = []
        self._lat12: List[Optional[float]] = []
        self._lon12: List[Optional[float]] = []
        self._intensity0: List[Optional[float]] = []
        self._intensity6: List[Optional[float]] = []
        self._intensity12: List[Optional[float]] = []

        has_name = "storm_name" in d.columns
        has_basin = "basin" in d.columns
        has_lat0 = "lat" in d.columns
        has_lon0 = "lon" in d.columns
        has_lat6 = "lat_truth_006h" in d.columns
        has_lon6 = "lon_truth_006h" in d.columns
        has_lat12 = "lat_truth_012h" in d.columns
        has_lon12 = "lon_truth_012h" in d.columns
        has_int6 = "intensity_truth_006h" in d.columns
        has_int12 = "intensity_truth_012h" in d.columns
        has_int0 = "intensity" in d.columns

        has_d6 = ("londelta_6" in d.columns) and ("latdelta_6" in d.columns)
        has_d12 = ("londelta_12" in d.columns) and ("latdelta_12" in d.columns)

        for _, g in d.groupby("storm_id", sort=False):
            g = g.reset_index(drop=True)
            n = len(g)
            if n < self.seq_len:
                continue

            feat = g[self.feature_cols].to_numpy(dtype=np.float32)
            tgt = g[[self.lon_col, self.lat_col]].to_numpy(dtype=np.float32)

            for i in range(self.seq_len - 1, n):
                y = tgt[i]
                if np.isnan(y).any():
                    continue
                x_seq = feat[i - self.seq_len + 1 : i + 1]

                if not np.isfinite(x_seq).all():
                    continue
                if not np.isfinite(y).all():
                    continue

                self._x.append(x_seq)
                self._y.append(y)

                lat0_val = float(g.loc[i, "lat"]) if has_lat0 and pd.notna(g.loc[i, "lat"]) else float(y[1])
                self._lat0_train.append(lat0_val)

                lon0_val = float(g.loc[i, "lon"]) if has_lon0 and pd.notna(g.loc[i, "lon"]) else float(y[0])
                self._lon0_train.append(lon0_val)

                # Reference displacement (deg) from motion-delta features.
                # We keep this as display/training-time regularization only; it is not used for prediction.
                ref_dlon = 0.0
                ref_dlat = 0.0
                if has_d6:
                    d6_lon = float(g.loc[i, "londelta_6"]) if pd.notna(g.loc[i, "londelta_6"]) else float("nan")
                    d6_lat = float(g.loc[i, "latdelta_6"]) if pd.notna(g.loc[i, "latdelta_6"]) else float("nan")
                else:
                    d6_lon, d6_lat = float("nan"), float("nan")
                if has_d12:
                    d12_lon = float(g.loc[i, "londelta_12"]) if pd.notna(g.loc[i, "londelta_12"]) else float("nan")
                    d12_lat = float(g.loc[i, "latdelta_12"]) if pd.notna(g.loc[i, "latdelta_12"]) else float("nan")
                else:
                    d12_lon, d12_lat = float("nan"), float("nan")

                if int(self.horizon_hours) >= 24:
                    # 24h: extrapolate from 6h (x4) and 12h (x2) if available
                    cand: List[Tuple[float, float]] = []
                    if np.isfinite(d6_lon) and np.isfinite(d6_lat):
                        cand.append((4.0 * d6_lon, 4.0 * d6_lat))
                    if np.isfinite(d12_lon) and np.isfinite(d12_lat):
                        cand.append((2.0 * d12_lon, 2.0 * d12_lat))
                    if cand:
                        ref_dlon = float(np.mean([c[0] for c in cand]))
                        ref_dlat = float(np.mean([c[1] for c in cand]))
                elif int(self.horizon_hours) >= 12:
                    # 12h: extrapolate from 6h (x2)
                    if np.isfinite(d6_lon) and np.isfinite(d6_lat):
                        ref_dlon = 2.0 * float(d6_lon)
                        ref_dlat = 2.0 * float(d6_lat)

                if not (np.isfinite(ref_dlon) and np.isfinite(ref_dlat)):
                    ref_dlon, ref_dlat = 0.0, 0.0
                self._ref_dlon.append(float(ref_dlon))
                self._ref_dlat.append(float(ref_dlat))

                if self.keep_meta:
                    self._storm_id.append(str(g.loc[i, "storm_id"]))
                    self._init_time.append(pd.Timestamp(g.loc[i, "init_time"]))
                    self._storm_name.append(str(g.loc[i, "storm_name"]) if has_name else None)
                    self._basin.append(str(g.loc[i, "basin"]) if has_basin else None)
                    self._lat0.append(float(g.loc[i, "lat"]) if has_lat0 and pd.notna(g.loc[i, "lat"]) else None)
                    self._lon0.append(float(g.loc[i, "lon"]) if has_lon0 and pd.notna(g.loc[i, "lon"]) else None)
                    self._lat6.append(float(g.loc[i, "lat_truth_006h"]) if has_lat6 and pd.notna(g.loc[i, "lat_truth_006h"]) else None)
                    self._lon6.append(float(g.loc[i, "lon_truth_006h"]) if has_lon6 and pd.notna(g.loc[i, "lon_truth_006h"]) else None)
                    self._lat12.append(float(g.loc[i, "lat_truth_012h"]) if has_lat12 and pd.notna(g.loc[i, "lat_truth_012h"]) else None)
                    self._lon12.append(float(g.loc[i, "lon_truth_012h"]) if has_lon12 and pd.notna(g.loc[i, "lon_truth_012h"]) else None)
                    if has_int0 and pd.notna(g.loc[i, "intensity"]):
                        self._intensity0.append(float(g.loc[i, "intensity"]))
                    else:
                        self._intensity0.append(None)
                    if has_int6 and pd.notna(g.loc[i, "intensity_truth_006h"]):
                        self._intensity6.append(float(g.loc[i, "intensity_truth_006h"]))
                    elif has_int0 and pd.notna(g.loc[i, "intensity"]):
                        self._intensity6.append(float(g.loc[i, "intensity"]))
                    else:
                        self._intensity6.append(None)
                    if has_int12 and pd.notna(g.loc[i, "intensity_truth_012h"]):
                        self._intensity12.append(float(g.loc[i, "intensity_truth_012h"]))
                    elif has_int0 and pd.notna(g.loc[i, "intensity"]):
                        self._intensity12.append(float(g.loc[i, "intensity"]))
                    else:
                        self._intensity12.append(None)

        if len(self._x) == 0:
            raise ValueError("No samples constructed. Check truth columns and seq_len")

    def __len__(self) -> int:
        return len(self._x)

    def __getitem__(
        self, idx: int
    ) -> Tuple[paddle.Tensor, paddle.Tensor, paddle.Tensor, paddle.Tensor, paddle.Tensor, paddle.Tensor]:
        x = self._x[idx]
        if self.scaler is not None:
            x = self.scaler.transform(x)
        y = self._y[idx]
        lat0 = np.float32(self._lat0_train[idx])
        lon0 = np.float32(self._lon0_train[idx])
        ref_dlon = np.float32(self._ref_dlon[idx])
        ref_dlat = np.float32(self._ref_dlat[idx])
        return (
            paddle.to_tensor(x),
            paddle.to_tensor(y),
            paddle.to_tensor(lat0, dtype=paddle.float32),
            paddle.to_tensor(lon0, dtype=paddle.float32),
            paddle.to_tensor(ref_dlon, dtype=paddle.float32),
            paddle.to_tensor(ref_dlat, dtype=paddle.float32),
        )


def _wrap_lon_diff_deg_paddle(lon_pred: paddle.Tensor, lon_true: paddle.Tensor) -> paddle.Tensor:
    return paddle.remainder(lon_pred - lon_true + 180.0, 360.0) - 180.0


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def _haversine_km(lon1: np.ndarray, lat1: np.ndarray, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    lon1r = np.deg2rad(np.asarray(lon1, dtype=np.float64))
    lat1r = np.deg2rad(np.asarray(lat1, dtype=np.float64))
    lon2r = np.deg2rad(np.asarray(lon2, dtype=np.float64))
    lat2r = np.deg2rad(np.asarray(lat2, dtype=np.float64))

    dlon = lon2r - lon1r
    dlat = lat2r - lat1r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    r_earth_km = 6371.0
    return r_earth_km * c


def _wrap_lon_diff_deg(lon_pred: np.ndarray, lon_true: np.ndarray) -> np.ndarray:
    lp = np.asarray(lon_pred, dtype=np.float64)
    lt = np.asarray(lon_true, dtype=np.float64)
    return ((lp - lt + 180.0) % 360.0) - 180.0


def _apply_speed_constraint(
    lon_pred: np.ndarray,
    lat_pred: np.ndarray,
    lon_ref: np.ndarray,
    lat_ref: np.ndarray,
    max_dist_km: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    lp = np.asarray(lon_pred, dtype=np.float64)
    ap = np.asarray(lat_pred, dtype=np.float64)
    lr = np.asarray(lon_ref, dtype=np.float64)
    ar = np.asarray(lat_ref, dtype=np.float64)
    md = np.asarray(max_dist_km, dtype=np.float64)

    dlon = _wrap_lon_diff_deg(lp, lr)
    dlat = ap - ar
    cos_lat = np.cos(np.deg2rad(ar)).clip(min=0.01)
    dx_km = dlon * 111.0 * cos_lat
    dy_km = dlat * 111.0
    dist_km = np.sqrt(dx_km**2 + dy_km**2)

    scale = np.ones_like(dist_km)
    mask = np.isfinite(md) & (md > 0) & (dist_km > md)
    scale[mask] = md[mask] / dist_km[mask]

    dx_km = dx_km * scale
    dy_km = dy_km * scale

    lon_new = lr + (dx_km / (111.0 * cos_lat))
    lat_new = ar + (dy_km / 111.0)
    return lon_new, lat_new


def _latlon_to_xy_km(lat: paddle.Tensor, lon: paddle.Tensor, lat0: paddle.Tensor) -> paddle.Tensor:
    r = 6371.0
    pi = np.pi
    lat0r = lat0 * pi / 180.0
    lonr = lon * pi / 180.0
    latr = lat * pi / 180.0
    x = r * paddle.cos(lat0r) * lonr
    y = r * latr
    return paddle.stack([x, y], axis=-1)


def compute_lon_lat_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lon_true = yt[:, 0]
    lat_true = yt[:, 1]
    lon_pred = yp[:, 0]
    lat_pred = yp[:, 1]

    err_lon = _wrap_lon_diff_deg(lon_pred, lon_true)
    mse_lon = float(np.mean(err_lon**2))
    mse_lat = float(np.mean((lat_pred - lat_true) ** 2))
    mae_lon = float(np.mean(np.abs(err_lon)))
    mae_lat = float(np.mean(np.abs(lat_pred - lat_true)))

    lon_pred_wrapped = lon_true + err_lon
    r2_lon = _r2_score(lon_true, lon_pred_wrapped)
    r2_lat = _r2_score(lat_true, lat_pred)
    dist_km = _haversine_km(lon_true, lat_true, lon_pred, lat_pred)
    mae_km = float(np.mean(np.abs(dist_km)))
    rmse_km = float(np.sqrt(np.mean(dist_km ** 2)))
    return {
        "mse_lon": mse_lon,
        "mse_lat": mse_lat,
        "mae_lon": mae_lon,
        "mae_lat": mae_lat,
        "r2_lon": float(r2_lon),
        "r2_lat": float(r2_lat),
        "mae_km": mae_km,
        "rmse_km": rmse_km,
    }


def per_storm_r2(df_pred: pd.DataFrame) -> pd.DataFrame:
    out_rows: List[Dict[str, object]] = []
    for storm_id, g in df_pred.groupby("storm_id", sort=False):
        if len(g) < 2:
            continue
        lon_true = g["lon_true"].to_numpy(dtype=np.float64)
        lon_pred = g["lon_pred"].to_numpy(dtype=np.float64)
        err_lon = _wrap_lon_diff_deg(lon_pred, lon_true)
        lon_pred_wrapped = lon_true + err_lon
        r2_lon = _r2_score(lon_true, lon_pred_wrapped)
        r2_lat = _r2_score(g["lat_true"].to_numpy(), g["lat_pred"].to_numpy())
        out_rows.append({"storm_id": storm_id, "n": int(len(g)), "r2_lon": r2_lon, "r2_lat": r2_lat})
    return pd.DataFrame(out_rows)


class TransformerTrackEstimator(_TransformerTrackEstimatorBase):
    def fit_truth(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        *,
        horizon_hours: int,
        feature_cols: List[str],
        allow_short_truth_features: bool = False,
        verbose: bool = True,
    ) -> "TransformerTrackEstimator":
        set_seed(self.seed)

        bad = [c for c in feature_cols if ("truth" in str(c).lower())]
        if bad:
            if not (bool(allow_short_truth_features) and int(horizon_hours) == 24):
                raise ValueError(f"Potential leakage: feature_cols contains truth columns: {bad[:20]}")
            allowed = {"lat_truth_006h", "lon_truth_006h", "lat_truth_012h", "lon_truth_012h"}
            unexpected = [c for c in bad if c not in allowed]
            if unexpected:
                raise ValueError(
                    f"Potential leakage: unexpected truth columns for 24h: {unexpected[:20]}"
                )

        self.feature_cols = list(feature_cols)
        self.horizon_steps = int(int(horizon_hours) // 6)

        tmp_train = _TruthDataset(
            train_df,
            feature_cols=self.feature_cols,
            seq_len=self.seq_len,
            horizon_hours=int(horizon_hours),
            scaler=None,
            keep_meta=False,
        )
        x_train_all = np.concatenate(tmp_train._x, axis=0)
        self.scaler = FeatureScaler.fit(x_train_all)

        train_ds = _TruthDataset(
            train_df,
            feature_cols=self.feature_cols,
            seq_len=self.seq_len,
            horizon_hours=int(horizon_hours),
            scaler=self.scaler,
            keep_meta=False,
        )
        val_ds = _TruthDataset(
            val_df,
            feature_cols=self.feature_cols,
            seq_len=self.seq_len,
            horizon_hours=int(horizon_hours),
            scaler=self.scaler,
            keep_meta=False,
        )

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, drop_last=False)

        model = self._ensure_model(n_features=len(self.feature_cols))
        scheduler = None
        if self.use_onecycle:
            steps_per_epoch = max(1, len(train_loader))
            scheduler = paddle.optimizer.lr.CosineAnnealingDecay(
                learning_rate=self.lr,
                T_max=max(1, self.epochs * steps_per_epoch),
            )
        grad_clip = nn.ClipGradByGlobalNorm(self.grad_clip_norm) if self.grad_clip_norm > 0 else None
        opt = paddle.optimizer.AdamW(
            learning_rate=(scheduler if scheduler is not None else self.lr),
            parameters=model.parameters(),
            weight_decay=self.weight_decay,
            grad_clip=grad_clip,
        )
        loss_fn = nn.MSELoss(reduction="mean")

        self.target_mean_ = None
        self.target_std_ = None

        y_train = np.stack(train_ds._y, axis=0).astype(np.float64)
        std_lon = float(np.std(y_train[:, 0]))
        std_lat = float(np.std(y_train[:, 1]))
        eps = 1e-6
        if self.auto_loss_weights:
            inv_var_lon = 1.0 / max(std_lon * std_lon, eps)
            inv_var_lat = 1.0 / max(std_lat * std_lat, eps)
            s = inv_var_lon + inv_var_lat
            w_lon = (2.0 * inv_var_lon / s) * self.loss_w_lon
            w_lat = (2.0 * inv_var_lat / s) * self.loss_w_lat

            # Cap extreme imbalance (e.g., std_lon >> std_lat makes w_lon ~ 0)
            r = float(w_lat) / float(w_lon) if float(w_lon) != 0.0 else float("inf")
            cap = float(self.max_loss_weight_ratio)
            if cap > 0 and r > cap:
                w_lat = float(w_lat)
                w_lon = float(w_lat) / cap
            elif cap > 0 and r < (1.0 / cap):
                w_lon = float(w_lon)
                w_lat = float(w_lon) * cap
        else:
            w_lon = self.loss_w_lon
            w_lat = self.loss_w_lat

        if verbose:
            print(
                f"loss_weights: w_lon={float(w_lon):.6g} w_lat={float(w_lat):.6g} "
                f"(train_std_lon={std_lon:.6g} train_std_lat={std_lat:.6g})"
            )

        best_val = float("inf")
        best_state: Optional[Dict[str, paddle.Tensor]] = None
        self.history_ = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.epochs + 1):
            model.train()
            tr_losses: List[float] = []
            tr_mse_lons: List[float] = []
            tr_mse_lats: List[float] = []
            for x, y, lat0, lon0, ref_dlon, ref_dlat in train_loader:
                x = x
                y = y
                lat0 = lat0
                lon0 = lon0
                ref_dlon = ref_dlon
                ref_dlat = ref_dlat
                opt.clear_grad()
                pred = model(x)

                pred_lon = pred[:, 0]
                pred_lat = pred[:, 1]
                true_lon = y[:, 0]
                true_lat = y[:, 1]

                # Longitude error must be wrapped across the dateline; otherwise a small error near
                # 0/360 (or +/-180) becomes ~360 deg and explodes the loss.
                err_lon = _wrap_lon_diff_deg_paddle(pred_lon, true_lon)
                mse_lon = paddle.mean(err_lon * err_lon)
                mse_lat = loss_fn(pred_lat, true_lat)
                loss = (w_lon * mse_lon) + (w_lat * mse_lat)

                if float(self.motion_reg_weight) > 0.0:
                    # Penalize deviation from a simple extrapolated displacement based on motion-deltas.
                    # Work in km to balance lon/lat scales.
                    pred_dlon = _wrap_lon_diff_deg_paddle(pred_lon, lon0)
                    pred_dlat = pred_lat - lat0
                    cos_lat = paddle.cos(paddle.deg2rad(lat0)).clip(min=0.0)
                    pred_dx_km = pred_dlon * 111.0 * cos_lat
                    pred_dy_km = pred_dlat * 111.0
                    ref_dx_km = ref_dlon * 111.0 * cos_lat
                    ref_dy_km = ref_dlat * 111.0
                    reg = loss_fn(pred_dx_km, ref_dx_km) + loss_fn(pred_dy_km, ref_dy_km)
                    loss = loss + (float(self.motion_reg_weight) * reg)

                loss.backward()
                opt.step()
                if scheduler is not None:
                    scheduler.step()
                tr_losses.append(float(loss.item()))
                tr_mse_lons.append(float(mse_lon.item()))
                tr_mse_lats.append(float(mse_lat.item()))

            model.eval()
            va_losses: List[float] = []
            va_mse_lons: List[float] = []
            va_mse_lats: List[float] = []
            with paddle.no_grad():
                for x, y, lat0, lon0, ref_dlon, ref_dlat in val_loader:
                    x = x
                    y = y
                    lat0 = lat0
                    lon0 = lon0
                    ref_dlon = ref_dlon
                    ref_dlat = ref_dlat
                    pred = model(x)

                    pred_lon = pred[:, 0]
                    pred_lat = pred[:, 1]
                    true_lon = y[:, 0]
                    true_lat = y[:, 1]

                    err_lon = _wrap_lon_diff_deg_paddle(pred_lon, true_lon)
                    mse_lon = paddle.mean(err_lon * err_lon)
                    mse_lat = loss_fn(pred_lat, true_lat)
                    loss = (w_lon * mse_lon) + (w_lat * mse_lat)

                    if float(self.motion_reg_weight) > 0.0:
                        pred_dlon = _wrap_lon_diff_deg_paddle(pred_lon, lon0)
                        pred_dlat = pred_lat - lat0
                        cos_lat = paddle.cos(paddle.deg2rad(lat0)).clip(min=0.0)
                        pred_dx_km = pred_dlon * 111.0 * cos_lat
                        pred_dy_km = pred_dlat * 111.0
                        ref_dx_km = ref_dlon * 111.0 * cos_lat
                        ref_dy_km = ref_dlat * 111.0
                        reg = loss_fn(pred_dx_km, ref_dx_km) + loss_fn(pred_dy_km, ref_dy_km)
                        loss = loss + (float(self.motion_reg_weight) * reg)

                    va_losses.append(float(loss.item()))
                    va_mse_lons.append(float(mse_lon.item()))
                    va_mse_lats.append(float(mse_lat.item()))

            tr = float(np.mean(tr_losses)) if tr_losses else float("nan")
            va = float(np.mean(va_losses)) if va_losses else float("nan")
            tr_mse_lon = float(np.mean(tr_mse_lons)) if tr_mse_lons else float("nan")
            tr_mse_lat = float(np.mean(tr_mse_lats)) if tr_mse_lats else float("nan")
            va_mse_lon = float(np.mean(va_mse_lons)) if va_mse_lons else float("nan")
            va_mse_lat = float(np.mean(va_mse_lats)) if va_mse_lats else float("nan")
            tr_rmse_deg = float(np.sqrt(tr_mse_lon + tr_mse_lat))
            va_rmse_deg = float(np.sqrt(va_mse_lon + va_mse_lat))
            self.history_["train_loss"].append(tr)
            self.history_["val_loss"].append(va)

            if verbose:
                print(
                    f"epoch={epoch} train_loss_deg2={tr:.6f} val_loss_deg2={va:.6f} "
                    f"train_rmse_deg={tr_rmse_deg:.3f} val_rmse_deg={va_rmse_deg:.3f}"
                )

            if va < best_val:
                best_val = va
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.set_state_dict(best_state)

        self.best_val_loss_ = float(best_val)
        return self

    @paddle.no_grad()
    def predict_dataframe_truth(
        self,
        df: pd.DataFrame,
        *,
        horizon_hours: int,
        keep_meta: bool = True,
        batch_size: Optional[int] = None,
        return_hidden: bool = False,
        apply_speed_constraint_24h: bool = False,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        if self.feature_cols is None or self.scaler is None or self.model is None:
            raise RuntimeError("Estimator is not fitted (missing model/feature_cols/scaler).")
        ds = _TruthDataset(
            df,
            feature_cols=self.feature_cols,
            seq_len=self.seq_len,
            horizon_hours=int(horizon_hours),
            scaler=self.scaler,
            keep_meta=keep_meta,
        )

        loader = DataLoader(ds, batch_size=(batch_size or self.batch_size), shuffle=False, drop_last=False)
        self.model.eval()

        y_true_list: List[np.ndarray] = []
        y_pred_list: List[np.ndarray] = []
        h_last_list: List[np.ndarray] = []
        with paddle.no_grad():
            for x, y, _lat0, _lon0, _ref_dlon, _ref_dlat in loader:
                x = x
                if return_hidden:
                    pred_t, h_last_t, _h_seq_t = self.model(x, return_hidden=True)
                    pred = pred_t.detach().cpu().numpy()
                    h_last_list.append(h_last_t.detach().cpu().numpy())
                else:
                    pred = self.model(x).detach().cpu().numpy()
                y_pred_list.append(pred)
                y_true_list.append(y.detach().cpu().numpy())

        y_true = np.concatenate(y_true_list, axis=0)
        y_pred = np.concatenate(y_pred_list, axis=0)

        if bool(apply_speed_constraint_24h) and keep_meta:
            lat6 = np.asarray(ds._lat6, dtype=np.float64)
            lon6 = np.asarray(ds._lon6, dtype=np.float64)
            lat12 = np.asarray(ds._lat12, dtype=np.float64)
            lon12 = np.asarray(ds._lon12, dtype=np.float64)
            int0 = np.asarray(ds._intensity0, dtype=np.float64)
            int6 = np.asarray(ds._intensity6, dtype=np.float64)
            int12 = np.asarray(ds._intensity12, dtype=np.float64)
            lat0 = np.asarray(ds._lat0, dtype=np.float64)
            lon0 = np.asarray(ds._lon0, dtype=np.float64)

            # Convert kt to km (1 kt = 1.852 km/h), multiply by hours.
            max6 = int6 * 6.0 * 1.852
            max12 = int12 * 12.0 * 1.852
            max6_from0 = int0 * 6.0 * 1.852
            max12_from0 = int0 * 12.0 * 1.852

            lon_pred = y_pred[:, 0]
            lat_pred = y_pred[:, 1]

            if int(horizon_hours) == 6:
                mask6 = (
                    np.isfinite(lat0)
                    & np.isfinite(lon0)
                    & np.isfinite(max6_from0)
                    & np.isfinite(lat6)
                    & np.isfinite(lon6)
                )
                if np.any(mask6):
                    lon_pred[mask6], lat_pred[mask6] = _apply_speed_constraint(
                        lon_pred[mask6], lat_pred[mask6], lon0[mask6], lat0[mask6], max6_from0[mask6]
                    )

                    dlon_ref = _wrap_lon_diff_deg(lon6[mask6], lon0[mask6])
                    dlat_ref = lat6[mask6] - lat0[mask6]
                    dlon_pred = _wrap_lon_diff_deg(lon_pred[mask6], lon0[mask6])
                    dlat_pred = lat_pred[mask6] - lat0[mask6]

                    sign_lon = np.sign(dlon_ref)
                    sign_lat = np.sign(dlat_ref)

                    flip_lon = (sign_lon != 0) & (np.sign(dlon_pred) != sign_lon)
                    flip_lat = (sign_lat != 0) & (np.sign(dlat_pred) != sign_lat)

                    dlon_pred[flip_lon] = np.abs(dlon_pred[flip_lon]) * sign_lon[flip_lon]
                    dlat_pred[flip_lat] = np.abs(dlat_pred[flip_lat]) * sign_lat[flip_lat]

                    lon_pred[mask6] = lon0[mask6] + dlon_pred
                    lat_pred[mask6] = lat0[mask6] + dlat_pred

            elif int(horizon_hours) == 12:
                mask12h = (
                    np.isfinite(lat0)
                    & np.isfinite(lon0)
                    & np.isfinite(max12_from0)
                    & np.isfinite(lat12)
                    & np.isfinite(lon12)
                )
                if np.any(mask12h):
                    lon_pred[mask12h], lat_pred[mask12h] = _apply_speed_constraint(
                        lon_pred[mask12h], lat_pred[mask12h], lon0[mask12h], lat0[mask12h], max12_from0[mask12h]
                    )

                    dlon_ref = _wrap_lon_diff_deg(lon12[mask12h], lon0[mask12h])
                    dlat_ref = lat12[mask12h] - lat0[mask12h]
                    dlon_pred = _wrap_lon_diff_deg(lon_pred[mask12h], lon0[mask12h])
                    dlat_pred = lat_pred[mask12h] - lat0[mask12h]

                    sign_lon = np.sign(dlon_ref)
                    sign_lat = np.sign(dlat_ref)

                    flip_lon = (sign_lon != 0) & (np.sign(dlon_pred) != sign_lon)
                    flip_lat = (sign_lat != 0) & (np.sign(dlat_pred) != sign_lat)

                    dlon_pred[flip_lon] = np.abs(dlon_pred[flip_lon]) * sign_lon[flip_lon]
                    dlat_pred[flip_lat] = np.abs(dlat_pred[flip_lat]) * sign_lat[flip_lat]

                    lon_pred[mask12h] = lon0[mask12h] + dlon_pred
                    lat_pred[mask12h] = lat0[mask12h] + dlat_pred

            elif int(horizon_hours) == 24:
                mask6 = np.isfinite(lat6) & np.isfinite(lon6) & np.isfinite(max6)
                if np.any(mask6):
                    lon_pred[mask6], lat_pred[mask6] = _apply_speed_constraint(
                        lon_pred[mask6], lat_pred[mask6], lon6[mask6], lat6[mask6], max6[mask6]
                    )

                mask12 = np.isfinite(lat12) & np.isfinite(lon12) & np.isfinite(max12)
                if np.any(mask12):
                    lon_pred[mask12], lat_pred[mask12] = _apply_speed_constraint(
                        lon_pred[mask12], lat_pred[mask12], lon12[mask12], lat12[mask12], max12[mask12]
                    )

                mask_dir = np.isfinite(lat12) & np.isfinite(lon12) & np.isfinite(lat0) & np.isfinite(lon0)
                if np.any(mask_dir):
                    dlon_ref = _wrap_lon_diff_deg(lon12[mask_dir], lon0[mask_dir])
                    dlat_ref = lat12[mask_dir] - lat0[mask_dir]
                    dlon_pred = _wrap_lon_diff_deg(lon_pred[mask_dir], lon0[mask_dir])
                    dlat_pred = lat_pred[mask_dir] - lat0[mask_dir]

                    sign_lon = np.sign(dlon_ref)
                    sign_lat = np.sign(dlat_ref)

                    flip_lon = (sign_lon != 0) & (np.sign(dlon_pred) != sign_lon)
                    flip_lat = (sign_lat != 0) & (np.sign(dlat_pred) != sign_lat)

                    dlon_pred[flip_lon] = np.abs(dlon_pred[flip_lon]) * sign_lon[flip_lon]
                    dlat_pred[flip_lat] = np.abs(dlat_pred[flip_lat]) * sign_lat[flip_lat]

                    lon_pred[mask_dir] = lon0[mask_dir] + dlon_pred
                    lat_pred[mask_dir] = lat0[mask_dir] + dlat_pred

            y_pred = np.stack([lon_pred, lat_pred], axis=1)

        metrics = compute_lon_lat_metrics(y_true, y_pred)

        out = pd.DataFrame(
            {
                "lon_true": y_true[:, 0],
                "lat_true": y_true[:, 1],
                "lon_pred": y_pred[:, 0],
                "lat_pred": y_pred[:, 1],
            }
        )
        out["err_lon"] = _wrap_lon_diff_deg(out["lon_pred"].to_numpy(), out["lon_true"].to_numpy())
        out["err_lat"] = out["lat_pred"] - out["lat_true"]
        out["abs_err_lon"] = out["err_lon"].abs()
        out["abs_err_lat"] = out["err_lat"].abs()
        out["se_lon"] = out["err_lon"] ** 2
        out["se_lat"] = out["err_lat"] ** 2
        out["err_km"] = _haversine_km(out["lon_true"].to_numpy(), out["lat_true"].to_numpy(), out["lon_pred"].to_numpy(), out["lat_pred"].to_numpy())

        if keep_meta:
            out.insert(0, "storm_id", ds._storm_id)
            out.insert(1, "init_time", ds._init_time)
            out.insert(2, "storm_name", ds._storm_name)
            out.insert(3, "basin", ds._basin)
            out.insert(4, "lat", ds._lat0)
            out.insert(5, "lon", ds._lon0)

        out["horizon_hours"] = int(horizon_hours)

        if return_hidden:
            h_last = np.concatenate(h_last_list, axis=0) if h_last_list else np.zeros((len(out), 0), dtype=np.float32)
            return out, metrics, h_last

        return out, metrics

    def _ensure_model(self, n_features: int) -> TrackTransformer:
        if self.model is None:
            self.model = TrackTransformer(
                n_features=n_features,
                d_model=self.d_model,
                nhead=self.nhead,
                num_layers=self.num_layers,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
            )
        return self.model

    def fit(
        self,
        df: pd.DataFrame,
        *,
        feature_cols: Optional[List[str]] = None,
        val_year: Optional[int] = None,
        verbose: bool = True,
    ) -> "TransformerTrackEstimator":
        set_seed(self.seed)

        if feature_cols is None:
            feature_cols = infer_feature_columns(df)
        self.feature_cols = list(feature_cols)

        train_df, val_df = split_by_year(df, val_year=val_year)

        tmp_train = Track24Dataset(
            train_df,
            feature_cols=self.feature_cols,
            seq_len=self.seq_len,
            horizon_steps=self.horizon_steps,
            scaler=None,
        )
        x_train_all = np.concatenate(tmp_train._x, axis=0)
        self.scaler = FeatureScaler.fit(x_train_all)

        train_ds = Track24Dataset(
            train_df,
            feature_cols=self.feature_cols,
            seq_len=self.seq_len,
            horizon_steps=self.horizon_steps,
            scaler=self.scaler,
        )
        val_ds = Track24Dataset(
            val_df,
            feature_cols=self.feature_cols,
            seq_len=self.seq_len,
            horizon_steps=self.horizon_steps,
            scaler=self.scaler,
        )

        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True, drop_last=False
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size, shuffle=False, drop_last=False
        )

        model = self._ensure_model(n_features=len(self.feature_cols))
        grad_clip = nn.ClipGradByGlobalNorm(self.grad_clip_norm) if self.grad_clip_norm > 0 else None
        opt = paddle.optimizer.AdamW(
            learning_rate=self.lr,
            parameters=model.parameters(),
            grad_clip=grad_clip,
        )
        loss_fn = nn.SmoothL1Loss()

        best_val = float("inf")
        best_state: Optional[Dict[str, paddle.Tensor]] = None

        self.history_ = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.epochs + 1):
            model.train()
            tr_losses: List[float] = []
            for x, y in train_loader:
                x = x
                y = y
                opt.clear_grad()
                pred = model(x)
                loss = loss_fn(pred, y)
                loss.backward()
                opt.step()
                tr_losses.append(float(loss.item()))

            model.eval()
            va_losses: List[float] = []
            with paddle.no_grad():
                for x, y in val_loader:
                    x = x
                    y = y
                    pred = model(x)
                    loss = loss_fn(pred, y)
                    va_losses.append(float(loss.item()))

            tr = float(np.mean(tr_losses)) if tr_losses else float("nan")
            va = float(np.mean(va_losses)) if va_losses else float("nan")

            self.history_["train_loss"].append(tr)
            self.history_["val_loss"].append(va)

            if verbose:
                print(f"epoch={epoch} train_loss={tr:.6f} val_loss={va:.6f}")

            if va < best_val:
                best_val = va
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.set_state_dict(best_state)

        self.best_val_loss_ = float(best_val)
        return self

    @paddle.no_grad()
    def predict(self, x: np.ndarray, *, batch_size: Optional[int] = None) -> np.ndarray:
        if self.model is None or self.scaler is None:
            raise RuntimeError("Estimator is not fitted (missing model/scaler).")

        if x.ndim != 3:
            raise ValueError("x must be a 3D array with shape (N, T, F)")

        xb = self.scaler.transform(x.astype(np.float32, copy=False))
        xt = paddle.to_tensor(xb)

        bs = int(batch_size) if batch_size is not None else self.batch_size
        self.model.eval()

        outs: List[np.ndarray] = []
        for i in range(0, xt.shape[0], bs):
            x_batch = xt[i : i + bs]
            pred = self.model(x_batch).detach().cpu().numpy()
            outs.append(pred)
        return np.concatenate(outs, axis=0)

    def predict_one_from_dataframe(
        self,
        df: pd.DataFrame,
        *,
        storm_id: Union[str, int],
        init_time: Union[str, pd.Timestamp],
    ) -> Dict[str, float]:
        if self.feature_cols is None or self.scaler is None or self.model is None:
            raise RuntimeError("Estimator is not fitted (missing feature_cols/scaler/model).")

        d = df.copy()
        d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
        d = d.dropna(subset=["init_time"])

        t = pd.to_datetime(init_time)
        g = d[d["storm_id"].astype(str) == str(storm_id)].copy()
        g = g.sort_values("init_time").reset_index(drop=True)

        idx = g.index[g["init_time"] == t]
        if len(idx) == 0:
            raise ValueError("(storm_id, init_time) not found in dataframe")
        i = int(idx[0])

        if i + self.horizon_steps >= len(g):
            pred_hours = self.horizon_steps * 6
            raise ValueError(f"Not enough future data for {pred_hours}h prediction")
        if i - self.seq_len + 1 < 0:
            raise ValueError("Not enough history for the configured seq_len")

        x_seq = g.loc[i - self.seq_len + 1 : i, self.feature_cols].to_numpy(dtype=np.float32)
        x_seq = self.scaler.transform(x_seq)

        x = paddle.to_tensor(x_seq).unsqueeze(0)
        self.model.eval()
        with paddle.no_grad():
            pred = self.model(x).cpu().numpy().reshape(-1)

        pred_hours = self.horizon_steps * 6
        return {f"lon_{pred_hours}h": float(pred[0]), f"lat_{pred_hours}h": float(pred[1])}

    def save(self, path: Union[str, Path]) -> None:
        if self.model is None or self.feature_cols is None or self.scaler is None:
            raise RuntimeError("Estimator is not fitted (missing model/feature_cols/scaler).")

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        paddle.save(
            {
                "model_state": self.model.state_dict(),
                "feature_cols": self.feature_cols,
                "scaler": asdict(self.scaler),
                "seq_len": self.seq_len,
                "horizon_steps": self.horizon_steps,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_layers": self.num_layers,
                "dim_feedforward": self.dim_feedforward,
                "dropout": self.dropout,
                "history": self.history_,
                "best_val_loss": self.best_val_loss_,
                "target_mean": self.target_mean_,
                "target_std": self.target_std_,
            },
            str(p),
        )

    @classmethod
    def load(cls, path: Union[str, Path], *, device: Optional[str] = None) -> "TransformerTrackEstimator":
        if device is None:
            device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"

        ckpt = paddle.load(str(Path(path)))
        est = cls(
            seq_len=int(ckpt.get("seq_len", 1)),
            horizon_steps=int(ckpt.get("horizon_steps", 4)),
            d_model=int(ckpt.get("d_model", 128)),
            nhead=int(ckpt.get("nhead", 8)),
            num_layers=int(ckpt.get("num_layers", 4)),
            dim_feedforward=int(ckpt.get("dim_feedforward", 256)),
            dropout=float(ckpt.get("dropout", 0.1)),
            device=str(device),
        )
        est.feature_cols = list(ckpt["feature_cols"])
        est.scaler = FeatureScaler(**ckpt["scaler"])
        if "target_mean" in ckpt and "target_std" in ckpt:
            est.target_mean_ = np.asarray(ckpt["target_mean"], dtype=np.float32)
            est.target_std_ = np.asarray(ckpt["target_std"], dtype=np.float32)
        model = est._ensure_model(n_features=len(est.feature_cols))
        model.set_state_dict(ckpt["model_state"])
        model.eval()

        hist = ckpt.get("history")
        if isinstance(hist, dict):
            est.history_ = {k: list(v) for k, v in hist.items()}
        est.best_val_loss_ = ckpt.get("best_val_loss")
        return est

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "horizon_steps": self.horizon_steps,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "epochs": self.epochs,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "seed": self.seed,
            "device": self.device,
            "grad_clip_norm": self.grad_clip_norm,
        }

    def set_params(self, **params: Any) -> "TransformerTrackEstimator":
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f"Unknown param: {k}")
            setattr(self, k, v)
        return self
