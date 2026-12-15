from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import paddle
from paddle import nn
from paddle.io import DataLoader, Dataset


def _ensure_repo_root_on_path() -> None:
    root = Path(__file__).resolve().parents[1]
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


_ensure_repo_root_on_path()

from data.feature_engineering import select_features
from models.paddle_version.transformer_estimator import TransformerTrackEstimator
from models.paddle_version.uncertainty_modules import ConformalScalerACI, GeometryHead, geo_nll_loss, anisotropic_residual


def _sigma_identity_np(n: int) -> np.ndarray:
    out = np.zeros((int(n), 2, 2), dtype=np.float64)
    out[:, 0, 0] = 1.0
    out[:, 1, 1] = 1.0
    return out


def _sigma_identity_paddle(n: int, *, device: str) -> paddle.Tensor:
    return paddle.eye(2, dtype="float32").unsqueeze(0).tile([int(n), 1, 1])


def _conformal_quantile_abs(scores_abs: List[float], *, alpha: float) -> float:
    if not scores_abs:
        return float("nan")
    s = np.asarray(scores_abs, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    n = int(s.size)
    # Split conformal: use the (ceil((n+1)*(1-alpha)) / n) quantile with 'higher' interpolation.
    q_level = float(np.ceil((n + 1) * (1.0 - a)) / n)
    q_level = float(np.clip(q_level, 0.0, 1.0))
    try:
        q = float(np.quantile(s, q_level, method="higher"))
    except TypeError:
        # NumPy<1.22 fallback
        q = float(np.quantile(s, q_level, interpolation="higher"))
    return max(q, 1e-12)


def _ensure_year_column(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "init_time" in d.columns:
        d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
    if "init_time" in d.columns and d["init_time"].notna().any():
        d = d.dropna(subset=["init_time"]).copy()
        d["year"] = d["init_time"].dt.year
    else:
        d["year"] = d["storm_id"].astype(str).str[-4:].astype(int)
    return d


def filter_year_basin(df: pd.DataFrame, *, basins: List[str], min_year: int, max_year: int) -> pd.DataFrame:
    d = _ensure_year_column(df)
    d = d[(d["year"] >= min_year) & (d["year"] <= max_year)].copy()
    if basins:
        basins2 = list(dict.fromkeys([str(b).strip() for b in basins if str(b).strip()]))
        if "AL" not in basins2:
            basins2.append("AL")
        d = d[d["basin"].isin(basins2)].copy()
    return d.reset_index(drop=True)


def loyo_year_splits(all_years: List[int], test_year: int) -> Tuple[List[int], int, int, int]:
    years = sorted([int(y) for y in all_years])
    if test_year not in years:
        raise ValueError(f"test_year {test_year} not in all_years")
    if len(years) < 4:
        raise ValueError("Need at least 4 years for train/val/calib/test")

    i = years.index(int(test_year))
    calib_year = years[(i - 1) % len(years)]
    val_year = years[(i - 2) % len(years)]
    train_years = [y for y in years if y not in {int(test_year), calib_year, val_year}]
    return train_years, val_year, calib_year, int(test_year)


def _wrap_lon_diff_deg_np(lon_pred: np.ndarray, lon_true: np.ndarray) -> np.ndarray:
    lp = np.asarray(lon_pred, dtype=np.float64)
    lt = np.asarray(lon_true, dtype=np.float64)
    return ((lp - lt + 180.0) % 360.0) - 180.0


def _wrap_lon_diff_deg_paddle(lon_pred: paddle.Tensor, lon_true: paddle.Tensor) -> paddle.Tensor:
    return paddle.remainder(lon_pred - lon_true + 180.0, 360.0) - 180.0


def _time_key(t: object) -> str:
    ts = pd.Timestamp(t)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _read_det_csv(
    *,
    det_out_dir: Path,
    horizon_hours: int,
    split: str,
) -> pd.DataFrame:
    split2 = str(split).strip().lower()
    csv_path = det_out_dir / f"det_est_{int(horizon_hours):03d}h_{split2}_all.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    d = pd.read_csv(csv_path)
    if d.empty:
        return pd.DataFrame()
    if "storm_id" not in d.columns or "init_time" not in d.columns:
        return pd.DataFrame()
    d = d.copy()
    d["storm_id"] = d["storm_id"].astype(str).str.strip()
    d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
    d = d.dropna(subset=["storm_id", "init_time"]).copy()
    return d


def _filter_det_df_by_years(d_det: pd.DataFrame, *, years: List[int]) -> pd.DataFrame:
    if d_det.empty:
        return d_det
    years2 = sorted({int(y) for y in years})
    d = d_det.copy()
    d["year"] = pd.to_datetime(d["init_time"]).dt.year
    return d[d["year"].isin(years2)].copy()


def _subset_df_src_by_det_keys(
    *,
    df_src: pd.DataFrame,
    d_det: pd.DataFrame,
    horizon_hours: int,
) -> pd.DataFrame:
    if d_det.empty:
        return df_src.copy()

    d = df_src.copy()
    d["storm_id"] = d["storm_id"].astype(str).str.strip()
    d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
    d = d.dropna(subset=["storm_id", "init_time"]).copy()

    keys = d_det[["storm_id", "init_time"]].drop_duplicates().copy()
    out = d.merge(keys, on=["storm_id", "init_time"], how="inner")

    lon_col = f"lon_truth_{int(horizon_hours):03d}h"
    lat_col = f"lat_truth_{int(horizon_hours):03d}h"
    if lon_col in out.columns and lat_col in out.columns:
        out = out.dropna(subset=[lon_col, lat_col]).copy()

    return out.reset_index(drop=True)


def _load_det_center_map_from_df(d_det: pd.DataFrame) -> Dict[Tuple[str, str], Tuple[float, float]]:
    if d_det.empty:
        return {}
    need = {"storm_id", "init_time", "lon_pred", "lat_pred"}
    if not need.issubset(set(d_det.columns)):
        return {}
    d = d_det.dropna(subset=["storm_id", "init_time", "lon_pred", "lat_pred"]).copy()
    if d.empty:
        return {}
    out: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for r in d.itertuples(index=False):
        sid = str(getattr(r, "storm_id")).strip()
        tkey = _time_key(getattr(r, "init_time"))
        out[(sid, tkey)] = (float(getattr(r, "lon_pred")), float(getattr(r, "lat_pred")))
    return out


def _parse_eta_by_h(s: str) -> Dict[int, float]:
    """Parse mapping string like '6=0.04;12=0.06;24=0.09' into {6:0.04,...}."""
    txt = str(s or "").strip()
    if not txt:
        return {}
    out: Dict[int, float] = {}
    for part in txt.split(";"):
        p = str(part).strip()
        if not p:
            continue
        if "=" not in p:
            raise ValueError("--aci_eta_by_h must be like '6=0.04;12=0.06' (missing '=')")
        k, v = p.split("=", 1)
        hh = int(str(k).strip())
        eta = float(str(v).strip())
        if eta <= 0:
            raise ValueError("--aci_eta_by_h eta must be > 0")
        out[int(hh)] = float(eta)
    return out


def _replace_centers_from_map(
    *,
    ds: "_TruthSeqDataset",
    idxs: paddle.Tensor,
    pred_t: paddle.Tensor,
    det_center_map: Dict[Tuple[str, str], Tuple[float, float]],
) -> Tuple[paddle.Tensor, int]:
    if not det_center_map:
        return pred_t, 0
    out = pred_t.detach().clone()
    n_rep = 0
    for k in range(out.shape[0]):
        i = int(idxs[k].item())
        if i < 0 or i >= len(ds._storm_id):
            continue
        key = (str(ds._storm_id[i]).strip(), _time_key(ds._init_time[i]))
        val = det_center_map.get(key)
        if val is None:
            continue
        out[k, 0] = float(val[0])
        out[k, 1] = float(val[1])
        n_rep += 1
    return out, int(n_rep)


def _ellipse_diagnostics(
    *,
    center_xy: np.ndarray,
    sigma_tilde: np.ndarray,
    q: float,
) -> Dict[str, float]:
    c = np.asarray(center_xy, dtype=np.float64).reshape(2)
    s = np.asarray(sigma_tilde, dtype=np.float64).reshape(2, 2)
    qv = float(q)

    w, v = np.linalg.eigh(s)
    order = np.argsort(w)[::-1]
    w = w[order]
    v = v[:, order]
    lam1 = float(w[0])
    lam2 = float(w[1])
    v1 = v[:, 0]
    v2 = v[:, 1]

    if float(v1[0]) < 0:
        v1 = -v1
        v2 = -v2

    a = qv * float(np.sqrt(max(lam1, 0.0)))
    b = qv * float(np.sqrt(max(lam2, 0.0)))

    theta = float(np.degrees(np.arctan2(float(v1[1]), float(v1[0]))))

    long_p1 = c + a * v1
    long_p2 = c - a * v1
    short_p1 = c + b * v2
    short_p2 = c - b * v2

    return {
        "theta_deg": theta,
        "a": float(a),
        "b": float(b),
        "v1x": float(v1[0]),
        "v1y": float(v1[1]),
        "v2x": float(v2[0]),
        "v2y": float(v2[1]),
        "long_lon_1": float(long_p1[0]),
        "long_lat_1": float(long_p1[1]),
        "long_lon_2": float(long_p2[0]),
        "long_lat_2": float(long_p2[1]),
        "short_lon_1": float(short_p1[0]),
        "short_lat_1": float(short_p1[1]),
        "short_lon_2": float(short_p2[0]),
        "short_lat_2": float(short_p2[1]),
        "sigma11": float(s[0, 0]),
        "sigma12": float(s[0, 1]),
        "sigma21": float(s[1, 0]),
        "sigma22": float(s[1, 1]),
        "lam1": float(lam1),
        "lam2": float(lam2),
    }


class _TruthSeqDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        feature_cols: List[str],
        seq_len: int,
        horizon_hours: int,
        scaler: Optional[object],
        keep_meta: bool,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        self.feature_cols = list(feature_cols)
        self.seq_len = int(seq_len)
        self.horizon_hours = int(horizon_hours)
        self.keep_meta = bool(keep_meta)
        self.scaler = scaler

        lon_col = f"lon_truth_{self.horizon_hours:03d}h"
        lat_col = f"lat_truth_{self.horizon_hours:03d}h"
        required = {"storm_id", "init_time", lon_col, lat_col} | set(self.feature_cols)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        d = df.copy()
        d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
        d = d.dropna(subset=["init_time", lon_col, lat_col]).copy()
        d = d.sort_values(["storm_id", "init_time"]).reset_index(drop=True)

        self._x: List[np.ndarray] = []
        self._y: List[np.ndarray] = []
        self._storm_id: List[str] = []
        self._init_time: List[pd.Timestamp] = []
        self._basin: List[Optional[str]] = []

        for _, g in d.groupby("storm_id", sort=False):
            g = g.reset_index(drop=True)
            n = len(g)
            if n < self.seq_len:
                continue

            feat = g[self.feature_cols].to_numpy(dtype=np.float32)
            tgt = g[[lon_col, lat_col]].to_numpy(dtype=np.float32)

            for i in range(self.seq_len - 1, n):
                y = tgt[i]
                if np.isnan(y).any():
                    continue
                x_seq = feat[i - self.seq_len + 1 : i + 1]
                self._x.append(x_seq)
                self._y.append(y)
                if self.keep_meta:
                    self._storm_id.append(str(g.loc[i, "storm_id"]))
                    self._init_time.append(pd.Timestamp(g.loc[i, "init_time"]))
                    self._basin.append(str(g.loc[i, "basin"]) if "basin" in g.columns else None)

        if len(self._x) == 0:
            raise ValueError("No samples constructed. Check truth columns and seq_len")

    def __len__(self) -> int:
        return len(self._x)

    def __getitem__(self, idx: int) -> Tuple[paddle.Tensor, paddle.Tensor, int]:
        x = self._x[idx]
        if self.scaler is not None:
            x = self.scaler.transform(x)
        y = self._y[idx]
        return paddle.to_tensor(x), paddle.to_tensor(y), idx


def _predict_with_hidden(
    *,
    est: TransformerTrackEstimator,
    loader: DataLoader,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true_list: List[np.ndarray] = []
    y_pred_list: List[np.ndarray] = []
    h_last_list: List[np.ndarray] = []

    est.model.eval()
    with paddle.no_grad():
        for x, y, _idx in loader:
            pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
            y_true_list.append(y.detach().cpu().numpy())
            y_pred_list.append(pred_t.detach().cpu().numpy())
            h_last_list.append(h_last_t.detach().cpu().numpy())

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)
    h_last = np.concatenate(h_last_list, axis=0)
    return y_true, y_pred, h_last


def train_geometry_head(
    *,
    est: TransformerTrackEstimator,
    geo_head: GeometryHead,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    device: str,
    lr: float,
    epochs: int,
) -> Dict[str, float]:
    for p in est.model.parameters():
        p.stop_gradient = True

    opt = paddle.optimizer.AdamW(
        learning_rate=float(lr),
        parameters=geo_head.parameters(),
        grad_clip=nn.ClipGradByGlobalNorm(1.0),
    )

    best_val = float("inf")
    best_state = None

    for epoch in range(1, int(epochs) + 1):
        geo_head.train()
        tr_losses: List[float] = []

        for x, y, _idx in train_loader:
            opt.clear_grad()

            pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
            sigma_tilde = geo_head(h_last_t)

            err_lon = _wrap_lon_diff_deg_paddle(pred_t[:, 0], y[:, 0])
            err_lat = pred_t[:, 1] - y[:, 1]
            residual = paddle.stack([err_lon, err_lat], axis=-1)

            loss = geo_nll_loss(residual, sigma_tilde)
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.item()))

        tr = float(np.mean(tr_losses)) if tr_losses else float("nan")

        va = float("nan")
        if val_loader is not None:
            if geo_head is not None:
                geo_head.eval()
                va_losses: List[float] = []
                with paddle.no_grad():
                    for x, y, _idx in val_loader:
                        pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
                        sigma_tilde = geo_head(h_last_t)
                        err_lon = _wrap_lon_diff_deg_paddle(pred_t[:, 0], y[:, 0])
                        err_lat = pred_t[:, 1] - y[:, 1]
                        residual = paddle.stack([err_lon, err_lat], axis=-1)
                        va_losses.append(float(geo_nll_loss(residual, sigma_tilde).item()))
                va = float(np.mean(va_losses)) if va_losses else float("nan")

        if np.isfinite(va) and va < best_val:
            best_val = va
            best_state = {k: v.detach().clone() for k, v in geo_head.state_dict().items()}

        print(f"geo epoch={epoch} train_geo={tr:.6f} val_geo={va:.6f}")

    if best_state is not None:
        geo_head.set_state_dict(best_state)

    return {"best_val_geo": float(best_val)}


def run_one_fold_one_horizon(
    *,
    det_out_dir: Path,
    uq_out_dir: Path,
    reuse_geo_from_out_dir: Optional[Path],
    df_src: pd.DataFrame,
    feature_cols: List[str],
    horizon_hours: int,
    test_year: int,
    train_years: List[int],
    val_year: int,
    calib_year: int,
    seq_len: Optional[int],
    device: str,
    batch_size: int,
    geo_lr: float,
    geo_epochs: int,
    aci_alpha: float,
    aci_eta: float,
    aci_eta_by_h: Optional[Dict[int, float]],
    aci_window: int,
    uq_method: str,
    aci_alpha_min: Optional[float] = None,
    aci_alpha_max: Optional[float] = None,
    no_geo_head: bool = False,
    check_against_det_csv: bool = False,
) -> Dict[str, object]:
    if str(device).startswith("cuda"):
        device = str(device).replace("cuda", "gpu", 1)
    paddle.set_device(str(device))
    fold_name = f"det_est_loyo_{int(horizon_hours):03d}h_test{int(test_year)}_val{int(val_year)}_calib{int(calib_year)}"
    ckpt_path = det_out_dir / f"{fold_name}.pdparams"
    if not ckpt_path.exists():
        return {"status": "missing_checkpoint", "checkpoint": str(ckpt_path)}

    fold_dir = (
        uq_out_dir
        / f"uq_from_det_{int(horizon_hours):03d}h"
        / f"test{int(test_year)}_val{int(val_year)}_calib{int(calib_year)}"
    )

    est = TransformerTrackEstimator.load(ckpt_path, device=device)

    # Always use the exact feature list from the deterministic checkpoint to ensure
    # compatibility with the stored scaler/model. Recomputing feature_cols from the
    # dataframe can change ordering/count and will break scaler.transform broadcasting.
    feature_cols = list(est.feature_cols)

    # Allow mixed seq_len across horizons by default: if --seq_len is not provided,
    # use the exact seq_len stored in the deterministic checkpoint.
    if seq_len is None:
        seq_len = int(est.seq_len)
    else:
        if int(seq_len) != int(est.seq_len):
            raise ValueError(
                f"seq_len mismatch: script seq_len={int(seq_len)} but checkpoint seq_len={int(est.seq_len)}. "
                "Either omit --seq_len to auto-use the checkpoint's seq_len, or set it to match the checkpoint."
            )

    d_det_train_all = _read_det_csv(det_out_dir=det_out_dir, horizon_hours=int(horizon_hours), split="train")
    d_det_val_all = _read_det_csv(det_out_dir=det_out_dir, horizon_hours=int(horizon_hours), split="val")
    d_det_calib_all = _read_det_csv(det_out_dir=det_out_dir, horizon_hours=int(horizon_hours), split="calib")
    d_det_test_all = _read_det_csv(det_out_dir=det_out_dir, horizon_hours=int(horizon_hours), split="test")

    d_det_train = _filter_det_df_by_years(d_det_train_all, years=[int(y) for y in train_years])
    d_det_val = _filter_det_df_by_years(d_det_val_all, years=[int(val_year)])
    d_det_calib = _filter_det_df_by_years(d_det_calib_all, years=[int(calib_year)])
    d_det_test = _filter_det_df_by_years(d_det_test_all, years=[int(test_year)])

    train_df = _subset_df_src_by_det_keys(df_src=df_src, d_det=d_det_train, horizon_hours=int(horizon_hours))
    val_df = _subset_df_src_by_det_keys(df_src=df_src, d_det=d_det_val, horizon_hours=int(horizon_hours))
    calib_df = _subset_df_src_by_det_keys(df_src=df_src, d_det=d_det_calib, horizon_hours=int(horizon_hours))
    test_df = _subset_df_src_by_det_keys(df_src=df_src, d_det=d_det_test, horizon_hours=int(horizon_hours))

    det_center_train = _load_det_center_map_from_df(d_det_train)
    det_center_val = _load_det_center_map_from_df(d_det_val)
    det_center_calib = _load_det_center_map_from_df(d_det_calib)
    det_center_test = _load_det_center_map_from_df(d_det_test)

    train_ds = _TruthSeqDataset(
        train_df,
        feature_cols=feature_cols,
        seq_len=seq_len,
        horizon_hours=int(horizon_hours),
        scaler=est.scaler,
        keep_meta=True,
    )
    val_ds = _TruthSeqDataset(
        val_df,
        feature_cols=feature_cols,
        seq_len=seq_len,
        horizon_hours=int(horizon_hours),
        scaler=est.scaler,
        keep_meta=True,
    )
    calib_ds = _TruthSeqDataset(
        calib_df,
        feature_cols=feature_cols,
        seq_len=seq_len,
        horizon_hours=int(horizon_hours),
        scaler=est.scaler,
        keep_meta=True,
    )
    test_ds = _TruthSeqDataset(
        test_df,
        feature_cols=feature_cols,
        seq_len=seq_len,
        horizon_hours=int(horizon_hours),
        scaler=est.scaler,
        keep_meta=True,
    )

    train_loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False, drop_last=False)
    calib_loader = DataLoader(calib_ds, batch_size=int(batch_size), shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=int(batch_size), shuffle=False, drop_last=False)

    geo_head: Optional[GeometryHead] = None
    if not bool(no_geo_head):
        geo_head = GeometryHead(d_model=int(est.d_model))

    geo_metrics: Dict[str, float] = {"best_val_geo": float("nan")}
    reused_geo_head_ckpt: Optional[Path] = None
    if (not bool(no_geo_head)) and reuse_geo_from_out_dir is not None:
        cand = (
            reuse_geo_from_out_dir
            / f"uq_from_det_{int(horizon_hours):03d}h"
            / f"test{int(test_year)}_val{int(val_year)}_calib{int(calib_year)}"
            / "geo_head.pdparams"
        )
        if cand.exists():
            reused_geo_head_ckpt = cand
            blob = paddle.load(str(cand))
            if int(blob.get("d_model", -1)) != int(est.d_model):
                raise ValueError(
                    f"geo_head d_model mismatch: ckpt d_model={int(blob.get('d_model'))} vs det d_model={int(est.d_model)}"
                )
            if int(blob.get("seq_len", -1)) != int(seq_len):
                raise ValueError(
                    f"geo_head seq_len mismatch: ckpt seq_len={int(blob.get('seq_len'))} vs fold seq_len={int(seq_len)}"
                )
            if int(blob.get("horizon_hours", -1)) != int(horizon_hours):
                raise ValueError(
                    f"geo_head horizon mismatch: ckpt horizon_hours={int(blob.get('horizon_hours'))} vs fold horizon_hours={int(horizon_hours)}"
                )
            if geo_head is None:
                raise RuntimeError("geo_head is None but reuse_geo_from_out_dir was provided")
            geo_head.set_state_dict(blob["geo_head_state"])
            geo_head.eval()
            if "best_val_geo" in blob and np.isfinite(float(blob["best_val_geo"])):
                geo_metrics["best_val_geo"] = float(blob["best_val_geo"])
            else:
                # Backward-compatible: older geo_head.pdparams may not store best_val_geo.
                # Compute it on-the-fly on the current fold's val set.
                va_losses: List[float] = []
                geo_head.eval()
                with paddle.no_grad():
                    for x, y, idxs in val_loader:
                        pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
                        pred_t, _n_rep = _replace_centers_from_map(
                            ds=val_ds, idxs=idxs, pred_t=pred_t, det_center_map=det_center_val
                        )
                        sigma_tilde = geo_head(h_last_t)
                        err_lon = _wrap_lon_diff_deg_paddle(pred_t[:, 0], y[:, 0])
                        err_lat = pred_t[:, 1] - y[:, 1]
                        residual = paddle.stack([err_lon, err_lat], axis=-1)
                        va_losses.append(float(geo_nll_loss(residual, sigma_tilde).item()))
                geo_metrics["best_val_geo"] = float(np.mean(va_losses)) if va_losses else float("nan")
        else:
            raise FileNotFoundError(f"Requested reuse_geo_from_out_dir but geo_head.pdparams not found: {cand}")

    if (not bool(no_geo_head)) and reused_geo_head_ckpt is None:
        if geo_head is None:
            raise RuntimeError("geo_head is None but no_geo_head is False")
        for p in est.model.parameters():
            p.stop_gradient = True

        opt = paddle.optimizer.AdamW(
            learning_rate=float(geo_lr),
            parameters=geo_head.parameters(),
            grad_clip=nn.ClipGradByGlobalNorm(1.0),
        )
        best_val = float("inf")
        best_state = None

        for epoch in range(1, int(geo_epochs) + 1):
            geo_head.train()
            tr_losses: List[float] = []
            tr_rep = 0
            tr_tot = 0
            for x, y, idxs in train_loader:
                opt.clear_grad()
                pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
                pred_t, n_rep = _replace_centers_from_map(
                    ds=train_ds, idxs=idxs, pred_t=pred_t, det_center_map=det_center_train
                )
                tr_rep += int(n_rep)
                tr_tot += int(pred_t.shape[0])
                sigma_tilde = geo_head(h_last_t)
                err_lon = _wrap_lon_diff_deg_paddle(pred_t[:, 0], y[:, 0])
                err_lat = pred_t[:, 1] - y[:, 1]
                residual = paddle.stack([err_lon, err_lat], axis=-1)
                loss = geo_nll_loss(residual, sigma_tilde)
                loss.backward()
                opt.step()
                tr_losses.append(float(loss.item()))

            tr = float(np.mean(tr_losses)) if tr_losses else float("nan")

            va = float("nan")
            va_rep = 0
            va_tot = 0
            if geo_head is not None:
                geo_head.eval()
            va_losses: List[float] = []
            with paddle.no_grad():
                for x, y, idxs in val_loader:
                    pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
                    pred_t, n_rep = _replace_centers_from_map(
                        ds=val_ds, idxs=idxs, pred_t=pred_t, det_center_map=det_center_val
                    )
                    va_rep += int(n_rep)
                    va_tot += int(pred_t.shape[0])
                    sigma_tilde = geo_head(h_last_t)
                    err_lon = _wrap_lon_diff_deg_paddle(pred_t[:, 0], y[:, 0])
                    err_lat = pred_t[:, 1] - y[:, 1]
                    residual = paddle.stack([err_lon, err_lat], axis=-1)
                    va_losses.append(float(geo_nll_loss(residual, sigma_tilde).item()))
            va = float(np.mean(va_losses)) if va_losses else float("nan")

            if np.isfinite(va) and va < best_val:
                best_val = va
                best_state = {k: v.detach().clone() for k, v in geo_head.state_dict().items()}

            print(
                f"geo epoch={epoch} train_geo={tr:.6f} val_geo={va:.6f} "
                f"rep_train={tr_rep}/{tr_tot} rep_val={va_rep}/{va_tot}"
            )

        if best_state is not None:
            geo_head.set_state_dict(best_state)

        geo_metrics = {"best_val_geo": float(best_val)}

    if geo_head is not None:
        geo_head.eval()

    uq_method2 = str(uq_method or "").strip().lower()
    if uq_method2 not in {"aci_ellipse", "marginal_cp", "geo_marginal_cp"}:
        raise ValueError("--uq_method must be one of: aci_ellipse, marginal_cp, geo_marginal_cp")

    if bool(no_geo_head) and uq_method2 == "geo_marginal_cp":
        # geo_marginal_cp requires GeometryHead; fall back to marginal_cp.
        uq_method2 = "marginal_cp"

    eta_by_h = dict(aci_eta_by_h or {})
    eta_effective = float(eta_by_h.get(int(horizon_hours), float(aci_eta)))

    aci_lon: Optional[ConformalScalerACI] = None
    aci_lat: Optional[ConformalScalerACI] = None
    calib_scores: List[float] = []
    calib_abs_lon: List[float] = []
    calib_abs_lat: List[float] = []
    calib_std_lon: List[float] = []
    calib_std_lat: List[float] = []
    if uq_method2 == "aci_ellipse":
        aci_lon = ConformalScalerACI(
            alpha=float(aci_alpha),
            eta=float(eta_effective),
            window=int(aci_window),
            initial_q=1.0,
            alpha_min=(float(aci_alpha_min) if aci_alpha_min is not None else None),
            alpha_max=(float(aci_alpha_max) if aci_alpha_max is not None else None),
        )
        aci_lat = ConformalScalerACI(
            alpha=float(aci_alpha),
            eta=float(eta_effective),
            window=int(aci_window),
            initial_q=1.0,
            alpha_min=(float(aci_alpha_min) if aci_alpha_min is not None else None),
            alpha_max=(float(aci_alpha_max) if aci_alpha_max is not None else None),
        )

    with paddle.no_grad():
        calib_rep = 0
        calib_tot = 0
        for x, y, idxs in calib_loader:
            pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
            pred_t, n_rep = _replace_centers_from_map(ds=calib_ds, idxs=idxs, pred_t=pred_t, det_center_map=det_center_calib)
            calib_rep += int(n_rep)
            calib_tot += int(pred_t.shape[0])
            if geo_head is None:
                sigma_tilde = _sigma_identity_paddle(int(pred_t.shape[0]), device=str(device))
            else:
                sigma_tilde = geo_head(h_last_t)
            err_lon = _wrap_lon_diff_deg_paddle(pred_t[:, 0], y[:, 0])
            err_lat = pred_t[:, 1] - y[:, 1]
            residual = paddle.stack([err_lon, err_lat], axis=-1)
            if uq_method2 == "aci_ellipse":
                if aci_lon is None or aci_lat is None:
                    raise RuntimeError("aci_lon/aci_lat is None but uq_method is aci_ellipse")
                err_lon_np = err_lon.detach().cpu().numpy().reshape(-1).astype(np.float64)
                err_lat_np = err_lat.detach().cpu().numpy().reshape(-1).astype(np.float64)
                sigma_np = sigma_tilde.detach().cpu().numpy().astype(np.float64)

                # Two independent ACI scalers on standardized axis scores derived from invSigma diag.
                # score_lon = |dx| * sqrt(invSigma[0,0]); score_lat = |dy| * sqrt(invSigma[1,1]).
                for k in range(int(err_lon_np.size)):
                    try:
                        inv_k = np.linalg.inv(sigma_np[k])
                        inv11 = float(inv_k[0, 0])
                        inv22 = float(inv_k[1, 1])
                    except Exception:
                        inv11 = float("nan")
                        inv22 = float("nan")
                    s_lon = float(abs(float(err_lon_np[k])) * math.sqrt(inv11)) if (np.isfinite(inv11) and inv11 > 0.0) else float("nan")
                    s_lat = float(abs(float(err_lat_np[k])) * math.sqrt(inv22)) if (np.isfinite(inv22) and inv22 > 0.0) else float("nan")
                    calib_scores.append(float("nan"))
                    calib_abs_lon.append(float(abs(float(err_lon_np[k]))))
                    calib_abs_lat.append(float(abs(float(err_lat_np[k]))))
                    if np.isfinite(s_lon):
                        aci_lon.update(float(s_lon))
                    if np.isfinite(s_lat):
                        aci_lat.update(float(s_lat))
            elif uq_method2 == "geo_marginal_cp":
                # Fixed CP on standardized axis scores derived from sigma_tilde.
                err_lon_np = err_lon.detach().cpu().numpy().reshape(-1).astype(np.float64)
                err_lat_np = err_lat.detach().cpu().numpy().reshape(-1).astype(np.float64)
                sigma_np = sigma_tilde.detach().cpu().numpy().astype(np.float64)
                for k in range(int(err_lon_np.size)):
                    try:
                        inv_k = np.linalg.inv(sigma_np[k])
                        inv11 = float(inv_k[0, 0])
                        inv22 = float(inv_k[1, 1])
                    except Exception:
                        inv11 = float("nan")
                        inv22 = float("nan")
                    s_lon = float(abs(float(err_lon_np[k])) * math.sqrt(inv11)) if (np.isfinite(inv11) and inv11 > 0.0) else float("nan")
                    s_lat = float(abs(float(err_lat_np[k])) * math.sqrt(inv22)) if (np.isfinite(inv22) and inv22 > 0.0) else float("nan")
                    if np.isfinite(s_lon):
                        calib_std_lon.append(float(s_lon))
                    if np.isfinite(s_lat):
                        calib_std_lat.append(float(s_lat))
            else:
                # Marginal CP uses only calibration residuals per-dimension.
                err_lon_np = err_lon.detach().cpu().numpy().reshape(-1)
                err_lat_np = err_lat.detach().cpu().numpy().reshape(-1)
                calib_abs_lon.extend([float(abs(v)) for v in err_lon_np.tolist()])
                calib_abs_lat.extend([float(abs(v)) for v in err_lat_np.tolist()])
    print(f"[center-replace] calib horizon={int(horizon_hours):03d}h year={int(calib_year)} replaced={int(calib_rep)}/{int(calib_tot)}")

    q_lon_fixed = float("nan")
    q_lat_fixed = float("nan")
    if uq_method2 == "marginal_cp":
        q_lon_fixed = _conformal_quantile_abs(calib_abs_lon, alpha=float(aci_alpha))
        q_lat_fixed = _conformal_quantile_abs(calib_abs_lat, alpha=float(aci_alpha))
    elif uq_method2 == "geo_marginal_cp":
        q_lon_fixed = _conformal_quantile_abs(calib_std_lon, alpha=float(aci_alpha))
        q_lat_fixed = _conformal_quantile_abs(calib_std_lat, alpha=float(aci_alpha))

    test_rows: List[Dict[str, object]] = []
    covered_list: List[int] = []
    r_list: List[float] = []
    q_list: List[float] = []
    alpha_list: List[float] = []

    q_lon_list: List[float] = []
    q_lat_list: List[float] = []
    alpha_lon_list: List[float] = []
    alpha_lat_list: List[float] = []

    lon_w_list: List[float] = []
    lat_w_list: List[float] = []
    lon_w_xsec_list: List[float] = []
    lat_w_xsec_list: List[float] = []
    lon_cov_list: List[int] = []
    lat_cov_list: List[int] = []
    lon_wink_list: List[float] = []
    lat_wink_list: List[float] = []

    with paddle.no_grad():
        test_rep = 0
        test_tot = 0
        for x, y, idxs in test_loader:
            pred_t, h_last_t, _h_seq_t = est.model(x, return_hidden=True)
            pred_t, n_rep = _replace_centers_from_map(ds=test_ds, idxs=idxs, pred_t=pred_t, det_center_map=det_center_test)
            test_rep += int(n_rep)
            test_tot += int(pred_t.shape[0])
            if geo_head is None:
                sigma_tilde = _sigma_identity_paddle(int(pred_t.shape[0]), device=str(device))
            else:
                sigma_tilde = geo_head(h_last_t)

            err_lon = _wrap_lon_diff_deg_paddle(pred_t[:, 0], y[:, 0])
            err_lat = pred_t[:, 1] - y[:, 1]
            residual = paddle.stack([err_lon, err_lat], axis=-1)

            r = anisotropic_residual(residual, sigma_tilde).detach().cpu().numpy().reshape(-1)
            pred_np = pred_t.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            sigma_np = sigma_tilde.detach().cpu().numpy()
            err_lon_np = _wrap_lon_diff_deg_np(pred_np[:, 0], y_np[:, 0])
            err_lat_np = (pred_np[:, 1] - y_np[:, 1]).astype(np.float64)

            for k in range(len(r)):
                r_k = float(r[k]) if uq_method2 == "aci_ellipse" else float("nan")
                alpha_lon_t = float("nan")
                alpha_lat_t = float("nan")

                q_lon_before = float("nan")
                q_lat_before = float("nan")

                lon_half_xsec = float("nan")
                lat_half_xsec = float("nan")

                if uq_method2 == "aci_ellipse":
                    if aci_lon is None or aci_lat is None:
                        raise RuntimeError("aci_lon/aci_lat is None but uq_method is aci_ellipse")
                    q_lon_before = float(aci_lon.state.q_t)
                    q_lat_before = float(aci_lat.state.q_t)
                    # Keep a single q only as a diagnostic (not used for coverage in this scheme).
                    q_before = float(max(q_lon_before, q_lat_before))

                    alpha_lon_t = float(aci_lon.state.alpha_t)
                    alpha_lat_t = float(aci_lat.state.alpha_t)
                    a_before = float(0.5 * (alpha_lon_t + alpha_lat_t))

                    # The user-defined scheme uses per-dimension q's and checks marginal coverage
                    # using the ellipse cross-section half-widths along coordinate axes.
                    # Mahalanobis r is kept only as a diagnostic.
                    sigma11_k = float(sigma_np[k, 0, 0])
                    sigma22_k = float(sigma_np[k, 1, 1])
                    lon_half = float("nan")
                    lat_half = float("nan")

                    # Cross-section widths along coordinate axes (through ellipse center).
                    # For ellipse (d^T invSigma d <= q^2), the horizontal cross-section (dy=0) gives
                    # |dx| <= q / sqrt(invSigma[0,0]); vertical (dx=0) gives |dy| <= q / sqrt(invSigma[1,1]).
                    try:
                        inv_k = np.linalg.inv(sigma_np[k].astype(np.float64, copy=False))
                        inv11 = float(inv_k[0, 0])
                        inv22 = float(inv_k[1, 1])
                        if inv11 > 0.0:
                            lon_half_xsec = float(q_lon_before / math.sqrt(inv11))
                        if inv22 > 0.0:
                            lat_half_xsec = float(q_lat_before / math.sqrt(inv22))
                    except Exception:
                        lon_half_xsec = float("nan")
                        lat_half_xsec = float("nan")

                    # Use xsec half-widths as the primary marginal half-widths for widths/coverage.
                    lon_half = float(lon_half_xsec) if np.isfinite(lon_half_xsec) else float("nan")
                    lat_half = float(lat_half_xsec) if np.isfinite(lat_half_xsec) else float("nan")
                elif uq_method2 == "marginal_cp":
                    q_before = float("nan")
                    a_before = float(aci_alpha)
                    alpha_lon_t = float(aci_alpha)
                    alpha_lat_t = float(aci_alpha)
                    lon_half = float(q_lon_fixed)
                    lat_half = float(q_lat_fixed)
                    covered = -1
                elif uq_method2 == "geo_marginal_cp":
                    # Use fixed quantile on standardized scores, convert back to coordinate half-widths.
                    q_before = float("nan")
                    a_before = float(aci_alpha)
                    alpha_lon_t = float(aci_alpha)
                    alpha_lat_t = float(aci_alpha)

                    try:
                        inv_k = np.linalg.inv(sigma_np[k].astype(np.float64, copy=False))
                        inv11 = float(inv_k[0, 0])
                        inv22 = float(inv_k[1, 1])
                        if inv11 > 0.0:
                            lon_half_xsec = float(q_lon_fixed / math.sqrt(inv11))
                        if inv22 > 0.0:
                            lat_half_xsec = float(q_lat_fixed / math.sqrt(inv22))
                    except Exception:
                        lon_half_xsec = float("nan")
                        lat_half_xsec = float("nan")

                    lon_half = float(lon_half_xsec) if np.isfinite(lon_half_xsec) else float("nan")
                    lat_half = float(lat_half_xsec) if np.isfinite(lat_half_xsec) else float("nan")
                    covered = -1

                lon_width = float(2.0 * lon_half)
                lat_width = float(2.0 * lat_half)

                lon_width_xsec = float("nan")
                lat_width_xsec = float("nan")
                if np.isfinite(lon_half_xsec):
                    lon_width_xsec = float(2.0 * lon_half_xsec)
                if np.isfinite(lat_half_xsec):
                    lat_width_xsec = float(2.0 * lat_half_xsec)

                lon_err_k = float(err_lon_np[k])
                lon_hw_for_cov = float(lon_half_xsec) if np.isfinite(lon_half_xsec) else float(lon_half)
                lon_cov_k = int((-lon_hw_for_cov <= lon_err_k) and (lon_err_k <= lon_hw_for_cov))
                lat_err_k = float(err_lat_np[k])
                lat_hw_for_cov = float(lat_half_xsec) if np.isfinite(lat_half_xsec) else float(lat_half)
                lat_cov_k = int((-lat_hw_for_cov <= lat_err_k) and (lat_err_k <= lat_hw_for_cov))

                if uq_method2 == "aci_ellipse":
                    covered = int(bool(lon_cov_k) and bool(lat_cov_k))
                elif uq_method2 == "marginal_cp":
                    covered = int(bool(lon_cov_k) and bool(lat_cov_k))
                elif uq_method2 == "geo_marginal_cp":
                    covered = int(bool(lon_cov_k) and bool(lat_cov_k))

                # Winkler score: use cross-section widths when available (for rotated ellipses).
                lon_hw_for_wink = float(lon_half_xsec) if np.isfinite(lon_half_xsec) else float(lon_half)
                lon_w_for_wink = float(lon_width_xsec) if np.isfinite(lon_width_xsec) else float(lon_width)
                lat_hw_for_wink = float(lat_half_xsec) if np.isfinite(lat_half_xsec) else float(lat_half)
                lat_w_for_wink = float(lat_width_xsec) if np.isfinite(lat_width_xsec) else float(lat_width)

                lon_wink = lon_w_for_wink
                if lon_err_k < -lon_hw_for_wink:
                    lon_wink = float(lon_w_for_wink + (2.0 / float(aci_alpha)) * ((-lon_hw_for_wink) - lon_err_k))
                elif lon_err_k > lon_hw_for_wink:
                    lon_wink = float(lon_w_for_wink + (2.0 / float(aci_alpha)) * (lon_err_k - lon_hw_for_wink))

                lat_wink = lat_w_for_wink
                if lat_err_k < -lat_hw_for_wink:
                    lat_wink = float(lat_w_for_wink + (2.0 / float(aci_alpha)) * ((-lat_hw_for_wink) - lat_err_k))
                elif lat_err_k > lat_hw_for_wink:
                    lat_wink = float(lat_w_for_wink + (2.0 / float(aci_alpha)) * (lat_err_k - lat_hw_for_wink))

                if uq_method2 == "aci_ellipse":
                    ell = _ellipse_diagnostics(
                        center_xy=np.asarray([pred_np[k, 0], pred_np[k, 1]], dtype=np.float64),
                        sigma_tilde=sigma_np[k],
                        q=q_before,
                    )
                else:
                    ell = {
                        "theta_deg": float("nan"),
                        "a": float("nan"),
                        "b": float("nan"),
                        "v1x": float("nan"),
                        "v1y": float("nan"),
                        "v2x": float("nan"),
                        "v2y": float("nan"),
                        "long_lon_1": float("nan"),
                        "long_lat_1": float("nan"),
                        "long_lon_2": float("nan"),
                        "long_lat_2": float("nan"),
                        "short_lon_1": float("nan"),
                        "short_lat_1": float("nan"),
                        "short_lon_2": float("nan"),
                        "short_lat_2": float("nan"),
                        "sigma11": float(sigma_np[k, 0, 0]),
                        "sigma12": float(sigma_np[k, 0, 1]),
                        "sigma21": float(sigma_np[k, 1, 0]),
                        "sigma22": float(sigma_np[k, 1, 1]),
                        "lam1": float("nan"),
                        "lam2": float("nan"),
                    }

                idx = int(idxs[k].item())
                test_rows.append(
                    {
                        "storm_id": test_ds._storm_id[idx],
                        "init_time": test_ds._init_time[idx],
                        "basin": test_ds._basin[idx],
                        "horizon_hours": int(horizon_hours),
                        "lon_true": float(y_np[k, 0]),
                        "lat_true": float(y_np[k, 1]),
                        "lon_pred": float(pred_np[k, 0]),
                        "lat_pred": float(pred_np[k, 1]),
                        "err_lon": float(err_lon_np[k]),
                        "err_lat": float(err_lat_np[k]),
                        "r": r_k,
                        "q": q_before,
                        "q_lon": (
                            float(q_lon_fixed)
                            if uq_method2 == "marginal_cp"
                            else (
                                float(q_lon_fixed)
                                if uq_method2 == "geo_marginal_cp"
                                else (float(aci_lon.state.q_t) if aci_lon is not None else float("nan"))
                            )
                        ),
                        "q_lat": (
                            float(q_lat_fixed)
                            if uq_method2 == "marginal_cp"
                            else (
                                float(q_lat_fixed)
                                if uq_method2 == "geo_marginal_cp"
                                else (float(aci_lat.state.q_t) if aci_lat is not None else float("nan"))
                            )
                        ),
                        "q_lon_aci": float(aci_lon.state.q_t) if aci_lon is not None else float("nan"),
                        "q_lat_aci": float(aci_lat.state.q_t) if aci_lat is not None else float("nan"),
                        "alpha_t": a_before,
                        "alpha_lon_t": float(alpha_lon_t),
                        "alpha_lat_t": float(alpha_lat_t),
                        "covered": covered,
                        "covered_lon": int(lon_cov_k),
                        "covered_lat": int(lat_cov_k),
                        "lon_half_xsec": float(lon_half_xsec),
                        "lat_half_xsec": float(lat_half_xsec),
                        "lon_width_xsec": float(lon_width_xsec),
                        "lat_width_xsec": float(lat_width_xsec),
                        **ell,
                    }
                )

                covered_list.append(covered)
                r_list.append(r_k)
                q_list.append(q_before)
                alpha_list.append(a_before)

                q_lon_list.append(float(q_lon_before) if uq_method2 == "aci_ellipse" else float(q_lon_fixed))
                q_lat_list.append(float(q_lat_before) if uq_method2 == "aci_ellipse" else float(q_lat_fixed))
                alpha_lon_list.append(float(alpha_lon_t))
                alpha_lat_list.append(float(alpha_lat_t))

                lon_w_list.append(lon_width)
                lat_w_list.append(lat_width)
                lon_w_xsec_list.append(lon_width_xsec)
                lat_w_xsec_list.append(lat_width_xsec)
                lon_cov_list.append(lon_cov_k)
                lat_cov_list.append(lat_cov_k)
                lon_wink_list.append(lon_wink)
                lat_wink_list.append(lat_wink)

                if uq_method2 == "aci_ellipse":
                    if aci_lon is None or aci_lat is None:
                        raise RuntimeError("aci_lon/aci_lat is None but uq_method is aci_ellipse")
                    try:
                        inv_k = np.linalg.inv(sigma_np[k].astype(np.float64, copy=False))
                        inv11 = float(inv_k[0, 0])
                        inv22 = float(inv_k[1, 1])
                    except Exception:
                        inv11 = float("nan")
                        inv22 = float("nan")
                    s_lon = float(abs(float(lon_err_k)) * math.sqrt(inv11)) if (np.isfinite(inv11) and inv11 > 0.0) else float("nan")
                    s_lat = float(abs(float(lat_err_k)) * math.sqrt(inv22)) if (np.isfinite(inv22) and inv22 > 0.0) else float("nan")
                    if np.isfinite(s_lon):
                        aci_lon.update(float(s_lon))
                    if np.isfinite(s_lat):
                        aci_lat.update(float(s_lat))

    print(f"[center-replace] test horizon={int(horizon_hours):03d}h year={int(test_year)} replaced={int(test_rep)}/{int(test_tot)}")

    det_test_csv = det_out_dir / f"det_est_{int(horizon_hours):03d}h_test_all.csv"
    if bool(check_against_det_csv) and det_test_csv.exists():
        d_det = pd.read_csv(det_test_csv)
        if "init_time" in d_det.columns:
            d_det["init_time"] = pd.to_datetime(d_det["init_time"], errors="coerce")
        d_uq = pd.DataFrame(test_rows)
        d_uq["init_time"] = pd.to_datetime(d_uq["init_time"], errors="coerce")

        d_det_fold = d_det[d_det["storm_id"].notna() & d_det["init_time"].notna()].copy()
        d_det_fold["year"] = pd.to_datetime(d_det_fold["init_time"]).dt.year
        d_det_fold = d_det_fold[d_det_fold["year"] == int(test_year)].copy()

        merged = d_uq.merge(
            d_det_fold[["storm_id", "init_time", "lon_pred", "lat_pred"]],
            on=["storm_id", "init_time"],
            how="left",
            suffixes=("_uq", "_det"),
        )
        if merged["lon_pred_det"].notna().any():
            lon_diff = _wrap_lon_diff_deg_np(merged["lon_pred_uq"].to_numpy(), merged["lon_pred_det"].to_numpy())
            lat_diff = merged["lat_pred_uq"].to_numpy(dtype=np.float64) - merged["lat_pred_det"].to_numpy(dtype=np.float64)
            lon_mae = float(np.nanmean(np.abs(lon_diff)))
            lat_mae = float(np.nanmean(np.abs(lat_diff)))
            print(
                f"[sanity-check] horizon={int(horizon_hours):03d}h year={int(test_year)} "
                f"MAE(lon_pred_uq-lon_pred_det)={lon_mae:.6g} deg  MAE(lat_pred_uq-lat_pred_det)={lat_mae:.6g} deg"
            )

    fold_dir.mkdir(parents=True, exist_ok=True)

    out_csv = fold_dir / "uq_test_all.csv"
    pd.DataFrame(test_rows).to_csv(out_csv, index=False, encoding="utf-8")

    out_ckpt: Optional[Path] = None
    if geo_head is not None:
        out_ckpt = fold_dir / "geo_head.pdparams"
        paddle.save(
            {
                "geo_head_state": geo_head.state_dict(),
                "d_model": int(est.d_model),
                "feature_cols": feature_cols,
                "seq_len": int(seq_len),
                "horizon_hours": int(horizon_hours),
                "best_val_geo": float(geo_metrics.get("best_val_geo", float("nan"))),
                "aci_alpha": float(aci_alpha),
                "aci_eta": float(aci_eta),
                "aci_eta_effective": float(eta_effective),
                "aci_eta_by_h": {str(int(k)): float(v) for k, v in sorted(eta_by_h.items())},
                "aci_window": int(aci_window),
                "uq_method": str(uq_method2),
                "geo_lr": float(geo_lr),
                "geo_epochs": int(geo_epochs),
                "det_checkpoint": str(ckpt_path),
                "final_q": float(max(float(aci_lon.state.q_t), float(aci_lat.state.q_t)))
                if (aci_lon is not None and aci_lat is not None)
                else float("nan"),
                "final_alpha_t": float(0.5 * (float(aci_lon.state.alpha_t) + float(aci_lat.state.alpha_t)))
                if (aci_lon is not None and aci_lat is not None)
                else float("nan"),
                "calib_scores_n": int(len(calib_scores)),
                "q_lon_fixed": float(q_lon_fixed),
                "q_lat_fixed": float(q_lat_fixed),
                "final_q_lon": float(aci_lon.state.q_t) if aci_lon is not None else float("nan"),
                "final_q_lat": float(aci_lat.state.q_t) if aci_lat is not None else float("nan"),
                "final_alpha_lon_t": float(aci_lon.state.alpha_t) if aci_lon is not None else float("nan"),
                "final_alpha_lat_t": float(aci_lat.state.alpha_t) if aci_lat is not None else float("nan"),
                "calib_abs_lon_n": int(len(calib_abs_lon)),
                "calib_abs_lat_n": int(len(calib_abs_lat)),
                "reused_geo_head_ckpt": (str(reused_geo_head_ckpt) if reused_geo_head_ckpt is not None else ""),
            },
            str(out_ckpt),
        )

    coverage = float(np.mean(covered_list)) if covered_list else float("nan")
    lon_coverage = float(np.mean(lon_cov_list)) if lon_cov_list else float("nan")
    lat_coverage = float(np.mean(lat_cov_list)) if lat_cov_list else float("nan")
    lon_width_mean = float(np.mean(lon_w_list)) if lon_w_list else float("nan")
    lat_width_mean = float(np.mean(lat_w_list)) if lat_w_list else float("nan")

    lon_w_xsec_arr = np.asarray(lon_w_xsec_list, dtype=np.float64)
    lat_w_xsec_arr = np.asarray(lat_w_xsec_list, dtype=np.float64)
    lon_width_xsec_mean = float(np.nanmean(lon_w_xsec_arr)) if lon_w_xsec_arr.size else float("nan")
    lat_width_xsec_mean = float(np.nanmean(lat_w_xsec_arr)) if lat_w_xsec_arr.size else float("nan")
    lon_winkler_mean = float(np.mean(lon_wink_list)) if lon_wink_list else float("nan")
    lat_winkler_mean = float(np.mean(lat_wink_list)) if lat_wink_list else float("nan")
    nominal = float(1.0 - float(aci_alpha))
    lon_cs_abs = float(abs(lon_coverage - nominal)) if np.isfinite(lon_coverage) else float("nan")
    lat_cs_abs = float(abs(lat_coverage - nominal)) if np.isfinite(lat_coverage) else float("nan")
    out_json = fold_dir / "uq_metrics.json"

    q_arr = np.asarray(q_list, dtype=np.float64)
    a_arr = np.asarray(alpha_list, dtype=np.float64)
    q_mean = float(np.nanmean(q_arr)) if q_arr.size else float("nan")
    alpha_t_mean = float(np.nanmean(a_arr)) if a_arr.size else float("nan")

    q_lon_arr = np.asarray(q_lon_list, dtype=np.float64)
    q_lat_arr = np.asarray(q_lat_list, dtype=np.float64)
    alpha_lon_arr = np.asarray(alpha_lon_list, dtype=np.float64)
    alpha_lat_arr = np.asarray(alpha_lat_list, dtype=np.float64)
    q_lon_mean = float(np.nanmean(q_lon_arr)) if q_lon_arr.size else float("nan")
    q_lat_mean = float(np.nanmean(q_lat_arr)) if q_lat_arr.size else float("nan")
    alpha_lon_t_mean = float(np.nanmean(alpha_lon_arr)) if alpha_lon_arr.size else float("nan")
    alpha_lat_t_mean = float(np.nanmean(alpha_lat_arr)) if alpha_lat_arr.size else float("nan")

    metrics = {
        "status": "ok",
        "det_checkpoint": str(ckpt_path),
        "uq_test_csv": str(out_csv),
        "geo_head_ckpt": (str(out_ckpt) if out_ckpt is not None else ""),
        "uq_method": str(uq_method2),
        "coverage": float(coverage),
        "lon_coverage": float(lon_coverage),
        "lat_coverage": float(lat_coverage),
        "n_test": int(len(covered_list)),
        "r_mean": float(np.mean(r_list)) if r_list else float("nan"),
        "q_mean": float(q_mean),
        "alpha_t_mean": float(alpha_t_mean),
        "q_lon_mean": float(q_lon_mean),
        "q_lat_mean": float(q_lat_mean),
        "alpha_lon_t_mean": float(alpha_lon_t_mean),
        "alpha_lat_t_mean": float(alpha_lat_t_mean),
        "lon_width_mean": float(lon_width_mean),
        "lat_width_mean": float(lat_width_mean),
        "lon_width_xsec_mean": float(lon_width_xsec_mean),
        "lat_width_xsec_mean": float(lat_width_xsec_mean),
        "lon_cs_abs": float(lon_cs_abs),
        "lat_cs_abs": float(lat_cs_abs),
        "lon_winkler_mean": float(lon_winkler_mean),
        "lat_winkler_mean": float(lat_winkler_mean),
        **geo_metrics,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_csv", type=str, default=str(Path("data") / "data_processed.csv"))
    p.add_argument("--det_out_dir", type=str, default=str(Path("models_results") / "deterministic_estimator"))
    p.add_argument(
        "--det_out_dir_by_h",
        type=str,
        default="",
        help=(
            "Optional per-horizon deterministic checkpoint directory mapping. "
            "Format: '6=path;12=path;24=path'. If provided, overrides --det_out_dir for those horizons."
        ),
    )
    p.add_argument("--out_dir", type=str, default=str(Path("models_results") / "uq_from_det"))

    p.add_argument(
        "--reuse_geo_from_out_dir",
        type=str,
        default="",
        help=(
            "Optional: reuse an existing GeometryHead checkpoint (geo_head.pdparams) from another UQ output directory. "
            "If set, this fold will load <reuse_geo_from_out_dir>/uq_from_det_{h}h/test{test}_val{val}_calib{calib}/geo_head.pdparams "
            "and skip GeometryHead training, so only ACI (q) changes across runs."
        ),
    )
    p.add_argument("--basins", type=str, default="EP,CP")
    p.add_argument("--min_year", type=int, default=2014)
    p.add_argument("--max_year", type=int, default=2023)
    p.add_argument("--horizons", type=str, default="6,12,24")

    p.add_argument(
        "--seq_len",
        type=int,
        default=None,
        help=(
            "Sequence length for building input sequences. If omitted, the script auto-uses seq_len stored in each "
            "deterministic checkpoint (recommended, supports mixed seq_len across horizons)."
        ),
    )

    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--geo_lr", type=float, default=2e-3)
    p.add_argument("--geo_epochs", type=int, default=20)

    p.add_argument(
        "--uq_method",
        type=str,
        default="aci_ellipse",
        help=(
            "UQ method. 'aci_ellipse' (default) uses ellipse with two independent 1D ACI scalers (lon/lat). "
            "'marginal_cp' uses fixed 1D split conformal per lon/lat. "
            "'geo_marginal_cp' uses GeometryHead to standardize errors and then applies fixed split conformal on the "
            "standardized lon/lat scores (no online ACI)."
        ),
    )

    p.add_argument(
        "--no_geo_head",
        action="store_true",
        help="Disable GeometryHead (ablation). When set, sigma_tilde is identity and only marginal CP / ACI without geometry is used.",
    )

    p.add_argument("--aci_alpha", type=float, default=0.1)
    p.add_argument("--aci_eta", type=float, default=0.01)
    p.add_argument(
        "--aci_eta_by_h",
        type=str,
        default="",
        help="Optional mapping like '6=0.04;12=0.06;24=0.09'. If provided, overrides --aci_eta for matching horizons.",
    )
    p.add_argument("--aci_window", type=int, default=2048)
    p.add_argument(
        "--aci_alpha_clip_delta",
        type=float,
        default=None,
        help=(
            "Optional: clamp ACI dynamic alpha_t to [aci_alpha - delta, aci_alpha + delta]. "
            "Example: aci_alpha=0.7 and delta=0.1 => alpha_t in [0.6, 0.8]."
        ),
    )
    p.add_argument(
        "--aci_alpha_min",
        type=float,
        default=None,
        help="Optional: explicit lower bound for ACI dynamic alpha_t (overrides clip_delta lower bound).",
    )
    p.add_argument(
        "--aci_alpha_max",
        type=float,
        default=None,
        help="Optional: explicit upper bound for ACI dynamic alpha_t (overrides clip_delta upper bound).",
    )

    p.add_argument("--check_against_det_csv", action="store_true")

    p.add_argument("--device", type=str, default="gpu" if paddle.device.is_compiled_with_cuda() else "cpu")

    args = p.parse_args()

    aci_alpha_min: Optional[float] = None
    aci_alpha_max: Optional[float] = None
    delta_raw = getattr(args, "aci_alpha_clip_delta", None)
    if delta_raw is not None:
        d = float(delta_raw)
        if d <= 0.0:
            raise ValueError("--aci_alpha_clip_delta must be > 0")
        a0 = float(args.aci_alpha)
        aci_alpha_min = float(a0 - d)
        aci_alpha_max = float(a0 + d)

    if getattr(args, "aci_alpha_min", None) is not None:
        aci_alpha_min = float(args.aci_alpha_min)
    if getattr(args, "aci_alpha_max", None) is not None:
        aci_alpha_max = float(args.aci_alpha_max)

    # Robust device fallback: avoid paddle.load failing on CUDA tensors when CUDA is unavailable.
    dev_req = str(getattr(args, "device", "cpu") or "cpu").strip().lower()
    if dev_req.startswith("cuda"):
        dev_req = dev_req.replace("cuda", "gpu", 1)
        args.device = dev_req
    if dev_req.startswith("gpu") and not paddle.device.is_compiled_with_cuda():
        print(
            "[uncertainty_from_det_loyo] GPU requested but Paddle GPU support is unavailable; falling back to cpu"
        )
        args.device = "cpu"

    data_csv = Path(args.data_csv)
    det_out_dir = Path(args.det_out_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reuse_geo_from_out_dir: Optional[Path] = None
    reuse_raw = str(getattr(args, "reuse_geo_from_out_dir", "") or "").strip()
    if reuse_raw:
        reuse_geo_from_out_dir = Path(reuse_raw)

    det_out_dir_by_h: Dict[int, Path] = {}
    mapping_raw = str(getattr(args, "det_out_dir_by_h", "") or "").strip()
    if mapping_raw:
        # Example: "6=...;12=...;24=..."
        for part in mapping_raw.split(";"):
            part2 = str(part).strip()
            if not part2:
                continue
            if "=" not in part2:
                raise ValueError("--det_out_dir_by_h entries must be in 'h=path' format")
            k_str, v_str = part2.split("=", 1)
            h_k = int(str(k_str).strip())
            v_path = Path(str(v_str).strip())
            det_out_dir_by_h[h_k] = v_path

    df = pd.read_csv(data_csv)
    basins = [b.strip() for b in str(args.basins).split(",") if b.strip()]
    df_src = filter_year_basin(df, basins=basins, min_year=int(args.min_year), max_year=int(args.max_year))

    custom_exclude = ["IR00_v21", "PSLV_v19", "PSLV_v20", "PSLV_v21"]
    feature_cols = select_features(
        df_src,
        exclude_identifiers=True,
        exclude_truth=True,
        exclude_derived=True,
        exclude_targets=False,
        custom_exclude=custom_exclude,
        only_numeric=True,
    )
    feature_cols = [c for c in feature_cols if c in df_src.columns and df_src[c].notna().any()]

    all_years = sorted(df_src["year"].unique().tolist())
    horizons = [int(x.strip()) for x in str(args.horizons).split(",") if x.strip()]

    results: Dict[str, object] = {
        "basins": basins,
        "min_year": int(args.min_year),
        "max_year": int(args.max_year),
        "years": all_years,
        "horizons": horizons,
        "aci": {
            "alpha": float(args.aci_alpha),
            "eta": float(args.aci_eta),
            "eta_by_h": _parse_eta_by_h(args.aci_eta_by_h),
            "window": int(args.aci_window),
        },
        "geo": {"lr": float(args.geo_lr), "epochs": int(args.geo_epochs)},
        "folds": {},
    }

    aci_eta_by_h = _parse_eta_by_h(args.aci_eta_by_h)

    for h in horizons:
        results["folds"][str(h)] = {}
        for test_year in all_years:
            train_years, val_year, calib_year, test_year2 = loyo_year_splits(all_years, int(test_year))
            det_out_dir_h = det_out_dir_by_h.get(int(h), det_out_dir)
            fold_metrics = run_one_fold_one_horizon(
                det_out_dir=det_out_dir_h,
                uq_out_dir=out_dir,
                reuse_geo_from_out_dir=reuse_geo_from_out_dir,
                df_src=df_src,
                feature_cols=feature_cols,
                horizon_hours=int(h),
                test_year=int(test_year2),
                train_years=train_years,
                val_year=int(val_year),
                calib_year=int(calib_year),
                seq_len=(int(args.seq_len) if args.seq_len is not None else None),
                device=str(args.device),
                batch_size=int(args.batch_size),
                geo_lr=float(args.geo_lr),
                geo_epochs=int(args.geo_epochs),
                aci_alpha=float(args.aci_alpha),
                aci_eta=float(args.aci_eta),
                aci_eta_by_h=aci_eta_by_h,
                aci_window=int(args.aci_window),
                uq_method=str(args.uq_method),
                aci_alpha_min=aci_alpha_min,
                aci_alpha_max=aci_alpha_max,
                no_geo_head=bool(getattr(args, "no_geo_head", False)),
                check_against_det_csv=bool(args.check_against_det_csv),
            )
            results["folds"][str(h)][str(test_year2)] = {
                "train_years": train_years,
                "val_year": int(val_year),
                "calib_year": int(calib_year),
                "test_year": int(test_year2),
                **fold_metrics,
            }

    with open(out_dir / "uq_from_det_loyo_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"saved: {out_dir / 'uq_from_det_loyo_results.json'}")


if __name__ == "__main__":
    main()
