from __future__ import annotations
 
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
 
import numpy as np
import pandas as pd
import paddle
from paddle import nn
from paddle.io import DataLoader, Dataset
 
from data.feature_engineering import select_features
from features.scaling import FeatureScaler
from models.paddle_version.uncertainty_modules import (
    ConformalScalerACI,
    DeterministicBackbone,
    GeometryHeadMulti,
    anisotropic_residual_multi,
    geo_nll_loss_multi,
    path_mse_loss,
)
 
 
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
 
 
def filter_source_target_domains(
    df: pd.DataFrame,
    *,
    source_basins: List[str],
    target_basins: List[str],
    min_year: int,
    max_year: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = _ensure_year_column(df)
    d = d[(d["year"] >= min_year) & (d["year"] <= max_year)].copy()
 
    src = d[d["basin"].isin(source_basins)].copy()
    tgt = d[d["basin"].isin(target_basins)].copy()
    return src.reset_index(drop=True), tgt.reset_index(drop=True)
 
 
def loyo_year_splits(all_years: List[int], test_year: int) -> Tuple[List[int], int, int, int]:
    years = sorted([int(y) for y in all_years])
    if test_year not in years:
        raise ValueError(f"test_year {test_year} not in all_years")
    if len(years) < 4:
        raise ValueError("Need at least 4 years for train/val/calib/test split")
 
    i = years.index(int(test_year))
    calib_year = years[(i - 1) % len(years)]
    val_year = years[(i - 2) % len(years)]
    train_years = [y for y in years if y not in {int(test_year), calib_year, val_year}]
    return train_years, val_year, calib_year, int(test_year)
 
 
class TrackDatasetMultiTruth(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        feature_cols: List[str],
        horizon_hours: List[int],
        seq_len: int = 1,
        scaler: Optional[FeatureScaler] = None,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if len(horizon_hours) < 1:
            raise ValueError("horizon_hours must be non-empty")
 
        self.feature_cols = list(feature_cols)
        self.horizon_hours = [int(h) for h in horizon_hours]
        self.seq_len = int(seq_len)
        self.scaler = scaler
 
        lon_cols = [f"lon_truth_{h:03d}h" for h in self.horizon_hours]
        lat_cols = [f"lat_truth_{h:03d}h" for h in self.horizon_hours]
        required = {"storm_id", "init_time"} | set(self.feature_cols) | set(lon_cols) | set(lat_cols)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
 
        d = df.copy()
        d["init_time"] = pd.to_datetime(d["init_time"], errors="coerce")
        d = d.dropna(subset=["init_time"]).copy()
        d = d.sort_values(["storm_id", "init_time"]).reset_index(drop=True)
 
        self._x: List[np.ndarray] = []
        self._y: List[np.ndarray] = []
 
        for _, g in d.groupby("storm_id", sort=False):
            g = g.reset_index(drop=True)
            n = len(g)
            if n < self.seq_len:
                continue
 
            feat = g[self.feature_cols].to_numpy(dtype=np.float32)
            truth = g[lon_cols + lat_cols].to_numpy(dtype=np.float32)
 
            for i in range(self.seq_len - 1, n):
                row = truth[i]
                if np.isnan(row).any():
                    continue
 
                x_seq = feat[i - self.seq_len + 1 : i + 1]
                lon = row[: len(self.horizon_hours)]
                lat = row[len(self.horizon_hours) :]
                y = np.stack([lon, lat], axis=-1)
 
                self._x.append(x_seq)
                self._y.append(y)
 
        if len(self._x) == 0:
            raise ValueError("No samples constructed. Check truth columns and seq_len.")
 
    def __len__(self) -> int:
        return len(self._x)
 
    def __getitem__(self, idx: int) -> Tuple[paddle.Tensor, paddle.Tensor]:
        x = self._x[idx]
        if self.scaler is not None:
            x = self.scaler.transform(x)
        y = self._y[idx]
        return paddle.to_tensor(x), paddle.to_tensor(y)
 
 
def fit_feature_scaler(ds: TrackDatasetMultiTruth) -> FeatureScaler:
    x_all = np.concatenate(ds._x, axis=0)
    return FeatureScaler.fit(x_all)
 
 
def _iter_scores_in_time_order(r: np.ndarray) -> List[np.ndarray]:
    if r.ndim != 2:
        raise ValueError("r must be (N, H)")
    return [r[i] for i in range(r.shape[0])]
 
 
def train_one_fold(
    *,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    horizon_hours: List[int],
    seq_len: int,
    batch_size: int,
    lr: float,
    epochs: int,
    d_model: int,
    nhead: int,
    num_layers: int,
    dim_feedforward: int,
    dropout: float,
    lambda_geo: float,
    alpha: float,
    eta: float,
    aci_window: int,
    device: str,
    out_dir: Path,
    fold_name: str,
) -> Dict[str, object]:
    if str(device).startswith("cuda"):
        device = str(device).replace("cuda", "gpu", 1)
    paddle.set_device(str(device))
    tmp_train = TrackDatasetMultiTruth(
        train_df,
        feature_cols=feature_cols,
        horizon_hours=horizon_hours,
        seq_len=seq_len,
        scaler=None,
    )
    scaler = fit_feature_scaler(tmp_train)
 
    train_ds = TrackDatasetMultiTruth(
        train_df,
        feature_cols=feature_cols,
        horizon_hours=horizon_hours,
        seq_len=seq_len,
        scaler=scaler,
    )
    val_ds = TrackDatasetMultiTruth(
        val_df,
        feature_cols=feature_cols,
        horizon_hours=horizon_hours,
        seq_len=seq_len,
        scaler=scaler,
    )
    calib_ds = TrackDatasetMultiTruth(
        calib_df,
        feature_cols=feature_cols,
        horizon_hours=horizon_hours,
        seq_len=seq_len,
        scaler=scaler,
    )
    test_ds = TrackDatasetMultiTruth(
        test_df,
        feature_cols=feature_cols,
        horizon_hours=horizon_hours,
        seq_len=seq_len,
        scaler=scaler,
    )
 
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    calib_loader = DataLoader(calib_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)
 
    horizon_steps = len(horizon_hours)
 
    backbone = DeterministicBackbone(
        n_features=len(feature_cols),
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        horizon_steps=horizon_steps,
    )
    geo_head = GeometryHeadMulti(d_model=backbone.d_model, horizon_steps=horizon_steps)
 
    opt = paddle.optimizer.AdamW(learning_rate=lr, parameters=list(backbone.parameters()) + list(geo_head.parameters()), grad_clip=nn.ClipGradByGlobalNorm(1.0))
 
    best_val = float("inf")
    best_state = None
 
    for epoch in range(1, epochs + 1):
        backbone.train()
        geo_head.train()
        tr_losses = []
 
        for x, y in train_loader:
            opt.clear_grad()
            y_pred, h_last = backbone(x)
            sigma_tilde = geo_head(h_last)
            residual = y - y_pred
 
            l_path = path_mse_loss(y, y_pred)
            l_geo = geo_nll_loss_multi(residual, sigma_tilde)
            loss = l_path + float(lambda_geo) * l_geo
 
            loss.backward()
            opt.step()
 
            tr_losses.append(float(loss.item()))
 
        tr = float(np.mean(tr_losses)) if tr_losses else float("nan")
 
        backbone.eval()
        geo_head.eval()
        va_losses = []
        with paddle.no_grad():
            for x, y in val_loader:
                y_pred, h_last = backbone(x)
                sigma_tilde = geo_head(h_last)
                residual = y - y_pred
 
                l_path = path_mse_loss(y, y_pred)
                l_geo = geo_nll_loss_multi(residual, sigma_tilde)
                loss = l_path + float(lambda_geo) * l_geo
                va_losses.append(float(loss.item()))
 
        va = float(np.mean(va_losses)) if va_losses else float("nan")
        print(f"[{fold_name}] epoch={epoch} train_loss={tr:.6f} val_loss={va:.6f}")
 
        if va < best_val:
            best_val = va
            best_state = {
                "backbone": {k: v.detach().clone() for k, v in backbone.state_dict().items()},
                "geo_head": {k: v.detach().clone() for k, v in geo_head.state_dict().items()},
            }
 
    if best_state is not None:
        backbone.set_state_dict(best_state["backbone"])
        geo_head.set_state_dict(best_state["geo_head"])
 
    backbone.eval()
    geo_head.eval()

    eta_by_hour = {6: 0.04, 12: 0.06, 24: 0.09}
    eta_used = [float(eta_by_hour.get(int(hh), float(eta))) for hh in horizon_hours]
    aci_scalers = [
        ConformalScalerACI(alpha=alpha, eta=float(eh), window=aci_window, initial_q=1.0) for eh in eta_used
    ]
 
    with paddle.no_grad():
        for x, y in calib_loader:
            y_pred, h_last = backbone(x)
            sigma_tilde = geo_head(h_last)
            residual = y - y_pred
            r = anisotropic_residual_multi(residual, sigma_tilde).detach().cpu().numpy()
            for r_i in _iter_scores_in_time_order(r):
                r_i = np.asarray(r_i, dtype=np.float64).reshape(horizon_steps)
                for h_idx in range(horizon_steps):
                    aci_scalers[h_idx].update(float(r_i[h_idx]))

    q_h = [float(s.state.q_t) for s in aci_scalers]
    alpha_h = [float(s.state.alpha_t) for s in aci_scalers]
 
    test_losses = []
    with paddle.no_grad():
        for x, y in test_loader:
            y_pred, h_last = backbone(x)
            sigma_tilde = geo_head(h_last)
            residual = y - y_pred
            l_path = path_mse_loss(y, y_pred)
            l_geo = geo_nll_loss_multi(residual, sigma_tilde)
            loss = l_path + float(lambda_geo) * l_geo
            test_losses.append(float(loss.item()))
    test_loss = float(np.mean(test_losses)) if test_losses else float("nan")
 
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{fold_name}.pdparams"
    paddle.save(
        {
            "backbone_state": backbone.state_dict(),
            "geo_head_state": geo_head.state_dict(),
            "feature_cols": feature_cols,
            "scaler": asdict(scaler),
            "seq_len": seq_len,
            "horizon_hours": horizon_hours,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "lambda_geo": lambda_geo,
            "aci_alpha": alpha,
            "aci_eta": eta,
            "aci_eta_by_h": {str(int(hh)): float(eh) for hh, eh in zip(horizon_hours, eta_used)},
            "aci_window": aci_window,
            "q_h": q_h,
            "alpha_h": alpha_h,
            "best_val_loss": best_val,
            "test_loss": test_loss,
        },
        str(ckpt_path),
    )
 
    with open(out_dir / f"{fold_name}_q_alpha.json", "w", encoding="utf-8") as f:
        json.dump({"horizon_hours": horizon_hours, "q_h": q_h, "alpha_h": alpha_h}, f, ensure_ascii=False, indent=2)
 
    return {
        "ckpt_path": str(ckpt_path),
        "best_val_loss": float(best_val),
        "test_loss": float(test_loss),
        "q_h": q_h,
        "alpha_h": alpha_h,
    }
 
 
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_csv", type=str, default=str(Path("data") / "data_processed.csv"))
    p.add_argument("--out_dir", type=str, default=str(Path("models_results") / "uncertainty"))
    p.add_argument("--source_basins", type=str, default="EP,CP")
    p.add_argument("--target_basins", type=str, default="AL")
    p.add_argument("--min_year", type=int, default=2014)
    p.add_argument("--max_year", type=int, default=2023)
    p.add_argument("--horizons", type=str, default="6,12,18,24")
    p.add_argument("--seq_len", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--dim_feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lambda_geo", type=float, default=1.0)
    p.add_argument("--aci_alpha", type=float, default=0.1)
    p.add_argument("--aci_eta", type=float, default=0.01)
    p.add_argument("--aci_window", type=int, default=2048)
    p.add_argument("--device", type=str, default="gpu" if paddle.device.is_compiled_with_cuda() else "cpu")
 
    args = p.parse_args()
 
    data_csv = Path(args.data_csv)
    out_dir = Path(args.out_dir)
 
    df = pd.read_csv(data_csv)
 
    source_basins = [b.strip() for b in args.source_basins.split(",") if b.strip()]
    target_basins = [b.strip() for b in args.target_basins.split(",") if b.strip()]
 
    df_src, df_al = filter_source_target_domains(
        df,
        source_basins=source_basins,
        target_basins=target_basins,
        min_year=int(args.min_year),
        max_year=int(args.max_year),
    )
 
    horizon_hours = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
 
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
    if len(all_years) < 4:
        raise ValueError("Not enough years after filtering")
 
    results: Dict[str, object] = {
        "source_basins": source_basins,
        "target_basins": target_basins,
        "years": all_years,
        "horizon_hours": horizon_hours,
        "seq_len": int(args.seq_len),
        "feature_cols": feature_cols,
        "folds": {},
    }
 
    for test_year in all_years:
        train_years, val_year, calib_year, test_year2 = loyo_year_splits(all_years, int(test_year))
        train_df = df_src[df_src["year"].isin(train_years)].copy()
        val_df = df_src[df_src["year"] == val_year].copy()
        calib_df = df_src[df_src["year"] == calib_year].copy()
        test_df = df_src[df_src["year"] == test_year2].copy()
 
        fold_name = f"uncertainty_loyo_test{test_year2}_val{val_year}_calib{calib_year}"
 
        fold_out = train_one_fold(
            train_df=train_df,
            val_df=val_df,
            calib_df=calib_df,
            test_df=test_df,
            feature_cols=feature_cols,
            horizon_hours=horizon_hours,
            seq_len=int(args.seq_len),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            epochs=int(args.epochs),
            d_model=int(args.d_model),
            nhead=int(args.nhead),
            num_layers=int(args.num_layers),
            dim_feedforward=int(args.dim_feedforward),
            dropout=float(args.dropout),
            lambda_geo=float(args.lambda_geo),
            alpha=float(args.aci_alpha),
            eta=float(args.aci_eta),
            aci_window=int(args.aci_window),
            device=str(args.device),
            out_dir=out_dir,
            fold_name=fold_name,
        )
 
        results["folds"][str(test_year2)] = {
            "train_years": train_years,
            "val_year": val_year,
            "calib_year": calib_year,
            "test_year": test_year2,
            **fold_out,
        }
 
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "uncertainty_loyo_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
 
    print(f"saved: {out_dir / 'uncertainty_loyo_results.json'}")
    print(f"AL reserved rows: {len(df_al)}")
 
 
if __name__ == "__main__":
    main()
