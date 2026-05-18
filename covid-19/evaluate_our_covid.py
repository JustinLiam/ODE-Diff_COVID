"""
Offline evaluation for our_covid trajectory samples (ground truth used only in this script).

Single counterfactual (existing):
  python evaluate_our_covid.py --samples OUTPUT/run/ddpm_fake_name_8_0_0.npy --data_dir Data/datasets/our_covid_split/val

Dual potential-outcome:
  python evaluate_our_covid.py --samples_y0 RUN/y0.npy --samples_y1 RUN/y1.npy --data_dir Data/datasets/our_covid_split/val
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

NORM_DENOM_EPS = 1e-8
ITE_METADATA_RTOL = 1e-5
ITE_METADATA_ATOL = 1e-5

try:
    from scipy.stats import wasserstein_distance

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

    def wasserstein_distance(u, v):  # type: ignore
        raise RuntimeError("scipy required for wasserstein_distance")


def _pearson_numpy(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2:
        return float("nan")
    c = np.corrcoef(x, y)[0, 1]
    return float(c)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _resolve_data_dir(p: str) -> Path:
    path = Path(p)
    if path.is_dir():
        return path.resolve()
    root = _repo_root()
    cand = root / p
    if cand.is_dir():
        return cand.resolve()
    return path.resolve()


def resolve_existing_file(
    data_dir: Path,
    candidates: Sequence[str],
    description: str,
) -> Path:
    """First existing ``data_dir / name`` among ``candidates``; used for dual bundle vs split filenames."""
    tried = []
    for name in candidates:
        p = (data_dir / name).resolve()
        tried.append(str(p))
        if p.is_file():
            return p
    nl = "\n  "
    raise FileNotFoundError(
        f"{description}: none of these files exist:{nl}" + nl.join(tried)
    )


def resolve_optional_existing_file(
    data_dir: Path,
    candidates: Sequence[str],
    description: str,
) -> Path | None:
    """Same as ``resolve_existing_file`` but returns ``None`` if no candidate exists (optional inputs)."""
    try:
        return resolve_existing_file(data_dir, candidates, description)
    except FileNotFoundError:
        return None


def _path_display_under_data_dir(path: Path, data_dir: Path) -> str:
    """Relative path under data_dir when possible, else resolved absolute."""
    try:
        return str(path.resolve().relative_to(data_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def _load_scaler_stats(data_dir: Path) -> tuple[dict, Path]:
    """Prefer ``data_dir/scaler_stats.json``; for split leaf dirs (``.../train|val|test``) fallback to parent."""
    primary = data_dir / "scaler_stats.json"
    if primary.is_file():
        path = primary
    else:
        parent = data_dir.parent / "scaler_stats.json"
        if parent.is_file():
            path = parent
        else:
            raise FileNotFoundError(
                "Missing scaler_stats.json: checked "
                f"{primary.resolve()} and {parent.resolve()}"
            )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f), path


def _inverse_minmax_to_raw(y_norm: np.ndarray, train_min: float, train_max: float) -> np.ndarray:
    """Invert the same min–max map used in simulate_daily_data_train (clip on forward only)."""
    denom = train_max - train_min + NORM_DENOM_EPS
    y_clipped = np.clip(np.asarray(y_norm, dtype=np.float64), 0.0, 1.0)
    return y_clipped * denom + train_min


def _load_value_csv_column(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    cols = list(df.columns)
    if cols == ["value"]:
        return df["value"].to_numpy(dtype=np.float64)
    # tolerate unnamed single column
    if len(cols) == 1:
        return df.iloc[:, 0].to_numpy(dtype=np.float64)
    raise ValueError(f"{path}: expected single 'value' column, got columns {cols}")


def _reshape_trajectories(flat: np.ndarray, N: int, H: int) -> np.ndarray:
    if flat.size != N * H:
        raise ValueError(f"Total length {flat.size} != N*H = {N * H}")
    return flat.reshape(N, H, 1)


def _load_norm_samples_to_raw_mean(
    samples_path: Path,
    N_meta: int,
    horizon: int,
    R: int,
    train_min: float,
    train_max: float,
) -> tuple[np.ndarray, bool, np.ndarray | None]:
    """
    Load generated .npy in [0,1] scale, inverse-normalize to raw.
    Returns (pred_mean [N,H,1], reshaped_repeat, pred_raw_stacked or None).

    pred_raw_stacked is [R,N,H,1] when R>1 and input was stacked; else None.
    """
    preds = np.load(samples_path)

    reshaped_repeat = False
    if preds.ndim != 3 or preds.shape[-1] != 1:
        raise ValueError(f"Expected samples shaped [..., H, 1], got {preds.shape}")

    if R < 1:
        raise ValueError("--num_sample_repeats must be >= 1")

    if preds.shape[0] == N_meta and preds.shape[1] == horizon:
        preds_work = preds.astype(np.float64)
        pred_raw = _inverse_minmax_to_raw(preds_work, train_min, train_max)
        return pred_raw, reshaped_repeat, None

    if R > 1 and preds.shape[0] == R * N_meta and preds.shape[1] == horizon:
        preds_work = preds.reshape(R, N_meta, horizon, 1).astype(np.float64)
        reshaped_repeat = True
        pred_raw = _inverse_minmax_to_raw(preds_work, train_min, train_max)
        pred_mean = pred_raw.mean(axis=0)
        return pred_mean, reshaped_repeat, pred_raw

    raise ValueError(
        f"Sample shape {preds.shape} incompatible with N={N_meta}, H={horizon}, R={R}: "
        f"expect ({N_meta}, {horizon}, 1) or ({R * N_meta}, {horizon}, 1)."
    )


class _NpEncoder(json.JSONEncoder):
    def default(self, obj):  # noqa: ANN001
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _run_single_counterfactual(args: argparse.Namespace) -> None:
    samples_path = Path(os.path.abspath(args.samples))
    if not samples_path.is_file():
        raise FileNotFoundError(f"--samples not found: {samples_path}")

    data_dir = _resolve_data_dir(args.data_dir)
    horizon = int(args.horizon)
    R = int(args.num_sample_repeats)

    meta_path = data_dir / "metadata.csv"
    true_cf_raw_path = data_dir / "true_y_counterfactual_raw.csv"
    factual_raw_path = resolve_existing_file(
        data_dir,
        ("train_y_factual_raw.csv", "y_factual_raw.csv"),
        "Factual raw trajectory CSV",
    )
    factual_norm_path = resolve_optional_existing_file(
        data_dir,
        ("train_y_factual_norm.csv", "y_factual_norm.csv"),
        "Factual normalized trajectory CSV",
    )

    scaler, scaler_path = _load_scaler_stats(data_dir)
    train_min = float(scaler["train_min"])
    train_max = float(scaler["train_max"])

    print(
        "[evaluate_our_covid] factual raw file : "
        f"{_path_display_under_data_dir(factual_raw_path, data_dir)} ({factual_raw_path.resolve()})"
    )
    if factual_norm_path is not None:
        print(
            "[evaluate_our_covid] factual norm file: "
            f"{_path_display_under_data_dir(factual_norm_path, data_dir)} ({factual_norm_path.resolve()})"
        )
    print(f"[evaluate_our_covid] scaler_stats      : {scaler_path.resolve()}")

    meta = pd.read_csv(meta_path)
    N_meta = len(meta)

    cols_need = [
        "a_factual",
        "y_factual_terminal",
        "y_counterfactual_terminal",
        "ite_terminal",
    ]
    missing = [c for c in cols_need if c not in meta.columns]
    if missing:
        raise ValueError(f"metadata.csv missing columns {missing}")

    a_f = meta["a_factual"].to_numpy()
    if not np.isin(a_f, (0, 1)).all():
        raise ValueError("metadata a_factual must be 0/1 for ite_terminal convention check")

    y_f = meta["y_factual_terminal"].to_numpy(dtype=np.float64)
    y_cf_true_t = meta["y_counterfactual_terminal"].to_numpy(dtype=np.float64)
    ite_true = meta["ite_terminal"].to_numpy(dtype=np.float64)
    ite_from_terminal = np.where(a_f == 1, y_f - y_cf_true_t, y_cf_true_t - y_f)
    if not np.allclose(ite_true, ite_from_terminal, rtol=1e-5, atol=1e-5):
        worst = float(np.nanmax(np.abs(ite_true - ite_from_terminal)))
        raise ValueError(
            "metadata ite_terminal inconsistent with factual arm rule "
            "(a_factual==1 ⇒ y_f−y_cf; a_factual==0 ⇒ y_cf−y_f). "
            f"max abs mismatch {worst:g}"
        )

    pred_mean, reshaped_repeat, pred_raw = _load_norm_samples_to_raw_mean(
        samples_path, N_meta, horizon, R, train_min, train_max
    )

    if not np.isfinite(pred_mean).all():
        raise ValueError("Generated samples contain NaN or inf")

    true_cf_flat = _load_value_csv_column(true_cf_raw_path)
    y_true = _reshape_trajectories(true_cf_flat, N_meta, horizon)

    train_flat = _load_value_csv_column(factual_raw_path)
    y_train_raw = _reshape_trajectories(train_flat, N_meta, horizon)

    if not np.isfinite(y_true).all() or not np.isfinite(y_train_raw).all():
        raise ValueError("Ground-truth raw trajectories contain NaN or inf")

    term_train = y_train_raw[:, -1, 0]
    if not np.allclose(term_train, y_f, rtol=1e-5, atol=1e-5):
        print(
            "[evaluate_our_covid] WARN: factual raw trajectory terminal differs from metadata "
            "y_factual_terminal (max abs err "
            f"{float(np.max(np.abs(term_train - y_f))):.6g}); continuing with metadata for PEHE."
        )

    term_cf_csv = y_true[:, -1, 0]
    if not np.allclose(term_cf_csv, y_cf_true_t, rtol=1e-5, atol=1e-5):
        print(
            "[evaluate_our_covid] WARN: true_y_counterfactual_raw terminal mismatch vs metadata "
            f"(max abs err {float(np.max(np.abs(term_cf_csv - y_cf_true_t))):.6g})."
        )

    if pred_mean.shape != y_true.shape:
        raise ValueError(f"After processing, pred {pred_mean.shape} != true {y_true.shape}")

    diff = pred_mean - y_true
    rmse_traj = float(np.sqrt(np.mean(diff**2)))
    mae_traj = float(np.mean(np.abs(diff)))
    pearson_traj = _pearson_numpy(pred_mean, y_true)

    metrics: dict = {
        "mode": "single_counterfactual",
        "samples_path": str(samples_path),
        "data_dir": str(data_dir),
        "factual_raw_csv": str(factual_raw_path.resolve()),
        "factual_norm_csv": str(factual_norm_path.resolve()) if factual_norm_path else None,
        "scaler_stats_json": str(scaler_path.resolve()),
        "N": N_meta,
        "horizon": horizon,
        "num_sample_repeats": R,
        "reshaped_stacked_repeats": reshaped_repeat,
        "trajectory_raw": {
            "rmse": rmse_traj,
            "mae": mae_traj,
            "pearson_r": pearson_traj,
        },
    }

    if _HAS_SCIPY:
        metrics["trajectory_raw"]["wasserstein_1"] = float(
            wasserstein_distance(pred_mean.ravel(), y_true.ravel())
        )
    else:
        metrics["trajectory_raw"]["wasserstein_1"] = None
        metrics["trajectory_raw"]["wasserstein_1_note"] = "scipy not installed"

    pred_cf_t = pred_mean[:, -1, 0]
    term_rmse = float(np.sqrt(np.mean((pred_cf_t - y_cf_true_t) ** 2)))
    term_mae = float(np.mean(np.abs(pred_cf_t - y_cf_true_t)))
    # Same coding as ite_terminal in simulate_daily_data_train (incr_s − incr_r):
    # a_factual==1 ⇒ ite = y_f − y_cf; a_factual==0 ⇒ ite = y_cf − y_f
    tau_hat = np.where(a_f == 1, y_f - pred_cf_t, pred_cf_t - y_f).astype(np.float64)
    pehe = float(np.sqrt(np.mean((tau_hat - ite_true) ** 2)))
    ate_true = float(np.mean(ite_true))
    ate_hat = float(np.mean(tau_hat))
    ate_error = float(abs(ate_hat - ate_true))

    metrics["terminal_raw"] = {
        "counterfactual_rmse": term_rmse,
        "counterfactual_mae": term_mae,
        "pehe_sqrt_mse": pehe,
        "ate_true": ate_true,
        "ate_predicted": ate_hat,
        "ate_absolute_error": ate_error,
        "tau_convention_note": (
            "tau_hat aligns with ite_terminal: σ(1)·(y_f−ŷ_cf)+σ(0)·(ŷ_cf−y_f) "
            "where σ(a)=𝟙{a_factual=a}."
        ),
    }

    coverage_block: dict | None = None
    if reshaped_repeat and R > 1 and pred_raw is not None:
        low90 = np.percentile(pred_raw, 5.0, axis=0)
        high90 = np.percentile(pred_raw, 95.0, axis=0)
        low95 = np.percentile(pred_raw, 2.5, axis=0)
        high95 = np.percentile(pred_raw, 97.5, axis=0)
        cov90 = float(np.mean((y_true >= low90) & (y_true <= high90)))
        cov95 = float(np.mean((y_true >= low95) & (y_true <= high95)))
        coverage_block = {
            "coverage_rate_90": cov90,
            "coverage_rate_95": cov95,
            "description": (
                "Pointwise intervals across repeats R at each (n,h); truth is true CF raw trajectory."
            ),
        }

    metrics["repeat_coverage_raw"] = coverage_block

    out_json = samples_path.parent / "our_covid_metrics.json"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, cls=_NpEncoder)

    print(f"[evaluate_our_covid] samples      : {samples_path}")
    print(f"[evaluate_our_covid] data_dir      : {data_dir}")
    print(f"[evaluate_our_covid] N meta / pred : {N_meta}")
    print(f"[evaluate_our_covid] horizon       : {horizon}")
    print(f"[evaluate_our_covid] repeats R     : {R} (reshaped stacked: {reshaped_repeat})")
    print("")
    print("Trajectory metrics (raw scale, mean across repeats if R>1):")
    print(f"  RMSE                : {rmse_traj:.6g}")
    print(f"  MAE                 : {mae_traj:.6g}")
    print(f"  Pearson r           : {pearson_traj:.6g}")
    if metrics["trajectory_raw"].get("wasserstein_1") is not None:
        print(f"  Wasserstein-1       : {metrics['trajectory_raw']['wasserstein_1']:.6g}")
    else:
        print("  Wasserstein-1       : (skipped — install scipy)")
    print("")
    print("Terminal counterfactual (raw):")
    print(f"  RMSE               : {term_rmse:.6g}")
    print(f"  MAE                : {term_mae:.6g}")
    print("")
    print("Effect vs metadata ite_terminal (arm-coding; see tau_convention_note in JSON):")
    print(f"  PEHE (sqrt-MSE tau): {pehe:.6g}")
    print(f"  ATE true           : {ate_true:.6g}")
    print(f"  ATE predicted      : {ate_hat:.6g}")
    print(f"  ATE abs error      : {ate_error:.6g}")
    if coverage_block is not None:
        print("")
        print("Repeat uncertainty (truth inside per-grid repeat percentiles):")
        print(f"  90% interval coverage: {coverage_block['coverage_rate_90']:.6g}")
        print(f"  95% interval coverage: {coverage_block['coverage_rate_95']:.6g}")
    print("")
    print(f"Wrote metrics JSON: {out_json}")


def _run_dual_po(args: argparse.Namespace) -> None:
    p0 = Path(os.path.abspath(args.samples_y0))
    p1 = Path(os.path.abspath(args.samples_y1))
    if not p0.is_file():
        raise FileNotFoundError(f"--samples_y0 not found: {p0}")
    if not p1.is_file():
        raise FileNotFoundError(f"--samples_y1 not found: {p1}")

    data_dir = _resolve_data_dir(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"--data_dir not found: {data_dir}")
    horizon = int(args.horizon)
    R = int(args.num_sample_repeats)
    if R < 1:
        raise ValueError("--num_sample_repeats must be >= 1")

    meta_path = data_dir / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found under {data_dir}")

    path_a0 = data_dir / "true_y_a0_raw.csv"
    path_a1 = data_dir / "true_y_a1_raw.csv"
    if not path_a0.is_file() or not path_a1.is_file():
        raise FileNotFoundError(
            "Dual-PO mode requires true_y_a0_raw.csv and true_y_a1_raw.csv in --data_dir "
            f"(e.g. split bundle val/ or test/). Checked:\n  {path_a0}\n  {path_a1}"
        )

    scaler, scaler_path = _load_scaler_stats(data_dir)
    train_min = float(scaler["train_min"])
    train_max = float(scaler["train_max"])
    scaler_h = int(scaler.get("horizon", horizon))
    if scaler_h != horizon:
        raise ValueError(f"scaler_stats horizon {scaler_h} vs --horizon {horizon}")

    meta = pd.read_csv(meta_path)
    N_meta = len(meta)
    if "ite_terminal" not in meta.columns:
        raise ValueError("metadata.csv must contain ite_terminal for dual-PO evaluation")

    ite_meta = meta["ite_terminal"].to_numpy(dtype=np.float64)

    print(f"[evaluate_our_covid] mode          : dual potential-outcome")
    print(f"[evaluate_our_covid] data_dir      : {data_dir}")
    print(f"[evaluate_our_covid] scaler_stats  : {scaler_path.resolve()}")

    pred0, rep0, _ = _load_norm_samples_to_raw_mean(p0, N_meta, horizon, R, train_min, train_max)
    pred1, rep1, _ = _load_norm_samples_to_raw_mean(p1, N_meta, horizon, R, train_min, train_max)

    if rep0 != rep1:
        raise ValueError(
            f"Repeat stacking must match between y0 and y1 (y0 reshaped={rep0}, y1 reshaped={rep1})"
        )
    reshaped_repeat = rep0

    if pred0.shape != pred1.shape:
        raise ValueError(f"y0 pred shape {pred0.shape} != y1 pred shape {pred1.shape}")

    if not np.isfinite(pred0).all() or not np.isfinite(pred1).all():
        raise ValueError("Predictions contain NaN or inf")

    flat0 = _load_value_csv_column(path_a0)
    flat1 = _load_value_csv_column(path_a1)
    y0_true = _reshape_trajectories(flat0, N_meta, horizon)
    y1_true = _reshape_trajectories(flat1, N_meta, horizon)

    if not np.isfinite(y0_true).all() or not np.isfinite(y1_true).all():
        raise ValueError("Ground-truth raw trajectories contain NaN or inf")

    tau_true = y1_true[:, -1, 0] - y0_true[:, -1, 0]
    if not np.allclose(tau_true, ite_meta, rtol=ITE_METADATA_RTOL, atol=ITE_METADATA_ATOL):
        worst = float(np.max(np.abs(tau_true - ite_meta)))
        raise ValueError(
            "tau_true = true_y_a1_raw[:, -1] - true_y_a0_raw[:, -1] inconsistent with "
            f"metadata.ite_terminal (max abs err {worst:g}; rtol={ITE_METADATA_RTOL}, atol={ITE_METADATA_ATOL})"
        )

    # tau_pred from predicted surfaces only (not observed factual outcomes)
    tau_pred = pred1[:, -1, 0] - pred0[:, -1, 0]

    rmse_y0_traj = float(np.sqrt(np.mean((pred0 - y0_true) ** 2)))
    mae_y0_traj = float(np.mean(np.abs(pred0 - y0_true)))
    rmse_y1_traj = float(np.sqrt(np.mean((pred1 - y1_true) ** 2)))
    mae_y1_traj = float(np.mean(np.abs(pred1 - y1_true)))

    term_y0_true = y0_true[:, -1, 0]
    term_y1_true = y1_true[:, -1, 0]
    pred_y0_t = pred0[:, -1, 0]
    pred_y1_t = pred1[:, -1, 0]

    rmse_y0_term = float(np.sqrt(np.mean((pred_y0_t - term_y0_true) ** 2)))
    rmse_y1_term = float(np.sqrt(np.mean((pred_y1_t - term_y1_true) ** 2)))

    pehe = float(np.sqrt(np.mean((tau_pred - tau_true) ** 2)))
    ate_true = float(np.mean(tau_true))
    ate_pred = float(np.mean(tau_pred))
    ate_abs_err = float(abs(ate_pred - ate_true))

    metrics = {
        "mode": "dual_potential_outcome",
        "samples_y0_path": str(p0),
        "samples_y1_path": str(p1),
        "data_dir": str(data_dir),
        "scaler_stats_json": str(scaler_path.resolve()),
        "N": N_meta,
        "horizon": horizon,
        "num_sample_repeats": R,
        "reshaped_stacked_repeats": reshaped_repeat,
        "dual_potential_outcome_raw": {
            "y0_trajectory_rmse": rmse_y0_traj,
            "y0_trajectory_mae": mae_y0_traj,
            "y1_trajectory_rmse": rmse_y1_traj,
            "y1_trajectory_mae": mae_y1_traj,
            "y0_terminal_rmse": rmse_y0_term,
            "y1_terminal_rmse": rmse_y1_term,
            "pehe_sqrt_mse_tau": pehe,
            "ate_true": ate_true,
            "ate_predicted": ate_pred,
            "ate_absolute_error": ate_abs_err,
        },
        "notes": {
            "pehe_vs_terminal_rmse": (
                "In dual-PO mode, PEHE is computed from predicted Y(1)-Y(0), so it is not "
                "algebraically tied to terminal counterfactual RMSE."
            ),
        },
    }

    out_json = p1.parent / "our_covid_dual_po_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, cls=_NpEncoder)

    print(f"[evaluate_our_covid] samples_y0    : {p0}")
    print(f"[evaluate_our_covid] samples_y1    : {p1}")
    print(f"[evaluate_our_covid] N meta / pred : {N_meta}")
    print(f"[evaluate_our_covid] horizon       : {horizon}")
    print(f"[evaluate_our_covid] repeats R     : {R} (reshaped stacked: {reshaped_repeat})")
    print("")
    print("Dual potential-outcome metrics")
    print(f"  Y0 trajectory RMSE : {rmse_y0_traj:.6g}")
    print(f"  Y0 trajectory MAE  : {mae_y0_traj:.6g}")
    print(f"  Y1 trajectory RMSE : {rmse_y1_traj:.6g}")
    print(f"  Y1 trajectory MAE  : {mae_y1_traj:.6g}")
    print(f"  Y0 terminal RMSE   : {rmse_y0_term:.6g}")
    print(f"  Y1 terminal RMSE   : {rmse_y1_term:.6g}")
    print(f"  PEHE (sqrt-MSE τ)  : {pehe:.6g}")
    print(f"  ATE true           : {ate_true:.6g}")
    print(f"  ATE predicted      : {ate_pred:.6g}")
    print(f"  ATE abs error      : {ate_abs_err:.6g}")
    print("")
    print(
        "Note: In dual-PO mode, PEHE is computed from predicted Y(1)-Y(0), so it is not "
        "algebraically tied to terminal counterfactual RMSE."
    )
    print("")
    print(f"Wrote metrics JSON: {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate our_covid ODE-Diff samples vs ground truth (offline only).")
    parser.add_argument(
        "--samples",
        type=str,
        default=None,
        help="Path to generated samples .npy ([N,H,1] or [R*N,H,1]) — single-counterfactual mode.",
    )
    parser.add_argument(
        "--samples_y0",
        type=str,
        default=None,
        help="Dual-PO: path to predicted Y(0) trajectories .npy (normalized).",
    )
    parser.add_argument(
        "--samples_y1",
        type=str,
        default=None,
        help="Dual-PO: path to predicted Y(1) trajectories .npy (normalized).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="Data/datasets/our_covid",
        help="Dataset directory with scaler_stats.json, metadata, raw trajectories.",
    )
    parser.add_argument("--horizon", type=int, default=30, help="Expected trajectory length H.")
    parser.add_argument(
        "--num_sample_repeats",
        type=int,
        default=1,
        help="Repeat count R when samples are stacked as [R*N, H, 1].",
    )
    args = parser.parse_args()

    has_single = args.samples is not None
    has_y0 = args.samples_y0 is not None
    has_y1 = args.samples_y1 is not None
    has_dual = has_y0 and has_y1

    if has_single and (has_y0 or has_y1):
        print(
            "ERROR: use either --samples (single counterfactual) or both --samples_y0 and "
            "--samples_y1 (dual PO), not a mixture.",
            file=sys.stderr,
        )
        sys.exit(1)
    if has_y0 ^ has_y1:
        print(
            "ERROR: dual-PO mode requires both --samples_y0 and --samples_y1.",
            file=sys.stderr,
        )
        sys.exit(1)
    if not has_single and not has_dual:
        print(
            "ERROR: provide --samples for single-counterfactual evaluation, or both "
            "--samples_y0 and --samples_y1 for dual potential-outcome evaluation.",
            file=sys.stderr,
        )
        sys.exit(1)

    if has_single:
        _run_single_counterfactual(args)
    else:
        _run_dual_po(args)


if __name__ == "__main__":
    main()
