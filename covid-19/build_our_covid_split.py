#!/usr/bin/env python3
"""
Build train/val/test split bundle for our_covid with scaler fit on train factual raw only.

Also exports arm-specific potential-outcome trajectories (a=0 relaxed / a=1 strict) for offline
evaluation only: ``true_y_a0_*`` and ``true_y_a1_*`` must never be referenced from ODE-Diff
training or sampling YAML configs.

Reads the unsplit bundle under Data/datasets/our_covid/ (from simulate_daily_data_train.py).
Writes Data/datasets/our_covid_split/{split_indices.json,scaler_stats.json,train/,val/,test/}).

Run from covid-19:
  python build_our_covid_split.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NORM_DENOM_EPS = 1e-8
NORM_BOUND_TOL = 1e-5
ITE_CHECK_RTOL = 1e-5
ITE_CHECK_ATOL = 1e-5

DEFAULT_SOURCE = Path("Data/datasets/our_covid")
DEFAULT_OUT = Path("Data/datasets/our_covid_split")
SPLIT_SEED = 42

# Source CSV names -> internal keys
SRC_Y_FACT_RAW = "train_y_factual_raw.csv"
SRC_Y_FACT_NORM = "train_y_factual_norm.csv"
SRC_COND_F_NORM = "cond_hybrid_train_norm.csv"
SRC_COND_CF_NORM = "cond_hybrid_sample_norm.csv"
SRC_GUIDE_NORM = "guidance_y_factual_norm.csv"
SRC_EXPF_NORM = "expert_y_f_norm.csv"
SRC_EXPC_NORM = "expert_y_c_norm.csv"
SRC_CF_RAW = "true_y_counterfactual_raw.csv"
SRC_CF_NORM = "true_y_counterfactual_norm.csv"
SRC_WEIGHTS = "weights.csv"
SRC_META = "metadata.csv"
SRC_SCALER = "scaler_stats.json"

OUT_FILES = {
    "y_factual_raw": "y_factual_raw.csv",
    "y_factual_norm": "y_factual_norm.csv",
    "cond_hybrid_factual_norm": "cond_hybrid_factual_norm.csv",
    "cond_hybrid_counterfactual_norm": "cond_hybrid_counterfactual_norm.csv",
    "guidance_y_factual_norm": "guidance_y_factual_norm.csv",
    "expert_y_f_norm": "expert_y_f_norm.csv",
    "expert_y_c_norm": "expert_y_c_norm.csv",
    "true_y_counterfactual_raw": "true_y_counterfactual_raw.csv",
    "true_y_counterfactual_norm": "true_y_counterfactual_norm.csv",
    "weights": "weights.csv",
    "metadata": "metadata.csv",
}

# Evaluation-only PO truth (offline metrics); do not put these paths in training/sampling configs.
PO_FILES = {
    "true_y_a0_raw": "true_y_a0_raw.csv",
    "true_y_a1_raw": "true_y_a1_raw.csv",
    "true_y_a0_norm": "true_y_a0_norm.csv",
    "true_y_a1_norm": "true_y_a1_norm.csv",
    "cond_hybrid_a0_norm": "cond_hybrid_a0_norm.csv",
    "cond_hybrid_a1_norm": "cond_hybrid_a1_norm.csv",
    "expert_y_a0_norm": "expert_y_a0_norm.csv",
    "expert_y_a1_norm": "expert_y_a1_norm.csv",
}


def _assemble_po_surfaces(
    a_f: np.ndarray,
    y_f: np.ndarray,
    y_cf: np.ndarray,
    cond_f: np.ndarray,
    cond_cf: np.ndarray,
    expf: np.ndarray,
    expc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    a=1 strict (treatment), a=0 relaxed (control). Rows aligned with metadata a_factual in {0,1}.

    - true_y_a0 / true_y_a1: **only** from factual vs counterfactual **outcome** raws (``y_f``, ``y_cf``).
    - cond_hybrid_a* / expert_y_a*: **only** from hybrid priors and expert priors (``cond_*``, ``exp*``);
      never from ``true_y_a*`` or outcome tensors.
    (`true_y_a0_*` / `true_y_a1_*` on disk are evaluation-only — not for training/sampling YAML.)
    """
    if a_f.shape[0] != y_f.shape[0]:
        raise ValueError("a_f length mismatch vs trajectory matrices")
    if not np.isin(a_f, (0, 1)).all():
        raise ValueError("metadata a_factual must be in {0, 1} for PO assembly")
    # [N, 1] mask so np.where broadcasts against [N, H] without relying on (N,) tuple rules.
    is_a0 = (a_f.astype(np.int64) == 0)[:, None]
    true_a0 = np.where(is_a0, y_f, y_cf)
    true_a1 = np.where(is_a0, y_cf, y_f)
    cond_a0 = np.where(is_a0, cond_f, cond_cf)
    cond_a1 = np.where(is_a0, cond_cf, cond_f)
    exp_a0 = np.where(is_a0, expf, expc)
    exp_a1 = np.where(is_a0, expc, expf)
    return true_a0, true_a1, cond_a0, cond_a1, exp_a0, exp_a1


def _check_po_ite(
    meta_sel: pd.DataFrame,
    true_a0: np.ndarray,
    true_a1: np.ndarray,
    split_label: str,
) -> None:
    """Sanity: tau_true = terminal(Y(1)) - terminal(Y(0)) == metadata ite_terminal."""
    ite_meta = meta_sel["ite_terminal"].to_numpy(dtype=np.float64)
    tau_po = true_a1[:, -1] - true_a0[:, -1]
    if not np.allclose(tau_po, ite_meta, rtol=ITE_CHECK_RTOL, atol=ITE_CHECK_ATOL):
        worst = float(np.max(np.abs(tau_po - ite_meta)))
        raise ValueError(
            f"{split_label}: PO terminal effect tau_true != ite_terminal (max abs err {worst:g})"
        )


def _repo_chdir() -> Path:
    root = Path(__file__).resolve().parent
    os.chdir(root)
    return root


def _load_value_csv(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    if list(df.columns) != ["value"]:
        raise ValueError(f"{path}: expected single column 'value', got {list(df.columns)}")
    return df["value"].to_numpy(dtype=np.float64, copy=False)


def _save_value_csv(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"value": arr.astype(np.float64)}).to_csv(path, index=False)


def _reshape_nh(flat: np.ndarray, N: int, H: int) -> np.ndarray:
    if flat.size != N * H:
        raise ValueError(f"Expected {N * H} rows, got {flat.size}")
    return flat.reshape(N, H)


def _inverse_minmax(norm_flat: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    denom = tmax - tmin + NORM_DENOM_EPS
    return norm_flat.astype(np.float64) * denom + tmin


def _forward_minmax(raw_flat: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    if raw_flat.size == 0:
        raise ValueError("Empty array for normalization")
    denom = tmax - tmin + NORM_DENOM_EPS
    out = (raw_flat.astype(np.float64) - tmin) / denom
    out = np.clip(out, 0.0, 1.0)
    lo, hi = float(out.min()), float(out.max())
    if lo < -NORM_BOUND_TOL or hi > 1.0 + NORM_BOUND_TOL:
        raise ValueError(f"Normalized values out of [0,1] ± tol: [{lo:g}, {hi:g}]")
    return out


def _subset_matrix(mat_NH: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return mat_NH[idx].copy()


def main() -> int:
    _repo_chdir()
    ap = argparse.ArgumentParser(description="Build our_covid 70/10/20 split bundle (seed=42).")
    ap.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--output_dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = ap.parse_args()

    src = args.source_dir
    out_root = args.output_dir
    H = int(args.horizon)

    paths = {name: src / name for name in [SRC_META, SRC_SCALER]}
    traj_src = [
        SRC_Y_FACT_RAW,
        SRC_CF_RAW,
        SRC_COND_F_NORM,
        SRC_COND_CF_NORM,
        SRC_GUIDE_NORM,
        SRC_EXPF_NORM,
        SRC_EXPC_NORM,
    ]

    missing = [str(p) for p in traj_src + [SRC_META, SRC_SCALER] if not (src / p).is_file()]
    if missing:
        print(f"ERROR: Missing under {src}:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1

    meta = pd.read_csv(src / SRC_META)
    N = len(meta)
    if N < 10:
        print("ERROR: N too small to split reasonably", file=sys.stderr)
        return 1

    with open(src / SRC_SCALER, encoding="utf-8") as f:
        old_scaler = json.load(f)
    old_min = float(old_scaler["train_min"])
    old_max = float(old_scaler["train_max"])
    old_h = int(old_scaler.get("horizon", H))
    if old_h != H:
        print(f"ERROR: source scaler horizon {old_h} != requested H={H}", file=sys.stderr)
        return 1

    rng = np.random.default_rng(int(args.seed))
    perm = rng.permutation(N)
    n_train = int(np.floor(0.7 * N))
    n_val = int(np.floor(0.1 * N))
    n_test = N - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        print(f"ERROR: Degenerate split N={N} train={n_train} val={n_val} test={n_test}", file=sys.stderr)
        return 1

    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    y_fact_flat = _load_value_csv(src / SRC_Y_FACT_RAW)
    y_cf_raw_flat = _load_value_csv(src / SRC_CF_RAW)
    wf = _load_value_csv(src / SRC_WEIGHTS)

    # Optional cross-check factual norm length
    yn = _load_value_csv(src / SRC_Y_FACT_NORM)

    for name, flat in [(SRC_Y_FACT_RAW, y_fact_flat), (SRC_CF_RAW, y_cf_raw_flat), (SRC_Y_FACT_NORM, yn)]:
        if flat.size != N * H:
            print(f"ERROR: {name} length {flat.size} != N*H={N * H}", file=sys.stderr)
            return 1
    if wf.shape[0] != N:
        print(f"ERROR: weights rows {wf.shape[0]} != N={N}", file=sys.stderr)
        return 1

    y_fact_mat = _reshape_nh(y_fact_flat, N, H)
    y_cf_raw_mat = _reshape_nh(y_cf_raw_flat, N, H)

    def norm_to_mat(name: str) -> np.ndarray:
        nf = _load_value_csv(src / name)
        return _reshape_nh(nf, N, H)

    cond_f_mat_old = norm_to_mat(SRC_COND_F_NORM)
    cond_cf_mat_old = norm_to_mat(SRC_COND_CF_NORM)
    guide_mat_old = norm_to_mat(SRC_GUIDE_NORM)
    expf_mat_old = norm_to_mat(SRC_EXPF_NORM)
    expc_mat_old = norm_to_mat(SRC_EXPC_NORM)

    # Recover raw modalities under OLD global scaler (same as simulator forward path).
    def inv_mat(m_old_norm: np.ndarray) -> np.ndarray:
        flat = m_old_norm.reshape(-1)
        raw = _inverse_minmax(flat, old_min, old_max).reshape(N, H)
        return raw

    cond_f_raw = inv_mat(cond_f_mat_old)
    cond_cf_raw = inv_mat(cond_cf_mat_old)
    guide_raw = inv_mat(guide_mat_old)
    expf_raw = inv_mat(expf_mat_old)
    expc_raw = inv_mat(expc_mat_old)

    # Fit NEW scaler ONLY on train factual trajectories (all time steps × train samples).
    y_tr_mat = _subset_matrix(y_fact_mat, idx_train)
    new_min = float(y_tr_mat.min())
    new_max = float(y_tr_mat.max())
    if not np.isfinite(new_min) or not np.isfinite(new_max) or new_max <= new_min:
        print(
            f"ERROR: invalid train factual raw range [{new_min}, {new_max}] for new scaler.",
            file=sys.stderr,
        )
        return 1

    scaler_out = {
        "train_min": new_min,
        "train_max": new_max,
        "horizon": H,
        "normalization_formula": (
            f"y_norm = clip((y_raw - train_min) / (train_max - train_min + {NORM_DENOM_EPS}), "
            "0.0, 1.0) — train_min/train_max from TRAIN SPLIT factual raw only"
        ),
        "split_seed": int(args.seed),
        "split_ratios": [0.7, 0.1, 0.2],
        "counts": {"train": int(idx_train.shape[0]), "val": int(idx_val.shape[0]), "test": int(idx_test.shape[0])},
    }

    out_root.mkdir(parents=True, exist_ok=True)
    split_manifest = {
        "seed": int(args.seed),
        "split_ratios": [0.7, 0.1, 0.2],
        "basis": "sample_row_index_ordered_by_metadata_csv",
        "n_total": N,
        "horizon": H,
        "counts": scaler_out["counts"],
        "indices": {
            "train": idx_train.astype(int).tolist(),
            "val": idx_val.astype(int).tolist(),
            "test": idx_test.astype(int).tolist(),
        },
        "sample_id": {
            "train": meta.iloc[idx_train]["sample_id"].tolist(),
            "val": meta.iloc[idx_val]["sample_id"].tolist(),
            "test": meta.iloc[idx_test]["sample_id"].tolist(),
        },
    }
    with open(out_root / "split_indices.json", "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)
    with open(out_root / "scaler_stats.json", "w", encoding="utf-8") as f:
        json.dump(scaler_out, f, indent=2)

    def export_split(split_name: str, idx: np.ndarray) -> None:
        sub_root = out_root / split_name
        y_sel = _subset_matrix(y_fact_mat, idx)
        cf_sel = _subset_matrix(y_cf_raw_mat, idx)

        _save_value_csv(sub_root / OUT_FILES["y_factual_raw"], y_sel.reshape(-1))
        _save_value_csv(
            sub_root / OUT_FILES["y_factual_norm"],
            _forward_minmax(y_sel.reshape(-1), new_min, new_max),
        )
        _save_value_csv(
            sub_root / OUT_FILES["true_y_counterfactual_raw"],
            cf_sel.reshape(-1),
        )
        _save_value_csv(
            sub_root / OUT_FILES["true_y_counterfactual_norm"],
            _forward_minmax(cf_sel.reshape(-1), new_min, new_max),
        )

        pairs = [
            (cond_f_raw, "cond_hybrid_factual_norm"),
            (cond_cf_raw, "cond_hybrid_counterfactual_norm"),
            (guide_raw, "guidance_y_factual_norm"),
            (expf_raw, "expert_y_f_norm"),
            (expc_raw, "expert_y_c_norm"),
        ]
        for raw_mat, key in pairs:
            raw_sel = _subset_matrix(raw_mat, idx).reshape(-1)
            nf = _forward_minmax(raw_sel, new_min, new_max)
            _save_value_csv(sub_root / OUT_FILES[key], nf)

        cond_f_sub = _subset_matrix(cond_f_raw, idx)
        cond_cf_sub = _subset_matrix(cond_cf_raw, idx)
        expf_sub = _subset_matrix(expf_raw, idx)
        expc_sub = _subset_matrix(expc_raw, idx)

        wt = wf[idx]
        meta_sel = meta.iloc[idx].reset_index(drop=True)

        a_f = meta_sel["a_factual"].to_numpy()
        if not np.isfinite(a_f).all():
            raise ValueError(f"{split_name}: metadata a_factual non-finite")
        a_i = meta_sel["a_factual"].astype(int).to_numpy()
        if not np.isin(a_i, (0, 1)).all():
            uniq = sorted(set(map(float, np.unique(a_i).tolist())))
            raise ValueError(f"{split_name}: metadata a_factual must be 0/1; got {uniq}")
        true_a0, true_a1, cond_a0, cond_a1, exp_a0, exp_a1 = _assemble_po_surfaces(
            a_i, y_sel, cf_sel, cond_f_sub, cond_cf_sub, expf_sub, expc_sub
        )
        _check_po_ite(meta_sel, true_a0, true_a1, split_name)

        n_sub, h_sub = y_sel.shape
        expected_flat = n_sub * h_sub

        # Evaluation-only PO outcomes (offline); do not reference in training/sampling YAML.
        for arr, key in (
            (true_a0, "true_y_a0_raw"),
            (true_a1, "true_y_a1_raw"),
        ):
            flat = arr.reshape(-1)
            if flat.size != expected_flat:
                raise ValueError(f"{split_name}/{key}: row count {flat.size} != {expected_flat}")
            _save_value_csv(sub_root / PO_FILES[key], flat)

        for arr, key in (
            (true_a0, "true_y_a0_norm"),
            (true_a1, "true_y_a1_norm"),
            (cond_a0, "cond_hybrid_a0_norm"),
            (cond_a1, "cond_hybrid_a1_norm"),
            (exp_a0, "expert_y_a0_norm"),
            (exp_a1, "expert_y_a1_norm"),
        ):
            flat = arr.reshape(-1)
            if flat.size != expected_flat:
                raise ValueError(f"{split_name}/{key}: row count {flat.size} != {expected_flat}")
            nf = _forward_minmax(flat, new_min, new_max)
            if not np.isfinite(nf).all():
                raise ValueError(f"{split_name}/{key}: non-finite normalized values")
            lo, hi = float(nf.min()), float(nf.max())
            if lo < -NORM_BOUND_TOL or hi > 1.0 + NORM_BOUND_TOL:
                raise ValueError(
                    f"{split_name}/{key}: normalized out of [0,1] ± tol: [{lo:g}, {hi:g}]"
                )
            _save_value_csv(sub_root / PO_FILES[key], nf)

        _save_value_csv(sub_root / OUT_FILES["weights"], wt)
        meta_sel.to_csv(sub_root / OUT_FILES["metadata"], index=False)

        # Copy split-level scaler_stats.json into each leaf folder so offline scripts
        # (e.g. evaluate_our_covid.py --data_dir .../val) resolve scalers consistently.
        with open(out_root / "scaler_stats.json", encoding="utf-8") as sf:
            _sc_txt = sf.read()
        with open(sub_root / "scaler_stats.json", "w", encoding="utf-8") as sf:
            sf.write(_sc_txt)

    export_split("train", idx_train)
    export_split("val", idx_val)
    export_split("test", idx_test)

    print(f"Done. Output: {out_root.resolve()}")
    print(f"  N={N} train={idx_train.shape[0]} val={idx_val.shape[0]} test={idx_test.shape[0]}")
    print(f"  NEW scaler raw range (train factual only): [{new_min:g}, {new_max:g}]")
    print(f"  OLD bundle scaler [{old_min:g}, {old_max:g}] (used only for inverse of norm modalities)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
