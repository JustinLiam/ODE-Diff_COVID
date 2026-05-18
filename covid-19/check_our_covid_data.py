#!/usr/bin/env python3
"""Validate our_covid benchmark CSVs exported by simulate_daily_data_train.py.

Unsplit bundle: default Data/datasets/our_covid (--mode bundle).

Split bundle: Data/datasets/our_covid_split from build_our_covid_split.py (--mode split).

See `.cursor/adapt_odediff_our_covid_skill.md` §6; run from repo `covid-19/` for default paths.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd

NORM_LEAK_RTOL = 1e-6
NORM_LEAK_ATOL = 1e-9

HYBRID_WARN_RTOL = 1e-9
HYBRID_WARN_ATOL = 1e-12

PO_PAIR_WARN_RTOL = HYBRID_WARN_RTOL
PO_PAIR_WARN_ATOL = HYBRID_WARN_ATOL
ITE_IDENTITY_RTOL = 1e-5
ITE_IDENTITY_ATOL = 1e-5

BOUND_TOL = 1e-6
TERMINAL_ATOL = 1e-5

# YAML data_root must never reference offline ground-truth counterfactual / PO trajectory files.
FORBIDDEN_TRUTH_SUBSTR = (
    "true_y_a0_raw.csv",
    "true_y_a1_raw.csv",
    "true_y_a0_norm.csv",
    "true_y_a1_norm.csv",
    "true_y_counterfactual_raw.csv",
    "true_y_counterfactual_norm.csv",
)

TRAJECTORY_NORM_FILES = (
    "train_y_factual_norm.csv",
    "cond_hybrid_train_norm.csv",
    "cond_hybrid_sample_norm.csv",
    "guidance_y_factual_norm.csv",
    "expert_y_f_norm.csv",
    "expert_y_c_norm.csv",
    "true_y_counterfactual_norm.csv",
)
TRAJECTORY_RAW_FILES = ("train_y_factual_raw.csv", "true_y_counterfactual_raw.csv")


def trajectory_all_filenames() -> tuple[str, ...]:
    ode_norm_only = tuple(
        f for f in TRAJECTORY_NORM_FILES if f != "true_y_counterfactual_norm.csv"
    )
    return ode_norm_only + ("true_y_counterfactual_norm.csv",) + TRAJECTORY_RAW_FILES


TRAJECTORY_ALL = trajectory_all_filenames()


try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[misc]

NORM_EPS = 1e-8

SCALER_STATS = "scaler_stats.json"
WEIGHTS = "weights.csv"
METADATA = "metadata.csv"

SPLIT_SPLITS = ("train", "val", "test")
# Includes dual-PO exports (build_our_covid_split.py). true_y_a0/y_a1_* are offline evaluation only.
SPLIT_PO_FILES = (
    "cond_hybrid_a0_norm.csv",
    "cond_hybrid_a1_norm.csv",
    "expert_y_a0_norm.csv",
    "expert_y_a1_norm.csv",
    "true_y_a0_raw.csv",
    "true_y_a1_raw.csv",
    "true_y_a0_norm.csv",
    "true_y_a1_norm.csv",
)
SPLIT_LEAF_FILES: tuple[str, ...] = (
    "y_factual_norm.csv",
    "y_factual_raw.csv",
    "cond_hybrid_factual_norm.csv",
    "cond_hybrid_counterfactual_norm.csv",
    "guidance_y_factual_norm.csv",
    "expert_y_f_norm.csv",
    "expert_y_c_norm.csv",
    "true_y_counterfactual_raw.csv",
    "true_y_counterfactual_norm.csv",
    "weights.csv",
    "metadata.csv",
    SCALER_STATS,
) + SPLIT_PO_FILES

SPLIT_NORM_BOUND_CHECK = tuple(f for f in SPLIT_LEAF_FILES if f.endswith("_norm.csv"))

_SPLIT_CHECK_REPO = Path(__file__).resolve().parent
REPO_CONFIG_DEFAULT_SPLIT_CHECK = (
    _SPLIT_CHECK_REPO / "Config" / "our_covid_split_val_Ours.yaml",
    _SPLIT_CHECK_REPO / "Config" / "our_covid_split_test_Ours.yaml",
    _SPLIT_CHECK_REPO / "Config" / "our_covid_split_val_a0_Ours.yaml",
    _SPLIT_CHECK_REPO / "Config" / "our_covid_split_val_a1_Ours.yaml",
    _SPLIT_CHECK_REPO / "Config" / "our_covid_split_test_a0_Ours.yaml",
    _SPLIT_CHECK_REPO / "Config" / "our_covid_split_test_a1_Ours.yaml",
)

REQUIRED_COLUMNS_META = (
    "sample_id",
    "y0_index",
    "anchor_time",
    "a_factual",
    "a_counterfactual",
    "population",
    "y_factual_terminal",
    "y_counterfactual_terminal",
    "ite_terminal",
)


def _fail(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)


def _warn(msg: str) -> None:
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    print(f"WARNING: {msg}", file=sys.stderr)


def resolve_data_dir(cli_path: Optional[Path]) -> Path:
    if cli_path is not None:
        return cli_path.expanduser()

    primary = Path("Data/datasets/our_covid")
    fallback = Path("covid-19/Data/datasets/our_covid")
    if primary.is_dir():
        return primary
    if fallback.is_dir():
        return fallback
    return primary


def resolve_split_bundle_dir(cli_path: Optional[Path]) -> Path:
    if cli_path is not None:
        return cli_path.expanduser()
    primary = Path("Data/datasets/our_covid_split")
    fallback = Path("covid-19/Data/datasets/our_covid_split")
    if primary.is_dir():
        return primary
    if fallback.is_dir():
        return fallback
    return primary


def _load_value_csv(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if list(df.columns) != ["value"]:
        raise ValueError(f"{label}: expected single column named 'value', got {list(df.columns)}")
    return df


def _yield_string_values(node: Any) -> Iterator[str]:
    """All string scalars in a parsed YAML tree (comments are not in the tree)."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _yield_string_values(v)
    elif isinstance(node, list):
        for item in node:
            yield from _yield_string_values(item)


def _split_config_truth_leak_in_string(s: str) -> Optional[str]:
    """If *s* references a forbidden ground-truth trajectory filename, return that substring."""
    for sub in FORBIDDEN_TRUTH_SUBSTR:
        if sub in s:
            return sub
    return None


def _yaml_tree_feature_size_ok(node: Any) -> Optional[str]:
    """Fail if any ``feature_size`` key exists and is not exactly 1 (scalar trajectory)."""
    if isinstance(node, dict):
        if "feature_size" in node:
            v = node["feature_size"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != 1.0:
                return f"feature_size must be 1, got {v!r}"
        for v in node.values():
            err = _yaml_tree_feature_size_ok(v)
            if err:
                return err
    elif isinstance(node, list):
        for item in node:
            err = _yaml_tree_feature_size_ok(item)
            if err:
                return err
    return None


def _solver_results_folder(tree: Any) -> Optional[str]:
    if isinstance(tree, dict):
        sol = tree.get("solver")
        if isinstance(sol, dict):
            rf = sol.get("results_folder")
            if isinstance(rf, str):
                return rf
    return None


def validate_split(bundle_root: Path, horizon: int, config_paths: Optional[list[Path]] = None) -> bool:
    """Validate our_covid_split multi-folder bundle (+ optional YAML leakage scan)."""

    sj = bundle_root / "split_indices.json"
    sc_root = bundle_root / SCALER_STATS
    if not sj.is_file():
        _fail(f"Missing split manifest: {sj}")
        return False
    if not sc_root.is_file():
        _fail(f"Missing root {SCALER_STATS}: {sc_root}")
        return False

    try:
        with open(sj, encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:
        _fail(f"split_indices.json: {exc}")
        return False

    with open(sc_root, encoding="utf-8") as f:
        scaler_root_doc = json.load(f)

    n_total_manifest = int(manifest.get("n_total", -1))
    if n_total_manifest < 1:
        _fail("split_indices.json: invalid n_total")
        return False
    mc = manifest.get("counts") or {}
    try:
        c_tr = int(mc["train"])
        c_va = int(mc["val"])
        c_te = int(mc["test"])
    except Exception:
        _fail("split_indices.json: missing counts.train/val/test")
        return False
    if c_tr + c_va + c_te != n_total_manifest:
        _fail(
            f"split counts {c_tr}+{c_va}+{c_te} do not equal n_total {n_total_manifest}"
        )
        return False

    idx_train = np.asarray(manifest["indices"]["train"], dtype=np.int64)
    idx_val = np.asarray(manifest["indices"]["val"], dtype=np.int64)
    idx_test = np.asarray(manifest["indices"]["test"], dtype=np.int64)
    union = set(idx_train.tolist()) | set(idx_val.tolist()) | set(idx_test.tolist())
    if union != set(range(n_total_manifest)):
        _fail("split indices must form a permutation of row indices 0..n_total-1")
        return False
    if idx_train.shape[0] != c_tr or idx_val.shape[0] != c_va or idx_test.shape[0] != c_te:
        _fail("indices.* lengths do not match counts")
        return False

    cf_cfg: list[Path] = []
    for p in REPO_CONFIG_DEFAULT_SPLIT_CHECK:
        if p.is_file():
            cf_cfg.append(p.resolve())
        else:
            _warn(f"Default split config missing (skipped): {p}")
    if config_paths:
        for raw in config_paths:
            rp = Path(raw).expanduser()
            if rp.is_file():
                cf_cfg.append(rp.resolve())
            else:
                _warn(f"--split_config file missing (skipped): {rp}")

    results_folders: list[str] = []
    if yaml is None:
        _warn("PyYAML unavailable; skipping YAML leakage scan (pip install pyyaml)")
    elif len(cf_cfg) == 0:
        _warn("No split YAML config files present for leakage scan.")
    else:
        for cfg_path in sorted(set(cf_cfg), key=lambda x: str(x)):
            try:
                tree = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            except Exception as exc:
                _fail(f"{cfg_path}: YAML load failed ({exc})")
                return False
            fs_err = _yaml_tree_feature_size_ok(tree)
            if fs_err is not None:
                _fail(f"Config guard: `{cfg_path}` {fs_err}")
                return False
            rf = _solver_results_folder(tree)
            if rf is not None:
                results_folders.append(rf)
            for s in _yield_string_values(tree):
                leak = _split_config_truth_leak_in_string(s)
                if leak is not None:
                    _fail(
                        f"Config leakage guard: `{cfg_path}` YAML value references offline truth "
                        f"filename `{leak}` in: {s!r}"
                    )
                    return False
        if len(set(results_folders)) > 1:
            _warn(
                "solver.results_folder differs across checked configs: "
                + ", ".join(sorted(set(results_folders)))
            )

    try:
        rmin = float(scaler_root_doc["train_min"])
        rmax = float(scaler_root_doc["train_max"])
        rh = int(scaler_root_doc["horizon"])
    except Exception as exc:
        _fail(f"Root {SCALER_STATS}: invalid fields ({exc})")
        return False
    if rh != horizon:
        _fail(f"Root scaler horizon {rh} vs --horizon {horizon}")
        return False
    if not (rmax > rmin):
        _fail(f"Root scaler expects train_max > train_min ({rmax} vs {rmin})")
        return False

    for split_name in SPLIT_SPLITS:
        sub = bundle_root / split_name
        for fn in SPLIT_LEAF_FILES:
            p = sub / fn
            if not p.is_file():
                _fail(f"Missing {split_name}/{fn}")
                return False

        with open(sub / SCALER_STATS, encoding="utf-8") as f:
            sc_leaf = json.load(f)
        if sc_leaf != scaler_root_doc:
            _fail(f"{split_name}/{SCALER_STATS} differs from bundle root scaler")
            return False

        try:
            meta = pd.read_csv(sub / METADATA)
        except Exception as exc:
            _fail(f"{split_name}/{METADATA}: {exc}")
            return False
        nrow = len(meta)
        expected_traj_rows = nrow * horizon
        for col in REQUIRED_COLUMNS_META:
            if col not in meta.columns:
                _fail(f"{split_name}/{METADATA}: missing column '{col}'")
                return False

        try:
            wdf = _load_value_csv(sub / WEIGHTS, WEIGHTS)
        except Exception as exc:
            _fail(str(exc))
            return False

        if len(wdf) != nrow:
            _fail(f"{split_name}/{WEIGHTS}: expected {nrow} rows, got {len(wdf)}")
            return False

        for traj_name in SPLIT_LEAF_FILES:
            if traj_name in (METADATA, WEIGHTS, SCALER_STATS):
                continue
            try:
                tdf = _load_value_csv(sub / traj_name, traj_name)
            except Exception as exc:
                _fail(str(exc))
                return False
            tl = len(tdf)
            if traj_name.endswith(".csv"):
                if traj_name.endswith("_norm.csv") or traj_name.endswith("_raw.csv"):
                    if tl != expected_traj_rows:
                        _fail(f"{split_name}/{traj_name}: expected {expected_traj_rows} rows")
                        return False

        for norm_name in SPLIT_NORM_BOUND_CHECK:
            arr = _load_value_csv(sub / norm_name, norm_name)["value"].to_numpy(dtype=np.float64)
            if not np.isfinite(arr).all():
                _fail(f"{split_name}/{norm_name}: non-finite values")
                return False
            lo, hi = float(arr.min()), float(arr.max())
            if lo < -BOUND_TOL or hi > 1.0 + BOUND_TOL:
                _fail(
                    f"{split_name}/{norm_name}: normalized values outside [0, 1]: min={lo:g} max={hi:g}"
                )
                return False

        fm = (
            _load_value_csv(sub / "y_factual_raw.csv", "y_factual_raw.csv")["value"]
            .to_numpy(dtype=np.float64)
            .reshape(nrow, horizon)
        )
        cf = (
            _load_value_csv(sub / "true_y_counterfactual_raw.csv", "true_y_counterfactual_raw.csv")[
                "value"
            ]
            .to_numpy(dtype=np.float64)
            .reshape(nrow, horizon)
        )
        mn_yf = meta["y_factual_terminal"].to_numpy(dtype=np.float64)
        mn_yc = meta["y_counterfactual_terminal"].to_numpy(dtype=np.float64)
        for i in range(nrow):
            if abs(float(fm[i, -1]) - float(mn_yf[i])) > TERMINAL_ATOL:
                _fail(
                    f"{split_name} sample {i}: y_factual terminal vs metadata mismatch "
                    f"({fm[i, -1]:g} vs {mn_yf[i]:g})"
                )
                return False
            if abs(float(cf[i, -1]) - float(mn_yc[i])) > TERMINAL_ATOL:
                _fail(
                    f"{split_name} sample {i}: cf terminal vs metadata mismatch "
                    f"({cf[i, -1]:g} vs {mn_yc[i]:g})"
                )
                return False

        nf = (
            _load_value_csv(sub / "y_factual_norm.csv", "y_factual_norm.csv")["value"]
            .to_numpy(dtype=np.float64)
        )
        reco = ((fm.reshape(-1) - rmin) / (rmax - rmin + NORM_EPS)).clip(0.0, 1.0)
        if nf.shape != reco.shape:
            _fail(f"{split_name}: internal norm reshape error")
            return False
        if not np.allclose(nf, reco, rtol=1e-6, atol=5e-5):
            _fail(f"{split_name}/y_factual_norm.csv inconsistent with scaler + factual raw")
            return False

        ta0 = (
            _load_value_csv(sub / "true_y_a0_raw.csv", "true_y_a0_raw.csv")["value"]
            .to_numpy(dtype=np.float64)
            .reshape(nrow, horizon)
        )
        ta1 = (
            _load_value_csv(sub / "true_y_a1_raw.csv", "true_y_a1_raw.csv")["value"]
            .to_numpy(dtype=np.float64)
            .reshape(nrow, horizon)
        )
        if not np.isfinite(ta0).all() or not np.isfinite(ta1).all():
            _fail(f"{split_name}: true_y_a0_raw / true_y_a1_raw contain non-finite values")
            return False

        mn_ite = meta["ite_terminal"].to_numpy(dtype=np.float64)
        diff_ite = ta1[:, -1] - ta0[:, -1]
        if not np.allclose(diff_ite, mn_ite, rtol=ITE_IDENTITY_RTOL, atol=ITE_IDENTITY_ATOL):
            err = float(np.max(np.abs(diff_ite - mn_ite)))
            _fail(
                f"{split_name}: ITE identity failed: "
                f"true_y_a1_raw[:, -1] - true_y_a0_raw[:, -1] vs metadata.ite_terminal "
                f"(max abs err {err:g})"
            )
            return False

        af = meta["a_factual"].to_numpy(dtype=np.float64)
        if not np.logical_or(af == 0.0, af == 1.0).all():
            _fail(f"{split_name}/{METADATA}: a_factual must be 0 or 1 on every row")
            return False
        for i in range(nrow):
            a = int(af[i])
            t0 = float(ta0[i, -1])
            t1 = float(ta1[i, -1])
            yf = float(mn_yf[i])
            yc = float(mn_yc[i])
            if a == 0:
                if abs(t0 - yf) > TERMINAL_ATOL:
                    _fail(
                        f"{split_name} sample {i}: a_factual=0 but true_y_a0_raw terminal "
                        f"({t0:g}) vs y_factual_terminal ({yf:g})"
                    )
                    return False
                if abs(t1 - yc) > TERMINAL_ATOL:
                    _fail(
                        f"{split_name} sample {i}: a_factual=0 but true_y_a1_raw terminal "
                        f"({t1:g}) vs y_counterfactual_terminal ({yc:g})"
                    )
                    return False
            else:
                if abs(t1 - yf) > TERMINAL_ATOL:
                    _fail(
                        f"{split_name} sample {i}: a_factual=1 but true_y_a1_raw terminal "
                        f"({t1:g}) vs y_factual_terminal ({yf:g})"
                    )
                    return False
                if abs(t0 - yc) > TERMINAL_ATOL:
                    _fail(
                        f"{split_name} sample {i}: a_factual=1 but true_y_a0_raw terminal "
                        f"({t0:g}) vs y_counterfactual_terminal ({yc:g})"
                    )
                    return False

        cond_a0 = _load_value_csv(
            sub / "cond_hybrid_a0_norm.csv", "cond_hybrid_a0_norm.csv"
        )["value"].to_numpy(dtype=np.float64)
        cond_a1 = _load_value_csv(
            sub / "cond_hybrid_a1_norm.csv", "cond_hybrid_a1_norm.csv"
        )["value"].to_numpy(dtype=np.float64)
        if np.array_equal(cond_a0, cond_a1) or np.allclose(
            cond_a0, cond_a1, rtol=PO_PAIR_WARN_RTOL, atol=PO_PAIR_WARN_ATOL
        ):
            _warn(
                f"{split_name}: cond_hybrid_a0_norm.csv and cond_hybrid_a1_norm.csv "
                "are identical or nearly so"
            )

        ex_a0 = _load_value_csv(sub / "expert_y_a0_norm.csv", "expert_y_a0_norm.csv")[
            "value"
        ].to_numpy(dtype=np.float64)
        ex_a1 = _load_value_csv(sub / "expert_y_a1_norm.csv", "expert_y_a1_norm.csv")[
            "value"
        ].to_numpy(dtype=np.float64)
        if np.array_equal(ex_a0, ex_a1) or np.allclose(
            ex_a0, ex_a1, rtol=PO_PAIR_WARN_RTOL, atol=PO_PAIR_WARN_ATOL
        ):
            _warn(
                f"{split_name}: expert_y_a0_norm.csv and expert_y_a1_norm.csv are identical or nearly so"
            )

        cond_tr = _load_value_csv(
            sub / "cond_hybrid_factual_norm.csv", "cond_hybrid_factual_norm.csv"
        )["value"].to_numpy(dtype=np.float64)
        cond_sm = _load_value_csv(
            sub / "cond_hybrid_counterfactual_norm.csv", "cond_hybrid_counterfactual_norm.csv"
        )["value"].to_numpy(dtype=np.float64)
        if np.array_equal(cond_tr, cond_sm) or np.allclose(
            cond_tr, cond_sm, rtol=HYBRID_WARN_RTOL, atol=HYBRID_WARN_ATOL
        ):
            _warn(f"{split_name}: factual/counterfactual hybrid norms identical or nearly so")

        if split_name == "train":
            exf = (
                _load_value_csv(sub / "expert_y_f_norm.csv", "expert_y_f_norm.csv")["value"].to_numpy(
                    dtype=np.float64
                )
            )
            cfn = (
                _load_value_csv(sub / "true_y_counterfactual_norm.csv", "true_y_counterfactual_norm.csv")[
                    "value"
                ].to_numpy(dtype=np.float64)
            )
            exc = (
                _load_value_csv(sub / "expert_y_c_norm.csv", "expert_y_c_norm.csv")["value"].to_numpy(
                    dtype=np.float64
                )
            )
            yt = nf
            if np.allclose(yt, exf, rtol=NORM_LEAK_RTOL, atol=NORM_LEAK_ATOL):
                _fail(
                    "train split leakage guard: expert_y_f_norm.csv too close to y_factual_norm.csv"
                )
                return False
            if np.allclose(cfn, exc, rtol=NORM_LEAK_RTOL, atol=NORM_LEAK_ATOL):
                _fail(
                    "train split leakage guard: expert_y_c_norm.csv too close to true counterfactual norm"
                )
                return False

    # Recompute scaler from train factual raw only vs root JSON (primary contract).
    tr_sub = bundle_root / "train"
    ytr = (
        _load_value_csv(tr_sub / "y_factual_raw.csv", "train y raw")["value"]
        .to_numpy(dtype=np.float64)
        .reshape(-1)
    )
    smin_chk, smax_chk = float(ytr.min()), float(ytr.max())
    if abs(smin_chk - rmin) > 1e-8 * max(1.0, abs(rmin)):
        _fail(f"train factual raw min {smin_chk} != root scaler train_min {rmin}")
        return False
    if abs(smax_chk - rmax) > 1e-8 * max(1.0, abs(rmax)):
        _fail(f"train factual raw max {smax_chk} != root scaler train_max {rmax}")
        return False

    print("PASS: our_covid_split bundle checks succeeded.")
    print(f"  bundle_root : {bundle_root.resolve()}")
    print(f"  n_total      : {n_total_manifest}")
    print(f"  train/val/test rows : {c_tr} / {c_va} / {c_te}")
    print(f"  scaler (train-only facts) [{rmin:g}, {rmax:g}]")
    print(f"  YAML leakage configs checked : {len(set(cf_cfg))}")

    return True


def validate(data_dir: Path, horizon: int) -> bool:
    traj_paths = {name: data_dir / name for name in TRAJECTORY_ALL}
    scaler_path = data_dir / SCALER_STATS
    weights_path = data_dir / WEIGHTS
    meta_path = data_dir / METADATA

    paths_needed = dict(traj_paths)
    paths_needed[SCALER_STATS] = scaler_path
    paths_needed[WEIGHTS] = weights_path
    paths_needed[METADATA] = meta_path

    missing = [n for n, p in paths_needed.items() if not p.is_file()]
    if missing:
        _fail(f"Missing files ({len(missing)}): " + ", ".join(sorted(missing)))
        return False

    traj_dfs: dict[str, pd.DataFrame] = {}
    row_lens: dict[str, int] = {}

    for name in TRAJECTORY_ALL:
        try:
            df = _load_value_csv(traj_paths[name], name)
        except Exception as exc:
            _fail(f"{name}: {exc}")
            return False
        traj_dfs[name] = df
        row_lens[name] = len(df)

    uniq_rows = sorted(set(row_lens.values()))
    if len(uniq_rows) != 1:
        _fail(f"Trajectory row counts differ: {row_lens}")
        return False

    n_rows = uniq_rows[0]
    if n_rows % horizon != 0:
        _fail(f"Trajectory rows {n_rows} not divisible by H={horizon}")
        return False

    N = n_rows // horizon

    try:
        weights_df = _load_value_csv(weights_path, WEIGHTS)
    except Exception as exc:
        _fail(str(exc))
        return False

    if len(weights_df) != N:
        _fail(f"{WEIGHTS}: expected {N} rows, got {len(weights_df)}")
        return False

    try:
        meta = pd.read_csv(meta_path)
    except Exception as exc:
        _fail(f"{METADATA}: {exc}")
        return False

    if len(meta) != N:
        _fail(f"{METADATA}: expected {N} rows, got {len(meta)}")
        return False

    for col in REQUIRED_COLUMNS_META:
        if col not in meta.columns:
            _fail(f"{METADATA}: missing column '{col}'")
            return False

    try:
        with open(scaler_path, encoding="utf-8") as f:
            scaler = json.load(f)
    except Exception as exc:
        _fail(f"{SCALER_STATS}: {exc}")
        return False

    for key in ("train_min", "train_max", "horizon", "normalization_formula"):
        if key not in scaler:
            _fail(f"{SCALER_STATS}: missing key '{key}'")
            return False

    try:
        tmin = float(scaler["train_min"])
        tmax = float(scaler["train_max"])
        sh = int(scaler["horizon"])
    except Exception as exc:
        _fail(f"{SCALER_STATS}: invalid numeric fields ({exc})")
        return False

    if not (tmax > tmin):
        _fail(f"{SCALER_STATS}: expected train_max > train_min ({tmax} vs {tmin})")
        return False
    if sh != horizon:
        _fail(f"{SCALER_STATS}: horizon {sh} does not match --horizon {horizon}")
        return False

    for name in TRAJECTORY_ALL:
        arr = traj_dfs[name]["value"].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(arr).all():
            bad = int((~np.isfinite(arr)).sum())
            _fail(f"{name}: {bad} non-finite entries")
            return False

    if not np.isfinite(weights_df["value"].to_numpy(dtype=np.float64, copy=False)).all():
        bad = int((~np.isfinite(weights_df["value"].to_numpy(dtype=np.float64))).sum())
        _fail(f"{WEIGHTS}: {bad} non-finite entries")
        return False

    for name in TRAJECTORY_NORM_FILES:
        arr = traj_dfs[name]["value"].to_numpy(dtype=np.float64, copy=False)
        lo, hi = float(arr.min()), float(arr.max())
        if lo < -BOUND_TOL or hi > 1.0 + BOUND_TOL:
            _fail(
                f"{name}: normalized values outside [0, 1] ± {BOUND_TOL}: "
                f"min={lo:g}, max={hi:g}"
            )
            return False

    train_raw_mat = (
        traj_dfs["train_y_factual_raw.csv"]["value"].to_numpy(dtype=np.float64).reshape(N, horizon)
    )
    cf_raw_mat = (
        traj_dfs["true_y_counterfactual_raw.csv"]["value"]
        .to_numpy(dtype=np.float64)
        .reshape(N, horizon)
    )

    meta_yf = meta["y_factual_terminal"].to_numpy(dtype=np.float64, copy=False)
    meta_yc = meta["y_counterfactual_terminal"].to_numpy(dtype=np.float64, copy=False)

    for i in range(N):
        if abs(float(train_raw_mat[i, -1]) - float(meta_yf[i])) > TERMINAL_ATOL:
            _fail(
                f"sample {i}: train_y_factual_raw terminal vs y_factual_terminal mismatch "
                f"({train_raw_mat[i, -1]:g} vs {meta_yf[i]:g})"
            )
            return False
        if abs(float(cf_raw_mat[i, -1]) - float(meta_yc[i])) > TERMINAL_ATOL:
            _fail(
                f"sample {i}: true_y_counterfactual_raw terminal vs "
                f"y_counterfactual_terminal mismatch ({cf_raw_mat[i, -1]:g} vs {meta_yc[i]:g})"
            )
            return False

    def _numeric_binary(series: pd.Series, col: str) -> Optional[np.ndarray]:
        v = pd.to_numeric(series, errors="coerce")
        if v.isna().any():
            _fail(f"{METADATA}: {col} has non-numeric values")
            return None
        arr = v.values.astype(np.float64, copy=False)
        if not np.logical_or(arr == 0.0, arr == 1.0).all():
            uniq = sorted(set(v.unique().tolist()))
            _fail(f"{METADATA}: {col} must be in {{0,1}}; saw {uniq}")
            return None
        return arr

    af_arr = _numeric_binary(meta["a_factual"], "a_factual")
    ac_arr = _numeric_binary(meta["a_counterfactual"], "a_counterfactual")
    if af_arr is None or ac_arr is None:
        return False

    if not np.allclose(ac_arr + af_arr, 1.0, rtol=1e-9, atol=1e-9):
        _warn(
            f"{METADATA}: a_counterfactual is not strictly 1 - a_factual on all rows "
            "(check treatment coding)."
        )

    cond_train = traj_dfs["cond_hybrid_train_norm.csv"]["value"].to_numpy(dtype=np.float64)
    cond_sample = traj_dfs["cond_hybrid_sample_norm.csv"]["value"].to_numpy(dtype=np.float64)
    if np.array_equal(cond_train, cond_sample) or np.allclose(
        cond_train, cond_sample, rtol=HYBRID_WARN_RTOL, atol=HYBRID_WARN_ATOL
    ):
        _warn(
            "cond_hybrid_train_norm.csv and cond_hybrid_sample_norm.csv are identical or "
            "np.allclose; factual- vs counterfactual-policy hybrids usually differ."
        )

    flat_train_norm = traj_dfs["train_y_factual_norm.csv"]["value"].to_numpy(dtype=np.float64)
    flat_expert_f = traj_dfs["expert_y_f_norm.csv"]["value"].to_numpy(dtype=np.float64)
    flat_cf_norm = traj_dfs["true_y_counterfactual_norm.csv"]["value"].to_numpy(dtype=np.float64)
    flat_expert_c = traj_dfs["expert_y_c_norm.csv"]["value"].to_numpy(dtype=np.float64)

    if np.allclose(flat_train_norm, flat_expert_f, rtol=NORM_LEAK_RTOL, atol=NORM_LEAK_ATOL):
        _fail(
            "Leakage guard: expert_y_f_norm.csv too close to train_y_factual_norm.csv "
            f"(np.allclose rtol={NORM_LEAK_RTOL}, atol={NORM_LEAK_ATOL})."
        )
        return False

    if np.allclose(flat_cf_norm, flat_expert_c, rtol=NORM_LEAK_RTOL, atol=NORM_LEAK_ATOL):
        _fail(
            "Leakage guard: expert_y_c_norm.csv too close to true_y_counterfactual_norm.csv "
            f"(np.allclose rtol={NORM_LEAK_RTOL}, atol={NORM_LEAK_ATOL})."
        )
        return False

    print("PASS: our_covid data checks succeeded.")
    print(f"  data_dir : {data_dir.resolve()}")
    print(f"  N        : {N}")
    print(f"  H        : {horizon}")
    print(
        f"  train_y_factual_raw range     : [{float(train_raw_mat.min()):.6g}, "
        f"{float(train_raw_mat.max()):.6g}]"
    )
    print(
        f"  train_y_factual_norm range    : [{float(flat_train_norm.min()):.6g}, "
        f"{float(flat_train_norm.max()):.6g}]"
    )
    print(
        "  a_counterfactual == 1 - a_factual: "
        f"{np.allclose(ac_arr + af_arr, 1.0, rtol=1e-9, atol=1e-9)}"
    )
    n0 = int((af_arr == 0).sum())
    n1 = int((af_arr == 1).sum())
    print(f"  a_factual distribution       : {{0: {n0}, 1: {n1}}}")

    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate unsplit our_covid or multi-folder our_covid_split bundles."
    )
    parser.add_argument(
        "--mode",
        choices=("bundle", "split"),
        default="bundle",
        help="bundle: Data/datasets/our_covid. split: train/val/test under our_covid_split.",
    )
    parser.add_argument(
        "--split_bundle_dir",
        type=Path,
        default=None,
        help="Root with split_indices.json + train,val,test (default: Data/datasets/our_covid_split)",
    )
    parser.add_argument(
        "--split_config",
        action="append",
        default=None,
        help="Additional YAML files for leakage / feature_size scan (repeat flag)",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help=(
            "Unsplit folder with our_covid CSVs "
            "(default: Data/datasets/our_covid or covid-19/Data/datasets/our_covid)"
        ),
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=30,
        help="Forecast horizon H; trajectory rows divisible by H; match scaler horizon",
    )
    args = parser.parse_args()

    if args.horizon < 1:
        _fail("--horizon must be positive")
        return 1

    if args.mode == "split":
        bundle_root = resolve_split_bundle_dir(args.split_bundle_dir)
        if bundle_root.exists() is False:
            _fail(f"Missing split bundle dir: {bundle_root.resolve()}")
            return 1
        extra_cfg = (
            [Path(p) for p in args.split_config]
            if args.split_config is not None
            else None
        )
        return 0 if validate_split(bundle_root, args.horizon, extra_cfg) else 1

    data_dir = resolve_data_dir(args.data_dir)
    if data_dir.exists() is False:
        _fail(f"Missing data dir: {data_dir.resolve()} (create or pass --data_dir)")
        return 1
    if not validate(data_dir, args.horizon):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
