"""
Lightweight smoke test for our_covid ODE-Diff setup (config + loaders + model forward).

Run from the covid-19 directory:
  conda activate ode-diff && python smoke_test_our_covid.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)

from Data.build_dataloader import (  # noqa: E402
    build_dataloader,
    build_dataloader_cond,
    build_dataloader_weight,
)
from Utils.io_utils import instantiate_from_config, load_yaml_config  # noqa: E402


def main() -> None:
    config_path = _ROOT / "Config" / "our_covid_Ours.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config: {config_path}")

    config = load_yaml_config(str(config_path))

    # Match main.py loader expectations (output_dir cache for datasets).
    save_dir = _ROOT / "OUTPUT" / "_smoke_test_our_covid"
    save_dir.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        save_dir=str(save_dir),
        mode="infill",
        missing_ratio=0.0,
        pred_len=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print(
            "[smoke_test_our_covid] CUDA not available — running on CPU. "
            "Training in main.py uses .cuda(); this smoke test still validates shapes and forward."
        )
    print(f"[smoke_test_our_covid] device={device}")

    train_info = build_dataloader(config, args)
    cond_info = build_dataloader_cond(config, args)
    weight_info = build_dataloader_weight(config, args)

    data = next(iter(train_info["dataloader"]))
    data_a = next(iter(cond_info["dataloader"]))
    data_weight = next(iter(weight_info["dataloader"]))

    print(f"data.shape       = {tuple(data.shape)}")
    print(f"data_a.shape     = {tuple(data_a.shape)}")
    print(f"data_weight.shape = {tuple(data_weight.shape)}")

    seq_len = int(config["model"]["params"]["seq_length"])
    feat_size = int(config["model"]["params"]["feature_size"])
    if data.ndim != 3 or list(data.shape[1:]) != [seq_len, feat_size]:
        raise AssertionError(
            f"Expected data [*B*, {seq_len}, {feat_size}], got {tuple(data.shape)}"
        )
    if data_a.ndim != 3 or list(data_a.shape[1:]) != [seq_len, feat_size]:
        raise AssertionError(
            f"Expected data_a [*B*, {seq_len}, {feat_size}], got {tuple(data_a.shape)}"
        )
    dw = tuple(data_weight.shape)
    if len(dw) < 3 or dw[0] != data.shape[0]:
        raise AssertionError(
            f"Expected weight batch dim to match data (and rank >= 3 for [B,...]), "
            f"got data_weight {dw} vs data batch {data.shape[0]}"
        )

    model = instantiate_from_config(config["model"]).to(device)
    model.eval()

    with torch.no_grad():
        loss = model(
            data.to(device),
            data_a.to(device),
            data_weight.to(device),
            target=data.to(device),
        )

    assert loss.ndim == 0, f"loss should be scalar, got shape {tuple(loss.shape)}, value {loss!r}"
    assert torch.isfinite(loss).item(), f"loss is not finite: {loss!r}"

    print(f"loss = {loss.item():.6f}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
