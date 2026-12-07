"""Strict loading of BPHC inference weights and their fixed source reference."""
from __future__ import annotations

import hashlib
import inspect
import io
import json
from pathlib import Path

import numpy as np
import torch

from .basis import load_basis_json
from .model import BPHCModel

ROOT = Path(__file__).resolve().parents[1]
TABLE_CHANNELS = {"pan_q": 1, "lms_q": 4, "yb_q": 4}
TABLE_PREFIX = "gamma_selector.rank_evidence."


def _read_checkpoint(path, device):
    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(path, map_location=device, weights_only=True)

    # Older readers may only unpickle exact, published bytes from this release.
    manifest = json.loads((ROOT / "FILE_SHA256.json").read_text(encoding="utf-8"))
    published = {f"checkpoints/seed{s}/best.pth" for s in (123, 456, 789)}
    trusted = {row["sha256"] for row in manifest if row["path"] in published}
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() not in trusted:
        raise ValueError("Unknown checkpoint: use PyTorch with weights_only support")
    return torch.load(io.BytesIO(data), map_location=device)


def _original_config(args):
    # Only inference hyperparameters are read. Archived file paths are ignored.
    if args["gamma_mode"] != "du_selector_fallback":
        raise ValueError("Expected a reported BPHC selector checkpoint")
    return {
        "hidden_channels": args["adapter_channels"], "num_blocks": args["adapter_blocks"],
        "rho": args["stable_max_offset"], "temperature": args["gate_temperature"],
        "gamma_mode": "selector_fallback", "use_rank_features": True,
        "rank_target": "uniform", "K": 13, "Q": 256,
        **{key: args[key] for key in (
            "basis_mode", "basis_scale", "residual_bound", "center_init_bias",
            "init_gamma", "gamma_min", "gamma_max", "gamma_safe",
            "gamma_selector_hidden", "gamma_selector_dropout", "unknown_gamma_mode",
        )},
    }


def build_model_from_checkpoint(checkpoint, device="cpu", *, basis_json=None,
                                rank_stats=None, quantile_stats=None):
    if checkpoint.get("format") == "bphc_public_v1":
        config = checkpoint["config"]
    elif "format" not in checkpoint and "args" in checkpoint:
        config = _original_config(checkpoint["args"])
    else:
        raise ValueError("Unsupported BPHC checkpoint format")
    if config["K"] != 13 or config["Q"] != 256 or config["basis_mode"] != "sensor_prior":
        raise ValueError("The released model requires a 13-vector basis and 256 quantiles")
    if (not config["use_rank_features"] or config["gamma_mode"] != "selector_fallback"
            or config["residual_bound"] != 1 or config["gamma_min"] != 0
            or config["gamma_max"] != 0.08 or not 0 <= config["gamma_safe"] <= config["gamma_max"]):
        raise ValueError("Invalid bounded-gain configuration")

    basis = Path(basis_json) if basis_json else ROOT / "artifacts" / "sensor_prior_basis_K13.json"
    vectors = load_basis_json(basis)
    if vectors.shape != (13, 2) or (vectors[0] != 0).any():
        raise ValueError("Expected 13 (dx, dy) vectors beginning with (0, 0)")

    state = dict(checkpoint["model"])
    tables = {}
    for name, channels in TABLE_CHANNELS.items():
        key = TABLE_PREFIX + name
        archived = "gamma_selector.unipan." + name
        if archived in state:
            if key in state:
                raise ValueError(f"Duplicate quantile buffer: {name}")
            state[key] = state.pop(archived)
        value = state.get(key)
        if not isinstance(value, torch.Tensor) or value.shape != (channels, 256) or value.dtype != torch.float32:
            raise ValueError(f"Missing or invalid checkpoint buffer: {key}")
        tables[name] = value

    if rank_stats is not None and quantile_stats is not None:
        raise ValueError("Specify only one external quantile table file")
    external = rank_stats if rank_stats is not None else quantile_stats
    if external is not None:
        with np.load(external, allow_pickle=False) as reference:
            for name in TABLE_CHANNELS:
                tables[name] = torch.from_numpy(reference[name])
                state[TABLE_PREFIX + name] = tables[name]

    model = BPHCModel(
        num_backbones=len(checkpoint["source_names"]),
        hidden_channels=config["hidden_channels"], num_blocks=config["num_blocks"],
        max_offset=config["rho"], gate_temperature=config["temperature"],
        basis_mode=config["basis_mode"], basis_scale=config["basis_scale"],
        basis_json=str(basis), residual_bound=config["residual_bound"],
        center_init_bias=config["center_init_bias"], init_gamma=config["init_gamma"],
        unknown_gamma_mode=config["unknown_gamma_mode"], gamma_mode=config["gamma_mode"],
        gamma_min=config["gamma_min"], gamma_max=config["gamma_max"], gamma_safe=config["gamma_safe"],
        gamma_selector_hidden=config["gamma_selector_hidden"],
        gamma_selector_dropout=config["gamma_selector_dropout"],
        use_rank_features=config["use_rank_features"], rank_target=config["rank_target"],
        rank_tables=tables,
    ).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_bphc_checkpoint(path, device="cpu", *, basis_json=None, rank_stats=None, quantile_stats=None):
    checkpoint = _read_checkpoint(path, device)
    model = build_model_from_checkpoint(checkpoint, device, basis_json=basis_json,
                                        rank_stats=rank_stats, quantile_stats=quantile_stats)
    return model, checkpoint
