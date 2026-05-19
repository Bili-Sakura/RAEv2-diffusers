#!/usr/bin/env python3
"""Convert RAEv2 stage-2 checkpoints into a Diffusers-style pipeline directory."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from _register_raev2_diffusers import register_raev2_diffusers

register_raev2_diffusers()

try:
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file
except Exception:  # pragma: no cover
    safe_load_file = None
    safe_save_file = None

from raev2_diffusers.models.transformers.transformer_ddt import DiTwDDTHeadIG
from raev2_diffusers.schedulers.scheduling_flow_match_rae import RAEV2FlowMatchScheduler


def _load_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    if checkpoint_path.endswith(".safetensors"):
        if safe_load_file is None:
            raise ImportError("Install safetensors to convert .safetensors checkpoints.")
        state_dict = safe_load_file(checkpoint_path, device="cpu")
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict):
            for key in ("state_dict", "model", "module", "ema"):
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict = state_dict[key]
                    break
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("model.", "module.", "transformer."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def _save_config(output_dir: Path, config: Dict[str, Any]):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _save_weights(output_dir: Path, state_dict: Dict[str, torch.Tensor], safe_serialization: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        if safe_save_file is None:
            raise ImportError("Install safetensors or pass --no-safe-serialization.")
        safe_save_file(state_dict, str(output_dir / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    else:
        torch.save(state_dict, output_dir / "diffusion_pytorch_model.bin")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert an RAEv2 stage-2 checkpoint to a Diffusers pipeline directory.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True, help="Training YAML used to build the transformer config.")
    parser.add_argument("--safe-serialization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-load", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    from omegaconf import OmegaConf

    from configs.stage2 import Stage2Config

    config: Stage2Config = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(Stage2Config), OmegaConf.load(args.config))
    )
    config.post_process()

    output_dir = Path(args.output)
    transformer_dir = output_dir / "transformer"
    scheduler_dir = output_dir / "scheduler"

    state_dict = _load_state_dict(args.checkpoint)
    transformer_config = {
        "_class_name": "DiTwDDTHeadIG",
        **config.stage_2.params,
    }

    if args.check_load:
        model = DiTwDDTHeadIG(**config.stage_2.params)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print("Missing keys:", missing)
            print("Unexpected keys:", unexpected)
            raise SystemExit(1)

    _save_config(transformer_dir, transformer_config)
    _save_weights(transformer_dir, state_dict, args.safe_serialization)
    _save_config(
        scheduler_dir,
        {
            "_class_name": "RAEV2FlowMatchScheduler",
            "prediction": config.transport.prediction,
            "time_dist_type": config.transport.time_dist_type,
            "time_dist_shift": 1.0,
            "t_eps": config.transport.t_eps,
        },
    )

    model_index = {
        "_class_name": "RAEV2Pipeline",
        "_diffusers_version": "0.36.0",
        "scheduler": ["diffusers", "RAEV2FlowMatchScheduler"],
        "transformer": ["diffusers", "DiTwDDTHeadIG"],
        "autoencoder": ["diffusers", "RAEModel"],
    }
    with open(output_dir / "model_index.json", "w", encoding="utf-8") as handle:
        json.dump(model_index, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"Saved Diffusers-style RAEv2 pipeline to {output_dir}")


if __name__ == "__main__":
    main()
