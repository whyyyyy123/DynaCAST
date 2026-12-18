from __future__ import annotations

from pathlib import Path

import torch

from dynacast.config import EnvironmentConfig
from dynacast.model import DynaCAST
from dynacast.train import build_model, resolve_device


def load_model(
    path: Path, device: str = "auto"
) -> tuple[DynaCAST, EnvironmentConfig, dict[str, object]]:
    target_device = resolve_device(device)
    payload = torch.load(path, map_location=target_device, weights_only=True)
    environment = EnvironmentConfig(**payload["environment_config"])
    model = build_model(environment).to(target_device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, environment, payload
