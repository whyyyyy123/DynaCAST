from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from dynacast.checkpoint import load_model
from dynacast.config import EnvironmentConfig, TrainingConfig
from dynacast.environment import DeliverySCM
from dynacast.evaluation import evaluate
from dynacast.train import resolve_device, train


def load_config(path: Path, smoke: bool) -> tuple[EnvironmentConfig, TrainingConfig]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    environment = EnvironmentConfig(**raw.get("environment", {}))
    training_values = dict(raw.get("training", {}))
    if smoke:
        training_values.update(
            stage1_steps=2,
            stage2_steps=2,
            stage3_steps=2,
            batch_size=4,
            pair_batch_size=4,
            continuations=2,
            device="cpu",
        )
    training = TrainingConfig(**training_values)
    environment.validate()
    training.validate()
    return environment, training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train DynaCAST on an executable-intervention adapter"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/dynacast-delivery.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dynacast"))
    parser.add_argument("--checkpoint", type=Path, help="evaluate an existing checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.checkpoint:
        model, environment, payload = load_model(args.checkpoint, args.device)
        generator = torch.Generator().manual_seed(payload["training_config"]["seed"] + 2)
        metrics = evaluate(
            model,
            DeliverySCM(environment),
            generator,
            resolve_device(args.device),
            TrainingConfig(**payload["training_config"]),
        )
        print(json.dumps(metrics, indent=2))
        return
    environment, training = load_config(args.config, args.smoke)
    if args.device != "auto":
        from dataclasses import replace

        training = replace(training, device=args.device)
    result = train(environment, training, args.output_dir)
    print(json.dumps(result["evaluation"], indent=2))


if __name__ == "__main__":
    main()
