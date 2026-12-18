"""Measure intervention response and continuation sample sensitivity."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from dynacast.checkpoint import load_model
from dynacast.config import TrainingConfig
from dynacast.diagnostics import intervention_responses, residual_profile
from dynacast.environment import DeliverySCM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--samples", type=int, nargs="+", default=[4, 8, 16])
    args = parser.parse_args()
    model, environment, record = load_model(args.checkpoint)
    config = TrainingConfig(**record["training_config"])
    env = DeliverySCM(environment)
    seed = config.seed + 3
    result = {
        "responses": intervention_responses(model, env, seed),
        "continuations": {
            n: residual_profile(model, env, replace(config, continuations=n), seed)
            for n in args.samples
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
