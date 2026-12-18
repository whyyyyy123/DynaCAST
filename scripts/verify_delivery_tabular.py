"""Check the exact physical-state quotient of the finite delivery environment."""

import json
from pathlib import Path

import torch

from dynacast.cli import load_config
from dynacast.environment import DeliverySCM
from dynacast.tabular import solve_delivery


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    cfg, _ = load_config(root / "configs/dynacast-delivery.yaml", smoke=True)
    env = DeliverySCM(cfg)
    record = solve_delivery(env)
    output = root / "outputs/verification/delivery_tabular.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
