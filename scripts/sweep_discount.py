"""Compare exact delivery metrics over discount factors."""

import argparse
import json
from pathlib import Path

import torch

from dynacast.cli import load_config
from dynacast.environment import DeliverySCM
from dynacast.tabular import solve_delivery

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", type=Path, default=Path("configs/dynacast-delivery.yaml"))
parser.add_argument("--discounts", type=float, nargs="+", default=[0.8, 0.9, 0.95])
args = parser.parse_args()
torch.set_num_threads(1)
env = DeliverySCM(load_config(args.config, smoke=False)[0])
print(json.dumps([solve_delivery(env, gamma) for gamma in args.discounts], indent=2))
