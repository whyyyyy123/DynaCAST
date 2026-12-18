"""Export the actual finite controls used by the delivery example."""

from dataclasses import asdict
import json
from pathlib import Path

from dynacast.cli import load_config
from dynacast.environment import DeliverySCM


root = Path(__file__).resolve().parents[1]
config, training = load_config(root / "configs/dynacast-delivery.yaml", smoke=True)
environment = DeliverySCM(config)
record = {
    "scope": "DeliverySCM",
    "environment": asdict(config),
    "seed": training.seed,
    "controls": [
        {
            "intervention": control.intervention.name,
            "action_class": control.action_class.name,
            "bindings": [
                {
                    "value": ["key cabinet", "gate", "goal via active route", "goal"][
                        control.action_class
                    ],
                    "probability": 1.0,
                }
            ],
        }
        for control in environment.controls
    ],
    "binding_semantics": "Frozen history-dependent singleton bindings",
    "signal_partition": environment.signal_partition.tolist(),
    "component_weights": [0.25, 0.5, 0.25],
}
output = root / "outputs/verification/delivery_controls.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
