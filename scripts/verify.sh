#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
python -m pytest -q
python -m dynacast.cli --config configs/dynacast-delivery.yaml --output-dir outputs/check --smoke
python -m dynacast.cli --checkpoint outputs/check/model.pt --device cpu
python scripts/export_delivery_controls.py
python scripts/verify_delivery_tabular.py
