# DynaCAST

**DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents**

DynaCAST learns persistent agent state from controlled changes to destinations, physical conditions and routes. A compact Transformer encodes observable events. Four tokens each represent the goal, world and plan. At deployment the agent updates these tokens after each action and observation. Simulator resets are confined to training and diagnostics.

## Quick check

Use Python 3.11 or newer with PyTorch. Run from the repository root.

```bash
python -m pip install -e '.[dev]'
bash scripts/verify.sh
```

The check runs the tests, takes two updates per stage, reloads the checkpoint, exports the control library and solves the finite operator. The generated files are in `outputs/check` and `outputs/verification`. The exact solver uses physical successors directly, including the hidden lock bit. It checks symmetry, zero diagonal, triangle inequalities, Bellman residual and value bounds for a fixed policy and the optimal identity-intervention agent.

## Training and evaluation

```bash
source scripts/env.sh
python -m dynacast.cli --config configs/dynacast-delivery.yaml --output-dir outputs/delivery
python -m dynacast.cli --checkpoint outputs/delivery/model.pt
```

Use `--device cuda` to select a device explicitly. The YAML sets batch sizes, continuation count, rollout depth and optimizer settings. The training command writes `model.pt` with its configuration and `metrics.json` with evaluation diagnostics. Checkpoint evaluation uses the same held-out seed. To run on a cluster, activate the installed environment and submit `sbatch scripts/train_dynacast.slurm` from the project root. Set `RUN_OUTPUT` to direct checkpoints to scratch storage.

## Delivery controls

A state consists of a requested destination, physical location, key and lock bits, and a route directive. The courier can inspect the key cabinet, unlock the gate, move or deliver. Inspection obtains the key and reveals the lock. A gated shortcut and an open detour share a destination. Identity, destination replacement, lock toggling and route switching cross with the four action classes. Each class binds deterministically to the current task entities.

The default environment has 72 physical states and 16 controls. Histories encode the observable destination, visible world information, route and previous action with independent distractor tokens. Two states can have identical observations and different move feasibility. The direct encoder and recurrent modules receive observations only.

## Training stages

1. **Factual learning** fits the action policy, typed readouts, effect prediction and recurrent action prediction.
2. **Metric learning** freezes the policy head. Each control induces paired continuation samples. Two log-domain Sinkhorn solves use the global signal and EMA successor costs. The learner evaluates unregularized costs under these couplings and selects a single maximizing control. Success maps to G, feasibility and mutation to W, and route response to P. Their component weights are 1/4, 1/2 and 1/4. The same witness supervises all three components. Development batches set the loss scales and coupling temperature. Recurrent consistency compares tokens, policy distributions and distances on factual and spliced transitions.
3. **Policy learning** freezes the representation and applies clipped group-relative policy updates to recurrent delivery trajectories. The evaluation reports closed-loop delivery success separately from single-action agreement.

The finite environment uses exhaustive control enumeration and the one-step EMA Bellman backup. The depth setting controls executable splice alignment and policy rollouts. The scripts target this environment and compact backbone.

## Inspect a checkpoint

```bash
source scripts/env.sh
python scripts/analyze_checkpoint.py outputs/check/model.pt --samples 2 4 8
python scripts/sweep_discount.py --discounts 0.8 0.9 0.95
```

The checkpoint report pairs each physical state with all four reset families using identical observation noise. It reports action changes and register distances, then measures component errors and maximizing-control frequencies on the same state pairs at each sample count. The identity row measures the response to an unchanged observation. The discount sweep solves the finite model independently of the trained encoder.
