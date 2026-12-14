#!/usr/bin/env python3
"""Validate an LP-FT early-stop checkpoint before formal resume.

The gate checks both handoff fidelity (step-0 accuracy) and early scientific
health (accuracy at the planned stop), plus the optimizer/scheduler files needed
for an exact resume.  It never launches or retries training.
"""

import argparse
import json
import math
from pathlib import Path


def _metric_at_step(log_history, metric, step, *, exact):
    candidates = []
    for record in log_history:
        if metric not in record or "step" not in record:
            continue
        record_step = int(record["step"])
        if (exact and record_step == step) or (not exact and record_step >= step):
            candidates.append((record_step, float(record[metric])))
    if not candidates:
        relation = "==" if exact else ">="
        raise ValueError(f"missing {metric!r} at step {relation} {step}")
    return min(candidates, key=lambda item: item[0])


def evaluate_gate(
    output_dir,
    *,
    gate_step,
    metric,
    baseline,
    initial_max_drop,
    gate_max_drop,
):
    output_dir = Path(output_dir)
    checkpoint = output_dir / f"checkpoint-{gate_step}"
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise ValueError(f"missing planned-stop trainer state: {state_path}")

    missing_resume_files = [
        name
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth")
        if not (checkpoint / name).is_file()
    ]
    if missing_resume_files:
        raise ValueError(
            f"checkpoint is not an exact-resume checkpoint; missing {missing_resume_files}"
        )

    state = json.loads(state_path.read_text())
    initial_step, initial_metric = _metric_at_step(
        state.get("log_history", []), metric, 0, exact=True
    )
    observed_step, gate_metric = _metric_at_step(
        state.get("log_history", []), metric, gate_step, exact=False
    )
    if observed_step != gate_step:
        raise ValueError(
            f"first gate metric is at step {observed_step}, expected exact step {gate_step}"
        )
    if not math.isfinite(initial_metric) or not math.isfinite(gate_metric):
        raise ValueError(
            f"non-finite metric: initial={initial_metric}, gate={gate_metric}"
        )

    initial_floor = baseline - initial_max_drop
    gate_floor = baseline - gate_max_drop
    checks = {
        "initial_handoff_ok": initial_metric >= initial_floor,
        "early_training_ok": gate_metric >= gate_floor,
        "resume_state_complete": True,
        "gate_best_tracking_disabled": (
            state.get("best_metric") is None
            and state.get("best_model_checkpoint") is None
        ),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "metric": metric,
        "baseline": baseline,
        "initial": {"step": initial_step, "value": initial_metric, "floor": initial_floor},
        "gate": {"step": observed_step, "value": gate_metric, "floor": gate_floor},
        "checkpoint": str(checkpoint),
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gate-step", type=int, required=True)
    parser.add_argument("--metric", default="eval_probe_w_raw_acc")
    parser.add_argument("--baseline", type=float, required=True)
    parser.add_argument("--initial-max-drop", type=float, default=0.03)
    parser.add_argument("--gate-max-drop", type=float, default=0.15)
    parser.add_argument("--write-json")
    args = parser.parse_args()

    try:
        result = evaluate_gate(
            args.output_dir,
            gate_step=args.gate_step,
            metric=args.metric,
            baseline=args.baseline,
            initial_max_drop=args.initial_max_drop,
            gate_max_drop=args.gate_max_drop,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = {"status": "error", "error": str(exc)}

    payload = json.dumps(result, indent=2, sort_keys=True)
    print(payload)
    if args.write_json:
        Path(args.write_json).write_text(payload + "\n")
    raise SystemExit(0 if result["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
