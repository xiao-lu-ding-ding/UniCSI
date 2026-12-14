import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from module.training.trainer import PlannedStopCallback
from scripts.check_lpft_gate import evaluate_gate


def _write_gate_checkpoint(tmp_path, *, initial=0.67, gate=0.55):
    checkpoint = tmp_path / "checkpoint-200"
    checkpoint.mkdir()
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_bytes(b"present")
    state = {
        "log_history": [
            {"step": 0, "eval_probe_w_raw_acc": initial},
            {"step": 200, "eval_probe_w_raw_acc": gate},
        ]
    }
    (checkpoint / "trainer_state.json").write_text(json.dumps(state))


class ScientificHealthGateTest(unittest.TestCase):
    def test_planned_stop_forces_log_eval_save_without_changing_schedule(self):
        callback = PlannedStopCallback(200)
        control = SimpleNamespace(
            should_log=False,
            should_evaluate=False,
            should_save=False,
            should_training_stop=False,
        )
        state = SimpleNamespace(global_step=199, is_local_process_zero=False)

        callback.on_step_end(SimpleNamespace(), state, control)
        self.assertFalse(control.should_training_stop)

        state.global_step = 200
        callback.on_step_end(SimpleNamespace(), state, control)
        self.assertTrue(control.should_log)
        self.assertTrue(control.should_evaluate)
        self.assertTrue(control.should_save)
        self.assertTrue(control.should_training_stop)

    def test_gate_passes_with_healthy_handoff_and_early_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_gate_checkpoint(tmp_path)
            result = evaluate_gate(
                tmp_path,
                gate_step=200,
                metric="eval_probe_w_raw_acc",
                baseline=0.6703,
                initial_max_drop=0.03,
                gate_max_drop=0.15,
            )
        self.assertEqual(result["status"], "pass")

    def test_gate_fails_on_step_zero_handoff_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_gate_checkpoint(tmp_path, initial=0.12)
            result = evaluate_gate(
                tmp_path,
                gate_step=200,
                metric="eval_probe_w_raw_acc",
                baseline=0.6703,
                initial_max_drop=0.03,
                gate_max_drop=0.15,
            )
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["checks"]["initial_handoff_ok"])

    def test_gate_rejects_non_resumable_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_gate_checkpoint(tmp_path)
            (tmp_path / "checkpoint-200" / "scheduler.pt").unlink()
            with self.assertRaisesRegex(ValueError, "exact-resume"):
                evaluate_gate(
                    tmp_path,
                    gate_step=200,
                    metric="eval_probe_w_raw_acc",
                    baseline=0.6703,
                    initial_max_drop=0.03,
                    gate_max_drop=0.15,
                )


if __name__ == "__main__":
    unittest.main()
