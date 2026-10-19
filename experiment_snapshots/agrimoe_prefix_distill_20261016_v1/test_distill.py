"""CPU contract tests for the prefix-distillation entry point.

The entry point is loaded directly from this directory so these tests do not
initialize the project, a model, a dataset, or CUDA.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import torch


_ENTRY = Path(__file__).with_name("run_distill.py")
_SPEC = importlib.util.spec_from_file_location("agrimoe_prefix_distill_entry", _ENTRY)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover - importlib guard
    raise ImportError(f"cannot load entry point: {_ENTRY}")
_ENTRY_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ENTRY_MODULE)


class RelativeMSETest(unittest.TestCase):
    def test_is_normalized_per_sample_not_over_the_batch(self) -> None:
        # Sample 0 has ratio 1; sample 1 has ratio 4. A batch-wide reduction
        # would not return these two independent values.
        student = torch.tensor([[[2.0], [4.0]], [[5.0], [5.0]]])
        teacher = torch.zeros_like(student)
        initial = torch.tensor([[[1.0], [2.0]], [[1.0], [1.0]]])
        mask = torch.ones(2, 2)

        result = _ENTRY_MODULE.relative_mse(student, teacher, initial, mask)

        self.assertEqual(tuple(result.shape), (2,))
        torch.testing.assert_close(result, torch.tensor([4.0, 25.0]))

    def test_padding_is_ignored(self) -> None:
        student = torch.tensor([[[2.0], [99.0], [-77.0]]])
        teacher = torch.zeros_like(student)
        initial = torch.ones_like(student)
        mask = torch.tensor([[1.0, 0.0, 0.0]])

        result = _ENTRY_MODULE.relative_mse(student, teacher, initial, mask)

        torch.testing.assert_close(result, torch.tensor([4.0]))

    def test_only_student_receives_gradient(self) -> None:
        student = torch.tensor([[[2.0], [3.0]]], requires_grad=True)
        teacher = torch.zeros_like(student)
        initial = torch.ones_like(student)
        mask = torch.ones(1, 2)

        result = _ENTRY_MODULE.relative_mse(student, teacher, initial, mask)
        result.sum().backward()

        self.assertIsNotNone(student.grad)
        self.assertFalse(teacher.requires_grad)
        self.assertFalse(initial.requires_grad)

    def test_requires_grad_on_teacher_or_initial_is_rejected(self) -> None:
        student = torch.ones(1, 1, 1, requires_grad=True)
        mask = torch.ones(1, 1)
        teacher = torch.zeros_like(student, requires_grad=True)
        initial = torch.ones_like(student)
        with self.assertRaises(ValueError):
            _ENTRY_MODULE.relative_mse(student, teacher, initial, mask)

        teacher = torch.zeros_like(student)
        initial = torch.ones_like(student, requires_grad=True)
        with self.assertRaises(ValueError):
            _ENTRY_MODULE.relative_mse(student, teacher, initial, mask)

    def test_nonfinite_inputs_are_rejected(self) -> None:
        student = torch.tensor([[[float("nan")]]], requires_grad=True)
        teacher = torch.zeros_like(student)
        initial = torch.ones_like(student)
        mask = torch.ones(1, 1)
        with self.assertRaises(ValueError):
            _ENTRY_MODULE.relative_mse(student, teacher, initial, mask)

        teacher = torch.tensor([[[float("inf")]]])
        with self.assertRaises(ValueError):
            _ENTRY_MODULE.relative_mse(torch.ones_like(teacher, requires_grad=True), teacher, initial, mask)

    def test_all_masked_sample_is_rejected(self) -> None:
        student = torch.ones(1, 2, 1, requires_grad=True)
        teacher = torch.zeros_like(student)
        initial = torch.ones_like(student)
        with self.assertRaises(ValueError):
            _ENTRY_MODULE.relative_mse(student, teacher, initial, torch.zeros(1, 2))

    def test_zero_baseline_is_rejected(self) -> None:
        student = torch.ones(1, 1, 1, requires_grad=True)
        teacher = torch.zeros_like(student)
        initial = torch.zeros_like(student)
        with self.assertRaises(ValueError):
            _ENTRY_MODULE.relative_mse(student, teacher, initial, torch.ones(1, 1))


class AdditionalContractTest(unittest.TestCase):
    def test_shapes_and_binary_masks(self):
        x = torch.ones(1, 2, 3)
        for mask in (torch.ones(1, 3), torch.full((1, 2), .5)):
            with self.assertRaises(ValueError):
                _ENTRY_MODULE.relative_mse(x, x * 0, x, mask)
        with self.assertRaises(ValueError):
            _ENTRY_MODULE.relative_mse(x, torch.zeros(1, 2, 2), x, torch.ones(1, 2))

    def test_masked_positions_have_zero_gradient(self):
        x = torch.ones(1, 2, 3, requires_grad=True)
        _ENTRY_MODULE.relative_mse(x, torch.zeros_like(x), x.detach().clone(),
                                  torch.tensor([[1., 0.]])).sum().backward()
        self.assertTrue(torch.equal(x.grad[:, 1], torch.zeros_like(x.grad[:, 1])))
        self.assertGreater(float(x.grad[:, 0].abs().sum()), 0.)

    def test_simple_optimizer_reduces_loss(self):
        x = torch.nn.Parameter(torch.ones(2, 2, 3))
        initial, teacher, mask = x.detach().clone(), torch.zeros_like(x), torch.ones(2, 2)
        optimizer = torch.optim.AdamW([x], lr=.1, weight_decay=0.)
        before = float(_ENTRY_MODULE.relative_mse(x, teacher, initial, mask).mean())
        for _ in range(3):
            optimizer.zero_grad()
            _ENTRY_MODULE.relative_mse(x, teacher, initial, mask).mean().backward()
            optimizer.step()
        self.assertLess(float(_ENTRY_MODULE.relative_mse(x, teacher, initial, mask).mean()), before)


class GateTest(unittest.TestCase):
    @staticmethod
    def _after(correct: float = 0.75, zero: float = 0.50, wrong: float = 0.50):
        # Keep the other reported metrics finite and neutral; the promotion
        # thresholds are defined in terms of crop_accuracy.
        return {
            "correct": {"crop_accuracy": correct, "free_em": 0.0},
            "zero_visual": {"crop_accuracy": zero, "free_em": 0.0},
            "wrong_visual": {"crop_accuracy": wrong, "free_em": 0.0},
        }

    @staticmethod
    def _audit(**overrides):
        audit = {
            "finite": True,
            "active_changed": True,
            "frozen_invariant": True,
            "exact_budget": True,
        }
        audit.update(overrides)
        return audit

    def test_all_thresholds_and_audit_equalities_pass(self) -> None:
        result = _ENTRY_MODULE.gate(self._after(), 0.5, self._audit())

        self.assertEqual(set(result), {"passed", "checks", "diagnostic_only", "promote"})
        self.assertTrue(result["passed"])
        self.assertIsInstance(result["diagnostic_only"], bool)
        self.assertFalse(result["promote"])

    def test_each_numeric_gate_failure_fails(self) -> None:
        cases = (
            (self._after(), 0.500001),  # prefix ratio is too large
            (self._after(correct=0.749999), 0.5),
            (self._after(zero=0.500001), 0.5),
            (self._after(wrong=0.500001), 0.5),
        )
        for after, ratio in cases:
            with self.subTest(after=after, ratio=ratio):
                self.assertFalse(_ENTRY_MODULE.gate(after, ratio, self._audit())["passed"])

    def test_each_audit_failure_fails(self) -> None:
        for field in ("finite", "active_changed", "frozen_invariant", "exact_budget"):
            with self.subTest(field=field):
                result = _ENTRY_MODULE.gate(
                    self._after(), 0.5, self._audit(**{field: False})
                )
                self.assertFalse(result["passed"])


class BudgetAndScopeTest(unittest.TestCase):
    def test_fixed_budget_and_its_arithmetic(self) -> None:
        expected = {
            "optimizer_updates": 32,
            "backward_calls": 64,
            "training_stage2_sample_forwards": 128,
            "prefix_measurement_stage2_sample_forwards": 8,
            "candidate_teacher_forced_sample_forwards": 192,
            "candidate_prefix_sample_forwards": 24,
            "fresh_generations": 24,
            "stage2_sample_forwards_upper_bound": 184,
            "training_teacher_forced_sample_forwards": 0,
            "old_probe_forwards": 0,
        }
        self.assertEqual(_ENTRY_MODULE.BUDGET, expected)
        self.assertEqual(
            expected["stage2_sample_forwards_upper_bound"],
            expected["training_stage2_sample_forwards"]
            + expected["prefix_measurement_stage2_sample_forwards"]
            + expected["candidate_prefix_sample_forwards"]
            + expected["fresh_generations"],
        )
        self.assertEqual(expected["optimizer_updates"] * 2, expected["backward_calls"])

    def test_scope_is_non_promoting_and_has_no_extra_stages(self) -> None:
        self.assertEqual(
            _ENTRY_MODULE.SCOPE,
            {
                "promote": False,
                "sft_started": False,
                "data_expansion_started": False,
                "automatic_retry": False,
                "train_only": True,
                "formal_test_used": False,
                "native_references_read": False,
                "independent_confirmation": False,
            },
        )


if __name__ == "__main__":
    unittest.main()
