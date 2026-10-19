"""CPU-only regression tests for the v1 -> v2 tiny.evaluate integration fix.

Inspect the real tiny signature and execute its connector evaluation helper
with CPU-only fakes. No real model, data, preparation, or training is loaded.
"""
from __future__ import annotations

import ast
import copy
from contextlib import nullcontext, redirect_stdout
import importlib.util
import inspect
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
V1 = OUTPUTS / "agrimoe_prefix_distill_20261016_v1/run_distill.py"
V2 = HERE / "run_distill.py"
TINY = OUTPUTS / "agrimoe_tiny_prefix_learnability_20261016_v1/run_probe.py"


def evaluate_calls(tree: ast.AST) -> list[ast.Call]:
    return sorted(
        (node for node in ast.walk(tree)
         if isinstance(node, ast.Call)
         and isinstance(node.func, ast.Attribute)
         and isinstance(node.func.value, ast.Name)
         and node.func.value.id == "tiny" and node.func.attr == "evaluate"),
        key=lambda node: node.lineno,
    )


def call_arguments(call: ast.Call) -> tuple[list[object], dict[str, object]]:
    """Resolve only literals; dynamic arguments are inert placeholders."""
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        raise AssertionError("unexpected starred evaluate arguments")
    if any(keyword.arg is None for keyword in call.keywords):
        raise AssertionError("unexpected expanded evaluate keyword arguments")

    def value(node: ast.AST) -> object:
        return node.value if isinstance(node, ast.Constant) else object()

    return ([value(arg) for arg in call.args],
            {keyword.arg: value(keyword.value) for keyword in call.keywords})


def dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def definition(tree: ast.Module, name: str) -> ast.AST:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return node
    raise AssertionError(f"missing definition: {name}")


class EvaluateIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v1 = ast.parse(V1.read_text(), filename=str(V1))
        cls.v2 = ast.parse(V2.read_text(), filename=str(V2))
        spec = importlib.util.spec_from_file_location("tiny_evaluate_signature_regression", TINY)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load tiny entry point: {TINY}")
        tiny = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tiny)
        cls.tiny = tiny
        cls.signature = inspect.signature(tiny.evaluate)

    def test_all_v2_calls_bind_to_real_signature(self) -> None:
        calls = evaluate_calls(self.v2)
        self.assertEqual(len(calls), 2)
        phases = []
        for call in calls:
            with self.subTest(line=call.lineno):
                args, kwargs = call_arguments(call)
                bound = self.signature.bind(*args, **kwargs)
                self.assertEqual(set(bound.arguments), set(self.signature.parameters))
                self.assertEqual(bound.arguments["arm"], "connector")
                keywords = {keyword.arg: keyword.value for keyword in call.keywords}
                for name in ("prefix", "mask"):
                    self.assertIn(name, keywords)
                    self.assertIsInstance(keywords[name], ast.Constant)
                    self.assertIsNone(keywords[name].value)
                    self.assertIsNone(bound.arguments[name])
                phases.append(bound.arguments["phase"])
        self.assertEqual(phases, ["before", "after"])

    def test_both_original_v1_calls_reproduce_missing_argument_typeerror(self) -> None:
        calls = evaluate_calls(self.v1)
        self.assertEqual(len(calls), 2)
        phases = []
        for call in calls:
            with self.subTest(line=call.lineno):
                args, kwargs = call_arguments(call)
                self.assertNotIn("prefix", kwargs)
                self.assertNotIn("mask", kwargs)
                with self.assertRaisesRegex(TypeError, "missing a required argument: 'prefix'"):
                    self.signature.bind(*args, **kwargs)
                # Once prefix is supplied, mask must still fail independently.
                with self.assertRaisesRegex(TypeError, "missing a required argument: 'mask'"):
                    self.signature.bind(*args, prefix=None, **kwargs)
                self.signature.bind(*args, prefix=None, mask=None, **kwargs)
                phases.append(kwargs["phase"])
        self.assertEqual(phases, ["before", "after"])

    def test_connector_evaluate_with_cpu_fakes(self) -> None:
        samples = [SimpleNamespace(sample_id=f"sample-{i}") for i in range(4)]
        records = [{"sample_id": sample.sample_id} for sample in samples]
        donors = [1, 0, 3, 2]
        candidates = object()
        prepared = {"selection": {"records": records, "donors": donors},
                    "candidates": candidates}
        transfers = []
        transformations = []
        scoring_calls = []
        generation_calls = []

        class FakeBatch:
            def __init__(self, subset):
                self.samples = subset

            def to(self, device):
                # Record the requested label without allocating any device data.
                transfers.append(device)
                return self

        def transform(sample, condition, *, source):
            transformations.append((sample.sample_id, condition, source.sample_id))
            return SimpleNamespace(sample_id=sample.sample_id, condition=condition)

        def score_candidates(model, batch, batch_records, supplied_candidates):
            self.assertIs(model, fake_model)
            self.assertIs(supplied_candidates, candidates)
            self.assertEqual([sample.sample_id for sample in batch.samples],
                             [row["sample_id"] for row in batch_records])
            scoring_calls.append(batch)
            return [{"sample_id": row["sample_id"]} for row in batch_records]

        class FakeModel:
            def generate(self, batch, *, max_new_tokens, min_new_tokens):
                generation_calls.append((max_new_tokens, min_new_tokens))
                return [f"prediction:{sample.sample_id}" for sample in batch.samples]

        fake_model = FakeModel()
        prior = SimpleNamespace(base=SimpleNamespace(
            transform_stage2_sample=transform, blind=lambda subset: subset,
            score_candidates=score_candidates))
        count = {"candidate_teacher_forced_sample_forwards": 0,
                 "candidate_prefix_sample_forwards": 0, "fresh_generations": 0}
        with patch.object(self.tiny.torch, "autocast", return_value=nullcontext()) as autocast, \
                redirect_stdout(io.StringIO()):
            scores, raw = self.tiny.evaluate(
                fake_model, FakeBatch, samples, prepared, prefix=None, mask=None,
                arm="connector", phase="before", prior=prior, count=count)

        conditions = ("correct", "zero_visual", "wrong_visual")
        self.assertEqual(set(scores), set(conditions))
        self.assertEqual(set(raw), set(conditions))
        for condition in conditions:
            with self.subTest(condition=condition):
                self.assertEqual(scores[condition], records)
                self.assertEqual(raw[condition], [
                    {"sample_id": sample.sample_id,
                     "prediction": f"prediction:{sample.sample_id}"} for sample in samples])
        self.assertEqual(transformations, [
            (sample.sample_id, condition, samples[donors[i]].sample_id)
            for condition in conditions for i, sample in enumerate(samples)])
        self.assertEqual(transfers, ["cuda:0"] * 6)
        self.assertEqual(len(scoring_calls), 6)
        self.assertEqual(generation_calls, [(96, 2)] * 6)
        self.assertEqual(autocast.call_count, 6)
        self.assertEqual(count, {"candidate_teacher_forced_sample_forwards": 96,
                                 "candidate_prefix_sample_forwards": 12,
                                 "fresh_generations": 12})

    def test_only_schema_and_two_evaluate_keyword_additions_changed(self) -> None:
        normalized = copy.deepcopy(self.v2)
        schema_count = 0
        for node in ast.walk(normalized):
            if isinstance(node, ast.Constant) and node.value == "agrimoe.prefix_distill.v2":
                node.value = "agrimoe.prefix_distill.v1"
                schema_count += 1
        self.assertEqual(schema_count, 1)
        calls = evaluate_calls(normalized)
        self.assertEqual(len(calls), 2)
        for call in calls:
            for name in ("prefix", "mask"):
                matches = [keyword for keyword in call.keywords if keyword.arg == name]
                self.assertEqual(len(matches), 1)
                self.assertIsInstance(matches[0].value, ast.Constant)
                self.assertIsNone(matches[0].value.value)
            call.keywords = [keyword for keyword in call.keywords
                             if keyword.arg not in ("prefix", "mask")]
        self.assertEqual(dump(normalized), dump(self.v1))

    def test_budget_training_loss_and_gate_are_unchanged(self) -> None:
        for name in ("BUDGET", "TRAINING", "SCOPE", "relative_mse", "gate"):
            with self.subTest(definition=name):
                self.assertEqual(dump(definition(self.v2, name)),
                                 dump(definition(self.v1, name)))


if __name__ == "__main__":
    unittest.main()
