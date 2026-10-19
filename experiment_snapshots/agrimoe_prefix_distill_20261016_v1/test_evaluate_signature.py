"""CPU integration regression: bind every tiny.evaluate call without forwarding."""
import ast
import importlib.util
import inspect
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
path = ROOT / 'outputs/agrimoe_tiny_prefix_learnability_20261016_v1/run_probe.py'
spec = importlib.util.spec_from_file_location('tiny_signature_only', path)
tiny = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tiny)


def calls(source):
    return [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'evaluate'
            and isinstance(n.func.value, ast.Name) and n.func.value.id == 'tiny']


def bind(node):
    return inspect.signature(tiny.evaluate).bind(
        *[None for _ in node.args], **{k.arg: None for k in node.keywords})


class SignatureRegressionTest(unittest.TestCase):
    def test_original_two_calls_reproduce_missing_argument(self):
        found = calls((HERE / 'run_distill.py').read_text())
        self.assertEqual(len(found), 2)
        for node in found:
            with self.assertRaisesRegex(TypeError, 'prefix'):
                bind(node)

    def test_corrected_two_calls_bind_real_helper_signature(self):
        source = (HERE / 'run_distill.py').read_text().replace(
            "samples,prepared,arm='connector'",
            "samples,prepared,prefix=None,mask=None,arm='connector'")
        found = calls(source)
        self.assertEqual(len(found), 2)
        for node in found:
            result = bind(node)
            self.assertIn('prefix', result.arguments)
            self.assertIn('mask', result.arguments)

    def test_connector_branch_does_not_use_external_prefix(self):
        source = inspect.getsource(tiny.evaluate)
        self.assertIn("if arm == 'connector':", source)
        self.assertIn("patch = nullcontext()", source)
        self.assertEqual(list(inspect.signature(tiny.evaluate).parameters),
                         ['model','collator','samples','prepared','prefix','mask','arm','phase','prior','count'])


if __name__ == '__main__':
    unittest.main()
