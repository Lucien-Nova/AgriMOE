"""Pure CPU tests; no model or data loading."""
import importlib.util
import math
from pathlib import Path
import unittest
import torch

spec = importlib.util.spec_from_file_location('cpu_stage1_replay', Path(__file__).with_name('replay.py'))
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class ErrorTest(unittest.TestCase):
    def test_identical(self):
        result = replay.errors(torch.tensor([[3., 4.]]), torch.tensor([[3., 4.]]))
        self.assertEqual(result['max_abs_error'], 0.)
        self.assertEqual(result['mean_abs_error'], 0.)
        self.assertEqual(result['relative_l2'], 0.)
        self.assertAlmostEqual(result['cosine'], 1.)
        self.assertTrue(result['byte_equal'])

    def test_known_relative_to_cached(self):
        result = replay.errors(torch.tensor([6., 8.]), torch.tensor([3., 4.]))
        self.assertEqual(result['max_abs_error'], 4.)
        self.assertEqual(result['mean_abs_error'], 3.5)
        self.assertAlmostEqual(result['relative_l2'], 1.)
        self.assertAlmostEqual(result['cosine'], 1.)

    def test_orthogonal(self):
        result = replay.errors(torch.tensor([0., 1.]), torch.tensor([1., 0.]))
        self.assertAlmostEqual(result['relative_l2'], math.sqrt(2))
        self.assertEqual(result['cosine'], 0.)

    def test_zero_norm_is_explicit(self):
        result = replay.errors(torch.ones(2), torch.zeros(2))
        self.assertIsNone(result['relative_l2'])
        self.assertIsNone(result['cosine'])

    def test_reject_invalid(self):
        for a, b in [(torch.ones(2), torch.ones(3)), (torch.empty(0), torch.empty(0)),
                     (torch.tensor([float('nan')]), torch.ones(1)),
                     (torch.ones(1), torch.tensor([float('inf')]))]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                replay.errors(a, b)


if __name__ == '__main__':
    unittest.main()
