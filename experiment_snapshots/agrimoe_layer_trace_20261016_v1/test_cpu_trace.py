import importlib.util
from pathlib import Path
import unittest
import torch
p=Path(__file__).with_name('run_cpu_trace.py')
s=importlib.util.spec_from_file_location('trace',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class TestChange(unittest.TestCase):
 def test_identical(self):
  x=torch.ones(2,3);r=m.relative_change(x,x,torch.ones(2,dtype=torch.bool));self.assertEqual(r['relative_l2'],0.);self.assertAlmostEqual(r['cosine'],1.)
 def test_mask_padding(self):
  x=torch.ones(2,3);y=x.clone();y[1]=999;r=m.relative_change(x,y,torch.tensor([True,False]));self.assertEqual(r['relative_l2'],0.)
 def test_scaling(self):
  x=torch.ones(2,3);r=m.relative_change(x,2*x,torch.ones(2,dtype=torch.bool));self.assertEqual(r['relative_l2'],1.)
 def test_zero_and_shape(self):
  with self.assertRaises(ValueError):m.relative_change(torch.zeros(2,3),torch.ones(2,3),torch.ones(2,dtype=torch.bool))
  with self.assertRaises(ValueError):m.relative_change(torch.ones(2,3),torch.ones(2,4),torch.ones(2,dtype=torch.bool))
if __name__=='__main__':unittest.main()
