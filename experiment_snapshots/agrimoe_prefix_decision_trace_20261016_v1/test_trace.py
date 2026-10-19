import importlib.util
from pathlib import Path
import unittest
import torch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prefix_trace_tests',HERE/'run_trace.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

class TraceTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(r.BUDGET['teacher_forced_sample_forwards'],2*4*6*2)
        self.assertEqual(r.BUDGET['stage2_sample_forwards'],2*4*2)
        self.assertEqual(r.BUDGET['prefix_autograd_calls'],2*4*2)
        self.assertEqual(r.BUDGET['optimizer_updates'],0)
    def test_interventions(self):
        p=torch.tensor([[[2.,4.]]]);w=torch.tensor([[[0.,2.]]])
        d=r.interventions(p,w)
        self.assertEqual(tuple(d),r.CONDITIONS)
        self.assertTrue(torch.equal(d['correct'],p));self.assertTrue(torch.equal(d['wrong_prefix'],w))
        self.assertTrue(torch.equal(d['pair_mean'],torch.tensor([[[1.,3.]]])))
        self.assertTrue(torch.equal(d['delta_x4'],torch.tensor([[[5.,7.]]])))
        self.assertTrue(torch.allclose(d['small_step_wrong'],torch.tensor([[[1.98,3.98]]])))
    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):r.interventions(torch.zeros(1,2,3),torch.zeros(1,3,3))
    def test_gradient_geometry_matches_analytic(self):
        p=torch.tensor([[[1.,2.]]],requires_grad=True);w=torch.tensor([[[2.,4.]]])
        margin=(p*torch.tensor([[[3.,-1.]]])).sum();g,=torch.autograd.grad(margin,p)
        got=r.geometry(p.detach(),w,g)
        self.assertEqual(got['gradient_dot_swap'],1.)
        eps=.01
        actual=float(((p.detach()+eps*(w-p.detach()))*g).sum()-margin.detach())
        self.assertAlmostEqual(actual,eps*got['gradient_dot_swap'],places=5)
    def test_zero_gradient_finite(self):
        got=r.geometry(torch.zeros(1,2,3),torch.zeros(1,2,3),torch.zeros(1,2,3))
        self.assertEqual(got['gradient_cos_swap'],0.);self.assertEqual(got['swap_relative_l2'],0.)
    def test_real_selected_candidates_differ(self):
        m=r.matched();tiny=m.load_tiny();prepared=tiny.read(m.HERE/'prepare.json')
        rec=prepared['selection']['records'];don=prepared['selection']['donors']
        for i,j in enumerate(don):
            self.assertNotEqual(rec[i]['entity'],rec[j]['entity']);self.assertEqual(rec[i]['source'],rec[j]['source'])
    def test_summary_margin_sign(self):
        rows=[]
        for b in r.BANKS:
            for source in ('cddm','plantexpertvqa'):
                rows.append({'bank':b,'source':source,'conditions':{c:{'target_nll':1.,'donor_nll':2.,'margin':1. if c!='wrong_prefix' else -1.} for c in r.CONDITIONS},
                             'geometry':{'gradient_dot_swap':-.5,'swap_relative_l2':.1,'margin_gradient_norm':2.}})
        out=r.summarize(rows)
        self.assertEqual(out['parent']['all']['correct_minus_wrong_margin'],2.)
        self.assertEqual(out['parent']['all']['conditions']['correct']['pairwise_target_wins'],1.)
        self.assertEqual(out['parent']['all']['conditions']['wrong_prefix']['pairwise_target_wins'],0.)

if __name__=='__main__':unittest.main()
