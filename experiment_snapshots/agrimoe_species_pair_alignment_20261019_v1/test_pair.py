from pathlib import Path
import importlib.util
import unittest
import torch
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('species_pair_tests',HERE/'run_pair.py');r=importlib.util.module_from_spec(sp);sp.loader.exec_module(r)

class PairTests(unittest.TestCase):
    def test_correct_pair_beats_inverted_pair(self):
        good=torch.tensor([[.1,3.],[3.,.1]])
        bad=good.flip(0)
        a,_=r.objective(good,'species_pair');b,_=r.objective(bad,'species_pair')
        self.assertLess(float(a),float(b))
    def test_interaction_cancels_shared_species_bias(self):
        x=torch.tensor([[2.,4.],[5.,1.]])
        _,a=r.objective(x,'species_pair');_,b=r.objective(x+torch.tensor([[10.,0.],[10.,0.]]),'species_pair')
        self.assertEqual(a['interaction_margin'],b['interaction_margin'])
        self.assertEqual(a['interaction'],b['interaction'])
    def test_image_invariant_bias_cannot_flip(self):
        rows=[{'source':'test','matrix':[[.1,4.],[.1,4.]]}]
        m=r.pair_metrics(rows)
        self.assertEqual(m['flip_fraction'],0.);self.assertEqual(m['target_accuracy'],.5)
    def test_all_four_candidate_gradients(self):
        x=torch.tensor([[2.,4.],[5.,1.]],requires_grad=True)
        loss,_=r.objective(x,'species_pair');loss.backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()));self.assertTrue(bool((x.grad!=0).all()))
        self.assertGreater(float(x.grad[0,0]),0);self.assertLess(float(x.grad[0,1]),0)
        self.assertLess(float(x.grad[1,0]),0);self.assertGreater(float(x.grad[1,1]),0)
    def test_control_is_diagonal_ce(self):
        x=torch.tensor([[2.,4.],[5.,1.]],requires_grad=True)
        loss,_=r.objective(x,'crop_ce');self.assertEqual(float(loss),1.5)
        loss.backward();self.assertTrue(torch.equal(x.grad,torch.tensor([[.5,0.],[0.,.5]])))
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):r.objective(torch.full((2,2),float('nan')),'species_pair')
    def test_shape_and_arm_rejected(self):
        with self.assertRaises(ValueError):r.objective(torch.zeros(3,2),'species_pair')
        with self.assertRaises(ValueError):r.objective(torch.zeros(2,2),'other')
    def test_budget(self):
        self.assertEqual(r.BUDGET['training_stage2_sample_forwards'],2*32*2*2)
        self.assertEqual(r.BUDGET['training_teacher_forced_sample_forwards'],2*32*2*4)
        self.assertEqual(r.BUDGET['backward_calls'],2*32*2)
        self.assertEqual(r.BUDGET['pair_evaluation_teacher_forced_sample_forwards'],3*3*2*4)
        self.assertEqual(r.BUDGET['pair_evaluation_stage2_sample_forwards'],3*3*2*2)
        self.assertEqual(r.BUDGET['stage2_sample_forwards_upper_bound'],256+36+36+36)
    def test_real_pair_context_and_supervision(self):
        trace=r.prior_trace();m=trace.matched();tiny=m.load_tiny()
        old=tiny.read(m.HERE/'prepare.json')
        prior=tiny.load_prior(tiny.read(tiny.HERE/'config.json')['prior_code'])
        pack_path=r.ROOT/'outputs/agrimoe_plant_answer_margin_20261015_v1/pack.pt'
        self.assertEqual(tiny.sha(pack_path),old['inputs'][str(pack_path)])
        pack=torch.load(pack_path,map_location='cpu',weights_only=False)
        samples=[pack['train'][i] for i in old['selection']['indices']]
        from agrimoe.data import VisionLanguageCollator,ConceptVocabulary
        collator=VisionLanguageCollator(ConceptVocabulary.load(r.ROOT/'configs/concepts/agri_vqa_unified_v1.json'))
        for indices in r.PAIRS:
            views=r.pair_views(prior,samples,indices,'correct')
            batches=[collator(prior.base.blind([s])) for s in views]
            r.assert_context_equal(*batches,m.load_contract())
            self.assertTrue(torch.equal(views[0].stage2.visual_tokens,samples[indices[0]].stage2.visual_tokens))
            self.assertTrue(torch.equal(views[1].stage2.visual_tokens,samples[indices[1]].stage2.visual_tokens))
            self.assertNotEqual(samples[indices[0]].answer,samples[indices[1]].answer)
            wrong=r.pair_views(prior,samples,indices,'wrong_visual')
            self.assertTrue(torch.equal(wrong[0].stage2.visual_tokens,views[1].stage2.visual_tokens))
            zero=r.pair_views(prior,samples,indices,'zero_visual')
            self.assertEqual(float(zero[0].stage2.visual_tokens.abs().sum()),0.)
    def test_gate_rejects_no_visual_advantage(self):
        after={c:{'crop_accuracy':1.,'free_f1':.9} for c in ('correct','zero_visual','wrong_visual')}
        control={c:{'crop_accuracy':.5,'free_f1':.8} for c in after}
        pairs={'correct':{'flip_fraction':1.}}
        audit={k:True for k in ('finite','active_changed','frozen_invariant','exact_budget')}
        self.assertFalse(r.gate(after,control,pairs,audit)['passed'])
        after['zero_visual']['crop_accuracy']=after['wrong_visual']['crop_accuracy']=.5
        self.assertTrue(r.gate(after,control,pairs,audit)['passed'])
        pairs['correct']['flip_fraction']=.5
        self.assertFalse(r.gate(after,control,pairs,audit)['passed'])

if __name__=='__main__':unittest.main()
