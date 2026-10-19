import importlib.util
from pathlib import Path
import inspect
import unittest
import torch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('matched_tests',HERE/'run_matched.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
from agrimoe.data import AgriculturalSemantics,ConceptVocabulary,Stage2Sample,VisionLanguageCollator,VisionLanguageSample

class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.collator=VisionLanguageCollator(ConceptVocabulary.load(r.ROOT/'configs/concepts/agri_vqa_unified_v1.json'))
    def sample(self,crop='apple'):
        return VisionLanguageSample(Stage2Sample('train-test',torch.arange(512).float().reshape(2,256),torch.zeros(2,dtype=torch.long),AgriculturalSemantics(task_id=1,crop=(crop,),disease=('healthy',)),text_embedding=torch.ones(2048),pair_id='train-pair'),'What plant is shown?','Apple')
    def test_only_concept_input_changes(self):
        samples=[self.sample()]
        gt=r.training_batch(self.collator,samples,'gt_conditioned')
        blind=r.training_batch(self.collator,samples,'label_blind')
        r.assert_matched(gt,blind)
        self.assertTrue(bool(gt.stage2.concept_mask.any()))
        self.assertFalse(bool(blind.stage2.concept_mask.any()))
        self.assertEqual(gt.answers,('Apple',))
    def test_ground_truth_intervention_cannot_change_blind(self):
        a=r.training_batch(self.collator,[self.sample('apple')],'label_blind')
        b=r.training_batch(self.collator,[self.sample('corn')],'label_blind')
        r.assert_matched(a,b)
        self.assertTrue(torch.equal(a.stage2.concept_targets,b.stage2.concept_targets))
    def test_unknown_arm_rejected(self):
        with self.assertRaises(ValueError):r.training_batch(self.collator,[self.sample()],'other')
    def test_text_mismatch_rejected(self):
        from dataclasses import replace
        a=r.training_batch(self.collator,[self.sample()],'gt_conditioned')
        b=r.training_batch(self.collator,[self.sample()],'label_blind')
        with self.assertRaises(ValueError):r.assert_matched(a,replace(b,questions=('changed',)))
    def test_budget(self):
        b=r.BUDGET
        self.assertEqual(b['optimizer_updates'],2*32)
        self.assertEqual(b['backward_calls'],2*32*2)
        self.assertEqual(b['training_teacher_forced_sample_forwards'],2*32*4)
        self.assertEqual(b['candidate_teacher_forced_sample_forwards'],3*3*4*8)
        self.assertEqual(b['fresh_generations'],3*3*4)
        self.assertEqual(b['stage2_sample_forwards_upper_bound'],256+36+36)
    def test_real_evaluate_signature(self):
        tiny=r.load_tiny()
        inspect.signature(tiny.evaluate).bind(None,None,[],{},prefix=None,mask=None,arm='connector',phase='after',prior=None,count={})
        source=inspect.getsource(tiny.evaluate)
        self.assertIn('collator(prior.base.blind(subset))',source)
    def test_gate_requires_visual_dependence(self):
        a={c:{'crop_accuracy':1.,'free_f1':.5} for c in ('correct','zero_visual','wrong_visual')}
        b={c:{'crop_accuracy':0.,'free_f1':0.} for c in a}
        audit={k:True for k in ('finite','active_changed','frozen_invariant','exact_budget')}
        self.assertFalse(r.gate(a,b,audit)['passed'])
        a['zero_visual']['crop_accuracy']=a['wrong_visual']['crop_accuracy']=.5
        self.assertTrue(r.gate(a,b,audit)['passed'])
        audit['frozen_invariant']=False
        self.assertFalse(r.gate(a,b,audit)['passed'])

if __name__=='__main__':unittest.main()
