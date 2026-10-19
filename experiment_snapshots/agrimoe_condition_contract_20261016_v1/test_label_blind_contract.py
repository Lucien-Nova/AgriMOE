from pathlib import Path
import importlib.util
from dataclasses import replace
import sys
import unittest
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('blind_contract',HERE/'label_blind_contract.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
from agrimoe.data import AgriculturalSemantics,ConceptVocabulary,Stage2Sample,VisionLanguageCollator,VisionLanguageSample

class TestBlindContract(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.collator=VisionLanguageCollator(ConceptVocabulary.load(ROOT/'configs/concepts/agri_vqa_unified_v1.json'))
 def sample(self,crop='apple'):
  return VisionLanguageSample(Stage2Sample('train-only-test',torch.arange(512).float().reshape(2,256),torch.zeros(2,dtype=torch.long),AgriculturalSemantics(task_id=1,crop=(crop,),disease=('healthy',)),text_embedding=torch.ones(2048),pair_id='train-only-pair'),'What plant is shown?','Apple')
 def test_raw_labels_are_observed_and_guard_rejects(self):
  raw=self.collator([self.sample()]);self.assertTrue(bool(raw.stage2.concept_mask.any()))
  with self.assertRaises(ValueError):m.assert_label_blind(raw)
 def test_answer_and_visual_identity_preserved(self):
  a=self.sample();b=m.LabelBlindCollator(self.collator)([a]);m.assert_label_blind(b)
  self.assertEqual(b.answers,(a.answer,));self.assertEqual(b.stage2.sample_ids,(a.stage2.sample_id,));self.assertEqual(b.stage2.pair_ids,(a.stage2.pair_id,))
  self.assertTrue(torch.equal(b.stage2.visual_tokens[0],a.stage2.visual_tokens));self.assertTrue(torch.equal(b.stage2.text_embeddings[0],a.stage2.text_embedding));self.assertEqual(int(b.stage2.task_ids[0]),1)
  self.assertEqual(a.stage2.semantics.crop,('apple',))
 def test_changed_ground_truth_cannot_change_model_inputs(self):
  a=self.sample();b=replace(a,stage2=replace(a.stage2,semantics=AgriculturalSemantics(task_id=1,crop=('corn',),disease=('leaf_spot',))))
  c=m.LabelBlindCollator(self.collator);x,y=c([a]),c([b])
  for field in ('visual_tokens','visual_mask','task_ids','concept_targets','concept_mask','text_embeddings'):
   self.assertTrue(torch.equal(getattr(x.stage2,field),getattr(y.stage2,field)),field)
  self.assertEqual(x.questions,y.questions)
 def test_unmasked_target_values_also_rejected(self):
  b=m.LabelBlindCollator(self.collator)([self.sample()]);values=b.stage2.concept_targets.clone();values[0,0]=1.
  bad=replace(b,stage2=replace(b.stage2,concept_targets=values))
  with self.assertRaises(ValueError):m.assert_label_blind(bad)
 def test_train_inference_preprocessing_same(self):
  a=self.sample();c=m.LabelBlindCollator(self.collator);train=c([a]);infer=c([replace(a,answer='__INFERENCE_ONLY__')])
  self.assertEqual(train.questions,infer.questions);self.assertTrue(torch.equal(train.stage2.concept_mask,infer.stage2.concept_mask));self.assertEqual(train.answers,('Apple',))
if __name__=='__main__':unittest.main()
