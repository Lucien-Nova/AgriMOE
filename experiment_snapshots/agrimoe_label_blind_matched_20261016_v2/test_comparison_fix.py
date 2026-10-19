"""Test a separate proposed patch without editing or relaunching the frozen run."""
from pathlib import Path
from dataclasses import replace
import types
import unittest
import torch
HERE=Path(__file__).resolve().parent
fixed=types.ModuleType('proposed_matched_comparison')
fixed.__file__=str(HERE/'run_matched.py')
exec(compile((HERE/'run_matched.py').read_text(),fixed.__file__,'exec'),fixed.__dict__)
from agrimoe.data import AgriculturalSemantics,ConceptVocabulary,Stage2Sample,VisionLanguageCollator,VisionLanguageSample

class ComparisonFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.collator=VisionLanguageCollator(ConceptVocabulary.load(fixed.ROOT/'configs/concepts/agri_vqa_unified_v1.json'))
    def batches(self):
        s=VisionLanguageSample(Stage2Sample('missing-wavelength',torch.zeros(2,256),torch.zeros(2,dtype=torch.long),AgriculturalSemantics(task_id=1,crop=('apple',)),token_wavelengths=torch.tensor([.5,float('nan')]),text_embedding=torch.ones(2048)),'What plant?','Apple')
        return tuple(fixed.training_batch(self.collator,[s],a) for a in fixed.ARMS)
    def test_identical_missing_wavelength_accepted(self):
        fixed.assert_matched(*self.batches())
    def test_finite_wavelength_mismatch_rejected(self):
        a,b=self.batches();w=b.stage2.token_wavelengths.clone();w[0,0]=.6
        with self.assertRaises(ValueError):fixed.assert_matched(a,replace(b,stage2=replace(b.stage2,token_wavelengths=w)))
    def test_missing_position_mismatch_rejected(self):
        a,b=self.batches();w=b.stage2.token_wavelengths.clone();w[0,1]=.5
        with self.assertRaises(ValueError):fixed.assert_matched(a,replace(b,stage2=replace(b.stage2,token_wavelengths=w)))
    def test_dtype_mismatch_rejected(self):
        a,b=self.batches()
        with self.assertRaises(ValueError):fixed.assert_matched(a,replace(b,stage2=replace(b.stage2,token_wavelengths=b.stage2.token_wavelengths.double())))
    def test_non_wavelength_nan_still_rejected(self):
        a,b=self.batches();v=a.stage2.visual_tokens.clone();v[0,0,0]=float('nan')
        a=replace(a,stage2=replace(a.stage2,visual_tokens=v));b=replace(b,stage2=replace(b.stage2,visual_tokens=v.clone()))
        with self.assertRaises(ValueError):fixed.assert_matched(a,b)
    def test_concept_nan_still_rejected(self):
        a,b=self.batches();v=b.stage2.concept_targets.clone();v[0,0]=float('nan')
        with self.assertRaises(ValueError):fixed.assert_matched(a,replace(b,stage2=replace(b.stage2,concept_targets=v)))
    def test_real_four_train_samples(self):
        tiny=fixed.load_tiny();prepared=tiny.read(HERE.parent/'agrimoe_label_blind_matched_20261016_v1/prepare.json')
        path=fixed.ROOT/'outputs/agrimoe_plant_answer_margin_20261015_v1/pack.pt'
        self.assertEqual(tiny.sha(path),prepared['inputs'][str(path)])
        pack=torch.load(path,map_location='cpu',weights_only=False)
        samples=[pack['train'][i] for i in prepared['selection']['indices']]
        fixed.assert_matched(*(fixed.training_batch(self.collator,samples,a) for a in fixed.ARMS))

if __name__=='__main__':unittest.main()
