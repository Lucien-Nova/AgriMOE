"""CPU replay of real-sample batch contract, no model or optimizer construction."""
from pathlib import Path
import importlib.util
from dataclasses import fields
import torch
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('failed_matched',HERE/'run_matched.py')
r=importlib.util.module_from_spec(sp);sp.loader.exec_module(r)
tiny=r.load_tiny()
from agrimoe.data import ConceptVocabulary,VisionLanguageCollator


def tensor_equal_with_missing(a,b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if torch.is_floating_point(a):
        return bool(((a==b)|(torch.isnan(a)&torch.isnan(b))).all())
    return torch.equal(a,b)


def main():
    prepared=tiny.read(HERE/'prepare.json')
    source_path=r.ROOT/'outputs/agrimoe_plant_answer_margin_20261015_v1/pack.pt'
    r.require(tiny.sha(source_path)==prepared['inputs'][str(source_path)],'source pack changed')
    pack=torch.load(source_path,map_location='cpu',weights_only=False)
    samples=[pack['train'][i] for i in prepared['selection']['indices']]
    collator=VisionLanguageCollator(ConceptVocabulary.load(r.ROOT/'configs/concepts/agri_vqa_unified_v1.json'))
    gt,blind=(r.training_batch(collator,samples,arm) for arm in r.ARMS)
    rows={}
    for f in fields(gt.stage2):
        a,b=getattr(gt.stage2,f.name),getattr(blind.stage2,f.name)
        if isinstance(a,torch.Tensor):
            item={'shape':list(a.shape),'dtype':str(a.dtype),'torch_equal':torch.equal(a,b),
                  'equal_including_identical_missing':tensor_equal_with_missing(a,b)}
            if torch.is_floating_point(a):
                item.update(nan_count_left=int(torch.isnan(a).sum()),nan_count_right=int(torch.isnan(b).sum()),
                            nan_positions_equal=torch.equal(torch.isnan(a),torch.isnan(b)))
        else:
            item={'torch_equal':a==b,'equal_including_identical_missing':a==b}
        rows[f.name]=item
    for name,item in rows.items():
        if name not in ('concept_targets','concept_mask'):
            r.require(item['equal_including_identical_missing'],'real nonconcept mismatch: '+name)
    r.require(gt.questions==blind.questions and gt.answers==blind.answers,'text mismatch')
    r.load_contract().assert_label_blind(blind)
    # Synthetic regression checks: matching NaNs accepted, finite/missing mismatches rejected.
    r.require(tensor_equal_with_missing(torch.tensor([float('nan'),1.]),torch.tensor([float('nan'),1.])),'matching missing rejected')
    r.require(not tensor_equal_with_missing(torch.tensor([float('nan'),1.]),torch.tensor([0.,1.])),'missing mismatch accepted')
    r.require(not tensor_equal_with_missing(torch.tensor([float('nan'),1.]),torch.tensor([float('nan'),2.])),'finite mismatch accepted')
    r.require(not tensor_equal_with_missing(torch.tensor([1.]),torch.tensor([1],dtype=torch.int64)),'dtype mismatch accepted')
    r.require(not any((HERE/n).exists() for n in ('history_partial.json','token_contracts.json','candidate_scores.json','result.json','gt_conditioned.pt','label_blind.pt')),'unexpected training/evaluation artifacts')
    payload={'status':'FAIL_CLOSED_BEFORE_MODEL_FORWARD','failure_type':'engineering_nan_equality_false_positive',
             'model_constructed':True,'model_sample_forwards':0,'optimizer_updates':0,'backward_calls':0,
             'automatic_retry':False,'no_new_accuracy_metrics':True,
             'real_train_samples':4,'field_comparisons':rows,'same_questions':gt.questions==blind.questions,
             'same_answers':gt.answers==blind.answers,'synthetic_regression_checks':4,
             'minimal_fix':'For non-concept floating metadata, require identical shape/dtype, identical NaN locations and exact equality at all non-NaN locations. Continue rejecting any concept NaN.',
             'artifacts':{n:tiny.sha(HERE/n) for n in ('run_matched.py','config.json','prepare.json','registration.json','failure.json','run.log','exit_code.txt','preflight_failure_audit.py')}}
    tiny.write(HERE/'preflight_failure_audit.json',payload)
    print('FAILURE_AUDIT_PASS: identical missing wavelength sentinels; 0 model forwards; 0 updates',flush=True)

if __name__=='__main__':main()
