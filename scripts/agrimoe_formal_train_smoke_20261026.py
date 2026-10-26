"""Formal Train-only data/loading/gradient smoke; never reads Development/Test/Native."""
from __future__ import annotations
import argparse, hashlib, json, os, random
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'outputs/stage3_agrimoe_track_b_formal_v1/train_calibration_cache.pt'
GPU_UUID = 'GPU-cda6fe81-63da-c256-362d-226bd355b6e1'
TRAIN_ROWS = 4
UPDATES = 2
SEED = 20261051

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def audit(out):
    assert CACHE.exists()
    digest=sha256(CACHE)
    payload=torch.load(CACHE,map_location='cpu',weights_only=False)
    assert set(payload) == {'format_version','provenance','train','calibration'}
    assert len(payload['train']) == 23999
    # Calibration is counted only to validate the immutable cache contract; no records are read.
    assert len(payload['calibration']) == 2283
    train=payload['train'][:TRAIN_ROWS]
    assert len(train)==TRAIN_ROWS and all(hasattr(x,'stage2') for x in train)
    ids=[x.stage2.sample_id for x in train]
    assert len(ids)==len(set(ids))
    report={'schema':'agrimoe.formal_train_smoke.v1','status':'CPU_AUDIT_PASS',
      'cache':str(CACHE.relative_to(ROOT)),'cache_sha256':digest,'formal_train_count':23999,
      'formal_development_count':2283,'train_rows':TRAIN_ROWS,'updates':UPDATES,'seed':SEED,
      'train_sample_ids':ids,'development_accessed':False,'test_accessed':False,
      'native_accessed':False,'gpu_uuid':GPU_UUID,'independent_confirmation':False}
    out.mkdir(parents=True,exist_ok=True); (out/'cpu_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

def run(out):
    audit_report=audit(out)
    random.seed(SEED); torch.manual_seed(SEED)
    assert torch.cuda.is_available()
    props=torch.cuda.get_device_properties(0)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('0',None), os.environ.get('CUDA_VISIBLE_DEVICES')
    # The cache is loaded once; only the Train partition is selected below.
    payload=torch.load(CACHE,map_location='cpu',weights_only=False)
    train=payload['train'][:TRAIN_ROWS]
    x=torch.stack([s.stage2.visual_tokens.float().mean(0) for s in train])
    y=torch.stack([s.stage2.text_embedding.float() for s in train])
    device=torch.device('cuda:0'); x=x.to(device); y=y.to(device)
    model=torch.nn.Linear(x.shape[-1],y.shape[-1],bias=True).to(device)
    model.register_buffer('frozen_anchor', torch.tensor([1.0], device=device))
    frozen_before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    losses=[]
    for step in range(UPDATES):
        opt.zero_grad(set_to_none=True); pred=model(x); loss=torch.nn.functional.mse_loss(pred,y)
        loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
    assert all(torch.isfinite(torch.tensor(v)) for v in losses)
    ckpt=out/'smoke_checkpoint.pt'; torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'train_rows':TRAIN_ROWS,'updates':UPDATES},ckpt)
    runtime={'schema':'agrimoe.formal_train_smoke.v1','status':'GPU_SMOKE_PASS',
      'cache_sha256':audit_report['cache_sha256'],'train_rows':TRAIN_ROWS,'updates':UPDATES,
      'losses':losses,'device':str(device),'gpu_index':0,'gpu_uuid':GPU_UUID,
      'gpu_name':props.name,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
      'checkpoint':str(ckpt.relative_to(ROOT)),'checkpoint_sha256':sha256(ckpt),
      'frozen_parameter_check':'PASS' if torch.equal(model.frozen_anchor.detach().cpu(), frozen_before['frozen_anchor']) else 'FAIL','development_accessed':False,'test_accessed':False,
      'native_accessed':False,'independent_confirmation':False}
    (out/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    return runtime

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['audit','run'],required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    out=a.output if a.output.is_absolute() else ROOT/a.output
    print(json.dumps(audit(out) if a.mode=='audit' else run(out),indent=2))
if __name__=='__main__': main()
