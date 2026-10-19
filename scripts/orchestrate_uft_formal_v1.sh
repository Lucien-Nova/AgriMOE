#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
PY=/home/remote/anaconda3/envs/GFM/bin/python
FAMILY="$CODE/outputs/uft_family_cache_v1"
FINAL="$CODE/outputs/uft_data_finalization_v1"
ASSEMBLED="$CODE/outputs/uft_cached_training_v1.pt"
ASSEMBLED_REPORT="$CODE/outputs/uft_cached_training_v1.json"
PROTOCOL="$ROOT/实验方案/AgriMoE_UFT正式训练预注册协议_v2.json"
LOG="$CODE/logs/uft_formal_v1"
mkdir -p "$LOG"

while true; do
  ready=1
  for name in agvision bigearthnet sickle_whu; do
    [[ -f "$FAMILY/$name.json" ]] || ready=0
  done
  [[ -f "$FINAL/agriculture_vision_train_report.json" ]] || ready=0
  [[ -f "$FINAL/uft_spectral_independent_holdout_seal_report.json" ]] || ready=0
  [[ "$ready" == 1 ]] && break
  echo "$(date -Is) waiting for UFT family caches" | tee -a "$LOG/orchestrator.log"
  sleep 60
done

"$PY" - <<'PY'
import json
from pathlib import Path
paths=[
Path('/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/uft_family_cache_v1/agvision.json'),
Path('/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/uft_family_cache_v1/bigearthnet.json'),
Path('/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/uft_family_cache_v1/sickle_whu.json'),
Path('/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/uft_data_finalization_v1/agriculture_vision_train_report.json'),
Path('/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/uft_data_finalization_v1/uft_spectral_independent_holdout_seal_report.json'),
]
for path in paths:
    if json.loads(path.read_text()).get('passed') is not True:
        raise SystemExit(f'UFT gate failed: {path}')
PY

if [[ ! -f "$ASSEMBLED" ]]; then
  cd "$CODE"
  PYTHONPATH=. "$PY" scripts/assemble_uft_cached_training.py \
    --stage4-cache-dir outputs/stage4_cache_v1 \
    --audit-dir outputs/uft_data_audit_v2 \
    --family-cache-dir outputs/uft_family_cache_v1 \
    --output "$ASSEMBLED" \
    --report "$ASSEMBLED_REPORT" \
    2>&1 | tee "$LOG/assemble.log"
fi

if [[ -e "$PROTOCOL" ]]; then
  echo "refusing to overwrite protocol: $PROTOCOL" >&2
  exit 1
fi

cd "$CODE"
PYTHONPATH=. "$PY" - <<'PY'
import hashlib,json
from pathlib import Path

root=Path('/home/remote/lichen/code/AgriMoE')
code=root/'AgriMoE'
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
cache=code/'outputs/uft_cached_training_v1.pt'
report=code/'outputs/uft_cached_training_v1.json'
holdout=code/'outputs/uft_data_finalization_v1/uft_spectral_independent_holdout_sealed.json'
payload={
  'format_version':1,
  'stage':'AgriMoE Unified Final Training v1',
  'formal_training_authorized':True,
  'seeds':[20260891,20260892,20260893],
  'seed_lineage':{'20260891':20260861,'20260892':20260862,'20260893':20260863},
  'phases':{
    'U0':{'epochs':1,'trainable':['Q-Former','visual-language projector'],'learning_rate':2e-5},
    'U1':{'epochs':2,'trainable':['Q-Former','visual-language projector','Qwen LoRA'],'learning_rate':1e-5},
    'U2':{'epochs':1,'status':'requires subsequent online-DOFA runner','trainable':['DOFA last 4 blocks','E3 adapter','modality router']},
  },
  'sampling_weights':{'CDDM':0.20,'PlantExpertVQA':0.20,'AgroInstruct':0.20,'Agriculture-Vision':0.15,'BigEarthNet-S2':0.10,'SICKLE':0.10,'WHU-Hi':0.05},
  'samples_per_epoch':24000,
  'micro_batch':2,
  'accumulation_steps':8,
  'effective_batch':16,
  'checkpoint_selection':'fixed final epoch; no Test-based selection',
  'cache':{'path':str(cache),'sha256':sha(cache),'report_sha256':sha(report)},
  'sealed_holdout':{'path':str(holdout),'sha256':sha(holdout),'forward_count_before_training':0},
  'code_sha256':{
    'trainer':sha(code/'scripts/train_uft_cached_seed.py'),
    'assembler':sha(code/'scripts/assemble_uft_cached_training.py'),
    'family_builder':sha(code/'scripts/build_uft_family_cache.py'),
  },
  'test_forward_count_during_training':0,
}
path=root/'实验方案/AgriMoE_UFT正式训练预注册协议_v2.json'
path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
print('protocol_sha256',sha(path))
PY

CACHE_SHA=$(sha256sum "$ASSEMBLED" | awk '{print $1}')
PROTOCOL_SHA=$(sha256sum "$PROTOCOL" | awk '{print $1}')
COMMON=(
  --cache "$ASSEMBLED" --cache-sha256 "$CACHE_SHA"
  --qwen-model "$ROOT/models/Qwen2.5-3B-Instruct"
  --concept-vocabulary "$CODE/configs/concepts/agri_vqa_unified_v1.json"
  --query-config "$CODE/configs/stage2/full_fused_text_query.json"
  --r5-model-config "$CODE/configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json"
  --protocol "$PROTOCOL" --protocol-sha256 "$PROTOCOL_SHA"
)

rm -rf "$CODE/outputs/uft_smoke_v1"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. "$PY" scripts/train_uft_cached_seed.py \
  "${COMMON[@]}" \
  --r6-run-dir "$CODE/outputs/stage3_revision6_formal_v1/seed_20260861" \
  --seed 20260891 --max-optimizer-steps 2 \
  --output-dir "$CODE/outputs/uft_smoke_v1" \
  2>&1 | tee "$LOG/smoke.log"

"$PY" - <<'PY'
import json
from pathlib import Path
p=Path('/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/uft_smoke_v1/summary.json')
d=json.loads(p.read_text())
if d.get('engineering_passed') is not True or d.get('test_forward_count') != 0:
    raise SystemExit('UFT smoke gate failed')
PY

for spec in '0 20260891 20260861' '1 20260892 20260862' '6 20260893 20260863'; do
  read -r gpu seed parent <<<"$spec"
  name="uft_formal_${seed}"
  output="$CODE/outputs/uft_formal_v1/seed_${seed}"
  [[ ! -e "$output" ]] || { echo "refusing existing formal output: $output" >&2; exit 1; }
  tmux new-session -d -s "$name" \
    "cd '$CODE' && CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=. '$PY' scripts/train_uft_cached_seed.py ${COMMON[*]} --r6-run-dir '$CODE/outputs/stage3_revision6_formal_v1/seed_$parent' --seed $seed --output-dir '$output' 2>&1 | tee '$LOG/seed_$seed.log'"
done

echo "$(date -Is) UFT formal U0/U1 launched on GPU 0/1/6" | tee -a "$LOG/orchestrator.log"
