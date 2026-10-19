#!/usr/bin/env bash
set -euo pipefail

# Run one immutable external-evaluation queue on the GPU selected by CUDA_VISIBLE_DEVICES.
QUEUE=${1:?Queue name is required: earth_primary, agmmu_then_earth, or agromind}
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
PY=/home/remote/anaconda3/envs/GFM/bin/python
PROTOCOL_BASE="$ROOT/实验方案/AgriMoE_UFT外部多图与遥感ZeroShot评测协议_v1.json"
PROTOCOL_BASE_SHA=d795ca7980d28147a7783ea3aa48d51544f3e140432d5709709c7941c0a64c8a
PROTOCOL_AGMMU="$ROOT/实验方案/AgriMoE_UFT_AgMMU可解码清单评测协议_v2.json"
PROTOCOL_AGMMU_SHA=5566b7b040b38649837918485c502d483b7355129982fd7c087cc8ed939bd3ff

declare -A R6_BY_SEED=(
  [20260891]=20260861
  [20260892]=20260862
  [20260893]=20260863
)
declare -A HASH_BY_TARGET=(
  [earthvqa]=7d19329de76e7c155d372e695da89dc5474a1553c2479a77993ae28374fd467b
  [agmmu]=7c47362bf2ef1fb34d61b510959b1680aa27667d6f76a42585e2ab83f68b41fa
  [ar]=3839527e40ce29860d3985e142bcff9a4d600d01dfaf2b8b6f6f8b751caaf58d
  [bd]=1e1cc405c0c093542bdd3ac2505f4a0e3ce8c11a01d35e81d4aae1f275d42cc5
  [ctr]=c90a8887198b698752638cc2593e03df632926e651f00c9bf82f51423694df62
  [sc_visual]=9c6f453727121b9f14ba894eb1c76e406f21bb3a054a45e8e7912b80df7ac884
  [sl]=c1df01396c3b74241e14786a822a08c4063c698f399fceddc015592803ca75ac
  [sr]=2cc13ff095183566e951a0acdccf4d4b3511de242581047ab8d376e5675d16b4
)

run_eval() {
  local target=$1
  local seed=$2
  local manifest output protocol="$PROTOCOL_BASE" protocol_sha="$PROTOCOL_BASE_SHA"
  case "$target" in
    earthvqa)
      manifest=outputs/formal_suite_v1/retained/earthvqa_val_retained.json
      output=outputs/uft_earthvqa_zeroshot_v1/seed_${seed}.json
      ;;
    agmmu)
      manifest=outputs/formal_suite_v1/retained/agmmu_decodable_eval_retained.json
      output=outputs/uft_agmmu_zeroshot_v1/seed_${seed}.json
      protocol="$PROTOCOL_AGMMU"
      protocol_sha="$PROTOCOL_AGMMU_SHA"
      ;;
    sc_visual)
      manifest=outputs/formal_suite_v1/retained/agromind_sc_visual_retained.json
      output=outputs/uft_agromind_multi_mixed_v1/sc_visual_seed_${seed}.json
      ;;
    *)
      manifest=outputs/formal_suite_v1/retained/agromind_${target}_retained.json
      output=outputs/uft_agromind_multi_mixed_v1/${target}_seed_${seed}.json
      ;;
  esac
  if [[ -f "$output" ]]; then
    echo "[skip] immutable output already exists: $output"
    return
  fi
  mkdir -p "$(dirname "$output")"
  echo "[start] target=$target seed=$seed gpu=${CUDA_VISIBLE_DEVICES:-unset}"
  PYTHONPATH=. "$PY" scripts/evaluate_uft_retained_rgb.py \
    --manifest "$manifest" --manifest-sha256 "${HASH_BY_TARGET[$target]}" \
    --protocol "$protocol" --protocol-sha256 "$protocol_sha" \
    --r6-run-dir "outputs/stage3_revision6_formal_v1/seed_${R6_BY_SEED[$seed]}" \
    --u2-checkpoint "outputs/uft_u2_formal_v1/seed_${seed}/checkpoint_u2_epoch_00.pt" \
    --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
    --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
    --dofa-source-root ../DOFA --qwen-model ../models/Qwen2.5-3B-Instruct \
    --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
    --query-config configs/stage2/full_fused_text_query.json \
    --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
    --seed "$seed" --batch-size 4 --output "$output"
  echo "[done] target=$target seed=$seed"
}

cd "$CODE"
case "$QUEUE" in
  earth_primary)
    # Keep GPU 0 occupied: Seed 91 first, then Seed 93 after its result is frozen.
    run_eval earthvqa 20260891
    run_eval earthvqa 20260893
    ;;
  agmmu_then_earth)
    # Finish the short AgMMU suite first, then use the released GPU for EarthVQA Seed 92.
    for seed in 20260891 20260892 20260893; do run_eval agmmu "$seed"; done
    run_eval earthvqa 20260892
    ;;
  agromind)
    for seed in 20260891 20260892 20260893; do
      for subset in ar bd ctr sc_visual sl sr; do run_eval "$subset" "$seed"; done
    done
    ;;
  *)
    echo "unknown queue: $QUEUE" >&2
    exit 2
    ;;
esac
