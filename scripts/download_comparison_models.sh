#!/usr/bin/env bash

# Download the locked comparison-model code and weights sequentially.
# The caller should run this script with low CPU and I/O priority so the
# formal Stage 1 training remains the primary workload on the server.

set -uo pipefail

WORKSPACE="/home/remote/lichen/code/AgriMoE"
HF="/home/remote/anaconda3/envs/GFM/bin/hf"
MODELSCOPE="/home/remote/anaconda3/envs/GFM/bin/modelscope"
MODEL_ROOT="${WORKSPACE}/models/baselines"
CODE_ROOT="${WORKSPACE}/third_party/baselines"
LOG_ROOT="${MODEL_ROOT}/download_logs"
RUN_ID="$(date '+%Y%m%d_%H%M%S')"
STATUS_FILE="${LOG_ROOT}/status_${RUN_ID}.tsv"
RUN_LOG="${LOG_ROOT}/download_${RUN_ID}.log"

mkdir -p "${MODEL_ROOT}/stage1_visual" "${MODEL_ROOT}/stage2_vlm"
mkdir -p "${CODE_ROOT}/stage1_visual" "${CODE_ROOT}/stage2_vlm" "${LOG_ROOT}"
printf 'step\tstatus\tdetail\n' >"${STATUS_FILE}"
printf '%s\n' "${STATUS_FILE}" >"${LOG_ROOT}/latest_status_path.txt"

exec > >(tee -a "${RUN_LOG}") 2>&1

record_status() {
    local step="$1"
    local status="$2"
    local detail="$3"
    printf '%s\t%s\t%s\n' "${step}" "${status}" "${detail}" | tee -a "${STATUS_FILE}"
}

run_step() {
    local step="$1"
    shift
    printf '\n[%s] START %s\n' "$(date --iso-8601=seconds)" "${step}"
    "$@"
    local exit_code=$?
    if ((exit_code == 0)); then
        record_status "${step}" "SUCCESS" "completed"
        printf '[%s] COMPLETE %s\n' "$(date --iso-8601=seconds)" "${step}"
        return 0
    fi

    record_status "${step}" "FAILED" "exit_code=${exit_code}"
    printf '[%s] FAILED %s exit_code=%s\n' \
        "$(date --iso-8601=seconds)" "${step}" "${exit_code}"
    return 0
}

clone_locked() {
    local repository="$1"
    local revision="$2"
    local destination="$3"

    if [[ -d "${destination}/.git" ]]; then
        retry 5 git -C "${destination}" fetch --depth 1 origin "${revision}"
    elif [[ -e "${destination}" ]]; then
        local quarantine="${destination}.incomplete_${RUN_ID}"
        printf 'Quarantining incomplete Git destination: %s -> %s\n' \
            "${destination}" "${quarantine}"
        mv "${destination}" "${quarantine}"
        retry 5 git clone --filter=blob:none "${repository}" "${destination}"
        retry 5 git -C "${destination}" fetch --depth 1 origin "${revision}"
    else
        retry 5 git clone --filter=blob:none "${repository}" "${destination}"
        retry 5 git -C "${destination}" fetch --depth 1 origin "${revision}"
    fi

    git -C "${destination}" checkout --detach "${revision}"
    [[ "$(git -C "${destination}" rev-parse HEAD)" == "${revision}" ]]
}

download_url() {
    local url="$1"
    local destination="$2"
    local expected_size="${3:-}"
    local expected_md5="${4:-}"

    mkdir -p "$(dirname "${destination}")"
    rm -f "${destination}.sha256"
    wget --continue --tries=8 --timeout=60 "${url}" -O "${destination}"
    [[ -s "${destination}" ]]
    if [[ -n "${expected_size}" ]]; then
        local actual_size
        actual_size="$(stat -c '%s' "${destination}")"
        if [[ "${actual_size}" != "${expected_size}" ]]; then
            printf 'Size mismatch for %s: expected=%s actual=%s\n' \
                "${destination}" "${expected_size}" "${actual_size}"
            return 3
        fi
    fi
    if [[ -n "${expected_md5}" ]]; then
        local actual_md5
        actual_md5="$(md5sum "${destination}" | awk '{print $1}')"
        if [[ "${actual_md5}" != "${expected_md5}" ]]; then
            printf 'MD5 mismatch for %s: expected=%s actual=%s\n' \
                "${destination}" "${expected_md5}" "${actual_md5}"
            return 4
        fi
    fi
    sha256sum "${destination}" >"${destination}.sha256"
}

retry() {
    local attempts="$1"
    shift
    local attempt=1
    local exit_code=0

    while ((attempt <= attempts)); do
        "$@" && return 0
        exit_code=$?
        printf 'Attempt %s/%s failed with exit code %s; retrying in 30 seconds.\n' \
            "${attempt}" "${attempts}" "${exit_code}"
        sleep 30
        ((attempt += 1))
    done
    return "${exit_code}"
}

download_hf() {
    local repository="$1"
    local revision="$2"
    local destination="$3"
    shift 3

    mkdir -p "${destination}"
    if retry 3 env HF_ENDPOINT=https://hf-mirror.com "${HF}" download \
        "${repository}" "$@" --revision "${revision}" \
        --max-workers 2 --local-dir "${destination}"; then
        return 0
    fi

    printf 'Mirror failed for %s; retrying the official Hugging Face endpoint.\n' \
        "${repository}"
    retry 3 "${HF}" download "${repository}" "$@" --revision "${revision}" \
        --max-workers 2 --local-dir "${destination}"
}

download_qwen_vl() {
    local destination="${MODEL_ROOT}/stage2_vlm/qwen2_5_vl_3b_instruct"
    mkdir -p "${destination}"

    if "${MODELSCOPE}" download --model Qwen/Qwen2.5-VL-3B-Instruct \
        --local_dir "${destination}"; then
        return 0
    fi

    printf 'ModelScope failed for Qwen2.5-VL; using the locked Hugging Face revision.\n'
    download_hf Qwen/Qwen2.5-VL-3B-Instruct \
        66285546d2b821cf421d4f5eb2576359d3770cd3 "${destination}"
}

printf 'RUN_ID=%s\nWORKSPACE=%s\n' "${RUN_ID}" "${WORKSPACE}"

# Stage 1: code and comparatively small visual checkpoints are downloaded first.
run_step V0_mae_code clone_locked \
    https://github.com/facebookresearch/mae.git \
    efb2a8062c206524e35e47d04501ed4f544c0ae8 \
    "${CODE_ROOT}/stage1_visual/mae"
run_step V0_mae_weight download_url \
    https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth \
    "${MODEL_ROOT}/stage1_visual/mae_vit_base/mae_pretrain_vit_base.pth" \
    343249461

run_step V3_satmae_code clone_locked \
    https://github.com/sustainlab-group/SatMAE.git \
    0b210aceb37a14bbbd897110db5b104b3271d818 \
    "${CODE_ROOT}/stage1_visual/satmae"
run_step V3_satmae_weight download_hf \
    MVRL/satmae-vitbase-multispec-pretrain \
    0890e457fc6ed7b88671c985dcf5c2498a3d6ce2 \
    "${MODEL_ROOT}/stage1_visual/satmae_vit_base_multispec"

run_step V4_spectralgpt_code clone_locked \
    https://github.com/danfenghong/IEEE_TPAMI_SpectralGPT.git \
    56d2c4d5c7577e16075f0ca57bd6c4ba9d35a100 \
    "${CODE_ROOT}/stage1_visual/spectralgpt"
run_step V4_spectralgpt_weight retry 5 download_url \
    'https://zenodo.org/records/8412455/files/SpectralGPT.pth?download=1' \
    "${MODEL_ROOT}/stage1_visual/spectralgpt/SpectralGPT.pth" \
    1182294929 0464b11758bc309b02ee6616b58f0bed
run_step V4_spectralgpt_plus_weight retry 5 download_url \
    'https://zenodo.org/records/8412455/files/SpectralGPT+.pth?download=1' \
    "${MODEL_ROOT}/stage1_visual/spectralgpt/SpectralGPT+.pth" \
    1184014163 aeaa08388f0937e3f07ecbd7757f20dc

run_step V5_hypersigma_code clone_locked \
    https://github.com/WHU-Sigma/HyperSIGMA.git \
    07e9ea24e3072fcb5c3a92a2bcb8185e43b295b9 \
    "${CODE_ROOT}/stage1_visual/hypersigma"
run_step V5_hypersigma_base_weights download_hf \
    WHU-Sigma/HyperSIGMA \
    e0567395fbdfddbae994695baf5fc73358a1ec3c \
    "${MODEL_ROOT}/stage1_visual/hypersigma_base" \
    spat-vit-base-ultra-checkpoint-1599.pth \
    spec-vit-base-ultra-checkpoint-1599.pth

# Prithvi is a P1 model, but its checkpoint is small enough to acquire in this queue.
run_step V6_prithvi_code clone_locked \
    https://github.com/NASA-IMPACT/hls-foundation-os.git \
    3b6d401f3b4527059af0e44bd640225285e1933d \
    "${CODE_ROOT}/stage1_visual/prithvi_eo"
run_step V6_prithvi_weight download_hf \
    ibm-nasa-geospatial/Prithvi-EO-1.0-100M \
    f3a9ea7a1723621b0aeceb4de993093704d712c5 \
    "${MODEL_ROOT}/stage1_visual/prithvi_eo_100m"

# Stage 2: large LVLM checkpoints are downloaded one at a time.
run_step L0_qwen2_5_vl_weight download_qwen_vl

run_step L1_llava_code clone_locked \
    https://github.com/haotian-liu/LLaVA.git \
    c121f0432da27facab705978f83c4ada465e46fd \
    "${CODE_ROOT}/stage2_vlm/llava"
run_step L1_llava_weight download_hf \
    liuhaotian/llava-v1.5-7b \
    4481d270cc22fd5c4d1bb5df129622006ccd9234 \
    "${MODEL_ROOT}/stage2_vlm/llava_v1_5_7b"

run_step L2_geochat_code clone_locked \
    https://github.com/mbzuai-oryx/GeoChat.git \
    4850920e005a849bd224d0ce35aa9db031fa5155 \
    "${CODE_ROOT}/stage2_vlm/geochat"
run_step L2_geochat_weight download_hf \
    MBZUAI/geochat-7B \
    cca91eb4c40d833c60579a5af95a7514181fe291 \
    "${MODEL_ROOT}/stage2_vlm/geochat_7b"

run_step L3_skysensegpt_code clone_locked \
    https://github.com/Luo-Z13/SkySenseGPT.git \
    521f97e4adb12eea86da878ba7b608ce4a0eea13 \
    "${CODE_ROOT}/stage2_vlm/skysensegpt"
run_step L3_skysensegpt_weight download_hf \
    ll-13/SkySenseGPT-7B-CLIP-ViT \
    81aa3fb658af855b3b1e8724ab6fe23c83db4702 \
    "${MODEL_ROOT}/stage2_vlm/skysensegpt_7b"

# Conditional models: acquire official code, but never substitute third-party weights.
run_step L4_earthgpt_code clone_locked \
    https://github.com/wivizhang/EarthGPT.git \
    448feed537c36f100cc1e431a377eb3b3f50628e \
    "${CODE_ROOT}/stage2_vlm/earthgpt"
record_status L4_earthgpt_weight CONDITIONAL \
    'official repository exposes MMRS-1M data, not a verified model checkpoint'

run_step L5_agri_llava_code clone_locked \
    https://github.com/Agri-LLaVA-Anonymous/Agri-LLaVA.git \
    c74574a7a1affd8b2458eceae9fda3e5ad73fd49 \
    "${CODE_ROOT}/stage2_vlm/agri_llava"
record_status L5_agri_llava_weight CONDITIONAL \
    'no verified complete official checkpoint was published at protocol lock'

printf '\n[%s] DOWNLOAD QUEUE COMPLETE\n' "$(date --iso-8601=seconds)"
printf '%s\n' '--- status ---'
cat "${STATUS_FILE}"
printf '%s\n' '--- disk usage ---'
du -sh "${MODEL_ROOT}/stage1_visual" "${MODEL_ROOT}/stage2_vlm" \
    "${CODE_ROOT}/stage1_visual" "${CODE_ROOT}/stage2_vlm" 2>/dev/null || true
