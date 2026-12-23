#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ $# -lt 1 || $# -gt 4 ]]; then
    echo "Usage: $0 DATASET [SPLIT] [OUTPUT_NAME] [--dry-run]" >&2
    exit 2
fi

dataset=$1
split=${2:-test}
out_name=${3:-"$dataset"_"$split"_self_refine_multi_scale_v2}
mode=${4:-}
if [[ -n "$mode" && "$mode" != --dry-run ]]; then
    echo "Invalid option: $mode" >&2
    exit 2
fi

for name in "$dataset" "$split" "$out_name"; do
    if [[ ! "$name" =~ ^[[:alnum:]_][[:alnum:]_.-]*$ ]]; then
        echo "Invalid dataset, split, or output name: $name" >&2
        exit 2
    fi
done

devices=${CUDA_VISIBLE_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0}}
if [[ ! "$devices" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Expected comma-separated device indices, got: $devices" >&2
    exit 2
fi
IFS=, read -r -a gpu_list <<< "$devices"
for (( i=0; i<${#gpu_list[@]}; i++ )); do
    for (( j=0; j<i; j++ )); do
        if [[ "${gpu_list[i]}" == "${gpu_list[j]}" ]]; then
            echo "Duplicate device index: ${gpu_list[i]}" >&2
            exit 2
        fi
    done
done

export PYTHONPATH="./${PYTHONPATH:+:$PYTHONPATH}"
model_dir=model_zoo/VideoMind-2B
pred_path="outputs_2b/$out_name"
chunks=${#gpu_list[@]}
uid_list=()
shopt -s nullglob dotglob

if [[ "$mode" != --dry-run ]]; then
    previous=("$pred_path"/*)
    if [[ ${#previous[@]} -ne 0 ]]; then
        echo "Refusing to score a reused directory: $pred_path" >&2
        exit 2
    fi
    mkdir -p -- "$pred_path"
fi

for (( i=0; i<chunks; i++ )); do
    args=(python videomind/eval/infer_auto.py
        --dataset "$dataset" --split "$split" --pred_path "$pred_path"
        --model_gnd_path "$model_dir" --model_ver_path "$model_dir"
        --model_pla_path "$model_dir" --chunk "$chunks" --index "$i")
    device=${gpu_list[i]}
    if [[ "$mode" == --dry-run ]]; then
        printf 'CUDA_VISIBLE_DEVICES=%q ASCEND_RT_VISIBLE_DEVICES=%q' "$device" "$device"
        printf ' %q' "${args[@]}"
        printf '\n'
    else
        CUDA_VISIBLE_DEVICES="$device" ASCEND_RT_VISIBLE_DEVICES="$device" "${args[@]}" &
        uid_list+=("$!")
    fi
done

score_args=(python videomind/eval/eval_auto.py "$pred_path" --dataset "$dataset")
if [[ "$mode" == --dry-run ]]; then
    printf '%q ' "${score_args[@]}"
    printf '\n'
    exit 0
fi

failed=0
for (( i=0; i<chunks; i++ )); do
    if ! wait "${uid_list[i]}"; then
        echo "Inference shard $i failed" >&2
        failed=1
    elif [[ "$chunks" == 1 ]]; then
        [[ -s "$pred_path/output.json" ]] || failed=1
    elif [[ ! -s "$pred_path/output_$i.json" ]]; then
        echo "Inference shard $i did not write a prediction file" >&2
        failed=1
    fi
done
if [[ "$failed" -ne 0 ]]; then
    echo "Incomplete predictions; scoring skipped" >&2
    exit 1
fi
"${score_args[@]}"
