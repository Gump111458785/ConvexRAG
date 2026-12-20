#!/usr/bin/env bash
set -euo pipefail

dataset=${1:-2wiki}
main_python=${PYTHON:-python}
prep_python=${PREP_PYTHON:-$main_python}
device=${DEVICE:-auto}
threads=${THREADS:-8}
batch_size=${BATCH_SIZE:-16}
run_dir=${RUN_DIR:-runs/$dataset}
model_dir=${MODEL_DIR:-inputs/bge-base-en-v1.5}

case "$dataset" in
  2wiki)
    source_path=${DATASET_SOURCE:-inputs/2wiki-parquet}
    source_url=${DATASET_URL:-https://huggingface.co/datasets/xanhho/2WikiMultihopQA}
    source_version=${DATASET_VERSION:-612bc5039a457880d9e7d84c3b0a4cf154b70e4f}
    ;;
  musique)
    source_path=${DATASET_SOURCE:-inputs/musique_v1.0.zip}
    source_url=${DATASET_URL:-https://github.com/StonyBrookNLP/musique}
    source_version=${DATASET_VERSION:-1.0}
    ;;
  *)
    printf 'Unsupported dataset: %s\n' "$dataset" >&2
    exit 2 ;;
esac

mkdir -p "$run_dir"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/$run_dir/matplotlib}"
export HF_HOME="${HF_HOME:-$PWD/inputs/hf-home}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1

if [[ ! -f "$run_dir/manifest.json" || ! -f "$run_dir/selected.jsonl" ]]; then
  "$prep_python" -u -m convexrag.data --dataset "$dataset" --source "$source_path" \
    --source-url "$source_url" --source-version "$source_version" --out "$run_dir"
fi
score_args=(--selection "$run_dir" --model "$model_dir" --out "$run_dir"
            --device "$device" --threads "$threads" --batch-size "$batch_size")
"$main_python" -u -m convexrag.scoring "${score_args[@]}" --pilot
"$main_python" -u -m convexrag.evaluate --pilot --selection "$run_dir" \
  --scores "$run_dir/pilot_scores.npz" --out "$run_dir"
"$main_python" -u -m convexrag.scoring "${score_args[@]}"
"$main_python" -u -m convexrag.evaluate --selection "$run_dir" \
  --scores "$run_dir/scores.npz" --out "$run_dir/results"
"$main_python" -u -m convexrag.extensions --selection "$run_dir" \
  --scores "$run_dir/scores.npz" --out "$run_dir/results"
"$main_python" -u -m convexrag.figures "$run_dir/results"
"$main_python" -VV
