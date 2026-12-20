#!/usr/bin/env bash
set -euo pipefail

endpoint=${1:-https://huggingface.co}
assets=${2:-all}
case "$endpoint" in
  https://huggingface.co|https://hf-mirror.com) ;;
  *) printf 'Unsupported source: %s\n' "$endpoint" >&2; exit 2 ;;
esac

model_revision=a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
wiki_revision=612bc5039a457880d9e7d84c3b0a4cf154b70e4f
model_dir=inputs/bge-base-en-v1.5
wiki_dir=inputs/2wiki-parquet
mkdir -p "$model_dir" "$wiki_dir"

fetch() {
  local url=$1 destination=$2 expected=${3:-}
  if [[ -f "$destination" ]]; then
    if [[ -z "$expected" ]] || sha256sum --check --status <<< "$expected  $destination"; then
      return
    fi
    printf 'Existing file has incorrect SHA256: %s\n' "$destination" >&2
    return 1
  fi
  printf 'Downloading %s\n' "$destination"
  curl --noproxy '*' --fail --silent --show-error --location --continue-at - \
    --connect-timeout 12 --speed-limit 1024 --speed-time 45 --retry 2 \
    --output "$destination.part" "$url"
  if [[ -n "$expected" ]]; then
    sha256sum --check <<< "$expected  $destination.part"
  fi
  mv "$destination.part" "$destination"
}

fetch_model() {
  local base="$endpoint/BAAI/bge-base-en-v1.5/resolve/$model_revision"
  local file
  for file in config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt; do
    fetch "$base/$file" "$model_dir/$file"
  done
  fetch "$base/model.safetensors" "$model_dir/model.safetensors" \
    c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7
}

fetch_wiki() {
  local base="$endpoint/datasets/xanhho/2WikiMultihopQA/resolve/$wiki_revision"
  fetch "$base/dev.parquet" "$wiki_dir/dev.parquet" \
    c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d
  fetch "$base/train.parquet" "$wiki_dir/train.parquet" \
    a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52
}

case "$assets" in
  data) fetch_wiki; exit ;;
  model) fetch_model; exit ;;
  all) ;;
  *) printf 'Unsupported asset group: %s\n' "$assets" >&2; exit 2 ;;
esac

fetch_model &
model_pid=$!
fetch_wiki &
wiki_pid=$!
status=0
wait "$model_pid" || status=1
wait "$wiki_pid" || status=1
exit "$status"
