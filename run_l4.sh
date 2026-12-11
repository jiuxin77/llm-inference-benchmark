#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
run_dir=$(mktemp -d "$PWD/l4-results.XXXXXX")
mkdir -p .cache/huggingface
image=llama-l4-benchmark:v0.10.2
docker build -f Dockerfile.l4 -t "$image" .
for backend in transformers vllm; do
  docker run --rm --gpus 'device=0' --ipc=host \
    -e HF_HOME=/model-cache -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    -v "$PWD:/benchmark:ro" \
    -v "$PWD/.cache/huggingface:/model-cache" \
    -v "$run_dir:/results" \
    "$image" "$backend" --output "/results/$backend.json"
done
docker run --rm --entrypoint python3 \
  -v "$PWD:/benchmark:ro" -v "$run_dir:/results" \
  "$image" compare_l4.py /results
printf 'Results: %s\n' "$run_dir"
