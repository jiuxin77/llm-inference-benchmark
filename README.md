# LLM Inference Optimization & Benchmarking

I built a reproducible benchmark for measuring how model choice, input length, and inference backend affect **time to first token (TTFT), end-to-end latency, and generation throughput**. I first validated the measurement pipeline with Llama 3.2 3B Instruct and Qwen3-4B on an Apple M4 Pro, then ran a controlled comparison of Hugging Face Transformers and vLLM using the same Llama checkpoint on a single NVIDIA L4.

On the L4, vLLM reduced median end-to-end latency by **10–12%** and increased output throughput by **11–13%** across the two input lengths. This is a single-request baseline for future concurrency and quantization experiments.

## Measured results

### Apple M4 Pro | Transformers and PyTorch MPS

MacBook Pro with an Apple M4 Pro, 24 GB unified memory, macOS 15.7.9, PyTorch 2.8.0, and Transformers 4.57.6. The models were loaded and measured separately.

| Input tokens | Model | TTFT p50 (ms) | End-to-end p50 (ms) | End-to-end p95 (ms) | Output tokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Llama 3.2 3B Instruct | 139.28 | 1,239.06 | 1,265.44 | 25.87 |
| 128 | Qwen3-4B | 190.09 | 1,588.31 | 1,611.29 | 20.12 |
| 512 | Llama 3.2 3B Instruct | 506.09 | 1,814.37 | 1,858.58 | 17.63 |
| 512 | Qwen3-4B | 671.38 | 2,418.67 | 2,433.34 | 13.23 |

Raw results with 20 measured requests per model: [Llama on MPS](results-llama.json) and [Qwen on MPS](results.json).

### NVIDIA L4 | Transformers and vLLM

Single NVIDIA L4 24 GB on a Google Cloud Spot VM, with CUDA 12.8, NVIDIA driver 580.196.07, and PyTorch 2.8.0+cu128. Both backends used the same Llama 3.2 3B Instruct checkpoint and the same synthetic input token IDs. Transformers 4.57.6 used PyTorch SDPA. vLLM 0.10.2 used its V1 engine with FlashAttention, CUDA graphs, and cross-request prefix caching disabled.

| Input tokens | Backend | TTFT p50 (ms) | End-to-end p50 (ms) | End-to-end p95 (ms) | Output tokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Transformers | 39.02 | 1,036.88 | 1,054.09 | 30.89 |
| 128 | vLLM | 34.37 | 913.19 | 916.43 | 35.04 |
| 512 | Transformers | 70.18 | 1,050.13 | 1,074.01 | 30.52 |
| 512 | vLLM | 64.10 | 945.57 | 948.36 | 33.87 |

Raw results with 20 measured requests per backend: [Transformers on L4](l4-spot-results/transformers.json) and [vLLM on L4](l4-spot-results/vllm.json). See also the [generated L4 comparison table](l4-spot-results/comparison.md).

## Measurement protocol

- Each FP16 run used greedy decoding, one request at a time, an active generation KV cache, and exactly 32 generated tokens. Each input length received two warmup requests and ten measured requests.
- **TTFT** starts at the generation call and ends when the first generated token ID reaches the Python caller. **End-to-end latency** ends when generation finishes. Timings exclude model loading, input tokenization, text rendering, and HTTP. The vLLM measurement includes communication with its local worker process.
- **Throughput** is total generated tokens divided by total measured request time. The reported **p95** uses nearest rank, so with ten requests it equals the slowest measured request.
- The Mac table compares two different models under MPS. The L4 table holds hardware, model, precision, input token IDs, and concurrency constant while changing the backend. The L4 results describe this workload and do not establish a concurrency or serving-capacity result.

## Reproduce the Mac baseline

Run from the repository root on an Apple Silicon Mac with MPS support and ARM64 Python 3.13. The first run downloads model weights. The examples write new files under `runs/`.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export HF_HOME="$PWD/.cache/huggingface"

.venv/bin/python benchmark.py \
  --model unsloth/Llama-3.2-3B-Instruct \
  --revision 006f5dcd1393c3add266de40994ba96225e9689d \
  --prompt-tokens 128 512 --output-tokens 32 --warmups 2 --trials 10 \
  --output runs/mac-llama.json

.venv/bin/python benchmark.py \
  --model Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --prompt-tokens 128 512 --output-tokens 32 --warmups 2 --trials 10 \
  --output runs/mac-qwen.json
```

The pinned Unsloth Llama snapshot is the checkpoint used for both the Mac and L4 runs. Both weight shards were verified against the SHA-256 hashes published for Meta's official checkpoint.

## Reproduce the L4 comparison

Use an x86-64 Linux host with one NVIDIA L4 exposed to Docker, NVIDIA Container Toolkit, and a driver compatible with CUDA 12.8. Allow disk space for the container image and approximately 6.4 GB of model weights. From the repository root:

```bash
nvidia-smi
bash run_l4.sh
```

The launcher uses the vLLM 0.10.2 CUDA image and pins Transformers to 4.57.6. It runs the two backends sequentially with a shared model cache. Each invocation writes `transformers.json`, `vllm.json`, and `comparison.md` to a fresh `l4-results.XXXXXX` directory. During the reported run, I used the official base image with Transformers 4.57.6 installed into a mounted dependency directory to get past a stalled Docker image build. The backend versions and benchmark code were the same.

## Project layout

- [benchmark.py](benchmark.py) runs the Mac baseline and provides the Transformers token timer, prompt construction, and metric summaries.
- [cloud_benchmark.py](cloud_benchmark.py) runs the L4 workload against either backend.
- [run_l4.sh](run_l4.sh) launches the two backends with the environment defined in [Dockerfile.l4](Dockerfile.l4).
- [compare_l4.py](compare_l4.py) verifies that the result files match the paired test setup and generates the Markdown comparison.
