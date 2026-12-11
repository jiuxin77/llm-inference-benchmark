"""Run one Llama generation baseline on a single NVIDIA L4."""
import argparse
import asyncio
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import measure, prompt_seed, summarize

MODEL = "unsloth/Llama-3.2-3B-Instruct"
REVISION = "006f5dcd1393c3add266de40994ba96225e9689d"
PROMPT_LENGTHS = (128, 512)
OUTPUT_TOKENS = 32
WARMUPS = 2
TRIALS = 10


async def measure_vllm(engine, prompt, sampling):
    request_id = uuid4().hex
    first_token_at = None
    count = 0
    finished = False
    start = perf_counter()
    async for result in engine.generate(
        prompt=prompt, sampling_params=sampling, request_id=request_id
    ):
        if result.outputs and result.outputs[0].token_ids:
            if first_token_at is None:
                first_token_at = perf_counter()
            count += len(result.outputs[0].token_ids)
        finished = result.finished
    end = perf_counter()
    if not finished or first_token_at is None or count != OUTPUT_TOKENS:
        raise RuntimeError(f"vLLM request ended with {count} output tokens")
    return {
        "ttft_ms": (first_token_at - start) * 1_000,
        "latency_ms": (end - start) * 1_000,
        "output_tokens": count,
    }


async def run_vllm(prompts):
    import vllm
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=MODEL,
            revision=REVISION,
            tokenizer_revision=REVISION,
            dtype="float16",
            tensor_parallel_size=1,
            max_model_len=max(PROMPT_LENGTHS) + OUTPUT_TOKENS,
            max_num_seqs=1,
            gpu_memory_utilization=0.8,
            enable_prefix_caching=False,
            skip_tokenizer_init=True,
        )
    )
    sampling = SamplingParams(
        temperature=0,
        min_tokens=OUTPUT_TOKENS,
        max_tokens=OUTPUT_TOKENS,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )
    rows = []
    try:
        for length, ids in prompts.items():
            prompt = {"prompt_token_ids": ids}
            for _ in range(WARMUPS):
                await measure_vllm(engine, prompt, sampling)
            samples = [await measure_vllm(engine, prompt, sampling) for _ in range(TRIALS)]
            rows.append(result_row(length, samples))
    finally:
        engine.shutdown()
    return rows, vllm.__version__


def result_row(length, samples):
    return {"prompt_tokens": length, "summary": summarize(samples), "samples": samples}


@torch.inference_mode()
def run_transformers(prompts):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()
    rows = []
    for length, ids in prompts.items():
        input_ids = torch.tensor([ids], device="cuda")
        for _ in range(WARMUPS):
            measure(model, input_ids, OUTPUT_TOKENS)
        samples = [measure(model, input_ids, OUTPUT_TOKENS) for _ in range(TRIALS)]
        rows.append(result_row(length, samples))
    return rows, transformers.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["transformers", "vllm"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L4":
        parser.exit(1, "Expose exactly one NVIDIA L4 to this process.\n")

    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    seed = prompt_seed(AutoTokenizer.from_pretrained(MODEL, revision=REVISION))
    prompts = {
        length: (seed * math.ceil(length / len(seed)))[:length] for length in PROMPT_LENGTHS
    }
    if args.backend == "transformers":
        rows, version = run_transformers(prompts)
    else:
        rows, version = asyncio.run(run_vllm(prompts))

    results = {
        "model": MODEL,
        "revision": REVISION,
        "backend": args.backend,
        "backend_version": version,
        "gpu": torch.cuda.get_device_name(0),
        "driver_version": driver,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "dtype": "float16",
        "concurrency": 1,
        "output_tokens_per_request": OUTPUT_TOKENS,
        "warmups_per_length": WARMUPS,
        "trials_per_length": TRIALS,
        "workload": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{args.backend} {row['prompt_tokens']} input tokens: {row['summary']}")


if __name__ == "__main__":
    main()
