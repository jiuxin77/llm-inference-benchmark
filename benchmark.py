"""Measure warm, batch-one Transformers generation on Apple Metal."""
import argparse
import json
import math
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


class TokenTimer:
    def __init__(self):
        self.prompt_pending = True
        self.first_token_at = None
        self.output_tokens = 0

    def put(self, value):
        if self.prompt_pending:
            self.prompt_pending = False
            return
        if self.first_token_at is None:
            self.first_token_at = perf_counter()
        self.output_tokens += value.numel()

    def end(self):
        pass


def measure(model, input_ids, output_tokens):
    streamer = TokenTimer()
    synchronize = torch.cuda.synchronize if input_ids.is_cuda else torch.mps.synchronize
    synchronize()
    start = perf_counter()
    model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        streamer=streamer,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        use_cache=True,
        min_new_tokens=output_tokens,
        max_new_tokens=output_tokens,
        pad_token_id=model.generation_config.eos_token_id[0]
        if isinstance(model.generation_config.eos_token_id, list)
        else model.generation_config.eos_token_id,
    )
    synchronize()
    end = perf_counter()
    if streamer.first_token_at is None or streamer.output_tokens != output_tokens:
        raise RuntimeError("Generation did not return the expected number of tokens")
    return {
        "ttft_ms": (streamer.first_token_at - start) * 1_000,
        "latency_ms": (end - start) * 1_000,
        "output_tokens": streamer.output_tokens,
    }


def prompt_seed(tokenizer):
    prompt = (
        "In an engineering experiment, steady-state measurements depend on the workload. "
        "Describe how an experiment can isolate the effect of a single variable. "
    )
    return tokenizer.encode(prompt, add_special_tokens=False)


def summarize(samples):
    latencies = sorted(sample["latency_ms"] for sample in samples)
    return {
        "ttft_p50_ms": statistics.median(sample["ttft_ms"] for sample in samples),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": latencies[math.ceil(len(latencies) * 0.95) - 1],
        "output_tokens_per_second": (
            sum(sample["output_tokens"] for sample in samples) * 1_000 / sum(latencies)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prompt-tokens", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if min(*args.prompt_tokens, args.output_tokens, args.trials) < 1 or args.warmups < 0:
        parser.error("Token lengths and trials must be positive, warmups must be nonnegative.")
    if not torch.backends.mps.is_available():
        parser.exit(1, "PyTorch cannot access MPS on this machine.\n")

    print(f"Loading {args.model} on MPS", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.float16
    ).to("mps").eval()
    revision = model.config._commit_hash or args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    seed = prompt_seed(tokenizer)
    results = {
        "model": args.model,
        "revision": revision,
        "backend": "transformers-mps",
        "dtype": "float16",
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "warmups_per_length": args.warmups,
        "trials_per_length": args.trials,
        "workload": [],
    }
    with torch.inference_mode():
        for length in args.prompt_tokens:
            token_ids = (seed * math.ceil(length / len(seed)))[:length]
            input_ids = torch.tensor([token_ids], device="mps")
            for _ in range(args.warmups):
                measure(model, input_ids, args.output_tokens)
            samples = []
            for _ in range(args.trials):
                samples.append(measure(model, input_ids, args.output_tokens))
            summary = summarize(samples)
            results["workload"].append(
                {"prompt_tokens": length, "summary": summary, "samples": samples}
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(f"{length} input tokens: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
