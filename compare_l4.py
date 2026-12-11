"""Render the completed paired L4 run as one Markdown table."""
import argparse
import json
from pathlib import Path

MATCHED_FIELDS = (
    "model", "revision", "gpu", "driver_version", "cuda", "torch", "dtype",
    "concurrency", "output_tokens_per_request", "warmups_per_length", "trials_per_length",
)
COLUMNS = (
    "ttft_p50_ms", "latency_p50_ms", "latency_p95_ms", "output_tokens_per_second",
)


def render(results):
    baseline, candidate = results
    for field in MATCHED_FIELDS:
        if baseline[field] != candidate[field]:
            raise ValueError(f"Results differ on {field}")

    table = [
        "| Input tokens | Backend | TTFT p50 (ms) | E2E p50 (ms) | E2E p95 (ms) | Output tokens/s |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    by_backend = {}
    for expected, result in zip(("transformers", "vllm"), results):
        if result["backend"] != expected:
            raise ValueError(f"Expected results from {expected}")
        rows = {row["prompt_tokens"]: row for row in result["workload"]}
        if set(rows) != {128, 512} or len(result["workload"]) != 2:
            raise ValueError(f"Expected one 128-token row and one 512-token row for {expected}")
        for row in rows.values():
            if len(row["samples"]) != result["trials_per_length"]:
                raise ValueError(f"Incomplete samples for {expected}")
            if any(s["output_tokens"] != result["output_tokens_per_request"] for s in row["samples"]):
                raise ValueError(f"Unexpected output length for {expected}")
        by_backend[expected] = rows

    for length in (128, 512):
        for backend, label in (("transformers", "Transformers"), ("vllm", "vLLM")):
            summary = by_backend[backend][length]["summary"]
            values = " | ".join(f"{summary[key]:.2f}" for key in COLUMNS)
            table.append(f"| {length} | {label} | {values} |")
    return "\n".join(table) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    results = [
        json.loads((directory / f"{backend}.json").read_text(encoding="utf-8"))
        for backend in ("transformers", "vllm")
    ]
    table = render(results)
    (directory / "comparison.md").write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    main()
