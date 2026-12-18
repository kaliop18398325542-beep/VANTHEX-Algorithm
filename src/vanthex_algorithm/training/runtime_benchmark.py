"""Reproducible KV-cache and streaming latency benchmark for VANTHEX."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from .runtime import RuntimeConfig, VANTHEXRuntime


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.999999)))
    return ordered[index]


def _measure_mode(args, use_kv_cache: bool) -> dict:
    config = RuntimeConfig(
        model_width=args.model_width,
        max_sequence_length=args.max_sequence_length,
        num_layers=args.layers,
        feedforward_width=args.feedforward_width,
        num_heads=args.num_heads,
        max_concurrent_requests=1,
        max_pending_requests=0,
        max_new_tokens=args.max_new_tokens,
        use_kv_cache=use_kv_cache,
    )
    runtime = VANTHEXRuntime(config=config, weights_path=args.weights)
    runtime.start()
    ttft_ms: list[float] = []
    total_ms: list[float] = []
    inter_token_ms: list[float] = []
    token_counts: list[int] = []
    try:
        for index in range(args.warmup + args.repeats):
            start = time.perf_counter()
            first_token_at = None
            previous_token_at = None
            run_inter_token_ms = []
            token_count = 0
            for event in runtime.stream_generate(
                args.prompt, max_new_tokens=args.max_new_tokens, temperature=0.0
            ):
                now = time.perf_counter()
                if event["event"] == "token":
                    if first_token_at is None:
                        first_token_at = now
                    if previous_token_at is not None:
                        run_inter_token_ms.append((now - previous_token_at) * 1000.0)
                    previous_token_at = now
                elif event["event"] == "done":
                    token_count = int(event["generated_tokens"])
            elapsed = time.perf_counter() - start
            if index >= args.warmup:
                total_ms.append(elapsed * 1000.0)
                ttft_ms.append(
                    0.0 if first_token_at is None else (first_token_at - start) * 1000.0
                )
                token_counts.append(token_count)
                inter_token_ms.extend(run_inter_token_ms)
    finally:
        runtime.close(wait=True)

    total_seconds = sum(total_ms) / 1000.0
    total_tokens = sum(token_counts)
    return {
        "kv_cache": use_kv_cache,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "prompt_utf8_bytes": len(args.prompt.encode("utf-8")),
        "generated_tokens_total": total_tokens,
        "tokens_per_second": round(total_tokens / total_seconds, 3) if total_seconds else 0.0,
        "ttft_ms_p50": round(_percentile(ttft_ms, 0.50), 3),
        "ttft_ms_p95": round(_percentile(ttft_ms, 0.95), 3),
        "request_latency_ms_p50": round(_percentile(total_ms, 0.50), 3),
        "request_latency_ms_p95": round(_percentile(total_ms, 0.95), 3),
        "inter_token_latency_ms_p50": round(_percentile(inter_token_ms, 0.50), 3),
        "inter_token_latency_ms_p95": round(_percentile(inter_token_ms, 0.95), 3),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark VANTHEX KV cache and streaming latency")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--prompt", default="VANTHEX runtime benchmark")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--model-width", type=int, default=32)
    parser.add_argument("--max-sequence-length", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--feedforward-width", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.repeats < 1 or args.warmup < 0 or args.max_new_tokens < 1:
        raise SystemExit("repeats/max-new-tokens must be positive and warmup non-negative")
    if not args.prompt:
        raise SystemExit("prompt must not be empty")

    report = {
        "benchmark": "vanthex-runtime-kv-cache-v1",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "results": [
            _measure_mode(args, True),
            _measure_mode(args, False),
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
