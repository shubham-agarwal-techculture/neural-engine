"""Compare Ollama generation speed across endpoints and context sizes."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_PROMPT = "Count from 1 to 40, one number per line, no extra text."


def post_json(url: str, payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def tokens_per_second(count: Any, duration_ns: Any) -> float:
    if not count or not duration_ns:
        return 0.0
    return round(float(count) / (float(duration_ns) / 1e9), 2)


def stop_model(model: str) -> None:
    subprocess.run(["ollama", "stop", model], check=False, capture_output=True, text=True)
    time.sleep(1)


def loaded_status() -> str:
    completed = subprocess.run(
        ["ollama", "ps"],
        check=False,
        capture_output=True,
        text=True,
    )
    return (completed.stdout or completed.stderr or "").strip()


def run_once(
    base_url: str,
    model: str,
    prompt: str,
    num_predict: int,
    num_ctx: int | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": num_predict,
        },
    }
    if num_ctx is not None:
        payload["options"]["num_ctx"] = num_ctx

    started = time.perf_counter()
    result = post_json(base_url.rstrip("/") + "/api/generate", payload)
    wall_s = round(time.perf_counter() - started, 2)
    return {
        "wall_s": wall_s,
        "load_s": round((result.get("load_duration") or 0) / 1e9, 2),
        "prompt_tokens": result.get("prompt_eval_count") or 0,
        "prompt_tok_s": tokens_per_second(
            result.get("prompt_eval_count"), result.get("prompt_eval_duration")
        ),
        "decode_tokens": result.get("eval_count") or 0,
        "decode_tok_s": tokens_per_second(result.get("eval_count"), result.get("eval_duration")),
        "total_s": round((result.get("total_duration") or 0) / 1e9, 2),
    }


def print_run(label: str, metrics: dict[str, Any]) -> None:
    print(f"{label}")
    print(f"  wall:          {metrics['wall_s']} s")
    print(f"  load:          {metrics['load_s']} s")
    print(f"  prompt:        {metrics['prompt_tokens']} tok  {metrics['prompt_tok_s']} tok/s")
    print(f"  decode:        {metrics['decode_tokens']} tok  {metrics['decode_tok_s']} tok/s")
    print(f"  total:         {metrics['total_s']} s")
    print("  ollama ps:")
    for line in loaded_status().splitlines():
        print(f"    {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Ollama / gateway generation speed.")
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--num-predict", type=int, default=80)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compare default Ollama on :11434 with the gateway on :11435",
    )
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--num-ctx", type=int, default=None)
    args = parser.parse_args()

    if args.compare:
        print("Unloading model so each run starts cold.\n")
        stop_model(args.model)
        baseline = run_once(
            "http://127.0.0.1:11434",
            args.model,
            args.prompt,
            args.num_predict,
            None,
        )
        print_run("A) Ollama default  http://127.0.0.1:11434", baseline)

        print()
        stop_model(args.model)
        tuned = run_once(
            "http://127.0.0.1:11435",
            args.model,
            args.prompt,
            args.num_predict,
            None,
        )
        print_run("B) Gateway         http://127.0.0.1:11435", tuned)

        print()
        decode_delta = round(tuned["decode_tok_s"] - baseline["decode_tok_s"], 2)
        wall_delta = round(baseline["wall_s"] - tuned["wall_s"], 2)
        print("Difference (gateway vs default)")
        print(f"  decode tok/s:  {decode_delta:+} ")
        print(f"  wall time:     {wall_delta:+} s faster if positive")
        return

    metrics = run_once(args.url, args.model, args.prompt, args.num_predict, args.num_ctx)
    print_run(args.url, metrics)


if __name__ == "__main__":
    main()
