# Neural Engine

Local inference planner for this PC: Intel Core Ultra 5 245K, Intel AI Boost NPU, Intel Graphics, 128 GB RAM, and Ollama 0.40.13.

Ollama currently runs every model on the CPU. The NPU is present and visible to OpenVINO, but Ollama has no NPU backend. On this desktop the NPU is a co-processor, not a replacement for CPU decode.

## What the scan found

| Item | Value |
| --- | --- |
| CPU | Intel Core Ultra 5 245K, 14 cores / 14 threads |
| RAM | 128 GB DDR5 (4 x 32 GB Corsair, 4400 MT/s configured) |
| NPU | Intel AI Boost, architecture 3720, 13 INT8 TOPS, driver 32.0.100.3053 (2024-09-23) |
| iGPU | Intel Graphics, 64 EUs, OpenVINO device `GPU` |
| Discrete GPU | None detected |
| OpenVINO | 2025.4.1, devices `CPU`, `GPU`, `NPU` |
| Ollama | 0.40.13, CPU runner, iGPU dropped unless `OLLAMA_IGPU_ENABLE=1` |
| Measured baseline | `gemma3:4b` decode **18.04 tok/s** at `num_ctx=2048` |

Default Ollama settings on this machine load `gemma3:4b` with context **131072** and **3** parallel slots. That created a **7680 MiB** KV cache. The same model at context 2048 used 3.5 GB total.

## Speed plan

Keep Ollama as the chat/completions engine. Use the NPU for work that would otherwise steal CPU time from decode.

1. **Tune Ollama first.** Cap default context, drop parallel slots for interactive use, enable flash attention, keep the active model loaded.
2. **Do not move main decode onto the NPU.** Arrow Lake NPU 3 is built for efficient offload. Desktop CPU decode is the faster path for the models already installed.
3. **Put embeddings, rerank, and a small draft model on the NPU.** That frees the CPU for token generation and is the realistic speed win.
4. **Measure the iGPU before enabling it.** Ollama can use Intel Graphics through Vulkan, but this desktop iGPU shares the same DDR5 pool as the CPU and often loses on decode.

Details are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Run the scan

```powershell
python scripts\scan_system.py
python scripts\scan_system.py --json
```

## Recommended Ollama settings

These are recommendations only. They are not applied automatically.

```powershell
$env:OLLAMA_CONTEXT_LENGTH = "8192"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KEEP_ALIVE = "30m"
```

Restart Ollama after changing them. Keep `OLLAMA_IGPU_ENABLE` unset until a CPU vs iGPU benchmark on this machine says otherwise.

## Gateway

`scripts/gateway.py` is an Ollama-compatible proxy on port `11435`. It forwards generation to Ollama and injects a smaller default context when the client does not set one.

```powershell
python scripts\gateway.py
```

Point clients at `http://127.0.0.1:11435`. Ollama stays on `11434`.

## Check the speed difference

Keep the gateway running, then compare default Ollama with the gateway:

```powershell
python scripts\bench.py --compare
```

That unloads `gemma3:4b`, runs the same prompt on port `11434` and port `11435`, and prints load time, prompt tok/s, decode tok/s, wall time, and `ollama ps`.

Read these fields:

- **decode tok/s** — generation speed after the first token
- **prompt tok/s** — prompt processing speed
- **load** — cold model load time
- **wall** — total time you wait
- **CONTEXT / SIZE** in `ollama ps` — default Ollama should show `131072` and a larger process; the gateway should show `8192` and a smaller process

For a single endpoint:

```powershell
python scripts\bench.py --url http://127.0.0.1:11434
python scripts\bench.py --url http://127.0.0.1:11435
```

