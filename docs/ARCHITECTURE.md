# Neural Engine + Ollama architecture

## Goal

Improve local inference speed on this PC by combining:

- **Ollama** for model management and token generation
- **Intel AI Boost NPU** for side work that currently contends with decode
- **CPU** as the main decode device

Ollama 0.40.13 has no OpenVINO or NPU backend. The NPU is reached through OpenVINO, which already enumerates `CPU`, `GPU`, and `NPU` on this machine.

## Current path

```text
Client -> Ollama :11434 -> llama.cpp CPU runner
                              |
                              +-- Intel Graphics dropped (iGPU)
                              +-- NPU unused
```

Measured on 2026-12-28:

- `gemma3:4b`, `num_ctx=2048`, 80 generated tokens: **18.04 tok/s** decode, **115.5 tok/s** prompt, 100% CPU
- Same model with default context: loaded at **131072** context, process size **4.6 GB** vs **3.5 GB** at 2048
- Default load with 3 slots allocated **7680 MiB** of KV cache

The 131072 default is the largest avoidable cost on this box. Decode is memory-bandwidth bound, and a huge KV cache plus three slots increases RAM traffic even for short prompts.

## Device roles

| Device | Peak INT8 | Best job here | Poor job here |
| --- | --- | --- | --- |
| CPU (245K) | 9 TOPS platform share | Main LLM decode, large models already in Ollama | Embeddings during an active chat if NPU is free |
| iGPU (Intel Graphics) | 8 TOPS | Optional Vulkan/OpenVINO experiment | Assumed default: shares DDR5 with CPU |
| NPU (AI Boost 3720) | 13 TOPS | INT8/FP16 embeddings, rerank, small draft model, background classify | Full decode of 8B-30B Ollama models |
| GNA | scoring accelerator | Not used for LLM serving | LLM decode |

Installed Ollama models and where they should run:

| Model | Size | Decode device | NPU role |
| --- | --- | --- | --- |
| `gemma3:4b` | 3.3 GB | CPU via Ollama | draft / small-task candidate after OpenVINO export |
| `llama2:7b` | 3.8 GB | CPU via Ollama | none |
| `deepseek-r1:8b` | 5.2 GB | CPU via Ollama | none |
| `eriktonon/qwen3.8-uncensored` | 6.3 GB | CPU via Ollama | none |
| `0xroyce/plutus` | 5.7 GB | CPU via Ollama | none |
| `gpt-oss:20b` | 13 GB | CPU via Ollama | none |
| `qwen3-coder:30b` | 18 GB | CPU via Ollama | none |

NPU LLM serving wants a small INT8/INT4 OpenVINO IR, a short context, and a warm compiled cache. The current NPU driver is from September 2024 and should be updated before NPU benchmarks are treated as final.

## Target path

```text
Client
  -> Neural Engine gateway :11435
       |-- /api/generate, /api/chat     -> Ollama CPU (tuned context)
       |-- /api/embeddings             -> NPU worker, Ollama fallback
       |-- speculative draft tokens    -> small NPU model
       |-- target verify + accept      -> Ollama CPU
```

The gateway keeps the Ollama API so existing clients do not change. Speed comes from:

1. Smaller default KV cache on the Ollama path
2. NPU taking embedding/rerank work off the CPU
3. Speculative decoding: NPU proposes several tokens, CPU verifies them in one pass

## Why not run Ollama models on the NPU

- Ollama cannot select the NPU today.
- NPU graphs are static. Large or changing context recompiles and can exhaust NPU memory.
- Community Arrow Lake desktop numbers show NPU decode slower than CPU for 7B-8B class models.
- This PC has 128 GB RAM and no discrete GPU. The scarce resource is decode bandwidth and CPU time, not capacity. Offloading side work is the better use of 13 TOPS.

## Implementation phases

### Phase 1 — Ollama speed profile

Apply a smaller default context, one parallel slot, flash attention, and a longer keep-alive. Re-measure `gemma3:4b` and `deepseek-r1:8b`.

Success: default `gemma3:4b` load stays near the 3.5 GB / 2048-context footprint, and decode does not regress.

### Phase 2 — Gateway

Run `scripts/gateway.py` on port 11435. Inject `num_ctx` when the client omits it. Keep generation on Ollama.

### Phase 3 — NPU worker

Install `openvino-genai`. Export a small embedding model to OpenVINO IR. Serve embeddings on `NPU` with compiled-model cache. Fall back to Ollama if compile fails.

### Phase 4 — Speculative decode

Keep a 1B-class draft model resident on the NPU. The gateway asks the draft model for a short token window, then asks Ollama to verify. Accept the longest matching prefix.

### Phase 5 — Optional iGPU trial

Set `OLLAMA_IGPU_ENABLE=1` for one benchmark session only. Keep the iGPU path only if decode or prefill beats the tuned CPU baseline.

## Constraints

- Do not send 20B/30B models to the NPU.
- Cap NPU context. Large context is a known NPU failure mode.
- Prefer INT8/`Q8_0` embedding weights on the NPU. Aggressive 4-bit requantization can hurt embedding quality.
- Update the NPU driver before locking in NPU performance numbers.
- OpenVINO 2025.4.1 is installed. llama.cpp's OpenVINO backend currently documents a newer runtime; the gateway path uses OpenVINO GenAI instead of rebuilding Ollama.
