# Local HTTP server

After [building and registering](BUILD.md), run:

```powershell
python run.py serve -m "MODEL_DIRECTORY" --cache-type q8 -c 4096 --alias exl3 --port 8000
```

Add compatible MTP flags if the model includes drafting weights. The model remains loaded; every serialized request has its own generation job and sampler. There is one active GPU request and four queue slots, without continuous batching. Normal launches need no `--config`.

Eligible 10–64-row projections use the packed kernels automatically when the
verified native build supports them. No kernel-selection flag is needed.
`--no-packed-mid` retains a reconstruction fallback for diagnosis.
Tiled prefill and paired MLP kernels are also automatic with a matching
verified build. Their [shape policy](PREFILL-MLP-FUSION.md) keeps dense fallback
where it is faster. `--no-packed-prefill` and `--no-mlp-pair` are diagnostic overrides.
Decode-sized dense GEMMs (GatedDeltaNet `in_proj_a`/`in_proj_b` and the BF16 MTP
draft projections) use the verified narrow GEMM automatically; `--no-narrow-gemm`
restores BLAS for diagnosis. [Measurements](DECODE-PROFILING.md).
Verified repacked-head ABI 3 also selects the supported compressed vocabulary
head automatically. It preserves FP16 or FP32 logits and their intermediate
rounding, shares the view with MTP when the head is shared, and falls back
when its memory budget cannot be met.
`/health` reports packed-head calls, allocated bytes and memory fallback.

`--execute` is no longer a runtime CLI flag. Launching a command runs it once
both installation execution permissions are enabled; native hash checks and
resource guards still apply.

Serving defaults to `--attention-profile auto`, selecting measured launch
geometry for supported GPUs, cache formats and occupied contexts. No enabling
flag is required. `--attention-profile default` restores inherited scheduling
for comparisons. See [dispatch and validation](HEAD-ATTENTION-PERFORMANCE.md).
Different split reductions can change rounding and a greedy continuation;
this control is available when reproducing the inherited schedule matters.

Experimental `--cache-policy POLICY.json` loads an offline per-layer attention
precision assignment. The [Stage 2 profile contract](KVCache-Research/STAGE2.md)
describes configuration binding, target/draft coverage and validation limits.

## API

Wait for readiness, then submit text:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/v1/models
$body = @{
  model = 'exl3'
  messages = @(@{role='user'; content='Write Python binary search.'})
  temperature = 0
} | ConvertTo-Json -Depth 5
$response = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
$response.choices[0].message.content
```

`/v1/chat/completions` applies the saved chat template. `/v1/completions` accepts a raw string prompt. Streaming uses SSE ending with `[DONE]`; `stream_options: {"include_usage": true}` adds a usage chunk. A compatible client uses base URL `http://127.0.0.1:8000/v1` and the chosen alias. Client API-key placeholders are unused: the server has no authentication and binds only to loopback.

HTTP requests must use `127.0.0.1` or `localhost` in `Host`. POST requests require
`Content-Type: application/json`. A supplied browser `Origin` must match the
request's scheme and Host, including its port; cross-site requests are rejected
before GPU admission. Native API clients normally send no Origin. Unexpected
engine exceptions return a fixed public error; diagnostic details remain in the
private artifacts. Loopback restrictions do not authenticate other local users.

Supported roles: system, developer, user, assistant and tool. Content is text by default. With `--mmproj on`, supported Qwen3.5 models also accept PNG/JPEG data-URL images in user messages; see [vision inputs and memory limits](VISION.md). Stop strings, audio/video, strict schemas and extra parameters are rejected. Bodies are capped at 1 MiB with vision off or 12 MiB with vision on. Send the full conversation with each request.

There is **no default output-token cap or fixed server output ceiling**. Omitting
`max_tokens`, or sending `null`, lets generation use the remaining context after
the rendered prompt, image tokens and draft reserve. Generation stops at the
model's end-of-sequence token, context capacity, or cancellation. Chat also
accepts `max_completion_tokens`; a positive integer in either field sets an
explicit client limit. Two non-null limits must agree. An explicit limit that
does not fit the remaining context is rejected before generation. Reasoning and
visible output share the same context budget. Clients may impose their own
limits or deadlines independently of these server defaults.

Chat requests may include `store: false`, as sent by some compatible clients.
The server has no stored-completions API: `true`, `null` and non-boolean values
are rejected before generation. This field does not change local run artifacts
or the separate `--prefix-cache` setting. Legacy `/v1/completions` does not
accept `store`.

## Reasoning

Thinking models emit `<think>...</think>` before their answer. The server splits that block into `reasoning_content`, separate from `content`, for both SSE deltas and non-streaming messages; tool-enabled turns buffer both channels the same way. Tool-looking text inside reasoning is never parsed as a call. No reasoning is invented: without markers the response is plain content.

`--reasoning on|off|auto` (default `auto`) forces or respects the template's thinking switch; `--reasoning-format none` keeps raw text instead of splitting. Per-request `chat_template_kwargs: {"enable_thinking": true|false}` overrides the default. `reasoning_effort` (top level, OpenAI's name, or in `chat_template_kwargs`) is passed to templates that take it: Qwen4 accepts `xhigh`, `high`, `low` and `off`. The server only checks that it is a short lowercase word and that the two places agree; a value the template rejects (Qwen4: `medium`) returns 400. An effort other than `off` turns thinking on and `off` turns it off, unless `enable_thinking` is also sent. No other template keys are accepted. Assistant `reasoning_content` history is passed to the native template on subsequent turns. `/v1/completions` is always raw. Generation budgets must leave room for reasoning: `max_tokens` counts reasoning plus visible tokens.

## Sampling

Greedy decoding is the default (`temperature: 0`, `top_p: 1`, `n: 1`). Serve flags set defaults and requests may override `temperature` [0,2], `top_p` (0,1], `top_k` [0,1000], `min_p` [0,1), `repetition_penalty` (0,2], `presence_penalty`/`frequency_penalty` [-2,2], and `seed` [0,2⁶³). Non-greedy requests use the vendored ComboSampler; `temperature: 0` or `top_k: 1` stays on the greedy path. `--batch-greedy` rejects stochastic sampling and penalties, including request overrides. Seeded sampling with MTP and penalties passed a dense Qwen-family GPU smoke test; broader sampling quality and determinism across devices or versions remain unvalidated.

### Speculative sampling with MTP

With `--mtp`, sampled requests (temperature > 0) use speculative sampling: the
MTP draft samples its tokens from its own top-K proposal instead of taking the
argmax, and verification accepts each draft with probability
min(1, p/q) and resamples a rejection from the residual max(0, p − q). Output
tokens follow exactly the same distribution as non-speculative sampling with the
same settings; only draft acceptance changes. Greedy requests are unchanged and
bit-identical. Requests with repetition, presence or frequency penalties keep
the previous exact-match verification, which is equally exact but accepts less.
It is on by default; `--spec-sampling off` is a diagnostic
override. `/health` reports `spec_sampling` round counters. Details,
distribution tests and measurements: [SPECULATIVE-SAMPLING.md](SPECULATIVE-SAMPLING.md).

## Backend controls

`-b / --prefill-chunk` (256–8192 in multiples of 256, serve default 1024) sets prompt tokens per prefill step, the analogue of llama.cpp `-b`. Larger chunks need more temporary VRAM; `-b 256` retains the previous setting. Non-server modes retain their 256-token default. `-ncmoe / --n-cpu-moe N` keeps routed experts of the first N MoE layers on CPU and `--cpu-moe all` offloads every MoE layer, backed by `cfg.infer_params.moe_cpu_offload`; this pins whole layers, not dynamic inactive-expert caching. Offload is rejected on dense models and when the extension lacks the CPU-MoE symbols, and is not GPU-validated here. Draft-model offload, `ngl`, `mmap`, and RoPE overrides are not offered.

`--prefill-gemm wmma` selects the native FP16-input, FP32-output GEMM on
gfx1101 for at least 64 rows and K/N dimensions divisible by 128. Accumulation
and output remain FP32. Other shapes and FP16 outputs keep the BLAS path.
The default is `auto`, selecting WMMA with a hash-verified extension exporting
prefill GEMM ABI 1 and BLAS otherwise. This is separate from `--smallm-kernel`, which controls
packed decode projections.

## Startup warm-up

Before reporting `ready=1`, serve compiles and loads the GPU kernels that
requests will need, so the first request runs at steady-state speed and no
Triton compile stalls a request later as occupied context grows. It runs a few
short throwaway generations (full prefill chunk, Triton row buckets, MTP
decode), then compiles every paged-attention variant reachable up to the
configured context without executing it. No pages, recurrent checkpoints or
sampler state survive into serving. Details and measurements are in
[COLD-START.md](COLD-START.md).

Warm-up is on by default. `--warmup off` is a diagnostic override that
restores the previous lazy behavior. A fully cached warm-up takes a few
seconds; the first launch after a new extension, Triton or context/cache
configuration compiles the new variants once (about 100 s for MiMo 9B at 131K
Q6) and later launches reuse the Triton disk cache.

The console prints `stage=warmup start=1 ...` and
`stage=warmup done=1 seconds=... attention_variants=... specializations=...`.
Any Triton specialization first used after ready prints
`stage=jit after_ready=1 kernel=<name> request=<n>` and increments
`jit_after_ready` in `/health` and `shutdown.json`. With warm-up on it should
stay 0; a nonzero value identifies a path warm-up does not cover.

## Prefix reuse

`--prefix-cache on` retains the backend's matching KV pages and recurrent
checkpoints between requests. It defaults to `off`. Reuse requires an identical
token prefix and, for hybrid models, a compatible recurrent checkpoint. Only
unchanged leading pages are reused; the changed portion is recomputed. MTP still
performs a real target pass before drafting.
The cache serves trusted local clients within one process; use `off` when
cross-request reuse is unwanted. It does not persist to disk or survive restart.
Timing and cached-token counts can reveal whether a guessed prefix was seen
earlier. Logical invalidation does not securely erase CPU/GPU memory.

The recurrent checkpoint cache is bounded to 1 GiB of host memory and the CPU KV
tier remains disabled. Requests have fresh sampling/RNG state. Cancellation,
generation failure, and uncertain cleanup discard reusable state. `/health`
reports reuse hits/misses, token totals, and live checkpoint memory.

See [storage and prefill measurements](PREFILL-PERFORMANCE.md) for the tested
chunk sizes, reuse correctness checks, and separate cold/reused latency results.

## Console and timings

The terminal shows model loading stages, device/context/KV/MTP/VRAM summary, readiness, and per-request prefill/first-token/decode timing plus cancellation, errors, and shutdown. The full child log stays in `process.log`; the console uses a bounded relay; routine serving status excludes prompts and completions. Usage carries a `timings` object with `prefill_seconds`, `first_token_seconds` (prefill plus first decode iteration, not pure prefill), `decode_seconds`, `total_seconds`, and matching `*_tokens_per_second` rates.

Prefill timing measures synchronized prefill calls and reports their actual token
count (normally prompt length minus the first decode input). First-token latency
also includes generator setup and the first decode iteration. Decode timing
excludes the entire first emitting iteration, including its MTP tokens; a single
emitting iteration has no measurable decode rate and prints `n/a`. MTP requests
also show accepted/rejected draft tokens. These additive fields are runtime
extensions to the standard usage counters.

With prefix reuse, `prefill_tokens` includes cached and computed input tokens;
`prefill_computed_tokens` and `prefill_cached_tokens` separate them. The prefill
rate divides only computed tokens by the time spent in prefill calls that did
computation. `prefill_wall_seconds` includes generator setup, cache lookup,
recurrent restoration, and gaps between chunks, ending before the first decode
iteration. Cached tokens never inflate compute throughput. First-token latency
is the useful comparison when evaluating prefix-reuse gains.

[llama.cpp flag mapping and limits](LLAMA-CPP-COMPATIBILITY.md).

[Function tools](TOOL-CALLING.md) use the supported Chat Completions contract without a client allowlist or OpenCode dependency. Responses API and Anthropic Messages are not implemented.

## Lifecycle

There is **no overall server lifetime timeout or default request deadline**.
Stop with Ctrl+C or create the `stop` file in the printed run artifact directory.
`--request-timeout` defaults to `0` (disabled). A positive integer explicitly sets
a deadline in seconds covering body upload, queueing, generation and streaming;
there is no 900-second ceiling. Remove an old `--request-timeout 900` argument,
or set it to `0`, to disable that explicitly requested deadline. Disconnects,
cancellation, shutdown, and resource/error safeguards remain active even with
deadlines disabled. Non-server measurement modes retain a bounded capture
duration and their own generation settings.

A confirmed clean shutdown after Ctrl+C or an explicit stop exits successfully.
The private `monitor.json` records `stop_reason: "user_stop"` and retains the
child's original exit code, which may indicate SIGTERM after Uvicorn cleanup.
Missing or failed cleanup, resource-limit stops, and monitoring errors still
report failure.

Cancellation is observed between GPU iterations. Disconnects release slots; GPU generation failures mark the engine unavailable until restart. Invalid model tool syntax produces a protocol error without poisoning the engine. `/health` reports readiness, counters, detected tool protocol and allocator memory. Allocator bytes are not total adapter residency.

Run artifacts include prompts, output/token IDs, provenance, logs and monitoring. Request-finished records also retain the already collected MTP draft rounds (generated-token position, draft width, accepted count) for diagnostics. They are private and ignored. Public networking, authentication, broad model support and extended soak behavior require separate work.

Exact fresh-versus-reused output equivalence is not established for long MTP
continuations: a 30K prompt produced a late wording difference on both tested
WMMA kernels. See [RUNTIME-PERFORMANCE.md](RUNTIME-PERFORMANCE.md) for the
measured cache benefits, verification-round differences and validation limits.

## Optional HTTP dependencies

The launcher can add an ignored `.runtime/server-deps` overlay for serving. `runtime.server_deps` overrides its location. Alternatively install compatible HTTP dependencies in your dedicated inference environment.

Inspect the dependency plan first:

```bash
"$EXL3_PYTHON" -m pip install --dry-run -r requirements-server.txt
```

If shared dependencies already satisfy that plan, an unused overlay can hold the HTTP packages:

```bash
"$EXL3_PYTHON" -m pip install --target .runtime/server-deps --no-deps -r requirements-server.txt
PYTHONPATH=.runtime/server-deps:src "$EXL3_PYTHON" -m unittest discover -s tests -p test_server.py
```

`--no-deps` is appropriate only after checking shared dependencies; the pinned file is not a full inference environment. See [DEPENDENCIES.md](DEPENDENCIES.md).
