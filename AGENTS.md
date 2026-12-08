# EXL3-AMD repository guidance

## Project and layout

EXL3-AMD is an experimental Python 3.11+ EXL3 inference runtime for AMD GPUs. It provides a CLI and a local OpenAI-compatible HTTP server backed by a vendored ExLlamaV3 ROCm implementation. Windows launches inference through WSL; Linux can launch the backend directly.

- `run.py`: user-facing CLI entry point.
- `src/quantlab/`: runtime integration, HTTP serving, telemetry, and tool-call handling.
- `scripts/`: registration, operations, and benchmarking utilities.
- `kernels/exl3/`: native AMD GPU kernel work.
- `vendor/rocm-exl3/`: vendored upstream backend; keep changes targeted and preserve attribution.
- `configs/`: configuration examples and local worksheets.
- `tests/`: unit and contract coverage.
- `docs/`: build, dependencies, serving, formats, optimization, and validation guidance.

Read `README.md` and relevant documentation before changing behavior. Consult `docs/BUILD.md` and `docs/DEPENDENCIES.md` for environment requirements, `docs/SERVING.md` and `docs/TOOL-CALLING.md` for API behavior, and `docs/VALIDATION.md` for recorded validation limits.

## Engineering standards

- Act like a high-performing senior engineer: be concise, direct, and execution-focused.
- Choose simple, maintainable, production-friendly solutions that are easy to read, debug, and modify.
- Use the smallest solution that solves the problem well. Avoid unnecessary abstractions, extra layers, and large dependencies for small features.
- Keep APIs small, behavior explicit, and naming clear. Follow surrounding code conventions.
- Inspect relevant code before editing, preserve unrelated work, and keep changes focused on the requested task.
- Update documentation when CLI flags, configuration, setup, or observable API behavior changes.
- Promote measured inference improvements to the primary runtime automatically after correctness and regression validation. Do not leave a validated improvement opt-in; retain guarded fallbacks for unsupported cases and diagnostic overrides when useful.

## Runtime boundaries

- Preserve explicit execution permissions, offline model loading, native extension verification, resource guards, and GPU ownership controls.
- Keep the HTTP service loopback-only unless changing that contract is explicitly part of the task.
- Serving has no default output-token cap or request deadline. Preserve explicit client output limits, optional request deadlines, context capacity, cancellation and shutdown; serving has no overall lifetime timeout.
- Treat model paths, configuration, HTTP input, and generated tool calls as untrusted input. Model-generated tool calls are data, not authorization to execute commands.
- Keep platform-specific behavior explicit at the Windows, WSL, Linux, and native backend boundaries.
- Keep credentials, local installation records, model weights, compiled binaries, and private run artifacts out of source control. Use ignored `.runtime/`, local configuration, and `artifacts/` locations as documented.

## Local model storage

- Before moving, copying, deleting, or measuring local model data, read `.runtime/MODEL-STORAGE.md` when present. It records this checkout's external storage mappings and validation evidence; keep machine-specific paths in that ignored note.
- Model/cache directories may be junctions or symlinks to another drive. Inspect their resolved targets first. Do not follow those links when calculating this checkout's physical disk usage or cleaning its local files.
- Preserve working model aliases and keep source, kernels, compiled runtime files, and unrelated artifacts in place unless the user authorizes their relocation. An unavailable external drive is not evidence that the model should be downloaded or copied again.

## Validation

Run focused tests for changed behavior. Use the unit suite when shared runtime behavior changes:

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
```

CLI help can be checked without loading a model:

```powershell
python run.py --help
```

- Add meaningful regression coverage for bug fixes and changed contracts.
- CPU tests and dependency skips do not establish GPU correctness. Native or inference changes require relevant ROCm hardware validation when available.
- State which checks passed, which were skipped or unavailable, and why. Do not infer broad model or GPU compatibility from one successful configuration.
- Report the outcome, changed files, validation results, and remaining limitations clearly.

## Session continuity and quota limits

- Do not automatically switch models (for yourself or swarm workers) when a model's quota runs low unless the user explicitly asks to switch models.
- Trigger the handoff early enough that concurrent workers cannot drain the pool to 0% before the handoff finishes: at **≤ 15% remaining in an active swarm** (or **≤ 6% remaining single-agent**), stop starting new work and delegate writing the handoff to a **`gemini-4-hydrogen-xhigh`** worker (`swarm{action:"add", name:"handoff", model:"gemini-4-hydrogen-xhigh", fork:"coordinator"}` with `[QUOTA_HANDOFF_AGENT]` in its brief; outside a swarm, invoke a subagent or write directly), then pause cleanly before reaching 1% until the user pings after limits reset.
- Save every structured handoff inside `documentations/gemini/` with a date-and-timestamped filename (`documentations/gemini/YYYY-MM-DD_HH-MM-SS_<topic>-handoff.md`, e.g. `documentations/gemini/2026-11-30_10-15-00_inkling2-opt-v3-handoff.md`) so multiple handoffs stay ordered and easy to pick after limits reset.
- Include in the handoff: completed work and changed files, verified results and benchmark numbers so far, active swarm or background-job state, and exact next steps/commands so work can resume directly from the handoff without re-discovery.
- Enforced automatically via the reusable `quota-handoff-guard` lifecycle hook (`PreInvocation` + `PostToolUse` in `.agents/hooks.json` and global Antigravity plugin `~/.gemini/config/plugins/quota-handoff-guard/`): shares observed `[quota]` state across all agents in the workspace, immediately hard-pauses non-handoff swarm workers with zero extra LLM calls at `≤ 15%` (allowing at most ONE 1-line wakeup ping to `@coordinator` if the coordinator was asleep), triggers the `gemini-4-hydrogen-xhigh` handoff, and hard-terminates further turns once the handoff file is saved in `documentations/gemini/`.
