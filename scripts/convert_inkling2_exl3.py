"""Loop-aware 3-pass + block-residual-aware EXL3 quantizer for Inkling-2-Mini.

Features:
  - Carries exact block_states across all 24 physical layers.
  - Performs 3-pass reference replay through looped layers 6..17 so every looped
    physical layer's EXL3 Hessians accumulate all 3 passes' true input distributions
    and cross-pass messages simultaneously (with activate_all_experts=True).
  - Supports mixed-precision allocation tuned for RX 7800 XT (15.8 GiB VRAM) +
    120K-256K KV cache + DSpark drafter:
      * Attention projections: 5 bpw mul1 (~0.38 GiB)
      * MoE experts layers 0..19 (originally NVFP4): 3 bpw mul1 (~7.12 GiB)
      * MoE experts layers 20..23 (originally MXFP8): 4 bpw mul1 (~1.90 GiB)
      * lm_head (unembed): 6 bpw mul1 (~0.33 GiB)
      * DSpark drafter (mtp.safetensors): preserved verbatim in BF16 (~0.59 GiB)
  - Per-module resumable checkpointing to work_dir/qtensors & work_dir/ckpt.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


CALIBRATION_SAMPLES = [
    # Coding (Python, C++, Rust, TypeScript, SQL)
    (
        "Write a clean, well-tested Python implementation of an LRU cache with O(1) get and put "
        "operations using a doubly linked list and hash map, including thread-safety discussion.",
        "To achieve O(1) time complexity for both `get` and `put`, combine a dictionary mapping "
        "keys to doubly-linked list nodes with sentinel head and tail nodes.\n\n```python\n"
        "from threading import RLock\n\nclass _Node:\n    __slots__ = ('key', 'val', 'prev', 'next')\n"
        "    def __init__(self, key=None, val=None):\n        self.key = key\n        self.val = val\n"
        "        self.prev = None\n        self.next = None\n\nclass LRUCache:\n"
        "    def __init__(self, capacity: int):\n        if capacity <= 0:\n"
        "            raise ValueError('capacity must be positive')\n"
        "        self.cap = capacity\n        self.map = {}\n        self.lock = RLock()\n"
        "        self.head = _Node()\n        self.tail = _Node()\n"
        "        self.head.next = self.tail\n        self.tail.prev = self.head\n\n"
        "    def _remove(self, node: _Node) -> None:\n        p, n = node.prev, node.next\n"
        "        p.next = n\n        n.prev = p\n\n    def _push_front(self, node: _Node) -> None:\n"
        "        first = self.head.next\n        node.prev = self.head\n        node.next = first\n"
        "        self.head.next = node\n        first.prev = node\n\n    def get(self, key):\n"
        "        with self.lock:\n            node = self.map.get(key)\n"
        "            if node is None:\n                return -1\n            self._remove(node)\n"
        "            self._push_front(node)\n            return node.val\n\n"
        "    def put(self, key, value) -> None:\n        with self.lock:\n"
        "            if key in self.map:\n                node = self.map[key]\n"
        "                node.val = value\n                self._remove(node)\n"
        "                self._push_front(node)\n                return\n"
        "            if len(self.map) == self.cap:\n                lru = self.tail.prev\n"
        "                self._remove(lru)\n                del self.map[lru.key]\n"
        "            node = _Node(key, value)\n            self.map[key] = node\n"
        "            self._push_front(node)\n```\n\n"
        "Using `RLock` protects structural mutations across concurrent callers while keeping "
        "single-threaded overhead low. Every pointer update touches exactly four references."
    ),
    (
        "Explain how FlashAttention reduces HBM traffic via online softmax tiling and write a "
        "concise mathematical derivation of the rescaling step.",
        "Standard attention materializes the full N x N score matrix S = Q K^T / sqrt(d) in HBM, "
        "requiring O(N^2) memory reads and writes. FlashAttention tiles Q into blocks of size B_r "
        "and K, V into blocks of size B_c in fast on-chip SRAM.\n\n"
        "For each query block, maintain running statistics (m, l, O): the row-wise maximum score m, "
        "the sum of exponentiated shifted scores l, and the unnormalized output accumulator O. "
        "When processing a new key/value tile with local block scores S_j:\n"
        "  1. m_new = max(m, rowmax(S_j))\n"
        "  2. alpha = exp(m - m_new)\n"
        "  3. P_j = exp(S_j - m_new)\n"
        "  4. l_new = l * alpha + rowsum(P_j)\n"
        "  5. O_new = O * alpha + P_j @ V_j\n"
        "After all KV tiles complete, divide O by l to obtain exact softmax attention without "
        "ever writing S or P to off-chip memory. For FlashDecoding during single-token decode, "
        "partition K/V along the sequence dimension across threadblocks, compute partial (O_s, m_s, l_s) "
        "per split, and combine them with a final log-sum-exp reduction."
    ),
    (
        "Write parameterized PostgreSQL queries for paginated order lookup, atomic inventory "
        "decrement with optimistic concurrency check, and a rolling 7-day revenue window.",
        "```sql\n-- 1. Keyset-paginated order lookup (avoids OFFSET scan)\n"
        "SELECT o.id, o.customer_id, o.total_cents, o.created_at\nFROM orders o\n"
        "WHERE o.customer_id = $1\n  AND (o.created_at, o.id) < ($2, $3)\n"
        "ORDER BY o.created_at DESC, o.id DESC\nLIMIT $4;\n\n"
        "-- 2. Atomic inventory reservation with non-negative stock guard\n"
        "UPDATE inventory_items\nSET available_qty = available_qty - $2,\n"
        "    version = version + 1,\n    updated_at = NOW()\n"
        "WHERE sku = $1 AND available_qty >= $2 AND version = $3\n"
        "RETURNING sku, available_qty, version;\n\n"
        "-- 3. Rolling 7-day revenue per merchant\n"
        "SELECT merchant_id, day,\n"
        "       SUM(daily_cents) OVER (\n"
        "           PARTITION BY merchant_id\n"
        "           ORDER BY day\n"
        "           RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW\n"
        "       ) AS rolling_7d_cents\n"
        "FROM daily_merchant_totals\nWHERE day >= $1::date;\n```\n"
        "Keyset pagination stays O(log N) with a composite index on (customer_id, created_at DESC, id DESC)."
    ),
    (
        "Prove that every positive integer can be written uniquely as a product of primes, "
        "and show how Euclid's lemma underpins the uniqueness half of the proof.",
        "We prove existence and uniqueness separately by strong induction on n >= 2.\n\n"
        "Existence: Base case n = 2 is prime. Suppose every integer k with 2 <= k < n factors into primes. "
        "If n is prime, we are done. Otherwise n = a * b with 1 < a, b < n. By induction, both a and b "
        "are products of primes, hence so is n = a * b.\n\n"
        "Euclid's Lemma: If a prime p divides a * b, then p | a or p | b. Proof: if p does not divide a, "
        "then gcd(p, a) = 1. By Bezout's identity there exist integers x, y such that px + ay = 1. "
        "Multiplying by b gives p(bx) + (ab)y = b. Since p divides both terms on the left, p | b.\n\n"
        "Uniqueness: Suppose n = p_1 ... p_r = q_1 ... q_s with primes in nondecreasing order. "
        "Since p_1 divides q_1 ... q_s, repeated application of Euclid's lemma yields p_1 | q_j for some j. "
        "Because q_j is prime, p_1 = q_j. Canceling this common factor produces a smaller integer n / p_1 "
        "whose factorization is unique by the strong induction hypothesis."
    ),
    (
        "Analyze a C++20 lock-free single-producer single-consumer ring buffer and explain which "
        "memory orders (relaxed, acquire, release) are strictly required for head and tail indices.",
        "In an SPSC ring buffer of power-of-two capacity N:\n"
        "- The producer owns `tail` (writes it) and reads `head`.\n"
        "- The consumer owns `head` (writes it) and reads `tail`.\n\n"
        "```cpp\ntemplate <typename T, size_t N>\nclass SpscRing {\n"
        "    static_assert((N & (N - 1)) == 0);\n"
        "    alignas(64) std::atomic<size_t> head_{0};\n"
        "    alignas(64) std::atomic<size_t> tail_{0};\n"
        "    T buf_[N];\npublic:\n"
        "    bool try_push(const T& v) {\n"
        "        size_t t = tail_.load(std::memory_order_relaxed);\n"
        "        size_t h = head_.load(std::memory_order_acquire);\n"
        "        if (t - h == N) return false;\n"
        "        buf_[t & (N - 1)] = v;\n"
        "        tail_.store(t + 1, std::memory_order_release);\n"
        "        return true;\n"
        "    }\n"
        "    bool try_pop(T& out) {\n"
        "        size_t h = head_.load(std::memory_order_relaxed);\n"
        "        size_t t = tail_.load(std::memory_order_acquire);\n"
        "        if (h == t) return false;\n"
        "        out = buf_[h & (N - 1)];\n"
        "        head_.store(h + 1, std::memory_order_release);\n"
        "        return true;\n"
        "    }\n};\n```\n"
        "Release on `tail_` synchronizes-with acquire on `tail_`, guaranteeing the payload write to `buf_` "
        "happens-before the consumer reads it. Symmetrically, release on `head_` synchronizes-with acquire "
        "on `head_`, guaranteeing the consumer finishes reading `buf_` before the producer overwrites the slot. "
        "Separating `head_` and `tail_` onto distinct 64-byte cache lines prevents false sharing."
    ),
    (
        "Design a robust JSON schema and error-handling flow for an agentic tool-calling runtime "
        "that executes sandboxed file searches and git status inspections.",
        "Treat all model-emitted tool calls as untrusted input. Validate the tool name against an "
        "explicit allowlist, parse JSON strictly without trailing garbage, enforce schema types, "
        "and reject path traversal outside the workspace root.\n\n"
        "```json\n{\n  \"tool_call\": {\n    \"name\": \"search_files\",\n"
        "    \"arguments\": {\n      \"pattern\": \"def quantize_exl3\",\n"
        "      \"path\": \"vendor/rocm-exl3\",\n      \"max_results\": 20\n    }\n  },\n"
        "  \"result\": {\n    \"ok\": true,\n    \"matches\": [\n"
        "      {\"file\": \"exllamav3/modules/quant/exl3_lib/quantize.py\", \"line\": 142}\n    ]\n  }\n}\n```\n\n"
        "When validation fails, return a structured recoverable error payload (`{\"ok\": false, "
        "\"error_code\": \"INVALID_ARGUMENTS\", \"message\": \"...\"}`) instead of executing the tool "
        "or terminating the session, allowing the model to self-correct on the next turn."
    ),
    (
        "Explain how rotary positional embeddings (RoPE), learned relative position biases, "
        "and sliding-window hybrid attention interact for 256K-token context generalization.",
        "Global full-attention layers accumulate O(L) KV cache memory per layer and O(L^2) prefill FLOPs. "
        "Hybrid architectures place sliding-window local attention (for example window 1024) on most "
        "layers (such as 5 out of every 6 layers) and reserve full global attention for the remaining "
        "anchor layers. Local layers capture syntax, formatting, and short-range dependencies in O(1) "
        "KV memory, while global layers handle long-range retrieval across hundreds of thousands of tokens.\n\n"
        "When global layers combine logarithmic query scaling tau(t) = 1 + alpha * log(max((t + 1) / n_floor, 1)) "
        "with bounded data-dependent relative position bias for recent distances 0 <= d < 1024 and learned "
        "per-token attention sinks, entropy stays sharp at 256K-1M tokens without attention collapse. "
        "Furthermore, compressing the global KV cache via orthogonal Hadamard rotation + uniform 6-bit or "
        "4-bit quantization cuts global KV VRAM by 2.5x to 4x with minimal retrieval degradation."
    ),
    (
        "Write a TypeScript state machine for an SSE streaming OpenAI Chat Completions client "
        "that cleanly handles chunk boundaries, tool call delta assembly, reasoning deltas, and abort signals.",
        "```typescript\ntype StreamEvent =\n  | { type: 'reasoning'; text: string }\n"
        "  | { type: 'content'; text: string }\n"
        "  | { type: 'tool_delta'; index: number; id?: string; name?: string; args?: string }\n"
        "  | { type: 'done'; finishReason: string | null };\n\n"
        "export async function* parseSseChatStream(\n"
        "  body: ReadableStream<Uint8Array>,\n  signal?: AbortSignal\n): AsyncGenerator<StreamEvent> {\n"
        "  const reader = body.getReader();\n  const decoder = new TextDecoder();\n  let buffer = '';\n"
        "  try {\n    while (true) {\n      if (signal?.aborted) break;\n"
        "      const { value, done } = await reader.read();\n      if (done) break;\n"
        "      buffer += decoder.decode(value, { stream: true });\n"
        "      let idx: number;\n      while ((idx = buffer.indexOf('\\n\\n')) !== -1) {\n"
        "        const frame = buffer.slice(0, idx);\n        buffer = buffer.slice(idx + 2);\n"
        "        for (const line of frame.split('\\n')) {\n"
        "          if (!line.startsWith('data:')) continue;\n"
        "          const payload = line.slice(5).trim();\n"
        "          if (payload === '[DONE]') return;\n"
        "          const parsed = JSON.parse(payload);\n"
        "          const choice = parsed.choices?.[0];\n          if (!choice) continue;\n"
        "          const d = choice.delta ?? {};\n"
        "          if (d.reasoning_content) yield { type: 'reasoning', text: d.reasoning_content };\n"
        "          if (d.content) yield { type: 'content', text: d.content };\n"
        "          for (const tc of d.tool_calls ?? []) {\n"
        "            yield { type: 'tool_delta', index: tc.index, id: tc.id, name: tc.function?.name, args: tc.function?.arguments };\n"
        "          }\n"
        "          if (choice.finish_reason) yield { type: 'done', finishReason: choice.finish_reason };\n"
        "        }\n      }\n    }\n  } finally {\n    reader.releaseLock();\n  }\n}\n```"
    ),
]


def load_ext(so_path: Path):
    spec = importlib.util.spec_from_file_location("exllamav3_ext", so_path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules["exllamav3_ext"] = ext
    spec.loader.exec_module(ext)
    return ext


def build_calibration_tensor(
    bf16_dir: Path,
    cal_path: Path,
    rows: int,
    cols: int,
    extra_corpus_paths: list[Path],
) -> torch.Tensor:
    """Build or load deterministic int64 calibration token tensor [rows, cols] in Inkling2 vocab."""
    if cal_path.is_file():
        t = load_file(str(cal_path), device="cpu")["input_ids"]
        if tuple(t.shape) == (rows, cols) and t.dtype == torch.int64:
            print(f" -- Reusing existing calibration: {cal_path} shape={tuple(t.shape)}", flush=True)
            return t

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(bf16_dir), local_files_only=True)
    vocab_limit = int(json.loads((bf16_dir / "config.json").read_text())["text_config"]["unpadded_vocab_size"])

    chunks: list[str] = []
    # 1. Formatted Inkling-2 chat turns with varied reasoning efforts
    efforts = ["0.0", "0.2", "0.7", "0.9"]
    for idx, (user_q, asst_a) in enumerate(CALIBRATION_SAMPLES):
        eff = efforts[idx % len(efforts)]
        chunks.append(
            f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
            f"<|message_user|><|content_text|>{user_q}<|end_message|>"
            f"<|message_model|><|content_text|>{asst_a}<|end_message|><|content_model_end_sampling|>"
        )
    # 2. Mix in local technical prose/code from repository docs & Python sources for rich token diversity
    for p in extra_corpus_paths:
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if len(txt) > 200:
                    chunks.append(
                        f"<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
                        f"<|message_user|><|content_text|>Review and explain the following file ({p.name}):\n\n{txt[:6000]}<|end_message|>"
                    )
            except OSError:
                pass

    all_ids: list[int] = []
    for text in chunks:
        ids = tok.encode(text, add_special_tokens=False)
        all_ids.extend(i for i in ids if 0 <= i < vocab_limit)

    needed = rows * cols
    if len(all_ids) < needed:
        # Deterministically tile with slight offset variations if corpus shorter than needed
        base = list(all_ids)
        while len(all_ids) < needed:
            all_ids.extend(base)

    tensor = torch.tensor(all_ids[:needed], dtype=torch.int64).view(rows, cols).contiguous()
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": tensor}, str(cal_path))
    print(f" -- Built calibration tensor: {cal_path} shape={tuple(tensor.shape)} unique_tokens={len(set(all_ids[:needed]))}", flush=True)
    return tensor


def parse_layer_bits_spec(spec: str, num_layers: int, default_bits: int) -> list[int]:
    """Parse specs like '0-5:3,6-17:4,18-19:3,20-23:5' into a per-layer bit list."""
    bits = [default_bits] * num_layers
    if not spec:
        return bits
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        rng, val = part.split(":")
        b = int(val.strip())
        if "-" in rng:
            lo, hi = (int(x.strip()) for x in rng.split("-", 1))
        else:
            lo = hi = int(rng.strip())
        for l in range(lo, hi + 1):
            if not 0 <= l < num_layers:
                raise ValueError(f"Layer index {l} out of range 0..{num_layers - 1}")
            bits[l] = b
    return bits


def build_strategy(
    model,
    *,
    layer_expert_bits: list[int],
    attn_bits: int,
    head_bits: int,
) -> dict[str, int]:
    from exllamav3.modules import Linear

    strategy: dict[str, int] = {}
    for module in model.modules:
        for m in module:
            if not isinstance(m, Linear) or m.qmap is None:
                continue
            if m.qbits_key == "head_bits":
                strategy[m.key] = head_bits
            elif ".attn." in m.key:
                strategy[m.key] = attn_bits
            elif ".mlp.experts." in m.key:
                parts = m.key.split(".")
                layer_idx = int(parts[parts.index("layers") + 1])
                strategy[m.key] = layer_expert_bits[layer_idx]
            else:
                strategy[m.key] = attn_bits
    return strategy


@torch.no_grad()
def replay_loop_pass(
    modules: list,
    x_in: list[torch.Tensor],
    blocks_in: list[list[torch.Tensor]],
    prev_passes: list[tuple[list[torch.Tensor], torch.Tensor] | None],
    msg_queries: torch.Tensor,
    instance: int,
    device: torch.device,
    label: str,
) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
    """Run one pass through physical loop layers 6..17 with original BF16 weights."""
    x_cur = [t.clone() for t in x_in]
    b_cur = [[b.clone() for b in bl] for bl in blocks_in]
    num_rows = len(x_cur)
    for mod in modules:
        t0 = time.time()
        defer = mod.can_defer_load()
        if defer:
            mod.config.stc.begin_deferred_load()
        try:
            mod.load(device, keep_source_weights=True)
        finally:
            if defer:
                mod.config.stc.end_deferred_load()
        mod.config.stc.close()
        try:
            for r in range(num_rows):
                params = {
                    "attn_mode": "flash_attn_nc",
                    "layer_instance": instance,
                    "inkling_external_loop_state": True,
                    "inkling_block_states": [b.to(device) for b in b_cur[r]],
                    "inkling_msg_queries": msg_queries.to(device),
                    "inkling_visit": 0,
                }
                if prev_passes[r] is not None:
                    pb, ph = prev_passes[r]
                    params["inkling_prev_pass"] = ([b.to(device) for b in pb], ph.to(device))
                y = mod.forward(x_cur[r].to(device), params)
                if not torch.isfinite(y).all().item():
                    raise RuntimeError(f"Non-finite state during {label} at {mod.key} row {r}")
                x_cur[r] = y.cpu()
                b_cur[r] = [b.cpu() for b in params["inkling_block_states"]]
        finally:
            mod.unload()
            mod.config.stc.close()
            torch.cuda.empty_cache()
        print(f"    [{label}] {mod.key} [{time.time() - t0:.1f}s]", flush=True)
    return x_cur, b_cur


def compile_inkling2_exl3(
    in_dir: Path,
    work_dir: Path,
    out_dir: Path,
    model,
    strategy: dict[str, int],
    *,
    codebook: str,
    head_bits: int,
    shard_mb: int = 4096,
) -> None:
    """Compile all work_dir/qtensors/*.safetensors into sharded EXL3 output directory."""
    from exllamav3.version import __version__

    out_dir.mkdir(parents=True, exist_ok=True)
    qt_dir = work_dir / "qtensors"

    # Collect ordered tensors from every model module's saved qtensor file
    shard_limit = shard_mb * 1024 * 1024
    shards: list[dict[str, torch.Tensor]] = [{}]
    shard_bytes = 0
    seen_keys: set[str] = set()
    total_bytes = 0

    for module in model.modules:
        qpath = qt_dir / f"{module.key}.safetensors"
        if not qpath.is_file():
            raise FileNotFoundError(f"Missing quantized module file: {qpath}")
        tensors = load_file(str(qpath), device="cpu")
        mod_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        if shard_bytes > 0 and shard_bytes + mod_bytes > shard_limit:
            shards.append({})
            shard_bytes = 0
        for k, v in tensors.items():
            if k in seen_keys:
                raise ValueError(f"Duplicate compiled tensor key: {k}")
            seen_keys.add(k)
            shards[-1][k] = v
        shard_bytes += mod_bytes
        total_bytes += mod_bytes

    num_shards = len(shards)
    weight_map: dict[str, str] = {}
    for s_idx, s_tensors in enumerate(shards):
        fname = (
            "model.safetensors"
            if num_shards == 1
            else f"model-{s_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        )
        print(f" -- Writing {fname} ({len(s_tensors)} tensors, {sum(t.numel()*t.element_size() for t in s_tensors.values())/1024**3:.2f} GiB)", flush=True)
        save_file(s_tensors, str(out_dir / fname), metadata={"format": "pt"})
        for k in s_tensors:
            weight_map[k] = fname

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Copy tokenizer / templates / mtp.safetensors (DSpark)
    for name in (
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "mtp.safetensors",
        "README.md",
    ):
        src = in_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)
    tiktoken_src = in_dir / "tiktoken"
    if tiktoken_src.is_dir():
        dst_t = out_dir / "tiktoken"
        if dst_t.exists():
            shutil.rmtree(dst_t)
        shutil.copytree(tiktoken_src, dst_t)

    # Compute exact average bpw over quantized non-head weights
    from exllamav3.modules import Linear
    body_params = 0
    body_bits = 0
    for module in model.modules:
        for m in module:
            if isinstance(m, Linear) and m.qmap is not None and m.qbits_key != "head_bits":
                n = m.weights_numel()
                body_params += n
                body_bits += n * strategy[m.key]
    avg_bpw = round(body_bits / max(body_params, 1), 3)

    # Patch config.json with EXL3 quantization_config
    cfg = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = {
        "quant_method": "exl3",
        "version": __version__,
        "bits": int(round(avg_bpw)),
        "bits_per_weight": avg_bpw,
        "head_bits": head_bits,
        "codebook": codebook,
        "out_scales": "always",
        "calibration": {
            "rows": None,
            "columns": None,
        },
    }
    cfg["quantization_config"] = qcfg
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "quantization_config.json").write_text(json.dumps(qcfg, indent=2) + "\n", encoding="utf-8")
    print(f" -- Compiled EXL3 model to {out_dir}: {total_bytes/1024**3:.2f} GiB weights, avg_bpw={avg_bpw}", flush=True)


def save_ckpt(
    ckpt_dir: Path,
    next_idx: int,
    x_rows: list[torch.Tensor],
    blocks_rows: list[list[torch.Tensor]],
    instances: list[int],
    prev_passes: list[tuple[list[torch.Tensor], torch.Tensor] | None],
    in_loop: bool,
    orig_num_rows: int,
) -> None:
    tmp = ckpt_dir.with_name("ckpt_new")
    old = ckpt_dir.with_name("ckpt_old")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    meta = {
        "next_idx": next_idx,
        "num_rows": len(x_rows),
        "orig_num_rows": orig_num_rows,
        "in_loop": in_loop,
        "instances": instances,
        "block_lens": [len(b) for b in blocks_rows],
        "prev_lens": [(-1 if pp is None else len(pp[0])) for pp in prev_passes],
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {}
    for r, x in enumerate(x_rows):
        tensors[f"x.{r}"] = x.contiguous()
        for bi, bt in enumerate(blocks_rows[r]):
            tensors[f"b.{r}.{bi}"] = bt.contiguous()
        if prev_passes[r] is not None:
            pb, ph = prev_passes[r]
            tensors[f"ph.{r}"] = ph.contiguous()
            for pi, pt in enumerate(pb):
                tensors[f"pb.{r}.{pi}"] = pt.contiguous()
    save_file(tensors, str(tmp / "state.safetensors"))
    del tensors

    def _rename_with_retry(src: Path, dst: Path) -> None:
        for attempt in range(5):
            try:
                src.rename(dst)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                gc.collect()
                time.sleep(0.5)

    if old.exists():
        shutil.rmtree(old)
    if ckpt_dir.exists():
        _rename_with_retry(ckpt_dir, old)
    _rename_with_retry(tmp, ckpt_dir)


def load_ckpt(ckpt_dir: Path):
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    R = meta["num_rows"]
    with safe_open(str(ckpt_dir / "state.safetensors"), framework="pt", device="cpu") as f:
        x_rows = [f.get_tensor(f"x.{r}").clone() for r in range(R)]
        blocks_rows = [
            [f.get_tensor(f"b.{r}.{bi}").clone() for bi in range(meta["block_lens"][r])]
            for r in range(R)
        ]
        prev_passes = []
        for r in range(R):
            pl = meta["prev_lens"][r]
            if pl < 0:
                prev_passes.append(None)
            else:
                pb = [f.get_tensor(f"pb.{r}.{pi}").clone() for pi in range(pl)]
                ph = f.get_tensor(f"ph.{r}").clone()
                prev_passes.append((pb, ph))
    gc.collect()
    return (
        meta["next_idx"],
        x_rows,
        blocks_rows,
        meta["instances"],
        prev_passes,
        meta["in_loop"],
        meta["orig_num_rows"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--ext-so", type=Path, required=True)
    p.add_argument("--expert-bits", type=int, default=3)
    p.add_argument("--high-expert-bits", type=int, default=4)
    p.add_argument("--high-expert-start", type=int, default=20)
    p.add_argument("--layer-expert-bits", type=str, default=None,
                   help="Explicit per-layer expert bit spec, e.g. '0-5:3,6-17:4,18-19:3,20-23:5'")
    p.add_argument("--attn-bits", type=int, default=8, help="Attention bits (1-8, or 16 to keep unquantized FP16)")
    p.add_argument("--head-bits", type=int, default=8)
    p.add_argument("--codebook", default="mul1", choices=("mul1", "mcg", "3inst"))
    p.add_argument("--cal-rows", type=int, default=24)
    p.add_argument("--cal-cols", type=int, default=512)
    p.add_argument("--cal-file", type=Path, default=None, help="Shared calibration safetensors path")
    p.add_argument("--seed-work-dir", type=Path, default=None,
                   help="Optional completed work_dir whose prefix qtensors & checkpoint up to --seed-up-to can be reused")
    p.add_argument("--seed-up-to", type=int, default=0,
                   help="Module index boundary (exclusive) to reuse from --seed-work-dir when starting fresh")
    p.add_argument("--shard-mb", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    t_start = time.time()
    torch.set_num_threads(4)
    load_ext(args.ext_so)
    sys.path.insert(0, str(args.source_dir))

    from exllamav3 import Config, Model
    from exllamav3.modules import Linear
    from exllamav3.modules.linear import convert_exl3_group
    from exllamav3.modules.quant import LinearEXL3, LinearFP16
    from exllamav3.conversion.convert_model import group_quant_linears
    from exllamav3.util.memory import free_mem, malloc_trim

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(0.85, 13.0 * 2**30 / props.total_memory))

    args.work_dir.mkdir(parents=True, exist_ok=True)
    qt_dir = args.work_dir / "qtensors"
    qt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.work_dir / "ckpt"

    # Build calibration data (rich multi-domain corpus across docs, Python, C++/HIP, JSON, chat)
    repo_root = Path(__file__).resolve().parents[1]
    extra_files = (
        sorted((repo_root / "docs").rglob("*.md"))[:25]
        + sorted((repo_root / "src" / "quantlab").rglob("*.py"))[:20]
        + sorted((repo_root / "scripts").glob("*.py"))[:15]
        + sorted((repo_root / "vendor" / "rocm-exl3" / "exllamav3" / "architecture").glob("*.py"))[:15]
    )
    cal_path = args.cal_file if args.cal_file is not None else (args.work_dir / "calibration.safetensors")
    cal_tokens = build_calibration_tensor(
        args.in_dir, cal_path, args.cal_rows, args.cal_cols, extra_files
    )

    config = Config.from_directory(str(args.in_dir))
    model = Model.from_config(config)
    if args.layer_expert_bits:
        layer_bits = parse_layer_bits_spec(args.layer_expert_bits, config.num_hidden_layers, args.expert_bits)
    else:
        layer_bits = [
            args.high_expert_bits if i >= args.high_expert_start else args.expert_bits
            for i in range(config.num_hidden_layers)
        ]
    strategy = build_strategy(
        model,
        layer_expert_bits=layer_bits,
        attn_bits=args.attn_bits,
        head_bits=args.head_bits,
    )
    print(
        f" -- Strategy: attn={args.attn_bits}b, layer_experts={layer_bits}, "
        f"head={args.head_bits}b, codebook={args.codebook}, linears={len(strategy)}",
        flush=True,
    )

    # Optional prefix reuse from another profile with identical L0..seed_up_to-1 settings
    if (
        args.seed_work_dir is not None
        and args.seed_up_to > 0
        and not (ckpt_dir / "meta.json").is_file()
    ):
        seed_qt = args.seed_work_dir / "qtensors"
        seed_prefix_ckpt = args.seed_work_dir / f"ckpt_idx_{args.seed_up_to:02d}"
        if not seed_prefix_ckpt.is_dir():
            raise FileNotFoundError(f"Missing seed snapshot {seed_prefix_ckpt}")
        for mi in range(args.seed_up_to):
            mkey = model.modules[mi].key
            src_f = seed_qt / f"{mkey}.safetensors"
            if not src_f.is_file():
                raise FileNotFoundError(f"Missing seed qtensor {src_f}")
            shutil.copy2(src_f, qt_dir / src_f.name)
        shutil.copytree(seed_prefix_ckpt, ckpt_dir)
        print(f" -- Seeded modules 0..{args.seed_up_to - 1} + checkpoint from {args.seed_work_dir}", flush=True)

    # Load cross-pass message queries once on CPU (tiny, 440 KB)
    q_mlp = config.stc.get_tensor("model.llm.middle_cycle_cross_pass_queries", "cpu", float2half=False, allow_bf16=True, no_defer=True).float().unflatten(0, (-1, 2))
    kv_q = config.stc.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries", "cpu", float2half=False, allow_bf16=True, no_defer=True).float().unflatten(0, (-1, 2))
    msg_queries = torch.cat((q_mlp[:, :1], kv_q, q_mlp[:, 1:]), dim=1).contiguous()
    config.stc.close()

    loop_mod_start = model.first_block_idx + config.loop_start  # idx for layer 6
    loop_mod_end = model.first_block_idx + config.loop_end      # idx for layer 18

    if args.resume and (ckpt_dir / "meta.json").is_file():
        next_idx, x_rows, blocks_rows, instances, prev_passes, in_loop, orig_R = load_ckpt(ckpt_dir)
        print(f" -- Resuming from module index {next_idx}/{len(model.modules)} (rows={len(x_rows)}, in_loop={in_loop})", flush=True)
    else:
        next_idx = 0
        orig_R = args.cal_rows
        x_rows = [cal_tokens[r : r + 1].clone() for r in range(orig_R)]
        blocks_rows = [[] for _ in range(orig_R)]
        instances = [0] * orig_R
        prev_passes = [None] * orig_R
        in_loop = False

    def make_qargs(bits: int, seed_idx: int) -> dict:
        qa = {
            "K": bits,
            "devices": [0],
            "device_ratios": None,
            "seed": seed_idx,
            "apply_out_scales": True,
            "debug_dir": str(args.work_dir / "debug"),
            "compact_cpu_buffers": True,
        }
        if args.codebook == "mul1":
            qa["mul1"] = True
        elif args.codebook == "mcg":
            qa["mcg"] = True
        return qa

    for idx in range(next_idx, len(model.modules)):
        module = model.modules[idx]
        m_t0 = time.time()

        # Enter 3-pass loop region before layer 6
        if idx == loop_mod_start and not in_loop:
            print(f" -- Entering 3-pass loop region (layers {config.loop_start}..{config.loop_end - 1})", flush=True)
            loop_mods = model.modules[loop_mod_start:loop_mod_end]
            pre_x = [t.clone() for t in x_rows]
            pre_b = [[b.clone() for b in bl] for bl in blocks_rows]
            n_pre = [len(bl) for bl in pre_b]

            # Pass 0 reference replay -> messages for Pass 1
            p0_x, p0_b = replay_loop_pass(
                loop_mods, pre_x, pre_b, [None] * orig_R, msg_queries, 0, device, "Pass0-ref"
            )
            pass0_prev = [(p0_b[r][n_pre[r] + 1 :], p0_x[r]) for r in range(orig_R)]

            # Pass 1 reference replay -> messages for Pass 2
            p1_x, p1_b = replay_loop_pass(
                loop_mods, pre_x, pre_b, pass0_prev, msg_queries, 1, device, "Pass1-ref"
            )
            pass1_prev = [(p1_b[r][n_pre[r] + 1 :], p1_x[r]) for r in range(orig_R)]
            del p0_x, p0_b, p1_x, p1_b
            gc.collect()

            # Expand state to 3*R: [pass0, pass1, pass2]
            x_rows = [t.clone() for t in pre_x] + [t.clone() for t in pre_x] + [t.clone() for t in pre_x]
            blocks_rows = (
                [[b.clone() for b in bl] for bl in pre_b]
                + [[b.clone() for b in bl] for bl in pre_b]
                + [[b.clone() for b in bl] for bl in pre_b]
            )
            instances = [0] * orig_R + [1] * orig_R + [2] * orig_R
            prev_passes = [None] * orig_R + pass0_prev + pass1_prev
            in_loop = True
            save_ckpt(ckpt_dir, idx, x_rows, blocks_rows, instances, prev_passes, in_loop, orig_R)

        # Exit 3-pass loop region before layer 18: keep only Pass 2 state
        if idx == loop_mod_end and in_loop:
            print(f" -- Exiting 3-pass loop region; keeping Pass 2 state ({orig_R} rows)", flush=True)
            x_rows = x_rows[2 * orig_R :]
            blocks_rows = blocks_rows[2 * orig_R :]
            instances = [0] * orig_R
            prev_passes = [None] * orig_R
            in_loop = False

        print(f" -- [{idx:02d}/{len(model.modules)-1}] Loading {module.key} (rows={len(x_rows)})...", flush=True)
        load_dev = torch.device("cpu") if module.caps.get("prefer_cpu") else device
        defer = module.can_defer_load()
        if defer:
            config.stc.begin_deferred_load()
        try:
            module.load(load_dev, keep_source_weights=True)
        finally:
            if defer:
                config.stc.end_deferred_load()
        config.stc.close()

        qmaps = module.get_qmaps()
        capture_H: dict = {}
        if len(qmaps) > 0:
            cap_t0 = time.time()
            with torch.inference_mode():
                for r in range(len(x_rows)):
                    params = {
                        "attn_mode": "flash_attn_nc",
                        "capture": capture_H,
                        "activate_all_experts": model.calibration_all_experts,
                        "layer_instance": instances[r],
                        "inkling_external_loop_state": True,
                        "inkling_block_states": [b.to(device) for b in blocks_rows[r]],
                        "inkling_msg_queries": msg_queries.to(device),
                        "inkling_visit": 0,
                    }
                    if prev_passes[r] is not None:
                        pb, ph = prev_passes[r]
                        params["inkling_prev_pass"] = ([b.to(device) for b in pb], ph.to(device))
                    xr = module.prepare_for_device(x_rows[r], params)
                    _ = module.forward(xr, params)
            for k, v in capture_H.items():
                v["H_swap_device"] = v["H"].device
                v["H"] = v["H"].cpu()
            torch.cuda.empty_cache()
            print(f"    Captured {len(capture_H)} Hessians in {time.time() - cap_t0:.1f}s", flush=True)

        linears = [
            m for m in module
            if isinstance(m, Linear) and m.qmap and m.device is not None and strategy.get(m.key, 16) < 16
        ]
        if linears:
            q_t0 = time.time()
            for lin in linears:
                assert isinstance(lin.inner, LinearFP16)
                lin.inner.swap_cpu()
            torch.cuda.empty_cache()

            groups = group_quant_linears(linears, strategy, capture_H)
            done_l = 0
            proxy_sum = 0.0
            for group in groups:
                if len(group) == 1 and strategy[group[0].key] == 16:
                    continue
                if len(group) > 1:
                    qargs_list = [make_qargs(strategy[l.key], idx) for l in group]
                    errs = convert_exl3_group(
                        group,
                        [capture_H[l.qmap] for l in group],
                        qargs_list,
                    )
                    for l, err in zip(group, errs):
                        assert isinstance(l.inner, LinearEXL3)
                        l.inner.swap_cpu()
                        proxy_sum += float(err)
                        done_l += 1
                else:
                    lin = group[0]
                    err = lin.convert_exl3(
                        capture_H[lin.qmap],
                        quant_args=make_qargs(strategy[lin.key], idx),
                        verbose=False,
                        save_reg=False,
                        override_swap_device=0,
                    )
                    assert isinstance(lin.inner, LinearEXL3)
                    lin.inner.swap_cpu()
                    proxy_sum += float(err)
                    done_l += 1
            print(
                f"    Quantized {done_l} linears ({len(groups)} groups) mean_proxy_err={proxy_sum/max(done_l,1):.5f} in {time.time() - q_t0:.1f}s",
                flush=True,
            )

        # Save quantized module tensors
        q_tensors: dict[str, torch.Tensor] = {}
        for m in module:
            q_tensors.update(m.get_tensors())
        module.unload()
        capture_H.clear()
        free_mem()

        save_file(q_tensors, str(qt_dir / f"{module.key}.safetensors"))
        q_bytes = sum(t.numel() * t.element_size() for t in q_tensors.values())

        # Advance state through quantized module (skip advancing after lm_head)
        if idx < len(model.modules) - 1:
            config.stc.set_new_tensors(q_tensors)
            module.load(load_dev, source=q_tensors)
            config.stc.set_new_tensors(None)
            del q_tensors
            with torch.inference_mode():
                for r in range(len(x_rows)):
                    params = {
                        "attn_mode": "flash_attn_nc",
                        "layer_instance": instances[r],
                        "inkling_external_loop_state": True,
                        "inkling_block_states": [b.to(device) for b in blocks_rows[r]],
                        "inkling_msg_queries": msg_queries.to(device),
                        "inkling_visit": 0,
                    }
                    if prev_passes[r] is not None:
                        pb, ph = prev_passes[r]
                        params["inkling_prev_pass"] = ([b.to(device) for b in pb], ph.to(device))
                    xr = module.prepare_for_device(x_rows[r], params)
                    yr = module.forward(xr, params)
                    if not torch.isfinite(yr).all().item():
                        raise RuntimeError(f"Non-finite quantized output at {module.key} row {r}")
                    x_rows[r] = yr.cpu()
                    if "inkling_block_states" in params:
                        blocks_rows[r] = [b.cpu() for b in params["inkling_block_states"]]
            module.unload()
            free_mem()
        else:
            del q_tensors

        malloc_trim()
        print(
            f" -- Done [{idx:02d}/{len(model.modules)-1}] {module.key}: {q_bytes/1024**2:.1f} MiB [{time.time() - m_t0:.1f}s, elapsed {(time.time()-t_start)/60:.1f}m]",
            flush=True,
        )
        save_ckpt(ckpt_dir, idx + 1, x_rows, blocks_rows, instances, prev_passes, in_loop, orig_R)
        # Preserve an immutable snapshot right before loop_mod_start (idx + 1 == loop_mod_start)
        # so sibling profiles sharing L0..5 can seed directly from it without re-quantizing L0..5.
        if idx + 1 == loop_mod_start:
            snap_dir = args.work_dir / f"ckpt_idx_{idx + 1:02d}"
            if snap_dir.exists():
                shutil.rmtree(snap_dir)
            shutil.copytree(ckpt_dir, snap_dir)
            print(f" -- Saved reusable pre-loop checkpoint snapshot: {snap_dir}", flush=True)

    compile_inkling2_exl3(
        args.in_dir,
        args.work_dir,
        args.out_dir,
        model,
        strategy,
        codebook=args.codebook,
        head_bits=args.head_bits,
        shard_mb=args.shard_mb,
    )
    print(f" -- Conversion complete in {(time.time() - t_start) / 60:.1f} minutes!", flush=True)


if __name__ == "__main__":
    main()
