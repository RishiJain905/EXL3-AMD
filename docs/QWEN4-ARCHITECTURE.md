# Qwen4-35B-A3B (qwen4_moe / llama.cpp qwen4exp): forward-pass spec

How this was compiled (2026-12-05):
- A research pass read transformers main and llama.cpp master, plus the
  checkpoint headers (fetched by HTTP range; no weights downloaded).
- Separately, a read of `satellitedown/qwengine` (an independent CUDA
  implementation) agrees on all of these:
  - the hyper-connection equations;
  - the n-gram hash, EOS reset and injection, including the dilation-3 conv;
  - the QSA indexer: mean-pooled raw keys over 4-token blocks, ReLU sum, no
    per-head weights, top-512 blocks plus the tail;
  - the softmax top-8 router and the sigmoid GDN output gate;
  - the single 8192-wide MTP hidden norm.
- Items marked UNVERIFIED at the end are still open. Scope and plan:
  [QWEN4-PORT-SCOPE.md](QWEN4-PORT-SCOPE.md).

Sources:
- HF `config.json`, the safetensors index, and all 33 safetensors headers. The headers were fetched with HTTP range requests, and the PLE int64 buffers were read by byte range.
- transformers main (PR 51678, merged): `models/qwen4_moe/modeling_qwen4_moe.py` (cited `tf:LINE`), `configuration_qwen4_moe.py`, `masking_utils.py` and `cache_utils.py`.
- llama.cpp master: `src/models/qwen4exp.cpp` (cited `lc:LINE`), `conversion/qwen4exp.py`, `conversion/qwen.py` and `common/speculative.cpp`. PR 33626 itself only adds the 40-layer type and a dense-FFN fallback.

## A. Config (text_config; values from config.json, not class defaults)

| Field | Value |
|---|---|
| hidden_size | 2048 |
| num_hidden_layers | 40 |
| vocab_size | 248320 |
| tie_word_embeddings | false (separate `lm_head`) |
| layer_types | `[GDN, GDN, GDN, QSA] x 10`; QSA at layer idx 3,7,...,39 (`(i+1)%4==0`), so 30 GDN and 10 QSA layers |
| Attention (QSA layers) | 16 Q heads, 2 KV heads, head_dim 256, `attention_bias` false |
| Attention scale | 1/sqrt(256) |
| GDN | 16 QK heads x 128, 32 V heads x 128, conv kernel 4, `mamba_ssm_dtype` fp32 |
| RoPE | `rope_type` default, theta 1e7, `partial_rotary_factor` 0.25 (64 rotated dims of 256), no yarn, `max_position_embeddings` 1,048,576 |
| RoPE layout | M-RoPE interleaved, sections [11,11,10] (32 freqs) |
| Norms | RMSNorm eps 1e-6, computed in fp32 |
| MoE | 256 experts, top-8 |
| MoE expert intermediate | 512 |
| Shared expert | one, intermediate 512, with a sigmoid scalar gate |
| HC | `hc_count` 4, `hc_lowrank` 256 |
| QSA indexer | 4 query heads, 1 key head, head_dim 128, budget 2048 tokens, compress_ratio (block) 4 |
| PLE | `ple_layer_ids` [2] (1-based, so layer idx 1), `ple_embed_dim` 2048, `ngram_size` 3, `heads_per_ngram` 8, `ngram_vocab_size_base` 10,000,000, pad divisor 512, `split_ngram_parts` 128, `ple_conv_kernel_size` 4 |
| MTP | 1 layer, full_attention, which the converter maps to a QSA layer |
| Token ids | eos (text) 248044, image_token_id 248056 |

- **RoPE pairing.** rotate_half (NEOX) pairs dim j with j+32 inside the first 64 dims; `inv_freq = 1e7^(-arange(0,64,2)/64)` (`tf:1059-1101`). For text all three M-RoPE position streams are equal, so this is plain partial RoPE.
- **Norm weights.** Every `Qwen4MoeTextRMSNorm` is Gemma-style `x*rsqrt(mean(x²)+eps)*(1+w)` (`tf:76-96`). The one exception is the GDN gated norm (`linear_attn.norm`), which uses a plain `w` (`tf:104-120`).
- **Router.** Softmax over 256 experts (fp32), top-8, then renormalise the top-8. `norm_topk_prob` is absent from config.json, so it defaults to True. No routed scaling factor, no bias, no sigmoid routing (`tf:707-725`).
- **MoE output.** `moe = Σ w_e·down_e(silu(gate_e x)*up_e x) + sigmoid(W_sg x)*shared(x)` (`tf:728-747`).
- **Expert weight layout.** `gate_up_proj[e]` is [1024,2048]: rows 0..511 are gate, 512..1023 are up.
- **Defaults that differ.** The class defaults differ from the checkpoint (experts 512, top-k 10, `indexer_head_dim` 256, `hc_lowrank` 320). Always use config.json. `seed` is absent from config.json, so it defaults to 1234; the checkpoint multipliers confirm this.

## B. Gated DeltaNet

Identical to Qwen3.5-MoE GDN except the output-gate activation: `RMSNormGated(core, z) = (w * rmsnorm(core)) * sigmoid(z)`, where Qwen3.5 uses silu(z). This is `output_gate_type: "sigmoid"` (`tf:495-497`; llama.cpp `build_norm_gated` `lc:718-728` says the same).

I diffed the class body, the gated norm and both delta-rule kernels against `qwen3_5_moe` (class names normalised). The output gate is the only difference.

Unchanged from Qwen3.5:
- Separate `in_proj_qkv` [8192,2048] (q 2048 | k 2048 | v 4096), `in_proj_z` [4096], and `in_proj_b` / `in_proj_a` [32] each.
- Depthwise causal conv1d: k=4, no bias, SiLU, over the 8192 qkv channels.
- `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`.
- L2-norm of q and k (eps 1e-6), q scaled by 1/sqrt(128).
- QK head i serves V heads 2i and 2i+1 (`repeat_interleave`).
- State is [32,128,128] fp32. Per token: `S = S*exp(g)`, `S += k⊗(beta*(v - kᵀS))`, `o = qᵀS`.
- Then `out_proj` [2048,4096].

The only context difference is the input. It is the HC-mixed 2048-vector (section D), not `input_layernorm(x)`; there are no per-layer RMSNorms.

## C. QSA (full-attention layers, `tf:1292-1488`, `lc:825-1097`)

Let x be the [2048] HC-mixed input.

**Main projections:**
- `q_proj` [8192,2048]. View it as [16, 512] per head: the first 256 are q, the next 256 are the gate (interleaved per head, as in Qwen3-Next).
- `k_proj` and `v_proj` are [512,2048] each (2 heads x 256).
- `q = RoPE(q_norm(q))` and `k = RoPE(k_norm(k))`, with per-head (1+w) RMSNorm over 256 dims and partial RoPE on dims 0..63.
- KV cache stores the full k and v.
- Output: `o_proj( attn(q,k,v | mask) * sigmoid(gate) )`, with `o_proj` [2048,4096].
- No sinks, no softcap, no sliding window, no bias.

**Indexer (lightning-style, unweighted):**
```
qk = index_qk_proj(x)            # [640] = q:[4*128] | k:[128]
qi = RoPE(RMSNorm_1p(q_layernorm, qi_h))   per head h=0..3 (same 64-dim cos/sin at token pos)
ki_raw[t] = k part (NO norm, NO rope)        <- per-token indexer cache entry (128 floats)
block g (tokens 4g..4g+3, complete only):
   K̂_g = RoPE_at_pos(4g)( RMSNorm_1p(k_layernorm, mean_{i∈block} ki_raw[i]) )   # mean in fp32
score[t,g] = (1/sqrt(128)) * Σ_h ReLU(qi[t,h] · K̂_g)                           # fp32
```
- Head weights are uniform (no weights projection).
- The pooled key is rotated with the cos/sin of the block's first token (`tf:1335-1348`, `lc:841-866`).
- No Hadamard and no FP8 in the reference. llama.cpp's Hadamard (`lc:974-981`) is only KV-quant plumbing. FP8 appears only as an optional per-tensor scale on the PLE table.

**Selection** (`select_compression_indices`, `tf:1182-1244`). For a query whose 1-based count is c = t+1 (self included):
- Candidates are complete blocks g < ⌊c/4⌋.
- Take the top `min(512, ⌊c/4⌋)` blocks by score (budget 2048 / 4).
- Expand each selected block to its 4 tokens.
- Always add the tail tokens 4⌊c/4⌋ .. c-1 (0 to 3 tokens). They sit outside the budget.
- So at most 2051 keys are attended. The mask is a boolean selection; causality is implicit.
- When c%4==0, the query's own token is in a scored block and can be dropped once there are more than 512 blocks.

**Dense fallback.** With 512 or fewer complete blocks (c < 2052), everything is selected, which is exactly dense causal attention. There is no other threshold in HF. llama.cpp's own dense or sparse switch lives in `llama-memory-hybrid-idx`, which I did not read: UNVERIFIED.

**Prefill vs decode.** The math is the same. Prefill computes the block keys for all complete blocks. Decode appends ki_raw, re-pools a block when it completes, and caches the pooled keys.

**Per-layer decode state:** K/V cache 2x256 x2, per-token ki_raw[128], pooled K̂ per block [128].

## D. Hyper-connections (`Qwen4MoeTextGatedResidual` `tf:1491-1519`, decoder `tf:1522-1572`, `lc:358-458`)

The residual is X ∈ R^{4×2048}, stored flat as 8192 with stream-major order: stream s is at dims s*2048..s*2048+2047.
- Init: `X_s = embed(tok)` for all s (`hidden.repeat(1,1,4)`).
- There is no embedding scale.

```
HC(X; γ[8192], Wd[256,8192], Wu[8192,256], Wi[4,8192]):
  Xn_s  = rmsnorm(X_s) * (1+γ_s)           # grouped: each stream normalised over its own 2048
  xn    = flatten(Xn)                      # 8192
  G     = sigmoid( Wu · silu( (Wd·xn)/4 ) )   # [8192] -> [4,2048]
  mixed = (1/4) Σ_s G_s ⊙ Xn_s             # [2048], the block input
  inj   = 2*sigmoid( (Wi·xn)/4 )           # [4]
Layer l:
  if l==1: X = X + PLE(X, ids)             # section E
  m, inj = HC_attn(X);  X_s += inj_s * Mixer_l(m)     # Mixer = GDN or QSA
  m, inj = HC_mlp(X);   X_s += inj_s * MoE(m)
Final: y = HC_final(X) (mixed only, no Wi) -> lm_head [248320,2048]
```
- The residual adds to the un-normalised X.
- There is no `model.norm`; the final mixer is the output norm (`lc:576`).
- No logit scaling or softcap.

## E. PLE / n-gram embedding (layer idx 1 only; `tf:750-990`, `lc:1287-1518`)

**Table.** `ngram_embedding` is [160,003,584, 128] bf16, from 128 checkpoint shards of [1,250,028, 128]. Concatenate on rows in numeric shard order 0..127. The index lists them lexicographically, so sort them.

**Constants** (computed, and byte-identical to the stored buffers):
- `m` = [23703573157769, 20109073645365, 8052911324071]
- Formula: `half = ((2^63-1)//248320)//2`; `m[i] = 2*(splitmix64((1234 + 10007*0 + 0x9E3779B97F4A7C15*(i+1)) mod 2^64) % half)+1`.
- splitmix64: `v+=0x9E3779B97F4A7C15`; `v=(v^v>>30)*0xBF58476D1CE4E5B9`; `v=(v^v>>27)*0x94D049BB133111EB`; `v^v>>31`. All mod 2^64.
- `size[h]` = the 16 consecutive primes after 9,999,999: 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339.
- `off[h]` = prefix sums: 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747.
- Total 160,003,086 rows, padded to a multiple of 512 = 160,003,584.

**Ids per position p:**
```
c0 = tok[p]; c1 = tok[p-1]; c2 = tok[p-2]
  missing predecessors (before sequence start / padding) = EOS 248044
  if c1 == EOS: c2 = EOS            (an EOS in the window resets everything at or before it)
  tok[p] itself being EOS does not cut its own context
h2 = (c0*m0) ^ (c1*m1)
h3 = h2 ^ (c2*m2)
row[h] = h2 % size[h] + off[h]   for h = 0..7  (bigram)
row[h] = h3 % size[h] + off[h]   for h = 8..15 (trigram)
E = concat_h table[row[h]]       # [16*128 = 2048], head-major
```
- token < 248320 and m < (2^63-1)/248320, so every product and XOR stays below 2^63. Signed and unsigned 64-bit arithmetic agree.
- Only `text_config.eos_token_id` 248044 resets the window. 248046 (end of chat turn) does not.
- Image or video positions hash `image_token_id` 248056. HF feeds the raw `input_ids`; llama.cpp uses `ple_image_token_id`.
- HF replaces padding with EOS.

**Injection (into all 4 streams):**
```
K  = grouped_rms(W_key·E)(1+w_nk)         W_key [8192,2048] -> [4,2048]
V  = W_val·E                              [2048,2048]
Q  = grouped_rms(X)(1+w_nq)               [4,2048]
s_j = (K_j·Q_j)/sqrt(2048);  a_j = sigmoid( sign(s_j)*sqrt(max(|s_j|,1e-6)) )
Gv_j = a_j * V                            [4,2048] -> flat 8192
N  = grouped_rms(Gv)(1+w_nc)
C[c,t] = silu( Σ_{k=0..3} w[c,k] * N[c, t-(3-k)*3] )   depthwise, dilation 3, no bias, zeros before start
X  = X + Gv + C
```
- Decode state: the last 9 N vectors [9x8192], plus the last 2 token ids.
- With `--ple` / `--shard` (PR 31185), the `per_layer_token_embd` table can live in a separate GGUF. This is a loading feature only; the math does not change.

## F. MTP (single source: llama.cpp `graph_mtp` `lc:590-683` and the converter. HF drops `mtp.*` on load.)

**Pairing.** Trunk residual h_p (8192, before the final mixer) is paired with token x_{p+1}, at MTP position p+1 (`speculative.cpp:1948`).
```
hn = RMSNorm_8192(h)(1+w_hnorm)            one RMS over all 8192 dims, not per stream (llama.cpp claim)
en = RMSNorm_2048(embed(x))(1+w_enorm)     shared embed_tokens
R_s = fc_embedding·en + fc_hidden·hn_s     per stream s   (GGUF: eh_proj = [fc_embedding | fc_hidden])
R  -> one decoder layer (HC_attn + QSA + HC_mlp + MoE; its own KV/indexer cache, no PLE)
logits = lm_head( mtp.hyper_connection_mixer(R) )
```
- The (1+w) form on enorm, hnorm and the MTP `hc_norm` is inferred from the converter's `endswith("norm.weight")` +1 rule.
- **Depth > 1:** reuse the same single block. The next step's h is this step's output R (8192, before the mixer), paired with the drafted token at the next position (`lc:666`).

## G. Other differences vs Qwen3.5-MoE

- Pre-norms and the final norm are replaced by HC.
- The full-attention layers are QSA.
- PLE is new.
- The GDN gate is sigmoid.
- Expert intermediate is 512; 256 experts, top-8.
- RoPE theta 1e7.
- `lm_head` is untied.
- No embedding scale, attention sinks, softcap or logit scaling.

## H. Text tensors (HF names, bf16 unless noted; prefix `model.language_model.`)

| Group | Tensors [shape] | Count |
|---|---|---|
| Top | `embed_tokens` [248320,2048]; `lm_head.weight` [248320,2048]; `hyper_connection_mixer.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256]}` | 1 each |
| HC (every layer) | `{attn,mlp}_hyper_connection.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256], block_inject_weight [4,8192]}` | 40 x 8 |
| MoE (every layer) | `mlp.gate` [256,2048]; `experts.gate_up_proj` [256,1024,2048]; `experts.down_proj` [256,2048,512]; `shared_expert.{gate,up}_proj` [512,2048]; `shared_expert.down_proj` [2048,512]; `shared_expert_gate` [1,2048] | 40 x 7 |
| GDN (30 layers) | `linear_attn.{in_proj_qkv [8192,2048], in_proj_z [4096,2048], in_proj_a [32,2048], in_proj_b [32,2048], conv1d [8192,1,4], A_log [32], dt_bias [32], norm [128], out_proj [2048,4096]}` | 30 x 9 |
| QSA (10 layers) | `self_attn.{q_proj [8192,2048], k_proj [512,2048], v_proj [512,2048], o_proj [2048,4096], q_norm [256], k_norm [256], indexer.index_qk_proj [640,2048], indexer.q_layernorm [128], indexer.k_layernorm [128]}` | 10 x 9 |
| PLE (`layers.1.ple.`) | `key_proj` [8192,2048]; `value_proj` [2048,2048]; `norm_key`, `norm_query`, `norm_conv` [8192] each; `conv1d` [8192,1,4]; `ple_embedding.ngram_embedding.shard_{0..127}` [1250028,128]; `layer_multipliers` I64[3]; `ngram_heads_offsets` I64[16]; `ngram_heads_vocab_sizes` I64[16] | 1 each, shards x 128 |
| MTP (`mtp.`) | `pre_fc_norm_embedding` [2048]; `pre_fc_norm_hidden` [8192]; `fc_embedding` [2048,2048]; `fc_hidden` [2048,2048]; `hyper_connection_mixer.*` (as Top); `layers.0.*` = one QSA layer with HC and MoE (shapes as above) | 1 |
| Vision | 333 tensors | n/a |

The checkpoint has 1466 tensors in total, about 113.6 GB.

**HF to GGUF transforms (llama.cpp):**
- `A_log` becomes `-exp(A_log)` (`ssm_a`).
- +1 is folded into every `*norm.weight` except `linear_attn.norm`, plus the PLE norms and indexer layernorms.
- conv1d is squeezed.
- `index_qk_proj` is split into `indexer.q_proj` [512] and `k_proj` [128].
- Merged tensors:
  - `hc_*_down_inject` = [down | inject]
  - `attn_qkv_gate` = [qkv | z]
  - `ssm_beta_alpha` = [b | a]
  - `nextn.eh_proj` = [fc_embedding | fc_hidden]
- GDN V-heads are reordered from grouped to tiled: HF v-head 2k+j becomes GGUF j*16+k, applied to v rows, z, a, b, A_log, dt_bias, conv v-channels and out_proj columns.
- `per_layer_token_embd` = the concatenated table.
- HC/PLE names: `blk.N.hc_{attn,ffn}_{norm,down,up,inject}`, `output_hc_{norm,down,up}`, `blk.N.ple_{key,value,norm_key,norm_query,norm_conv}`.

**UNVERIFIED:**
- llama.cpp's dense or sparse switch thresholds and its cache bookkeeping.
- The exact MTP position ids.
- The single-RMS hnorm, which has no HF reference.
