// =============================================================================
// Non-cooperative Grouped-MoE Prefill WMMA for AMD RDNA3/3.5 (gfx1101)
// =============================================================================
//
// Replaces the cooperative/lock-synchronized `exl3_moe` (MOE_SMS_PER_EXPERT=8,
// MOE_TILESIZE_M=16, TEMP_ROWS_FUSED=128 + host `.tolist()` sync + Python loop)
// with a fully GPU-driven, zero-host-sync, non-cooperative pipeline:
//
//   Stage 0: GPU routing count + exclusive scan + active M-tile table + scatter
//            (zero host sync, tight upper-bound grid launch with early-exit).
//   Stage 1: Gather + input Hadamard (suh_gate, then suh_up reusing one A_had
//            buffer so the working set stays inside the 64 MiB Infinity Cache).
//   Stage 2: Grouped EXL3 WMMA GEMM (TILE_N=128, TILE_K=32, adaptive
//            TILE_M in {32, 64, 128} with wave-uniform M-subtile skipping).
//   Stage 3: Fused output Hadamard (svh_gate, svh_up) + activation
//            (SILU / GELU / RELU2_NOGATE / SILU_SOFTCAP) + down input Hadamard
//            (suh_down) in-place into interm_g.
//   Stage 4: Grouped EXL3 WMMA Down GEMM with fused FP32 epilogue (svh_down +
//            had_128 + routing weight + coalesced atomicAdd to output_state)
//            reusing the GEMM LDS buffer via a union (<= 20.5 KB LDS/WG).
//
// Derived from ExLlamaV3 / the CarouselAether ROCm port (MIT).
// =============================================================================

#include "exl3_moe_prefill_rdna.hip.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdlib>
#include <cstdint>

#include "../../util.h"
#include "../../util.cuh"
#include "../../quant/exl3_moe_common.cuh"
#include "../../quant/hadamard_inner.cuh"
#include "../rdna_wmma.hip.h"
#include "exl3_dq_rdna.hip.h"

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_grouped_moe_abi()
{
    return 1;
}

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_grouped_moe_v3_abi()
{
    return 1;
}

namespace {

constexpr float kHadScale128 = 0.088388347648f;  // 1 / sqrt(128)

static inline int resolve_codebook(bool mcg, bool mul1)
{
    TORCH_CHECK(!(mcg && mul1), "exl3_moe_grouped_prefill: cannot set both mcg and mul1");
    if (mul1) return 2;
    if (mcg) return 1;
    return 0;
}

static inline bool is_supported_k_cb(int K, int cb)
{
    if (cb == 0) return (K >= 2 && K <= 4);
    if (cb == 1 || cb == 2) return (K >= 2 && K <= 6) || K == 8;
    return false;
}

// 0 = v2 baseline
// 1 = v3 auto (default): f64 for short prefill (avg<=8, e.g. M=49), v2 TM=64 for
//     mid prefill (8<avg<48, M=256..512), and zero-spill 8-wave interleaved s128
//     for large prefill (avg>=48, M>=1024..4096).
// 2 = force f64 (diagnostic A/B for TM=64 fused Gate+Up+GUAD)
static inline int prefill_v3_mode()
{
    if (const char* env = std::getenv("EXL3_ROCM_GROUPED_MOE_PREFILL_V3"))
    {
        int v = std::atoi(env);
        if (v == 0 || v == 1 || v == 2) return v;
    }
    return 1;
}

static inline size_t max_scratch_bytes()
{
    // Cap transient activation scratch (default 192 MiB -> single-pass up to M=2048 on
    // Inkling-2-Mini [144 MiB for s128], and auto-chunks M=4096+ into 2048-token passes).
    size_t mb = 192;
    if (const char* env = std::getenv("EXL3_ROCM_MOE_MAX_SCRATCH_MB"))
    {
        int parsed = std::atoi(env);
        if (parsed >= 4) mb = (size_t)parsed;
    }
    return mb << 20;
}

static inline int choose_tile_m(int total_assignments, int num_local_experts, int v3_mode)
{
    if (const char* env = std::getenv("EXL3_ROCM_MOE_TILE_M"))
    {
        int forced = std::atoi(env);
        if (forced == 32 || forced == 64 || forced == 128) return forced;
    }
    if (v3_mode == 2)
        return 64;
    if (v3_mode == 1 && num_local_experts > 0 && (total_assignments / num_local_experts) >= 48)
    {
        // Verified fastest on gfx1101 for M >= 1024 (avg >= 48 tok/expert on E=128, top_k=8):
        // 8-wave interleaved s128 (20 KB LDS, 3 WGs/WGP = 24 waves/WGP, 64 acc VGPRs).
        return 128;
    }
    return 64;
}

// Tight mathematical upper bound on the number of M-tiles across E experts
// with at most S total assignments:
//   sum_{e: c_e >= 1} ceil(c_e / T) <= k_max + floor((S - k_max) / T),
//   where k_max = min(E, S).
static inline int max_possible_tiles(int S, int E, int tile_m)
{
    if (S <= 0 || E <= 0) return 0;
    const int k_max = (E < S) ? E : S;
    return k_max + (S - k_max) / tile_m;
}

// =============================================================================
// Stage 0a: Expert histogram count (privatized in LDS when E <= 1024)
// =============================================================================

__global__ __launch_bounds__(256)
void moe_prefill_count_kernel(
    const int64_t* __restrict__ selected_experts,
    int32_t* __restrict__ expert_count,
    const int S,
    const int routing_first,
    const int E
)
{
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    if (E <= 1024)
    {
        __shared__ int32_t sh_cnt[1024];
        for (int i = tid; i < E; i += 256) sh_cnt[i] = 0;
        __syncthreads();

        for (int idx = blockIdx.x * 256 + tid; idx < S; idx += stride)
        {
            const int e = (int)selected_experts[idx] - routing_first;
            if (e >= 0 && e < E) atomicAdd(&sh_cnt[e], 1);
        }
        __syncthreads();

        for (int i = tid; i < E; i += 256)
        {
            const int c = sh_cnt[i];
            if (c) atomicAdd(&expert_count[i], c);
        }
    }
    else
    {
        for (int idx = blockIdx.x * 256 + tid; idx < S; idx += stride)
        {
            const int e = (int)selected_experts[idx] - routing_first;
            if (e >= 0 && e < E) atomicAdd(&expert_count[e], 1);
        }
    }
}

// =============================================================================
// Stage 0b: Single-block exclusive scan + active M-tile table builder
// =============================================================================

template <int TILE_M>
__global__ __launch_bounds__(256)
void moe_prefill_scan_tiles_kernel(
    const int32_t* __restrict__ expert_count,
    int32_t* __restrict__ expert_offset,
    int32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_slot_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ d_num_tiles,
    const int E
)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sh_warp_cnt[8];
    __shared__ int32_t sh_warp_nt[8];

    int running_slot_off = 0;
    int running_tile_off = 0;

    for (int base = 0; base < E; base += 256)
    {
        const int e = base + tid;
        const int cnt = (e < E) ? expert_count[e] : 0;
        const int nt = (cnt > 0) ? ((cnt + TILE_M - 1) / TILE_M) : 0;

        int s_cnt = cnt;
        int s_nt = nt;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1)
        {
            const int gc = __shfl_up(s_cnt, d, 32);
            const int gn = __shfl_up(s_nt, d, 32);
            if (lane >= d)
            {
                s_cnt += gc;
                s_nt += gn;
            }
        }

        if (lane == 31)
        {
            sh_warp_cnt[warp] = s_cnt;
            sh_warp_nt[warp] = s_nt;
        }
        __syncthreads();

        if (warp == 0)
        {
            int wc = (lane < 8) ? sh_warp_cnt[lane] : 0;
            int wn = (lane < 8) ? sh_warp_nt[lane] : 0;
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1)
            {
                const int gc = __shfl_up(wc, d, 32);
                const int gn = __shfl_up(wn, d, 32);
                if (lane >= d)
                {
                    wc += gc;
                    wn += gn;
                }
            }
            if (lane < 8)
            {
                sh_warp_cnt[lane] = wc;
                sh_warp_nt[lane] = wn;
            }
        }
        __syncthreads();

        const int warp_pref_c = (warp > 0) ? sh_warp_cnt[warp - 1] : 0;
        const int warp_pref_n = (warp > 0) ? sh_warp_nt[warp - 1] : 0;
        const int off_e = running_slot_off + warp_pref_c + s_cnt - cnt;
        const int tile_base = running_tile_off + warp_pref_n + s_nt - nt;

        if (e < E)
        {
            expert_offset[e] = off_e;
            expert_cursor[e] = off_e;
            for (int t = 0; t < nt; ++t)
            {
                const int rem = cnt - t * TILE_M;
                tile_expert[tile_base + t] = e;
                tile_slot_start[tile_base + t] = off_e + t * TILE_M;
                tile_m_count[tile_base + t] = (rem < TILE_M) ? rem : TILE_M;
            }
        }

        running_slot_off += sh_warp_cnt[7];
        running_tile_off += sh_warp_nt[7];
        __syncthreads();
    }

    if (tid == 0)
    {
        expert_offset[E] = running_slot_off;
        *d_num_tiles = running_tile_off;
    }
}

// =============================================================================
// Stage 0c: Scatter assignments into expert-grouped contiguous slots
// =============================================================================

__global__ __launch_bounds__(256)
void moe_prefill_scatter_kernel(
    const int64_t* __restrict__ selected_experts,
    const half* __restrict__ routing_weights,
    int32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ sorted_token,
    int32_t* __restrict__ sorted_expert,
    half* __restrict__ sorted_weight,
    const int S,
    const int top_k,
    const int routing_first,
    const int E
)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= S) return;
    const int e = (int)selected_experts[idx] - routing_first;
    if (e >= 0 && e < E)
    {
        const int pos = atomicAdd(&expert_cursor[e], 1);
        sorted_token[pos] = idx / top_k;
        sorted_expert[pos] = e;
        sorted_weight[pos] = routing_weights[idx];
    }
}

// =============================================================================
// Stage 1: Gather + input Hadamard (blockIdx.y == 0 always!)
// =============================================================================

__global__ __launch_bounds__(256)
void moe_prefill_had_in_kernel(
    const half* __restrict__ hidden_state,
    const half* const* __restrict__ suh_ptrs,
    const int32_t* __restrict__ sorted_token,
    const int32_t* __restrict__ sorted_expert,
    const int32_t* __restrict__ d_total_slots,
    half* __restrict__ A_had,
    const int hidden_dim
)
{
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_slots = *d_total_slots;
    const int k_segs = hidden_dim >> 7;
    const int slot = g_warp / k_segs;
    if (slot >= total_slots) return;
    const int seg = g_warp - slot * k_segs;

    const int tok = sorted_token[slot];
    const int exp_id = sorted_expert[slot];
    const half* in_ptr = hidden_state + (size_t)tok * hidden_dim + seg * 128;
    half* out_ptr = A_had + (size_t)slot * hidden_dim + seg * 128;
    const half* suh = suh_ptrs[exp_id] + seg * 128;

    had_hf_r_128_inner<true, false>(in_ptr, out_ptr, suh, kHadScale128);
}

// =============================================================================
// Stage 3: Fused output Hadamard (gate, up) + activation + down input Hadamard
// =============================================================================

__global__ __launch_bounds__(256)
void moe_prefill_guad_kernel(
    half* __restrict__ interm_g,
    const half* __restrict__ interm_u,
    half* __restrict__ interm_out,
    const half* const* __restrict__ gate_svh_ptrs,
    const half* const* __restrict__ up_svh_ptrs,
    const half* const* __restrict__ down_suh_ptrs,
    const int32_t* __restrict__ sorted_expert,
    const int32_t* __restrict__ d_total_slots,
    const int intermediate_dim,
    const int act_function,
    const float act_limit,
    const float act_up_limit
)
{
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_slots = *d_total_slots;
    const int i_segs = intermediate_dim >> 7;
    const int slot = g_warp / i_segs;
    if (slot >= total_slots) return;
    const int seg = g_warp - slot * i_segs;

    const int exp_id = sorted_expert[slot];
    const size_t off = (size_t)slot * intermediate_dim + seg * 128;
    had_hf_r_128_guad_inner(
        interm_g + off,
        interm_u + off,
        interm_out + off,
        gate_svh_ptrs[exp_id] + seg * 128,
        up_svh_ptrs[exp_id] + seg * 128,
        down_suh_ptrs[exp_id] + seg * 128,
        kHadScale128,
        act_limit,
        act_function,
        act_up_limit
    );
}

// =============================================================================
// Stage 2 & Stage 4: Non-cooperative Grouped-MoE EXL3 WMMA GEMM
// =============================================================================
//
// Zero-shuffle transposed LDS commit of one decoded 16x16 B tile into
// sh_b[n][k] (stride SB_T = TILE_K + 8 = 40 halves = 20 dwords):
// dq_dispatch already produces K-contiguous half2 pairs per column, so all 32
// lanes write directly with zero shuffles, zero packing, and zero LDS bank
// conflicts, and WMMA B-fragment loads become a single 32-byte vector load
// (2x ds_load_b128) instead of 16 scalar ds_load_u16s.
__device__ __forceinline__ void exl3_moe_store_b16_transposed(
    half* dst, int lane, int SB_T,
    const FragB& frag0, const FragB& frag1
)
{
    const int r0 = (lane & 3) * 2;
    const int cA = (lane >> 3) * 2 + ((lane >> 2) & 1);
    const int cB = cA + 8;

    *(half2*)(dst + cA * SB_T + r0)     = frag0[0];
    *(half2*)(dst + cA * SB_T + r0 + 8) = frag0[1];
    *(half2*)(dst + cB * SB_T + r0)     = frag1[0];
    *(half2*)(dst + cB * SB_T + r0 + 8) = frag1[1];
}

__device__ __forceinline__ half4 moe_half4_zero()
{
    half z = __float2half(0.0f);
    half2 z2 = __halves2half2(z, z);
    return half4(z2, z2);
}

// 16-byte aligned 32-byte LDS load (2x ds_load_b128) matching 80-byte row stride
// (40 halves = 20 dwords) with zero LDS bank conflicts across lanes 0..7 and 8..15.
__device__ __forceinline__ void moe_load_half16_align16(half16_t& dst, const half* src)
{
    const half8_t* s8 = reinterpret_cast<const half8_t*>(src);
    half8_t* d8 = reinterpret_cast<half8_t*>(&dst);
    d8[0] = s8[0];
    d8[1] = s8[1];
}

// Unified grouped EXL3 WMMA kernel:
//   TILE_N = 128 (exact Hadamard-128 slice!), TILE_K = 32.
//   TILE_M = 32  -> 8 waves  (256 threads), WAVE_M=1, WAVE_N=8, MR=2, NR=1, 12.5 KB LDS
//   TILE_M = 64  -> 8 waves  (256 threads), WAVE_M=2, WAVE_N=4, MR=2, NR=2, 15.0/16.0 KB LDS
//   TILE_M = 128 -> 16 waves (512 threads), WAVE_M=4, WAVE_N=4, MR=2, NR=2, 20.0 KB LDS
//
// FUSED_DOWN == false: stores FP16 matrix rows to C_half[slot_start..+m_count, n0..+128].
// FUSED_DOWN == true : runs FP32 Hadamard-128 + svh_down * sorted_weight + coalesced
//                      atomicAdd directly into FP32 output_state[sorted_token[slot], n0..+128].
template <int BITS, int CB, int TILE_M, bool FUSED_DOWN>
__global__
__launch_bounds__((TILE_M == 128 ? 512 : 256))
__attribute__((amdgpu_flat_work_group_size((TILE_M == 128 ? 512 : 256), (TILE_M == 128 ? 512 : 256))))
void exl3_grouped_moe_wmma_kernel(
    const half* __restrict__ A,
    const uint16_t* const* __restrict__ B_ptrs,
    half* __restrict__ C_half,
    float* __restrict__ output_state,
    const half* const* __restrict__ svh_ptrs,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_slot_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ sorted_token,
    const half* __restrict__ sorted_weight,
    const int size_k,
    const int size_n
)
{
    static_assert(TILE_M == 32 || TILE_M == 64 || TILE_M == 128, "TILE_M must be 32, 64, or 128");
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 32;
    constexpr int NWAVES = (TILE_M == 128) ? 16 : 8;
    constexpr int NTHREADS = NWAVES * 32;
    constexpr int WAVE_M = TILE_M / 32;
    constexpr int WAVE_N = NWAVES / WAVE_M;
    constexpr int MR = 2;
    constexpr int NR = (TILE_N / 16) / WAVE_N;
    constexpr int SA = TILE_K + 8;     // 40 halves = 80 B = 20 dwords (16B-aligned, 0 bank conflicts)
    constexpr int SB_T = TILE_K + 8;   // 40 halves = 80 B = 20 dwords (16B-aligned, 0 bank conflicts)
    constexpr int EP_ROWS = (TILE_M == 32) ? 16 : 32;

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    const int exp_id = tile_expert[tile_idx];
    const int slot_start = tile_slot_start[tile_idx];
    const int m_count = tile_m_count[tile_idx];  // in [1, TILE_M]
    const int n0 = blockIdx.x * TILE_N;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / WAVE_N;
    const int wave_n = wave - wave_m * WAVE_N;

    constexpr size_t kGemmAOffset = 0;
    constexpr size_t kGemmBOffset = ((size_t)TILE_M * SA * sizeof(half) + 31u) & ~size_t(31u);
    constexpr size_t kGemmBytes   = kGemmBOffset + (size_t)TILE_N * SB_T * sizeof(half);
    constexpr size_t kEpBytes     = FUSED_DOWN ? ((size_t)EP_ROWS * TILE_N * sizeof(float)) : 0u;
    constexpr size_t kSmemBytes   = (kGemmBytes > kEpBytes) ? kGemmBytes : kEpBytes;
    static_assert(kSmemBytes <= 32 * 1024, "SharedMem must stay well within 64 KB RDNA3 LDS");

    __shared__ __align__(32) uint8_t smem_raw[kSmemBytes];
    half* sh_a = reinterpret_cast<half*>(smem_raw + kGemmAOffset);
    half* sh_b = reinterpret_cast<half*>(smem_raw + kGemmBOffset);
    float* sh_ep = reinterpret_cast<float*>(smem_raw);

    WmmaFragC acc[MR][NR];
    #pragma unroll
    for (int mr = 0; mr < MR; ++mr)
        #pragma unroll
        for (int nc = 0; nc < NR; ++nc)
            acc[mr][nc].clear();

    const uint16_t* B = B_ptrs[exp_id];
    const int k_tiles = size_k / TILE_K;
    const int n_tiles = size_n >> 4;  // size_n / 16

    // Wave-uniform M-subtile guards: skip unused WMMA row-bands without divergence.
    const bool do_mr0 = (wave_m * 32 < m_count);
    const bool do_mr1 = (wave_m * 32 + 16 < m_count);

    for (int kt = 0; kt < k_tiles; ++kt)
    {
        const int k0 = kt * TILE_K;

        // 1. Issue global A tile load into registers so its latency overlaps with B decode.
        half4 a_reg32 = moe_half4_zero();
        uint4 a_reg64 = make_uint4(0u, 0u, 0u, 0u);
        int a_row = 0;
        int a_col = 0;
        if constexpr (TILE_M == 32)
        {
            // 32 * 32 / 4 = 256 half4s across 256 threads (1 half4 / thread).
            a_row = tid >> 3;
            a_col = (tid & 7) << 2;
            if (a_row < m_count)
                a_reg32 = *(const half4*)(A + (size_t)(slot_start + a_row) * size_k + k0 + a_col);
        }
        else
        {
            // TILE_M=64 (256 threads, 256 uint4s) or TILE_M=128 (512 threads, 512 uint4s):
            // exactly 1 uint4 (8 halves = 16 B) per thread.
            a_row = tid >> 2;
            a_col = (tid & 3) << 3;
            if (a_row < m_count)
                a_reg64 = *(const uint4*)(A + (size_t)(slot_start + a_row) * size_k + k0 + a_col);
        }

        // 2. Decode the 2x8 = 16 quantized 16x16 B tiles directly into transposed sh_b[n][k].
        if constexpr (NWAVES == 16)
        {
            const int ki = wave >> 3;
            const int ni = wave & 7;
            const int k_tile = (k0 >> 4) + ki;
            const int tile_n = (n0 >> 4) + ni;
            const uint32_t* packed = (const uint32_t*)
                (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
            FragB frag0, frag1;
            dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);

            half* dst = sh_b + (size_t)(ni * 16) * SB_T + ki * 16;
            exl3_moe_store_b16_transposed(dst, lane, SB_T, frag0, frag1);
        }
        else
        {
            const int ni = wave;
            const int tile_n = (n0 >> 4) + ni;
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki)
            {
                const int k_tile = (k0 >> 4) + ki;
                const uint32_t* packed = (const uint32_t*)
                    (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
                FragB frag0, frag1;
                dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);

                half* dst = sh_b + (size_t)(ni * 16) * SB_T + ki * 16;
                exl3_moe_store_b16_transposed(dst, lane, SB_T, frag0, frag1);
            }
        }

        // Commit prefetched A tile to sh_a after B decode finishes.
        if constexpr (TILE_M == 32)
            *(half4*)(sh_a + (size_t)a_row * SA + a_col) = a_reg32;
        else
            *(uint4*)(sh_a + (size_t)a_row * SA + a_col) = a_reg64;

        __syncthreads();

        // 3. WMMA compute over the 2 K-subtiles (16 each) with conflict-free vector A & B loads.
        if (do_mr0)
        {
            const int lane16 = lane & 15;
            #pragma unroll
            for (int s = 0; s < 2; ++s)
            {
                WmmaFragA fa0, fa1;
                moe_load_half16_align16(fa0.data,
                    sh_a + (size_t)(wave_m * 32 + lane16) * SA + s * 16);
                if (do_mr1)
                    moe_load_half16_align16(fa1.data,
                        sh_a + (size_t)(wave_m * 32 + 16 + lane16) * SA + s * 16);

                #pragma unroll
                for (int nc = 0; nc < NR; ++nc)
                {
                    WmmaFragB fb;
                    moe_load_half16_align16(fb.data,
                        sh_b + (size_t)(wave_n * (16 * NR) + nc * 16 + lane16) * SB_T + s * 16);
                    rdna_wmma::mma_sync(acc[0][nc], fa0, fb);
                    if (do_mr1)
                        rdna_wmma::mma_sync(acc[1][nc], fa1, fb);
                }
            }
        }

        if (kt + 1 < k_tiles) __syncthreads();
    }

    // 4. Epilogue
    if constexpr (!FUSED_DOWN)
    {
        #pragma unroll
        for (int mr = 0; mr < MR; ++mr)
        {
            const int r = wave_m * 32 + mr * 16;
            const int valid = m_count - r;
            if (valid > 0)
            {
                #pragma unroll
                for (int nc = 0; nc < NR; ++nc)
                {
                    half* dst = C_half + (size_t)(slot_start + r) * size_n
                              + n0 + wave_n * (16 * NR) + nc * 16;
                    if (valid >= 16)
                        rdna_wmma::store_matrix_c_half(dst, acc[mr][nc], size_n);
                    else
                        rdna_wmma::store_matrix_c_half_checked(dst, acc[mr][nc], size_n, valid, 16);
                }
            }
        }
    }
    else
    {
        // Fused Down epilogue: FP32 Hadamard-128 + svh_down * weight + coalesced atomicAdd.
        const half* svh_ptr = svh_ptrs[exp_id] + n0;
        const half4 svh4 = ((const half4*)svh_ptr)[lane];
        const float sv0 = __low2float(svh4.x);
        const float sv1 = __high2float(svh4.x);
        const float sv2 = __low2float(svh4.y);
        const float sv3 = __high2float(svh4.y);

        constexpr int HALF_M_PASSES = (TILE_M == 128) ? 2 : 1;
        constexpr int ROWS_PER_WAVE = EP_ROWS / NWAVES;

        // Finish all K-loop LDS reads before repurposing smem for epilogue.
        __syncthreads();

        const int c_row = lane & 15;
        const int c_col_base = (lane >= 16) ? 1 : 0;

        #pragma unroll
        for (int hm = 0; hm < HALF_M_PASSES; ++hm)
        {
            #pragma unroll
            for (int mr = 0; mr < MR; ++mr)
            {
                // Block-uniform skip when all rows in this pass are >= m_count.
                if (hm * 64 + mr * 16 >= m_count) continue;

                // Step A: Stage FP32 WMMA fragments into sh_ep [EP_ROWS x 128].
                if (HALF_M_PASSES == 1 || (wave_m >> 1) == hm)
                {
                    const int ep_row = (wave_m & 1) * 16 + c_row;
                    #pragma unroll
                    for (int nc = 0; nc < NR; ++nc)
                    {
                        const int col_off = wave_n * (16 * NR) + nc * 16;
                        float* ep_ptr = sh_ep + ep_row * TILE_N + col_off;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                            ep_ptr[i * 2 + c_col_base] = acc[mr][nc][i];
                    }
                }
                __syncthreads();

                // Step B: All waves transform their disjoint rows in parallel.
                #pragma unroll
                for (int k = 0; k < ROWS_PER_WAVE; ++k)
                {
                    const int r_idx = wave + k * NWAVES;
                    const int local_row = hm * 64 + (r_idx >> 4) * 32 + mr * 16 + (r_idx & 15);
                    if (local_row < m_count)
                    {
                        float* row_sh = sh_ep + r_idx * TILE_N;
                        const float4 v = ((const float4*)row_sh)[lane];

                        const float s0 = v.x + v.y;
                        const float d0 = v.x - v.y;
                        const float s1 = v.z + v.w;
                        const float d1 = v.z - v.w;
                        float h0 = s0 + s1;
                        float h1 = d0 + d1;
                        float h2 = s0 - s1;
                        float h3 = d0 - d1;

                        shuffle_had_f4x32(h0, h1, h2, h3, lane);

                        const int slot = slot_start + local_row;
                        const float scale = kHadScale128 * __half2float(sorted_weight[slot]);
                        h0 *= scale * sv0;
                        h1 *= scale * sv1;
                        h2 *= scale * sv2;
                        h3 *= scale * sv3;

                        ((float4*)row_sh)[lane] = make_float4(h0, h1, h2, h3);
                        __syncwarp();

                        float* out_ptr = output_state + (size_t)sorted_token[slot] * size_n + n0;
                        atomicAdd(out_ptr +  0 + lane, row_sh[ 0 + lane]);
                        atomicAdd(out_ptr + 32 + lane, row_sh[32 + lane]);
                        atomicAdd(out_ptr + 64 + lane, row_sh[64 + lane]);
                        atomicAdd(out_ptr + 96 + lane, row_sh[96 + lane]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// =============================================================================
// Typed GEMM launch dispatch
// =============================================================================

template <int TILE_M, bool FUSED_DOWN>
static void launch_grouped_wmma(
    const int K,
    const int cb,
    const int max_tiles,
    const int size_k,
    const int size_n,
    const half* A,
    const uint16_t* const* B_ptrs,
    half* C_half,
    float* output_state,
    const half* const* svh_ptrs,
    const int32_t* tile_expert,
    const int32_t* tile_slot_start,
    const int32_t* tile_m_count,
    const int32_t* d_num_tiles,
    const int32_t* sorted_token,
    const half* sorted_weight,
    cudaStream_t stream
)
{
    constexpr int NTHREADS = (TILE_M == 128) ? 512 : 256;
    const dim3 grid(size_n / 128, max_tiles, 1);
    const dim3 block(NTHREADS, 1, 1);

    #define LAUNCH_WMMA(BITS_V, CB_V) \
        hipLaunchKernelGGL( \
            (exl3_grouped_moe_wmma_kernel<BITS_V, CB_V, TILE_M, FUSED_DOWN>), \
            grid, block, 0, stream, \
            A, B_ptrs, C_half, output_state, svh_ptrs, \
            tile_expert, tile_slot_start, tile_m_count, d_num_tiles, \
            sorted_token, sorted_weight, size_k, size_n)

    if (cb == 2)
    {
        switch (K)
        {
            case 2: LAUNCH_WMMA(2, 2); break;
            case 3: LAUNCH_WMMA(3, 2); break;
            case 4: LAUNCH_WMMA(4, 2); break;
            case 5: LAUNCH_WMMA(5, 2); break;
            case 6: LAUNCH_WMMA(6, 2); break;
            case 8: LAUNCH_WMMA(8, 2); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=2: ", K);
        }
    }
    else if (cb == 1)
    {
        switch (K)
        {
            case 2: LAUNCH_WMMA(2, 1); break;
            case 3: LAUNCH_WMMA(3, 1); break;
            case 4: LAUNCH_WMMA(4, 1); break;
            case 5: LAUNCH_WMMA(5, 1); break;
            case 6: LAUNCH_WMMA(6, 1); break;
            case 8: LAUNCH_WMMA(8, 1); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=1: ", K);
        }
    }
    else if (cb == 0)
    {
        switch (K)
        {
            case 2: LAUNCH_WMMA(2, 0); break;
            case 3: LAUNCH_WMMA(3, 0); break;
            case 4: LAUNCH_WMMA(4, 0); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=0: ", K);
        }
    }
    else
    {
        TORCH_CHECK(false, "Unsupported codebook: ", cb);
    }

    #undef LAUNCH_WMMA
}

// =============================================================================
// MoE Prefill v3: Fused On-the-Fly Hadamard + Dual Gate/Up + GUAD Epilogue
//                 & Double-Buffered Pipelined Down WMMA
// =============================================================================
//
// Eliminates A_had (36..144 MiB), interm_g (18..72 MiB), and interm_u (18..72 MiB)
// HBM round-trips by:
//   1. Reading hidden_state (4.5..18 MiB, 100% Infinity Cache resident) once per
//      k_macro=128 block into register h_cache[8], running bit-exact had_128 with
//      suh_gate and reusing h_cache[8] for suh_up with zero extra hidden reads.
//   2. Double-buffering sh_b[2] (0 bank conflicts) + prefetching coalesced raw
//      quantized B tiles into registers behind WMMA compute (1 barrier/step).
//   3. Accumulating acc_g[2][2] and acc_u[2][2] in FP32 and running fused FP32
//      svh_gate/svh_up + activation + suh_down + had_128 -> interm_a directly in
//      reused LDS (<= 31 KB for TM=64 -> 2 WGs/WGP; <= 58 KB for TM=128).
//   4. Double-buffering sh_a[2] + sh_b[2] + raw B prefetch in Down WMMA
//      (<= 32 KB for TM=64 -> 2 WGs/WGP; <= 44 KB for TM=128; 1 barrier/K=32).

__device__ __forceinline__ half4 moe_had_in_128_reg(half4 v, half4 suh, int lane)
{
    v.x = __hmul2(v.x, suh.x);
    v.y = __hmul2(v.y, suh.y);

    const float v0 = __low2float(v.x);
    const float v1 = __high2float(v.x);
    const float v2 = __low2float(v.y);
    const float v3 = __high2float(v.y);
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    half4 out;
    out.x = __floats2half2_rn(h0 * kHadScale128, h1 * kHadScale128);
    out.y = __floats2half2_rn(h2 * kHadScale128, h3 * kHadScale128);
    return out;
}

__device__ __forceinline__ void moe_had4x32_fp32_inplace(
    float& v0, float& v1, float& v2, float& v3, int lane)
{
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
    shuffle_had_f4x32(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ float moe_apply_act_fp32(
    float g, float u, int act_function, float act_limit, float act_up_limit)
{
    float out;
    if (act_function == MOE_ACT_SILU_SOFTCAP)
    {
        const float sig = 1.0f / (1.0f + __expf(-g));
        const float gc = (act_limit > 0.0f) ? (act_limit * tanhf(g / act_limit)) : g;
        const float uc = (act_up_limit > 0.0f) ? (act_up_limit * tanhf(u / act_up_limit)) : u;
        out = gc * sig * uc;
    }
    else
    {
        float act_g;
        if (act_function == MOE_ACT_SILU)
        {
            act_g = g / (1.0f + __expf(-g));
        }
        else if (act_function == MOE_ACT_GELU)
        {
            constexpr float c = 0.797884560803f;
            act_g = 0.5f * g * (1.0f + tanh_opt(c * (g + 0.044715f * g * g * g)));
        }
        else
        {
            act_g = fmaxf(u, 0.0f);
        }

        if (act_limit != 0.0f)
        {
            u = fminf(fmaxf(u, -act_limit), act_limit);
            act_g = fminf(act_g, act_limit);
        }
        out = act_g * u;
    }
    return fminf(fmaxf(out, -65504.0f), 65504.0f);
}

// Single-launch dual gather + input Hadamard (reads hidden_state ONCE, writes A_had_g & A_had_u).
__global__ __launch_bounds__(256)
void moe_prefill_had_in_dual_kernel(
    const half* __restrict__ hidden_state,
    const half* const* __restrict__ gate_suh_ptrs,
    const half* const* __restrict__ up_suh_ptrs,
    const int32_t* __restrict__ sorted_token,
    const int32_t* __restrict__ sorted_expert,
    const int32_t* __restrict__ d_total_slots,
    half* __restrict__ A_had_g,
    half* __restrict__ A_had_u,
    const int hidden_dim
)
{
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_slots = *d_total_slots;
    const int k_segs = hidden_dim >> 7;
    const int slot = g_warp / k_segs;
    if (slot >= total_slots) return;
    const int seg = g_warp - slot * k_segs;
    const int lane = threadIdx.x & 31;

    const int tok = sorted_token[slot];
    const int exp_id = sorted_expert[slot];
    const half4 hv = ((const half4*)(hidden_state + (size_t)tok * hidden_dim + seg * 128))[lane];
    const half4 sg = ((const half4*)(gate_suh_ptrs[exp_id] + seg * 128))[lane];
    const half4 su = ((const half4*)(up_suh_ptrs[exp_id] + seg * 128))[lane];

    const size_t out_off = (size_t)slot * hidden_dim + seg * 128;
    ((half4*)(A_had_g + out_off))[lane] = moe_had_in_128_reg(hv, sg, lane);
    ((half4*)(A_had_u + out_off))[lane] = moe_had_in_128_reg(hv, su, lane);
}

// =============================================================================
// Shared 8-wave (256-thread) interleaved-row EXL3 WMMA K-loop (TILE_M in {64, 128})
// =============================================================================
//   TILE_M = 64 : MR=2, NR=2, sh_a=5 KB  + sh_b=10 KB = 15.0 KB (4 WGs/WGP = 32 waves/WGP)
//   TILE_M = 128: MR=4, NR=2, sh_a=10 KB + sh_b=10 KB = 20.0 KB (3 WGs/WGP = 24 waves/WGP)
//
// Key RDNA3 design properties:
//   - Direct L0 dq_dispatch (zero sh_bq LDS staging round-trip!).
//   - Interleaved wave_m rows: band mr owns rows mr*32 + wave_m*16..+15, so ALL 8 waves
//     stay balanced even when m_count <= 64 while wave-uniform do_mr2/do_mr3 skip unused bands.
//   - Low-VGPR fragment schedule: load fb0, fb1 once (16 VGPRs), reuse across up to 4 fa bands
//     using a single WmmaFragA (8 VGPRs) -> saves 24 VGPRs & halves sh_b LDS reads/WMMA.
template <int BITS, int CB, int TILE_M, bool PREFETCH = false>
__device__ __forceinline__ void moe_8w_gemm_loop(
    const half* __restrict__ A,
    const uint16_t* __restrict__ B,
    half* __restrict__ sh_a,
    half* __restrict__ sh_b,
    WmmaFragC (&acc)[TILE_M / 32][2],
    const int slot_start,
    const int m_count,
    const int n0,
    const int size_k,
    const int n_tiles,
    const int tid,
    const int wave,
    const int lane,
    const int wave_m,
    const int wave_n
)
{
    static_assert(TILE_M == 64 || TILE_M == 128, "moe_8w_gemm_loop supports TILE_M 64 or 128");
    constexpr int TILE_K = 32;
    constexpr int SA = TILE_K + 8;     // 40 halves = 80 B (0 bank conflicts)
    constexpr int SB_T = TILE_K + 8;   // 40 halves = 80 B (0 bank conflicts)

    const int k_tiles = size_k / TILE_K;
    const int a_row0 = tid >> 2;       // 0..63
    const int a_col  = (tid & 3) << 3; // 0, 8, 16, 24
    const bool valid0 = (a_row0 < m_count);
    const bool valid1 = (TILE_M == 128) && ((a_row0 + 64) < m_count);
    const bool has_hi = (TILE_M == 128) && (m_count > 64);

    const bool do_mr0 = (wave_m * 16 < m_count);
    const bool do_mr1 = (32 + wave_m * 16 < m_count);
    const bool do_mr2 = (TILE_M == 128) && (64 + wave_m * 16 < m_count);
    const bool do_mr3 = (TILE_M == 128) && (96 + wave_m * 16 < m_count);

    const int ni = wave;               // 0..7
    const int tile_n = (n0 >> 4) + ni;
    const int lane16 = lane & 15;

    for (int kt = 0; kt < k_tiles; ++kt)
    {
        const int k0 = kt * TILE_K;

        if (!PREFETCH || kt == 0)
        {
            // 1. Issue global A loads BEFORE B dq_dispatch so A latency hides behind B decode.
            uint4 a0 = valid0
                ? *(const uint4*)(A + (size_t)(slot_start + a_row0) * size_k + k0 + a_col)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (TILE_M == 128)
            {
                if (valid1)
                    a1 = *(const uint4*)(A + (size_t)(slot_start + a_row0 + 64) * size_k + k0 + a_col);
            }

            // 2. Direct L0 dq_dispatch of 2x 16x16 B tiles into conflict-free transposed sh_b.
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki)
            {
                const int k_tile = (k0 >> 4) + ki;
                const uint32_t* packed = (const uint32_t*)
                    (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
                FragB frag0, frag1;
                dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
                exl3_moe_store_b16_transposed(
                    sh_b + (size_t)(ni * 16) * SB_T + ki * 16, lane, SB_T, frag0, frag1);
            }

            // 3. Commit prefetched A tile to sh_a.
            *(uint4*)(sh_a + (size_t)a_row0 * SA + a_col) = a0;
            if constexpr (TILE_M == 128)
            {
                if (has_hi || kt == 0)
                    *(uint4*)(sh_a + (size_t)(a_row0 + 64) * SA + a_col) = a1;
            }

            __syncthreads();
        }

        const bool has_next = PREFETCH && (kt + 1 < k_tiles);
        uint4 pa0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pa1 = make_uint4(0u, 0u, 0u, 0u);
        FragB pf0_0, pf1_0, pf0_1, pf1_1;

        if constexpr (PREFETCH)
        {
            if (has_next)
            {
                const int k0_next = (kt + 1) * TILE_K;
                if (valid0)
                    pa0 = *(const uint4*)(A + (size_t)(slot_start + a_row0) * size_k + k0_next + a_col);
                if constexpr (TILE_M == 128)
                {
                    if (valid1)
                        pa1 = *(const uint4*)(A + (size_t)(slot_start + a_row0 + 64) * size_k + k0_next + a_col);
                }
                const uint32_t* packed0 = (const uint32_t*)
                    (B + ((size_t)(k0_next >> 4) * n_tiles + tile_n) * (16 * BITS));
                const uint32_t* packed1 = (const uint32_t*)
                    (B + ((size_t)((k0_next >> 4) + 1) * n_tiles + tile_n) * (16 * BITS));
                dq_dispatch<BITS, CB>(packed0, lane << 3, pf0_0, pf1_0);
                dq_dispatch<BITS, CB>(packed1, lane << 3, pf0_1, pf1_1);
            }
        }

        // 4. WMMA compute: load fb0/fb1 once, reuse across up to 4 interleaved fa bands!
        if (do_mr0)
        {
            #pragma unroll
            for (int s = 0; s < 2; ++s)
            {
                WmmaFragB fb0, fb1;
                moe_load_half16_align16(fb0.data,
                    sh_b + (size_t)(wave_n * 32 + lane16) * SB_T + s * 16);
                moe_load_half16_align16(fb1.data,
                    sh_b + (size_t)(wave_n * 32 + 16 + lane16) * SB_T + s * 16);

                WmmaFragA fa;
                moe_load_half16_align16(fa.data,
                    sh_a + (size_t)(wave_m * 16 + lane16) * SA + s * 16);
                rdna_wmma::mma_sync(acc[0][0], fa, fb0);
                rdna_wmma::mma_sync(acc[0][1], fa, fb1);

                if (do_mr1)
                {
                    moe_load_half16_align16(fa.data,
                        sh_a + (size_t)(32 + wave_m * 16 + lane16) * SA + s * 16);
                    rdna_wmma::mma_sync(acc[1][0], fa, fb0);
                    rdna_wmma::mma_sync(acc[1][1], fa, fb1);
                }
                if constexpr (TILE_M == 128)
                {
                    if (do_mr2)
                    {
                        moe_load_half16_align16(fa.data,
                            sh_a + (size_t)(64 + wave_m * 16 + lane16) * SA + s * 16);
                        rdna_wmma::mma_sync(acc[2][0], fa, fb0);
                        rdna_wmma::mma_sync(acc[2][1], fa, fb1);
                    }
                    if (do_mr3)
                    {
                        moe_load_half16_align16(fa.data,
                            sh_a + (size_t)(96 + wave_m * 16 + lane16) * SA + s * 16);
                        rdna_wmma::mma_sync(acc[3][0], fa, fb0);
                        rdna_wmma::mma_sync(acc[3][1], fa, fb1);
                    }
                }
            }
        }

        if constexpr (PREFETCH)
        {
            if (has_next)
            {
                __syncthreads();
                *(uint4*)(sh_a + (size_t)a_row0 * SA + a_col) = pa0;
                if constexpr (TILE_M == 128)
                {
                    if (has_hi)
                        *(uint4*)(sh_a + (size_t)(a_row0 + 64) * SA + a_col) = pa1;
                }
                exl3_moe_store_b16_transposed(
                    sh_b + (size_t)(ni * 16) * SB_T,      lane, SB_T, pf0_0, pf1_0);
                exl3_moe_store_b16_transposed(
                    sh_b + (size_t)(ni * 16) * SB_T + 16, lane, SB_T, pf0_1, pf1_1);
                __syncthreads();
            }
        }
        else
        {
            if (kt + 1 < k_tiles) __syncthreads();
        }
    }
}

// Fused Stage-2+3 Kernel: Gate + Up WMMA + FP32 GUAD Epilogue -> interm_a directly!
//   TILE_M = 64 : 8 waves (256 threads), 16.0 KB LDS (4 WGs/WGP = 32 waves/WGP)
//   TILE_M = 128: 8 waves (256 threads), 20.0 KB LDS (3 WGs/WGP = 24 waves/WGP)
template <int BITS, int CB, int TILE_M>
__global__
__launch_bounds__(256)
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void exl3_grouped_moe_fused_gu_8w_kernel(
    const half* __restrict__ A_had_g,
    const half* __restrict__ A_had_u,
    const uint16_t* const* __restrict__ gate_trellis_ptrs,
    const half* const* __restrict__ gate_svh_ptrs,
    const uint16_t* const* __restrict__ up_trellis_ptrs,
    const half* const* __restrict__ up_svh_ptrs,
    const half* const* __restrict__ down_suh_ptrs,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_slot_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ d_num_tiles,
    half* __restrict__ interm_a,
    const int size_k,           // hidden_dim
    const int size_n,           // intermediate_dim
    const int act_function,
    const float act_limit,
    const float act_up_limit
)
{
    static_assert(TILE_M == 64 || TILE_M == 128, "fused_gu_8w supports TILE_M 64 or 128");
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 32;
    constexpr int NWAVES = 8;
    constexpr int WAVE_N = 4;
    constexpr int MR = TILE_M / 32;
    constexpr int NR = 2;
    constexpr int SA = TILE_K + 8;
    constexpr int SB_T = TILE_K + 8;
    constexpr int EP_ROWS = 16;

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    const int exp_id = tile_expert[tile_idx];
    const int slot_start = tile_slot_start[tile_idx];
    const int m_count = tile_m_count[tile_idx];
    const int n0 = blockIdx.x * TILE_N;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / WAVE_N;
    const int wave_n = wave - wave_m * WAVE_N;

    constexpr size_t kShASize    = (size_t)TILE_M * SA * sizeof(half);
    constexpr size_t kShBOffset  = (kShASize + 31u) & ~size_t(31u);
    constexpr size_t kGemmBytes  = kShBOffset + (size_t)TILE_N * SB_T * sizeof(half);
    constexpr size_t kEpOneBytes = (size_t)EP_ROWS * TILE_N * sizeof(float);
    constexpr size_t kEpBytes    = 2u * kEpOneBytes;
    constexpr size_t kSmemBytes  = (kGemmBytes > kEpBytes) ? kGemmBytes : kEpBytes;
    static_assert(kSmemBytes <= 21 * 1024, "fused_gu_8w must stay <= 20 KB LDS (3-4 WGs/WGP)");

    __shared__ __align__(32) uint8_t smem_raw[kSmemBytes];
    half* sh_a = reinterpret_cast<half*>(smem_raw);
    half* sh_b = reinterpret_cast<half*>(smem_raw + kShBOffset);
    float* sh_ep_g = reinterpret_cast<float*>(smem_raw);
    float* sh_ep_u = reinterpret_cast<float*>(smem_raw + kEpOneBytes);

    WmmaFragC acc_g[MR][NR];
    WmmaFragC acc_u[MR][NR];
    #pragma unroll
    for (int mr = 0; mr < MR; ++mr)
        #pragma unroll
        for (int nc = 0; nc < NR; ++nc)
        {
            acc_g[mr][nc].clear();
            acc_u[mr][nc].clear();
        }

    const int n_tiles = size_n >> 4;

    // Pass 1: Gate GEMM
    moe_8w_gemm_loop<BITS, CB, TILE_M>(
        A_had_g, gate_trellis_ptrs[exp_id], sh_a, sh_b, acc_g,
        slot_start, m_count, n0, size_k, n_tiles, tid, wave, lane, wave_m, wave_n);
    __syncthreads();

    // Pass 2: Up GEMM
    moe_8w_gemm_loop<BITS, CB, TILE_M>(
        A_had_u, up_trellis_ptrs[exp_id], sh_a, sh_b, acc_u,
        slot_start, m_count, n0, size_k, n_tiles, tid, wave, lane, wave_m, wave_n);

    // Fused FP32 Stage-3 Epilogue: svh_gate/up + act + suh_down + had_128 -> interm_a
    const half4 sg4 = ((const half4*)(gate_svh_ptrs[exp_id] + n0))[lane];
    const half4 su4 = ((const half4*)(up_svh_ptrs[exp_id] + n0))[lane];
    const half4 sd4 = ((const half4*)(down_suh_ptrs[exp_id] + n0))[lane];

    const float sg0 = kHadScale128 * __low2float(sg4.x);
    const float sg1 = kHadScale128 * __high2float(sg4.x);
    const float sg2 = kHadScale128 * __low2float(sg4.y);
    const float sg3 = kHadScale128 * __high2float(sg4.y);

    const float su0 = kHadScale128 * __low2float(su4.x);
    const float su1 = kHadScale128 * __high2float(su4.x);
    const float su2 = kHadScale128 * __low2float(su4.y);
    const float su3 = kHadScale128 * __high2float(su4.y);

    const float sd0 = __low2float(sd4.x);
    const float sd1 = __high2float(sd4.x);
    const float sd2 = __low2float(sd4.y);
    const float sd3 = __high2float(sd4.y);

    __syncthreads();

    const int c_row = lane & 15;
    const int c_col_base = (lane >= 16) ? 1 : 0;

    #pragma unroll
    for (int mr = 0; mr < MR; ++mr)
    {
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm)
        {
            const int band_base = mr * 32 + wm * 16;
            if (band_base >= m_count) continue;

            if (wave_m == wm)
            {
                #pragma unroll
                for (int nc = 0; nc < NR; ++nc)
                {
                    const int col_off = wave_n * 32 + nc * 16;
                    float* ep_g = sh_ep_g + c_row * TILE_N + col_off;
                    float* ep_u = sh_ep_u + c_row * TILE_N + col_off;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        ep_g[i * 2 + c_col_base] = acc_g[mr][nc][i];
                        ep_u[i * 2 + c_col_base] = acc_u[mr][nc][i];
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < 2; ++k)
            {
                const int r_idx = wave + k * NWAVES;
                const int local_row = band_base + r_idx;
                if (local_row < m_count)
                {
                    const float4 vg = ((const float4*)(sh_ep_g + r_idx * TILE_N))[lane];
                    float g0 = vg.x, g1 = vg.y, g2 = vg.z, g3 = vg.w;
                    moe_had4x32_fp32_inplace(g0, g1, g2, g3, lane);
                    g0 *= sg0; g1 *= sg1; g2 *= sg2; g3 *= sg3;

                    const float4 vu = ((const float4*)(sh_ep_u + r_idx * TILE_N))[lane];
                    float u0 = vu.x, u1 = vu.y, u2 = vu.z, u3 = vu.w;
                    moe_had4x32_fp32_inplace(u0, u1, u2, u3, lane);
                    u0 *= su0; u1 *= su1; u2 *= su2; u3 *= su3;

                    float a0 = moe_apply_act_fp32(g0, u0, act_function, act_limit, act_up_limit) * sd0;
                    float a1 = moe_apply_act_fp32(g1, u1, act_function, act_limit, act_up_limit) * sd1;
                    float a2 = moe_apply_act_fp32(g2, u2, act_function, act_limit, act_up_limit) * sd2;
                    float a3 = moe_apply_act_fp32(g3, u3, act_function, act_limit, act_up_limit) * sd3;

                    moe_had4x32_fp32_inplace(a0, a1, a2, a3, lane);

                    half4 out4;
                    out4.x = __floats2half2_rn(a0 * kHadScale128, a1 * kHadScale128);
                    out4.y = __floats2half2_rn(a2 * kHadScale128, a3 * kHadScale128);
                    half* dst = interm_a + (size_t)(slot_start + local_row) * size_n + n0;
                    ((half4*)dst)[lane] = out4;
                }
            }
            __syncthreads();
        }
    }
}

// 8-wave Interleaved TILE_M=128 EXL3 WMMA Kernel (Gate/Up or Fused Down)
//   8 waves (256 threads), MR=4, NR=2, 20.0 KB LDS -> 3 WGs/WGP = 24 waves/WGP,
//   64 acc VGPRs (zero VGPR spills; verified 1.08-1.09x @ M=2048 on gfx1101).
template <int BITS, int CB, bool FUSED_DOWN>
__global__
__launch_bounds__(256)
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void exl3_grouped_moe_wmma_8w128_kernel(
    const half* __restrict__ A,
    const uint16_t* const* __restrict__ B_ptrs,
    half* __restrict__ C_half,
    float* __restrict__ output_state,
    const half* const* __restrict__ svh_ptrs,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_slot_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ sorted_token,
    const half* __restrict__ sorted_weight,
    const int size_k,
    const int size_n
)
{
    constexpr int TILE_M = 128;
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 32;
    constexpr int NWAVES = 8;
    constexpr int WAVE_N = 4;
    constexpr int MR = 4;
    constexpr int NR = 2;
    constexpr int SA = TILE_K + 8;
    constexpr int SB_T = TILE_K + 8;
    constexpr int EP_ROWS = 32;

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    const int exp_id = tile_expert[tile_idx];
    const int slot_start = tile_slot_start[tile_idx];
    const int m_count = tile_m_count[tile_idx];
    const int n0 = blockIdx.x * TILE_N;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / WAVE_N;
    const int wave_n = wave - wave_m * WAVE_N;

    constexpr size_t kShASize   = (size_t)TILE_M * SA * sizeof(half);
    constexpr size_t kShBOffset = (kShASize + 31u) & ~size_t(31u);
    constexpr size_t kGemmBytes = kShBOffset + (size_t)TILE_N * SB_T * sizeof(half);
    constexpr size_t kEpBytes   = FUSED_DOWN ? ((size_t)EP_ROWS * TILE_N * sizeof(float)) : 0u;
    constexpr size_t kSmemBytes = (kGemmBytes > kEpBytes) ? kGemmBytes : kEpBytes;
    static_assert(kSmemBytes <= 21 * 1024, "wmma_8w128 must stay <= 20 KB LDS (3 WGs/WGP)");

    __shared__ __align__(32) uint8_t smem_raw[kSmemBytes];
    half* sh_a = reinterpret_cast<half*>(smem_raw);
    half* sh_b = reinterpret_cast<half*>(smem_raw + kShBOffset);
    float* sh_ep = reinterpret_cast<float*>(smem_raw);

    WmmaFragC acc[MR][NR];
    #pragma unroll
    for (int mr = 0; mr < MR; ++mr)
        #pragma unroll
        for (int nc = 0; nc < NR; ++nc)
            acc[mr][nc].clear();

    moe_8w_gemm_loop<BITS, CB, 128, false>(
        A, B_ptrs[exp_id], sh_a, sh_b, acc,
        slot_start, m_count, n0, size_k, size_n >> 4, tid, wave, lane, wave_m, wave_n);

    if constexpr (!FUSED_DOWN)
    {
        #pragma unroll
        for (int mr = 0; mr < MR; ++mr)
        {
            const int r = mr * 32 + wave_m * 16;
            const int valid = m_count - r;
            if (valid > 0)
            {
                #pragma unroll
                for (int nc = 0; nc < NR; ++nc)
                {
                    half* dst = C_half + (size_t)(slot_start + r) * size_n
                              + n0 + wave_n * 32 + nc * 16;
                    if (valid >= 16)
                        rdna_wmma::store_matrix_c_half(dst, acc[mr][nc], size_n);
                    else
                        rdna_wmma::store_matrix_c_half_checked(dst, acc[mr][nc], size_n, valid, 16);
                }
            }
        }
    }
    else
    {
        const half* svh_ptr = svh_ptrs[exp_id] + n0;
        const half4 svh4 = ((const half4*)svh_ptr)[lane];
        const float sv0 = __low2float(svh4.x);
        const float sv1 = __high2float(svh4.x);
        const float sv2 = __low2float(svh4.y);
        const float sv3 = __high2float(svh4.y);

        __syncthreads();

        const int c_row = lane & 15;
        const int c_col_base = (lane >= 16) ? 1 : 0;

        #pragma unroll
        for (int mr = 0; mr < MR; ++mr)
        {
            if (mr * 32 >= m_count) continue;

            const int ep_row = wave_m * 16 + c_row;
            #pragma unroll
            for (int nc = 0; nc < NR; ++nc)
            {
                const int col_off = wave_n * 32 + nc * 16;
                float* ep_ptr = sh_ep + ep_row * TILE_N + col_off;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    ep_ptr[i * 2 + c_col_base] = acc[mr][nc][i];
            }
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int r_idx = wave + k * NWAVES;
                const int local_row = mr * 32 + r_idx;
                if (local_row < m_count)
                {
                    float* row_sh = sh_ep + r_idx * TILE_N;
                    const float4 v = ((const float4*)row_sh)[lane];
                    float h0 = v.x, h1 = v.y, h2 = v.z, h3 = v.w;
                    moe_had4x32_fp32_inplace(h0, h1, h2, h3, lane);

                    const int slot = slot_start + local_row;
                    const float scale = kHadScale128 * __half2float(sorted_weight[slot]);
                    h0 *= scale * sv0;
                    h1 *= scale * sv1;
                    h2 *= scale * sv2;
                    h3 *= scale * sv3;

                    ((float4*)row_sh)[lane] = make_float4(h0, h1, h2, h3);
                    __syncwarp();

                    float* out_ptr = output_state + (size_t)sorted_token[slot] * size_n + n0;
                    atomicAdd(out_ptr +  0 + lane, row_sh[ 0 + lane]);
                    atomicAdd(out_ptr + 32 + lane, row_sh[32 + lane]);
                    atomicAdd(out_ptr + 64 + lane, row_sh[64 + lane]);
                    atomicAdd(out_ptr + 96 + lane, row_sh[96 + lane]);
                }
            }
            __syncthreads();
        }
    }
}

template <int TILE_M>
static void launch_v3_fused_gu(
    const int K,
    const int cb,
    const int max_tiles,
    const int hidden_dim,
    const int intermediate_dim,
    const half* A_had_g,
    const half* A_had_u,
    const uint16_t* const* gate_trellis,
    const half* const* gate_svh,
    const uint16_t* const* up_trellis,
    const half* const* up_svh,
    const half* const* down_suh,
    const int32_t* tile_expert,
    const int32_t* tile_slot_start,
    const int32_t* tile_m_count,
    const int32_t* d_num_tiles,
    half* interm_a,
    const int act_function,
    const float act_limit,
    const float act_up_limit,
    cudaStream_t stream
)
{
    const dim3 grid(intermediate_dim / 128, max_tiles, 1);
    const dim3 block(256, 1, 1);

    #define LAUNCH_V3_GU(BITS_V, CB_V) \
        hipLaunchKernelGGL( \
            (exl3_grouped_moe_fused_gu_8w_kernel<BITS_V, CB_V, TILE_M>), \
            grid, block, 0, stream, \
            A_had_g, A_had_u, gate_trellis, gate_svh, \
            up_trellis, up_svh, down_suh, \
            tile_expert, tile_slot_start, tile_m_count, d_num_tiles, \
            interm_a, hidden_dim, intermediate_dim, \
            act_function, act_limit, act_up_limit)

    if (cb == 2)
    {
        switch (K)
        {
            case 2: LAUNCH_V3_GU(2, 2); break;
            case 3: LAUNCH_V3_GU(3, 2); break;
            case 4: LAUNCH_V3_GU(4, 2); break;
            case 5: LAUNCH_V3_GU(5, 2); break;
            case 6: LAUNCH_V3_GU(6, 2); break;
            case 8: LAUNCH_V3_GU(8, 2); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=2: ", K);
        }
    }
    else if (cb == 1)
    {
        switch (K)
        {
            case 2: LAUNCH_V3_GU(2, 1); break;
            case 3: LAUNCH_V3_GU(3, 1); break;
            case 4: LAUNCH_V3_GU(4, 1); break;
            case 5: LAUNCH_V3_GU(5, 1); break;
            case 6: LAUNCH_V3_GU(6, 1); break;
            case 8: LAUNCH_V3_GU(8, 1); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=1: ", K);
        }
    }
    else if (cb == 0)
    {
        switch (K)
        {
            case 2: LAUNCH_V3_GU(2, 0); break;
            case 3: LAUNCH_V3_GU(3, 0); break;
            case 4: LAUNCH_V3_GU(4, 0); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=0: ", K);
        }
    }
    else
    {
        TORCH_CHECK(false, "Unsupported codebook: ", cb);
    }

    #undef LAUNCH_V3_GU
}

template <bool FUSED_DOWN>
static void launch_v3_8w128(
    const int K,
    const int cb,
    const int max_tiles,
    const int size_k,
    const int size_n,
    const half* A,
    const uint16_t* const* B_ptrs,
    half* C_half,
    float* output_state,
    const half* const* svh_ptrs,
    const int32_t* tile_expert,
    const int32_t* tile_slot_start,
    const int32_t* tile_m_count,
    const int32_t* d_num_tiles,
    const int32_t* sorted_token,
    const half* sorted_weight,
    cudaStream_t stream
)
{
    const dim3 grid(size_n / 128, max_tiles, 1);
    const dim3 block(256, 1, 1);

    #define LAUNCH_V3_8W128(BITS_V, CB_V) \
        hipLaunchKernelGGL( \
            (exl3_grouped_moe_wmma_8w128_kernel<BITS_V, CB_V, FUSED_DOWN>), \
            grid, block, 0, stream, \
            A, B_ptrs, C_half, output_state, svh_ptrs, \
            tile_expert, tile_slot_start, tile_m_count, d_num_tiles, \
            sorted_token, sorted_weight, size_k, size_n)

    if (cb == 2)
    {
        switch (K)
        {
            case 2: LAUNCH_V3_8W128(2, 2); break;
            case 3: LAUNCH_V3_8W128(3, 2); break;
            case 4: LAUNCH_V3_8W128(4, 2); break;
            case 5: LAUNCH_V3_8W128(5, 2); break;
            case 6: LAUNCH_V3_8W128(6, 2); break;
            case 8: LAUNCH_V3_8W128(8, 2); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=2: ", K);
        }
    }
    else if (cb == 1)
    {
        switch (K)
        {
            case 2: LAUNCH_V3_8W128(2, 1); break;
            case 3: LAUNCH_V3_8W128(3, 1); break;
            case 4: LAUNCH_V3_8W128(4, 1); break;
            case 5: LAUNCH_V3_8W128(5, 1); break;
            case 6: LAUNCH_V3_8W128(6, 1); break;
            case 8: LAUNCH_V3_8W128(8, 1); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=1: ", K);
        }
    }
    else if (cb == 0)
    {
        switch (K)
        {
            case 2: LAUNCH_V3_8W128(2, 0); break;
            case 3: LAUNCH_V3_8W128(3, 0); break;
            case 4: LAUNCH_V3_8W128(4, 0); break;
            default: TORCH_CHECK(false, "Unsupported K for cb=0: ", K);
        }
    }
    else
    {
        TORCH_CHECK(false, "Unsupported codebook: ", cb);
    }

    #undef LAUNCH_V3_8W128
}

// V3 Small-M (M<=512): Dual had_in -> Fused Gate+Up+GUAD (8w TM64, 16 KB LDS, 4 WGs/WGP) -> Down
static void run_grouped_prefill_v3_fused64(
    const half* hidden_ptr,
    float* output_ptr,
    const int64_t* sel_ptr,
    const half* w_ptr,
    const int bsz,
    const int top_k,
    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,
    const int E,
    const int act_function,
    const int K_gu, const int cb_gu,
    const int K_down, const int cb_down,
    const uint16_t* const* gate_trellis,
    const half* const* gate_suh,
    const half* const* gate_svh,
    const uint16_t* const* up_trellis,
    const half* const* up_suh,
    const half* const* up_svh,
    const uint16_t* const* down_trellis,
    const half* const* down_suh,
    const half* const* down_svh,
    const float act_limit,
    const float act_up_limit,
    const at::Device& device,
    cudaStream_t stream
)
{
    constexpr int TILE_M = 64;
    const int S = bsz * top_k;
    const int max_tiles = max_possible_tiles(S, E, TILE_M);
    if (S == 0 || max_tiles == 0) return;

    const auto i32_opts = at::TensorOptions().dtype(at::kInt).device(device);
    const auto f16_opts = at::TensorOptions().dtype(at::kHalf).device(device);

    const int64_t off_count   = 0;
    const int64_t off_offset  = off_count   + (int64_t)(E + 1);
    const int64_t off_cursor  = off_offset  + (int64_t)(E + 1);
    const int64_t off_ntiles  = off_cursor  + (int64_t)(E + 1);
    const int64_t off_texp    = off_ntiles  + 4;
    const int64_t off_tstart  = off_texp    + (int64_t)max_tiles;
    const int64_t off_tcnt    = off_tstart  + (int64_t)max_tiles;
    const int64_t off_stok    = off_tcnt    + (int64_t)max_tiles;
    const int64_t off_sexp    = off_stok    + (int64_t)S;
    const int64_t total_i32   = off_sexp    + (int64_t)S;

    at::Tensor meta_i32 = at::empty({total_i32}, i32_opts);
    at::Tensor sorted_w_t = at::empty({S}, f16_opts);

    int32_t* meta = meta_i32.data_ptr<int32_t>();
    int32_t* expert_count    = meta + off_count;
    int32_t* expert_offset   = meta + off_offset;
    int32_t* expert_cursor   = meta + off_cursor;
    int32_t* d_num_tiles     = meta + off_ntiles;
    int32_t* tile_expert     = meta + off_texp;
    int32_t* tile_slot_start = meta + off_tstart;
    int32_t* tile_m_count    = meta + off_tcnt;
    int32_t* sorted_token    = meta + off_stok;
    int32_t* sorted_expert   = meta + off_sexp;
    half* sorted_weight      = (half*)sorted_w_t.data_ptr();
    const int32_t* d_total_slots = expert_offset + E;

    cuda_check(cudaMemsetAsync(expert_count, 0, (size_t)E * sizeof(int32_t), stream));
    {
        int count_blocks = CEIL_DIVIDE(S, 256);
        if (count_blocks > 64) count_blocks = 64;
        hipLaunchKernelGGL(
            moe_prefill_count_kernel,
            dim3(count_blocks), dim3(256), 0, stream,
            sel_ptr, expert_count, S, routing_first, E
        );
    }
    hipLaunchKernelGGL(
        (moe_prefill_scan_tiles_kernel<TILE_M>),
        dim3(1), dim3(256), 0, stream,
        expert_count, expert_offset, expert_cursor,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles, E
    );
    hipLaunchKernelGGL(
        moe_prefill_scatter_kernel,
        dim3(CEIL_DIVIDE(S, 256)), dim3(256), 0, stream,
        sel_ptr, w_ptr, expert_cursor, sorted_token, sorted_expert, sorted_weight,
        S, top_k, routing_first, E
    );

    at::Tensor A_had_g_t = at::empty({S, hidden_dim}, f16_opts);
    at::Tensor A_had_u_t = at::empty({S, hidden_dim}, f16_opts);
    at::Tensor interm_a_t = at::empty({S, intermediate_dim}, f16_opts);

    half* A_had_g = (half*)A_had_g_t.data_ptr();
    half* A_had_u = (half*)A_had_u_t.data_ptr();
    half* interm_a = (half*)interm_a_t.data_ptr();

    const int had_in_blocks = CEIL_DIVIDE(S * (hidden_dim / 128), 8);
    hipLaunchKernelGGL(
        moe_prefill_had_in_dual_kernel,
        dim3(had_in_blocks), dim3(256), 0, stream,
        hidden_ptr, gate_suh, up_suh, sorted_token, sorted_expert, d_total_slots,
        A_had_g, A_had_u, hidden_dim
    );

    launch_v3_fused_gu<64>(
        K_gu, cb_gu, max_tiles, hidden_dim, intermediate_dim,
        A_had_g, A_had_u, gate_trellis, gate_svh, up_trellis, up_svh, down_suh,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
        interm_a, act_function, act_limit, act_up_limit, stream
    );

    A_had_g_t = at::Tensor();
    A_had_u_t = at::Tensor();

    launch_grouped_wmma<64, true>(
        K_down, cb_down, max_tiles, intermediate_dim, hidden_dim,
        interm_a, down_trellis, nullptr, output_ptr, down_svh,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
        sorted_token, sorted_weight, stream
    );
}

// V3 Main (M>=1024): Zero-spill sequential single-A_had 8-wave interleaved s128
//   - Only 1 A_had (36 MiB @ M=1024 -> stays inside 64 MiB Infinity Cache; 72 MiB @ M=2048)
//   - 20 KB LDS (3 WGs/WGP = 24 waves/WGP), 64 acc VGPRs (0 spills; verified 1.08-1.09x @ M=2048)
//   - Handles all activations, mixed bitwidths, and non-gated models uniformly.
static void run_grouped_prefill_v3_s128(
    const half* hidden_ptr,
    float* output_ptr,
    const int64_t* sel_ptr,
    const half* w_ptr,
    const int bsz,
    const int top_k,
    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,
    const int E,
    const int act_function,
    const int K_gate, const int cb_gate,
    const int K_up, const int cb_up,
    const int K_down, const int cb_down,
    const uint16_t* const* gate_trellis,
    const half* const* gate_suh,
    const half* const* gate_svh,
    const uint16_t* const* up_trellis,
    const half* const* up_suh,
    const half* const* up_svh,
    const uint16_t* const* down_trellis,
    const half* const* down_suh,
    const half* const* down_svh,
    const float act_limit,
    const float act_up_limit,
    const at::Device& device,
    cudaStream_t stream
)
{
    constexpr int TILE_M = 128;
    const int S = bsz * top_k;
    const int max_tiles = max_possible_tiles(S, E, TILE_M);
    if (S == 0 || max_tiles == 0) return;

    const bool gated = (act_function != MOE_ACT_RELU2_NOGATE);
    const auto i32_opts = at::TensorOptions().dtype(at::kInt).device(device);
    const auto f16_opts = at::TensorOptions().dtype(at::kHalf).device(device);

    const int64_t off_count   = 0;
    const int64_t off_offset  = off_count   + (int64_t)(E + 1);
    const int64_t off_cursor  = off_offset  + (int64_t)(E + 1);
    const int64_t off_ntiles  = off_cursor  + (int64_t)(E + 1);
    const int64_t off_texp    = off_ntiles  + 4;
    const int64_t off_tstart  = off_texp    + (int64_t)max_tiles;
    const int64_t off_tcnt    = off_tstart  + (int64_t)max_tiles;
    const int64_t off_stok    = off_tcnt    + (int64_t)max_tiles;
    const int64_t off_sexp    = off_stok    + (int64_t)S;
    const int64_t total_i32   = off_sexp    + (int64_t)S;

    at::Tensor meta_i32 = at::empty({total_i32}, i32_opts);
    at::Tensor sorted_w_t = at::empty({S}, f16_opts);

    int32_t* meta = meta_i32.data_ptr<int32_t>();
    int32_t* expert_count    = meta + off_count;
    int32_t* expert_offset   = meta + off_offset;
    int32_t* expert_cursor   = meta + off_cursor;
    int32_t* d_num_tiles     = meta + off_ntiles;
    int32_t* tile_expert     = meta + off_texp;
    int32_t* tile_slot_start = meta + off_tstart;
    int32_t* tile_m_count    = meta + off_tcnt;
    int32_t* sorted_token    = meta + off_stok;
    int32_t* sorted_expert   = meta + off_sexp;
    half* sorted_weight      = (half*)sorted_w_t.data_ptr();
    const int32_t* d_total_slots = expert_offset + E;

    cuda_check(cudaMemsetAsync(expert_count, 0, (size_t)E * sizeof(int32_t), stream));
    {
        int count_blocks = CEIL_DIVIDE(S, 256);
        if (count_blocks > 64) count_blocks = 64;
        hipLaunchKernelGGL(
            moe_prefill_count_kernel,
            dim3(count_blocks), dim3(256), 0, stream,
            sel_ptr, expert_count, S, routing_first, E
        );
    }
    hipLaunchKernelGGL(
        (moe_prefill_scan_tiles_kernel<TILE_M>),
        dim3(1), dim3(256), 0, stream,
        expert_count, expert_offset, expert_cursor,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles, E
    );
    hipLaunchKernelGGL(
        moe_prefill_scatter_kernel,
        dim3(CEIL_DIVIDE(S, 256)), dim3(256), 0, stream,
        sel_ptr, w_ptr, expert_cursor, sorted_token, sorted_expert, sorted_weight,
        S, top_k, routing_first, E
    );

    at::Tensor A_had_t = at::empty({S, hidden_dim}, f16_opts);
    at::Tensor interm_u_t = at::empty({S, intermediate_dim}, f16_opts);
    at::Tensor interm_g_t = gated ? at::empty({S, intermediate_dim}, f16_opts) : interm_u_t;

    half* A_had = (half*)A_had_t.data_ptr();
    half* interm_u = (half*)interm_u_t.data_ptr();
    half* interm_g = (half*)interm_g_t.data_ptr();
    const int had_in_blocks = CEIL_DIVIDE(S * (hidden_dim / 128), 8);

    if (gated)
    {
        hipLaunchKernelGGL(
            moe_prefill_had_in_kernel,
            dim3(had_in_blocks), dim3(256), 0, stream,
            hidden_ptr, gate_suh, sorted_token, sorted_expert, d_total_slots,
            A_had, hidden_dim
        );
        launch_v3_8w128<false>(
            K_gate, cb_gate, max_tiles, hidden_dim, intermediate_dim,
            A_had, gate_trellis, interm_g, nullptr, nullptr,
            tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
            sorted_token, sorted_weight, stream
        );
    }

    hipLaunchKernelGGL(
        moe_prefill_had_in_kernel,
        dim3(had_in_blocks), dim3(256), 0, stream,
        hidden_ptr, up_suh, sorted_token, sorted_expert, d_total_slots,
        A_had, hidden_dim
    );
    launch_v3_8w128<false>(
        K_up, cb_up, max_tiles, hidden_dim, intermediate_dim,
        A_had, up_trellis, interm_u, nullptr, nullptr,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
        sorted_token, sorted_weight, stream
    );
    A_had_t = at::Tensor();

    {
        const int guad_blocks = CEIL_DIVIDE(S * (intermediate_dim / 128), 8);
        hipLaunchKernelGGL(
            moe_prefill_guad_kernel,
            dim3(guad_blocks), dim3(256), 0, stream,
            interm_g, interm_u, interm_g,
            gate_svh, up_svh, down_suh,
            sorted_expert, d_total_slots,
            intermediate_dim, act_function, act_limit, act_up_limit
        );
    }

    launch_v3_8w128<true>(
        K_down, cb_down, max_tiles, intermediate_dim, hidden_dim,
        interm_g, down_trellis, nullptr, output_ptr, down_svh,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
        sorted_token, sorted_weight, stream
    );
}

template <int TILE_M>
static void run_grouped_prefill_tiled(
    const half* hidden_ptr,
    float* output_ptr,
    const int64_t* sel_ptr,
    const half* w_ptr,
    const int bsz,
    const int top_k,
    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,
    const int E,
    const int act_function,
    const int K_gate, const int cb_gate,
    const int K_up, const int cb_up,
    const int K_down, const int cb_down,
    const uint16_t* const* gate_trellis,
    const half* const* gate_suh,
    const half* const* gate_svh,
    const uint16_t* const* up_trellis,
    const half* const* up_suh,
    const half* const* up_svh,
    const uint16_t* const* down_trellis,
    const half* const* down_suh,
    const half* const* down_svh,
    const float act_limit,
    const float act_up_limit,
    const at::Device& device,
    cudaStream_t stream
)
{
    const int S = bsz * top_k;
    const int max_tiles = max_possible_tiles(S, E, TILE_M);
    if (S == 0 || max_tiles == 0) return;

    const bool gated = (act_function != MOE_ACT_RELU2_NOGATE);
    const auto i32_opts = at::TensorOptions().dtype(at::kInt).device(device);
    const auto f16_opts = at::TensorOptions().dtype(at::kHalf).device(device);

    // Pack all small routing/tile metadata into one flat int32 allocation (~84 KB at S=8192).
    const int64_t off_count   = 0;
    const int64_t off_offset  = off_count   + (int64_t)(E + 1);
    const int64_t off_cursor  = off_offset  + (int64_t)(E + 1);
    const int64_t off_ntiles  = off_cursor  + (int64_t)(E + 1);
    const int64_t off_texp    = off_ntiles  + 4;
    const int64_t off_tstart  = off_texp    + (int64_t)max_tiles;
    const int64_t off_tcnt    = off_tstart  + (int64_t)max_tiles;
    const int64_t off_stok    = off_tcnt    + (int64_t)max_tiles;
    const int64_t off_sexp    = off_stok    + (int64_t)S;
    const int64_t total_i32   = off_sexp    + (int64_t)S;

    at::Tensor meta_i32 = at::empty({total_i32}, i32_opts);
    at::Tensor sorted_w_t = at::empty({S}, f16_opts);

    int32_t* meta = meta_i32.data_ptr<int32_t>();
    int32_t* expert_count    = meta + off_count;
    int32_t* expert_offset   = meta + off_offset;
    int32_t* expert_cursor   = meta + off_cursor;
    int32_t* d_num_tiles     = meta + off_ntiles;
    int32_t* tile_expert     = meta + off_texp;
    int32_t* tile_slot_start = meta + off_tstart;
    int32_t* tile_m_count    = meta + off_tcnt;
    int32_t* sorted_token    = meta + off_stok;
    int32_t* sorted_expert   = meta + off_sexp;
    half* sorted_weight      = (half*)sorted_w_t.data_ptr();
    const int32_t* d_total_slots = expert_offset + E;

    // Stage 0: Count, scan + build active tiles, scatter.
    cuda_check(cudaMemsetAsync(expert_count, 0, (size_t)E * sizeof(int32_t), stream));
    {
        int count_blocks = CEIL_DIVIDE(S, 256);
        if (count_blocks > 64) count_blocks = 64;
        hipLaunchKernelGGL(
            moe_prefill_count_kernel,
            dim3(count_blocks), dim3(256), 0, stream,
            sel_ptr, expert_count, S, routing_first, E
        );
    }
    hipLaunchKernelGGL(
        (moe_prefill_scan_tiles_kernel<TILE_M>),
        dim3(1), dim3(256), 0, stream,
        expert_count, expert_offset, expert_cursor,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles, E
    );
    hipLaunchKernelGGL(
        moe_prefill_scatter_kernel,
        dim3(CEIL_DIVIDE(S, 256)), dim3(256), 0, stream,
        sel_ptr, w_ptr, expert_cursor, sorted_token, sorted_expert, sorted_weight,
        S, top_k, routing_first, E
    );

    // Transient activation scratch (released immediately on return; never pinned during decode).
    // One A_had buffer is shared sequentially between Gate and Up so it stays hot in the
    // 64 MiB Infinity Cache (37.75 MB at S=8192, H=2304).
    at::Tensor A_had_t = at::empty({S, hidden_dim}, f16_opts);
    at::Tensor interm_u_t = at::empty({S, intermediate_dim}, f16_opts);
    at::Tensor interm_g_t = gated ? at::empty({S, intermediate_dim}, f16_opts) : interm_u_t;

    half* A_had = (half*)A_had_t.data_ptr();
    half* interm_u = (half*)interm_u_t.data_ptr();
    half* interm_g = (half*)interm_g_t.data_ptr();

    const int had_in_blocks = CEIL_DIVIDE(S * (hidden_dim / 128), 8);

    // Stage 1a + 2a: Gate (skipped when non-gated).
    if (gated)
    {
        hipLaunchKernelGGL(
            moe_prefill_had_in_kernel,
            dim3(had_in_blocks), dim3(256), 0, stream,
            hidden_ptr, gate_suh, sorted_token, sorted_expert, d_total_slots,
            A_had, hidden_dim
        );
        launch_grouped_wmma<TILE_M, false>(
            K_gate, cb_gate, max_tiles, hidden_dim, intermediate_dim,
            A_had, gate_trellis, interm_g, nullptr, nullptr,
            tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
            sorted_token, sorted_weight, stream
        );
    }

    // Stage 1b + 2b: Up (reuses A_had!).
    hipLaunchKernelGGL(
        moe_prefill_had_in_kernel,
        dim3(had_in_blocks), dim3(256), 0, stream,
        hidden_ptr, up_suh, sorted_token, sorted_expert, d_total_slots,
        A_had, hidden_dim
    );
    launch_grouped_wmma<TILE_M, false>(
        K_up, cb_up, max_tiles, hidden_dim, intermediate_dim,
        A_had, up_trellis, interm_u, nullptr, nullptr,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
        sorted_token, sorted_weight, stream
    );

    // Release A_had before Stage 4 if allocator wants it (actually A_had is no longer needed).
    A_had_t = at::Tensor();

    // Stage 3: Fused svh_gate + svh_up + activation + suh_down -> interm_g (in-place).
    {
        const int guad_blocks = CEIL_DIVIDE(S * (intermediate_dim / 128), 8);
        hipLaunchKernelGGL(
            moe_prefill_guad_kernel,
            dim3(guad_blocks), dim3(256), 0, stream,
            interm_g, interm_u, interm_g,
            gate_svh, up_svh, down_suh,
            sorted_expert, d_total_slots,
            intermediate_dim, act_function, act_limit, act_up_limit
        );
    }

    // Stage 4: Down GEMM + fused FP32 Hadamard-128 + svh_down * weight + atomicAdd -> output_state.
    launch_grouped_wmma<TILE_M, true>(
        K_down, cb_down, max_tiles, intermediate_dim, hidden_dim,
        interm_g, down_trellis, nullptr, output_ptr, down_svh,
        tile_expert, tile_slot_start, tile_m_count, d_num_tiles,
        sorted_token, sorted_weight, stream
    );
}

} // anonymous namespace

void exl3_moe_grouped_prefill
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& selected_experts,
    const at::Tensor& routing_weights,

    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,

    const int act_function,
    const int K_gate,
    const int K_up,
    const int K_down,

    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,

    const float act_limit,
    const float act_up_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(hidden_state.is_cuda() && hidden_state.is_contiguous(), "hidden_state must be contiguous CUDA");
    TORCH_CHECK(output_state.is_cuda() && output_state.is_contiguous(), "output_state must be contiguous CUDA");
    TORCH_CHECK(selected_experts.is_cuda() && selected_experts.is_contiguous(), "selected_experts must be contiguous CUDA");
    TORCH_CHECK(routing_weights.is_cuda() && routing_weights.is_contiguous(), "routing_weights must be contiguous CUDA");

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_SHAPES_FULL(output_state, hidden_state);
    TORCH_CHECK_DTYPE(selected_experts, kLong);
    TORCH_CHECK_DIM(selected_experts, 2);
    TORCH_CHECK_DTYPE(routing_weights, kHalf);
    TORCH_CHECK_SHAPES_FULL(routing_weights, selected_experts);

    const int bsz = (int)hidden_state.size(0);
    const int top_k = (int)selected_experts.size(1);
    const int E = (int)up_ptrs_trellis.size(0);
    TORCH_CHECK((int)hidden_state.size(1) == hidden_dim, "hidden_dim mismatch");
    TORCH_CHECK((int)selected_experts.size(0) == bsz, "selected_experts bsz mismatch");
    TORCH_CHECK(hidden_dim > 0 && (hidden_dim % 128) == 0, "hidden_dim must be a positive multiple of 128");
    TORCH_CHECK(intermediate_dim > 0 && (intermediate_dim % 128) == 0, "intermediate_dim must be a positive multiple of 128");
    TORCH_CHECK(act_function >= 0 && act_function <= 3, "Unsupported act_function: ", act_function);

    if (bsz == 0 || top_k == 0 || E == 0) return;

    TORCH_CHECK_DIM(up_ptrs_trellis, 1);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, up_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, up_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_svh);

    const int cb_gate = resolve_codebook(gate_mcg, gate_mul1);
    const int cb_up = resolve_codebook(up_mcg, up_mul1);
    const int cb_down = resolve_codebook(down_mcg, down_mul1);
    const bool gated = (act_function != MOE_ACT_RELU2_NOGATE);
    if (gated) TORCH_CHECK(is_supported_k_cb(K_gate, cb_gate), "Unsupported gate K/cb: ", K_gate, "/", cb_gate);
    TORCH_CHECK(is_supported_k_cb(K_up, cb_up), "Unsupported up K/cb: ", K_up, "/", cb_up);
    TORCH_CHECK(is_supported_k_cb(K_down, cb_down), "Unsupported down K/cb: ", K_down, "/", cb_down);

    const half* hidden_ptr = (const half*)hidden_state.data_ptr();
    float* output_ptr = output_state.data_ptr<float>();
    const int64_t* sel_ptr = selected_experts.data_ptr<int64_t>();
    const half* w_ptr = (const half*)routing_weights.data_ptr();

    const uint16_t* const* gate_trellis = (const uint16_t* const*)gate_ptrs_trellis.data_ptr();
    const half* const* gate_suh         = (const half* const*)gate_ptrs_suh.data_ptr();
    const half* const* gate_svh         = (const half* const*)gate_ptrs_svh.data_ptr();
    const uint16_t* const* up_trellis   = (const uint16_t* const*)up_ptrs_trellis.data_ptr();
    const half* const* up_suh           = (const half* const*)up_ptrs_suh.data_ptr();
    const half* const* up_svh           = (const half* const*)up_ptrs_svh.data_ptr();
    const uint16_t* const* down_trellis = (const uint16_t* const*)down_ptrs_trellis.data_ptr();
    const half* const* down_suh         = (const half* const*)down_ptrs_suh.data_ptr();
    const half* const* down_svh         = (const half* const*)down_ptrs_svh.data_ptr();

    const int req_v3 = prefill_v3_mode();
    const bool fused_gu64_ok = gated && (K_gate == K_up) && (cb_gate == cb_up);
    const int init_tm = choose_tile_m(bsz * top_k, E, req_v3);
    const int init_avg = (E > 0) ? ((bsz * top_k) / E) : 0;

    // Empirical gfx1101 winner dispatch (V3=1 default):
    //   - avg >= 48 (M>=768, incl. M=1024/2048/4096) or forced TM=128: s128 (1.08-1.09x @ M=2048!)
    //   - avg <= 8  (short prefill, e.g. M=49) or V3=2: f64 (1.07x @ M=49, 16 KB LDS / 4 WGs/WGP)
    //   - 8 < avg < 48 (M=256..512) or V3=0: v2 TM=64 (15 KB LDS / 4 WGs/WGP, single A_had)
    const bool use_f64_init = fused_gu64_ok && (
        (req_v3 == 2 && init_tm == 64) ||
        (req_v3 == 1 && init_tm == 64 && init_avg <= 8)
    );

    const size_t bytes_per_tok = use_f64_init
        ? ((size_t)top_k * (2u * (size_t)hidden_dim + (size_t)intermediate_dim) * sizeof(half))
        : ((size_t)top_k * ((size_t)hidden_dim + (size_t)(gated ? 2 : 1) * (size_t)intermediate_dim) * sizeof(half));
    const size_t scratch_cap = max_scratch_bytes();
    int max_bsz_chunk = (bytes_per_tok > 0) ? (int)(scratch_cap / bytes_per_tok) : bsz;
    if (max_bsz_chunk < 1) max_bsz_chunk = 1;
    if (max_bsz_chunk > bsz) max_bsz_chunk = bsz;
    // Split multi-chunk prefills evenly (e.g. M=4096 -> 2x2048 rather than 2730+1366)
    // to minimize partial 128-row tail tiles and peak scratch VRAM.
    const int num_chunks = (bsz + max_bsz_chunk - 1) / max_bsz_chunk;
    const int chunk_bsz = (bsz + num_chunks - 1) / num_chunks;

    for (int tok_off = 0; tok_off < bsz; tok_off += chunk_bsz)
    {
        const int sub_bsz = ((bsz - tok_off) < chunk_bsz) ? (bsz - tok_off) : chunk_bsz;
        const half* sub_hidden = hidden_ptr + (size_t)tok_off * hidden_dim;
        float* sub_output      = output_ptr + (size_t)tok_off * hidden_dim;
        const int64_t* sub_sel = sel_ptr + (size_t)tok_off * top_k;
        const half* sub_w      = w_ptr + (size_t)tok_off * top_k;

        const int tile_m = choose_tile_m(sub_bsz * top_k, E, req_v3);
        const int sub_avg = (E > 0) ? ((sub_bsz * top_k) / E) : 0;
        const bool sub_use_f64 = fused_gu64_ok && (
            (req_v3 == 2 && tile_m == 64) ||
            (req_v3 == 1 && tile_m == 64 && sub_avg <= 8)
        );

        if (req_v3 == 1 && tile_m == 128)
        {
            run_grouped_prefill_v3_s128(
                sub_hidden, sub_output, sub_sel, sub_w,
                sub_bsz, top_k, hidden_dim, intermediate_dim, routing_first, E,
                act_function, K_gate, cb_gate, K_up, cb_up, K_down, cb_down,
                gate_trellis, gate_suh, gate_svh,
                up_trellis, up_suh, up_svh,
                down_trellis, down_suh, down_svh,
                act_limit, act_up_limit, hidden_state.device(), stream);
        }
        else if (sub_use_f64)
        {
            run_grouped_prefill_v3_fused64(
                sub_hidden, sub_output, sub_sel, sub_w,
                sub_bsz, top_k, hidden_dim, intermediate_dim, routing_first, E,
                act_function, K_up, cb_up, K_down, cb_down,
                gate_trellis, gate_suh, gate_svh,
                up_trellis, up_suh, up_svh,
                down_trellis, down_suh, down_svh,
                act_limit, act_up_limit, hidden_state.device(), stream);
        }
        else
        {
            switch (tile_m)
            {
                case 32:
                    run_grouped_prefill_tiled<32>(
                        sub_hidden, sub_output, sub_sel, sub_w,
                        sub_bsz, top_k, hidden_dim, intermediate_dim, routing_first, E,
                        act_function, K_gate, cb_gate, K_up, cb_up, K_down, cb_down,
                        gate_trellis, gate_suh, gate_svh,
                        up_trellis, up_suh, up_svh,
                        down_trellis, down_suh, down_svh,
                        act_limit, act_up_limit, hidden_state.device(), stream);
                    break;
                case 64:
                    run_grouped_prefill_tiled<64>(
                        sub_hidden, sub_output, sub_sel, sub_w,
                        sub_bsz, top_k, hidden_dim, intermediate_dim, routing_first, E,
                        act_function, K_gate, cb_gate, K_up, cb_up, K_down, cb_down,
                        gate_trellis, gate_suh, gate_svh,
                        up_trellis, up_suh, up_svh,
                        down_trellis, down_suh, down_svh,
                        act_limit, act_up_limit, hidden_state.device(), stream);
                    break;
                case 128:
                default:
                    run_grouped_prefill_tiled<128>(
                        sub_hidden, sub_output, sub_sel, sub_w,
                        sub_bsz, top_k, hidden_dim, intermediate_dim, routing_first, E,
                        act_function, K_gate, cb_gate, K_up, cb_up, K_down, cb_down,
                        gate_trellis, gate_suh, gate_svh,
                        up_trellis, up_suh, up_svh,
                        down_trellis, down_suh, down_svh,
                        act_limit, act_up_limit, hidden_state.device(), stream);
                    break;
            }
        }
    }

    cuda_check(cudaPeekAtLastError());
}
