// jaikooo-braid — Native Bare-Metal DeepSeek-V4.1-Flash-1017 Engine
// 3-Tier Single-Copy Strix Halo UMA (Tier 0 VRAM + Tier 1 KFD/GTT @ 215 GB/s + Tier 2 io_uring NVMe)
// Ninmu Labs (London, UK) — MIT License

#include "ds41_engine.h"
#include "ds41_quants.h"
#include "braid_format.h"
#include "braid_mem.h"
#include "braid_pool.h"
#include "braid_tp.h"
#include "braid_uring.h"
#include "../jaikooo.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DS41_MAX_SHARDS  16
#define DS41_MAX_LAYERS  48
#define DS41_MAX_EXPERTS 512
#define DS41_HC_MULT     4
#define DS41_SWA         128
#define DS41_TOPK_COMP   512
#define DS41_ENGRAM_MAX  4
#define DS41_ENGRAM_HEADS 24
#define DS41_ENGRAM_DIM  256
#define DS41_ENG_CACHE_BITS  18
#define DS41_ENG_CACHE_SLOTS (1U << DS41_ENG_CACHE_BITS) /* 262144 x 152B = 38 MiB hot Engram row cache */
#define DS41_CHUNK_BYTES (2ULL << 30) /* 2 GiB chunked KFD GTT allocations (fast boot!) */

typedef struct {
    uint64_t key; /* rid + 1 (0 = empty) */
    uint8_t  data[144];
} ds41_eng_slot_t;

typedef struct {
    uint64_t rid;
    uint8_t *dst;
} ds41_eng_pend_t;

typedef struct {
    uint64_t gate_p[8];
    uint64_t up_p[8];
    uint64_t down_p[8];
    float    w[8];
} ds41_moe_ptrs_t;

// GGML type IDs matching GGUF v3
enum {
    GGML_T_F32     = 0,
    GGML_T_F16     = 1,
    GGML_T_Q8_0    = 8,
    GGML_T_Q2_K    = 10,
    GGML_T_Q4_K    = 12,
    GGML_T_Q5_K    = 13,
    GGML_T_IQ2_XXS = 16,
    GGML_T_IQ2_XS  = 17,
    GGML_T_IQ4_NL  = 20,
    GGML_T_IQ1_M   = 29,
    GGML_T_BF16    = 30,
    GGML_T_MXFP4   = 39,
    GGML_T_JKO_D4  = 99  /* Custom gfx1151 Q4_A64 dense quant (144 B/256 = 4.50 bpw) */
};

static inline size_t ggml_type_blk_elems(uint32_t t) {
    switch (t) {
        case GGML_T_F32: case GGML_T_F16: case GGML_T_BF16: return 1;
        case GGML_T_Q8_0: case GGML_T_IQ4_NL: case GGML_T_MXFP4: return 32;
        case GGML_T_Q2_K: case GGML_T_Q4_K: case GGML_T_Q5_K: case GGML_T_JKO_D4:
        case GGML_T_IQ2_XXS: case GGML_T_IQ2_XS: case GGML_T_IQ1_M: return 256;
        default: return 1;
    }
}

static inline size_t ggml_type_blk_bytes(uint32_t t) {
    switch (t) {
        case GGML_T_F32:     return 4;
        case GGML_T_F16:     return 2;
        case GGML_T_BF16:    return 2;
        case GGML_T_Q8_0:    return 34;
        case GGML_T_IQ4_NL:  return 18;
        case GGML_T_MXFP4:   return 17;
        case GGML_T_Q2_K:    return 84;
        case GGML_T_Q4_K:    return 144;
        case GGML_T_JKO_D4:  return 144;
        case GGML_T_Q5_K:    return 176;
        case GGML_T_IQ2_XXS: return 66;
        case GGML_T_IQ2_XS:  return 74;
        case GGML_T_IQ1_M:   return 56;
        default: return 4;
    }
}

static inline float ds41_fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 127 - 14;
            while ((m & 0x400) == 0) { m <<= 1; e--; }
            m &= 0x3FF;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000U | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

typedef struct {
    char            path[512];
    int             fd;
    size_t          file_size;
    uint64_t        data_offset;
    braid_uring_t *uring;
} ds41_shard_t;

typedef struct {
    char     name[96];
    uint32_t shard_idx;
    uint32_t ggml_type;
    uint32_t n_dims;
    uint64_t dims[4];
    uint64_t abs_offset;
    size_t   nbytes;
} ds41_tloc_t;

typedef struct {
    void    *ptr;
    uint32_t ggml_type;
    uint64_t dims[4];
} ds41_gpu_tensor_t;

typedef struct {
    // 1 = Tier 0 VRAM, 2 = Tier 1 GTT UMA, 0 = Tier 2 NVMe
    uint8_t  tier;
    uint8_t  gate_shard, up_shard, down_shard;
    uint8_t  gate_qt, up_qt, down_qt;
    uint16_t hit_cnt;
    uint32_t last_step;
    uint64_t gate_off, up_off, down_off;
    size_t   gate_sz,  up_sz,  down_sz;
    void    *gate_gpu, *up_gpu, *down_gpu; /* non-NULL if resident in Tier 0 or Tier 1 */
} ds41_expert_loc_t;

typedef struct {
    ds41_gpu_tensor_t attn_norm, attn_sinks, wq_a, attn_q_a_norm, wq_b;
    ds41_gpu_tensor_t wkv, attn_kv_norm, wo_a, wo_b;
    ds41_gpu_tensor_t hc_attn_fn, hc_attn_base, hc_attn_scale;
    ds41_gpu_tensor_t hc_ffn_fn,  hc_ffn_base,  hc_ffn_scale;
    ds41_gpu_tensor_t attn_comp_wkv, attn_comp_norm, attn_comp_wgate;
    ds41_gpu_tensor_t indexer_attn_k, indexer_k_norm, indexer_attn_q_b, indexer_proj;
    ds41_gpu_tensor_t engram_kv, engram_gate;
    ds41_gpu_tensor_t ffn_gate_inp, exp_probs_b, ffn_norm;
    ds41_gpu_tensor_t ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // Keep CPU host shadow ONLY of tiny F32 bias/engram_gate vectors (mHC now runs 100% on GPU!)
    float *h_exp_probs_b;
    float *h_engram_gate;

    // 384 routed experts (each in Tier 0, Tier 1, or Tier 2 NVMe)
    ds41_expert_loc_t experts[DS41_MAX_EXPERTS];
} ds41_layer_t;

// Kernel arg structs matching src/kernels/gfx1151/ds41_kernels.ll
typedef struct __attribute__((packed)) {
    uint64_t W, x, y, luts;
    uint32_t M, K;
    float    scale;
    uint32_t add_flag;
} ka_iq_t;

typedef struct __attribute__((packed)) {
    uint64_t W, x, y;
    uint32_t M, K;
    float    scale;
    uint32_t add_flag;
} ka_gemv_t;

typedef struct __attribute__((packed)) {
    uint64_t x, w, out;
    uint32_t D;
    float    eps;
    uint32_t w_null;
} ka_rms_t;

typedef struct __attribute__((packed)) {
    uint64_t gate, up, out;
    uint32_t N;
    float    limit;
} ka_swiglu_t;

typedef struct __attribute__((packed)) {
    uint64_t x, res, post, comb, out;
    uint32_t D;
} ka_hc_post_t;

typedef struct __attribute__((packed)) {
    uint64_t q, k_raw, k_comp, topk, sinks, out;
    uint32_t n_raw, n_sel;
    float    kq_scale;
} ka_mla_t;

typedef struct __attribute__((packed)) {
    uint64_t iq, k_comp, iw, scores;
    uint32_t n_comp;
} ka_idx_t;

typedef struct __attribute__((packed)) {
    uint64_t inpL, hc_fn, mixes_out;
    uint32_t D4;
    float    norm_eps;
} ka_hc_mix_t;

typedef struct __attribute__((packed)) {
    uint64_t mixes, scale, base, pre_out, post_out, comb_out;
    float    hc_eps;
    uint32_t iters;
} ka_hc_sk_t;

typedef struct __attribute__((packed)) {
    uint64_t inpL, pre, cur_out;
    uint32_t D, has_pre;
} ka_hc_pre_t;

typedef struct __attribute__((packed)) {
    uint64_t vec;
    uint32_t head_dim, n_nope, n_rope, pos;
    float    freq_base;
    uint32_t is_yarn;
    float    yarn_factor, low_c, high_c, mscale;
    uint32_t inverse;
} ka_rope_t;

typedef struct __attribute__((packed)) {
    uint64_t W, x, y;
    uint32_t M, K, B;
    float    scale;
    uint32_t add_flag;
} ka_b5_t;

typedef struct __attribute__((packed)) {
    uint64_t W, x, y, luts;
    uint32_t M, K, mask;
    float    w0, w1, w2, w3, w4;
    uint32_t add_flag;
} ka_iq_b5_t;

typedef struct __attribute__((packed)) {
    uint64_t W, x, y;
    uint32_t M, K, mask;
    float    w0, w1, w2, w3, w4;
    uint32_t add_flag;
} ka_mx_b5_t;

#define DS41_DSPARK_MAX_LAYERS 6
#define DS41_DSPARK_MAX_EXPERTS 256
#define DS41_BATCH_MAX 7
#define DS41_COPY_MAX  24U
#define DS41_PREFILL_MAX   2048U
#define DS41_PF_DENSE_MAX  512U
#define DS41_PF_WMMA_SLOTS 512U
#define DS41_PF_MAX_TILES  2560U

typedef struct {
    ds41_gpu_tensor_t attn_norm, attn_sinks, wq_a, attn_q_a_norm, wq_b;
    ds41_gpu_tensor_t wkv, attn_kv_norm, wo_a, wo_b;
    ds41_gpu_tensor_t hc_attn_fn, hc_attn_base, hc_attn_scale;
    ds41_gpu_tensor_t hc_ffn_fn,  hc_ffn_base,  hc_ffn_scale;
    ds41_gpu_tensor_t ffn_norm, ffn_gate_inp, exp_probs_b;
    ds41_gpu_tensor_t ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    ds41_gpu_tensor_t ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    size_t   gate_exp_sz, up_exp_sz, down_exp_sz;
    float   *h_exp_probs_b;
} ds41_dspark_layer_t;

typedef struct {
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_active;
    uint32_t d_ff;
    uint32_t block_size;
    uint32_t mask_token_id;
    int32_t  target_layers[3];
    bool     sample_from_anchor;
    float    norm_eps;
    float    hc_eps;
    uint32_t hc_sinkhorn;
    float    exp_w_scale;
    float    rope_freq_base;
    float    swiglu_clamp;

    ds41_gpu_tensor_t   fc, enc_output_norm, output_norm, markov_w1, markov_w2, conf_proj, conf_bias;
    ds41_dspark_layer_t layers[DS41_DSPARK_MAX_LAYERS];

    // SWA-128 + 5 temporary block slots = 133 * 512 floats per layer!
    float   *kv_raw[DS41_DSPARK_MAX_LAYERS];
    uint32_t kv_len;
    float   *d_inp_g;       /* [5, 5120] */
    float   *d_markov_x;    /* [256] */
    float   *d_conf_proj_f32;/* [5376] GPU F32 copy of conf_proj for on-GPU Markov+Conf */
    float   *d_conf_out;    /* [8] coherent GPU-written sigmoid confidences */
    int32_t *d_top2_idx;    /* [4] coherent GPU-written step-0 top1/top2 token IDs */
    float   *d_top2_val;    /* [4] coherent GPU-written step-0 top1/top2 logits */
    float   *d_mask_embd;   /* [5120] cached dequantized mask_token_id embedding */
    uint16_t *h_markov_w1;  /* CPU copy of markov_w1 (66 MiB BF16/F16) for <0.5 us row lookup! */
    float    *h_conf_proj;  /* CPU copy of conf_proj.weight ([5376] F32) for adaptive --draft-k! */
    float     conf_bias_val;
    uint32_t  draft_k_max;
    float     draft_thresh;
    bool      tp_sharded;
    uint32_t  local_n_head;
    uint32_t  local_o_groups;
    uint32_t  local_sh_dff;
    uint32_t  local_sh_off;
    uint32_t  local_vocab;
} ds41_dspark_t;

// Stage 29: Exact lossless rolling KV prefix cache checkpoint (~10.8 MiB each: SWA-128 + DSpark SWA-128 + comp_pend)
typedef struct {
    uint32_t pos;
    int32_t  next_tok;
    bool     has_next_tok;
    float   *kv_raw;                       /* [n_layers * DS41_SWA * d_head] */
    float   *dspark_kv;                    /* [dspark_n_layers * DS41_SWA * d_head] */
    uint32_t dspark_kv_len;
    uint32_t kv_comp_len[DS41_MAX_LAYERS];
    bool     comp_has_pend[DS41_MAX_LAYERS];
    uint32_t comp_pend_pos[DS41_MAX_LAYERS];
    float   *comp_pend_kv[DS41_MAX_LAYERS];
    float   *comp_pend_sc[DS41_MAX_LAYERS];
} ds41_ckpt_t;

struct ds41_engine {
    // Hyperparameters
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t n_head;
    uint32_t d_head;
    uint32_t d_rope;
    uint32_t q_lora;
    uint32_t o_groups;
    uint32_t o_lora;
    uint32_t n_experts;
    uint32_t n_active;
    uint32_t d_ff;
    uint32_t swa;
    uint32_t idx_heads;
    uint32_t idx_dim;
    uint32_t idx_topk;
    float    norm_eps;
    float    hc_eps;
    uint32_t hc_sinkhorn;
    float    exp_w_scale;
    float    rope_freq_base;
    float    comp_rope_freq_base;
    float    yarn_factor;
    uint32_t yarn_orig_ctx;
    float    yarn_beta_fast;
    float    yarn_beta_slow;
    float    yarn_low_c;
    float    yarn_high_c;
    float    yarn_mscale;

    int32_t  compress_ratios[DS41_MAX_LAYERS];
    int32_t  kv_src[DS41_MAX_LAYERS];
    int32_t  topk_src[DS41_MAX_LAYERS];
    float    swiglu_clamp_exp[DS41_MAX_LAYERS];
    float    swiglu_clamp_shexp[DS41_MAX_LAYERS];

    // Engram metadata (L1 & L14)
    bool     has_engram;
    uint32_t n_engram_layers;
    int32_t  engram_layers[DS41_ENGRAM_MAX];
    uint32_t ple_ngram_size;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_head_dim;
    uint64_t ple_multipliers[16];
    uint64_t ple_head_offsets[64];
    uint64_t ple_head_vocab_sizes[64];
    uint32_t engram_pad_id;
    int32_t *engram_token_map;
    uint32_t engram_shard_idx;
    uint64_t engram_data_off;
    uint64_t engram_n_rows;

    // Shards & tokenizer
    ds41_shard_t     shards[DS41_MAX_SHARDS];
    uint32_t         n_shards;
    jko_gguf_t       gguf0;
    jko_tokenizer_t *tok;

    // GPU runtime & kernels
    jko_gpu_t       *gpu;
    ds41_gpu_luts_t *d_luts;
    jko_kernel_t     k_iq1m, k_iq2xxs, k_iq2xs, k_q5k, k_q8_0, k_bf16;
    jko_kernel_t     k_rms, k_swiglu, k_hc_post, k_mla, k_indexer;
    jko_kernel_t     k_hc_mix, k_hc_sk, k_hc_pre, k_rope, k_f32, k_mxfp4;
    jko_kernel_t     k_q5k_b5, k_q8_0_b5, k_bf16_b5, k_iq1m_b5, k_iq2xxs_b5, k_iq2xs_b5, k_mxfp4_b5, k_copy_u32, k_reduce_rows;
    jko_kernel_t     k_q5k_grp, k_q5k_grp_b5, k_q8_0_grp_b5, k_q5k_b3, k_q5k_grp_b3, k_argmax;
    jko_kernel_t     k_hc_pre_rms, k_comp_blend, k_gather_rows, k_scatter_add;
    jko_kernel_t     k_q5k_b16, k_q5k_grp_b16, k_bf16_b16;
    jko_kernel_t     k_f16, k_f32_b5, k_f32_b16, k_q8_0_b16, k_q4k_b5, k_q4k_grp_b5, k_q2k, k_q2k_b2, k_q2k_b5;
    jko_kernel_t     k_q5k_wmma16, k_q5k_grp_wmma16, k_q5k_wmma32, k_q5k_grp_wmma32;
    jko_kernel_t     k_moe_gu[3], k_moe_dn[3], k_iq_b2[3], k_iq_b3[3], k_iq_wmma16[3];
    jko_kernel_t     k_hc_mix_b5, k_hc_sk_b, k_hc_post_b, k_mhit_reduce, k_rope_b;
    // Wave 7 kernels: fdot2 FP16x MoE, Fused multi-token GU+SwiGLU, Q5_K B=4 & GU+SwiGLU, GPU Markov, Tree MLA, Linear SWA, Indexed WMMA16
    jko_kernel_t     k_f32_to_f16;
    jko_kernel_t     k_moe_gu_f16[3], k_moe_dn_f16[3];
    jko_kernel_t     k_gu_b2_f16[3], k_gu_b3_f16[3], k_gu_b5_f16[3];
    jko_kernel_t     k_iq_b2_f16[3], k_iq_b3_f16[3], k_iq_b5_f16[3];
    jko_kernel_t     k_iq_wmma16_idx[3];
    jko_kernel_t     k_q5k_b4, k_q5k_grp_b4, k_q5k_gu_b5;
    jko_kernel_t     k_ds_markov, k_argmax_top2, k_swa_lin, k_mla_tree;
    // Wave 8/8B kernels: 2D M-outer/B-inner Tiled WMMA32/WMMA64, Atomic-Scatter IQ* WMMA16, GPU Engram, Batched Comp KV, 1-Launch Causal MLA, Batched Indexer, Indexed Scatter-Add
    jko_kernel_t     k_q5k_wmma32_t, k_q5k_grp_wmma32_t, k_q5k_wmma64_t, k_q5k_grp_wmma64_t, k_q8_0_wmma32_t, k_bf16_wmma32_t;
    jko_kernel_t     k_q5k_wmma64_f16, k_q5k_grp_wmma64_f16;
    jko_kernel_t     k_d4, k_d4_grp, k_d4_b3, k_d4_b5, k_d4_b7;
    jko_kernel_t     k_d4_grp_b3, k_d4_grp_b5, k_d4_grp_b7;
    jko_kernel_t     k_d4_wmma16, k_d4_grp_wmma16, k_d4_wmma64_f16, k_d4_grp_wmma64_f16;
    jko_kernel_t     k_iq_wmma16_scatter[3];
    jko_kernel_t     k_moe_gu_w32_f16[3], k_moe_dn_w32_f16[3];
    jko_kernel_t     k_engram_apply, k_comp_blend_b, k_comp_pack_rope, k_mla_prefill, k_indexer_batch, k_scatter_add_idx;
    // Wave 10 kernels: MQA-16 WMMA Split-K MLA, 16r/WG LDS-LUT MoE Down (IQ2*), Q4_K b7, Fused JKO_D4 GU+SwiGLU
    jko_kernel_t     k_mla_wmma_sk, k_mla_sk_red;
    jko_kernel_t     k_moe_dn_lds[3];
    jko_kernel_t     k_q4k_b7, k_q4k_grp_b7;
    jko_kernel_t     k_d4_gu_b5, k_d4_gu_b7;
    // Wave 11 kernels: FP16-WMMA 16Hx16 Flash-MLA Prefill, LDS-LUT IQ2* GU/b2/b3, Native B<=7 IQ* & Q5_K GU+SwiGLU
    jko_kernel_t     k_mla_prefill_wmma;
    jko_kernel_t     k_moe_gu_lds[3];
    jko_kernel_t     k_gu_b7_f16[3], k_iq_b7_f16[3];
    jko_kernel_t     k_gu_b2_lds[3], k_gu_b3_lds[3];
    jko_kernel_t     k_iq_b2_lds[3], k_iq_b3_lds[3];
    jko_kernel_t     k_q5k_gu_b7;
    // Wave 12 kernels: GPU-side Q8_128 TP AllReduce pack & symmetric unpack+sum + Wave 12C INT8 WMMA prefill
    jko_kernel_t     k_tp_pack_q8, k_tp_unpack_sum_q8;
    jko_kernel_t     k_quant_q8_256;
    jko_kernel_t     k_q5k_wmma32_i8, k_q5k_grp_wmma32_i8, k_f32_wmma32_t;
    jko_kernel_t     k_moe_gu_w32_i8[3], k_moe_dn_w32_i8[3];
    jko_kernel_t     k_hc_mix_b8, k_hc_mix_wmma16;
    bool             pf_i8;
    bool             pf_dense_i8;
    uint8_t         *tp_tx_q8;      /* Coherent UMA TX staging for zero-CPU-pack Q8_128 AllReduce */
    size_t           tp_tx_q8_cap;
    float           *s_mla_part_ml; /* [DS41_BATCH_MAX * 64 * 8 * 2] Split-K (m, l) */
    float           *s_mla_part_o;  /* [DS41_BATCH_MAX * 64 * 8 * 512] Split-K partial O */
    int32_t         *s_topk_batch;  /* [DS41_MAX_LAYERS * DS41_BATCH_MAX * DS41_TOPK_COMP] per-token topk */
    float           *s_iq_b;        /* [DS41_BATCH_MAX * 32 * 128] batched decode indexer Q */
    float           *s_iw_b;        /* [DS41_BATCH_MAX * 32] batched decode indexer W */
    uint16_t        *s_norm_f16_b; /* [5, 5120] FP16 activation shadow for fdot2 IQ* MoE */
    uint16_t        *s_mid_f16_b;  /* [40, 5, 2560] FP16 fused SwiGLU mid buffer */
    float           *s_swa_lin;    /* [128 + 512, 512] linearized SWA-128 window for parallel MLA */
    float           *s_kv_tree;    /* [DS41_MAX_LAYERS, 5, 512] uncommitted tree KV slots */
    int32_t         *s_topk_b;     /* [DS41_MAX_LAYERS, DS41_TOPK_COMP] Branch-B topk indices */
    ds41_moe_ptrs_t *s_moe_ptrs; /* [DS41_MAX_LAYERS * 32] coherent per-layer/per-token expert pointer table */
    float           *s_mhit_out; /* [32, 5, 5120] disjoint parallel down-projection slots */
    uint32_t        *s_mhit_masks; /* [(DS41_MAX_LAYERS + 4) * 32] coherent masks for k_mhit_reduce */

    // Tracked bulk arenas (Tier 0 VRAM + chunked Tier 1 GTT UMA)
    void   *t0_arenas[64];
    size_t  n_t0_arenas;
    void   *t1_arenas[128];
    size_t  t1_arena_bytes[128];
    size_t  n_t1_arenas;
    size_t  t1_exp_lo, t1_exp_hi;  /* [lo, hi) of t1_arenas hold evictable experts */
    size_t  mem_headroom_kib;      /* RAM to leave free (0 = guard off) */
    uint64_t mem_check_ns;

    // Global tensors & layers
    ds41_gpu_tensor_t tok_embd, output_norm, output;
    ds41_layer_t      layers[DS41_MAX_LAYERS];

    // Wave 12D: Multi-session C=1..4 zero-copy KV slot table (Slot 0 aliases default KV, Slots 1..3 lazy!)
    struct {
        bool     allocated;
        float   *kv_raw[DS41_MAX_LAYERS];
        float   *kv_comp[DS41_MAX_LAYERS];
        uint32_t kv_comp_len[DS41_MAX_LAYERS];
        float   *comp_pend_kv[DS41_MAX_LAYERS];
        float   *comp_pend_sc[DS41_MAX_LAYERS];
        bool     comp_has_pend[DS41_MAX_LAYERS];
        uint32_t comp_pend_pos[DS41_MAX_LAYERS];
        int32_t *s_topk[DS41_MAX_LAYERS];
        uint32_t s_topk_cnt[DS41_MAX_LAYERS];
        int32_t *tok_hist;
        float   *dspark_kv[DS41_DSPARK_MAX_LAYERS];
        uint32_t dspark_kv_len;
        uint32_t kv_valid_len;
        ds41_ckpt_t ckpt_sys;
        ds41_ckpt_t ckpt_prev;
        ds41_ckpt_t ckpt_prev2;
    } kv_slots[DS41_MAX_SLOTS];
    uint32_t active_slot;

    // KV Cache (tiny! SWA-128 raw ring per layer + 4 compressed KV source layers!)
    uint32_t max_ctx;
    float   *kv_raw[DS41_MAX_LAYERS];        /* [DS41_SWA, 512] f32 */
    float   *kv_comp[DS41_MAX_LAYERS];       /* [max_ctx, 640] f32 (only on kv_src[l]==l) */
    uint32_t kv_comp_len[DS41_MAX_LAYERS];
    // Ratio-2 pending buffer (holds even token until odd token arrives to form 1 compressed latent)
    float   *comp_pend_kv[DS41_MAX_LAYERS];
    float   *comp_pend_sc[DS41_MAX_LAYERS];
    bool     comp_has_pend[DS41_MAX_LAYERS];
    uint32_t comp_pend_pos[DS41_MAX_LAYERS];

    // Token history for Engram 4-gram hashing
    int32_t *tok_hist;

    // GPU-visible scratch buffers (fine_pool coherent for zero-copy CPU/GPU handoff!)
    float   *s_inpL;       /* [4, 5120] */
    float   *s_inpL_next;  /* [4, 5120] */
    float   *s_cur;        /* [5120] */
    float   *s_norm;       /* [5120] */
    float   *s_flat_norm;  /* [20480] */
    float   *s_qr;         /* [1280] */
    float   *s_q;          /* [64, 512] */
    float   *s_kv;         /* [512] */
    float   *s_attn_out;   /* [64, 512] */
    float   *s_oa;         /* [8192] */
    float   *s_ob;         /* [5120] */
    float   *s_iq;         /* [32, 128] */
    float   *s_iw;         /* [32] */
    float   *s_idx_scores; /* [max_ctx] */
    int32_t *s_topk[DS41_MAX_LAYERS]; /* [DS41_TOPK_COMP] */
    uint32_t s_topk_cnt[DS41_MAX_LAYERS];
    float   *s_router;     /* [384] */
    float   *s_gate;       /* [7 * 2304] — parallel slots for shared + 6 routed experts! */
    float   *s_up;         /* [7 * 2304] */
    float   *s_mid;        /* [7 * 2304] */
    float   *s_ffn_out;    /* [5120] */
    float   *s_ffn_slots;  /* [7 * 5120] — parallel down-projection slots for shared + 6 routed experts! */
    float   *s_hc_post;    /* [4] */
    float   *s_hc_comb;    /* [16] */
    float   *s_hc_mixes;   /* [24] */
    float   *s_hc_pre_prev;/* [4] */
    float   *s_hc_attn_pre;/* [4] */
    float   *s_hc_ffn_pre; /* [4] */
    float   *s_hc_ffn_post;/* [4] */
    float   *s_hc_ffn_comb;/* [16] */
    float   *s_comp_v;     /* [512] */
    float   *s_comp_s;     /* [512] */
    float   *s_comp_ik;    /* [128] */
    float   *s_engram_rows;/* [24 * 256] */
    float   *s_engram_kv;  /* [25600] */
    float   *s_logits;     /* [129280] */

    // Phase 2B Batched B=1..5 GPU scratch buffers (shared by batched prefill, target verify, & DSpark!)
    float   *s_inpL_b;       /* [5, 4, 5120] */
    float   *s_inpL_next_b;  /* [5, 4, 5120] */
    float   *s_cur_b;        /* [5, 5120] */
    float   *s_norm_b;       /* [5, 5120] */
    float   *s_qr_b;         /* [5, 1280] */
    float   *s_q_b;          /* [5, 64, 512] */
    float   *s_kv_b;         /* [5, 512] */
    float   *s_attn_out_b;   /* [5, 64, 512] */
    float   *s_oa_b;         /* [5, 8192] */
    float   *s_ob_b;         /* [5, 5120] */
    float   *s_router_b;     /* [5, 384] */
    float   *s_gate_b;       /* [5, 2304] */
    float   *s_up_b;         /* [5, 2304] */
    float   *s_mid_b;        /* [5, 2304] */
    float   *s_ffn_out_b;    /* [5, 5120] */
    float   *s_hc_pre_prev_b;/* [5, 4] */
    float   *s_hc_attn_pre_b;/* [5, 4] */
    float   *s_hc_attn_post_b;/* [5, 4] */
    float   *s_hc_attn_comb_b;/* [5, 16] */
    float   *s_hc_ffn_pre_b; /* [5, 4] */
    float   *s_hc_ffn_post_b;/* [5, 4] */
    float   *s_hc_ffn_comb_b;/* [5, 16] */
    float   *s_logits_b;     /* [5, 129280] */
    int32_t *s_argmax_out;   /* [8] fine_pool GPU-written argmax token IDs */
    bool     no_hot_cache;
    uint32_t hot_freq[DS41_MAX_LAYERS][DS41_MAX_EXPERTS];
    // Lazily allocated B=512 layer-major chunked prefill scratch (Wave 8)
    bool     pf_ready;
    uint32_t ced_replay; /* CED bounded decoder replay window (default 140, 0 = full 40L exact) */
    float   *p_inpL, *p_inpL_next, *p_norm, *p_qr, *p_q, *p_kv, *p_attn_out, *p_oa, *p_ob, *p_ob_alt;
    float   *p_router, *p_ffn_out, *p_hc_mixes;
    float   *p_hc_pre_prev, *p_hc_attn_pre, *p_hc_attn_post, *p_hc_attn_comb;
    float   *p_hc_ffn_pre, *p_hc_ffn_post, *p_hc_ffn_comb;
    float   *p_engram_rows, *p_engram_kv, *p_feat15360, *p_comp_v, *p_comp_s;
    float   *p_comp_blend, *p_comp_ik, *p_iq, *p_iw;
    int32_t *p_topk_arr;
    float   *p_idx_scores;
    size_t   p_idx_scores_cap;
    float   *p_gate_sh, *p_up_sh, *p_mid_sh;
    float   *p_exp_gate, *p_exp_up, *p_exp_mid, *p_exp_out, *p_exp_w;
    uint16_t *p_norm_f16, *p_mid_f16, *p_x_f16, *p_exp_mid_f16;
    int8_t   *p_norm_i8, *p_x_i8;
    float    *p_norm_sc, *p_x_sc;
    uint16_t *p_norm_sum_f16, *p_x_sum_f16;
    void    *p_moe_descs;
    uint32_t *p_tok_idx;
    ds41_moe_ptrs_t *p_moe_ptrs;
    uint8_t *p_engram_raw;
    float   *p_logits_ver;  /* [DS41_COPY_MAX, local_vocab] for B=8..24 copy-spec PLU verify */
    int32_t *p_argmax_out;  /* [DS41_COPY_MAX] UMA GPU-written argmax IDs */
    float   *rb_pf_comp_v[DS41_MAX_LAYERS]; /* [DS41_COPY_MAX, d_head] on ratio>1 kv_src layers */
    float   *rb_pf_comp_s[DS41_MAX_LAYERS]; /* [DS41_COPY_MAX, d_head] on ratio>1 kv_src layers */
    uint32_t rb_pf_base_len[DS41_MAX_LAYERS];
    uint8_t  rb_pf_base_pend[DS41_MAX_LAYERS];
    float   *s_engram_rows_b;/* [5, 24*256] */
    float   *s_engram_kv_b;  /* [5, 5*5120] */
    float   *s_feat15360_b;  /* [5, 15360] target features for DSpark layers [37,38,39] */
    float   *s_const_quarter;/* [4] = {0.25, 0.25, 0.25, 0.25} */
    float   *s_comp_v_b;     /* [5, 512] */
    float   *s_comp_s_b;     /* [5, 512] */

    // Exact KV rollback snapshots for lossless B=5 speculative verify
    float   *rb_kv_raw[DS41_MAX_LAYERS];          /* [5, 512] pre-verify SWA slots */
    uint32_t rb_comp_len[DS41_MAX_LAYERS][DS41_BATCH_MAX];
    bool     rb_comp_has_pend[DS41_MAX_LAYERS][DS41_BATCH_MAX];
    uint32_t rb_comp_pend_pos[DS41_MAX_LAYERS][DS41_BATCH_MAX];
    float   *rb_comp_pend_kv[DS41_MAX_LAYERS];    /* [5, 512] on kv_src layers only */
    float   *rb_comp_pend_sc[DS41_MAX_LAYERS];    /* [5, 512] on kv_src layers only */
    uint32_t rb_tree_b_base[DS41_MAX_LAYERS];     /* kv_comp_len after slot 0 for Branch B commit */
    uint32_t rb_tree_b_cnt[DS41_MAX_LAYERS][2];   /* Branch B emitted comp rows at slot 3 & 4 */

    // Tree drafting + Lossless stochastic sampling state
    bool               use_tree;
    ds41_sampler_cfg_t sampler;
    uint64_t           rng_state;
    float             *s_prob_p;     /* [n_vocab] lazily allocated CPU buffer for stochastic sampling */
    float             *s_prob_q[DS41_BATCH_MAX - 1]; /* [6][n_vocab] draft distributions for Leviathan rejection sampling */

    // Optional native GPU DSpark drafter
    ds41_dspark_t *dspark;

    // Optional Dual-Strix-Halo TP=2 state
    braid_tp_t *tp;
    uint32_t     tp_size;
    uint32_t     tp_rank;
    bool         dspark_tp_sharded;
    uint32_t     local_n_head;
    uint32_t     local_o_groups;
    uint32_t     local_sh_dff;
    uint32_t     local_sh_off;
    uint32_t     local_vocab;

    // Double-buffered GPU-visible staging buffer for Tier-2 cold NVMe experts (64 MiB)
    uint8_t *nvme_stage;
    size_t   nvme_stage_cap;
    bool     nvme_stage_reg[DS41_MAX_SHARDS];
    braid_uring_t  *engram_uring[DS41_ENGRAM_MAX]; /* split per-Engram-layer buffered rings (L1 & L14!) */
    ds41_eng_slot_t *eng_cache;                     /* 38 MiB direct-mapped RAM cache of hot 144B Engram rows */
    ds41_eng_pend_t  eng_pend[DS41_ENGRAM_MAX][32 * DS41_ENGRAM_HEADS];
    uint32_t         eng_pend_cnt[DS41_ENGRAM_MAX];
    pthread_t        eng_bg_thr;
    bool             eng_bg_active;
    uint8_t *engram_raw_buf; /* 48 * 144 B = 6912 B for async io_uring Engram prefetch */
    bool     use_odirect;
    char     hot_cache_path[512];
    char     hot_pack_path[512];
    uint64_t model_hash;

    // Telemetry
    uint64_t total_experts_resident;
    uint64_t total_experts_nvme;
    uint64_t prof_attn_ns, prof_moe_ns, prof_prom_ns, prof_lm_ns, prof_prom_cnt;
    ds41_stats_t stats;
};

// ---------- Lightweight GGUF Multi-Shard Header Reader ----------
static inline uint64_t rd_u64(FILE *f) { uint64_t v = 0; (void)fread(&v, 8, 1, f); return v; }
static inline uint32_t rd_u32(FILE *f) { uint32_t v = 0; (void)fread(&v, 4, 1, f); return v; }
static inline float    rd_f32(FILE *f) { float    v = 0; (void)fread(&v, 4, 1, f); return v; }

static void rd_str(FILE *f, char *buf, size_t cap) {
    uint64_t n = rd_u64(f);
    size_t keep = (n < cap - 1) ? (size_t)n : (cap - 1);
    if (keep > 0) (void)fread(buf, 1, keep, f);
    buf[keep] = '\0';
    if (n > keep) fseeko(f, (off_t)(n - keep), SEEK_CUR);
}

static size_t gguf_scalar_sz(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static void skip_gguf_val(FILE *f, uint32_t vt) {
    if (vt == 8) {
        uint64_t n = rd_u64(f);
        fseeko(f, (off_t)n, SEEK_CUR);
    } else if (vt == 9) {
        uint32_t et = rd_u32(f);
        uint64_t cnt = rd_u64(f);
        size_t esz = gguf_scalar_sz(et);
        if (esz > 0) fseeko(f, (off_t)(cnt * esz), SEEK_CUR);
        else for (uint64_t i = 0; i < cnt; i++) skip_gguf_val(f, et);
    } else {
        size_t sz = gguf_scalar_sz(vt);
        if (sz > 0) fseeko(f, (off_t)sz, SEEK_CUR);
    }
}

static int parse_shard_gguf(ds41_engine_t *e, uint32_t sidx, bool read_meta,
                            ds41_tloc_t **io_locs, uint32_t *io_cnt, uint32_t *io_cap) {
    const char *path = e->shards[sidx].path;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(f); return -1; }
    (void)rd_u32(f); // ver
    uint64_t nt  = rd_u64(f);
    uint64_t nkv = rd_u64(f);

    char key[160];
    for (uint64_t i = 0; i < nkv; i++) {
        rd_str(f, key, sizeof(key));
        uint32_t vt = rd_u32(f);
        if (!read_meta) { skip_gguf_val(f, vt); continue; }

        if (strcmp(key, "deepseek41.block_count") == 0) e->n_layers = rd_u32(f);
        else if (strcmp(key, "deepseek41.embedding_length") == 0) e->n_embd = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.head_count") == 0) e->n_head = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.key_length") == 0) e->d_head = rd_u32(f);
        else if (strcmp(key, "deepseek41.rope.dimension_count") == 0) e->d_rope = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.q_lora_rank") == 0) e->q_lora = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.output_group_count") == 0) e->o_groups = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.output_lora_rank") == 0) e->o_lora = rd_u32(f);
        else if (strcmp(key, "deepseek41.expert_count") == 0) e->n_experts = rd_u32(f);
        else if (strcmp(key, "deepseek41.expert_used_count") == 0) e->n_active = rd_u32(f);
        else if (strcmp(key, "deepseek41.expert_feed_forward_length") == 0) e->d_ff = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.sliding_window") == 0) e->swa = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.indexer.head_count") == 0) e->idx_heads = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.indexer.key_length") == 0) e->idx_dim = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.indexer.top_k") == 0) e->idx_topk = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.layer_norm_rms_epsilon") == 0) e->norm_eps = rd_f32(f);
        else if (strcmp(key, "deepseek41.hyper_connection.epsilon") == 0) e->hc_eps = rd_f32(f);
        else if (strcmp(key, "deepseek41.hyper_connection.sinkhorn_iterations") == 0) e->hc_sinkhorn = rd_u32(f);
        else if (strcmp(key, "deepseek41.expert_weights_scale") == 0) e->exp_w_scale = rd_f32(f);
        else if (strcmp(key, "deepseek41.rope.freq_base") == 0) e->rope_freq_base = rd_f32(f);
        else if (strcmp(key, "deepseek41.attention.compress_rope_freq_base") == 0) e->comp_rope_freq_base = rd_f32(f);
        else if (strcmp(key, "deepseek41.rope.scaling.factor") == 0) e->yarn_factor = rd_f32(f);
        else if (strcmp(key, "deepseek41.rope.scaling.original_context_length") == 0) e->yarn_orig_ctx = rd_u32(f);
        else if (strcmp(key, "deepseek41.rope.scaling.yarn_beta_fast") == 0) e->yarn_beta_fast = rd_f32(f);
        else if (strcmp(key, "deepseek41.rope.scaling.yarn_beta_slow") == 0) e->yarn_beta_slow = rd_f32(f);
        else if (strcmp(key, "deepseek41.ple.ngram_size") == 0) e->ple_ngram_size = rd_u32(f);
        else if (strcmp(key, "deepseek41.ple.heads_per_ngram") == 0) e->ple_heads_per_ngram = rd_u32(f);
        else if (strcmp(key, "deepseek41.embedding_length_per_layer_input") == 0) e->ple_head_dim = rd_u32(f);
        else if (strcmp(key, "deepseek41.engram.pad_token_id") == 0) e->engram_pad_id = rd_u32(f);
        else if (strcmp(key, "deepseek41.attention.compress_ratios") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                int32_t v = (int32_t)rd_u32(f);
                if (j < DS41_MAX_LAYERS) e->compress_ratios[j] = v;
            }
        } else if (strcmp(key, "deepseek41.attention.kv_source_layers") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                uint32_t l = rd_u32(f);
                if (l < DS41_MAX_LAYERS) e->kv_src[l] = (int32_t)l;
            }
        } else if (strcmp(key, "deepseek41.attention.indexer.source_layers") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                uint32_t l = rd_u32(f);
                if (l < DS41_MAX_LAYERS) e->topk_src[l] = (int32_t)l;
            }
        } else if (strcmp(key, "deepseek41.swiglu_clamp_exp") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                float v = rd_f32(f);
                if (j < DS41_MAX_LAYERS) e->swiglu_clamp_exp[j] = v;
            }
        } else if (strcmp(key, "deepseek41.swiglu_clamp_shexp") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                float v = rd_f32(f);
                if (j < DS41_MAX_LAYERS) e->swiglu_clamp_shexp[j] = v;
            }
        } else if (strcmp(key, "deepseek41.ple.layers") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            e->n_engram_layers = (cnt < DS41_ENGRAM_MAX) ? (uint32_t)cnt : DS41_ENGRAM_MAX;
            for (uint64_t j = 0; j < cnt; j++) {
                int32_t l = (int32_t)rd_u32(f);
                if (j < DS41_ENGRAM_MAX) e->engram_layers[j] = l;
            }
        } else if (strcmp(key, "deepseek41.ple.layer_multipliers") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t v = rd_u64(f);
                if (j < 16) e->ple_multipliers[j] = v;
            }
        } else if (strcmp(key, "deepseek41.ple.head_offsets") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t v = rd_u64(f);
                if (j < 64) e->ple_head_offsets[j] = v;
            }
        } else if (strcmp(key, "deepseek41.ple.head_vocab_sizes") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t v = rd_u64(f);
                if (j < 64) e->ple_head_vocab_sizes[j] = v;
            }
        } else if (strcmp(key, "deepseek41.engram.token_map") == 0 && vt == 9) {
            uint32_t et = rd_u32(f); uint64_t cnt = rd_u64(f); (void)et;
            e->n_vocab = (uint32_t)cnt;
            e->engram_token_map = malloc(cnt * sizeof(int32_t));
            if (e->engram_token_map) (void)fread(e->engram_token_map, 4, cnt, f);
            else fseeko(f, (off_t)(cnt * 4), SEEK_CUR);
        } else {
            skip_gguf_val(f, vt);
        }
    }

    uint32_t start_idx = *io_cnt;
    for (uint64_t t = 0; t < nt; t++) {
        if (*io_cnt >= *io_cap) {
            *io_cap = (*io_cap == 0) ? 1280 : (*io_cap * 2);
            *io_locs = realloc(*io_locs, *io_cap * sizeof(ds41_tloc_t));
        }
        ds41_tloc_t *loc = &(*io_locs)[(*io_cnt)++];
        memset(loc, 0, sizeof(*loc));
        rd_str(f, loc->name, sizeof(loc->name));
        loc->shard_idx = sidx;
        loc->n_dims = rd_u32(f);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < loc->n_dims; d++) {
            uint64_t dim = rd_u64(f);
            if (d < 4) loc->dims[d] = dim;
            numel *= dim;
        }
        loc->ggml_type  = rd_u32(f);
        loc->abs_offset = rd_u64(f); // relative until data_offset added below
        size_t be = ggml_type_blk_elems(loc->ggml_type);
        size_t bb = ggml_type_blk_bytes(loc->ggml_type);
        loc->nbytes = ((numel + be - 1) / be) * bb;
    }

    off_t cur = ftello(f);
    uint64_t data_off = jkob_align_up((uint64_t)cur, 32);
    e->shards[sidx].data_offset = data_off;
    for (uint32_t i = start_idx; i < *io_cnt; i++) {
        (*io_locs)[i].abs_offset += data_off;
    }
    fclose(f);
    return 0;
}

static int pread_full(int fd, void *buf, size_t nbytes, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        size_t chunk = (nbytes - done > (1ULL << 29)) ? (1ULL << 29) : (nbytes - done);
        ssize_t r = pread(fd, dst + done, chunk, (off_t)(offset + done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

// Bump allocator over Tier 0 (VRAM) or chunked Tier 1 (KFD/GTT UMA)
typedef struct {
    uint8_t *cur_base;
    size_t   cur_used;
    size_t   cur_cap;
    size_t   total_alloc;
    size_t   budget;
    size_t   reserve_kib; /* stop growing once free RAM would drop below this (0 = off) */
    bool     is_tier1;
    ds41_engine_t *eng;
} bump_pool_t;

static void *bump_alloc(bump_pool_t *bp, size_t nbytes, size_t align) {
    if (align < 256) align = 256;
    size_t aligned_used = (size_t)jkob_align_up(bp->cur_used, align);
    if (!bp->cur_base || aligned_used + nbytes > bp->cur_cap) {
        if (bp->total_alloc + nbytes > bp->budget) return NULL;
        size_t chunk = bp->is_tier1 ? DS41_CHUNK_BYTES : (1ULL << 30);
        if (chunk < nbytes) chunk = (size_t)jkob_align_up(nbytes, 4096);
        if (bp->total_alloc + chunk > bp->budget) {
            chunk = (size_t)jkob_align_up(bp->budget - bp->total_alloc, 4096);
            if (chunk < nbytes) return NULL;
        }
        if (bp->reserve_kib > 0) {
            // GTT pages are committed on allocation, so MemAvailable here includes every earlier chunk
            // and whatever other processes took since startup.
            size_t avail = braid_mem_avail_kib();
            if (!braid_mem_can_grow(avail, chunk >> 10, bp->reserve_kib)) {
                printf("  [RAM-Safe] Tier-1 stopped at %.1f of %.1f GiB (%.1f GiB RAM left); the rest streams from NVMe\n",
                       (double)bp->total_alloc / (double)(1ULL << 30), (double)bp->budget / (double)(1ULL << 30),
                       (double)avail / (double)(1ULL << 20));
                bp->budget = bp->total_alloc;
                return NULL;
            }
        }
        void *mem = bp->is_tier1 ? braid_hsa_alloc_tier1_coarse(chunk) : braid_hsa_alloc_tier0(chunk);
        if (!mem) return NULL;
        if (bp->is_tier1) {
            bp->eng->t1_arena_bytes[bp->eng->n_t1_arenas] = chunk;
            bp->eng->t1_arenas[bp->eng->n_t1_arenas++]    = mem;
        }
        else              bp->eng->t0_arenas[bp->eng->n_t0_arenas++] = mem;
        bp->cur_base = (uint8_t *)mem;
        bp->cur_used = 0;
        bp->cur_cap  = chunk;
        bp->total_alloc += chunk;
        aligned_used = 0;
    }
    void *p = bp->cur_base + aligned_used;
    bp->cur_used = aligned_used + nbytes;
    return p;
}

static ds41_gpu_tensor_t *match_layer_tensor(ds41_engine_t *e, const char *name, int *out_layer) {
    if (strcmp(name, "token_embd.weight") == 0)  { *out_layer = -1; return &e->tok_embd; }
    if (strcmp(name, "output_norm.weight") == 0) { *out_layer = -1; return &e->output_norm; }
    if (strcmp(name, "output.weight") == 0)      { *out_layer = -1; return &e->output; }
    if (strncmp(name, "blk.", 4) != 0) return NULL;
    const char *dot = strchr(name + 4, '.');
    if (!dot) return NULL;
    int il = atoi(name + 4);
    if (il < 0 || il >= (int)e->n_layers) return NULL;
    *out_layer = il;
    const char *sub = dot + 1;
    ds41_layer_t *L = &e->layers[il];
    if (strcmp(sub, "attn_norm.weight") == 0)           return &L->attn_norm;
    if (strcmp(sub, "attn_sinks.weight") == 0)          return &L->attn_sinks;
    if (strcmp(sub, "attn_q_a.weight") == 0)            return &L->wq_a;
    if (strcmp(sub, "attn_q_a_norm.weight") == 0)       return &L->attn_q_a_norm;
    if (strcmp(sub, "attn_q_b.weight") == 0)            return &L->wq_b;
    if (strcmp(sub, "attn_kv.weight") == 0)             return &L->wkv;
    if (strcmp(sub, "attn_kv_a_norm.weight") == 0)      return &L->attn_kv_norm;
    if (strcmp(sub, "attn_output_a.weight") == 0)       return &L->wo_a;
    if (strcmp(sub, "attn_output_b.weight") == 0)       return &L->wo_b;
    if (strcmp(sub, "hc_attn_fn.weight") == 0)          return &L->hc_attn_fn;
    if (strcmp(sub, "hc_attn_base.weight") == 0)        return &L->hc_attn_base;
    if (strcmp(sub, "hc_attn_scale.weight") == 0)       return &L->hc_attn_scale;
    if (strcmp(sub, "hc_ffn_fn.weight") == 0)           return &L->hc_ffn_fn;
    if (strcmp(sub, "hc_ffn_base.weight") == 0)         return &L->hc_ffn_base;
    if (strcmp(sub, "hc_ffn_scale.weight") == 0)        return &L->hc_ffn_scale;
    if (strcmp(sub, "attn_compressor_kv.weight") == 0)  return &L->attn_comp_wkv;
    if (strcmp(sub, "attn_compressor_norm.weight") == 0)return &L->attn_comp_norm;
    if (strcmp(sub, "attn_compressor_gate.weight") == 0)return &L->attn_comp_wgate;
    if (strcmp(sub, "indexer.attn_k.weight") == 0)      return &L->indexer_attn_k;
    if (strcmp(sub, "indexer.k_norm.weight") == 0)      return &L->indexer_k_norm;
    if (strcmp(sub, "indexer.attn_q_b.weight") == 0)    return &L->indexer_attn_q_b;
    if (strcmp(sub, "indexer.proj.weight") == 0)        return &L->indexer_proj;
    if (strcmp(sub, "engram_kv.weight") == 0)           return &L->engram_kv;
    if (strcmp(sub, "engram_gate.weight") == 0)         return &L->engram_gate;
    if (strcmp(sub, "ffn_gate_inp.weight") == 0)        return &L->ffn_gate_inp;
    if (strcmp(sub, "exp_probs_b.bias") == 0)           return &L->exp_probs_b;
    if (strcmp(sub, "ffn_norm.weight") == 0)            return &L->ffn_norm;
    if (strcmp(sub, "ffn_gate_shexp.weight") == 0)      return &L->ffn_gate_shexp;
    if (strcmp(sub, "ffn_up_shexp.weight") == 0)        return &L->ffn_up_shexp;
    if (strcmp(sub, "ffn_down_shexp.weight") == 0)      return &L->ffn_down_shexp;
    return NULL;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static void *load_hsaco_file(const char *path, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        char cand[1024];
        char exe[768];
        ssize_t elen = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (elen > 0) {
            exe[elen] = '\0';
            char *sl = strrchr(exe, '/');
            if (sl) {
                *sl = '\0';
                snprintf(cand, sizeof(cand), "%s/ds41_kernels.hsaco", exe);
                f = fopen(cand, "rb");
                if (!f) {
                    snprintf(cand, sizeof(cand), "%s/../share/jaikooo/ds41_kernels.hsaco", exe);
                    f = fopen(cand, "rb");
                }
            }
        }
        if (!f) {
            const char *home = getenv("HOME");
            if (home && home[0]) {
                snprintf(cand, sizeof(cand), "%s/.local/share/jaikooo/ds41_kernels.hsaco", home);
                f = fopen(cand, "rb");
            }
        }
        if (!f) f = fopen("/usr/local/share/jaikooo/ds41_kernels.hsaco", "rb");
        if (!f) return NULL;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    void *p = malloc((size_t)n);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); fclose(f); return NULL; }
    fclose(f);
    *sz = (size_t)n;
    return p;
}

static size_t query_mem_avail_gib(void) {
    size_t kib = braid_mem_avail_kib();
    return kib ? kib >> 20 : 32U;
}

static void *ds41_alloc_cached(ds41_engine_t *e, size_t bytes) {
    void *p = braid_hsa_alloc_tier1_coarse(bytes);
    return p ? p : jko_gpu_alloc_uma(e->gpu, bytes);
}

static bool kernel_has_iommu_pt(void) {
    FILE *f = fopen("/proc/cmdline", "r");
    if (!f) return false;
    char buf[2048];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    buf[n] = '\0';
    fclose(f);
    return strstr(buf, "iommu=pt") != NULL;
}

#define DS41_HOTPACK_MAGIC 0x504B4834U /* "4HKP" */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_entries;
    uint32_t pad;
    uint64_t model_hash;
    uint64_t data_offset;
    uint64_t total_bytes;
} ds41_hotpack_hdr_t;

typedef struct {
    uint16_t layer;
    uint16_t eid;
    uint8_t  gate_qt, up_qt, down_qt, pad;
    uint32_t gate_sz, up_sz, down_sz;
    uint64_t pack_off;
} ds41_hotpack_ent_t;

typedef struct {
    ds41_expert_loc_t *el;
    uint64_t           pack_off;
    size_t             trip;
} pack_load_job_t;

typedef struct {
    int              fd;
    pack_load_job_t *jobs;
    uint32_t         n_jobs;
    uint32_t         cursor;
} pack_load_ctx_t;

static void *pack_load_worker(void *arg) {
    pack_load_ctx_t *ctx = (pack_load_ctx_t *)arg;
    for (;;) {
        uint32_t idx = __atomic_fetch_add(&ctx->cursor, 1U, __ATOMIC_RELAXED);
        if (idx >= ctx->n_jobs) break;
        pack_load_job_t *j = &ctx->jobs[idx];
        (void)pread_full(ctx->fd, j->el->gate_gpu, j->trip, j->pack_off);
    }
    return NULL;
}

static int cmp_load_job(const void *a, const void *b) {
    const ds41_expert_loc_t *ea = *(const ds41_expert_loc_t *const *)a;
    const ds41_expert_loc_t *eb = *(const ds41_expert_loc_t *const *)b;
    if (ea->gate_shard != eb->gate_shard) return (int)ea->gate_shard - (int)eb->gate_shard;
    return (ea->gate_off < eb->gate_off) ? -1 : ((ea->gate_off > eb->gate_off) ? 1 : 0);
}

typedef struct {
    ds41_engine_t       *e;
    ds41_expert_loc_t  **jobs;
    uint32_t             n_jobs;
    uint32_t             cursor;
} exp_load_ctx_t;

static void *exp_load_worker(void *arg) {
    exp_load_ctx_t *ctx = (exp_load_ctx_t *)arg;
    ds41_engine_t *e = ctx->e;
    for (;;) {
        uint32_t idx = __atomic_fetch_add(&ctx->cursor, 1U, __ATOMIC_RELAXED);
        if (idx >= ctx->n_jobs) break;
        ds41_expert_loc_t *el = ctx->jobs[idx];
        pread_full(e->shards[el->gate_shard].fd, el->gate_gpu, el->gate_sz, el->gate_off);
        pread_full(e->shards[el->up_shard].fd,   el->up_gpu,   el->up_sz,   el->up_off);
        pread_full(e->shards[el->down_shard].fd, el->down_gpu, el->down_sz, el->down_off);
        posix_fadvise(e->shards[el->gate_shard].fd, (off_t)(el->gate_off & ~4095ULL), (off_t)(el->gate_sz + 8192ULL), POSIX_FADV_DONTNEED);
        posix_fadvise(e->shards[el->up_shard].fd,   (off_t)(el->up_off   & ~4095ULL), (off_t)(el->up_sz   + 8192ULL), POSIX_FADV_DONTNEED);
        posix_fadvise(e->shards[el->down_shard].fd, (off_t)(el->down_off & ~4095ULL), (off_t)(el->down_sz + 8192ULL), POSIX_FADV_DONTNEED);
    }
    return NULL;
}

// ---------- Custom gfx1151 Q4_A64 (JKO_D4, 144 B/256 = 4.50 bpw) Parallel Load-Time Repacker ----------
static inline uint16_t ds41_f32_to_fp16(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000U;
    int e = (int)((f >> 23) & 0xFF) - 127 + 15;
    uint32_t m = (f >> 13) & 0x3FFU;
    uint32_t r = (f >> 12) & 1U; // round-to-nearest
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFU); // clamp to finite max
    uint32_t res = ((uint32_t)e << 10) | m;
    if (r) res++;
    if ((res >> 10) >= 31U) res = 0x7BFFU;
    return (uint16_t)(s | res);
}

static void dequant_q5k_row(const uint8_t *src, float *dst, uint32_t n);

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    size_t         n_blocks;
    size_t         cursor;
} d4_repack_ctx_t;

static void *d4_repack_worker(void *arg) {
    d4_repack_ctx_t *ctx = (d4_repack_ctx_t *)arg;
    float w[256];
    for (;;) {
        size_t b0 = __atomic_fetch_add(&ctx->cursor, 128ULL, __ATOMIC_RELAXED);
        if (b0 >= ctx->n_blocks) break;
        size_t b1 = (b0 + 128ULL < ctx->n_blocks) ? (b0 + 128ULL) : ctx->n_blocks;
        for (size_t bi = b0; bi < b1; bi++) {
            const uint8_t *sp = ctx->src + bi * 176ULL;
            uint8_t       *dp = ctx->dst + bi * 144ULL;
            dequant_q5k_row(sp, w, 256U);
            uint16_t dm[8];
            for (int g = 0; g < 4; g++) {
                const float *wg = w + g * 64;
                float wmin = wg[0], wmax = wg[0];
                for (int i = 1; i < 64; i++) {
                    if (wg[i] < wmin) wmin = wg[i];
                    if (wg[i] > wmax) wmax = wg[i];
                }
                float span = wmax - wmin;
                float d = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
                dm[2 * g]     = ds41_f32_to_fp16(d);
                dm[2 * g + 1] = ds41_f32_to_fp16(wmin);
                float dh = ds41_fp16_to_f32(dm[2 * g]);
                float mh = ds41_fp16_to_f32(dm[2 * g + 1]);
                float id = (dh > 1e-12f) ? (1.0f / dh) : 0.0f;
                uint8_t *qs = dp + 16 + g * 32;
                for (int i = 0; i < 32; i++) {
                    int q0 = (int)lrintf((wg[i]      - mh) * id);
                    int q1 = (int)lrintf((wg[i + 32] - mh) * id);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    qs[i] = (uint8_t)(q0 | (q1 << 4));
                }
            }
            memcpy(dp, dm, 16);
        }
    }
    return NULL;
}

static void repack_q5k_to_d4_mt(const uint8_t *src, uint8_t *dst, size_t n_blocks) {
    d4_repack_ctx_t ctx = { .src = src, .dst = dst, .n_blocks = n_blocks, .cursor = 0 };
    int n_thr = (n_blocks >= 4096ULL) ? 16 : 4;
    pthread_t th[16];
    for (int i = 0; i < n_thr; i++) pthread_create(&th[i], NULL, d4_repack_worker, &ctx);
    for (int i = 0; i < n_thr; i++) pthread_join(th[i], NULL);
}

ds41_engine_t *ds41_load(const char *gguf_shard0_or_dir, const ds41_config_t *cfg_in) {
    ds41_config_t cfg = {
        .vram_expert_gib = 18,
        .uma_expert_gib  = 0,   // 0 = auto RAM-safe!
        .force_uma       = false,
        .max_ctx         = 8192,
        .use_engram      = true,
        .use_odirect     = true,
        .hsaco_path      = "build/ds41_kernels.hsaco",
        .draft_path      = NULL,
        .ced_replay      = -1,
    };
    if (cfg_in) {
        if (cfg_in->vram_expert_gib > 0) cfg.vram_expert_gib = cfg_in->vram_expert_gib;
        cfg.uma_expert_gib = cfg_in->uma_expert_gib;
        cfg.force_uma      = cfg_in->force_uma;
        if (cfg_in->max_ctx > 0)         cfg.max_ctx         = cfg_in->max_ctx;
        cfg.use_engram  = cfg_in->use_engram;
        cfg.use_odirect = cfg_in->use_odirect;
        if (cfg_in->hsaco_path) cfg.hsaco_path = cfg_in->hsaco_path;
        if (cfg_in->draft_path) cfg.draft_path = cfg_in->draft_path;
        if (cfg_in->draft_k_max > 0) cfg.draft_k_max = cfg_in->draft_k_max;
        cfg.draft_thresh = cfg_in->draft_thresh;
        cfg.use_tree     = cfg_in->use_tree;
        cfg.no_hot_cache = cfg_in->no_hot_cache;
        cfg.dense_q4     = cfg_in->dense_q4;
        cfg.ced_replay   = cfg_in->ced_replay;
        cfg.sampler      = cfg_in->sampler;
        cfg.tp_size      = cfg_in->tp_size;
        cfg.tp_rank      = cfg_in->tp_rank;
        cfg.tp_peer      = cfg_in->tp_peer;
        cfg.tp_bf16      = cfg_in->tp_bf16;
        cfg.tp_int8      = cfg_in->tp_int8;
    }
    if (cfg.tp_size != 2U) { cfg.tp_size = 1U; cfg.tp_rank = 0U; }

    size_t avail_gib = query_mem_avail_gib();
    // On Strix Halo APU (Linux 7.x + ROCm), GPU coarse pool is unified GTT-backed (>40 GiB) and consumes OS MemAvailable!
    braid_hsa_pools_t hpools = {0};
    bool unified_gtt_t0 = (braid_hsa_probe_pools(&hpools) == 0 && hpools.gpu_coarse_bytes > (40ULL << 30));
    bool want_max_uma   = (cfg.uma_expert_gib == SIZE_MAX);
    size_t spine_gib    = (cfg.tp_size == 1U) ? 6U : 4U; // 5.5 GiB dense spine on 1-PC, 3.76 GiB on TP=2
    size_t t0_os_gib    = unified_gtt_t0 ? (cfg.vram_expert_gib + spine_gib) : 0;
    size_t draft_gib    = 0;
    if (cfg.draft_path && cfg.draft_path[0]) {
        struct stat dst;
        if (stat(cfg.draft_path, &dst) == 0 && dst.st_size > 0) {
            size_t fg = ((size_t)dst.st_size + (1ULL << 30) - 1ULL) >> 30;
            draft_gib = (cfg.tp_size == 2U) ? ((fg + 1U) / 2U) : fg;
            if (draft_gib < 3U) draft_gib = 3U;
        } else {
            draft_gib = (cfg.tp_size == 2U) ? 4U : 8U;
        }
    }
    bool has_pt = kernel_has_iommu_pt();
    // Only an explicit --uma-gib max may squeeze the OS; auto must stay safe beside other apps and servers.
    size_t os_headroom = (want_max_uma && (has_pt || cfg.force_uma)) ? BRAID_HEADROOM_MAX_GIB : BRAID_HEADROOM_AUTO_GIB;
    size_t reserve_gib = (os_headroom + draft_gib) + t0_os_gib;
    size_t safe_cap    = (avail_gib > reserve_gib + 2U) ? (avail_gib - reserve_gib) : 2U;
    size_t iommu_cap   = cfg.draft_path ? 20U : 28U; // keep total Tier-1 GTT <= 28 GiB until reboot into iommu=pt!
    if (!has_pt && !cfg.force_uma && safe_cap > iommu_cap) safe_cap = iommu_cap;
    if (cfg.uma_expert_gib == 0 || want_max_uma) {
        cfg.uma_expert_gib = safe_cap;
        printf("  [%s] Auto-sized Tier-1 GTT UMA to %zu GiB (%zu GiB OS RAM avail, T0=%zu GiB, os_headroom=%zu GiB%s)\n",
               want_max_uma ? "128GB-Max" : "RAM-Safe",
               cfg.uma_expert_gib, avail_gib, cfg.vram_expert_gib, os_headroom,
               has_pt ? ", iommu=pt active" : "; capped <=28 GiB until reboot into iommu=pt");
    } else if (!cfg.force_uma && cfg.uma_expert_gib > safe_cap) {
        printf("  [RAM-Safe] Clamped Tier-1 GTT UMA %zu -> %zu GiB (%zu GiB OS RAM avail, T0=%zu GiB%s; --force-uma overrides)\n",
               cfg.uma_expert_gib, safe_cap, avail_gib, cfg.vram_expert_gib,
               has_pt ? ", iommu=pt active" : ", iommu=pt pending reboot");
        cfg.uma_expert_gib = safe_cap;
    }

    ds41_engine_t *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->max_ctx      = cfg.max_ctx;
    e->mem_headroom_kib = cfg.force_uma ? 0U : BRAID_GIB_KIB(os_headroom);
    e->use_odirect  = cfg.use_odirect;
    e->use_tree     = cfg.use_tree;
    e->no_hot_cache = cfg.no_hot_cache;
    e->ced_replay   = (cfg.ced_replay < 0) ? 140U : (uint32_t)cfg.ced_replay;
    e->sampler      = cfg.sampler;
    if (e->sampler.top_p <= 0.0f) e->sampler.top_p = 1.0f;
    e->rng_state    = (e->sampler.seed != 0ULL) ? e->sampler.seed : (jko_now_ns() ^ 0x9E3779B97F4A7C15ULL);
    if (e->rng_state == 0ULL) e->rng_state = 0x243F6A8885A308D3ULL;
    e->tp_size      = cfg.tp_size;
    e->tp_rank      = cfg.tp_rank;
    if (e->tp_size == 2U) {
        const char *spec = (cfg.tp_peer && cfg.tp_peer[0]) ? cfg.tp_peer
                         : (e->tp_rank == 0 ? "0.0.0.0:19400" : "127.0.0.1:19400");
        uint32_t wmode = cfg.tp_int8 ? TP_WIRE_Q8 : (cfg.tp_bf16 ? TP_WIRE_BF16 : TP_WIRE_FP32);
        e->tp = braid_tp_init(e->tp_rank, 2U, spec, wmode);
        if (!e->tp) { free(e); return NULL; }
        // Negotiate TP=2 sharded DSpark (enabled automatically when BOTH ranks pass --draft!)
        uint32_t my_draft = (cfg.draft_path && cfg.draft_path[0]) ? 1U : 0U;
        const char *sh_env = getenv("BRAID_DSPARK_SHARD");
        if (sh_env && atoi(sh_env) == 0) my_draft = 0U;
        uint32_t peer_draft = 0U;
        if (braid_tp_exchange_bytes(e->tp, &my_draft, &peer_draft, sizeof(uint32_t)) != 0) {
            braid_tp_close(e->tp); free(e); return NULL;
        }
        e->dspark_tp_sharded = (my_draft != 0U && peer_draft != 0U);
        if (e->dspark_tp_sharded) {
            fprintf(stderr, "  [TP=2 Rank %u] Sharded DSpark ENABLED (3L + 128-exp + LM head split 50/50)\n", e->tp_rank);
        }
    }
    for (int i = 0; i < DS41_MAX_LAYERS; i++) { e->kv_src[i] = -1; e->topk_src[i] = -1; }

    // 1. Discover shards in directory
    char dir_path[512];
    struct stat st;
    if (stat(gguf_shard0_or_dir, &st) != 0) {
        fprintf(stderr, "[jaikooo-braid/ds41] Cannot stat %s\n", gguf_shard0_or_dir);
        free(e);
        return NULL;
    }
    if (S_ISDIR(st.st_mode)) {
        snprintf(dir_path, sizeof(dir_path), "%s", gguf_shard0_or_dir);
    } else {
        snprintf(dir_path, sizeof(dir_path), "%s", gguf_shard0_or_dir);
        char *sl = strrchr(dir_path, '/');
        if (sl) *sl = '\0'; else strcpy(dir_path, ".");
    }

    DIR *d = opendir(dir_path);
    if (!d) { free(e); return NULL; }
    char *found[DS41_MAX_SHARDS];
    uint32_t nf = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && nf < DS41_MAX_SHARDS) {
        size_t len = strlen(ent->d_name);
        if (len < 6 || strcmp(ent->d_name + len - 5, ".gguf") != 0) continue;
        if (strcasestr(ent->d_name, "dspark") || strcasestr(ent->d_name, "mmproj")) continue;
        char full[512];
        snprintf(full, sizeof(full), "%s/%s", dir_path, ent->d_name);
        found[nf++] = strdup(full);
    }
    closedir(d);
    if (nf == 0) { free(e); return NULL; }
    qsort(found, nf, sizeof(char *), cmp_str_ptr);

    // Ensure shard 00001 is index 0
    for (uint32_t i = 0; i < nf; i++) {
        if (strstr(found[i], "-00001-of-") && i != 0) {
            char *tmp = found[0]; found[0] = found[i]; found[i] = tmp;
            break;
        }
    }

    ds41_tloc_t *locs = NULL;
    uint32_t n_locs = 0, cap_locs = 0;
    for (uint32_t i = 0; i < nf; i++) {
        snprintf(e->shards[i].path, sizeof(e->shards[i].path), "%s", found[i]);
        free(found[i]);
        e->shards[i].fd = open(e->shards[i].path, O_RDONLY | O_CLOEXEC);
        if (e->shards[i].fd < 0) { ds41_free(e); free(locs); return NULL; }
        struct stat ss;
        fstat(e->shards[i].fd, &ss);
        e->shards[i].file_size = (size_t)ss.st_size;
        bool is_engram = (strcasestr(e->shards[i].path, "engram") != NULL);
        e->shards[i].uring = braid_uring_open(e->shards[i].path, is_engram ? 1024U : 256U, is_engram ? false : cfg.use_odirect);
        if (parse_shard_gguf(e, i, i == 0, &locs, &n_locs, &cap_locs) != 0) {
            fprintf(stderr, "[jaikooo-braid/ds41] Failed to parse shard %s\n", e->shards[i].path);
            ds41_free(e); free(locs); return NULL;
        }
    }
    e->n_shards = nf;

    // Derive per-model hot-expert manifest filename so 1017 & 1214 keep isolated warm caches!
    {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            const char *mname = ds41_model_name(e);
            uint64_t h = 14695981039346656037ULL;
            for (const unsigned char *p = (const unsigned char *)mname; *p; p++) {
                h ^= (uint64_t)*p; h *= 1099511628211ULL;
            }
            e->model_hash = h;
            snprintf(e->hot_cache_path, sizeof(e->hot_cache_path),
                     "%s/.cache/jaikooo-braid/ds41_hot_%016llx.bin", home, (unsigned long long)h);
            snprintf(e->hot_pack_path, sizeof(e->hot_pack_path),
                     "%s/.cache/jaikooo-braid/ds41_hotpack_%016llx.bin", home, (unsigned long long)h);
        }
    }

    // Resolve kv_src & topk_src propagation across compressed layers (matches deepseek41.cpp!)
    int32_t last_kv = -1, last_idx = -1;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        if (e->kv_src[il] == (int32_t)il)   last_kv  = (int32_t)il;
        if (e->topk_src[il] == (int32_t)il) last_idx = (int32_t)il;
        if (e->compress_ratios[il] > 0) {
            e->kv_src[il]   = last_kv;
            e->topk_src[il] = last_idx;
        }
    }

    // Load exact BPE tokenizer from shard 0
    if (jko_gguf_open(e->shards[0].path, &e->gguf0) == 0) {
        e->tok = jko_tokenizer_load_gguf(&e->gguf0);
    }

    printf("========================================================================\n");
    printf("  jaikooo-braid — Loading %s (%u shards, %u tensors)\n",
           ds41_model_name(e), e->n_shards, n_locs);
    printf("  Topology: %uL x %u experts (%u active), D=%u, H=%u, d_head=%u, Engram=%uL\n",
           e->n_layers, e->n_experts, e->n_active, e->n_embd, e->n_head, e->d_head, e->n_engram_layers);
    printf("========================================================================\n");

    // 2. Init gfx1151 GPU & load 11 zero-spill DeepSeek-V4.1 kernels
    e->gpu = jko_gpu_init();
    size_t hsz = 0;
    void *hsaco = load_hsaco_file(cfg.hsaco_path, &hsz);
    if (!e->gpu || !hsaco || jko_gpu_load_hsaco(e->gpu, hsaco, hsz) != 0) {
        fprintf(stderr, "[jaikooo-braid/ds41] GPU init or %s load failed\n", cfg.hsaco_path);
        free(hsaco); free(locs); ds41_free(e); return NULL;
    }
    free(hsaco);

    jko_gpu_get_kernel(e->gpu, "ds41_gemv_iq1m_w32",     &e->k_iq1m);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_iq2xxs_w32",   &e->k_iq2xxs);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_iq2xs_w32",    &e->k_iq2xs);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_q5k_v2_w32",    &e->k_q5k);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_q8_0_w32",     &e->k_q8_0);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_bf16_w32",     &e->k_bf16);
    jko_gpu_get_kernel(e->gpu, "ds41_rmsnorm_w32",       &e->k_rms);
    jko_gpu_get_kernel(e->gpu, "ds41_swiglu_clamp_w32",  &e->k_swiglu);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_post_w32",       &e->k_hc_post);
    jko_gpu_get_kernel(e->gpu, "ds41_mla_attn_w32",      &e->k_mla);
    jko_gpu_get_kernel(e->gpu, "ds41_indexer_score_w32", &e->k_indexer);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_mixes_proj_w32", &e->k_hc_mix);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_sinkhorn_w32",   &e->k_hc_sk);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_pre_w32",        &e->k_hc_pre);
    jko_gpu_get_kernel(e->gpu, "ds41_rope_off_w32",      &e->k_rope);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_f32_w32",      &e->k_f32);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_mxfp4_w32",    &e->k_mxfp4);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_b5_v2_w32",   &e->k_q5k_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q8_0_b5_w32",     &e->k_q8_0_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_bf16_b5_w32",     &e->k_bf16_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_b5_v2_w32",  &e->k_iq1m_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b5_v2_w32",&e->k_iq2xxs_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b5_v2_w32", &e->k_iq2xs_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_mxfp4_b5_w32",    &e->k_mxfp4_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_copy_u32_w32",         &e->k_copy_u32);
    jko_gpu_get_kernel(e->gpu, "ds41_reduce_rows_w32",      &e->k_reduce_rows);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_q5k_grp_v2_w32",  &e->k_q5k_grp);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_b5_v2_w32",&e->k_q5k_grp_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q8_0_grp_b5_w32", &e->k_q8_0_grp_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_b3_v2_w32",   &e->k_q5k_b3);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_b3_v2_w32",&e->k_q5k_grp_b3);
    jko_gpu_get_kernel(e->gpu, "ds41_argmax_w32",           &e->k_argmax);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_pre_rmsnorm_w32",   &e->k_hc_pre_rms);
    jko_gpu_get_kernel(e->gpu, "ds41_comp_kv_blend_w32",    &e->k_comp_blend);
    jko_gpu_get_kernel(e->gpu, "ds41_gather_rows_w32",      &e->k_gather_rows);
    jko_gpu_get_kernel(e->gpu, "ds41_scatter_add_rows_w32", &e->k_scatter_add);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_b16_w32",     &e->k_q5k_b16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_b16_w32", &e->k_q5k_grp_b16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_bf16_b16_w32",    &e->k_bf16_b16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_f16_w32",         &e->k_f16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_f32_b5_w32",      &e->k_f32_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_f32_b16_w32",     &e->k_f32_b16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q8_0_b16_w32",    &e->k_q8_0_b16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q4k_b5_v2_w32",   &e->k_q4k_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q4k_grp_b5_v2_w32",&e->k_q4k_grp_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_q2k_w32",         &e->k_q2k);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q2k_b2_w32",      &e->k_q2k_b2);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q2k_b5_v2_w32",   &e->k_q2k_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_wmma16_w32",  &e->k_q5k_wmma16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_wmma16_w32",&e->k_q5k_grp_wmma16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_wmma32_w32",  &e->k_q5k_wmma32);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_wmma32_w32",&e->k_q5k_grp_wmma32);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_wmma16_w32",   &e->k_iq_wmma16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_wmma16_w32", &e->k_iq_wmma16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_wmma16_w32",  &e->k_iq_wmma16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_mixes_proj_b5_w32",   &e->k_hc_mix_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_sinkhorn_b_w32",      &e->k_hc_sk_b);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_post_b_w32",          &e->k_hc_post_b);
    jko_gpu_get_kernel(e->gpu, "ds41_mhit_reduce_b5_w32",     &e->k_mhit_reduce);
    jko_gpu_get_kernel(e->gpu, "ds41_rope_off_b_w32",         &e->k_rope_b);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq1m_v2_w32",   &e->k_moe_gu[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xxs_v2_w32", &e->k_moe_gu[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xs_v2_w32",  &e->k_moe_gu[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq1m_v2_w32",        &e->k_moe_dn[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq2xxs_v2_w32",      &e->k_moe_dn[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq2xs_v2_w32",       &e->k_moe_dn[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_b2_v2_w32",         &e->k_iq_b2[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b2_v2_w32",       &e->k_iq_b2[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b2_v2_w32",        &e->k_iq_b2[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_b3_v2_w32",         &e->k_iq_b3[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b3_v2_w32",       &e->k_iq_b3[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b3_v2_w32",        &e->k_iq_b3[2]);
    // Wave 7 kernels
    jko_gpu_get_kernel(e->gpu, "ds41_f32_to_f16_w32",                  &e->k_f32_to_f16);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq1m_f16x_w32",     &e->k_moe_gu_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xxs_f16x_w32",   &e->k_moe_gu_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xs_f16x_w32",    &e->k_moe_gu_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq1m_f16x_w32",          &e->k_moe_dn_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq2xxs_f16x_w32",        &e->k_moe_dn_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq2xs_f16x_w32",         &e->k_moe_dn_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq1m_b2_f16x_w32", &e->k_gu_b2_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xxs_b2_f16x_w32",&e->k_gu_b2_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xs_b2_f16x_w32",&e->k_gu_b2_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq1m_b3_f16x_w32", &e->k_gu_b3_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xxs_b3_f16x_w32",&e->k_gu_b3_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xs_b3_f16x_w32",&e->k_gu_b3_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq1m_b5_f16x_w32", &e->k_gu_b5_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xxs_b5_f16x_w32",&e->k_gu_b5_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xs_b5_f16x_w32",&e->k_gu_b5_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_b2_f16x_w32",           &e->k_iq_b2_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b2_f16x_w32",         &e->k_iq_b2_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b2_f16x_w32",          &e->k_iq_b2_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_b3_f16x_w32",           &e->k_iq_b3_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b3_f16x_w32",         &e->k_iq_b3_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b3_f16x_w32",          &e->k_iq_b3_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_b5_f16x_w32",           &e->k_iq_b5_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b5_f16x_w32",         &e->k_iq_b5_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b5_f16x_w32",          &e->k_iq_b5_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_wmma16_idx_w32",        &e->k_iq_wmma16_idx[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_wmma16_idx_w32",      &e->k_iq_wmma16_idx[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_wmma16_idx_w32",       &e->k_iq_wmma16_idx[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_b4_v2_w32",              &e->k_q5k_b4);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_b4_v2_w32",          &e->k_q5k_grp_b4);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_gu_swiglu_b5_w32",       &e->k_q5k_gu_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_dspark_markov_step_w32",          &e->k_ds_markov);
    jko_gpu_get_kernel(e->gpu, "ds41_argmax_top2_w32",                 &e->k_argmax_top2);
    jko_gpu_get_kernel(e->gpu, "ds41_swa_ring_linearize_w32",          &e->k_swa_lin);
    jko_gpu_get_kernel(e->gpu, "ds41_mla_tree_w32",                    &e->k_mla_tree);
    // Wave 8/8B kernels
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_wmma32_tiled_w32",       &e->k_q5k_wmma32_t);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_wmma32_tiled_w32",   &e->k_q5k_grp_wmma32_t);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_wmma64_tiled_w32",       &e->k_q5k_wmma64_t);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_wmma64_tiled_w32",   &e->k_q5k_grp_wmma64_t);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q8_0_wmma32_tiled_w32",      &e->k_q8_0_wmma32_t);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_bf16_wmma32_tiled_w32",      &e->k_bf16_wmma32_t);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_wmma16_scatter_w32",    &e->k_iq_wmma16_scatter[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_wmma16_scatter_w32",  &e->k_iq_wmma16_scatter[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_wmma16_scatter_w32",   &e->k_iq_wmma16_scatter[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_wmma64_f16_w32",         &e->k_q5k_wmma64_f16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_wmma64_f16_w32",     &e->k_q5k_grp_wmma64_f16);
    // Wave 9C Custom JKO_D4 (Q4_A64, 4.50 bpw) kernels
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_d4_w32",                     &e->k_d4);
    jko_gpu_get_kernel(e->gpu, "ds41_gemv_d4_grp_w32",                 &e->k_d4_grp);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_b3_w32",                  &e->k_d4_b3);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_b5_w32",                  &e->k_d4_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_b7_w32",                  &e->k_d4_b7);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_grp_b3_w32",              &e->k_d4_grp_b3);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_grp_b5_w32",              &e->k_d4_grp_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_grp_b7_w32",              &e->k_d4_grp_b7);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_wmma16_w32",              &e->k_d4_wmma16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_grp_wmma16_w32",          &e->k_d4_grp_wmma16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_wmma64_f16_w32",          &e->k_d4_wmma64_f16);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_grp_wmma64_f16_w32",      &e->k_d4_grp_wmma64_f16);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq1m_wmma32_f16_w32",   &e->k_moe_gu_w32_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xxs_wmma32_f16_w32", &e->k_moe_gu_w32_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xs_wmma32_f16_w32",  &e->k_moe_gu_w32_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_dn_scatter_iq1m_wmma32_f16_w32",  &e->k_moe_dn_w32_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_dn_scatter_iq2xxs_wmma32_f16_w32",&e->k_moe_dn_w32_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_dn_scatter_iq2xs_wmma32_f16_w32", &e->k_moe_dn_w32_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_engram_apply_w32",                &e->k_engram_apply);
    jko_gpu_get_kernel(e->gpu, "ds41_comp_kv_blend_batch_w32",         &e->k_comp_blend_b);
    jko_gpu_get_kernel(e->gpu, "ds41_comp_kv_pack_rope_w32",           &e->k_comp_pack_rope);
    jko_gpu_get_kernel(e->gpu, "ds41_mla_prefill_w32",                 &e->k_mla_prefill);
    jko_gpu_get_kernel(e->gpu, "ds41_indexer_score_batch_w32",         &e->k_indexer_batch);
    jko_gpu_get_kernel(e->gpu, "ds41_scatter_add_idx_w32",             &e->k_scatter_add_idx);
    // Wave 10 kernels
    jko_gpu_get_kernel(e->gpu, "ds41_mla_fp32_splitk_w32",             &e->k_mla_wmma_sk);
    jko_gpu_get_kernel(e->gpu, "ds41_mla_splitk_reduce_w32",           &e->k_mla_sk_red);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq2xxs_lds_f16x_w32",    &e->k_moe_dn_lds[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_down_iq2xs_lds_f16x_w32",     &e->k_moe_dn_lds[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q4k_b7_w32",                 &e->k_q4k_b7);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q4k_grp_b7_w32",             &e->k_q4k_grp_b7);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_gu_swiglu_b5_w32",        &e->k_d4_gu_b5);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_d4_gu_swiglu_b7_w32",        &e->k_d4_gu_b7);
    // Wave 11 kernels
    jko_gpu_get_kernel(e->gpu, "ds41_mla_prefill_wmma16_w32",          &e->k_mla_prefill_wmma);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xxs_lds_f16x_w32", &e->k_moe_gu_lds[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xs_lds_f16x_w32",  &e->k_moe_gu_lds[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq1m_b7_f16x_w32",   &e->k_gu_b7_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xxs_b7_f16x_w32", &e->k_gu_b7_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xs_b7_f16x_w32",  &e->k_gu_b7_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq1m_b7_f16x_w32",             &e->k_iq_b7_f16[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b7_f16x_w32",           &e->k_iq_b7_f16[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b7_f16x_w32",            &e->k_iq_b7_f16[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xxs_b2_lds_f16x_w32", &e->k_gu_b2_lds[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xs_b2_lds_f16x_w32",  &e->k_gu_b2_lds[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xxs_b3_lds_f16x_w32", &e->k_gu_b3_lds[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_gu_swiglu_iq2xs_b3_lds_f16x_w32",  &e->k_gu_b3_lds[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b2_lds_f16x_w32",       &e->k_iq_b2_lds[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b2_lds_f16x_w32",        &e->k_iq_b2_lds[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xxs_b3_lds_f16x_w32",       &e->k_iq_b3_lds[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_iq2xs_b3_lds_f16x_w32",        &e->k_iq_b3_lds[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_gu_swiglu_b7_w32",         &e->k_q5k_gu_b7);
    // Wave 12 kernels
    jko_gpu_get_kernel(e->gpu, "ds41_tp_pack_q8_w32",                    &e->k_tp_pack_q8);
    jko_gpu_get_kernel(e->gpu, "ds41_tp_unpack_sum_q8_w32",              &e->k_tp_unpack_sum_q8);
    jko_gpu_get_kernel(e->gpu, "ds41_quant_q8_256_w32",                  &e->k_quant_q8_256);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_wmma32_i8_w32",            &e->k_q5k_wmma32_i8);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_q5k_grp_wmma32_i8_w32",        &e->k_q5k_grp_wmma32_i8);
    jko_gpu_get_kernel(e->gpu, "ds41_gemm_f32_wmma32_tiled_w32",         &e->k_f32_wmma32_t);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq1m_wmma32_i8_w32",  &e->k_moe_gu_w32_i8[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xxs_wmma32_i8_w32",&e->k_moe_gu_w32_i8[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_gu_swiglu_iq2xs_wmma32_i8_w32", &e->k_moe_gu_w32_i8[2]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_dn_scatter_iq1m_wmma32_i8_w32", &e->k_moe_dn_w32_i8[0]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_dn_scatter_iq2xxs_wmma32_i8_w32",&e->k_moe_dn_w32_i8[1]);
    jko_gpu_get_kernel(e->gpu, "ds41_moe_dn_scatter_iq2xs_wmma32_i8_w32", &e->k_moe_dn_w32_i8[2]);
    // Wave 13E kernels: 1-launch B=1..8 exact FP32 + B>8 0-LDS WMMA16 hc_mix
    jko_gpu_get_kernel(e->gpu, "ds41_hc_mixes_proj_b8_w32",               &e->k_hc_mix_b8);
    jko_gpu_get_kernel(e->gpu, "ds41_hc_mixes_wmma16_w32",                &e->k_hc_mix_wmma16);
    const char *pf_i8_env = getenv("BRAID_PF_I8");
    e->pf_i8 = !(pf_i8_env && atoi(pf_i8_env) == 0);
    const char *pf_di8_env = getenv("BRAID_PF_DENSE_I8");
    e->pf_dense_i8 = (pf_di8_env && atoi(pf_di8_env) != 0);

    // Precompute exact YaRN parameters once for GPU RoPE kernel
    if (e->yarn_factor > 1.0f && e->comp_rope_freq_base > 0.0f) {
        e->yarn_low_c  = floorf((float)e->d_rope * logf((float)e->yarn_orig_ctx / (e->yarn_beta_fast * 2.0f * (float)M_PI)) / (2.0f * logf(e->comp_rope_freq_base)));
        e->yarn_high_c = ceilf ((float)e->d_rope * logf((float)e->yarn_orig_ctx / (e->yarn_beta_slow * 2.0f * (float)M_PI)) / (2.0f * logf(e->comp_rope_freq_base)));
        e->yarn_mscale = 0.1f * logf(e->yarn_factor) + 1.0f;
    } else {
        e->yarn_mscale = 1.0f;
    }

    // Upload 68 KiB GPU-cached GGML + FP16 LUTs
    e->d_luts = ds41_alloc_cached(e, sizeof(ds41_gpu_luts_t));
    memset(e->d_luts, 0, sizeof(*e->d_luts));
    ds41_init_gpu_luts(e->d_luts);

    // 3. Allocate Tier 0 (VRAM) dense spine + KV + Tier 0/1 single-copy routed experts!
    bump_pool_t t0_pool = { .budget = (10ULL + cfg.vram_expert_gib) << 30, .is_tier1 = false, .eng = e };
    bump_pool_t t1_pool = { .budget = cfg.uma_expert_gib << 30,            .is_tier1 = true,  .eng = e,
                            .reserve_kib = cfg.force_uma ? 0U : BRAID_GIB_KIB(os_headroom + draft_gib) };

    size_t dense_bytes_loaded = 0;
    uint64_t t_load0 = jko_now_ns();

    // Pass A: Load all dense spine tensors into Tier 0 VRAM & record Engram + Expert offsets
    // Compute TP-local dimensions (100% identical to full model when tp_size == 1)
    e->local_n_head   = e->n_head / e->tp_size;
    e->local_o_groups = e->o_groups / e->tp_size;
    if (e->tp_size == 2U) {
        // Exact Q5_K 256-block split of d_ff=2304 (9 blocks -> 5 blocks = 1280 on Rank 0, 4 blocks = 1024 on Rank 1)
        uint32_t blk_tot = e->d_ff / 256U;
        uint32_t blk0    = (blk_tot + 1U) / 2U;
        e->local_sh_dff  = (e->tp_rank == 0) ? (blk0 * 256U) : ((blk_tot - blk0) * 256U);
        e->local_sh_off  = (e->tp_rank == 0) ? 0U : (blk0 * 256U);
        // Keep full output.weight on Rank 0 ONLY for legacy unsharded Rank-0-local DSpark!
        bool local_rank0_draft = (cfg.draft_path && cfg.draft_path[0]) && !e->dspark_tp_sharded;
        e->local_vocab   = local_rank0_draft ? e->n_vocab : (e->n_vocab / 2U);
    } else {
        e->local_sh_dff  = e->d_ff;
        e->local_sh_off  = 0U;
        e->local_vocab   = e->n_vocab;
    }

    for (uint32_t i = 0; i < n_locs; i++) {
        const ds41_tloc_t *loc = &locs[i];
        if (strcmp(loc->name, "per_layer_token_embd.weight") == 0) {
            e->has_engram       = cfg.use_engram;
            e->engram_shard_idx = loc->shard_idx;
            e->engram_data_off  = loc->abs_offset;
            e->engram_n_rows    = loc->dims[1];
            if (e->has_engram && !e->eng_cache) {
                e->eng_cache = calloc(DS41_ENG_CACHE_SLOTS, sizeof(ds41_eng_slot_t));
                uint32_t nl = (e->n_engram_layers > 0 && e->n_engram_layers <= DS41_ENGRAM_MAX) ? e->n_engram_layers : 2U;
                for (uint32_t ei = 0; ei < nl; ei++) {
                    e->engram_uring[ei] = braid_uring_open(e->shards[loc->shard_idx].path, 1024U, false);
                }
            }
            continue;
        }
        // Check routed MoE 3D expert tensors: blk.<L>.ffn_{gate,up,down}_exps.weight
        if (strncmp(loc->name, "blk.", 4) == 0 && strstr(loc->name, "_exps.weight")) {
            int il = atoi(loc->name + 4);
            if (il >= 0 && il < (int)e->n_layers) {
                size_t per_exp = loc->nbytes / e->n_experts;
                bool is_gate = strstr(loc->name, "ffn_gate_exps") != NULL;
                bool is_up   = strstr(loc->name, "ffn_up_exps")   != NULL;
                bool is_down = strstr(loc->name, "ffn_down_exps") != NULL;
                for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                    ds41_expert_loc_t *el = &e->layers[il].experts[ex];
                    if (is_gate) { el->gate_shard = (uint8_t)loc->shard_idx; el->gate_qt = (uint8_t)loc->ggml_type; el->gate_off = loc->abs_offset + (uint64_t)ex * per_exp; el->gate_sz = per_exp; }
                    if (is_up)   { el->up_shard   = (uint8_t)loc->shard_idx; el->up_qt   = (uint8_t)loc->ggml_type; el->up_off   = loc->abs_offset + (uint64_t)ex * per_exp; el->up_sz   = per_exp; }
                    if (is_down) { el->down_shard = (uint8_t)loc->shard_idx; el->down_qt = (uint8_t)loc->ggml_type; el->down_off = loc->abs_offset + (uint64_t)ex * per_exp; el->down_sz = per_exp; }
                }
            }
            continue;
        }

        int il = -1;
        ds41_gpu_tensor_t *gt = match_layer_tensor(e, loc->name, &il);
        if (!gt) continue;

        size_t   load_sz  = loc->nbytes;
        uint64_t load_off = loc->abs_offset;
        bool     col_split_wo_b = false;
        bool     col_split_shdn = false;

        if (e->tp_size == 2U) {
            if (il >= 0) {
                ds41_layer_t *L = &e->layers[il];
                if (gt == &L->wq_b || gt == &L->attn_sinks || gt == &L->wo_a) {
                    load_sz  = loc->nbytes / 2;
                    load_off = loc->abs_offset + (uint64_t)e->tp_rank * load_sz;
                } else if (gt == &L->ffn_gate_shexp || gt == &L->ffn_up_shexp) {
                    size_t row_b = loc->nbytes / e->d_ff;
                    load_sz  = (size_t)e->local_sh_dff * row_b;
                    load_off = loc->abs_offset + (uint64_t)e->local_sh_off * row_b;
                } else if (gt == &L->wo_b) {
                    load_sz = loc->nbytes / 2;
                    col_split_wo_b = true;
                } else if (gt == &L->ffn_down_shexp) {
                    size_t row_b = loc->nbytes / e->n_embd;
                    size_t blk_b = row_b / (e->d_ff / 256U);
                    load_sz = (size_t)e->n_embd * (e->local_sh_dff / 256U) * blk_b;
                    col_split_shdn = true;
                }
            } else if (gt == &e->output && e->local_vocab < e->n_vocab) {
                load_sz  = loc->nbytes / 2;
                load_off = loc->abs_offset + (uint64_t)e->tp_rank * load_sz;
            }
        }

        bool want_d4 = false;
        if (cfg.dense_q4 && il >= 0 && loc->ggml_type == GGML_T_Q5_K && (load_sz % 176ULL) == 0ULL) {
            ds41_layer_t *L = &e->layers[il];
            if (gt == &L->wq_b || gt == &L->wo_a || gt == &L->wo_b ||
                gt == &L->ffn_gate_shexp || gt == &L->ffn_up_shexp || gt == &L->ffn_down_shexp) {
                want_d4 = true;
            }
        }
        size_t alloc_sz = want_d4 ? ((load_sz / 176ULL) * 144ULL) : load_sz;
        void *dst = bump_alloc(&t0_pool, alloc_sz, 256);
        if (!dst) dst = bump_alloc(&t1_pool, alloc_sz, 256);
        if (!dst) {
            fprintf(stderr, "[jaikooo-braid/ds41] OOM loading dense tensor %s (%zu B)\n", loc->name, alloc_sz);
            free(locs); ds41_free(e); return NULL;
        }
        if (col_split_wo_b || col_split_shdn) {
            uint8_t *tmp_full = malloc(loc->nbytes);
            if (!tmp_full || pread_full(e->shards[loc->shard_idx].fd, tmp_full, loc->nbytes, loc->abs_offset) != 0) {
                fprintf(stderr, "[jaikooo-braid/ds41] pread failed on %s\n", loc->name);
                free(tmp_full); free(locs); ds41_free(e); return NULL;
            }
            size_t full_rb = loc->nbytes / e->n_embd;
            size_t loc_rb  = load_sz / e->n_embd;
            size_t col_off = col_split_wo_b
                           ? (size_t)e->tp_rank * loc_rb
                           : (size_t)(e->local_sh_off / 256U) * (full_rb / (e->d_ff / 256U));
            if (want_d4) {
                uint8_t *tmp_loc = malloc(load_sz);
                if (!tmp_loc) { free(tmp_full); free(locs); ds41_free(e); return NULL; }
                for (uint32_t r = 0; r < e->n_embd; r++) {
                    memcpy(tmp_loc + (size_t)r * loc_rb, tmp_full + (size_t)r * full_rb + col_off, loc_rb);
                }
                free(tmp_full);
                repack_q5k_to_d4_mt(tmp_loc, (uint8_t *)dst, load_sz / 176ULL);
                free(tmp_loc);
            } else {
                uint8_t *dp = (uint8_t *)dst;
                for (uint32_t r = 0; r < e->n_embd; r++) {
                    memcpy(dp + (size_t)r * loc_rb, tmp_full + (size_t)r * full_rb + col_off, loc_rb);
                }
                free(tmp_full);
            }
        } else if (want_d4) {
            uint8_t *tmp_q5 = malloc(load_sz);
            if (!tmp_q5 || pread_full(e->shards[loc->shard_idx].fd, tmp_q5, load_sz, load_off) != 0) {
                fprintf(stderr, "[jaikooo-braid/ds41] pread failed on %s\n", loc->name);
                free(tmp_q5); free(locs); ds41_free(e); return NULL;
            }
            repack_q5k_to_d4_mt(tmp_q5, (uint8_t *)dst, load_sz / 176ULL);
            free(tmp_q5);
        } else if (pread_full(e->shards[loc->shard_idx].fd, dst, load_sz, load_off) != 0) {
            fprintf(stderr, "[jaikooo-braid/ds41] pread failed on %s\n", loc->name);
            free(locs); ds41_free(e); return NULL;
        }
        gt->ptr       = dst;
        gt->ggml_type = want_d4 ? GGML_T_JKO_D4 : loc->ggml_type;
        memcpy(gt->dims, loc->dims, sizeof(loc->dims));
        dense_bytes_loaded += alloc_sz;

        // Keep CPU host shadow ONLY of exp_probs_b & engram_gate (mHC runs 100% on GPU!)
        if (il >= 0 && loc->ggml_type == GGML_T_F32 && (gt == &e->layers[il].exp_probs_b || gt == &e->layers[il].engram_gate)) {
            float *hcopy = malloc(loc->nbytes);
            memcpy(hcopy, dst, loc->nbytes);
            ds41_layer_t *L = &e->layers[il];
            if (gt == &L->exp_probs_b)        L->h_exp_probs_b = hcopy;
            else if (gt == &L->engram_gate)   L->h_engram_gate = hcopy;
            else free(hcopy);
        }
    }
    free(locs);
    printf("  [Tier 0 Dense Spine] Loaded %.2f GiB%s into static VRAM (%.1fs)\n",
           (double)dense_bytes_loaded / (1024.0 * 1024.0 * 1024.0),
           cfg.dense_q4 ? " (JKO_D4 Q4_A64 4.50 bpw dense spine, Q5_K output/embd)" : "",
           (double)(jko_now_ns() - t_load0) * 1e-9);

    // Pass B: Single-copy 3-tier placement of routed experts across Tier 0 VRAM -> Tier 1 GTT UMA -> Tier 2 NVMe
    // Rank experts within each layer by exp_probs_b bias (higher bias = hotter routing prior!)
    uint64_t t_exp0 = jko_now_ns();
    size_t t0_exp_bytes = 0, t1_exp_bytes = 0, t2_exp_bytes = 0;

    // Load persistent per-model hot-expert frequency manifest if present
    bool has_hot_manifest = false;
    if (!e->no_hot_cache && e->hot_cache_path[0]) {
        const char *hpath = e->hot_cache_path;
        FILE *hf = fopen(hpath, "rb");
        if (!hf && strstr(ds41_model_name(e), "1017")) {
            const char *home = getenv("HOME");
            if (home && home[0]) {
                char legacy[512];
                snprintf(legacy, sizeof(legacy), "%s/.cache/jaikooo-braid/ds41_hot_v1.bin", home);
                hf = fopen(legacy, "rb");
                if (hf) hpath = legacy;
            }
        }
        if (hf) {
            uint32_t hdr[4] = {0};
            if (fread(hdr, sizeof(uint32_t), 4, hf) == 4 &&
                hdr[0] == 0x544F4834U && hdr[1] == 1U &&
                hdr[2] == e->n_layers && hdr[3] == e->n_experts) {
                bool ok_rd = true;
                for (uint32_t l = 0; l < e->n_layers; l++) {
                    if (fread(e->hot_freq[l], sizeof(uint32_t), e->n_experts, hf) != e->n_experts) {
                        ok_rd = false; break;
                    }
                }
                if (ok_rd) {
                    has_hot_manifest = true;
                    printf("  [Hot Manifest] Loaded warm expert frequencies from %s\n", hpath);
                }
            }
            fclose(hf);
        }
    }

    ds41_expert_loc_t **load_jobs = malloc((size_t)e->n_layers * e->n_experts * sizeof(*load_jobs));
    uint32_t n_load_jobs = 0;
    e->t1_exp_lo = e->n_t1_arenas;
    size_t layer_t0_limit = (cfg.vram_expert_gib << 30) / e->n_layers;
    size_t layer_t1_limit = (cfg.uma_expert_gib  << 30) / e->n_layers;
    size_t layer_t0_used[DS41_MAX_LAYERS] = {0};
    size_t layer_t1_used[DS41_MAX_LAYERS] = {0};

    // Fast Path (Item 4.1): Contiguous Hot-Expert Pre-Pack auto-load (1 sequential stream @ full NVMe BW!)
    uint32_t n_pack_loaded = 0;
    if (!e->no_hot_cache && e->hot_pack_path[0]) {
        int pfd = open(e->hot_pack_path, O_RDONLY | O_CLOEXEC);
        if (pfd >= 0) {
            ds41_hotpack_hdr_t ph = {0};
            if (pread_full(pfd, &ph, sizeof(ph), 0) == 0 &&
                ph.magic == DS41_HOTPACK_MAGIC && ph.version == 1U &&
                ph.n_layers == e->n_layers && ph.n_experts == e->n_experts &&
                ph.model_hash == e->model_hash && ph.n_entries > 0 &&
                ph.n_entries <= e->n_layers * e->n_experts) {
                ds41_hotpack_ent_t *ents = malloc((size_t)ph.n_entries * sizeof(*ents));
                pack_load_job_t    *pjobs = malloc((size_t)ph.n_entries * sizeof(*pjobs));
                if (ents && pjobs && pread_full(pfd, ents, (size_t)ph.n_entries * sizeof(*ents), sizeof(ph)) == 0) {
                    for (uint32_t i = 0; i < ph.n_entries; i++) {
                        uint32_t il = ents[i].layer, ex = ents[i].eid;
                        if (il >= e->n_layers || ex >= e->n_experts) continue;
                        if (e->tp_size > 1U && (ex % e->tp_size) != e->tp_rank) continue;
                        ds41_expert_loc_t *el = &e->layers[il].experts[ex];
                        if (el->tier != 0) continue;
                        if (el->gate_sz != ents[i].gate_sz || el->up_sz != ents[i].up_sz || el->down_sz != ents[i].down_sz ||
                            el->gate_qt != ents[i].gate_qt || el->up_qt != ents[i].up_qt || el->down_qt != ents[i].down_qt) continue;
                        size_t trip = el->gate_sz + el->up_sz + el->down_sz;
                        if (trip == 0) continue;
                        void *dst = NULL;
                        uint8_t tier = 0;
                        if (layer_t0_used[il] + trip <= layer_t0_limit) {
                            dst = bump_alloc(&t0_pool, trip, 256);
                            if (dst) { tier = 1; layer_t0_used[il] += trip; t0_exp_bytes += trip; }
                        }
                        if (!dst && layer_t1_used[il] + trip <= layer_t1_limit) {
                            dst = bump_alloc(&t1_pool, trip, 256);
                            if (dst) { tier = 2; layer_t1_used[il] += trip; t1_exp_bytes += trip; }
                        }
                        if (dst) {
                            uint8_t *p = (uint8_t *)dst;
                            el->gate_gpu = p;
                            el->up_gpu   = p + el->gate_sz;
                            el->down_gpu = p + el->gate_sz + el->up_sz;
                            el->tier     = tier;
                            e->total_experts_resident++;
                            pjobs[n_pack_loaded++] = (pack_load_job_t){ el, ents[i].pack_off, trip };
                        }
                    }
                    if (n_pack_loaded > 0) {
                        posix_fadvise(pfd, (off_t)ph.data_offset, 0, POSIX_FADV_SEQUENTIAL);
                        pack_load_ctx_t pctx = { .fd = pfd, .jobs = pjobs, .n_jobs = n_pack_loaded, .cursor = 0 };
                        pthread_t pth[16];
                        for (int ti = 0; ti < 16; ti++) pthread_create(&pth[ti], NULL, pack_load_worker, &pctx);
                        for (int ti = 0; ti < 16; ti++) pthread_join(pth[ti], NULL);
                        posix_fadvise(pfd, 0, 0, POSIX_FADV_DONTNEED);
                        printf("  [Hot-Pack Fast Load] %u experts streamed contiguously from %s (%.1fs)\n",
                               n_pack_loaded, e->hot_pack_path, (double)(jko_now_ns() - t_exp0) * 1e-9);
                    }
                }
                free(pjobs);
                free(ents);
            }
            close(pfd);
        }
    }

    for (uint32_t il = 0; il < e->n_layers; il++) {
        ds41_layer_t *L = &e->layers[il];
        uint32_t order[DS41_MAX_EXPERTS];
        for (uint32_t ex = 0; ex < e->n_experts; ex++) order[ex] = ex;
        // Rank experts descending by persistent hot-expert frequency (then exp_probs_b tie-break)
        // for instant high hit rate from token 0, combined with live dynamic W-TinyLFU promotion!
        for (uint32_t i = 1; i < e->n_experts; i++) {
            uint32_t k = order[i];
            uint32_t kf = has_hot_manifest ? e->hot_freq[il][k] : 0U;
            float    kb = L->h_exp_probs_b ? L->h_exp_probs_b[k] : 0.0f;
            int j = (int)i - 1;
            while (j >= 0) {
                uint32_t oj = order[j];
                uint32_t jf = has_hot_manifest ? e->hot_freq[il][oj] : 0U;
                float    jb = L->h_exp_probs_b ? L->h_exp_probs_b[oj] : 0.0f;
                if (jf < kf || (jf == kf && jb < kb)) { order[j + 1] = oj; j--; }
                else break;
            }
            order[j + 1] = k;
        }

        for (uint32_t oi = 0; oi < e->n_experts; oi++) {
            uint32_t ex = order[oi];
            if (e->tp_size > 1U && (ex % e->tp_size) != e->tp_rank) continue;
            ds41_expert_loc_t *el = &L->experts[ex];
            if (el->tier != 0) continue; /* already loaded via Hot-Pack! */
            size_t trip = el->gate_sz + el->up_sz + el->down_sz;
            if (trip == 0) continue;

            void *dst = NULL;
            uint8_t tier = 0;
            if (layer_t0_used[il] + trip <= layer_t0_limit) {
                dst = bump_alloc(&t0_pool, trip, 256);
                if (dst) { tier = 1; layer_t0_used[il] += trip; t0_exp_bytes += trip; }
            }
            if (!dst && layer_t1_used[il] + trip <= layer_t1_limit) {
                dst = bump_alloc(&t1_pool, trip, 256);
                if (dst) { tier = 2; layer_t1_used[il] += trip; t1_exp_bytes += trip; }
            }

            if (dst) {
                uint8_t *p = (uint8_t *)dst;
                el->gate_gpu = p;
                el->up_gpu   = p + el->gate_sz;
                el->down_gpu = p + el->gate_sz + el->up_sz;
                el->tier     = tier;
                e->total_experts_resident++;
                if (load_jobs) load_jobs[n_load_jobs++] = el;
            } else {
                el->tier = 0;
                t2_exp_bytes += trip;
                e->total_experts_nvme++;
            }
        }
    }
    e->t1_exp_hi = e->n_t1_arenas;
    if (load_jobs && n_load_jobs > 0) {
        qsort(load_jobs, n_load_jobs, sizeof(*load_jobs), cmp_load_job);
        exp_load_ctx_t lctx = { .e = e, .jobs = load_jobs, .n_jobs = n_load_jobs, .cursor = 0 };
        pthread_t th[16];
        for (int ti = 0; ti < 16; ti++) pthread_create(&th[ti], NULL, exp_load_worker, &lctx);
        for (int ti = 0; ti < 16; ti++) pthread_join(th[ti], NULL);
        for (uint32_t si = 0; si < e->n_shards; si++) {
            if (e->shards[si].fd >= 0) posix_fadvise(e->shards[si].fd, 0, 0, POSIX_FADV_DONTNEED);
        }
        printf("  [3-Tier Experts] %u/%u resident loaded (16-thread seq) | T0=%.1f GiB | T1=%.1f GiB | NVMe=%.1f GiB (%.1fs)\n",
               (uint32_t)e->total_experts_resident, (uint32_t)(e->total_experts_resident + e->total_experts_nvme),
               (double)t0_exp_bytes / (1024.0*1024.0*1024.0),
               (double)t1_exp_bytes / (1024.0*1024.0*1024.0),
               (double)t2_exp_bytes / (1024.0*1024.0*1024.0),
               (double)(jko_now_ns() - t_exp0) * 1e-9);
    }
    free(load_jobs);
    e->stats.resident_pct = 100.0 * (double)e->total_experts_resident /
                            (double)(e->total_experts_resident + e->total_experts_nvme);
    e->stats.vram_gib = (double)(dense_bytes_loaded + t0_exp_bytes + t1_exp_bytes) / (1024.0 * 1024.0 * 1024.0);
    printf("\n  [Ready] Expert Residency: %.1f%% in 215 GB/s Unified GPU Pool (T0=%.1f + T1=%.1f GiB, NVMe=%.1f GiB + 103 GiB Engram)\n",
           e->stats.resident_pct,
           (double)t0_exp_bytes / (1024.0*1024.0*1024.0),
           (double)t1_exp_bytes / (1024.0*1024.0*1024.0),
           (double)t2_exp_bytes / (1024.0*1024.0*1024.0));

    // 4. Allocate KV Caches & GPU-cached (L1/L2/MALL) scratch buffers
    // Note: s_topk & kv_comp stay fine-grained coherent since CPU writes them mid-stream on ratio-2 / small-ctx paths.
    for (uint32_t il = 0; il < e->n_layers; il++) {
        e->kv_raw[il]    = ds41_alloc_cached(e, (size_t)DS41_SWA * e->d_head * sizeof(float));
        e->s_topk[il]    = jko_gpu_alloc_uma(e->gpu, DS41_TOPK_COMP * sizeof(int32_t));
        e->rb_kv_raw[il] = calloc((size_t)DS41_COPY_MAX * e->d_head, sizeof(float));
        if (e->kv_src[il] == (int32_t)il) {
            e->kv_comp[il]         = ds41_alloc_cached(e, (size_t)e->max_ctx * (e->d_head + e->idx_dim) * sizeof(float));
            e->comp_pend_kv[il]    = ds41_alloc_cached(e, (size_t)e->d_head * sizeof(float));
            e->comp_pend_sc[il]    = ds41_alloc_cached(e, (size_t)e->d_head * sizeof(float));
            e->rb_comp_pend_kv[il] = ds41_alloc_cached(e, (size_t)DS41_BATCH_MAX * e->d_head * sizeof(float));
            e->rb_comp_pend_sc[il] = ds41_alloc_cached(e, (size_t)DS41_BATCH_MAX * e->d_head * sizeof(float));
        }
    }
    e->tok_hist      = calloc(e->max_ctx, sizeof(int32_t));
    e->s_inpL        = ds41_alloc_cached(e, 4ULL * e->n_embd * 4);
    e->s_inpL_next   = ds41_alloc_cached(e, 4ULL * e->n_embd * 4);
    e->s_cur         = ds41_alloc_cached(e, e->n_embd * 4);
    e->s_norm        = ds41_alloc_cached(e, e->n_embd * 4);
    e->s_flat_norm   = ds41_alloc_cached(e, 4ULL * e->n_embd * 4);
    e->s_qr          = ds41_alloc_cached(e, e->q_lora * 4);
    e->s_q           = ds41_alloc_cached(e, (size_t)e->n_head * e->d_head * 4);
    e->s_kv          = ds41_alloc_cached(e, e->d_head * 4);
    e->s_attn_out    = ds41_alloc_cached(e, (size_t)e->n_head * e->d_head * 4);
    e->s_oa          = ds41_alloc_cached(e, (size_t)e->o_groups * e->o_lora * 4);
    e->s_ob          = ds41_alloc_cached(e, e->n_embd * 4);
    e->s_iq          = ds41_alloc_cached(e, (size_t)e->idx_heads * e->idx_dim * 4);
    e->s_iw          = ds41_alloc_cached(e, e->idx_heads * 4);
    e->s_idx_scores  = ds41_alloc_cached(e, e->max_ctx * 4);
    e->s_router      = ds41_alloc_cached(e, e->n_experts * 4);
    e->s_gate        = ds41_alloc_cached(e, 7ULL * e->d_ff * 4);
    e->s_up          = ds41_alloc_cached(e, 7ULL * e->d_ff * 4);
    e->s_mid         = ds41_alloc_cached(e, 7ULL * e->d_ff * 4);
    e->s_ffn_out     = ds41_alloc_cached(e, e->n_embd * 4);
    e->s_ffn_slots   = ds41_alloc_cached(e, 7ULL * e->n_embd * 4);
    e->s_hc_post     = ds41_alloc_cached(e, 4 * 4);
    e->s_hc_comb     = ds41_alloc_cached(e, 16 * 4);
    e->s_hc_mixes    = ds41_alloc_cached(e, (size_t)DS41_BATCH_MAX * 24ULL * 4);
    e->s_hc_pre_prev = ds41_alloc_cached(e, 4 * 4);
    e->s_hc_attn_pre = ds41_alloc_cached(e, 4 * 4);
    e->s_hc_ffn_pre  = ds41_alloc_cached(e, 4 * 4);
    e->s_hc_ffn_post = ds41_alloc_cached(e, 4 * 4);
    e->s_hc_ffn_comb = ds41_alloc_cached(e, 16 * 4);
    e->s_comp_v      = ds41_alloc_cached(e, e->d_head * 4);
    e->s_comp_s      = ds41_alloc_cached(e, e->d_head * 4);
    e->s_comp_ik     = ds41_alloc_cached(e, e->idx_dim * 4);
    e->s_engram_rows = ds41_alloc_cached(e, DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM * 4);
    e->s_engram_kv   = ds41_alloc_cached(e, (size_t)DS41_BATCH_MAX * e->n_embd * 4);
    e->s_logits      = ds41_alloc_cached(e, e->n_vocab * 4);

    // Phase 2B Batched B=1..DS41_BATCH_MAX (7) GPU-cached scratch buffers
    const size_t BMAX = (size_t)DS41_BATCH_MAX;
    e->s_inpL_b        = ds41_alloc_cached(e, BMAX * 4ULL * e->n_embd * 4);
    e->s_inpL_next_b   = ds41_alloc_cached(e, BMAX * 4ULL * e->n_embd * 4);
    e->s_cur_b         = ds41_alloc_cached(e, BMAX * e->n_embd * 4);
    e->s_norm_b        = ds41_alloc_cached(e, BMAX * e->n_embd * 4);
    e->s_qr_b          = ds41_alloc_cached(e, BMAX * e->q_lora * 4);
    e->s_q_b           = ds41_alloc_cached(e, BMAX * e->n_head * e->d_head * 4);
    e->s_kv_b          = ds41_alloc_cached(e, BMAX * e->d_head * 4);
    e->s_attn_out_b    = ds41_alloc_cached(e, BMAX * e->n_head * e->d_head * 4);
    e->s_oa_b          = ds41_alloc_cached(e, BMAX * e->o_groups * e->o_lora * 4);
    e->s_ob_b          = ds41_alloc_cached(e, BMAX * e->n_embd * 4);
    e->s_router_b      = ds41_alloc_cached(e, BMAX * e->n_experts * 4);
    e->s_gate_b        = ds41_alloc_cached(e, 48ULL * BMAX * 2560ULL * 4);
    e->s_up_b          = ds41_alloc_cached(e, 48ULL * BMAX * 2560ULL * 4);
    e->s_mid_b         = ds41_alloc_cached(e, 48ULL * BMAX * 2560ULL * 4);
    e->s_ffn_out_b     = ds41_alloc_cached(e, BMAX * e->n_embd * 4);
    e->s_hc_pre_prev_b = ds41_alloc_cached(e, BMAX * 4 * 4);
    e->s_hc_attn_pre_b = ds41_alloc_cached(e, BMAX * 4 * 4);
    e->s_hc_attn_post_b= ds41_alloc_cached(e, BMAX * 4 * 4);
    e->s_hc_attn_comb_b= ds41_alloc_cached(e, BMAX * 16 * 4);
    e->s_hc_ffn_pre_b  = ds41_alloc_cached(e, BMAX * 4 * 4);
    e->s_hc_ffn_post_b = ds41_alloc_cached(e, BMAX * 4 * 4);
    e->s_hc_ffn_comb_b = ds41_alloc_cached(e, BMAX * 16 * 4);
    e->s_logits_b      = ds41_alloc_cached(e, BMAX * e->n_vocab * 4);
    e->s_argmax_out    = jko_gpu_alloc_uma(e->gpu, 8 * sizeof(int32_t));
    e->s_moe_ptrs      = jko_gpu_alloc_uma(e->gpu, DS41_MAX_LAYERS * 32ULL * sizeof(ds41_moe_ptrs_t));
    e->s_mhit_out      = ds41_alloc_cached(e, 48ULL * BMAX * e->n_embd * 4);
    e->s_mhit_masks    = jko_gpu_alloc_uma(e->gpu, (DS41_MAX_LAYERS + 4ULL) * 48ULL * sizeof(uint32_t));
    e->s_norm_f16_b    = ds41_alloc_cached(e, BMAX * e->n_embd * 2);
    e->s_mid_f16_b     = ds41_alloc_cached(e, 48ULL * BMAX * 2560ULL * 2);
    e->s_swa_lin       = ds41_alloc_cached(e, (size_t)(DS41_SWA + DS41_PF_DENSE_MAX) * e->d_head * 4);
    e->s_kv_tree       = ds41_alloc_cached(e, (size_t)e->n_layers * BMAX * e->d_head * 4);
    e->s_topk_b        = jko_gpu_alloc_uma(e->gpu, (size_t)e->n_layers * DS41_TOPK_COMP * sizeof(int32_t));
    e->s_engram_rows_b = ds41_alloc_cached(e, BMAX * DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM * 4);
    e->s_engram_kv_b   = ds41_alloc_cached(e, BMAX * 5ULL * e->n_embd * 4);
    e->s_feat15360_b   = ds41_alloc_cached(e, BMAX * 3ULL * e->n_embd * 4);
    e->s_const_quarter = ds41_alloc_cached(e, 4 * 4);
    for (int qi = 0; qi < 4; qi++) e->s_const_quarter[qi] = 0.25f;
    e->s_comp_v_b      = ds41_alloc_cached(e, BMAX * e->d_head * 4);
    e->s_comp_s_b      = ds41_alloc_cached(e, BMAX * e->d_head * 4);
    e->s_mla_part_ml   = ds41_alloc_cached(e, BMAX * (size_t)e->local_n_head * 8ULL * 2ULL * 4);
    e->s_mla_part_o    = ds41_alloc_cached(e, BMAX * (size_t)e->local_n_head * 8ULL * (size_t)e->d_head * 4);
    e->s_topk_batch    = jko_gpu_alloc_uma(e->gpu, (size_t)e->n_layers * BMAX * DS41_TOPK_COMP * sizeof(int32_t));
    e->s_iq_b          = ds41_alloc_cached(e, BMAX * (size_t)e->idx_heads * (size_t)e->idx_dim * 4);
    e->s_iw_b          = ds41_alloc_cached(e, BMAX * (size_t)e->idx_heads * 4);
    e->tp_tx_q8_cap    = (128ULL * (size_t)e->n_embd / TP_Q8_BLK_ELEMS) * TP_Q8_BLK_BYTES;
    e->tp_tx_q8        = e->tp ? (uint8_t *)jko_gpu_alloc_uma(e->gpu, e->tp_tx_q8_cap) : NULL;

    e->nvme_stage_cap = 128ULL << 20; // 2 x 128 MiB ping-pong GPU-visible staging (256 MiB registered READ_FIXED!)
    e->nvme_stage     = braid_hsa_alloc_tier1_fine(2ULL * e->nvme_stage_cap);
    uint32_t reg_cnt = 0;
    for (uint32_t si = 0; si < e->n_shards; si++) {
        if (e->shards[si].uring && e->nvme_stage) {
            void *ptrs[1] = { e->nvme_stage };
            size_t lens[1] = { 2ULL * e->nvme_stage_cap };
            e->nvme_stage_reg[si] = (braid_uring_register_buffers(e->shards[si].uring, ptrs, lens, 1) == 0);
            if (e->nvme_stage_reg[si]) reg_cnt++;
        }
    }
    if (reg_cnt > 0) printf("  [NVMe io_uring] Registered 2x128 MiB ping-pong READ_FIXED buffer on %u/%u shards\n", reg_cnt, e->n_shards);
    e->engram_raw_buf = calloc(DS41_BATCH_MAX * DS41_ENGRAM_MAX * DS41_ENGRAM_HEADS, 144);

    // 5. Optionally load native GPU DSpark drafter (TP=2 sharded when both ranks pass --draft, else Rank-0 local!)
    if (cfg.draft_path && cfg.draft_path[0] && (e->tp_rank == 0U || e->dspark_tp_sharded)) {
        extern int ds41_dspark_load_internal(ds41_engine_t *e, const char *path);
        if (ds41_dspark_load_internal(e, cfg.draft_path) != 0) {
            fprintf(stderr, "[jaikooo-braid/dspark] Warning: failed to load %s, falling back to plain decode\n", cfg.draft_path);
            e->dspark_tp_sharded = false;
        } else if (e->dspark) {
            if (cfg.draft_k_max == 0U) {
                e->dspark->draft_k_max = (e->tp_size > 1U) ? 6U : 4U;
            } else {
                e->dspark->draft_k_max = (cfg.draft_k_max <= DS41_BATCH_MAX - 1U) ? cfg.draft_k_max : (DS41_BATCH_MAX - 1U);
            }
            if (cfg.draft_thresh < 0.0f) {
                e->dspark->draft_thresh = (e->stats.resident_pct < 60.0) ? 0.55f : 0.50f;
            } else {
                e->dspark->draft_thresh = cfg.draft_thresh;
            }
            printf("  [DSpark Adaptive%s] draft_k_max=%u (B=%u), conf_proj=%s, thresh=%.2f\n",
                   e->dspark->tp_sharded ? " TP=2" : "",
                   e->dspark->draft_k_max, e->dspark->draft_k_max + 1U,
                   e->dspark->h_conf_proj ? "active" : "none",
                   e->dspark->draft_thresh);
        }
    }
    if (e->tp) {
        fprintf(stderr, "  [TP=2 Rank %u] Model loaded — syncing with peer rank...\n", e->tp_rank);
        if (braid_tp_barrier(e->tp) != 0) {
            fprintf(stderr, "[jaikooo-braid/ds41] TP=2 post-load barrier failed!\n");
            ds41_free(e);
            return NULL;
        }
        if (e->dspark_tp_sharded) {
            // Sync Rank 0's exact draft_k_max & draft_thresh so both ranks execute bit-identical DSpark control flow!
            struct __attribute__((packed)) { uint32_t ok; uint32_t kmax; float thresh; } dtx = {
                e->dspark ? 1U : 0U,
                e->dspark ? e->dspark->draft_k_max : 0U,
                e->dspark ? e->dspark->draft_thresh : 0.0f
            }, drx = {0};
            if (braid_tp_exchange_bytes(e->tp, &dtx, &drx, sizeof(dtx)) != 0 || !dtx.ok || !drx.ok) {
                fprintf(stderr, "[jaikooo-braid/ds41] Sharded DSpark sync failed!\n");
                ds41_free(e);
                return NULL;
            }
            if (e->tp_rank == 1U && e->dspark) {
                e->dspark->draft_k_max = drx.kmax;
                e->dspark->draft_thresh = drx.thresh;
            }
        }
        fprintf(stderr, "  [TP=2 Rank %u] Both ranks loaded & synchronized!\n", e->tp_rank);
    }
    // Wave 12D: Snapshot Slot 0 into kv_slots[0] (zero extra allocations for C=1!)
    e->active_slot = 0U;
    e->kv_slots[0].allocated = true;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        e->kv_slots[0].kv_raw[il]       = e->kv_raw[il];
        e->kv_slots[0].kv_comp[il]      = e->kv_comp[il];
        e->kv_slots[0].comp_pend_kv[il] = e->comp_pend_kv[il];
        e->kv_slots[0].comp_pend_sc[il] = e->comp_pend_sc[il];
        e->kv_slots[0].s_topk[il]       = e->s_topk[il];
    }
    e->kv_slots[0].tok_hist = e->tok_hist;
    if (e->dspark) {
        for (uint32_t dl = 0; dl < e->dspark->n_layers; dl++) e->kv_slots[0].dspark_kv[dl] = e->dspark->kv_raw[dl];
        e->kv_slots[0].dspark_kv_len = e->dspark->kv_len;
    }
    return e;
}

static void ds41_ckpt_free(ds41_ckpt_t *ck) {
    if (!ck) return;
    free(ck->kv_raw);
    free(ck->dspark_kv);
    for (uint32_t il = 0; il < DS41_MAX_LAYERS; il++) {
        free(ck->comp_pend_kv[il]);
        free(ck->comp_pend_sc[il]);
    }
    memset(ck, 0, sizeof(*ck));
}

static bool ds41_ckpt_save(ds41_engine_t *e, ds41_ckpt_t *ck, uint32_t pos, int32_t next_tok, bool has_next_tok) {
    if (!e || !ck || pos == 0U) return false;
    jko_gpu_flush_sync(e->gpu, NULL);
    size_t raw_floats = (size_t)e->n_layers * DS41_SWA * e->d_head;
    if (!ck->kv_raw) {
        ck->kv_raw = malloc(raw_floats * sizeof(float));
        if (!ck->kv_raw) return false;
    }
    size_t layer_bytes = (size_t)DS41_SWA * e->d_head * sizeof(float);
    for (uint32_t il = 0; il < e->n_layers; il++) {
        memcpy(ck->kv_raw + (size_t)il * DS41_SWA * e->d_head, e->kv_raw[il], layer_bytes);
        ck->kv_comp_len[il]   = e->kv_comp_len[il];
        ck->comp_has_pend[il] = e->comp_has_pend[il];
        ck->comp_pend_pos[il] = e->comp_pend_pos[il];
        if (e->kv_src[il] == (int32_t)il && e->comp_pend_kv[il] && e->comp_pend_sc[il]) {
            if (!ck->comp_pend_kv[il]) ck->comp_pend_kv[il] = malloc((size_t)e->d_head * sizeof(float));
            if (!ck->comp_pend_sc[il]) ck->comp_pend_sc[il] = malloc((size_t)e->d_head * sizeof(float));
            if (!ck->comp_pend_kv[il] || !ck->comp_pend_sc[il]) return false;
            if (e->comp_has_pend[il]) {
                memcpy(ck->comp_pend_kv[il], e->comp_pend_kv[il], (size_t)e->d_head * sizeof(float));
                memcpy(ck->comp_pend_sc[il], e->comp_pend_sc[il], (size_t)e->d_head * sizeof(float));
            }
        }
    }
    if (e->dspark) {
        size_t ds_floats = (size_t)e->dspark->n_layers * DS41_SWA * e->d_head;
        if (!ck->dspark_kv) {
            ck->dspark_kv = malloc(ds_floats * sizeof(float));
            if (!ck->dspark_kv) return false;
        }
        for (uint32_t dl = 0; dl < e->dspark->n_layers; dl++) {
            memcpy(ck->dspark_kv + (size_t)dl * DS41_SWA * e->d_head, e->dspark->kv_raw[dl], layer_bytes);
        }
        ck->dspark_kv_len = e->dspark->kv_len;
    }
    ck->pos = pos;
    ck->next_tok = next_tok;
    ck->has_next_tok = has_next_tok;
    return true;
}

static bool ds41_ckpt_restore(ds41_engine_t *e, const ds41_ckpt_t *ck) {
    if (!e || !ck || ck->pos == 0U || !ck->kv_raw) return false;
    jko_gpu_flush_sync(e->gpu, NULL);
    size_t layer_bytes = (size_t)DS41_SWA * e->d_head * sizeof(float);
    for (uint32_t il = 0; il < e->n_layers; il++) {
        memcpy(e->kv_raw[il], ck->kv_raw + (size_t)il * DS41_SWA * e->d_head, layer_bytes);
        e->kv_comp_len[il]   = ck->kv_comp_len[il];
        e->comp_has_pend[il] = ck->comp_has_pend[il];
        e->comp_pend_pos[il] = ck->comp_pend_pos[il];
        e->s_topk_cnt[il]    = 0;
        if (e->kv_src[il] == (int32_t)il && ck->comp_has_pend[il] &&
            ck->comp_pend_kv[il] && ck->comp_pend_sc[il] &&
            e->comp_pend_kv[il] && e->comp_pend_sc[il]) {
            memcpy(e->comp_pend_kv[il], ck->comp_pend_kv[il], (size_t)e->d_head * sizeof(float));
            memcpy(e->comp_pend_sc[il], ck->comp_pend_sc[il], (size_t)e->d_head * sizeof(float));
        }
    }
    if (e->dspark && ck->dspark_kv) {
        for (uint32_t dl = 0; dl < e->dspark->n_layers; dl++) {
            memcpy(e->dspark->kv_raw[dl], ck->dspark_kv + (size_t)dl * DS41_SWA * e->d_head, layer_bytes);
        }
        e->dspark->kv_len = ck->dspark_kv_len;
    }
    jko_gpu_invalidate_gl2(e->gpu);
    return true;
}

static void ds41_free_slot_storage(ds41_engine_t *e, uint32_t sl) {
    if (!e || sl == 0U || sl >= DS41_MAX_SLOTS) return;
    ds41_ckpt_free(&e->kv_slots[sl].ckpt_sys);
    ds41_ckpt_free(&e->kv_slots[sl].ckpt_prev);
    ds41_ckpt_free(&e->kv_slots[sl].ckpt_prev2);
    for (uint32_t il = 0; il < e->n_layers; il++) {
        if (e->gpu) {
            if (e->kv_slots[sl].kv_raw[il])       jko_gpu_free(e->gpu, e->kv_slots[sl].kv_raw[il]);
            if (e->kv_slots[sl].kv_comp[il])      jko_gpu_free(e->gpu, e->kv_slots[sl].kv_comp[il]);
            if (e->kv_slots[sl].s_topk[il])       jko_gpu_free(e->gpu, e->kv_slots[sl].s_topk[il]);
            if (e->kv_slots[sl].comp_pend_kv[il]) jko_gpu_free(e->gpu, e->kv_slots[sl].comp_pend_kv[il]);
            if (e->kv_slots[sl].comp_pend_sc[il]) jko_gpu_free(e->gpu, e->kv_slots[sl].comp_pend_sc[il]);
        }
    }
    free(e->kv_slots[sl].tok_hist);
    if (e->dspark && e->gpu) {
        for (uint32_t dl = 0; dl < e->dspark->n_layers; dl++) {
            if (e->kv_slots[sl].dspark_kv[dl]) jko_gpu_free(e->gpu, e->kv_slots[sl].dspark_kv[dl]);
        }
    }
    memset(&e->kv_slots[sl], 0, sizeof(e->kv_slots[sl]));
}

static int ds41_switch_slot_local(ds41_engine_t *e, uint32_t slot_id) {
    if (!e || slot_id >= DS41_MAX_SLOTS) return -1;
    if (slot_id == e->active_slot) return 0;
    uint32_t prev = e->active_slot;
    if (!e->kv_slots[slot_id].allocated) {
        bool ok = true;
        for (uint32_t il = 0; il < e->n_layers && ok; il++) {
            e->kv_slots[slot_id].kv_raw[il] = ds41_alloc_cached(e, (size_t)DS41_SWA * e->d_head * sizeof(float));
            e->kv_slots[slot_id].s_topk[il] = jko_gpu_alloc_uma(e->gpu, DS41_TOPK_COMP * sizeof(int32_t));
            if (!e->kv_slots[slot_id].kv_raw[il] || !e->kv_slots[slot_id].s_topk[il]) ok = false;
            if (ok && e->kv_src[il] == (int32_t)il) {
                e->kv_slots[slot_id].kv_comp[il]      = ds41_alloc_cached(e, (size_t)e->max_ctx * (e->d_head + e->idx_dim) * sizeof(float));
                e->kv_slots[slot_id].comp_pend_kv[il] = ds41_alloc_cached(e, (size_t)e->d_head * sizeof(float));
                e->kv_slots[slot_id].comp_pend_sc[il] = ds41_alloc_cached(e, (size_t)e->d_head * sizeof(float));
                if (!e->kv_slots[slot_id].kv_comp[il] || !e->kv_slots[slot_id].comp_pend_kv[il] ||
                    !e->kv_slots[slot_id].comp_pend_sc[il]) ok = false;
            }
        }
        if (ok) {
            e->kv_slots[slot_id].tok_hist = calloc(e->max_ctx, sizeof(int32_t));
            if (!e->kv_slots[slot_id].tok_hist) ok = false;
        }
        if (ok && e->dspark) {
            for (uint32_t dl = 0; dl < e->dspark->n_layers && ok; dl++) {
                e->kv_slots[slot_id].dspark_kv[dl] = ds41_alloc_cached(e, (size_t)(DS41_SWA + DS41_BATCH_MAX) * e->d_head * sizeof(float));
                if (!e->kv_slots[slot_id].dspark_kv[dl]) ok = false;
            }
        }
        if (!ok) {
            fprintf(stderr, "[jaikooo-braid/ds41] OOM allocating KV slot %u (rolling back cleanly; active slot remains %u)\n",
                    slot_id, prev);
            ds41_free_slot_storage(e, slot_id);
            return -1;
        }
        e->kv_slots[slot_id].allocated = true;
    }
    for (uint32_t il = 0; il < e->n_layers; il++) {
        e->kv_slots[prev].kv_raw[il]        = e->kv_raw[il];
        e->kv_slots[prev].kv_comp[il]       = e->kv_comp[il];
        e->kv_slots[prev].kv_comp_len[il]   = e->kv_comp_len[il];
        e->kv_slots[prev].comp_pend_kv[il]  = e->comp_pend_kv[il];
        e->kv_slots[prev].comp_pend_sc[il]  = e->comp_pend_sc[il];
        e->kv_slots[prev].comp_has_pend[il] = e->comp_has_pend[il];
        e->kv_slots[prev].comp_pend_pos[il] = e->comp_pend_pos[il];
        e->kv_slots[prev].s_topk[il]        = e->s_topk[il];
        e->kv_slots[prev].s_topk_cnt[il]    = e->s_topk_cnt[il];
    }
    e->kv_slots[prev].tok_hist = e->tok_hist;
    if (e->dspark) {
        for (uint32_t dl = 0; dl < e->dspark->n_layers; dl++) e->kv_slots[prev].dspark_kv[dl] = e->dspark->kv_raw[dl];
        e->kv_slots[prev].dspark_kv_len = e->dspark->kv_len;
    }
    for (uint32_t il = 0; il < e->n_layers; il++) {
        e->kv_raw[il]        = e->kv_slots[slot_id].kv_raw[il];
        e->kv_comp[il]       = e->kv_slots[slot_id].kv_comp[il];
        e->kv_comp_len[il]   = e->kv_slots[slot_id].kv_comp_len[il];
        e->comp_pend_kv[il]  = e->kv_slots[slot_id].comp_pend_kv[il];
        e->comp_pend_sc[il]  = e->kv_slots[slot_id].comp_pend_sc[il];
        e->comp_has_pend[il] = e->kv_slots[slot_id].comp_has_pend[il];
        e->comp_pend_pos[il] = e->kv_slots[slot_id].comp_pend_pos[il];
        e->s_topk[il]        = e->kv_slots[slot_id].s_topk[il];
        e->s_topk_cnt[il]    = e->kv_slots[slot_id].s_topk_cnt[il];
    }
    e->tok_hist = e->kv_slots[slot_id].tok_hist;
    if (e->dspark) {
        for (uint32_t dl = 0; dl < e->dspark->n_layers; dl++) e->dspark->kv_raw[dl] = e->kv_slots[slot_id].dspark_kv[dl];
        e->dspark->kv_len = e->kv_slots[slot_id].dspark_kv_len;
    }
    e->active_slot = slot_id;
    return 0;
}

int ds41_switch_slot(ds41_engine_t *e, uint32_t slot_id) {
    if (!e || slot_id >= DS41_MAX_SLOTS) return -1;
    if (slot_id == e->active_slot) return 0;
    uint32_t prev = e->active_slot;
    bool need_sync = !e->kv_slots[slot_id].allocated;
    if (e->tp && e->tp_rank == 0U) {
        braid_tp_msg_t m = { .cmd = TP_CMD_SWITCH_SLOT, .flags = need_sync ? 1U : 0U, .extra = slot_id };
        if (braid_tp_send_cmd(e->tp, &m) != 0) return -1;
    }
    int rc = ds41_switch_slot_local(e, slot_id);
    if (e->tp && need_sync) {
        uint8_t tx_ok = (rc == 0) ? 1U : 0U, rx_ok = 0U;
        if (braid_tp_exchange_bytes(e->tp, &tx_ok, &rx_ok, 1) != 0 || !tx_ok || !rx_ok) {
            if (rc == 0) ds41_switch_slot_local(e, prev);
            return -1;
        }
    }
    return rc;
}

void ds41_set_sampler(ds41_engine_t *e, const ds41_sampler_cfg_t *s) {
    if (!e || !s) return;
    e->sampler = *s;
    if (e->sampler.top_p <= 0.0f) e->sampler.top_p = 1.0f;
    if (e->sampler.seed != 0ULL) e->rng_state = e->sampler.seed;
    else if (e->rng_state == 0ULL) e->rng_state = jko_now_ns() ^ 0x9E3779B97F4A7C15ULL;
}

void ds41_reset_kv(ds41_engine_t *e) {
    if (!e) return;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        e->kv_comp_len[il]   = 0;
        e->comp_has_pend[il] = false;
        e->s_topk_cnt[il]    = 0;
    }
    if (e->dspark) e->dspark->kv_len = 0;
    if (e->active_slot < DS41_MAX_SLOTS) {
        e->kv_slots[e->active_slot].kv_valid_len   = 0;
        e->kv_slots[e->active_slot].ckpt_sys.pos   = 0;
        e->kv_slots[e->active_slot].ckpt_prev.pos  = 0;
        e->kv_slots[e->active_slot].ckpt_prev2.pos = 0;
    }
}

void ds41_reset_all_slots(ds41_engine_t *e) {
    if (!e) return;
    uint32_t orig = e->active_slot;
    for (uint32_t sl = 0U; sl < DS41_MAX_SLOTS; sl++) {
        if (!e->kv_slots[sl].allocated) continue;
        if (ds41_switch_slot(e, sl) == 0) {
            if (e->tp && e->tp_rank == 0U) {
                braid_tp_msg_t m = { .cmd = TP_CMD_RESET_KV };
                braid_tp_send_cmd(e->tp, &m);
            }
            ds41_reset_kv(e);
        }
    }
    if (orig < DS41_MAX_SLOTS && e->kv_slots[orig].allocated) ds41_switch_slot(e, orig);
}

// Hand Tier-1 blocks back to the OS when other programs need the RAM; their experts stream from NVMe instead.
// Call only between ds41_session_step() calls: no dispatch may still reference an expert.
size_t ds41_relieve_memory(ds41_engine_t *e) {
    if (!e || e->mem_headroom_kib == 0 || e->tp_size != 1U) return 0;
    uint64_t now = jko_now_ns();
    if (now - e->mem_check_ns < 250000000ULL) return 0;
    e->mem_check_ns = now;
    size_t avail = braid_mem_avail_kib();
    if (!braid_mem_must_shed(avail, e->mem_headroom_kib)) return 0;

    jko_gpu_flush_sync(e->gpu, NULL);
    size_t freed = 0;
    while (avail < e->mem_headroom_kib) {
        // Give up the least-used block. Later blocks were filled with colder experts, so they win ties.
        size_t   best = SIZE_MAX;
        uint64_t best_hits = UINT64_MAX;
        for (size_t a = e->t1_exp_lo; a < e->t1_exp_hi; a++) {
            if (!e->t1_arenas[a]) continue;
            uintptr_t lo = (uintptr_t)e->t1_arenas[a], hi = lo + e->t1_arena_bytes[a];
            uint64_t hits = 0;
            for (uint32_t il = 0; il < e->n_layers; il++) {
                for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                    const ds41_expert_loc_t *el = &e->layers[il].experts[ex];
                    uintptr_t p = (uintptr_t)el->gate_gpu;
                    if (el->tier == 2 && p >= lo && p < hi) hits += el->hit_cnt;
                }
            }
            if (hits <= best_hits) { best_hits = hits; best = a; }
        }
        if (best == SIZE_MAX) break;
        uintptr_t lo = (uintptr_t)e->t1_arenas[best], hi = lo + e->t1_arena_bytes[best];
        for (uint32_t il = 0; il < e->n_layers; il++) {
            for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                ds41_expert_loc_t *el = &e->layers[il].experts[ex];
                uintptr_t p = (uintptr_t)el->gate_gpu;
                if (el->tier != 2 || p < lo || p >= hi) continue;
                el->tier = 0;
                el->gate_gpu = el->up_gpu = el->down_gpu = NULL;
                e->total_experts_resident--;
                e->total_experts_nvme++;
            }
        }
        braid_hsa_free(e->t1_arenas[best]);
        e->t1_arenas[best] = NULL;
        freed += e->t1_arena_bytes[best];
        avail += e->t1_arena_bytes[best] >> 10; // count it now; the next check re-reads the real value
    }
    if (freed > 0) {
        e->stats.resident_pct = 100.0 * (double)e->total_experts_resident /
                                (double)(e->total_experts_resident + e->total_experts_nvme);
        e->stats.vram_gib -= (double)freed / (double)(1ULL << 30);
        printf("  [RAM-Safe] Low memory: released %.1f GiB of Tier-1; %.1f%% of experts resident, the rest stream from NVMe\n",
               (double)freed / (double)(1ULL << 30), e->stats.resident_pct);
        fflush(stdout);
    }
    return freed;
}

uint32_t ds41_max_ctx(const ds41_engine_t *e) {
    return e ? e->max_ctx : 0U;
}

void ds41_free(ds41_engine_t *e) {
    if (!e) return;
    if (e->gpu) jko_gpu_flush_sync(e->gpu, NULL);
    if (e->eng_bg_active) { pthread_join(e->eng_bg_thr, NULL); e->eng_bg_active = false; }
    if (e->tp) {
        if (e->tp_rank == 0U) {
            braid_tp_msg_t qm = { .cmd = TP_CMD_QUIT };
            braid_tp_send_cmd(e->tp, &qm);
        }
        braid_tp_close(e->tp);
    }
    // Restore Slot 0 pointers so existing cleanup frees Slot 0 cleanly, then free lazily-allocated Slots 1..3!
    if (e->kv_slots[0].allocated) ds41_switch_slot_local(e, 0U);
    ds41_ckpt_free(&e->kv_slots[0].ckpt_sys);
    ds41_ckpt_free(&e->kv_slots[0].ckpt_prev);
    ds41_ckpt_free(&e->kv_slots[0].ckpt_prev2);
    for (uint32_t sl = 1U; sl < DS41_MAX_SLOTS; sl++) {
        if (!e->kv_slots[sl].allocated) continue;
        ds41_free_slot_storage(e, sl);
    }
    for (uint32_t il = 0; il < e->n_layers; il++) {
        if (e->gpu) {
            if (e->kv_raw[il])  jko_gpu_free(e->gpu, e->kv_raw[il]);
            if (e->kv_comp[il]) jko_gpu_free(e->gpu, e->kv_comp[il]);
            if (e->s_topk[il])  jko_gpu_free(e->gpu, e->s_topk[il]);
            if (e->comp_pend_kv[il]) jko_gpu_free(e->gpu, e->comp_pend_kv[il]);
            if (e->comp_pend_sc[il]) jko_gpu_free(e->gpu, e->comp_pend_sc[il]);
            if (e->rb_comp_pend_kv[il]) jko_gpu_free(e->gpu, e->rb_comp_pend_kv[il]);
            if (e->rb_comp_pend_sc[il]) jko_gpu_free(e->gpu, e->rb_comp_pend_sc[il]);
        }
        free(e->rb_kv_raw[il]);
        free(e->layers[il].h_exp_probs_b);
        free(e->layers[il].h_engram_gate);
    }
    if (e->dspark) {
        ds41_dspark_t *ds = e->dspark;
        for (uint32_t dl = 0; dl < ds->n_layers; dl++) {
            if (e->gpu && ds->kv_raw[dl]) jko_gpu_free(e->gpu, ds->kv_raw[dl]);
            free(ds->layers[dl].h_exp_probs_b);
        }
        if (e->gpu) {
            if (ds->d_inp_g) jko_gpu_free(e->gpu, ds->d_inp_g);
            if (ds->d_markov_x) jko_gpu_free(e->gpu, ds->d_markov_x);
            if (ds->d_conf_proj_f32) jko_gpu_free(e->gpu, ds->d_conf_proj_f32);
            if (ds->d_conf_out) jko_gpu_free(e->gpu, ds->d_conf_out);
            if (ds->d_top2_idx) jko_gpu_free(e->gpu, ds->d_top2_idx);
            if (ds->d_top2_val) jko_gpu_free(e->gpu, ds->d_top2_val);
        }
        free(ds->d_mask_embd);
        free(ds->h_markov_w1);
        free(ds->h_conf_proj);
        free(ds);
    }
    if (e->nvme_stage) braid_hsa_free(e->nvme_stage);
    free(e->engram_raw_buf);
    free(e->s_prob_p);
    for (int qi = 0; qi < DS41_BATCH_MAX - 1; qi++) free(e->s_prob_q[qi]);
    free(e->tok_hist);
    free(e->engram_token_map);
    if (e->gpu) {
        jko_gpu_free(e->gpu, e->s_inpL);       jko_gpu_free(e->gpu, e->s_inpL_next);
        jko_gpu_free(e->gpu, e->s_cur);        jko_gpu_free(e->gpu, e->s_norm);
        jko_gpu_free(e->gpu, e->s_flat_norm);  jko_gpu_free(e->gpu, e->s_qr);
        jko_gpu_free(e->gpu, e->s_q);          jko_gpu_free(e->gpu, e->s_kv);
        jko_gpu_free(e->gpu, e->s_attn_out);   jko_gpu_free(e->gpu, e->s_oa);
        jko_gpu_free(e->gpu, e->s_ob);         jko_gpu_free(e->gpu, e->s_iq);
        jko_gpu_free(e->gpu, e->s_iw);         jko_gpu_free(e->gpu, e->s_idx_scores);
        jko_gpu_free(e->gpu, e->s_router);     jko_gpu_free(e->gpu, e->s_gate);
        jko_gpu_free(e->gpu, e->s_up);         jko_gpu_free(e->gpu, e->s_mid);
        jko_gpu_free(e->gpu, e->s_ffn_out);    jko_gpu_free(e->gpu, e->s_ffn_slots);
        jko_gpu_free(e->gpu, e->s_hc_post);
        jko_gpu_free(e->gpu, e->s_hc_comb);    jko_gpu_free(e->gpu, e->s_hc_mixes);
        jko_gpu_free(e->gpu, e->s_hc_pre_prev);jko_gpu_free(e->gpu, e->s_hc_attn_pre);
        jko_gpu_free(e->gpu, e->s_hc_ffn_pre); jko_gpu_free(e->gpu, e->s_hc_ffn_post);
        jko_gpu_free(e->gpu, e->s_hc_ffn_comb);jko_gpu_free(e->gpu, e->s_comp_v);
        jko_gpu_free(e->gpu, e->s_comp_s);     jko_gpu_free(e->gpu, e->s_comp_ik);
        jko_gpu_free(e->gpu, e->s_engram_rows);jko_gpu_free(e->gpu, e->s_engram_kv);
        jko_gpu_free(e->gpu, e->s_logits);     jko_gpu_free(e->gpu, e->d_luts);
        jko_gpu_free(e->gpu, e->s_inpL_b);     jko_gpu_free(e->gpu, e->s_inpL_next_b);
        jko_gpu_free(e->gpu, e->s_cur_b);      jko_gpu_free(e->gpu, e->s_norm_b);
        jko_gpu_free(e->gpu, e->s_qr_b);       jko_gpu_free(e->gpu, e->s_q_b);
        jko_gpu_free(e->gpu, e->s_kv_b);       jko_gpu_free(e->gpu, e->s_attn_out_b);
        jko_gpu_free(e->gpu, e->s_oa_b);       jko_gpu_free(e->gpu, e->s_ob_b);
        jko_gpu_free(e->gpu, e->s_router_b);   jko_gpu_free(e->gpu, e->s_gate_b);
        jko_gpu_free(e->gpu, e->s_up_b);       jko_gpu_free(e->gpu, e->s_mid_b);
        jko_gpu_free(e->gpu, e->s_ffn_out_b);  jko_gpu_free(e->gpu, e->s_hc_pre_prev_b);
        jko_gpu_free(e->gpu, e->s_hc_attn_pre_b); jko_gpu_free(e->gpu, e->s_hc_attn_post_b);
        jko_gpu_free(e->gpu, e->s_hc_attn_comb_b);jko_gpu_free(e->gpu, e->s_hc_ffn_pre_b);
        jko_gpu_free(e->gpu, e->s_hc_ffn_post_b); jko_gpu_free(e->gpu, e->s_hc_ffn_comb_b);
        jko_gpu_free(e->gpu, e->s_logits_b);   jko_gpu_free(e->gpu, e->s_argmax_out);
        jko_gpu_free(e->gpu, e->s_moe_ptrs);   jko_gpu_free(e->gpu, e->s_mhit_out);
        jko_gpu_free(e->gpu, e->s_mhit_masks); jko_gpu_free(e->gpu, e->s_norm_f16_b);
        jko_gpu_free(e->gpu, e->s_mid_f16_b);  jko_gpu_free(e->gpu, e->s_swa_lin);
        jko_gpu_free(e->gpu, e->s_kv_tree);    jko_gpu_free(e->gpu, e->s_topk_b);
        jko_gpu_free(e->gpu, e->s_engram_rows_b);
        jko_gpu_free(e->gpu, e->s_engram_kv_b);jko_gpu_free(e->gpu, e->s_feat15360_b);
        jko_gpu_free(e->gpu, e->s_const_quarter); jko_gpu_free(e->gpu, e->s_comp_v_b);
        jko_gpu_free(e->gpu, e->s_comp_s_b);
        jko_gpu_free(e->gpu, e->s_mla_part_ml); jko_gpu_free(e->gpu, e->s_mla_part_o);
        jko_gpu_free(e->gpu, e->s_topk_batch);  jko_gpu_free(e->gpu, e->s_iq_b);
        jko_gpu_free(e->gpu, e->s_iw_b);
        if (e->tp_tx_q8) jko_gpu_free(e->gpu, e->tp_tx_q8);
        if (e->pf_ready) {
            jko_gpu_free(e->gpu, e->p_inpL);         jko_gpu_free(e->gpu, e->p_inpL_next);
            jko_gpu_free(e->gpu, e->p_norm);         jko_gpu_free(e->gpu, e->p_qr);
            jko_gpu_free(e->gpu, e->p_q);            jko_gpu_free(e->gpu, e->p_kv);
            jko_gpu_free(e->gpu, e->p_attn_out);     jko_gpu_free(e->gpu, e->p_oa);
            jko_gpu_free(e->gpu, e->p_ob);           jko_gpu_free(e->gpu, e->p_ob_alt);
            jko_gpu_free(e->gpu, e->p_router);
            jko_gpu_free(e->gpu, e->p_ffn_out);      jko_gpu_free(e->gpu, e->p_hc_mixes);
            jko_gpu_free(e->gpu, e->p_hc_pre_prev);  jko_gpu_free(e->gpu, e->p_hc_attn_pre);
            jko_gpu_free(e->gpu, e->p_hc_attn_post); jko_gpu_free(e->gpu, e->p_hc_attn_comb);
            jko_gpu_free(e->gpu, e->p_hc_ffn_pre);   jko_gpu_free(e->gpu, e->p_hc_ffn_post);
            jko_gpu_free(e->gpu, e->p_hc_ffn_comb);  jko_gpu_free(e->gpu, e->p_engram_rows);
            jko_gpu_free(e->gpu, e->p_engram_kv);    jko_gpu_free(e->gpu, e->p_feat15360);
            jko_gpu_free(e->gpu, e->p_comp_v);       jko_gpu_free(e->gpu, e->p_comp_s);
            jko_gpu_free(e->gpu, e->p_comp_blend);   jko_gpu_free(e->gpu, e->p_comp_ik);
            jko_gpu_free(e->gpu, e->p_iq);           jko_gpu_free(e->gpu, e->p_iw);
            jko_gpu_free(e->gpu, e->p_topk_arr);
            if (e->p_idx_scores) jko_gpu_free(e->gpu, e->p_idx_scores);
            jko_gpu_free(e->gpu, e->p_gate_sh);      jko_gpu_free(e->gpu, e->p_up_sh);
            jko_gpu_free(e->gpu, e->p_mid_sh);       jko_gpu_free(e->gpu, e->p_exp_gate);
            jko_gpu_free(e->gpu, e->p_exp_up);       jko_gpu_free(e->gpu, e->p_exp_mid);
            jko_gpu_free(e->gpu, e->p_exp_out);      jko_gpu_free(e->gpu, e->p_exp_w);
            jko_gpu_free(e->gpu, e->p_norm_f16);     jko_gpu_free(e->gpu, e->p_mid_f16);
            jko_gpu_free(e->gpu, e->p_x_f16);        jko_gpu_free(e->gpu, e->p_exp_mid_f16);
            jko_gpu_free(e->gpu, e->p_norm_i8);      jko_gpu_free(e->gpu, e->p_norm_sc);
            jko_gpu_free(e->gpu, e->p_norm_sum_f16); jko_gpu_free(e->gpu, e->p_x_i8);
            jko_gpu_free(e->gpu, e->p_x_sc);         jko_gpu_free(e->gpu, e->p_x_sum_f16);
            jko_gpu_free(e->gpu, e->p_moe_descs);
            jko_gpu_free(e->gpu, e->p_tok_idx);      jko_gpu_free(e->gpu, e->p_moe_ptrs);
            if (e->p_logits_ver) jko_gpu_free(e->gpu, e->p_logits_ver);
            if (e->p_argmax_out) jko_gpu_free(e->gpu, e->p_argmax_out);
            for (uint32_t il = 0; il < e->n_layers; il++) {
                if (e->rb_pf_comp_v[il]) jko_gpu_free(e->gpu, e->rb_pf_comp_v[il]);
                if (e->rb_pf_comp_s[il]) jko_gpu_free(e->gpu, e->rb_pf_comp_s[il]);
            }
            free(e->p_engram_raw);
        }
    }
    for (size_t i = 0; i < e->n_t1_arenas; i++) braid_hsa_free(e->t1_arenas[i]);
    for (size_t i = 0; i < e->n_t0_arenas; i++) braid_hsa_free(e->t0_arenas[i]);
    if (e->gpu) jko_gpu_shutdown(e->gpu);
    if (e->tok) jko_tokenizer_free(e->tok);
    jko_gguf_close(&e->gguf0);
    for (uint32_t ei = 0; ei < DS41_ENGRAM_MAX; ei++) {
        if (e->engram_uring[ei]) braid_uring_close(e->engram_uring[ei]);
    }
    free(e->eng_cache);
    for (uint32_t i = 0; i < e->n_shards; i++) {
        braid_uring_close(e->shards[i].uring);
        if (e->shards[i].fd >= 0) close(e->shards[i].fd);
    }
    free(e);
}

// ---------- Exact Helpers (Q5_K row embed, IQ4_NL Engram, RoPE/YaRN, mHC Sinkhorn-20) ----------
static inline void get_sc_mn_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (uint8_t)((q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)); *m = (uint8_t)((q[j+4] >> 4) | ((q[j] >> 6) << 4)); }
}

static void dequant_q5k_row(const uint8_t *src, float *dst, uint32_t n) {
    uint32_t nb = n / 256;
    for (uint32_t i = 0; i < nb; i++) {
        const ds41_block_q5_k_t *b = (const ds41_block_q5_k_t *)(src + (size_t)i * 176);
        float d = ds41_fp16_to_f32(b->d), mn = ds41_fp16_to_f32(b->dmin);
        const uint8_t *ql = b->qs, *qh = b->qh;
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_sc_mn_k4(is, b->scales, &sc, &m); float d1 = d * sc, m1 = mn * m;
            get_sc_mn_k4(is + 1, b->scales, &sc, &m); float d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; l++) dst[i*256 + j + l]      = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) dst[i*256 + j + 32 + l] = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

static void dequant_iq4nl_row(const uint8_t *src, float *dst, uint32_t n) {
    uint32_t nb = n / 32;
    for (uint32_t i = 0; i < nb; i++) {
        const ds41_block_iq4_nl_t *b = (const ds41_block_iq4_nl_t *)(src + (size_t)i * 18);
        float d = ds41_fp16_to_f32(b->d);
        for (int j = 0; j < 16; j++) {
            dst[i * 32 + j]      = d * (float)ds41_kvalues_iq4nl[b->qs[j] & 0xF];
            dst[i * 32 + j + 16] = d * (float)ds41_kvalues_iq4nl[b->qs[j] >> 4];
        }
    }
}

static void dispatch_gemv(ds41_engine_t *e, const ds41_gpu_tensor_t *W, const float *x, float *y,
                          uint32_t M, uint32_t K, float scale, uint32_t add_flag, bool barrier) {
    uint32_t grid = ((M + 3U) / 4U) * 128U;
    ka_gemv_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                     M, K, scale, add_flag };
    const jko_kernel_t *kern = (W->ggml_type == GGML_T_JKO_D4) ? &e->k_d4 :
                               (W->ggml_type == GGML_T_Q5_K)   ? &e->k_q5k :
                               (W->ggml_type == GGML_T_Q8_0)   ? &e->k_q8_0 :
                               (W->ggml_type == GGML_T_F32)    ? &e->k_f32  :
                               (W->ggml_type == GGML_T_F16)    ? &e->k_f16  : &e->k_bf16;
    jko_gpu_enqueue_ex(e->gpu, kern, &ka, sizeof(ka), grid, 128, barrier);
}

static void dispatch_expert_gemv(ds41_engine_t *e, uint32_t qtype, const void *W_ptr, const float *x, float *y,
                                 uint32_t M, uint32_t K, float scale, uint32_t add_flag, bool barrier) {
    uint32_t grid = ((M + 3U) / 4U) * 128U;
    ka_iq_t ka = { (uint64_t)(uintptr_t)W_ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                   (uint64_t)(uintptr_t)e->d_luts, M, K, scale, add_flag };
    const jko_kernel_t *kern = (qtype == GGML_T_IQ1_M)   ? &e->k_iq1m :
                               (qtype == GGML_T_IQ2_XXS) ? &e->k_iq2xxs : &e->k_iq2xs;
    jko_gpu_enqueue_ex(e->gpu, kern, &ka, sizeof(ka), grid, 128, barrier);
}

static void dispatch_gpu_copy(ds41_engine_t *e, void *dst, const void *src, size_t nbytes, bool barrier) {
    uint32_t n_u32 = (uint32_t)(nbytes >> 2);
    if (n_u32 == 0) return;
    struct __attribute__((packed)) { uint64_t s, d; uint32_t n; } ka = {
        (uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst, n_u32
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_copy_u32, &ka, sizeof(ka), ((n_u32 + 255U) / 256U) * 256U, 256U, barrier);
}

static void dispatch_f32_to_f16(ds41_engine_t *e, const float *src, uint16_t *dst, uint32_t n_elems, bool barrier) {
    uint32_t n4 = n_elems >> 2;
    if (n4 == 0) return;
    struct __attribute__((packed)) { uint64_t s, d; uint32_t n4; } ka = {
        (uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst, n4
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_f32_to_f16, &ka, sizeof(ka), ((n4 + 255U) / 256U) * 256U, 256U, barrier);
}

static void dispatch_q5k_gu_swiglu_b5(ds41_engine_t *e, const void *Wg, const void *Wu, const float *x, float *mid,
                                      uint32_t M, uint32_t K, uint32_t B, float limit, bool barrier) {
    struct __attribute__((packed)) { uint64_t Wg, Wu, x, mid; uint32_t M, K, B; float lim; } ka = {
        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)mid,
        M, K, B, limit
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_gu_b5, &ka, sizeof(ka), ((M + 3U) / 4U) * 128U, 128U, barrier);
}

static void dispatch_iq_gu_swiglu_f16x(ds41_engine_t *e, int qi, const void *Wg, const void *Wu,
                                       const uint16_t *x_f16, uint16_t *mid_f16, uint32_t M, uint32_t K,
                                       uint32_t mask, float limit, bool barrier) {
    bool use_lds = (qi == 1 || qi == 2);
    uint32_t grid4  = ((M + 3U) / 4U) * 128U;
    uint32_t grid16 = ((M + 15U) / 16U) * 128U;
    uint32_t grid   = use_lds ? grid16 : grid4;
    int pop = __builtin_popcount(mask);
    if (pop == 2) {
        uint32_t b0 = (uint32_t)__builtin_ctz(mask);
        uint32_t b1 = (uint32_t)__builtin_ctz(mask & (mask - 1U));
        struct __attribute__((packed)) { uint64_t Wg, Wu, x0, x1, m0, m1, l; uint32_t M, K; float lim; } ka2 = {
            (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu,
            (uint64_t)(uintptr_t)(x_f16 + (size_t)b0 * K), (uint64_t)(uintptr_t)(x_f16 + (size_t)b1 * K),
            (uint64_t)(uintptr_t)(mid_f16 + (size_t)b0 * M), (uint64_t)(uintptr_t)(mid_f16 + (size_t)b1 * M),
            (uint64_t)(uintptr_t)e->d_luts, M, K, limit
        };
        const jko_kernel_t *k2 = use_lds ? &e->k_gu_b2_lds[qi] : &e->k_gu_b2_f16[qi];
        jko_gpu_enqueue_ex(e->gpu, k2, &ka2, sizeof(ka2), grid, 128U, barrier);
    } else if (pop == 3) {
        uint32_t m0 = mask;
        uint32_t b0 = (uint32_t)__builtin_ctz(m0); m0 &= (m0 - 1U);
        uint32_t b1 = (uint32_t)__builtin_ctz(m0); m0 &= (m0 - 1U);
        uint32_t b2 = (uint32_t)__builtin_ctz(m0);
        struct __attribute__((packed)) { uint64_t Wg, Wu, x0, x1, x2, m0, m1, m2, l; uint32_t M, K; float lim; } ka3 = {
            (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu,
            (uint64_t)(uintptr_t)(x_f16 + (size_t)b0 * K), (uint64_t)(uintptr_t)(x_f16 + (size_t)b1 * K), (uint64_t)(uintptr_t)(x_f16 + (size_t)b2 * K),
            (uint64_t)(uintptr_t)(mid_f16 + (size_t)b0 * M), (uint64_t)(uintptr_t)(mid_f16 + (size_t)b1 * M), (uint64_t)(uintptr_t)(mid_f16 + (size_t)b2 * M),
            (uint64_t)(uintptr_t)e->d_luts, M, K, limit
        };
        const jko_kernel_t *k3 = use_lds ? &e->k_gu_b3_lds[qi] : &e->k_gu_b3_f16[qi];
        jko_gpu_enqueue_ex(e->gpu, k3, &ka3, sizeof(ka3), grid, 128U, barrier);
    } else if ((mask & ~31U) != 0U || use_lds) {
        struct __attribute__((packed)) { uint64_t Wg, Wu, x, m, l; uint32_t M, K, mask; float lim; } ka7 = {
            (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu, (uint64_t)(uintptr_t)x_f16,
            (uint64_t)(uintptr_t)mid_f16, (uint64_t)(uintptr_t)e->d_luts, M, K, mask, limit
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gu_b7_f16[qi], &ka7, sizeof(ka7), grid, 128U, barrier);
    } else {
        struct __attribute__((packed)) { uint64_t Wg, Wu, x, m, l; uint32_t M, K, mask; float lim; } ka5 = {
            (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu, (uint64_t)(uintptr_t)x_f16,
            (uint64_t)(uintptr_t)mid_f16, (uint64_t)(uintptr_t)e->d_luts, M, K, mask, limit
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gu_b5_f16[qi], &ka5, sizeof(ka5), grid4, 128U, barrier);
    }
}

static void dispatch_iq_down_f16x(ds41_engine_t *e, int qi, const void *W, const uint16_t *mid_f16, float *y,
                                  uint32_t M, uint32_t K, uint32_t mask, const float *w, uint32_t add_flag, bool barrier) {
    bool use_lds = (qi == 1 || qi == 2);
    uint32_t grid4  = ((M + 3U) / 4U) * 128U;
    uint32_t grid16 = ((M + 15U) / 16U) * 128U;
    uint32_t grid   = use_lds ? grid16 : grid4;
    int pop = __builtin_popcount(mask);
    if (pop == 2) {
        uint32_t b0 = (uint32_t)__builtin_ctz(mask);
        uint32_t b1 = (uint32_t)__builtin_ctz(mask & (mask - 1U));
        struct __attribute__((packed)) { uint64_t W, x0, x1, y0, y1, l; uint32_t M, K; float w0, w1; uint32_t add; } ka2 = {
            (uint64_t)(uintptr_t)W,
            (uint64_t)(uintptr_t)(mid_f16 + (size_t)b0 * K), (uint64_t)(uintptr_t)(mid_f16 + (size_t)b1 * K),
            (uint64_t)(uintptr_t)(y + (size_t)b0 * M), (uint64_t)(uintptr_t)(y + (size_t)b1 * M),
            (uint64_t)(uintptr_t)e->d_luts, M, K, w[b0], w[b1], add_flag
        };
        const jko_kernel_t *k2 = use_lds ? &e->k_iq_b2_lds[qi] : &e->k_iq_b2_f16[qi];
        jko_gpu_enqueue_ex(e->gpu, k2, &ka2, sizeof(ka2), grid, 128U, barrier);
    } else if (pop == 3) {
        uint32_t m0 = mask;
        uint32_t b0 = (uint32_t)__builtin_ctz(m0); m0 &= (m0 - 1U);
        uint32_t b1 = (uint32_t)__builtin_ctz(m0); m0 &= (m0 - 1U);
        uint32_t b2 = (uint32_t)__builtin_ctz(m0);
        struct __attribute__((packed)) { uint64_t W, x0, x1, x2, y0, y1, y2, l; uint32_t M, K; float w0, w1, w2; uint32_t add; } ka3 = {
            (uint64_t)(uintptr_t)W,
            (uint64_t)(uintptr_t)(mid_f16 + (size_t)b0 * K), (uint64_t)(uintptr_t)(mid_f16 + (size_t)b1 * K), (uint64_t)(uintptr_t)(mid_f16 + (size_t)b2 * K),
            (uint64_t)(uintptr_t)(y + (size_t)b0 * M), (uint64_t)(uintptr_t)(y + (size_t)b1 * M), (uint64_t)(uintptr_t)(y + (size_t)b2 * M),
            (uint64_t)(uintptr_t)e->d_luts, M, K, w[b0], w[b1], w[b2], add_flag
        };
        const jko_kernel_t *k3 = use_lds ? &e->k_iq_b3_lds[qi] : &e->k_iq_b3_f16[qi];
        jko_gpu_enqueue_ex(e->gpu, k3, &ka3, sizeof(ka3), grid, 128U, barrier);
    } else if ((mask & ~31U) != 0U || use_lds) {
        struct __attribute__((packed)) { uint64_t W, x, y, l; uint32_t M, K, mask; float w0, w1, w2, w3, w4, w5, w6; uint32_t add; } ka7 = {
            (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)mid_f16, (uint64_t)(uintptr_t)y,
            (uint64_t)(uintptr_t)e->d_luts, M, K, mask,
            (mask & 1U) ? w[0] : 0.0f, (mask & 2U) ? w[1] : 0.0f, (mask & 4U) ? w[2] : 0.0f,
            (mask & 8U) ? w[3] : 0.0f, (mask & 16U) ? w[4] : 0.0f, (mask & 32U) ? w[5] : 0.0f,
            (mask & 64U) ? w[6] : 0.0f, add_flag
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_iq_b7_f16[qi], &ka7, sizeof(ka7), grid, 128U, barrier);
    } else {
        ka_iq_b5_t ka5 = {
            (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)mid_f16, (uint64_t)(uintptr_t)y,
            (uint64_t)(uintptr_t)e->d_luts, M, K, mask, w[0], w[1], w[2], w[3], w[4], add_flag
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_iq_b5_f16[qi], &ka5, sizeof(ka5), grid4, 128U, barrier);
    }
}

static void dispatch_rmsnorm_ex(ds41_engine_t *e, const float *x, const void *w, float *out, uint32_t D, bool barrier) {
    ka_rms_t ka = { (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)w, (uint64_t)(uintptr_t)out,
                    D, e->norm_eps, (w == NULL) ? 1U : 0U };
    jko_gpu_enqueue_ex(e->gpu, &e->k_rms, &ka, sizeof(ka), 32, 32, barrier);
}

static void dispatch_hc_pre(ds41_engine_t *e, const float *inpL, const float *pre, float *cur_out,
                            uint32_t has_pre, bool barrier) {
    ka_hc_pre_t kp = { (uint64_t)(uintptr_t)inpL, (uint64_t)(uintptr_t)pre,
                       (uint64_t)(uintptr_t)cur_out, e->n_embd, has_pre };
    jko_gpu_enqueue_ex(e->gpu, &e->k_hc_pre, &kp, sizeof(kp), ((e->n_embd + 255U) / 256U) * 256U, 256U, barrier);
}

static void dispatch_hc_pre_rmsnorm(ds41_engine_t *e, const float *inpL, const float *pre, const void *norm_w,
                                    float *norm_out, uint32_t D, float eps, uint32_t has_pre, uint32_t B, bool barrier) {
    struct __attribute__((packed)) { uint64_t inp, pr, w, o; uint32_t D; float eps; uint32_t hp; } ka = {
        (uint64_t)(uintptr_t)inpL, (uint64_t)(uintptr_t)pre, (uint64_t)(uintptr_t)norm_w,
        (uint64_t)(uintptr_t)norm_out, D, eps, has_pre
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_hc_pre_rms, &ka, sizeof(ka), B * 256U, 256U, barrier);
}

static void dispatch_rmsnorm_batch(ds41_engine_t *e, const float *x, const void *w, float *out,
                                   uint32_t D, float eps, uint32_t B, bool barrier) {
    ka_rms_t ka = { (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)w, (uint64_t)(uintptr_t)out,
                    D, eps, (w == NULL) ? 1U : 0U };
    jko_gpu_enqueue_ex(e->gpu, &e->k_rms, &ka, sizeof(ka), B * 32U, 32U, barrier);
}

static void dispatch_rope_gpu(ds41_engine_t *e, float *vec, uint32_t n_heads, uint32_t head_dim,
                              uint32_t n_nope, uint32_t n_rope, uint32_t pos, float freq_base,
                              bool is_yarn, bool inverse, bool barrier) {
    uint32_t use_y = (is_yarn && e->yarn_factor > 1.0f) ? 1U : 0U;
    ka_rope_t kr = { (uint64_t)(uintptr_t)vec, head_dim, n_nope, n_rope, pos, freq_base,
                     use_y, e->yarn_factor, e->yarn_low_c, e->yarn_high_c, e->yarn_mscale, inverse ? 1U : 0U };
    jko_gpu_enqueue_ex(e->gpu, &e->k_rope, &kr, sizeof(kr), n_heads * 32U, 32U, barrier);
}

static void dispatch_rope_batch_gpu(ds41_engine_t *e, float *vec, uint32_t n_heads, uint32_t head_dim,
                                    uint32_t n_nope, uint32_t n_rope, uint32_t pos0, uint32_t B,
                                    uint32_t ring_mod, float freq_base, bool is_yarn, bool inverse, bool barrier) {
    if (B == 1U && ring_mod == 0U) {
        dispatch_rope_gpu(e, vec, n_heads, head_dim, n_nope, n_rope, pos0, freq_base, is_yarn, inverse, barrier);
        return;
    }
    uint32_t use_y = (is_yarn && e->yarn_factor > 1.0f) ? 1U : 0U;
    struct __attribute__((packed)) {
        uint64_t vec; uint32_t nh, hd, nn, nr, pos0, rmod; float fb;
        uint32_t use_y; float yf, lc, hc, ms; uint32_t inv;
    } krb = {
        (uint64_t)(uintptr_t)vec, n_heads, head_dim, n_nope, n_rope, pos0, ring_mod,
        freq_base, use_y, e->yarn_factor, e->yarn_low_c, e->yarn_high_c, e->yarn_mscale, inverse ? 1U : 0U
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_rope_b, &krb, sizeof(krb), B * n_heads * 32U, 32U, barrier);
}

// Unified Split-Layer + 38 MiB RAM-Cached Async Engram Prefetch (L1 & L14 on independent rings!)
static void ds41_engram_sync(ds41_engine_t *e, uint32_t eidx) {
    if (!e->has_engram || eidx >= DS41_ENGRAM_MAX) return;
    if (eidx == 1U && e->eng_bg_active) {
        pthread_join(e->eng_bg_thr, NULL);
        e->eng_bg_active = false;
    }
    if (e->eng_pend_cnt[eidx] == 0) return;
    braid_uring_t *u = e->engram_uring[eidx];
    if (u) braid_uring_wait(u, 0);
    if (e->eng_cache) {
        for (uint32_t i = 0; i < e->eng_pend_cnt[eidx]; i++) {
            uint64_t rid = e->eng_pend[eidx][i].rid;
            uint32_t idx = (uint32_t)((rid * 0x9E3779B97F4A7C15ULL) >> (64 - DS41_ENG_CACHE_BITS));
            e->eng_cache[idx].key = rid + 1ULL;
            memcpy(e->eng_cache[idx].data, e->eng_pend[eidx][i].dst, 144);
        }
    }
    e->eng_pend_cnt[eidx] = 0;
}

static void ds41_engram_prefetch_append(ds41_engine_t *e, uint8_t *dst_buf, uint32_t pos, uint32_t slot_b) {
    if (!e->has_engram || e->n_engram_layers == 0 || !e->engram_token_map) return;

    const uint32_t n_gram = e->ple_ngram_size;       // 4
    const uint32_t n_head = e->ple_heads_per_ngram;  // 8
    const uint32_t n_cols = (n_gram - 1) * n_head;   // 24
    const int64_t  pad    = e->engram_token_map[e->engram_pad_id];
    const size_t   row_b  = (e->ple_head_dim / 32) * 18; // 8 * 18 = 144 B
    const size_t   tok_stride = (size_t)e->n_engram_layers * n_cols * row_b;

    braid_io_req_t reqs[DS41_ENGRAM_MAX][DS41_ENGRAM_HEADS];
    uint32_t n_req[DS41_ENGRAM_MAX] = {0};

    uint8_t *dst_tok = dst_buf + (size_t)slot_b * tok_stride;
    for (uint32_t ei = 0; ei < e->n_engram_layers; ei++) {
        const uint64_t *mult   = e->ple_multipliers      + ei * n_gram;
        const uint64_t *primes = e->ple_head_vocab_sizes + ei * n_cols;
        const uint64_t *offs   = e->ple_head_offsets     + ei * n_cols;

        uint64_t toks[8];
        bool blocked = false;
        for (uint32_t s = 0; s < n_gram; s++) {
            int64_t c = -1;
            if ((int64_t)pos - (int64_t)s >= 0) {
                int32_t tid = e->tok_hist[pos - s];
                if (tid >= 0 && (uint32_t)tid < e->n_vocab) c = e->engram_token_map[tid];
            }
            if (c == -1) blocked = true;
            toks[s] = blocked ? (uint64_t)pad : (uint64_t)c;
        }
        uint64_t rolling = toks[0] * mult[0];
        for (uint32_t o = 1; o < n_gram; o++) {
            rolling ^= toks[o] * mult[o];
            for (uint32_t h = 0; h < n_head; h++) {
                uint32_t col = (o - 1) * n_head + h;
                uint64_t rid = (rolling % primes[col]) + offs[col];
                if (rid >= e->engram_n_rows) rid = 0;
                uint8_t *dst = dst_tok + ((size_t)ei * n_cols + col) * row_b;
                if (e->eng_cache && row_b == 144) {
                    uint32_t cidx = (uint32_t)((rid * 0x9E3779B97F4A7C15ULL) >> (64 - DS41_ENG_CACHE_BITS));
                    if (e->eng_cache[cidx].key == rid + 1ULL) {
                        memcpy(dst, e->eng_cache[cidx].data, 144);
                        continue;
                    }
                }
                uint32_t qi = n_req[ei]++;
                reqs[ei][qi].file_offset = e->engram_data_off + rid * row_b;
                reqs[ei][qi].byte_size   = (uint32_t)row_b;
                reqs[ei][qi].buf_index   = UINT32_MAX;
                reqs[ei][qi].dst_ptr     = dst;
                reqs[ei][qi].user_tag    = qi;
                uint32_t pi = e->eng_pend_cnt[ei]++;
                e->eng_pend[ei][pi].rid  = rid;
                e->eng_pend[ei][pi].dst  = dst;
            }
        }
    }
    for (uint32_t ei = 0; ei < e->n_engram_layers; ei++) {
        if (n_req[ei] > 0 && e->engram_uring[ei]) {
            braid_uring_submit_batch(e->engram_uring[ei], reqs[ei], n_req[ei], false);
            e->stats.engram_reads += n_req[ei];
        }
    }
}

typedef struct {
    braid_io_req_t req;
    uint64_t        rid;
} ds41_eng_sort_t;

static int cmp_eng_sort_off(const void *a, const void *b) {
    uint64_t oa = ((const ds41_eng_sort_t *)a)->req.file_offset;
    uint64_t ob = ((const ds41_eng_sort_t *)b)->req.file_offset;
    return (oa < ob) ? -1 : (oa > ob) ? 1 : 0;
}

typedef struct {
    ds41_engine_t   *e;
    uint32_t         ei;
    ds41_eng_sort_t *uniq;
    uint32_t         n_uniq;
    uint8_t        **dup_dst;
    uint8_t        **dup_src;
    uint32_t         n_dup;
    size_t           row_b;
    bool             leave_last_async;
} ds41_eng_job_t;

static void ds41_run_engram_layer_io(ds41_eng_job_t *j) {
    ds41_engine_t *e = j->e;
    uint32_t ei = j->ei;
    uint32_t tot = j->n_uniq;
    braid_io_req_t batch[512];
    if (tot > 0 && e->engram_uring[ei]) {
        if (tot > 1U) qsort(j->uniq, tot, sizeof(ds41_eng_sort_t), cmp_eng_sort_off);
        for (uint32_t off = 0; off < tot; off += 512U) {
            uint32_t cnt = (tot - off < 512U) ? (tot - off) : 512U;
            bool is_last = (off + cnt >= tot);
            for (uint32_t k = 0; k < cnt; k++) {
                batch[k] = j->uniq[off + k].req;
                e->eng_pend[ei][k].rid = j->uniq[off + k].rid;
                e->eng_pend[ei][k].dst = j->uniq[off + k].req.dst_ptr;
            }
            e->eng_pend_cnt[ei] = cnt;
            braid_uring_submit_batch(e->engram_uring[ei], batch, cnt, false);
            e->stats.engram_reads += cnt;
            if (!is_last || !j->leave_last_async || j->n_dup > 0) {
                braid_uring_wait(e->engram_uring[ei], 0);
                if (e->eng_cache && j->row_b == 144) {
                    for (uint32_t k = 0; k < cnt; k++) {
                        uint64_t rid = e->eng_pend[ei][k].rid;
                        uint32_t cidx = (uint32_t)((rid * 0x9E3779B97F4A7C15ULL) >> (64 - DS41_ENG_CACHE_BITS));
                        e->eng_cache[cidx].key = rid + 1ULL;
                        memcpy(e->eng_cache[cidx].data, e->eng_pend[ei][k].dst, 144);
                    }
                }
                e->eng_pend_cnt[ei] = 0;
            }
        }
        for (uint32_t d = 0; d < j->n_dup; d++) memcpy(j->dup_dst[d], j->dup_src[d], j->row_b);
    } else {
        e->eng_pend_cnt[ei] = 0;
    }
    free(j->uniq);
    free(j->dup_dst);
    free(j->dup_src);
    free(j);
}

static void *ds41_engram_bg_worker(void *arg) {
    ds41_run_engram_layer_io((ds41_eng_job_t *)arg);
    return NULL;
}

static void ds41_engram_prefetch(ds41_engine_t *e, uint8_t *dst_buf, uint32_t pos0, uint32_t B) {
    if (!e->has_engram || e->n_engram_layers == 0 || !e->engram_token_map) return;
    for (uint32_t ei = 0; ei < e->n_engram_layers; ei++) ds41_engram_sync(e, ei);

    const uint32_t n_gram = e->ple_ngram_size;       // 4
    const uint32_t n_head = e->ple_heads_per_ngram;  // 8
    const uint32_t n_cols = (n_gram - 1) * n_head;   // 24
    const int64_t  pad    = e->engram_token_map[e->engram_pad_id];
    const size_t   row_b  = (e->ple_head_dim / 32) * 18; // 8 * 18 = 144 B
    const size_t   tok_stride = (size_t)e->n_engram_layers * n_cols * row_b;

    if (B <= 8U) {
        braid_io_req_t reqs[DS41_ENGRAM_MAX][8 * DS41_ENGRAM_HEADS];
        uint32_t n_req[DS41_ENGRAM_MAX] = {0};
        for (uint32_t b = 0; b < B; b++) {
            uint32_t pos = pos0 + b;
            uint8_t *dst_tok = dst_buf + (size_t)b * tok_stride;
            for (uint32_t ei = 0; ei < e->n_engram_layers; ei++) {
                const uint64_t *mult   = e->ple_multipliers      + ei * n_gram;
                const uint64_t *primes = e->ple_head_vocab_sizes + ei * n_cols;
                const uint64_t *offs   = e->ple_head_offsets     + ei * n_cols;
                uint64_t toks[8];
                bool blocked = false;
                for (uint32_t s = 0; s < n_gram; s++) {
                    int64_t c = -1;
                    if ((int64_t)pos - (int64_t)s >= 0) {
                        int32_t tid = e->tok_hist[pos - s];
                        if (tid >= 0 && (uint32_t)tid < e->n_vocab) c = e->engram_token_map[tid];
                    }
                    if (c == -1) blocked = true;
                    toks[s] = blocked ? (uint64_t)pad : (uint64_t)c;
                }
                uint64_t rolling = toks[0] * mult[0];
                for (uint32_t o = 1; o < n_gram; o++) {
                    rolling ^= toks[o] * mult[o];
                    for (uint32_t h = 0; h < n_head; h++) {
                        uint32_t col = (o - 1) * n_head + h;
                        uint64_t rid = (rolling % primes[col]) + offs[col];
                        if (rid >= e->engram_n_rows) rid = 0;
                        uint8_t *dst = dst_tok + ((size_t)ei * n_cols + col) * row_b;
                        if (e->eng_cache && row_b == 144) {
                            uint32_t cidx = (uint32_t)((rid * 0x9E3779B97F4A7C15ULL) >> (64 - DS41_ENG_CACHE_BITS));
                            if (e->eng_cache[cidx].key == rid + 1ULL) {
                                memcpy(dst, e->eng_cache[cidx].data, 144);
                                continue;
                            }
                        }
                        uint32_t qi = n_req[ei]++;
                        reqs[ei][qi].file_offset = e->engram_data_off + rid * row_b;
                        reqs[ei][qi].byte_size   = (uint32_t)row_b;
                        reqs[ei][qi].buf_index   = UINT32_MAX;
                        reqs[ei][qi].dst_ptr     = dst;
                        reqs[ei][qi].user_tag    = qi;
                        e->eng_pend[ei][qi].rid  = rid;
                        e->eng_pend[ei][qi].dst  = dst;
                    }
                }
            }
        }
        for (uint32_t ei = 0; ei < e->n_engram_layers; ei++) {
            e->eng_pend_cnt[ei] = n_req[ei];
            if (n_req[ei] > 0 && e->engram_uring[ei]) {
                braid_uring_submit_batch(e->engram_uring[ei], reqs[ei], n_req[ei], false);
                e->stats.engram_reads += n_req[ei];
            }
        }
        return;
    }

    // Large prefill path (B > 8): O(1) per-layer rid deduplication + async background pthread for L14!
    enum { ENG_HT_SZ = 32768U, ENG_HT_MASK = ENG_HT_SZ - 1U };
    uint64_t *ht_key = calloc(ENG_HT_SZ, sizeof(uint64_t));
    uint8_t **ht_ptr = malloc(ENG_HT_SZ * sizeof(uint8_t *));
    size_t max_per_layer = (size_t)B * DS41_ENGRAM_HEADS;

    for (uint32_t ei = 0; ei < e->n_engram_layers; ei++) {
        memset(ht_key, 0, ENG_HT_SZ * sizeof(uint64_t));
        ds41_eng_job_t *job = calloc(1, sizeof(*job));
        job->e       = e;
        job->ei      = ei;
        job->uniq    = malloc(max_per_layer * sizeof(ds41_eng_sort_t));
        job->dup_dst = malloc(max_per_layer * sizeof(uint8_t *));
        job->dup_src = malloc(max_per_layer * sizeof(uint8_t *));
        job->row_b   = row_b;
        job->leave_last_async = (ei == 0U);

        const uint64_t *mult   = e->ple_multipliers      + ei * n_gram;
        const uint64_t *primes = e->ple_head_vocab_sizes + ei * n_cols;
        const uint64_t *offs   = e->ple_head_offsets     + ei * n_cols;

        for (uint32_t b = 0; b < B; b++) {
            uint32_t pos = pos0 + b;
            uint8_t *dst_tok = dst_buf + (size_t)b * tok_stride;
            uint64_t toks[8];
            bool blocked = false;
            for (uint32_t s = 0; s < n_gram; s++) {
                int64_t c = -1;
                if ((int64_t)pos - (int64_t)s >= 0) {
                    int32_t tid = e->tok_hist[pos - s];
                    if (tid >= 0 && (uint32_t)tid < e->n_vocab) c = e->engram_token_map[tid];
                }
                if (c == -1) blocked = true;
                toks[s] = blocked ? (uint64_t)pad : (uint64_t)c;
            }
            uint64_t rolling = toks[0] * mult[0];
            for (uint32_t o = 1; o < n_gram; o++) {
                rolling ^= toks[o] * mult[o];
                for (uint32_t h = 0; h < n_head; h++) {
                    uint32_t col = (o - 1) * n_head + h;
                    uint64_t rid = (rolling % primes[col]) + offs[col];
                    if (rid >= e->engram_n_rows) rid = 0;
                    uint8_t *dst = dst_tok + ((size_t)ei * n_cols + col) * row_b;
                    if (e->eng_cache && row_b == 144) {
                        uint32_t cidx = (uint32_t)((rid * 0x9E3779B97F4A7C15ULL) >> (64 - DS41_ENG_CACHE_BITS));
                        if (e->eng_cache[cidx].key == rid + 1ULL) {
                            memcpy(dst, e->eng_cache[cidx].data, 144);
                            continue;
                        }
                    }
                    uint32_t slot = (uint32_t)((rid * 0x9E3779B97F4A7C15ULL) >> 49) & ENG_HT_MASK;
                    uint8_t *prev_dst = NULL;
                    for (uint32_t probe = 0; probe < 16U; probe++) {
                        uint32_t ps = (slot + probe) & ENG_HT_MASK;
                        if (ht_key[ps] == rid + 1ULL) { prev_dst = ht_ptr[ps]; break; }
                        if (ht_key[ps] == 0ULL) { ht_key[ps] = rid + 1ULL; ht_ptr[ps] = dst; break; }
                    }
                    if (prev_dst) {
                        job->dup_dst[job->n_dup] = dst;
                        job->dup_src[job->n_dup] = prev_dst;
                        job->n_dup++;
                        continue;
                    }
                    uint32_t qi = job->n_uniq++;
                    job->uniq[qi].req.file_offset = e->engram_data_off + rid * row_b;
                    job->uniq[qi].req.byte_size   = (uint32_t)row_b;
                    job->uniq[qi].req.buf_index   = UINT32_MAX;
                    job->uniq[qi].req.dst_ptr     = dst;
                    job->uniq[qi].req.user_tag    = qi;
                    job->uniq[qi].rid             = rid;
                }
            }
        }
        if (ei == 1U && job->n_uniq > 0) {
            if (pthread_create(&e->eng_bg_thr, NULL, ds41_engram_bg_worker, job) == 0) {
                e->eng_bg_active = true;
            } else {
                ds41_run_engram_layer_io(job);
            }
        } else {
            ds41_run_engram_layer_io(job);
        }
    }
    free(ht_key);
    free(ht_ptr);
}

static void prefetch_engram_async(ds41_engine_t *e, uint32_t pos) {
    ds41_engram_prefetch(e, e->engram_raw_buf, pos, 1U);
}

typedef struct { float score; int32_t idx; } score_idx_t;
static int cmp_score_desc(const void *a, const void *b) {
    float sa = ((const score_idx_t *)a)->score, sb = ((const score_idx_t *)b)->score;
    return (sb > sa) ? 1 : (sb < sa ? -1 : 0);
}
static int cmp_i32_asc(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a, ib = *(const int32_t *)b;
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

int32_t ds41_step(ds41_engine_t *e, int32_t token_id, uint32_t pos, float *out_logits) {
    if (!e || pos >= e->max_ctx) return -1;
    e->tok_hist[pos] = token_id;

    // 1. Kick off async io_uring NVMe Engram prefetch for L1 & L14 immediately (overlapped with L0!)
    prefetch_engram_async(e, pos);
    bool engram_synced = false;

    // 2. Token embedding (Q5_K row -> broadcast to 4-stream inpL[4, D])
    size_t emb_row_b = (e->n_embd / 256) * 176;
    uint32_t tid_cl = (token_id >= 0 && (uint32_t)token_id < e->n_vocab) ? (uint32_t)token_id : 0;
    dequant_q5k_row((const uint8_t *)e->tok_embd.ptr + (size_t)tid_cl * emb_row_b, e->s_cur, e->n_embd);
    for (int s = 0; s < 4; s++) memcpy(e->s_inpL + (size_t)s * e->n_embd, e->s_cur, e->n_embd * 4);
    jko_gpu_invalidate_gl2(e->gpu);

    bool has_pre_prev = false;

    // 3. 40 Transformer Layers (100% GPU-Native mHC + RoPE + Attention + Router Command Stream!)
    for (uint32_t il = 0; il < e->n_layers; il++) {
        ds41_layer_t *L = &e->layers[il];

        // 3a. Engram injection on L1 and L14 (sync GPU only on the 2 Engram layers)
        if (e->has_engram && L->engram_kv.ptr && L->h_engram_gate) {
            int eidx = -1;
            for (uint32_t k = 0; k < e->n_engram_layers; k++) if (e->engram_layers[k] == (int32_t)il) eidx = (int)k;
            if (eidx >= 0) {
                jko_gpu_flush_sync(e->gpu, NULL);
                ds41_engram_sync(e, (uint32_t)eidx);
                (void)engram_synced;
                const size_t row_b = (e->ple_head_dim / 32) * 18;
                for (uint32_t c = 0; c < DS41_ENGRAM_HEADS; c++) {
                    dequant_iq4nl_row(e->engram_raw_buf + ((size_t)eidx * DS41_ENGRAM_HEADS + c) * row_b,
                                      e->s_engram_rows + (size_t)c * DS41_ENGRAM_DIM, DS41_ENGRAM_DIM);
                }
                dispatch_gemv(e, &L->engram_kv, e->s_engram_rows, e->s_engram_kv,
                              5U * e->n_embd, DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM, 1.0f, 0, true);
                jko_gpu_flush_sync(e->gpu, NULL);

                const float *val = e->s_engram_kv + 4ULL * e->n_embd;
                float inv_sqrt_d = 1.0f / sqrtf((float)e->n_embd);
                for (uint32_t s = 0; s < 4; s++) {
                    float *xs = e->s_inpL + (size_t)s * e->n_embd;
                    const float *ks = e->s_engram_kv + (size_t)s * e->n_embd;
                    const float *eg = L->h_engram_gate + (size_t)s * e->n_embd;
                    double sx = 0.0, sk = 0.0;
                    for (uint32_t i = 0; i < e->n_embd; i++) { sx += (double)xs[i]*xs[i]; sk += (double)ks[i]*ks[i]; }
                    float ix = 1.0f / sqrtf((float)(sx / e->n_embd) + e->norm_eps);
                    float ik = 1.0f / sqrtf((float)(sk / e->n_embd) + e->norm_eps);
                    double dot = 0.0;
                    for (uint32_t i = 0; i < e->n_embd; i++) dot += (double)(xs[i]*ix) * (double)(ks[i]*ik) * (double)eg[i];
                    float df = (float)dot * inv_sqrt_d;
                    float mag = sqrtf(fmaxf(fabsf(df), 1e-6f));
                    float g = 1.0f / (1.0f + expf(-(df < 0.0f ? -mag : mag)));
                    for (uint32_t i = 0; i < e->n_embd; i++) xs[i] += g * val[i];
                }
            }
        }

        // 3b. Fused GPU-Native Attention mHC mixes || (hc_pre + attn_norm), then Sinkhorn-20 || wq_a || wkv!
        uint64_t t_a0 = jko_now_ns();
        ka_hc_mix_t km_at = { (uint64_t)(uintptr_t)e->s_inpL, (uint64_t)(uintptr_t)L->hc_attn_fn.ptr,
                              (uint64_t)(uintptr_t)e->s_hc_mixes, 4U * e->n_embd, e->norm_eps };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_mix, &km_at, sizeof(km_at), 24U * 256U, 256U, il > 0);
        dispatch_hc_pre_rmsnorm(e, e->s_inpL, e->s_hc_pre_prev, L->attn_norm.ptr, e->s_norm,
                                e->n_embd, e->norm_eps, has_pre_prev ? 1U : 0U, 1U, false);

        // 3c. GPU-Native Attention: Sinkhorn-20 || Q_a || KV -> Q_b -> RoPE(Q) & RoPE(KV directly in kv_raw!)
        int32_t ratio = e->compress_ratios[il];
        bool is_comp_layer = (ratio > 0);
        float fbase = is_comp_layer ? e->comp_rope_freq_base : e->rope_freq_base;
        uint32_t raw_slot = pos % DS41_SWA;
        float *kv_raw_dst = e->kv_raw[il] + (size_t)raw_slot * e->d_head;
        uint32_t n_raw = (pos + 1 < DS41_SWA) ? (pos + 1) : DS41_SWA;

        ka_hc_sk_t ks_at = { (uint64_t)(uintptr_t)e->s_hc_mixes, (uint64_t)(uintptr_t)L->hc_attn_scale.ptr,
                             (uint64_t)(uintptr_t)L->hc_attn_base.ptr, (uint64_t)(uintptr_t)e->s_hc_attn_pre,
                             (uint64_t)(uintptr_t)e->s_hc_post, (uint64_t)(uintptr_t)e->s_hc_comb,
                             e->hc_eps, e->hc_sinkhorn };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_sk, &ks_at, sizeof(ks_at), 32U, 32U, true);
        // Overlap KV path (wkv -> kv_norm -> kv_rope) completely with Q path (wq_a -> q_a_norm -> wq_b -> q_rope)!
        dispatch_gemv(e, &L->wq_a, e->s_norm, e->s_qr, e->q_lora, e->n_embd, 1.0f, 0, false);
        dispatch_gemv(e, &L->wkv,  e->s_norm, kv_raw_dst, e->d_head, e->n_embd, 1.0f, 0, false);
        dispatch_rmsnorm_ex(e, e->s_qr, L->attn_q_a_norm.ptr, e->s_qr, e->q_lora, true);
        dispatch_rmsnorm_ex(e, kv_raw_dst, L->attn_kv_norm.ptr, kv_raw_dst, e->d_head, false);
        dispatch_gemv(e, &L->wq_b, e->s_qr, e->s_q, e->local_n_head * e->d_head, e->q_lora, 1.0f, 0, true);
        dispatch_rope_gpu(e, kv_raw_dst, 1, e->d_head, e->d_head - e->d_rope, e->d_rope,
                          pos, fbase, is_comp_layer, false, false);
        dispatch_rope_gpu(e, e->s_q, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                          pos, fbase, is_comp_layer, false, true);

        // Update compressed KV store on kv_src layers [2, 8, 14, 20]
        if (is_comp_layer && e->kv_src[il] == (int32_t)il && L->attn_comp_wkv.ptr && e->kv_comp_len[il] < e->max_ctx) {
            if (ratio == 1) {
                // 100% GPU-native ratio-1 compressed KV (ZERO CPU sync, ZERO memcpy!)
                float *row = e->kv_comp[il] + (size_t)e->kv_comp_len[il] * (e->d_head + e->idx_dim);
                dispatch_gemv(e, &L->attn_comp_wkv, e->s_norm, row, e->d_head, e->n_embd, 1.0f, 0, false);
                dispatch_rmsnorm_ex(e, row, L->attn_comp_norm.ptr, row, e->d_head, true);
                dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope,
                                  pos, fbase, true, false, true);
                dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                  pos, fbase, true, false, false);
                e->kv_comp_len[il]++;
            } else {
                // 100% GPU-Native Ratio-2 Compressed KV (ZERO CPU flush_sync on L8, L14, L20!)
                if (!e->comp_has_pend[il]) {
                    dispatch_gemv(e, &L->attn_comp_wkv, e->s_norm, e->comp_pend_kv[il], e->d_head, e->n_embd, 1.0f, 0, false);
                    if (L->attn_comp_wgate.ptr) {
                        dispatch_gemv(e, &L->attn_comp_wgate, e->s_norm, e->comp_pend_sc[il], e->d_head, e->n_embd, 1.0f, 0, false);
                    }
                    e->comp_pend_pos[il] = pos;
                    e->comp_has_pend[il] = true;
                } else {
                    dispatch_gemv(e, &L->attn_comp_wkv, e->s_norm, e->s_comp_v, e->d_head, e->n_embd, 1.0f, 0, false);
                    if (L->attn_comp_wgate.ptr) {
                        dispatch_gemv(e, &L->attn_comp_wgate, e->s_norm, e->s_comp_s, e->d_head, e->n_embd, 1.0f, 0, false);
                    }
                    float *row = e->kv_comp[il] + (size_t)e->kv_comp_len[il] * (e->d_head + e->idx_dim);
                    struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, ok; uint32_t D; } kb = {
                        (uint64_t)(uintptr_t)e->comp_pend_kv[il], (uint64_t)(uintptr_t)e->comp_pend_sc[il],
                        (uint64_t)(uintptr_t)e->s_comp_v,         (uint64_t)(uintptr_t)e->s_comp_s,
                        (uint64_t)(uintptr_t)row, e->d_head
                    };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_comp_blend, &kb, sizeof(kb), ((e->d_head + 255U) / 256U) * 256U, 256U, true);
                    uint32_t emit_pos = e->comp_pend_pos[il];
                    e->comp_has_pend[il] = false;
                    dispatch_rmsnorm_ex(e, row, L->attn_comp_norm.ptr, row, e->d_head, true);
                    dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                    dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                    dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope,
                                      emit_pos, fbase, true, false, true);
                    dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                      emit_pos, fbase, true, false, false);
                    e->kv_comp_len[il]++;
                }
            }
        }

        // Lightning Indexer top-512 selection on topk_src layers
        uint32_t n_sel = 0;
        int32_t  ksrc = e->kv_src[il];
        int32_t  tsrc = e->topk_src[il];
        if (is_comp_layer && ksrc >= 0 && tsrc >= 0) {
            uint32_t n_comp = e->kv_comp_len[ksrc];
            if (tsrc == (int32_t)il && n_comp > 0) {
                if (n_comp <= e->idx_topk) {
                    // All compressed entries fit in top-512 -> skip indexer & GPU flush (100% mathematically identical!)
                    for (uint32_t c = 0; c < n_comp; c++) e->s_topk[il][c] = (int32_t)c;
                    e->s_topk_cnt[il] = n_comp;
                    jko_gpu_invalidate_gl2(e->gpu);
                } else {
                    dispatch_gemv(e, &L->indexer_attn_q_b, e->s_qr, e->s_iq, e->idx_heads * e->idx_dim, e->q_lora, 1.0f, 0, true);
                    float iw_sc = 1.0f / sqrtf((float)(e->idx_heads * e->idx_dim));
                    dispatch_gemv(e, &L->indexer_proj, e->s_norm, e->s_iw, e->idx_heads, e->n_embd, iw_sc, 0, false);
                    dispatch_rope_gpu(e, e->s_iq, e->idx_heads, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope,
                                      pos, fbase, true, false, true);
                    ka_idx_t kai = { (uint64_t)(uintptr_t)e->s_iq, (uint64_t)(uintptr_t)e->kv_comp[ksrc],
                                     (uint64_t)(uintptr_t)e->s_iw, (uint64_t)(uintptr_t)e->s_idx_scores, n_comp };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_indexer, &kai, sizeof(kai), n_comp * 32U, 32U, true);
                    jko_gpu_flush_sync(e->gpu, NULL);

                    score_idx_t *arr = malloc(n_comp * sizeof(score_idx_t));
                    for (uint32_t c = 0; c < n_comp; c++) { arr[c].score = e->s_idx_scores[c]; arr[c].idx = (int32_t)c; }
                    qsort(arr, n_comp, sizeof(score_idx_t), cmp_score_desc);
                    for (uint32_t c = 0; c < e->idx_topk; c++) e->s_topk[il][c] = arr[c].idx;
                    qsort(e->s_topk[il], e->idx_topk, sizeof(int32_t), cmp_i32_asc);
                    free(arr);
                    e->s_topk_cnt[il] = e->idx_topk;
                }
            }
            n_sel = e->s_topk_cnt[tsrc];
        }

        // Dispatch 64-head MLA/SWA-128 -> GPU De-RoPE -> 8x parallel wo_a -> wo_b -> Attn mHC post
        // -> FFN mHC mixes -> FFN pre -> FFN norm -> Router ALL IN ONE CONTINUOUS GPU STREAM!
        ka_mla_t kam = {
            (uint64_t)(uintptr_t)e->s_q,
            (uint64_t)(uintptr_t)e->kv_raw[il],
            (uint64_t)(uintptr_t)((ksrc >= 0 && e->kv_comp[ksrc]) ? e->kv_comp[ksrc] : e->kv_raw[il]),
            (uint64_t)(uintptr_t)((tsrc >= 0 && e->s_topk[tsrc])  ? e->s_topk[tsrc]  : e->s_topk[il]),
            (uint64_t)(uintptr_t)L->attn_sinks.ptr,
            (uint64_t)(uintptr_t)e->s_attn_out,
            n_raw, n_sel, 1.0f / sqrtf((float)e->d_head)
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_mla, &kam, sizeof(kam), e->local_n_head * 32U, 32U, true);
        dispatch_rope_gpu(e, e->s_attn_out, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                          pos, fbase, is_comp_layer, true, true);

        size_t grp_in  = (e->n_head / e->o_groups) * e->d_head; // 4096
        // Fused grouped wo_a: 1 single Wave32 kernel replaces 8 separate launches!
        struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp; float sc; } kwoa = {
            (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->s_attn_out, (uint64_t)(uintptr_t)e->s_oa,
            e->local_o_groups, e->o_lora, (uint32_t)grp_in, 1.0f
        };
        const jko_kernel_t *kwoa_1 = (L->wo_a.ggml_type == GGML_T_JKO_D4) ? &e->k_d4_grp : &e->k_q5k_grp;
        jko_gpu_enqueue_ex(e->gpu, kwoa_1, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 3U) / 4U) * 128U, 128U, true);
        dispatch_gemv(e, &L->wo_b, e->s_oa, e->s_ob, e->n_embd, e->local_o_groups * e->o_lora, 1.0f, 0, true);
        if (e->tp) {
            if (braid_tp_wire_mode(e->tp) == TP_WIRE_Q8 && e->tp_tx_q8) {
                uint32_t nb = (uint32_t)(e->n_embd / TP_Q8_BLK_ELEMS);
                struct __attribute__((packed)) { uint64_t s, d; uint32_t nb; } kp = {
                    (uint64_t)(uintptr_t)e->s_ob, (uint64_t)(uintptr_t)e->tp_tx_q8, nb
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_tp_pack_q8, &kp, sizeof(kp), ((nb + 3U) / 4U) * 128U, 128U, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_prepacked_q8(e->tp, e->tp_tx_q8, e->s_ob, e->n_embd);
            } else {
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_sum(e->tp, e->s_ob, e->n_embd);
            }
        }

        ka_hc_post_t khp = { (uint64_t)(uintptr_t)e->s_ob, (uint64_t)(uintptr_t)e->s_inpL,
                             (uint64_t)(uintptr_t)e->s_hc_post, (uint64_t)(uintptr_t)e->s_hc_comb,
                             (uint64_t)(uintptr_t)e->s_inpL_next, e->n_embd };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_post, &khp, sizeof(khp), ((e->n_embd + 255U)/256U)*256U, 256U, true);
        float *swp = e->s_inpL; e->s_inpL = e->s_inpL_next; e->s_inpL_next = swp;

        // 3d. Fast path to Router: Fused (hc_pre + ffn_norm) -> Router || FP16 activation shadow -> SINGLE SYNC!
        // (FFN mHC mixes + Sinkhorn deferred to run IN PARALLEL with MoE & NVMe io_uring wait!)
        dispatch_hc_pre_rmsnorm(e, e->s_inpL, e->s_hc_attn_pre, L->ffn_norm.ptr, e->s_norm, e->n_embd, e->norm_eps, 1U, 1U, true);
        dispatch_gemv(e, &L->ffn_gate_inp, e->s_norm, e->s_router, e->n_experts, e->n_embd, 1.0f, 0, true);
        dispatch_f32_to_f16(e, e->s_norm, e->s_norm_f16_b, e->n_embd, false);
        jko_gpu_flush_sync(e->gpu, NULL);
        e->prof_attn_ns += jko_now_ns() - t_a0;
        uint64_t t_m0 = jko_now_ns();

        // Exact DeepSeek-V4.1 SQRT_SOFTPLUS + exp_probs_b top-6 routing
        float probs[DS41_MAX_EXPERTS] = {0};
        uint32_t top_eids[16];
        float    top_sel[16];
        for (uint32_t k = 0; k < e->n_active; k++) { top_eids[k] = 0; top_sel[k] = -1e30f; }
        for (uint32_t ex = 0; ex < e->n_experts; ex++) {
            float x = e->s_router[ex];
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            float p  = sqrtf(fmaxf(sp, 0.0f));
            probs[ex] = p;
            float s = p + (L->h_exp_probs_b ? L->h_exp_probs_b[ex] : 0.0f);
            if (s > top_sel[e->n_active - 1]) {
                uint32_t j = e->n_active - 1;
                while (j > 0 && s > top_sel[j - 1]) {
                    top_sel[j] = top_sel[j - 1]; top_eids[j] = top_eids[j - 1]; j--;
                }
                top_sel[j] = s; top_eids[j] = ex;
            }
        }
        float wsum = 1e-20f;
        float top_w[16];
        for (uint32_t k = 0; k < e->n_active; k++) { top_w[k] = probs[top_eids[k]]; wsum += top_w[k]; }
        for (uint32_t k = 0; k < e->n_active; k++) top_w[k] = (top_w[k] / wsum) * e->exp_w_scale;

        // 3e. OVERLAPPED 3-TIER BRAID MoE EXECUTION!
        // Step 1: Collect & batch-submit async io_uring NVMe reads (1 syscall per touched shard!)
        uint32_t miss_k[16], n_miss = 0;
        uint8_t *miss_gate_p[16], *miss_up_p[16], *miss_down_p[16];
        size_t stage_cur = 0;
        bool shard_touched[DS41_MAX_SHARDS] = {0};
        braid_io_req_t shard_reqs[DS41_MAX_SHARDS][64];
        uint32_t shard_nreq[DS41_MAX_SHARDS] = {0};

        for (uint32_t k = 0; k < e->n_active; k++) {
            if (e->tp_size > 1U && (top_eids[k] % e->tp_size) != e->tp_rank) continue;
            ds41_expert_loc_t *el = &L->experts[top_eids[k]];
            el->hit_cnt++;
            el->last_step = pos + 1U;
            if (el->tier > 0) {
                e->stats.expert_hits++;
            } else {
                e->stats.expert_misses++;
                // Align each tensor independently to 4 KiB for O_DIRECT (handles cross-shard layer splits!)
                uint64_t g_a = el->gate_off & ~4095ULL, g_end = jkob_align_up(el->gate_off + el->gate_sz, 4096);
                uint64_t u_a = el->up_off   & ~4095ULL, u_end = jkob_align_up(el->up_off   + el->up_sz,   4096);
                uint64_t d_a = el->down_off & ~4095ULL, d_end = jkob_align_up(el->down_off + el->down_sz, 4096);
                size_t g_len = (size_t)(g_end - g_a), u_len = (size_t)(u_end - u_a), d_len = (size_t)(d_end - d_a);
                braid_io_req_t rg = { g_a, (uint32_t)g_len, e->nvme_stage_reg[el->gate_shard] ? 0U : UINT32_MAX, e->nvme_stage + stage_cur, 0 };
                braid_io_req_t ru = { u_a, (uint32_t)u_len, e->nvme_stage_reg[el->up_shard]   ? 0U : UINT32_MAX, e->nvme_stage + stage_cur + g_len, 1 };
                braid_io_req_t rd = { d_a, (uint32_t)d_len, e->nvme_stage_reg[el->down_shard] ? 0U : UINT32_MAX, e->nvme_stage + stage_cur + g_len + u_len, 2 };
                miss_gate_p[n_miss] = e->nvme_stage + stage_cur + (el->gate_off - g_a);
                miss_up_p[n_miss]   = e->nvme_stage + stage_cur + g_len + (el->up_off - u_a);
                miss_down_p[n_miss] = e->nvme_stage + stage_cur + g_len + u_len + (el->down_off - d_a);
                stage_cur += g_len + u_len + d_len;
                miss_k[n_miss++] = k;
                if (e->shards[el->gate_shard].uring && shard_nreq[el->gate_shard] < 64) { shard_reqs[el->gate_shard][shard_nreq[el->gate_shard]++] = rg; shard_touched[el->gate_shard] = true; }
                if (e->shards[el->up_shard].uring   && shard_nreq[el->up_shard]   < 64) { shard_reqs[el->up_shard][shard_nreq[el->up_shard]++]     = ru; shard_touched[el->up_shard]   = true; }
                if (e->shards[el->down_shard].uring && shard_nreq[el->down_shard] < 64) { shard_reqs[el->down_shard][shard_nreq[el->down_shard]++] = rd; shard_touched[el->down_shard] = true; }
            }
        }
        for (uint32_t si = 0; si < e->n_shards; si++) {
            if (shard_nreq[si] > 0) braid_uring_submit_batch(e->shards[si].uring, shard_reqs[si], shard_nreq[si], e->use_odirect);
        }

        // Step 2: While NVMe streams cold misses, run FFN mHC mixes + Shared Expert + ALL Resident Hit Experts IN PARALLEL!
        // Uses 7 disjoint [d_ff] & [D] scratch slots -> eliminates ~240 serialized down-projection barriers/token!
        float clim_sh = (e->swiglu_clamp_shexp[il] > 0.0f) ? e->swiglu_clamp_shexp[il] : 10.0f;
        float clim_ex = (e->swiglu_clamp_exp[il]   > 0.0f) ? e->swiglu_clamp_exp[il]   : 10.0f;
        uint32_t sw_grid = ((e->d_ff + 255U) / 256U) * 256U;
        uint32_t red_grid = ((e->n_embd + 255U) / 256U) * 256U;
        struct __attribute__((packed)) { uint64_t s, d; uint32_t D, nr, af; } kred = {
            (uint64_t)(uintptr_t)e->s_ffn_slots, (uint64_t)(uintptr_t)e->s_ffn_out, e->n_embd, 0U, 0U
        };

        // Parallel Phase A: FFN hc_mix + Shared Expert (224 GB/s Q5_K v2 at B=1) + Fused fdot2 Multi-Expert Gate+Up+SwiGLU!
        bool sh_q5k_fused = false; /* Separate Q5_K v2 hits 224.3 GB/s at B=1 vs 198.5 GB/s fused */
        uint32_t hit_k[16], n_hit = 0;
        bool can_fuse_moe = true;
        int fuse_gu_qi = -1, fuse_dn_qi = -1;
        for (uint32_t k = 0; k < e->n_active; k++) {
            if (e->tp_size > 1U && (top_eids[k] % e->tp_size) != e->tp_rank) continue;
            ds41_expert_loc_t *el = &L->experts[top_eids[k]];
            if (el->tier == 0) continue;
            hit_k[n_hit++] = k;
            int gqi = (el->gate_qt == GGML_T_IQ1_M) ? 0 : (el->gate_qt == GGML_T_IQ2_XXS) ? 1 : (el->gate_qt == GGML_T_IQ2_XS) ? 2 : -1;
            int uqi = (el->up_qt   == GGML_T_IQ1_M) ? 0 : (el->up_qt   == GGML_T_IQ2_XXS) ? 1 : (el->up_qt   == GGML_T_IQ2_XS) ? 2 : -1;
            int dqi = (el->down_qt == GGML_T_IQ1_M) ? 0 : (el->down_qt == GGML_T_IQ2_XXS) ? 1 : (el->down_qt == GGML_T_IQ2_XS) ? 2 : -1;
            if (gqi < 0 || gqi != uqi || dqi < 0 || (fuse_gu_qi >= 0 && fuse_gu_qi != gqi) || (fuse_dn_qi >= 0 && fuse_dn_qi != dqi)) {
                can_fuse_moe = false;
            }
            fuse_gu_qi = gqi; fuse_dn_qi = dqi;
        }
        if (can_fuse_moe && n_hit > 0 && n_hit <= 8U && e->s_moe_ptrs) {
            ds41_moe_ptrs_t *mp = &e->s_moe_ptrs[il];
            for (uint32_t hi = 0; hi < n_hit; hi++) {
                uint32_t k = hit_k[hi];
                ds41_expert_loc_t *el = &L->experts[top_eids[k]];
                mp->gate_p[hi] = (uint64_t)(uintptr_t)el->gate_gpu;
                mp->up_p[hi]   = (uint64_t)(uintptr_t)el->up_gpu;
                mp->down_p[hi] = (uint64_t)(uintptr_t)el->down_gpu;
                mp->w[hi]      = top_w[k];
            }
            jko_gpu_invalidate_gl2(e->gpu);
        }
        ka_hc_mix_t km_ffn = { (uint64_t)(uintptr_t)e->s_inpL, (uint64_t)(uintptr_t)L->hc_ffn_fn.ptr,
                               (uint64_t)(uintptr_t)e->s_hc_mixes, 4U * e->n_embd, e->norm_eps };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_mix, &km_ffn, sizeof(km_ffn), 24U * 256U, 256U, false);
        if (can_fuse_moe && n_hit > 0 && n_hit <= 8U && e->s_moe_ptrs) {
            if (sh_q5k_fused) {
                dispatch_q5k_gu_swiglu_b5(e, L->ffn_gate_shexp.ptr, L->ffn_up_shexp.ptr, e->s_norm, e->s_mid,
                                          e->local_sh_dff, e->n_embd, 1U, clim_sh, false);
            } else {
                dispatch_gemv(e, &L->ffn_gate_shexp, e->s_norm, e->s_gate, e->local_sh_dff, e->n_embd, 1.0f, 0, false);
                dispatch_gemv(e, &L->ffn_up_shexp,   e->s_norm, e->s_up,   e->local_sh_dff, e->n_embd, 1.0f, 0, false);
            }
            ds41_moe_ptrs_t *mp = &e->s_moe_ptrs[il];
            struct __attribute__((packed)) { uint64_t pt, x, mid, l; uint32_t M, K, ne; float lim; } kgu = {
                (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)e->s_norm_f16_b,
                (uint64_t)(uintptr_t)e->s_mid_f16_b, (uint64_t)(uintptr_t)e->d_luts,
                e->d_ff, e->n_embd, n_hit, clim_ex
            };
            const jko_kernel_t *kgu_s = (fuse_gu_qi == 1 || fuse_gu_qi == 2) ? &e->k_moe_gu_lds[fuse_gu_qi] : &e->k_moe_gu_f16[fuse_gu_qi];
            uint32_t gu_s_grid = (fuse_gu_qi == 1 || fuse_gu_qi == 2) ? (n_hit * ((e->d_ff + 15U) / 16U) * 128U) : (n_hit * ((e->d_ff + 3U) / 4U) * 128U);
            jko_gpu_enqueue_ex(e->gpu, kgu_s, &kgu, sizeof(kgu), gu_s_grid, 128U, false);

            ka_hc_sk_t ks_ffn = { (uint64_t)(uintptr_t)e->s_hc_mixes, (uint64_t)(uintptr_t)L->hc_ffn_scale.ptr,
                                  (uint64_t)(uintptr_t)L->hc_ffn_base.ptr, (uint64_t)(uintptr_t)e->s_hc_ffn_pre,
                                  (uint64_t)(uintptr_t)e->s_hc_ffn_post, (uint64_t)(uintptr_t)e->s_hc_ffn_comb,
                                  e->hc_eps, e->hc_sinkhorn };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_sk, &ks_ffn, sizeof(ks_ffn), 32U, 32U, true);
            if (!sh_q5k_fused) {
                ka_swiglu_t ksw = { (uint64_t)(uintptr_t)e->s_gate, (uint64_t)(uintptr_t)e->s_up,
                                    (uint64_t)(uintptr_t)e->s_mid, e->local_sh_dff, clim_sh };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ksw, sizeof(ksw), ((e->local_sh_dff + 255U) / 256U) * 256U, 256, false);
            }
            // Parallel Down: Shared Expert -> s_ffn_slots[0] || fdot2 Routed MoE Down -> s_ffn_slots[1] -> 3 us Reduce!
            dispatch_gemv(e, &L->ffn_down_shexp, e->s_mid, e->s_ffn_slots, e->n_embd, e->local_sh_dff, 1.0f, 0, !sh_q5k_fused);
            struct __attribute__((packed)) { uint64_t pt, mid, y, l; uint32_t M, K, ne, add; } kdn = {
                (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)e->s_mid_f16_b,
                (uint64_t)(uintptr_t)(e->s_ffn_slots + e->n_embd), (uint64_t)(uintptr_t)e->d_luts,
                e->n_embd, e->d_ff, n_hit, 0U
            };
            const jko_kernel_t *kdn_s = (fuse_dn_qi == 1 || fuse_dn_qi == 2) ? &e->k_moe_dn_lds[fuse_dn_qi] : &e->k_moe_dn_f16[fuse_dn_qi];
            uint32_t dn_s_grid = (fuse_dn_qi == 1 || fuse_dn_qi == 2) ? (((e->n_embd + 15U) / 16U) * 128U) : (((e->n_embd + 3U) / 4U) * 128U);
            jko_gpu_enqueue_ex(e->gpu, kdn_s, &kdn, sizeof(kdn), dn_s_grid, 128U, false);
            kred.nr = 2U;
            kred.af = 0U;
            jko_gpu_enqueue_ex(e->gpu, &e->k_reduce_rows, &kred, sizeof(kred), red_grid, 256U, true);
            (void)sw_grid;
        } else {
            dispatch_gemv(e, &L->ffn_gate_shexp, e->s_norm, e->s_gate, e->local_sh_dff, e->n_embd, 1.0f, 0, false);
            dispatch_gemv(e, &L->ffn_up_shexp,   e->s_norm, e->s_up,   e->local_sh_dff, e->n_embd, 1.0f, 0, false);
            for (uint32_t hi = 0; hi < n_hit; hi++) {
                ds41_expert_loc_t *el = &L->experts[top_eids[hit_k[hi]]];
                size_t slot = (size_t)(hi + 1U) * e->d_ff;
                dispatch_expert_gemv(e, el->gate_qt, el->gate_gpu, e->s_norm, e->s_gate + slot, e->d_ff, e->n_embd, 1.0f, 0, false);
                dispatch_expert_gemv(e, el->up_qt,   el->up_gpu,   e->s_norm, e->s_up   + slot, e->d_ff, e->n_embd, 1.0f, 0, false);
            }
            ka_hc_sk_t ks_ffn = { (uint64_t)(uintptr_t)e->s_hc_mixes, (uint64_t)(uintptr_t)L->hc_ffn_scale.ptr,
                                  (uint64_t)(uintptr_t)L->hc_ffn_base.ptr, (uint64_t)(uintptr_t)e->s_hc_ffn_pre,
                                  (uint64_t)(uintptr_t)e->s_hc_ffn_post, (uint64_t)(uintptr_t)e->s_hc_ffn_comb,
                                  e->hc_eps, e->hc_sinkhorn };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_sk, &ks_ffn, sizeof(ks_ffn), 32U, 32U, true);
            if (e->local_sh_dff == e->d_ff && (clim_sh == clim_ex || n_hit == 0)) {
                uint32_t tot_sw = (1U + n_hit) * e->d_ff;
                ka_swiglu_t ksw = { (uint64_t)(uintptr_t)e->s_gate, (uint64_t)(uintptr_t)e->s_up,
                                    (uint64_t)(uintptr_t)e->s_mid, tot_sw, clim_sh };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ksw, sizeof(ksw), ((tot_sw + 255U) / 256U) * 256U, 256, false);
            } else {
                uint32_t sh_grid = ((e->local_sh_dff + 255U) / 256U) * 256U;
                ka_swiglu_t ksw = { (uint64_t)(uintptr_t)e->s_gate, (uint64_t)(uintptr_t)e->s_up,
                                    (uint64_t)(uintptr_t)e->s_mid, e->local_sh_dff, clim_sh };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ksw, sizeof(ksw), sh_grid, 256, false);
                if (n_hit > 0) {
                    uint32_t hit_sw = n_hit * e->d_ff;
                    ka_swiglu_t ks2 = { (uint64_t)(uintptr_t)(e->s_gate + e->d_ff), (uint64_t)(uintptr_t)(e->s_up + e->d_ff),
                                        (uint64_t)(uintptr_t)(e->s_mid + e->d_ff), hit_sw, clim_ex };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ks2, sizeof(ks2), ((hit_sw + 255U) / 256U) * 256U, 256, false);
                }
            }
            (void)sw_grid;
            dispatch_gemv(e, &L->ffn_down_shexp, e->s_mid, e->s_ffn_slots, e->n_embd, e->local_sh_dff, 1.0f, 0, true);
            for (uint32_t hi = 0; hi < n_hit; hi++) {
                uint32_t k = hit_k[hi];
                ds41_expert_loc_t *el = &L->experts[top_eids[k]];
                size_t mslot = (size_t)(hi + 1U) * e->d_ff;
                float *dslot = e->s_ffn_slots + (size_t)(hi + 1U) * e->n_embd;
                dispatch_expert_gemv(e, el->down_qt, el->down_gpu, e->s_mid + mslot, dslot, e->n_embd, e->d_ff, top_w[k], 0, false);
            }
            kred.nr = 1U + n_hit;
            kred.af = 0U;
            jko_gpu_enqueue_ex(e->gpu, &e->k_reduce_rows, &kred, sizeof(kred), red_grid, 256U, true);
        }

        // Step 3: Kick GPU doorbell IMMEDIATELY so FFN mHC + shared + resident hit experts run IN PARALLEL with NVMe wait!
        if (n_miss > 0) {
            jko_gpu_kick(e->gpu);
            uint64_t tw0 = jko_now_ns();
            for (uint32_t si = 0; si < e->n_shards; si++) {
                if (shard_touched[si] && e->shards[si].uring) braid_uring_wait(e->shards[si].uring, 0);
            }
            e->stats.nvme_wait_ms += (double)(jko_now_ns() - tw0) * 1e-6;
            jko_gpu_invalidate_gl2(e->gpu);
            for (uint32_t mi = 0; mi < n_miss; mi++) {
                uint32_t k = miss_k[mi];
                ds41_expert_loc_t *el = &L->experts[top_eids[k]];
                size_t slot = (size_t)mi * e->d_ff;
                dispatch_expert_gemv(e, el->gate_qt, miss_gate_p[mi], e->s_norm, e->s_gate + slot, e->d_ff, e->n_embd, 1.0f, 0, mi == 0);
                dispatch_expert_gemv(e, el->up_qt,   miss_up_p[mi],   e->s_norm, e->s_up   + slot, e->d_ff, e->n_embd, 1.0f, 0, false);
            }
            {
                uint32_t miss_sw = n_miss * e->d_ff;
                ka_swiglu_t ks2 = { (uint64_t)(uintptr_t)e->s_gate, (uint64_t)(uintptr_t)e->s_up,
                                    (uint64_t)(uintptr_t)e->s_mid, miss_sw, clim_ex };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ks2, sizeof(ks2), ((miss_sw + 255U) / 256U) * 256U, 256, true);
            }
            for (uint32_t mi = 0; mi < n_miss; mi++) {
                uint32_t k = miss_k[mi];
                ds41_expert_loc_t *el = &L->experts[top_eids[k]];
                size_t mslot = (size_t)mi * e->d_ff;
                float *dslot = e->s_ffn_slots + (size_t)mi * e->n_embd;
                dispatch_expert_gemv(e, el->down_qt, miss_down_p[mi], e->s_mid + mslot, dslot, e->n_embd, e->d_ff, top_w[k], 0, mi == 0);
            }
            kred.nr = n_miss;
            kred.af = 1U;
            jko_gpu_enqueue_ex(e->gpu, &e->k_reduce_rows, &kred, sizeof(kred), red_grid, 256U, true);
            // Dynamic W-TinyLFU Tier-1 promotion via 215 GB/s GPU Wave32 copy:
            // Uncapped promotion into never-used (min_h == 0) Tier-1 slots; cap <=4 evictions of active slots!
            int evict_done = 0;
            bool first_prom = true;
            for (uint32_t mi = 0; mi < n_miss; mi++) {
                uint32_t k = miss_k[mi];
                ds41_expert_loc_t *el = &L->experts[top_eids[k]];
                int vict = -1;
                uint16_t min_h = 0xFFFF;
                uint32_t min_s = 0xFFFFFFFFU;
                for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                    ds41_expert_loc_t *cand = &L->experts[ex];
                    if (cand->tier != 2 || cand->last_step == pos + 1) continue;
                    if (cand->gate_sz != el->gate_sz || cand->up_sz != el->up_sz || cand->down_sz != el->down_sz) continue;
                    if (cand->hit_cnt < min_h || (cand->hit_cnt == min_h && cand->last_step < min_s)) {
                        min_h = cand->hit_cnt; min_s = cand->last_step; vict = (int)ex;
                    }
                }
                if (vict >= 0 && ((min_h == 0 && el->hit_cnt >= 1) || (evict_done < 4 && el->hit_cnt >= 2 && min_h < el->hit_cnt))) {
                    uint64_t tp0 = jko_now_ns();
                    ds41_expert_loc_t *v = &L->experts[vict];
                    uint8_t *dst_g = (uint8_t *)v->gate_gpu;
                    uint8_t *dst_u = (uint8_t *)v->up_gpu;
                    uint8_t *dst_d = (uint8_t *)v->down_gpu;
                    dispatch_gpu_copy(e, dst_g, miss_gate_p[mi], el->gate_sz, first_prom);
                    dispatch_gpu_copy(e, dst_u, miss_up_p[mi],   el->up_sz,   false);
                    dispatch_gpu_copy(e, dst_d, miss_down_p[mi], el->down_sz, false);
                    first_prom = false;
                    v->tier = 0; v->gate_gpu = v->up_gpu = v->down_gpu = NULL;
                    el->tier = 2; el->gate_gpu = dst_g; el->up_gpu = dst_u; el->down_gpu = dst_d;
                    e->prof_prom_ns += jko_now_ns() - tp0;
                    e->prof_prom_cnt++;
                    if (min_h > 0) evict_done++;
                }
            }
        }
        if (e->tp) {
            if (braid_tp_wire_mode(e->tp) == TP_WIRE_Q8 && e->tp_tx_q8) {
                uint32_t nb = (uint32_t)(e->n_embd / TP_Q8_BLK_ELEMS);
                struct __attribute__((packed)) { uint64_t s, d; uint32_t nb; } kp = {
                    (uint64_t)(uintptr_t)e->s_ffn_out, (uint64_t)(uintptr_t)e->tp_tx_q8, nb
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_tp_pack_q8, &kp, sizeof(kp), ((nb + 3U) / 4U) * 128U, 128U, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_prepacked_q8(e->tp, e->tp_tx_q8, e->s_ffn_out, e->n_embd);
            } else {
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_sum(e->tp, e->s_ffn_out, e->n_embd);
            }
        }
        e->prof_moe_ns += jko_now_ns() - t_m0;

        // FFN mHC post-mix (NO flush needed! Next layer chains via AQL hardware barrier!)
        khp.x    = (uint64_t)(uintptr_t)e->s_ffn_out;
        khp.res  = (uint64_t)(uintptr_t)e->s_inpL;
        khp.post = (uint64_t)(uintptr_t)e->s_hc_ffn_post;
        khp.comb = (uint64_t)(uintptr_t)e->s_hc_ffn_comb;
        khp.out  = (uint64_t)(uintptr_t)e->s_inpL_next;
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_post, &khp, sizeof(khp), ((e->n_embd + 255U)/256U)*256U, 256U, true);
        swp = e->s_inpL; e->s_inpL = e->s_inpL_next; e->s_inpL_next = swp;
        swp = e->s_hc_pre_prev; e->s_hc_pre_prev = e->s_hc_ffn_pre; e->s_hc_ffn_pre = swp;
        has_pre_prev = true;
    }

    // 4. GPU-Native Fused Final (collapse + output_norm) -> LM head -> On-Device GPU Argmax (4 bytes read!)
    uint64_t t_lm0 = jko_now_ns();
    dispatch_hc_pre_rmsnorm(e, e->s_inpL, e->s_hc_pre_prev, e->output_norm.ptr, e->s_norm, e->n_embd, e->norm_eps, 1U, 1U, true);
    dispatch_gemv(e, &e->output, e->s_norm, e->s_logits, e->local_vocab, e->n_embd, 1.0f, 0, true);
    struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam_lm = {
        (uint64_t)(uintptr_t)e->s_logits, (uint64_t)(uintptr_t)e->s_argmax_out, e->local_vocab
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam_lm, sizeof(kam_lm), 256U, 256U, true);
    jko_gpu_flush_sync(e->gpu, NULL);
    e->prof_lm_ns += jko_now_ns() - t_lm0;

    if (out_logits) memcpy(out_logits, e->s_logits, e->local_vocab * 4);
    int32_t best = e->s_argmax_out[0];
    if (e->tp && e->local_vocab < e->n_vocab) {
        int32_t gbest = best;
        braid_tp_allreduce_argmax(e->tp, e->s_logits[best], best + (int32_t)(e->tp_rank * e->local_vocab), &gbest);
        best = gbest;
    }
    return best;
}

// ============================================================================
// Phase 2B: Batched B=1..5 Target Verify/Prefill + Native GPU DSpark Drafter
// ============================================================================
static void dispatch_gemm_b16(ds41_engine_t *e, const ds41_gpu_tensor_t *W, const float *x, float *y,
                              uint32_t M, uint32_t K, uint32_t B, float scale, uint32_t add_flag, bool barrier);

static void dispatch_gemm_b5(ds41_engine_t *e, const ds41_gpu_tensor_t *W, const float *x, float *y,
                             uint32_t M, uint32_t K, uint32_t B, float scale, uint32_t add_flag, bool barrier) {
    if (B == 1U && W->ggml_type != GGML_T_Q4_K) {
        dispatch_gemv(e, W, x, y, M, K, scale, add_flag, barrier);
        return;
    }
    if (W->ggml_type == GGML_T_JKO_D4) {
        if (B > 5U) {
            dispatch_gemm_b16(e, W, x, y, M, K, B, scale, add_flag, barrier);
            return;
        }
        uint32_t grid = ((M + 3U) / 4U) * 128U;
        ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       M, K, B, scale, add_flag };
        const jko_kernel_t *kern = (B <= 3U) ? &e->k_d4_b3 : &e->k_d4_b5;
        jko_gpu_enqueue_ex(e->gpu, kern, &ka, sizeof(ka), grid, 128, barrier);
        return;
    }
    if (B > 5U) {
        if (W->ggml_type == GGML_T_Q4_K && B <= 7U) {
            uint32_t grid = ((M + 3U) / 4U) * 128U;
            ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                           M, K, B, scale, add_flag };
            jko_gpu_enqueue_ex(e->gpu, &e->k_q4k_b7, &ka, sizeof(ka), grid, 128, barrier);
            return;
        }
        if (W->ggml_type == GGML_T_Q5_K || W->ggml_type == GGML_T_Q8_0 ||
            W->ggml_type == GGML_T_F32  || W->ggml_type == GGML_T_BF16) {
            dispatch_gemm_b16(e, W, x, y, M, K, B, scale, add_flag, barrier);
            return;
        }
        for (uint32_t off = 0; off < B; off += 5U) {
            uint32_t nb = (B - off < 5U) ? (B - off) : 5U;
            dispatch_gemm_b5(e, W, x + (size_t)off * K, y + (size_t)off * M, M, K, nb, scale, add_flag, off == 0 ? barrier : false);
        }
        return;
    }
    uint32_t grid = ((M + 3U) / 4U) * 128U;
    ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                   M, K, B, scale, add_flag };
    const jko_kernel_t *kern = (W->ggml_type == GGML_T_Q5_K) ? ((B <= 3U) ? &e->k_q5k_b3 : (B == 4U) ? &e->k_q5k_b4 : &e->k_q5k_b5) :
                               (W->ggml_type == GGML_T_Q4_K) ? &e->k_q4k_b5 :
                               (W->ggml_type == GGML_T_Q8_0) ? &e->k_q8_0_b5 :
                               (W->ggml_type == GGML_T_F32)  ? &e->k_f32_b5 : &e->k_bf16_b5;
    jko_gpu_enqueue_ex(e->gpu, kern, &ka, sizeof(ka), grid, 128, barrier);
}

static void dispatch_hc_mix_batch(ds41_engine_t *e, const float *inpL_b, const void *hc_fn,
                                  float *mixes_out_b, uint32_t D4, uint32_t B, float norm_eps, bool barrier) {
    if (B == 1U) {
        ka_hc_mix_t km = { (uint64_t)(uintptr_t)inpL_b, (uint64_t)(uintptr_t)hc_fn,
                           (uint64_t)(uintptr_t)mixes_out_b, D4, norm_eps };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_mix, &km, sizeof(km), 24U * 256U, 256U, barrier);
        return;
    }
    for (uint32_t off = 0; off < B; off += 8U) {
        uint32_t nb = (B - off < 8U) ? (B - off) : 8U;
        struct __attribute__((packed)) { uint64_t inp, fn, out; uint32_t D4, B; float eps; } ka = {
            (uint64_t)(uintptr_t)(inpL_b + (size_t)off * D4), (uint64_t)(uintptr_t)hc_fn,
            (uint64_t)(uintptr_t)(mixes_out_b + (size_t)off * 24U), D4, nb, norm_eps
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_mix_b8, &ka, sizeof(ka), 24U * 256U, 256U, off == 0 ? barrier : false);
    }
}

static void dispatch_hc_sk_batch(ds41_engine_t *e, const float *mixes_b, const void *scale, const void *base,
                                 float *pre_b, float *post_b, float *comb_b, float hc_eps, uint32_t iters,
                                 uint32_t B, bool barrier) {
    ka_hc_sk_t ks = { (uint64_t)(uintptr_t)mixes_b, (uint64_t)(uintptr_t)scale, (uint64_t)(uintptr_t)base,
                      (uint64_t)(uintptr_t)pre_b, (uint64_t)(uintptr_t)post_b, (uint64_t)(uintptr_t)comb_b,
                      hc_eps, iters };
    jko_gpu_enqueue_ex(e->gpu, &e->k_hc_sk_b, &ks, sizeof(ks), B * 32U, 32U, barrier);
}

static void dispatch_hc_post_batch(ds41_engine_t *e, const float *x_b, const float *res_b,
                                   const float *post_b, const float *comb_b, float *out_b,
                                   uint32_t D, uint32_t B, bool barrier) {
    uint32_t wpt = (D + 255U) / 256U;
    struct __attribute__((packed)) { uint64_t x, r, p, c, o; uint32_t D, wpt; } kp = {
        (uint64_t)(uintptr_t)x_b, (uint64_t)(uintptr_t)res_b, (uint64_t)(uintptr_t)post_b,
        (uint64_t)(uintptr_t)comb_b, (uint64_t)(uintptr_t)out_b, D, wpt
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_hc_post_b, &kp, sizeof(kp), B * wpt * 256U, 256U, barrier);
}

static void dispatch_q5k_wmma64_f16(ds41_engine_t *e, const ds41_gpu_tensor_t *W, const uint16_t *x_f16, float *y,
                                    uint32_t M, uint32_t K, uint32_t B, float scale, uint32_t add_flag, bool barrier) {
    uint32_t nbt64 = (B + 63U) / 64U;
    ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x_f16, (uint64_t)(uintptr_t)y,
                   M, K, B, scale, add_flag };
    const jko_kernel_t *kern = (W->ggml_type == GGML_T_JKO_D4) ? &e->k_d4_wmma64_f16 : &e->k_q5k_wmma64_f16;
    jko_gpu_enqueue_ex(e->gpu, kern, &ka, sizeof(ka), ((M + 63U) / 64U) * nbt64 * 128U, 128, barrier);
}

static void dispatch_quant_q8_256(ds41_engine_t *e, const float *src, int8_t *dst_i8, float *dst_sc,
                                  uint16_t *dst_sum_f16, uint32_t B, uint32_t K, uint32_t write_sum, bool barrier) {
    struct __attribute__((packed)) { uint64_t s, di, ds, dm; uint32_t B, K, ws; } kq = {
        (uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst_i8,
        (uint64_t)(uintptr_t)dst_sc, (uint64_t)(uintptr_t)dst_sum_f16, B, K, write_sum
    };
    uint32_t nb = K >> 8;
    jko_gpu_enqueue_ex(e->gpu, &e->k_quant_q8_256, &kq, sizeof(kq), ((B * nb + 3U) / 4U) * 128U, 128U, barrier);
}

static void dispatch_q5k_wmma32_i8(ds41_engine_t *e, const ds41_gpu_tensor_t *W, const int8_t *x_i8,
                                   const float *x_sc, const uint16_t *x_sum_f16, float *y,
                                   uint32_t M, uint32_t K, uint32_t B, float scale, uint32_t add_flag, bool barrier) {
    struct __attribute__((packed)) { uint64_t W, xi, xs, xm, y; uint32_t M, K, B; float sc; uint32_t af; } ka = {
        (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x_i8, (uint64_t)(uintptr_t)x_sc,
        (uint64_t)(uintptr_t)x_sum_f16, (uint64_t)(uintptr_t)y, M, K, B, scale, add_flag
    };
    uint32_t nbt32 = (B + 31U) / 32U;
    jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_wmma32_i8, &ka, sizeof(ka), ((M + 63U) / 64U) * nbt32 * 128U, 128U, barrier);
}

static void dispatch_gemm_b16(ds41_engine_t *e, const ds41_gpu_tensor_t *W, const float *x, float *y,
                              uint32_t M, uint32_t K, uint32_t B, float scale, uint32_t add_flag, bool barrier) {
    if (B <= 5U) {
        dispatch_gemm_b5(e, W, x, y, M, K, B, scale, add_flag, barrier);
        return;
    }
    uint32_t nbt = (B + 31U) / 32U;
    uint32_t wgrid_t = ((M + 63U) / 64U) * nbt * 128U;
    const size_t x_buf_cap = (size_t)DS41_PF_DENSE_MAX * (size_t)e->local_n_head * e->d_head;
    if (W->ggml_type == GGML_T_JKO_D4) {
        ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       M, K, B, scale, add_flag };
        if (B <= 16U) {
            jko_gpu_enqueue_ex(e->gpu, &e->k_d4_wmma16, &ka, sizeof(ka), ((M + 63U) / 64U) * 128U, 128, barrier);
        } else if (e->p_x_f16 && (size_t)B * K <= x_buf_cap) {
            dispatch_f32_to_f16(e, x, e->p_x_f16, B * K, barrier);
            dispatch_q5k_wmma64_f16(e, W, e->p_x_f16, y, M, K, B, scale, add_flag, true);
        } else {
            for (uint32_t off = 0; off < B; off += 16U) {
                uint32_t nb = (B - off < 16U) ? (B - off) : 16U;
                ka_b5_t k2 = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)(x + (size_t)off * K),
                               (uint64_t)(uintptr_t)(y + (size_t)off * M), M, K, nb, scale, add_flag };
                jko_gpu_enqueue_ex(e->gpu, &e->k_d4_wmma16, &k2, sizeof(k2), ((M + 63U) / 64U) * 128U, 128, off == 0 ? barrier : false);
            }
        }
        return;
    }
    if (W->ggml_type == GGML_T_Q5_K) {
        ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       M, K, B, scale, add_flag };
        if (B <= 16U) {
            jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_wmma16, &ka, sizeof(ka), ((M + 63U) / 64U) * 128U, 128, barrier);
        } else if (B <= 32U) {
            jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_wmma32_t, &ka, sizeof(ka), wgrid_t, 128, barrier);
        } else if (e->pf_dense_i8 && e->p_x_i8 && (K & 255U) == 0U && (size_t)B * K <= x_buf_cap) {
            // Wave 12C RDNA 3.5 INT8 WMMA32 Q5_K (21.9 TFLOP/s, 1.12x faster than FP16 WMMA64!)
            dispatch_quant_q8_256(e, x, e->p_x_i8, e->p_x_sc, e->p_x_sum_f16, B, K, 1U, barrier);
            dispatch_q5k_wmma32_i8(e, W, e->p_x_i8, e->p_x_sc, e->p_x_sum_f16, y, M, K, B, scale, add_flag, true);
        } else if (e->p_x_f16 && (size_t)B * K <= x_buf_cap) {
            // Wave 8C L2-Swizzled FP16-input Q5_K WMMA64 (20.45 TFLOPS, 3.25x faster!)
            dispatch_f32_to_f16(e, x, e->p_x_f16, B * K, barrier);
            dispatch_q5k_wmma64_f16(e, W, e->p_x_f16, y, M, K, B, scale, add_flag, true);
        } else {
            uint32_t nbt64 = (B + 63U) / 64U;
            jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_wmma64_t, &ka, sizeof(ka), ((M + 63U) / 64U) * nbt64 * 128U, 128, barrier);
        }
        return;
    }
    if (W->ggml_type == GGML_T_Q8_0 && (K & 31U) == 0U) {
        ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       M, K, B, scale, add_flag };
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_0_wmma32_t, &ka, sizeof(ka), wgrid_t, 128, barrier);
        return;
    }
    if (W->ggml_type == GGML_T_BF16 && (K & 31U) == 0U) {
        ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       M, K, B, scale, add_flag };
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_wmma32_t, &ka, sizeof(ka), wgrid_t, 128, barrier);
        return;
    }
    if (W->ggml_type == GGML_T_F32 && (K & 31U) == 0U) {
        ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       M, K, B, scale, add_flag };
        jko_gpu_enqueue_ex(e->gpu, &e->k_f32_wmma32_t, &ka, sizeof(ka), wgrid_t, 128, barrier);
        return;
    }
    uint32_t grid = ((M + 3U) / 4U) * 128U;
    if (W->ggml_type == GGML_T_BF16 || W->ggml_type == GGML_T_Q8_0 || W->ggml_type == GGML_T_F32) {
        const jko_kernel_t *kern = (W->ggml_type == GGML_T_Q8_0) ? &e->k_q8_0_b16 :
                                   (W->ggml_type == GGML_T_F32)  ? &e->k_f32_b16 : &e->k_bf16_b16;
        for (uint32_t off = 0; off < B; off += 16U) {
            uint32_t nb = (B - off < 16U) ? (B - off) : 16U;
            ka_b5_t ka = { (uint64_t)(uintptr_t)W->ptr, (uint64_t)(uintptr_t)(x + (size_t)off * K),
                           (uint64_t)(uintptr_t)(y + (size_t)off * M), M, K, nb, scale, add_flag };
            jko_gpu_enqueue_ex(e->gpu, kern, &ka, sizeof(ka), grid, 128, off == 0 ? barrier : false);
        }
        return;
    }
    for (uint32_t off = 0; off < B; off += 5U) {
        uint32_t nb = (B - off < 5U) ? (B - off) : 5U;
        dispatch_gemm_b5(e, W, x + (size_t)off * K, y + (size_t)off * M, M, K, nb, scale, add_flag, off == 0 ? barrier : false);
    }
}

static void dispatch_expert_gemm_b5(ds41_engine_t *e, uint32_t qtype, const void *W_ptr, const float *x, float *y,
                                    uint32_t M, uint32_t K, uint32_t mask, const float *w, uint32_t add_flag, bool barrier) {
    uint32_t grid = ((M + 3U) / 4U) * 128U;
    // Fast single-token path (3.74x faster for Q2_K, 1.75x faster for IQ*/MXFP4!)
    if (mask != 0U && (mask & (mask - 1U)) == 0U) {
        uint32_t b = (uint32_t)__builtin_ctz(mask);
        const float *xb = x + (size_t)b * K;
        float       *yb = y + (size_t)b * M;
        if (qtype == GGML_T_Q2_K) {
            ka_gemv_t ka = { (uint64_t)(uintptr_t)W_ptr, (uint64_t)(uintptr_t)xb, (uint64_t)(uintptr_t)yb,
                             M, K, w[b], add_flag };
            jko_gpu_enqueue_ex(e->gpu, &e->k_q2k, &ka, sizeof(ka), grid, 128, barrier);
        } else if (qtype == GGML_T_MXFP4) {
            ka_gemv_t ka = { (uint64_t)(uintptr_t)W_ptr, (uint64_t)(uintptr_t)xb, (uint64_t)(uintptr_t)yb,
                             M, K, w[b], add_flag };
            jko_gpu_enqueue_ex(e->gpu, &e->k_mxfp4, &ka, sizeof(ka), grid, 128, barrier);
        } else {
            dispatch_expert_gemv(e, qtype, W_ptr, xb, yb, M, K, w[b], add_flag, barrier);
        }
        return;
    }
    // Fast 2-token path (2.91x faster for Q2_K, 1.42x faster for IQ*!)
    if (__builtin_popcount(mask) == 2) {
        uint32_t b0 = (uint32_t)__builtin_ctz(mask);
        uint32_t b1 = (uint32_t)__builtin_ctz(mask & (mask - 1U));
        if (qtype == GGML_T_Q2_K) {
            struct __attribute__((packed)) {
                uint64_t W, x0, x1, y0, y1; uint32_t M, K; float w0, w1; uint32_t add;
            } ka2 = {
                (uint64_t)(uintptr_t)W_ptr,
                (uint64_t)(uintptr_t)(x + (size_t)b0 * K), (uint64_t)(uintptr_t)(x + (size_t)b1 * K),
                (uint64_t)(uintptr_t)(y + (size_t)b0 * M), (uint64_t)(uintptr_t)(y + (size_t)b1 * M),
                M, K, w[b0], w[b1], add_flag
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_q2k_b2, &ka2, sizeof(ka2), grid, 128, barrier);
            return;
        }
        if (qtype == GGML_T_IQ1_M || qtype == GGML_T_IQ2_XXS || qtype == GGML_T_IQ2_XS) {
            int qi = (qtype == GGML_T_IQ1_M) ? 0 : (qtype == GGML_T_IQ2_XXS) ? 1 : 2;
            struct __attribute__((packed)) {
                uint64_t W, x0, x1, y0, y1, l; uint32_t M, K; float w0, w1; uint32_t add;
            } ka2 = {
                (uint64_t)(uintptr_t)W_ptr,
                (uint64_t)(uintptr_t)(x + (size_t)b0 * K), (uint64_t)(uintptr_t)(x + (size_t)b1 * K),
                (uint64_t)(uintptr_t)(y + (size_t)b0 * M), (uint64_t)(uintptr_t)(y + (size_t)b1 * M),
                (uint64_t)(uintptr_t)e->d_luts, M, K, w[b0], w[b1], add_flag
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_iq_b2[qi], &ka2, sizeof(ka2), grid, 128, barrier);
            return;
        }
    }
    // Fast 3-token path (2x-MLP direct B=3, 2.03x faster than Wave-1 b5!)
    if (__builtin_popcount(mask) == 3 &&
        (qtype == GGML_T_IQ1_M || qtype == GGML_T_IQ2_XXS || qtype == GGML_T_IQ2_XS)) {
        uint32_t m0 = mask;
        uint32_t b0 = (uint32_t)__builtin_ctz(m0); m0 &= (m0 - 1U);
        uint32_t b1 = (uint32_t)__builtin_ctz(m0); m0 &= (m0 - 1U);
        uint32_t b2 = (uint32_t)__builtin_ctz(m0);
        int qi = (qtype == GGML_T_IQ1_M) ? 0 : (qtype == GGML_T_IQ2_XXS) ? 1 : 2;
        struct __attribute__((packed)) {
            uint64_t W, x0, x1, x2, y0, y1, y2, l; uint32_t M, K; float w0, w1, w2; uint32_t add;
        } ka3 = {
            (uint64_t)(uintptr_t)W_ptr,
            (uint64_t)(uintptr_t)(x + (size_t)b0 * K), (uint64_t)(uintptr_t)(x + (size_t)b1 * K), (uint64_t)(uintptr_t)(x + (size_t)b2 * K),
            (uint64_t)(uintptr_t)(y + (size_t)b0 * M), (uint64_t)(uintptr_t)(y + (size_t)b1 * M), (uint64_t)(uintptr_t)(y + (size_t)b2 * M),
            (uint64_t)(uintptr_t)e->d_luts, M, K, w[b0], w[b1], w[b2], add_flag
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_iq_b3[qi], &ka3, sizeof(ka3), grid, 128, barrier);
        return;
    }
    if ((mask & ~31U) != 0U) {
        uint32_t lo = mask & 31U;
        uint32_t hi = mask & ~31U;
        bool bar = barrier;
        if (lo != 0U) {
            dispatch_expert_gemm_b5(e, qtype, W_ptr, x, y, M, K, lo, w, add_flag, bar);
            bar = false;
        }
        if (__builtin_popcount(hi) == 2 &&
            (qtype == GGML_T_Q2_K || qtype == GGML_T_IQ1_M || qtype == GGML_T_IQ2_XXS || qtype == GGML_T_IQ2_XS)) {
            dispatch_expert_gemm_b5(e, qtype, W_ptr, x, y, M, K, hi, w, add_flag, bar);
        } else {
            while (hi != 0U) {
                uint32_t bit = hi & (~hi + 1U);
                dispatch_expert_gemm_b5(e, qtype, W_ptr, x, y, M, K, bit, w, add_flag, bar);
                bar = false;
                hi &= ~bit;
            }
        }
        return;
    }
    if (qtype == GGML_T_Q2_K) {
        ka_mx_b5_t ka = { (uint64_t)(uintptr_t)W_ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                          M, K, mask, w[0], w[1], w[2], w[3], w[4], add_flag };
        jko_gpu_enqueue_ex(e->gpu, &e->k_q2k_b5, &ka, sizeof(ka), grid, 128, barrier);
        return;
    }
    if (qtype == GGML_T_MXFP4) {
        ka_mx_b5_t ka = { (uint64_t)(uintptr_t)W_ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                          M, K, mask, w[0], w[1], w[2], w[3], w[4], add_flag };
        jko_gpu_enqueue_ex(e->gpu, &e->k_mxfp4_b5, &ka, sizeof(ka), grid, 128, barrier);
    } else {
        ka_iq_b5_t ka = { (uint64_t)(uintptr_t)W_ptr, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                          (uint64_t)(uintptr_t)e->d_luts, M, K, mask, w[0], w[1], w[2], w[3], w[4], add_flag };
        const jko_kernel_t *kern = (qtype == GGML_T_IQ1_M)   ? &e->k_iq1m_b5 :
                                   (qtype == GGML_T_IQ2_XXS) ? &e->k_iq2xxs_b5 : &e->k_iq2xs_b5;
        jko_gpu_enqueue_ex(e->gpu, kern, &ka, sizeof(ka), grid, 128, barrier);
    }
}

static ds41_gpu_tensor_t *match_dspark_tensor(ds41_dspark_t *ds, const char *name, int *out_layer) {
    if (strcmp(name, "fc.weight") == 0 || strcmp(name, "dflash.fc.weight") == 0) { *out_layer = -1; return &ds->fc; }
    if (strcmp(name, "enc.output_norm.weight") == 0 || strcmp(name, "dflash.hidden_norm.weight") == 0) { *out_layer = -1; return &ds->enc_output_norm; }
    if (strcmp(name, "output_norm.weight") == 0) { *out_layer = -1; return &ds->output_norm; }
    if (strcmp(name, "markov_w1.weight") == 0 || strcmp(name, "dflash.dspark.markov.w1") == 0) { *out_layer = -1; return &ds->markov_w1; }
    if (strcmp(name, "markov_w2.weight") == 0 || strcmp(name, "dflash.dspark.markov.w2") == 0) { *out_layer = -1; return &ds->markov_w2; }
    if (strcmp(name, "conf_proj.weight") == 0 || strcmp(name, "dflash.dspark.confidence.weight") == 0) { *out_layer = -1; return &ds->conf_proj; }
    if (strcmp(name, "dflash.dspark.confidence.bias") == 0) { *out_layer = -1; return &ds->conf_bias; }
    if (strncmp(name, "blk.", 4) != 0) return NULL;
    const char *dot = strchr(name + 4, '.');
    if (!dot) return NULL;
    int il = atoi(name + 4);
    if (il < 0 || il >= (int)ds->n_layers) return NULL;
    *out_layer = il;
    const char *sub = dot + 1;
    ds41_dspark_layer_t *L = &ds->layers[il];
    if (strcmp(sub, "attn_norm.weight") == 0)      return &L->attn_norm;
    if (strcmp(sub, "attn_sinks.weight") == 0)     return &L->attn_sinks;
    if (strcmp(sub, "attn_q_a.weight") == 0)       return &L->wq_a;
    if (strcmp(sub, "attn_q_a_norm.weight") == 0)  return &L->attn_q_a_norm;
    if (strcmp(sub, "attn_q_b.weight") == 0)       return &L->wq_b;
    if (strcmp(sub, "attn_kv.weight") == 0)        return &L->wkv;
    if (strcmp(sub, "attn_kv_a_norm.weight") == 0) return &L->attn_kv_norm;
    if (strcmp(sub, "attn_output_a.weight") == 0)  return &L->wo_a;
    if (strcmp(sub, "attn_output_b.weight") == 0)  return &L->wo_b;
    if (strcmp(sub, "hc_attn_fn.weight") == 0)     return &L->hc_attn_fn;
    if (strcmp(sub, "hc_attn_base.weight") == 0)   return &L->hc_attn_base;
    if (strcmp(sub, "hc_attn_scale.weight") == 0)  return &L->hc_attn_scale;
    if (strcmp(sub, "hc_ffn_fn.weight") == 0)      return &L->hc_ffn_fn;
    if (strcmp(sub, "hc_ffn_base.weight") == 0)    return &L->hc_ffn_base;
    if (strcmp(sub, "hc_ffn_scale.weight") == 0)   return &L->hc_ffn_scale;
    if (strcmp(sub, "ffn_norm.weight") == 0)       return &L->ffn_norm;
    if (strcmp(sub, "ffn_gate_inp.weight") == 0)   return &L->ffn_gate_inp;
    if (strcmp(sub, "exp_probs_b.bias") == 0)      return &L->exp_probs_b;
    if (strcmp(sub, "ffn_gate_shexp.weight") == 0) return &L->ffn_gate_shexp;
    if (strcmp(sub, "ffn_up_shexp.weight") == 0)   return &L->ffn_up_shexp;
    if (strcmp(sub, "ffn_down_shexp.weight") == 0) return &L->ffn_down_shexp;
    if (strcmp(sub, "ffn_gate_exps.weight") == 0)  return &L->ffn_gate_exps;
    if (strcmp(sub, "ffn_up_exps.weight") == 0)    return &L->ffn_up_exps;
    if (strcmp(sub, "ffn_down_exps.weight") == 0)  return &L->ffn_down_exps;
    return NULL;
}

int ds41_dspark_load_internal(ds41_engine_t *e, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(f); return -1; }
    (void)rd_u32(f);
    uint64_t nt  = rd_u64(f);
    uint64_t nkv = rd_u64(f);

    ds41_dspark_t *ds = calloc(1, sizeof(*ds));
    ds->n_layers           = 3;
    ds->n_experts          = 128;
    ds->n_active           = 3;
    ds->d_ff               = 2304;
    ds->block_size         = 5;
    ds->mask_token_id      = 128799;
    ds->target_layers[0]   = 37; ds->target_layers[1] = 38; ds->target_layers[2] = 39;
    ds->sample_from_anchor = true;
    ds->norm_eps           = 1e-20f;
    ds->hc_eps             = 1e-6f;
    ds->hc_sinkhorn        = 20;
    ds->exp_w_scale        = 1.5f;
    ds->rope_freq_base     = 10000.0f;
    ds->swiglu_clamp       = 10.0f;

    char key[160];
    for (uint64_t i = 0; i < nkv; i++) {
        rd_str(f, key, sizeof(key));
        uint32_t vt = rd_u32(f);
        if (strcmp(key, "dflash.block_count") == 0 || strcmp(key, "deepseek41-dflash-draft.block_count") == 0) ds->n_layers = rd_u32(f);
        else if (strcmp(key, "dflash.expert_count") == 0 || strcmp(key, "deepseek41-dflash-draft.expert_count") == 0) ds->n_experts = rd_u32(f);
        else if (strcmp(key, "dflash.expert_used_count") == 0 || strcmp(key, "deepseek41-dflash-draft.expert_used_count") == 0) ds->n_active = rd_u32(f);
        else if (strcmp(key, "dflash.expert_feed_forward_length") == 0 || strcmp(key, "deepseek41-dflash-draft.expert_feed_forward_length") == 0) ds->d_ff = rd_u32(f);
        else if (strcmp(key, "dflash.block_size") == 0 || strcmp(key, "deepseek41-dflash-draft.dflash.block_size") == 0) ds->block_size = rd_u32(f);
        else if (strcmp(key, "dflash.attention.layer_norm_rms_epsilon") == 0 || strcmp(key, "deepseek41-dflash-draft.attention.layer_norm_rms_epsilon") == 0) ds->norm_eps = rd_f32(f);
        else if (strcmp(key, "dflash.hyper_connection.epsilon") == 0 || strcmp(key, "deepseek41-dflash-draft.hyper_connection.epsilon") == 0) ds->hc_eps = rd_f32(f);
        else if (strcmp(key, "dflash.hyper_connection.sinkhorn_iterations") == 0 || strcmp(key, "deepseek41-dflash-draft.hyper_connection.sinkhorn_iterations") == 0) ds->hc_sinkhorn = rd_u32(f);
        else if (strcmp(key, "dflash.expert_weights_scale") == 0 || strcmp(key, "deepseek41-dflash-draft.expert_weights_scale") == 0) ds->exp_w_scale = rd_f32(f);
        else if (strcmp(key, "dflash.rope.freq_base") == 0 || strcmp(key, "deepseek41-dflash-draft.rope.freq_base") == 0) ds->rope_freq_base = rd_f32(f);
        else if (strcmp(key, "tokenizer.ggml.mask_token_id") == 0 || strcmp(key, "deepseek41-dflash-draft.dflash.mask_token_id") == 0) ds->mask_token_id = rd_u32(f);
        else if (strcmp(key, "dflash.sample_from_anchor") == 0 && vt == 7) {
            uint8_t b = 0; (void)fread(&b, 1, 1, f); ds->sample_from_anchor = (b != 0);
        } else if ((strcmp(key, "dflash.target_layers") == 0 || strcmp(key, "deepseek41-dflash-draft.dflash.target_layer_ids") == 0) && vt == 9) {
            (void)rd_u32(f); uint64_t cnt = rd_u64(f);
            for (uint64_t j = 0; j < cnt; j++) {
                int32_t v = (int32_t)rd_u32(f);
                if (j < 3) ds->target_layers[j] = v;
            }
        } else {
            skip_gguf_val(f, vt);
        }
    }

    ds41_tloc_t *locs = calloc(nt, sizeof(*locs));
    for (uint64_t t = 0; t < nt; t++) {
        ds41_tloc_t *loc = &locs[t];
        rd_str(f, loc->name, sizeof(loc->name));
        loc->n_dims = rd_u32(f);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < loc->n_dims; d++) {
            uint64_t dim = rd_u64(f);
            if (d < 4) loc->dims[d] = dim;
            numel *= dim;
        }
        loc->ggml_type  = rd_u32(f);
        loc->abs_offset = rd_u64(f);
        size_t be = ggml_type_blk_elems(loc->ggml_type);
        size_t bb = ggml_type_blk_bytes(loc->ggml_type);
        loc->nbytes = ((numel + be - 1) / be) * bb;
    }
    uint64_t data_off = jkob_align_up((uint64_t)ftello(f), 32);
    fclose(f);

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { free(locs); free(ds); return -1; }

    uint64_t t0 = jko_now_ns();
    ds->tp_sharded = (e->tp_size == 2U && e->dspark_tp_sharded && ((e->n_vocab & 1U) == 0U));
    if (ds->tp_sharded) {
        ds->local_n_head   = e->local_n_head;
        ds->local_o_groups = e->local_o_groups;
        uint32_t blk_tot   = ds->d_ff / 256U;
        uint32_t blk0      = (blk_tot + 1U) / 2U;
        ds->local_sh_dff   = (e->tp_rank == 0U) ? (blk0 * 256U) : ((blk_tot - blk0) * 256U);
        ds->local_sh_off   = (e->tp_rank == 0U) ? 0U : (blk0 * 256U);
        ds->local_vocab    = e->n_vocab / 2U;
    } else {
        ds->local_n_head   = e->n_head;
        ds->local_o_groups = e->o_groups;
        ds->local_sh_dff   = ds->d_ff;
        ds->local_sh_off   = 0U;
        ds->local_vocab    = e->n_vocab;
    }

    bump_pool_t ds_pool = { .budget = 10ULL << 30, .is_tier1 = true, .eng = e };
    size_t loaded = 0;
    for (uint64_t t = 0; t < nt; t++) {
        const ds41_tloc_t *loc = &locs[t];
        int il = -1;
        ds41_gpu_tensor_t *gt = match_dspark_tensor(ds, loc->name, &il);
        if (!gt) continue;
        bool upcast_hc_f16 = (il >= 0 && loc->ggml_type == GGML_T_F16 &&
                              (gt == &ds->layers[il].hc_attn_fn || gt == &ds->layers[il].hc_ffn_fn));
        size_t   load_sz  = loc->nbytes;
        uint64_t load_off = data_off + loc->abs_offset;
        bool     col_split_wo_b = false;
        bool     col_split_shdn = false;
        bool     exp_split_eo   = false;

        if (ds->tp_sharded) {
            if (il >= 0) {
                ds41_dspark_layer_t *L = &ds->layers[il];
                if (gt == &L->wq_b || gt == &L->attn_sinks || gt == &L->wo_a) {
                    load_sz  = loc->nbytes / 2;
                    load_off = data_off + loc->abs_offset + (uint64_t)e->tp_rank * load_sz;
                } else if (gt == &L->wo_b) {
                    load_sz        = loc->nbytes / 2;
                    col_split_wo_b = true;
                } else if (gt == &L->ffn_gate_shexp || gt == &L->ffn_up_shexp) {
                    size_t row_b = loc->nbytes / ds->d_ff;
                    load_sz  = (size_t)ds->local_sh_dff * row_b;
                    load_off = data_off + loc->abs_offset + (uint64_t)ds->local_sh_off * row_b;
                } else if (gt == &L->ffn_down_shexp) {
                    size_t row_b = loc->nbytes / e->n_embd;
                    size_t blk_b = row_b / (ds->d_ff / 256U);
                    load_sz        = (size_t)e->n_embd * (ds->local_sh_dff / 256U) * blk_b;
                    col_split_shdn = true;
                } else if (gt == &L->ffn_gate_exps || gt == &L->ffn_up_exps || gt == &L->ffn_down_exps) {
                    size_t per_exp = loc->nbytes / ds->n_experts;
                    uint32_t n_loc = (ds->n_experts + (1U - e->tp_rank)) / 2U;
                    load_sz      = (size_t)n_loc * per_exp;
                    exp_split_eo = true;
                }
            } else if (gt == &ds->markov_w2) {
                load_sz  = loc->nbytes / 2;
                load_off = data_off + loc->abs_offset + (uint64_t)e->tp_rank * load_sz;
            }
        }

        size_t alloc_sz = upcast_hc_f16 ? (load_sz * 2) : load_sz;
        void *dst = bump_alloc(&ds_pool, alloc_sz, 256);
        if (!dst) { close(fd); free(locs); free(ds); return -1; }
        if (upcast_hc_f16) {
            uint16_t *tmp16 = malloc(loc->nbytes);
            if (!tmp16 || pread_full(fd, tmp16, loc->nbytes, data_off + loc->abs_offset) != 0) {
                free(tmp16); close(fd); free(locs); free(ds); return -1;
            }
            float *f32 = (float *)dst;
            size_t n16 = loc->nbytes / 2;
            for (size_t i = 0; i < n16; i++) f32[i] = ds41_fp16_to_f32(tmp16[i]);
            free(tmp16);
            gt->ggml_type = GGML_T_F32;
        } else if (col_split_wo_b || col_split_shdn) {
            uint8_t *tmp_full = malloc(loc->nbytes);
            if (!tmp_full || pread_full(fd, tmp_full, loc->nbytes, data_off + loc->abs_offset) != 0) {
                free(tmp_full); close(fd); free(locs); free(ds); return -1;
            }
            size_t full_rb = loc->nbytes / e->n_embd;
            size_t loc_rb  = load_sz / e->n_embd;
            size_t col_off = col_split_wo_b
                           ? (size_t)e->tp_rank * loc_rb
                           : (size_t)(ds->local_sh_off / 256U) * (full_rb / (ds->d_ff / 256U));
            uint8_t *dp = (uint8_t *)dst;
            for (uint32_t r = 0; r < e->n_embd; r++) {
                memcpy(dp + (size_t)r * loc_rb, tmp_full + (size_t)r * full_rb + col_off, loc_rb);
            }
            free(tmp_full);
            gt->ggml_type = loc->ggml_type;
        } else if (exp_split_eo) {
            size_t per_exp = loc->nbytes / ds->n_experts;
            uint8_t *dp = (uint8_t *)dst;
            uint32_t slot = 0;
            for (uint32_t eid = e->tp_rank; eid < ds->n_experts; eid += 2U) {
                if (pread_full(fd, dp + (size_t)slot * per_exp, per_exp,
                               data_off + loc->abs_offset + (uint64_t)eid * per_exp) != 0) {
                    close(fd); free(locs); free(ds); return -1;
                }
                slot++;
            }
            gt->ggml_type = loc->ggml_type;
        } else {
            if (pread_full(fd, dst, load_sz, load_off) != 0) {
                close(fd); free(locs); free(ds); return -1;
            }
            gt->ggml_type = loc->ggml_type;
        }
        gt->ptr = dst;
        memcpy(gt->dims, loc->dims, sizeof(loc->dims));
        loaded += alloc_sz;

        if (gt == &ds->markov_w1) {
            ds->h_markov_w1 = malloc(loc->nbytes);
            memcpy(ds->h_markov_w1, dst, loc->nbytes);
        } else if (gt == &ds->conf_proj) {
            if (loc->ggml_type == GGML_T_F16) {
                size_t n16 = loc->nbytes / 2;
                ds->h_conf_proj = malloc(n16 * sizeof(float));
                const uint16_t *src16 = (const uint16_t *)dst;
                for (size_t i = 0; i < n16; i++) ds->h_conf_proj[i] = ds41_fp16_to_f32(src16[i]);
            } else {
                ds->h_conf_proj = malloc(loc->nbytes);
                memcpy(ds->h_conf_proj, dst, loc->nbytes);
            }
        } else if (gt == &ds->conf_bias && loc->nbytes >= 4) {
            memcpy(&ds->conf_bias_val, dst, 4);
        } else if (il >= 0 && gt == &ds->layers[il].exp_probs_b) {
            ds->layers[il].h_exp_probs_b = malloc(loc->nbytes);
            memcpy(ds->layers[il].h_exp_probs_b, dst, loc->nbytes);
        } else if (il >= 0) {
            if (gt == &ds->layers[il].ffn_gate_exps) ds->layers[il].gate_exp_sz = loc->nbytes / ds->n_experts;
            if (gt == &ds->layers[il].ffn_up_exps)   ds->layers[il].up_exp_sz   = loc->nbytes / ds->n_experts;
            if (gt == &ds->layers[il].ffn_down_exps) ds->layers[il].down_exp_sz = loc->nbytes / ds->n_experts;
        }
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    free(locs);

    for (uint32_t dl = 0; dl < ds->n_layers; dl++) {
        // 128 SWA ring slots + 5 temporary block-attention slots = 133 slots (GPU-cached!)
        ds->kv_raw[dl] = ds41_alloc_cached(e, (size_t)(DS41_SWA + DS41_BATCH_MAX) * e->d_head * sizeof(float));
    }
    ds->d_inp_g     = ds41_alloc_cached(e, (size_t)DS41_BATCH_MAX * e->n_embd * 4);
    ds->d_markov_x  = ds41_alloc_cached(e, 256 * 4);
    ds->d_conf_out  = jko_gpu_alloc_uma(e->gpu, 8 * sizeof(float));
    ds->d_top2_idx  = jko_gpu_alloc_uma(e->gpu, 4 * sizeof(int32_t));
    ds->d_top2_val  = jko_gpu_alloc_uma(e->gpu, 4 * sizeof(float));
    if (ds->h_conf_proj) {
        size_t cp_len = (size_t)e->n_embd + 256U;
        ds->d_conf_proj_f32 = ds41_alloc_cached(e, cp_len * sizeof(float));
        memcpy(ds->d_conf_proj_f32, ds->h_conf_proj, cp_len * sizeof(float));
    }
    ds->d_mask_embd = calloc(e->n_embd, sizeof(float));
    size_t emb_row_b = (e->n_embd / 256) * 176;
    uint32_t mid = (ds->mask_token_id < e->n_vocab) ? ds->mask_token_id : 0;
    dequant_q5k_row((const uint8_t *)e->tok_embd.ptr + (size_t)mid * emb_row_b, ds->d_mask_embd, e->n_embd);

    e->dspark = ds;
    const char *ds_qstr = (ds->n_layers > 0 && ds->layers[0].ffn_gate_exps.ggml_type == GGML_T_Q2_K) ? "Q2_K" : "MXFP4";
    printf("  [DSpark GPU Drafter%s] Loaded %.2f GiB (%uL x %u %s experts, B=%u, layers=[%d,%d,%d], mask=%u) in %.1fs\n",
           ds->tp_sharded ? " TP=2" : "",
           (double)loaded / (1024.0 * 1024.0 * 1024.0), ds->n_layers, ds->n_experts, ds_qstr, ds->block_size,
           ds->target_layers[0], ds->target_layers[1], ds->target_layers[2], ds->mask_token_id,
           (double)(jko_now_ns() - t0) * 1e-9);
    return 0;
}

// GPU-packed Q8_128 / BF16 / FP32 TP=2 AllReduce helper for small/medium payloads (B <= 128)
static void ds41_tp_allreduce_vec(ds41_engine_t *e, float *buf, size_t tot) {
    if (!e->tp || tot == 0) return;
    if (braid_tp_wire_mode(e->tp) == TP_WIRE_Q8 && e->tp_tx_q8 &&
        (tot % TP_Q8_BLK_ELEMS) == 0ULL &&
        (tot / TP_Q8_BLK_ELEMS) * TP_Q8_BLK_BYTES <= e->tp_tx_q8_cap) {
        uint32_t nb = (uint32_t)(tot / TP_Q8_BLK_ELEMS);
        struct __attribute__((packed)) { uint64_t s, d; uint32_t nb; } kp = {
            (uint64_t)(uintptr_t)buf, (uint64_t)(uintptr_t)e->tp_tx_q8, nb
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_tp_pack_q8, &kp, sizeof(kp), ((nb + 3U) / 4U) * 128U, 128U, true);
        jko_gpu_flush_sync(e->gpu, NULL);
        braid_tp_allreduce_prepacked_q8(e->tp, e->tp_tx_q8, buf, tot);
    } else {
        jko_gpu_flush_sync(e->gpu, NULL);
        braid_tp_allreduce_sum(e->tp, buf, tot);
    }
}

// Async io_uring Engram prefetch for ALL B tokens in one batch!
static void prefetch_engram_batch_async(ds41_engine_t *e, uint32_t pos0, uint32_t B) {
    ds41_engram_prefetch(e, e->engram_raw_buf, pos0, B);
}

// Exact lossless KV rollback after a B-token verify step accepts n_acc in [1..B]
static void ds41_rollback_kv(ds41_engine_t *e, uint32_t pos0, uint32_t B, uint32_t n_acc) {
    if (n_acc >= B) return;
    // 1. Restore overwritten SWA-128 raw ring slots [pos0 + n_acc .. pos0 + B - 1] on CPU before any GPU queue ops
    for (uint32_t il = 0; il < e->n_layers; il++) {
        for (uint32_t b = n_acc; b < B; b++) {
            uint32_t slot = (pos0 + b) % DS41_SWA;
            memcpy(e->kv_raw[il] + (size_t)slot * e->d_head,
                   e->rb_kv_raw[il] + (size_t)b * e->d_head, e->d_head * sizeof(float));
        }
    }
    // 2. Restore compressed KV length & ratio-2 pending state, then flush so next step starts with SYSTEM acquire!
    bool queued = false;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        if (e->kv_src[il] == (int32_t)il) {
            uint32_t idx = n_acc - 1;
            e->kv_comp_len[il]   = e->rb_comp_len[il][idx];
            e->comp_has_pend[il] = e->rb_comp_has_pend[il][idx];
            e->comp_pend_pos[il] = e->rb_comp_pend_pos[il][idx];
            if (e->comp_has_pend[il]) {
                dispatch_gpu_copy(e, e->comp_pend_kv[il], e->rb_comp_pend_kv[il] + (size_t)idx * e->d_head, e->d_head * 4, false);
                dispatch_gpu_copy(e, e->comp_pend_sc[il], e->rb_comp_pend_sc[il] + (size_t)idx * e->d_head, e->d_head * 4, false);
                queued = true;
            }
        }
    }
    if (queued) jko_gpu_flush_sync(e->gpu, NULL);
}

// Exact lossless KV rollback after a B=8..24 copy-spec PLU verify accepts n_acc in [1..B]
static void ds41_rollback_copy_kv(ds41_engine_t *e, uint32_t pos0, uint32_t B, uint32_t n_acc) {
    if (n_acc >= B || B > DS41_COPY_MAX) return;
    // 1. Restore overwritten SWA-128 raw ring slots [pos0 + n_acc .. pos0 + B - 1]
    for (uint32_t il = 0; il < e->n_layers; il++) {
        for (uint32_t b = n_acc; b < B; b++) {
            uint32_t slot = (pos0 + b) % DS41_SWA;
            memcpy(e->kv_raw[il] + (size_t)slot * e->d_head,
                   e->rb_kv_raw[il] + (size_t)b * e->d_head, e->d_head * sizeof(float));
        }
    }
    // 2. Restore compressed KV length & exact ratio-2 pending state from saved p_comp_v/s[n_acc - 1]!
    bool queued = false;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        if (e->kv_src[il] == (int32_t)il) {
            int32_t ratio = e->compress_ratios[il];
            uint32_t base_len  = e->rb_pf_base_len[il];
            uint32_t base_pend = (uint32_t)e->rb_pf_base_pend[il];
            if (ratio <= 1) {
                e->kv_comp_len[il]   = base_len + n_acc;
                e->comp_has_pend[il] = false;
            } else {
                e->kv_comp_len[il]   = base_len + (base_pend + n_acc) / 2U;
                bool hp              = (((base_pend + n_acc) & 1U) != 0U);
                e->comp_has_pend[il] = hp;
                if (hp && e->rb_pf_comp_v[il] && e->rb_pf_comp_s[il]) {
                    uint32_t idx = n_acc - 1U;
                    e->comp_pend_pos[il] = pos0 + idx;
                    dispatch_gpu_copy(e, e->comp_pend_kv[il], e->rb_pf_comp_v[il] + (size_t)idx * e->d_head, e->d_head * 4, false);
                    dispatch_gpu_copy(e, e->comp_pend_sc[il], e->rb_pf_comp_s[il] + (size_t)idx * e->d_head, e->d_head * 4, false);
                    queued = true;
                }
            }
        }
    }
    if (queued) jko_gpu_flush_sync(e->gpu, NULL);
}

// Commit winning branch (Branch A: {0,1,2} or Branch B: {0,3,4}) after a 5-slot 2-branch tree verify!
static void ds41_commit_tree5(ds41_engine_t *e, uint32_t pos0, bool win_b, uint32_t n_acc, const int32_t tree_toks[5]) {
    uint32_t win[3] = { 0U, win_b ? 3U : 1U, win_b ? 4U : 2U };
    for (uint32_t a = 0; a < n_acc; a++) e->tok_hist[pos0 + a] = tree_toks[win[a]];
    bool first_cp = true;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        float *kvt = e->s_kv_tree + (size_t)il * DS41_BATCH_MAX * e->d_head;
        for (uint32_t a = 0; a < n_acc; a++) {
            uint32_t slot = (pos0 + a) % DS41_SWA;
            dispatch_gpu_copy(e, e->kv_raw[il] + (size_t)slot * e->d_head,
                              kvt + (size_t)win[a] * e->d_head, e->d_head * 4, first_cp);
            first_cp = false;
        }
        if (e->kv_src[il] == (int32_t)il) {
            uint32_t last_slot = win[n_acc - 1];
            if (win_b && n_acc >= 2) {
                uint32_t b_em = e->rb_tree_b_cnt[il][n_acc - 2];
                if (b_em > 0) {
                    size_t row_f = e->d_head + e->idx_dim;
                    float *dst = e->kv_comp[il] + (size_t)e->rb_tree_b_base[il] * row_f;
                    float *src = e->kv_comp[il] + (size_t)(e->rb_tree_b_base[il] + 2U) * row_f;
                    dispatch_gpu_copy(e, dst, src, (size_t)b_em * row_f * 4, false);
                }
            }
            e->kv_comp_len[il]   = e->rb_comp_len[il][last_slot];
            e->comp_has_pend[il] = e->rb_comp_has_pend[il][last_slot];
            e->comp_pend_pos[il] = e->rb_comp_pend_pos[il][last_slot];
            if (e->comp_has_pend[il]) {
                dispatch_gpu_copy(e, e->comp_pend_kv[il], e->rb_comp_pend_kv[il] + (size_t)last_slot * e->d_head, e->d_head * 4, false);
                dispatch_gpu_copy(e, e->comp_pend_sc[il], e->rb_comp_pend_sc[il] + (size_t)last_slot * e->d_head, e->d_head * 4, false);
            }
        }
    }
    if (win_b && n_acc >= 2 && e->dspark) {
        size_t f_bytes = 3ULL * e->n_embd * 4;
        dispatch_gpu_copy(e, e->s_feat15360_b + 3ULL * e->n_embd,
                          e->s_feat15360_b + 3ULL * 3ULL * e->n_embd, f_bytes, false);
        if (n_acc >= 3) {
            dispatch_gpu_copy(e, e->s_feat15360_b + 2ULL * 3ULL * e->n_embd,
                              e->s_feat15360_b + 4ULL * 3ULL * e->n_embd, f_bytes, false);
        }
    }
    jko_gpu_flush_sync(e->gpu, NULL);
}

// Full Batched B=1..5 Target Forward Pass (used for Batched Prefill, Linear DSpark Verify, & 2-Branch Tree Verify!)
// Reads dense spine ONCE for all B tokens + deduplicates active routed experts across all B tokens!
static int ds41_step_batch(ds41_engine_t *e, const int32_t *tokens, uint32_t pos0, uint32_t B,
                           int32_t *out_next, bool capture_dspark_feat, bool save_rollback,
                           bool engram_prefetched, bool is_tree, bool sharded_lm) {
    if (!e || B == 0 || B > DS41_BATCH_MAX || pos0 + B > e->max_ctx) return -1;
    if (is_tree && B != 5U) is_tree = false;
    if (!is_tree) {
        for (uint32_t b = 0; b < B; b++) e->tok_hist[pos0 + b] = tokens[b];
    }

    // Snapshot pre-verify SWA-128 slots for exact lossless rollback (linear mode only; tree mode never touches kv_raw!)
    if (save_rollback && !is_tree && B > 1) {
        for (uint32_t il = 0; il < e->n_layers; il++) {
            for (uint32_t b = 1; b < B; b++) {
                uint32_t slot = (pos0 + b) % DS41_SWA;
                memcpy(e->rb_kv_raw[il] + (size_t)b * e->d_head,
                       e->kv_raw[il] + (size_t)slot * e->d_head, e->d_head * sizeof(float));
            }
        }
    }

    if (!engram_prefetched) {
        if (is_tree) {
            e->tok_hist[pos0] = tokens[0];
            ds41_engram_prefetch(e, e->engram_raw_buf, pos0, 1U);
            e->tok_hist[pos0 + 1U] = tokens[1];
            ds41_engram_prefetch_append(e, e->engram_raw_buf, pos0 + 1U, 1U);
            e->tok_hist[pos0 + 2U] = tokens[2];
            ds41_engram_prefetch_append(e, e->engram_raw_buf, pos0 + 2U, 2U);
            e->tok_hist[pos0 + 1U] = tokens[3];
            ds41_engram_prefetch_append(e, e->engram_raw_buf, pos0 + 1U, 3U);
            e->tok_hist[pos0 + 2U] = tokens[4];
            ds41_engram_prefetch_append(e, e->engram_raw_buf, pos0 + 2U, 4U);
        } else {
            prefetch_engram_batch_async(e, pos0, B);
        }
    }
    bool engram_synced = false;

    const size_t D    = e->n_embd;
    const size_t D4   = 4ULL * D;
    const size_t emb_row_b = (D / 256) * 176;
    for (uint32_t b = 0; b < B; b++) {
        uint32_t tid_cl = (tokens[b] >= 0 && (uint32_t)tokens[b] < e->n_vocab) ? (uint32_t)tokens[b] : 0;
        dequant_q5k_row((const uint8_t *)e->tok_embd.ptr + (size_t)tid_cl * emb_row_b, e->s_cur_b + (size_t)b * D, (uint32_t)D);
        for (int s = 0; s < 4; s++) {
            memcpy(e->s_inpL_b + (size_t)b * D4 + (size_t)s * D, e->s_cur_b + (size_t)b * D, D * 4);
        }
    }
    jko_gpu_invalidate_gl2(e->gpu);

    bool has_pre_prev = false;
    uint32_t comp_len_at_b[DS41_MAX_LAYERS][DS41_BATCH_MAX] = {{0}};
    uint32_t topk_cnt_at_b[DS41_MAX_LAYERS][DS41_BATCH_MAX] = {{0}};
    uint32_t comp_base_len[DS41_MAX_LAYERS]  = {0};
    uint32_t comp_base_pend[DS41_MAX_LAYERS] = {0};
    const size_t n_cols_eng = DS41_ENGRAM_HEADS;
    const size_t eng_row_b  = (e->ple_head_dim / 32) * 18;
    const size_t eng_tok_st = (size_t)e->n_engram_layers * n_cols_eng * eng_row_b;

    for (uint32_t il = 0; il < e->n_layers; il++) {
        ds41_layer_t *L = &e->layers[il];

        // 1. Batched Engram injection (L1, L14) — 1 weight read of L->engram_kv serves ALL B tokens!
        if (e->has_engram && L->engram_kv.ptr && L->h_engram_gate) {
            int eidx = -1;
            for (uint32_t k = 0; k < e->n_engram_layers; k++) if (e->engram_layers[k] == (int32_t)il) eidx = (int)k;
            if (eidx >= 0) {
                jko_gpu_flush_sync(e->gpu, NULL);
                ds41_engram_sync(e, (uint32_t)eidx);
                (void)engram_synced;
                for (uint32_t b = 0; b < B; b++) {
                    const uint8_t *ebase = e->engram_raw_buf + (size_t)b * eng_tok_st + (size_t)eidx * n_cols_eng * eng_row_b;
                    float *erow = e->s_engram_rows_b + (size_t)b * DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM;
                    for (uint32_t c = 0; c < DS41_ENGRAM_HEADS; c++) {
                        dequant_iq4nl_row(ebase + (size_t)c * eng_row_b, erow + (size_t)c * DS41_ENGRAM_DIM, DS41_ENGRAM_DIM);
                    }
                }
                dispatch_gemm_b5(e, &L->engram_kv, e->s_engram_rows_b, e->s_engram_kv_b,
                                 5U * (uint32_t)D, DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM, B, 1.0f, 0, true);
                jko_gpu_flush_sync(e->gpu, NULL);

                float inv_sqrt_d = 1.0f / sqrtf((float)D);
                for (uint32_t b = 0; b < B; b++) {
                    const float *ekv = e->s_engram_kv_b + (size_t)b * 5ULL * D;
                    const float *val = ekv + 4ULL * D;
                    for (uint32_t s = 0; s < 4; s++) {
                        float *xs = e->s_inpL_b + (size_t)b * D4 + (size_t)s * D;
                        const float *ks = ekv + (size_t)s * D;
                        const float *eg = L->h_engram_gate + (size_t)s * D;
                        double sx = 0.0, sk = 0.0;
                        for (size_t i = 0; i < D; i++) { sx += (double)xs[i]*xs[i]; sk += (double)ks[i]*ks[i]; }
                        float ix = 1.0f / sqrtf((float)(sx / (double)D) + e->norm_eps);
                        float ik = 1.0f / sqrtf((float)(sk / (double)D) + e->norm_eps);
                        double dot = 0.0;
                        for (size_t i = 0; i < D; i++) dot += (double)(xs[i]*ix) * (double)(ks[i]*ik) * (double)eg[i];
                        float df = (float)dot * inv_sqrt_d;
                        float mag = sqrtf(fmaxf(fabsf(df), 1e-6f));
                        float g = 1.0f / (1.0f + expf(-(df < 0.0f ? -mag : mag)));
                        for (size_t i = 0; i < D; i++) xs[i] += g * val[i];
                    }
                }
            }
        }

        // 2. Capture DSpark target layer features (100% GPU-native mean_4 via k_hc_pre + [0.25,0.25,0.25,0.25]!)
        if (capture_dspark_feat && e->dspark) {
            for (int ti = 0; ti < 3; ti++) {
                if ((int32_t)il == e->dspark->target_layers[ti]) {
                    for (uint32_t b = 0; b < B; b++) {
                        float *fdst = e->s_feat15360_b + (size_t)b * 3ULL * D + (size_t)ti * D;
                        dispatch_hc_pre(e, e->s_inpL_b + (size_t)b * D4, e->s_const_quarter, fdst, 1U, b == 0);
                    }
                }
            }
        }

        // 3. Fused GPU-Native Batched Attention mHC mixes || (hc_pre + attn_norm) -> 1-launch Sinkhorn-20!
        uint64_t t_a0 = jko_now_ns();
        dispatch_hc_mix_batch(e, e->s_inpL_b, L->hc_attn_fn.ptr, e->s_hc_mixes, 4U * (uint32_t)D, B, e->norm_eps, true);
        dispatch_hc_pre_rmsnorm(e, e->s_inpL_b, e->s_hc_pre_prev_b, L->attn_norm.ptr, e->s_norm_b,
                                (uint32_t)D, e->norm_eps, has_pre_prev ? 1U : 0U, B, false);
        dispatch_hc_sk_batch(e, e->s_hc_mixes, L->hc_attn_scale.ptr, L->hc_attn_base.ptr,
                             e->s_hc_attn_pre_b, e->s_hc_attn_post_b, e->s_hc_attn_comb_b,
                             e->hc_eps, e->hc_sinkhorn, B, true);

        // 4. Batched Dense Attention Projections (wq_a || wkv || comp_wkv || comp_wgate ALL in parallel with Sinkhorn!)
        int32_t ratio = e->compress_ratios[il];
        bool is_comp_layer = (ratio > 0);
        float fbase = is_comp_layer ? e->comp_rope_freq_base : e->rope_freq_base;

        dispatch_gemm_b5(e, &L->wq_a, e->s_norm_b, e->s_qr_b, e->q_lora, (uint32_t)D, B, 1.0f, 0, false);
        dispatch_gemm_b5(e, &L->wkv,  e->s_norm_b, e->s_kv_b, e->d_head, (uint32_t)D, B, 1.0f, 0, false);
        if (is_comp_layer && e->kv_src[il] == (int32_t)il && L->attn_comp_wkv.ptr) {
            dispatch_gemm_b5(e, &L->attn_comp_wkv, e->s_norm_b, e->s_comp_v_b, e->d_head, (uint32_t)D, B, 1.0f, 0, false);
            if (ratio > 1 && L->attn_comp_wgate.ptr) {
                dispatch_gemm_b5(e, &L->attn_comp_wgate, e->s_norm_b, e->s_comp_s_b, e->d_head, (uint32_t)D, B, 1.0f, 0, false);
            }
        }
        dispatch_rmsnorm_batch(e, e->s_qr_b, L->attn_q_a_norm.ptr, e->s_qr_b, e->q_lora, e->norm_eps, B, true);
        dispatch_gemm_b5(e, &L->wq_b, e->s_qr_b, e->s_q_b, e->local_n_head * e->d_head, e->q_lora, B, 1.0f, 0, true);
        if (is_tree) {
            // Tree positions: slots 0,1,2 -> {pos0, pos0+1, pos0+2}; slots 3,4 -> {pos0+1, pos0+2}
            dispatch_rope_batch_gpu(e, e->s_q_b, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, 3U, 0U, fbase, is_comp_layer, false, true);
            dispatch_rope_batch_gpu(e, e->s_q_b + 3ULL * e->local_n_head * e->d_head, e->local_n_head, e->d_head,
                                    e->d_head - e->d_rope, e->d_rope, pos0 + 1U, 2U, 0U, fbase, is_comp_layer, false, false);
        } else {
            dispatch_rope_batch_gpu(e, e->s_q_b, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, B, 0U, fbase, is_comp_layer, false, true);
        }

        // 5. Strictly Causal Per-Token KV Write + Compressed KV + Indexer + 64H MLA Attention!
        // Wave 10A: ALL 40 layers at pos0 >= DS41_SWA (both <=4K & >4K, including ksrc & tsrc!)
        //           run unified Linearized SWA-128 + Batched Indexer (1 flush/tsrc!) + MQA-16 WMMA Split-K MLA!
        int32_t ksrc = e->kv_src[il];
        int32_t tsrc = e->topk_src[il];
        bool can_par_mla     = !is_tree && (pos0 + B <= DS41_SWA) && !(is_comp_layer && ksrc == (int32_t)il) && !(is_comp_layer && tsrc == (int32_t)il);
        bool can_par_swa_lin = !is_tree && (pos0 >= DS41_SWA);
        if (is_tree) {
            static const uint32_t tmasks[5] = { 0x01U, 0x03U, 0x07U, 0x09U, 0x19U };
            static const uint32_t tdepth[5] = { 1U, 2U, 3U, 2U, 3U };
            uint32_t tpos[5] = { pos0, pos0 + 1U, pos0 + 2U, pos0 + 1U, pos0 + 2U };
            float *kv_tree = e->s_kv_tree + (size_t)il * DS41_BATCH_MAX * e->d_head;
            if (pos0 >= DS41_SWA) {
                struct __attribute__((packed)) { uint64_t ring, lin; uint32_t p0; } ksl = {
                    (uint64_t)(uintptr_t)e->kv_raw[il], (uint64_t)(uintptr_t)e->s_swa_lin, pos0
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swa_lin, &ksl, sizeof(ksl), DS41_SWA * 256U, 256U, false);
            }
            dispatch_rmsnorm_batch(e, e->s_kv_b, L->attn_kv_norm.ptr, kv_tree, e->d_head, e->norm_eps, 5U, false);
            dispatch_rope_batch_gpu(e, kv_tree, 1U, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, 3U, 0U, fbase, is_comp_layer, false, true);
            dispatch_rope_batch_gpu(e, kv_tree + 3ULL * e->d_head, 1U, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0 + 1U, 2U, 0U, fbase, is_comp_layer, false, false);

            // Exact Branch A & Branch B compressed KV emission on the 4 kv_src layers (zero collision!)
            if (is_comp_layer && ksrc == (int32_t)il && L->attn_comp_wkv.ptr && e->kv_comp_len[il] + 6U <= e->max_ctx) {
                uint32_t len_cur = e->kv_comp_len[il];
                bool     has_p   = e->comp_has_pend[il];
                uint32_t pos_p   = e->comp_pend_pos[il];
                // Branch A: slots 0, 1, 2
                for (uint32_t b = 0; b < 3U; b++) {
                    uint32_t pos = tpos[b];
                    if (ratio == 1) {
                        float *row = e->kv_comp[il] + (size_t)len_cur * (e->d_head + e->idx_dim);
                        dispatch_rmsnorm_ex(e, e->s_comp_v_b + (size_t)b * e->d_head, L->attn_comp_norm.ptr, row, e->d_head, b > 0);
                        dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                        dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                        dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, pos, fbase, true, false, true);
                        dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, fbase, true, false, false);
                        len_cur++;
                    } else {
                        const float *cv = e->s_comp_v_b + (size_t)b * e->d_head;
                        const float *cs = e->s_comp_s_b + (size_t)b * e->d_head;
                        if (!has_p) {
                            dispatch_gpu_copy(e, e->comp_pend_kv[il], cv, e->d_head * 4, b > 0);
                            dispatch_gpu_copy(e, e->comp_pend_sc[il], cs, e->d_head * 4, false);
                            pos_p = pos; has_p = true;
                        } else {
                            float *row = e->kv_comp[il] + (size_t)len_cur * (e->d_head + e->idx_dim);
                            struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, ok; uint32_t D; } kb = {
                                (uint64_t)(uintptr_t)e->comp_pend_kv[il], (uint64_t)(uintptr_t)e->comp_pend_sc[il],
                                (uint64_t)(uintptr_t)cv, (uint64_t)(uintptr_t)cs, (uint64_t)(uintptr_t)row, e->d_head
                            };
                            jko_gpu_enqueue_ex(e->gpu, &e->k_comp_blend, &kb, sizeof(kb), ((e->d_head + 255U) / 256U) * 256U, 256U, true);
                            uint32_t emit_pos = pos_p; has_p = false;
                            dispatch_rmsnorm_ex(e, row, L->attn_comp_norm.ptr, row, e->d_head, true);
                            dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                            dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                            dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, emit_pos, fbase, true, false, true);
                            dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, emit_pos, fbase, true, false, false);
                            len_cur++;
                        }
                    }
                    comp_len_at_b[il][b]      = len_cur;
                    e->rb_comp_len[il][b]      = len_cur;
                    e->rb_comp_has_pend[il][b] = has_p;
                    e->rb_comp_pend_pos[il][b] = pos_p;
                    if (has_p) {
                        dispatch_gpu_copy(e, e->rb_comp_pend_kv[il] + (size_t)b * e->d_head, e->comp_pend_kv[il], e->d_head * 4, true);
                        dispatch_gpu_copy(e, e->rb_comp_pend_sc[il] + (size_t)b * e->d_head, e->comp_pend_sc[il], e->d_head * 4, false);
                    }
                }
                // Branch B: restore post-slot-0 state and emit into disjoint rows [len_after_0 + 2 ..]
                uint32_t len0 = e->rb_comp_len[il][0];
                e->rb_tree_b_base[il] = len0;
                has_p = e->rb_comp_has_pend[il][0];
                pos_p = e->rb_comp_pend_pos[il][0];
                if (has_p) {
                    dispatch_gpu_copy(e, e->comp_pend_kv[il], e->rb_comp_pend_kv[il], e->d_head * 4, true);
                    dispatch_gpu_copy(e, e->comp_pend_sc[il], e->rb_comp_pend_sc[il], e->d_head * 4, false);
                }
                uint32_t b_cur = len0 + 2U;
                for (uint32_t b = 3U; b < 5U; b++) {
                    uint32_t pos = tpos[b];
                    if (ratio == 1) {
                        float *row = e->kv_comp[il] + (size_t)b_cur * (e->d_head + e->idx_dim);
                        dispatch_rmsnorm_ex(e, e->s_comp_v_b + (size_t)b * e->d_head, L->attn_comp_norm.ptr, row, e->d_head, true);
                        dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                        dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                        dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, pos, fbase, true, false, true);
                        dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, fbase, true, false, false);
                        b_cur++;
                    } else {
                        const float *cv = e->s_comp_v_b + (size_t)b * e->d_head;
                        const float *cs = e->s_comp_s_b + (size_t)b * e->d_head;
                        if (!has_p) {
                            dispatch_gpu_copy(e, e->comp_pend_kv[il], cv, e->d_head * 4, true);
                            dispatch_gpu_copy(e, e->comp_pend_sc[il], cs, e->d_head * 4, false);
                            pos_p = pos; has_p = true;
                        } else {
                            float *row = e->kv_comp[il] + (size_t)b_cur * (e->d_head + e->idx_dim);
                            struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, ok; uint32_t D; } kb = {
                                (uint64_t)(uintptr_t)e->comp_pend_kv[il], (uint64_t)(uintptr_t)e->comp_pend_sc[il],
                                (uint64_t)(uintptr_t)cv, (uint64_t)(uintptr_t)cs, (uint64_t)(uintptr_t)row, e->d_head
                            };
                            jko_gpu_enqueue_ex(e->gpu, &e->k_comp_blend, &kb, sizeof(kb), ((e->d_head + 255U) / 256U) * 256U, 256U, true);
                            uint32_t emit_pos = pos_p; has_p = false;
                            dispatch_rmsnorm_ex(e, row, L->attn_comp_norm.ptr, row, e->d_head, true);
                            dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                            dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                            dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, emit_pos, fbase, true, false, true);
                            dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, emit_pos, fbase, true, false, false);
                            b_cur++;
                        }
                    }
                    uint32_t b_em = b_cur - (len0 + 2U);
                    e->rb_tree_b_cnt[il][b - 3U] = b_em;
                    comp_len_at_b[il][b]         = len0 + b_em;
                    e->rb_comp_len[il][b]        = len0 + b_em;
                    e->rb_comp_has_pend[il][b]   = has_p;
                    e->rb_comp_pend_pos[il][b]   = pos_p;
                    if (has_p) {
                        dispatch_gpu_copy(e, e->rb_comp_pend_kv[il] + (size_t)b * e->d_head, e->comp_pend_kv[il], e->d_head * 4, true);
                        dispatch_gpu_copy(e, e->rb_comp_pend_sc[il] + (size_t)b * e->d_head, e->comp_pend_sc[il], e->d_head * 4, false);
                    }
                }
                // Populate Branch A (s_topk[il]) and Branch B (s_topk_b[il]) index arrays (tree mode guarantees <= idx_topk!)
                for (uint32_t c = 0; c < comp_len_at_b[il][2]; c++) e->s_topk[il][c] = (int32_t)c;
                int32_t *tkb = e->s_topk_b + (size_t)il * DS41_TOPK_COMP;
                for (uint32_t c = 0; c < len0; c++) tkb[c] = (int32_t)c;
                for (uint32_t j = 0; j < e->rb_tree_b_cnt[il][1]; j++) tkb[len0 + j] = (int32_t)(len0 + 2U + j);
                jko_gpu_invalidate_gl2(e->gpu);
            }
            // All 5 tree queries run IN PARALLEL via ds41_mla_tree_w32!
            for (uint32_t b = 0; b < 5U; b++) {
                float *raw_p = (pos0 >= DS41_SWA) ? (e->s_swa_lin + (size_t)tdepth[b] * e->d_head) : e->kv_raw[il];
                uint32_t n_raw_b = (pos0 >= DS41_SWA) ? (DS41_SWA - tdepth[b]) : pos0;
                uint32_t n_sel_b = (is_comp_layer && ksrc >= 0) ? comp_len_at_b[ksrc][b] : 0U;
                int32_t *tk_p = (ksrc >= 0) ? ((b >= 3U) ? (e->s_topk_b + (size_t)ksrc * DS41_TOPK_COMP) : e->s_topk[ksrc]) : e->s_topk[il];
                struct __attribute__((packed)) {
                    uint64_t q, kr, kt, kc, tk, sk, out; uint32_t nr, tm, ns; float sc;
                } kamt = {
                    (uint64_t)(uintptr_t)(e->s_q_b + (size_t)b * e->local_n_head * e->d_head),
                    (uint64_t)(uintptr_t)raw_p, (uint64_t)(uintptr_t)kv_tree,
                    (uint64_t)(uintptr_t)((ksrc >= 0 && e->kv_comp[ksrc]) ? e->kv_comp[ksrc] : e->kv_raw[il]),
                    (uint64_t)(uintptr_t)tk_p, (uint64_t)(uintptr_t)L->attn_sinks.ptr,
                    (uint64_t)(uintptr_t)(e->s_attn_out_b + (size_t)b * e->local_n_head * e->d_head),
                    n_raw_b, tmasks[b], n_sel_b, 1.0f / sqrtf((float)e->d_head)
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_mla_tree, &kamt, sizeof(kamt), e->local_n_head * 32U, 32U, b == 0);
            }
            dispatch_rope_batch_gpu(e, e->s_attn_out_b, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, 3U, 0U, fbase, is_comp_layer, true, true);
            dispatch_rope_batch_gpu(e, e->s_attn_out_b + 3ULL * e->local_n_head * e->d_head, e->local_n_head, e->d_head,
                                    e->d_head - e->d_rope, e->d_rope, pos0 + 1U, 2U, 0U, fbase, is_comp_layer, true, false);
        } else if (can_par_mla) {
            for (uint32_t b = 0; b < B; b++) {
                uint32_t pos = pos0 + b;
                float *kv_dst = e->kv_raw[il] + (size_t)(pos % DS41_SWA) * e->d_head;
                dispatch_rmsnorm_ex(e, e->s_kv_b + (size_t)b * e->d_head, L->attn_kv_norm.ptr, kv_dst, e->d_head, b == 0);
            }
            dispatch_rope_batch_gpu(e, e->kv_raw[il], 1U, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, B, DS41_SWA, fbase, is_comp_layer, false, true);
            for (uint32_t b = 0; b < B; b++) {
                uint32_t pos = pos0 + b;
                uint32_t n_raw = (pos + 1 < DS41_SWA) ? (pos + 1) : DS41_SWA;
                uint32_t n_sel = (is_comp_layer && ksrc >= 0 && tsrc >= 0) ? topk_cnt_at_b[tsrc][b] : 0U;
                ka_mla_t kam = {
                    (uint64_t)(uintptr_t)(e->s_q_b + (size_t)b * e->local_n_head * e->d_head),
                    (uint64_t)(uintptr_t)e->kv_raw[il],
                    (uint64_t)(uintptr_t)((ksrc >= 0 && e->kv_comp[ksrc]) ? e->kv_comp[ksrc] : e->kv_raw[il]),
                    (uint64_t)(uintptr_t)((tsrc >= 0 && e->s_topk[tsrc])  ? e->s_topk[tsrc]  : e->s_topk[il]),
                    (uint64_t)(uintptr_t)L->attn_sinks.ptr,
                    (uint64_t)(uintptr_t)(e->s_attn_out_b + (size_t)b * e->local_n_head * e->d_head),
                    n_raw, n_sel, 1.0f / sqrtf((float)e->d_head)
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_mla, &kam, sizeof(kam), e->local_n_head * 32U, 32U, b == 0);
            }
            dispatch_rope_batch_gpu(e, e->s_attn_out_b, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, B, 0U, fbase, is_comp_layer, true, true);
        } else if (can_par_swa_lin) {
            // 5a. Compressed KV emission on ksrc layers (100% GPU-native, ZERO flush_sync!)
            if (is_comp_layer && ksrc == (int32_t)il && L->attn_comp_wkv.ptr && e->kv_comp_len[il] + B <= e->max_ctx) {
                comp_base_len[il]  = e->kv_comp_len[il];
                comp_base_pend[il] = e->comp_has_pend[il] ? 1U : 0U;
                for (uint32_t b = 0; b < B; b++) {
                    uint32_t pos = pos0 + b;
                    if (ratio == 1) {
                        float *row = e->kv_comp[il] + (size_t)e->kv_comp_len[il] * (e->d_head + e->idx_dim);
                        dispatch_rmsnorm_ex(e, e->s_comp_v_b + (size_t)b * e->d_head, L->attn_comp_norm.ptr, row, e->d_head, b > 0);
                        dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                        dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                        dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, pos, fbase, true, false, true);
                        dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, fbase, true, false, false);
                        e->kv_comp_len[il]++;
                    } else {
                        const float *cv = e->s_comp_v_b + (size_t)b * e->d_head;
                        const float *cs = e->s_comp_s_b + (size_t)b * e->d_head;
                        if (!e->comp_has_pend[il]) {
                            dispatch_gpu_copy(e, e->comp_pend_kv[il], cv, e->d_head * 4, b > 0);
                            dispatch_gpu_copy(e, e->comp_pend_sc[il], cs, e->d_head * 4, false);
                            e->comp_pend_pos[il] = pos;
                            e->comp_has_pend[il] = true;
                        } else {
                            float *row = e->kv_comp[il] + (size_t)e->kv_comp_len[il] * (e->d_head + e->idx_dim);
                            struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, ok; uint32_t D; } kb = {
                                (uint64_t)(uintptr_t)e->comp_pend_kv[il], (uint64_t)(uintptr_t)e->comp_pend_sc[il],
                                (uint64_t)(uintptr_t)cv,                  (uint64_t)(uintptr_t)cs,
                                (uint64_t)(uintptr_t)row, e->d_head
                            };
                            jko_gpu_enqueue_ex(e->gpu, &e->k_comp_blend, &kb, sizeof(kb), ((e->d_head + 255U) / 256U) * 256U, 256U, b > 0);
                            uint32_t emit_pos = e->comp_pend_pos[il];
                            e->comp_has_pend[il] = false;
                            dispatch_rmsnorm_ex(e, row, L->attn_comp_norm.ptr, row, e->d_head, true);
                            dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                            dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                            dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, emit_pos, fbase, true, false, true);
                            dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, emit_pos, fbase, true, false, false);
                            e->kv_comp_len[il]++;
                        }
                    }
                    comp_len_at_b[il][b] = e->kv_comp_len[il];
                    if (save_rollback) {
                        e->rb_comp_len[il][b]      = e->kv_comp_len[il];
                        e->rb_comp_has_pend[il][b] = e->comp_has_pend[il];
                        e->rb_comp_pend_pos[il][b] = e->comp_pend_pos[il];
                        if (e->comp_has_pend[il]) {
                            dispatch_gpu_copy(e, e->rb_comp_pend_kv[il] + (size_t)b * e->d_head, e->comp_pend_kv[il], e->d_head * 4, true);
                            dispatch_gpu_copy(e, e->rb_comp_pend_sc[il] + (size_t)b * e->d_head, e->comp_pend_sc[il], e->d_head * 4, false);
                        }
                    }
                }
            }

            // 5b. Batched Lightning Indexer on tsrc layers (1 flush instead of B flushes at ctx > 4K!)
            if (is_comp_layer && ksrc >= 0 && tsrc == (int32_t)il) {
                uint32_t max_nc = comp_len_at_b[ksrc][B - 1U];
                if (max_nc > 0U && max_nc <= e->idx_topk) {
                    for (uint32_t c = 0; c < max_nc; c++) e->s_topk[il][c] = (int32_t)c;
                    for (uint32_t b = 0; b < B; b++) topk_cnt_at_b[il][b] = comp_len_at_b[ksrc][b];
                    e->s_topk_cnt[il] = max_nc;
                    jko_gpu_invalidate_gl2(e->gpu);
                } else if (max_nc > e->idx_topk) {
                    size_t need_sc = (size_t)B * max_nc;
                    if (need_sc > e->p_idx_scores_cap) {
                        if (e->p_idx_scores) jko_gpu_free(e->gpu, e->p_idx_scores);
                        e->p_idx_scores_cap = need_sc + 65536ULL;
                        e->p_idx_scores = jko_gpu_alloc_uma(e->gpu, e->p_idx_scores_cap * sizeof(float));
                    }
                    dispatch_gemm_b5(e, &L->indexer_attn_q_b, e->s_qr_b, e->s_iq_b, e->idx_heads * e->idx_dim, e->q_lora, B, 1.0f, 0, true);
                    float iw_sc = 1.0f / sqrtf((float)(e->idx_heads * e->idx_dim));
                    dispatch_gemm_b5(e, &L->indexer_proj, e->s_norm_b, e->s_iw_b, e->idx_heads, (uint32_t)D, B, iw_sc, 0, false);
                    dispatch_rope_batch_gpu(e, e->s_iq_b, e->idx_heads, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope,
                                            pos0, B, 0U, fbase, true, false, true);
                    struct __attribute__((packed)) { uint64_t iq, kc, iw, sc; uint32_t mn, bnc, hp, rat; } kaib = {
                        (uint64_t)(uintptr_t)e->s_iq_b, (uint64_t)(uintptr_t)e->kv_comp[ksrc],
                        (uint64_t)(uintptr_t)e->s_iw_b, (uint64_t)(uintptr_t)e->p_idx_scores,
                        max_nc, comp_base_len[ksrc], comp_base_pend[ksrc], (uint32_t)e->compress_ratios[ksrc]
                    };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_indexer_batch, &kaib, sizeof(kaib), B * max_nc * 32U, 32U, true);
                    jko_gpu_flush_sync(e->gpu, NULL);

                    int32_t *tk_dst = e->s_topk_batch + (size_t)il * DS41_BATCH_MAX * e->idx_topk;
                    extern void ds41_run_topk_batch(const float *scores, int32_t *topk_arr, uint32_t B_n,
                                                    uint32_t max_nc_v, uint32_t b_ncomp_v, uint32_t b_hpend_v,
                                                    uint32_t c_ratio_v, uint32_t idx_topk_v);
                    ds41_run_topk_batch(e->p_idx_scores, tk_dst, B, max_nc,
                                        comp_base_len[ksrc], comp_base_pend[ksrc],
                                        (uint32_t)e->compress_ratios[ksrc], e->idx_topk);
                    for (uint32_t b = 0; b < B; b++) {
                        uint32_t ncb = comp_len_at_b[ksrc][b];
                        topk_cnt_at_b[il][b] = (ncb > e->idx_topk) ? e->idx_topk : ncb;
                    }
                    memcpy(e->s_topk[il], tk_dst + (size_t)(B - 1U) * e->idx_topk, e->idx_topk * sizeof(int32_t));
                    e->s_topk_cnt[il] = e->idx_topk;
                }
            }

            // 5c. Linearized SWA-128 + Wave 10A MQA-16 Hardware WMMA Split-K MLA Decode!
            struct __attribute__((packed)) { uint64_t ring, lin; uint32_t p0; } ksl = {
                (uint64_t)(uintptr_t)e->kv_raw[il], (uint64_t)(uintptr_t)e->s_swa_lin, pos0
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_swa_lin, &ksl, sizeof(ksl), DS41_SWA * 256U, 256U, false);
            float *new_kv = e->s_swa_lin + (size_t)DS41_SWA * e->d_head;
            dispatch_rmsnorm_batch(e, e->s_kv_b, L->attn_kv_norm.ptr, new_kv, e->d_head, e->norm_eps, B, false);
            dispatch_rope_batch_gpu(e, new_kv, 1U, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, B, 0U, fbase, is_comp_layer, false, true);

            bool use_wmma_sk = (is_comp_layer && ksrc >= 0 && tsrc >= 0 && e->kv_comp[ksrc] != NULL &&
                                comp_base_len[ksrc] >= 128U && B >= 2U);
            if (use_wmma_sk) {
                uint32_t nc_est = (comp_base_len[ksrc] > e->idx_topk) ? e->idx_topk : comp_base_len[ksrc];
                uint32_t tot_est = DS41_SWA + nc_est;
                uint32_t n_splits = (tot_est >= 512U) ? 4U : 2U;
                int32_t *tk_ptr = e->s_topk_batch + (size_t)tsrc * DS41_BATCH_MAX * e->idx_topk;
                struct __attribute__((packed)) {
                    uint64_t q, swa, kc, tk, sk, pml, po;
                    uint32_t lh, np, uc, bn, hp, rat, tkk, nsp;
                    float sc;
                } ksk = {
                    (uint64_t)(uintptr_t)e->s_q_b,
                    (uint64_t)(uintptr_t)e->s_swa_lin,
                    (uint64_t)(uintptr_t)e->kv_comp[ksrc],
                    (uint64_t)(uintptr_t)tk_ptr,
                    (uint64_t)(uintptr_t)L->attn_sinks.ptr,
                    (uint64_t)(uintptr_t)e->s_mla_part_ml,
                    (uint64_t)(uintptr_t)e->s_mla_part_o,
                    e->local_n_head, DS41_SWA, 1U,
                    comp_base_len[ksrc], comp_base_pend[ksrc], (uint32_t)e->compress_ratios[ksrc],
                    e->idx_topk, n_splits, 1.0f / sqrtf((float)e->d_head)
                };
                struct __attribute__((packed)) { uint64_t pml, po, out; uint32_t nsp; } kred = {
                    (uint64_t)(uintptr_t)e->s_mla_part_ml,
                    (uint64_t)(uintptr_t)e->s_mla_part_o,
                    (uint64_t)(uintptr_t)e->s_attn_out_b,
                    n_splits
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_mla_wmma_sk, &ksk, sizeof(ksk), B * e->local_n_head * n_splits * 32U, 32U, true);
                jko_gpu_enqueue_ex(e->gpu, &e->k_mla_sk_red,  &kred, sizeof(kred), B * e->local_n_head * 128U, 128U, true);
            } else {
                for (uint32_t b = 0; b < B; b++) {
                    uint32_t n_sel = (is_comp_layer && ksrc >= 0 && tsrc >= 0) ? topk_cnt_at_b[tsrc][b] : 0U;
                    int32_t *tk_b = (tsrc >= 0)
                        ? ((is_comp_layer && ksrc >= 0 && comp_len_at_b[ksrc][b] > e->idx_topk)
                            ? (e->s_topk_batch + ((size_t)tsrc * DS41_BATCH_MAX + b) * e->idx_topk)
                            : e->s_topk[tsrc])
                        : e->s_topk[il];
                    ka_mla_t kam = {
                        (uint64_t)(uintptr_t)(e->s_q_b + (size_t)b * e->local_n_head * e->d_head),
                        (uint64_t)(uintptr_t)(e->s_swa_lin + (size_t)(b + 1U) * e->d_head),
                        (uint64_t)(uintptr_t)((ksrc >= 0 && e->kv_comp[ksrc]) ? e->kv_comp[ksrc] : e->kv_raw[il]),
                        (uint64_t)(uintptr_t)tk_b,
                        (uint64_t)(uintptr_t)L->attn_sinks.ptr,
                        (uint64_t)(uintptr_t)(e->s_attn_out_b + (size_t)b * e->local_n_head * e->d_head),
                        DS41_SWA, n_sel, 1.0f / sqrtf((float)e->d_head)
                    };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_mla, &kam, sizeof(kam), e->local_n_head * 32U, 32U, b == 0);
                }
            }
            uint32_t slot0 = pos0 % DS41_SWA;
            uint32_t n1 = (DS41_SWA - slot0 < B) ? (DS41_SWA - slot0) : B;
            dispatch_gpu_copy(e, e->kv_raw[il] + (size_t)slot0 * e->d_head, new_kv, (size_t)n1 * e->d_head * 4, false);
            if (B > n1) {
                dispatch_gpu_copy(e, e->kv_raw[il], new_kv + (size_t)n1 * e->d_head, (size_t)(B - n1) * e->d_head * 4, false);
            }
            dispatch_rope_batch_gpu(e, e->s_attn_out_b, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos0, B, 0U, fbase, is_comp_layer, true, true);
        } else {
        for (uint32_t b = 0; b < B; b++) {
            uint32_t pos = pos0 + b;
            uint32_t raw_slot = pos % DS41_SWA;
            float *kv_dst = e->kv_raw[il] + (size_t)raw_slot * e->d_head;
            uint32_t n_raw = (pos + 1 < DS41_SWA) ? (pos + 1) : DS41_SWA;

            dispatch_rmsnorm_ex(e, e->s_kv_b + (size_t)b * e->d_head, L->attn_kv_norm.ptr, kv_dst, e->d_head, true);
            dispatch_rope_gpu(e, kv_dst, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, fbase, is_comp_layer, false, true);

            if (is_comp_layer && ksrc == (int32_t)il && L->attn_comp_wkv.ptr && e->kv_comp_len[il] < e->max_ctx) {
                if (ratio == 1) {
                    float *row = e->kv_comp[il] + (size_t)e->kv_comp_len[il] * (e->d_head + e->idx_dim);
                    dispatch_rmsnorm_ex(e, e->s_comp_v_b + (size_t)b * e->d_head, L->attn_comp_norm.ptr, row, e->d_head, false);
                    dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                    dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                    dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, pos, fbase, true, false, true);
                    dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, fbase, true, false, false);
                    e->kv_comp_len[il]++;
                } else {
                    // 100% GPU-Native Ratio-2 Compressed KV (ZERO CPU flush_sync on L8, L14, L20!)
                    const float *cv = e->s_comp_v_b + (size_t)b * e->d_head;
                    const float *cs = e->s_comp_s_b + (size_t)b * e->d_head;
                    if (!e->comp_has_pend[il]) {
                        dispatch_gpu_copy(e, e->comp_pend_kv[il], cv, e->d_head * 4, false);
                        dispatch_gpu_copy(e, e->comp_pend_sc[il], cs, e->d_head * 4, false);
                        e->comp_pend_pos[il] = pos;
                        e->comp_has_pend[il] = true;
                    } else {
                        float *row = e->kv_comp[il] + (size_t)e->kv_comp_len[il] * (e->d_head + e->idx_dim);
                        struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, ok; uint32_t D; } kb = {
                            (uint64_t)(uintptr_t)e->comp_pend_kv[il], (uint64_t)(uintptr_t)e->comp_pend_sc[il],
                            (uint64_t)(uintptr_t)cv,                  (uint64_t)(uintptr_t)cs,
                            (uint64_t)(uintptr_t)row, e->d_head
                        };
                        jko_gpu_enqueue_ex(e->gpu, &e->k_comp_blend, &kb, sizeof(kb), ((e->d_head + 255U) / 256U) * 256U, 256U, false);
                        uint32_t emit_pos = e->comp_pend_pos[il];
                        e->comp_has_pend[il] = false;
                        dispatch_rmsnorm_ex(e, row, L->attn_comp_norm.ptr, row, e->d_head, true);
                        dispatch_gemv(e, &L->indexer_attn_k, row, row + e->d_head, e->idx_dim, e->d_head, 1.0f, 0, true);
                        dispatch_rmsnorm_ex(e, row + e->d_head, L->indexer_k_norm.ptr, row + e->d_head, e->idx_dim, true);
                        dispatch_rope_gpu(e, row + e->d_head, 1, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, emit_pos, fbase, true, false, true);
                        dispatch_rope_gpu(e, row, 1, e->d_head, e->d_head - e->d_rope, e->d_rope, emit_pos, fbase, true, false, false);
                        e->kv_comp_len[il]++;
                    }
                }
                comp_len_at_b[il][b] = e->kv_comp_len[il];
                if (save_rollback) {
                    e->rb_comp_len[il][b]      = e->kv_comp_len[il];
                    e->rb_comp_has_pend[il][b] = e->comp_has_pend[il];
                    e->rb_comp_pend_pos[il][b] = e->comp_pend_pos[il];
                    if (e->comp_has_pend[il]) {
                        dispatch_gpu_copy(e, e->rb_comp_pend_kv[il] + (size_t)b * e->d_head, e->comp_pend_kv[il], e->d_head * 4, true);
                        dispatch_gpu_copy(e, e->rb_comp_pend_sc[il] + (size_t)b * e->d_head, e->comp_pend_sc[il], e->d_head * 4, false);
                    }
                }
            }

            uint32_t n_sel = 0;
            if (is_comp_layer && ksrc >= 0 && tsrc >= 0) {
                uint32_t n_comp = comp_len_at_b[ksrc][b];
                if (tsrc == (int32_t)il && n_comp > 0) {
                    if (n_comp <= e->idx_topk) {
                        for (uint32_t c = 0; c < n_comp; c++) e->s_topk[il][c] = (int32_t)c;
                        topk_cnt_at_b[il][b] = n_comp;
                        jko_gpu_invalidate_gl2(e->gpu);
                    } else {
                        dispatch_gemv(e, &L->indexer_attn_q_b, e->s_qr_b + (size_t)b * e->q_lora, e->s_iq, e->idx_heads * e->idx_dim, e->q_lora, 1.0f, 0, true);
                        float iw_sc = 1.0f / sqrtf((float)(e->idx_heads * e->idx_dim));
                        dispatch_gemv(e, &L->indexer_proj, e->s_norm_b + (size_t)b * D, e->s_iw, e->idx_heads, (uint32_t)D, iw_sc, 0, false);
                        dispatch_rope_gpu(e, e->s_iq, e->idx_heads, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope, pos, fbase, true, false, true);
                        ka_idx_t kai = { (uint64_t)(uintptr_t)e->s_iq, (uint64_t)(uintptr_t)e->kv_comp[ksrc],
                                         (uint64_t)(uintptr_t)e->s_iw, (uint64_t)(uintptr_t)e->s_idx_scores, n_comp };
                        jko_gpu_enqueue_ex(e->gpu, &e->k_indexer, &kai, sizeof(kai), n_comp * 32U, 32U, true);
                        jko_gpu_flush_sync(e->gpu, NULL);
                        score_idx_t *arr = malloc(n_comp * sizeof(score_idx_t));
                        for (uint32_t c = 0; c < n_comp; c++) { arr[c].score = e->s_idx_scores[c]; arr[c].idx = (int32_t)c; }
                        qsort(arr, n_comp, sizeof(score_idx_t), cmp_score_desc);
                        for (uint32_t c = 0; c < e->idx_topk; c++) e->s_topk[il][c] = arr[c].idx;
                        qsort(e->s_topk[il], e->idx_topk, sizeof(int32_t), cmp_i32_asc);
                        free(arr);
                        topk_cnt_at_b[il][b] = e->idx_topk;
                    }
                    e->s_topk_cnt[il] = topk_cnt_at_b[il][b];
                }
                n_sel = topk_cnt_at_b[tsrc][b];
            }

            ka_mla_t kam = {
                (uint64_t)(uintptr_t)(e->s_q_b + (size_t)b * e->local_n_head * e->d_head),
                (uint64_t)(uintptr_t)e->kv_raw[il],
                (uint64_t)(uintptr_t)((ksrc >= 0 && e->kv_comp[ksrc]) ? e->kv_comp[ksrc] : e->kv_raw[il]),
                (uint64_t)(uintptr_t)((tsrc >= 0 && e->s_topk[tsrc])  ? e->s_topk[tsrc]  : e->s_topk[il]),
                (uint64_t)(uintptr_t)L->attn_sinks.ptr,
                (uint64_t)(uintptr_t)(e->s_attn_out_b + (size_t)b * e->local_n_head * e->d_head),
                n_raw, n_sel, 1.0f / sqrtf((float)e->d_head)
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_mla, &kam, sizeof(kam), e->local_n_head * 32U, 32U, true);
        }
        dispatch_rope_batch_gpu(e, e->s_attn_out_b, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                pos0, B, 0U, fbase, is_comp_layer, true, true);
        }

        // 6. Fused Grouped wo_a (JKO_D4 or Q5_K, ZERO repack!) -> wo_b
        uint32_t grp_in = (e->n_head / e->o_groups) * e->d_head; // 4096
        bool woa_d4 = (L->wo_a.ggml_type == GGML_T_JKO_D4);
        if (B == 1U) {
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp; float sc; } kwoa = {
                (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->s_attn_out_b, (uint64_t)(uintptr_t)e->s_oa_b,
                e->local_o_groups, e->o_lora, grp_in, 1.0f
            };
            jko_gpu_enqueue_ex(e->gpu, woa_d4 ? &e->k_d4_grp : &e->k_q5k_grp, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 3U) / 4U) * 128U, 128U, true);
        } else if (woa_d4 && B <= 5U) {
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kwoa = {
                (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->s_attn_out_b, (uint64_t)(uintptr_t)e->s_oa_b,
                e->local_o_groups, e->o_lora, grp_in, B, 1.0f
            };
            const jko_kernel_t *k_woa_b = (B <= 3U) ? &e->k_d4_grp_b3 : &e->k_d4_grp_b5;
            jko_gpu_enqueue_ex(e->gpu, k_woa_b, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 3U) / 4U) * 128U, 128U, true);
        } else if (woa_d4) {
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kwoa = {
                (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->s_attn_out_b, (uint64_t)(uintptr_t)e->s_oa_b,
                e->local_o_groups, e->o_lora, grp_in, B, 1.0f
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_d4_grp_wmma16, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 63U) / 64U) * 128U, 128U, true);
        } else if (B <= 5U) {
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kwoa = {
                (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->s_attn_out_b, (uint64_t)(uintptr_t)e->s_oa_b,
                e->local_o_groups, e->o_lora, grp_in, B, 1.0f
            };
            const jko_kernel_t *k_woa_b = (B <= 3U) ? &e->k_q5k_grp_b3 : (B == 4U) ? &e->k_q5k_grp_b4 : &e->k_q5k_grp_b5;
            jko_gpu_enqueue_ex(e->gpu, k_woa_b, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 3U) / 4U) * 128U, 128U, true);
        } else {
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kwoa = {
                (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->s_attn_out_b, (uint64_t)(uintptr_t)e->s_oa_b,
                e->local_o_groups, e->o_lora, grp_in, B, 1.0f
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_grp_wmma16, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 63U) / 64U) * 128U, 128U, true);
        }
        dispatch_gemm_b5(e, &L->wo_b, e->s_oa_b, e->s_ob_b, (uint32_t)D, e->local_o_groups * e->o_lora, B, 1.0f, 0, true);
        if (e->tp) {
            size_t tot = (size_t)B * D;
            if (braid_tp_wire_mode(e->tp) == TP_WIRE_Q8 && e->tp_tx_q8 &&
                (tot / TP_Q8_BLK_ELEMS) * TP_Q8_BLK_BYTES <= e->tp_tx_q8_cap) {
                uint32_t nb = (uint32_t)(tot / TP_Q8_BLK_ELEMS);
                struct __attribute__((packed)) { uint64_t s, d; uint32_t nb; } kp = {
                    (uint64_t)(uintptr_t)e->s_ob_b, (uint64_t)(uintptr_t)e->tp_tx_q8, nb
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_tp_pack_q8, &kp, sizeof(kp), ((nb + 3U) / 4U) * 128U, 128U, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_prepacked_q8(e->tp, e->tp_tx_q8, e->s_ob_b, tot);
            } else {
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_sum(e->tp, e->s_ob_b, tot);
            }
        }

        // 7. Fast path to Batched Router: 1-launch Attn mHC post -> FFN pre+norm -> Batched Router -> SINGLE SYNC!
        dispatch_hc_post_batch(e, e->s_ob_b, e->s_inpL_b, e->s_hc_attn_post_b, e->s_hc_attn_comb_b, e->s_inpL_next_b, (uint32_t)D, B, true);
        float *swp = e->s_inpL_b; e->s_inpL_b = e->s_inpL_next_b; e->s_inpL_next_b = swp;

        dispatch_hc_pre_rmsnorm(e, e->s_inpL_b, e->s_hc_attn_pre_b, L->ffn_norm.ptr, e->s_norm_b, (uint32_t)D, e->norm_eps, 1U, B, true);
        dispatch_gemm_b5(e, &L->ffn_gate_inp, e->s_norm_b, e->s_router_b, e->n_experts, (uint32_t)D, B, 1.0f, 0, true);
        dispatch_f32_to_f16(e, e->s_norm_b, e->s_norm_f16_b, B * (uint32_t)D, false);
        jko_gpu_flush_sync(e->gpu, NULL);
        e->prof_attn_ns += jko_now_ns() - t_a0;

        // 8. CROSS-TOKEN DEDUPLICATED 3-TIER BRAID MoE (1 read per unique expert serves ALL active tokens!)
        uint64_t t_m0 = jko_now_ns();
        typedef struct { uint32_t eid; uint32_t mask; float w[DS41_BATCH_MAX]; } uniq_exp_t;
        uniq_exp_t uex[DS41_BATCH_MAX * 8];
        uint32_t n_uex = 0;

        for (uint32_t b = 0; b < B; b++) {
            const float *rlog = e->s_router_b + (size_t)b * e->n_experts;
            float probs[DS41_MAX_EXPERTS] = {0};
            uint32_t top_eids[16];
            float    top_sel[16];
            for (uint32_t k = 0; k < e->n_active; k++) { top_eids[k] = 0; top_sel[k] = -1e30f; }
            for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                float x = rlog[ex];
                float sp = (x > 20.0f) ? x : log1pf(expf(x));
                float p  = sqrtf(fmaxf(sp, 0.0f));
                probs[ex] = p;
                float s = p + (L->h_exp_probs_b ? L->h_exp_probs_b[ex] : 0.0f);
                if (s > top_sel[e->n_active - 1]) {
                    uint32_t j = e->n_active - 1;
                    while (j > 0 && s > top_sel[j - 1]) { top_sel[j] = top_sel[j - 1]; top_eids[j] = top_eids[j - 1]; j--; }
                    top_sel[j] = s; top_eids[j] = ex;
                }
            }
            float wsum = 1e-20f, top_w[16];
            for (uint32_t k = 0; k < e->n_active; k++) { top_w[k] = probs[top_eids[k]]; wsum += top_w[k]; }
            for (uint32_t k = 0; k < e->n_active; k++) {
                uint32_t eid = top_eids[k];
                if (e->tp_size > 1U && (eid % e->tp_size) != e->tp_rank) continue;
                float wt = (top_w[k] / wsum) * e->exp_w_scale;
                int found = -1;
                for (uint32_t ui = 0; ui < n_uex; ui++) if (uex[ui].eid == eid) { found = (int)ui; break; }
                if (found < 0) {
                    found = (int)n_uex++;
                    memset(&uex[found], 0, sizeof(uex[found]));
                    uex[found].eid = eid;
                }
                uex[found].mask |= (1U << b);
                uex[found].w[b]  = wt;
            }
        }

        // Collect deduplicated cold misses; submit Wave 0 BEFORE GPU hits (bounded by nvme_stage_cap -> 0 overflow!)
        uint32_t all_miss_u[DS41_BATCH_MAX * 8], n_miss_tot = 0;
        for (uint32_t ui = 0; ui < n_uex; ui++) {
            ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
            el->hit_cnt++;
            el->last_step = pos0 + B;
            if (el->tier > 0) e->stats.expert_hits++;
            else { e->stats.expert_misses++; all_miss_u[n_miss_tot++] = ui; }
        }

        uint32_t w_miss_u[DS41_BATCH_MAX * 8], w_cnt = 0;
        uint8_t *w_gate_p[DS41_BATCH_MAX * 8], *w_up_p[DS41_BATCH_MAX * 8], *w_down_p[DS41_BATCH_MAX * 8];
        bool shard_touched[DS41_MAX_SHARDS] = {0};
        uint32_t miss_cursor = 0;

        // Helper: batch-submit Wave 0 fitting strictly within e->nvme_stage_cap (1 syscall per touched shard!)
        if (n_miss_tot > 0) {
            braid_io_req_t shard_reqs[DS41_MAX_SHARDS][128];
            uint32_t shard_nreq[DS41_MAX_SHARDS] = {0};
            size_t stage_cur = 0;
            while (miss_cursor < n_miss_tot) {
                uint32_t ui = all_miss_u[miss_cursor];
                ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
                uint64_t g_a = el->gate_off & ~4095ULL, g_end = jkob_align_up(el->gate_off + el->gate_sz, 4096);
                uint64_t u_a = el->up_off   & ~4095ULL, u_end = jkob_align_up(el->up_off   + el->up_sz,   4096);
                uint64_t d_a = el->down_off & ~4095ULL, d_end = jkob_align_up(el->down_off + el->down_sz, 4096);
                size_t g_len = (size_t)(g_end - g_a), u_len = (size_t)(u_end - u_a), d_len = (size_t)(d_end - d_a);
                if (w_cnt > 0 && stage_cur + g_len + u_len + d_len > e->nvme_stage_cap) break;
                braid_io_req_t rg = { g_a, (uint32_t)g_len, e->nvme_stage_reg[el->gate_shard] ? 0U : UINT32_MAX, e->nvme_stage + stage_cur, 0 };
                braid_io_req_t ru = { u_a, (uint32_t)u_len, e->nvme_stage_reg[el->up_shard]   ? 0U : UINT32_MAX, e->nvme_stage + stage_cur + g_len, 1 };
                braid_io_req_t rd = { d_a, (uint32_t)d_len, e->nvme_stage_reg[el->down_shard] ? 0U : UINT32_MAX, e->nvme_stage + stage_cur + g_len + u_len, 2 };
                w_gate_p[w_cnt] = e->nvme_stage + stage_cur + (el->gate_off - g_a);
                w_up_p[w_cnt]   = e->nvme_stage + stage_cur + g_len + (el->up_off - u_a);
                w_down_p[w_cnt] = e->nvme_stage + stage_cur + g_len + u_len + (el->down_off - d_a);
                stage_cur += g_len + u_len + d_len;
                w_miss_u[w_cnt++] = ui;
                miss_cursor++;
                if (e->shards[el->gate_shard].uring && shard_nreq[el->gate_shard] < 128) { shard_reqs[el->gate_shard][shard_nreq[el->gate_shard]++] = rg; shard_touched[el->gate_shard] = true; }
                if (e->shards[el->up_shard].uring   && shard_nreq[el->up_shard]   < 128) { shard_reqs[el->up_shard][shard_nreq[el->up_shard]++]     = ru; shard_touched[el->up_shard]   = true; }
                if (e->shards[el->down_shard].uring && shard_nreq[el->down_shard] < 128) { shard_reqs[el->down_shard][shard_nreq[el->down_shard]++] = rd; shard_touched[el->down_shard] = true; }
            }
            for (uint32_t si = 0; si < e->n_shards; si++) {
                if (shard_nreq[si] > 0) braid_uring_submit_batch(e->shards[si].uring, shard_reqs[si], shard_nreq[si], e->use_odirect);
            }
        }

        // Partition resident hit experts & populate s_moe_ptrs BEFORE enqueuing FFN hc_mix/shexp so
        // the batch's initial SYSTEM acquire fence covers s_moe_ptrs with zero extra barrier!
        static const float ones5[DS41_BATCH_MAX] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
        uint32_t sb_list[DS41_BATCH_MAX][8];
        uint32_t sb_cnt[DS41_BATCH_MAX] = {0};
        int      sb_gu_qi[DS41_BATCH_MAX];
        int      sb_dn_qi[DS41_BATCH_MAX];
        for (uint32_t b = 0; b < DS41_BATCH_MAX; b++) { sb_gu_qi[b] = -1; sb_dn_qi[b] = -1; }
        uint32_t mhit_f16[DS41_BATCH_MAX * 8], n_mhit_f16 = 0;
        uint32_t mhit_fb[DS41_BATCH_MAX * 8],  n_mhit_fb  = 0;

        for (uint32_t ui = 0; ui < n_uex; ui++) {
            ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
            if (el->tier == 0) continue;
            uint32_t m = uex[ui].mask;
            int gqi = (el->gate_qt == GGML_T_IQ1_M) ? 0 : (el->gate_qt == GGML_T_IQ2_XXS) ? 1 : (el->gate_qt == GGML_T_IQ2_XS) ? 2 : -1;
            int uqi = (el->up_qt   == GGML_T_IQ1_M) ? 0 : (el->up_qt   == GGML_T_IQ2_XXS) ? 1 : (el->up_qt   == GGML_T_IQ2_XS) ? 2 : -1;
            int dqi = (el->down_qt == GGML_T_IQ1_M) ? 0 : (el->down_qt == GGML_T_IQ2_XXS) ? 1 : (el->down_qt == GGML_T_IQ2_XS) ? 2 : -1;
            if (m != 0U && (m & (m - 1U)) == 0U && e->s_moe_ptrs && gqi >= 0 && gqi == uqi && dqi >= 0) {
                uint32_t b = (uint32_t)__builtin_ctz(m);
                if (sb_cnt[b] < 8U && (sb_gu_qi[b] < 0 || sb_gu_qi[b] == gqi) && (sb_dn_qi[b] < 0 || sb_dn_qi[b] == dqi)) {
                    sb_gu_qi[b] = gqi; sb_dn_qi[b] = dqi;
                    sb_list[b][sb_cnt[b]++] = ui;
                    continue;
                }
            }
            if (gqi >= 0 && gqi == uqi && dqi >= 0) {
                mhit_f16[n_mhit_f16++] = ui;
            } else {
                mhit_fb[n_mhit_fb++] = ui;
            }
        }
        for (uint32_t b = 0; b < B; b++) {
            if (sb_cnt[b] == 0) continue;
            ds41_moe_ptrs_t *mp = &e->s_moe_ptrs[il * 32U + b];
            for (uint32_t s = 0; s < sb_cnt[b]; s++) {
                uint32_t ui = sb_list[b][s];
                ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
                mp->gate_p[s] = (uint64_t)(uintptr_t)el->gate_gpu;
                mp->up_p[s]   = (uint64_t)(uintptr_t)el->up_gpu;
                mp->down_p[s] = (uint64_t)(uintptr_t)el->down_gpu;
                mp->w[s]      = uex[ui].w[b];
            }
        }
        jko_gpu_invalidate_gl2(e->gpu);

        // Wave 7 Two-Wave MoE: Fused (FFN hc_mix || Q5_K shexp GU+SwiGLU || fdot2 hit1 GU+SwiGLU || fdot2 hitm GU+SwiGLU)
        // -> Single Barrier -> One-Wave Parallel Down (FFN Sinkhorn || shexp_dn || fdot2 hit1_dn || fdot2 hitm_dn) -> 10 us Reduce!
        dispatch_hc_mix_batch(e, e->s_inpL_b, L->hc_ffn_fn.ptr, e->s_hc_mixes, 4U * (uint32_t)D, B, e->norm_eps, false);
        float clim_sh = (e->swiglu_clamp_shexp[il] > 0.0f) ? e->swiglu_clamp_shexp[il] : 10.0f;
        float clim_ex = (e->swiglu_clamp_exp[il]   > 0.0f) ? e->swiglu_clamp_exp[il]   : 10.0f;
        uint32_t sw_b_grid = ((B * e->local_sh_dff + 255U) / 256U) * 256U;
        bool sh_q5k_fused = (B >= 4U && B <= 7U && L->ffn_gate_shexp.ggml_type == GGML_T_Q5_K && L->ffn_up_shexp.ggml_type == GGML_T_Q5_K);
        bool sh_d4_fused  = (B >= 2U && B <= 7U && L->ffn_gate_shexp.ggml_type == GGML_T_JKO_D4 && L->ffn_up_shexp.ggml_type == GGML_T_JKO_D4);
        if (sh_q5k_fused) {
            if (B <= 5U) {
                dispatch_q5k_gu_swiglu_b5(e, L->ffn_gate_shexp.ptr, L->ffn_up_shexp.ptr, e->s_norm_b, e->s_mid_b,
                                          e->local_sh_dff, (uint32_t)D, B, clim_sh, false);
            } else {
                struct __attribute__((packed)) { uint64_t Wg, Wu, x, mid; uint32_t M, K, B; float lim; } kq7 = {
                    (uint64_t)(uintptr_t)L->ffn_gate_shexp.ptr, (uint64_t)(uintptr_t)L->ffn_up_shexp.ptr,
                    (uint64_t)(uintptr_t)e->s_norm_b, (uint64_t)(uintptr_t)e->s_mid_b,
                    e->local_sh_dff, (uint32_t)D, B, clim_sh
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_gu_b7, &kq7, sizeof(kq7), ((e->local_sh_dff + 3U) / 4U) * 128U, 128U, false);
            }
        } else if (sh_d4_fused) {
            struct __attribute__((packed)) { uint64_t Wg, Wu, x, mid; uint32_t M, K, B; float lim; } kdg = {
                (uint64_t)(uintptr_t)L->ffn_gate_shexp.ptr, (uint64_t)(uintptr_t)L->ffn_up_shexp.ptr,
                (uint64_t)(uintptr_t)e->s_norm_b, (uint64_t)(uintptr_t)e->s_mid_b,
                e->local_sh_dff, (uint32_t)D, B, clim_sh
            };
            const jko_kernel_t *kd_gu = (B <= 5U) ? &e->k_d4_gu_b5 : &e->k_d4_gu_b7;
            jko_gpu_enqueue_ex(e->gpu, kd_gu, &kdg, sizeof(kdg), ((e->local_sh_dff + 3U) / 4U) * 128U, 128U, false);
            sh_q5k_fused = true;
        } else {
            dispatch_gemm_b5(e, &L->ffn_gate_shexp, e->s_norm_b, e->s_gate_b, e->local_sh_dff, (uint32_t)D, B, 1.0f, 0, false);
            dispatch_gemm_b5(e, &L->ffn_up_shexp,   e->s_norm_b, e->s_up_b,   e->local_sh_dff, (uint32_t)D, B, 1.0f, 0, false);
        }

        // Launch ALL fused fdot2 single-token gate+up+SwiGLU -> s_mid_f16_b[shit_mid_base..]!
        const size_t shit_mid_base = 600000ULL;
        for (uint32_t b = 0; b < B; b++) {
            if (sb_cnt[b] == 0) continue;
            ds41_moe_ptrs_t *mp = &e->s_moe_ptrs[il * 32U + b];
            struct __attribute__((packed)) { uint64_t pt, x, mid, l; uint32_t M, K, ne; float lim; } kgu = {
                (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)(e->s_norm_f16_b + (size_t)b * D),
                (uint64_t)(uintptr_t)(e->s_mid_f16_b + shit_mid_base + (size_t)b * 6ULL * e->d_ff),
                (uint64_t)(uintptr_t)e->d_luts, e->d_ff, (uint32_t)D, sb_cnt[b], clim_ex
            };
            int gqi_s = sb_gu_qi[b];
            const jko_kernel_t *kgu_b = (gqi_s == 1 || gqi_s == 2) ? &e->k_moe_gu_lds[gqi_s] : &e->k_moe_gu_f16[gqi_s];
            uint32_t gu_b_grid = (gqi_s == 1 || gqi_s == 2) ? (sb_cnt[b] * ((e->d_ff + 15U) / 16U) * 128U) : (sb_cnt[b] * ((e->d_ff + 3U) / 4U) * 128U);
            jko_gpu_enqueue_ex(e->gpu, kgu_b, &kgu, sizeof(kgu), gu_b_grid, 128U, false);
        }

        // Launch ALL fused fdot2 multi-token gate+up+SwiGLU -> s_mid_f16_b[mhit_base..] IN THE SAME PARALLEL WAVE!
        const size_t exp_slot_st = (size_t)B * e->d_ff;
        const size_t mhit_base   = (size_t)DS41_BATCH_MAX * 2560ULL;
        for (uint32_t mi = 0; mi < n_mhit_f16; mi++) {
            uint32_t ui = mhit_f16[mi];
            ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
            int qi = (el->gate_qt == GGML_T_IQ1_M) ? 0 : (el->gate_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            size_t off = mhit_base + (size_t)mi * exp_slot_st;
            dispatch_iq_gu_swiglu_f16x(e, qi, el->gate_gpu, el->up_gpu, e->s_norm_f16_b, e->s_mid_f16_b + off,
                                       e->d_ff, (uint32_t)D, uex[ui].mask, clim_ex, false);
        }
        // Fallback path for any non-IQ / mixed-quant multi-token hits (0 on DS41)
        for (uint32_t mi = 0; mi < n_mhit_fb; mi++) {
            uint32_t ui = mhit_fb[mi];
            ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
            size_t off = mhit_base + (size_t)mi * exp_slot_st;
            dispatch_expert_gemm_b5(e, el->gate_qt, el->gate_gpu, e->s_norm_b, e->s_gate_b + off, e->d_ff, (uint32_t)D, uex[ui].mask, ones5, 0, false);
            dispatch_expert_gemm_b5(e, el->up_qt,   el->up_gpu,   e->s_norm_b, e->s_up_b   + off, e->d_ff, (uint32_t)D, uex[ui].mask, ones5, 0, false);
        }

        // Barrier 1: FFN Sinkhorn (runs IN PARALLEL with Down when all GU+SwiGLU are fused -> ZERO extra barrier!)
        bool need_swiglu_pass = (!sh_q5k_fused || n_mhit_fb > 0);
        dispatch_hc_sk_batch(e, e->s_hc_mixes, L->hc_ffn_scale.ptr, L->hc_ffn_base.ptr,
                             e->s_hc_ffn_pre_b, e->s_hc_ffn_post_b, e->s_hc_ffn_comb_b,
                             e->hc_eps, e->hc_sinkhorn, B, true);
        if (need_swiglu_pass) {
            if (!sh_q5k_fused) {
                ka_swiglu_t ksw = { (uint64_t)(uintptr_t)e->s_gate_b, (uint64_t)(uintptr_t)e->s_up_b,
                                    (uint64_t)(uintptr_t)e->s_mid_b, B * e->local_sh_dff, clim_sh };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ksw, sizeof(ksw), sw_b_grid, 256U, false);
            }
            if (n_mhit_fb > 0) {
                uint32_t tot_m = n_mhit_fb * B * e->d_ff;
                ka_swiglu_t ks2 = { (uint64_t)(uintptr_t)(e->s_gate_b + mhit_base),
                                    (uint64_t)(uintptr_t)(e->s_up_b   + mhit_base),
                                    (uint64_t)(uintptr_t)(e->s_mid_b  + mhit_base), tot_m, clim_ex };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ks2, sizeof(ks2), ((tot_m + 255U) / 256U) * 256U, 256U, false);
            }
        }

        // ONE-WAVE ZERO-BARRIER PARALLEL DOWN: shexp + ALL fdot2 single-token + ALL fdot2 multi-token down IN PARALLEL!
        uint32_t *ml_masks = e->s_mhit_masks + (size_t)il * 48U;
        const size_t bd_st = (size_t)B * D;
        ml_masks[0] = (1U << B) - 1U;
        dispatch_gemm_b5(e, &L->ffn_down_shexp, e->s_mid_b, e->s_mhit_out, (uint32_t)D, e->local_sh_dff, B, 1.0f, 0, need_swiglu_pass);
        uint32_t init_mask = 0U;
        for (uint32_t b = 0; b < B; b++) {
            if (sb_cnt[b] == 0) continue;
            init_mask |= (1U << b);
            ds41_moe_ptrs_t *mp = &e->s_moe_ptrs[il * 32U + b];
            struct __attribute__((packed)) { uint64_t pt, mid, y, l; uint32_t M, K, ne, add; } kdn = {
                (uint64_t)(uintptr_t)mp,
                (uint64_t)(uintptr_t)(e->s_mid_f16_b + shit_mid_base + (size_t)b * 6ULL * e->d_ff),
                (uint64_t)(uintptr_t)(e->s_ffn_out_b + (size_t)b * D),
                (uint64_t)(uintptr_t)e->d_luts, (uint32_t)D, e->d_ff, sb_cnt[b], 0U
            };
            int dqi_s = sb_dn_qi[b];
            const jko_kernel_t *kdn_b = (dqi_s == 1 || dqi_s == 2) ? &e->k_moe_dn_lds[dqi_s] : &e->k_moe_dn_f16[dqi_s];
            uint32_t dn_b_grid = (dqi_s == 1 || dqi_s == 2) ? ((((uint32_t)D + 15U) / 16U) * 128U) : ((((uint32_t)D + 3U) / 4U) * 128U);
            jko_gpu_enqueue_ex(e->gpu, kdn_b, &kdn, sizeof(kdn), dn_b_grid, 128U, false);
        }
        uint32_t n_slots_dn = 1U;
        for (uint32_t mi = 0; mi < n_mhit_f16; mi++) {
            uint32_t ui = mhit_f16[mi];
            ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
            int dqi = (el->down_qt == GGML_T_IQ1_M) ? 0 : (el->down_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            size_t off = mhit_base + (size_t)mi * exp_slot_st;
            ml_masks[n_slots_dn] = uex[ui].mask;
            dispatch_iq_down_f16x(e, dqi, el->down_gpu, e->s_mid_f16_b + off,
                                  e->s_mhit_out + (size_t)n_slots_dn * bd_st,
                                  (uint32_t)D, e->d_ff, uex[ui].mask, uex[ui].w, 0U, false);
            n_slots_dn++;
        }
        for (uint32_t mi = 0; mi < n_mhit_fb; mi++) {
            uint32_t ui = mhit_fb[mi];
            ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
            size_t off = mhit_base + (size_t)mi * exp_slot_st;
            ml_masks[n_slots_dn] = uex[ui].mask;
            dispatch_expert_gemm_b5(e, el->down_qt, el->down_gpu, e->s_mid_b + off,
                                    e->s_mhit_out + (size_t)n_slots_dn * bd_st,
                                    (uint32_t)D, e->d_ff, uex[ui].mask, uex[ui].w, 0, false);
            n_slots_dn++;
        }
        uint32_t wpt_r = (((uint32_t)D / 4U) + 255U) / 256U;
        struct __attribute__((packed)) { uint64_t sl, dst, m; uint32_t D4v, B, ns, im, wpt; } kmr = {
            (uint64_t)(uintptr_t)e->s_mhit_out, (uint64_t)(uintptr_t)e->s_ffn_out_b,
            (uint64_t)(uintptr_t)ml_masks, (uint32_t)D / 4U, B, n_slots_dn, init_mask, wpt_r
        };
        jko_gpu_invalidate_gl2(e->gpu);
        jko_gpu_enqueue_ex(e->gpu, &e->k_mhit_reduce, &kmr, sizeof(kmr), B * wpt_r * 256U, 256U, true);

        // Drain Wave 0 + any remaining bounded cold-miss NVMe waves (0 staging overflow ever!)
        int evict_done = 0;
        while (w_cnt > 0) {
            jko_gpu_kick(e->gpu);
            uint64_t tw0 = jko_now_ns();
            for (uint32_t si = 0; si < e->n_shards; si++) {
                if (shard_touched[si] && e->shards[si].uring) braid_uring_wait(e->shards[si].uring, 0);
                shard_touched[si] = false;
            }
            e->stats.nvme_wait_ms += (double)(jko_now_ns() - tw0) * 1e-6;
            jko_gpu_invalidate_gl2(e->gpu);
            for (uint32_t mi = 0; mi < w_cnt; mi += 4U) {
                uint32_t gcnt = (w_cnt - mi < 4U) ? (w_cnt - mi) : 4U;
                for (uint32_t s = 0; s < gcnt; s++) {
                    uint32_t ui = w_miss_u[mi + s];
                    ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
                    size_t off = (size_t)s * exp_slot_st;
                    dispatch_expert_gemm_b5(e, el->gate_qt, w_gate_p[mi + s], e->s_norm_b, e->s_gate_b + off, e->d_ff, (uint32_t)D, uex[ui].mask, ones5, 0, s == 0);
                    dispatch_expert_gemm_b5(e, el->up_qt,   w_up_p[mi + s],   e->s_norm_b, e->s_up_b   + off, e->d_ff, (uint32_t)D, uex[ui].mask, ones5, 0, false);
                }
                ka_swiglu_t ks2 = { (uint64_t)(uintptr_t)e->s_gate_b, (uint64_t)(uintptr_t)e->s_up_b,
                                    (uint64_t)(uintptr_t)e->s_mid_b, gcnt * B * e->d_ff, clim_ex };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ks2, sizeof(ks2), ((gcnt * B * e->d_ff + 255U) / 256U) * 256U, 256U, true);
                uint32_t down_active = 0U;
                for (uint32_t s = 0; s < gcnt; s++) {
                    uint32_t ui = w_miss_u[mi + s];
                    ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
                    size_t off = (size_t)s * exp_slot_st;
                    bool need_bar = (s == 0) || ((down_active & uex[ui].mask) != 0U);
                    if (need_bar) down_active = uex[ui].mask; else down_active |= uex[ui].mask;
                    dispatch_expert_gemm_b5(e, el->down_qt, w_down_p[mi + s], e->s_mid_b + off, e->s_ffn_out_b, (uint32_t)D, e->d_ff, uex[ui].mask, uex[ui].w, 1, need_bar);
                }
            }
            bool first_prom = true;
            for (uint32_t mi = 0; mi < w_cnt; mi++) {
                uint32_t ui = w_miss_u[mi];
                ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
                int vict = -1;
                uint16_t min_h = 0xFFFF;
                uint32_t min_s = 0xFFFFFFFFU;
                for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                    ds41_expert_loc_t *cand = &L->experts[ex];
                    if (cand->tier != 2 || cand->last_step == pos0 + B) continue;
                    if (cand->gate_sz != el->gate_sz || cand->up_sz != el->up_sz || cand->down_sz != el->down_sz) continue;
                    if (cand->hit_cnt < min_h || (cand->hit_cnt == min_h && cand->last_step < min_s)) {
                        min_h = cand->hit_cnt; min_s = cand->last_step; vict = (int)ex;
                    }
                }
                if (vict >= 0 && ((min_h == 0 && el->hit_cnt >= 1) || (evict_done < 4 && el->hit_cnt >= 2 && min_h < el->hit_cnt))) {
                    uint64_t tp0 = jko_now_ns();
                    ds41_expert_loc_t *v = &L->experts[vict];
                    uint8_t *dst_g = (uint8_t *)v->gate_gpu, *dst_u = (uint8_t *)v->up_gpu, *dst_d = (uint8_t *)v->down_gpu;
                    // 215 GB/s GPU Wave32 copy (ZERO SDMA bug, ~0.03 ms queued on-GPU!)
                    dispatch_gpu_copy(e, dst_g, w_gate_p[mi], el->gate_sz, first_prom);
                    dispatch_gpu_copy(e, dst_u, w_up_p[mi],   el->up_sz,   false);
                    dispatch_gpu_copy(e, dst_d, w_down_p[mi], el->down_sz, false);
                    first_prom = false;
                    v->tier = 0; v->gate_gpu = v->up_gpu = v->down_gpu = NULL;
                    el->tier = 2; el->gate_gpu = dst_g; el->up_gpu = dst_u; el->down_gpu = dst_d;
                    e->prof_prom_ns += jko_now_ns() - tp0;
                    e->prof_prom_cnt++;
                    if (min_h > 0) evict_done++;
                }
            }
            w_cnt = 0;
            if (miss_cursor < n_miss_tot) {
                jko_gpu_flush_sync(e->gpu, NULL); // ensure GPU done reading nvme_stage before refill!
                braid_io_req_t shard_reqs[DS41_MAX_SHARDS][128];
                uint32_t shard_nreq[DS41_MAX_SHARDS] = {0};
                size_t stage_cur = 0;
                while (miss_cursor < n_miss_tot) {
                    uint32_t ui = all_miss_u[miss_cursor];
                    ds41_expert_loc_t *el = &L->experts[uex[ui].eid];
                    uint64_t g_a = el->gate_off & ~4095ULL, g_end = jkob_align_up(el->gate_off + el->gate_sz, 4096);
                    uint64_t u_a = el->up_off   & ~4095ULL, u_end = jkob_align_up(el->up_off   + el->up_sz,   4096);
                    uint64_t d_a = el->down_off & ~4095ULL, d_end = jkob_align_up(el->down_off + el->down_sz, 4096);
                    size_t g_len = (size_t)(g_end - g_a), u_len = (size_t)(u_end - u_a), d_len = (size_t)(d_end - d_a);
                    if (w_cnt > 0 && stage_cur + g_len + u_len + d_len > e->nvme_stage_cap) break;
                    braid_io_req_t rg = { g_a, (uint32_t)g_len, e->nvme_stage_reg[el->gate_shard] ? 0U : UINT32_MAX, e->nvme_stage + stage_cur, 0 };
                    braid_io_req_t ru = { u_a, (uint32_t)u_len, e->nvme_stage_reg[el->up_shard]   ? 0U : UINT32_MAX, e->nvme_stage + stage_cur + g_len, 1 };
                    braid_io_req_t rd = { d_a, (uint32_t)d_len, e->nvme_stage_reg[el->down_shard] ? 0U : UINT32_MAX, e->nvme_stage + stage_cur + g_len + u_len, 2 };
                    w_gate_p[w_cnt] = e->nvme_stage + stage_cur + (el->gate_off - g_a);
                    w_up_p[w_cnt]   = e->nvme_stage + stage_cur + g_len + (el->up_off - u_a);
                    w_down_p[w_cnt] = e->nvme_stage + stage_cur + g_len + u_len + (el->down_off - d_a);
                    stage_cur += g_len + u_len + d_len;
                    w_miss_u[w_cnt++] = ui;
                    miss_cursor++;
                    if (e->shards[el->gate_shard].uring && shard_nreq[el->gate_shard] < 128) { shard_reqs[el->gate_shard][shard_nreq[el->gate_shard]++] = rg; shard_touched[el->gate_shard] = true; }
                    if (e->shards[el->up_shard].uring   && shard_nreq[el->up_shard]   < 128) { shard_reqs[el->up_shard][shard_nreq[el->up_shard]++]     = ru; shard_touched[el->up_shard]   = true; }
                    if (e->shards[el->down_shard].uring && shard_nreq[el->down_shard] < 128) { shard_reqs[el->down_shard][shard_nreq[el->down_shard]++] = rd; shard_touched[el->down_shard] = true; }
                }
                for (uint32_t si = 0; si < e->n_shards; si++) {
                    if (shard_nreq[si] > 0) braid_uring_submit_batch(e->shards[si].uring, shard_reqs[si], shard_nreq[si], e->use_odirect);
                }
            }
        }
        if (e->tp) {
            size_t tot = (size_t)B * D;
            if (braid_tp_wire_mode(e->tp) == TP_WIRE_Q8 && e->tp_tx_q8 &&
                (tot / TP_Q8_BLK_ELEMS) * TP_Q8_BLK_BYTES <= e->tp_tx_q8_cap) {
                uint32_t nb = (uint32_t)(tot / TP_Q8_BLK_ELEMS);
                struct __attribute__((packed)) { uint64_t s, d; uint32_t nb; } kp = {
                    (uint64_t)(uintptr_t)e->s_ffn_out_b, (uint64_t)(uintptr_t)e->tp_tx_q8, nb
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_tp_pack_q8, &kp, sizeof(kp), ((nb + 3U) / 4U) * 128U, 128U, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_prepacked_q8(e->tp, e->tp_tx_q8, e->s_ffn_out_b, tot);
            } else {
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_sum(e->tp, e->s_ffn_out_b, tot);
            }
        }
        e->prof_moe_ns += jko_now_ns() - t_m0;

        // 9. 1-launch Batched FFN mHC post-mix for b=0..B-1 (chains into next layer with 0 CPU flush!)
        dispatch_hc_post_batch(e, e->s_ffn_out_b, e->s_inpL_b, e->s_hc_ffn_post_b, e->s_hc_ffn_comb_b, e->s_inpL_next_b, (uint32_t)D, B, true);
        swp = e->s_inpL_b; e->s_inpL_b = e->s_inpL_next_b; e->s_inpL_next_b = swp;
        swp = e->s_hc_pre_prev_b; e->s_hc_pre_prev_b = e->s_hc_ffn_pre_b; e->s_hc_ffn_pre_b = swp;
        has_pre_prev = true;
    }

    // 10. Batched Fused Final (Collapse + output_norm) -> Batched Q5_K LM Head -> On-Device GPU Argmax!
    uint64_t t_lm0 = jko_now_ns();
    uint32_t lm_n = (e->tp && sharded_lm && (e->n_vocab & 1U) == 0U) ? (e->n_vocab / 2U) : e->local_vocab;
    if (out_next) {
        dispatch_hc_pre_rmsnorm(e, e->s_inpL_b, e->s_hc_pre_prev_b, e->output_norm.ptr, e->s_norm_b, (uint32_t)D, e->norm_eps, 1U, B, true);
        dispatch_gemm_b5(e, &e->output, e->s_norm_b, e->s_logits_b, lm_n, (uint32_t)D, B, 1.0f, 0, true);
        for (uint32_t b = 0; b < B; b++) {
            struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam_b = {
                (uint64_t)(uintptr_t)(e->s_logits_b + (size_t)b * lm_n),
                (uint64_t)(uintptr_t)(e->s_argmax_out + b), lm_n
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam_b, sizeof(kam_b), 256U, 256U, b == 0);
        }
    }
    jko_gpu_flush_sync(e->gpu, NULL);
    e->prof_lm_ns += jko_now_ns() - t_lm0;

    if (out_next) {
        if (e->tp && lm_n < e->n_vocab) {
            float   lvals[DS41_BATCH_MAX];
            int32_t lgids[DS41_BATCH_MAX];
            for (uint32_t b = 0; b < B; b++) {
                int32_t lb = e->s_argmax_out[b];
                lvals[b] = e->s_logits_b[(size_t)b * lm_n + (size_t)lb];
                lgids[b] = lb + (int32_t)(e->tp_rank * lm_n);
            }
            braid_tp_allreduce_argmax_batch(e->tp, lvals, lgids, out_next, B);
        } else {
            for (uint32_t b = 0; b < B; b++) out_next[b] = e->s_argmax_out[b];
        }
    }
    return 0;
}

// Inject B newly committed target feature vectors (already in e->s_feat15360_b[0..B-1]) into DSpark SWA-128 KV ring!
static void ds41_dspark_inject(ds41_engine_t *e, uint32_t pos0, uint32_t B) {
    ds41_dspark_t *ds = e->dspark;
    if (!ds || B == 0) return;
    const uint32_t D = e->n_embd;

    dispatch_gemm_b5(e, &ds->fc, e->s_feat15360_b, ds->d_inp_g, D, 3U * D, B, 1.0f, 0, true);
    for (uint32_t b = 0; b < B; b++) {
        ka_rms_t kr = { (uint64_t)(uintptr_t)(ds->d_inp_g + (size_t)b * D),
                        (uint64_t)(uintptr_t)ds->enc_output_norm.ptr,
                        (uint64_t)(uintptr_t)(ds->d_inp_g + (size_t)b * D), D, ds->norm_eps, 0U };
        jko_gpu_enqueue_ex(e->gpu, &e->k_rms, &kr, sizeof(kr), 32, 32, b == 0);
    }
    for (uint32_t dl = 0; dl < ds->n_layers; dl++) {
        ds41_dspark_layer_t *L = &ds->layers[dl];
        dispatch_gemm_b5(e, &L->wkv, ds->d_inp_g, e->s_kv_b, e->d_head, D, B, 1.0f, 0, true);
        for (uint32_t b = 0; b < B; b++) {
            uint32_t pos = pos0 + b;
            float *dst = ds->kv_raw[dl] + (size_t)(pos % DS41_SWA) * e->d_head;
            ka_rms_t kr = { (uint64_t)(uintptr_t)(e->s_kv_b + (size_t)b * e->d_head),
                            (uint64_t)(uintptr_t)L->attn_kv_norm.ptr,
                            (uint64_t)(uintptr_t)dst, e->d_head, ds->norm_eps, 0U };
            jko_gpu_enqueue_ex(e->gpu, &e->k_rms, &kr, sizeof(kr), 32, 32, b == 0);
            dispatch_rope_gpu(e, dst, 1, e->d_head, e->d_head - e->d_rope, e->d_rope,
                              pos, ds->rope_freq_base, false, false, true);
        }
    }
    ds->kv_len = pos0 + B;
}

// ---------- Exact Lossless Stochastic Sampling (Temp / Top-K / Top-P / Min-P + Leviathan Rejection) ----------
static inline float ds41_rand_u01(ds41_engine_t *e) {
    uint64_t x = e->rng_state;
    if (x == 0ULL) x = 0x243F6A8885A308D3ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    e->rng_state = x;
    return (float)((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
}

typedef struct { float p; uint32_t id; } ds41_cand_t;
static int cmp_cand_desc(const void *a, const void *b) {
    float pa = ((const ds41_cand_t *)a)->p, pb = ((const ds41_cand_t *)b)->p;
    return (pa < pb) ? 1 : (pa > pb) ? -1 : 0;
}

static void ds41_ensure_prob_bufs(ds41_engine_t *e) {
    if (!e->s_prob_p) e->s_prob_p = malloc((size_t)e->n_vocab * sizeof(float));
    if (e->dspark && !e->s_prob_q[0]) {
        for (int i = 0; i < DS41_BATCH_MAX - 1; i++) e->s_prob_q[i] = malloc((size_t)e->n_vocab * sizeof(float));
    }
}

static void ds41_filter_probs_inplace(float *probs, const float *fallback_logits, uint32_t V,
                                      float p_max, const ds41_sampler_cfg_t *s) {
    bool need_filter = (s->min_p > 0.0f) || (s->top_k > 0U && s->top_k < V) || (s->top_p > 0.0f && s->top_p < 1.0f);
    if (!need_filter) return;

    float min_cut = (s->min_p > 0.0f) ? (s->min_p * p_max) : 0.0f;
    if (min_cut > 0.0f) {
        double s2 = 0.0;
        for (uint32_t i = 0; i < V; i++) {
            if (probs[i] < min_cut) probs[i] = 0.0f;
            else s2 += (double)probs[i];
        }
        if (s2 > 0.0) {
            float is2 = (float)(1.0 / s2);
            for (uint32_t i = 0; i < V; i++) probs[i] *= is2;
        }
    }
    if ((s->top_k > 0U && s->top_k < V) || (s->top_p > 0.0f && s->top_p < 1.0f)) {
        ds41_cand_t cands[4096];
        uint32_t nc = 0;
        float thresh = 1e-6f;
        for (uint32_t i = 0; i < V; i++) {
            if (probs[i] > thresh && nc < 4096U) { cands[nc].p = probs[i]; cands[nc].id = i; nc++; }
            else probs[i] = 0.0f;
        }
        if (nc == 0) {
            uint32_t bi = 0;
            if (fallback_logits) {
                for (uint32_t i = 1; i < V; i++) if (fallback_logits[i] > fallback_logits[bi]) bi = i;
            }
            probs[bi] = 1.0f;
            return;
        }
        qsort(cands, nc, sizeof(cands[0]), cmp_cand_desc);
        uint32_t keep = nc;
        if (s->top_k > 0U && s->top_k < keep) keep = s->top_k;
        if (s->top_p > 0.0f && s->top_p < 1.0f) {
            double cum = 0.0;
            uint32_t kp = 0;
            for (uint32_t i = 0; i < keep; i++) {
                cum += (double)cands[i].p;
                kp = i + 1U;
                if (cum >= (double)s->top_p) break;
            }
            keep = (kp > 0U) ? kp : 1U;
        }
        for (uint32_t i = keep; i < nc; i++) probs[cands[i].id] = 0.0f;
        double s3 = 0.0;
        for (uint32_t i = 0; i < keep; i++) s3 += (double)cands[i].p;
        float is3 = (s3 > 0.0) ? (float)(1.0 / s3) : 1.0f;
        for (uint32_t i = 0; i < keep; i++) probs[cands[i].id] = cands[i].p * is3;
    }
}

static void ds41_logits_to_probs(const float *logits, float *probs, uint32_t V, const ds41_sampler_cfg_t *s) {
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; i++) if (logits[i] > max_l) max_l = logits[i];
    float inv_t = 1.0f / fmaxf(s->temp, 1e-5f);
    double sum = 0.0;
    for (uint32_t i = 0; i < V; i++) {
        float v = expf((logits[i] - max_l) * inv_t);
        probs[i] = v;
        sum += (double)v;
    }
    float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
    float p_max = inv_s; // expf(0) * inv_s
    for (uint32_t i = 0; i < V; i++) probs[i] *= inv_s;
    ds41_filter_probs_inplace(probs, logits, V, p_max, s);
}

// Compact exact distributed online-softmax across TP=2 sharded LM head (Rank 0 + Rank 1 lockstep!).
// Sends only sparse surviving entries (~0.5-4 KB instead of 258 KB full half-vocab), with 100% exact fallback!
static int ds41_tp_sharded_logits_to_probs(ds41_engine_t *e, const float *local_logits, uint32_t lm_n,
                                           float temp, int32_t force_tok, float *out_probs_r0) {
    typedef struct __attribute__((packed)) { uint32_t id; float v; } sp_ent_t;
    typedef struct __attribute__((packed)) { uint32_t n_sp; float z1; uint32_t best_id; } sp_hdr_t;
    const float inv_t = 1.0f / fmaxf(temp, 1e-5f);

    float lmax = -1e30f;
    uint32_t lbest = 0U;
    for (uint32_t i = 0; i < lm_n; i++) {
        if (local_logits[i] > lmax) { lmax = local_logits[i]; lbest = i; }
    }
    float pmax = -1e30f;
    if (braid_tp_exchange_bytes(e->tp, &lmax, &pmax, sizeof(float)) != 0) return -1;
    float gmax = (lmax > pmax) ? lmax : pmax;

    if (e->tp_rank == 1U) {
        sp_ent_t sp[4096];
        uint32_t n_sp = 0U;
        double z1 = 0.0;
        bool overflow = false;
        for (uint32_t i = 0; i < lm_n; i++) {
            float sc = (local_logits[i] - gmax) * inv_t;
            float ev = (sc > -80.0f) ? expf(sc) : 0.0f;
            z1 += (double)ev;
            uint32_t gid = lm_n + i;
            if (sc > -14.5f || (int32_t)gid == force_tok) {
                if (n_sp < 4096U) { sp[n_sp].id = gid; sp[n_sp].v = ev; n_sp++; }
                else overflow = true;
            }
        }
        sp_hdr_t hdr = { overflow ? 0xFFFFFFFFU : n_sp, (float)z1, lm_n + lbest };
        if (braid_tp_send_bytes(e->tp, &hdr, sizeof(hdr)) != 0) return -1;
        if (overflow) {
            if (braid_tp_send_bytes(e->tp, local_logits, (size_t)lm_n * sizeof(float)) != 0) return -1;
        } else if (n_sp > 0U) {
            if (braid_tp_send_bytes(e->tp, sp, (size_t)n_sp * sizeof(sp_ent_t)) != 0) return -1;
        }
        return 0;
    }

    // Rank 0: compute half 0 while Rank 1 packs & sends compact half 1!
    double z0 = 0.0;
    for (uint32_t i = 0; i < lm_n; i++) {
        float sc = (local_logits[i] - gmax) * inv_t;
        float ev = (sc > -80.0f) ? expf(sc) : 0.0f;
        out_probs_r0[i] = ev;
        z0 += (double)ev;
    }
    memset(out_probs_r0 + lm_n, 0, (size_t)(e->n_vocab - lm_n) * sizeof(float));

    sp_hdr_t hdr = {0};
    if (braid_tp_recv_bytes(e->tp, &hdr, sizeof(hdr)) != 0) return -1;
    if (hdr.n_sp == 0xFFFFFFFFU) {
        if (braid_tp_recv_bytes(e->tp, e->s_logits + lm_n, (size_t)lm_n * sizeof(float)) != 0) return -1;
        for (uint32_t i = 0; i < lm_n; i++) {
            float sc = (e->s_logits[lm_n + i] - gmax) * inv_t;
            out_probs_r0[lm_n + i] = (sc > -80.0f) ? expf(sc) : 0.0f;
        }
    } else if (hdr.n_sp > 0U && hdr.n_sp <= 4096U) {
        sp_ent_t sp[4096];
        if (braid_tp_recv_bytes(e->tp, sp, (size_t)hdr.n_sp * sizeof(sp_ent_t)) != 0) return -1;
        for (uint32_t k = 0; k < hdr.n_sp; k++) {
            if (sp[k].id < e->n_vocab) out_probs_r0[sp[k].id] = sp[k].v;
        }
    }
    double ztot = z0 + (double)hdr.z1;
    float inv_s = (ztot > 0.0) ? (float)(1.0 / ztot) : 0.0f;
    for (uint32_t i = 0; i < e->n_vocab; i++) out_probs_r0[i] *= inv_s;
    ds41_filter_probs_inplace(out_probs_r0, NULL, e->n_vocab, inv_s, &e->sampler);
    // Guarantee non-zero mass if extreme filter zeroed everything
    double chk = 0.0;
    for (uint32_t i = 0; i < e->n_vocab; i++) chk += (double)out_probs_r0[i];
    if (chk <= 0.0) out_probs_r0[(pmax > lmax) ? hdr.best_id : lbest] = 1.0f;
    return 0;
}

static int32_t ds41_sample_probs(ds41_engine_t *e, const float *probs, uint32_t V) {
    float u = ds41_rand_u01(e);
    double cum = 0.0;
    int32_t last_nz = 0;
    for (uint32_t i = 0; i < V; i++) {
        if (probs[i] > 0.0f) {
            last_nz = (int32_t)i;
            cum += (double)probs[i];
            if (cum >= (double)u) return (int32_t)i;
        }
    }
    return last_nz;
}

static int32_t ds41_sample_residual(ds41_engine_t *e, const float *p, const float *q, uint32_t V) {
    double sum = 0.0;
    for (uint32_t i = 0; i < V; i++) {
        float d = p[i] - q[i];
        if (d > 0.0f) sum += (double)d;
    }
    if (sum <= 1e-12) return ds41_sample_probs(e, p, V);
    double target = (double)ds41_rand_u01(e) * sum;
    double cum = 0.0;
    int32_t last_pos = 0;
    for (uint32_t i = 0; i < V; i++) {
        float d = p[i] - q[i];
        if (d > 0.0f) {
            last_pos = (int32_t)i;
            cum += (double)d;
            if (cum >= target) return (int32_t)i;
        }
    }
    return last_pos;
}

static bool ds41_can_use_tree(const ds41_engine_t *e, uint32_t pos) {
    if (!e->use_tree || e->sampler.temp > 0.0f) return false;
    if (pos + 5U > e->max_ctx) return false;
    if (!(pos + 2U < DS41_SWA || pos >= DS41_SWA)) return false;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        if (e->kv_src[il] == (int32_t)il &&
            (e->kv_comp_len[il] + 6U > e->idx_topk || e->kv_comp_len[il] + 6U > e->max_ctx)) {
            return false;
        }
    }
    return true;
}

// Zero-cost Longest-Suffix Disambiguated Prompt-Lookup Copy Speculation (L=12..6 -> up to k_max drafts in <4 us!)
// 100% lossless: target model verifies every drafted token identically to DSpark!
static uint32_t ds41_try_copy_draft(ds41_engine_t *e, uint32_t pos, uint32_t k_max,
                                    int32_t *draft_out, uint32_t *out_match_len) {
    if (out_match_len) *out_match_len = 0U;
    const uint32_t L_min = 6U, L_max = 12U;
    if (!e || !e->tok_hist || pos < L_min + 2U || k_max == 0U) return 0U;
    uint32_t min_p = (pos > 16384U + L_min) ? (pos - 16384U) : (L_min - 1U);
    int32_t  last  = e->tok_hist[pos];
    int32_t  prev1 = e->tok_hist[pos - 1U];
    uint32_t best_L = 0U, best_p = 0U;
    int32_t  next6 = 0;
    bool     has6 = false, ambig6 = false;
    for (uint32_t p = pos - 2U; p >= min_p; p--) {
        if (e->tok_hist[p] == last && e->tok_hist[p - 1U] == prev1) {
            uint32_t max_j = (p + 1U < L_max) ? (p + 1U) : L_max;
            uint32_t mlen = 2U;
            while (mlen < max_j && e->tok_hist[p - mlen] == e->tok_hist[pos - mlen]) mlen++;
            if (mlen >= L_min) {
                uint32_t avail = pos - 1U - p;
                if (avail >= 2U || k_max < 2U) {
                    if (mlen == L_min) {
                        int32_t nt = e->tok_hist[p + 1U];
                        if (!has6) { has6 = true; next6 = nt; }
                        else if (nt != next6) ambig6 = true;
                    }
                    if (mlen > best_L) {
                        best_L = mlen;
                        best_p = p;
                        if (best_L == L_max) break;
                    }
                }
            }
        }
        if (p == min_p) break;
    }
    if (best_L == 0U || (best_L == L_min && ambig6)) return 0U;
    if (out_match_len) *out_match_len = best_L;
    uint32_t avail  = pos - 1U - best_p;
    uint32_t n_copy = (avail < k_max) ? avail : k_max;
    for (uint32_t i = 0; i < n_copy; i++) {
        int32_t tok = e->tok_hist[best_p + 1U + i];
        draft_out[i] = tok;
        e->tok_hist[pos + 1U + i] = tok;
    }
    return n_copy;
}

// Run 100%-GPU DSpark block_size=2..7 diffusion + On-GPU Markov chain + Adaptive Tree/Linear/Stochastic Draft!
// Supports BOTH single-node / Rank-0 local AND Wave 12B TP=2 sharded execution across Rank 0 & Rank 1!
static uint32_t ds41_dspark_draft(ds41_engine_t *e, int32_t anchor_tok, uint32_t pos,
                                  int32_t draft_out[DS41_BATCH_MAX - 1], bool *out_use_tree, int32_t tree_toks[5],
                                  bool allow_tree_arg, float req_temp) {
    if (out_use_tree) *out_use_tree = false;
    ds41_dspark_t *ds = e->dspark;
    uint64_t td0 = jko_now_ns();
    uint32_t k_max = (ds->draft_k_max >= 1U && ds->draft_k_max <= DS41_BATCH_MAX - 1U) ? ds->draft_k_max : 4U;
    const uint32_t B  = k_max + 1U;
    const size_t   D  = e->n_embd;
    const size_t   D4 = 4ULL * D;
    const bool     sh = ds->tp_sharded && (e->tp != NULL);
    const uint32_t nh = ds->local_n_head;
    const uint32_t og = ds->local_o_groups;
    const uint32_t sh_dff = ds->local_sh_dff;
    const uint32_t lm_n   = ds->local_vocab;
    const int32_t  v_off  = sh ? (int32_t)(e->tp_rank * lm_n) : 0;

    // 1. Embed [anchor_tok, MASK, MASK, MASK, MASK] into s_inpL_b[B, 4, 5120]
    size_t emb_row_b = (D / 256) * 176;
    uint32_t aid = (anchor_tok >= 0 && (uint32_t)anchor_tok < e->n_vocab) ? (uint32_t)anchor_tok : 0;
    dequant_q5k_row((const uint8_t *)e->tok_embd.ptr + (size_t)aid * emb_row_b, e->s_cur_b, (uint32_t)D);
    for (int s = 0; s < 4; s++) memcpy(e->s_inpL_b + (size_t)s * D, e->s_cur_b, D * 4);
    for (uint32_t b = 1; b < B; b++) {
        for (int s = 0; s < 4; s++) memcpy(e->s_inpL_b + (size_t)b * D4 + (size_t)s * D, ds->d_mask_embd, D * 4);
    }
    jko_gpu_invalidate_gl2(e->gpu);

    uint32_t n_swa = (ds->kv_len < DS41_SWA) ? ds->kv_len : DS41_SWA;
    bool has_pre_prev = false;

    // 2. 3 DSpark layers (Q4_K/Q8_0 dense + Q2_K/MXFP4 128-expert top-3 MoE + non-causal block attention!)
    for (uint32_t dl = 0; dl < ds->n_layers; dl++) {
        ds41_dspark_layer_t *L = &ds->layers[dl];

        // Fused Batched Attn mHC mixes || (hc_pre + attn_norm) -> 1-launch Sinkhorn-20!
        dispatch_hc_mix_batch(e, e->s_inpL_b, L->hc_attn_fn.ptr, e->s_hc_mixes, 4U * (uint32_t)D, B, ds->norm_eps, true);
        dispatch_hc_pre_rmsnorm(e, e->s_inpL_b, e->s_hc_pre_prev_b, L->attn_norm.ptr, e->s_norm_b,
                                (uint32_t)D, ds->norm_eps, has_pre_prev ? 1U : 0U, B, false);
        dispatch_hc_sk_batch(e, e->s_hc_mixes, L->hc_attn_scale.ptr, L->hc_attn_base.ptr,
                             e->s_hc_attn_pre_b, e->s_hc_attn_post_b, e->s_hc_attn_comb_b,
                             ds->hc_eps, ds->hc_sinkhorn, B, true);

        // Batched Q & temporary Block KV (written directly into kv_raw[dl][n_swa .. n_swa+B-1]!)
        dispatch_gemm_b5(e, &L->wq_a, e->s_norm_b, e->s_qr_b, e->q_lora, (uint32_t)D, B, 1.0f, 0, false);
        float *blk_kv_dst = ds->kv_raw[dl] + (size_t)n_swa * e->d_head;
        dispatch_gemm_b5(e, &L->wkv, e->s_norm_b, blk_kv_dst, e->d_head, (uint32_t)D, B, 1.0f, 0, false);
        dispatch_rmsnorm_batch(e, e->s_qr_b, L->attn_q_a_norm.ptr, e->s_qr_b, e->q_lora, ds->norm_eps, B, true);
        dispatch_rmsnorm_batch(e, blk_kv_dst, L->attn_kv_norm.ptr, blk_kv_dst, e->d_head, ds->norm_eps, B, false);
        dispatch_gemm_b5(e, &L->wq_b, e->s_qr_b, e->s_q_b, nh * e->d_head, e->q_lora, B, 1.0f, 0, true);
        dispatch_rope_batch_gpu(e, blk_kv_dst, 1U, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, B, 0U, ds->rope_freq_base, false, false, false);
        dispatch_rope_batch_gpu(e, e->s_q_b, nh, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, B, 0U, ds->rope_freq_base, false, false, true);

        // Non-causal block attention: ALL B queries attend to [n_swa injected KV | B block keys]!
        for (uint32_t b = 0; b < B; b++) {
            ka_mla_t kam = {
                (uint64_t)(uintptr_t)(e->s_q_b + (size_t)b * nh * e->d_head),
                (uint64_t)(uintptr_t)ds->kv_raw[dl],
                (uint64_t)(uintptr_t)ds->kv_raw[dl],
                (uint64_t)(uintptr_t)e->s_topk[0],
                (uint64_t)(uintptr_t)L->attn_sinks.ptr,
                (uint64_t)(uintptr_t)(e->s_attn_out_b + (size_t)b * nh * e->d_head),
                n_swa + B, 0U, 1.0f / sqrtf((float)e->d_head)
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_mla, &kam, sizeof(kam), nh * 32U, 32U, b == 0);
        }
        dispatch_rope_batch_gpu(e, e->s_attn_out_b, nh, e->d_head, e->d_head - e->d_rope, e->d_rope, pos, B, 0U, ds->rope_freq_base, false, true, true);

        // Fused Grouped wo_a (Q8_0 or Q4_K, native B<=7 single launch!) -> wo_b
        uint32_t grp_in = (e->n_head / e->o_groups) * e->d_head;
        if (L->wo_a.ggml_type == GGML_T_Q4_K && B > 5U && B <= 7U) {
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kwoa = {
                (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->s_attn_out_b,
                (uint64_t)(uintptr_t)e->s_oa_b, og, e->o_lora, grp_in, B, 1.0f
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_q4k_grp_b7, &kwoa, sizeof(kwoa), ((og * e->o_lora + 3U) / 4U) * 128U, 128U, true);
        } else {
            const jko_kernel_t *k_woa = (L->wo_a.ggml_type == GGML_T_Q4_K) ? &e->k_q4k_grp_b5 : &e->k_q8_0_grp_b5;
            for (uint32_t off = 0; off < B; off += 5U) {
                uint32_t nb = (B - off < 5U) ? (B - off) : 5U;
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kwoa = {
                    (uint64_t)(uintptr_t)L->wo_a.ptr,
                    (uint64_t)(uintptr_t)(e->s_attn_out_b + (size_t)off * og * grp_in),
                    (uint64_t)(uintptr_t)(e->s_oa_b + (size_t)off * og * e->o_lora),
                    og, e->o_lora, grp_in, nb, 1.0f
                };
                jko_gpu_enqueue_ex(e->gpu, k_woa, &kwoa, sizeof(kwoa), ((og * e->o_lora + 3U) / 4U) * 128U, 128U, off == 0);
            }
        }
        dispatch_gemm_b5(e, &L->wo_b, e->s_oa_b, e->s_ob_b, (uint32_t)D, og * e->o_lora, B, 1.0f, 0, true);
        if (sh) ds41_tp_allreduce_vec(e, e->s_ob_b, (size_t)B * D);

        dispatch_hc_post_batch(e, e->s_ob_b, e->s_inpL_b, e->s_hc_attn_post_b, e->s_hc_attn_comb_b, e->s_inpL_next_b, (uint32_t)D, B, true);
        float *swp = e->s_inpL_b; e->s_inpL_b = e->s_inpL_next_b; e->s_inpL_next_b = swp;

        // Fused Batched FFN mHC mixes || (hc_pre + ffn_norm), then 1-launch Sinkhorn || router!
        dispatch_hc_mix_batch(e, e->s_inpL_b, L->hc_ffn_fn.ptr, e->s_hc_mixes, 4U * (uint32_t)D, B, ds->norm_eps, true);
        dispatch_hc_pre_rmsnorm(e, e->s_inpL_b, e->s_hc_attn_pre_b, L->ffn_norm.ptr, e->s_norm_b, (uint32_t)D, ds->norm_eps, 1U, B, false);
        dispatch_hc_sk_batch(e, e->s_hc_mixes, L->hc_ffn_scale.ptr, L->hc_ffn_base.ptr,
                             e->s_hc_ffn_pre_b, e->s_hc_ffn_post_b, e->s_hc_ffn_comb_b,
                             ds->hc_eps, ds->hc_sinkhorn, B, true);
        // DSpark router is F32 (128 x 5120) — single batched k_f32_b5 launch IN PARALLEL with Sinkhorn!
        dispatch_gemm_b5(e, &L->ffn_gate_inp, e->s_norm_b, e->s_router_b, ds->n_experts, (uint32_t)D, B, 1.0f, 0U, false);
        jko_gpu_flush_sync(e->gpu, NULL);

        // Deduplicated top-3 experts across B tokens (filtered to local even/odd half when sharded!)
        typedef struct { uint32_t eid; uint32_t mask; float w[DS41_BATCH_MAX]; } d_uex_t;
        d_uex_t uex[DS41_BATCH_MAX * 4];
        uint32_t n_uex = 0;
        for (uint32_t b = 0; b < B; b++) {
            const float *rlog = e->s_router_b + (size_t)b * ds->n_experts;
            float probs[DS41_DSPARK_MAX_EXPERTS] = {0};
            uint32_t top_eids[8]; float top_sel[8];
            for (uint32_t k = 0; k < ds->n_active; k++) { top_eids[k] = 0; top_sel[k] = -1e30f; }
            for (uint32_t ex = 0; ex < ds->n_experts; ex++) {
                float x = rlog[ex];
                float sp = (x > 20.0f) ? x : log1pf(expf(x));
                float p  = sqrtf(fmaxf(sp, 0.0f));
                probs[ex] = p;
                float s = p + (L->h_exp_probs_b ? L->h_exp_probs_b[ex] : 0.0f);
                if (s > top_sel[ds->n_active - 1]) {
                    uint32_t j = ds->n_active - 1;
                    while (j > 0 && s > top_sel[j - 1]) { top_sel[j] = top_sel[j - 1]; top_eids[j] = top_eids[j - 1]; j--; }
                    top_sel[j] = s; top_eids[j] = ex;
                }
            }
            float wsum = 1e-20f, top_w[8];
            for (uint32_t k = 0; k < ds->n_active; k++) { top_w[k] = probs[top_eids[k]]; wsum += top_w[k]; }
            for (uint32_t k = 0; k < ds->n_active; k++) {
                uint32_t eid = top_eids[k];
                if (sh && ((eid & 1U) != e->tp_rank)) continue;
                float wt = (top_w[k] / wsum) * ds->exp_w_scale;
                int found = -1;
                for (uint32_t ui = 0; ui < n_uex; ui++) if (uex[ui].eid == eid) { found = (int)ui; break; }
                if (found < 0) { found = (int)n_uex++; memset(&uex[found], 0, sizeof(uex[found])); uex[found].eid = eid; }
                uex[found].mask |= (1U << b);
                uex[found].w[b]  = wt;
            }
        }

        // Shared Expert + ALL Local Deduplicated Routed Experts (MXFP4 or Q2_K) IN ONE SINGLE PARALLEL WAVE!
        static const float ones5[DS41_BATCH_MAX] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
        uint32_t ds_exp_qt = L->ffn_gate_exps.ggml_type;
        size_t ds_slot_st = (size_t)B * ds->d_ff;
        dispatch_gemm_b5(e, &L->ffn_gate_shexp, e->s_norm_b, e->s_gate_b, sh_dff, (uint32_t)D, B, 1.0f, 0, false);
        dispatch_gemm_b5(e, &L->ffn_up_shexp,   e->s_norm_b, e->s_up_b,   sh_dff, (uint32_t)D, B, 1.0f, 0, false);
        for (uint32_t ui = 0; ui < n_uex; ui++) {
            uint32_t loc_eid = sh ? (uex[ui].eid >> 1U) : uex[ui].eid;
            const uint8_t *gp = (const uint8_t *)L->ffn_gate_exps.ptr + (size_t)loc_eid * L->gate_exp_sz;
            const uint8_t *up = (const uint8_t *)L->ffn_up_exps.ptr   + (size_t)loc_eid * L->up_exp_sz;
            size_t off = (size_t)(ui + 1U) * ds_slot_st;
            dispatch_expert_gemm_b5(e, ds_exp_qt, gp, e->s_norm_b, e->s_gate_b + off, ds->d_ff, (uint32_t)D, uex[ui].mask, ones5, 0, false);
            dispatch_expert_gemm_b5(e, ds_exp_qt, up, e->s_norm_b, e->s_up_b   + off, ds->d_ff, (uint32_t)D, uex[ui].mask, ones5, 0, false);
        }
        uint32_t sh_sw = B * sh_dff;
        ka_swiglu_t ksw0 = { (uint64_t)(uintptr_t)e->s_gate_b, (uint64_t)(uintptr_t)e->s_up_b,
                             (uint64_t)(uintptr_t)e->s_mid_b, sh_sw, ds->swiglu_clamp };
        jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ksw0, sizeof(ksw0), ((sh_sw + 255U) / 256U) * 256U, 256U, true);
        if (n_uex > 0U) {
            uint32_t ex_sw = n_uex * B * ds->d_ff;
            ka_swiglu_t ksw1 = { (uint64_t)(uintptr_t)(e->s_gate_b + ds_slot_st),
                                 (uint64_t)(uintptr_t)(e->s_up_b   + ds_slot_st),
                                 (uint64_t)(uintptr_t)(e->s_mid_b  + ds_slot_st), ex_sw, ds->swiglu_clamp };
            jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ksw1, sizeof(ksw1), ((ex_sw + 255U) / 256U) * 256U, 256U, false);
        }
        // ONE-WAVE ZERO-BARRIER PARALLEL DOWN for DSpark shexp + ALL local routed experts!
        uint32_t *ds_masks = e->s_mhit_masks + (size_t)(DS41_MAX_LAYERS + dl) * 48U;
        const size_t ds_bd_st = (size_t)B * D;
        ds_masks[0] = (1U << B) - 1U;
        dispatch_gemm_b5(e, &L->ffn_down_shexp, e->s_mid_b, e->s_mhit_out, (uint32_t)D, sh_dff, B, 1.0f, 0, true);
        for (uint32_t ui = 0; ui < n_uex; ui++) {
            uint32_t loc_eid = sh ? (uex[ui].eid >> 1U) : uex[ui].eid;
            const uint8_t *dp = (const uint8_t *)L->ffn_down_exps.ptr + (size_t)loc_eid * L->down_exp_sz;
            size_t off = (size_t)(ui + 1U) * ds_slot_st;
            ds_masks[1U + ui] = uex[ui].mask;
            dispatch_expert_gemm_b5(e, ds_exp_qt, dp, e->s_mid_b + off,
                                    e->s_mhit_out + (size_t)(1U + ui) * ds_bd_st,
                                    (uint32_t)D, ds->d_ff, uex[ui].mask, uex[ui].w, 0, false);
        }
        uint32_t wpt_ds = (((uint32_t)D / 4U) + 255U) / 256U;
        struct __attribute__((packed)) { uint64_t sl, dst, m; uint32_t D4v, B, ns, im, wpt; } kmr_ds = {
            (uint64_t)(uintptr_t)e->s_mhit_out, (uint64_t)(uintptr_t)e->s_ffn_out_b,
            (uint64_t)(uintptr_t)ds_masks, (uint32_t)D / 4U, B, 1U + n_uex, 0U, wpt_ds
        };
        jko_gpu_invalidate_gl2(e->gpu);
        jko_gpu_enqueue_ex(e->gpu, &e->k_mhit_reduce, &kmr_ds, sizeof(kmr_ds), B * wpt_ds * 256U, 256U, true);
        if (sh) ds41_tp_allreduce_vec(e, e->s_ffn_out_b, (size_t)B * D);

        dispatch_hc_post_batch(e, e->s_ffn_out_b, e->s_inpL_b, e->s_hc_ffn_post_b, e->s_hc_ffn_comb_b, e->s_inpL_next_b, (uint32_t)D, B, true);
        swp = e->s_inpL_b; e->s_inpL_b = e->s_inpL_next_b; e->s_inpL_next_b = swp;
        swp = e->s_hc_pre_prev_b; e->s_hc_pre_prev_b = e->s_hc_ffn_pre_b; e->s_hc_ffn_pre_b = swp;
        has_pre_prev = true;
    }

    // 3. Fused Final (Collapse + DSpark output_norm) -> On-GPU Early conf(0) + Shared LM Head + Full GPU Markov Chain!
    uint32_t i_beg = ds->sample_from_anchor ? 0U : 1U;
    dispatch_hc_pre_rmsnorm(e, e->s_inpL_b + (size_t)i_beg * D4, e->s_hc_pre_prev_b + (size_t)i_beg * 4,
                            ds->output_norm.ptr, e->s_norm_b, (uint32_t)D, ds->norm_eps, 1U, k_max, true);

    typedef struct __attribute__((packed)) {
        uint64_t w1, cproj, nb, prev, mx, cout;
        uint32_t D, nv, step, anc, is_f16;
        float    cbias;
    } ka_ds_markov_t;
    uint32_t w1_f16 = (ds->markov_w1.ggml_type == GGML_T_F16) ? 1U : 0U;
    uint64_t cproj_ptr = (ds->d_conf_proj_f32 && ds->draft_thresh > 0.0f) ? (uint64_t)(uintptr_t)ds->d_conf_proj_f32 : 0ULL;
    uint32_t anc_u = (anchor_tok >= 0 && (uint32_t)anchor_tok < e->n_vocab) ? (uint32_t)anchor_tok : 0U;

    bool conf0_checked = false;
    if (cproj_ptr != 0ULL) {
        ka_ds_markov_t km0 = {
            (uint64_t)(uintptr_t)ds->markov_w1.ptr, cproj_ptr, (uint64_t)(uintptr_t)e->s_norm_b,
            (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
            (uint32_t)D, e->n_vocab, 0U, anc_u, w1_f16, ds->conf_bias_val
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &km0, sizeof(km0), 256U, 256U, true);
        jko_gpu_flush_sync(e->gpu, NULL);
        if (ds->d_conf_out[0] < ds->draft_thresh) {
            e->stats.draft_ms += (double)(jko_now_ns() - td0) * 1e-6;
            return 0U;
        }
        conf0_checked = true;
    }

    if (e->output.ggml_type == GGML_T_Q5_K && k_max >= 4U) {
        ka_b5_t ka_lm = { (uint64_t)(uintptr_t)e->output.ptr, (uint64_t)(uintptr_t)e->s_norm_b,
                          (uint64_t)(uintptr_t)e->s_logits_b, lm_n, (uint32_t)D, k_max, 1.0f, 0U };
        jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_wmma16, &ka_lm, sizeof(ka_lm), ((lm_n + 63U) / 64U) * 128U, 128U, !conf0_checked);
    } else {
        dispatch_gemm_b5(e, &e->output, e->s_norm_b, e->s_logits_b, lm_n, (uint32_t)D, k_max, 1.0f, 0, !conf0_checked);
    }

    // 4. Pipelined On-GPU Markov Chain:
    //    - Stochastic (req_temp > 0): exact q_i probabilities for Leviathan et al. lossless rejection sampling!
    //    - Adaptive greedy (cproj != NULL): zero wasted markov_w2 GEMVs + automatic 2-branch B=5 tree on tight top-2 margin!
    //    - Fixed-k greedy (cproj == NULL): zero intermediate flushes on single-node, 8B argmax sync on TP=2!
    uint32_t n_draft = 0;
    if (req_temp > 0.0f) {
        if (e->tp_rank == 0U) ds41_ensure_prob_bufs(e);
        for (uint32_t i = 0; i < k_max; i++) {
            if (!(i == 0 && conf0_checked)) {
                ka_ds_markov_t km = {
                    (uint64_t)(uintptr_t)ds->markov_w1.ptr, cproj_ptr, (uint64_t)(uintptr_t)e->s_norm_b,
                    (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
                    (uint32_t)D, e->n_vocab, i, anc_u, w1_f16, ds->conf_bias_val
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &km, sizeof(km), 256U, 256U, i > 0);
                if (cproj_ptr != 0ULL) {
                    jko_gpu_flush_sync(e->gpu, NULL);
                    if (ds->d_conf_out[i] < ds->draft_thresh) break;
                }
            }
            float *lg = e->s_logits_b + (size_t)i * lm_n;
            dispatch_gemv(e, &ds->markov_w2, ds->d_markov_x, lg, lm_n, 256U, 1.0f, 1, true);
            jko_gpu_flush_sync(e->gpu, NULL);
            int32_t tok = 0;
            if (sh) {
                ds41_tp_sharded_logits_to_probs(e, lg, lm_n, req_temp, -1, (e->tp_rank == 0U) ? e->s_prob_q[i] : NULL);
                if (e->tp_rank == 0U) {
                    tok = ds41_sample_probs(e, e->s_prob_q[i], e->n_vocab);
                    braid_tp_send_bytes(e->tp, &tok, sizeof(tok));
                } else {
                    braid_tp_recv_bytes(e->tp, &tok, sizeof(tok));
                }
            } else {
                ds41_logits_to_probs(lg, e->s_prob_q[i], e->n_vocab, &e->sampler);
                tok = ds41_sample_probs(e, e->s_prob_q[i], e->n_vocab);
            }
            e->s_argmax_out[i] = tok;
            if (e->tp_rank == 0U) {
                draft_out[n_draft] = tok;
                e->tok_hist[pos + 1U + n_draft] = tok;
                ds41_engram_prefetch_append(e, e->engram_raw_buf, pos + 1U + n_draft, 1U + n_draft);
            }
            n_draft++;
        }
    } else if (cproj_ptr != 0ULL) {
        bool allow_tree = allow_tree_arg && (k_max >= 4U);
        const uint32_t tree_b_slot = DS41_BATCH_MAX - 1U;
        float *lg0 = e->s_logits_b;
        dispatch_gemv(e, &ds->markov_w2, ds->d_markov_x, lg0, lm_n, 256U, 1.0f, 1, true);
        if (allow_tree) {
            dispatch_gpu_copy(e, e->s_logits_b + (size_t)tree_b_slot * lm_n, e->s_logits_b + 1ULL * lm_n,
                              (size_t)lm_n * 4, false);
        }
        struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam0 = {
            (uint64_t)(uintptr_t)lg0, (uint64_t)(uintptr_t)e->s_argmax_out, lm_n
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam0, sizeof(kam0), 256U, 256U, true);
        if (allow_tree) {
            struct __attribute__((packed)) { uint64_t lg, oi, ov; uint32_t N; } kt2 = {
                (uint64_t)(uintptr_t)lg0, (uint64_t)(uintptr_t)ds->d_top2_idx, (uint64_t)(uintptr_t)ds->d_top2_val, lm_n
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax_top2, &kt2, sizeof(kt2), 256U, 256U, false);
        }
        if (!sh && k_max > 1U) {
            ka_ds_markov_t km1 = {
                (uint64_t)(uintptr_t)ds->markov_w1.ptr, cproj_ptr, (uint64_t)(uintptr_t)e->s_norm_b,
                (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
                (uint32_t)D, e->n_vocab, 1U, anc_u, w1_f16, ds->conf_bias_val
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &km1, sizeof(km1), 256U, 256U, true);
        }
        jko_gpu_flush_sync(e->gpu, NULL);

        int32_t best0 = e->s_argmax_out[0];
        float   margin = 99.0f;
        int32_t top2_B = -1;
        if (sh) {
            if (allow_tree) {
                float   lv[2] = { ds->d_top2_val[0], ds->d_top2_val[1] }, gv[2] = { 0.0f, 0.0f };
                int32_t li[2] = { ds->d_top2_idx[0] + v_off, ds->d_top2_idx[1] + v_off }, gi[2] = { 0, 0 };
                braid_tp_allreduce_top2(e->tp, lv, li, gv, gi);
                best0  = gi[0];
                top2_B = gi[1];
                margin = gv[0] - gv[1];
            } else {
                braid_tp_allreduce_argmax(e->tp, lg0[best0], best0 + v_off, &best0);
            }
            e->s_argmax_out[0] = best0;
            if (k_max > 1U) {
                ka_ds_markov_t km1 = {
                    (uint64_t)(uintptr_t)ds->markov_w1.ptr, cproj_ptr, (uint64_t)(uintptr_t)e->s_norm_b,
                    (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
                    (uint32_t)D, e->n_vocab, 1U, anc_u, w1_f16, ds->conf_bias_val
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &km1, sizeof(km1), 256U, 256U, true);
                jko_gpu_flush_sync(e->gpu, NULL);
            }
        } else if (allow_tree) {
            margin = ds->d_top2_val[0] - ds->d_top2_val[1];
            top2_B = ds->d_top2_idx[1];
        }

        if (e->tp_rank == 0U) {
            draft_out[0] = best0;
            e->tok_hist[pos + 1U] = best0;
            ds41_engram_prefetch_append(e, e->engram_raw_buf, pos + 1U, 1U);
        }
        n_draft = 1U;

        // Trigger 2-Branch Tree inside B=5 when top-1/top-2 margin is tight (identical decision on both ranks!)
        bool want_tree = allow_tree && top2_B >= 0 && (uint32_t)top2_B < e->n_vocab && top2_B != best0 &&
                         margin < 1.6f && (ds->d_conf_out[1] < 0.78f || margin < 0.8f);
        if (want_tree) {
            float *lg1 = e->s_logits_b + 1ULL * lm_n;
            float *lg4 = e->s_logits_b + (size_t)tree_b_slot * lm_n;
            dispatch_gemv(e, &ds->markov_w2, ds->d_markov_x, lg1, lm_n, 256U, 1.0f, 1, false);
            struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam1 = {
                (uint64_t)(uintptr_t)lg1, (uint64_t)(uintptr_t)(e->s_argmax_out + 1), lm_n
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam1, sizeof(kam1), 256U, 256U, true);
            ka_ds_markov_t km_b = {
                (uint64_t)(uintptr_t)ds->markov_w1.ptr, 0ULL, (uint64_t)(uintptr_t)e->s_norm_b,
                (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
                (uint32_t)D, e->n_vocab, 0U, (uint32_t)top2_B, w1_f16, ds->conf_bias_val
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &km_b, sizeof(km_b), 256U, 256U, false);
            dispatch_gemv(e, &ds->markov_w2, ds->d_markov_x, lg4, lm_n, 256U, 1.0f, 1, true);
            struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam4 = {
                (uint64_t)(uintptr_t)lg4, (uint64_t)(uintptr_t)(e->s_argmax_out + tree_b_slot), lm_n
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam4, sizeof(kam4), 256U, 256U, true);
            jko_gpu_flush_sync(e->gpu, NULL);

            int32_t cont_A = e->s_argmax_out[1];
            int32_t cont_B = e->s_argmax_out[tree_b_slot];
            if (sh) {
                float   lvals[2] = { lg1[cont_A], lg4[cont_B] };
                int32_t lgids[2] = { cont_A + v_off, cont_B + v_off };
                int32_t gids[2]  = { cont_A, cont_B };
                braid_tp_allreduce_argmax_batch(e->tp, lvals, lgids, gids, 2U);
                cont_A = gids[0];
                cont_B = gids[1];
            }
            if (e->tp_rank == 0U && tree_toks) {
                tree_toks[0] = anchor_tok;
                tree_toks[1] = best0;
                tree_toks[2] = cont_A;
                tree_toks[3] = top2_B;
                tree_toks[4] = cont_B;
                e->tok_hist[pos + 1U] = best0;
                e->tok_hist[pos + 2U] = cont_A;
                ds41_engram_prefetch_append(e, e->engram_raw_buf, pos + 2U, 2U);
                e->tok_hist[pos + 1U] = top2_B;
                ds41_engram_prefetch_append(e, e->engram_raw_buf, pos + 1U, 3U);
                e->tok_hist[pos + 2U] = cont_B;
                ds41_engram_prefetch_append(e, e->engram_raw_buf, pos + 2U, 4U);
            }
            if (out_use_tree) *out_use_tree = true;
            e->stats.draft_ms += (double)(jko_now_ns() - td0) * 1e-6;
            return 4U;
        }

        // Linear continuation for i = 1..k_max-1: ZERO wasted markov_w2 when conf_i < thresh!
        for (uint32_t i = 1U; i < k_max; i++) {
            if (sh && i > 1U) {
                ka_ds_markov_t kmn = {
                    (uint64_t)(uintptr_t)ds->markov_w1.ptr, cproj_ptr, (uint64_t)(uintptr_t)e->s_norm_b,
                    (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
                    (uint32_t)D, e->n_vocab, i, anc_u, w1_f16, ds->conf_bias_val
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &kmn, sizeof(kmn), 256U, 256U, true);
                jko_gpu_flush_sync(e->gpu, NULL);
            }
            if (ds->d_conf_out[i] < ds->draft_thresh) break;
            float *lg = e->s_logits_b + (size_t)i * lm_n;
            dispatch_gemv(e, &ds->markov_w2, ds->d_markov_x, lg, lm_n, 256U, 1.0f, 1, false);
            struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam_d = {
                (uint64_t)(uintptr_t)lg, (uint64_t)(uintptr_t)(e->s_argmax_out + i), lm_n
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam_d, sizeof(kam_d), 256U, 256U, true);
            if (!sh && i + 1U < k_max) {
                ka_ds_markov_t kmn = {
                    (uint64_t)(uintptr_t)ds->markov_w1.ptr, cproj_ptr, (uint64_t)(uintptr_t)e->s_norm_b,
                    (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
                    (uint32_t)D, e->n_vocab, i + 1U, anc_u, w1_f16, ds->conf_bias_val
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &kmn, sizeof(kmn), 256U, 256U, true);
            }
            jko_gpu_flush_sync(e->gpu, NULL);
            int32_t best = e->s_argmax_out[i];
            if (sh) {
                braid_tp_allreduce_argmax(e->tp, lg[best], best + v_off, &best);
                e->s_argmax_out[i] = best;
            }
            if (e->tp_rank == 0U) {
                draft_out[n_draft] = best;
                e->tok_hist[pos + 1U + n_draft] = best;
                ds41_engram_prefetch_append(e, e->engram_raw_buf, pos + 1U + n_draft, 1U + n_draft);
            }
            n_draft++;
        }
    } else {
        // Fixed-k (--draft-thresh 0): zero-flush single-node, 8B argmax sync on TP=2!
        for (uint32_t i = 0; i < k_max; i++) {
            ka_ds_markov_t km = {
                (uint64_t)(uintptr_t)ds->markov_w1.ptr, 0ULL, (uint64_t)(uintptr_t)e->s_norm_b,
                (uint64_t)(uintptr_t)e->s_argmax_out, (uint64_t)(uintptr_t)ds->d_markov_x, (uint64_t)(uintptr_t)ds->d_conf_out,
                (uint32_t)D, e->n_vocab, i, anc_u, w1_f16, ds->conf_bias_val
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ds_markov, &km, sizeof(km), 256U, 256U, i > 0 || sh);
            float *lg = e->s_logits_b + (size_t)i * lm_n;
            dispatch_gemv(e, &ds->markov_w2, ds->d_markov_x, lg, lm_n, 256U, 1.0f, 1, true);
            struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam_d = {
                (uint64_t)(uintptr_t)lg, (uint64_t)(uintptr_t)(e->s_argmax_out + i), lm_n
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam_d, sizeof(kam_d), 256U, 256U, true);
            if (sh) {
                jko_gpu_flush_sync(e->gpu, NULL);
                int32_t best = e->s_argmax_out[i];
                braid_tp_allreduce_argmax(e->tp, lg[best], best + v_off, &best);
                e->s_argmax_out[i] = best;
            }
        }
        if (!sh) jko_gpu_flush_sync(e->gpu, NULL);
        for (uint32_t i = 0; i < k_max; i++) {
            int32_t best = e->s_argmax_out[i];
            if (e->tp_rank == 0U) {
                draft_out[n_draft] = best;
                e->tok_hist[pos + 1U + n_draft] = best;
                ds41_engram_prefetch_append(e, e->engram_raw_buf, pos + 1U + n_draft, 1U + n_draft);
            }
            n_draft++;
        }
    }
    e->stats.draft_ms += (double)(jko_now_ns() - td0) * 1e-6;
    return n_draft;
}

typedef struct __attribute__((packed)) {
    uint64_t a, b, c, d;
    uint32_t B_tile, pad0, pad1, pad2;
} ds41_moe_desc_t;

static void ds41_ensure_prefill_bufs(ds41_engine_t *e) {
    if (e->pf_ready) return;
    const size_t N  = DS41_PREFILL_MAX;
    const size_t Nd = DS41_PF_DENSE_MAX;
    const size_t D  = e->n_embd;
    const size_t D4 = 4ULL * D;
    const size_t Kx = (size_t)e->local_n_head * e->d_head;
    e->p_inpL          = ds41_alloc_cached(e, N * D4 * 4);
    e->p_inpL_next     = ds41_alloc_cached(e, N * D4 * 4);
    e->p_norm          = ds41_alloc_cached(e, N * D * 4);
    e->p_qr            = ds41_alloc_cached(e, Nd * e->q_lora * 4);
    e->p_q             = ds41_alloc_cached(e, Nd * Kx * 4);
    e->p_kv            = ds41_alloc_cached(e, Nd * e->d_head * 4);
    e->p_attn_out      = ds41_alloc_cached(e, Nd * Kx * 4);
    e->p_oa            = ds41_alloc_cached(e, Nd * (size_t)e->local_o_groups * e->o_lora * 4);
    e->p_ob            = ds41_alloc_cached(e, Nd * D * 4);
    e->p_ob_alt        = ds41_alloc_cached(e, Nd * D * 4);
    e->p_router        = ds41_alloc_cached(e, N * e->n_experts * 4);
    e->p_ffn_out       = ds41_alloc_cached(e, N * D * 4);
    e->p_hc_mixes      = ds41_alloc_cached(e, N * 24ULL * 4);
    e->p_hc_pre_prev   = ds41_alloc_cached(e, N * 4ULL * 4);
    e->p_hc_attn_pre   = ds41_alloc_cached(e, N * 4ULL * 4);
    e->p_hc_attn_post  = ds41_alloc_cached(e, N * 4ULL * 4);
    e->p_hc_attn_comb  = ds41_alloc_cached(e, N * 16ULL * 4);
    e->p_hc_ffn_pre    = ds41_alloc_cached(e, N * 4ULL * 4);
    e->p_hc_ffn_post   = ds41_alloc_cached(e, N * 4ULL * 4);
    e->p_hc_ffn_comb   = ds41_alloc_cached(e, N * 16ULL * 4);
    e->p_engram_rows   = ds41_alloc_cached(e, Nd * DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM * 4);
    e->p_engram_kv     = ds41_alloc_cached(e, Nd * 5ULL * D * 4);
    e->p_feat15360     = ds41_alloc_cached(e, N * 3ULL * D * 4);
    e->p_comp_v        = ds41_alloc_cached(e, Nd * e->d_head * 4);
    e->p_comp_s        = ds41_alloc_cached(e, Nd * e->d_head * 4);
    e->p_comp_blend    = ds41_alloc_cached(e, Nd * e->d_head * 4);
    e->p_comp_ik       = ds41_alloc_cached(e, Nd * e->idx_dim * 4);
    e->p_iq            = ds41_alloc_cached(e, Nd * (size_t)e->idx_heads * e->idx_dim * 4);
    e->p_iw            = ds41_alloc_cached(e, Nd * e->idx_heads * 4);
    e->p_topk_arr      = jko_gpu_alloc_uma(e->gpu, N * DS41_TOPK_COMP * sizeof(int32_t));
    e->p_idx_scores    = NULL;
    e->p_idx_scores_cap = 0;
    e->p_gate_sh       = ds41_alloc_cached(e, Nd * e->local_sh_dff * 4);
    e->p_up_sh         = ds41_alloc_cached(e, Nd * e->local_sh_dff * 4);
    e->p_mid_sh        = ds41_alloc_cached(e, Nd * e->local_sh_dff * 4);
    e->p_exp_gate      = ds41_alloc_cached(e, 16ULL * 16ULL * e->d_ff * 4);
    e->p_exp_up        = ds41_alloc_cached(e, 16ULL * 16ULL * e->d_ff * 4);
    e->p_exp_mid       = ds41_alloc_cached(e, 16ULL * 16ULL * e->d_ff * 4);
    e->p_exp_out       = ds41_alloc_cached(e, 16ULL * 16ULL * D * 4);
    e->p_exp_w         = jko_gpu_alloc_uma(e->gpu, 2ULL * DS41_PF_MAX_TILES * 32ULL * sizeof(float));
    e->p_norm_f16      = ds41_alloc_cached(e, N * D * 2);
    e->p_mid_f16       = ds41_alloc_cached(e, (size_t)DS41_COPY_MAX * 6ULL * e->d_ff * 2);
    e->p_x_f16         = ds41_alloc_cached(e, Nd * Kx * 2);
    e->p_exp_mid_f16   = ds41_alloc_cached(e, (size_t)DS41_PF_WMMA_SLOTS * 32ULL * e->d_ff * 2);
    e->p_norm_i8       = ds41_alloc_cached(e, N * D);
    e->p_norm_sc       = ds41_alloc_cached(e, (D / 256ULL) * N * 4);
    e->p_norm_sum_f16  = ds41_alloc_cached(e, N * (D / 32ULL) * 2);
    e->p_x_i8          = ds41_alloc_cached(e, Nd * Kx);
    e->p_x_sc          = ds41_alloc_cached(e, (Kx / 256ULL) * Nd * 4);
    e->p_x_sum_f16     = ds41_alloc_cached(e, Nd * (Kx / 32ULL) * 2);
    e->p_moe_descs     = jko_gpu_alloc_uma(e->gpu, 4ULL * DS41_PF_MAX_TILES * sizeof(ds41_moe_desc_t));
    e->p_tok_idx       = jko_gpu_alloc_uma(e->gpu, 2ULL * DS41_PF_MAX_TILES * 32ULL * sizeof(uint32_t));
    e->p_moe_ptrs      = jko_gpu_alloc_uma(e->gpu, 2ULL * N * sizeof(ds41_moe_ptrs_t));
    e->p_engram_raw    = calloc(N * DS41_ENGRAM_MAX * DS41_ENGRAM_HEADS, 144);
    uint32_t ver_vocab = (e->tp && (e->n_vocab & 1U) == 0U) ? (e->n_vocab / 2U) : e->local_vocab;
    e->p_logits_ver    = ds41_alloc_cached(e, (size_t)DS41_COPY_MAX * ver_vocab * sizeof(float));
    e->p_argmax_out    = jko_gpu_alloc_uma(e->gpu, DS41_COPY_MAX * sizeof(int32_t));
    for (uint32_t il = 0; il < e->n_layers; il++) {
        if (e->kv_src[il] == (int32_t)il && e->compress_ratios[il] > 1) {
            e->rb_pf_comp_v[il] = ds41_alloc_cached(e, (size_t)DS41_COPY_MAX * e->d_head * sizeof(float));
            e->rb_pf_comp_s[il] = ds41_alloc_cached(e, (size_t)DS41_COPY_MAX * e->d_head * sizeof(float));
        }
    }
    e->pf_ready        = true;
}

static void prefetch_engram_chunk_async(ds41_engine_t *e, uint32_t pos0, uint32_t B) {
    ds41_engram_prefetch(e, e->p_engram_raw, pos0, B);
}

typedef struct {
    uint32_t eid;
    uint32_t shard;
    uint64_t off;
} pf_cold_sort_t;

static int cmp_cold_off(const void *a, const void *b) {
    const pf_cold_sort_t *x = (const pf_cold_sort_t *)a, *y = (const pf_cold_sort_t *)b;
    if (x->shard != y->shard) return (x->shard < y->shard) ? -1 : 1;
    return (x->off < y->off) ? -1 : (x->off > y->off) ? 1 : 0;
}

typedef struct {
    uint32_t eid;
    uint32_t k;
    const void *gp, *up, *dp;
    uint32_t idx[32];
    float    w[32];
} pf_wtile_t;

static inline bool bm2048_overlap(const uint64_t a[32], const uint64_t b[32]) {
    uint64_t m = 0;
    for (int i = 0; i < 32; i++) m |= (a[i] & b[i]);
    return m != 0ULL;
}
static inline void bm2048_or(uint64_t dst[32], const uint64_t src[32]) {
    for (int i = 0; i < 32; i++) dst[i] |= src[i];
}

// Unified high-throughput multi-token expert executor (used for BOTH resident hits AND double-buffered cold NVMe waves!)
static void run_prefill_expert_group(ds41_engine_t *e, ds41_layer_t *L, uint32_t il, uint32_t B,
                                     const uint32_t *eids, const void *const *gps,
                                     const void *const *ups, const void *const *dps, uint32_t n_exp,
                                     const uint32_t *csr_off, const uint16_t *csr_tok, const float *csr_wt,
                                     float clim_ex, uint32_t *io_tile_cursor, bool first_bar) {
    const uint32_t D = e->n_embd;
    const uint32_t wpr_pf = (((uint32_t)D / 4U) + 255U) / 256U;
    const size_t   wm_slot_st = 16ULL * e->d_ff;
    const uint32_t w16_gu_grid = ((e->d_ff + 63U) / 64U) * 128U;
    const uint32_t w16_dn_grid = (((uint32_t)D + 63U) / 64U) * 128U;
    const uint32_t gu_grid = ((e->d_ff + 3U) / 4U) * 128U;
    const uint32_t dn_grid = (((uint32_t)D + 3U) / 4U) * 128U;

    // Partition into: cnt==1 fdot2 fused per-token, cnt==2 fdot2 fused zero-gather, and cnt>=3 WMMA16_IDX tiles!
    uint32_t sb_idx[DS41_PREFILL_MAX][8];
    uint32_t sb_cnt[DS41_PREFILL_MAX];
    int      sb_gu_qi[DS41_PREFILL_MAX], sb_dn_qi[DS41_PREFILL_MAX];
    memset(sb_cnt, 0, B * sizeof(uint32_t));
    for (uint32_t b = 0; b < B; b++) { sb_gu_qi[b] = -1; sb_dn_qi[b] = -1; }

    uint32_t hit2_ei[384], n_hit2 = 0;
    uint32_t hit3_ei[384], n_hit3 = 0;
    pf_wtile_t *tiles = malloc((size_t)DS41_PF_MAX_TILES * sizeof(pf_wtile_t));
    uint32_t n_tiles = 0;

    for (uint32_t ei_i = 0; ei_i < n_exp; ei_i++) {
        uint32_t eid = eids[ei_i];
        uint32_t s0  = csr_off[eid], s1 = csr_off[eid + 1];
        uint32_t cnt = s1 - s0;
        if (cnt == 0) continue;
        ds41_expert_loc_t *el = &L->experts[eid];
        int gqi = (el->gate_qt == GGML_T_IQ1_M) ? 0 : (el->gate_qt == GGML_T_IQ2_XXS) ? 1 : (el->gate_qt == GGML_T_IQ2_XS) ? 2 : -1;
        int uqi = (el->up_qt   == GGML_T_IQ1_M) ? 0 : (el->up_qt   == GGML_T_IQ2_XXS) ? 1 : (el->up_qt   == GGML_T_IQ2_XS) ? 2 : -1;
        int dqi = (el->down_qt == GGML_T_IQ1_M) ? 0 : (el->down_qt == GGML_T_IQ2_XXS) ? 1 : (el->down_qt == GGML_T_IQ2_XS) ? 2 : -1;
        if (cnt == 1U && B <= DS41_COPY_MAX && gqi >= 0 && gqi == uqi && dqi >= 0) {
            uint32_t b = csr_tok[s0];
            if (sb_cnt[b] < 6U && (sb_gu_qi[b] < 0 || sb_gu_qi[b] == gqi) && (sb_dn_qi[b] < 0 || sb_dn_qi[b] == dqi)) {
                sb_gu_qi[b] = gqi; sb_dn_qi[b] = dqi;
                sb_idx[b][sb_cnt[b]++] = ei_i;
                continue;
            }
        } else if (cnt == 2U && B <= DS41_COPY_MAX && gqi >= 0 && gqi == uqi && dqi >= 0 && n_hit2 < 384U) {
            hit2_ei[n_hit2++] = ei_i;
            continue;
        } else if (cnt == 3U && B <= DS41_COPY_MAX && gqi >= 0 && gqi == uqi && dqi >= 0 && n_hit3 < 384U) {
            hit3_ei[n_hit3++] = ei_i;
            continue;
        }
        // Wave 8C 1-Launch LDS-LUT Mega-MoE WMMA32-F16 tiles (handles ALL active experts in 2 launches when B>16!)
        for (uint32_t off = 0; off < cnt && n_tiles < DS41_PF_MAX_TILES; off += 32U) {
            uint32_t k = (cnt - off < 32U) ? (cnt - off) : 32U;
            pf_wtile_t *t = &tiles[n_tiles++];
            t->eid = eid; t->k = k; t->gp = gps[ei_i]; t->up = ups[ei_i]; t->dp = dps[ei_i];
            for (uint32_t j = 0; j < k; j++) {
                t->idx[j] = csr_tok[s0 + off + j];
                t->w[j]   = csr_wt[s0 + off + j];
            }
        }
    }

    const char *pf_env = getenv("DS41_PROF_PF");
    const bool prof_d = (pf_env && atoi(pf_env) >= 2);
    uint64_t dt_sb = 0, dt_h2 = 0, dt_gu = 0, dt_sw = 0, dt_dn = 0;
    uint32_t n_sb_tot = 0;
    for (uint32_t b = 0; b < B; b++) n_sb_tot += sb_cnt[b];
    bool any_bar = first_bar;
    // A. cnt==1 fused fdot2 single-token experts (ALL B tokens in parallel — disjoint rows!)
    bool has_sb = (n_sb_tot > 0);
    if (has_sb) {
        uint64_t ts0 = prof_d ? (jko_gpu_flush_sync(e->gpu, NULL), jko_now_ns()) : 0;
        ds41_moe_ptrs_t *mp_base = e->p_moe_ptrs + (size_t)(il & 1U) * DS41_PREFILL_MAX;
        for (uint32_t b = 0; b < B; b++) {
            if (sb_cnt[b] == 0) continue;
            ds41_moe_ptrs_t *mp = &mp_base[b];
            for (uint32_t s = 0; s < sb_cnt[b]; s++) {
                uint32_t ei_i = sb_idx[b][s];
                uint32_t eid  = eids[ei_i];
                uint32_t s0   = csr_off[eid];
                mp->gate_p[s] = (uint64_t)(uintptr_t)gps[ei_i];
                mp->up_p[s]   = (uint64_t)(uintptr_t)ups[ei_i];
                mp->down_p[s] = (uint64_t)(uintptr_t)dps[ei_i];
                mp->w[s]      = csr_wt[s0];
            }
        }
        jko_gpu_invalidate_gl2(e->gpu);
        bool fgu = any_bar;
        for (uint32_t b = 0; b < B; b++) {
            if (sb_cnt[b] == 0) continue;
            ds41_moe_ptrs_t *mp = &mp_base[b];
            struct __attribute__((packed)) { uint64_t pt, x, mid, l; uint32_t M, K, ne; float lim; } kgu = {
                (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)(e->p_norm_f16 + (size_t)b * D),
                (uint64_t)(uintptr_t)(e->p_mid_f16 + (size_t)b * 6ULL * e->d_ff),
                (uint64_t)(uintptr_t)e->d_luts, e->d_ff, D, sb_cnt[b], clim_ex
            };
            int gqi_p = sb_gu_qi[b];
            const jko_kernel_t *kgu_p = (gqi_p == 1 || gqi_p == 2) ? &e->k_moe_gu_lds[gqi_p] : &e->k_moe_gu_f16[gqi_p];
            uint32_t gg_p = (gqi_p == 1 || gqi_p == 2) ? (sb_cnt[b] * ((e->d_ff + 15U) / 16U) * 128U) : (sb_cnt[b] * ((e->d_ff + 3U) / 4U) * 128U);
            jko_gpu_enqueue_ex(e->gpu, kgu_p, &kgu, sizeof(kgu), gg_p, 128U, fgu);
            fgu = false;
        }
        bool fdn = true;
        for (uint32_t b = 0; b < B; b++) {
            if (sb_cnt[b] == 0) continue;
            ds41_moe_ptrs_t *mp = &mp_base[b];
            struct __attribute__((packed)) { uint64_t pt, mid, y, l; uint32_t M, K, ne, add; } kdn = {
                (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)(e->p_mid_f16 + (size_t)b * 6ULL * e->d_ff),
                (uint64_t)(uintptr_t)(e->p_ffn_out + (size_t)b * D),
                (uint64_t)(uintptr_t)e->d_luts, D, e->d_ff, sb_cnt[b], 1U
            };
            int dqi_p = sb_dn_qi[b];
            const jko_kernel_t *kdn_p = (dqi_p == 1 || dqi_p == 2) ? &e->k_moe_dn_lds[dqi_p] : &e->k_moe_dn_f16[dqi_p];
            uint32_t dg_p = (dqi_p == 1 || dqi_p == 2) ? (((D + 15U) / 16U) * 128U) : dn_grid;
            jko_gpu_enqueue_ex(e->gpu, kdn_p, &kdn, sizeof(kdn), dg_p, 128U, fdn);
            fdn = false;
        }
        if (prof_d) { jko_gpu_flush_sync(e->gpu, NULL); dt_sb += jko_now_ns() - ts0; }
        any_bar = true;
    }

    // B. cnt==2 fused fdot2 zero-gather hits (24 experts in parallel per wave!)
    uint64_t th0 = (prof_d && n_hit2 > 0) ? (jko_gpu_flush_sync(e->gpu, NULL), jko_now_ns()) : 0;
    for (uint32_t hi = 0; hi < n_hit2; hi += 24U) {
        uint32_t gcnt = (n_hit2 - hi < 24U) ? (n_hit2 - hi) : 24U;
        for (uint32_t s = 0; s < gcnt; s++) {
            uint32_t ei_i = hit2_ei[hi + s];
            uint32_t eid  = eids[ei_i];
            uint32_t s0   = csr_off[eid];
            uint32_t b0   = csr_tok[s0], b1 = csr_tok[s0 + 1];
            ds41_expert_loc_t *el = &L->experts[eid];
            int gqi = (el->gate_qt == GGML_T_IQ1_M) ? 0 : (el->gate_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            size_t off = (size_t)s * 2ULL * e->d_ff;
            struct __attribute__((packed)) { uint64_t Wg, Wu, x0, x1, m0, m1, l; uint32_t M, K; float lim; } kg2 = {
                (uint64_t)(uintptr_t)gps[ei_i], (uint64_t)(uintptr_t)ups[ei_i],
                (uint64_t)(uintptr_t)(e->p_norm_f16 + (size_t)b0 * D), (uint64_t)(uintptr_t)(e->p_norm_f16 + (size_t)b1 * D),
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off), (uint64_t)(uintptr_t)(e->p_mid_f16 + off + e->d_ff),
                (uint64_t)(uintptr_t)e->d_luts, e->d_ff, D, clim_ex
            };
            const jko_kernel_t *kg2_k = (gqi == 1 || gqi == 2) ? &e->k_gu_b2_lds[gqi] : &e->k_gu_b2_f16[gqi];
            uint32_t kg2_g = (gqi == 1 || gqi == 2) ? (((e->d_ff + 15U) / 16U) * 128U) : gu_grid;
            jko_gpu_enqueue_ex(e->gpu, kg2_k, &kg2, sizeof(kg2), kg2_g, 128U, (s == 0) ? any_bar : false);
        }
        uint64_t dmask[32] = {0};
        for (uint32_t s = 0; s < gcnt; s++) {
            uint32_t ei_i = hit2_ei[hi + s];
            uint32_t eid  = eids[ei_i];
            uint32_t s0   = csr_off[eid];
            uint32_t b0   = csr_tok[s0], b1 = csr_tok[s0 + 1];
            ds41_expert_loc_t *el = &L->experts[eid];
            int dqi = (el->down_qt == GGML_T_IQ1_M) ? 0 : (el->down_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            size_t off = (size_t)s * 2ULL * e->d_ff;
            uint64_t cm[32] = {0};
            cm[b0 >> 6] |= (1ULL << (b0 & 63U));
            cm[b1 >> 6] |= (1ULL << (b1 & 63U));
            bool need_bar = (s == 0) || bm2048_overlap(dmask, cm);
            if (need_bar) memcpy(dmask, cm, sizeof(dmask)); else bm2048_or(dmask, cm);
            struct __attribute__((packed)) { uint64_t W, x0, x1, y0, y1, l; uint32_t M, K; float w0, w1; uint32_t add; } kd2 = {
                (uint64_t)(uintptr_t)dps[ei_i],
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off), (uint64_t)(uintptr_t)(e->p_mid_f16 + off + e->d_ff),
                (uint64_t)(uintptr_t)(e->p_ffn_out + (size_t)b0 * D), (uint64_t)(uintptr_t)(e->p_ffn_out + (size_t)b1 * D),
                (uint64_t)(uintptr_t)e->d_luts, D, e->d_ff, csr_wt[s0], csr_wt[s0 + 1], 1U
            };
            const jko_kernel_t *kd2_k = (dqi == 1 || dqi == 2) ? &e->k_iq_b2_lds[dqi] : &e->k_iq_b2_f16[dqi];
            uint32_t kd2_g = (dqi == 1 || dqi == 2) ? (((D + 15U) / 16U) * 128U) : dn_grid;
            jko_gpu_enqueue_ex(e->gpu, kd2_k, &kd2, sizeof(kd2), kd2_g, 128U, need_bar);
        }
        any_bar = true;
    }
    if (prof_d && n_hit2 > 0) { jko_gpu_flush_sync(e->gpu, NULL); dt_h2 += jko_now_ns() - th0; }

    // B2. Wave 13B cnt==3 fused fdot2 LDS-LUT hits (16 experts in parallel per wave, zero 32-tok WMMA padding!)
    for (uint32_t hi = 0; hi < n_hit3; hi += 16U) {
        uint32_t gcnt = (n_hit3 - hi < 16U) ? (n_hit3 - hi) : 16U;
        for (uint32_t s = 0; s < gcnt; s++) {
            uint32_t ei_i = hit3_ei[hi + s];
            uint32_t eid  = eids[ei_i];
            uint32_t s0   = csr_off[eid];
            uint32_t b0   = csr_tok[s0], b1 = csr_tok[s0 + 1], b2 = csr_tok[s0 + 2];
            ds41_expert_loc_t *el = &L->experts[eid];
            int gqi = (el->gate_qt == GGML_T_IQ1_M) ? 0 : (el->gate_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            size_t off = (size_t)s * 3ULL * e->d_ff;
            struct __attribute__((packed)) { uint64_t Wg, Wu, x0, x1, x2, m0, m1, m2, l; uint32_t M, K; float lim; } kg3 = {
                (uint64_t)(uintptr_t)gps[ei_i], (uint64_t)(uintptr_t)ups[ei_i],
                (uint64_t)(uintptr_t)(e->p_norm_f16 + (size_t)b0 * D),
                (uint64_t)(uintptr_t)(e->p_norm_f16 + (size_t)b1 * D),
                (uint64_t)(uintptr_t)(e->p_norm_f16 + (size_t)b2 * D),
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off),
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off + e->d_ff),
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off + 2ULL * e->d_ff),
                (uint64_t)(uintptr_t)e->d_luts, e->d_ff, D, clim_ex
            };
            const jko_kernel_t *kg3_k = (gqi == 1 || gqi == 2) ? &e->k_gu_b3_lds[gqi] : &e->k_gu_b3_f16[gqi];
            uint32_t kg3_g = (gqi == 1 || gqi == 2) ? (((e->d_ff + 15U) / 16U) * 128U) : gu_grid;
            jko_gpu_enqueue_ex(e->gpu, kg3_k, &kg3, sizeof(kg3), kg3_g, 128U, (s == 0) ? any_bar : false);
        }
        uint64_t dmask[32] = {0};
        for (uint32_t s = 0; s < gcnt; s++) {
            uint32_t ei_i = hit3_ei[hi + s];
            uint32_t eid  = eids[ei_i];
            uint32_t s0   = csr_off[eid];
            uint32_t b0   = csr_tok[s0], b1 = csr_tok[s0 + 1], b2 = csr_tok[s0 + 2];
            ds41_expert_loc_t *el = &L->experts[eid];
            int dqi = (el->down_qt == GGML_T_IQ1_M) ? 0 : (el->down_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            size_t off = (size_t)s * 3ULL * e->d_ff;
            uint64_t cm[32] = {0};
            cm[b0 >> 6] |= (1ULL << (b0 & 63U));
            cm[b1 >> 6] |= (1ULL << (b1 & 63U));
            cm[b2 >> 6] |= (1ULL << (b2 & 63U));
            bool need_bar = (s == 0) || bm2048_overlap(dmask, cm);
            if (need_bar) memcpy(dmask, cm, sizeof(dmask)); else bm2048_or(dmask, cm);
            struct __attribute__((packed)) { uint64_t W, x0, x1, x2, y0, y1, y2, l; uint32_t M, K; float w0, w1, w2; uint32_t add; } kd3 = {
                (uint64_t)(uintptr_t)dps[ei_i],
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off),
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off + e->d_ff),
                (uint64_t)(uintptr_t)(e->p_mid_f16 + off + 2ULL * e->d_ff),
                (uint64_t)(uintptr_t)(e->p_ffn_out + (size_t)b0 * D),
                (uint64_t)(uintptr_t)(e->p_ffn_out + (size_t)b1 * D),
                (uint64_t)(uintptr_t)(e->p_ffn_out + (size_t)b2 * D),
                (uint64_t)(uintptr_t)e->d_luts, D, e->d_ff, csr_wt[s0], csr_wt[s0 + 1], csr_wt[s0 + 2], 1U
            };
            const jko_kernel_t *kd3_k = (dqi == 1 || dqi == 2) ? &e->k_iq_b3_lds[dqi] : &e->k_iq_b3_f16[dqi];
            uint32_t kd3_g = (dqi == 1 || dqi == 2) ? (((D + 15U) / 16U) * 128U) : dn_grid;
            jko_gpu_enqueue_ex(e->gpu, kd3_k, &kd3, sizeof(kd3), kd3_g, 128U, need_bar);
        }
        any_bar = true;
    }

    // C. Wave 12C INT8 WMMA32 (Q8_256 -> Q8_64 for IQ2_XXS/IQ2_XS) + Wave 8C FP16 WMMA32 fallback (IQ1_M)
    const uint32_t nm_gu = (e->d_ff + 63U) / 64U;
    const uint32_t nm_dn = ((uint32_t)D + 63U) / 64U;
    const size_t   mid32_st = 32ULL * e->d_ff;
    const bool     can_i8 = e->pf_i8 && (B > 16U) && ((e->d_ff & 63U) == 0U) && ((D & 255U) == 0U);
    uint32_t base_slot = (il & 1U) * DS41_PF_MAX_TILES;
    ds41_moe_desc_t *gu_desc_base = (ds41_moe_desc_t *)e->p_moe_descs + (size_t)(il & 1U) * 2ULL * DS41_PF_MAX_TILES;
    ds41_moe_desc_t *dn_desc_base = gu_desc_base + DS41_PF_MAX_TILES;

    for (uint32_t ti = 0; ti < n_tiles; ti += DS41_PF_WMMA_SLOTS) {
        uint32_t gcnt = (n_tiles - ti < DS41_PF_WMMA_SLOTS) ? (n_tiles - ti) : DS41_PF_WMMA_SLOTS;
        uint32_t tslot0 = *io_tile_cursor;
        if (tslot0 + gcnt > DS41_PF_MAX_TILES) {
            jko_gpu_flush_sync(e->gpu, NULL);
            tslot0 = 0;
        }
        uint32_t gu_cnt[3] = {0, 0, 0}, dn_cnt[3] = {0, 0, 0};
        uint32_t gu_i8_cnt[3] = {0, 0, 0}, dn_i8_cnt[3] = {0, 0, 0};
        ds41_moe_desc_t gu_tmp[3][DS41_PF_WMMA_SLOTS];
        ds41_moe_desc_t dn_tmp[3][DS41_PF_WMMA_SLOTS];
        ds41_moe_desc_t gu_i8_tmp[3][DS41_PF_WMMA_SLOTS];
        ds41_moe_desc_t dn_i8_tmp[3][DS41_PF_WMMA_SLOTS];

        for (uint32_t s = 0; s < gcnt; s++) {
            pf_wtile_t *t = &tiles[ti + s];
            ds41_expert_loc_t *el = &L->experts[t->eid];
            int gqi = (el->gate_qt == GGML_T_IQ1_M) ? 0 : (el->gate_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            int dqi = (el->down_qt == GGML_T_IQ1_M) ? 0 : (el->down_qt == GGML_T_IQ2_XXS) ? 1 : 2;
            uint32_t *idx_gpu = e->p_tok_idx + (size_t)(base_slot + tslot0 + s) * 32ULL;
            float    *w_gpu   = e->p_exp_w   + (size_t)(base_slot + tslot0 + s) * 32ULL;
            memcpy(idx_gpu, t->idx, t->k * sizeof(uint32_t));
            memcpy(w_gpu,   t->w,   t->k * sizeof(float));
            uint16_t *mid_ptr = e->p_exp_mid_f16 + (size_t)s * mid32_st;
            ds41_moe_desc_t gd = {
                (uint64_t)(uintptr_t)t->gp, (uint64_t)(uintptr_t)t->up,
                (uint64_t)(uintptr_t)mid_ptr, (uint64_t)(uintptr_t)idx_gpu, t->k, 0, 0, 0
            };
            ds41_moe_desc_t dd = {
                (uint64_t)(uintptr_t)t->dp, (uint64_t)(uintptr_t)mid_ptr,
                (uint64_t)(uintptr_t)idx_gpu, (uint64_t)(uintptr_t)w_gpu, t->k, 0, 0, 0
            };
            if (can_i8 && gqi >= 1 && dqi >= 1) {
                gu_i8_tmp[gqi][gu_i8_cnt[gqi]++] = gd;
                dn_i8_tmp[dqi][dn_i8_cnt[dqi]++] = dd;
            } else {
                gu_tmp[gqi][gu_cnt[gqi]++] = gd;
                dn_tmp[dqi][dn_cnt[dqi]++] = dd;
            }
        }
        uint64_t t0 = prof_d ? (jko_gpu_flush_sync(e->gpu, NULL), jko_now_ns()) : 0;
        // Stage ALL gu/dn descriptor tables into UMA BEFORE a single GL2 invalidate so all qi launches run in parallel!
        ds41_moe_desc_t *gu_i8_dp[3] = {NULL}, *gu_dp[3] = {NULL};
        ds41_moe_desc_t *dn_i8_dp[3] = {NULL}, *dn_dp[3] = {NULL};
        uint32_t gu_off = tslot0;
        for (int qi = 0; qi < 3; qi++) {
            if (gu_i8_cnt[qi] == 0) continue;
            gu_i8_dp[qi] = gu_desc_base + gu_off;
            memcpy(gu_i8_dp[qi], gu_i8_tmp[qi], gu_i8_cnt[qi] * sizeof(ds41_moe_desc_t));
            gu_off += gu_i8_cnt[qi];
        }
        for (int qi = 0; qi < 3; qi++) {
            if (gu_cnt[qi] == 0) continue;
            gu_dp[qi] = gu_desc_base + gu_off;
            memcpy(gu_dp[qi], gu_tmp[qi], gu_cnt[qi] * sizeof(ds41_moe_desc_t));
            gu_off += gu_cnt[qi];
        }
        uint32_t dn_off = tslot0;
        for (int qi = 0; qi < 3; qi++) {
            if (dn_i8_cnt[qi] == 0) continue;
            dn_i8_dp[qi] = dn_desc_base + dn_off;
            memcpy(dn_i8_dp[qi], dn_i8_tmp[qi], dn_i8_cnt[qi] * sizeof(ds41_moe_desc_t));
            dn_off += dn_i8_cnt[qi];
        }
        for (int qi = 0; qi < 3; qi++) {
            if (dn_cnt[qi] == 0) continue;
            dn_dp[qi] = dn_desc_base + dn_off;
            memcpy(dn_dp[qi], dn_tmp[qi], dn_cnt[qi] * sizeof(ds41_moe_desc_t));
            dn_off += dn_cnt[qi];
        }
        jko_gpu_invalidate_gl2(e->gpu);
        bool fgu = any_bar;
        for (int qi = 0; qi < 3; qi++) {
            if (gu_i8_cnt[qi] == 0) continue;
            struct __attribute__((packed)) { uint64_t ds, xi, xs, l; uint32_t M, K, nm, Bt; float lim; } kgu = {
                (uint64_t)(uintptr_t)gu_i8_dp[qi], (uint64_t)(uintptr_t)e->p_norm_i8, (uint64_t)(uintptr_t)e->p_norm_sc,
                (uint64_t)(uintptr_t)e->d_luts, e->d_ff, D, nm_gu, B, clim_ex
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_moe_gu_w32_i8[qi], &kgu, sizeof(kgu), gu_i8_cnt[qi] * nm_gu * 128U, 128U, fgu);
            fgu = false;
        }
        for (int qi = 0; qi < 3; qi++) {
            if (gu_cnt[qi] == 0) continue;
            struct __attribute__((packed)) { uint64_t ds, xf, l; uint32_t M, K, nm; float lim; } kgu = {
                (uint64_t)(uintptr_t)gu_dp[qi], (uint64_t)(uintptr_t)e->p_norm_f16,
                (uint64_t)(uintptr_t)e->d_luts, e->d_ff, D, nm_gu, clim_ex
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_moe_gu_w32_f16[qi], &kgu, sizeof(kgu), gu_cnt[qi] * nm_gu * 128U, 128U, fgu);
            fgu = false;
        }
        if (prof_d) { jko_gpu_flush_sync(e->gpu, NULL); dt_gu += jko_now_ns() - t0; t0 = jko_now_ns(); }
        bool fdn = true;
        for (int qi = 0; qi < 3; qi++) {
            if (dn_i8_cnt[qi] == 0) continue;
            struct __attribute__((packed)) { uint64_t ds, yf, l; uint32_t M, K, nm; } kdn = {
                (uint64_t)(uintptr_t)dn_i8_dp[qi], (uint64_t)(uintptr_t)e->p_ffn_out,
                (uint64_t)(uintptr_t)e->d_luts, D, e->d_ff, nm_dn
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_moe_dn_w32_i8[qi], &kdn, sizeof(kdn), dn_i8_cnt[qi] * nm_dn * 128U, 128U, fdn);
            fdn = false;
        }
        for (int qi = 0; qi < 3; qi++) {
            if (dn_cnt[qi] == 0) continue;
            struct __attribute__((packed)) { uint64_t ds, yf, l; uint32_t M, K, nm; } kdn = {
                (uint64_t)(uintptr_t)dn_dp[qi], (uint64_t)(uintptr_t)e->p_ffn_out,
                (uint64_t)(uintptr_t)e->d_luts, D, e->d_ff, nm_dn
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_moe_dn_w32_f16[qi], &kdn, sizeof(kdn), dn_cnt[qi] * nm_dn * 128U, 128U, fdn);
            fdn = false;
        }
        if (prof_d) { jko_gpu_flush_sync(e->gpu, NULL); dt_dn += jko_now_ns() - t0; }
        *io_tile_cursor = tslot0 + gcnt;
        any_bar = true;
    }
    (void)wm_slot_st; (void)w16_gu_grid; (void)w16_dn_grid;
    if (prof_d && il == 2U) {
        fprintf(stderr, "      [L2-MoE n_exp=%u sb=%u h2=%u tiles=%u] sb=%.2f h2=%.2f gu=%.2f sw=%.2f dn=%.2f ms\n",
                n_exp, n_sb_tot, n_hit2, n_tiles, dt_sb*1e-6, dt_h2*1e-6, dt_gu*1e-6, dt_sw*1e-6, dt_dn*1e-6);
    }
    (void)wpr_pf;
    free(tiles);
}

typedef struct {
    const float *scores;
    int32_t     *topk_arr;
    uint32_t     b0, b1;
    uint32_t     max_nc, b_ncomp, b_hpend, c_ratio, idx_topk;
} pf_topk_job_t;

static void *pf_topk_worker(void *arg) {
    pf_topk_job_t *j = (pf_topk_job_t *)arg;
    const uint32_t K = j->idx_topk;
    const uint32_t nwords = (j->max_nc + 63U) / 64U;
    score_idx_t *heap = malloc((size_t)K * sizeof(score_idx_t));
    uint64_t *bits = calloc(nwords ? nwords : 1U, sizeof(uint64_t));
    for (uint32_t b = j->b0; b < j->b1; b++) {
        uint32_t ncb = j->b_ncomp + (j->b_hpend + b + 1U) / j->c_ratio;
        if (ncb <= K) continue;
        const float *srow = j->scores + (size_t)b * j->max_nc;
        // O(ncb * log K) min-heap maintains top-K highest scores!
        for (uint32_t c = 0; c < K; c++) { heap[c].score = srow[c]; heap[c].idx = (int32_t)c; }
        for (int i = (int)(K / 2U) - 1; i >= 0; i--) {
            uint32_t cur = (uint32_t)i;
            while (1) {
                uint32_t l = cur * 2U + 1U, r = l + 1U, sm = cur;
                if (l < K && heap[l].score < heap[sm].score) sm = l;
                if (r < K && heap[r].score < heap[sm].score) sm = r;
                if (sm == cur) break;
                score_idx_t tmp = heap[cur]; heap[cur] = heap[sm]; heap[sm] = tmp;
                cur = sm;
            }
        }
        for (uint32_t c = K; c < ncb; c++) {
            float sc = srow[c];
            if (sc > heap[0].score) {
                heap[0].score = sc; heap[0].idx = (int32_t)c;
                uint32_t cur = 0;
                while (1) {
                    uint32_t l = cur * 2U + 1U, r = l + 1U, sm = cur;
                    if (l < K && heap[l].score < heap[sm].score) sm = l;
                    if (r < K && heap[r].score < heap[sm].score) sm = r;
                    if (sm == cur) break;
                    score_idx_t tmp = heap[cur]; heap[cur] = heap[sm]; heap[sm] = tmp;
                    cur = sm;
                }
            }
        }
        // Wave 13D: O(ncb/64) branchless bitset scan replaces O(K log K) qsort (~10x faster!)
        int32_t *dst_tk = j->topk_arr + (size_t)b * K;
        uint32_t nw_b = (ncb + 63U) / 64U;
        for (uint32_t c = 0; c < K; c++) {
            uint32_t idx = (uint32_t)heap[c].idx;
            bits[idx >> 6] |= (1ULL << (idx & 63U));
        }
        uint32_t out_n = 0;
        for (uint32_t w = 0; w < nw_b; w++) {
            uint64_t m = bits[w];
            if (!m) continue;
            bits[w] = 0ULL;
            uint32_t base = w << 6;
            while (m) {
                dst_tk[out_n++] = (int32_t)(base + (uint32_t)__builtin_ctzll(m));
                m &= (m - 1ULL);
            }
        }
    }
    free(bits);
    free(heap);
    return NULL;
}

void ds41_run_topk_batch(const float *scores, int32_t *topk_arr, uint32_t B_n,
                         uint32_t max_nc_v, uint32_t b_ncomp_v, uint32_t b_hpend_v,
                         uint32_t c_ratio_v, uint32_t idx_topk_v) {
    uint32_t nt = (B_n >= 4U) ? 4U : ((B_n >= 2U) ? 2U : 1U);
    pthread_t thrs[4];
    pf_topk_job_t jobs[4];
    for (uint32_t ti = 0; ti < nt; ti++) {
        jobs[ti] = (pf_topk_job_t){
            .scores   = scores,
            .topk_arr = topk_arr,
            .b0       = (B_n * ti) / nt,
            .b1       = (B_n * (ti + 1U)) / nt,
            .max_nc   = max_nc_v,
            .b_ncomp  = b_ncomp_v,
            .b_hpend  = b_hpend_v,
            .c_ratio  = c_ratio_v,
            .idx_topk = idx_topk_v
        };
        if (ti + 1U < nt) pthread_create(&thrs[ti], NULL, pf_topk_worker, &jobs[ti]);
    }
    pf_topk_worker(&jobs[nt - 1U]);
    for (uint32_t ti = 0; ti + 1U < nt; ti++) pthread_join(thrs[ti], NULL);
}

// Helper: emit batched compressed KV for kv_src layers [2, 8, 14, 20] in 5 GPU launches (0 per-token loop!)
static void emit_comp_kv_batch_gpu(ds41_engine_t *e, ds41_layer_t *L, uint32_t il,
                                   uint32_t pos0, uint32_t B, int32_t ratio, bool barrier) {
    uint32_t has_pend = e->comp_has_pend[il] ? 1U : 0U;
    uint32_t n_emit   = (ratio == 1) ? B : ((has_pend + B) / 2U);
    if (e->kv_comp_len[il] + n_emit > e->max_ctx) {
        n_emit = (e->max_ctx > e->kv_comp_len[il]) ? (e->max_ctx - e->kv_comp_len[il]) : 0U;
    }
    if (n_emit > 0) {
        const float *kv_src_buf = e->p_comp_v;
        if (ratio > 1) {
            struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, o; uint32_t hp, dh; } kbl = {
                (uint64_t)(uintptr_t)e->comp_pend_kv[il], (uint64_t)(uintptr_t)e->comp_pend_sc[il],
                (uint64_t)(uintptr_t)e->p_comp_v, (uint64_t)(uintptr_t)e->p_comp_s,
                (uint64_t)(uintptr_t)e->p_comp_blend, has_pend, e->d_head
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_comp_blend_b, &kbl, sizeof(kbl), n_emit * 256U, 256U, barrier);
            kv_src_buf = e->p_comp_blend;
            barrier = true;
        }
        dispatch_rmsnorm_batch(e, kv_src_buf, L->attn_comp_norm.ptr, e->p_comp_blend, e->d_head, e->norm_eps, n_emit, barrier);
        dispatch_gemm_b16(e, &L->indexer_attn_k, e->p_comp_blend, e->p_comp_ik, e->idx_dim, e->d_head, n_emit, 1.0f, 0, true);
        dispatch_rmsnorm_batch(e, e->p_comp_ik, L->indexer_k_norm.ptr, e->p_comp_ik, e->idx_dim, e->norm_eps, n_emit, true);
        uint32_t emit_pos0 = (ratio == 1) ? pos0 : (has_pend ? e->comp_pend_pos[il] : pos0);
        uint32_t use_y = (e->yarn_factor > 1.0f) ? 1U : 0U;
        struct __attribute__((packed)) {
            uint64_t kv, ik, kc; uint32_t bl, ep0, rat; float fb; uint32_t uy; float yf, yl, yh, ym;
        } kap = {
            (uint64_t)(uintptr_t)e->p_comp_blend, (uint64_t)(uintptr_t)e->p_comp_ik,
            (uint64_t)(uintptr_t)e->kv_comp[il], e->kv_comp_len[il], emit_pos0, (uint32_t)ratio,
            e->comp_rope_freq_base, use_y, e->yarn_factor, e->yarn_low_c, e->yarn_high_c, e->yarn_mscale
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_comp_pack_rope, &kap, sizeof(kap), n_emit * 2U * 32U, 32U, true);
        e->kv_comp_len[il] += n_emit;
    }
    if (ratio > 1) {
        if (((has_pend + B) & 1U) != 0U) {
            dispatch_gpu_copy(e, e->comp_pend_kv[il], e->p_comp_v + (size_t)(B - 1U) * e->d_head, e->d_head * 4, true);
            dispatch_gpu_copy(e, e->comp_pend_sc[il], e->p_comp_s + (size_t)(B - 1U) * e->d_head, e->d_head * 4, false);
            e->comp_pend_pos[il] = pos0 + B - 1U;
            e->comp_has_pend[il] = true;
        } else {
            e->comp_has_pend[il] = false;
        }
    }
}

// Helper: submit one cold-expert NVMe wave (<= 64 MiB) into staging half `buf_idx` (0 or 1)!
static uint32_t submit_cold_wave_uring(ds41_engine_t *e, ds41_layer_t *L,
                                       const pf_cold_sort_t *cold, uint32_t n_cold, uint32_t *io_cursor,
                                       uint32_t buf_idx, uint32_t *out_eids,
                                       const void **out_gp, const void **out_up, const void **out_dp,
                                       bool shard_touched[DS41_MAX_SHARDS]) {
    braid_io_req_t shard_reqs[DS41_MAX_SHARDS][512];
    uint32_t shard_nreq[DS41_MAX_SHARDS] = {0};
    uint8_t *base = e->nvme_stage + (size_t)buf_idx * e->nvme_stage_cap;
    size_t stage_cur = 0;
    uint32_t w_cnt = 0;
    while (*io_cursor < n_cold) {
        uint32_t eid = cold[*io_cursor].eid;
        ds41_expert_loc_t *el = &L->experts[eid];
        uint64_t g_a = el->gate_off & ~4095ULL, g_end = jkob_align_up(el->gate_off + el->gate_sz, 4096);
        uint64_t u_a = el->up_off   & ~4095ULL, u_end = jkob_align_up(el->up_off   + el->up_sz,   4096);
        uint64_t d_a = el->down_off & ~4095ULL, d_end = jkob_align_up(el->down_off + el->down_sz, 4096);
        size_t g_len = (size_t)(g_end - g_a), u_len = (size_t)(u_end - u_a), d_len = (size_t)(d_end - d_a);
        if (w_cnt > 0 && (stage_cur + g_len + u_len + d_len > e->nvme_stage_cap ||
            shard_nreq[el->gate_shard] + 3 > 500 || shard_nreq[el->up_shard] + 3 > 500 || shard_nreq[el->down_shard] + 3 > 500)) break;
        braid_io_req_t rg = { g_a, (uint32_t)g_len, e->nvme_stage_reg[el->gate_shard] ? 0U : UINT32_MAX, base + stage_cur, 0 };
        braid_io_req_t ru = { u_a, (uint32_t)u_len, e->nvme_stage_reg[el->up_shard]   ? 0U : UINT32_MAX, base + stage_cur + g_len, 1 };
        braid_io_req_t rd = { d_a, (uint32_t)d_len, e->nvme_stage_reg[el->down_shard] ? 0U : UINT32_MAX, base + stage_cur + g_len + u_len, 2 };
        out_eids[w_cnt] = eid;
        out_gp[w_cnt]   = base + stage_cur + (el->gate_off - g_a);
        out_up[w_cnt]   = base + stage_cur + g_len + (el->up_off - u_a);
        out_dp[w_cnt]   = base + stage_cur + g_len + u_len + (el->down_off - d_a);
        stage_cur += g_len + u_len + d_len;
        w_cnt++;
        (*io_cursor)++;
        if (e->shards[el->gate_shard].uring) { shard_reqs[el->gate_shard][shard_nreq[el->gate_shard]++] = rg; shard_touched[el->gate_shard] = true; }
        if (e->shards[el->up_shard].uring)   { shard_reqs[el->up_shard][shard_nreq[el->up_shard]++]     = ru; shard_touched[el->up_shard]   = true; }
        if (e->shards[el->down_shard].uring) { shard_reqs[el->down_shard][shard_nreq[el->down_shard]++] = rd; shard_touched[el->down_shard] = true; }
    }
    for (uint32_t si = 0; si < e->n_shards; si++) {
        if (shard_nreq[si] > 0) braid_uring_submit_batch(e->shards[si].uring, shard_reqs[si], shard_nreq[si], e->use_odirect);
    }
    return w_cnt;
}

static void enqueue_pf_attn_post_rtr(ds41_engine_t *e, const ds41_layer_t *L, const float *ob_ptr,
                                     uint32_t tok_off, uint32_t cnt, bool first_bar) {
    const size_t D  = e->n_embd;
    const size_t D4 = 4ULL * D;
    float    *ns = e->p_norm     + (size_t)tok_off * D;
    float    *rs = e->p_router   + (size_t)tok_off * e->n_experts;
    uint16_t *nf = e->p_norm_f16 + (size_t)tok_off * D;
    dispatch_hc_post_batch(e, ob_ptr, e->p_inpL + (size_t)tok_off * D4,
                           e->p_hc_attn_post + (size_t)tok_off * 4U,
                           e->p_hc_attn_comb + (size_t)tok_off * 16U,
                           e->p_inpL_next + (size_t)tok_off * D4, (uint32_t)D, cnt, first_bar);
    dispatch_hc_pre_rmsnorm(e, e->p_inpL_next + (size_t)tok_off * D4,
                            e->p_hc_attn_pre + (size_t)tok_off * 4U,
                            L->ffn_norm.ptr, ns, (uint32_t)D, e->norm_eps, 1U, cnt, true);
    dispatch_gemm_b16(e, &L->ffn_gate_inp, ns, rs, e->n_experts, (uint32_t)D, cnt, 1.0f, 0, true);
    dispatch_f32_to_f16(e, ns, nf, cnt * (uint32_t)D, false);
}

// Wave 8/12 Layer-Major Chunked Prefill + CED-140 Encoder-Only Mode + Wave 12B Copy-Spec PLU Verify (B<=24)!
static int ds41_prefill_chunk(ds41_engine_t *e, const int32_t *tokens, uint32_t pos0, uint32_t B,
                              int32_t *out_last_next, int32_t *out_all_next,
                              bool capture_dspark_feat, bool save_copy_rb,
                              bool encoder_only, uint32_t dec_swa_start) {
    if (!e || B == 0 || B > DS41_PREFILL_MAX || pos0 + B > e->max_ctx) return -1;
    if (out_all_next && B > DS41_COPY_MAX) return -1;
    ds41_ensure_prefill_bufs(e);
    const size_t D  = e->n_embd;
    const size_t D4 = 4ULL * D;
    const char *pf_env = getenv("DS41_PROF_PF");
    const int  prof_lvl = pf_env ? atoi(pf_env) : 0;
    const bool prof_pf  = (pf_env != NULL);
    uint64_t t_eng_pre = 0, t_eng_sync = 0, t_attn = 0, t_idx_cpu = 0, t_moe_res = 0, t_moe_cold = 0;

    if (save_copy_rb && B > 1U && B <= DS41_COPY_MAX) {
        for (uint32_t il = 0; il < e->n_layers; il++) {
            for (uint32_t b = 1U; b < B; b++) {
                uint32_t slot = (pos0 + b) % DS41_SWA;
                memcpy(e->rb_kv_raw[il] + (size_t)b * e->d_head,
                       e->kv_raw[il] + (size_t)slot * e->d_head, e->d_head * sizeof(float));
            }
        }
    }

    for (uint32_t b = 0; b < B; b++) e->tok_hist[pos0 + b] = tokens[b];
    uint64_t tp0 = jko_now_ns();
    prefetch_engram_chunk_async(e, pos0, B);
    t_eng_pre += jko_now_ns() - tp0;

    const size_t emb_row_b = (D / 256) * 176;
    for (uint32_t b = 0; b < B; b++) {
        uint32_t tid = (tokens[b] >= 0 && (uint32_t)tokens[b] < e->n_vocab) ? (uint32_t)tokens[b] : 0;
        dequant_q5k_row((const uint8_t *)e->tok_embd.ptr + (size_t)tid * emb_row_b, e->s_cur, D);
        float *dst4 = e->p_inpL + (size_t)b * D4;
        for (int s = 0; s < 4; s++) memcpy(dst4 + (size_t)s * D, e->s_cur, D * 4);
    }
    jko_gpu_invalidate_gl2(e->gpu);

    bool has_pre_prev = false;
    bool ffn_ar_pend  = false;
    uint32_t ffn_ar_B0 = 0U;
    uint32_t comp_base_len[DS41_MAX_LAYERS] = {0};
    uint32_t comp_base_pend[DS41_MAX_LAYERS] = {0};
    const size_t n_cols_eng = DS41_ENGRAM_HEADS;
    const size_t eng_row_b  = (e->ple_head_dim / 32) * 18;
    const size_t eng_tok_st = (size_t)e->n_engram_layers * n_cols_eng * eng_row_b;

    // Layer 20 is the sole KV source for all decoder layers 20..39 in CED!
    uint32_t n_run_layers = encoder_only ? (e->n_layers > 20U ? 21U : e->n_layers) : e->n_layers;

    for (uint32_t il = 0; il < n_run_layers; il++) {
        ds41_layer_t *L = &e->layers[il];

        // CED-140 Encoder-Only Shortcut at Layer 20: ONLY project & store kv_comp[20] (exact!), skip L20..39 attn & MoE!
        if (encoder_only && il == 20U) {
            if (e->compress_ratios[il] > 0 && e->kv_src[il] == (int32_t)il && L->attn_comp_wkv.ptr) {
                for (uint32_t s_off = 0; s_off < B; s_off += DS41_PF_DENSE_MAX) {
                    uint32_t B_sub = (B - s_off < DS41_PF_DENSE_MAX) ? (B - s_off) : DS41_PF_DENSE_MAX;
                    dispatch_hc_pre_rmsnorm(e, e->p_inpL + (size_t)s_off * D4, e->p_hc_pre_prev + (size_t)s_off * 4U,
                                            L->attn_norm.ptr, e->p_norm + (size_t)s_off * D,
                                            (uint32_t)D, e->norm_eps, has_pre_prev ? 1U : 0U, B_sub, true);
                    dispatch_gemm_b16(e, &L->attn_comp_wkv, e->p_norm + (size_t)s_off * D, e->p_comp_v,
                                      e->d_head, (uint32_t)D, B_sub, 1.0f, 0, true);
                    emit_comp_kv_batch_gpu(e, L, il, pos0 + s_off, B_sub, e->compress_ratios[il], true);
                }
            }
            break;
        }

        // 1. Batched GPU Engram injection (L1, L14) — B_dense=512 sub-sliced!
        if (e->has_engram && L->engram_kv.ptr && L->engram_gate.ptr) {
            int eidx = -1;
            for (uint32_t k = 0; k < e->n_engram_layers; k++) if (e->engram_layers[k] == (int32_t)il) eidx = (int)k;
            if (eidx >= 0) {
                uint64_t te0 = jko_now_ns();
                ds41_engram_sync(e, (uint32_t)eidx);
                t_eng_sync += jko_now_ns() - te0;
                for (uint32_t s_off = 0; s_off < B; s_off += DS41_PF_DENSE_MAX) {
                    uint32_t B_sub = (B - s_off < DS41_PF_DENSE_MAX) ? (B - s_off) : DS41_PF_DENSE_MAX;
                    uint64_t te1 = jko_now_ns();
                    for (uint32_t b = 0; b < B_sub; b++) {
                        const uint8_t *ebase = e->p_engram_raw + (size_t)(s_off + b) * eng_tok_st + (size_t)eidx * n_cols_eng * eng_row_b;
                        float *erow = e->p_engram_rows + (size_t)b * DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM;
                        for (uint32_t c = 0; c < DS41_ENGRAM_HEADS; c++) {
                            dequant_iq4nl_row(ebase + (size_t)c * eng_row_b, erow + (size_t)c * DS41_ENGRAM_DIM, DS41_ENGRAM_DIM);
                        }
                    }
                    t_eng_sync += jko_now_ns() - te1;
                    jko_gpu_invalidate_gl2(e->gpu);
                    dispatch_gemm_b16(e, &L->engram_kv, e->p_engram_rows, e->p_engram_kv,
                                      5U * (uint32_t)D, DS41_ENGRAM_HEADS * DS41_ENGRAM_DIM, B_sub, 1.0f, 0, true);
                    struct __attribute__((packed)) { uint64_t inp, ekv, eg; uint32_t D; float eps; } kea = {
                        (uint64_t)(uintptr_t)(e->p_inpL + (size_t)s_off * D4), (uint64_t)(uintptr_t)e->p_engram_kv,
                        (uint64_t)(uintptr_t)L->engram_gate.ptr, (uint32_t)D, e->norm_eps
                    };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_engram_apply, &kea, sizeof(kea), B_sub * 4U * 32U, 32U, true);
                    if (s_off + B_sub < B) jko_gpu_flush_sync(e->gpu, NULL);
                }
            }
        }

        // 2. Capture DSpark target features on layers [37,38,39] (only when non-encoder-only & needed!)
        if (capture_dspark_feat && e->dspark) {
            for (int ti = 0; ti < 3; ti++) {
                if ((int32_t)il == e->dspark->target_layers[ti]) {
                    for (uint32_t b = 0; b < B; b++) {
                        float *fdst = e->p_feat15360 + (size_t)b * 3ULL * D + (size_t)ti * D;
                        dispatch_hc_pre(e, e->p_inpL + (size_t)b * D4, e->s_const_quarter, fdst, 1U, b == 0);
                    }
                }
            }
        }

        const bool prof_l2 = (prof_lvl >= 2 && il == 2U);
        uint64_t ta0 = jko_now_ns(), tl_a = 0, tl_qkv = 0, tl_mla = 0, tl_wo = 0, tl_rtr = 0;
        int32_t ratio = e->compress_ratios[il];
        bool is_comp_layer = (ratio > 0);
        float fbase = is_comp_layer ? e->comp_rope_freq_base : e->rope_freq_base;
        int32_t ksrc = e->kv_src[il];
        int32_t tsrc = e->topk_src[il];
        uint32_t grp_in = (e->n_head / e->o_groups) * e->d_head;
        uint32_t oa_dim = e->local_o_groups * e->o_lora;

        // Record chunk-start compressed KV state once BEFORE sub-chunk 0 emits!
        if (is_comp_layer && ksrc == (int32_t)il && L->attn_comp_wkv.ptr) {
            comp_base_len[il]  = e->kv_comp_len[il];
            comp_base_pend[il] = e->comp_has_pend[il] ? 1U : 0U;
        }

        // 3-7. Wave 13C B_dense=512 MALL-Hot Sub-Sliced Causal Attention + Double-Buffered p_ob Cross-Subslice AllReduce Pipeline!
        bool ob_ar_pend = false;
        uint32_t ob_pend_off = 0U, ob_pend_B = 0U, ob_cur_buf = 0U;
        float *ob_bufs[2] = { e->p_ob, e->p_ob_alt };
        for (uint32_t s_off = 0; s_off < B; s_off += DS41_PF_DENSE_MAX) {
            uint32_t B_sub   = (B - s_off < DS41_PF_DENSE_MAX) ? (B - s_off) : DS41_PF_DENSE_MAX;
            uint32_t pos_sub = pos0 + s_off;
            // When ffn_ar_pend is true (s_off == 0 only!), previous layer's [0..B0) finished into p_inpL_next & p_hc_ffn_pre!
            float *inp_src     = (ffn_ar_pend && s_off == 0U) ? e->p_inpL_next : e->p_inpL;
            float *hc_prev_src = (ffn_ar_pend && s_off == 0U) ? e->p_hc_ffn_pre : e->p_hc_pre_prev;
            float *norm_sub    = e->p_norm + (size_t)s_off * D;

            uint64_t ts_a0 = prof_l2 ? jko_now_ns() : 0;
            dispatch_hc_mix_batch(e, inp_src + (size_t)s_off * D4, L->hc_attn_fn.ptr, e->p_hc_mixes,
                                  4U * (uint32_t)D, B_sub, e->norm_eps, true);
            dispatch_hc_pre_rmsnorm(e, inp_src + (size_t)s_off * D4, hc_prev_src + (size_t)s_off * 4U,
                                    L->attn_norm.ptr, norm_sub, (uint32_t)D, e->norm_eps, has_pre_prev ? 1U : 0U, B_sub, false);
            dispatch_hc_sk_batch(e, e->p_hc_mixes, L->hc_attn_scale.ptr, L->hc_attn_base.ptr,
                                 e->p_hc_attn_pre + (size_t)s_off * 4U,
                                 e->p_hc_attn_post + (size_t)s_off * 4U,
                                 e->p_hc_attn_comb + (size_t)s_off * 16U,
                                 e->hc_eps, e->hc_sinkhorn, B_sub, true);
            if (prof_l2) { jko_gpu_flush_sync(e->gpu, NULL); tl_a += jko_now_ns() - ts_a0; }
            uint64_t tq0 = prof_l2 ? jko_now_ns() : 0;

            dispatch_gemm_b16(e, &L->wq_a, norm_sub, e->p_qr, e->q_lora, (uint32_t)D, B_sub, 1.0f, 0, false);
            dispatch_gemm_b16(e, &L->wkv,  norm_sub, e->p_kv, e->d_head, (uint32_t)D, B_sub, 1.0f, 0, false);
            if (is_comp_layer && ksrc == (int32_t)il && L->attn_comp_wkv.ptr) {
                dispatch_gemm_b16(e, &L->attn_comp_wkv, norm_sub, e->p_comp_v, e->d_head, (uint32_t)D, B_sub, 1.0f, 0, false);
                if (ratio > 1 && L->attn_comp_wgate.ptr) {
                    dispatch_gemm_b16(e, &L->attn_comp_wgate, norm_sub, e->p_comp_s, e->d_head, (uint32_t)D, B_sub, 1.0f, 0, false);
                }
            }
            dispatch_rmsnorm_batch(e, e->p_qr, L->attn_q_a_norm.ptr, e->p_qr, e->q_lora, e->norm_eps, B_sub, true);
            dispatch_gemm_b16(e, &L->wq_b, e->p_qr, e->p_q, e->local_n_head * e->d_head, e->q_lora, B_sub, 1.0f, 0, true);
            dispatch_rope_batch_gpu(e, e->p_q, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos_sub, B_sub, 0U, fbase, is_comp_layer, false, true);
            if (prof_l2) { jko_gpu_flush_sync(e->gpu, NULL); tl_qkv += jko_now_ns() - tq0; }

            // 5a. Linearize valid prior SWA-128 ring slots + append B_sub new KV rows
            uint32_t swa_start = (il >= 20U) ? dec_swa_start : 0U;
            uint32_t avail_prev = (pos_sub > swa_start) ? (pos_sub - swa_start) : 0U;
            uint32_t n_prev = (avail_prev >= DS41_SWA) ? DS41_SWA : avail_prev;
            if (n_prev == DS41_SWA) {
                struct __attribute__((packed)) { uint64_t ring, lin; uint32_t p0; } ksl = {
                    (uint64_t)(uintptr_t)e->kv_raw[il], (uint64_t)(uintptr_t)e->s_swa_lin, pos_sub
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_swa_lin, &ksl, sizeof(ksl), DS41_SWA * 256U, 256U, false);
            } else if (n_prev > 0) {
                uint32_t s0 = swa_start % DS41_SWA;
                uint32_t n1 = (DS41_SWA - s0 < n_prev) ? (DS41_SWA - s0) : n_prev;
                dispatch_gpu_copy(e, e->s_swa_lin, e->kv_raw[il] + (size_t)s0 * e->d_head, (size_t)n1 * e->d_head * 4, false);
                if (n_prev > n1) {
                    dispatch_gpu_copy(e, e->s_swa_lin + (size_t)n1 * e->d_head, e->kv_raw[il], (size_t)(n_prev - n1) * e->d_head * 4, false);
                }
            }
            float *new_kv = e->s_swa_lin + (size_t)n_prev * e->d_head;
            dispatch_rmsnorm_batch(e, e->p_kv, L->attn_kv_norm.ptr, new_kv, e->d_head, e->norm_eps, B_sub, false);
            dispatch_rope_batch_gpu(e, new_kv, 1U, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos_sub, B_sub, 0U, fbase, is_comp_layer, false, true);

            // 5b. Batched compressed KV emission on kv_src layers [2, 8, 14, 20]
            if (is_comp_layer && ksrc == (int32_t)il && L->attn_comp_wkv.ptr) {
                if (save_copy_rb && B <= DS41_COPY_MAX && s_off == 0U) {
                    e->rb_pf_base_len[il]  = comp_base_len[il];
                    e->rb_pf_base_pend[il] = (uint8_t)comp_base_pend[il];
                    if (ratio > 1 && e->rb_pf_comp_v[il] && e->rb_pf_comp_s[il]) {
                        dispatch_gpu_copy(e, e->rb_pf_comp_v[il], e->p_comp_v, (size_t)B_sub * e->d_head * 4, false);
                        dispatch_gpu_copy(e, e->rb_pf_comp_s[il], e->p_comp_s, (size_t)B_sub * e->d_head * 4, false);
                    }
                }
                emit_comp_kv_batch_gpu(e, L, il, pos_sub, B_sub, ratio, false);
            }

            // 5c. Batched Lightning Indexer (with exact causal sub-chunk compressed-KV offset!)
            uint32_t use_comp = (is_comp_layer && ksrc >= 0 && tsrc >= 0 && e->kv_comp[ksrc] != NULL) ? 1U : 0U;
            uint32_t c_ratio  = use_comp ? (uint32_t)e->compress_ratios[ksrc] : 1U;
            uint32_t tot_prev = use_comp ? (comp_base_len[ksrc] * c_ratio + comp_base_pend[ksrc] + s_off) : 0U;
            uint32_t b_ncomp  = use_comp ? (tot_prev / c_ratio) : 0U;
            uint32_t b_hpend  = use_comp ? (tot_prev % c_ratio) : 0U;
            uint32_t max_nc   = use_comp ? (b_ncomp + (b_hpend + B_sub) / c_ratio) : 0U;
            int32_t *topk_sub = e->p_topk_arr + (size_t)s_off * e->idx_topk;
            if (use_comp && tsrc == (int32_t)il && max_nc > e->idx_topk) {
                size_t need_sc = (size_t)B_sub * max_nc;
                if (need_sc > e->p_idx_scores_cap) {
                    if (e->p_idx_scores) jko_gpu_free(e->gpu, e->p_idx_scores);
                    e->p_idx_scores_cap = need_sc + 65536ULL;
                    e->p_idx_scores = jko_gpu_alloc_uma(e->gpu, e->p_idx_scores_cap * sizeof(float));
                }
                dispatch_gemm_b16(e, &L->indexer_attn_q_b, e->p_qr, e->p_iq, e->idx_heads * e->idx_dim, e->q_lora, B_sub, 1.0f, 0, true);
                float iw_sc = 1.0f / sqrtf((float)(e->idx_heads * e->idx_dim));
                dispatch_gemm_b16(e, &L->indexer_proj, norm_sub, e->p_iw, e->idx_heads, (uint32_t)D, B_sub, iw_sc, 0, false);
                dispatch_rope_batch_gpu(e, e->p_iq, e->idx_heads, e->idx_dim, e->idx_dim - e->d_rope, e->d_rope,
                                        pos_sub, B_sub, 0U, fbase, true, false, true);
                struct __attribute__((packed)) { uint64_t iq, kc, iw, sc; uint32_t mn, bnc, hp, rat; } kaib = {
                    (uint64_t)(uintptr_t)e->p_iq, (uint64_t)(uintptr_t)e->kv_comp[ksrc],
                    (uint64_t)(uintptr_t)e->p_iw, (uint64_t)(uintptr_t)e->p_idx_scores,
                    max_nc, b_ncomp, b_hpend, c_ratio
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_indexer_batch, &kaib, sizeof(kaib), B_sub * max_nc * 32U, 32U, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                uint64_t tic0 = jko_now_ns();
                uint32_t nt = (B_sub >= 128U) ? 16U : ((B_sub >= 32U) ? 8U : ((B_sub >= 16U) ? 4U : 1U));
                pthread_t thrs[16];
                pf_topk_job_t jobs[16];
                for (uint32_t ti = 0; ti < nt; ti++) {
                    jobs[ti] = (pf_topk_job_t){
                        .scores   = e->p_idx_scores,
                        .topk_arr = topk_sub,
                        .b0       = (B_sub * ti) / nt,
                        .b1       = (B_sub * (ti + 1U)) / nt,
                        .max_nc   = max_nc,
                        .b_ncomp  = b_ncomp,
                        .b_hpend  = b_hpend,
                        .c_ratio  = c_ratio,
                        .idx_topk = e->idx_topk
                    };
                    if (ti + 1U < nt) pthread_create(&thrs[ti], NULL, pf_topk_worker, &jobs[ti]);
                }
                pf_topk_worker(&jobs[nt - 1U]);
                for (uint32_t ti = 0; ti + 1U < nt; ti++) pthread_join(thrs[ti], NULL);
                t_idx_cpu += jko_now_ns() - tic0;
                if (s_off + B_sub == B) {
                    memcpy(e->s_topk[il], topk_sub + (size_t)(B_sub - 1U) * e->idx_topk, e->idx_topk * sizeof(int32_t));
                    e->s_topk_cnt[il] = e->idx_topk;
                }
            } else if (use_comp && tsrc == (int32_t)il && max_nc > 0 && s_off + B_sub == B) {
                for (uint32_t c = 0; c < max_nc; c++) e->s_topk[il][c] = (int32_t)c;
                e->s_topk_cnt[il] = max_nc;
                jko_gpu_invalidate_gl2(e->gpu);
            }

            // 5d. ONE SINGLE LAUNCH Causal MLA across B_sub tokens x local_n_head heads!
            struct __attribute__((packed)) {
                uint64_t q, sw, kc, tk, sk, o;
                uint32_t lh, np, uc, bnc, hp, rat, tkk; float kqs;
            } kamp = {
                (uint64_t)(uintptr_t)e->p_q,
                (uint64_t)(uintptr_t)e->s_swa_lin,
                (uint64_t)(uintptr_t)(use_comp ? e->kv_comp[ksrc] : e->s_swa_lin),
                (uint64_t)(uintptr_t)topk_sub,
                (uint64_t)(uintptr_t)L->attn_sinks.ptr,
                (uint64_t)(uintptr_t)e->p_attn_out,
                e->local_n_head, n_prev, use_comp, b_ncomp, b_hpend, c_ratio, e->idx_topk,
                1.0f / sqrtf((float)e->d_head)
            };
            uint64_t tmla0 = prof_l2 ? jko_now_ns() : 0;
            if (B_sub >= 16U && (e->local_n_head & 15U) == 0U) {
                jko_gpu_enqueue_ex(e->gpu, &e->k_mla_prefill_wmma, &kamp, sizeof(kamp),
                                   B_sub * (e->local_n_head / 16U) * 128U, 128U, true);
            } else {
                jko_gpu_enqueue_ex(e->gpu, &e->k_mla_prefill, &kamp, sizeof(kamp), B_sub * e->local_n_head * 32U, 32U, true);
            }

            // Save trailing min(128, B_sub) new KV rows back into kv_raw[il] ring (overlapped with inv-RoPE!)
            uint32_t n_save = (B_sub < DS41_SWA) ? B_sub : DS41_SWA;
            uint32_t p_save = pos_sub + B_sub - n_save;
            const float *save_src = new_kv + (size_t)(B_sub - n_save) * e->d_head;
            uint32_t slot0 = p_save % DS41_SWA;
            uint32_t n1 = (DS41_SWA - slot0 < n_save) ? (DS41_SWA - slot0) : n_save;
            dispatch_gpu_copy(e, e->kv_raw[il] + (size_t)slot0 * e->d_head, save_src, (size_t)n1 * e->d_head * 4, false);
            if (n_save > n1) {
                dispatch_gpu_copy(e, e->kv_raw[il], save_src + (size_t)n1 * e->d_head, (size_t)(n_save - n1) * e->d_head * 4, false);
            }
            dispatch_rope_batch_gpu(e, e->p_attn_out, e->local_n_head, e->d_head, e->d_head - e->d_rope, e->d_rope,
                                    pos_sub, B_sub, 0U, fbase, is_comp_layer, true, true);
            if (prof_l2) { jko_gpu_flush_sync(e->gpu, NULL); tl_mla += jko_now_ns() - tmla0; }
            uint64_t two0 = prof_l2 ? jko_now_ns() : 0;

            // 6. Grouped wo_a (Wave 12C INT8 WMMA32 when B_sub>32 & Q5_K!) -> wo_b!
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kwoa = {
                (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->p_attn_out, (uint64_t)(uintptr_t)e->p_oa,
                e->local_o_groups, e->o_lora, grp_in, B_sub, 1.0f
            };
            if (L->wo_a.ggml_type == GGML_T_JKO_D4) {
                if (B_sub <= 16U) {
                    jko_gpu_enqueue_ex(e->gpu, &e->k_d4_grp_wmma16, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 63U) / 64U) * 128U, 128U, true);
                } else {
                    uint32_t nbt64 = (B_sub + 63U) / 64U;
                    dispatch_f32_to_f16(e, e->p_attn_out, e->p_x_f16, B_sub * e->local_n_head * e->d_head, true);
                    kwoa.x = (uint64_t)(uintptr_t)e->p_x_f16;
                    jko_gpu_enqueue_ex(e->gpu, &e->k_d4_grp_wmma64_f16, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 63U) / 64U) * nbt64 * 128U, 128U, true);
                }
            } else if (B_sub <= 16U) {
                jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_grp_wmma16, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 63U) / 64U) * 128U, 128U, true);
            } else if (B_sub <= 32U) {
                uint32_t nbt = (B_sub + 31U) / 32U;
                jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_grp_wmma32_t, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 63U) / 64U) * nbt * 128U, 128U, true);
            } else if (e->pf_dense_i8 && (grp_in & 255U) == 0U) {
                uint32_t nbt32 = (B_sub + 31U) / 32U;
                dispatch_quant_q8_256(e, e->p_attn_out, e->p_x_i8, e->p_x_sc, e->p_x_sum_f16, B_sub, e->local_n_head * e->d_head, 1U, true);
                struct __attribute__((packed)) { uint64_t W, xi, xs, xm, y; uint32_t G, Mg, Kg, B; float sc; } kwoa_i8 = {
                    (uint64_t)(uintptr_t)L->wo_a.ptr, (uint64_t)(uintptr_t)e->p_x_i8,
                    (uint64_t)(uintptr_t)e->p_x_sc, (uint64_t)(uintptr_t)e->p_x_sum_f16,
                    (uint64_t)(uintptr_t)e->p_oa, e->local_o_groups, e->o_lora, grp_in, B_sub, 1.0f
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_grp_wmma32_i8, &kwoa_i8, sizeof(kwoa_i8),
                                   ((e->local_o_groups * e->o_lora + 63U) / 64U) * nbt32 * 128U, 128U, true);
            } else {
                uint32_t nbt64 = (B_sub + 63U) / 64U;
                dispatch_f32_to_f16(e, e->p_attn_out, e->p_x_f16, B_sub * e->local_n_head * e->d_head, true);
                kwoa.x = (uint64_t)(uintptr_t)e->p_x_f16;
                jko_gpu_enqueue_ex(e->gpu, &e->k_q5k_grp_wmma64_f16, &kwoa, sizeof(kwoa), ((e->local_o_groups * e->o_lora + 63U) / 64U) * nbt64 * 128U, 128U, true);
            }

            // Wave 13C: Cross-Subslice Double-Buffered p_ob[0..1] Attention AllReduce Pipelining!
            bool has_next_sub = (s_off + B_sub < B);
            if (e->tp && has_next_sub) {
                float *cur_ob = ob_bufs[ob_cur_buf];
                dispatch_gemm_b16(e, &L->wo_b, e->p_oa, cur_ob, (uint32_t)D, oa_dim, B_sub, 1.0f, 0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_wo += jko_now_ns() - two0;
                uint64_t trtr0 = prof_l2 ? jko_now_ns() : 0;
                if (ffn_ar_pend && s_off == 0U) {
                    braid_tp_allreduce_wait(e->tp);
                    braid_tp_allreduce_sum_async(e->tp, cur_ob, (size_t)B_sub * D);
                    dispatch_hc_post_batch(e, e->p_ffn_out + (size_t)ffn_ar_B0 * D, e->p_inpL + (size_t)ffn_ar_B0 * D4,
                                           e->p_hc_ffn_post + (size_t)ffn_ar_B0 * 4U, e->p_hc_ffn_comb + (size_t)ffn_ar_B0 * 16U,
                                           e->p_inpL_next + (size_t)ffn_ar_B0 * D4, (uint32_t)D, B - ffn_ar_B0, true);
                    float *swp = e->p_inpL; e->p_inpL = e->p_inpL_next; e->p_inpL_next = swp;
                    swp = e->p_hc_pre_prev; e->p_hc_pre_prev = e->p_hc_ffn_pre; e->p_hc_ffn_pre = swp;
                    ffn_ar_pend = false;
                } else if (ob_ar_pend) {
                    braid_tp_allreduce_wait(e->tp);
                    braid_tp_allreduce_sum_async(e->tp, cur_ob, (size_t)B_sub * D);
                    enqueue_pf_attn_post_rtr(e, L, ob_bufs[1U - ob_cur_buf], ob_pend_off, ob_pend_B, true);
                } else {
                    braid_tp_allreduce_sum_async(e->tp, cur_ob, (size_t)B_sub * D);
                }
                ob_ar_pend  = true;
                ob_pend_off = s_off;
                ob_pend_B   = B_sub;
                ob_cur_buf ^= 1U;
                if (prof_l2) tl_rtr += jko_now_ns() - trtr0;
            } else if (e->tp && ob_ar_pend) {
                float *cur_ob  = ob_bufs[ob_cur_buf];
                float *prev_ob = ob_bufs[1U - ob_cur_buf];
                // Strict buffer-disjoint ping-pong: GPU writes cur_ob alone, then CPU reduces cur_ob while GPU consumes prev_ob!
                dispatch_gemm_b16(e, &L->wo_b, e->p_oa, cur_ob, (uint32_t)D, oa_dim, B_sub, 1.0f, 0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_wo += jko_now_ns() - two0;
                uint64_t trtr0 = prof_l2 ? jko_now_ns() : 0;
                braid_tp_allreduce_wait(e->tp);
                braid_tp_allreduce_sum_async(e->tp, cur_ob, (size_t)B_sub * D);
                enqueue_pf_attn_post_rtr(e, L, prev_ob, ob_pend_off, ob_pend_B, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_wait(e->tp);
                enqueue_pf_attn_post_rtr(e, L, cur_ob, s_off, B_sub, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_rtr += jko_now_ns() - trtr0;
                ob_ar_pend = false;
            } else if (ffn_ar_pend && s_off == 0U) {
                uint32_t B0 = (B_sub / 2U) & ~63U;
                if (B0 == 0U) B0 = B_sub / 2U;
                uint32_t B1 = B_sub - B0;
                dispatch_gemm_b16(e, &L->wo_b, e->p_oa, e->p_ob, (uint32_t)D, oa_dim, B0, 1.0f, 0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_wait(e->tp);
                dispatch_hc_post_batch(e, e->p_ffn_out + (size_t)ffn_ar_B0 * D, e->p_inpL + (size_t)ffn_ar_B0 * D4,
                                       e->p_hc_ffn_post + (size_t)ffn_ar_B0 * 4U, e->p_hc_ffn_comb + (size_t)ffn_ar_B0 * 16U,
                                       e->p_inpL_next + (size_t)ffn_ar_B0 * D4, (uint32_t)D, B - ffn_ar_B0, true);
                float *swp = e->p_inpL; e->p_inpL = e->p_inpL_next; e->p_inpL_next = swp;
                swp = e->p_hc_pre_prev; e->p_hc_pre_prev = e->p_hc_ffn_pre; e->p_hc_ffn_pre = swp;
                ffn_ar_pend = false;
                braid_tp_allreduce_sum_async(e->tp, e->p_ob, (size_t)B0 * D);
                dispatch_gemm_b16(e, &L->wo_b, e->p_oa + (size_t)B0 * oa_dim, e->p_ob + (size_t)B0 * D,
                                  (uint32_t)D, oa_dim, B1, 1.0f, 0, false);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_wo += jko_now_ns() - two0;
                uint64_t trtr0 = prof_l2 ? jko_now_ns() : 0;
                braid_tp_allreduce_wait(e->tp);
                braid_tp_allreduce_sum_async(e->tp, e->p_ob + (size_t)B0 * D, (size_t)B1 * D);
                enqueue_pf_attn_post_rtr(e, L, e->p_ob, 0U, B0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_wait(e->tp);
                enqueue_pf_attn_post_rtr(e, L, e->p_ob + (size_t)B0 * D, B0, B1, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_rtr += jko_now_ns() - trtr0;
            } else if (e->tp && B_sub >= 128U) {
                uint32_t B0 = (B_sub / 2U) & ~63U;
                if (B0 == 0U) B0 = B_sub / 2U;
                uint32_t B1 = B_sub - B0;
                dispatch_gemm_b16(e, &L->wo_b, e->p_oa, e->p_ob, (uint32_t)D, oa_dim, B0, 1.0f, 0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_sum_async(e->tp, e->p_ob, (size_t)B0 * D);
                dispatch_gemm_b16(e, &L->wo_b, e->p_oa + (size_t)B0 * oa_dim, e->p_ob + (size_t)B0 * D,
                                  (uint32_t)D, oa_dim, B1, 1.0f, 0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_wo += jko_now_ns() - two0;
                uint64_t trtr0 = prof_l2 ? jko_now_ns() : 0;
                braid_tp_allreduce_wait(e->tp);
                braid_tp_allreduce_sum_async(e->tp, e->p_ob + (size_t)B0 * D, (size_t)B1 * D);
                enqueue_pf_attn_post_rtr(e, L, e->p_ob, s_off, B0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_wait(e->tp);
                enqueue_pf_attn_post_rtr(e, L, e->p_ob + (size_t)B0 * D, s_off + B0, B1, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_rtr += jko_now_ns() - trtr0;
            } else {
                dispatch_gemm_b16(e, &L->wo_b, e->p_oa, e->p_ob, (uint32_t)D, oa_dim, B_sub, 1.0f, 0, true);
                if (prof_l2) { jko_gpu_flush_sync(e->gpu, NULL); tl_wo += jko_now_ns() - two0; }
                uint64_t trtr0 = prof_l2 ? jko_now_ns() : 0;
                if (e->tp) ds41_tp_allreduce_vec(e, e->p_ob, (size_t)B_sub * D);
                enqueue_pf_attn_post_rtr(e, L, e->p_ob, s_off, B_sub, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                if (prof_l2) tl_rtr += jko_now_ns() - trtr0;
            }
        }
        // Swap p_inpL <-> p_inpL_next ONCE after all attention sub-chunks complete!
        { float *swp = e->p_inpL; e->p_inpL = e->p_inpL_next; e->p_inpL_next = swp; }
        if (prof_l2) {
            fprintf(stderr, "      [L2-Attn B=%u] hc_mix=%.2f qkv=%.2f mla=%.2f wo=%.2f rtr=%.2f ms\n",
                    B, tl_a*1e-6, tl_qkv*1e-6, tl_mla*1e-6, tl_wo*1e-6, tl_rtr*1e-6);
        }
        t_attn += jko_now_ns() - ta0;
        uint64_t tm0 = jko_now_ns();

        // 8. Wave 8 Layer-Major CSR Expert Grouping (O(B*6) across ALL B <= 2048 tokens!)
        uint32_t exp_cnt[DS41_MAX_EXPERTS] = {0};
        uint16_t tok_eids[DS41_PREFILL_MAX * 6];
        float    tok_ewts[DS41_PREFILL_MAX * 6];
        uint32_t n_pairs_tot = 0;
        for (uint32_t b = 0; b < B; b++) {
            const float *rlog = e->p_router + (size_t)b * e->n_experts;
            float probs[DS41_MAX_EXPERTS] = {0};
            uint32_t top_eids[16]; float top_sel[16];
            for (uint32_t k = 0; k < e->n_active; k++) { top_eids[k] = 0; top_sel[k] = -1e30f; }
            for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                float x = rlog[ex];
                float sp = (x > 20.0f) ? x : log1pf(expf(x));
                float p  = sqrtf(fmaxf(sp, 0.0f));
                probs[ex] = p;
                float s = p + (L->h_exp_probs_b ? L->h_exp_probs_b[ex] : 0.0f);
                if (s > top_sel[e->n_active - 1]) {
                    uint32_t j = e->n_active - 1;
                    while (j > 0 && s > top_sel[j - 1]) { top_sel[j] = top_sel[j - 1]; top_eids[j] = top_eids[j - 1]; j--; }
                    top_sel[j] = s; top_eids[j] = ex;
                }
            }
            float wsum = 1e-20f;
            for (uint32_t k = 0; k < e->n_active; k++) wsum += probs[top_eids[k]];
            for (uint32_t k = 0; k < e->n_active; k++) {
                uint32_t eid = top_eids[k];
                if (e->tp_size > 1U && (eid % e->tp_size) != e->tp_rank) {
                    tok_eids[b * 6U + k] = 0xFFFFU;
                    continue;
                }
                tok_eids[b * 6U + k] = (uint16_t)eid;
                tok_ewts[b * 6U + k] = (probs[eid] / wsum) * e->exp_w_scale;
                exp_cnt[eid]++;
                n_pairs_tot++;
            }
        }
        uint32_t csr_off[DS41_MAX_EXPERTS + 1];
        uint32_t csr_cur[DS41_MAX_EXPERTS];
        csr_off[0] = 0;
        for (uint32_t ex = 0; ex < e->n_experts; ex++) {
            csr_cur[ex] = csr_off[ex];
            csr_off[ex + 1] = csr_off[ex] + exp_cnt[ex];
        }
        uint16_t csr_tok[DS41_PREFILL_MAX * 6];
        float    csr_wt[DS41_PREFILL_MAX * 6];
        for (uint32_t b = 0; b < B; b++) {
            for (uint32_t k = 0; k < e->n_active; k++) {
                uint16_t eid = tok_eids[b * 6U + k];
                if (eid == 0xFFFFU) continue;
                uint32_t pos_c = csr_cur[eid]++;
                csr_tok[pos_c] = (uint16_t)b;
                csr_wt[pos_c]  = tok_ewts[b * 6U + k];
            }
        }

        // Partition unique active experts into Resident (UMA) vs Cold (NVMe, sorted ascending by shard+offset!)
        uint32_t res_eids[DS41_MAX_EXPERTS], n_res = 0;
        const void *res_gp[DS41_MAX_EXPERTS], *res_up[DS41_MAX_EXPERTS], *res_dp[DS41_MAX_EXPERTS];
        pf_cold_sort_t cold[DS41_MAX_EXPERTS];
        uint32_t n_cold = 0;
        for (uint32_t ex = 0; ex < e->n_experts; ex++) {
            if (exp_cnt[ex] == 0) continue;
            ds41_expert_loc_t *el = &L->experts[ex];
            el->hit_cnt++;
            el->last_step = pos0 + B;
            if (el->tier > 0) {
                e->stats.expert_hits++;
                res_eids[n_res] = ex;
                res_gp[n_res]   = el->gate_gpu;
                res_up[n_res]   = el->up_gpu;
                res_dp[n_res]   = el->down_gpu;
                n_res++;
            } else {
                e->stats.expert_misses++;
                cold[n_cold].eid   = ex;
                cold[n_cold].shard = el->gate_shard;
                cold[n_cold].off   = el->gate_off;
                n_cold++;
            }
        }
        if (n_cold > 1U) qsort(cold, n_cold, sizeof(pf_cold_sort_t), cmp_cold_off);

        // Submit Cold Wave 0 into Ping-Pong Buf 0 BEFORE launching Shared Expert + ALL Resident Experts!
        uint32_t cold_cur = 0;
        uint32_t w_eids[2][64];
        const void *w_gp[2][64], *w_up[2][64], *w_dp[2][64];
        bool shard_touched[2][DS41_MAX_SHARDS];
        memset(shard_touched, 0, sizeof(shard_touched));
        uint32_t cur_buf = 0;
        uint32_t cur_cnt = (n_cold > 0) ? submit_cold_wave_uring(e, L, cold, n_cold, &cold_cur, 0U,
                                                                 w_eids[0], w_gp[0], w_up[0], w_dp[0], shard_touched[0]) : 0U;

        // Quantize full p_norm[B, D] -> Q8_256 ONCE for all Mega-MoE IQ2_XXS/IQ2_XS tiles!
        if (e->pf_i8 && B > 16U && (D & 255U) == 0U) {
            dispatch_quant_q8_256(e, e->p_norm, e->p_norm_i8, e->p_norm_sc, e->p_norm_sum_f16, B, (uint32_t)D, 0U, false);
        }
        // FFN mHC mix/Sinkhorn across all B tokens + B_dense=512 MALL-Hot Shared Expert!
        dispatch_hc_mix_batch(e, e->p_inpL, L->hc_ffn_fn.ptr, e->p_hc_mixes, 4U * (uint32_t)D, B, e->norm_eps, false);
        dispatch_hc_sk_batch(e, e->p_hc_mixes, L->hc_ffn_scale.ptr, L->hc_ffn_base.ptr,
                             e->p_hc_ffn_pre, e->p_hc_ffn_post, e->p_hc_ffn_comb,
                             e->hc_eps, e->hc_sinkhorn, B, true);
        float clim_sh = (e->swiglu_clamp_shexp[il] > 0.0f) ? e->swiglu_clamp_shexp[il] : 10.0f;
        float clim_ex = (e->swiglu_clamp_exp[il]   > 0.0f) ? e->swiglu_clamp_exp[il]   : 10.0f;
        for (uint32_t s_off = 0; s_off < B; s_off += DS41_PF_DENSE_MAX) {
            uint32_t B_sub = (B - s_off < DS41_PF_DENSE_MAX) ? (B - s_off) : DS41_PF_DENSE_MAX;
            const float *ns = e->p_norm + (size_t)s_off * D;
            float *fo = e->p_ffn_out + (size_t)s_off * D;
            if (e->pf_dense_i8 && B_sub > 32U && (D & 255U) == 0U &&
                L->ffn_gate_shexp.ggml_type == GGML_T_Q5_K && L->ffn_up_shexp.ggml_type == GGML_T_Q5_K) {
                dispatch_quant_q8_256(e, ns, e->p_x_i8, e->p_x_sc, e->p_x_sum_f16, B_sub, (uint32_t)D, 1U, s_off > 0U);
                dispatch_q5k_wmma32_i8(e, &L->ffn_gate_shexp, e->p_x_i8, e->p_x_sc, e->p_x_sum_f16,
                                       e->p_gate_sh, e->local_sh_dff, (uint32_t)D, B_sub, 1.0f, 0, true);
                dispatch_q5k_wmma32_i8(e, &L->ffn_up_shexp,   e->p_x_i8, e->p_x_sc, e->p_x_sum_f16,
                                       e->p_up_sh,   e->local_sh_dff, (uint32_t)D, B_sub, 1.0f, 0, false);
            } else if (B_sub > 32U &&
                       (L->ffn_gate_shexp.ggml_type == GGML_T_Q5_K || L->ffn_gate_shexp.ggml_type == GGML_T_JKO_D4) &&
                       (L->ffn_up_shexp.ggml_type == GGML_T_Q5_K || L->ffn_up_shexp.ggml_type == GGML_T_JKO_D4)) {
                dispatch_q5k_wmma64_f16(e, &L->ffn_gate_shexp, e->p_norm_f16 + (size_t)s_off * D, e->p_gate_sh, e->local_sh_dff, (uint32_t)D, B_sub, 1.0f, 0, s_off > 0U);
                dispatch_q5k_wmma64_f16(e, &L->ffn_up_shexp,   e->p_norm_f16 + (size_t)s_off * D, e->p_up_sh,   e->local_sh_dff, (uint32_t)D, B_sub, 1.0f, 0, false);
            } else {
                dispatch_gemm_b16(e, &L->ffn_gate_shexp, ns, e->p_gate_sh, e->local_sh_dff, (uint32_t)D, B_sub, 1.0f, 0, s_off > 0U);
                dispatch_gemm_b16(e, &L->ffn_up_shexp,   ns, e->p_up_sh,   e->local_sh_dff, (uint32_t)D, B_sub, 1.0f, 0, false);
            }
            ka_swiglu_t ksw = { (uint64_t)(uintptr_t)e->p_gate_sh, (uint64_t)(uintptr_t)e->p_up_sh,
                                (uint64_t)(uintptr_t)e->p_mid_sh, B_sub * e->local_sh_dff, clim_sh };
            jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu, &ksw, sizeof(ksw), ((B_sub * e->local_sh_dff + 255U) / 256U) * 256U, 256U, true);
            dispatch_gemm_b16(e, &L->ffn_down_shexp, e->p_mid_sh, fo, (uint32_t)D, e->local_sh_dff, B_sub, 1.0f, 0, true);
        }
        if (prof_l2) {
            jko_gpu_flush_sync(e->gpu, NULL);
            fprintf(stderr, "      [L2-ShExp B=%u] shexp+hc=%.2f ms\n", B, (jko_now_ns() - tm0) * 1e-6);
        }

        uint32_t tile_cursor = 0;
        if (n_res > 0) {
            run_prefill_expert_group(e, L, il, B, res_eids, res_gp, res_up, res_dp, n_res,
                                     csr_off, csr_tok, csr_wt, clim_ex, &tile_cursor, true);
        }
        if (prof_pf) { jko_gpu_flush_sync(e->gpu, NULL); t_moe_res += jko_now_ns() - tm0; tm0 = jko_now_ns(); }

        // Double-Buffered Ping-Pong Cold NVMe Drain (GPU computes Buf[cur] WHILE io_uring fills Buf[1-cur]!)
        bool prev_gpu_used_other = false;
        while (cur_cnt > 0) {
            jko_gpu_kick(e->gpu);
            uint64_t tw0 = jko_now_ns();
            for (uint32_t si = 0; si < e->n_shards; si++) {
                if (shard_touched[cur_buf][si] && e->shards[si].uring) braid_uring_wait(e->shards[si].uring, 0);
                shard_touched[cur_buf][si] = false;
            }
            e->stats.nvme_wait_ms += (double)(jko_now_ns() - tw0) * 1e-6;
            jko_gpu_invalidate_gl2(e->gpu);

            uint32_t nxt_buf = 1U - cur_buf;
            uint32_t nxt_cnt = 0;
            if (cold_cur < n_cold) {
                if (prev_gpu_used_other) jko_gpu_flush_sync(e->gpu, NULL);
                nxt_cnt = submit_cold_wave_uring(e, L, cold, n_cold, &cold_cur, nxt_buf,
                                                 w_eids[nxt_buf], w_gp[nxt_buf], w_up[nxt_buf], w_dp[nxt_buf],
                                                 shard_touched[nxt_buf]);
            }
            run_prefill_expert_group(e, L, il, B, w_eids[cur_buf], w_gp[cur_buf], w_up[cur_buf], w_dp[cur_buf], cur_cnt,
                                     csr_off, csr_tok, csr_wt, clim_ex, &tile_cursor, true);
            prev_gpu_used_other = true;
            cur_buf = nxt_buf;
            cur_cnt = nxt_cnt;
        }
        if (prof_pf) { jko_gpu_flush_sync(e->gpu, NULL); t_moe_cold += jko_now_ns() - tm0; }
        (void)n_pairs_tot;

        // Check if next layer can pipeline [ffn_ar_B0 .. B) FFN AllReduce behind sub-chunk 0 attention!
        bool can_xover = false;
        if (e->tp && B > DS41_PF_DENSE_MAX && il + 1U < n_run_layers && !(encoder_only && il + 1U == 20U)) {
            can_xover = true;
            uint32_t nxt = il + 1U;
            if (e->has_engram) {
                for (uint32_t k = 0; k < e->n_engram_layers; k++) if (e->engram_layers[k] == (int32_t)nxt) can_xover = false;
            }
            if (capture_dspark_feat && e->dspark) {
                for (int ti = 0; ti < 3; ti++) if (e->dspark->target_layers[ti] == (int32_t)nxt) can_xover = false;
            }
        }
        if (can_xover) {
            ffn_ar_B0 = DS41_PF_DENSE_MAX;
            jko_gpu_flush_sync(e->gpu, NULL);
            braid_tp_allreduce_sum(e->tp, e->p_ffn_out, (size_t)ffn_ar_B0 * D);
            braid_tp_allreduce_sum_async(e->tp, e->p_ffn_out + (size_t)ffn_ar_B0 * D, (size_t)(B - ffn_ar_B0) * D);
            dispatch_hc_post_batch(e, e->p_ffn_out, e->p_inpL, e->p_hc_ffn_post, e->p_hc_ffn_comb,
                                   e->p_inpL_next, (uint32_t)D, ffn_ar_B0, true);
            ffn_ar_pend  = true;
            has_pre_prev = true;
        } else {
            if (e->tp && B >= 128U) {
                uint32_t B0 = (B / 2U) & ~63U;
                if (B0 == 0U) B0 = B / 2U;
                uint32_t B1 = B - B0;
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_sum(e->tp, e->p_ffn_out, (size_t)B0 * D);
                braid_tp_allreduce_sum_async(e->tp, e->p_ffn_out + (size_t)B0 * D, (size_t)B1 * D);
                dispatch_hc_post_batch(e, e->p_ffn_out, e->p_inpL, e->p_hc_ffn_post, e->p_hc_ffn_comb, e->p_inpL_next, (uint32_t)D, B0, true);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_wait(e->tp);
                dispatch_hc_post_batch(e, e->p_ffn_out + (size_t)B0 * D, e->p_inpL + (size_t)B0 * D4,
                                       e->p_hc_ffn_post + (size_t)B0 * 4U, e->p_hc_ffn_comb + (size_t)B0 * 16U,
                                       e->p_inpL_next + (size_t)B0 * D4, (uint32_t)D, B1, true);
            } else {
                if (e->tp) ds41_tp_allreduce_vec(e, e->p_ffn_out, (size_t)B * D);
                dispatch_hc_post_batch(e, e->p_ffn_out, e->p_inpL, e->p_hc_ffn_post, e->p_hc_ffn_comb, e->p_inpL_next, (uint32_t)D, B, true);
            }
            float *swp = e->p_inpL; e->p_inpL = e->p_inpL_next; e->p_inpL_next = swp;
            swp = e->p_hc_pre_prev; e->p_hc_pre_prev = e->p_hc_ffn_pre; e->p_hc_ffn_pre = swp;
            has_pre_prev = true;
        }
    }

    // 10. Compute LM Head + GPU Argmax (ALL B tokens in copy-spec PLU verify mode, else LAST token B-1 only!)
    uint32_t all_lm_n = (e->tp && (e->n_vocab & 1U) == 0U) ? (e->n_vocab / 2U) : e->local_vocab;
    if (out_all_next && !encoder_only) {
        dispatch_hc_pre_rmsnorm(e, e->p_inpL, e->p_hc_pre_prev, e->output_norm.ptr, e->p_norm, (uint32_t)D, e->norm_eps, 1U, B, true);
        dispatch_gemm_b16(e, &e->output, e->p_norm, e->p_logits_ver, all_lm_n, (uint32_t)D, B, 1.0f, 0, true);
        for (uint32_t b = 0; b < B; b++) {
            struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam_b = {
                (uint64_t)(uintptr_t)(e->p_logits_ver + (size_t)b * all_lm_n),
                (uint64_t)(uintptr_t)(e->p_argmax_out + b), all_lm_n
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam_b, sizeof(kam_b), 256U, 256U, b == 0);
        }
    } else if (out_last_next && !encoder_only) {
        dispatch_hc_pre_rmsnorm(e, e->p_inpL + (size_t)(B - 1) * D4, e->p_hc_pre_prev + (size_t)(B - 1) * 4,
                                e->output_norm.ptr, e->s_norm, (uint32_t)D, e->norm_eps, 1U, 1U, true);
        dispatch_gemv(e, &e->output, e->s_norm, e->s_logits, e->local_vocab, (uint32_t)D, 1.0f, 0, true);
        struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam = {
            (uint64_t)(uintptr_t)e->s_logits, (uint64_t)(uintptr_t)e->s_argmax_out, e->local_vocab
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_argmax, &kam, sizeof(kam), 256U, 256U, true);
    }
    jko_gpu_flush_sync(e->gpu, NULL);
    if (prof_pf) {
        fprintf(stderr, "    [PF-Prof B=%u%s] eng_pre=%.1f eng_sync=%.1f attn+rtr=%.1f idx_cpu=%.1f moe_res=%.1f moe_cold=%.1f ms\n",
                B, encoder_only ? " enc" : "",
                t_eng_pre * 1e-6, t_eng_sync * 1e-6, t_attn * 1e-6, t_idx_cpu * 1e-6, t_moe_res * 1e-6, t_moe_cold * 1e-6);
    }
    if (out_all_next && !encoder_only) {
        if (e->tp && all_lm_n < e->n_vocab) {
            float   lvals[DS41_COPY_MAX];
            int32_t lgids[DS41_COPY_MAX];
            for (uint32_t b = 0; b < B; b++) {
                int32_t lb = e->p_argmax_out[b];
                lvals[b] = e->p_logits_ver[(size_t)b * all_lm_n + (size_t)lb];
                lgids[b] = lb + (int32_t)(e->tp_rank * all_lm_n);
            }
            braid_tp_allreduce_argmax_batch(e->tp, lvals, lgids, out_all_next, B);
        } else {
            for (uint32_t b = 0; b < B; b++) out_all_next[b] = e->p_argmax_out[b];
        }
        if (out_last_next) *out_last_next = out_all_next[B - 1U];
    } else if (out_last_next && !encoder_only) {
        int32_t best = e->s_argmax_out[0];
        if (e->tp && e->local_vocab < e->n_vocab) {
            int32_t gbest = best;
            braid_tp_allreduce_argmax(e->tp, e->s_logits[best], best + (int32_t)(e->tp_rank * e->local_vocab), &gbest);
            best = gbest;
        }
        *out_last_next = best;
    }
    return 0;
}

static void ds41_dspark_inject_prefill(ds41_engine_t *e, uint32_t pos0, uint32_t count) {
    if (!e || !e->dspark || count == 0U) return;
    uint32_t inj_start = (count > DS41_SWA) ? (count - DS41_SWA) : 0U;
    for (uint32_t off = inj_start; off < count; off += DS41_BATCH_MAX) {
        uint32_t k = (count - off < DS41_BATCH_MAX) ? (count - off) : DS41_BATCH_MAX;
        dispatch_gpu_copy(e, e->s_feat15360_b, e->p_feat15360 + (size_t)off * 3ULL * e->n_embd,
                          (size_t)k * 3ULL * e->n_embd * 4, true);
        ds41_dspark_inject(e, pos0 + off, k);
    }
}

double ds41_tp_comm_ms(const ds41_engine_t *e) {
    return (e && e->tp) ? braid_tp_comm_ms(e->tp) : 0.0;
}

int ds41_tp_worker_loop(ds41_engine_t *e) {
    if (!e || !e->tp || e->tp_rank == 0) return -1;
    fprintf(stderr, "  [Braid TP=2 Rank %u] Worker ready — awaiting commands from Rank 0...\n", e->tp_rank);
    braid_tp_msg_t msg;
    int32_t pf_toks[DS41_PREFILL_MAX];
    while (braid_tp_recv_cmd(e->tp, &msg) == 0) {
        if (msg.cmd == TP_CMD_QUIT) {
            fprintf(stderr, "  [Braid TP=2 Rank %u] Received QUIT — shutting down cleanly.\n", e->tp_rank);
            return 0;
        } else if (msg.cmd == TP_CMD_RESET_KV) {
            ds41_reset_kv(e);
        } else if (msg.cmd == TP_CMD_STEP) {
            ds41_step(e, msg.toks[0], msg.pos0, NULL);
            if ((msg.flags & 8U) && e->local_vocab < e->n_vocab) {
                if (braid_tp_send_bytes(e->tp, e->s_logits, (size_t)e->local_vocab * sizeof(float)) != 0) return -1;
            }
        } else if (msg.cmd == TP_CMD_STEP_BATCH) {
            int32_t dummy[DS41_BATCH_MAX];
            bool need_lm    = (msg.flags & 1U) != 0U;
            bool save_rb    = (msg.flags & 2U) != 0U;
            bool is_tree    = (msg.flags & 4U) != 0U;
            bool sharded_lm = (msg.flags & 16U) != 0U;
            bool cap_feat   = (msg.flags & 32U) != 0U;
            bool stoch_ver  = (msg.flags & 64U) != 0U;
            ds41_step_batch(e, msg.toks, msg.pos0, msg.count, (need_lm || stoch_ver) ? dummy : NULL,
                            cap_feat, save_rb, false, is_tree, sharded_lm);
            if (stoch_ver) {
                float rtemp = 0.0f;
                memcpy(&rtemp, &msg.extra, sizeof(float));
                uint32_t lm_n = e->n_vocab / 2U;
                for (uint32_t i = 0; i < msg.count; i++) {
                    int32_t force_tok = (i + 1U < msg.count) ? msg.toks[i + 1U] : -1;
                    if (ds41_tp_sharded_logits_to_probs(e, e->s_logits_b + (size_t)i * lm_n, lm_n, rtemp, force_tok, NULL) != 0) return -1;
                    uint8_t cont = 0;
                    if (braid_tp_recv_bytes(e->tp, &cont, 1) != 0) return -1;
                    if (!cont) break;
                }
            } else if ((msg.flags & 8U) && need_lm && e->local_vocab < e->n_vocab) {
                const float *src = e->s_logits_b + (size_t)(msg.count - 1U) * e->local_vocab;
                if (braid_tp_send_bytes(e->tp, src, (size_t)e->local_vocab * sizeof(float)) != 0) return -1;
            }
        } else if (msg.cmd == TP_CMD_PREFILL_CHUNK) {
            int32_t dummy = 0;
            int32_t all_dummy[DS41_COPY_MAX];
            bool need_lm  = (msg.flags & 1U) != 0U;
            bool enc_only = (msg.flags & 2U) != 0U;
            bool copy_ver = (msg.flags & 16U) != 0U;
            bool cap_feat = (msg.flags & 32U) != 0U;
            const int32_t *tptr = msg.toks;
            if (msg.count > 32U) {
                if (msg.count > DS41_PREFILL_MAX ||
                    braid_tp_recv_bytes(e->tp, pf_toks, (size_t)msg.count * sizeof(int32_t)) != 0) return -1;
                tptr = pf_toks;
            }
            ds41_prefill_chunk(e, tptr, msg.pos0, msg.count, (need_lm && !copy_ver) ? &dummy : NULL,
                               copy_ver ? all_dummy : NULL, cap_feat, copy_ver, enc_only, msg.extra);
            if ((msg.flags & 8U) && need_lm && !enc_only && !copy_ver && e->local_vocab < e->n_vocab) {
                if (braid_tp_send_bytes(e->tp, e->s_logits, (size_t)e->local_vocab * sizeof(float)) != 0) return -1;
            }
        } else if (msg.cmd == TP_CMD_ROLLBACK_KV) {
            ds41_rollback_kv(e, msg.pos0, msg.count, msg.flags);
        } else if (msg.cmd == TP_CMD_ROLLBACK_COPY_KV) {
            ds41_rollback_copy_kv(e, msg.pos0, msg.count, msg.flags);
        } else if (msg.cmd == TP_CMD_COMMIT_TREE5) {
            ds41_commit_tree5(e, msg.pos0, (msg.flags & 1U) != 0U, msg.count, msg.toks);
            if (e->dspark) ds41_dspark_inject(e, msg.pos0, msg.count);
        } else if (msg.cmd == TP_CMD_DSPARK_DRAFT) {
            float rtemp = 0.0f;
            memcpy(&rtemp, &msg.extra, sizeof(float));
            ds41_dspark_draft(e, msg.toks[0], msg.pos0, NULL, NULL, NULL, (msg.flags & 1U) != 0U, rtemp);
        } else if (msg.cmd == TP_CMD_DSPARK_INJECT) {
            if (msg.flags & 1U) ds41_dspark_inject_prefill(e, msg.pos0, msg.count);
            else ds41_dspark_inject(e, msg.pos0, msg.count);
        } else if (msg.cmd == TP_CMD_SWITCH_SLOT) {
            uint32_t prev = e->active_slot;
            int rc = ds41_switch_slot_local(e, msg.extra);
            if (msg.flags & 1U) {
                uint8_t tx_ok = (rc == 0) ? 1U : 0U, rx_ok = 0U;
                if (braid_tp_exchange_bytes(e->tp, &tx_ok, &rx_ok, 1) != 0) return -1;
                if (rc == 0 && !rx_ok) ds41_switch_slot_local(e, prev);
            }
        }
    }
    return 0;
}

const char *ds41_model_name(const ds41_engine_t *e) {
    if (!e || e->n_shards == 0) return "DeepSeek-V4.1-Flash";
    const char *p = strrchr(e->shards[0].path, '/');
    return p ? p + 1 : e->shards[0].path;
}

ds41_stats_t ds41_last_stats(const ds41_engine_t *e) {
    ds41_stats_t z = {0};
    return e ? e->stats : z;
}

bool ds41_has_draft(const ds41_engine_t *e) {
    return e && e->dspark != NULL;
}

static bool ds41_stdout_cb(const char *piece, size_t len, void *ctx) {
    (void)ctx;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    return true;
}

int ds41_generate_stream(ds41_engine_t *e, const char *prompt, uint32_t max_tokens,
                         bool raw_prompt, bool reset_kv, uint32_t *io_pos,
                         ds41_stream_cb_t cb, void *cb_ctx, ds41_stats_t *out_stats) {
    if (!e || !e->tok || !prompt) return -1;
    uint32_t base_pos = (reset_kv || !io_pos) ? 0U : *io_pos;
    if (e->tp) braid_tp_reset_stats(e->tp);
    if (reset_kv || base_pos == 0U) {
        if (e->tp && e->tp_rank == 0) {
            braid_tp_msg_t m = { .cmd = TP_CMD_RESET_KV };
            braid_tp_send_cmd(e->tp, &m);
        }
        ds41_reset_kv(e);
        base_pos = 0U;
    }
    e->stats.expert_hits = 0; e->stats.expert_misses = 0;
    e->stats.engram_reads = 0; e->stats.nvme_wait_ms = 0.0;
    e->stats.draft_steps = 0; e->stats.draft_accepted = 0; e->stats.draft_ms = 0.0;
    e->stats.tree_steps = 0; e->stats.tree_b_wins = 0;
    e->prof_attn_ns = e->prof_moe_ns = e->prof_prom_ns = e->prof_lm_ns = e->prof_prom_cnt = 0;
    if (e->sampler.temp > 0.0f) ds41_ensure_prob_bufs(e);

    if (e->max_ctx <= 16U) return -1;
    uint32_t max_ids = e->max_ctx - 16U;
    uint32_t *ids = malloc((size_t)max_ids * sizeof(uint32_t));
    if (!ids) return -1;
    int n_prompt = 0;
    if (raw_prompt) {
        n_prompt = jko_tokenizer_encode_strict(e->tok, prompt, ids, (int)max_ids, true);
        if (n_prompt < 0) { free(ids); return -1; }
    } else {
        const char *bos = (base_pos == 0U)
            ? "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"
            : "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
        int n0 = jko_tokenizer_encode_strict(e->tok, bos, ids + n_prompt, (int)max_ids - n_prompt, true);
        if (n0 < 0) { free(ids); return -1; }
        n_prompt += n0;
        int n1 = jko_tokenizer_encode_strict(e->tok, "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>", ids + n_prompt, (int)max_ids - n_prompt, true);
        if (n1 < 0) { free(ids); return -1; }
        n_prompt += n1;
        int n2 = jko_tokenizer_encode_strict(e->tok, prompt, ids + n_prompt, (int)max_ids - n_prompt, false);
        if (n2 < 0) { free(ids); return -1; }
        n_prompt += n2;
        int n3 = jko_tokenizer_encode_strict(e->tok, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C></think>", ids + n_prompt, (int)max_ids - n_prompt, true);
        if (n3 < 0) { free(ids); return -1; }
        n_prompt += n3;
    }
    if (n_prompt == 0) { ids[0] = 0; n_prompt = 1; }
    if ((uint32_t)n_prompt + 8U >= e->max_ctx) { free(ids); return -1; }
    if (base_pos + (uint32_t)n_prompt + 8U >= e->max_ctx) {
        if (e->tp && e->tp_rank == 0) {
            braid_tp_msg_t m = { .cmd = TP_CMD_RESET_KV };
            braid_tp_send_cmd(e->tp, &m);
        }
        ds41_reset_kv(e);
        base_pos = 0U;
    }

    // 1. Wave 8 Layer-Major B<=512 Chunked Prompt Prefill + CED-140 Bounded Decoder Replay!
    uint64_t t0 = jko_now_ns();
    int32_t next_tok = 0;
    int ced_enc_end = 0;
    uint32_t dec_swa_start = 0U;
    if (e->ced_replay > 0U && n_prompt > (int)e->ced_replay) {
        ced_enc_end   = n_prompt - (int)e->ced_replay;
        dec_swa_start = base_pos + (uint32_t)ced_enc_end;
    }
    if (cb == ds41_stdout_cb) {
        if (ced_enc_end > 0) {
            fprintf(stderr, "  [Prefill B=%u CED-%u] %d prompt tokens (%d enc-only L0..20 + %d full replay)...\n",
                    (unsigned)DS41_PREFILL_MAX, e->ced_replay, n_prompt, ced_enc_end, n_prompt - ced_enc_end);
        } else {
            fprintf(stderr, "  [Prefill B=%u] %d prompt tokens...\n", (unsigned)DS41_PREFILL_MAX, n_prompt);
        }
    }
    if (getenv("DS41_CHECK_PREFILL") && base_pos == 0U && (uint32_t)n_prompt <= DS41_PREFILL_MAX) {
        float *lg_b1 = malloc((size_t)e->n_vocab * sizeof(float));
        int32_t next_b1 = 0;
        for (int i = 0; i < n_prompt; i++) {
            next_b1 = ds41_step(e, (int32_t)ids[i], (uint32_t)i, (i == n_prompt - 1) ? lg_b1 : NULL);
        }
        ds41_reset_kv(e);
        int32_t ptmp[DS41_PREFILL_MAX], next_pf = 0;
        for (int i = 0; i < n_prompt; i++) ptmp[i] = (int32_t)ids[i];
        ds41_prefill_chunk(e, ptmp, 0U, (uint32_t)n_prompt, &next_pf, NULL, false, false, false, 0U);
        double max_d = 0.0, sum_d = 0.0;
        for (uint32_t v = 0; v < e->n_vocab; v++) {
            double d = fabs((double)e->s_logits[v] - (double)lg_b1[v]);
            if (d > max_d) max_d = d;
            sum_d += d;
        }
        fprintf(stderr, "  [PREFILL-CHECK B=%d vs B=1] top1_b1=%d (%.3f) top1_pf=%d (%.3f) | max_logit_diff=%.4f mean_diff=%.5f\n",
                n_prompt, next_b1, lg_b1[next_b1], next_pf, e->s_logits[next_pf], max_d, sum_d / (double)e->n_vocab);
        free(lg_b1);
        ds41_reset_kv(e);
    }
    int32_t *ptoks = malloc((size_t)DS41_PREFILL_MAX * sizeof(int32_t));
    for (int i = 0; i < n_prompt; ) {
        bool enc_only = (i < ced_enc_end);
        int seg_end   = enc_only ? ced_enc_end : n_prompt;
        uint32_t rem  = (uint32_t)(seg_end - i);
        uint32_t B    = (rem > DS41_PREFILL_MAX) ? DS41_PREFILL_MAX : rem;
        bool is_last  = (!enc_only) && (i + (int)B == n_prompt);
        uint64_t ts0  = jko_now_ns();
        uint32_t pos0 = base_pos + (uint32_t)i;
        if (!enc_only && dec_swa_start == 0U && B <= DS41_BATCH_MAX) {
            int32_t btoks[DS41_BATCH_MAX], bnext[DS41_BATCH_MAX];
            for (uint32_t b = 0; b < B; b++) btoks[b] = (int32_t)ids[i + (int)b];
            bool sh_lm = (e->tp != NULL) && is_last && (e->sampler.temp <= 0.0f) && ((e->n_vocab & 1U) == 0U);
            bool sh_ds = (e->tp != NULL) && e->dspark_tp_sharded;
            if (e->tp && e->tp_rank == 0) {
                bool g_lg = is_last && (e->sampler.temp > 0.0f) && (e->local_vocab < e->n_vocab);
                braid_tp_msg_t m = { .cmd = TP_CMD_STEP_BATCH, .pos0 = pos0, .count = B,
                                      .flags = ((is_last && (e->local_vocab < e->n_vocab || sh_lm)) ? 1U : 0U) |
                                               (g_lg ? 8U : 0U) | (sh_lm ? 16U : 0U) | (sh_ds ? 32U : 0U) };
                for (uint32_t b = 0; b < B; b++) m.toks[b] = btoks[b];
                braid_tp_send_cmd(e->tp, &m);
            }
            ds41_step_batch(e, btoks, pos0, B, is_last ? bnext : NULL, e->dspark != NULL, false, false, false, sh_lm);
            if (is_last) {
                if (e->sampler.temp > 0.0f) {
                    const float *lg_ptr = e->s_logits_b + (size_t)(B - 1U) * e->n_vocab;
                    if (e->tp && e->local_vocab < e->n_vocab) {
                        memcpy(e->s_logits, e->s_logits_b + (size_t)(B - 1U) * e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                        braid_tp_recv_bytes(e->tp, e->s_logits + e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                        lg_ptr = e->s_logits;
                    }
                    ds41_logits_to_probs(lg_ptr, e->s_prob_p, e->n_vocab, &e->sampler);
                    next_tok = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
                } else {
                    next_tok = bnext[B - 1];
                }
            }
            if (e->dspark) {
                if (sh_ds && e->tp_rank == 0) {
                    braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = pos0, .count = B, .flags = 0U };
                    braid_tp_send_cmd(e->tp, &mi);
                }
                ds41_dspark_inject(e, pos0, B);
            }
        } else {
            for (uint32_t b = 0; b < B; b++) ptoks[b] = (int32_t)ids[i + (int)b];
            bool need_dspark = (!enc_only) && (e->dspark != NULL) && (i + (int)B + (int)DS41_SWA >= n_prompt);
            bool sh_ds = (e->tp != NULL) && e->dspark_tp_sharded && need_dspark;
            if (e->tp && e->tp_rank == 0) {
                bool g_lg = is_last && !enc_only && (e->sampler.temp > 0.0f) && (e->local_vocab < e->n_vocab);
                braid_tp_msg_t m = {
                    .cmd   = TP_CMD_PREFILL_CHUNK,
                    .pos0  = pos0,
                    .count = B,
                    .flags = ((is_last && e->local_vocab < e->n_vocab) ? 1U : 0U) | (enc_only ? 2U : 0U) |
                             (g_lg ? 8U : 0U) | (sh_ds ? 32U : 0U),
                    .extra = dec_swa_start
                };
                if (B <= 32U) {
                    for (uint32_t b = 0; b < B; b++) m.toks[b] = ptoks[b];
                    braid_tp_send_cmd(e->tp, &m);
                } else {
                    braid_tp_send_cmd(e->tp, &m);
                    braid_tp_send_bytes(e->tp, ptoks, (size_t)B * sizeof(int32_t));
                }
            }
            ds41_prefill_chunk(e, ptoks, pos0, B, is_last ? &next_tok : NULL, NULL, need_dspark, false, enc_only, dec_swa_start);
            if (is_last && e->sampler.temp > 0.0f) {
                if (e->tp && e->local_vocab < e->n_vocab) {
                    braid_tp_recv_bytes(e->tp, e->s_logits + e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                }
                ds41_logits_to_probs(e->s_logits, e->s_prob_p, e->n_vocab, &e->sampler);
                next_tok = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
            }
            if (need_dspark) {
                if (sh_ds && e->tp_rank == 0) {
                    braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = pos0, .count = B, .flags = 1U };
                    braid_tp_send_cmd(e->tp, &mi);
                }
                ds41_dspark_inject_prefill(e, pos0, B);
            }
        }
        if (cb == ds41_stdout_cb && (i == 0 || is_last || (enc_only && i + (int)B == ced_enc_end))) {
            fprintf(stderr, "    chunk %d..%d/%d (B=%u%s) in %.1f ms (hits=%llu misses=%llu nvme_wait=%.1f ms)\n",
                    i + 1, i + (int)B, n_prompt, B, enc_only ? " enc" : "",
                    (double)(jko_now_ns() - ts0) * 1e-6,
                    (unsigned long long)e->stats.expert_hits,
                    (unsigned long long)e->stats.expert_misses,
                    e->stats.nvme_wait_ms);
        }
        i += (int)B;
    }
    free(ptoks);
    free(ids);
    uint64_t t1 = jko_now_ns();
    double prefill_ms = (double)(t1 - t0) * 1e-6;
    e->prof_attn_ns = e->prof_moe_ns = e->prof_prom_ns = e->prof_lm_ns = e->prof_prom_cnt = 0;
    double nvme_prefill = e->stats.nvme_wait_ms;
    double tp_prefill   = e->tp ? braid_tp_comm_ms(e->tp) : 0.0;

    uint32_t gen = 0;
    uint32_t cur_pos = base_pos + (uint32_t)n_prompt;
    uint32_t eos = jko_tok_eos(e->tok);
    char piece[256];

    if (e->dspark) {
        // 2a. Native GPU DSpark B=5 Lossless Speculative Decoding!
        int32_t anchor = next_tok;
        bool stop = false;
        if (anchor < 0 || (uint32_t)anchor == eos || anchor == 1) {
            stop = true;
        } else {
            int n = jko_tokenizer_decode(e->tok, (uint32_t)anchor, piece, sizeof(piece));
            if (n > 0) {
                if (strstr(piece, "end▁of▁sentence") || strstr(piece, "<|eot_id|>")) stop = true;
                else if (cb && !cb(piece, (size_t)n, cb_ctx)) stop = true;
            }
            if (!stop) gen++;
        }

        const char *plu_env = getenv("BRAID_COPY_PLU");
        const bool allow_copy_plu = !(plu_env && atoi(plu_env) == 0);
        uint32_t copy_streak = 0U;
        const bool sh_ds = (e->tp != NULL) && e->dspark_tp_sharded;

        while (!stop && gen < max_tokens && cur_pos + DS41_BATCH_MAX <= e->max_ctx) {
            e->tok_hist[cur_pos] = anchor;
            int32_t copy_draft[DS41_COPY_MAX] = {0};
            uint32_t copy_match_L = 0U;
            uint32_t n_copy = 0U;
            if (e->sampler.temp <= 0.0f) {
                uint32_t k_copy_cap = allow_copy_plu ? ((copy_streak >= 1U) ? (DS41_COPY_MAX - 1U) : 15U) : e->dspark->draft_k_max;
                if (cur_pos + 1U + k_copy_cap > e->max_ctx) {
                    k_copy_cap = (e->max_ctx > cur_pos + 1U) ? (e->max_ctx - cur_pos - 1U) : 0U;
                }
                n_copy = ds41_try_copy_draft(e, cur_pos, k_copy_cap, copy_draft, &copy_match_L);
            }

            // Wave 12B-1: Hybrid B=16/24 Copy-Spec PLU on verbatim spans (halves AllReduces & weight reads 2.5-3.4x!)
            if (allow_copy_plu && n_copy >= 8U &&
                (copy_match_L >= 10U || (copy_match_L >= 7U && copy_streak >= 1U)) &&
                cur_pos + 1U + n_copy <= e->max_ctx) {
                uint32_t B_ver = 1U + n_copy;
                int32_t vtoks[DS41_COPY_MAX], vnext[DS41_COPY_MAX];
                vtoks[0] = anchor;
                for (uint32_t i = 0; i < n_copy; i++) vtoks[1U + i] = copy_draft[i];
                if (e->tp && e->tp_rank == 0) {
                    braid_tp_msg_t m = {
                        .cmd   = TP_CMD_PREFILL_CHUNK,
                        .pos0  = cur_pos,
                        .count = B_ver,
                        .flags = 16U | (sh_ds ? 32U : 0U),
                        .extra = 0U
                    };
                    for (uint32_t b = 0; b < B_ver; b++) m.toks[b] = vtoks[b];
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_prefill_chunk(e, vtoks, cur_pos, B_ver, NULL, vnext, true, true, false, 0U);
                uint32_t n_acc = 1U;
                while (n_acc < B_ver && vnext[n_acc - 1] == copy_draft[n_acc - 1]) n_acc++;
                e->stats.draft_steps++;
                e->stats.draft_accepted += n_acc;
                if (n_acc < B_ver) {
                    if (e->tp && e->tp_rank == 0) {
                        braid_tp_msg_t m = { .cmd = TP_CMD_ROLLBACK_COPY_KV, .pos0 = cur_pos, .count = B_ver, .flags = n_acc };
                        braid_tp_send_cmd(e->tp, &m);
                    }
                    ds41_rollback_copy_kv(e, cur_pos, B_ver, n_acc);
                }
                if (sh_ds && e->tp_rank == 0) {
                    braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = cur_pos, .count = n_acc, .flags = 1U };
                    braid_tp_send_cmd(e->tp, &mi);
                }
                ds41_dspark_inject_prefill(e, cur_pos, n_acc);
                copy_streak = (n_acc >= 8U) ? (copy_streak + 1U) : 0U;
                cur_pos += n_acc;
                for (uint32_t a = 0; a < n_acc && gen < max_tokens; a++) {
                    int32_t tk = vnext[a];
                    if (tk < 0 || (uint32_t)tk == eos || tk == 1) { stop = true; break; }
                    int n = jko_tokenizer_decode(e->tok, (uint32_t)tk, piece, sizeof(piece));
                    if (n > 0) {
                        if (strstr(piece, "end▁of▁sentence") || strstr(piece, "<|eot_id|>")) { stop = true; break; }
                        if (cb && !cb(piece, (size_t)n, cb_ctx)) { stop = true; break; }
                    }
                    gen++;
                }
                anchor = vnext[n_acc - 1];
                continue;
            }

            // Standard B<=7 path: overlap anchor (or copy-batch) Engram NVMe prefetch with DSpark / verify!
            int32_t draft[DS41_BATCH_MAX - 1] = {0};
            int32_t tree_toks[5] = {0};
            bool use_tree = false;
            bool from_copy = (n_copy > 0U);
            uint32_t n_draft = 0U;
            if (from_copy) {
                n_draft = (n_copy <= e->dspark->draft_k_max) ? n_copy : e->dspark->draft_k_max;
                for (uint32_t i = 0; i < n_draft; i++) draft[i] = copy_draft[i];
                ds41_engram_prefetch(e, e->engram_raw_buf, cur_pos, 1U + n_draft);
            } else {
                copy_streak = 0U;
                ds41_engram_prefetch(e, e->engram_raw_buf, cur_pos, 1U);
                bool can_tree = (e->sampler.temp <= 0.0f) && ds41_can_use_tree(e, cur_pos);
                if (sh_ds && e->tp_rank == 0) {
                    uint32_t tbits = 0U;
                    memcpy(&tbits, &e->sampler.temp, sizeof(float));
                    braid_tp_msg_t md = {
                        .cmd   = TP_CMD_DSPARK_DRAFT,
                        .pos0  = cur_pos,
                        .count = 1U,
                        .flags = can_tree ? 1U : 0U,
                        .extra = tbits,
                        .toks  = { anchor }
                    };
                    braid_tp_send_cmd(e->tp, &md);
                }
                n_draft = ds41_dspark_draft(e, anchor, cur_pos, draft, &use_tree, tree_toks, can_tree, e->sampler.temp);
            }

            if (use_tree) {
                int32_t vnext[5];
                bool sh_lm = (e->tp != NULL) && ((e->n_vocab & 1U) == 0U);
                if (e->tp && e->tp_rank == 0) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_STEP_BATCH, .pos0 = cur_pos, .count = 5U,
                                          .flags = ((e->local_vocab < e->n_vocab || sh_lm) ? 1U : 0U) | 4U |
                                                   (sh_lm ? 16U : 0U) | (sh_ds ? 32U : 0U) };
                    for (uint32_t b = 0; b < 5U; b++) m.toks[b] = tree_toks[b];
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_step_batch(e, tree_toks, cur_pos, 5U, vnext, true, false, true, true, sh_lm);
                e->stats.draft_steps++;
                e->stats.tree_steps++;
                bool win_b = false;
                uint32_t n_acc = 1U;
                int32_t emit[3] = { vnext[0], 0, 0 };
                if (vnext[0] == tree_toks[1]) {
                    // Branch A matched!
                    n_acc = 2U; emit[1] = vnext[1];
                    if (vnext[1] == tree_toks[2]) { n_acc = 3U; emit[2] = vnext[2]; }
                } else if (vnext[0] == tree_toks[3]) {
                    // Branch B rescued a would-be rejection!!
                    win_b = true;
                    e->stats.tree_b_wins++;
                    n_acc = 2U; emit[1] = vnext[3];
                    if (vnext[3] == tree_toks[4]) { n_acc = 3U; emit[2] = vnext[4]; }
                }
                e->stats.draft_accepted += n_acc;
                if (e->tp && e->tp_rank == 0) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_COMMIT_TREE5, .pos0 = cur_pos, .count = n_acc,
                                          .flags = win_b ? 1U : 0U };
                    for (uint32_t b = 0; b < 5U; b++) m.toks[b] = tree_toks[b];
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_commit_tree5(e, cur_pos, win_b, n_acc, tree_toks);
                ds41_dspark_inject(e, cur_pos, n_acc);
                cur_pos += n_acc;
                for (uint32_t a = 0; a < n_acc && gen < max_tokens; a++) {
                    int32_t tk = emit[a];
                    if (tk < 0 || (uint32_t)tk == eos || tk == 1) { stop = true; break; }
                    int n = jko_tokenizer_decode(e->tok, (uint32_t)tk, piece, sizeof(piece));
                    if (n > 0) {
                        if (strstr(piece, "end▁of▁sentence") || strstr(piece, "<|eot_id|>")) { stop = true; break; }
                        if (cb && !cb(piece, (size_t)n, cb_ctx)) { stop = true; break; }
                    }
                    gen++;
                }
                anchor = emit[n_acc - 1];
                continue;
            }

            uint32_t B_ver   = 1U + n_draft;
            int32_t vtoks[DS41_BATCH_MAX];
            vtoks[0] = anchor;
            for (uint32_t i = 0; i < n_draft; i++) vtoks[1U + i] = draft[i];
            int32_t vnext[DS41_BATCH_MAX];
            bool sh_lm     = (e->tp != NULL) && ((e->n_vocab & 1U) == 0U);
            bool stoch_sh  = sh_lm && (e->sampler.temp > 0.0f);
            if (e->tp && e->tp_rank == 0) {
                uint32_t tbits = 0U;
                memcpy(&tbits, &e->sampler.temp, sizeof(float));
                braid_tp_msg_t m = { .cmd = TP_CMD_STEP_BATCH, .pos0 = cur_pos, .count = B_ver,
                                      .flags = ((e->local_vocab < e->n_vocab || sh_lm) ? 1U : 0U) |
                                               (n_draft > 0 ? 2U : 0U) | (sh_lm ? 16U : 0U) |
                                               (sh_ds ? 32U : 0U) | (stoch_sh ? 64U : 0U),
                                      .extra = tbits };
                for (uint32_t b = 0; b < B_ver; b++) m.toks[b] = vtoks[b];
                braid_tp_send_cmd(e->tp, &m);
            }
            ds41_step_batch(e, vtoks, cur_pos, B_ver, vnext, true, n_draft > 0, true, false, sh_lm);

            uint32_t n_acc = 1U;
            int32_t emit[DS41_BATCH_MAX];
            if (e->sampler.temp > 0.0f && (stoch_sh || e->local_vocab == e->n_vocab)) {
                // Exact Leviathan et al. lossless speculative rejection sampling (now TP=2 LM-head sharded!)
                uint32_t accepted = 0;
                bool rejected = false;
                uint32_t lm_n = stoch_sh ? (e->n_vocab / 2U) : e->n_vocab;
                for (uint32_t i = 0; i < n_draft; i++) {
                    if (stoch_sh) {
                        ds41_tp_sharded_logits_to_probs(e, e->s_logits_b + (size_t)i * lm_n, lm_n,
                                                        e->sampler.temp, draft[i], e->s_prob_p);
                    } else {
                        ds41_logits_to_probs(e->s_logits_b + (size_t)i * e->n_vocab, e->s_prob_p, e->n_vocab, &e->sampler);
                    }
                    int32_t x = draft[i];
                    float px = (x >= 0 && (uint32_t)x < e->n_vocab) ? e->s_prob_p[x] : 0.0f;
                    float qx = (x >= 0 && (uint32_t)x < e->n_vocab) ? e->s_prob_q[i][x] : 0.0f;
                    float u  = ds41_rand_u01(e);
                    if (qx > 0.0f && u * qx <= px) {
                        if (stoch_sh) { uint8_t cont = 1; braid_tp_send_bytes(e->tp, &cont, 1); }
                        emit[accepted++] = x;
                    } else {
                        if (stoch_sh) { uint8_t cont = 0; braid_tp_send_bytes(e->tp, &cont, 1); }
                        emit[accepted++] = ds41_sample_residual(e, e->s_prob_p, e->s_prob_q[i], e->n_vocab);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    if (stoch_sh) {
                        ds41_tp_sharded_logits_to_probs(e, e->s_logits_b + (size_t)n_draft * lm_n, lm_n,
                                                        e->sampler.temp, -1, e->s_prob_p);
                        uint8_t cont = 0;
                        braid_tp_send_bytes(e->tp, &cont, 1);
                    } else {
                        ds41_logits_to_probs(e->s_logits_b + (size_t)n_draft * e->n_vocab, e->s_prob_p, e->n_vocab, &e->sampler);
                    }
                    emit[accepted++] = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
                }
                n_acc = accepted;
            } else {
                while (n_acc < B_ver && vnext[n_acc - 1] == draft[n_acc - 1]) n_acc++;
                for (uint32_t a = 0; a < n_acc; a++) emit[a] = vnext[a];
            }
            if (from_copy) {
                copy_streak = (n_acc >= B_ver && n_draft >= 4U) ? (copy_streak + 1U) : 0U;
            }
            e->stats.draft_steps++;
            e->stats.draft_accepted += n_acc;

            if (n_acc < B_ver) {
                if (e->tp && e->tp_rank == 0) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_ROLLBACK_KV, .pos0 = cur_pos, .count = B_ver, .flags = n_acc };
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_rollback_kv(e, cur_pos, B_ver, n_acc);
            }
            if (sh_ds && e->tp_rank == 0) {
                braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = cur_pos, .count = n_acc, .flags = 0U };
                braid_tp_send_cmd(e->tp, &mi);
            }
            ds41_dspark_inject(e, cur_pos, n_acc);
            cur_pos += n_acc;

            for (uint32_t a = 0; a < n_acc && gen < max_tokens; a++) {
                int32_t tk = emit[a];
                if (tk < 0 || (uint32_t)tk == eos || tk == 1) { stop = true; break; }
                int n = jko_tokenizer_decode(e->tok, (uint32_t)tk, piece, sizeof(piece));
                if (n > 0) {
                    if (strstr(piece, "end▁of▁sentence") || strstr(piece, "<|eot_id|>")) { stop = true; break; }
                    if (cb && !cb(piece, (size_t)n, cb_ctx)) { stop = true; break; }
                }
                gen++;
            }
            anchor = emit[n_acc - 1];
        }
    } else {
        // 2b. Plain GPU-Native B=1 Autoregressive Decode
        for (uint32_t g = 0; g < max_tokens && cur_pos < e->max_ctx; g++) {
            if (next_tok < 0 || (uint32_t)next_tok == eos || next_tok == 1) break;
            int n = jko_tokenizer_decode(e->tok, (uint32_t)next_tok, piece, sizeof(piece));
            if (n > 0) {
                if (strstr(piece, "end▁of▁sentence") || strstr(piece, "<|eot_id|>")) break;
                if (cb && !cb(piece, (size_t)n, cb_ctx)) break;
            }
            gen++;
            if (g + 1 < max_tokens && cur_pos < e->max_ctx) {
                if (e->tp && e->tp_rank == 0) {
                    bool g_lg = (e->sampler.temp > 0.0f) && (e->local_vocab < e->n_vocab);
                    braid_tp_msg_t m = { .cmd = TP_CMD_STEP, .pos0 = cur_pos, .count = 1U,
                                          .flags = 1U | (g_lg ? 8U : 0U), .toks = { next_tok } };
                    braid_tp_send_cmd(e->tp, &m);
                }
                next_tok = ds41_step(e, next_tok, cur_pos, NULL);
                if (e->sampler.temp > 0.0f) {
                    if (e->tp && e->local_vocab < e->n_vocab) {
                        braid_tp_recv_bytes(e->tp, e->s_logits + e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                    }
                    ds41_logits_to_probs(e->s_logits, e->s_prob_p, e->n_vocab, &e->sampler);
                    next_tok = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
                }
                cur_pos++;
            }
        }
    }
    if (io_pos) *io_pos = cur_pos;

    uint64_t t2 = jko_now_ns();
    double decode_ms = (double)(t2 - t1) * 1e-6;
    if (cb == ds41_stdout_cb) {
        printf("\n");
        if (gen > 1) {
            double dt = (double)(gen - 1);
            fprintf(stderr, "  [Profile/tok] attn=%.1f ms | moe=%.1f ms (nvme=%.1f ms, sdma_prom=%.1f ms [%llu]) | lm=%.1f ms",
                    (double)e->prof_attn_ns / (dt * 1e6), (double)e->prof_moe_ns / (dt * 1e6),
                    (e->stats.nvme_wait_ms - nvme_prefill) / dt,
                    (double)e->prof_prom_ns / (dt * 1e6), (unsigned long long)e->prof_prom_cnt,
                    (double)e->prof_lm_ns / (dt * 1e6));
            if (e->stats.draft_steps > 0) {
                fprintf(stderr, " | dspark=%.1f ms/tok (AL=%.2f",
                        e->stats.draft_ms / dt,
                        (double)e->stats.draft_accepted / (double)e->stats.draft_steps);
                if (e->stats.tree_steps > 0) {
                    fprintf(stderr, ", tree=%llu, B-wins=%llu",
                            (unsigned long long)e->stats.tree_steps,
                            (unsigned long long)e->stats.tree_b_wins);
                }
                fprintf(stderr, ")");
            }
            if (e->tp) {
                fprintf(stderr, " | tp_comm=%.1f ms/tok", (braid_tp_comm_ms(e->tp) - tp_prefill) / dt);
            }
            fprintf(stderr, "\n");
        }
    }

    // Persist exponentially-blended per-model hot-expert frequencies for instant warm startup!
    if (!e->no_hot_cache && e->hot_cache_path[0]) {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            char dir[512], tmp[560];
            snprintf(dir, sizeof(dir), "%s/.cache/jaikooo-braid", home);
            mkdir(dir, 0755);
            snprintf(tmp, sizeof(tmp), "%s.tmp.%d", e->hot_cache_path, (int)getpid());
            for (uint32_t l = 0; l < e->n_layers; l++) {
                for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                    uint32_t prev = e->hot_freq[l][ex];
                    uint32_t cur  = e->layers[l].experts[ex].hit_cnt;
                    e->hot_freq[l][ex] = (prev * 7U) / 8U + cur;
                }
            }
            FILE *hf = fopen(tmp, "wb");
            if (hf) {
                uint32_t hdr[4] = { 0x544F4834U, 1U, e->n_layers, e->n_experts };
                bool ok = (fwrite(hdr, sizeof(uint32_t), 4, hf) == 4);
                for (uint32_t l = 0; ok && l < e->n_layers; l++) {
                    ok = (fwrite(e->hot_freq[l], sizeof(uint32_t), e->n_experts, hf) == e->n_experts);
                }
                fclose(hf);
                if (ok) rename(tmp, e->hot_cache_path); else unlink(tmp);
            }
        }
    }

    e->stats.prompt_tokens = (uint32_t)n_prompt;
    e->stats.gen_tokens    = gen;
    e->stats.prefill_ms    = prefill_ms;
    e->stats.decode_ms     = decode_ms;
    e->stats.prefill_tps   = (prefill_ms > 0.0) ? ((double)n_prompt * 1000.0 / prefill_ms) : 0.0;
    e->stats.decode_tps    = (decode_ms  > 0.0 && gen > 1) ? ((double)(gen - 1) * 1000.0 / decode_ms) : 0.0;
    if (out_stats) *out_stats = e->stats;
    return 0;
}

int ds41_generate(ds41_engine_t *e, const char *prompt, uint32_t max_tokens, bool raw_prompt, ds41_stats_t *out_stats) {
    uint32_t pos = 0;
    return ds41_generate_stream(e, prompt, max_tokens, raw_prompt, true, &pos, ds41_stdout_cb, NULL, out_stats);
}

// Item 4.1: Contiguous Hot-Expert Pre-Packer (`jaikooo-braid pack <model_dir> [--gib 95]`)
// Writes a single rank-major sequential binary sidecar (gate|up|down contiguous per expert) for ~2.5x faster boot!
int ds41_pack_hot_experts(const char *gguf_shard0_or_dir, size_t max_gib) {
    if (!gguf_shard0_or_dir) return -1;
    if (max_gib == 0) max_gib = 96;

    ds41_engine_t *e = calloc(1, sizeof(*e));
    if (!e) return -1;

    char dir_path[512];
    struct stat st;
    if (stat(gguf_shard0_or_dir, &st) != 0) {
        fprintf(stderr, "[jaikooo-braid/pack] Cannot stat %s\n", gguf_shard0_or_dir);
        free(e); return -1;
    }
    if (S_ISDIR(st.st_mode)) {
        snprintf(dir_path, sizeof(dir_path), "%s", gguf_shard0_or_dir);
    } else {
        snprintf(dir_path, sizeof(dir_path), "%s", gguf_shard0_or_dir);
        char *sl = strrchr(dir_path, '/');
        if (sl) *sl = '\0'; else strcpy(dir_path, ".");
    }

    DIR *d = opendir(dir_path);
    if (!d) { free(e); return -1; }
    char *found[DS41_MAX_SHARDS];
    uint32_t nf = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && nf < DS41_MAX_SHARDS) {
        size_t len = strlen(ent->d_name);
        if (len < 6 || strcmp(ent->d_name + len - 5, ".gguf") != 0) continue;
        if (strcasestr(ent->d_name, "dspark") || strcasestr(ent->d_name, "mmproj")) continue;
        char full[512];
        snprintf(full, sizeof(full), "%s/%s", dir_path, ent->d_name);
        found[nf++] = strdup(full);
    }
    closedir(d);
    if (nf == 0) { free(e); return -1; }
    qsort(found, nf, sizeof(char *), cmp_str_ptr);
    for (uint32_t i = 0; i < nf; i++) {
        if (strstr(found[i], "-00001-of-") && i != 0) {
            char *tmp = found[0]; found[0] = found[i]; found[i] = tmp; break;
        }
    }

    ds41_tloc_t *locs = NULL;
    uint32_t n_locs = 0, cap_locs = 0;
    for (uint32_t i = 0; i < nf; i++) {
        snprintf(e->shards[i].path, sizeof(e->shards[i].path), "%s", found[i]);
        free(found[i]);
        e->shards[i].fd = open(e->shards[i].path, O_RDONLY | O_CLOEXEC);
        if (e->shards[i].fd < 0 || parse_shard_gguf(e, i, i == 0, &locs, &n_locs, &cap_locs) != 0) {
            fprintf(stderr, "[jaikooo-braid/pack] Failed parsing %s\n", e->shards[i].path);
            for (uint32_t j = 0; j <= i; j++) if (e->shards[j].fd >= 0) close(e->shards[j].fd);
            free(locs); free(e); return -1;
        }
    }
    e->n_shards = nf;

    const char *home = getenv("HOME");
    if (!home || !home[0]) home = "/tmp";
    const char *mname = ds41_model_name(e);
    uint64_t mhash = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)mname; *p; p++) {
        mhash ^= (uint64_t)*p; mhash *= 1099511628211ULL;
    }
    char dir[512], hpath[512], out_path[512], tmp_path[560];
    snprintf(dir, sizeof(dir), "%s/.cache/jaikooo-braid", home);
    mkdir(dir, 0755);
    snprintf(hpath, sizeof(hpath), "%s/ds41_hot_%016llx.bin", dir, (unsigned long long)mhash);
    snprintf(out_path, sizeof(out_path), "%s/ds41_hotpack_%016llx.bin", dir, (unsigned long long)mhash);
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", out_path, (int)getpid());

    // Record expert offsets & load tiny exp_probs_b tie-breaker vectors
    for (uint32_t i = 0; i < n_locs; i++) {
        const ds41_tloc_t *loc = &locs[i];
        if (strncmp(loc->name, "blk.", 4) != 0) continue;
        int il = atoi(loc->name + 4);
        if (il < 0 || il >= (int)e->n_layers) continue;
        if (strstr(loc->name, "_exps.weight")) {
            size_t per_exp = loc->nbytes / e->n_experts;
            bool is_gate = strstr(loc->name, "ffn_gate_exps") != NULL;
            bool is_up   = strstr(loc->name, "ffn_up_exps")   != NULL;
            bool is_down = strstr(loc->name, "ffn_down_exps") != NULL;
            for (uint32_t ex = 0; ex < e->n_experts; ex++) {
                ds41_expert_loc_t *el = &e->layers[il].experts[ex];
                if (is_gate) { el->gate_shard = (uint8_t)loc->shard_idx; el->gate_qt = (uint8_t)loc->ggml_type; el->gate_off = loc->abs_offset + (uint64_t)ex * per_exp; el->gate_sz = per_exp; }
                if (is_up)   { el->up_shard   = (uint8_t)loc->shard_idx; el->up_qt   = (uint8_t)loc->ggml_type; el->up_off   = loc->abs_offset + (uint64_t)ex * per_exp; el->up_sz   = per_exp; }
                if (is_down) { el->down_shard = (uint8_t)loc->shard_idx; el->down_qt = (uint8_t)loc->ggml_type; el->down_off = loc->abs_offset + (uint64_t)ex * per_exp; el->down_sz = per_exp; }
            }
        } else if (strstr(loc->name, "exp_probs_b.bias") && loc->ggml_type == GGML_T_F32) {
            e->layers[il].h_exp_probs_b = malloc(loc->nbytes);
            if (e->layers[il].h_exp_probs_b) {
                (void)pread_full(e->shards[loc->shard_idx].fd, e->layers[il].h_exp_probs_b, loc->nbytes, loc->abs_offset);
            }
        }
    }
    free(locs);

    bool has_hot = false;
    FILE *hf = fopen(hpath, "rb");
    if (hf) {
        uint32_t hdr[4] = {0};
        if (fread(hdr, sizeof(uint32_t), 4, hf) == 4 && hdr[0] == 0x544F4834U && hdr[1] == 1U &&
            hdr[2] == e->n_layers && hdr[3] == e->n_experts) {
            bool ok = true;
            for (uint32_t l = 0; l < e->n_layers; l++)
                if (fread(e->hot_freq[l], sizeof(uint32_t), e->n_experts, hf) != e->n_experts) { ok = false; break; }
            has_hot = ok;
        }
        fclose(hf);
    }

    // Rank experts per layer, then interleave rank-major across layers so ANY prefix [0..N) gives uniform layer coverage!
    uint32_t order[DS41_MAX_LAYERS][DS41_MAX_EXPERTS];
    for (uint32_t il = 0; il < e->n_layers; il++) {
        ds41_layer_t *L = &e->layers[il];
        for (uint32_t ex = 0; ex < e->n_experts; ex++) order[il][ex] = ex;
        for (uint32_t i = 1; i < e->n_experts; i++) {
            uint32_t k = order[il][i];
            uint32_t kf = has_hot ? e->hot_freq[il][k] : 0U;
            float    kb = L->h_exp_probs_b ? L->h_exp_probs_b[k] : 0.0f;
            int j = (int)i - 1;
            while (j >= 0) {
                uint32_t oj = order[il][j];
                uint32_t jf = has_hot ? e->hot_freq[il][oj] : 0U;
                float    jb = L->h_exp_probs_b ? L->h_exp_probs_b[oj] : 0.0f;
                if (jf < kf || (jf == kf && jb < kb)) { order[il][j + 1] = oj; j--; }
                else break;
            }
            order[il][j + 1] = k;
        }
    }

    uint64_t budget = (uint64_t)max_gib << 30;
    uint32_t max_entries = e->n_layers * e->n_experts;
    ds41_hotpack_ent_t *ents = calloc(max_entries, sizeof(*ents));
    uint32_t n_ents = 0;
    uint64_t data_bytes = 0;
    for (uint32_t rk = 0; rk < e->n_experts; rk++) {
        for (uint32_t il = 0; il < e->n_layers; il++) {
            uint32_t ex = order[il][rk];
            ds41_expert_loc_t *el = &e->layers[il].experts[ex];
            size_t trip = el->gate_sz + el->up_sz + el->down_sz;
            if (trip == 0) continue;
            size_t aligned = jkob_align_up(trip, 4096);
            if (data_bytes + aligned > budget) goto plan_done;
            ds41_hotpack_ent_t *pe = &ents[n_ents++];
            pe->layer   = (uint16_t)il;
            pe->eid     = (uint16_t)ex;
            pe->gate_qt = el->gate_qt; pe->up_qt = el->up_qt; pe->down_qt = el->down_qt;
            pe->gate_sz = (uint32_t)el->gate_sz; pe->up_sz = (uint32_t)el->up_sz; pe->down_sz = (uint32_t)el->down_sz;
            pe->pack_off = data_bytes; /* relative for now; add data_offset below */
            data_bytes += aligned;
        }
    }
plan_done:;
    uint64_t data_off = jkob_align_up(sizeof(ds41_hotpack_hdr_t) + (uint64_t)n_ents * sizeof(ds41_hotpack_ent_t), 4096);
    for (uint32_t i = 0; i < n_ents; i++) ents[i].pack_off += data_off;

    printf("========================================================================\n");
    printf("  jaikooo-braid pack — Contiguous Hot-Expert Pre-Packer (Ninmu Labs)\n");
    printf("  Model  : %s (%s)\n", mname, has_hot ? "warm hot manifest" : "exp_probs_b prior");
    printf("  Target : %u / %u experts (%.2f GiB) -> %s\n",
           n_ents, max_entries, (double)(data_off + data_bytes) / (1024.0 * 1024.0 * 1024.0), out_path);
    printf("========================================================================\n");
    fflush(stdout);

    int ofd = open(tmp_path, O_CREAT | O_TRUNC | O_RDWR | O_CLOEXEC, 0644);
    if (ofd < 0) {
        fprintf(stderr, "[jaikooo-braid/pack] Cannot create %s: %s\n", tmp_path, strerror(errno));
        free(ents);
        for (uint32_t il = 0; il < e->n_layers; il++) free(e->layers[il].h_exp_probs_b);
        for (uint32_t si = 0; si < e->n_shards; si++) close(e->shards[si].fd);
        free(e); return -1;
    }

    uint64_t t0 = jko_now_ns();
    ds41_hotpack_hdr_t hdr = {
        .magic = DS41_HOTPACK_MAGIC, .version = 1U,
        .n_layers = e->n_layers, .n_experts = e->n_experts,
        .n_entries = n_ents, .pad = 0U,
        .model_hash = mhash, .data_offset = data_off, .total_bytes = data_off + data_bytes
    };
    if (pwrite(ofd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) ||
        pwrite(ofd, ents, (size_t)n_ents * sizeof(*ents), (off_t)sizeof(hdr)) != (ssize_t)((size_t)n_ents * sizeof(*ents))) {
        fprintf(stderr, "[jaikooo-braid/pack] Header write failed\n");
        close(ofd); unlink(tmp_path); free(ents);
        for (uint32_t il = 0; il < e->n_layers; il++) free(e->layers[il].h_exp_probs_b);
        for (uint32_t si = 0; si < e->n_shards; si++) close(e->shards[si].fd);
        free(e); return -1;
    }

    size_t buf_cap = 16ULL << 20;
    uint8_t *buf = malloc(buf_cap);
    bool ok = (buf != NULL);
    for (uint32_t i = 0; ok && i < n_ents; i++) {
        ds41_hotpack_ent_t *pe = &ents[i];
        ds41_expert_loc_t *el = &e->layers[pe->layer].experts[pe->eid];
        size_t trip = (size_t)pe->gate_sz + pe->up_sz + pe->down_sz;
        if (trip > buf_cap) { free(buf); buf_cap = trip; buf = malloc(buf_cap); if (!buf) { ok = false; break; } }
        if (pread_full(e->shards[el->gate_shard].fd, buf, pe->gate_sz, el->gate_off) != 0 ||
            pread_full(e->shards[el->up_shard].fd,   buf + pe->gate_sz, pe->up_sz, el->up_off) != 0 ||
            pread_full(e->shards[el->down_shard].fd, buf + pe->gate_sz + pe->up_sz, pe->down_sz, el->down_off) != 0) {
            ok = false; break;
        }
        size_t w = 0;
        while (w < trip) {
            ssize_t r = pwrite(ofd, buf + w, trip - w, (off_t)(pe->pack_off + w));
            if (r <= 0) { ok = false; break; }
            w += (size_t)r;
        }
        if (((i + 1U) % 1000U) == 0 || i + 1U == n_ents) {
            double sec = (double)(jko_now_ns() - t0) * 1e-9;
            fprintf(stderr, "\r  [pack] %u/%u experts (%.1f GiB, %.1fs)   ",
                    i + 1U, n_ents, (double)(pe->pack_off + trip) / (1024.0 * 1024.0 * 1024.0), sec);
        }
    }
    fprintf(stderr, "\n");
    free(buf);
    for (uint32_t si = 0; si < e->n_shards; si++) {
        posix_fadvise(e->shards[si].fd, 0, 0, POSIX_FADV_DONTNEED);
        close(e->shards[si].fd);
    }
    if (ok) {
        (void)ftruncate(ofd, (off_t)(data_off + data_bytes));
        fsync(ofd);
        posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
    }
    close(ofd);
    if (ok && rename(tmp_path, out_path) == 0) {
        double sec = (double)(jko_now_ns() - t0) * 1e-9;
        printf("  [PASS] Packed %u hot experts (%.2f GiB) in %.1fs -> %s\n",
               n_ents, (double)(data_off + data_bytes) / (1024.0 * 1024.0 * 1024.0), sec, out_path);
    } else {
        unlink(tmp_path);
        fprintf(stderr, "[jaikooo-braid/pack] Failed writing hotpack\n");
        ok = false;
    }
    free(ents);
    for (uint32_t il = 0; il < e->n_layers; il++) free(e->layers[il].h_exp_probs_b);
    free(e);
    return ok ? 0 : -1;
}

// ============================================================================
// Wave 12D-2: Quantum-Steppable Multi-Session API (C=1..4 Concurrent Server)
// ============================================================================
struct ds41_session {
    uint32_t           slot_id;
    uint32_t          *ids;
    int                n_prompt;
    int                pf_cur;
    int                ced_enc_end;
    uint32_t           dec_swa_start;
    uint32_t           max_tokens;
    uint32_t           cur_pos;
    uint32_t           gen;
    int32_t            anchor;
    uint32_t           copy_streak;
    bool               prefill_done;
    bool               prefix_checked;
    bool               got_first_tok;
    bool               done;
    ds41_sampler_cfg_t samp;
    uint64_t           rng_state;
    uint64_t           t_start_ns;
    uint64_t           t_pf_end_ns;
    double             prefill_ms;
    double             decode_ms;
    ds41_stats_t       stats;
};

const struct jko_tokenizer *ds41_tokenizer(const ds41_engine_t *e) {
    return e ? e->tok : NULL;
}

ds41_session_t *ds41_session_create_tokens(ds41_engine_t *e, uint32_t slot_id, const uint32_t *prompt_ids,
                                           int n_prompt, uint32_t max_tokens, const ds41_sampler_cfg_t *samp) {
    if (!e || !e->tok || !prompt_ids || n_prompt <= 0 || slot_id >= DS41_MAX_SLOTS) return NULL;
    ds41_session_t *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->slot_id    = slot_id;
    s->max_tokens = (max_tokens > 0U) ? max_tokens : 1U;
    if (samp) s->samp = *samp;
    else s->samp = (ds41_sampler_cfg_t){ .temp = 0.0f, .top_p = 1.0f, .top_k = 0U, .min_p = 0.0f, .seed = 0ULL };
    if (s->samp.top_p <= 0.0f) s->samp.top_p = 1.0f;
    s->rng_state = (s->samp.seed != 0ULL) ? s->samp.seed : (jko_now_ns() ^ (0x9E3779B97F4A7C15ULL * (slot_id + 1ULL)));
    if (s->rng_state == 0ULL) s->rng_state = 0x243F6A8885A308D3ULL;

    int cap = (e->max_ctx > 16U) ? (int)(e->max_ctx - 16U) : 1;
    if (n_prompt > cap) { free(s); return NULL; }
    s->ids = malloc((size_t)n_prompt * sizeof(uint32_t));
    if (!s->ids) { free(s); return NULL; }
    memcpy(s->ids, prompt_ids, (size_t)n_prompt * sizeof(uint32_t));
    s->n_prompt = n_prompt;
    if (e->ced_replay > 0U && s->n_prompt > (int)e->ced_replay) {
        s->ced_enc_end   = s->n_prompt - (int)e->ced_replay;
        s->dec_swa_start = (uint32_t)s->ced_enc_end;
    }
    s->t_start_ns = jko_now_ns();
    s->stats.prompt_tokens = (uint32_t)s->n_prompt;
    s->stats.resident_pct  = e->stats.resident_pct;
    s->stats.vram_gib      = e->stats.vram_gib;
    return s;
}

ds41_session_t *ds41_session_create(ds41_engine_t *e, uint32_t slot_id, const char *prompt,
                                    uint32_t max_tokens, bool raw_prompt, const ds41_sampler_cfg_t *samp) {
    if (!e || !e->tok || !prompt || slot_id >= DS41_MAX_SLOTS) return NULL;
    uint32_t max_ids = (e->max_ctx > 16U) ? (e->max_ctx - 16U) : 1U;
    uint32_t *ids = malloc((size_t)max_ids * sizeof(uint32_t));
    if (!ids) return NULL;
    int n_prompt = 0;
    if (raw_prompt) {
        n_prompt = jko_tokenizer_encode_strict(e->tok, prompt, ids, (int)max_ids, true);
        if (n_prompt < 0) { free(ids); return NULL; }
    } else {
        int n0 = jko_tokenizer_encode_strict(e->tok, "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C><\xEF\xBD\x9C" "User\xEF\xBD\x9C>",
                                             ids + n_prompt, (int)max_ids - n_prompt, true);
        if (n0 < 0) { free(ids); return NULL; }
        n_prompt += n0;
        int n1 = jko_tokenizer_encode_strict(e->tok, prompt, ids + n_prompt, (int)max_ids - n_prompt, false);
        if (n1 < 0) { free(ids); return NULL; }
        n_prompt += n1;
        int n2 = jko_tokenizer_encode_strict(e->tok, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C></think>",
                                             ids + n_prompt, (int)max_ids - n_prompt, true);
        if (n2 < 0) { free(ids); return NULL; }
        n_prompt += n2;
    }
    if (n_prompt == 0) { ids[0] = 0; n_prompt = 1; }
    ds41_session_t *s = ds41_session_create_tokens(e, slot_id, ids, n_prompt, max_tokens, samp);
    free(ids);
    return s;
}

bool ds41_session_done(const ds41_session_t *s) {
    return !s || s->done;
}

ds41_stats_t ds41_session_stats(const ds41_session_t *s) {
    ds41_stats_t z = {0};
    return s ? s->stats : z;
}

void ds41_session_free(ds41_session_t *s) {
    if (!s) return;
    free(s->ids);
    free(s);
}

static bool ds41_emit_tok(ds41_engine_t *e, ds41_session_t *s, int32_t tk, uint32_t eos,
                          ds41_stream_cb_t cb, void *cb_ctx) {
    if (tk < 0 || (uint32_t)tk == eos || tk == 1) { s->done = true; return false; }
    if (!s->got_first_tok) {
        s->got_first_tok = true;
        s->stats.ttft_ms = (double)(jko_now_ns() - s->t_start_ns) * 1e-6;
    }
    if (tk == 0) {
        fprintf(stderr, "  [jaikooo-braid/warn] suppressed stray BOS token 0 at gen=%u ctx=%u\n", s->gen, s->cur_pos);
        s->gen++;
        if (s->gen >= s->max_tokens) { s->stats.hit_max_tokens = true; s->done = true; return false; }
        return true;
    }
    char piece[256];
    int n = jko_tokenizer_decode(e->tok, (uint32_t)tk, piece, sizeof(piece));
    if (n > 0) {
        if (strstr(piece, "end▁of▁sentence") || strstr(piece, "<|eot_id|>")) { s->done = true; return false; }
        if (cb && !cb(piece, (size_t)n, cb_ctx)) { s->done = true; return false; }
    }
    s->gen++;
    if (s->gen >= s->max_tokens) { s->stats.hit_max_tokens = true; s->done = true; return false; }
    return true;
}

int ds41_session_step(ds41_engine_t *e, ds41_session_t *s, uint32_t quantum_toks,
                      ds41_stream_cb_t cb, void *cb_ctx) {
    if (!e || !s || s->done) return 0;
    if (ds41_switch_slot(e, s->slot_id) != 0) { s->done = true; return -1; }
    e->sampler   = s->samp;
    e->rng_state = s->rng_state;
    if (e->sampler.temp > 0.0f) ds41_ensure_prob_bufs(e);
    const uint32_t eos = jko_tok_eos(e->tok);
    uint64_t eh0 = e->stats.expert_hits;
    uint64_t em0 = e->stats.expert_misses;
    uint64_t er0 = e->stats.engram_reads;
    double   nw0 = e->stats.nvme_wait_ms;

    // Phase 1: Prefill ONE chunk (<= DS41_PREFILL_MAX) per quantum so other concurrent slots keep streaming!
    if (!s->prefill_done) {
        uint64_t pf0 = jko_now_ns();
        if (!s->prefix_checked) {
            s->prefix_checked = true;
            uint32_t cached = 0U;
            if (!e->tp) {
                uint32_t valid_len = e->kv_slots[s->slot_id].kv_valid_len;
                uint32_t lim_full = (valid_len < (uint32_t)s->n_prompt) ? valid_len : (uint32_t)s->n_prompt;
                uint32_t lcp_full = 0U;
                while (lcp_full < lim_full && e->tok_hist[lcp_full] == (int32_t)s->ids[lcp_full]) lcp_full++;

                // Exact 0ms greedy retry hit: identical prompt matches saved prefill checkpoint!
                ds41_ckpt_t *ck_exact = NULL;
                if (e->sampler.temp <= 0.0f && lcp_full == (uint32_t)s->n_prompt) {
                    if (e->kv_slots[s->slot_id].ckpt_prev.pos == lcp_full && e->kv_slots[s->slot_id].ckpt_prev.has_next_tok)
                        ck_exact = &e->kv_slots[s->slot_id].ckpt_prev;
                    else if (e->kv_slots[s->slot_id].ckpt_prev2.pos == lcp_full && e->kv_slots[s->slot_id].ckpt_prev2.has_next_tok)
                        ck_exact = &e->kv_slots[s->slot_id].ckpt_prev2;
                    else if (e->kv_slots[s->slot_id].ckpt_sys.pos == lcp_full && e->kv_slots[s->slot_id].ckpt_sys.has_next_tok)
                        ck_exact = &e->kv_slots[s->slot_id].ckpt_sys;
                }
                if (ck_exact && ds41_ckpt_restore(e, ck_exact)) {
                    e->kv_slots[s->slot_id].kv_valid_len = ck_exact->pos;
                    s->pf_cur = (int)ck_exact->pos;
                    s->prefill_done = true;
                    s->cur_pos = ck_exact->pos;
                    s->anchor = ck_exact->next_tok;
                    s->t_pf_end_ns = jko_now_ns();
                    s->stats.prefix_cached_toks = ck_exact->pos;
                    s->stats.prefill_ms = (double)(s->t_pf_end_ns - pf0) * 1e-6;
                    s->stats.prefill_tps = 0.0;
                    s->stats.context_pos = s->cur_pos;
                    ds41_emit_tok(e, s, s->anchor, eos, cb, cb_ctx);
                    s->rng_state = e->rng_state;
                    s->stats.gen_tokens = s->gen;
                    return 0;
                }

                uint32_t max_lcp = (s->n_prompt > 1) ? (uint32_t)(s->n_prompt - 1) : 0U;
                uint32_t lcp = (lcp_full < max_lcp) ? lcp_full : max_lcp;

                if (valid_len > 0U && lcp == valid_len) {
                    // Exact live KV continuation (zero reset, zero memcpy!)
                    cached = valid_len;
                } else if (e->kv_slots[s->slot_id].ckpt_prev.pos > 0U &&
                           lcp >= e->kv_slots[s->slot_id].ckpt_prev.pos &&
                           ds41_ckpt_restore(e, &e->kv_slots[s->slot_id].ckpt_prev)) {
                    cached = e->kv_slots[s->slot_id].ckpt_prev.pos;
                    e->kv_slots[s->slot_id].kv_valid_len = cached;
                } else if (e->kv_slots[s->slot_id].ckpt_prev2.pos > 0U &&
                           lcp >= e->kv_slots[s->slot_id].ckpt_prev2.pos &&
                           ds41_ckpt_restore(e, &e->kv_slots[s->slot_id].ckpt_prev2)) {
                    cached = e->kv_slots[s->slot_id].ckpt_prev2.pos;
                    e->kv_slots[s->slot_id].kv_valid_len = cached;
                } else if (e->kv_slots[s->slot_id].ckpt_sys.pos > 0U &&
                           lcp >= e->kv_slots[s->slot_id].ckpt_sys.pos &&
                           ds41_ckpt_restore(e, &e->kv_slots[s->slot_id].ckpt_sys)) {
                    cached = e->kv_slots[s->slot_id].ckpt_sys.pos;
                    e->kv_slots[s->slot_id].kv_valid_len = cached;
                } else {
                    ds41_reset_kv(e);
                    cached = 0U;
                }
            } else {
                if (e->tp_rank == 0U) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_RESET_KV };
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_reset_kv(e);
            }
            s->pf_cur = (int)cached;
            s->stats.prefix_cached_toks = cached;
            int rem_pf = s->n_prompt - s->pf_cur;
            if (e->ced_replay > 0U && rem_pf > (int)e->ced_replay) {
                s->ced_enc_end   = s->n_prompt - (int)e->ced_replay;
                s->dec_swa_start = (uint32_t)s->ced_enc_end;
            } else {
                s->ced_enc_end   = s->pf_cur;
                s->dec_swa_start = 0U;
            }
        }
        bool enc_only = (s->pf_cur < s->ced_enc_end);
        int seg_end   = enc_only ? s->ced_enc_end : s->n_prompt;
        uint32_t rem  = (uint32_t)(seg_end - s->pf_cur);
        uint32_t B    = (rem > DS41_PREFILL_MAX) ? DS41_PREFILL_MAX : rem;
        bool is_last  = (!enc_only) && (s->pf_cur + (int)B == s->n_prompt);
        uint32_t pos0 = (uint32_t)s->pf_cur;
        int32_t next_tok = 0;

        if (!enc_only && s->dec_swa_start == 0U && B <= DS41_BATCH_MAX) {
            int32_t btoks[DS41_BATCH_MAX], bnext[DS41_BATCH_MAX];
            for (uint32_t b = 0; b < B; b++) btoks[b] = (int32_t)s->ids[s->pf_cur + (int)b];
            bool sh_lm = (e->tp != NULL) && is_last && (e->sampler.temp <= 0.0f) && ((e->n_vocab & 1U) == 0U);
            bool sh_ds = (e->tp != NULL) && e->dspark_tp_sharded;
            if (e->tp && e->tp_rank == 0U) {
                bool g_lg = is_last && (e->sampler.temp > 0.0f) && (e->local_vocab < e->n_vocab);
                braid_tp_msg_t m = { .cmd = TP_CMD_STEP_BATCH, .pos0 = pos0, .count = B,
                                      .flags = ((is_last && (e->local_vocab < e->n_vocab || sh_lm)) ? 1U : 0U) |
                                               (g_lg ? 8U : 0U) | (sh_lm ? 16U : 0U) | (sh_ds ? 32U : 0U) };
                for (uint32_t b = 0; b < B; b++) m.toks[b] = btoks[b];
                braid_tp_send_cmd(e->tp, &m);
            }
            ds41_step_batch(e, btoks, pos0, B, is_last ? bnext : NULL, e->dspark != NULL, false, false, false, sh_lm);
            if (is_last) {
                if (e->sampler.temp > 0.0f) {
                    const float *lg_ptr = e->s_logits_b + (size_t)(B - 1U) * e->n_vocab;
                    if (e->tp && e->local_vocab < e->n_vocab) {
                        memcpy(e->s_logits, e->s_logits_b + (size_t)(B - 1U) * e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                        braid_tp_recv_bytes(e->tp, e->s_logits + e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                        lg_ptr = e->s_logits;
                    }
                    ds41_logits_to_probs(lg_ptr, e->s_prob_p, e->n_vocab, &e->sampler);
                    next_tok = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
                } else {
                    next_tok = bnext[B - 1U];
                }
            }
            if (e->dspark) {
                if (sh_ds && e->tp_rank == 0U) {
                    braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = pos0, .count = B, .flags = 0U };
                    braid_tp_send_cmd(e->tp, &mi);
                }
                ds41_dspark_inject(e, pos0, B);
            }
        } else {
            int32_t *ptoks = malloc((size_t)B * sizeof(int32_t));
            if (!ptoks) { s->done = true; return -1; }
            for (uint32_t b = 0; b < B; b++) ptoks[b] = (int32_t)s->ids[s->pf_cur + (int)b];
            bool need_dspark = (!enc_only) && (e->dspark != NULL) && (s->pf_cur + (int)B + (int)DS41_SWA >= s->n_prompt);
            bool sh_ds = (e->tp != NULL) && e->dspark_tp_sharded && need_dspark;
            if (e->tp && e->tp_rank == 0U) {
                bool g_lg = is_last && !enc_only && (e->sampler.temp > 0.0f) && (e->local_vocab < e->n_vocab);
                braid_tp_msg_t m = {
                    .cmd = TP_CMD_PREFILL_CHUNK, .pos0 = pos0, .count = B,
                    .flags = ((is_last && e->local_vocab < e->n_vocab) ? 1U : 0U) | (enc_only ? 2U : 0U) |
                             (g_lg ? 8U : 0U) | (sh_ds ? 32U : 0U),
                    .extra = s->dec_swa_start
                };
                if (B <= 32U) {
                    for (uint32_t b = 0; b < B; b++) m.toks[b] = ptoks[b];
                    braid_tp_send_cmd(e->tp, &m);
                } else {
                    braid_tp_send_cmd(e->tp, &m);
                    braid_tp_send_bytes(e->tp, ptoks, (size_t)B * sizeof(int32_t));
                }
            }
            ds41_prefill_chunk(e, ptoks, pos0, B, is_last ? &next_tok : NULL, NULL, need_dspark, false, enc_only, s->dec_swa_start);
            free(ptoks);
            if (is_last && e->sampler.temp > 0.0f) {
                if (e->tp && e->local_vocab < e->n_vocab) {
                    braid_tp_recv_bytes(e->tp, e->s_logits + e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                }
                ds41_logits_to_probs(e->s_logits, e->s_prob_p, e->n_vocab, &e->sampler);
                next_tok = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
            }
            if (need_dspark) {
                if (sh_ds && e->tp_rank == 0U) {
                    braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = pos0, .count = B, .flags = 1U };
                    braid_tp_send_cmd(e->tp, &mi);
                }
                ds41_dspark_inject_prefill(e, pos0, B);
            }
        }
        s->pf_cur += (int)B;
        s->prefill_ms += (double)(jko_now_ns() - pf0) * 1e-6;
        if (is_last) {
            s->prefill_done = true;
            s->cur_pos      = (uint32_t)s->n_prompt;
            s->anchor       = next_tok;
            s->t_pf_end_ns  = jko_now_ns();
            uint32_t new_pf = (uint32_t)s->n_prompt - s->stats.prefix_cached_toks;
            s->stats.prefill_ms  = s->prefill_ms;
            s->stats.prefill_tps = (s->prefill_ms > 0.0) ? ((double)new_pf * 1000.0 / s->prefill_ms) : 0.0;
            s->stats.context_pos = s->cur_pos;
            if (!e->tp) {
                e->kv_slots[s->slot_id].kv_valid_len = s->cur_pos;
                bool greedy = (e->sampler.temp <= 0.0f);
                if (e->kv_slots[s->slot_id].ckpt_prev.pos > 0U &&
                    s->cur_pos > e->kv_slots[s->slot_id].ckpt_prev.pos) {
                    ds41_ckpt_t tmp = e->kv_slots[s->slot_id].ckpt_prev2;
                    e->kv_slots[s->slot_id].ckpt_prev2 = e->kv_slots[s->slot_id].ckpt_prev;
                    e->kv_slots[s->slot_id].ckpt_prev  = tmp;
                }
                ds41_ckpt_save(e, &e->kv_slots[s->slot_id].ckpt_prev, s->cur_pos, next_tok, greedy);
                if (s->stats.prefix_cached_toks == 0U) {
                    ds41_ckpt_save(e, &e->kv_slots[s->slot_id].ckpt_sys, s->cur_pos, next_tok, greedy);
                }
            }
            ds41_emit_tok(e, s, s->anchor, eos, cb, cb_ctx);
        }
        s->rng_state = e->rng_state;
        s->stats.gen_tokens    = s->gen;
        s->stats.context_pos   = s->cur_pos;
        s->stats.expert_hits  += (e->stats.expert_hits - eh0);
        s->stats.expert_misses+= (e->stats.expert_misses - em0);
        s->stats.engram_reads += (e->stats.engram_reads - er0);
        s->stats.nvme_wait_ms += (e->stats.nvme_wait_ms - nw0);
        if (s->done) {
            e->stats.prompt_tokens      = s->stats.prompt_tokens;
            e->stats.gen_tokens         = s->stats.gen_tokens;
            e->stats.context_pos        = s->stats.context_pos;
            e->stats.prefix_cached_toks = s->stats.prefix_cached_toks;
            e->stats.prefill_ms         = s->stats.prefill_ms;
            e->stats.ttft_ms            = s->stats.ttft_ms;
            e->stats.prefill_tps        = s->stats.prefill_tps;
        }
        return 0;
    }

    // Phase 2: Decode up to `quantum_toks` tokens using full DSpark K=6 + Copy-Spec PLU B=16/24!
    uint64_t dq0 = jko_now_ns();
    uint32_t gen_start = s->gen;
    if (quantum_toks == 0U) quantum_toks = 16U;
    const char *plu_env = getenv("BRAID_COPY_PLU");
    const bool allow_copy_plu = !(plu_env && atoi(plu_env) == 0);
    const bool sh_ds = (e->tp != NULL) && e->dspark_tp_sharded;

    if (e->dspark) {
        while (!s->done && (s->gen - gen_start) < quantum_toks && s->cur_pos + DS41_BATCH_MAX <= e->max_ctx) {
            e->tok_hist[s->cur_pos] = s->anchor;
            int32_t copy_draft[DS41_COPY_MAX] = {0};
            uint32_t copy_match_L = 0U, n_copy = 0U;
            if (e->sampler.temp <= 0.0f) {
                uint32_t k_copy_cap = allow_copy_plu ? ((s->copy_streak >= 1U) ? (DS41_COPY_MAX - 1U) : 15U) : e->dspark->draft_k_max;
                if (s->cur_pos + 1U + k_copy_cap > e->max_ctx) {
                    k_copy_cap = (e->max_ctx > s->cur_pos + 1U) ? (e->max_ctx - s->cur_pos - 1U) : 0U;
                }
                n_copy = ds41_try_copy_draft(e, s->cur_pos, k_copy_cap, copy_draft, &copy_match_L);
            }
            if (allow_copy_plu && n_copy >= 8U &&
                (copy_match_L >= 10U || (copy_match_L >= 7U && s->copy_streak >= 1U)) &&
                s->cur_pos + 1U + n_copy <= e->max_ctx) {
                uint32_t B_ver = 1U + n_copy;
                int32_t vtoks[DS41_COPY_MAX], vnext[DS41_COPY_MAX];
                vtoks[0] = s->anchor;
                for (uint32_t i = 0; i < n_copy; i++) vtoks[1U + i] = copy_draft[i];
                if (e->tp && e->tp_rank == 0U) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_PREFILL_CHUNK, .pos0 = s->cur_pos, .count = B_ver,
                                         .flags = 16U | (sh_ds ? 32U : 0U), .extra = 0U };
                    for (uint32_t b = 0; b < B_ver; b++) m.toks[b] = vtoks[b];
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_prefill_chunk(e, vtoks, s->cur_pos, B_ver, NULL, vnext, true, true, false, 0U);
                uint32_t n_acc = 1U;
                while (n_acc < B_ver && vnext[n_acc - 1] == copy_draft[n_acc - 1]) n_acc++;
                if (n_acc < B_ver) {
                    if (e->tp && e->tp_rank == 0U) {
                        braid_tp_msg_t m = { .cmd = TP_CMD_ROLLBACK_COPY_KV, .pos0 = s->cur_pos, .count = B_ver, .flags = n_acc };
                        braid_tp_send_cmd(e->tp, &m);
                    }
                    ds41_rollback_copy_kv(e, s->cur_pos, B_ver, n_acc);
                }
                if (sh_ds && e->tp_rank == 0U) {
                    braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = s->cur_pos, .count = n_acc, .flags = 1U };
                    braid_tp_send_cmd(e->tp, &mi);
                }
                ds41_dspark_inject_prefill(e, s->cur_pos, n_acc);
                s->stats.draft_steps++;
                s->stats.draft_accepted += n_acc;
                s->copy_streak = (n_acc >= 8U) ? (s->copy_streak + 1U) : 0U;
                s->cur_pos += n_acc;
                for (uint32_t a = 0; a < n_acc && !s->done; a++) ds41_emit_tok(e, s, vnext[a], eos, cb, cb_ctx);
                s->anchor = vnext[n_acc - 1];
                continue;
            }

            int32_t draft[DS41_BATCH_MAX - 1] = {0}, tree_toks[5] = {0};
            bool use_tree = false, from_copy = (n_copy > 0U);
            uint32_t n_draft = 0U;
            if (from_copy) {
                n_draft = (n_copy <= e->dspark->draft_k_max) ? n_copy : e->dspark->draft_k_max;
                for (uint32_t i = 0; i < n_draft; i++) draft[i] = copy_draft[i];
                ds41_engram_prefetch(e, e->engram_raw_buf, s->cur_pos, 1U + n_draft);
            } else {
                s->copy_streak = 0U;
                ds41_engram_prefetch(e, e->engram_raw_buf, s->cur_pos, 1U);
                bool can_tree = (e->sampler.temp <= 0.0f) && ds41_can_use_tree(e, s->cur_pos);
                if (sh_ds && e->tp_rank == 0U) {
                    uint32_t tbits = 0U;
                    memcpy(&tbits, &e->sampler.temp, sizeof(float));
                    braid_tp_msg_t md = { .cmd = TP_CMD_DSPARK_DRAFT, .pos0 = s->cur_pos, .count = 1U,
                                          .flags = can_tree ? 1U : 0U, .extra = tbits, .toks = { s->anchor } };
                    braid_tp_send_cmd(e->tp, &md);
                }
                uint64_t td0 = jko_now_ns();
                n_draft = ds41_dspark_draft(e, s->anchor, s->cur_pos, draft, &use_tree, tree_toks, can_tree, e->sampler.temp);
                s->stats.draft_ms += (double)(jko_now_ns() - td0) * 1e-6;
            }
            if (use_tree) {
                int32_t vnext[5];
                bool sh_lm = (e->tp != NULL) && ((e->n_vocab & 1U) == 0U);
                if (e->tp && e->tp_rank == 0U) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_STEP_BATCH, .pos0 = s->cur_pos, .count = 5U,
                                         .flags = ((e->local_vocab < e->n_vocab || sh_lm) ? 1U : 0U) | 4U |
                                                  (sh_lm ? 16U : 0U) | (sh_ds ? 32U : 0U) };
                    for (uint32_t b = 0; b < 5U; b++) m.toks[b] = tree_toks[b];
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_step_batch(e, tree_toks, s->cur_pos, 5U, vnext, true, false, true, true, sh_lm);
                bool win_b = false;
                uint32_t n_acc = 1U;
                int32_t emit[3] = { vnext[0], 0, 0 };
                if (vnext[0] == tree_toks[1]) {
                    n_acc = 2U; emit[1] = vnext[1];
                    if (vnext[1] == tree_toks[2]) { n_acc = 3U; emit[2] = vnext[2]; }
                } else if (vnext[0] == tree_toks[3]) {
                    win_b = true; n_acc = 2U; emit[1] = vnext[3];
                    if (vnext[3] == tree_toks[4]) { n_acc = 3U; emit[2] = vnext[4]; }
                }
                if (e->tp && e->tp_rank == 0U) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_COMMIT_TREE5, .pos0 = s->cur_pos, .count = n_acc, .flags = win_b ? 1U : 0U };
                    for (uint32_t b = 0; b < 5U; b++) m.toks[b] = tree_toks[b];
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_commit_tree5(e, s->cur_pos, win_b, n_acc, tree_toks);
                ds41_dspark_inject(e, s->cur_pos, n_acc);
                s->stats.draft_steps++;
                s->stats.draft_accepted += n_acc;
                s->stats.tree_steps++;
                if (win_b) s->stats.tree_b_wins++;
                s->cur_pos += n_acc;
                for (uint32_t a = 0; a < n_acc && !s->done; a++) ds41_emit_tok(e, s, emit[a], eos, cb, cb_ctx);
                s->anchor = emit[n_acc - 1];
                continue;
            }
            uint32_t B_ver = 1U + n_draft;
            int32_t vtoks[DS41_BATCH_MAX], vnext[DS41_BATCH_MAX];
            vtoks[0] = s->anchor;
            for (uint32_t i = 0; i < n_draft; i++) vtoks[1U + i] = draft[i];
            bool sh_lm    = (e->tp != NULL) && ((e->n_vocab & 1U) == 0U);
            bool stoch_sh = sh_lm && (e->sampler.temp > 0.0f);
            if (e->tp && e->tp_rank == 0U) {
                uint32_t tbits = 0U;
                memcpy(&tbits, &e->sampler.temp, sizeof(float));
                braid_tp_msg_t m = { .cmd = TP_CMD_STEP_BATCH, .pos0 = s->cur_pos, .count = B_ver,
                                     .flags = ((e->local_vocab < e->n_vocab || sh_lm) ? 1U : 0U) |
                                              (n_draft > 0 ? 2U : 0U) | (sh_lm ? 16U : 0U) |
                                              (sh_ds ? 32U : 0U) | (stoch_sh ? 64U : 0U),
                                     .extra = tbits };
                for (uint32_t b = 0; b < B_ver; b++) m.toks[b] = vtoks[b];
                braid_tp_send_cmd(e->tp, &m);
            }
            ds41_step_batch(e, vtoks, s->cur_pos, B_ver, vnext, true, n_draft > 0, true, false, sh_lm);
            uint32_t n_acc = 1U;
            int32_t emit[DS41_BATCH_MAX];
            if (e->sampler.temp > 0.0f && (stoch_sh || e->local_vocab == e->n_vocab)) {
                uint32_t accepted = 0;
                bool rejected = false;
                uint32_t lm_n = stoch_sh ? (e->n_vocab / 2U) : e->n_vocab;
                for (uint32_t i = 0; i < n_draft; i++) {
                    if (stoch_sh) ds41_tp_sharded_logits_to_probs(e, e->s_logits_b + (size_t)i * lm_n, lm_n, e->sampler.temp, draft[i], e->s_prob_p);
                    else          ds41_logits_to_probs(e->s_logits_b + (size_t)i * e->n_vocab, e->s_prob_p, e->n_vocab, &e->sampler);
                    int32_t x = draft[i];
                    float px = (x >= 0 && (uint32_t)x < e->n_vocab) ? e->s_prob_p[x] : 0.0f;
                    float qx = (x >= 0 && (uint32_t)x < e->n_vocab) ? e->s_prob_q[i][x] : 0.0f;
                    float u  = ds41_rand_u01(e);
                    if (qx > 0.0f && u * qx <= px) {
                        if (stoch_sh) { uint8_t cont = 1; braid_tp_send_bytes(e->tp, &cont, 1); }
                        emit[accepted++] = x;
                    } else {
                        if (stoch_sh) { uint8_t cont = 0; braid_tp_send_bytes(e->tp, &cont, 1); }
                        emit[accepted++] = ds41_sample_residual(e, e->s_prob_p, e->s_prob_q[i], e->n_vocab);
                        rejected = true; break;
                    }
                }
                if (!rejected) {
                    if (stoch_sh) {
                        ds41_tp_sharded_logits_to_probs(e, e->s_logits_b + (size_t)n_draft * lm_n, lm_n, e->sampler.temp, -1, e->s_prob_p);
                        uint8_t cont = 0; braid_tp_send_bytes(e->tp, &cont, 1);
                    } else {
                        ds41_logits_to_probs(e->s_logits_b + (size_t)n_draft * e->n_vocab, e->s_prob_p, e->n_vocab, &e->sampler);
                    }
                    emit[accepted++] = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
                }
                n_acc = accepted;
            } else {
                while (n_acc < B_ver && vnext[n_acc - 1] == draft[n_acc - 1]) n_acc++;
                for (uint32_t a = 0; a < n_acc; a++) emit[a] = vnext[a];
            }
            if (from_copy) s->copy_streak = (n_acc >= B_ver && n_draft >= 4U) ? (s->copy_streak + 1U) : 0U;
            if (n_acc < B_ver) {
                if (e->tp && e->tp_rank == 0U) {
                    braid_tp_msg_t m = { .cmd = TP_CMD_ROLLBACK_KV, .pos0 = s->cur_pos, .count = B_ver, .flags = n_acc };
                    braid_tp_send_cmd(e->tp, &m);
                }
                ds41_rollback_kv(e, s->cur_pos, B_ver, n_acc);
            }
            if (sh_ds && e->tp_rank == 0U) {
                braid_tp_msg_t mi = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = s->cur_pos, .count = n_acc, .flags = 0U };
                braid_tp_send_cmd(e->tp, &mi);
            }
            ds41_dspark_inject(e, s->cur_pos, n_acc);
            s->stats.draft_steps++;
            s->stats.draft_accepted += n_acc;
            s->cur_pos += n_acc;
            for (uint32_t a = 0; a < n_acc && !s->done; a++) ds41_emit_tok(e, s, emit[a], eos, cb, cb_ctx);
            s->anchor = emit[n_acc - 1];
        }
        if (!s->done && s->cur_pos + DS41_BATCH_MAX > e->max_ctx) {
            s->stats.context_exhausted = true;
            s->done = true;
        }
    } else {
        while (!s->done && (s->gen - gen_start) < quantum_toks && s->cur_pos < e->max_ctx) {
            if (e->tp && e->tp_rank == 0U) {
                bool g_lg = (e->sampler.temp > 0.0f) && (e->local_vocab < e->n_vocab);
                braid_tp_msg_t m = { .cmd = TP_CMD_STEP, .pos0 = s->cur_pos, .count = 1U,
                                     .flags = 1U | (g_lg ? 8U : 0U), .toks = { s->anchor } };
                braid_tp_send_cmd(e->tp, &m);
            }
            s->anchor = ds41_step(e, s->anchor, s->cur_pos, NULL);
            if (e->sampler.temp > 0.0f) {
                if (e->tp && e->local_vocab < e->n_vocab) {
                    braid_tp_recv_bytes(e->tp, e->s_logits + e->local_vocab, (size_t)e->local_vocab * sizeof(float));
                }
                ds41_logits_to_probs(e->s_logits, e->s_prob_p, e->n_vocab, &e->sampler);
                s->anchor = ds41_sample_probs(e, e->s_prob_p, e->n_vocab);
            }
            s->cur_pos++;
            ds41_emit_tok(e, s, s->anchor, eos, cb, cb_ctx);
        }
        if (!s->done && s->cur_pos >= e->max_ctx) {
            s->stats.context_exhausted = true;
            s->done = true;
        }
    }
    if (!e->tp) {
        if (s->done) jko_gpu_flush_sync(e->gpu, NULL);
        e->kv_slots[s->slot_id].kv_valid_len = s->cur_pos;
    }
    s->decode_ms += (double)(jko_now_ns() - dq0) * 1e-6;
    s->rng_state = e->rng_state;
    s->stats.gen_tokens     = s->gen;
    s->stats.context_pos    = s->cur_pos;
    s->stats.decode_ms      = s->decode_ms;
    s->stats.decode_tps     = (s->decode_ms > 0.0 && s->gen > 1U) ? ((double)(s->gen - 1U) * 1000.0 / s->decode_ms) : 0.0;
    s->stats.expert_hits   += (e->stats.expert_hits - eh0);
    s->stats.expert_misses += (e->stats.expert_misses - em0);
    s->stats.engram_reads  += (e->stats.engram_reads - er0);
    s->stats.nvme_wait_ms  += (e->stats.nvme_wait_ms - nw0);
    e->stats.prompt_tokens      = s->stats.prompt_tokens;
    e->stats.gen_tokens         = s->stats.gen_tokens;
    e->stats.context_pos        = s->stats.context_pos;
    e->stats.prefix_cached_toks = s->stats.prefix_cached_toks;
    e->stats.prefill_ms         = s->stats.prefill_ms;
    e->stats.ttft_ms            = s->stats.ttft_ms;
    e->stats.decode_ms          = s->stats.decode_ms;
    e->stats.prefill_tps        = s->stats.prefill_tps;
    e->stats.decode_tps         = s->stats.decode_tps;
    e->stats.draft_steps        = s->stats.draft_steps;
    e->stats.draft_accepted     = s->stats.draft_accepted;
    e->stats.draft_ms           = s->stats.draft_ms;
    return 0;
}
