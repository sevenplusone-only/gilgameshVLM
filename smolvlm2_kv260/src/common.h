// =============================================================================
// common.h - SmolVLM2 x KV260 shared types and constants
// =============================================================================
#pragma once

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_stream.h>

static constexpr int C          = 960;
static constexpr int H_Q        = 15;
static constexpr int H_KV       = 5;
static constexpr int D_HEAD     = 64;
static constexpr int FFN_DIM    = 2560;
static constexpr int N_QKV      = C + H_KV * D_HEAD * 2;
static constexpr int N_FFN_GATEUP = FFN_DIM * 2;
static constexpr int VOCAB      = 49280;
static constexpr int NUM_LAYERS = 32;
static constexpr int MODEL_MAX_SEQ = 8192;
static constexpr int HW_MAX_SEQ    = 2048;

static constexpr int MAX_SEQ    = HW_MAX_SEQ;
static constexpr int MAX_L      = 512;

static constexpr int IMAGE_SIZE           = 512;
static constexpr int PATCH_SIZE           = 16;
static constexpr int VIT_PATCH_GRID       = IMAGE_SIZE / PATCH_SIZE;
static constexpr int VIT_TOKENS           = VIT_PATCH_GRID * VIT_PATCH_GRID;
static constexpr int VIT_C                = 768;
static constexpr int VIT_HEADS            = 12;
static constexpr int VIT_HEAD_DIM         = 64;
static constexpr int VIT_QKV              = VIT_C * 3;
static constexpr int VIT_FFN_DIM          = VIT_C * 4;
static constexpr int PIXEL_SHUFFLE_FACTOR = 4;
static constexpr int IMAGE_TOKENS         = VIT_TOKENS / (PIXEL_SHUFFLE_FACTOR * PIXEL_SHUFFLE_FACTOR);
static constexpr int CONNECTOR_IN         = VIT_C * PIXEL_SHUFFLE_FACTOR * PIXEL_SHUFFLE_FACTOR;
static constexpr int CONNECTOR_OUT        = C;
static constexpr int IMAGE_TOKEN_ID       = 49190;

static constexpr int GRP        = 32;
static constexpr int TILE_K     = GRP;

static constexpr int TM         = 2;
static constexpr int TN         = 2;
static constexpr int K_UNROLL   = GRP;
static constexpr int TILE_M     = 2;
static constexpr int TILE_N     = 16;

static constexpr int ARRAY_M    = 8;
static constexpr int ARRAY_N    = 8;
static constexpr int ARRAY_K    = 8;

static constexpr int MAX_DEC_GEMM_K = FFN_DIM;
static constexpr int MAX_ANY_GEMM_K = CONNECTOR_IN;

static constexpr int QT         = 32;
static constexpr int KVT        = 64;
static constexpr int WORK_TOKEN_CAP = 32;

static constexpr int ACT_PACK    = K_UNROLL;
static constexpr int RES_PACK    = 8;
static constexpr int GAMMA_PACK  = 32;
static constexpr int RES_WORDS_C = C / RES_PACK;
static constexpr int GAMMA_WORDS_C = C / GAMMA_PACK;
static constexpr int Q_WORDS_C   = C / RES_PACK;
static constexpr int KV_WORDS_PER_TOKEN = (H_KV * D_HEAD) / RES_PACK;
static constexpr int QKV_WORDS_PER_TOKEN = N_QKV / RES_PACK;
static constexpr int GATEUP_WORDS_PER_TOKEN = N_FFN_GATEUP / RES_PACK;
static constexpr int FFN_WORDS_PER_TOKEN = FFN_DIM / ACT_PACK;

using INT4p  = ap_uint<4>;
using INT8   = ap_int<8>;
using INT16  = ap_int<16>;
using INT32  = ap_int<32>;
using INT43  = ap_int<43>;
using AXI256 = ap_uint<256>;

using SCALE_T  = ap_int<8>;
using SCALE16  = ap_int<16>;

struct ActVec {
    AXI256 bits;
};

struct ResVec {
    AXI256 bits;
};

using WgtPack = ap_uint<128>;

struct GroupMeta {
    INT8 scale;
    INT8 zero_point;
};

using GemmOut   = ap_int<32>;
using SOFTMAX_T = ap_int<21>;
using EXP_T     = ap_uint<9>;

static inline void actvec_set(ActVec &vec, int idx, INT8 val) {
#pragma HLS INLINE
    vec.bits.range(idx * 8 + 7, idx * 8) = (ap_uint<8>)val;
}

static inline INT8 actvec_get(const ActVec &vec, int idx) {
#pragma HLS INLINE
    return (INT8)vec.bits.range(idx * 8 + 7, idx * 8);
}

static inline void resvec_set(ResVec &vec, int idx, INT32 val) {
#pragma HLS INLINE
    vec.bits.range(idx * 32 + 31, idx * 32) = (ap_uint<32>)val;
}

static inline INT32 resvec_get(const ResVec &vec, int idx) {
#pragma HLS INLINE
    return (INT32)vec.bits.range(idx * 32 + 31, idx * 32);
}

static inline INT8 packed_byte_get(const AXI256 &word, int idx) {
#pragma HLS INLINE
    return (INT8)word.range(idx * 8 + 7, idx * 8);
}

static inline void packed_byte_set(AXI256 &word, int idx, INT8 val) {
#pragma HLS INLINE
    word.range(idx * 8 + 7, idx * 8) = (ap_uint<8>)val;
}

enum KernelMode {
    MODE_LLM_DECODER = 0,
    MODE_VIT_PATCH   = 1,
    MODE_VIT_QKV     = 2,
    MODE_VIT_ATTN    = 3,
    MODE_VIT_FFN     = 4,
    MODE_CONNECTOR   = 5,
    MODE_LM_HEAD     = 6,
    MODE_GENERIC_GEMM = 7
};

enum ResidualNormMode {
    RESNORM_LOAD_IN   = 0,
    RESNORM_ADD_ONLY  = 1,
    RESNORM_RMSNORM1  = 2,
    RESNORM_RMSNORM2  = 3,
    RESNORM_STORE_OUT = 4
};

enum DecoderGemmMode {
    DEC_GEMM_QKV    = 0,
    DEC_GEMM_OPROJ  = 1,
    DEC_GEMM_GATEUP = 2,
    DEC_GEMM_DOWN   = 3
};

enum ElemwiseMode {
    ELEMWISE_ROPE_QK_PACK = 0,
    ELEMWISE_SILU_EM_QUANT = 1
};

struct GemmShape {
    int M;
    int K;
    int N;
};

static inline bool is_supported_match_shape(int M, int K, int N) {
#pragma HLS INLINE
    return
        (M == VIT_TOKENS   && K == VIT_C        && N == VIT_QKV) ||
        (M == VIT_TOKENS   && K == VIT_C        && N == VIT_FFN_DIM) ||
        (M == VIT_TOKENS   && K == VIT_FFN_DIM  && N == VIT_C) ||
        (M == IMAGE_TOKENS && K == CONNECTOR_IN && N == CONNECTOR_OUT) ||
        (K == C            && N == N_QKV) ||
        (K == C            && N == C) ||
        (K == C            && N == N_FFN_GATEUP) ||
        (K == FFN_DIM      && N == C) ||
        (M == 1            && K == C            && N == VOCAB);
}

static constexpr int FIFO_D    = 16;
static constexpr int FIFO_ATTN = 64;

static constexpr int RMSNORM_RSQRT_LUT_SIZE = 64;
static constexpr int EXP_LUT_SIZE           = 512;
static constexpr int SILU_LUT_SIZE          = 385;
static const INT32 Q15_ONE                  = 32768;
static const INT32 Q15_INV_SQRT2            = 23170;
static const INT32 Q15_SQRT2                = 46341;

#define HLS_DO_PRAGMA(...) _Pragma(#__VA_ARGS__)

#ifdef __SYNTHESIS__
#define HLS_LOOP_TRIPCOUNT(min_v, max_v) \
    HLS_DO_PRAGMA(HLS LOOP_TRIPCOUNT min=min_v max=max_v)
#else
#define HLS_LOOP_TRIPCOUNT(min_v, max_v)
#endif
