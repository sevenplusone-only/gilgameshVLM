#include "decoder_kernel.h"

namespace {

static constexpr int kLocalResidualWords = WORK_TOKEN_CAP * RES_WORDS_C;
static constexpr int kLocalActWordsC = (WORK_TOKEN_CAP * C) / ACT_PACK;
static constexpr int kLocalScaleWords = (WORK_TOKEN_CAP + 31) / 32;
static constexpr int kLocalQkvWords = (WORK_TOKEN_CAP * N_QKV) / RES_PACK;
static constexpr int kLocalKvWords = (WORK_TOKEN_CAP * H_KV * D_HEAD) / RES_PACK;
static constexpr int kLocalGateupWords = (WORK_TOKEN_CAP * N_FFN_GATEUP) / RES_PACK;
static constexpr int kLocalFfnActWords = (WORK_TOKEN_CAP * FFN_DIM) / ACT_PACK;

static inline int act_word_offset(int token_offset, int cols) {
#pragma HLS INLINE
    return (token_offset * cols) / ACT_PACK;
}

} // namespace

extern "C" void smolvlm2_decoder_split_wrapper(
    const AXI256 *act_ping,
    const AXI256 *act_pong,
    AXI256       *act_out,
    const AXI256 *wgt_half0,
    const AXI256 *wgt_half1,
    const AXI256 *meta_half0,
    const AXI256 *meta_half1,
    AXI256       *k_cache_ddr,
    AXI256       *v_cache_ddr,
    const AXI256 *gamma_attn,
    const AXI256 *gamma_ffn,
    int           seq_len,
    int           kv_len,
    int           pos_start,
    int           exec_mode,
    int           token_tile_offset,
    int           token_tile_size,
    int           layer_id,
    int           use_ping,
    int           wgt_offset,
    int           meta_offset,
    int           causal,
    int           num_heads,
    int           num_kv_heads
) {
#pragma HLS INTERFACE m_axi port=act_ping    bundle=gmem_ap offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=act_pong    bundle=gmem_ap offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=act_out     bundle=gmem_ao offset=slave max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=wgt_half0   bundle=gmem_w0 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=wgt_half1   bundle=gmem_w1 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=meta_half0  bundle=gmem_m0 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=meta_half1  bundle=gmem_m1 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=k_cache_ddr bundle=gmem_kc offset=slave max_read_burst_length=16 max_write_burst_length=8
#pragma HLS INTERFACE m_axi port=v_cache_ddr bundle=gmem_vc offset=slave max_read_burst_length=16 max_write_burst_length=8
#pragma HLS INTERFACE m_axi port=gamma_attn  bundle=gmem_g0 offset=slave max_read_burst_length=4
#pragma HLS INTERFACE m_axi port=gamma_ffn   bundle=gmem_g1 offset=slave max_read_burst_length=4

#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=kv_len
#pragma HLS INTERFACE s_axilite port=pos_start
#pragma HLS INTERFACE s_axilite port=exec_mode
#pragma HLS INTERFACE s_axilite port=token_tile_offset
#pragma HLS INTERFACE s_axilite port=token_tile_size
#pragma HLS INTERFACE s_axilite port=layer_id
#pragma HLS INTERFACE s_axilite port=use_ping
#pragma HLS INTERFACE s_axilite port=wgt_offset
#pragma HLS INTERFACE s_axilite port=meta_offset
#pragma HLS INTERFACE s_axilite port=causal
#pragma HLS INTERFACE s_axilite port=num_heads
#pragma HLS INTERFACE s_axilite port=num_kv_heads
#pragma HLS INTERFACE s_axilite port=return

    static AXI256 residual_buf[kLocalResidualWords];
    static AXI256 norm1_act[kLocalActWordsC];
    static AXI256 norm1_scale[kLocalScaleWords];
    static AXI256 qkv_i32[kLocalQkvWords];
    static AXI256 q_rot_i32[kLocalResidualWords];
    static AXI256 k_rot_i32[kLocalKvWords];
    static AXI256 v_i32[kLocalKvWords];
    static AXI256 attn_act[kLocalActWordsC];
    static AXI256 attn_scale[kLocalScaleWords];
    static AXI256 oproj_i32[kLocalResidualWords];
    static AXI256 norm2_act[kLocalActWordsC];
    static AXI256 norm2_scale[kLocalScaleWords];
    static AXI256 gateup_i32[kLocalGateupWords];
    static AXI256 ffn_act[kLocalFfnActWords];
    static AXI256 ffn_scale[kLocalScaleWords];
    static AXI256 down_i32[kLocalResidualWords];

    const int work_token_count = token_tile_size > 0 ? token_tile_size : seq_len;
    if (work_token_count <= 0 || work_token_count > WORK_TOKEN_CAP) {
        return;
    }

    const int act_offset_words = act_word_offset(token_tile_offset, C);

    (void)exec_mode;
    (void)causal;
    (void)num_heads;
    (void)num_kv_heads;

    smolvlm2_residual_norm_core(
        act_ping + act_offset_words,
        act_pong + act_offset_words,
        residual_buf,
        down_i32,
        gamma_attn,
        gamma_ffn,
        norm1_act,
        norm1_scale,
        work_token_count,
        0,
        work_token_count,
        layer_id,
        use_ping,
        RESNORM_LOAD_IN
    );

    smolvlm2_residual_norm_core(
        act_ping + act_offset_words,
        act_pong + act_offset_words,
        residual_buf,
        down_i32,
        gamma_attn,
        gamma_ffn,
        norm1_act,
        norm1_scale,
        work_token_count,
        0,
        work_token_count,
        layer_id,
        use_ping,
        RESNORM_RMSNORM1
    );

    smolvlm2_w4a8_gemm_core(
        norm1_act,
        norm1_scale,
        wgt_half0,
        wgt_half1,
        meta_half0,
        meta_half1,
        qkv_i32,
        work_token_count,
        DEC_GEMM_QKV,
        wgt_offset,
        meta_offset
    );

    smolvlm2_elemwise_core(
        qkv_i32,
        q_rot_i32,
        k_rot_i32,
        v_i32,
        attn_scale,
        work_token_count,
        pos_start,
        ELEMWISE_ROPE_QK_PACK
    );

    smolvlm2_attention_core(
        q_rot_i32,
        k_rot_i32,
        v_i32,
        k_cache_ddr,
        v_cache_ddr,
        attn_act,
        attn_scale,
        pos_start,
        kv_len,
        work_token_count,
        layer_id
    );

    smolvlm2_w4a8_gemm_core(
        attn_act,
        attn_scale,
        wgt_half0,
        wgt_half1,
        meta_half0,
        meta_half1,
        oproj_i32,
        work_token_count,
        DEC_GEMM_OPROJ,
        wgt_offset,
        meta_offset
    );

    smolvlm2_residual_norm_core(
        act_ping + act_offset_words,
        act_pong + act_offset_words,
        residual_buf,
        oproj_i32,
        gamma_attn,
        gamma_ffn,
        norm2_act,
        norm2_scale,
        work_token_count,
        0,
        work_token_count,
        layer_id,
        use_ping,
        RESNORM_ADD_ONLY
    );

    smolvlm2_residual_norm_core(
        act_ping + act_offset_words,
        act_pong + act_offset_words,
        residual_buf,
        oproj_i32,
        gamma_attn,
        gamma_ffn,
        norm2_act,
        norm2_scale,
        work_token_count,
        0,
        work_token_count,
        layer_id,
        use_ping,
        RESNORM_RMSNORM2
    );

    smolvlm2_w4a8_gemm_core(
        norm2_act,
        norm2_scale,
        wgt_half0,
        wgt_half1,
        meta_half0,
        meta_half1,
        gateup_i32,
        work_token_count,
        DEC_GEMM_GATEUP,
        wgt_offset,
        meta_offset
    );

    smolvlm2_elemwise_core(
        gateup_i32,
        ffn_act,
        q_rot_i32,
        v_i32,
        ffn_scale,
        work_token_count,
        pos_start,
        ELEMWISE_SILU_EM_QUANT
    );

    smolvlm2_w4a8_gemm_core(
        ffn_act,
        ffn_scale,
        wgt_half0,
        wgt_half1,
        meta_half0,
        meta_half1,
        down_i32,
        work_token_count,
        DEC_GEMM_DOWN,
        wgt_offset,
        meta_offset
    );

    smolvlm2_residual_norm_core(
        act_ping + act_offset_words,
        act_pong + act_offset_words,
        residual_buf,
        down_i32,
        gamma_attn,
        gamma_ffn,
        norm2_act,
        norm2_scale,
        work_token_count,
        0,
        work_token_count,
        layer_id,
        use_ping,
        RESNORM_ADD_ONLY
    );

    smolvlm2_residual_norm_core(
        act_ping + act_offset_words,
        act_pong + act_offset_words,
        residual_buf,
        down_i32,
        gamma_attn,
        gamma_ffn,
        act_out + act_offset_words,
        norm2_scale,
        work_token_count,
        0,
        work_token_count,
        layer_id,
        use_ping,
        RESNORM_STORE_OUT
    );
}
