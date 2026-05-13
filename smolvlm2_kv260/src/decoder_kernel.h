#pragma once

#include "common.h"

struct DecoderConfig {
    int seq_len;
    int kv_len;
    int pos_start;
    int exec_mode;
    int token_tile_offset;
    int token_tile_size;
    int layer_id;
    int use_ping;
    int wgt_offset;
    int meta_offset;
    int causal;
    int num_heads;
    int num_kv_heads;
};

extern "C" void smolvlm2_decoder_core(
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
);

extern "C" void smolvlm2_residual_norm_core(
    const AXI256 *act_ping,
    const AXI256 *act_pong,
    AXI256       *residual_buf,
    const AXI256 *delta_buf,
    const AXI256 *gamma_attn,
    const AXI256 *gamma_ffn,
    AXI256       *act_out,
    AXI256       *scale_out,
    int           seq_len,
    int           token_tile_offset,
    int           token_tile_size,
    int           layer_id,
    int           use_ping,
    int           mode
);

extern "C" void smolvlm2_residual_norm_compact_core(
    const AXI256 *act_in,
    AXI256       *residual_buf,
    const AXI256 *delta_buf,
    const AXI256 *gamma_all,
    AXI256       *act_out,
    AXI256       *scale_out,
    int           seq_len,
    int           token_tile_offset,
    int           token_tile_size,
    int           layer_id,
    int           mode
);

extern "C" void smolvlm2_w4a8_gemm_core(
    const AXI256 *act_in,
    const AXI256 *scale_in,
    const AXI256 *wgt_half0,
    const AXI256 *wgt_half1,
    const AXI256 *meta_half0,
    const AXI256 *meta_half1,
    AXI256       *out_i32,
    int           seq_len,
    int           gemm_mode,
    int           wgt_offset,
    int           meta_offset
);

extern "C" void smolvlm2_w4a8_gemm_compact_core(
    const AXI256 *act_in,
    const AXI256 *scale_in,
    const AXI256 *wgt_all,
    const AXI256 *meta_all,
    AXI256       *out_i32,
    int           seq_len,
    int           gemm_mode,
    int           wgt_offset,
    int           meta_offset,
    int           wgt_half_span,
    int           meta_half_span
);

extern "C" void smolvlm2_elemwise_core(
    const AXI256 *in_i32,
    AXI256       *out0,
    AXI256       *out1,
    AXI256       *out2,
    AXI256       *scale_out,
    int           seq_len,
    int           pos_start,
    int           mode
);

extern "C" void smolvlm2_attention_core(
    const AXI256 *q_i32,
    const AXI256 *k_i32,
    const AXI256 *v_i32,
    AXI256       *k_cache_ddr,
    AXI256       *v_cache_ddr,
    AXI256       *act_out,
    AXI256       *scale_out,
    int           pos_start,
    int           kv_len,
    int           seq_len,
    int           layer_id
);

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
);

extern "C" void smolvlm2_lmhead_kernel(
    const AXI256 *act_in,
    const AXI256 *gamma_final,
    const AXI256 *lmhead_wgt,
    const AXI256 *lmhead_meta,
    AXI256       *lmhead_out,
    int           seq_len,
    int           token_index,
    int           gamma_row_index
);
