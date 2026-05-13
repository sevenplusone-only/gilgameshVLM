#include "decoder_kernel.h"

#include "act_quant.h"
#include "attention.h"
#include "rope.h"
#include "silu_gate.h"
#include "w4a8_gemm.h"

static void load_act(
    const AXI256 *act_ping,
    const AXI256 *act_pong,
    bool          use_ping,
    ResVec        res_buf[MAX_L][RES_WORDS_C],
    int           token_offset,
    int           token_count
) {
#pragma HLS INLINE off
    const AXI256 *src = use_ping ? act_ping : act_pong;

    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < C; c += GAMMA_PACK) {
#pragma HLS PIPELINE II=1
            const int src_word = (token_idx * C + c) / GAMMA_PACK;
            const AXI256 word = src[src_word];
            for (int pack = 0; pack < 4; ++pack) {
#pragma HLS UNROLL
                ResVec vec;
                vec.bits = 0;
                for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                    const int byte_idx = pack * RES_PACK + lane;
                    const INT8 val = packed_byte_get(word, byte_idx);
                    resvec_set(vec, lane, ((INT32)val) << 8);
                }
                res_buf[token_idx][c / RES_PACK + pack] = vec;
            }
        }
    }
}

static void load_gamma_row(
    const AXI256 *gamma_ddr,
    int           row_index,
    AXI256        gamma_buf[C / GAMMA_PACK]
) {
#pragma HLS INLINE off
    const AXI256 *row = gamma_ddr + row_index * (C / GAMMA_PACK);
    for (int v = 0; v < C / GAMMA_PACK; ++v) {
#pragma HLS PIPELINE II=1
        gamma_buf[v] = row[v];
    }
}

static void store_act(
    AXI256 act_out[],
    ResVec res_buf[MAX_L][RES_WORDS_C],
    int    token_offset,
    int    token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < RES_WORDS_C; c += 4) {
#pragma HLS PIPELINE II=1
            AXI256 word = 0;
            for (int pack = 0; pack < 4; ++pack) {
#pragma HLS UNROLL
                const ResVec vec = res_buf[token_idx][c + pack];
                for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                    const INT8 val = (INT8)(resvec_get(vec, lane) >> 8);
                    packed_byte_set(word, pack * RES_PACK + lane, val);
                }
            }
            const int dst_word = (token_idx * C + c * RES_PACK) / GAMMA_PACK;
            act_out[dst_word] = word;
        }
    }
}

static void res_to_stream(
    ResVec             src[MAX_L][RES_WORDS_C],
    hls::stream<INT32> &out_s,
    int                 token_offset,
    int                 token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < RES_WORDS_C; ++c) {
#pragma HLS PIPELINE II=1
            const ResVec vec = src[token_idx][c];
            for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                out_s.write(resvec_get(vec, lane));
            }
        }
    }
}

static void residual_add_range(
    hls::stream<INT32> &delta_s,
    ResVec              res[MAX_L][RES_WORDS_C],
    int                 token_offset,
    int                 token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        HLS_LOOP_TRIPCOUNT(1, 512);
        const int token_idx = token_offset + t;
        for (int c = 0; c < RES_WORDS_C; ++c) {
            ResVec vec = res[token_idx][c];
            for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS PIPELINE II=1
                const INT32 d = delta_s.read();
                resvec_set(vec, lane, resvec_get(vec, lane) + d);
            }
            res[token_idx][c] = vec;
        }
    }
}

static void copy_residual_window(
    ResVec src[MAX_L][RES_WORDS_C],
    ResVec dst[MAX_L][RES_WORDS_C],
    int    token_offset,
    int    token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < RES_WORDS_C; ++c) {
#pragma HLS PIPELINE II=1
            dst[token_idx][c] = src[token_idx][c];
        }
    }
}

static void o_scatter(
    hls::stream<INT32> &o_head_s,
    hls::stream<INT32> &o_flat_s,
    int                 seq_len
) {
#pragma HLS INLINE off
    for (int t = 0; t < seq_len; ++t) {
        for (int i = 0; i < H_Q * D_HEAD; ++i) {
#pragma HLS PIPELINE II=1
            o_flat_s.write(o_head_s.read());
        }
    }
}

static void stage_load_norm1(
    ResVec             res_buf[MAX_L][RES_WORDS_C],
    const AXI256       gamma[C / GAMMA_PACK],
    int                token_offset,
    int                token_count,
    hls::stream<INT8> &norm1_q,
    hls::stream<INT8> &norm1_sc
) {
#pragma HLS INLINE off
    hls::stream<INT32> raw_act("s_stage1_raw_act");
#pragma HLS STREAM variable=raw_act depth=FIFO_D
    res_to_stream(res_buf, raw_act, token_offset, token_count);
    rmsnorm_quant(raw_act, gamma, norm1_q, norm1_sc, token_count);
}

static void stage_qkv_rope(
    hls::stream<INT8>  &norm1_q,
    hls::stream<INT8>  &norm1_sc,
    const AXI256       *qkv_wgt0,
    const AXI256       *qkv_wgt1,
    const AXI256       *qkv_meta0,
    const AXI256       *qkv_meta1,
    int                 pos_start,
    int                 token_count,
    hls::stream<INT32> &q_rot,
    hls::stream<INT32> &k_rot,
    hls::stream<INT32> &v_pass
) {
#pragma HLS INLINE off
    hls::stream<INT32> qkv_out("s_stage2_qkv_out");
#pragma HLS STREAM variable=qkv_out depth=FIFO_ATTN
    w4a8_gemm(norm1_q, norm1_sc, qkv_wgt0, qkv_wgt1, qkv_meta0, qkv_meta1,
              qkv_out, token_count, C, N_QKV);
    rope_split_qk(qkv_out, q_rot, k_rot, v_pass, pos_start, token_count);
}

static void stage_attention(
    hls::stream<INT32> &q_rot,
    hls::stream<INT32> &k_rot,
    hls::stream<INT32> &v_pass,
    AXI256             *k_cache_ddr,
    AXI256             *v_cache_ddr,
    int                 pos_start,
    int                 kv_len,
    int                 token_count,
    int                 layer_id,
    hls::stream<INT32> &attn_o
) {
#pragma HLS INLINE off
    multi_head_attention(
        q_rot, k_rot, v_pass,
        k_cache_ddr, v_cache_ddr,
        attn_o,
        pos_start, kv_len, token_count, layer_id
    );
}

static void stage_oproj_norm2(
    hls::stream<INT32> &attn_o,
    const AXI256       *oproj_wgt0,
    const AXI256       *oproj_wgt1,
    const AXI256       *oproj_meta0,
    const AXI256       *oproj_meta1,
    ResVec              res_buf0[MAX_L][RES_WORDS_C],
    ResVec              res_buf1[MAX_L][RES_WORDS_C],
    const AXI256        gamma_ffn[C / GAMMA_PACK],
    int                 token_offset,
    int                 token_count,
    hls::stream<INT8>  &norm2_q,
    hls::stream<INT8>  &norm2_sc
) {
#pragma HLS INLINE off
    hls::stream<INT32> o_flat("s_stage4_o_flat");
    hls::stream<INT8>  o_q("s_stage4_o_q");
    hls::stream<INT8>  o_sc("s_stage4_o_sc");
    hls::stream<INT32> oproj_out("s_stage4_oproj_out");
    hls::stream<INT32> raw_act2("s_stage4_raw_act2");
#pragma HLS STREAM variable=o_flat    depth=FIFO_D
#pragma HLS STREAM variable=o_q       depth=FIFO_D
#pragma HLS STREAM variable=o_sc      depth=FIFO_D
#pragma HLS STREAM variable=oproj_out depth=FIFO_D
#pragma HLS STREAM variable=raw_act2  depth=FIFO_D

    o_scatter(attn_o, o_flat, token_count);
    act_quant(o_flat, o_q, o_sc, token_count, C);
    w4a8_gemm(o_q, o_sc, oproj_wgt0, oproj_wgt1, oproj_meta0, oproj_meta1,
              oproj_out, token_count, C, C);
    residual_add_range(oproj_out, res_buf0, token_offset, token_count);
    copy_residual_window(res_buf0, res_buf1, token_offset, token_count);
    res_to_stream(res_buf1, raw_act2, token_offset, token_count);
    rmsnorm_quant(raw_act2, gamma_ffn, norm2_q, norm2_sc, token_count);
}

static void stage_ffn_store(
    hls::stream<INT8> &norm2_q,
    hls::stream<INT8> &norm2_sc,
    const AXI256      *gateup_wgt0,
    const AXI256      *gateup_wgt1,
    const AXI256      *gateup_meta0,
    const AXI256      *gateup_meta1,
    const AXI256      *down_wgt0,
    const AXI256      *down_wgt1,
    const AXI256      *down_meta0,
    const AXI256      *down_meta1,
    ResVec             res_buf1[MAX_L][RES_WORDS_C],
    AXI256            *act_out,
    int                token_offset,
    int                token_count
) {
#pragma HLS INLINE off
    hls::stream<INT32> gateup_out("s_stage5_gateup_out");
    hls::stream<INT8>  ffn_act("s_stage5_ffn_act");
    hls::stream<INT8>  ffn_sc("s_stage5_ffn_sc");
    hls::stream<INT32> down_out("s_stage5_down_out");
#pragma HLS STREAM variable=gateup_out depth=FIFO_D
#pragma HLS STREAM variable=ffn_act    depth=FIFO_D
#pragma HLS STREAM variable=ffn_sc     depth=FIFO_D
#pragma HLS STREAM variable=down_out   depth=FIFO_D

    w4a8_gemm(norm2_q, norm2_sc, gateup_wgt0, gateup_wgt1, gateup_meta0, gateup_meta1,
              gateup_out, token_count, C, N_FFN_GATEUP);
    silu_gate_fuse_quant(gateup_out, ffn_act, ffn_sc, token_count);
    w4a8_gemm(ffn_act, ffn_sc, down_wgt0, down_wgt1, down_meta0, down_meta1,
              down_out, token_count, FFN_DIM, C);
    residual_add_range(down_out, res_buf1, token_offset, token_count);
    store_act(act_out, res_buf1, token_offset, token_count);
}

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
) {
#pragma HLS INTERFACE m_axi port=act_ping    bundle=gmem_ap  offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=act_pong    bundle=gmem_ap  offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=act_out     bundle=gmem_ao  offset=slave max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=wgt_half0   bundle=gmem_w0  offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=wgt_half1   bundle=gmem_w1  offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=meta_half0  bundle=gmem_m0  offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=meta_half1  bundle=gmem_m1  offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=k_cache_ddr bundle=gmem_kc  offset=slave max_read_burst_length=16 max_write_burst_length=8
#pragma HLS INTERFACE m_axi port=v_cache_ddr bundle=gmem_vc  offset=slave max_read_burst_length=16 max_write_burst_length=8
#pragma HLS INTERFACE m_axi port=gamma_attn  bundle=gmem_g0  offset=slave max_read_burst_length=4
#pragma HLS INTERFACE m_axi port=gamma_ffn   bundle=gmem_g1  offset=slave max_read_burst_length=4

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

    static ResVec res_buf_0_local[MAX_L][RES_WORDS_C];
    static ResVec res_buf_1_local[MAX_L][RES_WORDS_C];
    static AXI256 gamma_attn_local[C / GAMMA_PACK];
    static AXI256 gamma_ffn_local[C / GAMMA_PACK];
#pragma HLS BIND_STORAGE variable=res_buf_0_local type=ram_t2p impl=uram
#pragma HLS BIND_STORAGE variable=res_buf_1_local type=ram_t2p impl=uram
#pragma HLS BIND_STORAGE variable=gamma_attn_local type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=gamma_ffn_local type=ram_2p impl=lutram

    (void)causal;
    (void)num_heads;
    (void)num_kv_heads;

    const bool throughput_prefill = exec_mode == 1;
    const int work_token_offset = throughput_prefill ? token_tile_offset : 0;
    const int work_token_count = throughput_prefill ? token_tile_size : seq_len;
    const int rope_pos_start = pos_start + work_token_offset;

    const AXI256 *layer_wgt0  = wgt_half0 + wgt_offset;
    const AXI256 *layer_wgt1  = wgt_half1 + wgt_offset;
    const AXI256 *layer_meta0 = meta_half0 + meta_offset;
    const AXI256 *layer_meta1 = meta_half1 + meta_offset;

    const int qkv_wgt_axi = (C * N_QKV / 2) / (2 * 32);
    const int qkv_meta_axi = (N_QKV * (C / GRP) * 2) / (2 * 32);
    const int oproj_wgt_axi = (C * C / 2) / (2 * 32);
    const int oproj_meta_axi = (C * (C / GRP) * 2) / (2 * 32);
    const int ffn_wgt_offset = qkv_wgt_axi + oproj_wgt_axi;
    const int ffn_meta_offset = qkv_meta_axi + oproj_meta_axi;
    const int gateup_wgt_axi = (C * N_FFN_GATEUP / 2) / (2 * 32);
    const int gateup_meta_axi = (N_FFN_GATEUP * (C / GRP) * 2) / (2 * 32);
    const int down_wgt_offset = ffn_wgt_offset + gateup_wgt_axi;
    const int down_meta_offset = ffn_meta_offset + gateup_meta_axi;

    const AXI256 *qkv_wgt0 = layer_wgt0;
    const AXI256 *qkv_wgt1 = layer_wgt1;
    const AXI256 *qkv_meta0 = layer_meta0;
    const AXI256 *qkv_meta1 = layer_meta1;
    const AXI256 *oproj_wgt0 = layer_wgt0 + qkv_wgt_axi;
    const AXI256 *oproj_wgt1 = layer_wgt1 + qkv_wgt_axi;
    const AXI256 *oproj_meta0 = layer_meta0 + qkv_meta_axi;
    const AXI256 *oproj_meta1 = layer_meta1 + qkv_meta_axi;
    const AXI256 *gateup_wgt0 = layer_wgt0 + ffn_wgt_offset;
    const AXI256 *gateup_wgt1 = layer_wgt1 + ffn_wgt_offset;
    const AXI256 *gateup_meta0 = layer_meta0 + ffn_meta_offset;
    const AXI256 *gateup_meta1 = layer_meta1 + ffn_meta_offset;
    const AXI256 *down_wgt0 = layer_wgt0 + down_wgt_offset;
    const AXI256 *down_wgt1 = layer_wgt1 + down_wgt_offset;
    const AXI256 *down_meta0 = layer_meta0 + down_meta_offset;
    const AXI256 *down_meta1 = layer_meta1 + down_meta_offset;

    load_act(act_ping, act_pong, use_ping != 0, res_buf_0_local, work_token_offset, work_token_count);
    load_gamma_row(gamma_attn, layer_id, gamma_attn_local);
    load_gamma_row(gamma_ffn, layer_id, gamma_ffn_local);

    hls::stream<INT8>  s_norm1_q("s_norm1_q");
    hls::stream<INT8>  s_norm1_sc("s_norm1_sc");
    hls::stream<INT32> s_q_rot("s_q_rot");
    hls::stream<INT32> s_k_rot("s_k_rot");
    hls::stream<INT32> s_v_pass("s_v_pass");
    hls::stream<INT32> s_attn_o("s_attn_o");
    hls::stream<INT8>  s_norm2_q("s_norm2_q");
    hls::stream<INT8>  s_norm2_sc("s_norm2_sc");
#pragma HLS STREAM variable=s_norm1_q  depth=FIFO_D
#pragma HLS STREAM variable=s_norm1_sc depth=FIFO_D
#pragma HLS STREAM variable=s_q_rot    depth=FIFO_ATTN
#pragma HLS STREAM variable=s_k_rot    depth=FIFO_D
#pragma HLS STREAM variable=s_v_pass   depth=FIFO_D
#pragma HLS STREAM variable=s_attn_o   depth=FIFO_ATTN
#pragma HLS STREAM variable=s_norm2_q  depth=FIFO_D
#pragma HLS STREAM variable=s_norm2_sc depth=FIFO_D

    stage_load_norm1(res_buf_0_local, gamma_attn_local, work_token_offset, work_token_count, s_norm1_q, s_norm1_sc);
    stage_qkv_rope(s_norm1_q, s_norm1_sc, qkv_wgt0, qkv_wgt1, qkv_meta0, qkv_meta1,
                   rope_pos_start, work_token_count, s_q_rot, s_k_rot, s_v_pass);
    stage_attention(s_q_rot, s_k_rot, s_v_pass, k_cache_ddr, v_cache_ddr,
                    rope_pos_start, kv_len, work_token_count, layer_id, s_attn_o);
    stage_oproj_norm2(s_attn_o, oproj_wgt0, oproj_wgt1, oproj_meta0, oproj_meta1,
                      res_buf_0_local, res_buf_1_local, gamma_ffn_local,
                      work_token_offset, work_token_count, s_norm2_q, s_norm2_sc);
    stage_ffn_store(s_norm2_q, s_norm2_sc,
                    gateup_wgt0, gateup_wgt1, gateup_meta0, gateup_meta1,
                    down_wgt0, down_wgt1, down_meta0, down_meta1, res_buf_1_local,
                    act_out, work_token_offset, work_token_count);
}
