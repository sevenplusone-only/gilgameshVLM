#include "decoder_kernel.h"

#include "w4a8_gemm.h"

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

static void read_hidden_token(
    const AXI256       *act_in,
    int                 token_index,
    hls::stream<INT32> &raw_hidden
) {
#pragma HLS INLINE off
    for (int c = 0; c < C; c += 32) {
#pragma HLS PIPELINE II=1
        const int src_word = (token_index * C + c) / 32;
        const AXI256 word = act_in[src_word];
        for (int b = 0; b < 32; ++b) {
#pragma HLS UNROLL
            raw_hidden.write((INT32)((INT8)word.range(b * 8 + 7, b * 8)) << 8);
        }
    }
}

static void write_logits(
    hls::stream<INT32> &lm_out,
    AXI256             *lmhead_out
) {
#pragma HLS INLINE off
    const int lm_vecs = VOCAB / 8;
    for (int v = 0; v < lm_vecs; ++v) {
#pragma HLS PIPELINE II=1
        AXI256 word = 0;
        for (int b = 0; b < 8; ++b) {
#pragma HLS UNROLL
            const INT32 val = lm_out.read();
            word.range(b * 32 + 31, b * 32) = (ap_uint<32>)val;
        }
        lmhead_out[v] = word;
    }
}

extern "C" void smolvlm2_lmhead_kernel(
    const AXI256 *act_in,
    const AXI256 *gamma_final,
    const AXI256 *lmhead_wgt,
    const AXI256 *lmhead_meta,
    AXI256       *lmhead_out,
    int           seq_len,
    int           token_index,
    int           gamma_row_index
) {
#pragma HLS INTERFACE m_axi port=act_in      bundle=gmem_ai offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=gamma_final bundle=gmem_gf offset=slave max_read_burst_length=4
#pragma HLS INTERFACE m_axi port=lmhead_wgt  bundle=gmem_lw offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=lmhead_meta bundle=gmem_lm offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=lmhead_out  bundle=gmem_lo offset=slave max_write_burst_length=16

#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=token_index
#pragma HLS INTERFACE s_axilite port=gamma_row_index
#pragma HLS INTERFACE s_axilite port=return

    AXI256 gamma_buf[C / GAMMA_PACK];
#pragma HLS BIND_STORAGE variable=gamma_buf type=ram_2p impl=lutram

    int clamped_token = token_index;
    if (clamped_token < 0) {
        clamped_token = 0;
    } else if (clamped_token >= seq_len) {
        clamped_token = seq_len - 1;
    }

    load_gamma_row(gamma_final, gamma_row_index, gamma_buf);

    hls::stream<INT32> s_lm_raw("s_lm_raw");
    hls::stream<INT8>  s_lm_q("s_lm_q");
    hls::stream<INT8>  s_lm_sc("s_lm_sc");
    hls::stream<INT32> s_lm_out("s_lm_out");
#pragma HLS STREAM variable=s_lm_raw depth=FIFO_D
#pragma HLS STREAM variable=s_lm_q   depth=FIFO_D
#pragma HLS STREAM variable=s_lm_sc  depth=FIFO_D
#pragma HLS STREAM variable=s_lm_out depth=64

    const int lmhead_half_wgt_axi = (VOCAB / 2) * (C / 2) / 32;
    const int lmhead_half_meta_axi = (VOCAB / 2) * (C / GRP) * 2 / 32;
    const AXI256 *lmhead_wgt_hi = lmhead_wgt + lmhead_half_wgt_axi;
    const AXI256 *lmhead_meta_hi = lmhead_meta + lmhead_half_meta_axi;

    read_hidden_token(act_in, clamped_token, s_lm_raw);
    rmsnorm_quant(s_lm_raw, gamma_buf, s_lm_q, s_lm_sc, 1);
    w4a8_gemm(s_lm_q, s_lm_sc,
              lmhead_wgt, lmhead_wgt_hi,
              lmhead_meta, lmhead_meta_hi,
              s_lm_out,
              1, C, VOCAB);
    write_logits(s_lm_out, lmhead_out);
}
