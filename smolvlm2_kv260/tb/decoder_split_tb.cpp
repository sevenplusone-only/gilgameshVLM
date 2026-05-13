#include <cstdio>

#include "split_tb_common.h"

namespace {

constexpr int kActBufWords = (MAX_L * C) / ACT_PACK;
constexpr int kWgtHalfWords = 4096 * 128;
constexpr int kMetaWords = kWgtHalfWords / 8;
constexpr int kKvWords = (H_KV * MAX_SEQ * D_HEAD) / (32 * 2);

AXI256 act_ping[kActBufWords];
AXI256 act_pong[kActBufWords];
AXI256 mono_act_out[kActBufWords];
AXI256 split_act_out[kActBufWords];

AXI256 wgt_half0[kWgtHalfWords];
AXI256 wgt_half1[kWgtHalfWords];
AXI256 meta_half0[kMetaWords];
AXI256 meta_half1[kMetaWords];

AXI256 mono_k_cache[kKvWords];
AXI256 mono_v_cache[kKvWords];
AXI256 split_k_cache[kKvWords];
AXI256 split_v_cache[kKvWords];

AXI256 gamma_attn[NUM_LAYERS * GAMMA_WORDS_C];
AXI256 gamma_ffn[NUM_LAYERS * GAMMA_WORDS_C];

void fill_test_data(int seq_len) {
    fill_act_bytes(act_ping, seq_len, C, (INT8)1);
    fill_act_bytes(act_pong, seq_len, C, (INT8)1);
    fill_gamma_rows(gamma_attn, NUM_LAYERS, (INT8)64);
    fill_gamma_rows(gamma_ffn, NUM_LAYERS, (INT8)64);
    fill_w4_weights(wgt_half0, wgt_half1, kWgtHalfWords, (ap_uint<4>)9);
    fill_meta_words(meta_half0, meta_half1, kMetaWords, (INT8)1, (INT8)8);
    clear_words(mono_act_out, kActBufWords);
    clear_words(split_act_out, kActBufWords);
    clear_words(mono_k_cache, kKvWords);
    clear_words(mono_v_cache, kKvWords);
    clear_words(split_k_cache, kKvWords);
    clear_words(split_v_cache, kKvWords);
}

int run_case(int seq_len, int kv_len, int pos_start, int exec_mode) {
    const int token_tile_offset = 0;
    const int token_tile_size = seq_len;
    const int layer_id = 0;
    const int use_ping = 1;
    const int wgt_offset = 0;
    const int meta_offset = 0;
    const int causal = 1;

    fill_test_data(seq_len);

    smolvlm2_decoder_core(
        act_ping, act_pong, mono_act_out,
        wgt_half0, wgt_half1,
        meta_half0, meta_half1,
        mono_k_cache, mono_v_cache,
        gamma_attn, gamma_ffn,
        seq_len, kv_len, pos_start, exec_mode,
        token_tile_offset, token_tile_size,
        layer_id, use_ping,
        wgt_offset, meta_offset,
        causal, H_Q, H_KV
    );

    smolvlm2_decoder_split_wrapper(
        act_ping, act_pong, split_act_out,
        wgt_half0, wgt_half1,
        meta_half0, meta_half1,
        split_k_cache, split_v_cache,
        gamma_attn, gamma_ffn,
        seq_len, kv_len, pos_start, exec_mode,
        token_tile_offset, token_tile_size,
        layer_id, use_ping,
        wgt_offset, meta_offset,
        causal, H_Q, H_KV
    );

    return compare_act_buffers(mono_act_out, split_act_out, seq_len, C, 4, "decoder_split_tb");
}

} // namespace

int main() {
    std::printf("=== decoder_split_tb ===\n");
    int total_errors = 0;

    total_errors += run_case(4, 4, 0, 1);
    total_errors += run_case(1, 5, 4, 0);

    std::printf("=== decoder_split_tb: %s (%d errors) ===\n",
                total_errors == 0 ? "PASS" : "FAIL", total_errors);
    return total_errors;
}
