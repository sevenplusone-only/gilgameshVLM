#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "decoder_kernel.h"

static const int ACT_BUF_WORDS = (MAX_L * C) / 32;
static AXI256 ddr_act_ping[ACT_BUF_WORDS];
static AXI256 ddr_act_pong[ACT_BUF_WORDS];
static AXI256 ddr_act_out[ACT_BUF_WORDS];

static const int WGT_HALF_WORDS = 4096 * 128;
static AXI256 ddr_wgt_half0[WGT_HALF_WORDS];
static AXI256 ddr_wgt_half1[WGT_HALF_WORDS];

static const int META_WORDS = WGT_HALF_WORDS / 8;
static AXI256 ddr_meta_half0[META_WORDS];
static AXI256 ddr_meta_half1[META_WORDS];

static const int KV_WORDS = (H_KV * MAX_SEQ * D_HEAD) / (32 * 2);
static AXI256 ddr_k_cache[KV_WORDS];
static AXI256 ddr_v_cache[KV_WORDS];

static AXI256 ddr_gamma_attn[NUM_LAYERS * (C / 32)];
static AXI256 ddr_gamma_ffn[NUM_LAYERS * (C / 32)];

static void fill_test_data(int seq_len) {
    for (int v = 0; v < ACT_BUF_WORDS && v < (seq_len * C / 32); ++v) {
        AXI256 word = 0;
        for (int b = 0; b < 32; ++b) {
            word.range(b * 8 + 7, b * 8) = (ap_uint<8>)(INT8)1;
        }
        ddr_act_ping[v] = word;
    }

    for (int row = 0; row < NUM_LAYERS; ++row) {
        for (int v = 0; v < C / 32; ++v) {
            AXI256 word = 0;
            for (int b = 0; b < 32; ++b) {
                word.range(b * 8 + 7, b * 8) = (ap_uint<8>)(INT8)64;
            }
            ddr_gamma_attn[row * (C / 32) + v] = word;
            ddr_gamma_ffn[row * (C / 32) + v] = word;
        }
    }

    for (int v = 0; v < WGT_HALF_WORDS; ++v) {
        AXI256 word = 0;
        for (int b = 0; b < 64; ++b) {
            word.range(b * 4 + 3, b * 4) = (ap_uint<4>)8;
        }
        ddr_wgt_half0[v] = word;
        ddr_wgt_half1[v] = word;
    }

    for (int v = 0; v < META_WORDS; ++v) {
        AXI256 word = 0;
        for (int b = 0; b < 16; ++b) {
            word.range(b * 16 + 7, b * 16) = (ap_uint<8>)(INT8)1;
            word.range(b * 16 + 15, b * 16 + 8) = (ap_uint<8>)(INT8)8;
        }
        ddr_meta_half0[v] = word;
        ddr_meta_half1[v] = word;
    }

    std::printf("[TB] DDR test data filled (seq_len=%d)\n", seq_len);
}

static int verify_output(int seq_len) {
    int errors = 0;
    for (int v = 0; v < seq_len * C / 32 && v < ACT_BUF_WORDS; ++v) {
        AXI256 out = ddr_act_out[v];
        for (int b = 0; b < 32; ++b) {
            const INT8 val = (INT8)(int)out.range(b * 8 + 7, b * 8).to_int();
            if (std::abs((int)val - 1) > 4) {
                if (errors < 10) {
                    std::printf("[TB] MISMATCH at word=%d byte=%d: got %d expected ~1\n",
                                v, b, (int)val);
                }
                errors++;
            }
        }
    }
    return errors;
}

int main() {
    std::printf("=== SmolVLM2 Decoder Core HLS Testbench ===\n");

    int total_errors = 0;

    {
        const int seq_len = 4;
        const int kv_len = seq_len;
        const int pos_start = 0;
        const int exec_mode = 1;
        const int token_tile_offset = 0;
        const int token_tile_size = seq_len;
        const int layer_id = 0;
        const int use_ping = 1;
        const int wgt_offset = 0;
        const int meta_offset = 0;
        const int causal = 1;

        fill_test_data(seq_len);

        std::printf("\n[TB] === Test 1: Prefill seq_len=%d ===\n", seq_len);

        smolvlm2_decoder_core(
            ddr_act_ping, ddr_act_pong, ddr_act_out,
            ddr_wgt_half0, ddr_wgt_half1,
            ddr_meta_half0, ddr_meta_half1,
            ddr_k_cache, ddr_v_cache,
            ddr_gamma_attn, ddr_gamma_ffn,
            seq_len, kv_len, pos_start, exec_mode,
            token_tile_offset, token_tile_size,
            layer_id, use_ping,
            wgt_offset, meta_offset,
            causal, H_Q, H_KV
        );

        const int e = verify_output(seq_len);
        std::printf("[TB] Test 1: %s (%d errors in %d values)\n",
                    e == 0 ? "PASS" : "FAIL", e, seq_len * C);
        total_errors += e;
    }

    {
        const int seq_len = 1;
        const int kv_len = 5;
        const int pos_start = 4;
        const int exec_mode = 0;
        const int token_tile_offset = 0;
        const int token_tile_size = 1;
        const int layer_id = 0;
        const int use_ping = 1;
        const int wgt_offset = 0;
        const int meta_offset = 0;
        const int causal = 1;

        fill_test_data(seq_len);

        std::printf("\n[TB] === Test 2: Decode seq_len=1, kv_len=5 ===\n");

        smolvlm2_decoder_core(
            ddr_act_ping, ddr_act_pong, ddr_act_out,
            ddr_wgt_half0, ddr_wgt_half1,
            ddr_meta_half0, ddr_meta_half1,
            ddr_k_cache, ddr_v_cache,
            ddr_gamma_attn, ddr_gamma_ffn,
            seq_len, kv_len, pos_start, exec_mode,
            token_tile_offset, token_tile_size,
            layer_id, use_ping,
            wgt_offset, meta_offset,
            causal, H_Q, H_KV
        );

        const int e = verify_output(seq_len);
        std::printf("[TB] Test 2: %s (%d errors in %d values)\n",
                    e == 0 ? "PASS" : "FAIL", e, seq_len * C);
        total_errors += e;
    }

    std::printf("\n=== TOTAL: %s (%d errors) ===\n",
                total_errors == 0 ? "ALL PASS" : "FAILED", total_errors);
    return total_errors;
}
