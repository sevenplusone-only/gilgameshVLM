#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "decoder_kernel.h"

static const int ACT_WORDS = (MAX_L * C) / 32;
static AXI256 ddr_act_in[ACT_WORDS];
static AXI256 ddr_gamma_ffn[NUM_LAYERS * (C / 32)];
static const int LM_WGT_WORDS = (C * VOCAB / 2) / 32;
static const int LM_META_WORDS = (C * VOCAB / GRP * 2) / 32;
static AXI256 ddr_lmhead_wgt[LM_WGT_WORDS];
static AXI256 ddr_lmhead_meta[LM_META_WORDS];
static AXI256 ddr_lmhead_out[VOCAB / 8];

static void fill_test_data(int seq_len) {
    const int act_words = (seq_len * C) / 32;
    for (int v = 0; v < act_words; ++v) {
        AXI256 word = 0;
        for (int b = 0; b < 32; ++b) {
            word.range(b * 8 + 7, b * 8) = (ap_uint<8>)(INT8)1;
        }
        ddr_act_in[v] = word;
    }

    for (int row = 0; row < NUM_LAYERS; ++row) {
        for (int v = 0; v < C / 32; ++v) {
            AXI256 word = 0;
            for (int b = 0; b < 32; ++b) {
                word.range(b * 8 + 7, b * 8) = (ap_uint<8>)(INT8)64;
            }
            ddr_gamma_ffn[row * (C / 32) + v] = word;
        }
    }

    for (int v = 0; v < LM_WGT_WORDS; ++v) {
        AXI256 word = 0;
        for (int b = 0; b < 64; ++b) {
            word.range(b * 4 + 3, b * 4) = (ap_uint<4>)8;
        }
        ddr_lmhead_wgt[v] = word;
    }

    for (int v = 0; v < LM_META_WORDS; ++v) {
        AXI256 word = 0;
        for (int b = 0; b < 16; ++b) {
            word.range(b * 16 + 7, b * 16) = (ap_uint<8>)(INT8)1;
            word.range(b * 16 + 15, b * 16 + 8) = (ap_uint<8>)(INT8)8;
        }
        ddr_lmhead_meta[v] = word;
    }
}

static int verify_logits_zero() {
    int errors = 0;
    for (int v = 0; v < VOCAB / 8; ++v) {
        const AXI256 word = ddr_lmhead_out[v];
        for (int b = 0; b < 8; ++b) {
            const int32_t val = (int32_t)word.range(b * 32 + 31, b * 32).to_int();
            if (val != 0) {
                if (errors < 10) {
                    std::printf("[TB] logit mismatch at vec=%d lane=%d: got %d expected 0\n",
                                v, b, val);
                }
                errors++;
            }
        }
    }
    return errors;
}

int main() {
    std::printf("=== SmolVLM2 LMHead HLS Testbench ===\n");
    fill_test_data(4);

    smolvlm2_lmhead_kernel(
        ddr_act_in,
        ddr_gamma_ffn,
        ddr_lmhead_wgt,
        ddr_lmhead_meta,
        ddr_lmhead_out,
        4,
        3,
        NUM_LAYERS - 1
    );

    const int errors = verify_logits_zero();
    std::printf("[TB] LMHead: %s (%d errors)\n", errors == 0 ? "PASS" : "FAIL", errors);
    return errors;
}
