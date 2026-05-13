#include <cstdio>

#include "split_tb_common.h"

namespace {

constexpr int kSeqLen = 4;
constexpr int kActWords = (kSeqLen * C) / ACT_PACK;
constexpr int kResidualWords = kSeqLen * RES_WORDS_C;
constexpr int kScaleWords = (kSeqLen + 31) / 32;

AXI256 act_ping[kActWords];
AXI256 act_pong[kActWords];
AXI256 residual_buf[kResidualWords];
AXI256 delta_buf[kResidualWords];
AXI256 gamma_attn[NUM_LAYERS * GAMMA_WORDS_C];
AXI256 gamma_ffn[NUM_LAYERS * GAMMA_WORDS_C];
AXI256 gamma_all[NUM_LAYERS * 2 * GAMMA_WORDS_C];
AXI256 act_out[kActWords];
AXI256 scale_out[kScaleWords];
AXI256 residual_buf_compact[kResidualWords];
AXI256 act_out_compact[kActWords];
AXI256 scale_out_compact[kScaleWords];

int verify_constant_output(INT8 expected) {
    int errors = 0;
    for (int r = 0; r < kSeqLen; ++r) {
        for (int c = 0; c < C; ++c) {
            const INT8 got = unpack_act_byte(act_out, r, c, C);
            if (got != expected) {
                if (errors < 8) {
                    std::printf("[residual_norm_tb] output mismatch row=%d col=%d got=%d exp=%d\n",
                                r, c, (int)got, (int)expected);
                }
                ++errors;
            }
        }
    }
    return errors;
}

} // namespace

int main() {
    std::printf("=== residual_norm_tb ===\n");
    int total_errors = 0;

    fill_act_bytes(act_ping, kSeqLen, C, (INT8)1);
    fill_act_bytes(act_pong, kSeqLen, C, (INT8)2);
    fill_gamma_rows(gamma_attn, NUM_LAYERS, (INT8)64);
    fill_gamma_rows(gamma_ffn, NUM_LAYERS, (INT8)64);
    clear_words(act_out, kActWords);
    clear_words(scale_out, kScaleWords);
    clear_words(act_out_compact, kActWords);
    clear_words(scale_out_compact, kScaleWords);
    clear_words(residual_buf_compact, kResidualWords);

    for (int layer = 0; layer < NUM_LAYERS; ++layer) {
        for (int i = 0; i < GAMMA_WORDS_C; ++i) {
            gamma_all[(layer * 2 + 0) * GAMMA_WORDS_C + i] = gamma_attn[layer * GAMMA_WORDS_C + i];
            gamma_all[(layer * 2 + 1) * GAMMA_WORDS_C + i] = gamma_ffn[layer * GAMMA_WORDS_C + i];
        }
    }

    smolvlm2_residual_norm_core(
        act_ping, act_pong, residual_buf, delta_buf,
        gamma_attn, gamma_ffn, act_out, scale_out,
        kSeqLen, 0, kSeqLen, 0, 1, RESNORM_LOAD_IN
    );
    smolvlm2_residual_norm_core(
        act_ping, act_pong, residual_buf, delta_buf,
        gamma_attn, gamma_ffn, act_out, scale_out,
        kSeqLen, 0, kSeqLen, 0, 1, RESNORM_STORE_OUT
    );
    smolvlm2_residual_norm_compact_core(
        act_ping, residual_buf_compact, delta_buf,
        gamma_all, act_out_compact, scale_out_compact,
        kSeqLen, 0, kSeqLen, 0, RESNORM_LOAD_IN
    );
    smolvlm2_residual_norm_compact_core(
        act_ping, residual_buf_compact, delta_buf,
        gamma_all, act_out_compact, scale_out_compact,
        kSeqLen, 0, kSeqLen, 0, RESNORM_STORE_OUT
    );
    total_errors += verify_constant_output((INT8)1);
    total_errors += compare_act_buffers(act_out, act_out_compact, kSeqLen, C, 0, "residual_compact_load_store");

    fill_i32_words(delta_buf, kSeqLen, C, (INT32)(5 << 8));
    smolvlm2_residual_norm_core(
        act_ping, act_pong, residual_buf, delta_buf,
        gamma_attn, gamma_ffn, act_out, scale_out,
        kSeqLen, 0, kSeqLen, 0, 1, RESNORM_ADD_ONLY
    );
    smolvlm2_residual_norm_core(
        act_ping, act_pong, residual_buf, delta_buf,
        gamma_attn, gamma_ffn, act_out, scale_out,
        kSeqLen, 0, kSeqLen, 0, 1, RESNORM_STORE_OUT
    );
    smolvlm2_residual_norm_compact_core(
        act_ping, residual_buf_compact, delta_buf,
        gamma_all, act_out_compact, scale_out_compact,
        kSeqLen, 0, kSeqLen, 0, RESNORM_ADD_ONLY
    );
    smolvlm2_residual_norm_compact_core(
        act_ping, residual_buf_compact, delta_buf,
        gamma_all, act_out_compact, scale_out_compact,
        kSeqLen, 0, kSeqLen, 0, RESNORM_STORE_OUT
    );
    total_errors += verify_constant_output((INT8)6);
    total_errors += compare_act_buffers(act_out, act_out_compact, kSeqLen, C, 0, "residual_compact_add_store");

    smolvlm2_residual_norm_core(
        act_ping, act_pong, residual_buf, delta_buf,
        gamma_attn, gamma_ffn, act_out, scale_out,
        kSeqLen, 0, kSeqLen, 0, 1, RESNORM_LOAD_IN
    );
    smolvlm2_residual_norm_core(
        act_ping, act_pong, residual_buf, delta_buf,
        gamma_attn, gamma_ffn, act_out, scale_out,
        kSeqLen, 0, kSeqLen, 0, 1, RESNORM_RMSNORM1
    );
    smolvlm2_residual_norm_compact_core(
        act_ping, residual_buf_compact, delta_buf,
        gamma_all, act_out_compact, scale_out_compact,
        kSeqLen, 0, kSeqLen, 0, RESNORM_LOAD_IN
    );
    smolvlm2_residual_norm_compact_core(
        act_ping, residual_buf_compact, delta_buf,
        gamma_all, act_out_compact, scale_out_compact,
        kSeqLen, 0, kSeqLen, 0, RESNORM_RMSNORM1
    );

    INT8 ref_q = 0;
    INT8 ref_scale = 0;
    reference_constant_rmsnorm((INT8)1, (INT8)64, ref_q, ref_scale);
    for (int r = 0; r < kSeqLen; ++r) {
        const INT8 scale = unpack_scale_byte(scale_out, r);
        if (scale != ref_scale) {
            std::printf("[residual_norm_tb] scale mismatch row=%d got=%d exp=%d\n",
                        r, (int)scale, (int)ref_scale);
            ++total_errors;
        }
        for (int c = 0; c < C; ++c) {
            const INT8 got = unpack_act_byte(act_out, r, c, C);
            if (got != ref_q) {
                if (total_errors < 12) {
                    std::printf("[residual_norm_tb] rms mismatch row=%d col=%d got=%d exp=%d\n",
                                r, c, (int)got, (int)ref_q);
                }
                ++total_errors;
                break;
            }
        }
    }
    total_errors += compare_act_buffers(act_out, act_out_compact, kSeqLen, C, 0, "residual_compact_rmsnorm");
    for (int r = 0; r < kSeqLen; ++r) {
        const INT8 scale_ref = unpack_scale_byte(scale_out, r);
        const INT8 scale_cmp = unpack_scale_byte(scale_out_compact, r);
        if (scale_ref != scale_cmp) {
            if (total_errors < 12) {
                std::printf("[residual_norm_tb] compact scale mismatch row=%d ref=%d got=%d\n",
                            r, (int)scale_ref, (int)scale_cmp);
            }
            ++total_errors;
        }
    }

    std::printf("=== residual_norm_tb: %s (%d errors) ===\n",
                total_errors == 0 ? "PASS" : "FAIL", total_errors);
    return total_errors;
}
