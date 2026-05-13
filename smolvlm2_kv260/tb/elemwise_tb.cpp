#include <cstdio>

#include "split_tb_common.h"

namespace {

constexpr int kSeqLen = 1;
constexpr int kQkvWords = (kSeqLen * N_QKV) / RES_PACK;
constexpr int kQWords = (kSeqLen * C) / RES_PACK;
constexpr int kKvWords = (kSeqLen * H_KV * D_HEAD) / RES_PACK;
constexpr int kGateupWords = (kSeqLen * N_FFN_GATEUP) / RES_PACK;
constexpr int kFfnActWords = (kSeqLen * FFN_DIM) / ACT_PACK;
constexpr int kScaleWords = (kSeqLen + 31) / 32;

AXI256 in_qkv[kQkvWords];
AXI256 out0[kFfnActWords > kQWords ? kFfnActWords : kQWords];
AXI256 out1[kKvWords];
AXI256 out2[kKvWords];
AXI256 scale_out[kScaleWords];
AXI256 gateup_i32[kGateupWords];

} // namespace

int main() {
    std::printf("=== elemwise_tb ===\n");
    int total_errors = 0;

    fill_i32_words(in_qkv, kSeqLen, N_QKV, (INT32)0);
    clear_words(out0, kQWords);
    clear_words(out1, kKvWords);
    clear_words(out2, kKvWords);
    smolvlm2_elemwise_core(in_qkv, out0, out1, out2, scale_out, kSeqLen, 0, ELEMWISE_ROPE_QK_PACK);
    for (int i = 0; i < kQWords; ++i) {
        if (out0[i] != 0) {
            ++total_errors;
        }
    }
    for (int i = 0; i < kKvWords; ++i) {
        if (out1[i] != 0 || out2[i] != 0) {
            ++total_errors;
        }
    }

    fill_i32_words(gateup_i32, kSeqLen, N_FFN_GATEUP, (INT32)0);
    clear_words(out0, kFfnActWords);
    clear_words(scale_out, kScaleWords);
    smolvlm2_elemwise_core(gateup_i32, out0, out1, out2, scale_out, kSeqLen, 0, ELEMWISE_SILU_EM_QUANT);
    for (int i = 0; i < kFfnActWords; ++i) {
        if (out0[i] != 0) {
            ++total_errors;
        }
    }
    if (unpack_scale_byte(scale_out, 0) != 1) {
        ++total_errors;
    }

    std::printf("=== elemwise_tb: %s (%d errors) ===\n",
                total_errors == 0 ? "PASS" : "FAIL", total_errors);
    return total_errors;
}
