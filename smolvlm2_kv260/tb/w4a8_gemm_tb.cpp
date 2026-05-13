#include <cstdio>

#include "split_tb_common.h"

namespace {

constexpr int kSeqLen = 1;
constexpr int kActWords = (kSeqLen * C) / ACT_PACK;
constexpr int kScaleWords = (kSeqLen + 31) / 32;
constexpr int kOutWords = (kSeqLen * N_QKV) / RES_PACK;
constexpr int kWgtWords = (C * N_QKV / 2) / (2 * 32);
constexpr int kMetaWords = (N_QKV * (C / GRP) * 2) / (2 * 32);

AXI256 act_in[kActWords];
AXI256 scale_in[kScaleWords];
AXI256 wgt_half0[kWgtWords];
AXI256 wgt_half1[kWgtWords];
AXI256 meta_half0[kMetaWords];
AXI256 meta_half1[kMetaWords];
AXI256 out_i32[kOutWords];
AXI256 wgt_all[kWgtWords * 2];
AXI256 meta_all[kMetaWords * 2];
AXI256 out_i32_compact[kOutWords];

} // namespace

int main() {
    std::printf("=== w4a8_gemm_tb ===\n");
    int total_errors = 0;

    fill_act_bytes(act_in, kSeqLen, C, (INT8)1);
    scale_in[0] = make_byte_word((INT8)1);
    fill_w4_weights(wgt_half0, wgt_half1, kWgtWords, (ap_uint<4>)9);
    fill_meta_words(meta_half0, meta_half1, kMetaWords, (INT8)16, (INT8)8);
    clear_words(out_i32, kOutWords);
    clear_words(out_i32_compact, kOutWords);

    for (int i = 0; i < kWgtWords; ++i) {
        wgt_all[i] = wgt_half0[i];
        wgt_all[kWgtWords + i] = wgt_half1[i];
    }
    for (int i = 0; i < kMetaWords; ++i) {
        meta_all[i] = meta_half0[i];
        meta_all[kMetaWords + i] = meta_half1[i];
    }

    smolvlm2_w4a8_gemm_core(
        act_in,
        scale_in,
        wgt_half0,
        wgt_half1,
        meta_half0,
        meta_half1,
        out_i32,
        kSeqLen,
        DEC_GEMM_QKV,
        0,
        0
    );

    smolvlm2_w4a8_gemm_compact_core(
        act_in,
        scale_in,
        wgt_all,
        meta_all,
        out_i32_compact,
        kSeqLen,
        DEC_GEMM_QKV,
        0,
        0,
        kWgtWords,
        kMetaWords
    );

    for (int n = 0; n < 32; ++n) {
        const INT32 got = unpack_i32_value(out_i32, 0, n, N_QKV);
        const INT32 got_compact = unpack_i32_value(out_i32_compact, 0, n, N_QKV);
        if (got != (INT32)C) {
            if (total_errors < 8) {
                std::printf("[w4a8_gemm_tb] output mismatch n=%d got=%d exp=%d\n",
                            n, (int)got, C);
            }
            ++total_errors;
        }
        if (got_compact != got) {
            if (total_errors < 8) {
                std::printf("[w4a8_gemm_tb] compact mismatch n=%d got=%d ref=%d\n",
                            n, (int)got_compact, (int)got);
            }
            ++total_errors;
        }
    }

    std::printf("=== w4a8_gemm_tb: %s (%d errors) ===\n",
                total_errors == 0 ? "PASS" : "FAIL", total_errors);
    return total_errors;
}
