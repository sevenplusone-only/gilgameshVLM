#include <cstdio>

#include "split_tb_common.h"

namespace {

constexpr int kSeqLen = 1;
constexpr int kQWords = (kSeqLen * C) / RES_PACK;
constexpr int kKvWords = (kSeqLen * H_KV * D_HEAD) / RES_PACK;
constexpr int kActWords = (kSeqLen * C) / ACT_PACK;
constexpr int kScaleWords = (kSeqLen + 31) / 32;
constexpr int kCacheWords = (H_KV * MAX_SEQ * D_HEAD) / (32 * 2);

AXI256 q_i32[kQWords];
AXI256 k_i32[kKvWords];
AXI256 v_i32[kKvWords];
AXI256 k_cache[kCacheWords];
AXI256 v_cache[kCacheWords];
AXI256 act_out[kActWords];
AXI256 scale_out[kScaleWords];

} // namespace

int main() {
    std::printf("=== attention_tb ===\n");
    int total_errors = 0;

    fill_i32_words(q_i32, kSeqLen, C, (INT32)0);
    fill_i32_words(k_i32, kSeqLen, H_KV * D_HEAD, (INT32)0);
    fill_i32_words(v_i32, kSeqLen, H_KV * D_HEAD, (INT32)0);
    clear_words(k_cache, kCacheWords);
    clear_words(v_cache, kCacheWords);
    clear_words(act_out, kActWords);
    clear_words(scale_out, kScaleWords);

    smolvlm2_attention_core(
        q_i32,
        k_i32,
        v_i32,
        k_cache,
        v_cache,
        act_out,
        scale_out,
        0,
        1,
        kSeqLen,
        0
    );

    for (int i = 0; i < kActWords; ++i) {
        if (act_out[i] != 0) {
            ++total_errors;
        }
    }
    if (unpack_scale_byte(scale_out, 0) != 1) {
        ++total_errors;
    }

    std::printf("=== attention_tb: %s (%d errors) ===\n",
                total_errors == 0 ? "PASS" : "FAIL", total_errors);
    return total_errors;
}
