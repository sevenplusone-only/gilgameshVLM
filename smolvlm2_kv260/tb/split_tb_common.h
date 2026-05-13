#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>

#include "approx_math.h"
#include "decoder_kernel.h"

static inline AXI256 make_byte_word(INT8 value) {
    AXI256 word = 0;
    for (int i = 0; i < 32; ++i) {
        word.range(i * 8 + 7, i * 8) = (ap_uint<8>)value;
    }
    return word;
}

static inline AXI256 make_i32_word(INT32 value) {
    AXI256 word = 0;
    for (int i = 0; i < RES_PACK; ++i) {
        word.range(i * 32 + 31, i * 32) = (ap_uint<32>)value;
    }
    return word;
}

static inline void clear_words(AXI256 *buf, int words) {
    for (int i = 0; i < words; ++i) {
        buf[i] = 0;
    }
}

static inline void fill_act_bytes(AXI256 *buf, int rows, int cols, INT8 value) {
    const int words = (rows * cols) / ACT_PACK;
    for (int i = 0; i < words; ++i) {
        buf[i] = make_byte_word(value);
    }
}

static inline void fill_gamma_rows(AXI256 *buf, int rows, INT8 value) {
    for (int r = 0; r < rows * GAMMA_WORDS_C; ++r) {
        buf[r] = make_byte_word(value);
    }
}

static inline void fill_i32_words(AXI256 *buf, int rows, int cols, INT32 value) {
    const int words = (rows * cols) / RES_PACK;
    for (int i = 0; i < words; ++i) {
        buf[i] = make_i32_word(value);
    }
}

static inline void fill_w4_weights(AXI256 *half0, AXI256 *half1, int words, ap_uint<4> nibble) {
    for (int i = 0; i < words; ++i) {
        AXI256 word = 0;
        for (int b = 0; b < 64; ++b) {
            word.range(b * 4 + 3, b * 4) = nibble;
        }
        half0[i] = word;
        half1[i] = word;
    }
}

static inline void fill_meta_words(
    AXI256 *half0,
    AXI256 *half1,
    int     words,
    INT8    scale,
    INT8    zero_point
) {
    for (int i = 0; i < words; ++i) {
        AXI256 word = 0;
        for (int b = 0; b < 16; ++b) {
            word.range(b * 16 + 7, b * 16) = (ap_uint<8>)scale;
            word.range(b * 16 + 15, b * 16 + 8) = (ap_uint<8>)zero_point;
        }
        half0[i] = word;
        half1[i] = word;
    }
}

static inline INT8 unpack_act_byte(const AXI256 *buf, int row, int col, int cols) {
    const int linear = row * cols + col;
    const AXI256 word = buf[linear / ACT_PACK];
    return (INT8)word.range((linear % ACT_PACK) * 8 + 7, (linear % ACT_PACK) * 8);
}

static inline INT8 unpack_scale_byte(const AXI256 *buf, int row) {
    const AXI256 word = buf[row / 32];
    return (INT8)word.range((row % 32) * 8 + 7, (row % 32) * 8);
}

static inline INT32 unpack_i32_value(const AXI256 *buf, int row, int col, int cols) {
    const int linear = row * cols + col;
    const AXI256 word = buf[linear / RES_PACK];
    return (INT32)word.range((linear % RES_PACK) * 32 + 31, (linear % RES_PACK) * 32);
}

static inline void reference_constant_rmsnorm(
    INT8  input_q,
    INT8  gamma_q,
    INT8 &out_q,
    INT8 &scale_q
) {
    const INT32 x = ((INT32)input_q) << 8;
    const INT43 sq_sum = (INT43)C * (INT43)((ap_int<32>)x * x);
    ap_uint<32> rms2_q16 = (ap_uint<32>)((sq_sum + (INT43)(C / 2)) / (INT43)C);
    if (rms2_q16 == 0) {
        rms2_q16 = 1;
    }
    const INT32 rms_inv_q23 = (INT32)approx_rsqrt_q15(rms2_q16) << 8;
    const INT32 normed = (INT32)(((INT43)x * rms_inv_q23) >> 15);
    const INT32 scaled = (INT32)((ap_int<32>)normed * gamma_q >> 6);
    INT32 absmax = scaled < 0 ? (INT32)(-scaled) : scaled;
    scale_q = (INT8)(absmax / 127 + 1);
    out_q = (INT8)(scaled / (INT32)scale_q);
}

static inline int compare_act_buffers(
    const AXI256 *lhs,
    const AXI256 *rhs,
    int           rows,
    int           cols,
    int           tolerance,
    const char   *tag
) {
    int errors = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int a = (int)unpack_act_byte(lhs, r, c, cols);
            const int b = (int)unpack_act_byte(rhs, r, c, cols);
            if (std::abs(a - b) > tolerance) {
                if (errors < 8) {
                    std::printf("[%s] mismatch row=%d col=%d lhs=%d rhs=%d\n", tag, r, c, a, b);
                }
                ++errors;
            }
        }
    }
    return errors;
}
