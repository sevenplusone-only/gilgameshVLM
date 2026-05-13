#pragma once

#include "common.h"
#include "unified_w4a8_gemm.h"
#include "approx_math.h"

static inline void pack_mul_2int8(
    INT8   w_lo,
    INT8   w_hi,
    INT8   act,
    INT16 &res_lo,
    INT16 &res_hi
) {
#pragma HLS INLINE
#pragma HLS PIPELINE
    pack_mul_2int8_shared(w_lo, w_hi, act, res_lo, res_hi);
}

static inline void dequant_w4_group(
    WgtPack wgt_pack,
    INT8    scale,
    INT8    zp,
    INT8    out[K_UNROLL]
) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=out complete
    dequant_w4_group_shared(wgt_pack, scale, zp, out);
}

static inline INT8 gamma_packed_get(
    const AXI256 gamma[C / GAMMA_PACK],
    int          c_idx
) {
#pragma HLS INLINE
    return packed_byte_get(gamma[c_idx / GAMMA_PACK], c_idx % GAMMA_PACK);
}

static inline void w4a8_mac_unit(
    INT8  act[TILE_M][K_UNROLL],
    INT8  wgt[TILE_N][K_UNROLL],
    INT32 psum[TILE_M][TILE_N]
) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=act complete dim=1
#pragma HLS ARRAY_PARTITION variable=act complete dim=2
#pragma HLS ARRAY_PARTITION variable=wgt cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wgt complete dim=2
#pragma HLS ARRAY_PARTITION variable=psum complete dim=1
#pragma HLS ARRAY_PARTITION variable=psum cyclic factor=4 dim=2

    for (int m = 0; m < TILE_M; ++m) {
#pragma HLS UNROLL
        for (int n = 0; n < TILE_N; n += 2) {
#pragma HLS UNROLL factor=2
            INT32 acc0 = psum[m][n];
            INT32 acc1 = psum[m][n + 1];
            for (int k = 0; k < K_UNROLL; ++k) {
#pragma HLS UNROLL
                INT16 r0, r1;
                pack_mul_2int8_shared(wgt[n][k], wgt[n + 1][k], act[m][k], r0, r1);
                acc0 += (INT32)r0;
                acc1 += (INT32)r1;
            }
            psum[m][n]     = acc0;
            psum[m][n + 1] = acc1;
        }
    }
}

static void rmsnorm_quant(
    hls::stream<INT32> &in_s,
    const AXI256        gamma[C / GAMMA_PACK],
    hls::stream<INT8>  &out_s,
    hls::stream<INT8>  &scale_s,
    int                 seq_len
) {
#pragma HLS INLINE off
    static INT32 buf[C];
    static INT32 norm_buf[C];
#pragma HLS BIND_STORAGE variable=buf type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=norm_buf type=ram_2p impl=bram

    for (int t = 0; t < seq_len; ++t) {
        INT43 sq_sum = 0;

    PASS1:
        for (int c = 0; c < C; ++c) {
#pragma HLS PIPELINE II=1
            const INT32 x = in_s.read();
            buf[c] = x;
            sq_sum += (INT43)((ap_int<32>)x * x);
        }

        ap_uint<32> rms2_q16 = (ap_uint<32>)((sq_sum + (INT43)(C / 2)) / (INT43)C);
        if (rms2_q16 == 0) {
            rms2_q16 = 1;
        }
        const INT32 rms_inv_q23 = (INT32)approx_rsqrt_q15(rms2_q16) << 8;

        INT32 absmax = 0;
    PASS3:
        for (int c = 0; c < C; ++c) {
#pragma HLS PIPELINE II=1
            const INT32 normed = (INT32)(((INT43)buf[c] * rms_inv_q23) >> 15);
            const INT8 gamma_val = gamma_packed_get(gamma, c);
            const INT32 scaled = (INT32)((ap_int<32>)normed * gamma_val >> 6);
            norm_buf[c] = scaled;

            INT32 abval = scaled;
            if (scaled < 0) {
                abval = (INT32)(-scaled);
            }
            if (abval > absmax) {
                absmax = abval;
            }
        }

        INT8 tok_scale = (INT8)(absmax / 127 + 1);
        scale_s.write(tok_scale);

    PASS4:
        for (int c = 0; c < C; ++c) {
#pragma HLS PIPELINE II=1
            const INT8 q = (INT8)(norm_buf[c] / (INT32)tok_scale);
            out_s.write(q);
        }
    }
}

inline void w4a8_gemm(
    hls::stream<INT8>  &act_s,
    hls::stream<INT8>  &act_scale_s,
    const AXI256       *wgt_half0,
    const AXI256       *wgt_half1,
    const AXI256       *meta_half0,
    const AXI256       *meta_half1,
    hls::stream<INT32> &out_s,
    int                 M,
    int                 K,
    int                 N
) {
#pragma HLS INLINE off

    static ActVec act_buf[MAX_L][MAX_DEC_GEMM_K / K_UNROLL];
    INT8 tok_scales[MAX_L];
#pragma HLS BIND_STORAGE variable=act_buf type=ram_t2p impl=uram
#pragma HLS BIND_STORAGE variable=tok_scales type=ram_2p impl=lutram

    const int k_grps = K / GRP;

    for (int t = 0; t < M; ++t) {
#pragma HLS PIPELINE II=1
        tok_scales[t] = act_scale_s.read();
    }

    for (int t = 0; t < M; ++t) {
        for (int kg = 0; kg < k_grps; ++kg) {
            ActVec packed;
            packed.bits = 0;
            for (int k = 0; k < K_UNROLL; ++k) {
#pragma HLS PIPELINE II=1
                HLS_LOOP_TRIPCOUNT(960, 2560);
                actvec_set(packed, k, act_s.read());
            }
            act_buf[t][kg] = packed;
        }
    }

    const int n_tiles = (N + TILE_N - 1) / TILE_N;

    for (int nt = 0; nt < n_tiles; ++nt) {
        HLS_LOOP_TRIPCOUNT(1, 200);
        const int n_base = nt * TILE_N;
        const int n_len = (n_base + TILE_N <= N) ? TILE_N : (N - n_base);

        for (int mt = 0; mt < M; mt += TILE_M) {
            HLS_LOOP_TRIPCOUNT(1, 256);
            const int m_len = (mt + TILE_M <= M) ? TILE_M : (M - mt);

            INT32 psum[TILE_M][TILE_N];
#pragma HLS ARRAY_PARTITION variable=psum complete dim=1
#pragma HLS ARRAY_PARTITION variable=psum cyclic factor=4 dim=2

            for (int m = 0; m < TILE_M; ++m) {
#pragma HLS UNROLL
                for (int n = 0; n < TILE_N; ++n) {
#pragma HLS UNROLL
                    psum[m][n] = 0;
                }
            }

            for (int kg = 0; kg < k_grps; ++kg) {
                const int k_base = kg * GRP;
                INT8 wgt_dq[TILE_N][K_UNROLL];
                INT8 act_tile[TILE_M][K_UNROLL];
#pragma HLS ARRAY_PARTITION variable=wgt_dq cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wgt_dq complete dim=2
#pragma HLS ARRAY_PARTITION variable=act_tile complete dim=1
#pragma HLS ARRAY_PARTITION variable=act_tile complete dim=2

                for (int n = 0; n < TILE_N; ++n) {
#pragma HLS UNROLL
                    for (int k = 0; k < K_UNROLL; ++k) {
#pragma HLS UNROLL
                        wgt_dq[n][k] = 0;
                    }
                }

                for (int n = 0; n < n_len; ++n) {
#pragma HLS PIPELINE II=1
                    int gn = n_base + n;
                    int wgt_off = gn * k_grps + kg;
                    int meta_off = wgt_off;
                    const int row_half = N >> 1;
                    const bool use_half1 = gn >= row_half;
                    if (use_half1) {
                        wgt_off = (gn - row_half) * k_grps + kg;
                        meta_off = wgt_off;
                    }

                    const AXI256 raw_w = use_half1 ? wgt_half1[wgt_off >> 1] : wgt_half0[wgt_off >> 1];
                    const AXI256 raw_m = use_half1 ? meta_half1[meta_off >> 4] : meta_half0[meta_off >> 4];

                    WgtPack wpack = ((wgt_off & 1) == 0) ? raw_w.range(127, 0) : raw_w.range(255, 128);

                    const int meta_shift = (meta_off & 15) * 16;
                    const INT8 sc = (INT8)raw_m.range(meta_shift + 7, meta_shift);
                    const INT8 zp = (INT8)raw_m.range(meta_shift + 15, meta_shift + 8);

                    dequant_w4_group(wpack, sc, zp, wgt_dq[n]);
                }

                for (int m = 0; m < TILE_M; ++m) {
#pragma HLS UNROLL
                    ActVec packed;
                    packed.bits = 0;
                    if (m < m_len) {
                        packed = act_buf[mt + m][kg];
                    }
                    for (int k = 0; k < K_UNROLL; ++k) {
#pragma HLS UNROLL
                        act_tile[m][k] = (m < m_len) ? actvec_get(packed, k) : (INT8)0;
                    }
                }

                w4a8_mac_unit(act_tile, wgt_dq, psum);
            }

            for (int m = 0; m < m_len; ++m) {
                for (int n = 0; n < n_len; ++n) {
#pragma HLS PIPELINE II=1
                    out_s.write((INT32)psum[m][n] * (INT32)tok_scales[mt + m]);
                }
            }
        }
    }
}
