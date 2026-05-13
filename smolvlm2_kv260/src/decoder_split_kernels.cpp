#include "decoder_kernel.h"

#include "act_quant.h"
#include "approx_math.h"
#include "rope.h"
#include "silu_gate.h"
#include "w4a8_gemm.h"

namespace {

static constexpr int kAttnTileTokens = 32;
static constexpr int kGqaRatio = H_Q / H_KV;

static inline INT16 exp_q15(INT32 x_scaled) {
#pragma HLS INLINE
    return approx_exp_q15(x_scaled);
}

static inline int scale_word_count(int rows) {
#pragma HLS INLINE
    return (rows + 31) / 32;
}

static inline int act_word_count(int rows, int cols) {
#pragma HLS INLINE
    return (rows * cols) / ACT_PACK;
}

static inline int i32_word_count(int rows, int cols) {
#pragma HLS INLINE
    return (rows * cols) / RES_PACK;
}

struct GemmWeightMeta {
    WgtPack wgt;
    INT8    scale;
    INT8    zero_point;
};

static inline ap_uint<128> axi_read_128_half_const(
    const AXI256 *base,
    int           half_idx
) {
#pragma HLS INLINE
    const AXI256 word = base[half_idx >> 1];
    return (half_idx & 1) == 0
        ? (ap_uint<128>)word.range(127, 0)
        : (ap_uint<128>)word.range(255, 128);
}

static inline void axi_write_128_half(
    AXI256       *base,
    int           half_idx,
    ap_uint<128>  value
) {
#pragma HLS INLINE
    const int word_idx = half_idx >> 1;
    AXI256 word = base[word_idx];
    if ((half_idx & 1) == 0) {
        word.range(127, 0) = value;
    } else {
        word.range(255, 128) = value;
    }
    base[word_idx] = word;
}

static inline int kv_cache_half_index(
    int head_id,
    int pos,
    int group
) {
#pragma HLS INLINE
    return head_id * MAX_SEQ * (D_HEAD / GRP) + pos * (D_HEAD / GRP) + group;
}

static inline void decoder_gemm_shape(
    int mode,
    int &K,
    int &N,
    int &wgt_sub_offset,
    int &meta_sub_offset
) {
#pragma HLS INLINE
    const int qkv_wgt_axi = (C * N_QKV / 2) / (2 * 32);
    const int qkv_meta_axi = (N_QKV * (C / GRP) * 2) / (2 * 32);
    const int oproj_wgt_axi = (C * C / 2) / (2 * 32);
    const int oproj_meta_axi = (C * (C / GRP) * 2) / (2 * 32);
    const int gateup_wgt_axi = (C * N_FFN_GATEUP / 2) / (2 * 32);
    const int gateup_meta_axi = (N_FFN_GATEUP * (C / GRP) * 2) / (2 * 32);
    const int ffn_wgt_offset = qkv_wgt_axi + oproj_wgt_axi;
    const int ffn_meta_offset = qkv_meta_axi + oproj_meta_axi;
    const int down_wgt_offset = ffn_wgt_offset + gateup_wgt_axi;
    const int down_meta_offset = ffn_meta_offset + gateup_meta_axi;

    if (mode == DEC_GEMM_QKV) {
        K = C;
        N = N_QKV;
        wgt_sub_offset = 0;
        meta_sub_offset = 0;
    } else if (mode == DEC_GEMM_OPROJ) {
        K = C;
        N = C;
        wgt_sub_offset = qkv_wgt_axi;
        meta_sub_offset = qkv_meta_axi;
    } else if (mode == DEC_GEMM_GATEUP) {
        K = C;
        N = N_FFN_GATEUP;
        wgt_sub_offset = ffn_wgt_offset;
        meta_sub_offset = ffn_meta_offset;
    } else {
        K = FFN_DIM;
        N = C;
        wgt_sub_offset = down_wgt_offset;
        meta_sub_offset = down_meta_offset;
    }
}

static void read_quant_act_to_stream(
    const AXI256      *act_in,
    const AXI256      *scale_in,
    hls::stream<INT8> &act_s,
    hls::stream<INT8> &scale_s,
    int                rows,
    int                cols
) {
#pragma HLS INLINE off
    for (int r = 0; r < rows; ++r) {
#pragma HLS PIPELINE II=1
        const AXI256 scale_word = scale_in[r >> 5];
        scale_s.write((INT8)scale_word.range((r & 31) * 8 + 7, (r & 31) * 8));
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += ACT_PACK) {
#pragma HLS PIPELINE II=1
            const AXI256 word = act_in[(r * cols + c) / ACT_PACK];
            for (int lane = 0; lane < ACT_PACK; ++lane) {
#pragma HLS UNROLL
                act_s.write(packed_byte_get(word, lane));
            }
        }
    }
}

static void write_act_stream_from_quant(
    hls::stream<INT8> &act_s,
    AXI256            *act_out,
    int                rows,
    int                cols
) {
#pragma HLS INLINE off
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += ACT_PACK) {
#pragma HLS PIPELINE II=1
            AXI256 word = 0;
            for (int lane = 0; lane < ACT_PACK; ++lane) {
#pragma HLS UNROLL
                packed_byte_set(word, lane, act_s.read());
            }
            act_out[(r * cols + c) / ACT_PACK] = word;
        }
    }
}

static void write_scale_stream(
    hls::stream<INT8> &scale_s,
    AXI256            *scale_out,
    int                rows
) {
#pragma HLS INLINE off
    for (int word_idx = 0; word_idx < scale_word_count(rows); ++word_idx) {
#pragma HLS PIPELINE II=1
        AXI256 word = 0;
        for (int lane = 0; lane < 32; ++lane) {
#pragma HLS UNROLL
            const int idx = word_idx * 32 + lane;
            const INT8 sc = idx < rows ? scale_s.read() : (INT8)0;
            packed_byte_set(word, lane, sc);
        }
        scale_out[word_idx] = word;
    }
}

static void write_i32_stream(
    hls::stream<INT32> &in_s,
    AXI256             *out_i32,
    int                 rows,
    int                 cols
) {
#pragma HLS INLINE off
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += RES_PACK) {
#pragma HLS PIPELINE II=1
            ResVec vec;
            vec.bits = 0;
            for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                resvec_set(vec, lane, in_s.read());
            }
            out_i32[(r * cols + c) / RES_PACK] = vec.bits;
        }
    }
}

static void read_weight_meta_compact(
    const AXI256                *wgt_all,
    const AXI256                *meta_all,
    hls::stream<GemmWeightMeta> &wm_s,
    int                          rows,
    int                          cols_k,
    int                          cols_n,
    int                          wgt_offset,
    int                          meta_offset,
    int                          wgt_half_span,
    int                          meta_half_span
) {
#pragma HLS INLINE off
    const int k_grps = cols_k / GRP;
    const int n_tiles = (cols_n + TILE_N - 1) / TILE_N;
    const int row_half = cols_n >> 1;

    for (int nt = 0; nt < n_tiles; ++nt) {
        const int n_base = nt * TILE_N;
        const int n_len = (n_base + TILE_N <= cols_n) ? TILE_N : (cols_n - n_base);

        for (int mt = 0; mt < rows; mt += TILE_M) {
            for (int kg = 0; kg < k_grps; ++kg) {
                for (int n = 0; n < n_len; ++n) {
#pragma HLS PIPELINE II=1
                    const int gn = n_base + n;
                    int wgt_off = gn * k_grps + kg;
                    int meta_off = wgt_off;
                    const bool use_half1 = gn >= row_half;

                    if (use_half1) {
                        wgt_off = (gn - row_half) * k_grps + kg;
                        meta_off = wgt_off;
                    }

                    const int abs_wgt_off = wgt_offset + wgt_off;
                    const int abs_meta_off = meta_offset + meta_off;
                    const AXI256 raw_w =
                        wgt_all[(use_half1 ? wgt_half_span : 0) + (abs_wgt_off >> 1)];
                    const AXI256 raw_m =
                        meta_all[(use_half1 ? meta_half_span : 0) + (abs_meta_off >> 4)];

                    GemmWeightMeta item;
                    item.wgt = ((abs_wgt_off & 1) == 0) ? (WgtPack)raw_w.range(127, 0)
                                                         : (WgtPack)raw_w.range(255, 128);
                    const int meta_shift = (abs_meta_off & 15) * 16;
                    item.scale = (INT8)raw_m.range(meta_shift + 7, meta_shift);
                    item.zero_point = (INT8)raw_m.range(meta_shift + 15, meta_shift + 8);
                    wm_s.write(item);
                }
            }
        }
    }
}

static void w4a8_gemm_compact_compute(
    hls::stream<INT8>           &act_s,
    hls::stream<INT8>           &act_scale_s,
    hls::stream<GemmWeightMeta> &wm_s,
    hls::stream<INT32>          &out_s,
    int                          M,
    int                          K,
    int                          N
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
                    const GemmWeightMeta item = wm_s.read();
                    dequant_w4_group(item.wgt, item.scale, item.zero_point, wgt_dq[n]);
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

static void read_i32_stream(
    const AXI256       *in_i32,
    hls::stream<INT32> &out_s,
    int                 rows,
    int                 cols
) {
#pragma HLS INLINE off
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += RES_PACK) {
#pragma HLS PIPELINE II=1
            ResVec vec;
            vec.bits = in_i32[(r * cols + c) / RES_PACK];
            for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                out_s.write(resvec_get(vec, lane));
            }
        }
    }
}

static void load_input_act_to_residual(
    const AXI256 *act_ping,
    const AXI256 *act_pong,
    bool          use_ping,
    AXI256       *residual_buf,
    int           token_offset,
    int           token_count
) {
#pragma HLS INLINE off
    const AXI256 *src = use_ping ? act_ping : act_pong;

    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < C; c += ACT_PACK) {
#pragma HLS PIPELINE II=1
            const AXI256 word = src[(token_idx * C + c) / ACT_PACK];
            for (int pack = 0; pack < 4; ++pack) {
#pragma HLS UNROLL
                ResVec vec;
                vec.bits = 0;
                for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                    const INT8 val = packed_byte_get(word, pack * RES_PACK + lane);
                    resvec_set(vec, lane, ((INT32)val) << 8);
                }
                residual_buf[token_idx * RES_WORDS_C + c / RES_PACK + pack] = vec.bits;
            }
        }
    }
}

static void load_input_act_single(
    const AXI256 *act_in,
    AXI256       *residual_buf,
    int           token_offset,
    int           token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < C; c += ACT_PACK) {
#pragma HLS PIPELINE II=1
            const AXI256 word = act_in[(token_idx * C + c) / ACT_PACK];
            for (int pack = 0; pack < 4; ++pack) {
#pragma HLS UNROLL
                ResVec vec;
                vec.bits = 0;
                for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                    const INT8 val = packed_byte_get(word, pack * RES_PACK + lane);
                    resvec_set(vec, lane, ((INT32)val) << 8);
                }
                residual_buf[token_idx * RES_WORDS_C + c / RES_PACK + pack] = vec.bits;
            }
        }
    }
}

static void store_residual_to_output(
    const AXI256 *residual_buf,
    AXI256       *act_out,
    int           token_offset,
    int           token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < RES_WORDS_C; c += 4) {
#pragma HLS PIPELINE II=1
            AXI256 word = 0;
            for (int pack = 0; pack < 4; ++pack) {
#pragma HLS UNROLL
                ResVec vec;
                vec.bits = residual_buf[token_idx * RES_WORDS_C + c + pack];
                for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                    const INT8 val = (INT8)(resvec_get(vec, lane) >> 8);
                    packed_byte_set(word, pack * RES_PACK + lane, val);
                }
            }
            act_out[(token_idx * C + c * RES_PACK) / ACT_PACK] = word;
        }
    }
}

static void residual_to_stream(
    const AXI256       *residual_buf,
    hls::stream<INT32> &out_s,
    int                 token_offset,
    int                 token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < RES_WORDS_C; ++c) {
#pragma HLS PIPELINE II=1
            ResVec vec;
            vec.bits = residual_buf[token_idx * RES_WORDS_C + c];
            for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                out_s.write(resvec_get(vec, lane));
            }
        }
    }
}

static void residual_add_from_delta(
    const AXI256 *delta_buf,
    AXI256       *residual_buf,
    int           token_offset,
    int           token_count
) {
#pragma HLS INLINE off
    for (int t = 0; t < token_count; ++t) {
        const int token_idx = token_offset + t;
        for (int c = 0; c < RES_WORDS_C; ++c) {
#pragma HLS PIPELINE II=1
            ResVec delta;
            ResVec base;
            delta.bits = delta_buf[t * RES_WORDS_C + c];
            base.bits = residual_buf[token_idx * RES_WORDS_C + c];
            for (int lane = 0; lane < RES_PACK; ++lane) {
#pragma HLS UNROLL
                resvec_set(base, lane, resvec_get(base, lane) + resvec_get(delta, lane));
            }
            residual_buf[token_idx * RES_WORDS_C + c] = base.bits;
        }
    }
}

static void load_gamma_row(
    const AXI256 *gamma_ddr,
    int           layer_id,
    AXI256        gamma_local[GAMMA_WORDS_C]
) {
#pragma HLS INLINE off
    const AXI256 *row = gamma_ddr + layer_id * GAMMA_WORDS_C;
    for (int i = 0; i < GAMMA_WORDS_C; ++i) {
#pragma HLS PIPELINE II=1
        gamma_local[i] = row[i];
    }
}

static void load_gamma_row_compact(
    const AXI256 *gamma_all,
    int           layer_id,
    int           mode,
    AXI256        gamma_local[GAMMA_WORDS_C]
) {
#pragma HLS INLINE off
    const int gamma_bank = (mode == RESNORM_RMSNORM1) ? 0 : 1;
    const AXI256 *row = gamma_all + (layer_id * 2 + gamma_bank) * GAMMA_WORDS_C;
    for (int i = 0; i < GAMMA_WORDS_C; ++i) {
#pragma HLS PIPELINE II=1
        gamma_local[i] = row[i];
    }
}

static void load_q_head(
    const AXI256 *q_i32,
    int           token_idx,
    int           q_head_id,
    INT32         q_head[D_HEAD]
) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=q_head cyclic factor=8
    const int base = token_idx * C + q_head_id * D_HEAD;
    for (int d = 0; d < D_HEAD; ++d) {
#pragma HLS PIPELINE II=1
        q_head[d] = axi_read_i32_linear(q_i32, base + d);
    }
}

static void write_kv_cache_from_local(
    const AXI256 *k_i32,
    const AXI256 *v_i32,
    AXI256       *k_cache_ddr,
    AXI256       *v_cache_ddr,
    int           pos_start,
    int           seq_len,
    int           layer_id
) {
#pragma HLS INLINE off
    for (int t = 0; t < seq_len; ++t) {
        const int pos = pos_start + t;
        for (int h = 0; h < H_KV; ++h) {
            for (int g = 0; g < D_HEAD / GRP; ++g) {
#pragma HLS PIPELINE II=1
                INT32 k_abs = 0;
                INT32 v_abs = 0;
                INT32 k_vec[GRP];
                INT32 v_vec[GRP];
#pragma HLS ARRAY_PARTITION variable=k_vec complete
#pragma HLS ARRAY_PARTITION variable=v_vec complete
                for (int i = 0; i < GRP; ++i) {
#pragma HLS UNROLL
                    const int idx = t * H_KV * D_HEAD + h * D_HEAD + g * GRP + i;
                    k_vec[i] = axi_read_i32_linear(k_i32, idx);
                    v_vec[i] = axi_read_i32_linear(v_i32, idx);
                    INT32 ka = k_vec[i];
                    INT32 va = v_vec[i];
                    if (ka < 0) {
                        ka = -ka;
                    }
                    if (va < 0) {
                        va = -va;
                    }
                    if (ka > k_abs) {
                        k_abs = ka;
                    }
                    if (va > v_abs) {
                        v_abs = va;
                    }
                }

                INT8 k_sc = (INT8)(k_abs >> 3);
                INT8 v_sc = (INT8)(v_abs >> 3);
                if (k_sc == 0) {
                    k_sc = 1;
                }
                if (v_sc == 0) {
                    v_sc = 1;
                }

                ap_uint<128> k_pack = 0;
                ap_uint<128> v_pack = 0;
                for (int i = 0; i < GRP; ++i) {
#pragma HLS UNROLL
                    int kq = (int)((INT32)k_vec[i] / k_sc + 8);
                    int vq = (int)((INT32)v_vec[i] / v_sc + 8);
                    if (kq < 0) {
                        kq = 0;
                    }
                    if (kq > 15) {
                        kq = 15;
                    }
                    if (vq < 0) {
                        vq = 0;
                    }
                    if (vq > 15) {
                        vq = 15;
                    }
                    k_pack.range(i * 4 + 3, i * 4) = (ap_uint<4>)kq;
                    v_pack.range(i * 4 + 3, i * 4) = (ap_uint<4>)vq;
                }

                const int half_idx = (layer_id * H_KV * MAX_SEQ * (D_HEAD / GRP))
                                   + kv_cache_half_index(h, pos, g);
                axi_write_128_half(k_cache_ddr, half_idx, k_pack);
                axi_write_128_half(v_cache_ddr, half_idx, v_pack);
            }
        }
    }
}

static void load_kv_tile_from_cache(
    const AXI256 *k_cache_ddr,
    const AXI256 *v_cache_ddr,
    int           layer_id,
    int           kv_head_id,
    int           base_pos,
    int           tile_len,
    INT8          k_tile[kAttnTileTokens][D_HEAD],
    INT8          v_tile[kAttnTileTokens][D_HEAD]
) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=k_tile cyclic factor=8 dim=2
#pragma HLS ARRAY_PARTITION variable=v_tile cyclic factor=8 dim=2
    for (int kv = 0; kv < tile_len; ++kv) {
        const int pos = base_pos + kv;
        for (int g = 0; g < D_HEAD / GRP; ++g) {
#pragma HLS PIPELINE II=1
            const int half_idx = (layer_id * H_KV * MAX_SEQ * (D_HEAD / GRP))
                               + kv_cache_half_index(kv_head_id, pos, g);
            const ap_uint<128> k_pack = axi_read_128_half_const(k_cache_ddr, half_idx);
            const ap_uint<128> v_pack = axi_read_128_half_const(v_cache_ddr, half_idx);
            for (int i = 0; i < GRP; ++i) {
#pragma HLS UNROLL
                const int d = g * GRP + i;
                const INT8 kval = (INT8)((ap_int<5>)k_pack.range(i * 4 + 3, i * 4) - 8);
                const INT8 vval = (INT8)((ap_int<5>)v_pack.range(i * 4 + 3, i * 4) - 8);
                k_tile[kv][d] = kval;
                v_tile[kv][d] = vval;
            }
        }
    }
}

static void attention_i32_to_quant(
    const AXI256 *q_i32,
    const AXI256 *k_i32,
    const AXI256 *v_i32,
    AXI256       *k_cache_ddr,
    AXI256       *v_cache_ddr,
    AXI256       *act_out,
    AXI256       *scale_out,
    int           pos_start,
    int           kv_len,
    int           seq_len,
    int           layer_id
) {
#pragma HLS INLINE off
    hls::stream<INT32> attn_o("attn_o");
    hls::stream<INT8>  attn_q("attn_q");
    hls::stream<INT8>  attn_sc("attn_sc");
#pragma HLS STREAM variable=attn_o depth=FIFO_ATTN
#pragma HLS STREAM variable=attn_q depth=FIFO_D
#pragma HLS STREAM variable=attn_sc depth=FIFO_D

    write_kv_cache_from_local(k_i32, v_i32, k_cache_ddr, v_cache_ddr, pos_start, seq_len, layer_id);

    for (int kv_head = 0; kv_head < H_KV; ++kv_head) {
        for (int gqa = 0; gqa < kGqaRatio; ++gqa) {
            const int q_head_id = kv_head * kGqaRatio + gqa;
            for (int t = 0; t < seq_len; ++t) {
                INT32 q_head[D_HEAD];
                INT43 acc_tile[D_HEAD];
                INT8  k_tile[kAttnTileTokens][D_HEAD];
                INT8  v_tile[kAttnTileTokens][D_HEAD];
                INT32 score_tile[kAttnTileTokens];
#pragma HLS ARRAY_PARTITION variable=q_head cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=acc_tile cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=k_tile cyclic factor=8 dim=2
#pragma HLS ARRAY_PARTITION variable=v_tile cyclic factor=8 dim=2
#pragma HLS ARRAY_PARTITION variable=score_tile cyclic factor=8

                load_q_head(q_i32, t, q_head_id, q_head);

                for (int d = 0; d < D_HEAD; ++d) {
#pragma HLS UNROLL factor=8
                    acc_tile[d] = 0;
                }

                INT32 running_max = -32767;
                INT32 running_sum = 0;

                for (int base = 0; base < kv_len; base += kAttnTileTokens) {
                    const int tile_len = (base + kAttnTileTokens <= kv_len) ? kAttnTileTokens : (kv_len - base);
                    load_kv_tile_from_cache(k_cache_ddr, v_cache_ddr, layer_id, kv_head, base, tile_len, k_tile, v_tile);

                    INT32 tile_max = -32767;
                    for (int kv = 0; kv < tile_len; ++kv) {
#pragma HLS PIPELINE II=1
                        INT32 dot = 0;
                        for (int d = 0; d < D_HEAD; ++d) {
#pragma HLS UNROLL factor=8
                            dot += (INT32)((INT16)q_head[d] * (INT16)k_tile[kv][d]);
                        }
                        const INT32 score = dot >> 3;
                        score_tile[kv] = score;
                        if (score > tile_max) {
                            tile_max = score;
                        }
                    }

                    const INT32 new_max = (running_max > tile_max) ? running_max : tile_max;
                    if (running_sum != 0) {
                        const INT16 prev_scale = exp_q15(running_max - new_max);
                        running_sum = (INT32)(((INT43)running_sum * prev_scale) >> 15);
                    }

                    for (int kv = 0; kv < tile_len; ++kv) {
#pragma HLS PIPELINE II=1
                        running_sum += exp_q15(score_tile[kv] - new_max);
                    }
                    running_max = new_max;
                }

                for (int base = 0; base < kv_len; base += kAttnTileTokens) {
                    const int tile_len = (base + kAttnTileTokens <= kv_len) ? kAttnTileTokens : (kv_len - base);
                    load_kv_tile_from_cache(k_cache_ddr, v_cache_ddr, layer_id, kv_head, base, tile_len, k_tile, v_tile);

                    for (int kv = 0; kv < tile_len; ++kv) {
#pragma HLS PIPELINE II=1
                        INT32 dot = 0;
                        for (int d = 0; d < D_HEAD; ++d) {
#pragma HLS UNROLL factor=8
                            dot += (INT32)((INT16)q_head[d] * (INT16)k_tile[kv][d]);
                        }
                        const INT16 p = exp_q15((dot >> 3) - running_max);
                        for (int d = 0; d < D_HEAD; ++d) {
#pragma HLS UNROLL factor=8
                            acc_tile[d] += (INT43)p * (INT43)v_tile[kv][d];
                        }
                    }
                }

                for (int d = 0; d < D_HEAD; ++d) {
#pragma HLS PIPELINE II=1
                    const INT32 out_val = (running_sum > 0)
                        ? (INT32)(acc_tile[d] / (INT43)running_sum)
                        : (INT32)0;
                    attn_o.write(out_val);
                }
            }
        }
    }

    act_quant(attn_o, attn_q, attn_sc, seq_len, C);
    write_scale_stream(attn_sc, scale_out, seq_len);
    write_act_stream_from_quant(attn_q, act_out, seq_len, C);
}

} // namespace

extern "C" void smolvlm2_residual_norm_core(
    const AXI256 *act_ping,
    const AXI256 *act_pong,
    AXI256       *residual_buf,
    const AXI256 *delta_buf,
    const AXI256 *gamma_attn,
    const AXI256 *gamma_ffn,
    AXI256       *act_out,
    AXI256       *scale_out,
    int           seq_len,
    int           token_tile_offset,
    int           token_tile_size,
    int           layer_id,
    int           use_ping,
    int           mode
) {
#pragma HLS INTERFACE m_axi port=act_ping     bundle=gmem_ap offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=act_pong     bundle=gmem_ap offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=residual_buf bundle=gmem_rs offset=slave max_read_burst_length=16 max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=delta_buf    bundle=gmem_di offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=gamma_attn   bundle=gmem_g0 offset=slave max_read_burst_length=4
#pragma HLS INTERFACE m_axi port=gamma_ffn    bundle=gmem_g1 offset=slave max_read_burst_length=4
#pragma HLS INTERFACE m_axi port=act_out      bundle=gmem_ao offset=slave max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=scale_out    bundle=gmem_so offset=slave max_write_burst_length=4

#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=token_tile_offset
#pragma HLS INTERFACE s_axilite port=token_tile_size
#pragma HLS INTERFACE s_axilite port=layer_id
#pragma HLS INTERFACE s_axilite port=use_ping
#pragma HLS INTERFACE s_axilite port=mode
#pragma HLS INTERFACE s_axilite port=return

    const int work_token_count = token_tile_size > 0 ? token_tile_size : seq_len;
    const int work_token_offset = token_tile_offset;
    (void)seq_len;

    if (mode == RESNORM_LOAD_IN) {
        load_input_act_to_residual(act_ping, act_pong, use_ping != 0, residual_buf, work_token_offset, work_token_count);
        return;
    }

    if (mode == RESNORM_ADD_ONLY) {
        residual_add_from_delta(delta_buf, residual_buf, work_token_offset, work_token_count);
        return;
    }

    if (mode == RESNORM_STORE_OUT) {
        store_residual_to_output(residual_buf, act_out, work_token_offset, work_token_count);
        return;
    }

    hls::stream<INT32> raw_act("raw_act");
    hls::stream<INT8>  norm_q("norm_q");
    hls::stream<INT8>  norm_sc("norm_sc");
    AXI256 gamma_local[GAMMA_WORDS_C];
#pragma HLS STREAM variable=raw_act depth=FIFO_D
#pragma HLS STREAM variable=norm_q depth=FIFO_D
#pragma HLS STREAM variable=norm_sc depth=FIFO_D
#pragma HLS BIND_STORAGE variable=gamma_local type=ram_2p impl=lutram

    residual_to_stream(residual_buf, raw_act, work_token_offset, work_token_count);
    if (mode == RESNORM_RMSNORM1) {
        load_gamma_row(gamma_attn, layer_id, gamma_local);
    } else {
        load_gamma_row(gamma_ffn, layer_id, gamma_local);
    }
    rmsnorm_quant(raw_act, gamma_local, norm_q, norm_sc, work_token_count);
    write_scale_stream(norm_sc, scale_out, work_token_count);
    write_act_stream_from_quant(norm_q, act_out, work_token_count, C);
}

extern "C" void smolvlm2_residual_norm_compact_core(
    const AXI256 *act_in,
    AXI256       *residual_buf,
    const AXI256 *delta_buf,
    const AXI256 *gamma_all,
    AXI256       *act_out,
    AXI256       *scale_out,
    int           seq_len,
    int           token_tile_offset,
    int           token_tile_size,
    int           layer_id,
    int           mode
) {
#pragma HLS INTERFACE m_axi port=act_in       bundle=gmem_input offset=slave max_read_burst_length=16 max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=gamma_all    bundle=gmem_input offset=slave max_read_burst_length=16 max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=residual_buf bundle=gmem_state offset=slave max_read_burst_length=16 max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=delta_buf    bundle=gmem_state offset=slave max_read_burst_length=16 max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=act_out      bundle=gmem_state offset=slave max_read_burst_length=16 max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=scale_out    bundle=gmem_state offset=slave max_read_burst_length=16 max_write_burst_length=16

#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=token_tile_offset
#pragma HLS INTERFACE s_axilite port=token_tile_size
#pragma HLS INTERFACE s_axilite port=layer_id
#pragma HLS INTERFACE s_axilite port=mode
#pragma HLS INTERFACE s_axilite port=return

    const int work_token_count = token_tile_size > 0 ? token_tile_size : seq_len;
    const int work_token_offset = token_tile_offset;
    (void)seq_len;

    if (mode == RESNORM_LOAD_IN) {
        load_input_act_single(act_in, residual_buf, work_token_offset, work_token_count);
        return;
    }

    if (mode == RESNORM_ADD_ONLY) {
        residual_add_from_delta(delta_buf, residual_buf, work_token_offset, work_token_count);
        return;
    }

    if (mode == RESNORM_STORE_OUT) {
        store_residual_to_output(residual_buf, act_out, work_token_offset, work_token_count);
        return;
    }

    hls::stream<INT32> raw_act("raw_act_compact");
    hls::stream<INT8>  norm_q("norm_q_compact");
    hls::stream<INT8>  norm_sc("norm_sc_compact");
    AXI256 gamma_local[GAMMA_WORDS_C];
#pragma HLS STREAM variable=raw_act depth=FIFO_D
#pragma HLS STREAM variable=norm_q depth=FIFO_D
#pragma HLS STREAM variable=norm_sc depth=FIFO_D
#pragma HLS BIND_STORAGE variable=gamma_local type=ram_2p impl=lutram

    residual_to_stream(residual_buf, raw_act, work_token_offset, work_token_count);
    load_gamma_row_compact(gamma_all, layer_id, mode, gamma_local);
    rmsnorm_quant(raw_act, gamma_local, norm_q, norm_sc, work_token_count);
    write_scale_stream(norm_sc, scale_out, work_token_count);
    write_act_stream_from_quant(norm_q, act_out, work_token_count, C);
}

extern "C" void smolvlm2_w4a8_gemm_core(
    const AXI256 *act_in,
    const AXI256 *scale_in,
    const AXI256 *wgt_half0,
    const AXI256 *wgt_half1,
    const AXI256 *meta_half0,
    const AXI256 *meta_half1,
    AXI256       *out_i32,
    int           seq_len,
    int           gemm_mode,
    int           wgt_offset,
    int           meta_offset
) {
#pragma HLS INTERFACE m_axi port=act_in     bundle=gmem_ai offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=scale_in   bundle=gmem_si offset=slave max_read_burst_length=4
#pragma HLS INTERFACE m_axi port=wgt_half0  bundle=gmem_w0 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=wgt_half1  bundle=gmem_w1 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=meta_half0 bundle=gmem_m0 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=meta_half1 bundle=gmem_m1 offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=out_i32    bundle=gmem_oi offset=slave max_write_burst_length=16

#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=gemm_mode
#pragma HLS INTERFACE s_axilite port=wgt_offset
#pragma HLS INTERFACE s_axilite port=meta_offset
#pragma HLS INTERFACE s_axilite port=return

    int K = 0;
    int N = 0;
    int sub_w = 0;
    int sub_m = 0;
    decoder_gemm_shape(gemm_mode, K, N, sub_w, sub_m);

    hls::stream<INT8>  act_s("gemm_act_s");
    hls::stream<INT8>  scale_s("gemm_scale_s");
    hls::stream<INT32> out_s("gemm_out_s");
#pragma HLS STREAM variable=act_s depth=FIFO_D
#pragma HLS STREAM variable=scale_s depth=FIFO_D
#pragma HLS STREAM variable=out_s depth=FIFO_D

    read_quant_act_to_stream(act_in, scale_in, act_s, scale_s, seq_len, K);
    w4a8_gemm(
        act_s,
        scale_s,
        wgt_half0 + wgt_offset + sub_w,
        wgt_half1 + wgt_offset + sub_w,
        meta_half0 + meta_offset + sub_m,
        meta_half1 + meta_offset + sub_m,
        out_s,
        seq_len,
        K,
        N
    );
    write_i32_stream(out_s, out_i32, seq_len, N);
}

extern "C" void smolvlm2_w4a8_gemm_compact_core(
    const AXI256 *act_in,
    const AXI256 *scale_in,
    const AXI256 *wgt_all,
    const AXI256 *meta_all,
    AXI256       *out_i32,
    int           seq_len,
    int           gemm_mode,
    int           wgt_offset,
    int           meta_offset,
    int           wgt_half_span,
    int           meta_half_span
) {
#pragma HLS INTERFACE m_axi port=act_in   bundle=gmem_as offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=scale_in bundle=gmem_as offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=wgt_all  bundle=gmem_wm offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=meta_all bundle=gmem_wm offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=out_i32  bundle=gmem_wr offset=slave max_write_burst_length=16

#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=gemm_mode
#pragma HLS INTERFACE s_axilite port=wgt_offset
#pragma HLS INTERFACE s_axilite port=meta_offset
#pragma HLS INTERFACE s_axilite port=wgt_half_span
#pragma HLS INTERFACE s_axilite port=meta_half_span
#pragma HLS INTERFACE s_axilite port=return
#pragma HLS DATAFLOW

    int K = 0;
    int N = 0;
    int sub_w = 0;
    int sub_m = 0;
    decoder_gemm_shape(gemm_mode, K, N, sub_w, sub_m);
    const int compact_wgt_offset = wgt_offset + sub_w;
    const int compact_meta_offset = meta_offset + sub_m;

    hls::stream<INT8> act_s("gemm_compact_act_s");
    hls::stream<INT8> scale_s("gemm_compact_scale_s");
    hls::stream<GemmWeightMeta> wm_s("gemm_compact_wm_s");
    hls::stream<INT32> out_s("gemm_compact_out_s");
#pragma HLS STREAM variable=act_s depth=FIFO_D
#pragma HLS STREAM variable=scale_s depth=FIFO_D
#pragma HLS STREAM variable=wm_s depth=FIFO_ATTN
#pragma HLS STREAM variable=out_s depth=FIFO_D

    read_quant_act_to_stream(act_in, scale_in, act_s, scale_s, seq_len, K);
    read_weight_meta_compact(
        wgt_all,
        meta_all,
        wm_s,
        seq_len,
        K,
        N,
        compact_wgt_offset,
        compact_meta_offset,
        wgt_half_span,
        meta_half_span
    );
    w4a8_gemm_compact_compute(act_s, scale_s, wm_s, out_s, seq_len, K, N);
    write_i32_stream(out_s, out_i32, seq_len, N);
}

extern "C" void smolvlm2_elemwise_core(
    const AXI256 *in_i32,
    AXI256       *out0,
    AXI256       *out1,
    AXI256       *out2,
    AXI256       *scale_out,
    int           seq_len,
    int           pos_start,
    int           mode
) {
#pragma HLS INTERFACE m_axi port=in_i32    bundle=gmem_ii offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=out0      bundle=gmem_o0 offset=slave max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=out1      bundle=gmem_o1 offset=slave max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=out2      bundle=gmem_o2 offset=slave max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=scale_out bundle=gmem_so offset=slave max_write_burst_length=4

#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=pos_start
#pragma HLS INTERFACE s_axilite port=mode
#pragma HLS INTERFACE s_axilite port=return

    if (mode == ELEMWISE_ROPE_QK_PACK) {
        hls::stream<INT32> qkv_in("qkv_in");
        hls::stream<INT32> q_rot("q_rot");
        hls::stream<INT32> k_rot("k_rot");
        hls::stream<INT32> v_out("v_out");
#pragma HLS STREAM variable=qkv_in depth=FIFO_ATTN
#pragma HLS STREAM variable=q_rot depth=FIFO_ATTN
#pragma HLS STREAM variable=k_rot depth=FIFO_D
#pragma HLS STREAM variable=v_out depth=FIFO_D
        read_i32_stream(in_i32, qkv_in, seq_len, N_QKV);
        rope_split_qk(qkv_in, q_rot, k_rot, v_out, pos_start, seq_len);
        write_i32_stream(q_rot, out0, seq_len, C);
        write_i32_stream(k_rot, out1, seq_len, H_KV * D_HEAD);
        write_i32_stream(v_out, out2, seq_len, H_KV * D_HEAD);
        return;
    }

    hls::stream<INT32> gateup_s("gateup_s");
    hls::stream<INT8>  ffn_act_s("ffn_act_s");
    hls::stream<INT8>  ffn_scale_s("ffn_scale_s");
#pragma HLS STREAM variable=gateup_s depth=FIFO_D
#pragma HLS STREAM variable=ffn_act_s depth=FIFO_D
#pragma HLS STREAM variable=ffn_scale_s depth=FIFO_D
    read_i32_stream(in_i32, gateup_s, seq_len, N_FFN_GATEUP);
    silu_gate_fuse_quant(gateup_s, ffn_act_s, ffn_scale_s, seq_len);
    write_scale_stream(ffn_scale_s, scale_out, seq_len);
    write_act_stream_from_quant(ffn_act_s, out0, seq_len, FFN_DIM);
}

extern "C" void smolvlm2_attention_core(
    const AXI256 *q_i32,
    const AXI256 *k_i32,
    const AXI256 *v_i32,
    AXI256       *k_cache_ddr,
    AXI256       *v_cache_ddr,
    AXI256       *act_out,
    AXI256       *scale_out,
    int           pos_start,
    int           kv_len,
    int           seq_len,
    int           layer_id
) {
#pragma HLS INTERFACE m_axi port=q_i32       bundle=gmem_qi offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=k_i32       bundle=gmem_ki offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=v_i32       bundle=gmem_vi offset=slave max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=k_cache_ddr bundle=gmem_kc offset=slave max_read_burst_length=16 max_write_burst_length=8
#pragma HLS INTERFACE m_axi port=v_cache_ddr bundle=gmem_vc offset=slave max_read_burst_length=16 max_write_burst_length=8
#pragma HLS INTERFACE m_axi port=act_out     bundle=gmem_ao offset=slave max_write_burst_length=16
#pragma HLS INTERFACE m_axi port=scale_out   bundle=gmem_so offset=slave max_write_burst_length=4

#pragma HLS INTERFACE s_axilite port=pos_start
#pragma HLS INTERFACE s_axilite port=kv_len
#pragma HLS INTERFACE s_axilite port=seq_len
#pragma HLS INTERFACE s_axilite port=layer_id
#pragma HLS INTERFACE s_axilite port=return

    attention_i32_to_quant(
        q_i32,
        k_i32,
        v_i32,
        k_cache_ddr,
        v_cache_ddr,
        act_out,
        scale_out,
        pos_start,
        kv_len,
        seq_len,
        layer_id
    );
}
