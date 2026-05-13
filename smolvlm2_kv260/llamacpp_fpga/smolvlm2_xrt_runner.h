#pragma once

#include "fpga_backend.h"
#include "hardware_manifest.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace smolvlm2 {

static constexpr int kImageTokenId = 49190;
static constexpr int kVitTokens = 1024;
static constexpr int kVitHidden = 768;
static constexpr int kImageTokens = 64;
static constexpr int kConnectorIn = 12288;
static constexpr int kLlmHidden = 960;
static constexpr int kVocabSize = 49280;
static constexpr int kNumLayers = 32;
static constexpr int kNumKvHeads = 5;
static constexpr int kModelMaxSeq = 8192;
static constexpr int kHwMaxSeq = 2048;

class SmolVlm2XrtRunner {
public:
    explicit SmolVlm2XrtRunner(std::shared_ptr<FpgaBackend> backend);

    void allocate_buffers(size_t max_seq);
    void allocate_buffers(size_t max_seq, const HardwareManifest &manifest);
    void load_export_artifacts(const std::string &export_dir);
    void write_vision_patch_activations(const int8_t *patches, size_t patch_count, size_t hidden_stride);
    void encode_image(const VisionOffsets &offsets);
    void encode_image(const HardwareManifest &manifest);
    void prefill(int seq_len, const std::vector<WeightOffsets> &layer_offsets);
    void prefill(int seq_len, const HardwareManifest &manifest);
    void decode_one(int pos, int kv_len, const std::vector<WeightOffsets> &layer_offsets);
    void decode_one(int pos, int kv_len, const HardwareManifest &manifest);
    void run_prefill_throughput(int seq_len, const std::vector<WeightOffsets> &layer_offsets);
    void run_decode_ttft_token(int pos, int kv_len, const std::vector<WeightOffsets> &layer_offsets);
    void run_decode_throughput_window(int pos, int kv_len, int window_tokens, const std::vector<WeightOffsets> &layer_offsets);
    int build_prefill_activations(const std::vector<int> &token_ids);
    int build_prefill_activations(const std::vector<int> &token_ids, const int8_t *token_embeddings, size_t embedding_stride);
    void write_decode_token_activation(int pos, const int8_t *embedding, size_t embedding_stride);
    void run_image_bridge(int dst_token_offset, int num_image_tokens);
    std::vector<int32_t> read_logits();

    FpgaBuffer &text_or_prefill_activations() { return act_ping_; }
    FpgaBuffer &image_embeddings() { return image_tokens_; }

private:
    static constexpr int kWorkTokenCap = 32;

    std::shared_ptr<FpgaBackend> backend_;
    size_t max_seq_ = 0;

    FpgaBuffer vit_act_;
    FpgaBuffer vit_hidden_;
    FpgaBuffer vit_tmp_;
    FpgaBuffer vision_wgt_;
    FpgaBuffer vision_meta_;
    FpgaBuffer connector_wgt_;
    FpgaBuffer connector_meta_;
    FpgaBuffer image_tokens_;
    FpgaBuffer act_ping_;
    FpgaBuffer act_pong_;
    FpgaBuffer act_out_;
    FpgaBuffer residual_ping_;
    FpgaBuffer residual_pong_;
    FpgaBuffer decoder_wgt0_;
    FpgaBuffer decoder_wgt1_;
    FpgaBuffer decoder_meta0_;
    FpgaBuffer decoder_meta1_;
    FpgaBuffer kv_k_;
    FpgaBuffer kv_v_;
    FpgaBuffer gamma_attn_;
    FpgaBuffer gamma_ffn_;
    FpgaBuffer norm1_act_;
    FpgaBuffer norm1_scale_;
    FpgaBuffer norm2_act_;
    FpgaBuffer norm2_scale_;
    FpgaBuffer attn_act_;
    FpgaBuffer attn_scale_;
    FpgaBuffer ffn_act_;
    FpgaBuffer ffn_scale_;
    FpgaBuffer qkv_i32_;
    FpgaBuffer q_rot_i32_;
    FpgaBuffer k_rot_i32_;
    FpgaBuffer v_pass_i32_;
    FpgaBuffer oproj_i32_;
    FpgaBuffer gateup_i32_;
    FpgaBuffer down_i32_;
    FpgaBuffer lmhead_wgt_;
    FpgaBuffer lmhead_meta_;
    FpgaBuffer logits_;

    FpgaBuffer &final_layer_output_buffer();
    FpgaBuffer &residual_state_buffer() { return residual_ping_; }
    void launch_residual_norm(int mode, int seq_len, int token_offset, int token_count,
                              int layer_id, bool use_ping, FpgaBuffer *delta_buf,
                              FpgaBuffer *act_out_buf, FpgaBuffer *scale_out_buf);
    void launch_decoder_layer_tile(int layer_id, const WeightOffsets &off,
                                   int token_offset, int token_count, int kv_len_total);
    void load_residual_input_tiles(int seq_len, bool use_ping);
    void store_final_hidden_tiles(int seq_len);
    void launch_lmhead(int seq_len, int token_index);
};

} // namespace smolvlm2
