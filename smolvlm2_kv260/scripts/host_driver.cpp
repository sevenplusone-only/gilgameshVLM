#include "../llamacpp_fpga/fpga_session.h"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <xclbin_path> <hardware_export_dir> [prompt_token_count]\n";
        return 1;
    }

    const std::string xclbin_path = argv[1];
    const std::string export_dir = argv[2];
    const int prompt_token_count = argc >= 4 ? std::stoi(argv[3]) : 4;

    try {
        smolvlm2::FpgaSessionConfig config;
        config.xclbin_path = xclbin_path;
        config.hardware_export_dir = export_dir;
        config.max_seq = smolvlm2::kHwMaxSeq;

        smolvlm2::FpgaSession session(config);
        session.encode_image();

        std::vector<int> prompt_token_ids;
        prompt_token_ids.reserve((size_t)prompt_token_count);
        for (int i = 0; i < prompt_token_count; ++i) {
            prompt_token_ids.push_back(100 + i);
        }

        const int seq_len = session.build_prefill_activations(prompt_token_ids);
        session.run_prefill(seq_len);

        const std::vector<int32_t> logits = session.read_logits();
        std::cout << "[HOST] Prefill finished. logits[0..7]:";
        for (int i = 0; i < 8 && i < (int)logits.size(); ++i) {
            std::cout << " " << logits[i];
        }
        std::cout << "\n";
    } catch (const std::exception &e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
