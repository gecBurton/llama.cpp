#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct llama_vocab;

struct mtmd_timed_word {
    std::string text;
    double start_s;
    double end_s;
};

std::vector<mtmd_timed_word> mtmd_align_word_timestamps(
        const std::string & transcript,
        const std::string & language,
        const llama_vocab * decoder_vocab,
        const std::string & alignment_tokenizer_json,
        const float * ctc_logits,
        int32_t n_frames_ctc,
        int32_t n_classes_ctc,
        int32_t n_frames_audio);
