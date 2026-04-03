#include "../tools/mtmd/clip.h"
#include "../tools/mtmd/mtmd-audio.h"

#include <cstdlib>
#include <iostream>
#include <string>

static int g_failures = 0;

static void check_equal(const std::string & name, int expected, int actual) {
    if (expected != actual) {
        std::cerr << "[FAIL] " << name << ": expected " << expected << ", got " << actual << "\n";
        ++g_failures;
        return;
    }

    std::cout << "[PASS] " << name << "\n";
}

int main() {
    const int hop_length = 160;
    const int n_len_max = 21000;
    const size_t n_samples = 3130080; // 6 full 3000-frame chunks + 1563 valid frames in chunk 7

    const int n_len_valid = mtmd_audio_n_len_valid_from_samples(n_samples, hop_length, n_len_max);
    check_equal("mtmd_audio_n_len_valid_from_samples", 19563, n_len_valid);
    check_equal("mtmd_audio_n_len_valid_in_chunk.chunk0", 3000, mtmd_audio_n_len_valid_in_chunk(0, 3000, n_len_valid));
    check_equal("mtmd_audio_n_len_valid_in_chunk.chunk5", 3000, mtmd_audio_n_len_valid_in_chunk(15000, 3000, n_len_valid));
    check_equal("mtmd_audio_n_len_valid_in_chunk.chunk6", 1563, mtmd_audio_n_len_valid_in_chunk(18000, 3000, n_len_valid));
    check_equal("mtmd_audio_n_len_valid_in_chunk.padded", 0, mtmd_audio_n_len_valid_in_chunk(21000, 3000, n_len_valid));

    check_equal("mtmd_audio_n_len_from_samples.exact", 3000, mtmd_audio_n_len_from_samples(480000, hop_length));
    check_equal("mtmd_audio_n_len_from_samples.floor", 2999, mtmd_audio_n_len_from_samples(479999, hop_length));

    check_equal("clip_audio_output_tokens_whisper.odd", 391, clip_audio_output_tokens_whisper(781, 0, false, false));
    check_equal("clip_audio_output_tokens_whisper.even", 390, clip_audio_output_tokens_whisper(780, 0, false, false));
    check_equal("clip_audio_output_tokens_whisper.single", 1, clip_audio_output_tokens_whisper(1, 0, false, false));
    check_equal("clip_audio_output_tokens_whisper.stack_avgpool_even", 94, clip_audio_output_tokens_whisper(1500, 4, true, true));
    check_equal("clip_audio_output_tokens_whisper.stack_avgpool_odd", 46, clip_audio_output_tokens_whisper(743, 4, true, true));

    if (g_failures != 0) {
        std::cerr << "test-mtmd-audio: " << g_failures << " failure(s)\n";
        return EXIT_FAILURE;
    }

    std::cout << "test-mtmd-audio: all checks passed\n";
    return EXIT_SUCCESS;
}
