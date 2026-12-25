#pragma once
// Neural voice activity detection (Silero VAD v5, ONNX, 2 MB). Replaces the
// RMS gate for segmentation: steady noise, music and room tone are rejected
// instead of being decoded (wasted time, invented words), and segment cuts
// land where speech is least likely rather than where the signal is quietest.

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace captions {

class SileroVad {
public:
    static constexpr int kChunk = 512;  // samples per probability (32 ms at 16 kHz)
    explicit SileroVad(const std::filesystem::path& model, int threads = 0);  // 0 = hardware threads
    ~SileroVad();
    SileroVad(const SileroVad&) = delete;
    SileroVad& operator=(const SileroVad&) = delete;

    // Speech probability per 32 ms chunk of 16 kHz mono audio. The recording
    // is cut into stripes decoded together along the batch axis (each with
    // 0.5 s of warm-up) and the batches are spread over the threads.
    std::vector<float> probabilities(std::span<const float> audio);
    // Many recordings in one pass; probabilities per recording.
    std::vector<std::vector<float>> probabilities(const std::vector<std::span<const float>>& recordings);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int threads_;
};
} // namespace captions
