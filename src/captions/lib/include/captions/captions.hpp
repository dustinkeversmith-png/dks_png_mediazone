// captions.hpp - header-only C++20 wrapper over the C API in captions.h.
//
// Only the C ABI crosses the DLL boundary, so this header works with any
// compiler or runtime settings in the consuming project. Errors become
// captions::Error exceptions; every handle is RAII.
//
//   captions::Engine engine;                                   // default options
//   AudioCaptionSpan span{pcm, n, 48000, 12.5, 7};
//   captions::Result result = engine.transcribe({&span, 1});
//   for (const CaptionCue& cue : result.cues()) ...           // timeline seconds, clip 7
//   std::string srt = result.render(CAPTIONS_FORMAT_SRT);
#pragma once

#include <captions/captions.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace captions {

class Error : public std::runtime_error {
public:
    Error(CaptionStatus status, const std::string& message) : std::runtime_error(message), status_(status) {}
    [[nodiscard]] CaptionStatus status() const { return status_; }
private:
    CaptionStatus status_;
};

namespace detail {
inline void check(CaptionStatus status) {
    if (status != CAPTIONS_OK) throw Error(status, captions_last_error());
}
} // namespace detail

// CaptionOptions with defaults applied, plus storage for the hotword strings.
struct Options {
    CaptionOptions raw{};
    std::string model_root;
    std::vector<std::string> hotwords;

    Options() { captions_options_init(&raw); }
    // Pointers are refreshed at use, so Options can be copied and mutated freely.
    const CaptionOptions* get() {
        raw.model_root = model_root.empty() ? nullptr : model_root.c_str();
        pointers_.clear();
        for (const auto& h : hotwords) pointers_.push_back(h.c_str());
        raw.hotwords = pointers_.empty() ? nullptr : pointers_.data();
        raw.hotword_count = pointers_.size();
        return &raw;
    }
private:
    std::vector<const char*> pointers_;
};

class Result {
public:
    explicit Result(CaptionResult* r) : r_(r) {}
    Result(Result&& o) noexcept : r_(std::exchange(o.r_, nullptr)) {}
    Result& operator=(Result&& o) noexcept { std::swap(r_, o.r_); return *this; }
    Result(const Result&) = delete;
    Result& operator=(const Result&) = delete;
    ~Result() { captions_result_free(r_); }

    [[nodiscard]] std::span<const CaptionSegment> segments() const { return {r_->segments, r_->segment_count}; }
    [[nodiscard]] std::span<const CaptionCue> cues() const { return {r_->cues, r_->cue_count}; }
    [[nodiscard]] static std::span<const CaptionWord> words(const CaptionSegment& s) { return {s.words, s.word_count}; }
    [[nodiscard]] double audio_seconds() const { return r_->audio_seconds; }
    [[nodiscard]] double compute_seconds() const { return r_->compute_seconds; }
    [[nodiscard]] std::string render(CaptionFormat format) const { return captions_result_render(r_, format); }
    [[nodiscard]] const CaptionResult* raw() const { return r_; }
private:
    CaptionResult* r_;
};

class Engine {
public:
    explicit Engine(Options options = {}) { detail::check(captions_engine_create(options.get(), &e_)); }
    Engine(Engine&& o) noexcept : e_(std::exchange(o.e_, nullptr)) {}
    Engine& operator=(Engine&& o) noexcept { std::swap(e_, o.e_); return *this; }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine() { captions_engine_destroy(e_); }

    [[nodiscard]] Result transcribe(std::span<const AudioCaptionSpan> spans) {
        CaptionResult* r = nullptr;
        detail::check(captions_transcribe(e_, spans.data(), spans.size(), &r));
        return Result(r);
    }
private:
    CaptionEngine* e_ = nullptr;
};

class Stream {
public:
    explicit Stream(Options options = {}) { detail::check(captions_stream_create(options.get(), &s_)); }
    Stream(Stream&& o) noexcept : s_(std::exchange(o.s_, nullptr)) {}
    Stream& operator=(Stream&& o) noexcept { std::swap(s_, o.s_); return *this; }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { captions_stream_destroy(s_); }

    void push(const AudioCaptionSpan& span) { detail::check(captions_stream_push(s_, &span)); }
    [[nodiscard]] std::string text() { return captions_stream_text(s_); }
    void finish() { detail::check(captions_stream_finish(s_)); }
    void reset() { captions_stream_reset(s_); }
private:
    CaptionStream* s_ = nullptr;
};

// Any audio/video file as mono float at `sample_rate`.
[[nodiscard]] inline std::vector<float> decode_file(const std::string& path, std::uint32_t sample_rate = 16000,
                                                    const std::string& ffmpeg = {}) {
    float* samples = nullptr;
    size_t count = 0;
    detail::check(captions_decode_file(path.c_str(), sample_rate, ffmpeg.empty() ? nullptr : ffmpeg.c_str(),
                                       &samples, &count));
    std::vector<float> out(samples, samples + count);
    captions_samples_free(samples);
    return out;
}

} // namespace captions
