// API contract tests for caption_engine, through the public headers only.
//   test_caption_api <speech.wav>
#include <captions/captions.hpp>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what << '\n';
    if (!ok) ++failures;
}
std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> out;
    std::string w;
    for (char c : text + ' ') {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '\'') w += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        else if (!w.empty()) { out.push_back(w); w.clear(); }
    }
    return out;
}
// Fraction of `a`'s words that also occur in `b`.
double overlap(const std::string& a, const std::string& b) {
    const auto wa = words(a), wb = words(b);
    const std::multiset<std::string> pool(wb.begin(), wb.end());
    size_t hit = 0;
    for (const auto& w : wa) hit += pool.count(w) ? 1 : 0;
    return wa.empty() ? 0 : static_cast<double>(hit) / wa.size();
}
std::string clip_text(const captions::Result& r, std::uint64_t clip) {
    std::string t;
    for (const auto& s : r.segments()) if (s.clip_id == clip) t += std::string(s.text) + ' ';
    return t;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) { std::cerr << "usage: test_caption_api <speech.wav>\n"; return 2; }
    std::cout << "caption_engine " << captions_version() << '\n';

    // Argument validation never throws across the C boundary.
    CaptionResult* none = nullptr;
    check(captions_transcribe(nullptr, nullptr, 0, &none) == CAPTIONS_ERROR_INVALID_ARGUMENT && none == nullptr,
          "NULL engine is rejected");
    CaptionOptions unset{};  // struct_size 0: captions_options_init was not called
    CaptionEngine* e = nullptr;
    check(captions_engine_create(&unset, &e) == CAPTIONS_ERROR_INVALID_ARGUMENT && *captions_last_error() != '\0',
          "options without captions_options_init are rejected with a message");

    captions::Engine engine;
    const auto pcm16 = captions::decode_file(argv[1], 16000);
    const auto pcm44 = captions::decode_file(argv[1], 44100);
    check(std::abs(static_cast<double>(pcm44.size()) / 44100 - static_cast<double>(pcm16.size()) / 16000) < 0.01,
          "decode_file at 16 kHz and 44.1 kHz gives the same duration");

    {
        const float bad = 0;
        const AudioCaptionSpan zero_rate{&bad, 1, 0, 0, 1};
        bool threw = false;
        try { (void)engine.transcribe({&zero_rate, 1}); } catch (const captions::Error& err) {
            threw = err.status() == CAPTIONS_ERROR_INVALID_ARGUMENT;
        }
        check(threw, "sample_rate 0 is rejected as an invalid argument");
    }

    // Three spans in one call: 16 kHz at t=100 s (clip 7), the same speech at
    // 44.1 kHz at t=0 (clip 9), and an empty span (clip 11).
    const double duration = static_cast<double>(pcm16.size()) / 16000;
    const std::vector<AudioCaptionSpan> spans = {
        {pcm16.data(), pcm16.size(), 16000, 100.0, 7},
        {pcm44.data(), pcm44.size(), 44100, 0.0, 9},
        {nullptr, 0, 16000, 50.0, 11},
    };
    const auto r = engine.transcribe(spans);
    std::set<std::uint64_t> clips;
    bool in_range = true, sorted = true;
    double previous = -1;
    for (const auto& s : r.segments()) {
        clips.insert(s.clip_id);
        const double origin = s.clip_id == 7 ? 100.0 : 0.0;
        in_range = in_range && s.start_sec >= origin - 0.01 && s.end_sec <= origin + duration + 0.5;
        for (const auto& w : captions::Result::words(s))
            in_range = in_range && w.start_sec >= origin - 0.01 && w.end_sec <= origin + duration + 0.5;
        sorted = sorted && s.start_sec >= previous;
        previous = s.start_sec;
    }
    check(clips == std::set<std::uint64_t>{7, 9}, "segments carry their clip_id; the empty span yields none");
    check(in_range, "segment and word times sit inside their span on the timeline");
    check(sorted, "segments are sorted by timeline time");
    const auto text7 = clip_text(r, 7), text9 = clip_text(r, 9);
    check(!text7.empty() && overlap(text7, text9) >= 0.9 && overlap(text9, text7) >= 0.9,
          "44.1 kHz input transcribes like 16 kHz input (>= 90% shared words)");
    bool cues_ok = r.cues().size() > 0;
    for (const auto& c : r.cues()) cues_ok = cues_ok && c.end_sec > c.start_sec && (c.clip_id == 7 || c.clip_id == 9);
    check(cues_ok, "cues have positive duration and a valid clip_id");
    check(std::abs(r.audio_seconds() - 2 * duration) < 0.05, "audio_seconds counts every span");

    const auto srt = r.render(CAPTIONS_FORMAT_SRT), vtt = r.render(CAPTIONS_FORMAT_VTT);
    const auto json = r.render(CAPTIONS_FORMAT_JSON), txt = r.render(CAPTIONS_FORMAT_TXT);
    check(srt.rfind("1\n00:00:0", 0) == 0 && srt.find("00:01:4") != std::string::npos,
          "SRT is timeline-timed (clip 9 near 0 s, clip 7 near 100 s)");
    check(vtt.rfind("WEBVTT", 0) == 0 && !txt.empty(), "VTT and TXT render");
    check(json.find("\"clip_id\":7") != std::string::npos && json.find("\"clip_id\":9") != std::string::npos,
          "JSON carries clip ids");

    // Live: 100 ms spans of 44.1 kHz audio, resampled incrementally.
    captions::Stream stream;
    const size_t step = 4410;
    for (size_t i = 0; i < pcm44.size(); i += step)
        stream.push({pcm44.data() + i, std::min(step, pcm44.size() - i), 44100, i / 44100.0, 9});
    bool rate_rejected = false;
    try { stream.push({pcm16.data(), 160, 16000, 0, 9}); } catch (const captions::Error& err) {
        rate_rejected = err.status() == CAPTIONS_ERROR_INVALID_ARGUMENT;
    }
    stream.finish();
    const auto live = stream.text();
    check(rate_rejected, "a stream rejects a sample-rate change");
    check(overlap(text7, live) >= 0.8, "live transcript of resampled 100 ms spans matches batch (>= 80% words)");

    std::cout << (failures ? "FAILED: " : "All passed: ") << failures << " failure(s)\n"
              << "batch: " << text7 << "\nlive:  " << live << '\n';
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
