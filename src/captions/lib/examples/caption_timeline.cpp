// caption_timeline: places media files one after another on a 48 kHz project
// timeline (one clip each, 2 s apart) and captions them in a single call.
//
//   caption_timeline interview.mp4 broll.wav outro.m4a [--srt timeline.srt]
//
// Uses only the public library (captions.hpp + caption_engine.dll).
#include <captions/captions.hpp>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) try {
    std::vector<std::string> inputs;
    std::string srt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--srt" && i + 1 < argc) srt = argv[++i];
        else inputs.push_back(a);
    }
    if (inputs.empty()) {
        std::cerr << "usage: caption_timeline <media>... [--srt out.srt]\n";
        return 2;
    }

    // A project timeline at 48 kHz: the library resamples to its models' rate.
    constexpr std::uint32_t kProjectRate = 48000;
    std::vector<std::vector<float>> pcm;
    std::vector<AudioCaptionSpan> spans;
    double cursor = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        pcm.push_back(captions::decode_file(inputs[i], kProjectRate));
        spans.push_back({pcm.back().data(), pcm.back().size(), kProjectRate, cursor, 1000 + i});
        cursor += static_cast<double>(pcm.back().size()) / kProjectRate + 2.0;
    }
    for (size_t i = 0; i < spans.size(); ++i) spans[i].pcm_samples = pcm[i].data();  // stable after all pushes

    captions::Engine engine;  // default options: models found automatically
    const captions::Result result = engine.transcribe(spans);

    for (const CaptionCue& cue : result.cues()) {
        std::string text = cue.text;
        for (char& c : text) if (c == '\n') c = ' ';
        std::printf("[clip %llu] %8.2f - %8.2f  %s\n", static_cast<unsigned long long>(cue.clip_id),
                    cue.start_sec, cue.end_sec, text.c_str());
    }
    std::fprintf(stderr, "%.1f s of audio in %.2f s (%.0fx real time)\n", result.audio_seconds(),
                 result.compute_seconds(), result.audio_seconds() / result.compute_seconds());
    if (!srt.empty()) {
        std::ofstream(srt, std::ios::binary) << result.render(CAPTIONS_FORMAT_SRT);
        std::fprintf(stderr, "wrote %s\n", srt.c_str());
    }
    return 0;
} catch (const captions::Error& e) {
    std::cerr << "caption error (" << e.status() << "): " << e.what() << '\n';
    return 1;
}
