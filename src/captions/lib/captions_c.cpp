// C API over captions::CaptionEngine (batch) and captions::StreamingOnnxAsr
// (live). Converts AudioCaptionSpan timelines to and from the engine's
// 16 kHz, per-recording view. No exception crosses the C boundary.
#include <captions/captions.h>
#include <captions/caption_engine.hpp>
#include <captions/streaming_asr.hpp>
#include <captions/resample.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace fs = std::filesystem;
using captions::Resampler;

namespace {
thread_local std::string g_last_error;

// UTF-8 C string -> path (std::filesystem::u8path is deprecated in C++20).
fs::path utf8_path(const char* s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s))); }
// Environment variable or "" (portable; MSVC deprecates std::getenv).
std::string env_var(const char* name) {
#ifdef _MSC_VER
    char* value = nullptr;
    size_t size = 0;
    if (_dupenv_s(&value, &size, name) != 0 || !value) return {};
    std::string out(value);
    std::free(value);
    return out;
#else
    const char* value = std::getenv(name);
    return value ? value : "";
#endif
}
constexpr std::uint32_t kModelRate = 16000;

CaptionStatus fail(CaptionStatus status, const std::string& message) {
    g_last_error = message;
    return status;
}
// Runs `body`, mapping exceptions to status codes and the thread's last error.
template <typename F>
CaptionStatus guarded(CaptionStatus on_runtime_error, F&& body) {
    try {
        g_last_error.clear();
        body();
        return CAPTIONS_OK;
    } catch (const std::invalid_argument& e) {
        return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, e.what());
    } catch (const std::exception& e) {
        return fail(on_runtime_error, e.what());
    } catch (...) {
        return fail(on_runtime_error, "unknown error");
    }
}

// Directory containing this DLL (or executable, for static builds).
fs::path module_dir() {
#ifdef _WIN32
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&module_dir), &module)) {
        wchar_t buffer[32768];
        const DWORD n = GetModuleFileNameW(module, buffer, static_cast<DWORD>(std::size(buffer)));
        if (n > 0 && n < std::size(buffer)) return fs::path(std::wstring(buffer, n)).parent_path();
    }
#endif
    return {};
}

// options.model_root, then $CAPTIONS_MODEL_ROOT, then beside the library,
// then the source tree the library was built from.
fs::path resolve_model_root(const CaptionOptions& o) {
    if (o.model_root && *o.model_root) return utf8_path(o.model_root);
    if (const auto env = env_var("CAPTIONS_MODEL_ROOT"); !env.empty()) return utf8_path(env.c_str());
    if (const auto dir = module_dir(); !dir.empty())
        for (const auto& candidate : {dir / "models", dir.parent_path() / "share" / "captions" / "models"})
            if (fs::exists(candidate / "parakeet-tdt-110m")) return candidate;
    return captions::model_root();
}

CaptionOptions effective(const CaptionOptions* given) {
    CaptionOptions o;
    captions_options_init(&o);
    if (!given) return o;
    if (given->struct_size < sizeof(std::uint32_t) || given->struct_size > sizeof(CaptionOptions))
        throw std::invalid_argument("CaptionOptions.struct_size is not set: call captions_options_init first");
    // Callers built against an older, shorter struct keep defaults for new fields.
    std::memcpy(&o, given, given->struct_size);
    o.struct_size = sizeof(CaptionOptions);
    return o;
}

std::vector<captions::HotwordPhrase> hotwords_of(const CaptionOptions& o) {
    std::vector<captions::HotwordPhrase> out;
    if (o.hotword_count && !o.hotwords) throw std::invalid_argument("hotwords is NULL but hotword_count > 0");
    for (size_t i = 0; i < o.hotword_count; ++i) {
        if (!o.hotwords[i]) throw std::invalid_argument("hotwords contains a NULL entry");
        for (auto& p : captions::parse_hotwords(o.hotwords[i])) out.push_back(std::move(p));
    }
    return out;
}

void check_span(const AudioCaptionSpan& s, size_t index) {
    const std::string where = "span " + std::to_string(index) + ": ";
    if (s.total_samples > 0 && !s.pcm_samples) throw std::invalid_argument(where + "pcm_samples is NULL");
    if (s.sample_rate < 8000 || s.sample_rate > 768000)
        throw std::invalid_argument(where + "sample_rate must be 8000..768000 (got " + std::to_string(s.sample_rate) + ")");
    if (!std::isfinite(s.timeline_in_sec)) throw std::invalid_argument(where + "timeline_in_sec is not finite");
}

std::string json_quote(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '\\' || c == '"') { out += '\\'; out += static_cast<char>(c); }
        else if (c == '\n') out += "\\n";
        else if (c < 32) out += ' ';
        else out += static_cast<char>(c);
    }
    return out + '"';
}
} // namespace

// ---- Engine and result ------------------------------------------------------

struct CaptionEngine {
    captions::CaptionEngine engine;
    captions::CueOptions cue;
    std::mutex mutex;
    explicit CaptionEngine(captions::CaptionEngineConfig c) : engine(std::move(c)) {}
};

namespace {
// The public result plus the storage its pointers refer to.
struct ResultImpl : CaptionResult {
    std::deque<std::string> strings;  // deque: element addresses never move
    std::vector<std::vector<CaptionWord>> words;
    std::vector<CaptionSegment> segment_list;
    std::vector<CaptionCue> cue_list;
    std::vector<captions::SegmentResult> timeline_segments;  // for render()
    std::vector<captions::Cue> timeline_cues;
    std::vector<std::uint64_t> segment_clip, cue_clip;
    std::map<int, std::string> rendered;
    const char* keep(std::string s) { strings.push_back(std::move(s)); return strings.back().c_str(); }
};
} // namespace

extern "C" {

CAPTIONS_API const char* captions_last_error(void) { return g_last_error.c_str(); }

CAPTIONS_API const char* captions_version(void) { return "1.0.0"; }

CAPTIONS_API void captions_options_init(CaptionOptions* o) {
    if (!o) return;
    *o = CaptionOptions{};
    o->struct_size = sizeof(CaptionOptions);
    o->threads = 0;
    o->use_vad = 1;
    o->min_confidence = 0.6F;
    o->speech_floor = 0.3F;
    o->hotword_boost = 2.0F;
    o->cue_line_chars = 42;
    o->cue_max_seconds = 6.0;
    o->live_lookahead_ms = 480;
    o->live_agc = 1;
}

CAPTIONS_API CaptionStatus captions_engine_create(const CaptionOptions* options, CaptionEngine** out_engine) {
    if (!out_engine) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "out_engine is NULL");
    *out_engine = nullptr;
    return guarded(CAPTIONS_ERROR_MODEL, [&] {
        const auto o = effective(options);
        if (o.threads < 0) throw std::invalid_argument("threads must be >= 0");
        const fs::path root = resolve_model_root(o);
        captions::CaptionEngineConfig c;
        c.models = root / "parakeet-tdt-110m";
        c.vad = root / "silero-vad" / "silero_vad.onnx";
        c.workers = o.threads;
        c.use_vad = o.use_vad != 0;
        c.min_confidence = o.min_confidence;
        c.speech_floor = o.speech_floor;
        c.hotwords = hotwords_of(o);
        c.hotword_boost = o.hotword_boost;
        auto engine = std::make_unique<CaptionEngine>(std::move(c));
        engine->cue.line_chars = o.cue_line_chars ? o.cue_line_chars : 42;
        engine->cue.max_seconds = o.cue_max_seconds > 0 ? o.cue_max_seconds : 6.0;
        *out_engine = engine.release();
    });
}

CAPTIONS_API void captions_engine_destroy(CaptionEngine* engine) { delete engine; }

CAPTIONS_API CaptionStatus captions_transcribe(CaptionEngine* engine, const AudioCaptionSpan* spans,
                                               size_t span_count, CaptionResult** out_result) {
    if (!out_result) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "out_result is NULL");
    *out_result = nullptr;
    if (!engine) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "engine is NULL");
    if (span_count && !spans) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "spans is NULL but span_count > 0");
    return guarded(CAPTIONS_ERROR_RUNTIME, [&] {
        const auto started = std::chrono::steady_clock::now();
        for (size_t i = 0; i < span_count; ++i) check_span(spans[i], i);

        // Bring every span to the models' rate (16 kHz spans are used in place).
        std::vector<std::vector<float>> converted(span_count);
        std::vector<std::span<const float>> audio(span_count);
        double audio_seconds = 0;
        for (size_t i = 0; i < span_count; ++i) {
            const auto& s = spans[i];
            audio_seconds += static_cast<double>(s.total_samples) / s.sample_rate;
            if (s.sample_rate == kModelRate) { audio[i] = {s.pcm_samples, s.total_samples}; continue; }
            converted[i] = Resampler(s.sample_rate, kModelRate).run(s.pcm_samples, s.total_samples);
            audio[i] = converted[i];
        }

        std::vector<std::vector<captions::SegmentResult>> per_span;
        {
            std::lock_guard lock(engine->mutex);
            if (span_count == 1) per_span.push_back(engine->engine.transcribe_pcm(audio[0]));  // adaptive segmentation
            else if (span_count > 1) per_span = engine->engine.transcribe_batch(audio);
        }

        auto result = std::make_unique<ResultImpl>();
        // Shift to the timeline, build cues per clip, then merge by time.
        struct Tagged { captions::SegmentResult segment; std::uint64_t clip; };
        std::vector<Tagged> segments;
        std::vector<std::pair<captions::Cue, std::uint64_t>> cues;
        for (size_t i = 0; i < per_span.size(); ++i) {
            const double offset = spans[i].timeline_in_sec;
            for (auto& seg : per_span[i]) {
                seg.start += offset; seg.end += offset;
                for (auto& w : seg.words) { w.start += offset; w.end += offset; }
            }
            for (auto& cue : captions::build_cues(per_span[i], engine->cue)) cues.push_back({std::move(cue), spans[i].clip_id});
            for (auto& seg : per_span[i]) segments.push_back({std::move(seg), spans[i].clip_id});
        }
        std::stable_sort(segments.begin(), segments.end(),
                         [](const Tagged& a, const Tagged& b) { return a.segment.start < b.segment.start; });
        std::stable_sort(cues.begin(), cues.end(), [](const auto& a, const auto& b) { return a.first.start < b.first.start; });

        result->words.resize(segments.size());
        for (size_t i = 0; i < segments.size(); ++i) {
            const auto& s = segments[i].segment;
            for (const auto& w : s.words)
                result->words[i].push_back({result->keep(w.text), w.start, w.end, w.confidence});
            result->segment_list.push_back({segments[i].clip, s.start, s.end, result->keep(s.text),
                                            result->words[i].data(), result->words[i].size(), s.speech_probability});
            result->timeline_segments.push_back(s);
            result->segment_clip.push_back(segments[i].clip);
        }
        for (const auto& [cue, clip] : cues) {
            result->cue_list.push_back({clip, cue.start, cue.end, result->keep(cue.text)});
            result->timeline_cues.push_back(cue);
            result->cue_clip.push_back(clip);
        }
        result->segments = result->segment_list.data();
        result->segment_count = result->segment_list.size();
        result->cues = result->cue_list.data();
        result->cue_count = result->cue_list.size();
        result->audio_seconds = audio_seconds;
        result->compute_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        *out_result = result.release();
    });
}

CAPTIONS_API const char* captions_result_render(CaptionResult* result, CaptionFormat format) {
    if (!result) { g_last_error = "result is NULL"; return ""; }
    auto* r = static_cast<ResultImpl*>(result);
    const auto cached = r->rendered.find(format);
    if (cached != r->rendered.end()) return cached->second.c_str();
    std::string text;
    try {
        switch (format) {
        case CAPTIONS_FORMAT_SRT: text = captions::render(captions::CaptionFormat::srt, r->timeline_segments, r->timeline_cues); break;
        case CAPTIONS_FORMAT_VTT: text = captions::render(captions::CaptionFormat::vtt, r->timeline_segments, r->timeline_cues); break;
        case CAPTIONS_FORMAT_TXT: text = captions::render(captions::CaptionFormat::txt, r->timeline_segments, r->timeline_cues); break;
        case CAPTIONS_FORMAT_JSON: {
            // Like the CLI's JSON, plus the originating clip of every segment and cue.
            std::ostringstream out;
            out << std::fixed << std::setprecision(3) << "{\"segments\":[\n";
            for (size_t i = 0; i < r->segment_list.size(); ++i) {
                const auto& s = r->segment_list[i];
                out << "{\"clip_id\":" << s.clip_id << ",\"start\":" << s.start_sec << ",\"end\":" << s.end_sec
                    << ",\"text\":" << json_quote(s.text) << ",\"words\":[";
                for (size_t j = 0; j < s.word_count; ++j)
                    out << (j ? "," : "") << "{\"word\":" << json_quote(s.words[j].text) << ",\"start\":" << s.words[j].start_sec
                        << ",\"end\":" << s.words[j].end_sec << ",\"confidence\":" << s.words[j].confidence << '}';
                out << "]}" << (i + 1 < r->segment_list.size() ? ",\n" : "\n");
            }
            out << "],\n\"cues\":[\n";
            for (size_t i = 0; i < r->cue_list.size(); ++i) {
                const auto& c = r->cue_list[i];
                out << "{\"clip_id\":" << c.clip_id << ",\"start\":" << c.start_sec << ",\"end\":" << c.end_sec
                    << ",\"text\":" << json_quote(c.text) << '}' << (i + 1 < r->cue_list.size() ? ",\n" : "\n");
            }
            out << "]}\n";
            text = out.str();
            break;
        }
        default: g_last_error = "unknown CaptionFormat"; return "";
        }
    } catch (const std::exception& e) { g_last_error = e.what(); return ""; }
    return r->rendered.emplace(format, std::move(text)).first->second.c_str();
}

CAPTIONS_API void captions_result_free(CaptionResult* result) { delete static_cast<ResultImpl*>(result); }

} // extern "C"

// ---- Streaming ---------------------------------------------------------------

struct CaptionStream {
    captions::StreamingOnnxAsr asr;
    std::unique_ptr<Resampler> resampler;
    std::uint32_t rate = 0;
    std::string text;
    std::vector<float> converted;
    explicit CaptionStream(captions::StreamingAsrConfig c) : asr(std::move(c)) {}
};

extern "C" {

CAPTIONS_API CaptionStatus captions_stream_create(const CaptionOptions* options, CaptionStream** out_stream) {
    if (!out_stream) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "out_stream is NULL");
    *out_stream = nullptr;
    return guarded(CAPTIONS_ERROR_MODEL, [&] {
        const auto o = effective(options);
        if (o.live_lookahead_ms != 480 && o.live_lookahead_ms != 1040)
            throw std::invalid_argument("live_lookahead_ms must be 480 or 1040");
        const auto files = captions::model_files(resolve_model_root(o) /
                                                 ("nemo-streaming-" + std::to_string(o.live_lookahead_ms) + "ms"));
        captions::StreamingAsrConfig c;
        c.encoder = files.encoder; c.decoder = files.decoder; c.joiner = files.joiner; c.tokens = files.tokens;
        c.threads = std::clamp(o.threads == 0 ? 2 : o.threads, 1, 4);
        c.agc = o.live_agc != 0;
        c.hotwords = hotwords_of(o);
        c.hotword_boost = o.hotword_boost;
        *out_stream = new CaptionStream(std::move(c));
    });
}

CAPTIONS_API CaptionStatus captions_stream_push(CaptionStream* stream, const AudioCaptionSpan* span) {
    if (!stream || !span) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "stream or span is NULL");
    return guarded(CAPTIONS_ERROR_RUNTIME, [&] {
        check_span(*span, 0);
        if (stream->rate == 0) {
            stream->rate = span->sample_rate;
            if (span->sample_rate != kModelRate) stream->resampler = std::make_unique<Resampler>(span->sample_rate, kModelRate);
        } else if (span->sample_rate != stream->rate) {
            throw std::invalid_argument("all spans pushed to a stream must share one sample_rate (stream is " +
                                        std::to_string(stream->rate) + " Hz)");
        }
        if (!stream->resampler) { stream->asr.accept({span->pcm_samples, span->total_samples}); return; }
        stream->converted.clear();
        stream->resampler->push(span->pcm_samples, span->total_samples, stream->converted);
        stream->asr.accept(stream->converted);
    });
}

CAPTIONS_API const char* captions_stream_text(CaptionStream* stream) {
    if (!stream) return "";
    stream->text = stream->asr.text();
    return stream->text.c_str();
}

CAPTIONS_API CaptionStatus captions_stream_finish(CaptionStream* stream) {
    if (!stream) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "stream is NULL");
    return guarded(CAPTIONS_ERROR_RUNTIME, [&] {
        if (stream->resampler) {
            stream->converted.clear();
            stream->resampler->flush(stream->converted);
            stream->asr.accept(stream->converted);
        }
        stream->asr.finish();
    });
}

CAPTIONS_API void captions_stream_reset(CaptionStream* stream) {
    if (!stream) return;
    stream->asr.reset();
    if (stream->resampler) stream->resampler->reset();
}

CAPTIONS_API void captions_stream_destroy(CaptionStream* stream) { delete stream; }

CAPTIONS_API CaptionStatus captions_decode_file(const char* path, std::uint32_t sample_rate, const char* ffmpeg_path,
                                                float** out_samples, size_t* out_count) {
    if (!path || !out_samples || !out_count) return fail(CAPTIONS_ERROR_INVALID_ARGUMENT, "path, out_samples or out_count is NULL");
    *out_samples = nullptr;
    *out_count = 0;
    return guarded(CAPTIONS_ERROR_RUNTIME, [&] {
        const std::uint32_t rate = sample_rate ? sample_rate : kModelRate;
        if (rate < 8000 || rate > 768000) throw std::invalid_argument("sample_rate must be 8000..768000");
        const auto audio = captions::load_audio(utf8_path(path), ffmpeg_path ? utf8_path(ffmpeg_path) : fs::path{}, rate);
        auto* buffer = static_cast<float*>(std::malloc(std::max<size_t>(1, audio.size()) * sizeof(float)));
        if (!buffer) throw std::runtime_error("out of memory");
        std::copy(audio.begin(), audio.end(), buffer);
        *out_samples = buffer;
        *out_count = audio.size();
    });
}

CAPTIONS_API void captions_samples_free(float* samples) { std::free(samples); }

} // extern "C"
