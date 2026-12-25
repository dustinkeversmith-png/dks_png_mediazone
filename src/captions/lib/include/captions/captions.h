/*
 * captions.h - C API of the caption engine library (caption_engine.dll / .lib).
 *
 * Input is a timeline of PCM spans (AudioCaptionSpan): mono float samples at
 * any rate, each placed on a project timeline and tagged with the clip it
 * came from. Output is words, segments and caption cues on that same
 * timeline, tagged with the originating clip_id.
 *
 *   CaptionOptions o;  captions_options_init(&o);
 *   CaptionEngine* e;  captions_engine_create(&o, &e);
 *   CaptionResult* r;  captions_transcribe(e, spans, span_count, &r);
 *   ... r->cues[i].start_sec, r->cues[i].text, captions_result_render(r, CAPTIONS_FORMAT_SRT) ...
 *   captions_result_free(r);  captions_engine_destroy(e);
 *
 * Plain C (C99) so the DLL can be used from any compiler or language.
 * captions.hpp wraps it in RAII C++. All strings are UTF-8. Every
 * pointer in a result stays valid until captions_result_free().
 */
#ifndef CAPTIONS_CAPTIONS_H
#define CAPTIONS_CAPTIONS_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && !defined(CAPTIONS_STATIC)
#  if defined(CAPTIONS_BUILDING_DLL)
#    define CAPTIONS_API __declspec(dllexport)
#  else
#    define CAPTIONS_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__)
#  define CAPTIONS_API __attribute__((visibility("default")))
#else
#  define CAPTIONS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CAPTIONS_VERSION_MAJOR 1
#define CAPTIONS_VERSION_MINOR 0
#define CAPTIONS_VERSION_PATCH 0

/* ---- Input ---------------------------------------------------------------- */

/* One contiguous run of mono audio on the project timeline. The library never
 * keeps the pointer past the call it was passed to. */
typedef struct AudioCaptionSpan {
    const float* pcm_samples;  /* mono, normalized to [-1, 1]                    */
    size_t total_samples;      /* number of samples in pcm_samples                */
    uint32_t sample_rate;      /* 16000 avoids resampling; 8000..768000 accepted  */
    double timeline_in_sec;    /* where sample 0 sits on the project timeline     */
    uint64_t clip_id;          /* originating timeline clip, copied to the output */
} AudioCaptionSpan;

/* ---- Status --------------------------------------------------------------- */

typedef enum CaptionStatus {
    CAPTIONS_OK = 0,
    CAPTIONS_ERROR_INVALID_ARGUMENT = 1, /* null pointer, bad rate, NaN samples... */
    CAPTIONS_ERROR_MODEL = 2,            /* model files missing or unreadable      */
    CAPTIONS_ERROR_RUNTIME = 3           /* inference or I/O failure               */
} CaptionStatus;

/* Message for the last failed call on this thread ("" if none). */
CAPTIONS_API const char* captions_last_error(void);
/* "1.0.0" */
CAPTIONS_API const char* captions_version(void);

/* ---- Options -------------------------------------------------------------- */

typedef struct CaptionOptions {
    uint32_t struct_size;      /* set by captions_options_init (ABI versioning)   */

    /* Directory holding parakeet-tdt-110m/, silero-vad/, nemo-streaming-480ms/.
     * NULL: $CAPTIONS_MODEL_ROOT, then "models" beside the DLL or
     * ../share/captions/models from it, then the source tree it was built from. */
    const char* model_root;
    int32_t threads;           /* worker threads; 0 = all hardware threads        */

    /* Robustness (batch) */
    int32_t use_vad;           /* 1: Silero VAD segmentation (default)            */
    float min_confidence;      /* hallucination filter: drop segments with mean   */
    float speech_floor;        /*   confidence < this AND speech prob < floor     */

    /* Domain terms, both modes: names/jargon to favour. Each entry is a term,
     * optionally "term :boost". */
    const char* const* hotwords;
    size_t hotword_count;
    float hotword_boost;       /* logit bonus per matching token (default 2)      */

    /* Cues */
    uint32_t cue_line_chars;   /* max characters per line, 2 lines per cue (42)   */
    double cue_max_seconds;    /* max cue duration (6)                            */

    /* Streaming (captions_stream_*) */
    int32_t live_lookahead_ms; /* 480 (first words ~0.6 s) or 1040 (~1.1 s)      */
    int32_t live_agc;          /* 1: boost quiet/distant microphones (default)    */
} CaptionOptions;

/* Fills defaults; always call before changing fields. */
CAPTIONS_API void captions_options_init(CaptionOptions* options);

/* ---- Results -------------------------------------------------------------- */

/* All times are seconds on the project timeline
 * (span.timeline_in_sec + offset within the span). */
typedef struct CaptionWord {
    const char* text;
    double start_sec, end_sec;
    float confidence;          /* 0..1, the model's own token probability         */
} CaptionWord;

typedef struct CaptionSegment {
    uint64_t clip_id;
    double start_sec, end_sec;
    const char* text;          /* punctuated, cased                               */
    const CaptionWord* words;
    size_t word_count;
    float speech_probability;  /* mean VAD probability over the segment           */
} CaptionSegment;

typedef struct CaptionCue {   /* display-ready: <= 2 lines, lines split by '\n'  */
    uint64_t clip_id;
    double start_sec, end_sec;
    const char* text;
} CaptionCue;

typedef struct CaptionResult {
    const CaptionSegment* segments;  /* sorted by start_sec                       */
    size_t segment_count;
    const CaptionCue* cues;          /* sorted by start_sec; never overlap within a clip */
    size_t cue_count;
    double audio_seconds;            /* total span duration processed             */
    double compute_seconds;          /* wall time of the call                     */
} CaptionResult;

typedef enum CaptionFormat {
    CAPTIONS_FORMAT_SRT = 0,
    CAPTIONS_FORMAT_VTT = 1,
    CAPTIONS_FORMAT_TXT = 2,
    CAPTIONS_FORMAT_JSON = 3         /* segments with clip_id and per-word times  */
} CaptionFormat;

/* ---- Batch (recorded audio) ------------------------------------------------ */

typedef struct CaptionEngine CaptionEngine;

/* Loads the models (~1 s). One engine serves any number of calls; calls on
 * the same engine are serialized, and each call already uses every core. */
CAPTIONS_API CaptionStatus captions_engine_create(const CaptionOptions* options, CaptionEngine** out_engine);
CAPTIONS_API void captions_engine_destroy(CaptionEngine* engine);

/* Captions every span in one batched pass. Spans may come from different
 * clips, rates and timeline positions, and may overlap on the timeline
 * (several tracks); each is transcribed independently. */
CAPTIONS_API CaptionStatus captions_transcribe(CaptionEngine* engine, const AudioCaptionSpan* spans,
                                               size_t span_count, CaptionResult** out_result);

/* The result as SRT / VTT / TXT / JSON. The string is owned by the result. */
CAPTIONS_API const char* captions_result_render(CaptionResult* result, CaptionFormat format);
CAPTIONS_API void captions_result_free(CaptionResult* result);

/* ---- Streaming (live audio) ------------------------------------------------ */

typedef struct CaptionStream CaptionStream;

/* Low-latency live captions (streaming FastConformer). One stream per
 * live source; push spans in timeline order as they arrive. */
CAPTIONS_API CaptionStatus captions_stream_create(const CaptionOptions* options, CaptionStream** out_stream);
/* All spans pushed to a stream must share one sample rate. */
CAPTIONS_API CaptionStatus captions_stream_push(CaptionStream* stream, const AudioCaptionSpan* span);
/* Text so far: grows by appending. Valid until the next call on the stream. */
CAPTIONS_API const char* captions_stream_text(CaptionStream* stream);
/* Flushes the model at end of input; text() then holds the final transcript. */
CAPTIONS_API CaptionStatus captions_stream_finish(CaptionStream* stream);
/* Starts an independent utterance without reloading the model. */
CAPTIONS_API void captions_stream_reset(CaptionStream* stream);
CAPTIONS_API void captions_stream_destroy(CaptionStream* stream);

/* ---- Convenience ----------------------------------------------------------- */

/* Decodes any audio/video file (WAV natively, anything else through ffmpeg)
 * to mono float at `sample_rate` (0 = 16000), ready for an AudioCaptionSpan.
 * ffmpeg_path may be NULL (dependencies/ffmpeg/bin/ffmpeg.exe above the
 * working directory, else PATH). Free with captions_samples_free. */
CAPTIONS_API CaptionStatus captions_decode_file(const char* path, uint32_t sample_rate, const char* ffmpeg_path,
                                                float** out_samples, size_t* out_count);
CAPTIONS_API void captions_samples_free(float* samples);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CAPTIONS_CAPTIONS_H */
