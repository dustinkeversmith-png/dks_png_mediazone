# Captions

Offline speech-to-text captions on the CPU. No GPU, Python or network access
is needed at run time.

You get two things from one build:

- **`caption_engine`**: a library (DLL + import lib, or static) with a C API.
  You pass it PCM spans placed on your project's timeline, and it returns
  words, segments and caption cues on that same timeline, each tagged with
  its source clip.
- **`captions`**: a command-line tool for files, video and the microphone.

| Mode | Model | Speed (Ryzen 5 5600X, 6 cores) |
| --- | --- | --- |
| Batch (recorded audio) | NVIDIA Parakeet TDT 110M + Silero VAD | ~160–225× real time |
| Live (streaming) | NVIDIA FastConformer, cache-aware streaming | ~13–19× real time per stream; first words after ~0.6 s |

For accuracy on clean, noisy, far-field and out-of-domain audio, see
[models/int8_zip/README.md](models/int8_zip/README.md).

> **Note on accuracy:** this is about as far as the current model goes. To get
> better accuracy, we will have to fill in more model weights (a larger or
> higher-precision model) or add more supplementary error correction, such as a
> language model that rescores uncertain words. Segmentation and decoder tuning
> made no consistent difference.

---

## 1. Build

### Prerequisites (Windows x64)

- Visual Studio 2022 (MSVC, C++20) and CMake ≥ 3.20.
- ONNX Runtime 1.26 (CPU) in `dependencies/onnxruntime/`. The repository
  shares it with the speech-synthesis project.
- `dependencies/ffmpeg/bin/ffmpeg.exe`, only for decoding compressed audio
  and video files. Raw PCM spans and WAV files don't need it.
- The models, about 270 MB, fetched once. Each download is pinned and
  SHA-256 checked. After building, `-Pack` shrinks the batch encoder from
  131 MB to 73 MB: same speed, about 0.2 points more WER on average.

  ```powershell
  ./src/captions/models/int8_zip/scripts/fetch_models.ps1             # batch + live + VAD
  ./src/captions/models/int8_zip/scripts/fetch_models.ps1 -Live1040   # optional 1040 ms live model
  ```

### Configure, build, test

From the repository root:

```powershell
cmake -S . -B build
cmake --build build --config Release --target caption_engine captions
ctest --test-dir build -C Release --output-on-failure
```

This produces, in `build/bin/Release/`:

| File | What it is |
| --- | --- |
| `caption_engine.dll` (+ `build/src/captions/Release/caption_engine.lib`) | The library |
| `onnxruntime.dll`, `kaldi-native-fbank-core.dll` | Its runtime dependencies |
| `captions.exe` | The CLI (`--help`) |
| `caption_timeline.exe` | Example: captions several files placed on one 48 kHz timeline |
| `test_caption_api.exe` | API contract tests (also run by ctest) |

CMake options:

| Option | Default | Effect |
| --- | --- | --- |
| `CAPTIONS_LIB_STATIC` | `OFF` | Build `caption_engine` as a static library, for in-tree use via `add_subdirectory`. `CAPTIONS_STATIC` is defined for consumers automatically. |
| `CAPTIONS_INSTALL_MODELS` | `OFF` | `cmake --install` also copies the models to `share/captions/models` |

### Install as an SDK

```powershell
cmake --build build --config Release --target caption_engine
cmake --install build --config Release --prefix C:/sdk/captions
```

```
C:/sdk/captions/
  include/captions/captions.h       C API
  include/captions/captions.hpp     header-only C++ wrapper
  lib/caption_engine.lib            import library
  lib/cmake/captions/               find_package(captions) -> captions::caption_engine
  bin/caption_engine.dll  bin/onnxruntime.dll  bin/kaldi-native-fbank-core.dll
  share/captions/models/            (only with -DCAPTIONS_INSTALL_MODELS=ON)
```

### Use it from another project

**With CMake:**

```cmake
find_package(captions 1.0 REQUIRED)          # -DCMAKE_PREFIX_PATH=C:/sdk/captions
target_link_libraries(my_app PRIVATE captions::caption_engine)
```

**Without CMake:** add `include/` to the include path, link
`caption_engine.lib`, and ship the three DLLs from `bin/` next to your
executable.

Only plain C functions cross the DLL boundary. Your project can use any
compiler, runtime library or C++ standard, or no C++ at all; the header is
valid C99.

### Where the library finds its models

The first match wins:

1. `CaptionOptions.model_root`
2. The environment variable `CAPTIONS_MODEL_ROOT`
3. `models/` next to `caption_engine.dll`, or `../share/captions/models`
   relative to it (the installed layout with `CAPTIONS_INSTALL_MODELS`)
4. The source tree the library was built from
   (`src/captions/models/int8_zip/models`)

A model root contains `parakeet-tdt-110m/`, `silero-vad/` and
`nemo-streaming-480ms/`, plus `nemo-streaming-1040ms/` if you fetched it.

---

## 2. The input format: `AudioCaptionSpan`

```c
typedef struct AudioCaptionSpan {
    const float* pcm_samples;  /* mono, normalized to [-1, 1]                    */
    size_t total_samples;      /* number of samples in pcm_samples                */
    uint32_t sample_rate;      /* 16000 avoids resampling; 8000..768000 accepted  */
    double timeline_in_sec;    /* where sample 0 sits on the project timeline     */
    uint64_t clip_id;          /* originating timeline clip, copied to the output */
} AudioCaptionSpan;
```

**Samples:**

- One channel of float samples in [-1, 1]. Mix multichannel audio down
  before passing it in.
- Any rate from 8 kHz to 768 kHz. 16 kHz is used as is; other rates are
  converted with a band-limited resampler (Kaiser-windowed sinc, low-pass at
  95% of 8 kHz), so 44.1 and 48 kHz project audio doesn't alias.
- `pcm_samples` may be NULL only when `total_samples` is 0.

**Timeline:**

- Every time in a result is `timeline_in_sec + offset within the span`.
- Spans may overlap on the timeline (several tracks), and each is
  transcribed independently.

**Clip:** `clip_id` is copied unchanged onto every segment, word and cue that
comes from the span.

**Lifetime:** the library reads the samples only during the call. It never
keeps the pointer.

## 3. Batch API (recorded audio)

```c
#include <captions/captions.h>

CaptionOptions options;
captions_options_init(&options);              /* always start from the defaults */

CaptionEngine* engine;
if (captions_engine_create(&options, &engine) != CAPTIONS_OK) {
    fprintf(stderr, "%s\n", captions_last_error());
}

AudioCaptionSpan spans[] = {
    { dialog_pcm, dialog_count, 48000,  0.0, 101 },   /* clip 101 at 0 s    */
    { vo_pcm,     vo_count,     44100, 12.5, 202 },   /* clip 202 at 12.5 s */
};
CaptionResult* result;
captions_transcribe(engine, spans, 2, &result);

for (size_t i = 0; i < result->cue_count; ++i) {
    const CaptionCue* c = &result->cues[i];   /* timeline seconds, <= 2 lines */
    printf("[%llu] %.2f-%.2f %s\n", (unsigned long long)c->clip_id, c->start_sec, c->end_sec, c->text);
}
const char* srt = captions_result_render(result, CAPTIONS_FORMAT_SRT);  /* owned by result */

captions_result_free(result);
captions_engine_destroy(engine);
```

`captions_transcribe` handles all spans in one pass:

1. Each span is resampled to 16 kHz if needed.
2. Silero VAD splits each span into speech segments.
3. The segments of every span are decoded together, one shared model copy
   across all CPU threads.
4. Segments that are both low-confidence and unlike speech are dropped, so
   music beds and room tone don't produce invented words.
5. Cues are built per clip, then everything is merged in timeline order.

A single span is segmented adaptively, so short clips still use every core.

### Results

| Struct | Fields |
| --- | --- |
| `CaptionResult` | `segments`/`segment_count`, `cues`/`cue_count`, `audio_seconds`, `compute_seconds` |
| `CaptionSegment` | `clip_id`, `start_sec`, `end_sec`, `text` (punctuated, cased), `words`/`word_count`, `speech_probability` |
| `CaptionWord` | `text`, `start_sec`, `end_sec`, `confidence` (0–1, the model's own token probability) |
| `CaptionCue` | `clip_id`, `start_sec`, `end_sec`, `text`: at most 2 lines of `cue_line_chars` (lines separated by `\n`), at most `cue_max_seconds`, never overlapping within a clip |

Segments and cues are sorted by `start_sec`. Word times have 80 ms
resolution.

`captions_result_render(result, format)` returns SRT, VTT, TXT or JSON on the
timeline; the JSON includes `clip_id` and per-word times. Every pointer
reachable from a result stays valid until `captions_result_free`.

## 4. Streaming API (live audio)

```c
CaptionStream* stream;
captions_stream_create(&options, &stream);     /* options.live_lookahead_ms: 480 or 1040 */

while (capturing) {                             /* e.g. 10-100 ms buffers */
    AudioCaptionSpan span = { buffer, frames, 48000, now_sec, mic_clip };
    captions_stream_push(stream, &span);
    show(captions_stream_text(stream));        /* grows by appending */
}
captions_stream_finish(stream);                /* flush: final text */
captions_stream_destroy(stream);
```

- Spans can be any length. All spans on one stream must share one sample
  rate; they are resampled incrementally.
- Live text is lowercase and unpunctuated, without word timings. For
  finished captions, run the batch API on the recording afterwards.
- `captions_stream_reset` starts a new utterance without reloading the
  model.
- Automatic gain control (`live_agc`, on by default) boosts quiet or distant
  microphones. On meeting audio from a table microphone it cut WER from 62%
  to 44%.

## 5. C++ wrapper

`captions.hpp` is header-only RAII over the C API. Errors throw
`captions::Error`, which carries `status()`.

```cpp
#include <captions/captions.hpp>

captions::Options options;
options.hotwords = {"Kubernetes", "PostgreSQL :3"};   // optional domain terms
captions::Engine engine(options);

std::vector<float> pcm = captions::decode_file("interview.mp4", 48000);  // any media, via ffmpeg
AudioCaptionSpan span{pcm.data(), pcm.size(), 48000, 3600.0, 42};
captions::Result result = engine.transcribe({&span, 1});

for (const CaptionSegment& s : result.segments())
    for (const CaptionWord& w : captions::Result::words(s))
        use(w.text, w.start_sec, w.confidence);
std::string vtt = result.render(CAPTIONS_FORMAT_VTT);

captions::Stream live(options);
live.push(span);
live.finish();
std::string text = live.text();
```

## 6. Options

Call `captions_options_init` first. It sets `struct_size`, which lets later
library versions add fields without breaking binaries built against this
header.

| Field | Default | Meaning |
| --- | --- | --- |
| `model_root` | NULL | See "Where the library finds its models" |
| `threads` | 0 (all) | Batch worker threads; for streams, encoder threads (1–4, default 2) |
| `use_vad` | 1 | Silero VAD segmentation; 0 = RMS energy gate |
| `min_confidence`, `speech_floor` | 0.6, 0.3 | Hallucination filter: drop a segment whose mean word confidence < `min_confidence` AND mean speech probability < `speech_floor`; `min_confidence` 0 disables it |
| `hotwords`, `hotword_count` | none | Names or jargon to favour, as `"term"` or `"term :boost"`. They bias decoding toward your spellings. On earnings calls, 58 company terms went from 54% to 63% recognized with no WER cost. |
| `hotword_boost` | 2 | Bonus per matching token |
| `cue_line_chars`, `cue_max_seconds` | 42, 6 | Cue shape |
| `live_lookahead_ms` | 480 | Streams: 480 (first words ~0.6 s) or 1040 (~1.1 s, more accurate) |
| `live_agc` | 1 | Streams: boost audio quieter than −30 dBFS toward −23 dBFS |

## 7. Errors, threads, memory

**Errors:** every call returns a `CaptionStatus`:

- `CAPTIONS_OK`
- `CAPTIONS_ERROR_INVALID_ARGUMENT`: a NULL pointer, a bad rate, a non-finite
  sample or time, or options without `captions_options_init`.
- `CAPTIONS_ERROR_MODEL`: the models are missing or unreadable.
- `CAPTIONS_ERROR_RUNTIME`: an inference or I/O failure.

`captions_last_error()` returns the message for the last failure on the
calling thread. No C++ exception ever crosses the API.

**Threads:**

- An engine may be shared across threads. Calls on the same engine run one
  at a time, and each call already uses every core.
- Use one stream per live source, from one thread at a time.
- Create engines and streams once and reuse them: loading the models takes
  about 0.7 s.

**Memory:**

- Results, rendered strings and decoded samples belong to the library. Free
  them with `captions_result_free` and `captions_samples_free`.
- Batch input is converted to 16 kHz float internally, about 230 MB per hour
  of audio.

## 8. Speed (Ryzen 5 5600X, 6 cores / 12 threads)

| Input | Batch total (load + decode + transcribe) | Live total |
| --- | --- | --- |
| 25 s phone video (.mp4) | 1.1 s | 2.4 s (1.8 s at 1040 ms) |
| 3.6 min WAV, 44.1 kHz stereo | 2.4–2.5 s | 16.7 s (11.3 s) |
| 61 min AAC (.m4a) | 33–37 s | 303 s (214 s) |

The batch column predates the encoder rewrite and parallel VAD (see
`models/int8_zip/BATCH_ASR.md`), which roughly halved transcription time: 16 min
of speech now takes 4.9–6.0 s, against 10.8–12.6 s before on the same busy machine.
The first run after fetching a model spends a few extra seconds building and
caching the rewritten encoder.

Model load takes about 0.7 s. Decoding takes 0.08 s for the clip, 0.18 s for
the WAV, and about 1 s for the hour of AAC through ffmpeg. Raw PCM spans
skip decoding entirely.

## 9. Layout

| Path | What it is |
| --- | --- |
| `lib/include/captions/captions.h`, `captions.hpp` | Public C API and C++ wrapper |
| `lib/captions_c.cpp` | The API implementation: timeline mapping, results, streams |
| `lib/examples/caption_timeline.cpp`, `lib/tests/test_caption_api.cpp` | Example and API tests (public headers only) |
| `models/int8_zip/` | Engines: batch (Parakeet/NeMo + Zipformer2), streaming, VAD, hotwords, resampler; model docs and results |
| `app/captions.cpp` | The `captions` CLI |
| `benchmarks/scoring.hpp` | WER scorer and normalizer |
| `input/wav_reader.hpp` | WAV reader |
| `archive/` | Retired GMM-HMM and DSP experiments (not built) |
