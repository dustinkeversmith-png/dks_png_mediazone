#pragma once
#include <filesystem>
#include <string>

namespace captions::detail {
// Rewrites a NeMo FastConformer encoder export (INT8 or FP32 ONNX) for fast
// one-segment-at-a-time CPU inference and returns the new model, serialized.
// It reads and writes the ONNX protobuf directly; no other library is needed.
//
//   weights     U8 per tensor -> S8 per output column, 7 bits. Keeps AVX2 on
//               the U8xS8 kernels without saturating them, and a scale per
//               column is more precise than one per matrix.
//   pointwise   Conv1d(k=1) -> MatMul, with the convolution module kept
//               channels-last around it.
//   depthwise   back to FP32, as 2-D convolutions (blocked kernels).
//   positions   the projected relative-position tables are computed here
//               instead of on every call, up to kMaxEncoderFrames frames.
//   masks       removed: with one unpadded segment per call every frame is valid.
//
// The result only supports batch size 1 with length == frames, and at most
// kMaxEncoderFrames encoder output frames. Throws std::runtime_error if the
// graph is not the expected FastConformer export.
inline constexpr int kMaxEncoderFrames = 256;     // 80 ms each: 20.48 s, the longest default segment
inline constexpr int kGraphOptimizerVersion = 2;  // part of the cache key
std::string optimize_fastconformer(const std::filesystem::path& model);

// The same rewritten encoder as a small file (encoder.int5.pack): weights
// rounded to kPackBits bits per value and bit-packed, position tables to 8 bits.
// Not a plain ONNX file; unpack_encoder() turns it back into a serialized model
// that runs on the same kernels at the same speed.
inline constexpr int kPackBits = 5;
inline constexpr const char* kPackedEncoder = "encoder.int5.pack";
std::string pack_fastconformer(const std::filesystem::path& model);
// With `skeleton` (from make_skeleton()), the result is that optimized graph,
// with its weights filled in from the pack.
std::string unpack_encoder(const std::filesystem::path& pack, const std::filesystem::path& skeleton = {});
// ONNX Runtime's optimized form of an unpacked encoder without the weights the
// pack already holds: a few MB to cache instead of the whole model.
std::string make_skeleton(const std::filesystem::path& optimized, const std::string& unpacked,
                          const std::filesystem::path& pack);
} // namespace captions::detail
