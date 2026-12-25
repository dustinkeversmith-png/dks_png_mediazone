#pragma once
// Band-limited sample-rate conversion to the models' 16 kHz.
//
// Windowed-sinc interpolation evaluated at each output instant, with the
// kernel precomputed for every fractional phase of the rational ratio
// out/in (gcd-reduced). When downsampling, the kernel low-passes at 95% of
// the output Nyquist so nothing aliases into the speech band; each phase is
// normalized to unit DC gain. The kernel is centered (zero phase), so output
// sample n sits exactly at input time n * in/out: timestamps stay aligned.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace captions {

class Resampler {
public:
    Resampler(std::uint32_t in_rate, std::uint32_t out_rate);

    // Whole buffer, split across threads for long inputs. Output length is
    // ceil(n * out / in).
    std::vector<float> run(const float* input, std::size_t count) const;

    // Streaming: feed any number of samples, get the outputs whose kernel is
    // fully covered; flush() pads with zeros and emits the rest.
    void push(const float* input, std::size_t count, std::vector<float>& out);
    void flush(std::vector<float>& out);
    void reset();

    [[nodiscard]] bool passthrough() const { return in_ == out_; }
private:
    float at(const float* x, std::size_t n, std::uint64_t index) const;  // output `index`
    std::uint32_t in_, out_;
    std::uint64_t up_ = 1, down_ = 1;  // output n is at input position n * down_ / up_
    int half_ = 0;                     // kernel half-width in input samples
    std::vector<float> table_;         // [phase][2 * half_] taps
    // Streaming state: buffered input (absolute index of buf_[0] is base_) and
    // the next output index.
    std::vector<float> buf_;
    std::uint64_t base_ = 0, next_ = 0, consumed_ = 0;
};

} // namespace captions
