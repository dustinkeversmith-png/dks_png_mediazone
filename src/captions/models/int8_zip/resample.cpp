#include <captions/resample.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace captions {
namespace {
// Kaiser window, beta 8: about -80 dB sidelobes.
double kaiser(double x, double beta = 8.0) {  // x in [-1, 1]
    auto i0 = [](double v) {
        double sum = 1, term = 1;
        for (int k = 1; k < 32; ++k) { term *= (v / (2 * k)) * (v / (2 * k)); sum += term; }
        return sum;
    };
    if (std::abs(x) >= 1) return 0;
    return i0(beta * std::sqrt(1 - x * x)) / i0(beta);
}
} // namespace

Resampler::Resampler(std::uint32_t in_rate, std::uint32_t out_rate) : in_(in_rate), out_(out_rate) {
    if (in_rate < 1000 || in_rate > 768000 || out_rate < 1000 || out_rate > 768000)
        throw std::invalid_argument("sample rate must be 1 kHz .. 768 kHz");
    if (passthrough()) return;
    const std::uint64_t g = std::gcd(in_rate, out_rate);
    up_ = out_rate / g;
    down_ = in_rate / g;
    // Cutoff in cycles per input sample: 95% of the lower Nyquist.
    const double cutoff = 0.5 * 0.95 * std::min(1.0, static_cast<double>(out_rate) / in_rate);
    half_ = static_cast<int>(std::ceil(8.0 / (2 * cutoff)));  // ~8 zero crossings each side
    const int taps = 2 * half_;
    table_.assign(static_cast<size_t>(up_) * taps, 0.F);
    for (std::uint64_t p = 0; p < up_; ++p) {
        const double frac = static_cast<double>(p) / static_cast<double>(up_);  // position past the base sample
        double sum = 0;
        for (int k = 0; k < taps; ++k) {
            const double d = (k - half_ + 1) - frac;  // tap k reads input base + k - half_ + 1
            const double s = d == 0 ? 1.0 : std::sin(std::numbers::pi * 2 * cutoff * d) / (std::numbers::pi * 2 * cutoff * d);
            const double v = 2 * cutoff * s * kaiser(d / half_);
            table_[p * taps + k] = static_cast<float>(v);
            sum += v;
        }
        for (int k = 0; k < taps; ++k) table_[p * taps + k] = static_cast<float>(table_[p * taps + k] / sum);
    }
}

float Resampler::at(const float* x, std::size_t n, std::uint64_t index) const {
    const std::uint64_t pos = index * down_;
    const std::int64_t base = static_cast<std::int64_t>(pos / up_);
    const float* h = table_.data() + (pos % up_) * (2 * half_);
    double acc = 0;
    for (int k = 0; k < 2 * half_; ++k) {
        const std::int64_t i = base + k - half_ + 1;
        if (i >= 0 && static_cast<std::size_t>(i) < n) acc += static_cast<double>(x[i]) * h[k];
    }
    return static_cast<float>(acc);
}

std::vector<float> Resampler::run(const float* input, std::size_t count) const {
    if (passthrough()) return {input, input + count};
    const std::size_t total = static_cast<std::size_t>((count * up_ + down_ - 1) / down_);
    std::vector<float> out(total);
    // Independent outputs: split across threads for long recordings.
    const std::size_t threads = total < 160000 ? 1 : std::max(1U, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            const std::size_t b = total * t / threads, e = total * (t + 1) / threads;
            for (std::size_t i = b; i < e; ++i) out[i] = at(input, count, i);
        });
    for (auto& th : pool) th.join();
    return out;
}

void Resampler::push(const float* input, std::size_t count, std::vector<float>& out) {
    if (passthrough()) { out.insert(out.end(), input, input + count); return; }
    buf_.insert(buf_.end(), input, input + count);
    consumed_ += count;
    // Emit outputs whose last tap (base + half_) has arrived.
    for (;; ++next_) {
        const std::uint64_t pos = next_ * down_;
        const std::uint64_t base = pos / up_;
        if (base + half_ >= consumed_) break;
        const float* h = table_.data() + (pos % up_) * (2 * half_);
        double acc = 0;
        for (int k = 0; k < 2 * half_; ++k) {
            const std::int64_t i = static_cast<std::int64_t>(base) + k - half_ + 1;
            if (i >= static_cast<std::int64_t>(base_)) acc += static_cast<double>(buf_[static_cast<std::size_t>(i - static_cast<std::int64_t>(base_))]) * h[k];
        }
        out.push_back(static_cast<float>(acc));
    }
    // Keep only what future outputs can still read.
    const std::uint64_t keep_from = (next_ * down_) / up_ > static_cast<std::uint64_t>(half_)
        ? (next_ * down_) / up_ - half_ : 0;
    if (keep_from > base_) {
        buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(keep_from - base_));
        base_ = keep_from;
    }
}

void Resampler::flush(std::vector<float>& out) {
    if (passthrough()) return;
    const std::uint64_t total = (consumed_ * up_ + down_ - 1) / down_;
    const std::vector<float> zeros(static_cast<std::size_t>(half_) + 1, 0.F);
    const std::uint64_t real = consumed_;
    push(zeros.data(), zeros.size(), out);
    consumed_ = real;
    // Drop any outputs produced past the end of the real input.
    while (next_ > total && !out.empty()) { out.pop_back(); --next_; }
}

void Resampler::reset() {
    buf_.clear();
    base_ = next_ = consumed_ = 0;
}

} // namespace captions
