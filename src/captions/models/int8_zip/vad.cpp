#include <captions/vad.hpp>
#include "ort_graph.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>

namespace captions {
namespace {
constexpr int kContext = 64;     // v5 prepends the previous 64 samples to each chunk
constexpr int kWarmup = 16;      // chunks (0.5 s) decoded before a stripe's first scored chunk
constexpr int kMinStripe = 62;   // ~2 s: short files still get several parallel stripes
constexpr int kMaxStripe = 312;  // ~10 s: warm-up is then 5% of the work
constexpr int kBatch = 16;       // stripes per model call
constexpr int kState = 128;
} // namespace

struct SileroVad::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "vad"};
    detail::Graph graph;
    Impl(const std::filesystem::path& model, int threads) : graph(env, model, threads) {
        if (graph.inputs.size() != 3 || graph.outputs.size() != 2)
            throw std::runtime_error("Expected Silero VAD v5 (input, state, sr)");
    }
};

SileroVad::SileroVad(const std::filesystem::path& model, int threads)
    : impl_(std::make_unique<Impl>(model, 1)),
      threads_(threads > 0 ? threads : static_cast<int>(std::max(1U, std::thread::hardware_concurrency()))) {}
SileroVad::~SileroVad() = default;

std::vector<float> SileroVad::probabilities(std::span<const float> audio) {
    return std::move(probabilities(std::vector<std::span<const float>>{audio}).front());
}

// Every recording is cut into stripes. Stripes of similar length, whichever
// recording they come from, share a model call, and the threads share the calls:
// many short clips cost no more than one long recording.
std::vector<std::vector<float>> SileroVad::probabilities(const std::vector<std::span<const float>>& recordings) {
    std::vector<std::vector<float>> prob(recordings.size());
    struct Stripe { size_t recording; int first, count; };  // scored chunks [first, first + count)
    std::vector<Stripe> stripes;
    size_t total = 0;
    for (const auto& r : recordings) total += (r.size() + kChunk - 1) / kChunk;
    // Longer stripes waste less on warm-up; short inputs need enough of them to go round.
    const int target = std::clamp(static_cast<int>(total / static_cast<size_t>(threads_ * kBatch)), kMinStripe, kMaxStripe);
    for (size_t r = 0; r < recordings.size(); ++r) {
        const auto chunks = static_cast<int>((recordings[r].size() + kChunk - 1) / kChunk);
        prob[r].assign(static_cast<size_t>(chunks), 0.F);
        const int n = std::max(1, chunks / target), per = (chunks + n - 1) / n;
        for (int first = 0; first < chunks; first += per) stripes.push_back({r, first, std::min(per, chunks - first)});
    }
    std::stable_sort(stripes.begin(), stripes.end(), [](const Stripe& a, const Stripe& b) { return a.count > b.count; });
    std::vector<std::span<const Stripe>> batches;
    for (size_t i = 0; i < stripes.size(); i += kBatch)
        batches.emplace_back(stripes.data() + i, std::min<size_t>(kBatch, stripes.size() - i));

    auto score = [&](std::span<const Stripe> batch) {
        const int steps = batch.front().count + kWarmup;  // the longest stripe
        const size_t B = batch.size();
        constexpr int W = kContext + kChunk;
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<float> x(B * W), state(2 * B * kState, 0.F);
        std::int64_t rate = 16000;
        const std::array<std::int64_t, 2> xs{static_cast<std::int64_t>(B), W};
        const std::array<std::int64_t, 3> ss{2, static_cast<std::int64_t>(B), kState};
        for (int step = 0; step < steps; ++step) {
            for (size_t s = 0; s < B; ++s) {
                const auto audio = recordings[batch[s].recording];
                const auto size = static_cast<std::int64_t>(audio.size());
                // The first chunk may lie before the recording during warm-up; outside it is silence.
                const std::int64_t first = (std::int64_t{batch[s].first} + step - kWarmup) * kChunk - kContext;
                float* row = x.data() + s * W;
                const std::int64_t from = std::clamp<std::int64_t>(-first, 0, W), to = std::clamp<std::int64_t>(size - first, from, W);
                std::fill(row, row + from, 0.F);
                if (to > from) std::copy_n(audio.data() + (first + from), to - from, row + from);
                std::fill(row + to, row + W, 0.F);
            }
            std::array<Ort::Value, 3> in{
                Ort::Value::CreateTensor<float>(memory, x.data(), x.size(), xs.data(), xs.size()),
                Ort::Value::CreateTensor<float>(memory, state.data(), state.size(), ss.data(), ss.size()),
                Ort::Value::CreateTensor<std::int64_t>(memory, &rate, 1, nullptr, 0)};
            auto out = impl_->graph.run(in);
            const float* p = out[0].GetTensorData<float>();
            std::copy_n(out[1].GetTensorData<float>(), state.size(), state.data());
            if (step < kWarmup) continue;
            for (size_t s = 0; s < B; ++s)
                if (step - kWarmup < batch[s].count) prob[batch[s].recording][static_cast<size_t>(batch[s].first + step - kWarmup)] = p[s];
        }
    };
    std::atomic<size_t> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    auto work = [&] {
        try {
            for (size_t i; (i = next.fetch_add(1)) < batches.size();) score(batches[i]);
        } catch (...) {
            std::lock_guard lock(failure_mutex);
            failure = std::current_exception();
            next = batches.size();
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < std::min<size_t>(batches.size(), static_cast<size_t>(threads_)); ++t) threads.emplace_back(work);
    work();
    for (auto& t : threads) t.join();
    if (failure) std::rethrow_exception(failure);
    return prob;
}
} // namespace captions
