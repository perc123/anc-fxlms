// Benchmark for the streaming FxLMS controller.
//
//   bench_fxlms [--samples N] [--reps R] [--block B] [--csv FILE]
//
// For each filter length it measures:
//   - median ns/sample over R repetitions (the typical CPU cost),
//   - the 99th percentile and the maximum time for one block of B samples
//     over all repetitions (what a real-time audio callback has to survive),
// for the protected controller (anc::FxLMS) and for an unprotected
// reference loop without the Lesson 4 safety checks, so the cost of the
// checks is visible. Real-time load is reported relative to 48 kHz.
//
// Build in Release mode; a Debug build measures the compiler, not the code.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "anc/fxlms.hpp"
#include "anc/history.hpp"
#include "anc/denormals.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kSampleRateHz = 48000.0;
constexpr double kSamplePeriodNs = 1e9 / kSampleRateHz;  // 20833 ns

// Same dot product as src/fxlms.cpp (eight partial sums), so both variants
// do identical arithmetic and differ only in the safety checks.
float dot(const float* a, const float* b, std::size_t n) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        for (std::size_t j = 0; j < 8; ++j) {
            acc[j] += a[k + j] * b[k + j];
        }
    }
    float tail = 0.0f;
    for (; k < n; ++k) {
        tail += a[k] * b[k];
    }
    return ((acc[0] + acc[4]) + (acc[1] + acc[5])) +
           ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail;
}

// The controller without the Lesson 4 checks: no input checks, no backup
// copy, no norm, no output check. Used only to measure what the checks cost.
class UnprotectedFxLMS {
public:
    UnprotectedFxLMS(std::size_t length, float mu, std::vector<float> s_hat,
                     std::size_t delay)
        : length_(length), mu_(mu), s_hat_(std::move(s_hat)), delay_(delay),
          weights_(length, 0.0f), x_hist_(length), xf_hist_(length),
          s_in_hist_(delay + s_hat_.size()) {}

    float process(float x, float e) {
        x_hist_.push(x);
        s_in_hist_.push(x);
        xf_hist_.push(dot(s_hat_.data(), s_in_hist_.window() + delay_, s_hat_.size()));
        const float step = mu_ * e;
        const float* xf = xf_hist_.window();
        for (std::size_t k = 0; k < length_; ++k) {
            weights_[k] -= step * xf[k];
        }
        return dot(weights_.data(), x_hist_.window(), length_);
    }

private:
    std::size_t length_;
    float mu_;
    std::vector<float> s_hat_;
    std::size_t delay_;
    std::vector<float> weights_;
    anc::History x_hist_, xf_hist_, s_in_hist_;
};

// Deterministic test signals, generated once outside the timed region.
// x: two tones plus pseudo-random noise; e: a smaller, decorrelated signal,
// so the weights move like in a running controller without diverging.
void make_signals(std::size_t n, std::vector<float>& x, std::vector<float>& e) {
    x.resize(n);
    e.resize(n);
    std::uint32_t state = 12345u;
    auto noise = [&state]() {   // xorshift32, uniform in [-1, 1)
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state) / 2147483648.0f - 1.0f;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(kSampleRateHz);
        x[i] = 0.6f * std::sin(2.0f * 3.14159265f * 120.0f * t) +
               0.3f * std::sin(2.0f * 3.14159265f * 310.0f * t) +
               0.05f * noise();
        e[i] = 0.05f * noise();
    }
}

struct Result {
    double median_ns_per_sample;
    double p99_block_ns;
    double worst_block_ns;
    float checksum;
};

template <typename Controller>
Result measure(Controller& controller, const std::vector<float>& x,
               const std::vector<float>& e, int reps, std::size_t block) {
    std::vector<double> per_sample;
    std::vector<double> blocks;
    blocks.reserve(static_cast<std::size_t>(reps) * (x.size() / block + 1));
    float checksum = 0.0f;

    // Warm-up: caches, branch predictors, CPU frequency ramp-up.
    for (std::size_t i = 0; i < x.size(); ++i) {
        checksum += controller.process(x[i], e[i]);
    }

    for (int r = 0; r < reps; ++r) {
        const auto run_start = Clock::now();
        for (std::size_t start = 0; start < x.size(); start += block) {
            const std::size_t stop = std::min(start + block, x.size());
            const auto block_start = Clock::now();
            for (std::size_t i = start; i < stop; ++i) {
                checksum += controller.process(x[i], e[i]);
            }
            const double ns =
                std::chrono::duration<double, std::nano>(Clock::now() - block_start).count();
            blocks.push_back(ns);
        }
        const double run_ns =
            std::chrono::duration<double, std::nano>(Clock::now() - run_start).count();
        per_sample.push_back(run_ns / static_cast<double>(x.size()));
    }

    std::sort(per_sample.begin(), per_sample.end());
    std::sort(blocks.begin(), blocks.end());
    const std::size_t p99_index = (blocks.size() * 99) / 100;
    return {per_sample[per_sample.size() / 2], blocks[p99_index], blocks.back(),
            checksum};
}

std::size_t arg_size(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::cerr << "missing value for " << argv[i] << "\n";
        std::exit(2);
    }
    return static_cast<std::size_t>(std::stoull(argv[++i]));
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t samples = 1u << 18;   // 262144 samples, about 5.5 s at 48 kHz
    int reps = 15;
    std::size_t block = 64;
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--samples") {
            samples = arg_size(i, argc, argv);
        } else if (key == "--reps") {
            reps = static_cast<int>(arg_size(i, argc, argv));
        } else if (key == "--block") {
            block = arg_size(i, argc, argv);
        } else if (key == "--csv") {
            if (i + 1 >= argc) {
                std::cerr << "missing value for --csv\n";
                return 2;
            }
            csv_path = argv[++i];
        } else {
            std::cerr << "usage: bench_fxlms [--samples N] [--reps R] "
                         "[--block B] [--csv FILE]\n";
            return 2;
        }
    }
    if (samples == 0 || reps < 1 || block == 0) {
        std::cerr << "samples, reps and block must be positive\n";
        return 2;
    }

#ifndef NDEBUG
    std::cerr << "warning: assertions are enabled; this looks like a Debug build\n";
#endif

    std::vector<float> x, e;
    make_signals(samples, x, e);

    const std::vector<float> s_hat = {0.66f, 0.0f, 0.23f, 0.0f, -0.03f};
    const std::size_t delay = 2;
    const float mu = 0.001f;
    const double block_period_ns = kSamplePeriodNs * static_cast<double>(block);

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "length,variant,median_ns_per_sample,p99_block_ns,worst_block_ns,"
               "median_load_percent,p99_block_load_percent,worst_block_load_percent\n";
    }

    std::cout << samples << " samples x " << reps << " reps, block " << block
              << " (" << std::fixed << std::setprecision(1)
              << block_period_ns / 1000.0 << " us at 48 kHz)\n\n";
    std::cout << " length  variant      ns/sample  load@48k   p99 block  p99 load   max block  max load\n";

    float sink = 0.0f;
    for (std::size_t length : {8u, 16u, 32u, 64u, 128u, 256u}) {
        anc::FxLMS protected_controller(length, mu, s_hat, delay);
        UnprotectedFxLMS bare_controller(length, mu, s_hat, delay);

        const Result p = measure(protected_controller, x, e, reps, block);
        const Result u = measure(bare_controller, x, e, reps, block);
        sink += p.checksum + u.checksum;

        if (protected_controller.diverged()) {
            std::cerr << "error: controller faulted during the benchmark ("
                      << anc::to_string(protected_controller.fault()) << ")\n";
            return 1;
        }

        for (const auto& [name, r] : {std::pair<const char*, Result>{"protected", p},
                                      std::pair<const char*, Result>{"unprotected", u}}) {
            const double load = 100.0 * r.median_ns_per_sample / kSamplePeriodNs;
            const double p99_load = 100.0 * r.p99_block_ns / block_period_ns;
            const double worst_load = 100.0 * r.worst_block_ns / block_period_ns;
            std::cout << std::setw(7) << length << "  " << std::left << std::setw(11)
                      << name << std::right << std::setprecision(1)
                      << std::setw(10) << r.median_ns_per_sample
                      << std::setprecision(2) << std::setw(9) << load << "%"
                      << std::setprecision(0) << std::setw(9) << r.p99_block_ns / 1000.0
                      << std::setprecision(1) << " us" << std::setw(8) << p99_load << "%"
                      << std::setprecision(0) << std::setw(9) << r.worst_block_ns / 1000.0
                      << std::setprecision(1) << " us" << std::setw(8) << worst_load << "%\n";
            if (csv) {
                csv << length << "," << name << "," << r.median_ns_per_sample << ","
                    << r.p99_block_ns << "," << r.worst_block_ns << "," << load << ","
                    << p99_load << "," << worst_load << "\n";
            }
        }
        const double overhead =
            100.0 * (p.median_ns_per_sample / u.median_ns_per_sample - 1.0);
        std::cout << std::setw(7) << "" << "  safety overhead: " << std::setprecision(0)
                  << overhead << "%\n";
    }

    // Denormal stress: the same signals scaled into the subnormal range,
    // as happens when an input fades towards silence.
    {
        std::vector<float> x_tiny(x), e_tiny(e);
        for (std::size_t i = 0; i < samples; ++i) {
            x_tiny[i] *= 1.0e-38f;
            e_tiny[i] *= 1.0e-38f;
        }
        anc::FxLMS plain(32, mu, s_hat, delay);
        const Result slow = measure(plain, x_tiny, e_tiny, reps, block);

        Result fast{};
        {
            anc::ScopedFlushDenormals no_denormals;
            anc::FxLMS flushed(32, mu, s_hat, delay);
            fast = measure(flushed, x_tiny, e_tiny, reps, block);
        }
        sink += slow.checksum + fast.checksum;

        std::cout << "\nDenormal stress, L = 32 (signals scaled by 1e-38):\n"
                  << "  without flush-to-zero: " << std::setprecision(1)
                  << slow.median_ns_per_sample << " ns/sample\n"
                  << "  with ScopedFlushDenormals: " << fast.median_ns_per_sample
                  << " ns/sample"
                  << (anc::ScopedFlushDenormals::supported() ? "" : " (not supported here)")
                  << "\n";
    }

    std::cout << "\n(checksum " << std::setprecision(3) << sink << ")\n";
    return 0;
}