#include "anc/fxlms.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace anc {

const char* to_string(Fault fault) {
    switch (fault) {
        case Fault::None:             return "none";
        case Fault::NonFiniteInput:   return "non_finite_input";
        case Fault::ErrorLimit:       return "error_limit";
        case Fault::WeightsNotFinite: return "weights_not_finite";
        case Fault::WeightNormLimit:  return "weight_norm_limit";
        case Fault::OutputNotFinite:  return "output_not_finite";
    }
    return "unknown";
}

namespace {

// Dot product with eight independent partial sums.
//
// A single running sum forces the additions into one strict order, which the
// compiler must keep (IEEE float addition is not associative), so it cannot
// use SIMD. Eight partial sums break that chain: they map onto vector lanes.
// The summation order is fixed by this code, so results are deterministic;
// they differ from a single running sum only by float32 rounding.
float dot(const float* a, const float* b, std::size_t n) noexcept {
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

// Squared norm of the weights the update WOULD produce, w - step * xf,
// without writing them. Same eight-partial-sum structure as dot().
float updated_norm_sq(const float* w, const float* xf, float step,
                      std::size_t n) noexcept {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        for (std::size_t j = 0; j < 8; ++j) {
            const float c = w[k + j] - step * xf[k + j];
            acc[j] += c * c;
        }
    }
    float tail = 0.0f;
    for (; k < n; ++k) {
        const float c = w[k] - step * xf[k];
        tail += c * c;
    }
    return ((acc[0] + acc[4]) + (acc[1] + acc[5])) +
           ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail;
}

// A limit is valid if it is positive (infinity included) and not NaN.
bool valid_limit(float limit) {
    return limit > 0.0f;   // false for NaN, zero and negative values
}

}  // namespace

FxLMS::FxLMS(std::size_t filter_length,
             float step_size,
             std::vector<float> secondary_taps_estimate,
             std::size_t secondary_delay_estimate,
             Limits limits)
    : filter_length_(filter_length),
      step_size_(step_size),
      s_hat_(std::move(secondary_taps_estimate)),
      s_hat_delay_(secondary_delay_estimate),
      limits_(limits),
      max_weight_norm_sq_(limits.max_weight_norm * limits.max_weight_norm) {
    if (filter_length_ < 1) {
        throw std::invalid_argument("filter_length must be positive");
    }
    if (!std::isfinite(step_size_) || step_size_ <= 0.0f) {
        throw std::invalid_argument("step_size must be finite and positive");
    }
    if (s_hat_.empty()) {
        throw std::invalid_argument("secondary-path estimate cannot be empty");
    }
    if (!std::all_of(s_hat_.begin(), s_hat_.end(),
                     [](float tap) { return std::isfinite(tap); })) {
        throw std::invalid_argument("secondary-path estimate must be finite");
    }
    if (!valid_limit(limits_.max_abs_error) || !valid_limit(limits_.max_weight_norm)) {
        throw std::invalid_argument("limits must be positive (or infinity)");
    }
    reset();
}

void FxLMS::reset() {
    weights_.assign(filter_length_, 0.0f);
    x_hist_.resize(filter_length_);
    xf_hist_.resize(filter_length_);
    s_in_hist_.resize(s_hat_delay_ + s_hat_.size());
    fault_ = Fault::None;
    fault_sample_ = 0;
    samples_processed_ = 0;
}

float FxLMS::latch(Fault fault, std::uint64_t n) {
    fault_ = fault;
    fault_sample_ = n;
    return 0.0f;
}

float FxLMS::process(float x, float e) noexcept {
    const std::uint64_t n = samples_processed_++;

    if (fault_ != Fault::None) {
        return 0.0f;   // latched: silence until reset()
    }

    // 0. Input checks. A faulted call changes no state except the fault.
    if (!std::isfinite(x) || !std::isfinite(e)) {
        return latch(Fault::NonFiniteInput, n);
    }
    if (std::fabs(e) > limits_.max_abs_error) {
        return latch(Fault::ErrorLimit, n);
    }

    // 1. Push x[n], then x'[n] = sum_k S_hat[k] * x[n - delay - k].
    x_hist_.push(x);
    s_in_hist_.push(x);

    // s_in_hist_ holds delay + |S_hat| samples; the taps start at the delay.
    const float x_filtered =
        dot(s_hat_.data(), s_in_hist_.window() + s_hat_delay_, s_hat_.size());
    xf_hist_.push(x_filtered);

    // 2. Update with e[n], paired with x'[n] (the newest xf_hist_ entry).
    //    Validate, then commit: check the norm of the weights the update
    //    would produce, and only write them if the check passes. A failed
    //    check therefore leaves the weights untouched, with no backup copy.
    float* w = weights_.data();
    const float* xf = xf_hist_.window();
    const float step = step_size_ * e;

    const float norm_sq = updated_norm_sq(w, xf, step, filter_length_);
    // NaN or inf in any new weight makes norm_sq non-finite; so does overflow.
    if (!std::isfinite(norm_sq)) {
        return latch(Fault::WeightsNotFinite, n);
    }
    // Compare squared values: no sqrt per sample.
    if (norm_sq > max_weight_norm_sq_) {
        return latch(Fault::WeightNormLimit, n);
    }
    for (std::size_t k = 0; k < filter_length_; ++k) {
        w[k] -= step * xf[k];
    }

    // 3. Controller output.
    const float y = dot(weights_.data(), x_hist_.window(), filter_length_);
    if (!std::isfinite(y)) {
        return latch(Fault::OutputNotFinite, n);
    }
    return y;
}

void FxLMS::process_block(const float* x, const float* e, float* y,
                          std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        y[i] = process(x[i], e[i]);
    }
}

}  // namespace anc