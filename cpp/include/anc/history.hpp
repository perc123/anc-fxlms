#pragma once

#include <cstddef>
#include <vector>

namespace anc {

// Fixed-length history of the most recent samples, newest first.
//
// at(0) is the sample pushed by the latest push(), at(k) the one pushed
// k calls earlier. Before `length` pushes, the missing samples read as zero,
// which implements the zero initial state of the specification (section 2).
//
// Storage is mirrored: every sample is written twice, `length` apart, so the
// newest `length` samples are always contiguous in memory. window() returns a
// pointer to them (window()[k] == at(k)), which lets hot loops run over plain
// arrays that the compiler can vectorise.
//
// push(), at() and window() never allocate; only resize() does.
class History {
public:
    explicit History(std::size_t length = 0) { resize(length); }

    void resize(std::size_t length);
    void clear();
    void push(float value);

    // Precondition: k < size(). A length-0 history reads as zero.
    float at(std::size_t k) const {
        return length_ == 0 ? 0.0f : data_[newest_ + k];
    }

    // Contiguous view of the newest size() samples, newest first.
    // Valid until the next push(), clear() or resize().
    const float* window() const { return data_.data() + newest_; }

    std::size_t size() const { return length_; }

private:
    std::vector<float> data_;   // 2 * length_ floats
    std::size_t length_ = 0;
    std::size_t newest_ = 0;
};

}  // namespace anc