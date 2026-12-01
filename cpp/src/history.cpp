#include "anc/history.hpp"

#include <algorithm>

namespace anc {

void History::resize(std::size_t length) {
    length_ = length;
    data_.assign(2 * length, 0.0f);
    newest_ = 0;
}

void History::clear() {
    std::fill(data_.begin(), data_.end(), 0.0f);
    newest_ = 0;
}

void History::push(float value) {
    if (length_ == 0) {
        return;   // a length-0 history stores nothing
    }
    newest_ = (newest_ == 0) ? length_ - 1 : newest_ - 1;
    data_[newest_] = value;
    data_[newest_ + length_] = value;   // the mirror keeps the window contiguous
}

}  // namespace anc