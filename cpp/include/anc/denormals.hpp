#pragma once

#include <cstdint>

// Flush-to-zero for subnormal floats, for the duration of a scope.
//
// Subnormal ("denormal") floats are numbers below about 1.2e-38. They appear
// when signals decay towards silence, for example in filter histories and
// weight updates. On x86 CPUs arithmetic on them can be ~100x slower, which
// turns a quiet input into a CPU spike in an audio callback.
//
// Usage, once per audio callback (not per sample):
//
//     void callback(...) {
//         anc::ScopedFlushDenormals no_denormals;
//         controller.process_block(x, e, y, n);
//     }
//
// Flushing changes results only for values that would be subnormal, which are
// far below any audible or measurable level. Unsupported platforms: no-op.

#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#define ANC_DENORMALS_X86 1
#elif defined(__aarch64__)
#define ANC_DENORMALS_ARM64 1
#endif

namespace anc {

class ScopedFlushDenormals {
public:
    ScopedFlushDenormals() noexcept {
#if defined(ANC_DENORMALS_X86)
        saved_ = _mm_getcsr();
        _mm_setcsr(saved_ | 0x8040u);   // FTZ (bit 15) | DAZ (bit 6)
#elif defined(ANC_DENORMALS_ARM64)
        std::uint64_t fpcr = 0;
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
        saved_ = fpcr;
        fpcr |= (std::uint64_t{1} << 24);   // FZ
        __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr) : "memory");
#endif
    }

    ~ScopedFlushDenormals() {
#if defined(ANC_DENORMALS_X86)
        _mm_setcsr(static_cast<unsigned int>(saved_));
#elif defined(ANC_DENORMALS_ARM64)
        __asm__ __volatile__("msr fpcr, %0" : : "r"(saved_) : "memory");
#endif
    }

    ScopedFlushDenormals(const ScopedFlushDenormals&) = delete;
    ScopedFlushDenormals& operator=(const ScopedFlushDenormals&) = delete;

    static constexpr bool supported() {
#if defined(ANC_DENORMALS_X86) || defined(ANC_DENORMALS_ARM64)
        return true;
#else
        return false;
#endif
    }

private:
    std::uint64_t saved_ = 0;
};

}  // namespace anc