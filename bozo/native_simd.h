// x86 SIMD intrinsics on every host the runner builds for.
//
// The native sites use SSE (SSE4.1 at most: _mm_blend_ps) and MXCSR's rounding control. On x86 this is the compiler's
// <immintrin.h>. Elsewhere (Android arm64) SIMDe supplies the same names over NEON (SIMDE_ENABLE_NATIVE_ALIASES), and
// its _mm_getcsr / _mm_setcsr read and set the rounding mode through <fenv.h>, which on AArch64 is FPCR.RMode: the
// rounding the host's float arithmetic then uses, as MXCSR.RC does on x86. Only the rounding bits survive a
// get/set round trip there; the sites only ever change RC (toward zero / nearest) and restore what they saved.
#pragma once

#include <cstdint>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && !defined(VP2S_FORCE_SIMDE)
#define VP2S_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#else
#define VP2S_X86 0
#ifndef SIMDE_ENABLE_NATIVE_ALIASES
#define SIMDE_ENABLE_NATIVE_ALIASES
#endif
#include <simde/x86/avx2.h> // SSE4.1 and the few AVX2 integer ops of port/vp2s_music_math.h
// SIMDe's aliases leave out these rounding-control names.
#ifndef _MM_ROUND_NEAREST
#define _MM_ROUND_NEAREST SIMDE_MM_ROUND_NEAREST
#define _MM_ROUND_DOWN SIMDE_MM_ROUND_DOWN
#define _MM_ROUND_UP SIMDE_MM_ROUND_UP
#define _MM_ROUND_TOWARD_ZERO SIMDE_MM_ROUND_TOWARD_ZERO
#endif
#include <chrono>
#include <thread>
#endif

namespace vp2s
{
    // A fast monotonic tick count (rdtsc on x86, the virtual counter on arm64): for spin limits and profiling only.
    inline uint64_t cycleCount()
    {
#if VP2S_X86
        return __rdtsc();
#elif defined(__aarch64__)
        uint64_t v;
        asm volatile("mrs %0, cntvct_el0" : "=r"(v));
        // The counter runs at cntfrq (19.2 MHz on Snapdragon). Scale it to a 4 GHz time-stamp counter, the rate the
        // spin budgets (kSpinCycles) were written for.
        static const uint64_t scale = [] { uint64_t f; asm volatile("mrs %0, cntfrq_el0" : "=r"(f)); return f ? (4000000000ull + f / 2) / f : 1; }();
        return v * scale;
#else
        return uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
    }

    // A spin-wait hint (pause / yield).
    inline void cpuRelax()
    {
#if VP2S_X86
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#else
        std::this_thread::yield();
#endif
    }
}
