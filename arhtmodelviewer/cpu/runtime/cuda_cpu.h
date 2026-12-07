// CUDA C++ on the CPU: the part of CUDA's device language ArWen's kernels (and the viewer's own)
// use, so their unchanged source compiles as ordinary C++ (arhtmodelviewer/cpu/kernels.py adds this
// header in front of each module and one CUDACPU_EXPORT line per kernel at the end).
//
// A launch runs the grid's blocks on the runtime's thread pool (cudacpu_rt.cpp).  The threads of a
// block run one after another on one CPU thread; a kernel that waits for the other threads of its
// block (__syncthreads, warp votes and shuffles) runs them as fibers instead, switching at every
// barrier.  threadIdx & co. are thread-locals the launcher sets.
//
// Everything a kernel's own macros could collide with (it is compiled after this header) is
// spelled with a __cc prefix.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <climits>
#include <cfloat>
#include <algorithm>
#include <atomic>
#include <type_traits>
#include <utility>
#include <tuple>
#include <vector>
#include <xmmintrin.h>

// what NVRTC defines for device code (after the C++ library headers, which must not see them)
#define __CUDACC__ 1
#define __CUDACC_RTC__ 1
#define __CUDA_ARCH__ 860

// ------------------------------------------------------------------ qualifiers
#define __global__
#define __device__
#define __host__
#define __noinline__ __attribute__((noinline))
#define __forceinline__ inline __attribute__((always_inline))
#define __restrict__ __restrict
#define __launch_bounds__(...)
#define __constant__ static
#define __shared__ thread_local
#define __align__(n) alignas(n)
#define __managed__
#define __grid_constant__

// ------------------------------------------------------------------ vector types and indices
struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(8) uint2 { unsigned int x, y; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) double2 { double x, y; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline int2 make_int2(int x, int y) { return {x, y}; }
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
static inline double2 make_double2(double x, double y) { return {x, y}; }

static thread_local uint3 threadIdx;
static thread_local uint3 blockIdx;
static thread_local dim3 blockDim;
static thread_local dim3 gridDim;
static const int warpSize = 32;

// ------------------------------------------------------------------ math (CUDA's device library)
using std::isnan; using std::isinf; using std::isfinite; using std::signbit; using std::abs;

static inline float __int_as_float(int x) { float f; std::memcpy(&f, &x, 4); return f; }
static inline float __uint_as_float(unsigned x) { float f; std::memcpy(&f, &x, 4); return f; }
static inline int __float_as_int(float f) { int x; std::memcpy(&x, &f, 4); return x; }
static inline unsigned __float_as_uint(float f) { unsigned x; std::memcpy(&x, &f, 4); return x; }
static inline double __longlong_as_double(long long x) { double d; std::memcpy(&d, &x, 8); return d; }
static inline long long __double_as_longlong(double d) { long long x; std::memcpy(&x, &d, 8); return x; }
static inline int __double2hiint(double d) { return (int)(__double_as_longlong(d) >> 32); }
static inline int __double2loint(double d) { return (int)(__double_as_longlong(d) & 0xffffffff); }
static inline double __hiloint2double(int hi, int lo) { return __longlong_as_double(((long long)hi << 32) | (unsigned)lo); }
static inline int __float2int_rn(float x) { return (int)std::nearbyint(x); }
static inline int __float2int_rz(float x) { return (int)x; }
static inline int __float2int_rd(float x) { return (int)std::floor(x); }
static inline int __float2int_ru(float x) { return (int)std::ceil(x); }
static inline unsigned __float2uint_rn(float x) { return (unsigned)std::nearbyint(x); }
static inline long long __float2ll_rn(float x) { return (long long)std::nearbyint(x); }
static inline int __double2int_rn(double x) { return (int)std::nearbyint(x); }
static inline int __double2int_rz(double x) { return (int)x; }
static inline long long __double2ll_rn(double x) { return (long long)std::nearbyint(x); }
static inline long long __double2ll_rz(double x) { return (long long)x; }
static inline float __int2float_rn(int x) { return (float)x; }
static inline float __uint2float_rn(unsigned x) { return (float)x; }
static inline float __ll2float_rn(long long x) { return (float)x; }
static inline double __int2double_rn(int x) { return (double)x; }
static inline float __double2float_rn(double x) { return (float)x; }
static inline float __double2float_rz(double x) {
    float f = (float)x;                       // round to nearest, then step toward zero if it went past
    if (std::fabs((double)f) > std::fabs(x)) f = std::nextafter(f, 0.0f);
    return f;
}

// Explicitly rounded arithmetic: with -ffp-contract=off plain C operators are exactly these.
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fdividef(float a, float b) { return a / b; }
static inline float fdividef(float a, float b) { return a / b; }
static inline float __frcp_rn(float a) { return 1.0f / a; }
static inline float __fsqrt_rn(float a) { return std::sqrt(a); }
static inline float __frsqrt_rn(float a) { return 1.0f / std::sqrt(a); }
static inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
static inline float __fadd_rz(float a, float b) { return a + b; }
static inline float __fmul_rz(float a, float b) { return a * b; }
static inline double __dadd_rn(double a, double b) { return a + b; }
static inline double __dsub_rn(double a, double b) { return a - b; }
static inline double __dmul_rn(double a, double b) { return a * b; }
static inline double __ddiv_rn(double a, double b) { return a / b; }
static inline double __drcp_rn(double a) { return 1.0 / a; }
static inline double __dsqrt_rn(double a) { return std::sqrt(a); }
static inline double __fma_rn(double a, double b, double c) { return std::fma(a, b, c); }
static inline float __expf(float x) { return std::exp(x); }
static inline float __exp10f(float x) { return std::pow(10.0f, x); }
static inline float __logf(float x) { return std::log(x); }
static inline float __log2f(float x) { return std::log2(x); }
static inline float __log10f(float x) { return std::log10(x); }
static inline float __powf(float a, float b) { return std::pow(a, b); }
static inline float __sinf(float x) { return std::sin(x); }
static inline float __cosf(float x) { return std::cos(x); }
static inline float __tanf(float x) { return std::tan(x); }
static inline void __sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
static inline float __saturatef(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
static inline float rcbrtf(float x) { return 1.0f / std::cbrt(x); }
static inline float exp10f(float x) { return std::pow(10.0f, x); }
static inline double exp10(double x) { return std::pow(10.0, x); }
static inline float sinpif(float x) { return std::sin(3.14159265358979323846f * x); }
static inline float cospif(float x) { return std::cos(3.14159265358979323846f * x); }
static inline double sinpi(double x) { return std::sin(3.14159265358979323846 * x); }
static inline double cospi(double x) { return std::cos(3.14159265358979323846 * x); }
static inline float rhypotf(float a, float b) { return 1.0f / std::hypot(a, b); }
static inline float norm3df(float a, float b, float c) { return std::sqrt(a * a + b * b + c * c); }
static inline float normcdff(float x) { return 0.5f * std::erfc(-x * 0.70710678118654752f); }
static inline double normcdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752); }

// CUDA's min/max overload set: mixed int/float promote; the floating ones are fminf/fmaxf
template <class A, class B> static inline std::common_type_t<A, B> min(A a, B b) {
    using C = std::common_type_t<A, B>;
    if constexpr (std::is_floating_point_v<C>) return std::fmin((C)a, (C)b); else return (C)a < (C)b ? (C)a : (C)b;
}
template <class A, class B> static inline std::common_type_t<A, B> max(A a, B b) {
    using C = std::common_type_t<A, B>;
    if constexpr (std::is_floating_point_v<C>) return std::fmax((C)a, (C)b); else return (C)a > (C)b ? (C)a : (C)b;
}
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return (unsigned long long)(((unsigned __int128)a * b) >> 64); }
static inline long long __mul64hi(long long a, long long b) { return (long long)(((__int128)a * b) >> 64); }
static inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned)(((unsigned long long)a * b) >> 32); }
static inline int __mulhi(int a, int b) { return (int)(((long long)a * b) >> 32); }
static inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz((unsigned)x); }
static inline int __clzll(long long x) { return x == 0 ? 64 : __builtin_clzll((unsigned long long)x); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
static inline int __ffs(int x) { return __builtin_ffs(x); }
static inline int __ffsll(long long x) { return __builtin_ffsll(x); }
static inline unsigned __brev(unsigned x) { return __builtin_bitreverse32(x); }
static inline unsigned long long __brevll(unsigned long long x) { return __builtin_bitreverse64(x); }
static inline long long clock64() { return (long long)__builtin_readcyclecounter(); }
template <class T> static inline T __ldg(const T* p) { return *p; }
static inline void __trap() { std::fprintf(stderr, "cudacpu: __trap() in a kernel\n"); std::abort(); }
static inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline void __threadfence_block() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline void __nanosleep(unsigned) {}

// ------------------------------------------------------------------ atomics (blocks run on several CPU threads)
template <class T> static inline T atomicAdd(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline float atomicAdd(float* p, float v) {
    unsigned* u = (unsigned*)p; unsigned old = __atomic_load_n(u, __ATOMIC_RELAXED), nw;
    do { nw = __float_as_uint(__uint_as_float(old) + v); }
    while (!__atomic_compare_exchange_n(u, &old, nw, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return __uint_as_float(old);
}
static inline double atomicAdd(double* p, double v) {
    unsigned long long* u = (unsigned long long*)p; unsigned long long old = __atomic_load_n(u, __ATOMIC_RELAXED), nw;
    do { nw = (unsigned long long)__double_as_longlong(__longlong_as_double((long long)old) + v); }
    while (!__atomic_compare_exchange_n(u, &old, nw, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return __longlong_as_double((long long)old);
}
template <class T> static inline T atomicSub(T* p, T v) { return __atomic_fetch_sub(p, v, __ATOMIC_RELAXED); }
template <class T> static inline T atomicMax(T* p, T v) {
    T old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (old < v && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
template <class T> static inline T atomicMin(T* p, T v) {
    T old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (old > v && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
template <class T> static inline T atomicOr(T* p, T v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
template <class T> static inline T atomicAnd(T* p, T v) { return __atomic_fetch_and(p, v, __ATOMIC_RELAXED); }
template <class T> static inline T atomicXor(T* p, T v) { return __atomic_fetch_xor(p, v, __ATOMIC_RELAXED); }
template <class T> static inline T atomicExch(T* p, T v) { return __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }
static inline float atomicExch(float* p, float v) { return __uint_as_float(__atomic_exchange_n((unsigned*)p, __float_as_uint(v), __ATOMIC_RELAXED)); }
template <class T> static inline T atomicCAS(T* p, T c, T v) {
    __atomic_compare_exchange_n(p, &c, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED); return c;
}
static inline unsigned atomicInc(unsigned* p, unsigned lim) {
    unsigned old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(p, &old, old >= lim ? 0u : old + 1u, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}

// ------------------------------------------------------------------ block execution, barriers, warps
// Fibers (Win32): declared here instead of including <windows.h>, whose macros would collide
// with kernel code.
extern "C" __declspec(dllimport) void* __stdcall ConvertThreadToFiber(void*);
extern "C" __declspec(dllimport) void* __stdcall CreateFiberEx(size_t, size_t, unsigned long, void (__stdcall*)(void*), void*);
extern "C" __declspec(dllimport) void __stdcall SwitchToFiber(void*);
extern "C" __declspec(dllimport) int __stdcall IsThreadAFiber(void);
// GetCurrentFiber is an inline in winnt.h: the TEB's FiberData on x64
static inline void* __cc_current_fiber() { void* f; __asm__ volatile("movq %%gs:0x20, %0" : "=r"(f)); return f; }

enum : unsigned char { __CC_RUN = 0, __CC_WAIT = 1, __CC_DONE = 2 };

struct __cc_block_state {
    void* scheduler = nullptr;                 // the worker's own fiber
    std::vector<void*> fibers;                 // one per block thread, reused across blocks and launches
    std::vector<unsigned char> status;
    std::vector<uint3> index;
    std::vector<unsigned long long> slots;     // warp shuffles / votes exchange through these
    unsigned cur = 0;
    bool fibered = false;                      // inside a fiber launch
    void (*body)(void* const*) = nullptr;
    void* const* args = nullptr;
};
thread_local __cc_block_state __cc_bs;
thread_local std::vector<unsigned char> __cc_smem;      // dynamic shared memory of the block on this thread
std::atomic<int> __cc_error{0};                         // 1: a block-synchronising call in a plain launch

static inline void* __cc_dyn_smem() { return __cc_smem.data(); }

static void __stdcall __cc_fiber_main(void*) {
    for (;;) {
        __cc_bs.body(__cc_bs.args);
        __cc_bs.status[__cc_bs.cur] = __CC_DONE;
        SwitchToFiber(__cc_bs.scheduler);
    }
}

static inline void __cc_barrier() {
    if (!__cc_bs.fibered) {                    // compiled as a plain launch: results would be wrong
        __cc_error.store(1);
        return;
    }
    __cc_bs.status[__cc_bs.cur] = __CC_WAIT;
    SwitchToFiber(__cc_bs.scheduler);
}
static inline void __syncthreads() { __cc_barrier(); }
static inline void __syncwarp(unsigned = 0xffffffffu) { __cc_barrier(); }

static inline unsigned __cc_tid() { return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); }
static inline unsigned __cc_lane() { return __cc_tid() & 31u; }

// Block votes: every thread posts its predicate, waits for the block, counts, waits again.
// They only occur in fiber launches (kernels.py's _SYNC scan); a plain launch would stop at the
// barrier, so the count of its lone thread is never used.
static inline int __cc_block_count(int p) {
    unsigned t = __cc_tid();
    if (t < __cc_bs.slots.size()) __cc_bs.slots[t] = p ? 1 : 0;
    __cc_barrier();
    int n = 0;
    for (unsigned long long s : __cc_bs.slots) n += (int)s;
    __cc_barrier();
    return n;
}
static inline int __syncthreads_count(int p) { return __cc_block_count(p); }
static inline int __syncthreads_or(int p) { return __cc_block_count(p) != 0; }
static inline int __syncthreads_and(int p) { return __cc_block_count(p) == (int)__cc_bs.slots.size(); }

// Warp exchange.  In a fiber launch every lane writes its word, waits for the block, reads its
// source lane's word and waits again (exact for warp-uniform calls).  In a plain launch a lane
// is alone in its warp: votes see only itself and shuffles return the lane's own value, which
// is how ArWen's kernels treat a warp edge (they evaluate the value themselves there).
template <class T> static inline T __cc_shfl(T v, int src_lane, bool valid) {
    if (!__cc_bs.fibered) return v;
    unsigned long long w = 0; std::memcpy(&w, &v, sizeof(T) < 8 ? sizeof(T) : 8);
    unsigned t = __cc_tid();
    __cc_bs.slots[t] = w;
    __cc_barrier();
    unsigned src = (t & ~31u) + (unsigned)src_lane;
    unsigned long long r = (valid && src < __cc_bs.slots.size()) ? __cc_bs.slots[src] : w;
    __cc_barrier();
    T out; std::memcpy(&out, &r, sizeof(T) < 8 ? sizeof(T) : 8);
    return out;
}
template <class T> static inline T __shfl_sync(unsigned, T v, int l, int width = 32) {
    int lane = (int)__cc_lane(); int base = lane & ~(width - 1);
    return __cc_shfl(v, base + (l & (width - 1)), true);
}
template <class T> static inline T __shfl_up_sync(unsigned, T v, unsigned d, int width = 32) {
    int lane = (int)__cc_lane(); int seg = lane & (width - 1);
    return __cc_shfl(v, lane - (int)d, seg >= (int)d);
}
template <class T> static inline T __shfl_down_sync(unsigned, T v, unsigned d, int width = 32) {
    int lane = (int)__cc_lane(); int seg = lane & (width - 1);
    return __cc_shfl(v, lane + (int)d, seg + (int)d < width);
}
template <class T> static inline T __shfl_xor_sync(unsigned, T v, int m, int = 32) {
    return __cc_shfl(v, (int)__cc_lane() ^ m, true);
}
static inline unsigned __ballot_sync(unsigned, int pred) {
    if (!__cc_bs.fibered) return pred ? (1u << __cc_lane()) : 0u;
    unsigned t = __cc_tid();
    __cc_bs.slots[t] = pred ? 1 : 0;
    __cc_barrier();
    unsigned r = 0, base = t & ~31u;
    for (unsigned l = 0; l < 32 && base + l < __cc_bs.slots.size(); ++l)
        if (__cc_bs.slots[base + l]) r |= 1u << l;
    __cc_barrier();
    return r;
}
static inline int __any_sync(unsigned m, int pred) { return __ballot_sync(m, pred) != 0; }
static inline int __all_sync(unsigned m, int pred) {
    unsigned b = __ballot_sync(m, pred);
    if (!__cc_bs.fibered) return pred != 0;
    unsigned t = __cc_tid(), base = t & ~31u, n = (unsigned)__cc_bs.slots.size() - base;
    unsigned full = n >= 32 ? 0xffffffffu : ((1u << n) - 1u);
    return (b & full) == full;
}
static inline unsigned __activemask() { return __cc_bs.fibered ? 0xffffffffu : (1u << __cc_lane()); }

// ------------------------------------------------------------------ launching
struct __cc_launch_t {
    unsigned grid[3];
    unsigned block[3];
    void* const* args;
    unsigned long long shmem;
    void (*parallel)(long long, void (*)(void*, long long, long long, int), void*, long long);
    int ftz;
};

template <class Sig> struct __cc_sig;
template <class... CcA> struct __cc_sig<void (*)(CcA...)> {
    template <auto CcF, size_t... CcI>
    static inline __attribute__((always_inline)) void call(void* const* a, std::index_sequence<CcI...>) {
        CcF(*reinterpret_cast<std::remove_cv_t<std::remove_reference_t<CcA>>*>(a[CcI])...);
    }
    static constexpr size_t n = sizeof...(CcA);
    // plain launches: the arguments copied once into locals, then the kernel inlined into the thread loop
    using tuple_t = std::tuple<std::remove_cv_t<std::remove_reference_t<CcA>>...>;
    template <size_t... CcI>
    static inline __attribute__((always_inline)) tuple_t load(void* const* a, std::index_sequence<CcI...>) {
        return tuple_t(*reinterpret_cast<std::remove_cv_t<std::remove_reference_t<CcA>>*>(a[CcI])...);
    }
    template <auto CcF, size_t... CcI>
    static inline __attribute__((always_inline)) void run(tuple_t& t, std::index_sequence<CcI...>) {
        [[clang::always_inline]] CcF(std::get<CcI>(t)...);
    }
};

template <auto CcF> static void __cc_body(void* const* a) {
    using S = __cc_sig<decltype(CcF)>;
    S::template call<CcF>(a, std::make_index_sequence<S::n>{});
}

static void __cc_run_block_fibers(unsigned nthr) {
    __cc_block_state& S = __cc_bs;
    if (!S.scheduler) {
        S.scheduler = IsThreadAFiber() ? __cc_current_fiber() : ConvertThreadToFiber(nullptr);
    }
    while (S.fibers.size() < nthr) {
        void* f = CreateFiberEx(64 * 1024, 1024 * 1024, 0, __cc_fiber_main, nullptr);
        if (!f) { std::fprintf(stderr, "cudacpu: cannot create a fiber\n"); std::abort(); }
        S.fibers.push_back(f);
    }
    S.status.assign(nthr, __CC_RUN);
    S.slots.assign(nthr, 0);
    unsigned left = nthr;
    while (left) {
        for (unsigned t = 0; t < nthr; ++t) {
            if (S.status[t] != __CC_RUN) continue;
            S.cur = t;
            threadIdx = S.index[t];
            SwitchToFiber(S.fibers[t]);
            if (S.status[t] == __CC_DONE) --left;
        }
        for (unsigned t = 0; t < nthr; ++t)
            if (S.status[t] == __CC_WAIT) S.status[t] = __CC_RUN;
    }
}

template <auto CcF, bool CcFib>
static void __cc_blocks(void* vctx, long long b0, long long b1, int) {
    const __cc_launch_t* L = (const __cc_launch_t*)vctx;
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(L->ftz ? (csr | 0x8040u) : (csr & ~0x8040u));     // flush/denormals-are-zero like NVRTC's -ftz
    const dim3 g{L->grid[0], L->grid[1], L->grid[2]}, b{L->block[0], L->block[1], L->block[2]};
    gridDim = g;
    blockDim = b;
    if (__cc_smem.size() < L->shmem) __cc_smem.resize(L->shmem);
    const unsigned nthr = b.x * b.y * b.z;
    if (CcFib) {
        __cc_bs.index.resize(nthr);
        for (unsigned z = 0, t = 0; z < b.z; ++z)
            for (unsigned y = 0; y < b.y; ++y)
                for (unsigned x = 0; x < b.x; ++x, ++t) __cc_bs.index[t] = {x, y, z};
        __cc_bs.body = &__cc_body<CcF>;
        __cc_bs.args = L->args;
        __cc_bs.fibered = true;
    }
    for (long long bi = b0; bi < b1; ++bi) {
        blockIdx = {(unsigned)(bi % g.x), (unsigned)((bi / g.x) % g.y), (unsigned)(bi / ((long long)g.x * g.y))};
        if (CcFib) {
            __cc_run_block_fibers(nthr);
        } else {
            using S = __cc_sig<decltype(CcF)>;
            auto args = S::load(L->args, std::make_index_sequence<S::n>{});
            for (unsigned z = 0; z < b.z; ++z)
                for (unsigned y = 0; y < b.y; ++y)
                    for (unsigned x = 0; x < b.x; ++x) {
                        threadIdx = {x, y, z};
                        S::template run<CcF>(args, std::make_index_sequence<S::n>{});
                    }
        }
    }
    if (CcFib) __cc_bs.fibered = false;
    _mm_setcsr(csr);
}

template <auto CcF, bool CcFib>
static int __cc_launch(const __cc_launch_t* L) {
    const long long nblocks = (long long)L->grid[0] * L->grid[1] * L->grid[2];
    const long long nthr = (long long)L->block[0] * L->block[1] * L->block[2];
    if (nblocks <= 0 || nthr <= 0) return 0;
    __cc_error.store(0);
    // a few blocks per task; small launches stay on the calling thread
    long long grain = std::max(1LL, 16384 / nthr);
    if (nblocks * nthr < 8192 || !L->parallel) __cc_blocks<CcF, CcFib>((void*)L, 0, nblocks, 0);
    else L->parallel(nblocks, &__cc_blocks<CcF, CcFib>, (void*)L, grain);
    return __cc_error.load();
}

#define CUDACPU_EXPORT(name, fib) \
    extern "C" __declspec(dllexport) int __cc_launch_##name(const __cc_launch_t* L) { return __cc_launch<&name, fib>(L); }

// The CuPy-style ElementwiseKernel body (kernels.py writes the loop): raw arrays index by the
// element's C-order position.
template <class T, int N> struct __cc_raw {
    char* p; long long shape[N > 0 ? N : 1]; long long strides[N > 0 ? N : 1]; long long n; int contiguous;
    __forceinline__ T& operator[](long long i) const { return *(T*)(p + __off(i)); }
    __forceinline__ long long __off(long long i) const {
        if (contiguous) return i * (long long)sizeof(T);
        long long off = 0;
        for (int d = N - 1; d >= 0; --d) { long long q = i % shape[d]; i /= shape[d]; off += q * strides[d]; }
        return off;
    }
    __forceinline__ long long size() const { return n; }
};
struct __cc_index { long long n; __forceinline__ long long size() const { return n; } };
