// The CPU backend's thread pool: one per process, shared by every kernel module.
//   cc_rt_init(n)                      start n-1 workers (the caller is the n-th)
//   cc_rt_parallel(n, fn, ctx, grain)  fn(ctx, begin, end, worker) over [0, n) in chunks of grain
// The caller takes part and returns when every chunk is done.  Launches come from one thread
// at a time (the run's thread); a second caller waits its turn.
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

typedef void (*cc_task_fn)(void*, long long, long long, int);

namespace {
std::mutex g_launch;                 // one launch at a time
std::mutex g_mu;
std::condition_variable g_wake, g_done;
int g_nworkers = 0;                 // detached: they live until the process ends
cc_task_fn g_fn = nullptr;
void* g_ctx = nullptr;
long long g_n = 0, g_grain = 1;
std::atomic<long long> g_next{0};
std::atomic<int> g_busy{0};
unsigned long long g_generation = 0;
bool g_quit = false;

void run_chunks(int worker) {
    for (;;) {
        long long b = g_next.fetch_add(g_grain, std::memory_order_relaxed);
        if (b >= g_n) break;
        long long e = b + g_grain < g_n ? b + g_grain : g_n;
        g_fn(g_ctx, b, e, worker);
    }
}

void worker_main(int id) {
    unsigned long long seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(g_mu);
            g_wake.wait(lk, [&] { return g_quit || g_generation != seen; });
            if (g_quit) return;
            seen = g_generation;
        }
        run_chunks(id);
        if (g_busy.fetch_sub(1) == 1) {
            std::lock_guard<std::mutex> lk(g_mu);
            g_done.notify_all();
        }
    }
}
}  // namespace

extern "C" __declspec(dllexport) int cc_rt_init(int nthreads) {
    std::lock_guard<std::mutex> lk(g_launch);
    if (g_nworkers) return g_nworkers + 1;
    if (nthreads < 1) nthreads = 1;
    for (int i = 1; i < nthreads; ++i) std::thread(worker_main, i).detach();
    g_nworkers = nthreads - 1;
    return nthreads;
}

extern "C" __declspec(dllexport) int cc_rt_threads() { return g_nworkers + 1; }

extern "C" __declspec(dllexport) void cc_rt_parallel(long long n, cc_task_fn fn, void* ctx, long long grain) {
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    std::lock_guard<std::mutex> launch(g_launch);
    if (!g_nworkers || n <= grain) {
        fn(ctx, 0, n, 0);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_fn = fn; g_ctx = ctx; g_n = n; g_grain = grain;
        g_next.store(0);
        g_busy.store(g_nworkers);
        ++g_generation;
    }
    g_wake.notify_all();
    run_chunks(0);
    std::unique_lock<std::mutex> lk(g_mu);
    g_done.wait(lk, [] { return g_busy.load() == 0; });
}
