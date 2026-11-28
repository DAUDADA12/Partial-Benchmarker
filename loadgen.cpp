// loadgen.cpp
// Controlled background load generator for Linux performance testing.
// Build: g++ -O2 -std=c++17 -pthread loadgen.cpp -o loadgen -ldl
//
// VRAM is reserved by default (same percentage as CPU/RAM; use -v 0 to disable).
// VRAM reservation uses the NVIDIA CUDA driver API, loaded at runtime via
// dlopen(libcuda.so.1). No CUDA SDK is needed to build, and the program
// still works on machines without an NVIDIA GPU (VRAM reservation just
// prints a warning and is skipped).

#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Global control
// ---------------------------------------------------------------------------
static std::atomic<bool> g_running{true};

static void SignalHandler(int)
{
    g_running = false;   // lock-free atomic store is async-signal-safe
}

// ---------------------------------------------------------------------------
// Minimal CUDA driver API (loaded dynamically)
// ---------------------------------------------------------------------------
namespace cuda
{
    using CUresult   = int;
    using CUdevice   = int;
    using CUcontext  = struct CUctx_st*;
    using CUdeviceptr = unsigned long long;

    struct Api
    {
        void* lib = nullptr;
        CUresult (*cuInit)(unsigned)                                   = nullptr;
        CUresult (*cuDeviceGet)(CUdevice*, int)                        = nullptr;
        CUresult (*cuDeviceGetCount)(int*)                             = nullptr;
        CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice)     = nullptr;
        CUresult (*cuDevicePrimaryCtxRelease)(CUdevice)                = nullptr;
        CUresult (*cuCtxSetCurrent)(CUcontext)                         = nullptr;
        CUresult (*cuMemGetInfo)(size_t*, size_t*)                     = nullptr;
        CUresult (*cuMemAlloc)(CUdeviceptr*, size_t)                   = nullptr;
        CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t)     = nullptr;
        CUresult (*cuMemFree)(CUdeviceptr)                             = nullptr;
        CUresult (*cuCtxSynchronize)()                                 = nullptr;
    };

    template <typename F>
    static bool Load(void* lib, F& fn, const char* name)
    {
        fn = reinterpret_cast<F>(dlsym(lib, name));
        return fn != nullptr;
    }

    static bool LoadApi(Api& a)
    {
        a.lib = dlopen("libcuda.so.1", RTLD_NOW);
        if (!a.lib) return false;
        return Load(a.lib, a.cuInit, "cuInit") &&
               Load(a.lib, a.cuDeviceGet, "cuDeviceGet") &&
               Load(a.lib, a.cuDeviceGetCount, "cuDeviceGetCount") &&
               Load(a.lib, a.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
               Load(a.lib, a.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") &&
               Load(a.lib, a.cuCtxSetCurrent, "cuCtxSetCurrent") &&
               Load(a.lib, a.cuMemGetInfo, "cuMemGetInfo_v2") &&
               Load(a.lib, a.cuMemAlloc, "cuMemAlloc_v2") &&
               Load(a.lib, a.cuMemsetD8, "cuMemsetD8_v2") &&
               Load(a.lib, a.cuMemFree, "cuMemFree_v2") &&
               Load(a.lib, a.cuCtxSynchronize, "cuCtxSynchronize");
    }
}

// Holds a VRAM reservation; release() is safe to call even if never acquired.
struct VramReservation
{
    cuda::Api         api;
    cuda::CUdevice    dev       = 0;
    cuda::CUcontext   ctx       = nullptr;
    cuda::CUdeviceptr ptr       = 0;
    bool              retained  = false;

    bool acquire(double percent, int gpuIndex)
    {
        if (!cuda::LoadApi(api))
        {
            std::cout << "Warning: VRAM requested but NVIDIA driver library "
                         "(libcuda.so.1) not found. Only NVIDIA GPUs are supported.\n";
            return false;
        }
        if (api.cuInit(0) != 0)
        {
            std::cout << "Warning: cuInit failed; no usable NVIDIA GPU.\n";
            return false;
        }
        int count = 0;
        if (api.cuDeviceGetCount(&count) != 0 || gpuIndex < 0 || gpuIndex >= count)
        {
            std::cout << "Warning: GPU index " << gpuIndex
                      << " not available (" << count << " device(s) found).\n";
            return false;
        }
        if (api.cuDeviceGet(&dev, gpuIndex) != 0 ||
            api.cuDevicePrimaryCtxRetain(&ctx, dev) != 0)
        {
            std::cout << "Warning: could not create a CUDA context on GPU "
                      << gpuIndex << ".\n";
            return false;
        }
        retained = true;
        api.cuCtxSetCurrent(ctx);

        size_t freeB = 0, totalB = 0;
        if (api.cuMemGetInfo(&freeB, &totalB) != 0)
        {
            std::cout << "Warning: cuMemGetInfo failed.\n";
            return false;
        }

        size_t target = static_cast<size_t>(totalB * (percent / 100.0));
        std::cout << "GPU " << gpuIndex << " VRAM total     : "
                  << totalB / (1024 * 1024) << " MB (free "
                  << freeB / (1024 * 1024) << " MB)\n"
                  << "Target VRAM bytes      : " << target << " ("
                  << target / (1024 * 1024) << " MB)\n";

        if (target == 0 || target > freeB)
        {
            std::cout << "Warning: target VRAM is zero or exceeds free VRAM; skipping.\n";
            return false;
        }
        if (api.cuMemAlloc(&ptr, target) != 0)
        {
            ptr = 0;
            std::cout << "Warning: VRAM allocation failed.\n";
            return false;
        }
        api.cuMemsetD8(ptr, 0xA5, target);   // force the memory to be committed
        api.cuCtxSynchronize();
        std::cout << "VRAM allocation active.\n";
        return true;
    }

    void release()
    {
        if (!api.lib) return;
        if (ptr)      { api.cuMemFree(ptr); ptr = 0; }
        if (retained) { api.cuDevicePrimaryCtxRelease(dev); retained = false; }
        dlclose(api.lib);
        api.lib = nullptr;
    }
};

// ---------------------------------------------------------------------------
// CPU worker - duty-cycle based load
// ---------------------------------------------------------------------------
void CpuWorker(double targetPercent)
{
    using clock = std::chrono::steady_clock;
    constexpr int windowUs = 50'000;   // 50 ms window

    const int activeUs = static_cast<int>(windowUs * targetPercent / 100.0);
    const int sleepUs  = windowUs - activeUs;

    volatile double dummy = 1.23456789;

    while (g_running)
    {
        const auto start  = clock::now();
        const auto active = std::chrono::microseconds(activeUs);

        while (clock::now() - start < active)
        {
            dummy = dummy * 1.0000001 + 0.0000001;   // prevent optimising away
            if (!g_running) break;
        }

        if (sleepUs > 0 && g_running)
            std::this_thread::sleep_for(std::chrono::microseconds(sleepUs));
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    std::cout << std::unitbuf;   // flush every write so parent processes see output live

    // ---- Parse command line ------------------------------------------------
    double percent     = 2.0;   // CPU + RAM target, default 2 %
    double vramPercent = -1.0;  // -1 = not given -> defaults to 'percent'; 0 = off
    int    gpuIndex    = 0;
    int    durationSec = 0;     // 0 = run until Ctrl+C

    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if ((arg == "-p" || arg == "--percent") && i + 1 < argc)
        {
            percent = std::atof(argv[++i]);
            if (percent <= 0.0 || percent > 90.0)
            {
                std::cout << "Error: percent must be in (0, 90]\n";
                return 1;
            }
        }
        else if ((arg == "-v" || arg == "--vram") && i + 1 < argc)
        {
            vramPercent = std::atof(argv[++i]);
            if (vramPercent < 0.0 || vramPercent > 90.0)
            {
                std::cout << "Error: vram percent must be in [0, 90]\n";
                return 1;
            }
        }
        else if ((arg == "-g" || arg == "--gpu") && i + 1 < argc)
        {
            gpuIndex = std::atoi(argv[++i]);
            if (gpuIndex < 0)
            {
                std::cout << "Error: gpu index must be >= 0\n";
                return 1;
            }
        }
        else if ((arg == "-d" || arg == "--duration") && i + 1 < argc)
        {
            durationSec = std::atoi(argv[++i]);
            if (durationSec < 0)
            {
                std::cout << "Error: duration must be >= 0 (0 = continuous)\n";
                return 1;
            }
        }
        else if (arg == "-h" || arg == "--help")
        {
            std::cout <<
                "Usage: loadgen [-p <%>] [-v <%>] [-g <index>] [-d <seconds>]\n"
                "  -p, --percent   CPU and RAM reservation percentage (default 2)\n"
                "  -v, --vram      VRAM reservation percentage, NVIDIA only\n"
                "                  (default: same as --percent, 0 = off)\n"
                "  -g, --gpu       GPU index for --vram (default 0)\n"
                "  -d, --duration  Run time in seconds (0 = until Ctrl+C)\n";
            return 0;
        }
        else
        {
            std::cout << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (vramPercent < 0.0)
        vramPercent = percent;   // reserve VRAM by default, same % as CPU/RAM

    // ---- Install signal handlers ------------------------------------------
    struct sigaction sa{};
    sa.sa_handler = SignalHandler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP,  &sa, nullptr);

    // ---- Detect logical processors ----------------------------------------
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    if (cores < 1)
    {
        std::cout << "Error: failed to detect logical processors\n";
        return 1;
    }
    const int logicalCores = static_cast<int>(cores);

    // ---- Query physical memory --------------------------------------------
    const long pageSize  = sysconf(_SC_PAGESIZE);
    const long physPages = sysconf(_SC_PHYS_PAGES);
    if (pageSize < 1 || physPages < 1)
    {
        std::cout << "Error: failed to query physical memory\n";
        return 1;
    }

    const unsigned long long totalPhys =
        static_cast<unsigned long long>(physPages) * pageSize;
    unsigned long long targetBytes =
        static_cast<unsigned long long>(totalPhys * (percent / 100.0));
    targetBytes -= targetBytes % pageSize;   // page-align
    if (targetBytes == 0) targetBytes = pageSize;

    std::cout << "=== Controlled Load Generator ===\n"
              << "Logical cores          : " << logicalCores << "\n"
              << "Total physical memory  : " << totalPhys / (1024 * 1024) << " MB\n"
              << "Target reservation     : " << percent << " %\n"
              << "Target memory bytes    : " << targetBytes << " ("
              << targetBytes / (1024 * 1024) << " MB)\n"
              << "VRAM reservation       : "
              << (vramPercent > 0.0 ? std::to_string(vramPercent) + " %" : "off") << "\n"
              << "Duration               : "
              << (durationSec == 0 ? "continuous (Ctrl+C to stop)"
                                   : std::to_string(durationSec) + " seconds")
              << "\n\n";

    // ---- Allocate & lock system memory ------------------------------------
    void* mem = mmap(nullptr, targetBytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED)
    {
        std::cout << "Error: mmap failed: " << std::strerror(errno) << "\n";
        return 1;
    }

    volatile char* p = static_cast<volatile char*>(mem);
    for (unsigned long long i = 0; i < targetBytes; i += pageSize)
        p[i] = static_cast<char>(i & 0xFF);

    if (mlock(mem, targetBytes) != 0)
    {
        std::cout << "Warning: mlock failed (" << std::strerror(errno)
                  << "). Memory may be swapped out under pressure.\n"
                  << "         Raise the limit with 'ulimit -l' or run as root.\n";
    }
    else
    {
        std::cout << "Memory locked in physical RAM successfully.\n";
    }

    std::cout << "Memory allocation active.\n";

    // ---- Allocate VRAM (optional) -----------------------------------------
    VramReservation vram;
    if (vramPercent > 0.0)
        vram.acquire(vramPercent, gpuIndex);

    // ---- Start CPU worker threads -----------------------------------------
    std::vector<std::thread> workers;
    workers.reserve(logicalCores);

    for (int i = 0; i < logicalCores; ++i)
        workers.emplace_back(CpuWorker, percent);

    std::cout << "CPU load threads started (target aggregate "
              << percent << " %).\n"
              << "Press Ctrl+C to stop early.\n\n"
              << "READY\n";   // marker used by loadgen.py

    // ---- Timed / continuous run -------------------------------------------
    const auto startTime = std::chrono::steady_clock::now();

    while (g_running)
    {
        if (durationSec > 0)
        {
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - startTime).count();
            if (elapsed >= durationSec)
            {
                g_running = false;
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    // ---- Clean shutdown ---------------------------------------------------
    std::cout << "\nShutting down...\n";
    g_running = false;

    for (auto& t : workers)
        if (t.joinable())
            t.join();

    vram.release();
    munlock(mem, targetBytes);
    munmap(mem, targetBytes);

    std::cout << "Resources released, threads terminated. Goodbye.\n";
    return 0;
}