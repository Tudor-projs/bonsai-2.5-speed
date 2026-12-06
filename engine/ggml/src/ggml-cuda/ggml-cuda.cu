#include <thread>
#include <chrono>
#include <unordered_map>
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/lerp.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvdq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/rwkv-fusion.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <immintrin.h>   // daily4b flag_sync: _mm_pause
#include <atomic>
#include <unordered_map>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;

    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instance != nullptr;
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (sq_on) {   // daily4b shared_queue: the shared queue stays; forget this context
        if (sq_ev != nullptr) {
            CUDA_CHECK(cudaEventDestroy(sq_ev));
        }
        if (ggml_cuda_sq().last[device] == this) {
            ggml_cuda_sq().last[device] = nullptr;
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr && !(sq_on && i == device && j == 0)) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

// daily4b check_prequeue: hooks of the queued 17a check (defined with ggml_backend_cuda_pq below)
enum { D4B_PQ_A_OUT, D4B_PQ_A_ASYNC, D4B_PQ_A_GRAPH, D4B_PQ_A_CPY, D4B_PQ_A_EVENT, D4B_PQ_A_PROC, D4B_PQ_A_IN, D4B_PQ_A_END, D4B_PQ_A_FREE };
// daily4b hip_rt cpu_tl (DAILY4B_CPU_TL=1): the processor's calls between a check's end and the next check being queued
#include <map>
#include <tuple>
static bool d4b_tl_on() { static const bool on = [] { const char * v = getenv("DAILY4B_CPU_TL"); return v && atoi(v) == 1; }(); return on; }
struct d4b_tl_ev { const char * name; long long a; int64_t t0, t1; };
struct d4b_tl_agg { double s0 = 0, s1 = 0, n = 0; };
struct d4b_tl_state {
    int64_t T0 = 0; bool open = false; std::vector<d4b_tl_ev> cur;
    std::map<std::tuple<int, std::string, long long>, d4b_tl_agg> acc; long long n_cyc = 0; double s_len = 0;
};
static d4b_tl_state g_d4b_tl;
static void d4b_tl_report() {
    auto & t = g_d4b_tl;
    std::vector<std::pair<double, std::string>> lines;
    for (auto & kv : t.acc) {
        const auto & g = kv.second;
        if (g.n < 0.3 * t.n_cyc) continue;
        char b[256];
        snprintf(b, sizeof b, "  %-10s #%d (%lld): starts +%7.1f us, takes %7.1f us, in %3.0f%% of cycles", std::get<1>(kv.first).c_str(), std::get<0>(kv.first),
                 std::get<2>(kv.first), g.s0 / g.n, g.s1 / g.n, 100.0 * g.n / t.n_cyc);
        lines.push_back({g.s0 / g.n, b});
    }
    std::sort(lines.begin(), lines.end());
    GGML_LOG_WARN("daily4b cpu_tl: %lld cycles, check end seen -> next check queued %.1f us (mean); calls in order:\n", t.n_cyc, t.s_len / t.n_cyc);
    for (auto & l : lines) { GGML_LOG_WARN("%s\n", l.second.c_str()); }
    t.acc.clear(); t.n_cyc = 0; t.s_len = 0;
}
static void d4b_tl_cycle_start(int64_t now) { if (!d4b_tl_on()) { return; } auto & t = g_d4b_tl; t.T0 = now; t.open = true; t.cur.clear(); }
static void d4b_tl_cycle_end(int64_t now) {
    auto & t = g_d4b_tl;
    if (!d4b_tl_on() || !t.open) { return; }
    t.open = false;
    std::map<std::pair<std::string, long long>, int> k;
    for (const auto & e : t.cur) {
        const int idx = k[{e.name, e.a}]++;
        auto & g = t.acc[std::make_tuple(idx, std::string(e.name), e.a)]; g.s0 += (double) (e.t0 - t.T0); g.s1 += (double) (e.t1 - e.t0); g.n += 1;
    }
    t.n_cyc++; t.s_len += (double) (now - t.T0);
    if (t.n_cyc % 400 == 0) { d4b_tl_report(); }
}
static void ggml_backend_cuda_d4b_tl_mark(const char * name, long long a) {   // daily4b hip_rt cpu_tl: an instant mark from llama.dll
    if (!d4b_tl_on() || !g_d4b_tl.open) { return; }
    const int64_t t = ggml_time_us(); g_d4b_tl.cur.push_back({name, a, t, t});
}
struct d4b_tl_scope {
    const char * name; long long a; int64_t t0 = 0; bool on;
    d4b_tl_scope(const char * n, long long a_) : name(n), a(a_), on(d4b_tl_on() && g_d4b_tl.open) { if (on) { t0 = ggml_time_us(); } }
    ~d4b_tl_scope() { if (on && g_d4b_tl.open) { g_d4b_tl.cur.push_back({name, a, t0, ggml_time_us()}); } }
};
static bool d4b_pq_sync(ggml_backend_cuda_context * ctx);
static void d4b_pq_q1(ggml_backend_cuda_context * ctx, int why);
static void d4b_pq_before_free();
static bool d4b_pq_graph(ggml_backend_cuda_context * ctx, const void * key, bool use_graph, bool update);
static void d4b_pq_graph_done(ggml_backend_cuda_context * ctx, const void * key, bool use_graph);
static ggml_cgraph * d4b_pq_cur_cgraph = nullptr;   // engine pq_direct: the graph graph_compute is running (set before the queue hooks)
static void d4b_pq_host_op();

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    d4b_pq_before_free();   // daily4b check_prequeue
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    d4b_pq_host_op();   // daily4b check_prequeue: a released check may read / write this memory
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    d4b_pq_host_op();   // daily4b check_prequeue: a released check may read / write this memory
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    d4b_pq_host_op();   // daily4b check_prequeue: a released check may read / write this memory
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    d4b_pq_host_op();   // daily4b check_prequeue: a released check may read / write this memory
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    d4b_pq_host_op();   // daily4b check_prequeue: a released check may read / write this memory
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    d4b_pq_host_op();   // daily4b check_prequeue: a released check may read / write this memory
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    d4b_pq_host_op();   // daily4b check_prequeue: a released check may read / write this memory
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    d4b_pq_before_free();   // daily4b check_prequeue
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ne0));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// engine fwht_prep: armed by ggml_cuda_try_fwht_prep for one FWHT node (its first consumer's input, K, tokens), done by that node's op below
static thread_local const ggml_tensor * d4b_fp_dst  = nullptr;
static thread_local const ggml_tensor * d4b_fp_src1 = nullptr;
static thread_local int d4b_fp_K = 0, d4b_fp_n = 0;
// engine fwht_signs (2026-11-26, Bonsai speed; DAILY4B_FWHT_SIGNS=1): a 1024-wide Hadamard rotation whose input is MUL(x, signs) read by the
// rotation only: the MUL node is skipped and the rotation multiplies by the signs while loading x ((x * s) * scale: the same values)
static thread_local const ggml_tensor * d4b_fs_dst = nullptr;
static thread_local const float * d4b_fs_x = nullptr, * d4b_fs_s = nullptr;
static thread_local int d4b_fs_len = 0;
static thread_local bool d4b_cf_armed = false;   // engine cont_fold: the armed rotation also gathers its input through d4b_cf_g
static thread_local d4b_gather d4b_cf_g = {};

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst)) {
        const float * fs_x = nullptr, * fs_s = nullptr; int fs_len = 0;   // engine fwht_signs
        d4b_gather cf_g = {}; const d4b_gather * gx = nullptr;          // engine cont_fold
        if (d4b_fs_dst == dst) {
            fs_x = d4b_fs_x; fs_s = d4b_fs_s; fs_len = d4b_fs_len; d4b_fs_dst = nullptr;
            if (d4b_cf_armed) { cf_g = d4b_cf_g; gx = &cf_g; d4b_cf_armed = false; }
        }
        if (d4b_fp_dst == dst) {   // engine fwht_prep: the rotation also writes its consumer's f16 conversion
            d4b_fp_dst = nullptr;
            void * buf = ggml_cuda_dqw_share_claim(ctx, d4b_fp_src1, d4b_fp_K, d4b_fp_n, d4b_fp_K);
            void * q8b = buf != nullptr ? ggml_cuda_dqw_q8_claim(ctx, d4b_fp_src1, d4b_fp_K, d4b_fp_n, d4b_fp_K) : nullptr;   // engine q8act
            if (buf != nullptr && ggml_cuda_fwht_prep(ctx, src1, dst, buf, d4b_fp_K, d4b_fp_n, fs_x, fs_s, fs_len, gx, q8b)) {
                static long long n_fp = 0;
                if (++n_fp == 1 || n_fp % 20000 == 0) { GGML_LOG_WARN("engine fwht_prep: %lld fused (K %d, %d tokens)\n", n_fp, d4b_fp_K, d4b_fp_n); }
                return;
            }
            if (buf != nullptr) {
                ggml_cuda_dqw_new_graph();   // the claim is void (nothing written): forget the buffer's owner
            }
        }
        if (ggml_cuda_op_fwht(ctx, src1, dst, fs_x, fs_s, fs_len, gx)) {
            return;
        }
        if (fs_x != nullptr) {   // engine fwht_signs: the MUL node was skipped - never fall through to a path that reads its (unwritten) result
            GGML_ABORT("engine fwht_signs: the rotation %s could not apply the signs\n", dst->name);
        }
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    {   // daily4b_bonsai bf16_small: thin bf16 OR f32 matrices (GDN alpha/beta, <= 64 rows; f32 = Bonsai 2.5, 11-26) with 4..16 tokens: the f32-accumulating vector
        // kernel in chunks of <= 8 tokens, not hipBLAS (MMF needs rows % 32 == 0; hipBLAS rounds activations and results to bf16)
        static const bool on = !(getenv("DAILY4B_BF16_SMALL") && atoi(getenv("DAILY4B_BF16_SMALL")) == 0);
        if (on && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32) && src0->ne[1] <= 64 && ne11 > 3 && ne11 <= 2 * MMVF_MAX_BATCH_SIZE
                && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
                && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1
                && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, 1)) {
            static const bool mmvf16 = [] { const char * v = getenv("DAILY4B_MMVF16"); return v && atoi(v) == 1; }();   // engine mmvf16
            if (mmvf16 && ne11 == 16) {   // one launch (the kernel's per-column sums do not depend on how many columns it carries)
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
                return;
            }
            for (int64_t c0 = 0; c0 < ne11; c0 += MMVF_MAX_BATCH_SIZE) {
                const int64_t nc = std::min<int64_t>(MMVF_MAX_BATCH_SIZE, ne11 - c0);
                ggml_tensor s1 = *src1, d1 = *dst;
                s1.data  = (char *) src1->data + c0 * src1->nb[1];
                d1.data  = (char *) dst->data  + c0 * dst->nb[1];
                s1.ne[1] = nc; s1.nb[2] = s1.nb[1] * nc; s1.nb[3] = s1.nb[2];
                d1.ne[1] = nc; d1.nb[2] = d1.nb[1] * nc; d1.nb[3] = d1.nb[2];
                ggml_cuda_mul_mat_vec_f(ctx, src0, &s1, nullptr, &d1);
            }
            return;
        }
    }
    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // ported from PR #26301: dequantize-to-float matvec for K-quants at n=1.
    // Off by default on RDNA4 (arch default follows RDNA3.5); force with GGML_CUDA_DQ_MMV=1.
    {
        const bool dq_default = GGML_CUDA_CC_IS_RDNA3_5(cc);
        if (ggml_cuda_dq_mmv_enabled(dq_default) && ne11 == 1
                && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K
                    || (src0->type == GGML_TYPE_Q6_K && ggml_cuda_dq_q6k_enabled(dq_default)))
                && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
                && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1
                && src0->ne[0] % QK_K == 0) {
            if (src0->type == GGML_TYPE_Q4_K) {
                ggml_cuda_mul_mat_vec_dq_q4_K(ctx, src0, src1, dst);
            } else if (src0->type == GGML_TYPE_Q5_K) {
                ggml_cuda_mul_mat_vec_dq_q5_K(ctx, src0, src1, dst);
            } else {
                ggml_cuda_mul_mat_vec_dq_q6_K(ctx, src0, src1, dst);
            }
            return;
        }
    }
    // daily4b dq_wmma: Q4_K/Q6_K x GGML_CUDA_DQ_WMMA..16 tokens on the RDNA4 matrix units (17a checking DFlash guesses); unset = off.
    if (GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_dq_wmma_min() > 0 && ne11 >= ggml_cuda_dq_wmma_min() && ne11 <= 16
            && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_IQ4_XS)
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1
            && src0->ne[0] % QK_K == 0 && (uintptr_t) src1->data % 16 == 0 && (uintptr_t) src0->data % 16 == 0) {
        ggml_cuda_mul_mat_dq_wmma(ctx, src0, src1, dst);
        return;
    }
    // daily4b dq_mc: the same dequant kernels for 2..GGML_CUDA_DQ_MC tokens at once (17a checking DFlash guesses); unset = off.
    if (ne11 > 1 && ne11 <= ggml_cuda_dq_mc_max() && ne01 <= ggml_cuda_dq_mc_maxrows() && ggml_cuda_dq_mmv_enabled(GGML_CUDA_CC_IS_RDNA3_5(cc))
            && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q2_0 || (src0->type == GGML_TYPE_Q6_K && ggml_cuda_dq_q6k_enabled(GGML_CUDA_CC_IS_RDNA3_5(cc))))
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1
            && src0->ne[0] % QK_K == 0) {
        ggml_cuda_mul_mat_vec_dq_mc(ctx, src0, src1, dst);
        return;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ca_expand_release(ggml_backend_cuda_context * ctx);
static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ca_expand_release(cuda_ctx);
    delete cuda_ctx;
    delete backend;
}

// daily4b busy_marks (2026-10-14): copy/wait marks in the busy log (GGML_CUDA_BUSY_MARKS=1), defined after the busy log
static cudaEvent_t ggml_cuda_busy_mark_begin(cudaStream_t s);
static void ggml_cuda_busy_mark_end(cudaEvent_t a, cudaStream_t s, int tag, long long t0, long long bytes);
static void ggml_cuda_busy_mark_point(cudaStream_t s, int tag);
static void ggml_cuda_busy_mark_sync(cudaEvent_t a, cudaEvent_t b, cudaStream_t s, long long t0);

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    d4b_tl_scope d4b_tl_s_("set_async", (long long) (0));   // daily4b hip_rt cpu_tl
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    d4b_pq_q1(cuda_ctx, D4B_PQ_A_ASYNC);   // daily4b check_prequeue
    const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(cuda_ctx->stream());   // daily4b busy_marks
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
    ggml_cuda_busy_mark_end(bm_a, cuda_ctx->stream(), -1, bm_t0, (long long) size);
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    d4b_tl_scope d4b_tl_s_("get_async", (long long) (0));   // daily4b hip_rt cpu_tl
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    d4b_pq_q1(cuda_ctx, D4B_PQ_A_ASYNC);   // daily4b check_prequeue
    const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(cuda_ctx->stream());   // daily4b busy_marks
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
    ggml_cuda_busy_mark_end(bm_a, cuda_ctx->stream(), -2, bm_t0, (long long) size);
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    d4b_pq_q1(cuda_ctx, D4B_PQ_A_ASYNC);   // daily4b check_prequeue
    const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(cuda_ctx->stream());   // daily4b busy_marks
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
    ggml_cuda_busy_mark_end(bm_a, cuda_ctx->stream(), -1, bm_t0, (long long) (size * n_copies));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    d4b_pq_q1(cuda_ctx, D4B_PQ_A_ASYNC);   // daily4b check_prequeue
    const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(cuda_ctx->stream());   // daily4b busy_marks
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
    ggml_cuda_busy_mark_end(bm_a, cuda_ctx->stream(), -2, bm_t0, (long long) (size * n_copies));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    d4b_tl_scope d4b_tl_s_("cpy_async", (long long) (0));   // daily4b hip_rt cpu_tl
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    d4b_pq_q1(cuda_ctx_src, D4B_PQ_A_CPY);   // daily4b check_prequeue
    if (cuda_ctx_dst != cuda_ctx_src) {
        d4b_pq_q1(cuda_ctx_dst, D4B_PQ_A_CPY);
    }
    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(cuda_ctx_src->stream());   // daily4b busy_marks
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
            ggml_cuda_busy_mark_end(bm_a, cuda_ctx_src->stream(), -3, bm_t0, (long long) ggml_nbytes(dst));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        if (cuda_ctx_src->stream_raw() != cuda_ctx_dst->stream_raw()) {   // daily4b shared_queue: one queue = in order already
        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
        }
        ggml_cuda_busy_mark_point(cuda_ctx_dst->stream(), -4);   // daily4b busy_marks
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

// daily4b spin_sync (2026-10-14): poll the stream instead of the runtime's blocking wait - only with DAILY4B_SPIN_SYNC=1 (can hang:
// HIP's stream query does not flush queued markers, e.g. GGML_CUDA_BUSY_LOG's events)
static bool ggml_cuda_spin_sync_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_SPIN_SYNC"); return v && atoi(v) == 1; }();
    return on;
}

// daily4b flag_sync (2026-10-18, DAILY4B_FLAG_SYNC=1): learn that the queue reached a point by a number the card writes into pinned
// host memory (spin), not by the runtime's blocking wait (interrupt + runtime threads + wake-up). In-order queue: everything queued
// before the number has finished when it is seen. Falls back to the runtime's wait after 2 s.
static bool d4b_flag_sync_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_FLAG_SYNC"); return v && atoi(v) == 1; }();
    return on;
}
static __global__ void d4b_flag_kernel(volatile uint32_t * f, uint32_t seq) {
    if (threadIdx.x == 0) { __threadfence_system(); f[0] = seq; __threadfence_system(); }
}
// daily4b no_events (DAILY4B_NO_EVENTS=1): count of finished waits for the whole shared queue (everything queued before one is done)
static bool d4b_no_events_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_NO_EVENTS"); return v && atoi(v) == 1; }();
    return on;
}
static uint64_t g_d4b_qepoch = 0;
static ggml_backend_cuda_context * g_d4b_unsynced = nullptr;   // queued work without its own wait marker (the batched commit)
struct d4b_flag_state { uint32_t * flag = nullptr; uint32_t seq = 0; bool failed = false; };
static bool d4b_flag_sync(cudaStream_t s) {
    static std::mutex m;
    static std::unordered_map<cudaStream_t, d4b_flag_state> states;
    d4b_flag_state * st;
    {
        std::lock_guard<std::mutex> lock(m);
        st = &states[s];
        if (st->flag == nullptr && !st->failed) {
#if defined(GGML_USE_HIP)
            if (hipHostMalloc((void **) &st->flag, sizeof(uint32_t), hipHostMallocCoherent) != hipSuccess) { st->flag = nullptr; }
#else
            if (cudaMallocHost((void **) &st->flag, sizeof(uint32_t)) != cudaSuccess) { st->flag = nullptr; }
#endif
            if (st->flag == nullptr) { st->failed = true; GGML_LOG_WARN("daily4b flag_sync: no pinned flag - the runtime's wait\n"); }
            else { *(volatile uint32_t *) st->flag = 0; }
        }
    }
    if (st->failed) {
        return false;
    }
    const uint32_t seq = ++st->seq;
    d4b_flag_kernel<<<1, 32, 0, s>>>(st->flag, seq);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }
#if defined(GGML_USE_HIP)
    (void) hipStreamQuery(s);    // hand the queued work to the card now (the runtime holds launches otherwise)
#else
    (void) cudaStreamQuery(s);
#endif
    const int64_t t0 = ggml_time_us();
    uint32_t n_spin = 0;
    while (*(volatile uint32_t *) st->flag != seq) {
        _mm_pause();
        if ((++n_spin & 1023) == 0 && ggml_time_us() - t0 > 2000000) {
            return false;   // a long job (prompt reading): the runtime's wait from here
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    g_d4b_qepoch++;   // daily4b no_events: the whole queue up to the flag is done
    return true;
}

// daily4b card_walk (2026-10-18, DAILY4B_CARD_WALK=1): 17a's tree walk + commit queued on the card right behind the check
// (ggml_backend_cuda_tree_walk_commit). The wait that follows waits for the walk only (its path in pinned host memory, seq last); the
// commit ends with a number in pinned memory (ggml_backend_cuda_tree_walk_wait_commit). Single host thread (the server's).
#include "ggml-daily4b.h"
#include "d4b-walk.h"
struct d4b_cw_state {
    ggml_backend_cuda_context * ctx = nullptr;    // whose last check has the walk queued behind it
    bool armed = false;                           // its next wait waits for the walk only
    int32_t seq = 0;
    ggml_d4b_walk_result * res = nullptr;          // pinned host memory
    uint32_t * done = nullptr;                     // pinned host memory: the commit's end
    ggml_d4b_commit_args * a_dev = nullptr;        // the commit's arguments, written by the walk
    ggml_d4b_commit_layer * layers_dev = nullptr;
    std::vector<ggml_d4b_commit_layer> last;
    bool failed = false;
};
static d4b_cw_state g_d4b_cwq;
// spin until *p == want (the queued work handed to the card first); false after 2 s (then the runtime's wait)
static bool d4b_cw_spin(const volatile int32_t * p, int32_t want, cudaStream_t s) {
#if defined(GGML_USE_HIP)
    (void) hipStreamQuery(s);
#else
    (void) cudaStreamQuery(s);
#endif
    const int64_t t0 = ggml_time_us();
    uint32_t n_spin = 0;
    while (*p != want) {
        _mm_pause();
        if ((++n_spin & 1023) == 0 && ggml_time_us() - t0 > 2000000) {
            return false;
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}


// CA_EVENT_ONCE: sq_ev_set is re-armed by sq_mark() for EVERY event record.
// Consuming it after a successful wait cannot cover a later record.
static int ca_event_once_mode() {
    static const int mode=[] { const char * e=getenv("DAILY4B_EVENT_ONCE"); const int m=e?atoi(e):0; return m==1||m==2?m:0; }();
    return mode;
}
static void ca_event_once_compare(cudaEvent_t event) {
#if defined(GGML_USE_HIP)
    const cudaError_t state=hipEventQuery(event);
#else
    const cudaError_t state=cudaEventQuery(event);
#endif
    // This is an already-consumed record, so waiting must be unnecessary.
    // Query or synchronization failures remain fatal like the original CUDA_CHECK.
    const bool changed=state!=cudaSuccess;
    CUDA_CHECK(cudaEventSynchronize(event));
    static std::atomic<uint64_t> checks{0}, changes{0};
    const uint64_t n=++checks, d=changes.fetch_add(changed?1:0)+(changed?1:0);
    if(changed || n<=3 || n%1024==0) {
        fprintf(stderr,"CA_EVENT_ONCE checks=%llu changed=%llu\n",
                (unsigned long long)n,(unsigned long long)d);
    }
    GGML_ASSERT(!changed);
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    d4b_tl_scope d4b_tl_s_("sync", (long long) (0));   // daily4b hip_rt cpu_tl
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (d4b_pq_sync(cuda_ctx)) {   // daily4b check_prequeue
        return;
    }
    if (cuda_ctx->sq_on && cuda_ctx->curr_stream_no == 0) {   // daily4b shared_queue: wait for this context's own work only
        if (g_d4b_cwq.armed && g_d4b_cwq.ctx == cuda_ctx) {   // daily4b card_walk: wait for the walk behind the check, not the commit
            g_d4b_cwq.armed = false;
            if (!d4b_cw_spin(&g_d4b_cwq.res->seq, g_d4b_cwq.seq, cuda_ctx->stream_raw())) {
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream_raw()));
            }
            cuda_ctx->sq_dirty = false;
            return;
        }
        if (g_d4b_unsynced == cuda_ctx && !cuda_ctx->sq_dirty) {   // daily4b no_events: its commit had no mark - wait for the whole queue
            if (!(d4b_flag_sync_on() && d4b_flag_sync(cuda_ctx->stream_raw()))) {
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream_raw()));
                g_d4b_qepoch++;
            }
            g_d4b_unsynced = nullptr;
            return;
        }
        if (cuda_ctx->sq_dirty) {   // it queued last: everything queued is its own or older
            if (d4b_flag_sync_on() && d4b_flag_sync(cuda_ctx->stream_raw())) {   // daily4b flag_sync
                cuda_ctx->sq_dirty = false;
                g_d4b_unsynced = nullptr;   // daily4b no_events: the whole queue is done
                return;
            }
            if (ggml_cuda_spin_sync_on()) {   // daily4b tree_fast: poll here too (DAILY4B_SPIN_SYNC=1)
#if defined(GGML_USE_HIP)
                while (hipStreamQuery(cuda_ctx->stream_raw()) == hipErrorNotReady) {
                }
#else
                while (cudaStreamQuery(cuda_ctx->stream_raw()) == cudaErrorNotReady) {
                }
#endif
            }
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream_raw()));
            cuda_ctx->sq_dirty = false;
            g_d4b_qepoch++; g_d4b_unsynced = nullptr;   // daily4b no_events
        } else if (cuda_ctx->sq_ev_set) {
            if (ggml_cuda_spin_sync_on()) {   // daily4b tree_fast: poll the end-of-work event
#if defined(GGML_USE_HIP)
                while (hipEventQuery(cuda_ctx->sq_ev) == hipErrorNotReady) {
                }
#else
                while (cudaEventQuery(cuda_ctx->sq_ev) == cudaErrorNotReady) {
                }
#endif
            }
            CUDA_CHECK(cudaEventSynchronize(cuda_ctx->sq_ev));
            if (ca_event_once_mode()) {
                cuda_ctx->sq_ev_set = false;  // consumed record; sq_mark() re-arms on the next record
            }
        } else if (ca_event_once_mode() == 2 && cuda_ctx->sq_ev != nullptr) {
            ca_event_once_compare(cuda_ctx->sq_ev);
        }
        return;
    }

    if (ggml_cuda_spin_sync_on()) {   // daily4b spin_sync
#if defined(GGML_USE_HIP)
        while (hipStreamQuery(cuda_ctx->stream()) == hipErrorNotReady) {
        }
#else
        while (cudaStreamQuery(cuda_ctx->stream()) == cudaErrorNotReady) {
        }
#endif
    }
    const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(cuda_ctx->stream());   // daily4b busy_marks
    cudaEvent_t bm_b = bm_a ? ggml_cuda_busy_mark_begin(cuda_ctx->stream()) : nullptr;
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    ggml_cuda_busy_mark_sync(bm_a, bm_b, cuda_ctx->stream(), bm_t0);

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// daily4b hip_cpu #5 (DAILY4B_COMPAT_CACHE): the compatibility scan once per graph uid (see patch_compat_cache.py)
static std::unordered_map<const void *, std::unordered_map<const void *, uint64_t>> d4b_compat_ok;
static bool d4b_graph_compat(ggml_backend_cuda_context * ctx, const void * key, ggml_cgraph * cgraph) {
    static const int mode = [] { const char * e = getenv("DAILY4B_COMPAT_CACHE"); return e ? atoi(e) : 0; }();
    if (mode == 0 || cgraph->uid == 0) {
        return ggml_cuda_graph_check_compability(cgraph);
    }
    auto & m = d4b_compat_ok[ctx];
    auto it = m.find(key);
    if (it != m.end() && it->second == (uint64_t) cgraph->uid) {
        if (mode == 2) {
            GGML_ASSERT(ggml_cuda_graph_check_compability(cgraph) && "daily4b compat_cache: cached result differs from the scan");
        }
        return true;
    }
    const bool ok = ggml_cuda_graph_check_compability(cgraph);
    if (ok) { m[key] = (uint64_t) cgraph->uid; } else { m.erase(key); }
    return ok;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens <= 0) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

static bool ggml_cuda_should_fuse_lerp(
        const ggml_tensor * sub,
        const ggml_tensor * repeat,
        const ggml_tensor * mul,
        const ggml_tensor * add,
        const ggml_tensor ** x_prev,
        const ggml_tensor ** cur,
        const ggml_tensor ** weight) {
    const ggml_tensor * delta = sub;
    if (repeat) {
        if (repeat->src[0] != sub) {
            return false;
        }
        delta = repeat;
    }

    const ggml_tensor * w = nullptr;
    if (mul->src[0] == delta) {
        w = mul->src[1];
    } else if (mul->src[1] == delta) {
        w = mul->src[0];
    } else {
        return false;
    }

    const ggml_tensor * c = nullptr;
    if (add->src[0] == mul) {
        c = add->src[1];
    } else if (add->src[1] == mul) {
        c = add->src[0];
    } else {
        return false;
    }

    if (c != sub->src[1]) {
        return false;
    }

    const ggml_tensor * xp = sub->src[0];
    if (xp->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_can_repeat(xp, add) || !ggml_can_repeat(c, add) || !ggml_can_repeat(w, add)) {
        return false;
    }
    if (!ggml_is_contiguous(xp) || !ggml_is_contiguous(c) || !ggml_is_contiguous(w) || !ggml_is_contiguous(add)) {
        return false;
    }

    *x_prev = xp;
    *cur     = c;
    *weight  = w;
    return true;
}
static bool ggml_cuda_should_fuse_key_adjust(
        const ggml_tensor * ka,
        const ggml_tensor * a_ka,
        const ggml_tensor * delta,
        const ggml_tensor * add,
        const ggml_tensor ** k,
        const ggml_tensor ** a,
        const ggml_tensor ** k_a) {
    if (delta->src[0] != a_ka || delta->src[1] != ka) {
        return false;
    }

    const ggml_tensor * av = a_ka->src[0] == ka ? a_ka->src[1] :
                              a_ka->src[1] == ka ? a_ka->src[0] : nullptr;
    const ggml_tensor * kv = add->src[0] == delta ? add->src[1] :
                              add->src[1] == delta ? add->src[0] : nullptr;
    if (!av || !kv) {
        return false;
    }

    const ggml_tensor * kav = ka->src[0] == kv ? ka->src[1] :
                               ka->src[1] == kv ? ka->src[0] : nullptr;
    if (!kav ||
        kv->type   != GGML_TYPE_F32 ||
        av->type   != GGML_TYPE_F32 ||
        kav->type  != GGML_TYPE_F32 ||
        ka->type   != GGML_TYPE_F32 ||
        a_ka->type != GGML_TYPE_F32 ||
        delta->type != GGML_TYPE_F32 ||
        add->type   != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_are_same_shape(kv, av) ||
        !ggml_are_same_shape(kv, add) ||
        kav->ne[0] != add->ne[0] ||
        ggml_nelements(kav) != add->ne[0]) {
        return false;
    }

    if (!ggml_is_contiguous(kv) ||
        !ggml_is_contiguous(av) ||
        !ggml_is_contiguous(kav) ||
        !ggml_is_contiguous(add)) {
        return false;
    }

    *k   = kv;
    *a   = av;
    *k_a = kav;
    return true;
}
static bool ggml_cuda_should_fuse_add_mul(
        const ggml_tensor * add,
        const ggml_tensor * mul,
        const ggml_tensor ** src0,
        const ggml_tensor ** src1,
        const ggml_tensor ** scale) {
    const ggml_tensor * s = nullptr;
    if (mul->src[0] == add) {
        s = mul->src[1];
    } else if (mul->src[1] == add) {
        s = mul->src[0];
    } else {
        return false;
    }

    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_can_repeat(a, mul) || !ggml_can_repeat(b, mul) || !ggml_can_repeat(s, mul)) {
        return false;
    }
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(s) || !ggml_is_contiguous(mul)) {
        return false;
    }

    *src0  = a;
    *src1  = b;
    *scale = s;
    return true;
}

static bool ggml_cuda_check_elementwise_aliasing(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        const ggml_tensor * dst) {
    const auto tensors_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a_start = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t b_start = reinterpret_cast<uintptr_t>(b->data);
        const uintptr_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const uintptr_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
        return a_start < b_end && b_start < a_end;
    };
    const auto safe = [dst, &tensors_overlap](const ggml_tensor * src) {
        return !tensors_overlap(dst, src);
    };
    return safe(src0) && safe(src1) && safe(scale);
}
static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) &&
        (ops.begin()[0] == GGML_OP_NORM || ops.begin()[0] == GGML_OP_RMS_NORM) && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
// daily4b gdn_fuse (2026-10-13): MUL_MAT(alpha) -> ADD(dt) -> SOFTPLUS -> MUL(A) -> MUL_MAT(beta) -> SIGMOID for one token in
// one launch (see mmvdq.cu). Returns the number of graph nodes covered (0 = no match). DAILY4B_GDN_FUSE=0 turns it off.
static int ggml_cuda_try_gdn_gates(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool on = !(getenv("DAILY4B_GDN_FUSE") && atoi(getenv("DAILY4B_GDN_FUSE")) == 0);
    if (!on) {
        return 0;
    }
    ggml_tensor * am = cgraph->nodes[i];
    if (am->op != GGML_OP_MUL_MAT || am->src[0]->type != GGML_TYPE_Q4_K || am->src[1]->type != GGML_TYPE_F32 || am->type != GGML_TYPE_F32) {
        return 0;
    }
    static const bool dbg = getenv("DAILY4B_GDN_DEBUG") != nullptr;
    static int n_dbg = 0;
    auto why = [&](int step) {
        if (dbg && n_dbg < 20 && am->src[0]->ne[1] <= 64 && am->src[1]->ne[1] == 1) {
            n_dbg++;
            fprintf(stderr, "gdn_fuse: node %d %s rejected at step %d; next:", i, am->name, step);
            for (int j = i + 1; j < cgraph->n_nodes && j < i + 12; ++j) fprintf(stderr, " %s(%s)", ggml_op_desc(cgraph->nodes[j]), cgraph->nodes[j]->name);
            fprintf(stderr, "\n");
        }
        return 0;
    };
    const ggml_tensor * x = am->src[1];
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool dq_default = GGML_CUDA_CC_IS_RDNA3_5(cc);
    // one token: the separate path is mul_mat_vec_dq_q4_K; 3..16 tokens: the matrix-unit kernel (patch_dq_mc.py dispatcher conditions)
    const bool one   = x->ne[1] == 1 && ggml_cuda_dq_mmv_enabled(dq_default) && ggml_cuda_dq_gdn_rows_ok();
    const bool multi = x->ne[1] > 1 && GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_dq_wmma_min() > 0 && x->ne[1] >= ggml_cuda_dq_wmma_min()
                       && x->ne[1] <= 16 && (uintptr_t) x->data % 16 == 0 && (uintptr_t) am->src[0]->data % 16 == 0;
    if ((!one && !multi) || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x) || !ggml_is_contiguous(am->src[0])
            || am->src[0]->ne[0] % QK_K != 0 || am->src[0]->ne[2] != 1 || am->src[0]->ne[3] != 1) {
        return why(1);
    }
    // next compute nodes, stepping over views/reshapes; every node passed must belong to the chain
    int idx[6] = { i, -1, -1, -1, -1, -1 };
    int k = 1;
    for (int j = i + 1; j < cgraph->n_nodes && k < 6; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return why(2);
        }
        idx[k++] = j;
    }
    if (k < 6) {
        return why(3);
    }
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
    ggml_tensor * add = cgraph->nodes[idx[1]], * sp = cgraph->nodes[idx[2]], * mul = cgraph->nodes[idx[3]];
    ggml_tensor * bm  = cgraph->nodes[idx[4]], * sg = cgraph->nodes[idx[5]];
    const int64_t nr = am->src[0]->ne[1];
    if (add->op != GGML_OP_ADD || base(add->src[0]) != am || add->src[1]->type != GGML_TYPE_F32 || ggml_nelements(add->src[1]) != nr
            || !ggml_is_contiguous(add->src[1])) return why(4);
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add) return why(5);
    if (mul->op != GGML_OP_MUL || mul->src[0] != sp || mul->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul->src[1]) != nr
            || !ggml_is_contiguous(mul->src[1]) || !ggml_is_contiguous(mul) || mul->type != GGML_TYPE_F32) return why(6);
    if (bm->op != GGML_OP_MUL_MAT || bm->src[1] != x || bm->src[0]->type != GGML_TYPE_Q4_K || !ggml_are_same_shape(bm->src[0], am->src[0])
            || !ggml_is_contiguous(bm->src[0]) || bm->type != GGML_TYPE_F32) return why(7);
    if (sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || base(sg->src[0]) != bm
            || !ggml_is_contiguous(sg) || sg->type != GGML_TYPE_F32) return why(8);
    const int64_t nt = x->ne[1];
    if (ggml_nelements(add) != nr * nt || ggml_nelements(sp) != nr * nt || ggml_nelements(mul) != nr * nt || ggml_nelements(sg) != nr * nt) return why(9);
    if (multi && ((uintptr_t) bm->src[0]->data % 16 != 0 || !ggml_is_contiguous(add) || !ggml_is_contiguous(sp))) return why(10);
    // intermediates (and the views between them) must not be used outside the chain
    // (views: counted by hand - the use counts do not cover them; runs only when a graph is captured, not per token)
    for (int j = i; j < idx[5]; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == mul || (n->view_src && base(n) == mul)) continue;   // the gate (and its reshape) is an output
        if (ggml_cuda_is_view_or_noop(n)) {
            int uses = 0;
            for (int q = j + 1; q < cgraph->n_nodes; ++q) {
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (cgraph->nodes[q]->src[s] == n) { uses++; if (q > idx[5]) return why(200 + j - i); }
                }
            }
            if (uses != 1) return why(300 + j - i);
        } else if (!ggml_node_has_n_uses(cgraph, j, 1)) {
            return why(100 + j - i);
        }
    }
    if (one) ggml_cuda_dq_gdn_gates(*cuda_ctx, am->src[0], bm->src[0], x, add->src[1], mul->src[1], mul, sg);
    else     ggml_cuda_dq_gdn_gates_wmma(*cuda_ctx, am->src[0], bm->src[0], x, add->src[1], mul->src[1], mul, sg);
    return idx[5] - i + 1;
}

// B: CONCAT(conv state, x of one token) -> CPY(last 3 columns -> state) -> [no-ops] -> SSM_CONV -> SILU in one launch.
// Only when every node in between is a view / empty op and the intermediates are used only inside the run.
static int ggml_cuda_try_gdn_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool on = !(getenv("DAILY4B_GDN_FUSE") && atoi(getenv("DAILY4B_GDN_FUSE")) == 0);
    ggml_tensor * cat = cgraph->nodes[i];
    if (!on || cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0) return 0;
    const ggml_tensor * st = cat->src[0], * xn = cat->src[1];
    if (st->type != GGML_TYPE_F32 || xn->type != GGML_TYPE_F32 || st->ne[0] != 3 || xn->ne[0] != 1 || st->ne[1] != xn->ne[1]
            || st->ne[2] != 1 || xn->ne[2] != 1 || cat->ne[2] != 1 || st->nb[0] != 4 || st->nb[1] != 12) return 0;   // x: one column, stride nb[1]
    const int64_t nch = st->ne[1];
    int j_cpy = -1, j_conv = -1, j_silu = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 24; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        if (j_cpy < 0 && n->op == GGML_OP_CPY) { j_cpy = j; continue; }
        if (j_cpy >= 0 && j_conv < 0 && n->op == GGML_OP_SSM_CONV) { j_conv = j; continue; }
        if (j_conv >= 0 && n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SILU) { j_silu = j; break; }
        return 0;   // some other work in between
    }
    if (j_silu < 0) return 0;
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
    ggml_tensor * cpy = cgraph->nodes[j_cpy], * conv = cgraph->nodes[j_conv], * silu = cgraph->nodes[j_silu];
    const ggml_tensor * last = cpy->src[0], * dst_st = cpy->src[1];
    // CPY: the concat's last 3 columns -> a contiguous [3 * nch] state row
    if (last->view_src != cat || last->type != GGML_TYPE_F32 || last->ne[0] != 3 || last->ne[1] != nch || last->view_offs != sizeof(float)
            || last->nb[1] != cat->nb[1] || dst_st->type != GGML_TYPE_F32 || ggml_nelements(dst_st) != 3 * nch || !ggml_is_contiguous(dst_st)) return 0;
    // SSM_CONV(concat, w [4, nch]) -> SILU, one token, one sequence
    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != cat || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != nch || !ggml_is_contiguous(w)
            || conv->ne[0] != nch || conv->ne[1] != 1 || silu->src[0] != conv || !ggml_is_contiguous(silu) || silu->type != GGML_TYPE_F32
            || cat->nb[1] != 4 * sizeof(float)) return 0;
    // the concat (and its views) and the raw conv output are used only inside the run
    for (int q = i + 1; q < cgraph->n_nodes; ++q) {
        const ggml_tensor * n = cgraph->nodes[q];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src) continue;
            const bool from_cat  = base(src) == cat;
            const bool from_conv = base(src) == conv;
            if ((from_cat || from_conv) && q > j_silu) return 0;
        }
    }
    ggml_cuda_gdn_conv_step(*cuda_ctx, st, xn, w, silu, cpy);
    return j_silu - i + 1;
}

// ---- daily4b small_fuse (2026-10-14): 17a's remaining small jobs merged, bit-identical (see patch_small_fuse.py) ----
// DAILY4B_SMALL_FUSE = bit mask: 1 residual add into the matrix, 2 gated norm, 4 conv + l2 norm, 8 q/k norm + rope,
// 16 attention gate, 32 K+V cache writes (default 63, 0 = off). DAILY4B_SMALL_FUSE_DEBUG=1: counts printed at exit.
void ggml_cuda_sf_mmv_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * y, const ggml_tensor * res, ggml_tensor * dst);
void ggml_cuda_sf_conv_step_l2(ggml_backend_cuda_context & ctx, const ggml_tensor * st, const ggml_tensor * xn, const ggml_tensor * w,
                               ggml_tensor * out, ggml_tensor * st_new, ggml_tensor * qk, int nh, float eps, float scale_out);
void ggml_cuda_sf_conv_l2(ggml_backend_cuda_context & ctx, const ggml_tensor * conv, ggml_tensor * out, ggml_tensor * qk, int nh,
                          float eps, float scale_out);
void ggml_cuda_sf_rms_norm_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * z,
                                ggml_tensor * dst, float eps);
void ggml_cuda_sf_rms_norm_mul_rope_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, ggml_tensor * rope,
                                          float eps);
void ggml_cuda_sf_cont_sigmoid_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * g, const ggml_tensor * o, ggml_tensor * dst);
void ggml_cuda_sf_rms_norm_mul_rope_multi_hd(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, ggml_tensor * rope,
                                             const float eps, ggml_tensor * hd);   // daily4b hd_fold
void ggml_cuda_sf_fwht_sigmoid_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * g, ggml_tensor * dst);   // daily4b hd_fold
bool ggml_cuda_sf_set_rows_ok(const ggml_tensor * dst);
void ggml_cuda_sf_set_rows_q8_0_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b);
bool ggml_cuda_sf_set_rows_fok(const ggml_tensor * dst);   // daily4b small_more M7
void ggml_cuda_sf_set_rows_fpair(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b);
static int sm_mask() {   // daily4b small_more: 1 = float K+V pair, 2 = concat + its copies
    static const int m = [] { const char * v = getenv("DAILY4B_SMALL_MORE"); return v ? atoi(v) : 3; }();
    return m;
}
static int hd_mask() {   // daily4b hd_fold: 1 = q/k Hadamard rotation into norm+rope, 2 = output rotation into the gate; 0 = off
    static const int m = [] { const char * v = getenv("DAILY4B_HD_FOLD"); return v ? atoi(v) : 3; }();
    return m;
}
static void hd_dbg(const int k, const char * what, const ggml_tensor * t) {
    static const bool dbg = getenv("DAILY4B_HD_FOLD_DEBUG") != nullptr;
    static int n[2] = { 0, 0 };
    if (dbg && n[k]++ < 3) {
        fprintf(stderr, "hd_fold: %s, %s rows of %lld x %lld\n", what, t->name, (long long) t->src[1]->ne[0], (long long) ggml_nrows(t->src[1]));
        fflush(stderr);
    }
}

static int sf_mask() {
    static const int m = [] { const char * e = getenv("DAILY4B_SMALL_FUSE"); return e ? atoi(e) : 63; }();
    return m;
}
static long long sf_counts[6][2];
static void sf_print_counts() {
    static const char * names[6] = { "residual add", "gated norm", "conv+l2", "norm+rope", "attn gate", "kv writes" };
    fprintf(stderr, "small_fuse (graph builds, one token / several):");
    for (int k = 0; k < 6; ++k) fprintf(stderr, "  %s %lld/%lld", names[k], sf_counts[k][0], sf_counts[k][1]);
    fprintf(stderr, "\n");
}
static void sf_count(int k, bool multi) {
    static const bool dbg = [] { const bool on = getenv("DAILY4B_SMALL_FUSE_DEBUG") != nullptr; if (on) atexit(sf_print_counts); return on; }();
    if (dbg) sf_counts[k][multi ? 1 : 0]++;
}

static const ggml_tensor * sf_base(const ggml_tensor * t) {
    while (t && t->view_src) t = t->view_src;
    return t;
}
// next node that launches work (views, empty ops and nodes not computed are stepped over); -1 = none
static int sf_next(const ggml_cgraph * g, int j) {
    for (++j; j < g->n_nodes; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        return j;
    }
    return -1;
}
// node idx is consumed only by nodes a..b (its graph use count equals the uses found there) and is not a graph output
static bool sf_used_only_in(const ggml_cgraph * g, int idx, int a, int b) {
    const ggml_tensor * t = g->nodes[idx];
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    int inside = 0;
    for (int q = a; q <= b && q < g->n_nodes; ++q)
        for (int s = 0; s < GGML_MAX_SRC; ++s)
            if (g->nodes[q]->src[s] == t) inside++;
    return inside > 0 && inside == ggml_node_get_use_count(g, idx);
}
// every view node in (i, last) built on `base` is consumed only up to `last`
static bool sf_views_inside(const ggml_cgraph * g, const ggml_tensor * base, int i, int last) {
    for (int q = i + 1; q < last; ++q) {
        const ggml_tensor * n = g->nodes[q];
        if (n->view_src && sf_base(n) == base && !sf_used_only_in(g, q, q + 1, last)) return false;
    }
    return true;
}
static bool sf_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * as = (const char *) a->data, * bs = (const char *) b->data;
    return as < bs + ggml_nbytes(b) && bs < as + ggml_nbytes(a);
}
// out may share memory with an input only as the same contiguous block (each thread reads, then writes, its own elements)
static bool sf_out_ok(const ggml_tensor * out, const ggml_tensor * in, bool same_ok) {
    if (!sf_overlap(out, in)) return true;
    return same_ok && out->data == in->data && ggml_is_contiguous(out) && ggml_is_contiguous(in) && ggml_nbytes(out) == ggml_nbytes(in);
}

// M1: MUL_MAT -> [reshape/view of it] -> ADD(mm, residual)
static int sf_try_mm_residual(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * mm = g->nodes[i];
    const ggml_tensor * w = mm->src[0], * y = mm->src[1];
    if (!ggml_is_quantized(w->type) || y->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) return 0;
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(y) || !ggml_is_contiguous(mm) || w->ne[2] != 1 || w->ne[3] != 1
            || y->ne[2] != 1 || y->ne[3] != 1 || w->ne[0] % QK_K != 0) return 0;
    const int64_t nt = y->ne[1];
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    const bool dq_default = GGML_CUDA_CC_IS_RDNA3_5(cc);
    // the kernel the separate MUL_MAT would use: one token -> mul_mat_vec_dq (rows per block 1); 3..16 tokens -> dq_wmma
    const bool one = nt == 1 && ggml_cuda_dq_mmv_enabled(dq_default) && ggml_cuda_dq_gdn_rows_ok()
            && (w->type == GGML_TYPE_Q4_K || (w->type == GGML_TYPE_Q6_K && ggml_cuda_dq_q6k_enabled(dq_default)));
    const bool multi = nt > 1 && nt <= 16 && GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_dq_wmma_min() > 0 && nt >= ggml_cuda_dq_wmma_min()
            && (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q2_0 || w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_IQ4_XS)
            && (uintptr_t) y->data % 16 == 0 && (uintptr_t) w->data % 16 == 0;
    if (!one && !multi) return 0;
    const int j = sf_next(g, i);
    if (j < 0) return 0;
    if (one && j == i + 1) return 0;   // MUL_MAT + ADD side by side at one token: the stock fusion (mmvq) takes it - keep its numbers
    ggml_tensor * add = g->nodes[j];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)) return 0;
    const int k = sf_base(add->src[0]) == mm ? 0 : (sf_base(add->src[1]) == mm ? 1 : -1);
    if (k < 0 || sf_base(add->src[1 - k]) == mm) return 0;
    const ggml_tensor * mv = add->src[k], * res = add->src[1 - k];
    if (mv->data != mm->data || !ggml_is_contiguous(mv) || ggml_nelements(mv) != ggml_nelements(mm)) return 0;
    if (res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || !ggml_are_same_shape(res, mv) || !ggml_are_same_shape(add, mv)) return 0;
    if (!sf_used_only_in(g, i, i + 1, j) || !sf_views_inside(g, mm, i, j)) return 0;
    if (!sf_out_ok(add, res, true)) return 0;
    if (one && sf_overlap(add, y)) return 0;   // the one-token kernel reads y while writing (the matrix-unit kernel converts y first)
    if (one) ggml_cuda_sf_mmv_bias(*ctx, w, y, res, add);
    else     ggml_cuda_mul_mat_dq_wmma_bias(*ctx, w, y, res, add);
    sf_count(0, multi);
    return j - i + 1;
}

// M2: RMS_NORM(x) -> MUL(w) -> MUL_MAT z (independent) -> [reshape] -> SILU(z) -> MUL(normed, silu)
static int sf_try_gated_norm(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * nrm = g->nodes[i];
    const ggml_tensor * x = nrm->src[0];
    if (nrm->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || nrm->ne[0] >= 1024 || !ggml_is_contiguous(nrm)) return 0;
    const int j1 = sf_next(g, i);
    if (j1 < 0) return 0;
    ggml_tensor * mul = g->nodes[j1];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, nrm) || !ggml_is_contiguous(mul)) return 0;
    const ggml_tensor * wt = mul->src[0] == nrm ? mul->src[1] : (mul->src[1] == nrm ? mul->src[0] : nullptr);
    if (!wt || wt == nrm || wt->type != GGML_TYPE_F32 || !ggml_is_contiguous(wt) || ggml_nelements(wt) != nrm->ne[0]) return 0;
    const int j2 = sf_next(g, j1);
    if (j2 < 0) return 0;
    ggml_tensor * zmm = g->nodes[j2];
    if (zmm->op != GGML_OP_MUL_MAT || zmm->type != GGML_TYPE_F32 || !ggml_is_contiguous(zmm)) return 0;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * b = sf_base(zmm->src[s]);
        if (b && (b == nrm || b == mul)) return 0;   // z must not need the norm (it runs first)
    }
    const int j3 = sf_next(g, j2);
    if (j3 < 0) return 0;
    ggml_tensor * sl = g->nodes[j3];
    if (sl->op != GGML_OP_UNARY || ggml_get_unary_op(sl) != GGML_UNARY_OP_SILU || sl->type != GGML_TYPE_F32 || !ggml_is_contiguous(sl)
            || !ggml_are_same_shape(sl, mul)) return 0;
    const ggml_tensor * zv = sl->src[0];
    if (sf_base(zv) != zmm || zv->data != zmm->data || !ggml_is_contiguous(zv) || ggml_nelements(zv) != ggml_nelements(zmm)) return 0;
    const int j4 = sf_next(g, j3);
    if (j4 < 0) return 0;
    ggml_tensor * out = g->nodes[j4];
    if (out->op != GGML_OP_MUL || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || !ggml_are_same_shape(out, mul)) return 0;
    if (!((out->src[0] == mul && out->src[1] == sl) || (out->src[0] == sl && out->src[1] == mul))) return 0;
    if (!sf_used_only_in(g, i, i + 1, j4) || !sf_used_only_in(g, j1, j1 + 1, j4) || !sf_used_only_in(g, j2, j2 + 1, j4)
            || !sf_used_only_in(g, j3, j3 + 1, j4) || !sf_views_inside(g, zmm, j2, j4)) return 0;
    if (!sf_out_ok(out, x, ggml_is_contiguous(x)) || !sf_out_ok(out, zmm, true) || !sf_out_ok(out, wt, false)) return 0;
    // z's matrix runs before the norm reads x: its output may sit in memory the allocator freed after the norm (x's block) - then no
    if (sf_overlap(zmm, x) || sf_overlap(zmm, wt)) return 0;
    if (!ggml_cuda_compute_forward(*ctx, zmm)) return 0;
    float eps;
    memcpy(&eps, nrm->op_params, sizeof(float));
    ggml_cuda_sf_rms_norm_gate(*ctx, x, wt, zmm, out, eps);
    sf_count(1, nrm->ne[2] > 1);
    return j4 - i + 1;
}

// M4: RMS_NORM(x) -> MUL(w) -> ROPE (multi-section, not vision, no offset)
static int sf_try_norm_rope(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * nrm = g->nodes[i];
    const ggml_tensor * x = nrm->src[0];
    if (nrm->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || nrm->ne[0] >= 1024 || nrm->ne[0] % 2 != 0) return 0;
    const int j1 = sf_next(g, i);
    if (j1 < 0) return 0;
    ggml_tensor * mul = g->nodes[j1];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, nrm)) return 0;
    const ggml_tensor * wt = mul->src[0] == nrm ? mul->src[1] : (mul->src[1] == nrm ? mul->src[0] : nullptr);
    if (!wt || wt == nrm || wt->type != GGML_TYPE_F32 || !ggml_is_contiguous(wt) || ggml_nelements(wt) != nrm->ne[0]) return 0;
    const int j2 = sf_next(g, j1);
    if (j2 < 0) return 0;
    ggml_tensor * rope = g->nodes[j2];
    if (rope->op != GGML_OP_ROPE || rope->src[0] != mul || rope->type != GGML_TYPE_F32 || !ggml_are_same_shape(rope, mul)
            || rope->nb[0] != sizeof(float) || !rope->src[1] || rope->src[1]->type != GGML_TYPE_I32) return 0;
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (!(mode & GGML_ROPE_TYPE_MROPE) || mode == GGML_ROPE_TYPE_VISION || n_offs != 0 || n_dims % 2 != 0 || n_dims > nrm->ne[0]) return 0;
    if (rope->src[2] && (rope->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope->src[2]))) return 0;
    if (!sf_used_only_in(g, i, i + 1, j2) || !sf_used_only_in(g, j1, j1 + 1, j2)) return 0;
    if (!sf_out_ok(rope, x, false) || !sf_out_ok(rope, wt, false) || !sf_out_ok(rope, rope->src[1], false)) return 0;
    float eps;
    memcpy(&eps, nrm->op_params, sizeof(float));
    // daily4b hd_fold: the Hadamard rotation right after (fwht.cu; q / k for the 8-bit cache) done in the same launch
    if (hd_mask() & 1) {
        const int j3 = sf_next(g, j2);
        ggml_tensor * mm = j3 >= 0 ? g->nodes[j3] : nullptr;
        const ggml_tensor * b = mm && mm->op == GGML_OP_MUL_MAT ? mm->src[1] : nullptr;
        if (b && ggml_cuda_op_mul_mat_use_fwht(mm) && b->type == GGML_TYPE_F32 && (b == rope || b->view_src == rope) &&
                b->data == rope->data && b->ne[0] == rope->ne[0] && (rope->ne[0] == 128 || rope->ne[0] == 256) && ggml_is_contiguous(rope) &&
                ggml_nelements(b) == ggml_nelements(rope) && mm->type == GGML_TYPE_F32 && mm->data != nullptr &&
                sf_used_only_in(g, j2, j2 + 1, j3) && sf_views_inside(g, rope, j2, j3) &&
                sf_out_ok(mm, x, false) && sf_out_ok(mm, wt, false) && sf_out_ok(mm, rope->src[1], false) &&
                (rope->src[2] == nullptr || sf_out_ok(mm, rope->src[2], false))) {
            ggml_cuda_sf_rms_norm_mul_rope_multi_hd(*ctx, x, wt, rope, eps, mm);
            sf_count(3, nrm->ne[2] > 1);
            hd_dbg(0, "q/k rotation folded into norm+rope", mm);
            return j3 - i + 1;
        }
    }
    ggml_cuda_sf_rms_norm_mul_rope_multi(*ctx, x, wt, rope, eps);
    sf_count(3, nrm->ne[2] > 1);
    return j2 - i + 1;
}

// M3, one token: CONCAT(state, x) -> CPY(last 3 columns -> state) -> SSM_CONV -> SILU -> RMS_NORM(q/k heads view) -> SCALE
static int sf_try_conv_l2_one(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * cat = g->nodes[i];
    if (cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0) return 0;
    const ggml_tensor * st = cat->src[0], * xn = cat->src[1];
    if (st->type != GGML_TYPE_F32 || xn->type != GGML_TYPE_F32 || st->ne[0] != 3 || xn->ne[0] != 1 || st->ne[1] != xn->ne[1]
            || st->ne[2] != 1 || xn->ne[2] != 1 || cat->ne[2] != 1 || st->nb[0] != 4 || st->nb[1] != 12 || cat->nb[1] != 4 * sizeof(float)) return 0;
    const int64_t nch = st->ne[1];
    if (nch % 128 != 0) return 0;
    static const ggml_op want[5] = { GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_RMS_NORM, GGML_OP_SCALE };
    int idx[6] = { i, -1, -1, -1, -1, -1 };
    for (int k = 1; k < 6; ++k) {
        idx[k] = sf_next(g, idx[k - 1]);
        if (idx[k] < 0 || g->nodes[idx[k]]->op != want[k - 1]) return 0;
    }
    ggml_tensor * cpy = g->nodes[idx[1]], * conv = g->nodes[idx[2]], * silu = g->nodes[idx[3]], * rms = g->nodes[idx[4]], * scl = g->nodes[idx[5]];
    const ggml_tensor * last = cpy->src[0], * dst_st = cpy->src[1];
    if (last->view_src != cat || last->type != GGML_TYPE_F32 || last->ne[0] != 3 || last->ne[1] != nch || last->view_offs != sizeof(float)
            || last->nb[1] != cat->nb[1] || dst_st->type != GGML_TYPE_F32 || ggml_nelements(dst_st) != 3 * nch || !ggml_is_contiguous(dst_st)) return 0;
    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != cat || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != nch || !ggml_is_contiguous(w)
            || conv->ne[0] != nch || conv->ne[1] != 1 || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv
            || !ggml_is_contiguous(silu) || silu->type != GGML_TYPE_F32) return 0;
    const ggml_tensor * v = rms->src[0];
    const int nh = (int) v->ne[1];
    if (rms->type != GGML_TYPE_F32 || v->view_src != silu || v->view_offs != 0 || v->type != GGML_TYPE_F32 || v->ne[0] != 128
            || v->nb[0] != 4 || v->nb[1] != 128 * 4 || v->ne[2] != 1 || v->ne[3] != 1 || nh * 128 > nch || !ggml_is_contiguous(rms)) return 0;
    float eps, sc, sb;
    memcpy(&eps, rms->op_params, sizeof(float));
    memcpy(&sc, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&sb, (const float *) scl->op_params + 1, sizeof(float));
    if (scl->src[0] != rms || scl->type != GGML_TYPE_F32 || !ggml_is_contiguous(scl) || !ggml_are_same_shape(scl, rms) || sb != 0.0f) return 0;
    const int last_i = idx[5];
    // the concat (and its views), the raw conv output and the un-scaled norm are used only inside the run
    if (!sf_used_only_in(g, i, i + 1, last_i) || !sf_views_inside(g, cat, i, last_i) || !sf_used_only_in(g, idx[2], idx[2] + 1, last_i)
            || !sf_used_only_in(g, idx[4], idx[4] + 1, last_i)) return 0;
    // memory: each thread reads its channel's inputs and then writes the same channel's outputs
    if (!sf_out_ok(silu, st, false) || !sf_out_ok(silu, w, false) || sf_overlap(silu, cpy)
            || (sf_overlap(silu, xn) && !(silu->data == xn->data && xn->nb[1] == sizeof(float)))
            || (sf_overlap(cpy, st) && cpy->data != st->data) || sf_overlap(cpy, xn) || sf_overlap(cpy, w)
            || sf_overlap(scl, st) || sf_overlap(scl, xn) || sf_overlap(scl, w) || sf_overlap(scl, silu) || sf_overlap(scl, cpy)) return 0;
    ggml_cuda_sf_conv_step_l2(*ctx, st, xn, w, silu, cpy, scl, nh, eps, sc);
    sf_count(2, false);
    return last_i - i + 1;
}

// M3, 2..16 tokens: SSM_CONV -> SILU -> RMS_NORM(q/k heads view) -> SCALE
static int sf_try_conv_l2_multi(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * conv = g->nodes[i];
    const ggml_tensor * cx = conv->src[0], * w = conv->src[1];
    const int64_t nch = cx->ne[1], nt = conv->ne[1];
    if (conv->type != GGML_TYPE_F32 || cx->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != nch
            || w->nb[0] != 4 || cx->nb[0] != 4 || cx->nb[1] != cx->ne[0] * 4 || cx->ne[0] != nt + 3 || conv->ne[0] != nch
            || conv->ne[2] != 1 || cx->ne[2] != 1 || nt < 2 || nt > 16 || nch % 128 != 0) return 0;
    const int j1 = sf_next(g, i);
    if (j1 < 0) return 0;
    ggml_tensor * silu = g->nodes[j1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || silu->type != GGML_TYPE_F32
            || !ggml_is_contiguous(silu) || !ggml_are_same_shape(silu, conv)) return 0;
    const int j2 = sf_next(g, j1);
    if (j2 < 0) return 0;
    ggml_tensor * rms = g->nodes[j2];
    if (rms->op != GGML_OP_RMS_NORM) return 0;
    const ggml_tensor * v = rms->src[0];
    const int nh = (int) v->ne[1];
    if (rms->type != GGML_TYPE_F32 || v->view_src != silu || v->view_offs != 0 || v->type != GGML_TYPE_F32 || v->ne[0] != 128
            || v->nb[0] != 4 || v->nb[1] != 128 * 4 || v->ne[2] != nt || v->nb[2] != (size_t) nch * 4 || v->ne[3] != 1
            || nh * 128 > nch || !ggml_is_contiguous(rms)) return 0;
    const int j3 = sf_next(g, j2);
    if (j3 < 0) return 0;
    ggml_tensor * scl = g->nodes[j3];
    float eps, sc, sb;
    memcpy(&eps, rms->op_params, sizeof(float));
    memcpy(&sc, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&sb, (const float *) scl->op_params + 1, sizeof(float));
    if (scl->op != GGML_OP_SCALE || scl->src[0] != rms || scl->type != GGML_TYPE_F32 || !ggml_is_contiguous(scl)
            || !ggml_are_same_shape(scl, rms) || sb != 0.0f) return 0;
    if (!sf_used_only_in(g, i, i + 1, j3) || !sf_used_only_in(g, j2, j2 + 1, j3)) return 0;
    if (sf_overlap(silu, cx) || sf_overlap(silu, w) || sf_overlap(scl, cx) || sf_overlap(scl, w) || sf_overlap(scl, silu)) return 0;
    ggml_cuda_sf_conv_l2(*ctx, conv, silu, scl, nh, eps, sc);
    sf_count(2, true);
    return j3 - i + 1;
}

// M5: CONT(view g) -> SIGMOID -> MUL(o, sigmoid)
static int sf_try_gate(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * ct = g->nodes[i];
    const ggml_tensor * gv = ct->src[0];
    if (ct->type != GGML_TYPE_F32 || gv->type != GGML_TYPE_F32 || !ggml_is_contiguous(ct) || ggml_nelements(gv) != ggml_nelements(ct)) return 0;
    const int j1 = sf_next(g, i);
    if (j1 < 0) return 0;
    ggml_tensor * sg = g->nodes[j1];
    if (sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || sg->src[0] != ct || sg->type != GGML_TYPE_F32
            || !ggml_is_contiguous(sg) || !ggml_are_same_shape(sg, ct)) return 0;
    const int j2 = sf_next(g, j1);
    if (j2 < 0) return 0;
    ggml_tensor * out = g->nodes[j2];
    if (out->op != GGML_OP_MUL || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || !ggml_are_same_shape(out, sg)) return 0;
    const ggml_tensor * o = out->src[0] == sg ? out->src[1] : (out->src[1] == sg ? out->src[0] : nullptr);
    if (!o || o == sg || o->type != GGML_TYPE_F32 || !ggml_is_contiguous(o) || !ggml_are_same_shape(o, sg)) return 0;
    if (!sf_used_only_in(g, i, i + 1, j2) || !sf_used_only_in(g, j1, j1 + 1, j2)) return 0;
    if (!sf_out_ok(out, gv, false) || !sf_out_ok(out, o, true)) return 0;
    ggml_cuda_sf_cont_sigmoid_mul(*ctx, gv, o, out);
    sf_count(4, ct->ne[1] > 1);
    return j2 - i + 1;
}

// daily4b hd_fold: MUL_MAT (fwht: the attention output's rotation back) -> [reshape] -> M5's gate CONT -> SIGMOID -> MUL in one launch
static int sf_try_fwht_gate(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * mm = g->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || !ggml_cuda_op_mul_mat_use_fwht(mm)) return 0;
    const ggml_tensor * src = mm->src[1];
    if (src->type != GGML_TYPE_F32 || (src->ne[0] != 64 && src->ne[0] != 128) || src->data == nullptr || mm->data == nullptr) return 0;
    const int j0 = sf_next(g, i);
    if (j0 < 0) return 0;
    ggml_tensor * ct = g->nodes[j0];
    const ggml_tensor * gv = ct->src[0];
    if (ct->op != GGML_OP_CONT || !gv || ct->type != GGML_TYPE_F32 || gv->type != GGML_TYPE_F32 || !ggml_is_contiguous(ct) ||
        ggml_nelements(gv) != ggml_nelements(ct)) return 0;
    const int j1 = sf_next(g, j0);
    if (j1 < 0) return 0;
    ggml_tensor * sg = g->nodes[j1];
    if (sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || sg->src[0] != ct || sg->type != GGML_TYPE_F32
            || !ggml_is_contiguous(sg) || !ggml_are_same_shape(sg, ct)) return 0;
    const int j2 = sf_next(g, j1);
    if (j2 < 0) return 0;
    ggml_tensor * out = g->nodes[j2];
    if (out->op != GGML_OP_MUL || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || !ggml_are_same_shape(out, sg)) return 0;
    const ggml_tensor * o = out->src[0] == sg ? out->src[1] : (out->src[1] == sg ? out->src[0] : nullptr);
    if (!o || o == sg || o->type != GGML_TYPE_F32 || !ggml_is_contiguous(o) || !ggml_are_same_shape(o, sg)) return 0;
    if (!(o == mm || o->view_src == mm) || o->data != mm->data || ggml_nelements(o) != ggml_nelements(mm)) return 0;
    if (!sf_used_only_in(g, i, i + 1, j2) || !sf_views_inside(g, mm, i, j2)) return 0;
    if (!sf_used_only_in(g, j0, j0 + 1, j2) || !sf_used_only_in(g, j1, j1 + 1, j2)) return 0;
    if (!sf_out_ok(out, gv, false) || !sf_out_ok(out, src, true)) return 0;
    ggml_cuda_sf_fwht_sigmoid_mul(*ctx, src, gv, out);
    hd_dbg(1, "output rotation folded into the gate", mm);
    return j2 - i + 1;
}

// M6: SET_ROWS(K rows) -> [views] -> SET_ROWS(V rows), both q8_0 caches
static int sf_try_set_rows2(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * a = g->nodes[i];
    const bool q8 = ggml_cuda_sf_set_rows_ok(a);
    const bool fl = !q8 && (sm_mask() & 1) && ggml_cuda_sf_set_rows_fok(a);   // daily4b small_more M7: float caches too
    if (!q8 && !fl) return 0;
    const int j = sf_next(g, i);
    if (j < 0) return 0;
    ggml_tensor * b = g->nodes[j];
    if (b->op != GGML_OP_SET_ROWS || (q8 ? !ggml_cuda_sf_set_rows_ok(b) : !(ggml_cuda_sf_set_rows_fok(b) && b->type == a->type))) return 0;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (b->src[s] && (b->src[s] == a || sf_base(b->src[s]) == a || (b->src[s] != a->src[s] && b->src[s]->data && sf_overlap(b->src[s], a)))) return 0;
    }
    if (sf_overlap(a, b) || sf_overlap(a, a->src[0]) || sf_overlap(b, b->src[0]) || sf_overlap(a, b->src[0]) || sf_overlap(b, a->src[0])) return 0;
    if (q8) {
        ggml_cuda_sf_set_rows_q8_0_pair(*ctx, a, b);
    } else {
        ggml_cuda_sf_set_rows_fpair(*ctx, a, b);   // daily4b small_more M7
    }
    sf_count(5, a->src[0]->ne[1] > 1 || a->src[0]->ne[2] > 1);
    return j - i + 1;
}

// ---- daily4b cpy_batch (2026-10-14): consecutive same-shape f32 -> f32 copies in one launch (see patch_cpy_batch.py) ----
#define CB_MAX 16
struct cb_items {
    const char * src[CB_MAX];
    float *      dst[CB_MAX];
};
static __global__ void cb_copy_f32(const cb_items it, const int64_t ne0, const int64_t ne1, const int64_t ne2,
                                   const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3, const int64_t n) {
    const char * src = it.src[blockIdx.y];
    float *      dst = it.dst[blockIdx.y];
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < n; q += (int64_t) gridDim.x * blockDim.x) {
        const int64_t i0 = q % ne0;
        int64_t       r  = q / ne0;
        const int64_t i1 = r % ne1;
        r /= ne1;
        const int64_t i2 = r % ne2;
        const int64_t i3 = r / ne2;
        dst[q] = *(const float *) (src + i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3);
    }
}
static bool cb_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_CPY_BATCH"); return !(v && atoi(v) == 0); }();
    return on;
}
static long long cb_runs = 0, cb_copies = 0;
static void cb_print() { fprintf(stderr, "cpy_batch: %lld runs merged, %lld copies\n", cb_runs, cb_copies); }
static bool cb_one_ok(const ggml_tensor * c) {
    const ggml_tensor * s = c->src[0];
    return c->op == GGML_OP_CPY && s != nullptr && s->type == GGML_TYPE_F32 && c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) &&
           ggml_nelements(c) == ggml_nelements(s) && s->data != nullptr && c->data != nullptr &&
           (c->src[1] == nullptr || c->src[1]->data == c->data);   // v2: ggml_cpy keeps its destination as src[1] (same memory)
}
static int sf_try_cpy_batch(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * a = g->nodes[i];
    if (!cb_one_ok(a)) return 0;
    const ggml_tensor * sa = a->src[0];
    int idx[CB_MAX];
    int n = 0, last = i;
    idx[n++] = i;
    for (int j = sf_next(g, i); j >= 0 && n < CB_MAX; j = sf_next(g, j)) {
        const ggml_tensor * c = g->nodes[j];
        const ggml_tensor * s = c ? c->src[0] : nullptr;
        if (!c || !cb_one_ok(c) || ggml_nelements(c) != ggml_nelements(a)) break;
        bool same = true;
        for (int d = 0; d < 4; ++d) same = same && s->ne[d] == sa->ne[d] && s->nb[d] == sa->nb[d];
        if (!same) break;
        // independent of the copies before it: no destination so far overlaps its source or its destination, and vice versa
        bool indep = true;
        for (int k = 0; k < n && indep; ++k) {
            const ggml_tensor * ck = g->nodes[idx[k]];
            indep = !sf_overlap(ck, s) && !sf_overlap(ck, c) && !sf_overlap(c, ck->src[0]);
        }
        if (!indep) break;
        idx[n++] = j;
        last = j;
    }
    if (n < 2) return 0;
    for (int k = 0; k < n; ++k) {   // nothing reads a copy's source in place: the destination may not overlap its own source
        if (sf_overlap(g->nodes[idx[k]], g->nodes[idx[k]]->src[0])) return 0;
    }
    cb_items it = {};
    for (int k = 0; k < n; ++k) {
        it.src[k] = (const char *) g->nodes[idx[k]]->src[0]->data;
        it.dst[k] = (float *) g->nodes[idx[k]]->data;
    }
    const int64_t ne = ggml_nelements(a);
    const dim3 grid((unsigned) std::min<int64_t>((ne + 255) / 256, 128), n);
    cb_copy_f32<<<grid, 256, 0, ctx->stream()>>>(it, sa->ne[0], sa->ne[1], sa->ne[2], sa->nb[0], sa->nb[1], sa->nb[2], sa->nb[3], ne);
    CUDA_CHECK(cudaGetLastError());
    static const bool dbg = [] { const bool on = getenv("DAILY4B_CPY_BATCH_DEBUG") != nullptr; if (on) atexit(cb_print); return on; }();
    if (dbg) {
        cb_runs++; cb_copies += n;
        if (cb_runs <= 3) { fprintf(stderr, "cpy_batch: merged %d copies of %lld floats\n", n, (long long) ne); fflush(stderr); }
    }
    return last - i + 1;
}

// ---- daily4b small_more M8 (2026-10-14): CONCAT(a, b, dim 0) + the copies of windows of it that follow, in one launch ----
struct sm_cc_copy {
    float * dst;
    int64_t off;            // the copy's source: byte offset into the concat result
    int64_t ne[4];
    int64_t nb[4];
};
struct sm_cc_args {
    const char * a; const char * b; float * c;
    int64_t a_ne0;
    int64_t c_ne[4];
    int64_t a_nb[4], b_nb[4];
    int     n_copy;
    sm_cc_copy cp[CB_MAX];
};
static __device__ __forceinline__ float sm_cc_value(const sm_cc_args & p, const int64_t j0, const int64_t j1, const int64_t j2, const int64_t j3) {
    return j0 < p.a_ne0
        ? *(const float *) (p.a + j0 * p.a_nb[0] + j1 * p.a_nb[1] + j2 * p.a_nb[2] + j3 * p.a_nb[3])
        : *(const float *) (p.b + (j0 - p.a_ne0) * p.b_nb[0] + j1 * p.b_nb[1] + j2 * p.b_nb[2] + j3 * p.b_nb[3]);
}
static __global__ void sm_concat_copies(const sm_cc_args p) {
    const int part = blockIdx.y;   // 0 = the concat itself, k + 1 = copy k
    const int64_t nc = p.c_ne[0] * p.c_ne[1] * p.c_ne[2] * p.c_ne[3];
    if (part == 0) {
        for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < nc; q += (int64_t) gridDim.x * blockDim.x) {
            int64_t r = q;
            const int64_t j0 = r % p.c_ne[0]; r /= p.c_ne[0];
            const int64_t j1 = r % p.c_ne[1]; r /= p.c_ne[1];
            const int64_t j2 = r % p.c_ne[2];
            const int64_t j3 = r / p.c_ne[2];
            p.c[q] = sm_cc_value(p, j0, j1, j2, j3);
        }
        return;
    }
    const sm_cc_copy & cp = p.cp[part - 1];
    const int64_t n = cp.ne[0] * cp.ne[1] * cp.ne[2] * cp.ne[3];
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < n; q += (int64_t) gridDim.x * blockDim.x) {
        int64_t r = q;
        const int64_t i0 = r % cp.ne[0]; r /= cp.ne[0];
        const int64_t i1 = r % cp.ne[1]; r /= cp.ne[1];
        const int64_t i2 = r % cp.ne[2];
        const int64_t i3 = r / cp.ne[2];
        int64_t e = (cp.off + i0 * cp.nb[0] + i1 * cp.nb[1] + i2 * cp.nb[2] + i3 * cp.nb[3]) / (int64_t) sizeof(float);
        const int64_t j0 = e % p.c_ne[0]; e /= p.c_ne[0];
        const int64_t j1 = e % p.c_ne[1]; e /= p.c_ne[1];
        const int64_t j2 = e % p.c_ne[2];
        const int64_t j3 = e / p.c_ne[2];
        cp.dst[q] = sm_cc_value(p, j0, j1, j2, j3);
    }
}
static int sf_try_concat_copies(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * c = g->nodes[i];
    const ggml_tensor * a = c->src[0], * b = c->src[1];
    if (c->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c, 0) != 0 || !a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) || b->ne[0] < 2 || a->data == nullptr || b->data == nullptr) return 0;
    for (int d = 1; d < 4; ++d) if (a->ne[d] != c->ne[d] || b->ne[d] != c->ne[d]) return 0;
    if (a->ne[0] + b->ne[0] != c->ne[0] || sf_overlap(c, a) || sf_overlap(c, b)) return 0;
    sm_cc_args p = {};
    int last = i;
    for (int j = sf_next(g, i); j >= 0 && p.n_copy < CB_MAX; j = sf_next(g, j)) {
        const ggml_tensor * x = g->nodes[j];
        if (!cb_one_ok(x) || sf_base(x->src[0]) != c || x->src[0]->data == nullptr) break;
        if (sf_overlap(x, a) || sf_overlap(x, b) || sf_overlap(x, c)) break;
        bool indep = true;
        for (int k = 0; k < p.n_copy && indep; ++k) {
            const char * d0 = (const char *) p.cp[k].dst;
            const int64_t dn = p.cp[k].ne[0] * p.cp[k].ne[1] * p.cp[k].ne[2] * p.cp[k].ne[3] * (int64_t) sizeof(float);
            indep = !((const char *) x->data < d0 + dn && d0 < (const char *) x->data + ggml_nbytes(x));
        }
        if (!indep) break;
        sm_cc_copy & cp = p.cp[p.n_copy++];
        cp.dst = (float *) x->data;
        cp.off = (int64_t) ((const char *) x->src[0]->data - (const char *) c->data);
        for (int d = 0; d < 4; ++d) { cp.ne[d] = x->src[0]->ne[d]; cp.nb[d] = (int64_t) x->src[0]->nb[d]; }
        last = j;
    }
    if (p.n_copy < 1) return 0;
    p.a = (const char *) a->data; p.b = (const char *) b->data; p.c = (float *) c->data; p.a_ne0 = a->ne[0];
    for (int d = 0; d < 4; ++d) { p.c_ne[d] = c->ne[d]; p.a_nb[d] = (int64_t) a->nb[d]; p.b_nb[d] = (int64_t) b->nb[d]; }
    int64_t nmax = ggml_nelements(c);
    for (int k = 0; k < p.n_copy; ++k) nmax = std::max<int64_t>(nmax, p.cp[k].ne[0] * p.cp[k].ne[1] * p.cp[k].ne[2] * p.cp[k].ne[3]);
    const dim3 grid((unsigned) std::min<int64_t>((nmax + 255) / 256, 128), p.n_copy + 1);
    sm_concat_copies<<<grid, 256, 0, ctx->stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
    return last - i + 1;
}

// ---- daily4b norm_prep (2026-10-14): RMS_NORM -> MUL(weight) feeding matrix-unit matrices, with their f16 conversion ----
bool ggml_cuda_sf_rms_norm_mul_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul_node, const ggml_tensor * w, void * prep);
static bool np_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_NORM_PREP"); return v && atoi(v) == 1; }();   // v2: off by default (no gain)
    return on;
}
static int sf_try_norm_prep(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    ggml_tensor * rn = g->nodes[i];
    const ggml_tensor * x = rn->src[0];
    if (rn->op != GGML_OP_RMS_NORM || rn->type != GGML_TYPE_F32 || !x || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        x->ne[2] != 1 || x->ne[3] != 1 || x->data == nullptr) return 0;
    const int64_t K = x->ne[0], n = x->ne[1];
    const int nmin = ggml_cuda_dq_wmma_min();
    if (nmin <= 0 || n < nmin || n > 16 || K < 1024 || K % 256 != 0) return 0;
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc)) return 0;
    const int j = sf_next(g, i);
    if (j < 0) return 0;
    ggml_tensor * mu = g->nodes[j];
    if (mu->op != GGML_OP_MUL || !(mu->src[0] == rn || mu->src[1] == rn)) return 0;
    const ggml_tensor * w = mu->src[0] == rn ? mu->src[1] : mu->src[0];
    if (!w || w->type != GGML_TYPE_F32 || mu->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != K || w->ne[0] != K ||
        !ggml_is_contiguous(mu) || mu->ne[0] != K || mu->ne[1] != n || mu->ne[2] != 1 || mu->ne[3] != 1 || mu->data == nullptr ||
        (uintptr_t) mu->data % 16 != 0) return 0;
    if (!sf_used_only_in(g, i, j, j)) return 0;
    if (sf_overlap(mu, x) || sf_overlap(mu, w)) return 0;
    // at least one consumer is a matrix-unit matrix reading mu (else the stock fused norm is as good)
    bool any = false;
    for (int q = j + 1; q < g->n_nodes && !any; ++q) {
        const ggml_tensor * c = g->nodes[q];
        any = c->op == GGML_OP_MUL_MAT && c->src[1] == mu && c->src[0] &&
              (c->src[0]->type == GGML_TYPE_Q4_K || c->src[0]->type == GGML_TYPE_Q6_K || c->src[0]->type == GGML_TYPE_Q8_0);
    }
    if (!any) return 0;
    void * buf = ggml_cuda_dqw_share_claim(*ctx, mu, (int) K, (int) n, mu->nb[1] / (int64_t) sizeof(float));
    if (buf == nullptr) return 0;
    if (!ggml_cuda_sf_rms_norm_mul_prep(*ctx, rn, mu, w, buf)) {
        ggml_cuda_dqw_new_graph();   // the claim is void: forget the buffer's owner
        return 0;
    }
    static const bool dbg = getenv("DAILY4B_NORM_PREP_DEBUG") != nullptr;
    static int n_dbg = 0;
    if (dbg && n_dbg++ < 3) { fprintf(stderr, "norm_prep: K %lld, %lld tokens\n", (long long) K, (long long) n); fflush(stderr); }
    return j - i + 1;
}

// returns the number of graph nodes covered (0 = no match)
// codex_takein_batch: six independent helper layers
namespace {
struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}


struct ca_ti_norm_ptrs {
    const float * x[6];
    const float * w[6];
    float * dst[6];
};
template <int block_size, bool has_ff, int hd_n>
static __global__ void ca_ti_norm_kernel(const ca_ti_norm_ptrs batch, const float * x, float * dst, const int ncols,
        const int64_t s01, const int64_t s02, const int64_t s03, const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps, const float * __restrict__ mul, const int n_dims, const int32_t * __restrict__ pos, const int ne02,
        const float freq_scale, const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
        const float theta_scale, const float * __restrict__ freq_factors, const mrope_sections sections, const bool is_imrope,
        float * __restrict__ hd, const float hd_scale) {
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = 0; // original sample; grid.z now selects the independent layer
    const int tid     = threadIdx.x;

    x = batch.x[blockIdx.z];
    dst = batch.dst[blockIdx.z];
    mul = batch.w[blockIdx.z];
    x += sample*s03 + channel*s02 + row*s01;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    dst += sample*s3 + channel*s2 + row*s1;
    const int i2 = channel;
    float * o = hd_n > 0 ? s_sum + 32 : dst;   // daily4b hd_fold: the roped row goes to shared memory for the rotation

    for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
        if (i0 >= n_dims) {
            o[i0 + 0] = scale * x[i0 + 0] * mul[i0 + 0];
            o[i0 + 1] = scale * x[i0 + 1] * mul[i0 + 1];
            continue;
        }
        const int ix0 = i0/2;
        const int ix1 = i0/2 + n_dims/2;
        const float x0 = scale * x[ix0] * mul[ix0];
        const float x1 = scale * x[ix1] * mul[ix1];

        const int iw = i0;

        const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
        const int sec_w = sections.v[1] + sections.v[0];
        const int sector = (iw / 2) % sect_dims;

        float theta_base = 0.0;
        if (is_imrope) {
            if (sector % 3 == 1 && sector < 3 * sections.v[1]) {         // h
                theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, iw / 2.0f);
            } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {  // w
                theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, iw / 2.0f);
            } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {  // t
                theta_base = pos[i2] * powf(theta_scale, iw / 2.0f);
            } else {
                theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, iw / 2.0f);
            }
        } else {
            if (sector < sections.v[0]) {
                theta_base = pos[i2] * powf(theta_scale, iw / 2.0f);
            } else if (sector >= sections.v[0] && sector < sec_w) {
                theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, iw / 2.0f);
            } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
                theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, iw / 2.0f);
            } else if (sector >= sec_w + sections.v[2]) {
                theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, iw / 2.0f);
            }
        }

        const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

        float cos_theta;
        float sin_theta;

        rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

        o[ix0] = x0*cos_theta - x1*sin_theta;
        o[ix1] = x0*sin_theta + x1*cos_theta;
    }

    if constexpr (hd_n > 0) {
        // daily4b hd_fold: the row's Hadamard rotation - fwht.cu fwht_cuda<hd_n, float>'s code verbatim, run by warp 0 on the roped
        // row in shared memory; written where the MUL_MAT (fwht) node puts it
        __syncthreads();
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        constexpr int N         = hd_n;
        if (tid < warp_size) {
            const float * src = o;
            hd += sample*s3 + channel*s2 + row*s1;

            static constexpr int el_w = N / warp_size;
            float     reg[el_w];
            const int lane = tid;

#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                reg[i] = src[i * warp_size + lane] * hd_scale;
            }

        #pragma unroll
            for (int h = 1; h < warp_size; h *= 2) {
        #pragma unroll
                for (int j = 0; j < el_w; j++) {
                    const float val  = reg[j];
                    const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, warp_size);

                    reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
                }
            }

        #pragma unroll
            for (int h = warp_size; h < N; h *= 2) {
                const int step = h / warp_size;
        #pragma unroll
                for (int j = 0; j < el_w; j += 2 * step) {
        #pragma unroll
                    for (int k = 0; k < step; k++) {
                        const float x = reg[j + k];
                        const float y = reg[j + k + step];

                        reg[j + k]        = x + y;
                        reg[j + k + step] = x - y;
                    }
                }
            }

#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                hd[i * warp_size + lane] = reg[i];
            }
        }
    }
}
static void ca_ti_norm_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, ggml_tensor * rope, const float eps, const ca_ti_norm_ptrs batch) {
    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    mrope_sections sections;
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int)*4);
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    const float * ff = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;
    const int32_t * pos = (const int32_t *) rope->src[1]->data;
    const size_t ts = sizeof(float);
    const dim3 blocks_num(x->ne[1], x->ne[2], 6);
    const int ne02 = rope->src[0]->ne[2];
    if (ff == nullptr) {
        ca_ti_norm_kernel<256, false, 0><<<blocks_num, 256, 32 * sizeof(float), ctx.stream()>>>(batch, (const float *) x->data, (float *) rope->data,
            x->ne[0], x->nb[1] / ts, x->nb[2] / ts, x->nb[3] / ts, rope->nb[1] / ts, rope->nb[2] / ts, rope->nb[3] / ts, eps,
            (const float *) w->data, n_dims, pos, ne02, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, ff, sections, is_imrope, nullptr, 0.0f);
    } else {
        ca_ti_norm_kernel<256, true, 0><<<blocks_num, 256, 32 * sizeof(float), ctx.stream()>>>(batch, (const float *) x->data, (float *) rope->data,
            x->ne[0], x->nb[1] / ts, x->nb[2] / ts, x->nb[3] / ts, rope->nb[1] / ts, rope->nb[2] / ts, rope->nb[3] / ts, eps,
            (const float *) w->data, n_dims, pos, ne02, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, ff, sections, is_imrope, nullptr, 0.0f);
    }
}
template <typename dst_t>
struct sf_set_rows_fargs {
    const float * src0; const int64_t * src1; dst_t * dst; int64_t ne_total;
    int64_t s01, s02, s03, s10, s11, s12, s1, s2, s3;
    uint3 ne00, ne01, ne02, ne11_fd, ne12_fd;
};

template <typename dst_t>
static __device__ __forceinline__ void sf_set_rows_fone(const sf_set_rows_fargs<dst_t> & a, const int64_t i) {
    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, a.ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, a.ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, a.ne11_fd);
    const int64_t i10 = i01;

    const int64_t dst_row = *(a.src1 + i10*a.s10 + i11*a.s11 + i12*a.s12);

    const float * src0_row    = a.src0 + i01*a.s01 + i02*a.s02 + i03*a.s03;
    dst_t       * dst_row_ptr = a.dst + dst_row*a.s1 + i02*a.s2 + i03*a.s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);
}

template <typename dst_t>
static __global__ void sf_set_rows_fpair(const sf_set_rows_fargs<dst_t> a, const sf_set_rows_fargs<dst_t> b) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i < a.ne_total) {
        sf_set_rows_fone(a, i);
    } else if (i - a.ne_total < b.ne_total) {
        sf_set_rows_fone(b, i - a.ne_total);
    }
}

template <typename dst_t>
static sf_set_rows_fargs<dst_t> sf_set_rows_fmake(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    sf_set_rows_fargs<dst_t> a;
    a.src0 = (const float *) src0->data; a.src1 = (const int64_t *) src1->data; a.dst = (dst_t *) dst->data;
    a.ne_total = src0->ne[0] * src0->ne[1] * src0->ne[2] * src0->ne[3];
    a.s01 = src0->nb[1] / sizeof(float); a.s02 = src0->nb[2] / sizeof(float); a.s03 = src0->nb[3] / sizeof(float);
    a.s10 = src1->nb[0] / sizeof(int64_t); a.s11 = src1->nb[1] / sizeof(int64_t); a.s12 = src1->nb[2] / sizeof(int64_t);
    a.s1 = dst->nb[1] / sizeof(dst_t); a.s2 = dst->nb[2] / sizeof(dst_t); a.s3 = dst->nb[3] / sizeof(dst_t);
    a.ne00 = init_fastdiv_values((uint32_t) src0->ne[0]); a.ne01 = init_fastdiv_values((uint32_t) src0->ne[1]);
    a.ne02 = init_fastdiv_values((uint32_t) src0->ne[2]);
    a.ne11_fd = init_fastdiv_values((uint32_t) src1->ne[1]); a.ne12_fd = init_fastdiv_values((uint32_t) src1->ne[2]);
    return a;
}
template <typename dst_t, bool compare>
static __device__ __forceinline__ void ca_ti_observe_one(const sf_set_rows_fargs<dst_t> & a, const int64_t i, dst_t * packed, unsigned long long * counts) {
    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, a.ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, a.ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, a.ne11_fd);
    const int64_t i10 = i01;

    const int64_t dst_row = *(a.src1 + i10*a.s10 + i11*a.s11 + i12*a.s12);

    const float * src0_row    = a.src0 + i01*a.s01 + i02*a.s02 + i03*a.s03;
    dst_t       * dst_row_ptr = a.dst + dst_row*a.s1 + i02*a.s2 + i03*a.s3;

    if constexpr (compare) {
        using bits_t = typename std::conditional<sizeof(dst_t) == 2, uint16_t, uint32_t>::type;
        if (*(const bits_t *) (dst_row_ptr + i00) != *(const bits_t *) (packed + i)) atomicAdd(counts + 1, 1ull);
    } else {
        packed[i] = dst_row_ptr[i00];
    }
}

template<typename T> struct ca_ti_row_pairs {
    sf_set_rows_fargs<T> a[6], b[6];
};
template<typename T>
static __global__ void ca_ti_rows_kernel(const ca_ti_row_pairs<T> batch) {
    const auto & a = batch.a[blockIdx.y];
    const auto & b = batch.b[blockIdx.y];
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i < a.ne_total) {
        sf_set_rows_fone(a, i);
    } else if (i - a.ne_total < b.ne_total) {
        sf_set_rows_fone(b, i - a.ne_total);
    }
}
template<typename T, bool compare>
static __global__ void ca_ti_snapshot(const ca_ti_row_pairs<T> batch, T * packed, unsigned long long * counts) {
    const int layer = blockIdx.y;
    const auto & a = batch.a[layer];
    const auto & b = batch.b[layer];
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    T * p = packed + layer * (a.ne_total + b.ne_total);
    if (i < a.ne_total) ca_ti_observe_one<T, compare>(a, i, p, counts);
    else if (i - a.ne_total < b.ne_total) ca_ti_observe_one<T, compare>(b, i - a.ne_total, p + a.ne_total, counts);
    if (compare && blockIdx.x == 0 && threadIdx.x == 0)
        atomicAdd(counts + 3, (unsigned long long) (a.ne_total + b.ne_total));
}
static __global__ void ca_ti_compare_norm(const uint32_t * reference, const uint32_t * candidate, const int64_t n,
                                        unsigned long long * counts) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && reference[i] != candidate[i]) atomicAdd(counts + 0, 1ull);
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(counts + 2, (unsigned long long) n);
}


struct ca_ti_layer {
    int begin, mul_index, rope_index, end;
    ggml_tensor * nrm;
    ggml_tensor * mul;
    ggml_tensor * rope;
    ggml_tensor * a;
    ggml_tensor * b;
    const ggml_tensor * x;
    const ggml_tensor * w;
    float eps;
};
static int ca_ti_mode() {
    static const int mode = [] {
        const char * e = getenv("DAILY4B_TAKEIN_BATCH");
        const int m = e ? atoi(e) : 0;
        return m == 1 || m == 2 ? m : 0;
    }();
    return mode;
}
static unsigned long long * ca_ti_counts[GGML_CUDA_MAX_DEVICES] = {};
static void ca_ti_report() {
    // Coherent counters are cumulative asynchronous observations, not a GPU completion fence.
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) if (ca_ti_counts[d]) {
        volatile unsigned long long * c = ca_ti_counts[d];
        GGML_LOG_WARN("daily4b takein_batch compare device=%d: norm=%llu/%llu cache=%llu/%llu elements bit-differ (cumulative, asynchronous)\n",
                      d, c[0], c[2], c[1], c[3]);
    }
}
static bool ca_ti_match(ggml_cgraph * g, const int i, ca_ti_layer & l) {
    if (i < 0 || g->nodes[i]->op != GGML_OP_RMS_NORM) return false;
    l.begin = i;
    l.nrm = g->nodes[i];
    l.x = l.nrm->src[0];
    if (!l.x || l.nrm->type != GGML_TYPE_F32 || l.x->type != GGML_TYPE_F32 || l.x->nb[0] != sizeof(float) ||
        l.nrm->ne[0] <= 0 || l.nrm->ne[0] >= 1024 || l.nrm->ne[0] % 2 != 0 || l.x->ne[3] != 1) return false;
    l.mul_index = sf_next(g, i);
    if (l.mul_index < 0) return false;
    l.mul = g->nodes[l.mul_index];
    if (l.mul->op != GGML_OP_MUL || l.mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(l.mul, l.nrm)) return false;
    l.w = l.mul->src[0] == l.nrm ? l.mul->src[1] : (l.mul->src[1] == l.nrm ? l.mul->src[0] : nullptr);
    if (!l.w || l.w == l.nrm || l.w->type != GGML_TYPE_F32 || !ggml_is_contiguous(l.w) || ggml_nelements(l.w) != l.nrm->ne[0]) return false;
    l.rope_index = sf_next(g, l.mul_index);
    if (l.rope_index < 0) return false;
    l.rope = g->nodes[l.rope_index];
    // DFlash injection callback, not attention query/key work from the guess graph.
    if (strncmp(l.rope->name, "Kcur_injected", 13) != 0 || l.rope->op != GGML_OP_ROPE || l.rope->src[0] != l.mul ||
        l.rope->type != GGML_TYPE_F32 || !ggml_is_contiguous(l.rope) || !ggml_are_same_shape(l.rope, l.mul) ||
        !l.rope->src[1] || l.rope->src[1]->type != GGML_TYPE_I32 || l.rope->ne[3] != 1) return false;
    const int * p = (const int *) l.rope->op_params;
    if (!(p[2] & GGML_ROPE_TYPE_MROPE) || p[2] == GGML_ROPE_TYPE_VISION || p[15] != 0 ||
        p[1] <= 0 || p[1] % 2 != 0 || p[1] > l.nrm->ne[0]) return false;
    if (l.rope->src[2] && (l.rope->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(l.rope->src[2]))) return false;
    const int ai = sf_next(g, l.rope_index);
    if (ai < 0 || g->nodes[ai]->op != GGML_OP_SET_ROWS) return false;
    l.a = g->nodes[ai];
    l.end = sf_next(g, ai);
    if (l.end < 0 || g->nodes[l.end]->op != GGML_OP_SET_ROWS) return false;
    l.b = g->nodes[l.end];
    if (!ggml_cuda_sf_set_rows_fok(l.a) || !ggml_cuda_sf_set_rows_fok(l.b) || l.a->type != l.b->type ||
        sf_base(l.a->src[0]) != l.rope || l.a->src[0]->data != l.rope->data || !ggml_is_contiguous(l.a->src[0]) ||
        ggml_nelements(l.a->src[0]) != ggml_nelements(l.rope)) return false;
    for (int n = i; n <= l.end; ++n) {
        const ggml_tensor * t = g->nodes[n];
        if (t != l.a && t != l.b && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
        if (!ggml_cuda_is_view_or_noop(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
    }
    if (!sf_used_only_in(g, i, i + 1, l.end) || !sf_used_only_in(g, l.mul_index, l.mul_index + 1, l.end) ||
        !sf_used_only_in(g, l.rope_index, l.rope_index + 1, l.end) || !sf_views_inside(g, l.rope, l.rope_index, l.end)) return false;
    // Retain the original norm/paired-write alias guards even though candidate norm uses scratch.
    if (sf_overlap(l.rope, l.x) || sf_overlap(l.rope, l.w) || sf_overlap(l.rope, l.rope->src[1]) ||
        (l.rope->src[2] && sf_overlap(l.rope, l.rope->src[2]))) return false;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (l.b->src[s] && (l.b->src[s] == l.a || sf_base(l.b->src[s]) == l.a ||
            (l.b->src[s] != l.a->src[s] && l.b->src[s]->data && sf_overlap(l.b->src[s], l.a)))) return false;
    }
    if (sf_overlap(l.a, l.b) || sf_overlap(l.a, l.a->src[0]) || sf_overlap(l.b, l.b->src[0]) ||
        sf_overlap(l.a, l.b->src[0]) || sf_overlap(l.b, l.a->src[0])) return false;
    memcpy(&l.eps, l.nrm->op_params, sizeof(float));
    return true;
}
static bool ca_ti_layout(const ggml_tensor * a, const ggml_tensor * b) {
    return a->type == b->type && memcmp(a->ne, b->ne, sizeof(a->ne)) == 0 && memcmp(a->nb, b->nb, sizeof(a->nb)) == 0;
}
static bool ca_ti_inputs_ready(const ggml_cgraph * g, const int first, const ca_ti_layer (&ls)[6]) {
    const ggml_tensor * common = nullptr;
    const ggml_tensor * producers[12] = {};
    int count = 0;
    for (const auto & l : ls) for (const ggml_tensor * input : { l.x, (const ggml_tensor *) l.b->src[0] }) {
        const ggml_tensor * p = sf_base(input);
        if (!p || p->op != GGML_OP_MUL_MAT || !p->src[1]) return false;
        if (!common) common = p->src[1];
        if (p->src[1] != common) return false;
        for (int k = 0; k < count; ++k) if (producers[k] == p) return false; // shared-KV unsupported
        bool found = false;
        for (int j = 0; j < first; ++j) if (g->nodes[j] == p) { found = true; break; }
        if (!found) return false; // requires the MM_FIRST lifetime/order, without assuming its env value
        producers[count++] = p;
    }
    return true;
}
static bool ca_ti_independent(const ca_ti_layer (&ls)[6]) {
    for (int k = 0; k < 6; ++k) {
        const auto & l = ls[k];
        for (const ggml_tensor * out : { l.a, l.b }) {
            if (!out->data) return false;
            for (int q = 0; q < 6; ++q) {
                const auto & r = ls[q];
                for (const ggml_tensor * in : { r.x, r.w, (const ggml_tensor *) r.rope->src[1],
                        (const ggml_tensor *) r.a->src[1], (const ggml_tensor *) r.b->src[0], (const ggml_tensor *) r.b->src[1] })
                    if (!in->data || sf_overlap(out, in)) return false;
                if (r.rope->src[2] && (!r.rope->src[2]->data || sf_overlap(out, r.rope->src[2]))) return false;
                // Reference norm writes must not destroy any cache rows before they are compared.
                if (sf_overlap(out, r.rope)) return false;
                if (q != k && (sf_overlap(out, r.a) || sf_overlap(out, r.b))) return false;
            }
        }
    }
    return true;
}
static bool ca_ti_reference_safe(const ca_ti_layer (&ls)[6]) {
    // The reference fusion writes only rope (not nrm or mul). Earlier-layer
    // inputs may legitimately be recycled after consumption, so check current
    // and future reads, not dead earlier inputs. Candidate writes use scratch.
    for (int k = 0; k < 6; ++k) {
        for (int q = k; q < 6; ++q) {
            const auto & r = ls[q];
            for (const ggml_tensor * in : { r.x, r.w, (const ggml_tensor *) r.rope->src[1],
                    (const ggml_tensor *) r.a->src[1], (const ggml_tensor *) r.b->src[0], (const ggml_tensor *) r.b->src[1] })
                if (sf_overlap(ls[k].rope, in)) return false;
            if (r.rope->src[2] && sf_overlap(ls[k].rope, r.rope->src[2])) return false;
        }
    }
    return true;
}
template<typename T>
static void ca_ti_execute(ggml_backend_cuda_context * ctx, ca_ti_layer (&ls)[6], const int mode) {
    const int64_t norm_n = ggml_nelements(ls[0].rope);
    ggml_cuda_pool_alloc<float> norm_scratch(ctx->pool(), 6 * norm_n);
    ca_ti_norm_ptrs np = {};
    ca_ti_row_pairs<T> candidate = {}, reference = {};
    for (int k = 0; k < 6; ++k) {
        np.x[k] = (const float *) ls[k].x->data;
        np.w[k] = (const float *) ls[k].w->data;
        np.dst[k] = norm_scratch.get() + k * norm_n;
        reference.a[k] = sf_set_rows_fmake<T>(ls[k].a);
        reference.b[k] = sf_set_rows_fmake<T>(ls[k].b);
        candidate.a[k] = reference.a[k];
        candidate.b[k] = reference.b[k];
        candidate.a[k].src0 = np.dst[k];
    }
    const int64_t row_n = candidate.a[0].ne_total + candidate.b[0].ne_total;
    const dim3 blocks((row_n + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE, 6, 1);
    ggml_cuda_pool_alloc<T> snapshot(ctx->pool());
    unsigned long long * counts = nullptr;
    if (mode == 2) {
        snapshot.alloc(6 * row_n);
        if (!ca_ti_counts[ctx->device]) {
#if defined(GGML_USE_HIP)
            CUDA_CHECK(hipHostMalloc((void **) &ca_ti_counts[ctx->device], 4 * sizeof(unsigned long long), hipHostMallocCoherent));
#else
            CUDA_CHECK(cudaMallocHost((void **) &ca_ti_counts[ctx->device], 4 * sizeof(unsigned long long)));
#endif
            for (int q = 0; q < 4; ++q) ((volatile unsigned long long *) ca_ti_counts[ctx->device])[q] = 0;
            static const bool registered = [] { atexit(ca_ti_report); std::thread([] { for (;;) { std::this_thread::sleep_for(std::chrono::seconds(2)); ca_ti_report(); } }).detach(); return true; }();   // daily4b audit2: printer
            GGML_UNUSED(registered);
        }
        counts = ca_ti_counts[ctx->device];
    }
    ca_ti_norm_launch(*ctx, ls[0].x, ls[0].w, ls[0].rope, ls[0].eps, np);
    CUDA_CHECK(cudaGetLastError());
    ca_ti_rows_kernel<T><<<blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, ctx->stream()>>>(candidate);
    CUDA_CHECK(cudaGetLastError());
    if (mode == 2) {
        ca_ti_snapshot<T, false><<<blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, ctx->stream()>>>(candidate, snapshot.get(), counts);
        CUDA_CHECK(cudaGetLastError());
        // Original fused kernels execute in their original per-layer order and are the final model inputs.
        for (int k = 0; k < 6; ++k) {
            auto & l = ls[k];
            ggml_cuda_sf_rms_norm_mul_rope_multi(*ctx, l.x, l.w, l.rope, l.eps);
            ca_ti_compare_norm<<<(norm_n + 255) / 256, 256, 0, ctx->stream()>>>(
                (const uint32_t *) l.rope->data, (const uint32_t *) np.dst[k], norm_n, counts);
            ggml_cuda_sf_set_rows_fpair(*ctx, l.a, l.b);
        }
        ca_ti_snapshot<T, true><<<blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, ctx->stream()>>>(reference, snapshot.get(), counts);
        CUDA_CHECK(cudaGetLastError());
    }
}
static int ggml_cuda_try_ca_takein(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    const int mode = ca_ti_mode();
    if (!mode || (sf_mask() & 40) != 40 || !(sm_mask() & 1) || g->nodes[i]->op != GGML_OP_RMS_NORM) return 0;
    ca_ti_layer ls[6] = {};
    int at = i;
    for (int k = 0; k < 6; ++k) {
        if (!ca_ti_match(g, at, ls[k])) return 0;
        if (k != 0) {
            const auto & a = ls[0]; const auto & b = ls[k];
            if (!ca_ti_layout(a.x, b.x) || !ca_ti_layout(a.w, b.w) || !ca_ti_layout(a.rope, b.rope) ||
                a.a->type != b.a->type || a.b->type != b.b->type || !ca_ti_layout(a.a->src[0], b.a->src[0]) ||
                !ca_ti_layout(a.b->src[0], b.b->src[0]) || !ca_ti_layout(a.a->src[1], b.a->src[1]) ||
                !ca_ti_layout(a.b->src[1], b.b->src[1]) || memcmp(&a.eps, &b.eps, sizeof(float)) != 0 ||
                memcmp(a.rope->op_params, b.rope->op_params, sizeof(a.rope->op_params)) != 0 ||
                a.rope->src[1] != b.rope->src[1] || a.rope->src[2] != b.rope->src[2]) return 0;
        }
        at = sf_next(g, ls[k].end);
    }
    // Take-in is a terminal six-layer graph, not a prefix of an unrelated layer sequence.
    if (at >= 0 || !ca_ti_inputs_ready(g, i, ls) || !ca_ti_independent(ls)) return 0;
    if (mode == 2 && !ca_ti_reference_safe(ls)) return 0;
    if (ls[0].a->type == GGML_TYPE_F16) ca_ti_execute<half>(ctx, ls, mode);
    else ca_ti_execute<float>(ctx, ls, mode);
    static bool said[3] = {};
    if (!said[mode]) {
        said[mode] = true;
        GGML_LOG_WARN("daily4b takein_batch: MATCH mode=%d six layers, original 256-thread norm/row blocks; reference final in mode 2\n", mode);
    }
    return ls[5].end - i + 1;
}

} // take-in-only implementation

static int ggml_cuda_try_small_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    const int m = sf_mask();
    if (m == 0) return 0;
    const ggml_tensor * n = g->nodes[i];
    switch (n->op) {
        case GGML_OP_MUL_MAT: {
            int r = (m & 1) ? sf_try_mm_residual(ctx, g, i) : 0;
            if (r == 0 && (hd_mask() & 2)) r = sf_try_fwht_gate(ctx, g, i);   // daily4b hd_fold
            return r;
        }
        case GGML_OP_RMS_NORM: {
            int r = (m & 2) ? sf_try_gated_norm(ctx, g, i) : 0;
            if (r == 0 && (m & 8)) r = sf_try_norm_rope(ctx, g, i);
            if (r == 0 && np_on()) r = sf_try_norm_prep(ctx, g, i);   // daily4b norm_prep
            return r;
        }
        case GGML_OP_CONCAT: {
            int r = (m & 4) ? sf_try_conv_l2_one(ctx, g, i) : 0;
            if (r == 0 && (sm_mask() & 2)) r = sf_try_concat_copies(ctx, g, i);   // daily4b small_more M8
            return r;
        }
        case GGML_OP_SSM_CONV: return (m & 4)  ? sf_try_conv_l2_multi(ctx, g, i) : 0;
        case GGML_OP_CONT:     return (m & 16) ? sf_try_gate(ctx, g, i) : 0;
        case GGML_OP_SET_ROWS: return (m & 32) ? sf_try_set_rows2(ctx, g, i) : 0;
        case GGML_OP_CPY:      return cb_on() ? sf_try_cpy_batch(ctx, g, i) : 0;   // daily4b cpy_batch
        default:               return 0;
    }
}

// ---- daily4b rs_direct (2026-10-14): a recurrent layer reads its saved state straight from the cache ----
// The one-sequence GET_ROWS copying a state row out of the cache, read only by the GATED_DELTA_NET after it, is not launched;
// the GDN kernel reads row ids[0] of the cache itself (gated_delta_net.cu) - the same numbers. Requires: nothing between the
// two writes the cache or the row id; the GDN's state input is the copy's only reader. Inside the GDN each state element is
// read once at the start and its snapshots are written later by the same thread, so the row may be one it overwrites.
// DAILY4B_RS_DIRECT=0 = copy first, as before.
struct rd_entry { const ggml_tensor * g; const float * src; const int32_t * ids; int64_t row; };
static thread_local rd_entry rd_tab[16];
static thread_local int      rd_n = 0;
static bool rd_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_RS_DIRECT"); return !(v && atoi(v) == 0); }();
    return on;
}
bool ggml_cuda_rs_direct_take(const ggml_tensor * g, const float ** src, const int32_t ** ids, int64_t * row) {
    for (int k = 0; k < rd_n; ++k) {
        if (rd_tab[k].g != g) continue;
        *src = rd_tab[k].src; *ids = rd_tab[k].ids; *row = rd_tab[k].row;
        rd_tab[k] = rd_tab[--rd_n];
        return true;
    }
    return false;
}
// node i: a state copy the GDN after it can do without? true = recorded, do not launch it
static bool rd_try_defer(const ggml_cgraph * g, const int i) {
    const ggml_tensor * gr = g->nodes[i];
    if (gr->op != GGML_OP_GET_ROWS || !rd_on() || rd_n >= 16) return false;
    const ggml_tensor * s = gr->src[0], * ids = gr->src[1];
    if (!s || !ids || s->type != GGML_TYPE_F32 || gr->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || !s->data ||
        !ids->data || !gr->data || !ggml_is_contiguous(s) || s->ne[2] != 1 || s->ne[3] != 1 || ggml_nelements(ids) != gr->ne[1] ||   // daily4b tree: one row per sequence (see below)
        gr->ne[0] != s->ne[0] || gr->ne[1] > 64 || gr->ne[2] != 1 || gr->ne[3] != 1 || !ggml_is_contiguous(gr) ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    // its one reader: a GATED_DELTA_NET's state input covering the whole copy (view nodes of it read nothing)
    int j = -1;
    for (int q = i + 1; q < g->n_nodes; ++q) {
        const ggml_tensor * n = g->nodes[q];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * x = n->src[k];
            if (!x || sf_base(x) != gr) continue;
            if (ggml_cuda_is_view_or_noop(n)) continue;
            if (j < 0 && n->op == GGML_OP_GATED_DELTA_NET && k == 5 && x->data == gr->data && ggml_nbytes(x) == ggml_nbytes(gr) &&
                ggml_is_contiguous(x) && (n->flags & GGML_TENSOR_FLAG_COMPUTE)) { j = q; continue; }
            return false;
        }
    }
    if (j < 0) return false;
    // daily4b tree: several rows only for a GDN that writes no state (K = -1) - nothing it writes can be a row another sequence reads
    if (ggml_nelements(ids) > 1 && ggml_get_op_params_i32(g->nodes[j], 0) >= 0) return false;
    // nothing in between writes the cache or the row id
    for (int q = i + 1; q < j; ++q) {
        const ggml_tensor * n = g->nodes[q];
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        if (sf_overlap(n, s) || sf_overlap(n, ids)) return false;
    }
    rd_tab[rd_n++] = { gr, (const float *) s->data, (const int32_t *) ids->data, (int64_t) (s->nb[1] / sizeof(float)) };
    static const bool dbg = getenv("DAILY4B_RS_DIRECT_DEBUG") != nullptr;
    static long long n_dbg = 0;
    if (dbg && (n_dbg++ < 3 || n_dbg % 20000 == 0)) {
        fprintf(stderr, "rs_direct: state copy %s (%lld floats, row stride %lld) skipped, read by node %d (%lld so far)\n",
                gr->name, (long long) gr->ne[0], (long long) (s->nb[1] / sizeof(float)), j, n_dbg);
        fflush(stderr);
    }
    return true;
}

// daily4b fuse_kernels (DAILY4B_FUSE_TREECONV=1): the tree pass's conv in one launch (see fuse_kernels\patch_fuse_treeconv.py)
static __global__ void d4b_tree_conv(const char * __restrict__ st, const int64_t st_nb0, const int64_t st_nb1,
        const char * __restrict__ xn, const int64_t xn_nb0, const int64_t xn_nb1, const int32_t * __restrict__ win,
        const char * __restrict__ w, const int64_t w_nb1, char * __restrict__ cx, const int64_t cx_nb1, char * __restrict__ out,
        const int64_t out_nb1, const int nch, const int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) {
        return;
    }
    float v[3 + 16];
    for (int k = 0; k < 3; ++k) {
        v[k] = *(const float *) (st + k * st_nb0 + (int64_t) c * st_nb1);
    }
    for (int t = 0; t < n; ++t) {
        v[3 + t] = *(const float *) (xn + t * xn_nb0 + (int64_t) c * xn_nb1);
    }
    for (int r = 0; r < 3 + n; ++r) {
        *(float *) (cx + r * cx_nb1 + (int64_t) c * sizeof(float)) = v[r];
    }
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[j] = *(const float *) (w + (int64_t) c * w_nb1 + j * sizeof(float));
    }
    for (int q = 0; q < n; ++q) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = v[win[q * 4 + j]];
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumf += x[j] * wv[j];
        }
        sumf += 0.0f;
        *(float *) (out + q * out_nb1 + (int64_t) c * sizeof(float)) = ggml_cuda_op_silu_single(sumf);
    }
}

#include <chrono>
#include <thread>
// ---- daily4b conv_fold (2026-10-21, DAILY4B_CONV_FOLD=1; 2 = check): the tree check's q/k norm (RMS_NORM + SCALE =
// rms_norm_f32<256, false, false, true>) and its gate math (codex_gate_fuse's ca_gate_pointwise) inside the tree conv's launch: the same
// float operations in the same order, written to the same tensors; the 2 launches per recurrent layer are skipped ----
struct d4b_cfold_args {
    float * qk;               // the SCALE's output [ncols, nh, n] contiguous; nullptr = no norm in this launch
    int c0, nqk, ncols;       // conv-output channels [c0, c0 + nqk) = nqk / ncols heads of ncols
    float eps, so;            // RMS_NORM's eps, SCALE's factor
    const float * alpha, * dt, * a, * beta;
    float * g_out, * b_out;
    int nr, ng;               // gates per row, gates in all (0 = none in this launch)
};
static __device__ __forceinline__ void d4b_gate_one(const float * alpha, const float * dt, const float * a, const float * beta,
        float * gate_out, float * beta_out, const int nr, const int i) {
    const float av = alpha[i], b = beta[i];
    const float bias = dt[i % nr], aw = a[i % nr];
    const float x = av + bias;
    const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
    const float g = sp * aw;
    const float s = 1.0f / (1.0f + expf(-b));
    gate_out[i] = g;
    beta_out[i] = s;
}
template<int N>
static __device__ __forceinline__ void d4b_cfold_epilogue(const d4b_cfold_args & f, const float (&ov)[N], const int c) {
#pragma clang fp contract(off)
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi < f.ng) {
        d4b_gate_one(f.alpha, f.dt, f.a, f.beta, f.g_out, f.b_out, f.nr, gi);
    }
    const int b0 = blockIdx.x * blockDim.x;
    if (f.qk == nullptr || b0 < f.c0 || b0 + (int) blockDim.x > f.c0 + f.nqk) {
        return;   // the same for the whole block
    }
    // per (head, row) as rms_norm_f32<256>: thread e of the head squares column e (tmp = 0.0f; tmp += x * x), 4 warp sums; then
    // block_reduce's second warp sum over [p0 p1 p2 p3, 0 x 28] (its warps 4..7 had no column); mean = sum / ncols; rsqrtf(mean + eps)
    __shared__ float s_p[N][256 / WARP_SIZE];
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int q = 0; q < N; ++q) {
        float tmp = 0.0f;
        tmp += ov[q] * ov[q];
        tmp = block_reduce_policy<block_reduce_method::SUM, float>::reduce(tmp);
        if (lane == 0) {
            s_p[q][warp] = tmp;
        }
    }
    __syncthreads();
    // block_reduce's second warp sum over [p0 p1 p2 p3, 0 x 28] is exactly (p0 + p2) + (p1 + p3): its xor steps 16 and 8 add +0.0 to
    // sums of squares (no change), step 4 adds p4..p7 = +0.0, steps 2 and 1 pair them so (every lane ends with the same value)
    const int hw = (threadIdx.x / 128) * 4;   // ncols = 128 (host): this head's first warp in the block
    const int h = (c - f.c0) / 128, e = (c - f.c0) % 128, nh = f.nqk / 128;
#pragma unroll
    for (int q = 0; q < N; ++q) {
        const float tmp   = (s_p[q][hw] + s_p[q][hw + 2]) + (s_p[q][hw + 1] + s_p[q][hw + 3]);
        const float mean  = tmp / f.ncols;
        const float scale = rsqrtf(mean + f.eps);
        f.qk[((int64_t) q * nh + h) * 128 + e] = f.so * (scale * ov[q]);
    }
}

// codex_tree_conv_switch: default keeps the original kernels exactly.
static int ca_tc_mode() {
    static const int mode = [] {
        const char * s = getenv("DAILY4B_TC_REG");
        const int m = s ? atoi(s) : 0;
        return m == 1 || m == 2 ? m : 0;
    }();
    return mode;
}

template<int N>
static __global__ void d4b_tree_conv_reg(const char * __restrict__ st, const int64_t st_nb0, const int64_t st_nb1,
        const char * __restrict__ xn, const int64_t xn_nb0, const int64_t xn_nb1, const int32_t * __restrict__ win,
        const char * __restrict__ w, const int64_t w_nb1, char * __restrict__ cx, const int64_t cx_nb1, char * __restrict__ out,
        const int64_t out_nb1, const int nch, const int n, const d4b_cfold_args f) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) {
        return;
    }
    float v[3 + N];
    float ov[N];   // daily4b conv_fold: this channel's outputs (the norm reads them)
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        v[k] = *(const float *) (st + k * st_nb0 + (int64_t) c * st_nb1);
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        v[3 + t] = *(const float *) (xn + t * xn_nb0 + (int64_t) c * xn_nb1);
    }
#pragma unroll
    for (int r = 0; r < 3 + N; ++r) {
        *(float *) (cx + r * cx_nb1 + (int64_t) c * sizeof(float)) = v[r];
    }
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[j] = *(const float *) (w + (int64_t) c * w_nb1 + j * sizeof(float));
    }
#pragma unroll
    for (int q = 0; q < N; ++q) {
        // Four uniform ids, loaded once per row; all v[] subscripts below unroll to constants.
        const int w0 = win[q * 4 + 0], w1 = win[q * 4 + 1];
        const int w2 = win[q * 4 + 2], w3 = win[q * 4 + 3];
        float x[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int r = 0; r < 3 + N; ++r) {
            x[0] = (w0 == r) ? v[r] : x[0];
            x[1] = (w1 == r) ? v[r] : x[1];
            x[2] = (w2 == r) ? v[r] : x[2];
            x[3] = (w3 == r) ? v[r] : x[3];
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumf += x[j] * wv[j];
        }
        sumf += 0.0f;
        const float o = ggml_cuda_op_silu_single(sumf);
        *(float *) (out + q * out_nb1 + (int64_t) c * sizeof(float)) = o;
        ov[q] = o;
    }
    d4b_cfold_epilogue<N>(f, ov, c);   // daily4b conv_fold (nothing unless the launch asks for it)
}
static __global__ void d4b_tree_conv_cx(const char * __restrict__ st, const int64_t st_nb0, const int64_t st_nb1,
        const char * __restrict__ xn, const int64_t xn_nb0, const int64_t xn_nb1, const int32_t * __restrict__ win,
        const char * __restrict__ w, const int64_t w_nb1, char * __restrict__ cx, const int64_t cx_nb1, char * __restrict__ out,
        const int64_t out_nb1, const int nch, const int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) {
        return;
    }
    // Own channel only: cx is written before it is reread. Host dispatch rejects aliasing.
    for (int k = 0; k < 3; ++k) {
        *(float *) (cx + k * cx_nb1 + (int64_t) c * sizeof(float)) =
            *(const float *) (st + k * st_nb0 + (int64_t) c * st_nb1);
    }
    for (int t = 0; t < n; ++t) {
        *(float *) (cx + (3 + t) * cx_nb1 + (int64_t) c * sizeof(float)) =
            *(const float *) (xn + t * xn_nb0 + (int64_t) c * xn_nb1);
    }
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[j] = *(const float *) (w + (int64_t) c * w_nb1 + j * sizeof(float));
    }
    for (int q = 0; q < n; ++q) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = *(const float *) (cx + (int64_t) win[q * 4 + j] * cx_nb1 + (int64_t) c * sizeof(float));
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumf += x[j] * wv[j];
        }
        sumf += 0.0f;
        *(float *) (out + q * out_nb1 + (int64_t) c * sizeof(float)) = ggml_cuda_op_silu_single(sumf);
    }
}

template<int N>
static __global__ void d4b_tree_conv_d_reg(const char * __restrict__ rows, const int64_t row_nb, const int32_t * __restrict__ row_idx,
        const int64_t st_off, const int64_t st_nb0, const int64_t st_nb1,
        const char * __restrict__ xn, const int64_t xn_nb0, const int64_t xn_nb1, const int32_t * __restrict__ win,
        const char * __restrict__ w, const int64_t w_nb1, char * __restrict__ cx, const int64_t cx_nb1, char * __restrict__ out,
        const int64_t out_nb1, const int nch, const int n, const d4b_cfold_args f) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) {
        return;
    }
    const char * st = rows + (int64_t) row_idx[0] * row_nb + st_off;
    float v[3 + N];
    float ov[N];   // daily4b conv_fold: this channel's outputs (the norm reads them)
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        v[k] = *(const float *) (st + k * st_nb0 + (int64_t) c * st_nb1);
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        v[3 + t] = *(const float *) (xn + t * xn_nb0 + (int64_t) c * xn_nb1);
    }
#pragma unroll
    for (int r = 0; r < 3 + N; ++r) {
        *(float *) (cx + r * cx_nb1 + (int64_t) c * sizeof(float)) = v[r];
    }
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[j] = *(const float *) (w + (int64_t) c * w_nb1 + j * sizeof(float));
    }
#pragma unroll
    for (int q = 0; q < N; ++q) {
        // Four uniform ids, loaded once per row; all v[] subscripts below unroll to constants.
        const int w0 = win[q * 4 + 0], w1 = win[q * 4 + 1];
        const int w2 = win[q * 4 + 2], w3 = win[q * 4 + 3];
        float x[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int r = 0; r < 3 + N; ++r) {
            x[0] = (w0 == r) ? v[r] : x[0];
            x[1] = (w1 == r) ? v[r] : x[1];
            x[2] = (w2 == r) ? v[r] : x[2];
            x[3] = (w3 == r) ? v[r] : x[3];
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumf += x[j] * wv[j];
        }
        sumf += 0.0f;
        const float o = ggml_cuda_op_silu_single(sumf);
        *(float *) (out + q * out_nb1 + (int64_t) c * sizeof(float)) = o;
        ov[q] = o;
    }
    d4b_cfold_epilogue<N>(f, ov, c);   // daily4b conv_fold (nothing unless the launch asks for it)
}
static __global__ void d4b_tree_conv_d_cx(const char * __restrict__ rows, const int64_t row_nb, const int32_t * __restrict__ row_idx,
        const int64_t st_off, const int64_t st_nb0, const int64_t st_nb1,
        const char * __restrict__ xn, const int64_t xn_nb0, const int64_t xn_nb1, const int32_t * __restrict__ win,
        const char * __restrict__ w, const int64_t w_nb1, char * __restrict__ cx, const int64_t cx_nb1, char * __restrict__ out,
        const int64_t out_nb1, const int nch, const int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) {
        return;
    }
    const char * st = rows + (int64_t) row_idx[0] * row_nb + st_off;
    // Own channel only: cx is written before it is reread. Host dispatch rejects aliasing.
    for (int k = 0; k < 3; ++k) {
        *(float *) (cx + k * cx_nb1 + (int64_t) c * sizeof(float)) =
            *(const float *) (st + k * st_nb0 + (int64_t) c * st_nb1);
    }
    for (int t = 0; t < n; ++t) {
        *(float *) (cx + (3 + t) * cx_nb1 + (int64_t) c * sizeof(float)) =
            *(const float *) (xn + t * xn_nb0 + (int64_t) c * xn_nb1);
    }
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[j] = *(const float *) (w + (int64_t) c * w_nb1 + j * sizeof(float));
    }
    for (int q = 0; q < n; ++q) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = *(const float *) (cx + (int64_t) win[q * 4 + j] * cx_nb1 + (int64_t) c * sizeof(float));
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumf += x[j] * wv[j];
        }
        sumf += 0.0f;
        *(float *) (out + q * out_nb1 + (int64_t) c * sizeof(float)) = ggml_cuda_op_silu_single(sumf);
    }
}

static __global__ void d4b_cmp_bits(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b, const int64_t n, unsigned long long * bad) {
    for (int64_t k = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; k < n; k += (int64_t) gridDim.x * blockDim.x) {
        if (a[k] != b[k]) {
            atomicAdd(bad, 1ull);
        }
    }
}
// daily4b fuse_kernels (DAILY4B_FUSE_CONVSTATE=1): the same as d4b_tree_conv, the conv state read from its cache row (row index on the card)
static __global__ void d4b_tree_conv_d(const char * __restrict__ rows, const int64_t row_nb, const int32_t * __restrict__ row_idx,
        const int64_t st_off, const int64_t st_nb0, const int64_t st_nb1,
        const char * __restrict__ xn, const int64_t xn_nb0, const int64_t xn_nb1, const int32_t * __restrict__ win,
        const char * __restrict__ w, const int64_t w_nb1, char * __restrict__ cx, const int64_t cx_nb1, char * __restrict__ out,
        const int64_t out_nb1, const int nch, const int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) {
        return;
    }
    const char * st = rows + (int64_t) row_idx[0] * row_nb + st_off;
    float v[3 + 16];
    for (int k = 0; k < 3; ++k) {
        v[k] = *(const float *) (st + k * st_nb0 + (int64_t) c * st_nb1);
    }
    for (int t = 0; t < n; ++t) {
        v[3 + t] = *(const float *) (xn + t * xn_nb0 + (int64_t) c * xn_nb1);
    }
    for (int r = 0; r < 3 + n; ++r) {
        *(float *) (cx + r * cx_nb1 + (int64_t) c * sizeof(float)) = v[r];
    }
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[j] = *(const float *) (w + (int64_t) c * w_nb1 + j * sizeof(float));
    }
    for (int q = 0; q < n; ++q) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = v[win[q * 4 + j]];
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumf += x[j] * wv[j];
        }
        sumf += 0.0f;
        *(float *) (out + q * out_nb1 + (int64_t) c * sizeof(float)) = ggml_cuda_op_silu_single(sumf);
    }
}
// the conv state's GET_ROWS (one row by an index on the card) when only the tree conv reads it
static bool d4b_convstate_direct(const ggml_cgraph * cgraph, const ggml_tensor * st, const ggml_tensor * cat) {
    static const bool on = getenv("DAILY4B_FUSE_CONVSTATE") && atoi(getenv("DAILY4B_FUSE_CONVSTATE")) == 1;
    const ggml_tensor * g = st->view_src;
    if (!on || g == nullptr || g->op != GGML_OP_GET_ROWS || g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) || g->ne[1] != 1 || g->ne[2] != 1 ||
        g->src[0] == nullptr || g->src[1] == nullptr || g->src[0]->type != GGML_TYPE_F32 || g->src[0]->nb[0] != sizeof(float) ||
        g->src[0]->ne[0] != g->ne[0] || g->src[1]->type != GGML_TYPE_I32 || ggml_nelements(g->src[1]) != 1) {
        return false;
    }
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) { t = t->view_src; } return t; };
    for (int q = 0; q < cgraph->n_nodes; ++q) {   // who reads it: its views and the concat only
        const ggml_tensor * nd = cgraph->nodes[q];
        if (nd == g || (nd->view_src != nullptr && base(nd) == g)) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (nd->src[k] != nullptr && base(nd->src[k]) == g && nd != cat) {
                return false;
            }
        }
    }
    return true;
}
// daily4b conv_fold: host side. Nodes done inside a tree conv launch (mode 1) / bit comparisons due before a node (mode 2)
static int d4b_cfold_mode() {
    static const int m = [] { const char * e = getenv("DAILY4B_CONV_FOLD"); const int v = e ? atoi(e) : 0; return v == 1 || v == 2 ? v : 0; }();
    return m;
}
static thread_local const ggml_tensor * d4b_cf_skip[64];
static thread_local int d4b_cf_skip_n = 0;
struct d4b_cf_cmp_t { const ggml_tensor * trigger; const float * ref[3]; const float * mine[3]; int64_t n[3]; };
static thread_local d4b_cf_cmp_t d4b_cf_cmp[4];
static thread_local int d4b_cf_cmp_n = 0;
static unsigned long long * d4b_cf_bad = nullptr;   // pinned: [0] floats that differ, [1] floats compared
static float * d4b_cf_scr = nullptr;
static size_t d4b_cf_scap = 0;
static __global__ void d4b_cf_count(unsigned long long * c, const unsigned long long n) { *c += n; }
static bool ca_gate_pending(const ggml_tensor * t);
static void d4b_cfold_prepare(ggml_cgraph * cg, const int i_cat, const int i_last, const ggml_tensor * sl, const int n, const int64_t nch,
        const ggml_tensor * const * kin, const int n_kin, d4b_cfold_args * cf) {
    const int mode = d4b_cfold_mode();
    if (mode == 0 || nch % 256 != 0) {
        return;
    }
    static int n_why = 0;
    static const bool dbg = getenv("DAILY4B_CONV_FOLD_DEBUG") != nullptr;
    auto why = [&](const char * what, int r) { if (dbg && n_why < 16) { n_why++; GGML_LOG_WARN("daily4b conv_fold: %s of %s not folded (%d)\n", what, sl->name, r); } };
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) { t = t->view_src; } return t; };
    auto live = [&](int j) { const ggml_tensor * t = cg->nodes[j]; return !ggml_cuda_is_view_or_noop(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0; };
    const int jmax = std::min(cg->n_nodes, i_last + 48);
    // the norm: RMS_NORM of a view of the conv output (heads of 128 channels from c0, every row), then SCALE (bias 0) of it
    ggml_tensor * rn = nullptr, * sc = nullptr; int i_rn = -1, i_sc = -1;
    for (int j = i_last + 1; j < jmax && rn == nullptr; ++j) {
        ggml_tensor * t = cg->nodes[j];
        if (t->op == GGML_OP_RMS_NORM && t->src[0] != nullptr && base(t->src[0]) == sl && live(j)) { rn = t; i_rn = j; }
    }
    for (int j = i_rn + 1; rn != nullptr && j < jmax; ++j) {
        if (!live(j)) continue;
        if (cg->nodes[j]->op == GGML_OP_SCALE && cg->nodes[j]->src[0] == rn) { sc = cg->nodes[j]; i_sc = j; }
        break;
    }
    bool norm_ok = sc != nullptr; int c0 = 0, ncols = 0, nh = 0; float eps = 0.0f, so = 0.0f;
    if (!norm_ok) why("norm", 1);
    if (norm_ok) {
        const ggml_tensor * x = rn->src[0];
        float bias; memcpy(&bias, (const float *) sc->op_params + 1, sizeof(float));
        memcpy(&eps, rn->op_params, sizeof(float)); memcpy(&so, sc->op_params, sizeof(float));
        const char * xd = (const char *) x->data, * sd = (const char *) sl->data;
        const int64_t offs = xd - sd;
        ncols = (int) x->ne[0]; nh = (int) x->ne[1];
        norm_ok = bias == 0.0f && eps >= 0.0f && x->type == GGML_TYPE_F32 && rn->type == GGML_TYPE_F32 && sc->type == GGML_TYPE_F32 &&
            ncols == 128 && x->ne[2] == n && x->ne[3] == 1 && x->nb[0] == sizeof(float) && x->nb[1] == (size_t) ncols * sizeof(float) &&
            x->nb[2] == sl->nb[1] && sl->nb[0] == sizeof(float) && offs >= 0 && offs < (int64_t) sl->nb[1] && offs % (256 * sizeof(float)) == 0 &&
            offs / (int64_t) sizeof(float) + (int64_t) ncols * nh <= nch && ((int64_t) ncols * nh) % 256 == 0 &&
            ggml_is_contiguous(sc) && ggml_are_same_shape(sc, rn) && rn->ne[0] == ncols && rn->ne[1] == nh && rn->ne[2] == n && rn->ne[3] == 1 &&
            (rn->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
        c0 = (int) (offs / (int64_t) sizeof(float));
        norm_ok = norm_ok && ggml_node_get_use_count(cg, i_rn) == 1;   // the norm's own result is read by the SCALE only
        if (!norm_ok) why("norm", 2);
    }
    // the gates: ADD(alpha, dt) -> SOFTPLUS -> MUL(., A), SIGMOID(beta), as ggml_cuda_try_ca_gates matches them
    ggml_tensor * add = nullptr, * sp = nullptr, * mul = nullptr, * sg = nullptr; int i_add = -1, i_mul = -1, i_sg = -1;
    const ggml_tensor * alpha = nullptr, * dt = nullptr, * aa = nullptr, * beta = nullptr; int nr = 0, ng = 0;
    for (int j = i_last + 1; j < jmax && add == nullptr; ++j) {
        ggml_tensor * t = cg->nodes[j];
        // engine: any head count 16..64 in steps of 16 (Bonsai / Qwen3.8-27B: 48), not only the 4B's 32; d4b_gate_one indexes by nr and the
        // conv launch has nch >= ng threads (checked below)
        if (t->op == GGML_OP_ADD && t->type == GGML_TYPE_F32 && t->src[0] && t->src[1] && (t->ne[0] == 32 || (t->ne[0] % 16 == 0 && t->ne[0] <= 64)) &&
            t->ne[1] == n && t->ne[2] == 1 && t->ne[3] == 1 && t->ne[0] * n <= nch && live(j)) { add = t; i_add = j; }
    }
    bool gates_ok = add != nullptr;
    if (!gates_ok) why("gates", 1);
    if (gates_ok) {
        int idx3[3], got = 0;
        for (int j = i_add + 1; j < cg->n_nodes && j < i_add + 32 && got < 3; ++j) {
            const ggml_tensor * t = cg->nodes[j];
            if (ggml_cuda_is_view_or_noop(t)) continue;
            if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { got = -1; break; }
            if (t->op == GGML_OP_MUL_MAT && ca_gate_pending(t)) continue;
            idx3[got++] = j;
        }
        gates_ok = got == 3;
        if (gates_ok) {
            sp = cg->nodes[idx3[0]]; mul = cg->nodes[idx3[1]]; sg = cg->nodes[idx3[2]]; i_mul = idx3[1]; i_sg = idx3[2];
            gates_ok = sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == add &&
                mul->op == GGML_OP_MUL && mul->src[0] == sp && mul->src[1] && sg->op == GGML_OP_UNARY &&
                ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID && sg->src[0];
        }
        if (!gates_ok) why("gates", 2);
    }
    if (gates_ok) {
        alpha = add->src[0]; dt = add->src[1]; aa = mul->src[1]; beta = sg->src[0]; nr = (int) add->ne[0]; ng = (int) ggml_nelements(add);
        const ggml_tensor * am = base(alpha), * bm = base(beta);
        auto done_before = [&](const ggml_tensor * m) {   // computed by the merged launch, or earlier in the graph
            if (ca_gate_pending(m)) return true;
            for (int j = 0; j < i_cat; ++j) if (cg->nodes[j] == m) return true;
            return false;
        };
        gates_ok = am && bm && am->op == GGML_OP_MUL_MAT && bm->op == GGML_OP_MUL_MAT && am->src[1] == bm->src[1] && done_before(am) && done_before(bm);
        if (!gates_ok) why("gates", 3);
        for (const ggml_tensor * t : { alpha, beta, (const ggml_tensor *) add, (const ggml_tensor *) sp, (const ggml_tensor *) mul, (const ggml_tensor *) sg })
            if (gates_ok && (t->type != GGML_TYPE_F32 || !t->data || !ggml_is_contiguous(t) || ggml_nelements(t) != ng)) gates_ok = false;
        for (const ggml_tensor * t : { dt, aa })
            if (gates_ok && (t->type != GGML_TYPE_F32 || !t->data || !ggml_is_contiguous(t) || ggml_nelements(t) != nr || t->ne[0] != nr ||
                t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1)) gates_ok = false;
        if (gates_ok && (!ggml_are_same_shape(alpha, add) || !ggml_are_same_shape(add, sp) || !ggml_are_same_shape(sp, mul) ||
            !ggml_are_same_shape(beta, sg) || (add->flags & GGML_TENSOR_FLAG_OUTPUT) || (sp->flags & GGML_TENSOR_FLAG_OUTPUT))) gates_ok = false;
        int i_sp = -1;
        for (int j = i_add + 1; j < i_mul; ++j) if (cg->nodes[j] == sp) i_sp = j;
        gates_ok = gates_ok && i_sp > 0 && ggml_node_get_use_count(cg, i_add) == 1 && ggml_node_get_use_count(cg, i_sp) == 1;   // the intermediates are read inside the chain only
        if (gates_ok && (sf_overlap(mul, sg) || !sf_out_ok(mul, alpha, true) || !sf_out_ok(mul, beta, true) || !sf_out_ok(sg, alpha, true) ||
            !sf_out_ok(sg, beta, true) || sf_overlap(mul, dt) || sf_overlap(mul, aa) || sf_overlap(sg, dt) || sf_overlap(sg, aa))) gates_ok = false;
        if (!gates_ok) why("gates", 4);
    }
    if (!norm_ok && !gates_ok) {
        return;
    }
    // written at the conv now instead of at their own nodes: nothing between may read or write that memory, and the launch's own
    // inputs / outputs (kin) and the gate inputs may not share it (the gates in place on alpha / beta as codex_gate_fuse allows)
    auto folded = [&](const ggml_tensor * t) {
        return (norm_ok && (t == rn || t == sc)) || (gates_ok && (t == add || t == sp || t == mul || t == sg));
    };
    auto clash = [&](const ggml_tensor * o, const char * kind, const ggml_tensor * t, int j) {
        if (dbg && n_why < 40) { n_why++; GGML_LOG_WARN("daily4b conv_fold:   %s [%p +%zu] shares memory with %s %s (%s, node %d) [%p +%zu]\n", o->name, o->data,
            ggml_nbytes(o), kind, t->name, ggml_op_name(t->op), j, t->data, ggml_nbytes(t)); }
        return false;
    };
    auto mem_ok = [&](const ggml_tensor * o, const int p_o, const bool gate_out) {
        for (int k = 0; k < n_kin; ++k) if (kin[k] != nullptr && kin[k]->data != nullptr && sf_overlap(o, kin[k])) return clash(o, "launch tensor", kin[k], k);
        if (gates_ok) {
            for (const ggml_tensor * t : { dt, aa }) if (sf_overlap(o, t)) return clash(o, "gate input", t, -1);
            for (const ggml_tensor * t : { alpha, beta }) if (gate_out ? !sf_out_ok(o, t, true) : sf_overlap(o, t)) return clash(o, "gate input", t, -2);
        }
        for (int j = i_last + 1; j < p_o; ++j) {
            const ggml_tensor * t = cg->nodes[j];
            if (ggml_cuda_is_view_or_noop(t) || folded(t)) continue;
            const bool pending = t->op == GGML_OP_MUL_MAT && ca_gate_pending(t);   // computed before: its result is live, its inputs done
            if (t->data != nullptr && sf_overlap(o, t)) {
                if (!(gate_out && pending && (t == base(alpha) || t == base(beta)) && sf_out_ok(o, alpha, true) && sf_out_ok(o, beta, true))) return clash(o, "node", t, j);
            }
            if (pending) continue;
            for (int k = 0; k < GGML_MAX_SRC; ++k) if (t->src[k] != nullptr && t->src[k]->data != nullptr && sf_overlap(o, t->src[k])) return clash(o, "input of node", t->src[k], j);
        }
        return true;
    };
    if (norm_ok && (!mem_ok(sc, i_sc, false) || (gates_ok && (sf_overlap(sc, mul) || sf_overlap(sc, sg))))) { why("norm", 3); norm_ok = false; }
    if (gates_ok && (!mem_ok(mul, i_mul, true) || !mem_ok(sg, i_sg, true))) { why("gates", 5); gates_ok = false; }
    if (!norm_ok && !gates_ok) {
        return;
    }
    float * qk = norm_ok ? (float *) sc->data : nullptr, * go = gates_ok ? (float *) mul->data : nullptr, * bo = gates_ok ? (float *) sg->data : nullptr;
    if (mode == 2) {
        if (d4b_cf_cmp_n >= 4) {
            return;
        }
        const size_t need = (norm_ok ? (size_t) ggml_nelements(sc) : 0) + 2 * (size_t) ng;
        if (d4b_cf_scap < need) {
            if (d4b_cf_scr) { CUDA_CHECK(cudaFree(d4b_cf_scr)); }
            CUDA_CHECK(cudaMalloc((void **) &d4b_cf_scr, need * sizeof(float))); d4b_cf_scap = need;
        }
        if (d4b_cf_bad == nullptr) {
#if defined(GGML_USE_HIP)
            CUDA_CHECK(hipHostMalloc((void **) &d4b_cf_bad, 2 * sizeof(unsigned long long), hipHostMallocCoherent));
#else
            CUDA_CHECK(cudaMallocHost((void **) &d4b_cf_bad, 2 * sizeof(unsigned long long)));
#endif
            ((volatile unsigned long long *) d4b_cf_bad)[0] = 0; ((volatile unsigned long long *) d4b_cf_bad)[1] = 0;
            std::thread([] { for (int s2 = 0; ; ++s2) { std::this_thread::sleep_for(std::chrono::seconds(2));
                GGML_LOG_WARN("daily4b conv_fold check: %d s, %llu floats differ of %llu compared\n", 2 * (s2 + 1),
                    ((volatile unsigned long long *) d4b_cf_bad)[0], ((volatile unsigned long long *) d4b_cf_bad)[1]); } }).detach();
        }
        float * sq = d4b_cf_scr, * sgt = d4b_cf_scr + (norm_ok ? ggml_nelements(sc) : 0), * sbt = sgt + ng;
        d4b_cf_cmp_t c = {};
        const int last = std::max(norm_ok ? i_sc : 0, gates_ok ? i_sg : 0);
        for (int j = last + 1; j < cg->n_nodes && c.trigger == nullptr; ++j) if (live(j)) c.trigger = cg->nodes[j];
        if (c.trigger == nullptr) {
            return;
        }
        if (norm_ok) { c.ref[0] = qk; c.mine[0] = sq; c.n[0] = ggml_nelements(sc); qk = sq; }
        if (gates_ok) { c.ref[1] = go; c.mine[1] = sgt; c.n[1] = ng; c.ref[2] = bo; c.mine[2] = sbt; c.n[2] = ng; go = sgt; bo = sbt; }
        d4b_cf_cmp[d4b_cf_cmp_n++] = c;
    } else {
        if (d4b_cf_skip_n + 6 > 64) {
            return;
        }
        if (norm_ok) { d4b_cf_skip[d4b_cf_skip_n++] = rn; d4b_cf_skip[d4b_cf_skip_n++] = sc; }
        if (gates_ok) { d4b_cf_skip[d4b_cf_skip_n++] = add; d4b_cf_skip[d4b_cf_skip_n++] = sp; d4b_cf_skip[d4b_cf_skip_n++] = mul; d4b_cf_skip[d4b_cf_skip_n++] = sg; }
    }
    cf->qk = qk; cf->c0 = c0; cf->nqk = ncols * nh; cf->ncols = ncols; cf->eps = eps; cf->so = so;
    if (gates_ok) {
        cf->alpha = (const float *) alpha->data; cf->dt = (const float *) dt->data; cf->a = (const float *) aa->data; cf->beta = (const float *) beta->data;
        cf->g_out = go; cf->b_out = bo; cf->nr = nr; cf->ng = ng;
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("daily4b conv_fold: MATCH mode=%d norm=%d (heads %d x %d from channel %d, eps %g, scale %g) gates=%d (%d)\n",
                      mode, (int) norm_ok, nh, ncols, c0, eps, so, (int) gates_ok, ng);
    }
}
// the main dispatch: a node done inside a tree conv launch is skipped; a due bit comparison is launched before its node
static long long d4b_cf_n_skipped = 0, d4b_cf_n_left = 0, d4b_cf_n_graphs = 0;
static void d4b_cfold_graph_start() {
    if (d4b_cfold_mode() != 0) {
        d4b_cf_n_left += d4b_cf_skip_n;
        if (++d4b_cf_n_graphs % 500 == 0) {
            GGML_LOG_WARN("daily4b conv_fold: %lld graphs, %lld nodes skipped, %lld registered but not reached\n", d4b_cf_n_graphs, d4b_cf_n_skipped, d4b_cf_n_left);
        }
    }
    d4b_cf_skip_n = 0; d4b_cf_cmp_n = 0;
}
static bool d4b_cfold_node(ggml_backend_cuda_context * ctx, const ggml_tensor * node) {
    for (int k = 0; k < d4b_cf_cmp_n; ++k) {
        if (d4b_cf_cmp[k].trigger != node) continue;
        unsigned long long tot = 0;
        for (int s2 = 0; s2 < 3; ++s2) {
            if (d4b_cf_cmp[k].n[s2] <= 0) continue;
            d4b_cmp_bits<<<64, 256, 0, ctx->stream()>>>((const uint32_t *) d4b_cf_cmp[k].ref[s2], (const uint32_t *) d4b_cf_cmp[k].mine[s2], d4b_cf_cmp[k].n[s2], d4b_cf_bad);
            tot += (unsigned long long) d4b_cf_cmp[k].n[s2];
        }
        d4b_cf_count<<<1, 1, 0, ctx->stream()>>>(d4b_cf_bad + 1, tot);
        CUDA_CHECK(cudaGetLastError());
        d4b_cf_cmp[k] = d4b_cf_cmp[--d4b_cf_cmp_n];
        break;
    }
    for (int k = 0; k < d4b_cf_skip_n; ++k) {
        if (d4b_cf_skip[k] == node) {
            d4b_cf_skip[k] = d4b_cf_skip[--d4b_cf_skip_n];
            d4b_cf_n_skipped++;
            return true;
        }
    }
    return false;
}
static bool g_d4b_tc_dry = false;   // ggml_cuda_try_tree_conv: match only, launch nothing
static unsigned long long * g_d4b_fuse_bad = nullptr;   // check mode: floats that differed (pinned; summed on every graph run)
static int ggml_cuda_try_tree_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool on = getenv("DAILY4B_FUSE_TREECONV") && atoi(getenv("DAILY4B_FUSE_TREECONV")) == 1;
    static const bool check = getenv("DAILY4B_FUSE_CHECK") && atoi(getenv("DAILY4B_FUSE_CHECK")) == 1;
    ggml_tensor * cat = cgraph->nodes[i];
    if (!on || cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0) {
        return 0;
    }
    static int n_why = 0;
    auto why = [&](int r) { if (n_why < 6) { n_why++; GGML_LOG_WARN("daily4b fuse_treeconv: concat '%s' at %d not fused (%d)\n", cat->name, i, r);
        static const bool dbg = getenv("DAILY4B_TREECONV_DEBUG") != nullptr;   // engine: the nodes after the concat
        if (dbg) { std::string ln; for (int j = i + 1; j < cgraph->n_nodes && j < i + 14; ++j) { const ggml_tensor * t = cgraph->nodes[j]; ln += std::string(" ") + ggml_op_desc(t) + "(" + t->name + (ggml_cuda_is_view_or_noop(t) ? ",v" : "") + ((t->flags & GGML_TENSOR_FLAG_COMPUTE) ? "" : ",nc") + ")"; } GGML_LOG_WARN("  next:%s\n", ln.c_str()); } }
        return 0; };
    const ggml_tensor * st = cat->src[0], * xn = cat->src[1];
    if (st == nullptr || xn == nullptr || st->type != GGML_TYPE_F32 || xn->type != GGML_TYPE_F32 || st->ne[0] != 3 || xn->ne[0] < 2 ||
        xn->ne[0] > 16 || st->ne[1] != xn->ne[1] || st->ne[2] != 1 || xn->ne[2] != 1 || st->ne[3] != 1 || xn->ne[3] != 1 || cat->ne[2] != 1) {
        return why(1);
    }
    const int n = (int) xn->ne[0];
    const int64_t nch = st->ne[1];
    const ggml_op want[5] = { GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY };
    int idx[5], k = 0;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 16 && k < 5; ++j) {
        const ggml_tensor * nd = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(nd)) {
            continue;
        }
        if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || nd->op != want[k]) {
            return why(2);
        }
        idx[k++] = j;
    }
    if (k != 5) {
        return why(3);
    }
    ggml_tensor * cx = cgraph->nodes[idx[0]], * gr = cgraph->nodes[idx[1]], * c2 = cgraph->nodes[idx[2]], * cv = cgraph->nodes[idx[3]],
                * sl = cgraph->nodes[idx[4]];
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) { t = t->view_src; } return t; };
    const ggml_tensor * tr = cx->src[0];
    // cx = CONT(TRANSPOSE(cat)) [nch, 3 + n] contiguous
    if (tr == nullptr || tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cat || cx->type != GGML_TYPE_F32 || !ggml_is_contiguous(cx) ||
        cx->ne[0] != nch || cx->ne[1] != 3 + n || cx->ne[2] != 1 || cx->ne[3] != 1) {
        return why(4);
    }
    // gr = GET_ROWS(cx, win [4n] I32) [nch, 4n]
    const ggml_tensor * win = gr->src[1];
    if (gr->src[0] != cx || win == nullptr || win->type != GGML_TYPE_I32 || ggml_nelements(win) != 4 * n || !ggml_is_contiguous(win) ||
        gr->type != GGML_TYPE_F32 || !ggml_is_contiguous(gr) || gr->ne[0] != nch || gr->ne[1] != 4 * n || gr->ne[2] != 1) {
        return why(5);
    }
    // c2 = CONT(PERMUTE(RESHAPE(gr))) [4, nch, n]: element (j, c, q) = gr[c, 4q + j]
    const ggml_tensor * pv = c2->src[0];
    if (pv == nullptr || base(pv) != gr || pv->ne[0] != 4 || pv->ne[1] != nch || pv->ne[2] != n || pv->nb[0] != gr->nb[1] ||
        pv->nb[1] != gr->nb[0] || pv->nb[2] != 4 * gr->nb[1] || c2->type != GGML_TYPE_F32 || !ggml_is_contiguous(c2) ||
        c2->ne[0] != 4 || c2->ne[1] != nch || c2->ne[2] != n) {
        return why(6);
    }
    // cv = SSM_CONV(c2, w [4, nch]) [nch, 1, n]; sl = SILU(cv as [nch, n])
    const ggml_tensor * w = cv->src[1];
    if (cv->src[0] != c2 || w == nullptr || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != nch || w->nb[0] != sizeof(float) ||
        cv->ne[0] != nch || cv->ne[1] != 1 || cv->ne[2] != n || ggml_get_unary_op(sl) != GGML_UNARY_OP_SILU || base(sl->src[0]) != cv ||
        sl->type != GGML_TYPE_F32 || !ggml_is_contiguous(sl) || sl->ne[0] != nch || ggml_nelements(sl) != nch * n) {
        return why(7);
    }
    // the concat, the window rows, the conv input and the raw conv output (and their views) are used only inside the run
    for (int q = i + 1; q < cgraph->n_nodes; ++q) {
        const ggml_tensor * nd = cgraph->nodes[q];
        for (int sidx = 0; sidx < GGML_MAX_SRC; ++sidx) {
            const ggml_tensor * src = nd->src[sidx];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * b = base(src);
            if ((b == cat || b == gr || b == c2 || b == cv) && q > idx[4]) {
                return why(8);
            }
        }
    }
    if (g_d4b_tc_dry) {
        return idx[4] - i;
    }
    cudaStream_t stream = cuda_ctx->stream();
    const int nb = (int) ((nch + 255) / 256);
    const bool direct = d4b_convstate_direct(cgraph, st, cat);   // daily4b fuse_kernels: the conv state from its cache row
    const ggml_tensor * g = direct ? st->view_src : nullptr;
    const int tc_mode = ca_tc_mode();
    const bool use_reg = tc_mode == 1 && (n == 8 || n == 16);   // daily4b tree16: 16 rows too (12: its text changed run to run - the scratch kernel kept)
    const ggml_tensor * tc_st_base = base(st);
    const bool use_cx = tc_mode == 2 &&
        !sf_overlap(cx, st) && !sf_overlap(cx, xn) && !sf_overlap(cx, sl) &&
        !(tc_st_base && tc_st_base->op == GGML_OP_GET_ROWS && tc_st_base->src[0] &&
          sf_overlap(cx, tc_st_base->src[0]));
    auto launch_tc = [&](char * o_cx, int64_t o_cx_nb1, char * o_out, int64_t o_out_nb1, const d4b_cfold_args & cfa) {
        if (direct) {
            if (use_reg) {
if (n == 8) { d4b_tree_conv_d_reg<8><<<nb, 256, 0, stream>>>((const char *) g->src[0]->data, g->src[0]->nb[1], (const int32_t *) g->src[1]->data,
                (int64_t) st->view_offs, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1], (const int32_t *) win->data,
                (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n, cfa); } else if (n == 12) { d4b_tree_conv_d_reg<12><<<nb, 256, 0, stream>>>((const char *) g->src[0]->data, g->src[0]->nb[1], (const int32_t *) g->src[1]->data,
                (int64_t) st->view_offs, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1], (const int32_t *) win->data,
                (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n, cfa); } else { d4b_tree_conv_d_reg<16><<<nb, 256, 0, stream>>>((const char *) g->src[0]->data, g->src[0]->nb[1], (const int32_t *) g->src[1]->data,
                (int64_t) st->view_offs, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1], (const int32_t *) win->data,
                (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n, cfa); }   // daily4b tree16
            } else if (use_cx) {
                d4b_tree_conv_d_cx<<<nb, 256, 0, stream>>>((const char *) g->src[0]->data, g->src[0]->nb[1], (const int32_t *) g->src[1]->data,
                (int64_t) st->view_offs, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1], (const int32_t *) win->data,
                (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n);
            } else {
                d4b_tree_conv_d<<<nb, 256, 0, stream>>>((const char *) g->src[0]->data, g->src[0]->nb[1], (const int32_t *) g->src[1]->data,
                (int64_t) st->view_offs, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1], (const int32_t *) win->data,
                (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n);
            }
        } else {
            if (use_reg) {
if (n == 8) { d4b_tree_conv_reg<8><<<nb, 256, 0, stream>>>((const char *) st->data, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1],
                (const int32_t *) win->data, (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n, cfa); } else if (n == 12) { d4b_tree_conv_reg<12><<<nb, 256, 0, stream>>>((const char *) st->data, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1],
                (const int32_t *) win->data, (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n, cfa); } else { d4b_tree_conv_reg<16><<<nb, 256, 0, stream>>>((const char *) st->data, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1],
                (const int32_t *) win->data, (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n, cfa); }   // daily4b tree16
            } else if (use_cx) {
                d4b_tree_conv_cx<<<nb, 256, 0, stream>>>((const char *) st->data, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1],
                (const int32_t *) win->data, (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n);
            } else {
                d4b_tree_conv<<<nb, 256, 0, stream>>>((const char *) st->data, st->nb[0], st->nb[1], (const char *) xn->data, xn->nb[0], xn->nb[1],
                (const int32_t *) win->data, (const char *) w->data, w->nb[1], o_cx, o_cx_nb1, o_out, o_out_nb1, (int) nch, n);
            }
        }
    };
    if (tc_mode != 0) {
        static bool seen[3] = { false, false, false };
        const int selected = use_reg ? 1 : use_cx ? 2 : 0;
        if (!seen[selected]) {
            seen[selected] = true;
            GGML_LOG_WARN("daily4b tc_reg: requested=%d selected=%s n=%d\n",
                          tc_mode, selected == 1 ? "register8" : selected == 2 ? "cx-readback" : "original", n);
        }
    }
    d4b_cfold_args cfold{};   // daily4b conv_fold: the q/k norm + gates in this launch (DAILY4B_CONV_FOLD)
    if (!check && use_reg) {
        const ggml_tensor * kin[8] = { st, xn, win, w, cx, sl, direct ? g->src[0] : nullptr, direct ? g->src[1] : nullptr };
        d4b_cfold_prepare(cgraph, i, idx[4], sl, n, nch, kin, 8, &cfold);
    }
    static long long n_fused = 0;
    if (++n_fused == 1 || n_fused % 5000 == 0) { GGML_LOG_WARN("daily4b fuse_treeconv: %lld runs fused\n", n_fused); }
    if (!check) {
        launch_tc((char *) cx->data, cx->nb[1], (char *) sl->data, sl->nb[1], cfold);
        CUDA_CHECK(cudaGetLastError());
        return idx[4] - i;
    }
    // check: the six ops as before, the fused kernel into scratch, every float compared
    static float * scratch = nullptr; static size_t scap = 0; unsigned long long *& bad = g_d4b_fuse_bad;
    const size_t need = (size_t) nch * (3 + n) + (size_t) nch * n;
    if (scap < need) {
        if (scratch) { CUDA_CHECK(cudaFree(scratch)); }
        CUDA_CHECK(cudaMalloc((void **) &scratch, need * sizeof(float))); scap = need;
    }
    if (bad == nullptr) {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipHostMalloc((void **) &bad, sizeof(unsigned long long), hipHostMallocCoherent));
#else
        CUDA_CHECK(cudaMallocHost((void **) &bad, sizeof(unsigned long long)));
#endif
        *(volatile unsigned long long *) bad = 0;
    }
    float * s_cx = scratch, * s_out = scratch + (size_t) nch * (3 + n);
    launch_tc((char *) s_cx, (int64_t) nch * sizeof(float), (char *) s_out, (int64_t) nch * sizeof(float), d4b_cfold_args{});
    CUDA_CHECK(cudaGetLastError());
    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, cat));   // the concat itself (the fused kernel does not need it)
    for (int j = 0; j < 5; ++j) {
        GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[idx[j]]));
    }
    d4b_cmp_bits<<<64, 256, 0, stream>>>((const uint32_t *) cx->data, (const uint32_t *) s_cx, (int64_t) nch * (3 + n), bad);
    d4b_cmp_bits<<<64, 256, 0, stream>>>((const uint32_t *) sl->data, (const uint32_t *) s_out, (int64_t) nch * n, bad);
    CUDA_CHECK(cudaGetLastError());
    return idx[4] - i;
}

// ---- daily4b qkv_merge (2026-10-19, DAILY4B_QKV_MERGE=1): matrices reading the same activations in one launch ----
bool ggml_cuda_dq_wmma_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mm, int n);
static thread_local const ggml_tensor * qkv_skip_tab[32];   // helper_fast: up to 16 per launch
static thread_local int qkv_skip_n = 0;
static bool qkv_on() {
    static const bool on = getenv("DAILY4B_QKV_MERGE") && atoi(getenv("DAILY4B_QKV_MERGE")) == 1;
    return on;
}
// exactly the MUL_MATs ggml_cuda_mul_mat sends to dqw_run (the dq_wmma branch: no gate, no bias), Q4_K / Q6_K weights
static bool qkv_eligible(ggml_backend_cuda_context * ctx, const ggml_tensor * mm) {
    if (mm->op != GGML_OP_MUL_MAT || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || mm->data == nullptr) return false;
    const ggml_tensor * src0 = mm->src[0], * src1 = mm->src[1];
    if (!src0 || !src1 || mm->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || src1->data == nullptr) return false;
    static const bool q2 = getenv("DAILY4B_QKV_Q2") && atoi(getenv("DAILY4B_QKV_Q2")) == 1;   // engine qkv_q2 (Bonsai's Q2_0 matrices)
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K && !(q2 && src0->type == GGML_TYPE_Q2_0)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if (ggml_cuda_op_mul_mat_use_fwht(mm)) return false;
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    const int64_t ne11 = src1->ne[1];
    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) return false;
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) return false;
    if (ne11 == 1) return false;
    if (!(GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_dq_wmma_min() > 0 && ne11 >= ggml_cuda_dq_wmma_min() && ne11 <= 16)) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(mm)) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[0] % QK_K != 0) return false;
    return (uintptr_t) src1->data % 16 == 0 && (uintptr_t) src0->data % 16 == 0;
}
// v2: a matrix whose result (or a view of it) feeds a GLU or an ADD is left alone - those have fusions of their own (gate + up +
// SwiGLU in one kernel, the residual add in the matrix kernel); v1 merged ffn gate + up and lost that (256.1 -> 254.6 tok/s)
static bool qkv_feeds_fused(const ggml_cgraph * g, const int j) {
    const ggml_tensor * c = g->nodes[j];
    for (int q = j + 1; q < g->n_nodes && q <= j + 64; ++q) {
        const ggml_tensor * t = g->nodes[q];
        if (t->op != GGML_OP_GLU && t->op != GGML_OP_ADD) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr && sf_base(t->src[s]) == c) {
                // daily4b alpha_merge: an ADD whose other operand is not the result's shape (a broadcast bias) can never be the residual
                // fusion - the matrix may join the merged launch
                static const bool alpha_on = getenv("DAILY4B_QKV_ALPHA") && atoi(getenv("DAILY4B_QKV_ALPHA")) == 1;
                if (alpha_on && t->op == GGML_OP_ADD && s <= 1) {
                    const ggml_tensor * other = t->src[1 - s];
                    if (other != nullptr && !ggml_are_same_shape(other, t->src[s])) continue;
                }
                return true;
            }
        }
    }
    return false;
}

// ---- engine ab_fuse (2026-11-27, DAILY4B_AB_FUSE=1). Bonsai 2.5's ssm_beta / ssm_alpha are F32 [K x 48], so the 4B's Q4_K gdn_gates fusion
// never runs: the 16-token check pays 2 thin matvecs (48 one-row blocks, each re-reading all 16 token columns) + ADD + SOFTPLUS + MUL + SIGMOID
// per GDN layer = 288 launches, 1.75 ms per check (measured by skipping them, bonsai25_speed\skip_bench.py). Here one launch at the first matvec,
// R rows per block sharing each loaded token column. Bit-identical: every output = mul_mat_vec_f<float, float, 16, 256>'s sum (thread t: col2 =
// t, t+256, ...; acc += x.x*y.x then x.y*y.y per token; warp_reduce_sum; the 8 warp sums + 24 zeros -> warp_reduce_sum), then binbcast add,
// unary.cu op_softplus, binbcast mul, op_sigmoid as the same float ops. Gate + sigmoid are written early only if no node in between touches
// their memory; otherwise only the two matvecs are merged (FULL = false). DAILY4B_AB_R = rows per block (2/4/8, default 4).
static __device__ __forceinline__ float d4b_ab_softplus(float x) { return (x > 20.0f) ? x : logf(1.0f + expf(x)); }   // = unary.cu op_softplus
static __device__ __forceinline__ float d4b_ab_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }                   // = unary.cu op_sigmoid
template <int R, bool FULL>
__launch_bounds__(256, 1)
static __global__ void d4b_ab_kernel(const float * __restrict__ w0, const float * __restrict__ w1, const int64_t w_row,
        const float * __restrict__ y, const int64_t y_col, const int ncols2, const int nr,
        float * __restrict__ out0, float * __restrict__ out1, const int64_t o_col,
        const float * __restrict__ bias1, const float * __restrict__ scale1, float * __restrict__ gate1, float * __restrict__ sig0) {
    constexpr int NT = 16;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float2 * xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int gr = blockIdx.x * R + r; if (gr >= 2 * nr) { gr = 2 * nr - 1; }   // tail rows: computed, not stored
        xr[r] = (const float2 *) (gr < nr ? w0 + (int64_t) gr * w_row : w1 + (int64_t) (gr - nr) * w_row);
    }
    const float2 * y2 = (const float2 *) y;
    const int64_t yc2 = y_col / 2;
    float sumf[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NT; ++j) { sumf[r][j] = 0.0f; }
    }
    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        float2 ty[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) { ty[j] = y2[j * yc2 + col2]; }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float2 tx = xr[r][col2];
#pragma unroll
            for (int j = 0; j < NT; ++j) { ggml_cuda_mad(sumf[r][j], tx.x, ty[j].x); ggml_cuda_mad(sumf[r][j], tx.y, ty[j].y); }
        }
    }
    __shared__ float buf[R][NT][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const float v = warp_reduce_sum<32>(sumf[r][j]);
            if (lane == 0) { buf[r][j][warp] = v; }
        }
    }
    __syncthreads();
    for (int o = warp; o < R * NT; o += 8) {
        const int r = o / NT, j = o % NT;
        float v = lane < 8 ? buf[r][j][lane] : 0.0f;
        v = warp_reduce_sum<32>(v);
        const int gr = blockIdx.x * R + r;
        if (lane == 0 && gr < 2 * nr) {
            if constexpr (FULL) {
                if (gr < nr) { sig0[(int64_t) j * nr + gr] = d4b_ab_sigmoid(v); }
                else { const int a = gr - nr; const float s = d4b_ab_softplus(v + bias1[a]); gate1[(int64_t) j * nr + a] = s * scale1[a]; }
            } else {
                if (gr < nr) { out0[(int64_t) j * o_col + gr] = v; } else { out1[(int64_t) j * o_col + (gr - nr)] = v; }
            }
        }
    }
}
static thread_local const ggml_tensor * ab_skip_tab[16];
static thread_local int ab_skip_n = 0;
static bool d4b_ab_node(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    static const bool on = getenv("DAILY4B_AB_FUSE") && atoi(getenv("DAILY4B_AB_FUSE")) >= 1;
    if (!on) { return false; }
    ggml_tensor * n0 = g->nodes[i];
    for (int k = 0; k < ab_skip_n; ++k) {
        if (ab_skip_tab[k] == n0) { ab_skip_tab[k] = ab_skip_tab[--ab_skip_n]; return true; }   // computed at the first matvec's place
    }
    auto thin = [](const ggml_tensor * m) {
        return m->op == GGML_OP_MUL_MAT && m->src[0]->type == GGML_TYPE_F32 && m->src[1]->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 &&
               ggml_is_contiguous(m->src[0]) && ggml_is_contiguous(m->src[1]) && ggml_is_contiguous(m) && m->src[0]->ne[1] <= 64 &&
               m->src[0]->ne[0] % 2 == 0 && m->src[0]->ne[2] == 1 && m->src[0]->ne[3] == 1 && m->src[1]->ne[1] == 16 && m->src[1]->ne[2] == 1 &&
               m->src[1]->ne[3] == 1 && m->ne[1] == 16 && (uintptr_t) m->src[0]->data % 8 == 0 && (uintptr_t) m->src[1]->data % 8 == 0;
    };
    if (!thin(n0) || ab_skip_n + 5 > 16) { return false; }
    int j1 = -1;
    for (int j = i + 1; j < g->n_nodes && j <= i + 4; ++j) {
        if (ggml_cuda_is_view_or_noop(g->nodes[j])) { continue; }
        j1 = j; break;
    }
    if (j1 < 0) { return false; }
    ggml_tensor * n1 = g->nodes[j1];
    if (!thin(n1) || n1->src[1] != n0->src[1] || !ggml_are_same_shape(n1->src[0], n0->src[0]) || (n1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { return false; }
    const ggml_tensor * y = n0->src[1];
    if (sf_overlap(n0, y) || sf_overlap(n1, y) || sf_overlap(n0, n1)) { return false; }
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) { t = t->view_src; } return t; };
    const int nr = (int) n0->src[0]->ne[1];
    int i_add = -1, i_sp = -1, i_mul = -1, i_sg = -1;
    const ggml_tensor * mm_a = nullptr, * mm_b = nullptr;
    for (int j = j1 + 1; j < g->n_nodes && j <= j1 + 96; ++j) {
        ggml_tensor * t = g->nodes[j];
        if (t->op == GGML_OP_ADD && i_add < 0 && (base(t->src[0]) == n0 || base(t->src[0]) == n1)) { i_add = j; mm_a = base(t->src[0]); }
        else if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SOFTPLUS && i_add >= 0 && i_sp < 0 && t->src[0] == g->nodes[i_add]) { i_sp = j; }
        else if (t->op == GGML_OP_MUL && i_sp >= 0 && i_mul < 0 && t->src[0] == g->nodes[i_sp]) { i_mul = j; }
        else if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID && i_sg < 0 && (base(t->src[0]) == n0 || base(t->src[0]) == n1)) { i_sg = j; mm_b = base(t->src[0]); }
        if (i_mul >= 0 && i_sg >= 0) { break; }
    }
    static const bool raw_only = atoi(getenv("DAILY4B_AB_FUSE")) == 2;   // 2: merge the two matvecs only (exactness bisect)
    bool full = !raw_only && i_add >= 0 && i_sp >= 0 && i_mul >= 0 && i_sg >= 0 && mm_a != nullptr && mm_b != nullptr && mm_a != mm_b;
    ggml_tensor * add = full ? g->nodes[i_add] : nullptr, * sp = full ? g->nodes[i_sp] : nullptr, * mul = full ? g->nodes[i_mul] : nullptr, * sg = full ? g->nodes[i_sg] : nullptr;
    if (full) {
        const ggml_tensor * bias = add->src[1], * scale = mul->src[1];
        full = bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias) == nr && scale->type == GGML_TYPE_F32 &&
               ggml_is_contiguous(scale) && ggml_nelements(scale) == nr && add->type == GGML_TYPE_F32 && sp->type == GGML_TYPE_F32 &&
               mul->type == GGML_TYPE_F32 && sg->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_is_contiguous(sg) &&
               ggml_nelements(add) == nr * 16 && ggml_nelements(sp) == nr * 16 && ggml_nelements(mul) == nr * 16 && ggml_nelements(sg) == nr * 16 &&
               add->ne[0] == nr && mul->ne[0] == nr && ggml_are_same_shape(add, base(add->src[0])) && !sf_overlap(mul, y) && !sf_overlap(sg, y) &&
               !sf_overlap(mul, sg);
    }
    const int i_last = full ? std::max(i_mul, i_sg) : j1;
    if (full) {   // the matvec outputs, the ADD and the SOFTPLUS are read only inside the chain; nothing in between touches gate / sigmoid memory
        for (int q = j1 + 1; q < g->n_nodes && full; ++q) {
            const ggml_tensor * t = g->nodes[q];
            if (q == i_add || q == i_sp || q == i_mul || q == i_sg || ggml_cuda_is_view_or_noop(t)) { continue; }
            for (int s = 0; s < GGML_MAX_SRC && full; ++s) {
                const ggml_tensor * src = t->src[s];
                if (src == nullptr) { continue; }
                const ggml_tensor * b = base(src);
                if (b == n0 || b == n1 || b == add || b == sp) { full = false; }
            }
        }
        for (int q = i + 1; q < i_last && full; ++q) {
            const ggml_tensor * t = g->nodes[q];
            if (q == j1 || q == i_add || q == i_sp || q == i_mul || q == i_sg || ggml_cuda_is_view_or_noop(t) || t->data == nullptr) { continue; }
            if (sf_overlap(t, mul) || sf_overlap(t, sg)) { full = false; }
            for (int s = 0; s < GGML_MAX_SRC && full; ++s) {
                const ggml_tensor * src = t->src[s];
                if (src != nullptr && src->data != nullptr && (sf_overlap(src, mul) || sf_overlap(src, sg))) { full = false; }
            }
        }
    }
    static const int R = [] { const char * e = getenv("DAILY4B_AB_R"); const int v = e ? atoi(e) : 4; return (v == 2 || v == 8) ? v : 4; }();
    const int ncols2 = (int) (n0->src[0]->ne[0] / 2);
    const dim3 grid((2 * nr + R - 1) / R), block(256);
    cudaStream_t st = ctx->stream();
    const float * wb = (const float *) (full ? mm_b->src[0]->data : n0->src[0]->data);
    const float * wa = (const float *) (full ? mm_a->src[0]->data : n1->src[0]->data);
    float * ob = (float *) (full ? nullptr : n0->data), * oa = (float *) (full ? nullptr : n1->data);
    const float * bias = full ? (const float *) add->src[1]->data : nullptr, * scale = full ? (const float *) mul->src[1]->data : nullptr;
    float * gate = full ? (float *) mul->data : nullptr, * sig = full ? (float *) sg->data : nullptr;
    const int64_t w_row = n0->src[0]->nb[1] / sizeof(float), y_col = y->nb[1] / sizeof(float), o_col = n0->nb[1] / sizeof(float);
#define D4B_AB_LAUNCH(RR) do { if (full) d4b_ab_kernel<RR, true><<<grid, block, 0, st>>>(wb, wa, w_row, (const float *) y->data, y_col, ncols2, nr, ob, oa, o_col, bias, scale, gate, sig); \
                               else      d4b_ab_kernel<RR, false><<<grid, block, 0, st>>>(wb, wa, w_row, (const float *) y->data, y_col, ncols2, nr, ob, oa, o_col, bias, scale, gate, sig); } while (0)
    if (R == 2) { D4B_AB_LAUNCH(2); } else if (R == 8) { D4B_AB_LAUNCH(8); } else { D4B_AB_LAUNCH(4); }
#undef D4B_AB_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    ab_skip_tab[ab_skip_n++] = n1;
    if (full) { ab_skip_tab[ab_skip_n++] = add; ab_skip_tab[ab_skip_n++] = sp; ab_skip_tab[ab_skip_n++] = mul; ab_skip_tab[ab_skip_n++] = sg; }
    static int n_dbg = 0;
    if (getenv("DAILY4B_AB_DEBUG") && n_dbg++ < 6) { fprintf(stderr, "engine ab_fuse: %s + %s %s (R %d)\n", n0->name, n1->name, full ? "+ add/softplus/mul/sigmoid" : "(matvecs only)", R); }
    static bool told = false;
    if (!told) { told = true; GGML_LOG_WARN("engine ab_fuse: first fused (%s, %s)\n", n0->name, full ? "full chain" : "matvecs only"); }
    return true;
}

static bool d4b_qkv_node(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    if (!qkv_on()) return false;
    ggml_tensor * n0 = g->nodes[i];
    for (int k = 0; k < qkv_skip_n; ++k) {
        if (qkv_skip_tab[k] == n0) {   // already computed at the first matrix's place
            qkv_skip_tab[k] = qkv_skip_tab[--qkv_skip_n];
            return true;
        }
    }
    if (n0->op != GGML_OP_MUL_MAT || !qkv_eligible(ctx, n0) || qkv_feeds_fused(g, i)) return false;
    ggml_tensor * mm[16] = { n0 };   // helper_fast: up to 16
    int cnt = 1;
    const ggml_tensor * y = n0->src[1];
    for (int j = i + 1; j < g->n_nodes && j <= i + 64 && cnt < 16; ++j) {
        ggml_tensor * c = g->nodes[j];
        if (c->op != GGML_OP_MUL_MAT || c->src[1] != y || c->src[0]->ne[0] != n0->src[0]->ne[0] || !qkv_eligible(ctx, c) || qkv_feeds_fused(g, j)) continue;
        // moving c up to i: no node in (i, j) may write c's inputs or read / write c's output
        bool ok = !sf_overlap(c, y);
        for (int k = 0; k < cnt && ok; ++k) ok = !sf_overlap(c, mm[k]);
        for (int q = i + 1; q < j && ok; ++q) {
            const ggml_tensor * t = g->nodes[q];
            if (t->data != nullptr && !ggml_cuda_is_view_or_noop(t) &&
                (sf_overlap(t, c) || sf_overlap(t, c->src[0]) || sf_overlap(t, y))) ok = false;
            for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                if (t->src[s] != nullptr && t->src[s]->data != nullptr && sf_overlap(t->src[s], c)) ok = false;
            }
        }
        if (ok) mm[cnt++] = c;
    }
    if (cnt < 2 || qkv_skip_n + cnt - 1 > 32) return false;
    if (!ggml_cuda_dq_wmma_multi(*ctx, mm, cnt)) return false;
    CUDA_CHECK(cudaGetLastError());
    for (int k = 1; k < cnt; ++k) qkv_skip_tab[qkv_skip_n++] = mm[k];
    static const bool dbg = getenv("DAILY4B_QKV_MERGE_DEBUG") != nullptr;
    static int n_dbg = 0;
    if (dbg && n_dbg++ < 12) {
        fprintf(stderr, "qkv_merge: %d matrices in one launch: %s (%s) + %s (%s)%s%s%s\n", cnt, n0->name, ggml_type_name(n0->src[0]->type),
                mm[1]->name, ggml_type_name(mm[1]->src[0]->type), cnt > 2 ? " + " : "", cnt > 2 ? mm[2]->name : "", cnt > 2 ? "" : "");
        fflush(stderr);
    }
    return true;
}


// codex_gate_fuse: pointwise only; alpha/beta matmuls and GDN remain unchanged.
static unsigned long long * ca_gate_counts = nullptr; // bad gate, bad beta, total floats compared
static float * ca_gate_scratch = nullptr;             // fixed 2*512 F32, compare mode only

static void ca_gate_report() {
    if (!ca_gate_counts) return;
    volatile unsigned long long * c = ca_gate_counts;
    GGML_LOG_WARN("daily4b gate check (cumulative): gate=%llu beta=%llu floats differ; %llu floats compared\n",
                  c[0], c[1], c[2]);
}
static bool ca_gate_pending(const ggml_tensor * t) {
    for (int k = 0; k < qkv_skip_n; ++k) if (qkv_skip_tab[k] == t) return true;
    return false;
}
static __global__ void ca_gate_pointwise(
        const float * alpha, const float * dt, const float * a, const float * beta,
        float * gate_out, float * beta_out, const int nr, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // No restrict: exact elementwise input/output aliasing is permitted by the host guard.
    d4b_gate_one(alpha, dt, a, beta, gate_out, beta_out, nr, i);   // daily4b conv_fold: one copy of the gate math
}
static __global__ void ca_gate_compare(
        const uint32_t * g_ref, const uint32_t * g_new,
        const uint32_t * b_ref, const uint32_t * b_new,
        const int n, unsigned long long * counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (g_ref[i] != g_new[i]) atomicAdd(counts + 0, 1ull);
        if (b_ref[i] != b_new[i]) atomicAdd(counts + 1, 1ull);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(counts + 2, 2ull * (unsigned long long) n);
}
static int ggml_cuda_try_ca_gates(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, const int i) {
    static const int mode = [] { const char * e = getenv("DAILY4B_GATE_FUSE"); return e ? atoi(e) : 0; }();
    if (mode != 1 && mode != 2) return 0;
    ggml_tensor * add = graph->nodes[i];
    // Narrow to the actual target's layout; other nodes keep their original dispatch.
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !add->src[0] || !add->src[1] ||
            add->ne[0] != 32 || add->ne[1] < 1 || add->ne[1] > 16 || add->ne[2] != 1 || add->ne[3] != 1) return 0;
    auto why = [&](int reason) {
        static const bool debug = getenv("DAILY4B_GATE_DEBUG") != nullptr;
        static int reported = 0;
        if (debug && reported++ < 12) GGML_LOG_WARN("daily4b gate_fuse: reject %d at %s\n", reason, add->name);
        return 0;
    };
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
    int idx[4] = { i, -1, -1, -1 }, got = 1, n_skipped = 0;
    const ggml_tensor * skipped[32];
    for (int j = i + 1; j < graph->n_nodes && j < i + 32 && got < 4; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) continue;
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return why(1);
        if (t->op == GGML_OP_MUL_MAT && ca_gate_pending(t)) {
            skipped[n_skipped++] = t;
            continue;
        }
        idx[got++] = j;
    }
    if (got != 4) return why(2);
    ggml_tensor * sp = graph->nodes[idx[1]], * mul = graph->nodes[idx[2]], * sg = graph->nodes[idx[3]];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add ||
            mul->op != GGML_OP_MUL || mul->src[0] != sp || !mul->src[1] ||
            sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || !sg->src[0]) return why(3);
    const ggml_tensor * alpha = add->src[0], * dt = add->src[1], * a = mul->src[1], * beta = sg->src[0];
    const int nr = (int) add->ne[0], n = (int) ggml_nelements(add);
    const ggml_tensor * am = base(alpha), * bm = base(beta);
    if (!am || !bm || am->op != GGML_OP_MUL_MAT || bm->op != GGML_OP_MUL_MAT ||
            am->src[1] != bm->src[1]) return why(4);
    // A pending beta was computed by qkv_merge; otherwise prove its node is already behind us.
    bool beta_ready = ca_gate_pending(bm);
    for (int j = 0; !beta_ready && j < i; ++j) if (graph->nodes[j] == bm) beta_ready = true;
    if (!beta_ready) return why(5);
    const ggml_tensor * full[] = { alpha, beta, add, sp, mul, sg };
    for (const ggml_tensor * t : full)
        if (t->type != GGML_TYPE_F32 || !t->data || !ggml_is_contiguous(t) || ggml_nelements(t) != n) return why(6);
    for (const ggml_tensor * t : { dt, a })
        if (t->type != GGML_TYPE_F32 || !t->data || !ggml_is_contiguous(t) || ggml_nelements(t) != nr ||
                t->ne[0] != nr || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) return why(7);
    if (!ggml_are_same_shape(alpha, add) || !ggml_are_same_shape(add, sp) || !ggml_are_same_shape(sp, mul) ||
            !ggml_are_same_shape(beta, sg)) return why(8);
    if ((add->flags & GGML_TENSOR_FLAG_OUTPUT) || (sp->flags & GGML_TENSOR_FLAG_OUTPUT)) return why(9);
    // Reject outside consumers of intermediates, including output-marked views.
    for (int j = i + 1; j < graph->n_nodes; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        const ggml_tensor * tb = base(t);
        if ((tb == add || tb == sp) && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return why(10);
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * b = base(t->src[k]);
            if (b != add && b != sp) continue;
            if (ggml_cuda_is_view_or_noop(t) && (tb == add || tb == sp)) continue;
            if ((b == add && t != sp) || (b == sp && t != mul)) return why(11);
        }
    }
    if (sf_overlap(mul, sg)) return why(12);
    for (const ggml_tensor * out : { (const ggml_tensor *) mul, (const ggml_tensor *) sg }) {
        if (!sf_out_ok(out, alpha, true) || !sf_out_ok(out, beta, true) ||
                sf_overlap(out, dt) || sf_overlap(out, a)) return why(13);
        for (int k = 0; k < n_skipped; ++k)
            if (skipped[k] != am && skipped[k] != bm && sf_overlap(out, skipped[k])) return why(14);
    }
    cudaStream_t stream = ctx->stream();
    auto launch = [&](float * gout, float * bout) {
        ca_gate_pointwise<<<(n + 255) / 256, 256, 0, stream>>>(
            (const float *) alpha->data, (const float *) dt->data, (const float *) a->data,
            (const float *) beta->data, gout, bout, nr, n);
        CUDA_CHECK(cudaGetLastError());
    };
    if (mode == 1) {
        launch((float *) mul->data, (float *) sg->data);
    } else {
        if (!ca_gate_scratch) CUDA_CHECK(cudaMalloc((void **) &ca_gate_scratch, 1024 * sizeof(float)));
        if (!ca_gate_counts) {
#if defined(GGML_USE_HIP)
            CUDA_CHECK(hipHostMalloc((void **) &ca_gate_counts, 3 * sizeof(unsigned long long), hipHostMallocCoherent));
#else
            CUDA_CHECK(cudaMallocHost((void **) &ca_gate_counts, 3 * sizeof(unsigned long long)));
#endif
            for (int k = 0; k < 3; ++k) ((volatile unsigned long long *) ca_gate_counts)[k] = 0;
            atexit(ca_gate_report);
        }
        launch(ca_gate_scratch, ca_gate_scratch + 512);
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx, add));
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx, sp));
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx, mul));
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx, sg));
        ca_gate_compare<<<(n + 255) / 256, 256, 0, stream>>>(
            (const uint32_t *) mul->data, (const uint32_t *) ca_gate_scratch,
            (const uint32_t *) sg->data, (const uint32_t *) (ca_gate_scratch + 512), n, ca_gate_counts);
        CUDA_CHECK(cudaGetLastError());
    }
    // Retire only after a successful match: the main dispatch will jump over these merged nodes.
    for (int s = 0; s < n_skipped; ++s) {
        for (int k = 0; k < qkv_skip_n; ++k) {
            if (qkv_skip_tab[k] == skipped[s]) {
                qkv_skip_tab[k] = qkv_skip_tab[--qkv_skip_n];
                break;
            }
        }
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("daily4b gate_fuse: MATCH mode=%d heads=%d tokens=%d merged nodes retired=%d\n",
                      mode, nr, n / nr, n_skipped);
    }
    return idx[3] - i + 1;
}

#include <chrono>
#include <thread>
// ---- daily4b helper_fast topk_mapped (DAILY4B_TOPK_MAPPED=1; 2 = check against the normal TOP_K): see top-k.cu ----
bool ggml_cuda_top_k_mapped(ggml_backend_cuda_context & ctx, const float * src_m, int m, const int64_t * map, const float * full,
                            int n, int nrows, int k, int * dst);
void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
static int tkm_mode() {
    static const int v = getenv("DAILY4B_TOPK_MAPPED") ? atoi(getenv("DAILY4B_TOPK_MAPPED")) : 0;
    return v;
}
static const ggml_tensor * tkm_unview(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0]) { t = t->src[0]; }
    return t;
}
static __global__ void tkm_check_map(const int64_t * map, const int m, const int64_t n, unsigned int * flag) {   // 1 = ok, 2 = not
    __shared__ int bad;
    if (threadIdx.x == 0) { bad = 0; }
    __syncthreads();
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        if (map[j] < 0 || map[j] >= n || (j > 0 && map[j] <= map[j - 1])) { bad = 1; }
    }
    __syncthreads();
    if (threadIdx.x == 0) { *(volatile unsigned int *) flag = bad ? 2u : 1u; }
}
static __global__ void tkm_cmp(const int * a, const int * b, const int n, unsigned long long * bad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i]) { atomicAdd(bad, 1ULL); }
}
static bool d4b_topk_mapped_node(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    const int mode = tkm_mode();
    if (mode == 0) return false;
    ggml_tensor * top = g->nodes[i];
    if (top->op != GGML_OP_TOP_K || top->type != GGML_TYPE_I32 || !ggml_is_contiguous(top)) return false;
    {   // DAILY4B_TOPK_MAPPED_DEBUG=1: the first TOP_K nodes' input chains
        static const bool dbg = getenv("DAILY4B_TOPK_MAPPED_DEBUG") != nullptr;
        static int n_dbg = 0;
        if (dbg && n_dbg++ < 6) {
            std::string chain;
            const ggml_tensor * t = top;
            for (int d = 0; d < 6 && t; ++d) {
                char b[256];
                snprintf(b, sizeof(b), "%s%s(%s %s [%lld %lld %lld %lld] data %p)", d ? " <- " : "", ggml_op_name(t->op), t->name, ggml_type_name(t->type),
                         (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->data);
                chain += b;
                if (t->op == GGML_OP_SET_ROWS) {
                    for (int q = 0; q < 3; ++q) {
                        const ggml_tensor * u = t->src[q];
                        if (!u) continue;
                        snprintf(b, sizeof(b), " | src%d %s(%s %s [%lld %lld %lld] data %p host %d)", q, ggml_op_name(u->op), u->name, ggml_type_name(u->type),
                                 (long long) u->ne[0], (long long) u->ne[1], (long long) u->ne[2], u->data, u->buffer ? (int) ggml_backend_buffer_is_host(u->buffer) : -1);
                        chain += b;
                    }
                    break;
                }
                t = t->src[0];
            }
            GGML_LOG_WARN("daily4b topk_mapped debug: %s\n", chain.c_str());
        }
    }
    const ggml_tensor * full = top->src[0];
    if (full == nullptr || full->type != GGML_TYPE_F32 || !ggml_is_contiguous(full) || full->data == nullptr) return false;
    const ggml_tensor * sr = tkm_unview(full);
    if (sr == nullptr || sr->op != GGML_OP_SET_ROWS || sr->data != full->data) return false;
    // ggml_set_rows(a, b, c): src[0] = b (the rows written), src[1] = c (their row ids), src[2] = a (the destination) - v3 (v2 read them
    // in a, b, c order and never matched)
    const ggml_tensor * fill = tkm_unview(sr->src[2]);
    const ggml_tensor * vals = sr->src[0], * idx = sr->src[1];
    if (fill == nullptr || fill->op != GGML_OP_FILL || fill->data != full->data || vals == nullptr || idx == nullptr) return false;
    float fv; memcpy(&fv, fill->op_params, sizeof(float));
    if (!(std::isinf(fv) && fv < 0.0f)) return false;
    const int64_t n = full->ne[0], nrows = ggml_nrows(full), k = top->ne[0];
    if (vals->type != GGML_TYPE_F32 || vals->ne[0] != 1 || vals->ne[2] != nrows || vals->ne[3] != 1 || !ggml_is_contiguous(vals)) return false;
    const int64_t m = vals->ne[1];
    if (idx->type != GGML_TYPE_I64 || ggml_nelements(idx) != m || !ggml_is_contiguous(idx) || idx->buffer == nullptr || ggml_backend_buffer_is_host(idx->buffer)) return false;
    if (fill->ne[0] != 1 || fill->ne[1] != n || ggml_nrows(top) != nrows || m >= n) return false;
    {   // v5: the 64K rows are dead after SET_ROWS for the allocator - nothing computed between it and TOP_K may write over them
        // (the TOP_K output itself may sit there: the mapped kernels read them before the last kernel writes the output)
        int si = -1;
        for (int q = i - 1; q >= 0 && q >= i - 32; --q) { if (g->nodes[q] == sr) { si = q; break; } }
        if (si < 0) return false;
        for (int q = si + 1; q < i; ++q) {
            const ggml_tensor * t = g->nodes[q];
            if (ggml_cuda_is_view_or_noop(t) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || t->data == nullptr) continue;
            if (sf_overlap(t, vals)) return false;
        }
        if (sf_overlap(top, full)) return false;
    }
    // d2t strictly increasing and inside the row (v4): checked once per table by a card kernel on this queue that writes its verdict to
    // pinned memory; until the verdict is in, the normal TOP_K runs (graphs are captured again often). v2 copied the table on a new
    // private queue - making a queue at this point put the card in the 14% slower decode state (9.1 vs 8.0 s).
    struct tkm_state { unsigned int * flag = nullptr; };
    static std::unordered_map<const void *, tkm_state> st_map;
    auto it = st_map.find(idx->data);
    if (it == st_map.end()) {
        tkm_state st;
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipHostMalloc((void **) &st.flag, sizeof(unsigned int), hipHostMallocCoherent));
#else
        CUDA_CHECK(cudaMallocHost((void **) &st.flag, sizeof(unsigned int)));
#endif
        *(volatile unsigned int *) st.flag = 0;
        tkm_check_map<<<1, 256, 0, ctx->stream()>>>((const int64_t *) idx->data, (int) m, n, st.flag);
        CUDA_CHECK(cudaGetLastError());
        it = st_map.emplace(idx->data, st).first;
        return false;
    }
    const unsigned int verdict = *(volatile unsigned int *) it->second.flag;
    {
        static bool said = false;
        if (verdict != 0 && !said) {
            said = true;
            GGML_LOG_WARN("daily4b topk_mapped: %lld-word table -> %lld words %s\n", (long long) m, (long long) n,
                          verdict == 1 ? "strictly increasing: the top-k runs over the short rows" : "NOT strictly increasing: normal TOP_K");
        }
    }
    if (verdict != 1) return false;
    int * dst = (int *) top->data;
    if (mode >= 2) {   // check: the normal op into dst, the mapped one into scratch, compared (3: + the last pair printed)
        static int * scratch = nullptr; static size_t cap = 0;
        const size_t need = (size_t) ggml_nelements(top);
        if (cap < need) { if (scratch) { CUDA_CHECK(cudaFree(scratch)); } CUDA_CHECK(cudaMalloc((void **) &scratch, need * sizeof(int))); cap = need; }
        static unsigned long long * bad = nullptr;
        if (bad == nullptr) {
#if defined(GGML_USE_HIP)
            CUDA_CHECK(hipHostMalloc((void **) &bad, sizeof(unsigned long long), hipHostMallocCoherent));
#else
            CUDA_CHECK(cudaMallocHost((void **) &bad, sizeof(unsigned long long)));
#endif
            *(volatile unsigned long long *) bad = 0;
            unsigned long long * pb = bad;
            std::thread([pb] { for (;;) { std::this_thread::sleep_for(std::chrono::seconds(2));
                GGML_LOG_WARN("daily4b topk_mapped check: ids differing so far %llu\n", *(volatile unsigned long long *) pb); } }).detach();
        }
        if (!ggml_cuda_top_k_mapped(*ctx, (const float *) vals->data, (int) m, (const int64_t *) idx->data, (const float *) full->data,
                                    (int) n, (int) nrows, (int) k, scratch)) return false;
        ggml_cuda_op_top_k(*ctx, top);   // v5: after the mapped one - its output may overwrite the 64K rows
        tkm_cmp<<<(int) ((need + 255) / 256), 256, 0, ctx->stream()>>>(dst, scratch, (int) need, bad);
        if (mode == 3) {   // the last pair, for the printer thread
            static int * pair = nullptr;
            if (pair == nullptr) {
#if defined(GGML_USE_HIP)
                CUDA_CHECK(hipHostMalloc((void **) &pair, 2 * 1024 * sizeof(int), hipHostMallocCoherent));
#else
                CUDA_CHECK(cudaMallocHost((void **) &pair, 2 * 1024 * sizeof(int)));
#endif
                memset(pair, 0, 2 * 1024 * sizeof(int));
                int * pp = pair; const int nn = (int) std::min<size_t>(need, 1024); const int kk = (int) k;
                std::thread([pp, nn, kk] { for (;;) { std::this_thread::sleep_for(std::chrono::seconds(3));
                    for (int q = 0; q < nn; ++q) {
                        if (((volatile int *) pp)[q] == ((volatile int *) pp)[1024 + q]) continue;
                        const int r = q / kk; std::string a1, a2;
                        for (int c = 0; c < kk; ++c) { a1 += std::to_string(((volatile int *) pp)[r * kk + c]) + " "; a2 += std::to_string(((volatile int *) pp)[1024 + r * kk + c]) + " "; }
                        GGML_LOG_WARN("daily4b topk_mapped pair: row %d of %d: normal [%s] mapped [%s]\n", r, nn / kk, a1.c_str(), a2.c_str());
                        break;
                    } } }).detach();
            }
            if (need <= 1024) {
                CUDA_CHECK(cudaMemcpyAsync(pair, dst, need * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream()));
                CUDA_CHECK(cudaMemcpyAsync(pair + 1024, scratch, need * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream()));
            }
        }
        return true;
    }
    return ggml_cuda_top_k_mapped(*ctx, (const float *) vals->data, (int) m, (const int64_t *) idx->data, (const float *) full->data,
                                  (int) n, (int) nrows, (int) k, dst);
}

static bool d4b_convstate_skip(ggml_cgraph * cgraph, const int i) {
    static const bool on = getenv("DAILY4B_FUSE_CONVSTATE") && atoi(getenv("DAILY4B_FUSE_CONVSTATE")) == 1;
    static const bool check = getenv("DAILY4B_FUSE_CHECK") && atoi(getenv("DAILY4B_FUSE_CHECK")) == 1;
    const ggml_tensor * g = cgraph->nodes[i];
    if (!on || check || g->op != GGML_OP_GET_ROWS || g->ne[1] != 1) {
        return false;
    }
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 40; ++j) {   // its concat (through the reshape)
        const ggml_tensor * cat = cgraph->nodes[j];
        if (cat->op != GGML_OP_CONCAT || cat->src[0] == nullptr || cat->src[0]->view_src != g) {
            continue;
        }
        g_d4b_tc_dry = true;
        const int r = ggml_cuda_try_tree_conv(nullptr, cgraph, j);
        g_d4b_tc_dry = false;
        return r > 0 && d4b_convstate_direct(cgraph, cat->src[0], cat);
    }
    return false;
}
// daily4b fuse_kernels (DAILY4B_FUSE_GNORM=1): RMS_NORM(x) * w * SILU(z) in one kernel (rms_norm_f32<256, true> + the unary+mul store)
static __global__ void d4b_gnorm(const float * x, const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const float * w, const float * z, const int64_t z_row, const int64_t z_channel, const int64_t z_sample, float * dst, const int ncols,
        const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;
    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;
    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    z   += sample*z_sample + channel*z_channel + row*z_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += 256) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
    for (int col = tid; col < ncols; col += 256) {
        const float t = scale * x[col] * w[col];
        dst[col] = ggml_cuda_op_silu_single(z[col]) * t;
    }
}
static int ggml_cuda_try_gnorm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool on = getenv("DAILY4B_FUSE_GNORM") && atoi(getenv("DAILY4B_FUSE_GNORM")) == 1;
    static const bool check = getenv("DAILY4B_FUSE_CHECK") && atoi(getenv("DAILY4B_FUSE_CHECK")) == 1;
    ggml_tensor * a = cgraph->nodes[i];
    if (!on || a->op != GGML_OP_RMS_NORM || a->type != GGML_TYPE_F32) {
        return 0;
    }
    int idx[4], k = 0;
    const ggml_op want[4] = { GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 10 && k < 4; ++j) {
        const ggml_tensor * nd = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(nd)) {
            continue;
        }
        if (k == 1 && nd->op == GGML_OP_UNARY) {
            idx[k++] = -1;   // daily4b zk_merge: no MUL_MAT here - z was computed earlier (checked below)
        }
        if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || nd->op != want[k]) {
            return 0;
        }
        idx[k++] = j;
    }
    if (k != 4) {
        return 0;
    }
    ggml_tensor * b = cgraph->nodes[idx[0]], * c = idx[1] >= 0 ? cgraph->nodes[idx[1]] : nullptr, * d = cgraph->nodes[idx[2]], * e = cgraph->nodes[idx[3]];
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) { t = t->view_src; } return t; };
    if (c == nullptr) {   // daily4b zk_merge: z must be a MUL_MAT that runs earlier in this graph
        const ggml_tensor * zb = d->src[0] ? base(d->src[0]) : nullptr;
        for (int q = 0; q < i && c == nullptr; ++q) {
            if (cgraph->nodes[q] == zb && zb->op == GGML_OP_MUL_MAT) { c = cgraph->nodes[q]; }
        }
        if (c == nullptr) {
            static int n_miss = 0;
            if (getenv("DAILY4B_GNORM_DEBUG") && n_miss++ < 4) { fprintf(stderr, "gnorm: %s - z (%s) is not a MUL_MAT run earlier\n", a->name, zb ? zb->name : "-"); }
            return 0;
        }
    }
    const ggml_tensor * x = a->src[0], * w = b->src[0] == a ? b->src[1] : nullptr, * zv = d->src[0];
    float eps;
    memcpy(&eps, a->op_params, sizeof(float));
    if (x == nullptr || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || a->ne[0] >= 1024 || w == nullptr || w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || w->ne[0] != a->ne[0] || ggml_nelements(w) != w->ne[0] || !ggml_is_contiguous(a) || b->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, b) || ggml_get_unary_op(d) != GGML_UNARY_OP_SILU || zv == nullptr || base(zv) != c || zv->type != GGML_TYPE_F32 ||
        zv->nb[0] != sizeof(float) || !ggml_are_same_shape(zv, a) || c->src[1] == a || c->src[1] == b || base(c->src[1]) == a || base(c->src[1]) == b ||
        !((e->src[0] == b && e->src[1] == d) || (e->src[0] == d && e->src[1] == b)) || e->type != GGML_TYPE_F32 || !ggml_is_contiguous(e) ||
        !ggml_are_same_shape(e, a) || a->ne[3] != 1) {
        return 0;
    }
    for (int q = i + 1; q < cgraph->n_nodes; ++q) {   // the norm, its product and the silu are read only inside the run
        const ggml_tensor * nd = cgraph->nodes[q];
        for (int sidx = 0; sidx < GGML_MAX_SRC; ++sidx) {
            const ggml_tensor * src = nd->src[sidx];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * bb = base(src);
            if ((bb == a || bb == b || bb == d) && q > idx[3]) {
                return 0;
            }
        }
    }
    cudaStream_t stream = cuda_ctx->stream();
    {
        static int n_ok = 0;
        if (getenv("DAILY4B_GNORM_DEBUG") && n_ok++ < 6) { fprintf(stderr, "gnorm fused: %s, z %s %s\n", a->name, c->name, idx[1] >= 0 ? "here" : "computed earlier"); }
    }
    if (idx[1] >= 0) {
        GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, c));   // z (independent of the norm) first; zk_merge: computed earlier
    }
    const dim3 blocks(a->ne[1], a->ne[2], a->ne[3]);
    auto launch_gn = [&](float * out) {
        d4b_gnorm<<<blocks, 256, 32 * sizeof(float), stream>>>((const float *) x->data, x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
            x->nb[3] / sizeof(float), (const float *) w->data, (const float *) zv->data, zv->nb[1] / sizeof(float), zv->nb[2] / sizeof(float),
            zv->nb[3] / sizeof(float), out, (int) a->ne[0], eps);
    };
    if (!check) {
        launch_gn((float *) e->data);
        CUDA_CHECK(cudaGetLastError());
        return idx[3] - i;
    }
    static float * scratch = nullptr; static size_t scap = 0;
    const size_t need = (size_t) ggml_nelements(e);
    if (scap < need) {
        if (scratch) { CUDA_CHECK(cudaFree(scratch)); }
        CUDA_CHECK(cudaMalloc((void **) &scratch, need * sizeof(float))); scap = need;
    }
    if (g_d4b_fuse_bad == nullptr) {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipHostMalloc((void **) &g_d4b_fuse_bad, sizeof(unsigned long long), hipHostMallocCoherent));
#else
        CUDA_CHECK(cudaMallocHost((void **) &g_d4b_fuse_bad, sizeof(unsigned long long)));
#endif
        *(volatile unsigned long long *) g_d4b_fuse_bad = 0;
    }
    launch_gn(scratch);
    CUDA_CHECK(cudaGetLastError());
    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, a));
    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, b));
    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, d));
    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, e));
    d4b_cmp_bits<<<64, 256, 0, stream>>>((const uint32_t *) e->data, (const uint32_t *) scratch, (int64_t) need, g_d4b_fuse_bad);
    CUDA_CHECK(cudaGetLastError());
    return idx[3] - i;
}

#ifndef CODEX_GUESS_EXPAND_BITS_H
#define CODEX_GUESS_EXPAND_BITS_H
#include <stdint.h>
#if defined(__HIPCC__) || defined(__CUDACC__)
#define CA_EXPAND_HD __host__ __device__
#else
#define CA_EXPAND_HD
#endif
// Raw-word copy deliberately preserves NaN payloads, signed zero and infinities.
CA_EXPAND_HD static inline uint32_t ca_expand_value_bits(const uint32_t * compact, int32_t idx) {
    return idx >= 0 ? compact[idx] : UINT32_C(0xff800000);
}
#undef CA_EXPAND_HD
#endif



// codex_r4 compact helper selection. Raw-logit omission requires the immutable llama-side contract.
static int ca_tail_mode() {
    static const int m=[] { const char *v=getenv("DAILY4B_GUESS_FULL"); return v?atoi(v):0; }();
    return m==1 || m==2 ? m:0;
}
void ca_guess_full_cuda(ggml_backend_cuda_context &, const float *, const int64_t *, const int32_t *,
                       int32_t *, float *, int, int, int, int);

// codex_guess_expand: replace only helper FILL(-inf)+SET_ROWS, not TOP_K.
static int ca_expand_mode() {
    static const int mode = [] { const char * v = getenv("DAILY4B_GUESS_EXPAND"); return v ? atoi(v) : 0; }();
    return mode == 1 || mode == 2 ? mode : 0;
}
struct ca_expand_match {
    ggml_tensor * fill = nullptr, * rows = nullptr;
    const ggml_tensor * vals = nullptr, * ids = nullptr, * map = nullptr;
    int last = -1, n = 0, m = 0, nr = 0;
};
struct ca_expand_state {
    const ggml_tensor * map = nullptr;
    const void * data = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    int n = 0, m = 0;
    bool valid = false;
    int32_t * inverse = nullptr;
    uint32_t * scratch = nullptr;
    int32_t * tail_ids = nullptr;
    uint32_t * tail_vals = nullptr;
    unsigned long long * tail_counts = nullptr;
    unsigned long long * counts = nullptr; // differing bits-as-words, words compared, executions
};
static std::unordered_map<ggml_backend_cuda_context *, std::vector<ca_expand_state>> ca_expand_states;

static bool ca_expand_match_node(ggml_cgraph * g, const int i, ca_expand_match & m) {
    ggml_tensor * f = g->nodes[i];
    if (f->op != GGML_OP_FILL || f->type != GGML_TYPE_F32 || !f->data ||
        !ggml_is_contiguous(f) || f->ne[0] != 1 || f->ne[1] != 248320 ||
        f->ne[2] < 1 || f->ne[2] > 16 || f->ne[3] != 1) return false;
    uint32_t fill_bits; memcpy(&fill_bits, f->op_params, sizeof(fill_bits));
    if (fill_bits != 0xff800000u) return false;
    int j = i + 1;
    while (j < g->n_nodes && j <= i + 8 && ggml_cuda_is_view_or_noop(g->nodes[j])) ++j;
    if (j >= g->n_nodes || j > i + 8) return false;
    ggml_tensor * sr = g->nodes[j];
    if (sr->op != GGML_OP_SET_ROWS || !(sr->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        sr->type != GGML_TYPE_F32 || sr->data != f->data || !ggml_is_contiguous(sr) ||
        ggml_nelements(sr) != ggml_nelements(f) || sf_base(sr->src[2]) != f) return false;
    const ggml_tensor * v = sr->src[0], * ids = sr->src[1];
    if (!v || !ids || !v->data || !ids->data || v->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I64 ||
        !ggml_is_contiguous(v) || !ggml_is_contiguous(ids) ||
        v->ne[0] != 1 || v->ne[1] != 65536 || v->ne[2] != f->ne[2] || v->ne[3] != 1 ||
        ids->ne[0] != v->ne[1] || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    const ggml_tensor * map = sf_base(ids);
    if (!map || !map->data || map->data != ids->data || !map->buffer ||
        ggml_backend_buffer_is_host(map->buffer) ||
        ggml_backend_buffer_get_usage(map->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        strcmp(map->name, "d2t") != 0 || ggml_nelements(map) != v->ne[1]) return false;
    if (sf_overlap(f, v) || sf_overlap(f, ids)) return false;
    m.fill = f; m.rows = sr; m.vals = v; m.ids = ids; m.map = map;
    m.last = j; m.n = (int) f->ne[1]; m.m = (int) v->ne[1]; m.nr = (int) f->ne[2];
    return true;
}
static ca_expand_state * ca_expand_find(ggml_backend_cuda_context * ctx, const ca_expand_match & m) {
    auto it = ca_expand_states.find(ctx);
    if (it == ca_expand_states.end()) return nullptr;
    for (auto & s : it->second)
        if (s.map == m.map && s.data == m.map->data && s.buffer == m.map->buffer && s.n == m.n && s.m == m.m) return &s;
    return nullptr;
}
static void ca_expand_report(ggml_backend_cuda_context * ctx) {
    auto it = ca_expand_states.find(ctx);
    if (it == ca_expand_states.end()) return;
    for (const auto & s : it->second) {
        if (s.tail_counts) {
            const volatile unsigned long long *p=s.tail_counts;
            GGML_LOG_WARN("daily4b guess_full check: %llu id_diff %llu value_diff %llu full_diff / %llu ids %llu values %llu full %llu runs\n",
                          p[0],p[1],p[2],p[3],p[4],p[5],p[6]);
        }
        if (!s.counts) continue;
        const volatile unsigned long long * p = s.counts;
        GGML_LOG_WARN("daily4b guess_expand check: %llu words differ / %llu compared, %llu executions (async snapshot)\n",
                       p[0], p[1], p[2]);
    }
}
// Called outside graph capture. Immutable WEIGHTS d2t is validated/copied ONCE per backend/map.
// Caches live through all graph replays and are removed when their owning backend is destroyed.
static void ca_expand_prepare(ggml_backend_cuda_context * ctx, ggml_cgraph * g) {
    if ((!ca_expand_mode() && !ca_tail_mode()) || g->n_nodes > 512) return;
    for (int i = 0; i < g->n_nodes; ++i) {
        ca_expand_match m;
        if (!ca_expand_match_node(g, i, m) || ca_expand_find(ctx, m)) continue;
        ca_expand_state s;
        s.map = m.map; s.data = m.map->data; s.buffer = m.map->buffer; s.n = m.n; s.m = m.m;
        std::vector<int64_t> host_map(m.m);
        CUDA_CHECK(cudaMemcpyAsync(host_map.data(), m.ids->data, m.m * sizeof(int64_t), cudaMemcpyDeviceToHost, ctx->stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
        std::vector<int32_t> inverse(m.n, -1);
        s.valid = true;
        for (int j = 0; j < m.m; ++j) {
            const int64_t t = host_map[j];
            if (t < 0 || t >= m.n || (j && host_map[j - 1] >= t)) { s.valid = false; break; }
            inverse[(size_t) t] = j;
        }
        if (s.valid) {
            CUDA_CHECK(cudaMalloc((void **) &s.inverse, m.n * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpyAsync(s.inverse, inverse.data(), m.n * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream()));
            if (ca_expand_mode() == 2) {
                CUDA_CHECK(cudaMalloc((void **) &s.scratch, (size_t) m.n * 16 * sizeof(uint32_t)));
#if defined(GGML_USE_HIP)
                CUDA_CHECK(hipHostMalloc((void **) &s.counts, 3 * sizeof(unsigned long long), hipHostMallocCoherent));
#else
                CUDA_CHECK(cudaMallocHost((void **) &s.counts, 3 * sizeof(unsigned long long)));
#endif
                s.counts[0] = s.counts[1] = s.counts[2] = 0;
            }
            if (ca_tail_mode()==2) {
                CUDA_CHECK(cudaMalloc((void **)&s.tail_ids,16*128*sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc((void **)&s.tail_vals,16*128*sizeof(uint32_t)));
                CUDA_CHECK(hipHostMalloc((void **)&s.tail_counts,7*sizeof(unsigned long long),hipHostMallocCoherent));
                for (int j=0;j<7;++j) s.tail_counts[j]=0;
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx->stream())); // upload source vectors remain alive until here
        }
        ca_expand_states[ctx].push_back(s);
        GGML_LOG_WARN("daily4b guess_expand: d2t %s, mode=%d; one-time initialization, original top-k unchanged\n",
                       s.valid ? "validated; single-pass expansion enabled" : "invalid; ORIGINAL PATH", ca_expand_mode());
    }
}
static void ca_expand_release(ggml_backend_cuda_context * ctx) {
    auto it = ca_expand_states.find(ctx);
    if (it == ca_expand_states.end()) return;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream())); // helper stream teardown; do not wait on unrelated prequeued target streams
    ca_expand_report(ctx);
    for (auto & s : it->second) {
        if (s.tail_ids) CUDA_CHECK(cudaFree(s.tail_ids));
        if (s.tail_vals) CUDA_CHECK(cudaFree(s.tail_vals));
        if (s.tail_counts) CUDA_CHECK(cudaFreeHost(s.tail_counts));
        if (s.inverse) CUDA_CHECK(cudaFree(s.inverse));
        if (s.scratch) CUDA_CHECK(cudaFree(s.scratch));
        if (s.counts) CUDA_CHECK(cudaFreeHost(s.counts));
    }
    ca_expand_states.erase(it);
}
static __global__ void ca_expand_kernel(const uint32_t * src, const int32_t * inverse,
                                        uint32_t * dst, const int n, const int m) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n) dst[(size_t) blockIdx.y * n + col] =
        ca_expand_value_bits(src + (size_t) blockIdx.y * m, inverse[col]);
}
static __global__ void ca_expand_cmp(const uint32_t * a, const uint32_t * b,
                                     const int n, unsigned long long * counts) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && a[j] != b[j]) atomicAdd(counts, 1ULL);
    if (j == 0) {
        atomicAdd(counts + 1, (unsigned long long) n);
        atomicAdd(counts + 2, 1ULL);
    }
}
static int ggml_cuda_try_ca_expand(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    if (!ca_expand_mode()) return 0;
    ca_expand_match m;
    if (!ca_expand_match_node(g, i, m)) return 0;
    ca_expand_state * s = ca_expand_find(ctx, m);
    if (!s || !s->valid) return 0;
    const bool compare = ca_expand_mode() == 2;
    uint32_t * out = compare ? s->scratch : (uint32_t *) m.rows->data;
    ca_expand_kernel<<<dim3((m.n + 255) / 256, m.nr), 256, 0, ctx->stream()>>>(
        (const uint32_t *) m.vals->data, s->inverse, out, m.n, m.m);
    CUDA_CHECK(cudaGetLastError());
    if (compare) { // candidate scratch; reference remains model output
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx, m.fill));
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx, m.rows));
        const int n = m.n * m.nr;
        ca_expand_cmp<<<(n + 255) / 256, 256, 0, ctx->stream()>>>(
            s->scratch, (const uint32_t *) m.rows->data, n, s->counts);
        CUDA_CHECK(cudaGetLastError());
    }
    return m.last - i + 1;
}


static __global__ void ca_tail_cmp(const int *ids,const uint32_t *vals,const uint32_t *full,
                                  const int *ri,const uint32_t *rv,const uint32_t *rf,
                                  int nk,int nf,unsigned long long *c) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<nk) { if(ids[j]!=ri[j])atomicAdd(c,1ULL); if(vals[j]!=rv[j])atomicAdd(c+1,1ULL); }
    if(j<nf && full[j]!=rf[j])atomicAdd(c+2,1ULL);
    if(j==0) {atomicAdd(c+3,(unsigned long long)nk);atomicAdd(c+4,(unsigned long long)nk);
              atomicAdd(c+5,(unsigned long long)nf);atomicAdd(c+6,1ULL);}
}
static int ca_tail_next(ggml_cgraph *g,int at) {
    for(++at;at<g->n_nodes && ggml_cuda_is_view_or_noop(g->nodes[at]);++at) {}
    return at;
}
static int ggml_cuda_try_ca_tail(ggml_backend_cuda_context *ctx,ggml_cgraph *g,int i) {
    if(!ca_tail_mode() || g->n_nodes>512) return 0;
    ca_expand_match m;
    if(!ca_expand_match_node(g,i,m)) return 0;
    if ((uintptr_t)m.vals->data % 16) return 0; // float4 input; 65536*4 row stride is aligned
    ca_expand_state *s=ca_expand_find(ctx,m);
    if(!s || !s->valid) return 0;
    int ti=ca_tail_next(g,m.last);
    if(ti>=g->n_nodes) return 0;
    ggml_tensor *t=g->nodes[ti], *x=t->src[0];
    if(t->op!=GGML_OP_TOP_K || t->type!=GGML_TYPE_I32 || !t->data || !ggml_is_contiguous(t) ||
       !x || x->type!=GGML_TYPE_F32 || x->data!=m.rows->data || !ggml_is_contiguous(x) ||
       x->ne[0]!=m.n || ggml_nelements(x)!=int64_t(m.n)*m.nr ||
       t->ne[0]!=10 || ggml_nelements(t)!=int64_t(10)*m.nr) return 0;
    int vi=ca_tail_next(g,ti);
    if(vi>=g->n_nodes) return 0;
    ggml_tensor *v=g->nodes[vi];
    if(v->op!=GGML_OP_GET_ROWS || v->type!=GGML_TYPE_F32 || !v->data || !ggml_is_contiguous(v) ||
       !v->src[0] || !v->src[1] || v->src[0]->data!=m.rows->data || v->src[1]->data!=t->data ||
       v->src[0]->type!=GGML_TYPE_F32 || v->src[1]->type!=GGML_TYPE_I32 ||
       v->src[0]->ne[0]!=1 || v->src[0]->ne[1]!=m.n || v->src[0]->ne[2]!=m.nr ||
       !ggml_is_contiguous(v->src[0]) || !ggml_is_contiguous(v->src[1]) ||
       ggml_nelements(v)!=ggml_nelements(t) || v->ne[0]!=1) return 0;
    // No skipped compute nodes; any later consumers retain original full logits and top-k outputs.
    if(sf_overlap(t,m.fill) || sf_overlap(v,m.fill) || sf_overlap(t,v) ||
       sf_overlap(t,m.ids) || sf_overlap(v,m.ids)) return 0;

    // Never infer absence of consumers from a reused physical address. Check
    // logical view ancestry, including graph outputs, before skipping writes.
    if(m.fill->op_params[1]!=0x43475431) return 0;
    const ggml_tensor *compact_base=sf_base(m.vals);
    const ggml_tensor *full_base=sf_base(m.fill);
    if(!(compact_base->flags & GGML_TENSOR_FLAG_OUTPUT)) return 0;
    if(sf_overlap(t,m.vals) || sf_overlap(v,m.vals)) return 0;
    for(int q=0;q<g->n_nodes;++q) {
        const ggml_tensor *z=g->nodes[q];
        if(sf_base(z)==full_base && (z->flags & GGML_TENSOR_FLAG_OUTPUT)) return 0;
        if(ggml_cuda_is_view_or_noop(z) || z==m.fill || z==m.rows || z==t || z==v) continue;
        for(int j=0;j<GGML_MAX_SRC;++j)
            if(z->src[j] && sf_base(z->src[j])==full_base) return 0;
    }
    bool cmp=ca_tail_mode()==2;
    int32_t *ids=cmp?s->tail_ids:(int32_t *)t->data;
    float *values=(float *)(cmp?s->tail_vals:(uint32_t *)v->data);
    ca_guess_full_cuda(*ctx,(const float *)m.vals->data,(const int64_t *)m.ids->data,s->inverse,
                       ids,values,m.n,m.m,m.nr,(int)t->ne[0]);
    if(cmp) {
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx,m.fill));
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx,m.rows));
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx,t));
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx,v));
        int nk=10*m.nr,nf=0;
        ca_tail_cmp<<<(nk+255)/256,256,0,ctx->stream()>>>(ids,(const uint32_t *)values,nullptr,
            (const int *)t->data,(const uint32_t *)v->data,(const uint32_t *)m.rows->data,nk,nf,s->tail_counts);
    }
    static bool said=false;
    if(!said){said=true;GGML_LOG_WARN("daily4b guess_full MATCH mode=%d rows=%d k=10; raw output omitted; pinned compact V2 selection\\n",ca_tail_mode(),m.nr);}
    return vi-i+1;
}

// ---- daily4b lmhead_max (DAILY4B_LMHEAD_MAX=1): the lm head writes per-16-row key maxima, its TOP_K starts from them ----
void ggml_cuda_dqw_lm_max_arm(uint64_t * gmax, const ggml_tensor * dst);
bool ggml_cuda_dqw_lm_max_take();
bool ggml_cuda_top_k_from_gmax(ggml_backend_cuda_context & ctx, const float * src, const uint64_t * gmax, int nblk, int ncols, int nrows, int k, int * dst);
static bool d4b_lmmax_on() {
    static const bool on = [] { const char * e = getenv("DAILY4B_LMHEAD_MAX"); return e && atoi(e) == 1; }();
    return on;
}
static int ggml_cuda_try_lmhead_max(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    if (!d4b_lmmax_on()) return 0;
    ggml_tensor * mm = g->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || !mm->data || !ggml_is_contiguous(mm)) return 0;
    const ggml_tensor * w = mm->src[0], * y = mm->src[1];
    if (!w || !y || w->ne[1] < 100000 || w->ne[2] != 1 || w->ne[3] != 1 || y->ne[1] < 2 || y->ne[1] > 16 || y->ne[2] != 1 || y->ne[3] != 1 ||
        mm->ne[0] != w->ne[1] || mm->ne[1] != y->ne[1]) return 0;
    int j = i + 1;
    while (j < g->n_nodes && ggml_cuda_is_view_or_noop(g->nodes[j])) ++j;
    if (j >= g->n_nodes) return 0;
    ggml_tensor * tk = g->nodes[j];
    const ggml_tensor * x = tk->src[0];
    if (tk->op != GGML_OP_TOP_K || tk->type != GGML_TYPE_I32 || !tk->data || !ggml_is_contiguous(tk) || !x || x->data != mm->data ||
        x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != mm->ne[0] || ggml_nrows(x) != mm->ne[1] ||
        tk->ne[0] < 1 || tk->ne[0] > 128 || ggml_nrows(tk) != mm->ne[1]) return 0;
    const int nblk = (int) ((w->ne[1] + 15) / 16);
    ggml_cuda_pool_alloc<uint64_t> gm(ctx->pool(), (size_t) mm->ne[1] * nblk);
    ggml_cuda_dqw_lm_max_arm(gm.get(), mm);
    GGML_ASSERT(ggml_cuda_compute_forward(*ctx, mm));
    const bool took = ggml_cuda_dqw_lm_max_take();
    const bool done = took && ggml_cuda_top_k_from_gmax(*ctx, (const float *) mm->data, gm.get(), nblk, (int) mm->ne[0], (int) mm->ne[1],
                                                         (int) tk->ne[0], (int *) tk->data);
    if (!done) {
        GGML_ASSERT(ggml_cuda_compute_forward(*ctx, tk));   // the normal TOP_K
    }
    {
        static int n_said = 0;
        if (n_said < 2 && getenv("DAILY4B_LMHEAD_MAX_DEBUG")) { ++n_said; GGML_LOG_WARN("daily4b lmhead_max: %s [%lld x %lld] -> TOP_K k %lld: %s\n", mm->name,
            (long long) mm->ne[0], (long long) mm->ne[1], (long long) tk->ne[0], done ? "from the matmul's maxima" : (took ? "top-k declined" : "matmul not armed")); }
    }
    return j - i + 1;
}

// ---- daily4b attn_fuse (DAILY4B_ATTN_PREP=1): an attention layer's q / v / k preparation + its K / V cache rows in two launches ----
bool ggml_cuda_sf_norm_rope_hd_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * xa, const ggml_tensor * wa, ggml_tensor * ra, float ea,
                                    ggml_tensor * ha, const ggml_tensor * xb, const ggml_tensor * wb, ggml_tensor * rb, float eb, ggml_tensor * hb);
void ggml_cuda_sf_set_rows_q8_0_pair_vhd(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, const float * hv_base,
                                         const float * raw_base);
static int ap_mode() {
    static const int m = [] { const char * v = getenv("DAILY4B_ATTN_PREP"); return v ? atoi(v) : 0; }();
    return m;
}
struct ap_chain { ggml_tensor * nrm = nullptr, * mul = nullptr, * rope = nullptr, * mm = nullptr; const ggml_tensor * x = nullptr, * wt = nullptr;
                  float eps = 0.0f; int j3 = -1; };
// sf_try_norm_rope's matching + its hd_fold conditions, without launching; the rotated rows may sit exactly on x (same contiguous block)
static bool ap_chain_at(ggml_cgraph * g, const int i, ap_chain & c) {
    ggml_tensor * nrm = g->nodes[i];
    if (nrm->op != GGML_OP_RMS_NORM) return false;
    const ggml_tensor * x = nrm->src[0];
    if (nrm->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || nrm->ne[0] >= 1024 || nrm->ne[0] % 2 != 0) return false;
    const int j1 = sf_next(g, i);
    if (j1 < 0) return false;
    ggml_tensor * mul = g->nodes[j1];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, nrm)) return false;
    const ggml_tensor * wt = mul->src[0] == nrm ? mul->src[1] : (mul->src[1] == nrm ? mul->src[0] : nullptr);
    if (!wt || wt == nrm || wt->type != GGML_TYPE_F32 || !ggml_is_contiguous(wt) || ggml_nelements(wt) != nrm->ne[0]) return false;
    const int j2 = sf_next(g, j1);
    if (j2 < 0) return false;
    ggml_tensor * rope = g->nodes[j2];
    if (rope->op != GGML_OP_ROPE || rope->src[0] != mul || rope->type != GGML_TYPE_F32 || !ggml_are_same_shape(rope, mul)
            || rope->nb[0] != sizeof(float) || !rope->src[1] || rope->src[1]->type != GGML_TYPE_I32) return false;
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (!(mode & GGML_ROPE_TYPE_MROPE) || mode == GGML_ROPE_TYPE_VISION || n_offs != 0 || n_dims % 2 != 0 || n_dims > nrm->ne[0]) return false;
    if (rope->src[2] && (rope->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope->src[2]))) return false;
    if (!sf_used_only_in(g, i, i + 1, j2) || !sf_used_only_in(g, j1, j1 + 1, j2)) return false;
    if (!sf_out_ok(rope, x, false) || !sf_out_ok(rope, wt, false) || !sf_out_ok(rope, rope->src[1], false)) return false;
    const int j3 = sf_next(g, j2);
    ggml_tensor * mm = j3 >= 0 ? g->nodes[j3] : nullptr;
    const ggml_tensor * b = mm && mm->op == GGML_OP_MUL_MAT ? mm->src[1] : nullptr;
    if (!(b && ggml_cuda_op_mul_mat_use_fwht(mm) && b->type == GGML_TYPE_F32 && (b == rope || b->view_src == rope) &&
          b->data == rope->data && b->ne[0] == rope->ne[0] && rope->ne[0] == 256 && ggml_is_contiguous(rope) &&
          ggml_nelements(b) == ggml_nelements(rope) && mm->type == GGML_TYPE_F32 && mm->data != nullptr &&
          sf_used_only_in(g, j2, j2 + 1, j3) && sf_views_inside(g, rope, j2, j3) &&
          sf_out_ok(mm, x, true) && sf_out_ok(mm, wt, false) && sf_out_ok(mm, rope->src[1], false) &&
          (rope->src[2] == nullptr || sf_out_ok(mm, rope->src[2], false)))) return false;
    c.nrm = nrm; c.mul = mul; c.rope = rope; c.mm = mm; c.x = x; c.wt = wt; c.j3 = j3;
    memcpy(&c.eps, nrm->op_params, sizeof(float));
    return true;
}
static int ggml_cuda_try_attn_prep(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    if (ap_mode() != 1 || !(hd_mask() & 1) || g->nodes[i]->op != GGML_OP_RMS_NORM) return 0;
    ap_chain q, k;
    if (!ap_chain_at(g, i, q)) return 0;
    static const bool ap_dbg = getenv("DAILY4B_ATTN_PREP_DEBUG") != nullptr;
    static int ap_seen[8] = { 0 }; static int ap_nseen = 0;
    const long long ap_rows = (long long) ggml_nrows(q.mm);
    bool ap_first = false;
    if (ap_dbg) { bool f = false; for (int z = 0; z < ap_nseen; ++z) f |= ap_seen[z] == (int) ap_rows; if (!f && ap_nseen < 8) { ap_seen[ap_nseen++] = (int) ap_rows; ap_first = true; } }
    auto ap_why = [&](const char * w) { if (ap_first) { fprintf(stderr, "attn_prep: q rows %lld: no (%s)\n", ap_rows, w); fflush(stderr); } return 0; };
    const int iv = sf_next(g, q.j3);
    if (iv < 0) return ap_why("v node");
    ggml_tensor * hv = g->nodes[iv];
    const ggml_tensor * rawv = hv->op == GGML_OP_MUL_MAT ? hv->src[1] : nullptr;
    if (!rawv || !ggml_cuda_op_mul_mat_use_fwht(hv) || rawv->type != GGML_TYPE_F32 || rawv->ne[0] != 64 || !ggml_is_contiguous(rawv) ||
        !ggml_is_contiguous(hv) || hv->data == nullptr || rawv->data == nullptr || ggml_nelements(hv) != ggml_nelements(rawv)) return ap_why("v rotation shape");
    const int ik = sf_next(g, iv);
    if (ik < 0 || !ap_chain_at(g, ik, k)) return ap_why("k chain");
    const int isk = sf_next(g, k.j3);
    const int isv = isk >= 0 ? sf_next(g, isk) : -1;
    if (isv < 0) return ap_why("set_rows nodes");
    ggml_tensor * sk = g->nodes[isk], * sv = g->nodes[isv];
    if (sk->op != GGML_OP_SET_ROWS || sv->op != GGML_OP_SET_ROWS || !ggml_cuda_sf_set_rows_ok(sk) || !ggml_cuda_sf_set_rows_ok(sv)) return ap_why("set_rows kind");
    const ggml_tensor * ks = sk->src[0], * vs = sv->src[0];
    if (sf_base(ks) != k.mm || sf_base(vs) != hv || vs->data != hv->data || !ggml_is_contiguous(vs) || ggml_nelements(vs) != ggml_nelements(hv)) return ap_why("set_rows sources");
    // V's rotation is read only by its SET_ROWS (through views); k's only by its SET_ROWS
    if (!sf_used_only_in(g, iv, iv + 1, isv) || !sf_views_inside(g, hv, iv, isv)) return ap_why("v uses");
    if (!sf_used_only_in(g, k.j3, k.j3 + 1, isk) || !sf_views_inside(g, k.mm, k.j3, isk)) return ap_why("k uses");
    // the new order writes q's and k's rows before raw V / the indices are read and while the other chain still reads its input
    const ggml_tensor * outs[2] = { q.mm, k.mm };
    for (const ggml_tensor * o : outs) {
        if (sf_overlap(o, rawv) || sf_overlap(o, sk->src[1]) || sf_overlap(o, sv->src[1])) return ap_why("q/k out overlaps raw v / indices");
    }
    if (sf_overlap(q.mm, k.mm) || sf_overlap(q.mm, k.x) || sf_overlap(q.mm, k.wt) || sf_overlap(q.mm, k.rope->src[1]) ||
        (k.rope->src[2] && sf_overlap(q.mm, k.rope->src[2]))) return ap_why("q out overlaps k inputs");
    if (sf_overlap(k.mm, q.x) || sf_overlap(k.mm, q.wt) || sf_overlap(k.mm, q.rope->src[1]) || (q.rope->src[2] && sf_overlap(k.mm, q.rope->src[2]))) return ap_why("k out overlaps q inputs");
    if (!ggml_cuda_sf_norm_rope_hd_pair(*ctx, q.x, q.wt, q.rope, q.eps, q.mm, k.x, k.wt, k.rope, k.eps, k.mm)) return ap_why("pair launch declined");
    ggml_cuda_sf_set_rows_q8_0_pair_vhd(*ctx, sk, sv, (const float *) hv->data, (const float *) rawv->data);
    CUDA_CHECK(cudaGetLastError());
    {
        static int n_said = 0;
        if (ap_first) { ++n_said; fprintf(stderr, "attn_prep: %s + %s + %s -> 2 launches (q rows %lld, k rows %lld, v rows %lld)\n",
            q.mm->name, hv->name, k.mm->name, (long long) ggml_nrows(q.mm), (long long) ggml_nrows(k.mm), (long long) ggml_nrows(hv)); fflush(stderr); }
    }
    return isv - i + 1;
}

// engine cont_fold (2026-11-26, Bonsai; DAILY4B_CONT_FOLD=1): CONT(strided view of t) -> RESHAPE -> MUL(signs) -> RESHAPE -> 1024-wide FWHT, the
// CONT / MUL / reshapes read by the next node only: the FWHT gathers t through the view and applies the signs (same values: CONT is a copy, x * (+-1)
// exact). Nodes i..i+3 skipped (return 3: the loop adds 1); the FWHT node runs normally with the arm.
static int d4b_contfold_node(ggml_cgraph * g, const int i) {
    static const bool on = [] { const char * v = getenv("DAILY4B_CONT_FOLD"); return v && atoi(v) == 1; }();
    if (!on || i + 4 >= g->n_nodes) return 0;
    const ggml_tensor * c = g->nodes[i], * r1 = g->nodes[i + 1], * m = g->nodes[i + 2], * r2 = g->nodes[i + 3], * f = g->nodes[i + 4];
    if (c->op != GGML_OP_CONT || r1->op != GGML_OP_RESHAPE || m->op != GGML_OP_MUL || r2->op != GGML_OP_RESHAPE) return 0;
    const ggml_tensor * v = c->src[0];
    if (v == nullptr || v->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) || v->data == nullptr || v->nb[0] != sizeof(float)) return 0;
    if (r1->src[0] != c || m->src[0] != r1 || r2->src[0] != m || f->src[1] != r2) return 0;
    if (!ggml_cuda_op_mul_mat_use_fwht(f) || (f->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || f->data == nullptr) return 0;
    if (r2->type != GGML_TYPE_F32 || r2->ne[0] != 1024 || !ggml_is_contiguous(r2)) return 0;
    const ggml_tensor * s = m->src[1];
    if (s == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->data == nullptr || s->ne[0] != m->ne[0] || ggml_nelements(s) != s->ne[0]) return 0;
    if (m->type != GGML_TYPE_F32 || !ggml_is_contiguous(m) || !ggml_is_contiguous(r1) || !ggml_are_same_shape(r1, m) || m->ne[0] % 1024 != 0 || m->view_src) return 0;
    if ((c->flags | r1->flags | m->flags | r2->flags) & GGML_TENSOR_FLAG_OUTPUT) return 0;
    if (ggml_node_get_use_count(g, i) != 1 || ggml_node_get_use_count(g, i + 1) != 1 || ggml_node_get_use_count(g, i + 2) != 1 ||
        ggml_node_get_use_count(g, i + 3) != 1) return 0;
    if (ggml_nelements(v) != ggml_nelements(c) || v->ne[0] < 1 || v->ne[1] < 1 || v->ne[2] < 1) return 0;
    const ggml_tensor * vb = v; while (vb->view_src) { vb = vb->view_src; }
    {   // the FWHT writes f while gathering from vb (whose life ended at the skipped CONT for the allocator): no shared bytes at all
        const char * ab = (const char *) f->data, * bb = (const char *) vb->data;
        if (bb == nullptr || (ab < bb + ggml_nbytes(vb) && bb < ab + ggml_nbytes(f))) return 0;
    }
    d4b_fs_dst = f; d4b_fs_x = (const float *) v->data; d4b_fs_s = (const float *) s->data; d4b_fs_len = (int) m->ne[0];
    d4b_cf_g = { (const float *) v->data, (int) v->ne[0], (int) v->ne[1], (int) v->ne[2],
                 (long long) (v->nb[1] / sizeof(float)), (long long) (v->nb[2] / sizeof(float)), (long long) (v->nb[3] / sizeof(float)) };
    d4b_cf_armed = true;
    static long long n_cf = 0;
    if (++n_cf == 1) { GGML_LOG_WARN("engine cont_fold: first fused (%s, view %lldx%lldx%lldx%lld)\n", c->name, (long long) v->ne[0], (long long) v->ne[1], (long long) v->ne[2], (long long) v->ne[3]); }
    return 3;   // nodes i..i+3 skipped (the loop steps past them); the FWHT (i + 4) runs next with the arm
}

// engine fwht_signs: node i = MUL(x, signs) -> RESHAPE -> 1024-wide FWHT MUL_MAT, the MUL and the reshape read by the next node only:
// skip the MUL, the FWHT applies the signs on load (see d4b_fs_dst)
static bool d4b_fsign_node(ggml_cgraph * g, const int i) {
    static const bool on = [] { const char * v = getenv("DAILY4B_FWHT_SIGNS"); return v && atoi(v) == 1; }();
    if (!on || i + 2 >= g->n_nodes) return false;
    const ggml_tensor * m = g->nodes[i];
    if (m->op != GGML_OP_MUL || m->type != GGML_TYPE_F32) return false;
    const ggml_tensor * x = m->src[0], * s = m->src[1];
    if (x == nullptr || s == nullptr || x->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || x->data == nullptr || s->data == nullptr) return false;
    if (!ggml_is_contiguous(m) || !ggml_is_contiguous(x) || !ggml_is_contiguous(s) || !ggml_are_same_shape(x, m)) return false;
    if (s->ne[0] != m->ne[0] || ggml_nelements(s) != s->ne[0] || m->ne[0] % 1024 != 0) return false;
    if (m->view_src != nullptr) return false;   // critic 11-26: an in-place MUL changes x for its later readers
    const ggml_tensor * rs = g->nodes[i + 1], * f = g->nodes[i + 2];
    if ((m->flags & GGML_TENSOR_FLAG_OUTPUT) || (rs->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;   // critic 11-26: callbacks read them
    {   // critic 11-26: x's life ended at the skipped MUL for the allocator - f may sit on x: only the exact same place is safe (row-local)
        const char * xb = (const char *) x->data, * fb = (const char *) f->data;
        const size_t xn = ggml_nbytes(x), fn = ggml_nbytes(f);
        if (fb == nullptr || (fb < xb + xn && xb < fb + fn && !(fb == xb && fn == xn))) return false;
    }
    if (rs->op != GGML_OP_RESHAPE || rs->src[0] != m || rs->type != GGML_TYPE_F32 || rs->ne[0] != 1024 || !ggml_is_contiguous(rs)) return false;
    if (!ggml_cuda_op_mul_mat_use_fwht(f) || f->src[1] != rs || (f->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
    if (ggml_node_get_use_count(g, i) != 1 || ggml_node_get_use_count(g, i + 1) != 1) return false;
    d4b_fs_dst = f; d4b_fs_x = (const float *) x->data; d4b_fs_s = (const float *) s->data; d4b_fs_len = (int) m->ne[0];
    static long long n_fs = 0;
    if (++n_fs == 1) { GGML_LOG_WARN("engine fwht_signs: first fused (%s, row %lld)\n", m->name, (long long) m->ne[0]); }
    return true;
}

static int ggml_cuda_try_fwht_prep(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i);
// engine norm_fwht (2026-11-26, Bonsai speed; DAILY4B_NORM_FWHT=1): RMS_NORM -> MUL(w) -> MUL(signs) -> RESHAPE -> 1024-wide FWHT (armed for its
// consumer's f16 layout) in one launch. Writes the weighted norm (other nodes may read it), the rotation and the layout; nodes i..i+4 done.
static int d4b_normfwht_node(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    static const bool on = [] { const char * v = getenv("DAILY4B_NORM_FWHT"); return v && atoi(v) == 1; }();
    if (!on || i + 4 >= g->n_nodes) return 0;
    ggml_tensor * n = g->nodes[i], * nw = g->nodes[i + 1], * ms = g->nodes[i + 2], * rs = g->nodes[i + 3], * f = g->nodes[i + 4];
    if (n->op != GGML_OP_RMS_NORM || nw->op != GGML_OP_MUL || ms->op != GGML_OP_MUL || rs->op != GGML_OP_RESHAPE) return 0;
    const ggml_tensor * x = n->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || n->type != GGML_TYPE_F32 || nw->type != GGML_TYPE_F32 || ms->type != GGML_TYPE_F32) return 0;
    if (x->ne[0] != 5120 || x->ne[1] < 1 || x->ne[1] > 16 || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x)) return 0;
    if (!ggml_are_same_shape(x, n) || !ggml_are_same_shape(n, nw) || !ggml_are_same_shape(nw, ms)) return 0;
    if (nw->src[0] != n || ms->src[0] != nw || rs->src[0] != ms) return 0;
    const ggml_tensor * w = nw->src[1], * s = ms->src[1];
    if (w == nullptr || s == nullptr || w->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || ggml_nelements(w) != 5120 || ggml_nelements(s) != 5120 ||
        w->ne[0] != 5120 || s->ne[0] != 5120 || !ggml_is_contiguous(w) || !ggml_is_contiguous(s)) return 0;
    if (!ggml_is_contiguous(n) || !ggml_is_contiguous(nw) || !ggml_is_contiguous(ms) || n->view_src || nw->view_src || ms->view_src) return 0;
    if (rs->type != GGML_TYPE_F32 || rs->ne[0] != 1024 || !ggml_is_contiguous(rs)) return 0;
    if (!ggml_cuda_op_mul_mat_use_fwht(f) || f->src[1] != rs || (f->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || f->data == nullptr) return 0;
    if ((n->flags | ms->flags | rs->flags) & GGML_TENSOR_FLAG_OUTPUT) return 0;
    if (ggml_node_get_use_count(g, i) != 1 || ggml_node_get_use_count(g, i + 2) != 1 || ggml_node_get_use_count(g, i + 3) != 1) return 0;
    if (x->data == nullptr || nw->data == nullptr || w->data == nullptr || s->data == nullptr) return 0;
    auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ab = (const char *) a->data, * bb = (const char *) b->data;
        return ab < bb + ggml_nbytes(b) && bb < ab + ggml_nbytes(a);
    };
    if (ov(f, x) || ov(f, nw) || ov(nw, x)) return 0;   // one kernel reads x and writes nw and f: no shared bytes at all
    d4b_fp_dst = nullptr;
    ggml_cuda_try_fwht_prep(ctx, g, i + 4);   // the rotation's consumer layout (same rule as the separate FWHT)
    if (d4b_fp_dst != f) { d4b_fp_dst = nullptr; return 0; }
    d4b_fp_dst = nullptr;
    if (d4b_fp_K != 5120 || d4b_fp_n != (int) x->ne[1]) return 0;
    void * buf = ggml_cuda_dqw_share_claim(*ctx, d4b_fp_src1, d4b_fp_K, d4b_fp_n, d4b_fp_K);
    if (buf == nullptr) return 0;
    void * q8b = ggml_cuda_dqw_q8_claim(*ctx, d4b_fp_src1, d4b_fp_K, d4b_fp_n, d4b_fp_K);   // engine q8act (nullptr = off)
    float eps; memcpy(&eps, n->op_params, sizeof(float));
    if (!ggml_cuda_norm_fwht_prep(*ctx, (const float *) x->data, (const float *) w->data, (const float *) s->data, (float *) nw->data,
                                  (float *) f->data, buf, 5120, (int) x->ne[1], eps, q8b)) {
        ggml_cuda_dqw_new_graph();   // the claim is void (nothing written)
        return 0;
    }
    static long long n_nf = 0;
    if (++n_nf == 1) { GGML_LOG_WARN("engine norm_fwht: first fused (%s -> %s, %lld tokens)\n", n->name, f->name, (long long) x->ne[1]); }
    return 4;
}

// engine fwht_prep: arm node i (a 1024-wide FWHT) when its first consumer is a matmul the dq_wmma branch takes with exactly this input
static int ggml_cuda_try_fwht_prep(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const int i) {
    static const bool on = !(getenv("DAILY4B_FWHT_PREP") && atoi(getenv("DAILY4B_FWHT_PREP")) == 0);
    const ggml_tensor * f = g->nodes[i];
    if (!on || f->op != GGML_OP_MUL_MAT || !ggml_cuda_op_mul_mat_use_fwht(f) || f->src[1]->type != GGML_TYPE_F32 || f->src[1]->ne[0] != 1024 ||
        !ggml_is_contiguous(f->src[1]) || f->data == nullptr) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_dq_wmma_min() <= 0) {
        return 0;
    }
    for (int j = i + 1; j < g->n_nodes && j < i + 64; ++j) {
        const ggml_tensor * c = g->nodes[j];
        if (c->op != GGML_OP_MUL_MAT || c->src[1] == nullptr || sf_base(c->src[1]) != f) {
            continue;
        }
        const ggml_tensor * y = c->src[1], * w = c->src[0];
        const int64_t K = y->ne[0], n = y->ne[1];
        const bool wt = w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q2_0 ||
                        w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_IQ4_XS;
        const bool ok = wt && y->data == f->data && y->type == GGML_TYPE_F32 && ggml_is_contiguous(y) && y->ne[2] == 1 && y->ne[3] == 1 &&
            K % 1024 == 0 && K * n == ggml_nelements(f) && n >= ggml_cuda_dq_wmma_min() && n <= 16 && c->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(w) && w->ne[0] == K && w->ne[2] == 1 && w->ne[3] == 1 && (uintptr_t) w->data % 16 == 0 && (uintptr_t) y->data % 16 == 0;
        if (ok) {
            d4b_fp_dst = f; d4b_fp_src1 = y; d4b_fp_K = (int) K; d4b_fp_n = (int) n;
        }
        {
            static int n_why = 0;
            if (!ok && n_why < 4 && n >= 3) { n_why++; GGML_LOG_WARN("engine fwht_prep: not armed for %s -> %s (type %s, K %lld, n %lld)\n", f->name, c->name, ggml_type_name(w->type), (long long) K, (long long) n); }
        }
        return 0;   // node i itself runs normally (its FWHT op reads the arm)
    }
    return 0;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_cuda_try_fwht_prep(cuda_ctx, cgraph, i);   // engine fwht_prep (arms only; never covers nodes)

    {   // daily4b gdn_fuse: the recurrent layers' gate chain (A) and conv step (B) of one token in one launch each
        int n_done = ggml_cuda_try_tree_conv(cuda_ctx, cgraph, i) + 1;   // daily4b fuse_kernels (0 = no run here)
        if (n_done <= 1) n_done = ggml_cuda_try_gnorm(cuda_ctx, cgraph, i) + 1;   // daily4b fuse_kernels
        if (n_done <= 1) n_done = ggml_cuda_try_ca_gates(cuda_ctx, cgraph, i);
        if (n_done <= 1) n_done = ggml_cuda_try_gdn_gates(cuda_ctx, cgraph, i);
        if (n_done <= 1) n_done = ggml_cuda_try_ca_tail(cuda_ctx, cgraph, i);
        if (n_done <= 1) n_done = ggml_cuda_try_ca_expand(cuda_ctx, cgraph, i);
        if (n_done <= 1) n_done = ggml_cuda_try_lmhead_max(cuda_ctx, cgraph, i);   // daily4b lmhead_max
        if (n_done <= 1) n_done = ggml_cuda_try_ca_takein(cuda_ctx, cgraph, i);
        if (n_done <= 1) n_done = ggml_cuda_try_attn_prep(cuda_ctx, cgraph, i);   // daily4b attn_fuse
        if (n_done <= 1) n_done = ggml_cuda_try_small_fuse(cuda_ctx, cgraph, i);   // daily4b small_fuse
        if (n_done <= 1) n_done = ggml_cuda_try_gdn_conv(cuda_ctx, cgraph, i);
        if (n_done > 1) {
            return n_done - 1;
        }
    }

    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_ADD }, { i + 3 })) {
        const ggml_tensor * k   = nullptr;
        const ggml_tensor * a   = nullptr;
        const ggml_tensor * k_a = nullptr;
        if (ggml_cuda_should_fuse_key_adjust(
                    cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3],
                    &k, &a, &k_a)) {
            const int out_nodes[] = { i + 3 };
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, out_nodes, 1)) {
                ggml_cuda_op_key_adjust_fused(*cuda_ctx, k, a, k_a, cgraph->nodes[i + 3]);
                return 3;
            }
        }
    }

    const auto try_lerp = [&](const ggml_tensor * repeat, int n_nodes) {
        const ggml_tensor * x_prev = nullptr;
        const ggml_tensor * cur    = nullptr;
        const ggml_tensor * weight = nullptr;
        const int mul_idx = i + n_nodes - 2;
        const int add_idx = i + n_nodes - 1;

        if (!ggml_cuda_should_fuse_lerp(cgraph->nodes[i], repeat, cgraph->nodes[mul_idx], cgraph->nodes[add_idx],
                                        &x_prev, &cur, &weight)) {
            return 0;
        }

        const int out_nodes[] = { add_idx };
        if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_nodes, out_nodes, 1)) {
            return 0;
        }

        ggml_cuda_op_lerp_fused(*cuda_ctx, x_prev, cur, weight, cgraph->nodes[add_idx]);
        return n_nodes - 1;
    };

    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SUB, GGML_OP_REPEAT, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
        const int nodes_to_skip = try_lerp(cgraph->nodes[i + 1], 4);
        if (nodes_to_skip) {
            return nodes_to_skip;
        }
    }

    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SUB, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
        const int nodes_to_skip = try_lerp(nullptr, 3);
        if (nodes_to_skip) {
            return nodes_to_skip;
        }
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    int add_mul_idx = i + 1;
    while (add_mul_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[add_mul_idx])) {
        ++add_mul_idx;
    }

    const int add_mul_nodes[] = { i, add_mul_idx };
    const ggml_op add_mul_ops[] = { GGML_OP_ADD, GGML_OP_MUL };
    const int add_mul_outputs[] = { add_mul_idx };
    if (add_mul_idx < cgraph->n_nodes &&
            ggml_can_fuse_subgraph_ext(cgraph, add_mul_nodes, 2, add_mul_ops, add_mul_outputs, 1)) {
        const ggml_tensor * src0  = nullptr;
        const ggml_tensor * src1  = nullptr;
        const ggml_tensor * scale = nullptr;
        ggml_tensor * mul = cgraph->nodes[add_mul_idx];

        if (ggml_cuda_should_fuse_add_mul(node, mul, &src0, &src1, &scale) &&
                ggml_cuda_check_elementwise_aliasing(src0, src1, scale, mul)) {
            ggml_cuda_op_fused_add_mul(*cuda_ctx, src0, src1, scale, mul);
            return add_mul_idx - i;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            // daily4b dq_wmma: gate + up + SwiGLU for 3..16 tokens in one matrix-unit kernel
            if (op == GGML_OP_MUL_MAT && ggml_cuda_dq_wmma_glu_ok(up, gate, glu)) {
                ggml_cuda_mul_mat_dq_wmma_glu(*cuda_ctx, up, gate, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], nullptr);
        return 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}


// ============================================================================
// checkspeed (2026-10-11): per-op GPU timer, GGML_OP_PROFILE=1 (ported from the wt-bisect archive, per-op mode).
// An event either side of every GPU op; read after each graph, totals printed at exit. GPU graphs forced off.
// ============================================================================
#if defined(GGML_USE_HIP)
#define GGML_PROF_EVENT_CREATE  hipEventCreate
#define GGML_PROF_EVENT_ELAPSED hipEventElapsedTime
#else
#define GGML_PROF_EVENT_CREATE  cudaEventCreate
#define GGML_PROF_EVENT_ELAPSED cudaEventElapsedTime
#endif
static int ggml_op_prof_mode() {
    static const int m = getenv("GGML_OP_PROFILE") ? atoi(getenv("GGML_OP_PROFILE")) : 0;
    return m;
}
struct ggml_op_prof_rec { cudaEvent_t a, b; std::string key; };
struct ggml_op_prof_acc { double ms = 0.0; long long n = 0; };
static std::vector<cudaEvent_t>                ggml_op_prof_pool;
static size_t                                  ggml_op_prof_used = 0;
static std::vector<ggml_op_prof_rec>           ggml_op_prof_pending;
static std::map<std::string, ggml_op_prof_acc> ggml_op_prof_totals;
static long long                               ggml_op_prof_graphs = 0;
static cudaEvent_t ggml_op_prof_event() {
    if (ggml_op_prof_used >= ggml_op_prof_pool.size()) {
        cudaEvent_t e;
        CUDA_CHECK(GGML_PROF_EVENT_CREATE(&e));
        ggml_op_prof_pool.push_back(e);
    }
    return ggml_op_prof_pool[ggml_op_prof_used++];
}
// engine prof_gate (2026-11-28): GGML_OP_PROFILE_GATE=1 holds the GPU at the start of each profiled graph (a 1-thread kernel spinning on a
// host flag, 200 ms hard timeout -> never near a TDR) until the CPU has queued the whole graph; each op's event pair then times only its
// kernel (without it the GPU waits for the CPU between ops and those waits land in the op times). Timeouts are counted and printed.
#if defined(GGML_USE_HIP)
static __global__ void ggml_op_prof_gate_k(volatile unsigned int * flag, volatile unsigned int * tmo, const long long max_ticks) {
    const long long t0 = wall_clock64();
    while (*flag == 0u) {
        if (wall_clock64() - t0 > max_ticks) { *tmo = *tmo + 1u; return; }
        __builtin_amdgcn_s_sleep(8);
    }
}
static unsigned int * ggml_op_prof_gate_host = nullptr;
static bool ggml_op_prof_gate_on() { static const bool on = getenv("GGML_OP_PROFILE_GATE") && atoi(getenv("GGML_OP_PROFILE_GATE")) == 1; return on; }
static void ggml_op_prof_gate_begin(cudaStream_t st) {
    if (!ggml_op_prof_gate_on()) return;
    static long long max_ticks = 0;
    static unsigned int * dptr = nullptr;
    if (ggml_op_prof_gate_host == nullptr) {
        CUDA_CHECK(hipHostMalloc((void **) &ggml_op_prof_gate_host, 64, hipHostMallocMapped | hipHostMallocCoherent));
        ggml_op_prof_gate_host[0] = 0u; ggml_op_prof_gate_host[1] = 0u;
        int dev = 0, khz = 0;
        CUDA_CHECK(hipGetDevice(&dev));
        CUDA_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
        max_ticks = (long long) khz * 200;   // 200 ms
        CUDA_CHECK(hipHostGetDevicePointer((void **) &dptr, ggml_op_prof_gate_host, 0));
        fprintf(stderr, "engine prof_gate: on (wall clock %d kHz, timeout 200 ms)\n", khz);
    }
    ((volatile unsigned int *) ggml_op_prof_gate_host)[0] = 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ggml_op_prof_gate_k<<<1, 1, 0, st>>>(dptr, dptr + 1, max_ticks);
}
static void ggml_op_prof_gate_end() {
    if (!ggml_op_prof_gate_on() || ggml_op_prof_gate_host == nullptr) return;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ((volatile unsigned int *) ggml_op_prof_gate_host)[0] = 1u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
static unsigned int ggml_op_prof_gate_timeouts() { return ggml_op_prof_gate_host ? ((volatile unsigned int *) ggml_op_prof_gate_host)[1] : 0u; }
#else
static void ggml_op_prof_gate_begin(cudaStream_t) {}
static void ggml_op_prof_gate_end() {}
static unsigned int ggml_op_prof_gate_timeouts() { return 0u; }
#endif
static void ggml_op_prof_dump() {
    if (ggml_op_prof_totals.empty()) return;
    double tot = 0.0;
    for (const auto & kv : ggml_op_prof_totals) { tot += kv.second.ms; }
    std::vector<std::pair<std::string, ggml_op_prof_acc>> v(ggml_op_prof_totals.begin(), ggml_op_prof_totals.end());
    std::sort(v.begin(), v.end(), [](const std::pair<std::string, ggml_op_prof_acc> & x, const std::pair<std::string, ggml_op_prof_acc> & y) {
        return x.second.ms > y.second.ms; });
    fprintf(stderr, "\n=== GGML_OP_PROFILE  %lld graph evaluations (GPU graphs off)%s gate timeouts %u\n", ggml_op_prof_graphs, ggml_op_prof_gate_on() ? " GATED" : "", ggml_op_prof_gate_timeouts());
    fprintf(stderr, "%-58s %10s %11s %7s\n", "op [shape of src0 x src1]", "calls", "total ms", "share");
    for (const auto & kv : v) {
        fprintf(stderr, "%-58s %10lld %11.2f %6.1f%%\n", kv.first.c_str(), kv.second.n, kv.second.ms, 100.0 * kv.second.ms / (tot > 0 ? tot : 1));
    }
    fprintf(stderr, "%-58s %10s %11.2f\n", "TOTAL", "", tot);
    fflush(stderr);
}
static void ggml_op_prof_flush(cudaStream_t stream) {
    if (ggml_op_prof_pending.empty()) return;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (const auto & r : ggml_op_prof_pending) {
        float ms = 0.0f;
        CUDA_CHECK(GGML_PROF_EVENT_ELAPSED(&ms, r.a, r.b));
        ggml_op_prof_acc & acc = ggml_op_prof_totals[r.key];
        acc.ms += ms; acc.n++;
    }
    ggml_op_prof_pending.clear();
    ggml_op_prof_used = 0;
    ggml_op_prof_graphs++;
    static bool registered = false;
    if (!registered) { atexit(ggml_op_prof_dump); registered = true; }
    {   // daily4b_bonsai: GGML_OP_PROFILE_EVERY=N prints the running totals every N graph evaluations (a server stopped hard never runs atexit)
        static const long long every = getenv("GGML_OP_PROFILE_EVERY") ? atoll(getenv("GGML_OP_PROFILE_EVERY")) : 0;
        if (every > 0 && ggml_op_prof_graphs % every == 0) { ggml_op_prof_dump(); }
    }
}
static const char * ggml_op_prof_tag = "";   // daily4b op_prof_tag: the graph being evaluated (17a / guess / takein)
static std::string ggml_op_prof_key(const ggml_tensor * n, const char * prefix) {
    char k[160];
    const ggml_tensor * a = n->src[0]; const ggml_tensor * b = n->src[1];
    snprintf(k, sizeof(k), "%s%s%s %s [%lldx%lld x %lld]", ggml_op_prof_tag, prefix, ggml_op_name(n->op), a ? ggml_type_name(a->type) : "-",
             a ? (long long) a->ne[0] : 0LL, a ? (long long) a->ne[1] : 0LL, b ? (long long) b->ne[1] : 0LL);
    {   // engine: GGML_OP_PROFILE_NAMES=1 adds the node name without its layer number (which graph part an op is)
        static const bool names = getenv("GGML_OP_PROFILE_NAMES") != nullptr;
        if (names) {
            std::string nm(n->name);
            const size_t dash = nm.find_last_of('-');
            if (dash != std::string::npos && dash + 1 < nm.size() && nm.find_first_not_of("0123456789", dash + 1) == std::string::npos) { nm.resize(dash); }
            return std::string(k) + " {" + nm + "}";
        }
    }
    return std::string(k);
}

// daily4b sample_fuse (DAILY4B_SAMPLE_FUSE=1 fused, 2 checked against the normal kernels; see patch_samp_fuse.py)
static int d4b_sfu_mode() {
    static const int m = [] { const char * v = getenv("DAILY4B_SAMPLE_FUSE"); return v ? atoi(v) : 0; }();
    return m;
}
struct d4b_sfu_args {
    const float * lg; int64_t lg_rs;   // logits rows
    const int32_t * cand;              // top-k ids [k, n]
    const float * u;                   // the draws [n]
    int k, has_minp, has_temp;
    float sm1, sm2;                    // the two soft_max scales
    float p_s, p_b, c1_lo, c1_hi, o_s, o_b, m_s, m_b, t_s, t_b, c2_lo, c2_hi, i_s, i_b;   // scale (s, b) / clamp (lo, hi) params in graph order
    int32_t * o_c; float * o_l; float * o_p; int32_t * o_tok;   // candidates (sorted), logits, probabilities, sampled id
};
static __device__ __forceinline__ void d4b_sfu_bitonic_desc(const float * x_row, int * dst_row, const int ncols, const int col, const int k, const int j) {
    const int ixj = col ^ j;   // (= argsort.cu bitonic_step<GGML_SORT_ORDER_DESC>)
    if (ixj <= col) {
        return;
    }
    if ((col & k) == 0) {
        if (dst_row[col] >= ncols || (dst_row[ixj] < ncols && x_row[dst_row[col]] < x_row[dst_row[ixj]])) {
            const int t = dst_row[col]; dst_row[col] = dst_row[ixj]; dst_row[ixj] = t;
        }
    } else {
        if (dst_row[ixj] >= ncols || (dst_row[col] < ncols && x_row[dst_row[col]] > x_row[dst_row[ixj]])) {
            const int t = dst_row[col]; dst_row[col] = dst_row[ixj]; dst_row[ixj] = t;
        }
    }
}
// = soft_max_f32<true, 0, 0> with blockDim 32 (ncols <= 32), no mask / sinks / alibi
static __device__ __forceinline__ void d4b_sfu_softmax(const float * x, float * dst, const int ncols, const float scale, float * vals) {
    const int col = threadIdx.x;
    float max_val = -INFINITY;
    if (col < ncols) {
        const float val = x[col]*scale + 0.0f;
        vals[col] = val;
        max_val = max(max_val, val);
    }
    max_val = warp_reduce_max(max_val);
    float tmp = 0.0f;
    if (col < ncols) {
        const float val = expf(vals[col] - max_val);
        tmp += val;
        vals[col] = val;
    }
    tmp = warp_reduce_sum(tmp);
    const float inv_sum = 1.0f / tmp;
    if (col < ncols) {
        dst[col] = vals[col] * inv_sum;
    }
}
// = cumsum_kernel with one warp (ncols <= 128): 4 per thread, the warp's inclusive scan, the warp sums' exclusive scan, carry 0
static __device__ __forceinline__ void d4b_sfu_cumsum(const float * src_row, float * dst_row, const int ne00, float * s_vals, float * s_warp_sums) {
    const int tid = threadIdx.x;
    const int warp = 0, warps_per_block = 1;
    constexpr int num_unroll = 4;
    float temp[num_unroll];
    const int idx = tid * num_unroll;
    temp[0] = (idx < ne00 ? src_row[idx] : 0.0f);
#pragma unroll
    for (int j = 1; j < num_unroll; j++) {
        temp[j] = temp[j - 1];
        if (idx + j < ne00) {
            temp[j] += src_row[idx + j];
        } else {
            temp[j] += 0;
        }
    }
    float val = (idx < ne00) ? temp[num_unroll - 1] : 0.0f;
    val = warp_prefix_inclusive_sum<float, WARP_SIZE>(val);
    s_vals[tid] = val;
    if (tid == WARP_SIZE - 1) {
        s_warp_sums[warp] = val;
    }
    __syncthreads();
    {
        float w = (tid < warps_per_block) ? s_warp_sums[tid] : 0.0f;
        float inc = warp_prefix_inclusive_sum<float, WARP_SIZE>(w);
        __syncthreads();
        if (tid < warps_per_block) {
            s_warp_sums[tid] = inc - w;
        }
    }
    __syncthreads();
    const float carry = 0.0f;
    const float final_val_offset = s_vals[tid] + s_warp_sums[warp] + carry - temp[num_unroll - 1];
#pragma unroll
    for (int j = 0; j < num_unroll; j++) {
        if (idx + j < ne00) {
            dst_row[idx + j] = temp[j] + final_val_offset;
        }
    }
    __syncthreads();
}
// = argmax_f32 with 32 threads (lane 0's answer)
static __device__ __forceinline__ int d4b_sfu_argmax(const float * x, const int ncols) {
    float maxval = -FLT_MAX;
    int   argmax = -1;
    for (int32_t col = threadIdx.x; col < ncols; col += WARP_SIZE) {
        const float val = x[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }
    return __shfl_sync(0xFFFFFFFF, argmax, 0, WARP_SIZE);
}
static __global__ void __launch_bounds__(WARP_SIZE) d4b_sfu_kernel(const d4b_sfu_args a) {
    const int row = blockIdx.x, tid = threadIdx.x, k = a.k;
    __shared__ float L[32], SL[32], sm[32], cdf[32], vals[32], L2[32], L4[32], pr[32], s_vals[32], s_ws[1];
    __shared__ int C[32], sidx[32], Cs[32];
    if (tid < k) {
        const int c = a.cand[(size_t) row * k + tid];
        C[tid] = c;
        L[tid] = a.lg[(size_t) row * a.lg_rs + c];
    }
    __syncthreads();
    int pad = 1;
    while (pad < k) { pad *= 2; }
    if (tid < pad) { sidx[tid] = tid; }
    __syncthreads();
    for (int kk = 2; kk <= pad; kk *= 2) {
        for (int j = kk / 2; j > 0; j /= 2) {
            if (tid < pad) { d4b_sfu_bitonic_desc(L, sidx, k, tid, kk, j); }
            __syncthreads();
        }
    }
    if (tid < k) { Cs[tid] = C[sidx[tid]]; SL[tid] = L[sidx[tid]]; }
    __syncthreads();
    // top_p
    d4b_sfu_softmax(SL, sm, k, a.sm1, vals);
    __syncthreads();
    d4b_sfu_cumsum(sm, cdf, k, s_vals, s_ws);
    float mk = 0.0f;
    if (tid < k) { const float sv = a.p_s * cdf[tid] + a.p_b; mk = sv > 0.0f; }
    const float idxf = fminf(fmaxf(warp_reduce_sum(mk), a.c1_lo), a.c1_hi);   // (a sum of 0 / 1: any order)
    const float ones = a.o_s * idxf + a.o_b;
    const int   idx  = int32_t(idxf);
    if (tid < k) {
        const float m3 = tid == idx ? ones : mk;
        L2[tid] = SL[tid] + logf(m3);
    }
    __syncthreads();
    // min_p (when the chain has it)
    float th = 0.0f;
    if (a.has_minp) {
        const int mi = d4b_sfu_argmax(L2, k);
        th = a.m_s * L2[mi] + a.m_b;
    }
    if (tid < k) {
        float l3 = L2[tid];
        if (a.has_minp) {
            const float d = L2[tid] - th;
            const float st = d > 0.0f;
            l3 = L2[tid] + logf(st);
        }
        L4[tid] = a.has_temp ? a.t_s * l3 + a.t_b : l3;   // temperature (when the chain has it)
    }
    __syncthreads();
    // dist
    d4b_sfu_softmax(L4, pr, k, a.sm2, vals);
    __syncthreads();
    d4b_sfu_cumsum(pr, cdf, k, s_vals, s_ws);
    float m2 = 0.0f;
    if (tid < k) { const float d = cdf[tid] - a.u[row]; m2 = d > 0.0f; }
    const float i2f = fminf(fmaxf(warp_reduce_sum(m2), a.c2_lo), a.c2_hi);
    const int   i2  = int32_t(a.i_s * i2f + a.i_b);
    if (tid < k) {
        a.o_c[(size_t) row * k + tid] = Cs[tid];
        a.o_l[(size_t) row * k + tid] = L4[tid];
        a.o_p[(size_t) row * k + tid] = pr[tid];
    }
    if (tid == 0) { a.o_tok[row] = Cs[i2]; }
}
struct d4b_sfu_host { unsigned long long rows, bad_rows, bad_tok; };
static __global__ void d4b_sfu_compare(const int k, const int n, const int32_t * c0, const float * l0, const float * p0, const int32_t * t0,
                                       const int32_t * c1, const float * l1, const float * p1, const int32_t * t1, d4b_sfu_host * h) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    bool same = t0[row] == t1[row];
    for (int i = 0; i < k; ++i) {
        const size_t q = (size_t) row * k + i;
        same = same && c0[q] == c1[q] && __float_as_uint(l0[q]) == __float_as_uint(l1[q]) && __float_as_uint(p0[q]) == __float_as_uint(p1[q]);
    }
    atomicAdd(&h->rows, 1ull);
    if (!same) { atomicAdd(&h->bad_rows, 1ull); }
    if (t0[row] != t1[row]) { atomicAdd(&h->bad_tok, 1ull); }
}
struct d4b_sfu_state {
    d4b_sfu_host * h = nullptr;
    int32_t * sc = nullptr; float * sl = nullptr; float * sp = nullptr; int32_t * st = nullptr;   // scratch (mode 2)
    const ggml_tensor * end = nullptr;   // mode 2: compare after this node
    d4b_sfu_args args = {};
    int n = 0;
    unsigned long long n_fused = 0, n_reject = 0;
};
static d4b_sfu_state g_d4b_sfu;
static void d4b_sfu_stats() {
    auto & f = g_d4b_sfu;
    if (d4b_sfu_mode() == 0 || (f.n_fused == 0 && f.n_reject == 0)) {
        return;
    }
    if (f.h) {
        GGML_LOG_WARN("daily4b sample_fuse check: rows %llu, differing rows %llu, differing sampled ids %llu (graph builds fused %llu, not matched %llu)\n",
                      f.h->rows, f.h->bad_rows, f.h->bad_tok, f.n_fused, f.n_reject);
    } else {
        GGML_LOG_WARN("daily4b sample_fuse: graph builds fused %llu, not matched %llu\n", f.n_fused, f.n_reject);
    }
}
// at the first node after 17a's grouped top-k: the chain (top-k values, sort, top_p [, min_p] [, temperature], dist) -> one kernel.
// Returns the nodes covered (0 = as before).
static int d4b_sfu_try(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, const int i) {
    const int mode = d4b_sfu_mode();
    if (mode == 0) {
        return 0;
    }
    ggml_tensor * g0 = cg->nodes[i];
    if (g0->op != GGML_OP_GET_ROWS || g0->src[1] == nullptr || g0->src[1]->op != GGML_OP_TOP_K || strcmp(g0->src[1]->name, "group_top_k") != 0) {
        return 0;
    }
    auto & f = g_d4b_sfu;
    static const ggml_op w_head[15] = { GGML_OP_GET_ROWS, GGML_OP_ARGSORT, GGML_OP_GET_ROWS, GGML_OP_GET_ROWS, GGML_OP_SOFT_MAX, GGML_OP_CUMSUM,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS, GGML_OP_LOG, GGML_OP_ADD };
    static const ggml_op w_minp[7] = { GGML_OP_ARGMAX, GGML_OP_GET_ROWS, GGML_OP_SCALE, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_LOG, GGML_OP_ADD };
    static const ggml_op w_dist[9] = { GGML_OP_SOFT_MAX, GGML_OP_CUMSUM, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_SCALE,
        GGML_OP_CPY, GGML_OP_GET_ROWS };
    ggml_tensor * nd[40];
    int last = -1, m = 0, has_minp = -1, has_temp = -1, P = 15, D = -1, total = 40;
    for (int j = i; j < cg->n_nodes && m < total; ++j) {
        ggml_tensor * t = cg->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (m == 15 && has_minp < 0) {   // after the top_p add: min_p's argmax?
            has_minp = t->op == GGML_OP_ARGMAX ? 1 : 0;
            P = has_minp ? 22 : 15;
        }
        if (m == P && has_minp >= 0 && has_temp < 0) {   // then: the temperature's scale?
            has_temp = t->op == GGML_OP_SCALE ? 1 : 0;
            D = P + has_temp;
            total = D + 9;
        }
        ggml_op want;
        if (m < 15) { want = w_head[m]; }
        else if (has_minp == 1 && m < 22) { want = w_minp[m - 15]; }
        else if (has_temp == 1 && m == P) { want = GGML_OP_SCALE; }
        else { want = w_dist[m - D]; }
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || t->op != want) {
            f.n_reject++;
            static int n_dbg = 0;
            if (getenv("DAILY4B_SAMPLE_FUSE_DEBUG") && m >= 2 && n_dbg++ < 3) {
                GGML_LOG_WARN("daily4b sample_fuse: not matched at step %d (got %s, min_p %d, temp %d)\n", m, ggml_op_desc(t), has_minp, has_temp);
            }
            return 0;
        }
        nd[m++] = t;
        last = j;
    }
    auto base = [](const ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
    auto fp = [](const ggml_tensor * t, int q) { float v; memcpy(&v, (const float *) t->op_params + q, sizeof(float)); return v; };
    auto step_ok = [](const ggml_tensor * t) { return ggml_get_unary_op(t) == GGML_UNARY_OP_STEP; };
    if (m >= 4 && nd[2]->type == GGML_TYPE_F32 && nd[3]->type == GGML_TYPE_I32) {   // (the two lookups after the sort, either order)
        ggml_tensor * t = nd[2]; nd[2] = nd[3]; nd[3] = t;
    }
    const ggml_tensor * cand = g0->src[1];
    const int k = (int) cand->ne[0], n = (int) cand->ne[1];
    const int iL = has_temp == 1 ? P : (has_minp == 1 ? 21 : 14);   // the final logits (an output)
    int why = 0;
    bool named = false;   // "group_sampled" names the reshape of the last lookup (or the lookup itself)
    if (D >= 0 && m == total) {
        named = strcmp(nd[D + 8]->name, "group_sampled") == 0;
        for (int q = last + 1; q < cg->n_nodes && q <= last + 4 && !named; ++q) {
            named = cg->nodes[q]->view_src == nd[D + 8] && strcmp(cg->nodes[q]->name, "group_sampled") == 0;
        }
    }
    if (!(D >= 0 && m == total && named && strcmp(nd[14]->name, "group_top_p_logits") == 0)) why |= 1;
    if (!why && !(has_minp == 0 || (strcmp(nd[21]->name, "group_min_p_logits") == 0 && step_ok(nd[19])))) why |= 2;
    if (!(k >= 1 && k <= 32 && cand->type == GGML_TYPE_I32 && ggml_is_contiguous(cand))) why |= 4;
    if (!(nd[0]->src[0]->type == GGML_TYPE_F32 && nd[0]->src[0]->ne[0] == 1 && nd[0]->src[0]->ne[2] == n && nd[0]->src[0]->nb[1] == sizeof(float))) why |= 8;
    if (!why && !(nd[1]->op_params[0] == GGML_SORT_ORDER_DESC && nd[2]->type == GGML_TYPE_I32 && nd[3]->type == GGML_TYPE_F32)) why |= 16;
    if (!why && !(step_ok(nd[7]) && step_ok(nd[D + 3]) && nd[11]->type == GGML_TYPE_I32 && nd[D + 7]->type == GGML_TYPE_I32)) why |= 32;
    bool ok = why == 0;
    for (int q : { 4, D }) {   // soft_max: no mask, no sinks, no alibi
        if (ok && !(nd[q]->src[1] == nullptr && nd[q]->src[2] == nullptr && fp(nd[q], 1) == 0.0f && ggml_is_contiguous(nd[q]) && nd[q]->ne[0] == k)) { ok = false; why |= 64; }
    }
    if (ok && !(nd[D + 2]->src[1] != nullptr && nd[D + 2]->src[1]->type == GGML_TYPE_F32 && ggml_nelements(nd[D + 2]->src[1]) == n &&
                ggml_is_contiguous(nd[D + 2]->src[1]))) { ok = false; why |= 128; }
    for (int q : { 2, iL, D, D + 8 }) {   // the outputs
        if (ok && !(ggml_is_contiguous(nd[q]) && ggml_nelements(nd[q]) == (q == D + 8 ? n : (int64_t) k * n))) { ok = false; why |= 256; }
    }
    // the chain's other results are used only inside it
    for (int q = last + 1; ok && q < cg->n_nodes; ++q) {
        for (int sidx = 0; sidx < GGML_MAX_SRC && ok; ++sidx) {
            const ggml_tensor * bb = base(cg->nodes[q]->src[sidx]);
            if (bb == nullptr) continue;
            for (int r = 0; r < m; ++r) {
                if (bb == nd[r] && r != 2 && r != iL && r != D && r != D + 8) { ok = false; why |= 512; break; }
            }
        }
    }
    if (!ok) {
        f.n_reject++;
        static int n_dbg2 = 0;
        if (getenv("DAILY4B_SAMPLE_FUSE_DEBUG") && n_dbg2++ < 3) {
            GGML_LOG_WARN("daily4b sample_fuse: checks failed (why %d; m %d, min_p %d, temp %d, k %d, n %d)\n", why, m, has_minp, has_temp, k, n);
        }
        return 0;
    }
    d4b_sfu_args a = {};
    a.lg = (const float *) nd[0]->src[0]->data; a.lg_rs = nd[0]->src[0]->nb[2] / (int64_t) sizeof(float);
    a.cand = (const int32_t *) cand->data; a.u = (const float *) nd[D + 2]->src[1]->data; a.k = k; a.has_minp = has_minp; a.has_temp = has_temp;
    a.sm1 = fp(nd[4], 0); a.sm2 = fp(nd[D], 0);
    a.p_s = fp(nd[6], 0); a.p_b = fp(nd[6], 1); a.c1_lo = fp(nd[9], 0); a.c1_hi = fp(nd[9], 1); a.o_s = fp(nd[10], 0); a.o_b = fp(nd[10], 1);
    if (has_minp) { a.m_s = fp(nd[17], 0); a.m_b = fp(nd[17], 1); }
    if (has_temp) { a.t_s = fp(nd[P], 0); a.t_b = fp(nd[P], 1); }
    a.c2_lo = fp(nd[D + 5], 0); a.c2_hi = fp(nd[D + 5], 1); a.i_s = fp(nd[D + 6], 0); a.i_b = fp(nd[D + 6], 1);
    a.o_c = (int32_t *) nd[2]->data; a.o_l = (float *) nd[iL]->data; a.o_p = (float *) nd[D]->data; a.o_tok = (int32_t *) nd[D + 8]->data;
    f.n_fused++;
    static unsigned shapes = 0;   // one line per chain shape (min_p x temperature)
    if (!(shapes & (1u << (has_minp * 2 + has_temp)))) {
        shapes |= 1u << (has_minp * 2 + has_temp);
        GGML_LOG_WARN("daily4b sample_fuse: %s (k %d, rows %d; top-p %.3f, min-p %s %.4f, temperature %s %.4f)\n",
                      mode == 2 ? "checking the fused kernel against the normal ones" : "fused", k, n, a.p_b, has_minp ? "bias" : "off", a.m_b,
                      has_temp ? "scale" : "off", a.t_s);
    }
    if (mode != 2) {
        d4b_sfu_kernel<<<n, WARP_SIZE, 0, ctx->stream()>>>(a);
        CUDA_CHECK(cudaGetLastError());
        return last - i + 1;
    }
    if (f.h == nullptr) {   // scratch + counters (mode 2)
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipHostMalloc((void **) &f.h, sizeof(d4b_sfu_host), hipHostMallocCoherent));
#else
        CUDA_CHECK(cudaMallocHost((void **) &f.h, sizeof(d4b_sfu_host)));
#endif
        memset((void *) f.h, 0, sizeof(d4b_sfu_host));
        CUDA_CHECK(cudaMalloc((void **) &f.sc, 32 * 256 * sizeof(int32_t))); CUDA_CHECK(cudaMalloc((void **) &f.sl, 32 * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **) &f.sp, 32 * 256 * sizeof(float)));  CUDA_CHECK(cudaMalloc((void **) &f.st, 256 * sizeof(int32_t)));
    }
    if (n > 256) {
        return 0;
    }
    d4b_sfu_args b = a;
    b.o_c = f.sc; b.o_l = f.sl; b.o_p = f.sp; b.o_tok = f.st;
    d4b_sfu_kernel<<<n, WARP_SIZE, 0, ctx->stream()>>>(b);
    CUDA_CHECK(cudaGetLastError());
    f.end = nd[D + 8];
    f.args = a;
    f.n = n;
    return 0;
}
static void d4b_sfu_after(ggml_backend_cuda_context * ctx, const ggml_tensor * node) {   // mode 2: the normal chain's end - compare
    auto & f = g_d4b_sfu;
    if (f.end == nullptr || node != f.end) {
        return;
    }
    f.end = nullptr;
    const d4b_sfu_args & a = f.args;
    d4b_sfu_compare<<<(f.n + 63) / 64, 64, 0, ctx->stream()>>>(a.k, f.n, a.o_c, a.o_l, a.o_p, a.o_tok, f.sc, f.sl, f.sp, f.st, f.h);
    CUDA_CHECK(cudaGetLastError());
}

// daily4b big_direct + chunk_flush (2026-11-26, Bonsai speed): HIP on Windows submits nothing before a later call, and a replayed GPU graph of
// ~5,000 nodes reaches the card ~3 ms after its launch (+1.7 ms more card time than the same kernels launched one by one).
// DAILY4B_BIG_DIRECT=N: graphs with >= N nodes are launched kernel by kernel (no GPU-graph replay).
// DAILY4B_CHUNK_FLUSH=F,M: in such a graph, hand the launched kernels to the card after node F, then every M nodes (stream query = submit),
// so the card starts while the processor is still launching the rest. Same kernels, same order, same queue: exact.
static int d4b_big_direct() { static const int v = [] { const char * e = getenv("DAILY4B_BIG_DIRECT"); return e ? atoi(e) : 0; }(); return v; }
static void d4b_chunk_flush_cfg(int & first, int & every) {
    static const std::pair<int, int> fm = [] { int f = 0, m = 0; const char * e = getenv("DAILY4B_CHUNK_FLUSH"); if (e && sscanf(e, "%d,%d", &f, &m) < 1) { f = 0; } return std::make_pair(f, m); }();
    first = fm.first; every = fm.second;
}

// engine skip_nodes (2026-11-27, TIMING ONLY - the output is garbage): DAILY4B_SKIP="OP:ne0xne1xne2;OP:..." skips (launches nothing for)
// every graph node whose op name (or unary op name, e.g. SILU) and first three dims match one rule; -1 / * = any dim. Used to measure in place
// what a class of small kernels costs per check (the most a merge of that class can save). Default off: one getenv, then a bool.
struct d4b_skip_rule { std::string op; int64_t ne[3]; };
static const std::vector<d4b_skip_rule> & d4b_skip_rules() {
    static const std::vector<d4b_skip_rule> rules = [] {
        std::vector<d4b_skip_rule> v; const char * e = getenv("DAILY4B_SKIP"); if (!e || !*e) { return v; }
        std::string s(e); size_t p0 = 0;
        while (p0 < s.size()) {
            size_t p1 = s.find(';', p0); if (p1 == std::string::npos) { p1 = s.size(); }
            std::string r = s.substr(p0, p1 - p0); p0 = p1 + 1;
            size_t c = r.find(':'); if (c == std::string::npos) { continue; }
            d4b_skip_rule q; q.op = r.substr(0, c); q.ne[0] = q.ne[1] = q.ne[2] = -1;
            std::string d = r.substr(c + 1); int k = 0; size_t a = 0;
            while (k < 3 && a <= d.size()) {
                size_t b = d.find('x', a); if (b == std::string::npos) { b = d.size(); }
                std::string tok = d.substr(a, b - a); q.ne[k++] = (tok.empty() || tok == "*") ? -1 : atoll(tok.c_str()); a = b + 1;
            }
            v.push_back(q);
        }
        fprintf(stderr, "engine skip_nodes: %d rules (TIMING ONLY, output is garbage)\n", (int) v.size());
        return v;
    }();
    return rules;
}
static bool d4b_skip_node(const ggml_tensor * node) {
    const auto & rules = d4b_skip_rules();
    if (rules.empty()) { return false; }
    const char * opn = node->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(node)) : ggml_op_name(node->op);
    for (const auto & r : rules) {
        if (r.op != opn) { continue; }
        bool ok = true;
        for (int k = 0; k < 3; ++k) { if (r.ne[k] >= 0 && r.ne[k] != node->ne[k]) { ok = false; } }
        if (ok) { return true; }
    }
    return false;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;
    ggml_op_prof_tag = cgraph->n_nodes >= 1500 ? "17a " : cgraph->n_nodes >= 150 ? "guess " : "takein ";   // daily4b op_prof_tag
    if (ggml_op_prof_mode() == 1) { ggml_op_prof_gate_begin(cuda_ctx->stream()); }   // engine prof_gate

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            rd_n = 0;   // daily4b rs_direct: state copies skipped in this pass only
            d4b_fs_dst = nullptr;   // engine fwht_signs: nothing armed from an earlier pass (critic 11-26)
            d4b_cf_armed = false;   // engine cont_fold
            int cf_next = -1, cf_every = 0;   // daily4b chunk_flush: next node index after which the launched kernels are submitted
            if (!use_cuda_graph && d4b_big_direct() > 0 && cgraph->n_nodes >= d4b_big_direct()) {
                int cf_first = 0; d4b_chunk_flush_cfg(cf_first, cf_every);
                if (cf_first > 0) { cf_next = cf_first; }
            }
            const bool cf_on = cf_next > 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                if (cf_next >= 0 && i >= cf_next) {   // daily4b chunk_flush (>=: fused nodes make the loop skip indices)
                    if (!is_concurrent_event_active) {
#if defined(GGML_USE_HIP)
                        (void) hipStreamQuery(cuda_ctx->stream());
#else
                        (void) cudaStreamQuery(cuda_ctx->stream());
#endif
                        cf_next = cf_every > 0 ? i + cf_every : -1;
                    } else {
                        cf_next = i + 1;   // a concurrent section: submit right after it
                    }
                }
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }
                if (d4b_skip_node(node)) {   // engine skip_nodes (timing only)
                    continue;
                }

                if (d4b_cfold_node(cuda_ctx, node)) {   // daily4b conv_fold: done inside the tree conv's launch
                    continue;
                }
                if (!should_launch_concurrent_events && rd_try_defer(cgraph, i)) {
                    continue;   // daily4b rs_direct: the GDN reads this state row from the cache itself
                }

                if (d4b_convstate_skip(cgraph, i)) {   // daily4b fuse_kernels: the tree conv reads this row itself
                    continue;
                }
                if (d4b_ab_node(cuda_ctx, cgraph, i)) {   // engine ab_fuse: the GDN gate inputs in one launch (or done already)
                    continue;
                }
                if (d4b_qkv_node(cuda_ctx, cgraph, i)) {   // daily4b qkv_merge: launched (first matrix) or done already (the others)
                    continue;
                }
                if (d4b_topk_mapped_node(cuda_ctx, cgraph, i)) {   // daily4b helper_fast: the helper's top-k over its 64K words
                    continue;
                }
                {   // engine cont_fold: the permute copy + signs read by the rotation itself
                    const int nc = d4b_contfold_node(cgraph, i);
                    if (nc > 0) {
                        i += nc;
                        continue;
                    }
                }
                {   // engine norm_fwht: norm + weight + signs + rotation (+ layout) in one launch
                    const int nf = d4b_normfwht_node(cuda_ctx, cgraph, i);
                    if (nf > 0) {
                        i += nf;
                        continue;
                    }
                }
                if (d4b_fsign_node(cgraph, i)) {   // engine fwht_signs: the next FWHT applies these signs on load
                    continue;
                }
                cudaEvent_t prof_fa = nullptr;
                if (ggml_op_prof_mode() == 1) { prof_fa = ggml_op_prof_event(); CUDA_CHECK(cudaEventRecord(prof_fa, cuda_ctx->stream())); }
                {   // daily4b sample_fuse
                    const int sfu = d4b_sfu_try(cuda_ctx, cgraph, i);
                    if (sfu > 0) {
                        i += sfu - 1;
                        continue;
                    }
                }
                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                if (prof_fa != nullptr) {
                    if (nodes_to_skip == 0) { ggml_op_prof_used--; }
                    else { cudaEvent_t fb = ggml_op_prof_event(); CUDA_CHECK(cudaEventRecord(fb, cuda_ctx->stream()));
                           ggml_op_prof_pending.push_back({prof_fa, fb, ggml_op_prof_key(node, "FUSED+")}); }
                }

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                cudaEvent_t prof_a = nullptr;
                if (ggml_op_prof_mode() == 1) { prof_a = ggml_op_prof_event(); CUDA_CHECK(cudaEventRecord(prof_a, cuda_ctx->stream())); }
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                d4b_sfu_after(cuda_ctx, node);   // daily4b sample_fuse (mode 2)
                if (prof_a != nullptr) { cudaEvent_t pb = ggml_op_prof_event(); CUDA_CHECK(cudaEventRecord(pb, cuda_ctx->stream()));
                                         ggml_op_prof_pending.push_back({prof_a, pb, ggml_op_prof_key(node, "")}); }
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            if (cf_on) {   // daily4b chunk_flush: the tail too
#if defined(GGML_USE_HIP)
                (void) hipStreamQuery(cuda_ctx->stream());
#else
                (void) cudaStreamQuery(cuda_ctx->stream());
#endif
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
            if (ggml_op_prof_mode() == 1) { ggml_op_prof_gate_end(); ggml_op_prof_flush(cuda_ctx->stream()); }   // engine prof_gate: release, then read
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// daily4b graph_dump (2026-10-13): GGML_CUDA_DUMP_GRAPH=<file> - node list of the first two big graphs, for planning fusions
static void ggml_cuda_dump_graph(const ggml_cgraph * cgraph) {
    static const char * path = getenv("GGML_CUDA_DUMP_GRAPH");
    static const int skip  = getenv("GGML_CUDA_DUMP_GRAPH_SKIP") ? atoi(getenv("GGML_CUDA_DUMP_GRAPH_SKIP")) : 0;
    static const int ndump = getenv("GGML_CUDA_DUMP_GRAPH_N")    ? atoi(getenv("GGML_CUDA_DUMP_GRAPH_N"))    : 2;
    static const int nmin  = getenv("GGML_CUDA_DUMP_GRAPH_MIN")  ? atoi(getenv("GGML_CUDA_DUMP_GRAPH_MIN"))  : 500;
    static int dumped = 0, seen = 0;
    if (!path || dumped >= ndump || cgraph->n_nodes < nmin) {
        return;
    }
    if (seen++ < skip) {
        return;
    }
    FILE * f = fopen(path, dumped == 0 ? "w" : "a");
    if (!f) {
        return;
    }
    fprintf(f, "=== graph %d (big graph %d): %d nodes\n", dumped, seen - 1, cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        fprintf(f, "%5d %-16s %-32s [%lld,%lld,%lld,%lld]", i, ggml_op_desc(n), n->name,
                (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3]);
        for (int j = 0; j < GGML_MAX_SRC && n->src[j]; ++j) {
            fprintf(f, "  s%d=%s", j, n->src[j]->name);
        }
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            fprintf(f, "  (not computed)");
        }
        fprintf(f, "\n");
    }
    fclose(f);
    dumped++;
}

// daily4b busy_log (2026-10-14): GGML_CUDA_BUSY_LOG=<file> - per graph: host entry/exit (us), card time (ms), nodes
#if defined(GGML_USE_HIP)
#define BUSY_EV_CREATE hipEventCreate
#define BUSY_EV_RECORD hipEventRecord
#define BUSY_EV_QUERY hipEventQuery
#define BUSY_EV_SYNC hipEventSynchronize
#define BUSY_EV_ELAPSED hipEventElapsedTime
#define BUSY_EV_DESTROY hipEventDestroy
#define BUSY_OK hipSuccess
#else
#define BUSY_EV_CREATE cudaEventCreate
#define BUSY_EV_RECORD cudaEventRecord
#define BUSY_EV_QUERY cudaEventQuery
#define BUSY_EV_SYNC cudaEventSynchronize
#define BUSY_EV_ELAPSED cudaEventElapsedTime
#define BUSY_EV_DESTROY cudaEventDestroy
#define BUSY_OK cudaSuccess
#endif
struct ggml_cuda_busy_rec { long long t0, t1; cudaEvent_t a, b; int n; int sid = 0; long long bytes = 0; };   // daily4b busy_marks: + queue, bytes
static FILE * ggml_cuda_busy_file() {
    static FILE * f = [] { const char * p = getenv("GGML_CUDA_BUSY_LOG"); return p ? fopen(p, "w") : (FILE *) nullptr; }();
    return f;
}
static std::vector<ggml_cuda_busy_rec> & ggml_cuda_busy_q() {
    static std::vector<ggml_cuda_busy_rec> q;
    return q;
}
static void ggml_cuda_busy_flush(bool wait) {
    std::vector<ggml_cuda_busy_rec> & q = ggml_cuda_busy_q();
    static cudaEvent_t prev_b = nullptr;   // end event of the previous graph (kept for the gap)
    size_t k = 0;
    for (; k < q.size(); ++k) {
        ggml_cuda_busy_rec & r = q[k];
        if (!wait && BUSY_EV_QUERY(r.b) != BUSY_OK) break;
        BUSY_EV_SYNC(r.b);
        float ms = 0.0f, gap = -1.0f;
        BUSY_EV_ELAPSED(&ms, r.a, r.b);
        if (prev_b) { BUSY_EV_ELAPSED(&gap, prev_b, r.a); BUSY_EV_DESTROY(prev_b); }
        static cudaEvent_t ref = nullptr; static double base = 0.0;   // daily4b busy_marks: card start time from a reference event
        bool keep_a = false;
        if (!ref) { ref = r.a; keep_a = true; }
        float st = 0.0f; BUSY_EV_ELAPSED(&st, ref, r.a);
        const double start = base + st;
        fprintf(ggml_cuda_busy_file(), "%lld %lld %.4f %d %.4f %.4f %d %lld\n", r.t0, r.t1, ms, r.n, gap, start, r.sid, r.bytes);
        if (st > 2000.0f) { if (ref != r.a) BUSY_EV_DESTROY(ref); ref = r.a; base = start; keep_a = true; }   // float ms keep ~us precision
        if (!keep_a) BUSY_EV_DESTROY(r.a);
        prev_b = r.b;
    }
    q.erase(q.begin(), q.begin() + k);
    if (wait) fflush(ggml_cuda_busy_file());
}
static void ggml_cuda_busy_atexit() { ggml_cuda_busy_flush(true); }
// daily4b busy_marks (2026-10-14)
static int ggml_cuda_busy_sid(cudaStream_t s) {
    static std::vector<cudaStream_t> v;
    for (size_t i = 0; i < v.size(); ++i) if (v[i] == s) return (int) i;
    v.push_back(s);
    return (int) v.size() - 1;
}
static bool ggml_cuda_busy_marks_on() {
    static const bool on = [] { const char * v = getenv("GGML_CUDA_BUSY_MARKS"); return v && atoi(v) == 1 && ggml_cuda_busy_file() != nullptr; }();
    return on;
}
static cudaEvent_t ggml_cuda_busy_mark_begin(cudaStream_t s) {
    if (!ggml_cuda_busy_marks_on()) return nullptr;
    cudaEvent_t a = nullptr; BUSY_EV_CREATE(&a); BUSY_EV_RECORD(a, s);
    return a;
}
static void ggml_cuda_busy_mark_end(cudaEvent_t a, cudaStream_t s, int tag, long long t0, long long bytes) {
    if (!a) return;
    cudaEvent_t b = nullptr; BUSY_EV_CREATE(&b); BUSY_EV_RECORD(b, s);
    ggml_cuda_busy_q().push_back({ t0, (long long) ggml_time_us(), a, b, tag, ggml_cuda_busy_sid(s), bytes });
}
static void ggml_cuda_busy_mark_sync(cudaEvent_t a, cudaEvent_t b, cudaStream_t s, long long t0) {   // both events recorded before the sync
    if (!a) return;
    ggml_cuda_busy_q().push_back({ t0, (long long) ggml_time_us(), a, b, -9, ggml_cuda_busy_sid(s), 0 });
}
static void ggml_cuda_busy_mark_point(cudaStream_t s, int tag) {
    cudaEvent_t a = ggml_cuda_busy_mark_begin(s);
    ggml_cuda_busy_mark_end(a, s, tag, ggml_time_us(), 0);
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    d4b_tl_scope d4b_tl_s_("graph", (long long) (cgraph->n_nodes));   // daily4b hip_rt cpu_tl
    const int64_t t_entry_launch = ggml_time_us();
    ggml_cuda_dump_graph(cgraph);
    ggml_cuda_dqw_new_graph();   // daily4b dq_wmma v9
    qkv_skip_n = 0; ab_skip_n = 0;              // daily4b qkv_merge
    d4b_cfold_graph_start();   // daily4b conv_fold
    if (ca_gate_counts) {
        static unsigned long long checks = 0;
        if (++checks % 100 == 0) ca_gate_report();
    }
    {   // daily4b fuse_kernels check mode: the bit comparison so far
        static long long n_g = 0;
        if (g_d4b_fuse_bad != nullptr && ++n_g % 500 == 0) {
            GGML_LOG_WARN("daily4b fuse check: %lld graph runs, %llu floats differ\n", n_g, *(volatile unsigned long long *) g_d4b_fuse_bad);
        }
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    const bool d4b_bd_now = d4b_big_direct() > 0 && cgraph->n_nodes >= d4b_big_direct();   // daily4b big_direct: no graph bookkeeping either
    if (graph->is_enabled() && !d4b_bd_now) {
        const bool graph_compatible = d4b_graph_compat(cuda_ctx, graph_key, cgraph);   // daily4b hip_cpu #5
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (ggml_op_prof_mode() == 1) { use_cuda_graph = false; cuda_graph_update_required = false; }   // checkspeed: timer needs graphs off
    if (d4b_big_direct() > 0 && cgraph->n_nodes >= d4b_big_direct()) { use_cuda_graph = false; cuda_graph_update_required = false; }   // daily4b big_direct
    d4b_pq_cur_cgraph = cgraph;   // engine pq_direct
    if (d4b_pq_graph(cuda_ctx, graph_key, use_cuda_graph, cuda_graph_update_required)) {   // daily4b check_prequeue: the queued check, released
        return GGML_STATUS_SUCCESS;
    }
    // checkspeed: GGML_CUDA_LAUNCH_LOG=<file> - per graph_compute: time of the graph check above, launch time below
    static FILE * launch_log = [] { const char * p = getenv("GGML_CUDA_LAUNCH_LOG"); return p ? fopen(p, "w") : (FILE *) nullptr; }();
    const int64_t t_launch0 = launch_log ? ggml_time_us() : 0;

    cudaEvent_t busy_a = nullptr;   // daily4b busy_log
    if (ggml_cuda_busy_file()) { static const bool reg = (atexit(ggml_cuda_busy_atexit), true); (void) reg;
        ggml_cuda_busy_flush(false); BUSY_EV_CREATE(&busy_a); BUSY_EV_RECORD(busy_a, cuda_ctx->stream()); }
    if (ca_expand_mode() || ca_tail_mode()) {
        if (!use_cuda_graph || cuda_graph_update_required) ca_expand_prepare(cuda_ctx, cgraph);
        if (ca_expand_mode() == 2 || ca_tail_mode() == 2) {
            static unsigned long long ca_expand_reports = 0;
            if (++ca_expand_reports % 100 == 0) ca_expand_report(cuda_ctx);
        }
    }
    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    d4b_pq_graph_done(cuda_ctx, graph_key, use_cuda_graph);   // daily4b check_prequeue: noted for the next queued check
    {   // daily4b launch_flush: submit the launched work now (HIP otherwise holds it until a later call)
        static const bool lf = [] { const char * v = getenv("DAILY4B_LAUNCH_FLUSH"); return v && atoi(v) == 1; }();
        if (lf) {
#if defined(GGML_USE_HIP)
            (void) hipStreamQuery(cuda_ctx->stream());
#else
            (void) cudaStreamQuery(cuda_ctx->stream());
#endif
        }
    }
    if (busy_a) {   // daily4b busy_log
        cudaEvent_t busy_b = nullptr; BUSY_EV_CREATE(&busy_b); BUSY_EV_RECORD(busy_b, cuda_ctx->stream());
        ggml_cuda_busy_q().push_back({ (long long) t_entry_launch, (long long) ggml_time_us(), busy_a, busy_b, cgraph->n_nodes, ggml_cuda_busy_sid(cuda_ctx->stream()), 0 });   // daily4b busy_marks: + queue
    }

    if (launch_log) {
        static int64_t t_check_acc = 0; (void) t_check_acc;
        fprintf(launch_log, "%lld %lld %d %d\n", (long long) (t_launch0 - t_entry_launch), (long long) (ggml_time_us() - t_launch0), (int) use_cuda_graph, cgraph->n_nodes); fflush(launch_log);   // daily4b busy_log
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    d4b_pq_q1(cuda_ctx, D4B_PQ_A_EVENT);   // daily4b check_prequeue
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        d4b_pq_q1(cuda_ctx, D4B_PQ_A_EVENT);   // daily4b check_prequeue
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
        ggml_cuda_busy_mark_point(cuda_ctx->stream(), -8);   // daily4b busy_marks
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                    if (op->src[0]->type == GGML_TYPE_BF16) {
                        // BF16 support came from upstream after #28477 was written; the strided
                        // kernel below is F32/F16 only, so BF16 keeps upstream's contiguous rule
                        return ggml_is_contiguous(op->src[0]);
                    }
                    return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                           op->type == op->src[0]->type &&
                           ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op);
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    // TODO: should become:
                    //return ggml_is_contiguous_rows(op->src[0]);
                    return ggml_is_contiguous(op->src[0]);
                case GGML_UNARY_OP_CEIL:
                    return ggml_is_contiguous_rows(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(op, 3) == GGML_PREC_F32) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F16) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F16) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F16) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_IQ4_NL && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_IQ4_NL && src1_type == GGML_TYPE_F16) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0])) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
            return true;
#else
            return op->src[0]->ne[0] <= 1024;
#endif // defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return true;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// daily4b sched_batch (2026-10-14): several host -> card tensor copies as one copy into a staging buffer + one unpack kernel
#define SB_MAX 32
struct sb_segs {
    char *       dst[SB_MAX];
    unsigned int off[SB_MAX];
    unsigned int len[SB_MAX];
};
static __global__ void sb_unpack(const char * __restrict__ stage, const sb_segs s) {
    const int k = blockIdx.y;
    const unsigned int len = s.len[k];
    const char * src = stage + s.off[k];
    char * dst = s.dst[k];
    const unsigned int stride = gridDim.x * blockDim.x;
    const unsigned int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (((uintptr_t) dst & 3) == 0) {   // the staging offsets are 256-byte aligned
        const unsigned int n4 = len / 4;
        for (unsigned int i = i0; i < n4; i += stride) {
            ((unsigned int *) dst)[i] = ((const unsigned int *) src)[i];
        }
        for (unsigned int i = n4 * 4 + i0; i < len; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (unsigned int i = i0; i < len; i += stride) {
            dst[i] = src[i];
        }
    }
}
struct sb_stage {
    void * host = nullptr;
    void * dev  = nullptr;
    size_t cap  = 0;
};
// dst[i] (card tensors of this backend) <- src[i] (host memory, nbytes[i]); false = not done (caller copies one by one).
// The caller waits for the backend afterwards before the sources may change (the scheduler does).
static bool ggml_backend_cuda_set_tensors_batch_impl(ggml_backend_t backend, ggml_tensor * const * dst, const void * const * src, const size_t * nbytes, int n) {
    if (n <= 0 || n > SB_MAX || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    sb_segs segs = {};
    size_t total = 0;
    unsigned int maxlen = 0;
    for (int i = 0; i < n; ++i) {
        ggml_backend_buffer_t buf = dst[i]->view_src ? dst[i]->view_src->buffer : dst[i]->buffer;
        if (buf == nullptr || buf->buft != ggml_backend_cuda_buffer_type(ctx->device) || nbytes[i] > (size_t) 1 << 30) {
            return false;
        }
        segs.dst[i] = (char *) dst[i]->data;
        segs.off[i] = (unsigned int) total;
        segs.len[i] = (unsigned int) nbytes[i];
        total += (nbytes[i] + 255) & ~(size_t) 255;
        maxlen = std::max(maxlen, (unsigned int) nbytes[i]);
    }
    if (total == 0 || total > (size_t) 1 << 30) {
        return false;
    }
    // daily4b shared_queue: 4 staging buffers per context, each reused only after its previous copy finished (an event), so the
    // scheduler need not wait for this copy (with one shared queue that wait would also wait for the other context's work)
    struct sb_ring { sb_stage st[4]; cudaEvent_t ev[4] = { nullptr, nullptr, nullptr, nullptr }; int next = 0;
                     bool used[4] = { false, false, false, false }; uint64_t epoch[4] = { 0, 0, 0, 0 }; };   // daily4b no_events
    static std::unordered_map<ggml_backend_cuda_context *, sb_ring> stages;
    sb_ring & ring = stages[ctx];
    const int slot = ring.next;
    ring.next = (ring.next + 1) % 4;
    sb_stage & s = ring.st[slot];
    ggml_cuda_set_device(ctx->device);
    const bool noev = d4b_no_events_on() && ctx->sq_on;   // daily4b no_events
    if (noev) {
        if (ring.used[slot] && g_d4b_qepoch <= ring.epoch[slot]) {   // no wait for the whole queue since this buffer's last copy was queued
            CUDA_CHECK(cudaStreamSynchronize(ctx->stream_raw()));
            g_d4b_qepoch++;
        }
    } else if (ring.ev[slot] != nullptr) {
        CUDA_CHECK(cudaEventSynchronize(ring.ev[slot]));   // this staging buffer's previous copy has finished
    }
    if (s.cap < total) {   // nothing uses this staging buffer now (its event above)
        if (s.host) {
            CUDA_CHECK(cudaFreeHost(s.host));
            CUDA_CHECK(cudaFree(s.dev));
        }
        s.cap = std::max(total, (size_t) 1 << 20);
        CUDA_CHECK(cudaMallocHost(&s.host, s.cap));
        CUDA_CHECK(cudaMalloc(&s.dev, s.cap));
    }
    for (int i = 0; i < n; ++i) {
        memcpy((char *) s.host + segs.off[i], src[i], nbytes[i]);
    }
    const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(ctx->stream());   // daily4b busy_marks
    // daily4b sb_zerocopy (2026-10-14): the unpack kernel reads the pinned staging buffer directly (no copy-engine transfer);
    // DAILY4B_SB_ZEROCOPY=0 = copy to the card first; batches over 2 MB (long prompts) always use the copy engine
    static const bool zc = [] { const char * v = getenv("DAILY4B_SB_ZEROCOPY"); return !(v && atoi(v) == 0); }();
    void * zc_src = nullptr;
    if (zc && total <= ((size_t) 2 << 20) && cudaHostGetDevicePointer(&zc_src, s.host, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        zc_src = nullptr;
    }
    if (zc_src == nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(s.dev, s.host, total, cudaMemcpyHostToDevice, ctx->stream()));
    }
    const dim3 grid(std::min(64u, (maxlen / 4 + 255) / 256 + 1), n);
    sb_unpack<<<grid, 256, 0, ctx->stream()>>>((const char *) (zc_src ? zc_src : s.dev), segs);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_busy_mark_end(bm_a, ctx->stream(), -5, bm_t0, (long long) total);
    if (noev) {   // daily4b no_events: this buffer is free again after the next wait for the whole queue
        ring.used[slot] = true;
        ring.epoch[slot] = g_d4b_qepoch;
        return true;
    }
    if (ring.ev[slot] == nullptr) {   // daily4b shared_queue
        CUDA_CHECK(cudaEventCreateWithFlags(&ring.ev[slot], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(ring.ev[slot], ctx->stream()));
    return true;
}

// daily4b d2d_batch (2026-10-14): many small card-to-card copies (same card, possibly between two backends' queues) as one
// gather kernel on the source queue, then one event the destination queue waits for
#define D2D_MAX 128
struct d2d_items {
    char *       dst[D2D_MAX];
    const char * src[D2D_MAX];
    unsigned int n  [D2D_MAX];
};
static __global__ void d2d_gather(const d2d_items it) {
    const int k = blockIdx.y;
    const unsigned int len = it.n[k];
    const char * src = it.src[k];
    char * dst = it.dst[k];
    const unsigned int stride = gridDim.x * blockDim.x;
    const unsigned int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if ((((uintptr_t) dst | (uintptr_t) src) & 3) == 0) {
        const unsigned int n4 = len / 4;
        for (unsigned int i = i0; i < n4; i += stride) {
            ((unsigned int *) dst)[i] = ((const unsigned int *) src)[i];
        }
        for (unsigned int i = n4 * 4 + i0; i < len; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (unsigned int i = i0; i < len; i += stride) {
            dst[i] = src[i];
        }
    }
}
static bool ggml_backend_cuda_copy_d2d_batch(ggml_backend_t backend_src, ggml_backend_t backend_dst, void * const * dst,
                                             const void * const * src, const size_t * nbytes, int n) {
    d4b_tl_scope d4b_tl_s_("d2d", (long long) (0));   // daily4b hip_rt cpu_tl
    if (n <= 0 || !ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }
    ggml_backend_cuda_context * cs = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cd = (ggml_backend_cuda_context *) backend_dst->context;
    d4b_pq_q1(cs, D4B_PQ_A_PROC);   // daily4b check_prequeue
    if (cd != cs) {
        d4b_pq_q1(cd, D4B_PQ_A_PROC);
    }
    if (ggml_cuda_get_physical_device(cs->device) != ggml_cuda_get_physical_device(cd->device)) {
        return false;
    }
    ggml_cuda_set_device(cs->device);
    const long long bm_t0 = ggml_time_us(); cudaEvent_t bm_a = ggml_cuda_busy_mark_begin(cs->stream());   // daily4b busy_marks
    long long bm_bytes = 0;
    for (int i = 0; i < n; ++i) bm_bytes += (long long) nbytes[i];
    for (int b = 0; b < n; b += D2D_MAX) {
        const int m = std::min(D2D_MAX, n - b);
        d2d_items it = {};
        unsigned int maxlen = 0;
        for (int k = 0; k < m; ++k) {
            if (nbytes[b + k] > (size_t) 1 << 30) {
                return false;
            }
            it.dst[k] = (char *) dst[b + k];
            it.src[k] = (const char *) src[b + k];
            it.n[k]   = (unsigned int) nbytes[b + k];
            maxlen = std::max(maxlen, it.n[k]);
        }
        const dim3 grid(std::min(32u, (maxlen / 4 + 255) / 256 + 1), m);
        d2d_gather<<<grid, 256, 0, cs->stream()>>>(it);
        CUDA_CHECK(cudaGetLastError());
    }
    ggml_cuda_busy_mark_end(bm_a, cs->stream(), -6, bm_t0, bm_bytes);   // daily4b busy_marks
    if (backend_src != backend_dst && cs->stream_raw() != cd->stream_raw()) {   // daily4b shared_queue: one queue = in order already
        if (!cs->copy_event) {
            CUDA_CHECK(cudaEventCreateWithFlags(&cs->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cs->copy_event, cs->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cd->stream(), cs->copy_event, 0));
        ggml_cuda_busy_mark_point(cd->stream(), -7);   // daily4b busy_marks
    }
    return true;
}

// daily4b d2h_batch (2026-10-14): many small card -> host copies as one kernel writing straight into pinned host memory
// (llama's per-row sampled outputs: 3 values per output row). false = not done (caller copies one by one).
#define D2H_MAX 64
#define D2H_MAX_BYTES 4096
struct d2h_items {
    const char * src[D2H_MAX];
    char *       dst[D2H_MAX];
    unsigned int n  [D2H_MAX];
};
static __global__ void d2h_put(const d2h_items it) {
    const int k = blockIdx.x;
    const unsigned int len = it.n[k];
    const char * src = it.src[k];
    char * dst = it.dst[k];
    if ((((uintptr_t) dst | (uintptr_t) src | len) & 3) == 0) {
        for (unsigned int i = threadIdx.x; i < len / 4; i += blockDim.x) {
            ((unsigned int *) dst)[i] = ((const unsigned int *) src)[i];
        }
    } else {
        for (unsigned int i = threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
    __threadfence_system();
}
static void * ggml_cuda_d2h_dev_ptr(void * host) {   // the card's address of pinned host memory, nullptr if not pinned
    static std::unordered_map<void *, void *> cache;
    auto it = cache.find(host);
    if (it != cache.end()) {
        return it->second;
    }
    void * dev = nullptr;
#if defined(GGML_USE_HIP)
    hipPointerAttribute_t a;
    if (hipPointerGetAttributes(&a, host) == hipSuccess && a.type == hipMemoryTypeHost) {
        dev = a.devicePointer;
    }
#else
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, host) == cudaSuccess && a.type == cudaMemoryTypeHost) {
        dev = a.devicePointer;
    }
#endif
    (void) cudaGetLastError();   // a plain host pointer reports an error: not pinned
    if (cache.size() > 4096) {
        cache.clear();
    }
    cache[host] = dev;
    return dev;
}
static bool ggml_backend_cuda_get_tensors_batch_impl(ggml_backend_t backend, const ggml_tensor * const * src, void * const * dst,
                                                const size_t * nbytes, int n) {
    static const bool on = [] { const char * v = getenv("DAILY4B_D2H_BATCH"); return !(v && atoi(v) == 0); }();
    if (!on || n <= 0 || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    std::vector<char *> ddev(n);
    for (int i = 0; i < n; ++i) {
        ggml_backend_buffer_t buf = src[i]->view_src ? src[i]->view_src->buffer : src[i]->buffer;
        if (buf == nullptr || buf->buft != ggml_backend_cuda_buffer_type(ctx->device) || nbytes[i] > D2H_MAX_BYTES ||
            nbytes[i] > ggml_nbytes(src[i])) {
            return false;
        }
        ddev[i] = (char *) ggml_cuda_d2h_dev_ptr(dst[i]);
        if (ddev[i] == nullptr) {
            return false;
        }
    }
    for (int b = 0; b < n; b += D2H_MAX) {
        const int m = std::min(D2H_MAX, n - b);
        d2h_items it = {};
        for (int k = 0; k < m; ++k) {
            it.src[k] = (const char *) src[b + k]->data;
            it.dst[k] = ddev[b + k];
            it.n[k]   = (unsigned int) nbytes[b + k];
        }
        d2h_put<<<m, 64, 0, ctx->stream()>>>(it);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

// daily4b dflash_c2 (2026-10-14): the card step before a DFlash guess block queued before the CPU knew how many guesses were
// accepted (see ggml-daily4b.h, llama_dflash_c2_arm): a, first token, positions, KQ-mask cells that depend on a
#include "ggml-daily4b.h"
#include "d4b-pq.h"   // daily4b check_prequeue tree mode
static int32_t * ggml_cuda_c2_a_dev = nullptr;   // debug (DAILY4B_DFLASH_C2_DEBUG): dump of the last step (GGML_D4B_C2_DBG_N ints)
static __global__ void d4b_c2_kernel(const ggml_d4b_c2_params p, int32_t * a_dbg) {
    __shared__ int32_t s_a;
    if (threadIdx.x == 0) {
        int32_t a = 0;
        while (a < p.n_guess && *p.picks[a] == p.guess[a]) {
            ++a;
        }
        s_a = a;
        if (a_dbg != nullptr) {   // a, picks, guesses
            a_dbg[0] = a;
            for (int k = 0; k <= p.n_guess && k < 16; ++k) {
                a_dbg[1 + k] = *p.picks[k];
            }
            for (int k = 0; k < p.n_guess && k < 15; ++k) {
                a_dbg[17 + k] = p.guess[k];
            }
        }
        p.tok[0] = *p.picks[a];
    }
    __syncthreads();
    const int32_t a         = s_a;
    const int32_t pos_meta0 = p.pos0 + p.n_guess + 1;   // row i was queued at pos_meta0 + i (all guesses accepted)
    const int32_t pos_act0  = p.pos0 + a + 1;           // ... and belongs at pos_act0 + i
    for (int idx = threadIdx.x; idx < p.n_tok * p.n_pos_sect; idx += blockDim.x) {
        const int i = idx % p.n_tok;
        if (p.pos[idx] == pos_meta0 + i) {
            p.pos[idx] = pos_act0 + i;
        }
    }
    for (int mi = 0; mi < p.n_mask; ++mi) {
        const ggml_d4b_c2_mask & m = p.m[mi];
        for (int w = threadIdx.x; w < m.n_cand * p.n_tok; w += blockDim.x) {
            const int     c  = w / p.n_tok;
            const int     i  = w % p.n_tok;
            const int32_t pc = m.cpos[c];
            const int32_t p1 = pos_act0 + i;
            int32_t p0 = pc;
            bool keep = true;
            if (pc >= pos_meta0) {              // a block cell, stored at its all-accepted position
                p0 = pc - pos_meta0 + pos_act0;
            } else if (pc > p.pos0 + a) {       // take-in row of a guess that was not accepted (removed in the CPU flow)
                keep = false;
            }
            if (keep && m.causal && p0 > p1) {
                keep = false;
            }
            if (keep && m.swa) {
                const bool in_span = m.span_full && p0 >= pos_act0;
                if (!in_span && p1 - p0 >= m.n_swa) {
                    keep = false;
                }
            }
            const size_t off = (size_t) i * m.n_kv + m.col[c];
            if (m.is_f16) {
                ((uint16_t *) m.data)[off] = keep ? (uint16_t) 0x0000 : (uint16_t) 0xFC00;
            } else {
                ((float *) m.data)[off] = keep ? 0.0f : -INFINITY;
            }
        }
    }
}
static bool ggml_backend_cuda_dflash_c2(ggml_backend_t backend, const ggml_d4b_c2_params * p) {
    d4b_tl_scope d4b_tl_s_("c2", (long long) (0));   // daily4b hip_rt cpu_tl
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || p == nullptr || p->n_guess < 1 || p->n_guess > GGML_D4B_C2_MAX_GUESS ||
        p->n_mask < 0 || p->n_mask > 2) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    d4b_pq_q1(ctx, D4B_PQ_A_PROC);   // daily4b check_prequeue
    static const bool dbg = getenv("DAILY4B_DFLASH_C2_DEBUG") != nullptr;
    if (dbg && ggml_cuda_c2_a_dev == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &ggml_cuda_c2_a_dev, GGML_D4B_C2_DBG_N * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(ggml_cuda_c2_a_dev, 0xff, GGML_D4B_C2_DBG_N * sizeof(int32_t)));
    }
    d4b_c2_kernel<<<1, 256, 0, ctx->stream()>>>(*p, dbg ? ggml_cuda_c2_a_dev : nullptr);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
static int ggml_backend_cuda_dflash_c2_dbg(ggml_backend_t backend, int32_t * out, int n) {   // debug: waits for the card
    if (ggml_cuda_c2_a_dev == nullptr || backend == nullptr || !ggml_backend_is_cuda(backend) || out == nullptr || n <= 0) {
        return -1;
    }
    n = std::min(n, GGML_D4B_C2_DBG_N);
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    CUDA_CHECK(cudaMemcpyAsync(out, ggml_cuda_c2_a_dev, n * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    return n;
}

// daily4b tree_bcommit: the tree commit of every recurrent layer (see gated_delta_net.cu); the layer table goes to the card when it changed
static bool ggml_backend_cuda_tree_commit_batch(ggml_backend_t backend, const ggml_d4b_commit_layer * layers, int n_layers,
                                                const ggml_d4b_commit_args * args) {
    d4b_tl_scope d4b_tl_s_("commit", (long long) (0));   // daily4b hip_rt cpu_tl
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || layers == nullptr || args == nullptr || n_layers <= 0 || n_layers > 128 ||
        args->n_path < 1 || args->n_path > 16 || args->n_cidx < 0 || args->n_cidx > 8) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    d4b_pq_q1(ctx, D4B_PQ_A_PROC);   // daily4b check_prequeue
    static ggml_d4b_commit_layer * dev = nullptr;
    static std::vector<ggml_d4b_commit_layer> last;
    if (dev == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &dev, 128 * sizeof(ggml_d4b_commit_layer)));
    }
    if (last.size() != (size_t) n_layers || memcmp(last.data(), layers, (size_t) n_layers * sizeof(ggml_d4b_commit_layer)) != 0) {
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));   // an earlier commit may still read the old table (only when the tree pass moved)
        CUDA_CHECK(cudaMemcpy(dev, layers, (size_t) n_layers * sizeof(ggml_d4b_commit_layer), cudaMemcpyHostToDevice));
        last.assign(layers, layers + n_layers);
    }
    ggml_d4b_commit_args a = *args;
    a.n_layers = n_layers;
    ggml_cuda_d4b_tree_commit(ctx->stream(), dev, a);
    CUDA_CHECK(cudaGetLastError());
    if (ctx->sq_on) {
        ctx->sq_dirty = true;   // daily4b shared_queue: this context queued work after its end-of-work event
        if (d4b_no_events_on()) {   // daily4b no_events: no mark when the helper starts next; 17a's next wait waits for the whole queue
            ctx->sq_dirty = false;
            g_d4b_unsynced = ctx;
        }
    }
    return true;
}

// daily4b card_walk: the walk + the commit (path from the walk) + the commit's end number, queued on this context's queue now (right
// after 17a's tree check); this context's next wait waits for the walk only. false = not queued (the processor commits as before).
void ggml_cuda_d4b_tree_walk_commit(cudaStream_t stream, const ggml_d4b_commit_layer * layers_dev, const ggml_d4b_commit_args & a,
                                    const ggml_d4b_walk_args & w, ggml_d4b_commit_args * a_dev, ggml_d4b_walk_result * res, int32_t seq);
static bool ggml_backend_cuda_tree_walk_commit(ggml_backend_t backend, const ggml_d4b_commit_layer * layers, int n_layers,
                                               const ggml_d4b_commit_args * args, const ggml_d4b_walk_args * w) {
    auto & cw = g_d4b_cwq;
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || layers == nullptr || args == nullptr || w == nullptr || n_layers <= 0 ||
        n_layers > 128 || args->n_cidx < 0 || args->n_cidx > 8 || w->n < 1 || w->n > GGML_D4B_WALK_MAX_NODES || w->n_eog < 0 ||
        w->n_eog > GGML_D4B_WALK_MAX_EOG || cw.failed || cw.armed) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (!ctx->sq_on) {
        return false;   // the wait for the walk only lives on the shared queue
    }
    ggml_cuda_set_device(ctx->device);
    if (cw.res == nullptr) {
        bool ok = true;
#if defined(GGML_USE_HIP)
        ok = ok && hipHostMalloc((void **) &cw.res, sizeof(ggml_d4b_walk_result), hipHostMallocCoherent) == hipSuccess;
        ok = ok && hipHostMalloc((void **) &cw.done, sizeof(uint32_t), hipHostMallocCoherent) == hipSuccess;
#else
        ok = ok && cudaMallocHost((void **) &cw.res, sizeof(ggml_d4b_walk_result)) == cudaSuccess;
        ok = ok && cudaMallocHost((void **) &cw.done, sizeof(uint32_t)) == cudaSuccess;
#endif
        ok = ok && cudaMalloc((void **) &cw.a_dev, sizeof(ggml_d4b_commit_args)) == cudaSuccess;
        ok = ok && cudaMalloc((void **) &cw.layers_dev, 128 * sizeof(ggml_d4b_commit_layer)) == cudaSuccess;
        if (!ok) {
            cw.failed = true;
            (void) cudaGetLastError();
            GGML_LOG_WARN("daily4b card_walk: no pinned / card memory - the processor walks and commits\n");
            return false;
        }
        cw.res->seq = 0;
        *(volatile uint32_t *) cw.done = 0;
    }
    if (cw.last.size() != (size_t) n_layers || memcmp(cw.last.data(), layers, (size_t) n_layers * sizeof(ggml_d4b_commit_layer)) != 0) {
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream_raw()));   // an earlier commit may still read the old table (only when the tree pass moved)
        CUDA_CHECK(cudaMemcpy(cw.layers_dev, layers, (size_t) n_layers * sizeof(ggml_d4b_commit_layer), cudaMemcpyHostToDevice));
        cw.last.assign(layers, layers + n_layers);
    }
    ggml_d4b_commit_args a = *args;
    a.n_layers = n_layers;
    const int32_t seq = ++cw.seq;
    cudaStream_t s = ctx->stream();
    ggml_cuda_d4b_tree_walk_commit(s, cw.layers_dev, a, *w, cw.a_dev, cw.res, seq);
    d4b_flag_kernel<<<1, 32, 0, s>>>(cw.done, (uint32_t) seq);   // the commit's end
    CUDA_CHECK(cudaGetLastError());
    ctx->sq_dirty = true;
    cw.ctx = ctx;
    cw.armed = true;
    return true;
}
// daily4b card_walk: wait until the last queued commit ended (before the processor reads or rewrites the cache)
static void ggml_backend_cuda_tree_walk_wait_commit(ggml_backend_t backend) {
    auto & cw = g_d4b_cwq;
    if (backend == nullptr || cw.done == nullptr || cw.seq == 0 || cw.ctx == nullptr) {
        return;
    }
    if (*(volatile uint32_t *) cw.done == (uint32_t) cw.seq) {
        return;
    }
    ggml_cuda_set_device(cw.ctx->device);
    if (!d4b_cw_spin((const volatile int32_t *) cw.done, cw.seq, cw.ctx->stream_raw())) {
        CUDA_CHECK(cudaStreamSynchronize(cw.ctx->stream_raw()));
    }
}
// daily4b card_walk: the last walk's path (after the wait for it); -1 = not seen yet
static int ggml_backend_cuda_tree_walk_result(ggml_backend_t backend, int32_t * path, int n_max) {
    auto & cw = g_d4b_cwq;
    if (backend == nullptr || path == nullptr || cw.res == nullptr || cw.armed || cw.res->seq != cw.seq) {
        return -1;
    }
    const int n = cw.res->n_path;
    for (int i = 0; i < n && i < n_max; ++i) {
        path[i] = cw.res->path[i];
    }
    return n;
}


// daily4b check_prequeue (2026-10-19, DAILY4B_CHECK_PREQUEUE=1): 17a's tree check queued on a SECOND card queue right after the
// helper's guess block: [wait for a go-number in pinned host memory] [inputs unpacked from pinned staging] [the check's graph as it
// last ran] [its outputs into pinned host memory] [an end number]. The processor releases it once the tree is built: the check's own
// decode is matched step by step (the same input tensors, then the same graph with nothing to re-record, then the same output
// copies); its inputs go into the staging, then the go-number. On Windows HIP a job the processor submits after the guess ends
// starts 140-460 us late; a job already waiting on the card starts a few us after the number (post_check\hopbench3/5). A second
// queue: its jobs are not held behind the shared queue's. The guess's end is seen from a number queued right behind it (flag G).
// Anything that does not match (another graph or inputs, a buffer freed, a cancel) releases the check with harmless inputs (the
// last check's, its cache rows sent to a free cell) after the shared queue's work, waits for it, then does the work the normal
// way; the wait on the card gives up after 1 s the same way. Work queued on the shared queue between queueing and go runs before
// the check (go waits for it); work queued after go waits for the check. Single host thread (the server's).
struct d4b_pq_host {   // pinned, fine-grained
    volatile uint32_t go_seq;
    uint32_t          pad0;
    volatile uint64_t go_src;   // card address of the staging to unpack (the real or the harmless inputs)
    volatile uint32_t flag_g;   // the shared queue reached the end of the guess block
    volatile uint32_t flag_c;   // the queued check and its output copies finished
    volatile uint32_t err;      // the wait timed out (the check ran with the harmless inputs)
    volatile uint32_t pad1;
    volatile unsigned long long t_w, t_go, t_u, t_g, t_c;   // card clock: wait started, go seen, inputs unpacked, flag G, flag C
    volatile unsigned long long t_tr;                       // card clock: tree kernel started
};
static __global__ void d4b_pq_flag_t(volatile uint32_t * f, uint32_t seq, volatile unsigned long long * t) {   // d4b_flag_kernel + card clock
    if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
        t[0] = wall_clock64();
#endif
        __threadfence_system(); f[0] = seq; __threadfence_system();
    }
}
static __global__ void d4b_pq_wait(d4b_pq_host * h, uint32_t seq, const char * harmless, const char ** psrc, unsigned long long limit, int nsleep) {
    if (threadIdx.x != 0) {
        return;
    }
#if defined(GGML_USE_HIP)
    const unsigned long long t0 = wall_clock64();
    h->t_w = t0;
#else
    const unsigned long long t0 = (unsigned long long) clock64();
#endif
    bool ok = true;
    while (h->go_seq != seq) {
#if defined(GGML_USE_HIP)
        if (nsleep <= 0) {
            __builtin_amdgcn_s_sleep(8);
        }
        for (int i = 0; i < nsleep; ++i) {
            __builtin_amdgcn_s_sleep(127);
        }
        if (wall_clock64() - t0 > limit) {
#else
        if ((unsigned long long) clock64() - t0 > limit) {
#endif
            ok = false;
            break;
        }
    }
#if defined(GGML_USE_HIP)
    h->t_go = wall_clock64();
#endif
    __threadfence_system();
    *psrc = ok ? (const char *) (uintptr_t) h->go_src : harmless;
    if (!ok) {
        h->err = seq;
    }
    __threadfence_system();
}
static __global__ void d4b_pq_unpack(const char * const * psrc, const sb_segs s) {   // sb_unpack, from the staging the wait chose
    const char * stage = *psrc;
    const int k = blockIdx.y;
    const unsigned int len = s.len[k];
    const char * src = stage + s.off[k];
    char * dst = s.dst[k];
    const unsigned int stride = gridDim.x * blockDim.x;
    const unsigned int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (((uintptr_t) dst & 3) == 0) {   // the staging offsets are 256-byte aligned
        const unsigned int n4 = len / 4;
        for (unsigned int i = i0; i < n4; i += stride) {
            ((unsigned int *) dst)[i] = ((const unsigned int *) src)[i];
        }
        for (unsigned int i = n4 * 4 + i0; i < len; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (unsigned int i = i0; i < len; i += stride) {
            dst[i] = src[i];
        }
    }
}
struct d4b_pq_rec {   // a tree check's decode as it ran: one input batch, one graph run (replayed), the output copies
    bool valid = false, ok = false, has_in = false, has_graph = false, has_out = false;
    ggml_backend_cuda_context * ctx = nullptr;
    int n_in = 0;
    sb_segs segs = {};
    size_t in_total = 0;
    unsigned int in_maxlen = 0;
    int seg_k = -1, seg_v = -1;
    ggml_type type_k = GGML_TYPE_COUNT, type_v = GGML_TYPE_COUNT;
    int seg_tok = -1, seg_pos = -1, seg_mask = -1, seg_win = -1, seg_trav = -1;   // tree mode: the tree's own inputs
    int uni_seg[SB_MAX] = {}, n_uni_seg = 0, n_uni = 0;                           // sampler draws: inputs in draw order, values
    const void * key = nullptr;
    cudaGraphExec_t instance = nullptr;
    ggml_cgraph * cg = nullptr; int cg_n = 0; bool direct = false;   // engine pq_direct: the check's ggml graph, launched kernel by kernel
    uint64_t cg_uid = 0;   // engine pq_direct: the split graph's uid (changes on every re-split / rebuild; critic 11-26)
    int n_out = 0;
    d2h_items out = {};
    void * out_host[D2H_MAX] = {};
};
struct d4b_pq_state {
    bool init = false, failed = false;
    d4b_pq_host * h = nullptr;
    const char ** d_src = nullptr;
    cudaStream_t q2 = nullptr;
    unsigned long long limit = 0;
    char * stR = nullptr, * stN = nullptr, * stR_dev = nullptr, * stN_dev = nullptr;   // pinned staging: real / harmless inputs
    size_t cap = 0;
    uint32_t seq = 0;
    int phase = 0;   // 0 nothing queued, 1 queued (waits for go), 2 released (its end not seen yet)
    bool verifying = false, recording = false, in_absorbed = false, out_absorbed = false, q1_after_g = false, g_seen = false;
    ggml_backend_cuda_context * ctx_unit = nullptr, * ctx_prev = nullptr;
    ggml_backend_t be_unit = nullptr;
    d4b_pq_rec rec, tmp;
    int ab_n = 0;   // the inputs taken into the staging (to send the normal way after a harmless release)
    ggml_tensor * ab_dst[SB_MAX] = {};
    size_t ab_len[SB_MAX] = {};
    unsigned long long n_queued = 0, n_used = 0, n_slow_go = 0, n_timeout = 0, n_no_rec = 0, n_inval = 0, n_abort[9] = {};
    double rate_mhz = 100.0;   // card clock
    int nsleep = 0;   // DAILY4B_PQ_SLEEP: s_sleep(127) per poll of the card's wait (0: s_sleep(8))
    int mode = 0;     // DAILY4B_PQ_MODE: 0 second queue, 1 second queue started by an event behind the guess block, 2 the shared queue
    cudaEvent_t ev_g = nullptr;
    cudaGraphExec_t uploaded = nullptr;   // the graph last uploaded to the second queue (its first launch there stalled ~1 s otherwise)
    double launch_max = 0;
    unsigned long long n_warm = 0;   // graphs run once on the second queue first
    // tree mode (DAILY4B_PQ_TREE)
    bool tree_mode = false;                        // the queued check is released by the card's tree, not by go
    char * stB = nullptr, * stB_dev = nullptr;     // pinned: the next check's inputs as the processor knows them before the tree
    char * dB = nullptr;                           // card copy of stB (copied while the guess runs)
    size_t capB = 0;
    struct d4b_pqt_out * tree_dev = nullptr, * tree_host = nullptr, * tree_host_dev = nullptr;   // the card's tree (card / pinned)
    uint32_t * dflag = nullptr, * dskip = nullptr;
    int64_t cells[GGML_D4B_PQT_MAX_ROWS] = {};
    int n_rows = 0, n_kv = 0;
    bool dry_pending = false;   // dry run: compare the next check's inputs with the card's tree
    std::vector<uint16_t> mrow;                    // scratch: one expected mask row
    unsigned long long n_tree_ok = 0, n_tree_bad[8] = {};
    unsigned long long n_rec_bad[16] = {};   // why a check's decode could not be recorded (0-8: another card step, as d4b_pq_why; 9 inputs, 10 outputs, 11 no graph replay, 12 two graphs, 13 a free)
    int64_t c_launch0 = 0, c_g = 0, c_go = 0;   // processor us: launch begins, flag G seen, go written
    int64_t c_begin = 0, c_in = 0;              // processor us: the check's decode begins, its inputs taken
    double s_cpu_a = 0, s_cpu_b = 0, s_cpu_c2 = 0;   // flag G -> decode begin, -> inputs taken, -> go
    double s_n = 0, s_launch = 0, s_wlead = 0, s_golat = 0, s_unp = 0, s_chk = 0, s_cpu_tree = 0, s_cpu_c = 0;   // sums for the timing line
    unsigned long long t_c_prev = 0;   // card clock: the last released check's end
    char * stO = nullptr, * stO_dev = nullptr; size_t capO = 0;   // daily4b pq_out_stage: the queued check's outputs (pinned)
    d2h_items qout = {}; void * qout_host[D2H_MAX] = {}; unsigned int qout_off[D2H_MAX] = {}, qout_n[D2H_MAX] = {}; int qout_cnt = 0;
    unsigned long long n_out_staged = 0;
    int64_t c_c = 0;                   // processor us: its end seen
    double s_n2 = 0, s_after = 0, s_cw = 0, s_cpu_after = 0;
    double s_tree = 0, s_tree_n = 0;   // tree mode: tree kernel start -> the check's wait released (card clock)   // last check end -> this guess end (card), -> this wait start (card), -> this launch (processor)
};
static d4b_pq_state g_d4b_pq;
static const char * d4b_pq_why[9] = { "outputs", "copy", "graph", "card copy", "event", "card step", "inputs", "decode end", "free/cancel" };
static bool d4b_pq_on() {
    static const bool on = [] {
        const char * v = getenv("DAILY4B_CHECK_PREQUEUE"); const char * cw = getenv("DAILY4B_CARD_WALK");
        return v && atoi(v) == 1 && !(cw && atoi(cw) == 1);
    }();
    return on;
}
static bool d4b_pq_init(ggml_backend_cuda_context * ctx) {
    auto & pq = g_d4b_pq;
    if (pq.init) {
        return !pq.failed;
    }
    pq.init = true;
    ggml_cuda_set_device(ctx->device);
#if defined(GGML_USE_HIP)
    bool ok = hipHostMalloc((void **) &pq.h, sizeof(d4b_pq_host), hipHostMallocCoherent) == hipSuccess;
    int rate = 0;   // kHz
    if (hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, ctx->device) != hipSuccess || rate <= 0) {
        rate = 100000;
    }
    pq.limit = (unsigned long long) rate * 1000ull;   // 1 s
    pq.rate_mhz = rate / 1000.0;
#else
    bool ok = cudaMallocHost((void **) &pq.h, sizeof(d4b_pq_host)) == cudaSuccess;
    pq.limit = 2000000000ull;
#endif
    ok = ok && cudaMalloc((void **) &pq.d_src, 64) == cudaSuccess;
    { const char * v = getenv("DAILY4B_PQ_SLEEP"); pq.nsleep = v ? atoi(v) : 0; }
    { const char * v = getenv("DAILY4B_PQ_MODE");  pq.mode   = v ? atoi(v) : 0; }
    if (pq.mode == 2) {
        pq.q2 = ctx->stream_raw();
    } else {
        const char * pv = getenv("DAILY4B_PQ_PRIO");
        int lo = 0, hi = 0;
#if defined(GGML_USE_HIP)
        if (pv && atoi(pv) == 1 && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess) {
            ok = ok && hipStreamCreateWithPriority(&pq.q2, hipStreamNonBlocking, lo) == hipSuccess;
#else
        if (pv && atoi(pv) == 1 && cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess) {
            ok = ok && cudaStreamCreateWithPriority(&pq.q2, cudaStreamNonBlocking, lo) == cudaSuccess;
#endif
        } else {
            ok = ok && cudaStreamCreateWithFlags(&pq.q2, cudaStreamNonBlocking) == cudaSuccess;
        }
    }
    ok = ok && cudaEventCreateWithFlags(&pq.ev_g, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        pq.failed = true;
        GGML_LOG_WARN("daily4b check_prequeue: setup failed - off\n");
        return false;
    }
    memset((void *) pq.h, 0, sizeof(d4b_pq_host));
    {   // load the new kernels now: a first launch waits for the queue (it held a waiting check: 1 s stall)
        pq.h->go_seq = 0xffffffffu;
        sb_segs z = {};
        d4b_pq_wait<<<1, 32, 0, pq.q2>>>(pq.h, 0xffffffffu, (const char *) pq.d_src, pq.d_src, pq.limit, 0);
        d4b_pq_unpack<<<dim3(1, 1), 256, 0, pq.q2>>>(pq.d_src, z);
        d4b_pq_flag_t<<<1, 32, 0, pq.q2>>>(&pq.h->pad1, 1, &pq.h->t_u);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(pq.q2) != cudaSuccess) {
            (void) cudaGetLastError();
            pq.failed = true;
            GGML_LOG_WARN("daily4b check_prequeue: kernel warm-up failed - off\n");
            return false;
        }
        memset((void *) pq.h, 0, sizeof(d4b_pq_host));
    }
    GGML_LOG_WARN("daily4b check_prequeue: on (mode %d: %s; sleep %d; the card's wait gives up after 1 s)\n", pq.mode,
                  pq.mode == 0 ? "second card queue" : pq.mode == 1 ? "second card queue, started behind the guess block" : "the shared queue", pq.nsleep);
    return true;
}
static bool d4b_pq_stage(size_t need) {   // only while no queued check reads them
    auto & pq = g_d4b_pq;
    if (pq.cap >= need) {
        return true;
    }
    if (pq.stR) {
        CUDA_CHECK(cudaFreeHost(pq.stR));
        CUDA_CHECK(cudaFreeHost(pq.stN));
    }
    pq.stR = pq.stN = pq.stR_dev = pq.stN_dev = nullptr;
    pq.cap = 0;
    const size_t cap = std::max(need, (size_t) 1 << 20);
#if defined(GGML_USE_HIP)
    bool ok = hipHostMalloc((void **) &pq.stR, cap, hipHostMallocCoherent) == hipSuccess && hipHostMalloc((void **) &pq.stN, cap, hipHostMallocCoherent) == hipSuccess;
#else
    bool ok = cudaMallocHost((void **) &pq.stR, cap) == cudaSuccess && cudaMallocHost((void **) &pq.stN, cap) == cudaSuccess;
#endif
    ok = ok && cudaHostGetDevicePointer((void **) &pq.stR_dev, pq.stR, 0) == cudaSuccess && cudaHostGetDevicePointer((void **) &pq.stN_dev, pq.stN, 0) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        pq.stR = pq.stN = pq.stR_dev = pq.stN_dev = nullptr;
        return false;
    }
    pq.cap = cap;
    return true;
}
struct d4b_pqt_out {   // the card's tree and the check's inputs that follow from it
    int32_t ok, n;
    int32_t tok[GGML_D4B_PQT_MAX_ROWS], parent[GGML_D4B_PQT_MAX_ROWS], dep[GGML_D4B_PQT_MAX_ROWS];
    int32_t pos[4 * GGML_D4B_PQT_MAX_ROWS];
    int32_t win[8 * GGML_D4B_PQT_MAX_ROWS];
    int32_t trav[3 * GGML_D4B_PQT_MAX_ROWS];
    uint16_t mask[GGML_D4B_PQT_MAX_ROWS * GGML_D4B_PQT_MAX_ROWS];   // [row][the row-th... j-th tree cell]
};
struct d4b_pqt_args {
    ggml_d4b_pq_tree p;
    int n_sect;                  // position values per row (M-RoPE: 4)
    d4b_pqt_out * dev;           // card copy (the patch reads it)
    d4b_pqt_out * host;          // pinned copy (the processor compares it)
    volatile uint32_t * dflag;   // card memory: the queued check waits for seq here
    uint32_t seq;
    d4b_pq_host * h;
    char * B;                    // pinned staging (card address) to write the tree's inputs into, then go (nullptr: not)
    unsigned int off_tok, off_pos, off_win, off_trav, off_mask;
    const float * sel;           // daily4b path_sel: [depth][parent rank][child rank] scores (nullptr: the plain log-probabilities)
};
// ---- daily4b path_sel (2026-10-21, DAILY4B_PATH_SEL=<sel_pair.bin>, daily4b\path_sel\export_sel.py): the tree's path selector. One
// score per (depth, parent rank at the depth before, child rank) from the helper's top 10s: a small network over list features + how
// often the 17a writes "parent child" (pool answers). The card's tree (d4b_pqt_tree) and the processor's tree_draft read the same numbers.
#define D4B_SEL_NF 32
#define D4B_SEL_H  64
struct d4b_sel_tables {
    const float * mu, * sd, * W1, * b1, * W2, * b2, * W3, * uni, * puni, * cnt;
    const unsigned long long * key;
    float b3, skip, none_w, rest, none_b[GGML_D4B_PQT_MAX_DEPTH];
    int D, V, sbits; unsigned long long S;
};
struct d4b_sel_args {
    int n_depth, id_last;
    const int32_t * cand_ids[GGML_D4B_PQT_MAX_DEPTH];
    const float   * cand_logits[GGML_D4B_PQT_MAX_DEPTH];
    int32_t cand_n[GGML_D4B_PQT_MAX_DEPTH];
    float * out;        // [depth][parent rank][child rank] (card memory)
    float * out_host;   // the same into pinned memory (card address; nullptr: not)
};
// depth d's top candidates as the tree sorts them (d4b_pqt_tree's arithmetic: log-softmax over them, best first, stable)
static __device__ void d4b_sel_sorted(const d4b_sel_args & a, const int d, float * v, int * ids, int * kk) {
    const int k = min(10, min(16, (int) a.cand_n[d]));
    *kk = k;
    if (k < 1) { return; }
    const float * lg = a.cand_logits[d]; const int32_t * id = a.cand_ids[d];
    float mx = lg[0];
    for (int j = 1; j < k; ++j) { mx = mx < lg[j] ? lg[j] : mx; }
    double se = 0.0;
    for (int j = 0; j < k; ++j) { se += exp((double) lg[j] - (double) mx); }
    const float lse = mx + (float) log(se);
    for (int j = 0; j < k; ++j) { v[j] = lg[j] - lse; ids[j] = id[j]; }
    for (int j = 1; j < k; ++j) {
        const float x = v[j]; const int y = ids[j]; int m = j - 1;
        while (m >= 0 && v[m] < x) { v[m + 1] = v[m]; ids[m + 1] = ids[m]; --m; }
        v[m + 1] = x; ids[m + 1] = y;
    }
}
static __device__ __forceinline__ float d4b_sel_cnt(const d4b_sel_tables & T, const int a, const int b) {   // "a then b" count (hash, linear probing)
    if (a < 0 || a >= T.V || b < 0 || b >= T.V) { return 0.0f; }
    const unsigned long long k = (unsigned long long) a * (unsigned long long) T.V + (unsigned long long) b + 1ull;
    unsigned long long i = (k * 0x9E3779B97F4A7C15ull) >> (64 - T.sbits);
    for (int n = 0; n < 4096; ++n) {
        const unsigned long long kk = T.key[i];
        if (kk == k) { return T.cnt[i]; }
        if (kk == 0ull) { return 0.0f; }
        i = (i + 1ull) & (T.S - 1ull);
    }
    return 0.0f;
}
static __global__ void __launch_bounds__(64) d4b_sel_kernel(const d4b_sel_args a, const d4b_sel_tables T) {
    const int d = blockIdx.x, p = blockIdx.y, tid = threadIdx.x, D = a.n_depth;
    if (d >= D || (d == 0 && p > 0)) { return; }
    __shared__ float s_v[3][16]; __shared__ int s_id[3][16]; __shared__ int s_k[3];
    __shared__ float F[10][D4B_SEL_NF + 1]; __shared__ float h1[10][D4B_SEL_H + 1]; __shared__ float h2[10][D4B_SEL_H + 1];
    __shared__ float sc[11]; __shared__ int s_a, s_ok;
    if (tid < 3) {
        const int dd = d - 1 + tid;
        if (dd >= 0 && dd < D) { int kk = 0; d4b_sel_sorted(a, dd, s_v[tid], s_id[tid], &kk); s_k[tid] = kk; } else { s_k[tid] = 0; }
    }
    __syncthreads();
    if (tid == 0) {
        s_ok = D <= 7 && d < T.D && s_k[1] == 10 && (d == 0 || p < s_k[0]);
        s_a  = d == 0 ? a.id_last : (p < s_k[0] ? s_id[0][p] : -1);
    }
    __syncthreads();
    float * out = a.out + ((size_t) d * 10 + p) * 10;
    if (!s_ok) {   // (not the trained shape: the plain log-probabilities)
        if (tid < s_k[1]) { out[tid] = s_v[1][tid]; if (a.out_host) { a.out_host[((size_t) d * 10 + p) * 10 + tid] = s_v[1][tid]; } }
        return;
    }
    const int A = s_a;
    if (tid < 10) {
        const int c = tid, b = s_id[1][c];
        float f[D4B_SEL_NF];
        for (int i = 0; i < D4B_SEL_NF; ++i) { f[i] = 0.0f; }
        f[0] = s_v[1][c]; f[1 + c] = 1.0f;
        const float c1 = d4b_sel_cnt(T, A, b);
        const float ca = (A >= 0 && A < T.V) ? T.uni[A] : 0.0f;
        const float pb = (b >= 0 && b < T.V) ? T.puni[b] : 1e-9f;
        const float pm = (c1 + 10.0f * pb) / (ca + 10.0f);
        f[11] = fminf(fmaxf(logf(pm / pb), -8.0f), 8.0f); f[12] = c1 == 0.0f ? 1.0f : 0.0f; f[13] = log1pf(ca);
        f[16] = -20.0f; f[18] = -20.0f; f[21] = -20.0f;
        if (d + 1 < D) { for (int j = 0; j < s_k[2]; ++j) { if (s_id[2][j] == b) { f[16] = s_v[2][j]; f[17] = 1.0f; } } }
        if (d >= 1)    { for (int j = 0; j < s_k[0]; ++j) { if (s_id[0][j] == b) { f[18] = s_v[0][j]; f[19] = 1.0f; } } }
        f[20] = b == A ? 1.0f : 0.0f;
        for (int j = 0; j < s_k[1]; ++j) { if (s_id[1][j] == A) { f[21] = s_v[1][j]; f[22] = 1.0f; } }
        f[25 + d] = 1.0f;
        for (int i = 0; i < D4B_SEL_NF; ++i) { F[c][i] = (f[i] - T.mu[i]) / T.sd[i]; }
    }
    __syncthreads();
    {
        const float * w = T.W1 + (size_t) tid * D4B_SEL_NF;
        for (int c = 0; c < 10; ++c) {
            float x = T.b1[tid];
            for (int i = 0; i < D4B_SEL_NF; ++i) { x += w[i] * F[c][i]; }
            h1[c][tid] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
        }
    }
    __syncthreads();
    {
        const float * w = T.W2 + (size_t) tid * D4B_SEL_H;
        for (int c = 0; c < 10; ++c) {
            float x = T.b2[tid];
            for (int i = 0; i < D4B_SEL_H; ++i) { x += w[i] * h1[c][i]; }
            h2[c][tid] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
        }
    }
    __syncthreads();
    if (tid < 10) {
        float x = T.b3;
        for (int i = 0; i < D4B_SEL_H; ++i) { x += T.W3[i] * h2[tid][i]; }
        sc[tid] = T.skip * s_v[1][tid] + x;
    } else if (tid == 10) {
        sc[10] = T.none_w * T.rest + T.none_b[d];
    }
    __syncthreads();
    if (tid < 10) {
        float m = sc[0];
        for (int i = 1; i < 11; ++i) { m = fmaxf(m, sc[i]); }
        float se = 0.0f;
        for (int i = 0; i < 11; ++i) { se += expf(sc[i] - m); }
        const float v = sc[tid] - (m + logf(se));
        out[tid] = v;
        if (a.out_host) { a.out_host[((size_t) d * 10 + p) * 10 + tid] = v; }
    }
    if (a.out_host) { __threadfence_system(); }
}
struct d4b_sel_state {
    bool tried = false, ok = false;
    d4b_sel_tables T = {};
    float * out_tree = nullptr, * out_run = nullptr;
    float * host_tree = nullptr, * host_tree_dev = nullptr, * host_run = nullptr, * host_run_dev = nullptr;   // pinned (coherent)
    unsigned long long n_tree = 0, n_run = 0;
};
static d4b_sel_state g_d4b_sel;
static bool d4b_sel_ready() {   // loads DAILY4B_PATH_SEL once (device 0)
    auto & g = g_d4b_sel;
    if (g.tried) { return g.ok; }
    g.tried = true;
    const char * path = getenv("DAILY4B_PATH_SEL");
    if (path == nullptr || *path == 0) { return false; }
    FILE * f = fopen(path, "rb");
    if (f == nullptr) { GGML_LOG_WARN("daily4b path_sel: cannot open %s - off\n", path); return false; }
    char magic[4] = {}; int32_t hd[5] = {};
    bool ok = fread(magic, 1, 4, f) == 4 && fread(hd, sizeof(int32_t), 5, f) == 5 && memcmp(magic, "PSL1", 4) == 0 &&
              hd[0] == D4B_SEL_NF && hd[1] == D4B_SEL_H && hd[2] >= 1 && hd[2] <= GGML_D4B_PQT_MAX_DEPTH && hd[3] > 0 && hd[4] > 0 && (hd[4] & (hd[4] - 1)) == 0;
    const int NF = hd[0], H = hd[1], D = hd[2], V = hd[3]; const size_t S = (size_t) (ok ? hd[4] : 0);
    const size_t n_small = (size_t) NF * 2 + (size_t) H * NF + H + (size_t) H * H + H + H + 1 + 1 + 1 + D + 1;
    std::vector<float> small(ok ? n_small : 0), big(ok ? (size_t) V * 2 + S : 0);
    std::vector<unsigned long long> key(S);
    ok = ok && fread(small.data(), sizeof(float), n_small, f) == n_small && fread(big.data(), sizeof(float), (size_t) V * 2, f) == (size_t) V * 2 &&
         fread(key.data(), sizeof(unsigned long long), S, f) == S && fread(big.data() + (size_t) V * 2, sizeof(float), S, f) == S;
    fclose(f);
    if (!ok) { GGML_LOG_WARN("daily4b path_sel: %s is not a selector file - off\n", path); return false; }
    ggml_cuda_set_device(0);
    float * dsm = nullptr, * dbig = nullptr; unsigned long long * dkey = nullptr;
    ok = cudaMalloc((void **) &dsm, n_small * sizeof(float)) == cudaSuccess && cudaMalloc((void **) &dbig, big.size() * sizeof(float)) == cudaSuccess &&
         cudaMalloc((void **) &dkey, S * sizeof(unsigned long long)) == cudaSuccess &&
         cudaMalloc((void **) &g.out_tree, GGML_D4B_PQT_MAX_DEPTH * 100 * sizeof(float)) == cudaSuccess &&
         cudaMalloc((void **) &g.out_run, GGML_D4B_PQT_MAX_DEPTH * 100 * sizeof(float)) == cudaSuccess &&
         hipHostMalloc((void **) &g.host_tree, GGML_D4B_PQT_MAX_DEPTH * 100 * sizeof(float), hipHostMallocCoherent) == hipSuccess &&
         hipHostMalloc((void **) &g.host_run, GGML_D4B_PQT_MAX_DEPTH * 100 * sizeof(float), hipHostMallocCoherent) == hipSuccess &&
         cudaHostGetDevicePointer((void **) &g.host_tree_dev, g.host_tree, 0) == cudaSuccess && cudaHostGetDevicePointer((void **) &g.host_run_dev, g.host_run, 0) == cudaSuccess &&
         cudaMemcpy(dsm, small.data(), n_small * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dbig, big.data(), big.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dkey, key.data(), S * sizeof(unsigned long long), cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) { (void) cudaGetLastError(); GGML_LOG_WARN("daily4b path_sel: card memory failed - off\n"); return false; }
    auto & T = g.T; size_t o = 0;
    T.mu = dsm + o; o += NF; T.sd = dsm + o; o += NF; T.W1 = dsm + o; o += (size_t) H * NF; T.b1 = dsm + o; o += H;
    T.W2 = dsm + o; o += (size_t) H * H; T.b2 = dsm + o; o += H; T.W3 = dsm + o; o += H;
    T.b3 = small[o]; o += 1; T.skip = small[o]; o += 1; T.none_w = small[o]; o += 1;
    for (int d = 0; d < D; ++d) { T.none_b[d] = small[o + d]; }
    o += D; T.rest = small[o]; o += 1;
    T.uni = dbig; T.puni = dbig + V; T.cnt = dbig + (size_t) V * 2; T.key = dkey;
    T.D = D; T.V = V; T.S = S; T.sbits = 0;
    while ((1ull << T.sbits) < S) { T.sbits++; }
    g.ok = true;
    GGML_LOG_WARN("daily4b path_sel: on (%s: %d depths, %zu pair slots, %.1f MiB card memory)\n", path, D, S,
                  (n_small * 4.0 + big.size() * 4.0 + S * 8.0) / 1048576.0);
    return true;
}
static void d4b_sel_fill(d4b_sel_args & sa, int n_depth, int id_last, const int32_t * const * ids, const float * const * logits, const int32_t * ns) {
    sa.n_depth = n_depth; sa.id_last = id_last;
    for (int d = 0; d < n_depth; ++d) { sa.cand_ids[d] = ids[d]; sa.cand_logits[d] = logits[d]; sa.cand_n[d] = ns[d]; }
}
static const float * d4b_sel_launch_tree(const ggml_d4b_pq_tree * p, cudaStream_t st) {   // before the card's tree, same queue
    if (p == nullptr || p->n_depth < 1 || p->n_depth > GGML_D4B_PQT_MAX_DEPTH || !d4b_sel_ready()) { return nullptr; }
    auto & g = g_d4b_sel;
    d4b_sel_args sa = {};
    d4b_sel_fill(sa, p->n_depth, p->id_last, p->cand_ids, p->cand_logits, p->cand_n);
    sa.out = g.out_tree; sa.out_host = g.host_tree_dev;   // the processor's tree_draft reads the pinned copy (llama_d4b_sel_inc)
    d4b_sel_kernel<<<dim3(p->n_depth, 10), 64, 0, st>>>(sa, g.T);
    g.n_tree++;
    return g.out_tree;
}
// the processor's tree when the card's tree came first (check_prequeue tree mode): its scores, already in pinned memory (the caller has
// waited for the helper's work, which the card's tree and its scores come after)
static bool ggml_backend_cuda_d4b_sel_host(int n_depth, float * out) {
    auto & g = g_d4b_sel;
    if (!g.ok || g.n_tree == 0 || n_depth < 1 || n_depth > GGML_D4B_PQT_MAX_DEPTH || out == nullptr) { return false; }
    memcpy(out, g.host_tree, (size_t) n_depth * 100 * sizeof(float));
    return true;
}
// otherwise: on the helper's own queue (never a new queue: on Windows it can sit behind a queued check's wait), then wait for that queue
static bool ggml_backend_cuda_d4b_sel_run(ggml_backend_t backend, int n_depth, int id_last, const int32_t * const * ids, const float * const * logits, const int32_t * ns, float * out) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || n_depth < 1 || n_depth > GGML_D4B_PQT_MAX_DEPTH || out == nullptr || !d4b_sel_ready()) { return false; }
    auto & g = g_d4b_sel;
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    d4b_pq_q1(ctx, D4B_PQ_A_PROC);   // daily4b check_prequeue: work on the shared queue
    d4b_sel_args sa = {};
    d4b_sel_fill(sa, n_depth, id_last, ids, logits, ns);
    sa.out = g.out_run; sa.out_host = g.host_run_dev;
    d4b_sel_kernel<<<dim3(n_depth, 10), 64, 0, ctx->stream()>>>(sa, g.T);
    CUDA_CHECK(cudaGetLastError());
    ggml_backend_cuda_synchronize(backend);
    memcpy(out, g.host_run, (size_t) n_depth * 100 * sizeof(float));
    if (g.n_run++ == 0) { GGML_LOG_WARN("daily4b path_sel: first processor-only tree scored on the card\n"); }
    return true;
}
// tree_draft (common/speculative.cpp) + llama_tree_build (src/llama-tree.cpp) for one tree: thread d < n_depth does depth d's
// log-softmax and best-first order, thread 0 the rest. Same arithmetic and tie order as the processor (MSVC priority_queue).
static __global__ void d4b_pqt_tree(const d4b_pqt_args a) {
    __shared__ int   s_cid[GGML_D4B_PQT_MAX_DEPTH][16];
    __shared__ float s_cv[GGML_D4B_PQT_MAX_DEPTH][16];
    __shared__ int   s_ck[GGML_D4B_PQT_MAX_DEPTH];
    __shared__ int   s_tok[GGML_D4B_PQT_MAX_ROWS], s_par[GGML_D4B_PQT_MAX_ROWS], s_dep[GGML_D4B_PQT_MAX_ROWS], s_ord[GGML_D4B_PQT_MAX_ROWS], s_nch[GGML_D4B_PQT_MAX_ROWS];
    __shared__ int   s_ok;
    struct E { float s; int par, d, r, pp; };   // daily4b path_sel: pp = the parent's rank (its child order)
    __shared__ E     h[2 * GGML_D4B_PQT_MAX_ROWS + 4];
    __shared__ int   r_tok[GGML_D4B_PQT_MAX_ROWS], r_par[GGML_D4B_PQT_MAX_ROWS], r_dep[GGML_D4B_PQT_MAX_ROWS];
    const int D = a.p.n_depth, R = a.p.n_rows, N = R - 1, K = 10;
#if defined(GGML_USE_HIP)
    if (threadIdx.x == 0) { a.h->t_tr = wall_clock64(); }
#endif
    __shared__ float  s_mx[GGML_D4B_PQT_MAX_DEPTH];
    __shared__ double s_ex[GGML_D4B_PQT_MAX_DEPTH][16];
    if ((int) threadIdx.x < D) {   // tree_draft, per depth: the max of its top candidates
        const int d = threadIdx.x;
        const int k = min(K, min(16, (int) a.p.cand_n[d]));
        s_ck[d] = k;
        if (k >= 1) {
            const float * lg = a.p.cand_logits[d];
            float mx = lg[0];
            for (int j = 1; j < k; ++j) { mx = mx < lg[j] ? lg[j] : mx; }
            s_mx[d] = mx;
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < D * K; t += blockDim.x) {   // every exponential at once
        const int d = t / K, j = t % K;
        if (j < s_ck[d]) { s_ex[d][j] = exp((double) a.p.cand_logits[d][j] - (double) s_mx[d]); }
    }
    __syncthreads();
    if ((int) threadIdx.x < D) {   // the log-softmax (the sum in the processor's order), best first (stable)
        const int d = threadIdx.x;
        const int k = s_ck[d];
        if (k >= 1) {
            const float * lg = a.p.cand_logits[d];
            const int32_t * id = a.p.cand_ids[d];
            const float mx = s_mx[d];
            double se = 0.0;
            for (int j = 0; j < k; ++j) { se += s_ex[d][j]; }
            const float lse = mx + (float) log(se);
            float v[16]; int ids[16];
            for (int j = 0; j < k; ++j) { v[j] = lg[j] - lse; ids[j] = id[j]; }
            for (int j = 1; j < k; ++j) {
                const float x = v[j]; const int y = ids[j]; int m = j - 1;
                while (m >= 0 && v[m] < x) { v[m + 1] = v[m]; ids[m + 1] = ids[m]; --m; }
                v[m + 1] = x; ids[m + 1] = y;
            }
            for (int j = 0; j < k; ++j) { s_cv[d][j] = v[j]; s_cid[d][j] = ids[j]; }
        }
    }
    __syncthreads();
    __shared__ unsigned char s_so[GGML_D4B_PQT_MAX_DEPTH][10][10];   // daily4b path_sel: per (depth, parent rank) the children best first
    if (a.sel != nullptr) {
        for (int t = threadIdx.x; t < D * 10; t += blockDim.x) {
            const int d = t / 10, pr = t % 10, k = min(10, s_ck[d]);
            const float * v = a.sel + ((size_t) d * 10 + pr) * 10;
            unsigned char o[10];
            for (int j = 0; j < k; ++j) { o[j] = (unsigned char) j; }
            for (int j = 1; j < k; ++j) { const unsigned char x = o[j]; int m = j - 1; while (m >= 0 && v[o[m]] < v[x]) { o[m + 1] = o[m]; --m; } o[m + 1] = x; }
            for (int j = 0; j < k; ++j) { s_so[d][pr][j] = o[j]; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {   // the best-first heap (MSVC priority_queue order), rows by depth, parents, depths, the walk order
        int ok = D >= 1 && N >= 1 && D <= GGML_D4B_PQT_MAX_DEPTH && R <= GGML_D4B_PQT_MAX_ROWS;
        for (int d = 0; d < D && ok; ++d) { ok = s_ck[d] >= 1; }
        for (int i = 0; i < R && ok; ++i) { ok = a.p.cells[i] >= 0 && a.p.cells[i] < a.p.n_kv; }   // never write the mask outside itself
        int nt = 1;
        if (ok) {
            int hn = 0;
            auto push = [&](const E & e) {
                h[hn] = e; int hole = hn; hn++;
                const E val = h[hole];
                for (int idx = (hole - 1) >> 1; 0 < hole && h[idx].s < val.s; idx = (hole - 1) >> 1) { h[hole] = h[idx]; hole = idx; }
                h[hole] = val;
            };
            auto pop = [&]() -> E {
                const E top = h[0];
                const int last = hn - 1;
                if (last >= 1) {
                    const E val = h[last];
                    h[last] = h[0];
                    int hole = 0, idx = 0;
                    const int max_nl = (last - 1) >> 1;
                    while (idx < max_nl) {
                        idx = 2 * idx + 2;
                        if (h[idx].s < h[idx - 1].s) { --idx; }
                        h[hole] = h[idx]; hole = idx;
                    }
                    if (idx == max_nl && last % 2 == 0) { h[hole] = h[last - 1]; hole = last - 1; }
                    for (int i2 = (hole - 1) >> 1; 0 < hole && h[i2].s < val.s; i2 = (hole - 1) >> 1) { h[hole] = h[i2]; hole = i2; }
                    h[hole] = val;
                }
                hn--;
                return top;
            };
            r_tok[0] = 0; r_par[0] = -1; r_dep[0] = 0;
            if (a.sel != nullptr) {   // daily4b path_sel: each parent its own child order and scores (tree_draft does the same)
                auto inc = [&](int d, int pr, int c) -> float { return a.sel[((size_t) d * 10 + pr) * 10 + c]; };
                push({ inc(0, 0, s_so[0][0][0]), 0, 1, 0, 0 });
                while (hn > 0 && nt - 1 < N && hn < 2 * GGML_D4B_PQT_MAX_ROWS + 2) {
                    const E e = pop();
                    const int idx = nt;
                    const int cr = s_so[e.d - 1][e.pp][e.r];
                    r_tok[nt] = s_cid[e.d - 1][cr]; r_par[nt] = e.par; r_dep[nt] = e.d; nt++;
                    if (e.d < D) { push({ e.s + inc(e.d, cr, s_so[e.d][cr][0]), idx, e.d + 1, 0, cr }); }
                    if (e.r + 1 < s_ck[e.d - 1]) { push({ e.s - inc(e.d - 1, e.pp, cr) + inc(e.d - 1, e.pp, s_so[e.d - 1][e.pp][e.r + 1]), e.par, e.d, e.r + 1, e.pp }); }
                }
            } else {
            push({ s_cv[0][0], 0, 1, 0 });
            while (hn > 0 && nt - 1 < N && hn < 2 * GGML_D4B_PQT_MAX_ROWS + 2) {
                const E e = pop();
                const int idx = nt;
                r_tok[nt] = s_cid[e.d - 1][e.r]; r_par[nt] = e.par; r_dep[nt] = e.d; nt++;
                if (e.d < D) { push({ e.s + s_cv[e.d][0], idx, e.d + 1, 0 }); }
                if (e.r + 1 < s_ck[e.d - 1]) { push({ e.s - s_cv[e.d - 1][e.r] + s_cv[e.d - 1][e.r + 1], e.par, e.d, e.r + 1 }); }
            }
            }
            ok = nt == R;
        }
        if (ok) {
            int order[GGML_D4B_PQT_MAX_ROWS], newi[GGML_D4B_PQT_MAX_ROWS];
            for (int i = 0; i < nt; ++i) { order[i] = i; }
            for (int j = 2; j < nt; ++j) {
                const int x = order[j]; int m = j - 1;
                while (m >= 1 && r_dep[order[m]] > r_dep[x]) { order[m + 1] = order[m]; --m; }
                order[m + 1] = x;
            }
            for (int i = 0; i < nt; ++i) { newi[order[i]] = i; }
            s_par[0] = -1; s_tok[0] = a.p.id_last; s_dep[0] = 0;
            for (int i = 1; i < nt; ++i) { s_tok[i] = r_tok[order[i]]; s_par[i] = newi[r_par[order[i]]]; }
            for (int i = 1; i < nt && ok; ++i) {
                ok = s_par[i] >= 0 && s_par[i] < i;
                if (ok) { s_dep[i] = s_dep[s_par[i]] + 1; ok = s_dep[i] >= s_dep[i - 1]; }
            }
        }
        if (ok) {   // llama_tree_build's depth-first walk (children in row order)
            for (int i = 0; i < R; ++i) { s_nch[i] = 0; }
            for (int i = 1; i < R; ++i) { s_nch[s_par[i]]++; }
            int stk[GGML_D4B_PQT_MAX_ROWS + 1], sp = 0, no = 0;
            stk[sp++] = 0;
            while (sp > 0 && no < R) {
                const int u = stk[--sp];
                s_ord[no++] = u;
                for (int c = R - 1; c >= 1; --c) { if (s_par[c] == u && sp <= GGML_D4B_PQT_MAX_ROWS) { stk[sp++] = c; } }
            }
            ok = no == R;
        }
        s_ok = ok;
    }
    __syncthreads();
    const int ok = s_ok, n = R, dc = a.p.d_conv, tid = threadIdx.x, bd = blockDim.x;
    // per element (the same values llama_tree_build / the server / llama_tree_patch_mask give)
    auto trav_v = [&](int j) -> int32_t {
        if (j < n) { return s_ord[j]; }
        if (j < 2 * n) { const int jj = j - n, u = s_ord[jj]; return (jj > 0 && s_par[u] != s_ord[jj - 1]) ? s_dep[s_par[u]] : -1; }
        const int u = s_ord[j - 2 * n]; return s_nch[u] >= 2 ? s_dep[u] : -1;
    };
    auto win_v = [&](int e) -> int32_t {
        const int i = e / dc, k = dc - 1 - e % dc, na = s_dep[i] + 1;
        if (k >= na) { return (dc - 1) - (k - na + 1); }
        int jn = i;
        for (int q = 0; q < k; ++q) { jn = s_par[jn]; }
        return (dc - 1) + jn;
    };
    auto anc_v = [&](int i, int j) -> uint16_t {   // j an ancestor of i (or i)
        if (s_dep[j] > s_dep[i]) { return (uint16_t) 0xFC00; }
        int jn = i;
        for (int q = s_dep[i]; q > s_dep[j]; --q) { jn = s_par[jn]; }
        return jn == j ? (uint16_t) 0x0000 : (uint16_t) 0xFC00;
    };
    if (a.B != nullptr) {   // mode 1: straight into the staging, all threads
        if (ok) {
            int32_t * tk = (int32_t *) (a.B + a.off_tok); int32_t * ps = (int32_t *) (a.B + a.off_pos);
            int32_t * wn = (int32_t *) (a.B + a.off_win); int32_t * tv = (int32_t *) (a.B + a.off_trav); uint16_t * mk = (uint16_t *) (a.B + a.off_mask);
            for (int i = tid; i < n; i += bd) { tk[i] = s_tok[i]; }
            for (int e = tid; e < a.n_sect * n; e += bd) { const int sct = e / n, i = e % n; ps[e] = (a.n_sect == 1 || sct < 3) ? a.p.pos0 + s_dep[i] : 0; }
            for (int j = tid; j < 3 * n; j += bd) { tv[j] = trav_v(j); }
            for (int e = tid; e < n * dc; e += bd) { wn[e] = win_v(e); }
            for (int e = tid; e < n * n; e += bd) { const int i = e / n, j = e % n; mk[(size_t) i * a.p.n_kv + a.p.cells[j]] = anc_v(i, j); }
        }
    } else {                // tests / dry modes: the card and pinned copies
        for (int o = 0; o < 2; ++o) {
            d4b_pqt_out * out = o == 0 ? a.dev : a.host;
            for (int i = tid; i < n; i += bd) { out->tok[i] = ok ? s_tok[i] : 0; out->parent[i] = ok ? s_par[i] : 0; out->dep[i] = ok ? s_dep[i] : 0; }
            for (int e = tid; e < a.n_sect * n; e += bd) { const int sct = e / n, i = e % n; out->pos[e] = ok && (a.n_sect == 1 || sct < 3) ? a.p.pos0 + s_dep[i] : (ok ? 0 : a.p.pos0); }
            if (ok) {
                for (int j = tid; j < 3 * n; j += bd) { out->trav[j] = trav_v(j); }
                for (int e = tid; e < n * dc; e += bd) { out->win[e] = win_v(e); }
                for (int e = tid; e < n * n; e += bd) { const int i = e / n, j = e % n; out->mask[i * GGML_D4B_PQT_MAX_ROWS + j] = anc_v(i, j); }
            }
            if (tid == 0) { out->n = n; }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        a.dev->ok = ok; a.host->ok = ok;
        __threadfence_system();
        if (a.B != nullptr) {   // release the queued check (no tree: the staging as the processor left it - harmless, redone)
            a.h->go_src = (uint64_t) (uintptr_t) a.B;
            __threadfence_system();
            a.h->go_seq = a.seq;
        }
        __threadfence_system();
        *a.dflag = a.seq;
        __threadfence_system();
    }
}
// the queued check's wait in tree mode: for the tree's number in card memory; then the unpack reads the card copy (time-out: skip)
static __global__ void d4b_pqt_spin(const volatile uint32_t * dflag, uint32_t seq, unsigned long long limit, uint32_t * skip, d4b_pq_host * h,
                                    const char ** psrc, const char * base) {
    if (threadIdx.x != 0) {
        return;
    }
#if defined(GGML_USE_HIP)
    const unsigned long long t0 = wall_clock64();
    h->t_w = t0;
#else
    const unsigned long long t0 = (unsigned long long) clock64();
#endif
    bool ok = true;
    while (*dflag != seq) {
#if defined(GGML_USE_HIP)
        __builtin_amdgcn_s_sleep(2);
        if (wall_clock64() - t0 > limit) {
#else
        if ((unsigned long long) clock64() - t0 > limit) {
#endif
            ok = false;
            break;
        }
    }
    __threadfence();
#if defined(GGML_USE_HIP)
    h->t_go = wall_clock64();
#endif
    *skip = ok ? 0u : 1u;
    *psrc = base;
    if (!ok) {
        h->err = seq;
    }
    __threadfence_system();
}
struct d4b_pqt_patch_args {
    const d4b_pqt_out * src;
    const uint32_t * skip;
    int32_t * tok; int32_t * pos; int32_t * win; int32_t * trav; uint16_t * mask;
    int n_rows, n_pos_vals, n_win, n_trav, n_kv;
    int64_t cells[GGML_D4B_PQT_MAX_ROWS];
};
static __global__ void d4b_pqt_patch(const d4b_pqt_patch_args a) {   // the tree's inputs over the processor's copy
    if (*a.skip != 0 || a.src->ok != 1) {
        return;   // no tree: the last check's tree stays (harmless; the processor redoes the check)
    }
    const d4b_pqt_out & o = *a.src;
    for (int i = threadIdx.x; i < a.n_rows; i += blockDim.x) { a.tok[i] = o.tok[i]; }
    for (int i = threadIdx.x; i < a.n_pos_vals; i += blockDim.x) { a.pos[i] = o.pos[i]; }
    for (int i = threadIdx.x; i < a.n_win; i += blockDim.x) { a.win[i] = o.win[i]; }
    for (int i = threadIdx.x; i < a.n_trav; i += blockDim.x) { a.trav[i] = o.trav[i]; }
    for (int e = threadIdx.x; e < a.n_rows * a.n_rows; e += blockDim.x) {
        const int i = e / a.n_rows, j = e % a.n_rows;
        a.mask[(size_t) i * a.n_kv + a.cells[j]] = o.mask[i * GGML_D4B_PQT_MAX_ROWS + j];
    }
}
static bool d4b_pqt_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_PQ_TREE"); return v && (atoi(v) == 1 || atoi(v) == 2 || atoi(v) == 3); }();
    return on;
}
static bool d4b_pqt_only() {
    static const bool on = [] { const char * v = getenv("DAILY4B_PQ_TREE"); return v && atoi(v) == 3; }();
    return on;
}
static bool d4b_pqt_dry() {
    static const bool on = [] { const char * v = getenv("DAILY4B_PQ_TREE"); return v && atoi(v) == 2; }();
    return on;
}
static void d4b_sfu_stats();
static void d4b_pq_stats() {
    d4b_sfu_stats();   // daily4b sample_fuse
    auto & pq = g_d4b_pq;
    std::string ab;
    for (int i = 0; i < 9; ++i) {
        if (pq.n_abort[i]) {
            ab += " " + std::string(d4b_pq_why[i]) + " " + std::to_string(pq.n_abort[i]);
        }
    }
    {
        static const char * nb[16] = { "outputs one by one", "copy", "graph", "card copy", "event", "card step", "inputs one by one", "-", "-", "inputs", "outputs", "no graph replay", "two graphs", "a free", "-", "-" };
        std::string rb;
        for (int i = 0; i < 16; ++i) {
            if (pq.n_rec_bad[i]) {
                rb += " " + std::string(nb[i]) + " " + std::to_string(pq.n_rec_bad[i]);
            }
        }
        if (!rb.empty()) {
            GGML_LOG_WARN("daily4b check_prequeue: checks not recorded:%s\n", rb.c_str());
        }
    }
    if (pq.n_tree_ok || pq.n_tree_bad[0] || pq.n_tree_bad[1] || pq.n_tree_bad[2] || pq.n_tree_bad[3] || pq.n_tree_bad[4] || pq.n_tree_bad[5] ||
        pq.n_tree_bad[6] || pq.n_tree_bad[7]) {
        GGML_LOG_WARN("daily4b check_prequeue tree: card tree = processor's %llu; differed: tokens %llu, positions %llu, mask %llu, tables %llu, "
                      "cache rows %llu, draws %llu, other inputs %llu, layout/time-out/other work %llu\n", pq.n_tree_ok, pq.n_tree_bad[0],
                      pq.n_tree_bad[1], pq.n_tree_bad[2], pq.n_tree_bad[3], pq.n_tree_bad[4], pq.n_tree_bad[5], pq.n_tree_bad[6], pq.n_tree_bad[7]);
    }
    GGML_LOG_WARN("daily4b check_prequeue: queued %llu, released %llu (after other work %llu), released harmless:%s%s, time-outs %llu, "
                  "not queued (no record) %llu, records dropped %llu, graphs warmed %llu\n", pq.n_queued, pq.n_used, pq.n_slow_go, ab.empty() ? " 0" : "", ab.c_str(),
                  pq.n_timeout, pq.n_no_rec, pq.n_inval, pq.n_warm);
    if (pq.s_n > 0) {
        const double k = 1.0 / pq.s_n;
        GGML_LOG_WARN("daily4b check_prequeue timing (mean us over %.0f released checks): processor queueing %.1f | card: wait started %.1f before the "
                      "guess end, guess end -> go seen %.1f, unpack %.1f, check + outputs %.1f | processor: guess end seen -> go %.1f, go -> check end seen %.1f\n",
                      pq.s_n, pq.s_launch * k, pq.s_wlead * k, pq.s_golat * k, pq.s_unp * k, pq.s_chk * k, pq.s_cpu_tree * k, pq.s_cpu_c * k);
        GGML_LOG_WARN("daily4b check_prequeue timing: longest queueing %.0f us\n", pq.launch_max);
        pq.launch_max = 0;
        GGML_LOG_WARN("daily4b check_prequeue timing: processor between the guess end and go: -> check decode begins %.1f, -> its inputs taken %.1f, -> go %.1f\n",
                      pq.s_cpu_a * k, pq.s_cpu_b * k, pq.s_cpu_c2 * k);
        pq.s_cpu_a = pq.s_cpu_b = pq.s_cpu_c2 = 0;
        if (pq.s_tree_n > 0) {
            GGML_LOG_WARN("daily4b check_prequeue tree timing: tree kernel start -> check released %.1f us (card, mean over %.0f)\n", pq.s_tree / pq.s_tree_n, pq.s_tree_n);
            pq.s_tree = pq.s_tree_n = 0;
        }
        pq.s_n = pq.s_launch = pq.s_wlead = pq.s_golat = pq.s_unp = pq.s_chk = pq.s_cpu_tree = pq.s_cpu_c = 0;
    }
    if (pq.s_n2 > 0) {
        const double k = 1.0 / pq.s_n2;
        GGML_LOG_WARN("daily4b check_prequeue timing (mean us over %.0f back-to-back checks): last check end -> guess end %.1f (card), -> wait start %.1f (card), "
                      "-> queueing starts %.1f (processor)\n", pq.s_n2, pq.s_after * k, pq.s_cw * k, pq.s_cpu_after * k);
        pq.s_n2 = pq.s_after = pq.s_cw = pq.s_cpu_after = 0;
    }
}
static void d4b_pq_spin(const volatile uint32_t * f, uint32_t want, const char * what) {
    const int64_t t0 = ggml_time_us();
    uint32_t n = 0;
    while (*f != want) {
        _mm_pause();
        if ((++n & 1023) == 0 && ggml_time_us() - t0 > 5000000) {
            GGML_ABORT("daily4b check_prequeue: %s never came (5 s)", what);
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}
static void d4b_pq_clean() {   // the shared queue was seen empty and nothing was queued after: every context's work there is done
    auto & pq = g_d4b_pq;
    if (pq.ctx_unit) {
        ggml_backend_cuda_context * last = ggml_cuda_sq().last[pq.ctx_unit->device];
        if (last) {
            last->sq_dirty = false;
        }
        pq.ctx_unit->sq_dirty = false;
    }
    if (pq.ctx_prev) {
        pq.ctx_prev->sq_dirty = false;
    }
    g_d4b_unsynced = nullptr;
    g_d4b_qepoch++;
}
static void d4b_pq_wait_g() {   // queued, not released: the shared queue up to the guess block's end (or all of it)
    auto & pq = g_d4b_pq;
    if (pq.q1_after_g) {   // work was queued there after the check was: wait for all of it
        cudaStream_t q1 = pq.ctx_unit->stream_raw();
        if (!(d4b_flag_sync_on() && d4b_flag_sync(q1))) {
            CUDA_CHECK(cudaStreamSynchronize(q1));
        }
        pq.q1_after_g = false;
        pq.g_seen = true;
        d4b_pq_clean();
        return;
    }
    if (!pq.g_seen) {
        d4b_pq_spin(&pq.h->flag_g, pq.seq, "the guess block's end");
        pq.c_g = ggml_time_us();
        pq.g_seen = true;
        d4b_pq_clean();
    }
}
static void d4b_pq_finish() {   // released -> nothing queued: the check's end
    auto & pq = g_d4b_pq;
    if (pq.phase != 2) {
        return;
    }
    d4b_pq_spin(&pq.h->flag_c, pq.seq, "the queued check's end");
    if (pq.h->err == pq.seq) {
        GGML_ABORT("daily4b check_prequeue: the card's wait timed out after the go-number was written");
    }
    if (pq.out_absorbed && pq.qout_cnt > 0) {   // daily4b pq_out_stage: into llama's rows now (its decode for this check marked them empty before)
        for (int i = 0; i < pq.qout_cnt; ++i) {
            memcpy(pq.qout_host[i], pq.stO + pq.qout_off[i], pq.qout_n[i]);
        }
        if (pq.n_out_staged++ == 0) {
            GGML_LOG_WARN("daily4b pq_out_stage: on (a queued check's %d outputs go through the staging buffer)\n", pq.qout_cnt);
        }
    }
    {   // timing
        const int64_t now = ggml_time_us();
        const double m = pq.rate_mhz;
        pq.s_n += 1;
        pq.s_wlead += ((double) pq.h->t_g - (double) pq.h->t_w) / m;
        pq.s_golat += ((double) pq.h->t_go - (double) pq.h->t_g) / m;
        pq.s_unp += ((double) pq.h->t_u - (double) pq.h->t_go) / m;
        pq.s_chk += ((double) pq.h->t_c - (double) pq.h->t_u) / m;
        pq.s_cpu_tree += (double) (pq.c_go - pq.c_g);
        pq.s_cpu_a += (double) (pq.c_begin - pq.c_g);
        pq.s_cpu_b += (double) (pq.c_in - pq.c_begin);
        pq.s_cpu_c2 += (double) (pq.c_go - pq.c_in);
        pq.s_cpu_c += (double) (now - pq.c_go);
        if (pq.tree_mode) {
            pq.s_tree += ((double) pq.h->t_go - (double) pq.h->t_tr) / m;
            pq.s_tree_n += 1;
        }
        if (pq.t_c_prev != 0 && pq.h->t_g > pq.t_c_prev && (double) (pq.h->t_g - pq.t_c_prev) / m < 20000.0) {
            pq.s_n2 += 1;
            pq.s_after += ((double) pq.h->t_g - (double) pq.t_c_prev) / m;
            pq.s_cw += ((double) pq.h->t_w - (double) pq.t_c_prev) / m;
            pq.s_cpu_after += (double) (pq.c_launch0 - pq.c_c);
        }
        pq.t_c_prev = pq.h->t_c;
        pq.c_c = now;
        d4b_tl_cycle_start(now);   // daily4b hip_rt cpu_tl
    }
    pq.phase = 0;
    d4b_pq_clean();
}
static void d4b_pq_record_in(ggml_backend_cuda_context * ctx, ggml_tensor * const * dst, const void * const * src, const size_t * nbytes, int n) {
    auto & pq = g_d4b_pq;
    auto & t = pq.tmp;
    if (!pq.recording || ctx != t.ctx) {
        return;
    }
    if (t.has_in || pq.phase != 0 || n <= 0 || n > SB_MAX) {
        if (t.ok) { pq.n_rec_bad[9]++; }
        t.ok = false;
        return;
    }
    size_t total = 0;
    unsigned int maxlen = 0;
    int n_idx = 0;
    t.seg_k = t.seg_v = -1;
    for (int i = 0; i < n; ++i) {
        t.segs.dst[i] = (char *) dst[i]->data;
        t.segs.off[i] = (unsigned int) total;
        t.segs.len[i] = (unsigned int) nbytes[i];
        total += (nbytes[i] + 255) & ~(size_t) 255;
        maxlen = std::max(maxlen, (unsigned int) nbytes[i]);
        if (strstr(dst[i]->name, "inp_k_idxs") != nullptr || strstr(dst[i]->name, "inp_v_idxs") != nullptr) {   // cache rows (not e.g. logit_idxs)
            n_idx++;
        }
        if (strstr(dst[i]->name, "attn_inp_k_idxs") != nullptr) {
            t.seg_k = i;
            t.type_k = dst[i]->type;
        }
        if (strstr(dst[i]->name, "attn_inp_v_idxs") != nullptr) {
            t.seg_v = i;
            t.type_v = dst[i]->type;
        }
    }
    {   // tree mode: the tree's own inputs, the sampler draws in their order (per-row uniform_<k> by k, then the group's rows)
        t.seg_tok = t.seg_pos = t.seg_mask = t.seg_win = t.seg_trav = -1;
        t.n_uni_seg = 0;
        t.n_uni = 0;
        int uk[SB_MAX], ukn[SB_MAX], nuk = 0, ug = -1;
        for (int i = 0; i < n; ++i) {
            const char * nm = dst[i]->name;
            const char * pu = strstr(nm, "uniform_");
            if (strstr(nm, "inp_tokens") != nullptr) { t.seg_tok = i; }
            else if (strstr(nm, "inp_pos") != nullptr) { t.seg_pos = i; }
            else if (strstr(nm, "attn_inp_kq_mask") != nullptr && dst[i]->type == GGML_TYPE_F16) { t.seg_mask = i; }
            else if (strstr(nm, "tree_win") != nullptr) { t.seg_win = i; }
            else if (strstr(nm, "tree_trav") != nullptr) { t.seg_trav = i; }
            else if (strstr(nm, "group_uniform") != nullptr) { ug = i; }
            else if (pu != nullptr) { uk[nuk] = i; ukn[nuk] = atoi(pu + 8); nuk++; }
        }
        for (int a = 1; a < nuk; ++a) {
            for (int b = a; b > 0 && ukn[b - 1] > ukn[b]; --b) { std::swap(ukn[b - 1], ukn[b]); std::swap(uk[b - 1], uk[b]); }
        }
        for (int a = 0; a < nuk; ++a) { t.uni_seg[t.n_uni_seg++] = uk[a]; }
        if (ug >= 0) { t.uni_seg[t.n_uni_seg++] = ug; }
        for (int a = 0; a < t.n_uni_seg; ++a) { t.n_uni += (int) (nbytes[t.uni_seg[a]] / sizeof(float)); }
    }
    if (n_idx != 2 || total == 0 || total > ((size_t) 4 << 20) || !d4b_pq_stage(total)) {   // cache rows: exactly one K and one V index list
        static int n_log = 0;
        if (n_log++ < 2) {
            std::string nm;
            for (int i = 0; i < n; ++i) {
                nm += std::string(" ") + dst[i]->name + ":" + std::to_string(nbytes[i]);
            }
            GGML_LOG_WARN("daily4b check_prequeue: inputs not recorded (%d, %zu bytes, %d index lists):%s\n", n, total, n_idx, nm.c_str());
        }
        if (t.ok) { pq.n_rec_bad[9]++; }
        t.ok = false;
        return;
    }
    for (int i = 0; i < n; ++i) {
        if ((const char *) src[i] != pq.stR + t.segs.off[i]) {
            memcpy(pq.stR + t.segs.off[i], src[i], nbytes[i]);
        }
    }
    t.n_in = n;
    t.in_total = total;
    t.in_maxlen = maxlen;
    t.has_in = true;
}
static void d4b_pq_record_out(ggml_backend_cuda_context * ctx, const ggml_tensor * const * src, void * const * dst, const size_t * nbytes, int n) {
    auto & pq = g_d4b_pq;
    auto & t = pq.tmp;
    if (!pq.recording || ctx != t.ctx) {
        return;
    }
    if (t.has_out || n <= 0 || n > D2H_MAX) {
        if (t.ok) { pq.n_rec_bad[10]++; }
        t.ok = false;
        return;
    }
    for (int i = 0; i < n; ++i) {
        t.out.src[i] = (const char *) src[i]->data;
        t.out.dst[i] = (char *) ggml_cuda_d2h_dev_ptr(dst[i]);
        t.out.n[i] = (unsigned int) nbytes[i];
        t.out_host[i] = dst[i];
        if (t.out.dst[i] == nullptr) {
            t.ok = false;
            return;
        }
    }
    t.n_out = n;
    t.has_out = true;
}
static void d4b_pq_reissue() {   // the inputs taken into the staging, the normal way (after a harmless release)
    auto & pq = g_d4b_pq;
    if (!pq.in_absorbed) {
        return;
    }
    pq.in_absorbed = false;
    const void * src[SB_MAX];
    for (int i = 0; i < pq.ab_n; ++i) {
        src[i] = pq.stR + pq.rec.segs.off[i];
    }
    if (ggml_backend_cuda_set_tensors_batch_impl(pq.be_unit, pq.ab_dst, src, pq.ab_len, pq.ab_n)) {
        d4b_pq_record_in(pq.ctx_unit, pq.ab_dst, src, pq.ab_len, pq.ab_n);
    } else {
        for (int i = 0; i < pq.ab_n; ++i) {
            ggml_backend_cuda_set_tensor_async(pq.be_unit, pq.ab_dst[i], src[i], 0, pq.ab_len[i]);
        }
    }
}
static void d4b_pq_abort(int why) {   // release the queued check with the harmless inputs, wait for it, then on the normal way
    auto & pq = g_d4b_pq;
    if (pq.phase == 2) {
        d4b_pq_finish();
        return;
    }
    if (pq.phase != 1) {
        return;
    }
    d4b_pq_wait_g();   // not beside the work queued before it (the last commit reads the last check's tensors)
    if (!pq.tree_mode) {   // tree mode: the tree kernel (before flag G, seen above) released it already
        pq.h->go_src = (uint64_t) (uintptr_t) pq.stN_dev;
        _mm_sfence();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        pq.h->go_seq = pq.seq;
    }
    d4b_pq_spin(&pq.h->flag_c, pq.seq, "the released check's end");
    if (pq.h->err == pq.seq) {
        pq.n_timeout++;
    }
    pq.phase = 0;
    pq.n_abort[why]++;
    d4b_pq_clean();
    d4b_pq_reissue();
}
static bool d4b_pq_go() {   // the check's inputs are in the staging: release it
    auto & pq = g_d4b_pq;
    if (pq.q1_after_g) {
        pq.n_slow_go++;
    }
    d4b_pq_wait_g();
    if (pq.h->err == pq.seq) {
        return false;   // the card's wait timed out: it ran with the harmless inputs
    }
    pq.h->go_src = (uint64_t) (uintptr_t) pq.stR_dev;
    _mm_sfence();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    pq.h->go_seq = pq.seq;
    pq.c_go = ggml_time_us();
    pq.phase = 2;
    pq.n_used++;
    return true;
}
static void d4b_pq_q1_step(ggml_backend_cuda_context * ctx, int why) {   // work is about to be queued on ctx's queue
    auto & pq = g_d4b_pq;
    if (pq.phase == 0 || ctx == nullptr || !ctx->sq_on) {
        return;
    }
    if (pq.phase == 2) {   // after go: it waits for the check
        d4b_pq_finish();
        return;
    }
    if ((ctx == pq.ctx_unit && pq.verifying) || pq.mode == 2) {   // part of the check's own work but not in the queued copy (or behind it)
        d4b_pq_abort(why);
        return;
    }
    pq.q1_after_g = true;   // before go: it runs first (go waits for it)
}
static void d4b_pq_q1(ggml_backend_cuda_context * ctx, int why) {
    auto & pq = g_d4b_pq;
    if (pq.recording && ctx != nullptr && ctx == pq.tmp.ctx) {
        if (pq.tmp.ok) {
            pq.n_rec_bad[why]++;
        }
        pq.tmp.ok = false;   // not a step a queued check repeats
    }
    d4b_pq_q1_step(ctx, why);
}
static bool d4b_pq_sync(ggml_backend_cuda_context * ctx) {
    auto & pq = g_d4b_pq;
    if (pq.phase == 0 || !ctx->sq_on) {
        return false;
    }
    if (pq.phase == 1) {   // queued, not released: every context's work so far is on the shared queue
        d4b_pq_wait_g();
        return true;
    }
    if (ctx == pq.ctx_unit) {   // released: the check is this context's work
        d4b_pq_finish();
    }
    return true;   // (the shared queue was empty at go and nothing was queued there since)
}
static void d4b_pq_host_op() {   // a synchronous host-side copy / set on another queue: not beside a released check
    if (g_d4b_pq.phase == 2) {
        d4b_pq_finish();
    }
}
static void d4b_pq_before_free() {
    auto & pq = g_d4b_pq;
    if (pq.phase == 1) {
        d4b_pq_abort(D4B_PQ_A_FREE);
    } else if (pq.phase == 2) {
        d4b_pq_finish();
    }
    if (pq.rec.valid) {
        pq.rec.valid = false;
        pq.n_inval++;
    }
    if (pq.recording) {
        if (pq.tmp.ok) { pq.n_rec_bad[13]++; }
        pq.tmp.ok = false;
    }
}
// engine pq_direct (2026-11-26, Bonsai; DAILY4B_PQ_DIRECT=1, needs DAILY4B_PQ_MODE=2 + DAILY4B_BIG_DIRECT): the queued check is the check's
// own kernels launched one by one behind the wait (HIP on Windows replays a GPU graph node by node: ~5 us of card time per kernel)
static bool d4b_pq_direct() {
    static const bool on = [] { const char * v = getenv("DAILY4B_PQ_DIRECT"); const char * m = getenv("DAILY4B_PQ_MODE");
                                return v && atoi(v) == 1 && m && atoi(m) == 2; }();
    return on;
}
static bool d4b_pq_graph(ggml_backend_cuda_context * ctx, const void * key, bool use_graph, bool update) {
    auto & pq = g_d4b_pq;
    if (pq.phase == 0 || !ctx->sq_on) {
        return false;
    }
    if (pq.phase == 2) {
        d4b_pq_finish();
        return false;
    }
    if (ctx != pq.ctx_unit) {
        if (pq.mode == 2) {
            d4b_pq_abort(D4B_PQ_A_GRAPH);
        } else {
            pq.q1_after_g = true;
        }
        return false;
    }
#ifdef USE_CUDA_GRAPH
    if (pq.tree_mode) {
        auto it = ctx->cuda_graphs.find(key);
        if (pq.verifying && pq.in_absorbed && use_graph && !update && key == pq.rec.key && it != ctx->cuda_graphs.end() && it->second->instance == pq.rec.instance) {
            pq.phase = 2;   // the card released it; the processor agrees
            pq.n_used++;
            pq.n_tree_ok++;
            pq.c_go = ggml_time_us();
            if (pq.recording) {
                auto & t = pq.tmp;
                const auto & r = pq.rec;
                t = r;
                t.valid = false; t.ok = true; t.has_out = false; t.n_out = 0;
            }
            return true;
        }
        d4b_pq_abort(D4B_PQ_A_GRAPH);
        return false;
    }
    if (d4b_pq_direct() && pq.rec.direct && pq.verifying && pq.in_absorbed && !use_graph && !update && key == pq.rec.key &&
        d4b_pq_cur_cgraph == pq.rec.cg && d4b_pq_cur_cgraph != nullptr && d4b_pq_cur_cgraph->n_nodes == pq.rec.cg_n &&
        pq.rec.cg_uid != 0 && d4b_pq_cur_cgraph->uid == pq.rec.cg_uid && d4b_pq_go()) {
        if (pq.recording) {   // engine pq_direct: as the replay case below
            auto & t = pq.tmp;
            const auto & r = pq.rec;
            t.has_in = true; t.n_in = r.n_in; t.segs = r.segs; t.in_total = r.in_total; t.in_maxlen = r.in_maxlen;
            t.seg_k = r.seg_k; t.seg_v = r.seg_v; t.type_k = r.type_k; t.type_v = r.type_v;
            t.has_graph = true; t.key = r.key; t.instance = nullptr; t.cg = r.cg; t.cg_n = r.cg_n; t.cg_uid = r.cg_uid; t.direct = true;
        }
        return true;
    }
    if (pq.verifying && pq.in_absorbed && use_graph && !update && key == pq.rec.key) {
        auto it = ctx->cuda_graphs.find(key);
        if (it != ctx->cuda_graphs.end() && it->second->instance == pq.rec.instance && d4b_pq_go()) {
            if (pq.recording) {
                auto & t = pq.tmp;
                const auto & r = pq.rec;
                t.has_in = true; t.n_in = r.n_in; t.segs = r.segs; t.in_total = r.in_total; t.in_maxlen = r.in_maxlen;
                t.seg_k = r.seg_k; t.seg_v = r.seg_v; t.type_k = r.type_k; t.type_v = r.type_v;
                t.has_graph = true; t.key = r.key; t.instance = r.instance;
            }
            return true;
        }
    }
#else
    GGML_UNUSED(key); GGML_UNUSED(use_graph); GGML_UNUSED(update);
#endif
    d4b_pq_abort(D4B_PQ_A_GRAPH);
    return false;
}
static void d4b_pq_graph_done(ggml_backend_cuda_context * ctx, const void * key, bool use_graph) {
    auto & pq = g_d4b_pq;
    if (!pq.recording || ctx != pq.tmp.ctx) {
        return;
    }
    auto & t = pq.tmp;
    if (d4b_pq_direct() && !use_graph && !t.has_graph && pq.phase == 0 && d4b_pq_cur_cgraph != nullptr && d4b_pq_cur_cgraph->n_nodes > 0 &&
        key == (const void *) d4b_pq_cur_cgraph->nodes[0] && d4b_pq_cur_cgraph->uid != 0) {   // engine pq_direct: record the ggml graph itself
        t.key = key; t.instance = nullptr; t.cg = d4b_pq_cur_cgraph; t.cg_n = d4b_pq_cur_cgraph->n_nodes; t.cg_uid = d4b_pq_cur_cgraph->uid; t.direct = true;
        t.has_graph = true;
        return;
    }
    if (t.has_graph || !use_graph || pq.phase != 0) {
        if (t.ok) { pq.n_rec_bad[t.has_graph ? 12 : 11]++; }
        t.ok = false;
        return;
    }
#ifdef USE_CUDA_GRAPH
    auto it = ctx->cuda_graphs.find(key);
    if (it == ctx->cuda_graphs.end() || it->second->instance == nullptr) {
        t.ok = false;
        return;
    }
    t.key = key;
    t.instance = it->second->instance;
    t.has_graph = true;
#else
    GGML_UNUSED(key);
    t.ok = false;
#endif
}
static int d4b_pqt_compare(ggml_tensor * const * dst, const void * const * src, const size_t * nbytes, int n) {   // -1 = the same
    auto & pq = g_d4b_pq;
    if (pq.tree_mode) {   // mode 1: the card wrote the tree's inputs into the staging it released - compare with that
        const d4b_pq_rec & r = pq.rec;
        if (n != r.n_in || n > SB_MAX || pq.q1_after_g || pq.h->err == pq.seq || pq.tree_host->ok != 1) { return 7; }
        for (int i = 0; i < n; ++i) {
            if ((char *) dst[i]->data != r.segs.dst[i] || nbytes[i] != r.segs.len[i]) { return 7; }
        }
        for (int i = 0; i < n; ++i) {
            if (memcmp(src[i], pq.stB + r.segs.off[i], nbytes[i]) != 0) {
                bool uni = false;
                for (int u = 0; u < r.n_uni_seg; ++u) { uni = uni || r.uni_seg[u] == i; }
                return i == r.seg_tok ? 0 : i == r.seg_pos ? 1 : i == r.seg_mask ? 2 : (i == r.seg_win || i == r.seg_trav) ? 3 :
                       (i == r.seg_k || i == r.seg_v) ? 4 : uni ? 5 : 6;
            }
        }
        return -1;
    }
    // tree mode: the check already runs (or ran) with the card's inputs - compare them with the processor's, byte for byte
    const d4b_pq_rec & r = pq.rec;
    const d4b_pqt_out & o = *pq.tree_host;
    int bad = -1;   // 0 tokens 1 positions 2 mask 3 tables 4 cache rows 5 draws 6 other inputs 7 layout / time-out / other work
    if (n != r.n_in || n > SB_MAX || pq.q1_after_g || pq.h->err == pq.seq || o.ok != 1) {
        bad = 7;
    }
    for (int i = 0; i < n && bad < 0; ++i) {
        if ((char *) dst[i]->data != r.segs.dst[i] || nbytes[i] != r.segs.len[i]) { bad = 7; }
    }
    for (int i = 0; i < n && bad < 0; ++i) {
        const char * sp = (const char *) src[i];
        const size_t len = nbytes[i];
        if (i == r.seg_tok) {
        if (memcmp(sp, o.tok, len) != 0) { bad = 0; }
        } else if (i == r.seg_pos) {
        if (memcmp(sp, o.pos, len) != 0) { bad = 1; }
        } else if (i == r.seg_win) {
        if (memcmp(sp, o.win, len) != 0) { bad = 3; }
        } else if (i == r.seg_trav) {
        if (memcmp(sp, o.trav, len) != 0) { bad = 3; }
        } else if (i == r.seg_mask) {
        const uint16_t * base = (const uint16_t *) (pq.stB + r.segs.off[i]);
        pq.mrow.resize((size_t) pq.n_kv);
        for (int row = 0; row < pq.n_rows && bad < 0; ++row) {
            memcpy(pq.mrow.data(), base + (size_t) row * pq.n_kv, (size_t) pq.n_kv * sizeof(uint16_t));
            for (int j = 0; j < pq.n_rows; ++j) { pq.mrow[(size_t) pq.cells[j]] = o.mask[row * GGML_D4B_PQT_MAX_ROWS + j]; }
            if (memcmp(sp + (size_t) row * pq.n_kv * sizeof(uint16_t), pq.mrow.data(), (size_t) pq.n_kv * sizeof(uint16_t)) != 0) { bad = 2; }
        }
        } else if (memcmp(sp, pq.stB + r.segs.off[i], len) != 0) {
        bool uni = false;
        for (int a = 0; a < r.n_uni_seg; ++a) { uni = uni || r.uni_seg[a] == i; }
        bad = (i == r.seg_k || i == r.seg_v) ? 4 : uni ? 5 : 6;
        }
    }
    return bad;
}
static bool ggml_backend_cuda_set_tensors_batch(ggml_backend_t backend, ggml_tensor * const * dst, const void * const * src, const size_t * nbytes, int n) {
    d4b_tl_scope d4b_tl_s_("inputs", (long long) (n));   // daily4b hip_rt cpu_tl
    auto & pq = g_d4b_pq;
    ggml_backend_cuda_context * ctx = backend != nullptr && ggml_backend_is_cuda(backend) ? (ggml_backend_cuda_context *) backend->context : nullptr;
    if (ctx != nullptr && pq.phase == 1 && pq.tree_mode && pq.verifying && ctx == pq.ctx_unit && !pq.in_absorbed) {
        const d4b_pq_rec & r = pq.rec;
        const int bad = d4b_pqt_compare(dst, src, nbytes, n);
        if (bad < 0) {   // the same: the processor's inputs are the ones the card used (kept as the last inputs)
            for (int i = 0; i < n; ++i) {
                memcpy(pq.stR + r.segs.off[i], src[i], nbytes[i]);
                pq.ab_dst[i] = dst[i];
                pq.ab_len[i] = nbytes[i];
            }
            pq.ab_n = n;
            pq.be_unit = backend;
            pq.in_absorbed = true;
            pq.c_in = ggml_time_us();
            return true;
        }
        pq.n_tree_bad[bad]++;
        d4b_pq_abort(D4B_PQ_A_IN);   // wait for the card's run, then the normal way
    }
    if (ctx != nullptr && pq.phase == 1 && pq.verifying && ctx == pq.ctx_unit && !pq.in_absorbed && n == pq.rec.n_in && n <= SB_MAX) {
        bool same = true;
        for (int i = 0; i < n && same; ++i) {
            same = (char *) dst[i]->data == pq.rec.segs.dst[i] && nbytes[i] == pq.rec.segs.len[i];
        }
        if (same && pq.dry_pending) {   // dry run: how the card's tree compares (statistics only)
            pq.dry_pending = false;
            const int bad = d4b_pqt_compare(dst, src, nbytes, n);
            if (bad < 0) { pq.n_tree_ok++; } else { pq.n_tree_bad[bad]++; }
        }
        if (same) {   // the queued check's inputs: into its staging (sent at go)
            for (int i = 0; i < n; ++i) {
                memcpy(pq.stR + pq.rec.segs.off[i], src[i], nbytes[i]);
                pq.ab_dst[i] = dst[i];
                pq.ab_len[i] = nbytes[i];
            }
            pq.ab_n = n;
            pq.be_unit = backend;
            pq.in_absorbed = true;
            pq.c_in = ggml_time_us();
            return true;
        }
    }
    if (ctx != nullptr && pq.phase == 0 && pq.dry_pending && pq.rec.valid && ctx == pq.rec.ctx && pq.recording) {   // tree only: compare
        pq.dry_pending = false;
        const int bad = d4b_pqt_compare(dst, src, nbytes, n);
        if (bad < 0) { pq.n_tree_ok++; } else { pq.n_tree_bad[bad]++; }
    }
    if (ctx != nullptr) {
        d4b_pq_q1_step(ctx, D4B_PQ_A_IN);
    }
    const bool ok = ggml_backend_cuda_set_tensors_batch_impl(backend, dst, src, nbytes, n);
    if (ok && ctx != nullptr) {
        d4b_pq_record_in(ctx, dst, src, nbytes, n);
    }
    return ok;
}
static bool ggml_backend_cuda_get_tensors_batch(ggml_backend_t backend, const ggml_tensor * const * src, void * const * dst, const size_t * nbytes, int n) {
    d4b_tl_scope d4b_tl_s_("outputs", (long long) (n));   // daily4b hip_rt cpu_tl
    auto & pq = g_d4b_pq;
    ggml_backend_cuda_context * ctx = backend != nullptr && ggml_backend_is_cuda(backend) ? (ggml_backend_cuda_context *) backend->context : nullptr;
    if (ctx != nullptr && pq.phase == 2 && pq.verifying && ctx == pq.ctx_unit && !pq.out_absorbed && pq.rec.has_out && n == pq.rec.n_out) {
        bool same = true;
        for (int i = 0; i < n && same; ++i) {
            same = pq.rec.out.src[i] == (const char *) src[i]->data && pq.rec.out_host[i] == dst[i] && pq.rec.out.n[i] == (unsigned int) nbytes[i] &&
                   (pq.qout_cnt == 0 || (pq.qout_cnt == n && pq.qout_host[i] == dst[i] && pq.qout_n[i] == (unsigned int) nbytes[i]));   // daily4b pq_out_stage
        }
        if (same) {   // the queued check copies them
            pq.out_absorbed = true;
            if (pq.recording) {
                pq.tmp.has_out = true;
                pq.tmp.n_out = pq.rec.n_out;
                pq.tmp.out = pq.rec.out;
                memcpy(pq.tmp.out_host, pq.rec.out_host, sizeof(pq.tmp.out_host));
            }
            return true;
        }
    }
    if (ctx != nullptr) {
        d4b_pq_q1_step(ctx, D4B_PQ_A_OUT);
    }
    const bool ok = ggml_backend_cuda_get_tensors_batch_impl(backend, src, dst, nbytes, n);
    if (ok && ctx != nullptr) {
        d4b_pq_record_out(ctx, src, dst, nbytes, n);
    }
    return ok;
}
static bool d4b_pq_out_stage_on() { static const bool on = [] { const char * v = getenv("DAILY4B_PQ_OUT_STAGE"); return v && atoi(v) == 1; }(); return on; }
// daily4b pq_out_stage: the queued check's output copies, into the staging buffer (only while nothing is queued: phase 0)
static const d2h_items & d4b_pq_out_items(const d4b_pq_rec & r) {
    auto & pq = g_d4b_pq;
    pq.qout_cnt = 0;
    if (!d4b_pq_out_stage_on() || !r.has_out || r.n_out <= 0 || r.n_out > D2H_MAX) {
        return r.out;
    }
    size_t need = 0;
    for (int i = 0; i < r.n_out; ++i) { need += (r.out.n[i] + 15u) & ~15u; }
    if (pq.capO < need) {
        if (pq.stO) { CUDA_CHECK(cudaFreeHost(pq.stO)); }
        pq.stO = pq.stO_dev = nullptr; pq.capO = 0;
        const size_t cap = std::max(need, (size_t) 1 << 16);
#if defined(GGML_USE_HIP)
        bool ok = hipHostMalloc((void **) &pq.stO, cap, hipHostMallocCoherent) == hipSuccess;
#else
        bool ok = cudaMallocHost((void **) &pq.stO, cap) == cudaSuccess;
#endif
        ok = ok && cudaHostGetDevicePointer((void **) &pq.stO_dev, pq.stO, 0) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            pq.stO = pq.stO_dev = nullptr;
            GGML_LOG_WARN("daily4b pq_out_stage: staging buffer failed - outputs copied straight into the rows\n");
            return r.out;
        }
        pq.capO = cap;
    }
    pq.qout = r.out;
    unsigned int off = 0;
    for (int i = 0; i < r.n_out; ++i) {
        pq.qout.dst[i] = pq.stO_dev + off;
        pq.qout_host[i] = r.out_host[i]; pq.qout_off[i] = off; pq.qout_n[i] = r.out.n[i];
        off += (r.out.n[i] + 15u) & ~15u;
    }
    pq.qout_cnt = r.n_out;
    return pq.qout;
}
static bool d4b_pq_launch(ggml_backend_cuda_context * ctx, int64_t trash) {
    auto & pq = g_d4b_pq;
    const d4b_pq_rec & r = pq.rec;
    if (pq.phase != 0 || !r.valid || r.ctx != ctx || !ctx->sq_on || trash < 0 || r.seg_k < 0 || r.seg_v < 0 || !d4b_pq_init(ctx)) {
        pq.n_no_rec++;
        return false;
    }
    const bool direct = d4b_pq_direct() && r.direct && r.cg != nullptr && r.cg_n > 0;   // engine pq_direct
    if (!direct) {
#ifdef USE_CUDA_GRAPH
    auto it = ctx->cuda_graphs.find(r.key);
    if (it == ctx->cuda_graphs.end() || r.instance == nullptr || it->second->instance != r.instance) {
        pq.rec.valid = false;
        pq.n_no_rec++;
        return false;
    }
#else
    return false;
#endif
    } else if (r.cg->n_nodes != r.cg_n || (const void *) r.cg->nodes[0] != r.key || r.cg_uid == 0 || r.cg->uid != r.cg_uid || pq.mode != 2) {
        pq.rec.valid = false;
        pq.n_no_rec++;
        return false;
    }
    // the harmless inputs: the last check's, its cache rows sent to a free cell
    memcpy(pq.stN, pq.stR, r.in_total);
    for (int j = 0; j < 2; ++j) {
        const int k = j == 0 ? r.seg_k : r.seg_v;
        const ggml_type ty = j == 0 ? r.type_k : r.type_v;
        char * p = pq.stN + r.segs.off[k];
        if (ty == GGML_TYPE_I64) {
            const int64_t v = trash;
            for (unsigned int i = 0; i + 8 <= r.segs.len[k]; i += 8) {
                memcpy(p + i, &v, 8);
            }
        } else if (ty == GGML_TYPE_I32) {
            const int32_t v = (int32_t) trash;
            for (unsigned int i = 0; i + 4 <= r.segs.len[k]; i += 4) {
                memcpy(p + i, &v, 4);
            }
        } else {
            pq.rec.valid = false;
            pq.n_no_rec++;
            return false;
        }
    }
    ggml_cuda_set_device(ctx->device);
    if (!direct && pq.uploaded != r.instance && pq.mode != 2) {
        // once per graph: its first launch on the second queue waits for that queue (1 s stall behind a waiting check). Run it there
        // once now with the harmless inputs, after the shared queue's work (the take-in and the commit read the last check's tensors)
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream_raw()));
        pq.h->go_src = (uint64_t) (uintptr_t) pq.stN_dev;
        pq.h->go_seq = 0xfffffffeu;
        d4b_pq_wait<<<1, 32, 0, pq.q2>>>(pq.h, 0xfffffffeu, pq.stN_dev, pq.d_src, pq.limit, 0);
        const dim3 grid0(std::min(64u, (r.in_maxlen / 4 + 255) / 256 + 1), r.n_in);
        d4b_pq_unpack<<<grid0, 256, 0, pq.q2>>>(pq.d_src, r.segs);
        CUDA_CHECK(cudaGraphLaunch(r.instance, pq.q2));
        CUDA_CHECK(cudaStreamSynchronize(pq.q2));
        pq.h->go_seq = 0;
        pq.uploaded = r.instance;
        g_d4b_qepoch++;
        pq.n_warm++;
    }
    pq.c_launch0 = ggml_time_us();
    d4b_tl_cycle_end(pq.c_launch0);   // daily4b hip_rt cpu_tl
    const uint32_t seq = ++pq.seq;
    pq.h->go_src = (uint64_t) (uintptr_t) pq.stN_dev;
    cudaStream_t q1 = ctx->stream_raw();
    d4b_pq_flag_t<<<1, 32, 0, q1>>>(&pq.h->flag_g, seq, &pq.h->t_g);   // the guess block's end
    if (pq.mode == 1) {
        CUDA_CHECK(cudaEventRecord(pq.ev_g, q1));
    }
#if defined(GGML_USE_HIP)
    (void) hipStreamQuery(q1);   // hand the guess block to the card now
#else
    (void) cudaStreamQuery(q1);
#endif
    if (pq.mode == 1) {
        CUDA_CHECK(cudaStreamWaitEvent(pq.q2, pq.ev_g, 0));
    }
    d4b_pq_wait<<<1, 32, 0, pq.q2>>>(pq.h, seq, pq.stN_dev, pq.d_src, pq.limit, pq.nsleep);
    const dim3 grid(std::min(64u, (r.in_maxlen / 4 + 255) / 256 + 1), r.n_in);
    d4b_pq_unpack<<<grid, 256, 0, pq.q2>>>(pq.d_src, r.segs);
    d4b_pq_flag_t<<<1, 32, 0, pq.q2>>>(&pq.h->pad1, seq, &pq.h->t_u);   // (card clock after the unpack)
    if (direct) {   // engine pq_direct: the check's kernels, launched now behind the wait (shared queue = pq.q2 in mode 2)
        ggml_cuda_dqw_new_graph();
        qkv_skip_n = 0; ab_skip_n = 0;              // as graph_compute (critic 11-26)
        d4b_cfold_graph_start();
        ggml_cuda_graph_evaluate_and_capture(ctx, r.cg, false, false, r.key);
    } else {
    CUDA_CHECK(cudaGraphLaunch(r.instance, pq.q2));
    }
    if (r.has_out) {
        d2h_put<<<r.n_out, 64, 0, pq.q2>>>(d4b_pq_out_items(r));   // daily4b pq_out_stage
    }
    d4b_pq_flag_t<<<1, 32, 0, pq.q2>>>(&pq.h->flag_c, seq, &pq.h->t_c);
    CUDA_CHECK(cudaGetLastError());
#if defined(GGML_USE_HIP)
    (void) hipStreamQuery(pq.q2);
#else
    (void) cudaStreamQuery(pq.q2);
#endif
    pq.s_launch += (double) (ggml_time_us() - pq.c_launch0);
    pq.launch_max = std::max(pq.launch_max, (double) (ggml_time_us() - pq.c_launch0));
    pq.phase = 1;
    pq.ctx_unit = ctx;
    pq.ctx_prev = ggml_cuda_sq().last[ctx->device];
    pq.q1_after_g = false;
    pq.g_seen = false;
    pq.verifying = false;
    pq.in_absorbed = false;
    pq.out_absorbed = false;
    if (pq.n_queued++ == 0) {
        GGML_LOG_WARN("daily4b check_prequeue: first check queued (%d inputs, %zu bytes; %d output copies)\n", r.n_in, r.in_total, r.has_out ? r.n_out : 0);
    }
    if (pq.n_queued % 500 == 0) {
        d4b_pq_stats();
    }
    return true;
}
static bool d4b_pqt_alloc(size_t need) {   // only while nothing queued reads them
    auto & pq = g_d4b_pq;
    if (pq.tree_dev == nullptr) {
#if defined(GGML_USE_HIP)
        bool ok = hipHostMalloc((void **) &pq.tree_host, sizeof(d4b_pqt_out), hipHostMallocCoherent) == hipSuccess;
#else
        bool ok = cudaMallocHost((void **) &pq.tree_host, sizeof(d4b_pqt_out)) == cudaSuccess;
#endif
        ok = ok && cudaHostGetDevicePointer((void **) &pq.tree_host_dev, pq.tree_host, 0) == cudaSuccess;
        ok = ok && cudaMalloc((void **) &pq.tree_dev, sizeof(d4b_pqt_out)) == cudaSuccess;
        ok = ok && cudaMalloc((void **) &pq.dflag, 64) == cudaSuccess && cudaMemset(pq.dflag, 0, 64) == cudaSuccess;
        pq.dskip = pq.dflag + 4;
        if (!ok) {
            (void) cudaGetLastError();
            pq.tree_dev = nullptr;
            return false;
        }
        memset((void *) pq.tree_host, 0, sizeof(d4b_pqt_out));
    }
    if (pq.capB < need) {
        if (pq.stB) {
            CUDA_CHECK(cudaFreeHost(pq.stB));
            CUDA_CHECK(cudaFree(pq.dB));
        }
        pq.stB = pq.stB_dev = pq.dB = nullptr;
        pq.capB = 0;
        const size_t cap = std::max(need, (size_t) 1 << 20);
#if defined(GGML_USE_HIP)
        bool ok = hipHostMalloc((void **) &pq.stB, cap, hipHostMallocCoherent) == hipSuccess;
#else
        bool ok = cudaMallocHost((void **) &pq.stB, cap) == cudaSuccess;
#endif
        ok = ok && cudaHostGetDevicePointer((void **) &pq.stB_dev, pq.stB, 0) == cudaSuccess && cudaMalloc((void **) &pq.dB, cap) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            pq.stB = pq.stB_dev = pq.dB = nullptr;
            return false;
        }
        pq.capB = cap;
    }
    return true;
}
// tree mode: queue the next check behind the card's tree (the processor's part of its inputs from llama, the rest as the last check)
static bool d4b_pqt_launch(ggml_backend_cuda_context * ctx, const ggml_d4b_pq_tree * p) {
    auto & pq = g_d4b_pq;
    const d4b_pq_rec & r = pq.rec;
    const int R = p ? p->n_rows : 0;
    bool fit = p != nullptr && pq.phase == 0 && r.valid && r.ctx == ctx && ctx->sq_on && r.seg_k >= 0 && r.seg_v >= 0 && r.seg_tok >= 0 &&
        r.seg_pos >= 0 && r.seg_mask >= 0 && r.seg_win >= 0 && r.seg_trav >= 0 && R >= 2 && R <= GGML_D4B_PQT_MAX_ROWS &&
        p->n_depth >= 1 && p->n_depth <= GGML_D4B_PQT_MAX_DEPTH && p->n_kv > 0 && p->mask_row != nullptr && p->d_conv >= 1 && p->d_conv <= 8 &&
        r.n_uni <= p->n_uniforms && r.n_uni <= GGML_D4B_PQT_MAX_UNI;
    for (int i = 0; fit && i < R; ++i) {   // every row's cell inside the mask (else the tree's mask entries would land past it)
        fit = p->cells[i] >= 0 && p->cells[i] < p->n_kv;
    }
    if (fit) {
        const unsigned int ek = r.type_k == GGML_TYPE_I64 ? 8 : 4, ev = r.type_v == GGML_TYPE_I64 ? 8 : 4;
        fit = (r.type_k == GGML_TYPE_I64 || r.type_k == GGML_TYPE_I32) && (r.type_v == GGML_TYPE_I64 || r.type_v == GGML_TYPE_I32) &&
            r.segs.len[r.seg_k] == ek * (unsigned) R && r.segs.len[r.seg_v] == ev * (unsigned) R && r.segs.len[r.seg_tok] == 4u * R &&
            r.segs.len[r.seg_mask] == 2u * (unsigned) p->n_kv * (unsigned) R && r.segs.len[r.seg_win] == 4u * (unsigned) (R * p->d_conv) &&
            r.segs.len[r.seg_trav] == 12u * (unsigned) R && r.segs.len[r.seg_pos] % (4u * R) == 0 && r.segs.len[r.seg_pos] / (4u * R) <= 4;
    }
    if (!fit || pq.mode != 0 || !d4b_pq_init(ctx) || !d4b_pqt_alloc(r.in_total)) {
        pq.n_no_rec++;
        return false;
    }
#ifdef USE_CUDA_GRAPH
    auto it = ctx->cuda_graphs.find(r.key);
    if (it == ctx->cuda_graphs.end() || r.instance == nullptr || it->second->instance != r.instance) {
        pq.rec.valid = false;
        pq.n_no_rec++;
        return false;
    }
#else
    return false;
#endif
    // the processor's part: the last check's inputs, its cache rows -> the new rows' cells, the sampler's next draws, the mask rows =
    // the context's row (the tree's own cells are set by the card)
    char * B = pq.stB;
    memcpy(B, pq.stR, r.in_total);
    for (int j = 0; j < 2; ++j) {
        const int k = j == 0 ? r.seg_k : r.seg_v;
        const bool i64 = (j == 0 ? r.type_k : r.type_v) == GGML_TYPE_I64;
        for (int i = 0; i < R; ++i) {
            if (i64) { const int64_t v = p->cells[i]; memcpy(B + r.segs.off[k] + 8 * i, &v, 8); }
            else     { const int32_t v = (int32_t) p->cells[i]; memcpy(B + r.segs.off[k] + 4 * i, &v, 4); }
        }
    }
    {
        int u = 0;
        for (int a = 0; a < r.n_uni_seg; ++a) {
            const int k = r.uni_seg[a];
            for (unsigned int b = 0; b + 4 <= r.segs.len[k]; b += 4) { memcpy(B + r.segs.off[k] + b, &p->uniforms[u++], 4); }
        }
    }
    for (int i = 0; i < R; ++i) {
        memcpy(B + r.segs.off[r.seg_mask] + (size_t) i * p->n_kv * 2, p->mask_row, (size_t) p->n_kv * 2);
    }
    for (int i = 0; i < R; ++i) { pq.cells[i] = p->cells[i]; }
    pq.n_rows = R;
    pq.n_kv = p->n_kv;
    ggml_cuda_set_device(ctx->device);
    if (d4b_pqt_only()) {   // the tree behind the guess block only; the check the normal way
        d4b_pqt_args ta = {};
        ta.p = *p;
        ta.p.mask_row = nullptr;
        ta.n_sect = (int) (r.segs.len[r.seg_pos] / (4u * R));
        ta.dev = pq.tree_dev;
        ta.host = pq.tree_host_dev;
        ta.dflag = pq.dflag;
        ta.seq = ++pq.seq;
        ta.h = pq.h;
        pq.tree_host->ok = 0;
        ta.sel = d4b_sel_launch_tree(p, ctx->stream_raw());   // daily4b path_sel
        d4b_pqt_tree<<<1, 128, 0, ctx->stream_raw()>>>(ta);
        CUDA_CHECK(cudaGetLastError());
        pq.tree_mode = false;
        pq.dry_pending = true;
        return true;
    }
    if (d4b_pqt_dry()) {   // the tree behind the guess block (nothing waits for its number), then the deployed go-mode check
        d4b_pqt_args ta = {};
        ta.p = *p;
        ta.p.mask_row = nullptr;
        ta.n_sect = (int) (r.segs.len[r.seg_pos] / (4u * R));
        ta.dev = pq.tree_dev;
        ta.host = pq.tree_host_dev;
        ta.dflag = pq.dflag;
        ta.seq = pq.seq + 1;
        ta.h = pq.h;
        pq.tree_host->ok = 0;
        ta.sel = d4b_sel_launch_tree(p, ctx->stream_raw());   // daily4b path_sel
        d4b_pqt_tree<<<1, 128, 0, ctx->stream_raw()>>>(ta);
        pq.tree_mode = false;
        const bool ok = d4b_pq_launch(ctx, p->cells[R - 1]);   // its harmless cell: the last new row's (empty) cell
        pq.dry_pending = ok;
        return ok;
    }
    if (pq.uploaded != r.instance) {   // once per graph (see d4b_pq_launch): the first run on the second queue, harmless (empty cells)
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream_raw()));
        memcpy(pq.stN, B, r.in_total);
        pq.h->go_src = (uint64_t) (uintptr_t) pq.stN_dev;
        pq.h->go_seq = 0xfffffffeu;
        d4b_pq_wait<<<1, 32, 0, pq.q2>>>(pq.h, 0xfffffffeu, pq.stN_dev, pq.d_src, pq.limit, 0);
        d4b_pq_unpack<<<dim3(std::min(64u, (r.in_maxlen / 4 + 255) / 256 + 1), r.n_in), 256, 0, pq.q2>>>(pq.d_src, r.segs);
        CUDA_CHECK(cudaGraphLaunch(r.instance, pq.q2));
        CUDA_CHECK(cudaStreamSynchronize(pq.q2));
        pq.h->go_seq = 0;
        pq.uploaded = r.instance;
        g_d4b_qepoch++;
        pq.n_warm++;
    }
    pq.c_launch0 = ggml_time_us();
    d4b_tl_cycle_end(pq.c_launch0);   // daily4b hip_rt cpu_tl
    const uint32_t seq = ++pq.seq;
    cudaStream_t q1 = ctx->stream_raw();
    d4b_pqt_args ta = {};
    ta.p = *p;
    ta.p.mask_row = nullptr;
    ta.n_sect = (int) (r.segs.len[r.seg_pos] / (4u * R));
    ta.dev = pq.tree_dev;
    ta.host = pq.tree_host_dev;
    ta.dflag = pq.dflag;
    ta.seq = seq;
    ta.h = pq.h;
    ta.B = pq.stB_dev;
    ta.off_tok = r.segs.off[r.seg_tok]; ta.off_pos = r.segs.off[r.seg_pos]; ta.off_win = r.segs.off[r.seg_win];
    ta.off_trav = r.segs.off[r.seg_trav]; ta.off_mask = r.segs.off[r.seg_mask];
    pq.h->go_src = (uint64_t) (uintptr_t) pq.stB_dev;
    ta.sel = d4b_sel_launch_tree(p, q1);   // daily4b path_sel (its scores, right behind the guess block)
    d4b_pqt_tree<<<1, 128, 0, q1>>>(ta);                                      // the tree, right behind the guess block
    d4b_pq_flag_t<<<1, 32, 0, q1>>>(&pq.h->flag_g, seq, &pq.h->t_g);          // the guess block's (and the tree's) end
#if defined(GGML_USE_HIP)
    (void) hipStreamQuery(q1);
#else
    (void) cudaStreamQuery(q1);
#endif
    const dim3 grid(std::min(64u, (r.in_maxlen / 4 + 255) / 256 + 1), r.n_in);
    d4b_pq_wait<<<1, 32, 0, pq.q2>>>(pq.h, seq, pq.stB_dev, pq.d_src, pq.limit, pq.nsleep);   // released by the tree kernel's go
    d4b_pq_unpack<<<grid, 256, 0, pq.q2>>>(pq.d_src, r.segs);
    d4b_pq_flag_t<<<1, 32, 0, pq.q2>>>(&pq.h->pad1, seq, &pq.h->t_u);
    CUDA_CHECK(cudaGraphLaunch(r.instance, pq.q2));
    if (r.has_out) {
        d2h_put<<<r.n_out, 64, 0, pq.q2>>>(d4b_pq_out_items(r));   // daily4b pq_out_stage
    }
    d4b_pq_flag_t<<<1, 32, 0, pq.q2>>>(&pq.h->flag_c, seq, &pq.h->t_c);
    CUDA_CHECK(cudaGetLastError());
#if defined(GGML_USE_HIP)
    (void) hipStreamQuery(pq.q2);
#else
    (void) cudaStreamQuery(pq.q2);
#endif
    pq.s_launch += (double) (ggml_time_us() - pq.c_launch0);
    pq.launch_max = std::max(pq.launch_max, (double) (ggml_time_us() - pq.c_launch0));
    pq.phase = 1;
    pq.tree_mode = true;
    pq.ctx_unit = ctx;
    pq.ctx_prev = ggml_cuda_sq().last[ctx->device];
    pq.q1_after_g = false;
    pq.g_seen = false;
    pq.verifying = false;
    pq.in_absorbed = false;
    pq.out_absorbed = false;
    if (pq.n_queued++ == 0) {
        GGML_LOG_WARN("daily4b check_prequeue: first check queued behind the card's tree (%d inputs, %zu bytes; %d output copies; %d draws)\n",
                      r.n_in, r.in_total, r.has_out ? r.n_out : 0, r.n_uni);
    }
    if (pq.n_queued % 500 == 0) {
        d4b_pq_stats();
    }
    return true;
}
// llama's entry point: what = 1 a tree check's decode begins, 2 it ends, 3 queue the next one (arg = a free cache cell), 4 cancel,
// 5 statistics, 6 queue the next one behind the card's tree (arg = const ggml_d4b_pq_tree *)
static bool ggml_backend_cuda_pq(ggml_backend_t backend, int what, int64_t arg) {
    d4b_tl_scope d4b_tl_s_("pq", (long long) (what));   // daily4b hip_rt cpu_tl
    if (!d4b_pq_on() || backend == nullptr || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    auto & pq = g_d4b_pq;
    switch (what) {
        case 1: {
            pq.c_begin = ggml_time_us();
            pq.verifying = pq.phase == 1 && ctx == pq.ctx_unit;
            pq.in_absorbed = false;
            pq.out_absorbed = false;
            pq.tmp = d4b_pq_rec();
            pq.tmp.ctx = ctx;
            pq.tmp.ok = true;
            pq.recording = ctx->sq_on;
            return true;
        }
        case 2: {
            if (pq.verifying && pq.phase == 1) {   // its decode did not reach the queued graph
                d4b_pq_abort(D4B_PQ_A_END);
            }
            pq.verifying = false;
            if (pq.recording) {
                pq.recording = false;
                if (pq.tmp.ok && pq.tmp.has_in && pq.tmp.has_graph) {
                    pq.rec = pq.tmp;
                    pq.rec.valid = true;
                } else {
                    if (pq.rec.valid) {
                        pq.n_inval++;
                    }
                    pq.rec.valid = false;
                }
            }
            return true;
        }
        case 3:
            pq.tree_mode = false;
            return d4b_pq_launch(ctx, arg);
        case 6:
            if (!d4b_pqt_on()) {
                return false;
            }
            return d4b_pqt_launch(ctx, (const ggml_d4b_pq_tree *) (intptr_t) arg);
        case 4: {
            if (pq.phase == 1) {
                d4b_pq_abort(D4B_PQ_A_FREE);
            } else if (pq.phase == 2) {
                d4b_pq_finish();
            }
            return true;
        }
        case 5: {
            d4b_pq_stats();
            return true;
        }
    }
    return false;
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_cuda_pq") == 0) {   // daily4b check_prequeue
        return (void *)ggml_backend_cuda_pq;
    }
    if (strcmp(name, "ggml_backend_cuda_tree_walk_commit") == 0) {   // daily4b card_walk
        return (void *)ggml_backend_cuda_tree_walk_commit;
    }
    if (strcmp(name, "ggml_backend_cuda_tree_walk_wait_commit") == 0) {   // daily4b card_walk
        return (void *)ggml_backend_cuda_tree_walk_wait_commit;
    }
    if (strcmp(name, "ggml_backend_cuda_tree_walk_result") == 0) {   // daily4b card_walk
        return (void *)ggml_backend_cuda_tree_walk_result;
    }
    if (strcmp(name, "ggml_backend_cuda_tree_commit_batch") == 0) {   // daily4b tree_bcommit
        return (void *)ggml_backend_cuda_tree_commit_batch;
    }
    if (strcmp(name, "ggml_backend_dflash_c2") == 0) {   // daily4b dflash_c2
        return (void *)ggml_backend_cuda_dflash_c2;
    }
    if (strcmp(name, "ggml_backend_dflash_c2_dbg") == 0) {   // daily4b dflash_c2
        return (void *)ggml_backend_cuda_dflash_c2_dbg;
    }
    if (strcmp(name, "ggml_backend_d4b_sel_run") == 0) {   // daily4b path_sel
        return (void *)ggml_backend_cuda_d4b_sel_run;
    }
    if (strcmp(name, "ggml_backend_d4b_sel_host") == 0) {   // daily4b path_sel
        return (void *)ggml_backend_cuda_d4b_sel_host;
    }
    if (strcmp(name, "ggml_backend_d4b_tl_mark") == 0) {   // daily4b hip_rt cpu_tl
        return (void *)ggml_backend_cuda_d4b_tl_mark;
    }
    if (strcmp(name, "ggml_backend_get_tensors_batch") == 0) {   // daily4b d2h_batch
        return (void *)ggml_backend_cuda_get_tensors_batch;
    }
    if (strcmp(name, "ggml_backend_copy_d2d_batch") == 0) {   // daily4b d2d_batch
        return (void *)ggml_backend_cuda_copy_d2d_batch;
    }
    if (strcmp(name, "ggml_backend_set_tensors_batch") == 0) {   // daily4b sched_batch
        return (void *)ggml_backend_cuda_set_tensors_batch;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    {   // daily4b check_prequeue (DAILY4B_PQ_PRIO=1): the shared queue at the highest priority (the queued check's queue at the lowest)
        static const bool prio = [] { const char * v = getenv("DAILY4B_PQ_PRIO"); return v && atoi(v) == 1; }();
        if (prio && d4b_pq_on() && ggml_cuda_sq_enabled() && ggml_cuda_sq().s[device] == nullptr) {
            ggml_cuda_set_device(device);
            int lo = 0, hi = 0;
#if defined(GGML_USE_HIP)
            if (hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess &&
                hipStreamCreateWithPriority(&ggml_cuda_sq().s[device], hipStreamNonBlocking, hi) == hipSuccess) {
#else
            if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess &&
                cudaStreamCreateWithPriority(&ggml_cuda_sq().s[device], cudaStreamNonBlocking, hi) == cudaSuccess) {
#endif
                GGML_LOG_WARN("daily4b check_prequeue: shared queue at priority %d (range %d .. %d)\n", hi, lo, hi);
            } else {
                ggml_cuda_sq().s[device] = nullptr;
                (void) cudaGetLastError();
            }
        }
    }
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
