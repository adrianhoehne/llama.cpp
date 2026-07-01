#include "ggml-cuda/memory-pressure.cuh"

#include "ggml-impl.h"

#include <mutex>

namespace {

static std::mutex g_memory_pressure_mutex;
static ggml_cuda_memory_pressure_callback g_memory_pressure_callback = nullptr;
static void * g_memory_pressure_user_data = nullptr;
static thread_local bool g_memory_pressure_active = false;

} // namespace

void ggml_backend_cuda_set_memory_pressure_callback(
        ggml_cuda_memory_pressure_callback cb,
        void * user_data) {
    std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
    g_memory_pressure_callback = cb;
    g_memory_pressure_user_data = user_data;
}

size_t ggml_cuda_release_memory_pressure(
        int device,
        size_t request_bytes,
        size_t free_bytes) {
    ggml_cuda_memory_pressure_callback cb = nullptr;
    void * user_data = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
        cb = g_memory_pressure_callback;
        user_data = g_memory_pressure_user_data;
    }

    if (cb == nullptr || g_memory_pressure_active) {
        return 0;
    }

    g_memory_pressure_active = true;
    size_t released = 0;
    try {
        released = cb(device, request_bytes, free_bytes, user_data);
    } catch (...) {
        GGML_LOG_WARN("%s: memory pressure callback threw; continuing without released memory\n", __func__);
    }
    g_memory_pressure_active = false;
    return released;
}
