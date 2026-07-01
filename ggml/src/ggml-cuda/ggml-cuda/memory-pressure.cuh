#pragma once

#include <cstddef>

using ggml_cuda_memory_pressure_callback = size_t (*)(int device, size_t request_bytes, size_t free_bytes, void * user_data);

void ggml_backend_cuda_set_memory_pressure_callback(
        ggml_cuda_memory_pressure_callback cb,
        void * user_data);

size_t ggml_cuda_release_memory_pressure(
        int device,
        size_t request_bytes,
        size_t free_bytes);
