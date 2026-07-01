#include "llama-moe-hot-cache-memory.h"

#include "llama-moe-hot-cache-builder.h"
#include "llama-moe-hot-cache-common.h"
#include "llama-moe-hot-cache-planner.h"
#include "llama-moe-hot-cache-updater.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

using ggml_cuda_memory_pressure_callback = size_t (*)(int device, size_t request_bytes, size_t free_bytes, void * user_data);
using ggml_cuda_set_memory_pressure_callback_fn = void (*)(ggml_cuda_memory_pressure_callback cb, void * user_data);

static constexpr size_t LLAMA_MOE_HOT_CACHE_PRESSURE_MARGIN_BYTES = 64u*LLAMA_MOE_HOT_CACHE_MIB;

static std::mutex g_memory_pressure_mutex;
static llama_model * g_memory_pressure_model = nullptr;
static size_t g_active_hot_cache_graphs = 0;
static bool g_rebuild_in_progress = false;
static std::unordered_map<const llama_context *, uint64_t> g_graph_context_generations;

static size_t round_down_mib(size_t bytes) {
    return (bytes / LLAMA_MOE_HOT_CACHE_MIB) * LLAMA_MOE_HOT_CACHE_MIB;
}

static size_t round_up_mib(size_t bytes) {
    if (bytes == 0) {
        return 0;
    }
    const size_t rem = bytes % LLAMA_MOE_HOT_CACHE_MIB;
    if (rem == 0) {
        return bytes;
    }
    const size_t base = bytes - rem;
    if (base > std::numeric_limits<size_t>::max() - LLAMA_MOE_HOT_CACHE_MIB) {
        return std::numeric_limits<size_t>::max();
    }
    return base + LLAMA_MOE_HOT_CACHE_MIB;
}

static size_t sub_saturating(size_t lhs, size_t rhs) {
    return lhs > rhs ? lhs - rhs : 0;
}

static size_t add_saturating(size_t lhs, size_t rhs) {
    if (lhs > std::numeric_limits<size_t>::max() - rhs) {
        return std::numeric_limits<size_t>::max();
    }
    return lhs + rhs;
}

static size_t mib_to_bytes_saturating(uint64_t mib) {
    const uint64_t max_mib = std::numeric_limits<size_t>::max() / LLAMA_MOE_HOT_CACHE_MIB;
    if (mib > max_mib) {
        return std::numeric_limits<size_t>::max();
    }
    return size_t(mib) * LLAMA_MOE_HOT_CACHE_MIB;
}

static int cuda_device_index_from_backend(ggml_backend_dev_t dev) {
    const char * name = ggml_backend_dev_name(dev);
    if (name == nullptr || std::strncmp(name, "CUDA", 4) != 0) {
        return -1;
    }

    char * end = nullptr;
    const long value = std::strtol(name + 4, &end, 10);
    if (end == name + 4 || value < 0 || value > std::numeric_limits<int>::max()) {
        return -1;
    }

    return int(value);
}

static size_t lane_for_cuda_device(
        const llama_moe_hot_cache & cache,
        int cuda_device) {
    for (size_t lane = 0; lane < cache.devices.size(); ++lane) {
        if (cuda_device_index_from_backend(cache.devices[lane]) == cuda_device) {
            return lane;
        }
    }

    return std::numeric_limits<size_t>::max();
}

static std::unique_ptr<llama_moe_hot_cache> make_empty_cache(
        const llama_model & model,
        const std::vector<ggml_backend_dev_t> & devices,
        llama_moe_hot_cache_rebuild_state state) {
    auto cache = std::make_unique<llama_moe_hot_cache>();
    cache->layers.resize(model.hparams.n_layer());
    cache->devices = devices;
    state.current_lane_used.assign(state.current_lane_budgets.size(), 0);
    cache->rebuild = std::move(state);
    return cache;
}

static std::vector<size_t> lane_used_from_plan(const llama_moe_hot_cache_multi_plan & plan) {
    std::vector<size_t> result;
    result.reserve(plan.lanes.size());
    for (const auto & lane : plan.lanes) {
        result.push_back(lane.used_bytes);
    }
    return result;
}

static size_t count_hot_experts(const llama_moe_hot_cache & cache) {
    size_t result = 0;
    for (const auto & layer : cache.layers) {
        if (!layer.lanes.empty()) {
            for (const auto & lane : layer.lanes) {
                result += llama_moe_hot_cache_current_hot_experts(lane).size();
            }
        } else {
            result += llama_moe_hot_cache_current_hot_experts(layer).size();
        }
    }
    return result;
}

static void advance_generation(llama_moe_hot_cache_rebuild_state & state) {
    if (state.generation < std::numeric_limits<uint64_t>::max()) {
        ++state.generation;
    }
}

static ggml_cuda_set_memory_pressure_callback_fn find_cuda_memory_pressure_setter() {
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        void * proc = ggml_backend_reg_get_proc_address(
                reg,
                "ggml_backend_cuda_set_memory_pressure_callback");
        if (proc != nullptr) {
            return reinterpret_cast<ggml_cuda_set_memory_pressure_callback_fn>(proc);
        }
    }

    return nullptr;
}

static bool rebuild_hot_cache_locked(
        llama_model & model,
        std::vector<size_t> lane_budgets,
        const char * reason,
        size_t & old_used_bytes,
        size_t & new_used_bytes,
        size_t & old_experts,
        size_t & new_experts) {
    if (model.moe_hot_cache == nullptr || !model.moe_hot_cache->rebuild.valid) {
        return false;
    }

    llama_moe_hot_cache_rebuild_state state = model.moe_hot_cache->rebuild;
    std::vector<ggml_backend_dev_t> devices = model.moe_hot_cache->devices;
    if (lane_budgets.size() != devices.size()) {
        return false;
    }

    old_used_bytes = 0;
    for (size_t used : state.current_lane_used) {
        old_used_bytes = add_saturating(old_used_bytes, used);
    }
    old_experts = count_hot_experts(*model.moe_hot_cache);

    llama_moe_hot_cache_multi_plan plan = llama_moe_hot_cache_select_multi(
            state.observed,
            state.expert_sizes,
            lane_budgets,
            state.device_strategy);

    state.current_lane_budgets = std::move(lane_budgets);
    state.current_lane_used = lane_used_from_plan(plan);
    advance_generation(state);

    auto old_cache = std::move(model.moe_hot_cache);
    old_cache.reset();

    try {
        if (plan.selected_count() == 0) {
            model.moe_hot_cache = make_empty_cache(model, devices, state);
        } else {
            auto new_cache = llama_moe_hot_cache_build_multi(model, plan, devices);
            new_cache->rebuild = state;
            model.moe_hot_cache = std::move(new_cache);
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: failed to rebuild MoE hot-cache after %s; keeping empty cache: %s\n",
                __func__, reason, e.what());
        state.current_lane_budgets.assign(devices.size(), 0);
        state.current_lane_used.assign(devices.size(), 0);
        state.memory_pressure_shrunk = true;
        model.moe_hot_cache = make_empty_cache(model, devices, std::move(state));
    }

    new_used_bytes = 0;
    for (size_t used : model.moe_hot_cache->rebuild.current_lane_used) {
        new_used_bytes = add_saturating(new_used_bytes, used);
    }
    new_experts = model.moe_hot_cache != nullptr ? count_hot_experts(*model.moe_hot_cache) : 0;
    return true;
}

static size_t handle_cuda_memory_pressure(
        int cuda_device,
        size_t request_bytes,
        size_t free_bytes,
        void * user_data) {
    GGML_UNUSED(user_data);

    std::unique_lock<std::mutex> lock(g_memory_pressure_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        LLAMA_LOG_WARN("%s: skipping MoE hot-cache eviction on CUDA%d because another hot-cache memory transaction is active\n",
                __func__, cuda_device);
        return 0;
    }
    if (g_memory_pressure_model == nullptr ||
        g_memory_pressure_model->moe_hot_cache == nullptr ||
        !g_memory_pressure_model->moe_hot_cache->rebuild.valid ||
        g_rebuild_in_progress) {
        return 0;
    }

    if (g_active_hot_cache_graphs > 0) {
        LLAMA_LOG_WARN("%s: skipping MoE hot-cache eviction on CUDA%d during active hot-cache graph; keeping graph tensors valid\n",
                __func__, cuda_device);
        return 0;
    }

    llama_model & model = *g_memory_pressure_model;
    auto & cache = *model.moe_hot_cache;
    auto state = cache.rebuild;
    if (state.shrink_low_water_mib == 0) {
        return 0;
    }

    const size_t lane = lane_for_cuda_device(cache, cuda_device);
    if (lane == std::numeric_limits<size_t>::max() ||
        lane >= state.current_lane_budgets.size()) {
        return 0;
    }

    const size_t old_budget = state.current_lane_budgets[lane];
    if (old_budget == 0) {
        return 0;
    }

    const size_t shortage = request_bytes > free_bytes ? request_bytes - free_bytes : request_bytes;
    const size_t reduce_by = round_up_mib(add_saturating(shortage, LLAMA_MOE_HOT_CACHE_PRESSURE_MARGIN_BYTES));
    size_t new_budget = sub_saturating(old_budget, reduce_by);
    new_budget = round_down_mib(new_budget);
    if (new_budget == old_budget) {
        new_budget = sub_saturating(new_budget, LLAMA_MOE_HOT_CACHE_MIB);
    }

    std::vector<size_t> lane_budgets = state.current_lane_budgets;
    lane_budgets[lane] = new_budget;

    size_t old_used = 0;
    size_t new_used = 0;
    size_t old_experts = 0;
    size_t new_experts = 0;

    g_rebuild_in_progress = true;
    bool rebuilt = false;
    try {
        rebuilt = rebuild_hot_cache_locked(
                model,
                lane_budgets,
                "CUDA memory pressure",
                old_used,
                new_used,
                old_experts,
                new_experts);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: failed to evict MoE hot-cache experts under memory pressure: %s\n", __func__, e.what());
    } catch (...) {
        LLAMA_LOG_WARN("%s: failed to evict MoE hot-cache experts under memory pressure\n", __func__);
    }
    g_rebuild_in_progress = false;

    if (!rebuilt || model.moe_hot_cache == nullptr) {
        return 0;
    }

    model.moe_hot_cache->rebuild.memory_pressure_shrunk = true;
    const size_t released = sub_saturating(old_used, new_used);
    LLAMA_LOG_WARN(
            "%s: MoE hot-cache evicted experts for CUDA%d: lane = %zu, request = %.2f MiB, free = %.2f MiB, "
            "budget = %.2f -> %.2f MiB, used = %.2f -> %.2f MiB, experts = %zu -> %zu\n",
            __func__,
            cuda_device,
            lane,
            request_bytes / 1024.0 / 1024.0,
            free_bytes / 1024.0 / 1024.0,
            old_budget / 1024.0 / 1024.0,
            new_budget / 1024.0 / 1024.0,
            old_used / 1024.0 / 1024.0,
            new_used / 1024.0 / 1024.0,
            old_experts,
            new_experts);

    return released > 0 ? released : sub_saturating(old_budget, new_budget);
}

} // namespace

void llama_moe_hot_cache_register_memory_pressure_handler(llama_model & model) {
    std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
    g_memory_pressure_model = &model;

    auto setter = find_cuda_memory_pressure_setter();
    if (setter == nullptr) {
        LLAMA_LOG_INFO("%s: CUDA memory pressure callback is not available\n", __func__);
        return;
    }

    setter(handle_cuda_memory_pressure, nullptr);
}

void llama_moe_hot_cache_unregister_memory_pressure_handler(const llama_model & model) {
    std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
    if (g_memory_pressure_model != &model) {
        return;
    }

    auto setter = find_cuda_memory_pressure_setter();
    if (setter != nullptr) {
        setter(nullptr, nullptr);
    }
    g_memory_pressure_model = nullptr;
    g_active_hot_cache_graphs = 0;
}

void llama_moe_hot_cache_remember_observations(
        llama_model & model,
        const std::vector<llama_moe_hot_cache_entry> & scored_observed) {
    if (model.moe_hot_cache == nullptr || !model.moe_hot_cache->rebuild.valid || scored_observed.empty()) {
        return;
    }

    model.moe_hot_cache->rebuild.observed = scored_observed;
}

static uint64_t hot_cache_generation(const llama_model & model) {
    if (model.moe_hot_cache == nullptr || !model.moe_hot_cache->rebuild.valid) {
        return 0;
    }

    return model.moe_hot_cache->rebuild.generation;
}

static void preflight_graph_allocation_locked(llama_model & model) {
    if (model.moe_hot_cache == nullptr ||
        !model.moe_hot_cache->rebuild.valid ||
        g_active_hot_cache_graphs > 0 ||
        g_rebuild_in_progress) {
        return;
    }

    auto state = model.moe_hot_cache->rebuild;
    if (state.shrink_low_water_mib == 0) {
        return;
    }

    if (state.current_lane_budgets.size() != model.moe_hot_cache->devices.size()) {
        return;
    }

    const size_t low_water = mib_to_bytes_saturating(state.shrink_low_water_mib);
    std::vector<size_t> lane_budgets = state.current_lane_budgets;
    bool changed = false;
    for (size_t lane = 0; lane < lane_budgets.size(); ++lane) {
        if (lane_budgets[lane] == 0) {
            continue;
        }

        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(model.moe_hot_cache->devices[lane], &free, &total);
        GGML_UNUSED(total);

        if (free >= low_water) {
            continue;
        }

        const size_t shortage = low_water - free;
        const size_t reduce_by = round_up_mib(add_saturating(shortage, LLAMA_MOE_HOT_CACHE_PRESSURE_MARGIN_BYTES));
        const size_t old_budget = lane_budgets[lane];
        lane_budgets[lane] = round_down_mib(sub_saturating(lane_budgets[lane], reduce_by));
        if (lane_budgets[lane] == old_budget) {
            continue;
        }

        LLAMA_LOG_WARN(
                "%s: MoE hot-cache graph preflight shrinking %s lane %zu: free = %zu MiB, low_water = %zu MiB, "
                "shortage = %zu MiB, budget = %zu -> %zu MiB\n",
                __func__,
                ggml_backend_dev_name(model.moe_hot_cache->devices[lane]),
                lane,
                free / LLAMA_MOE_HOT_CACHE_MIB,
                low_water / LLAMA_MOE_HOT_CACHE_MIB,
                shortage / LLAMA_MOE_HOT_CACHE_MIB,
                old_budget / LLAMA_MOE_HOT_CACHE_MIB,
                lane_budgets[lane] / LLAMA_MOE_HOT_CACHE_MIB);
        changed = true;
    }

    if (!changed) {
        return;
    }

    size_t old_used = 0;
    size_t new_used = 0;
    size_t old_experts = 0;
    size_t new_experts = 0;
    g_rebuild_in_progress = true;
    bool rebuilt = false;
    try {
        rebuilt = rebuild_hot_cache_locked(
                model,
                lane_budgets,
                "graph allocation preflight",
                old_used,
                new_used,
                old_experts,
                new_experts);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: failed to shrink MoE hot-cache before graph allocation: %s\n", __func__, e.what());
    } catch (...) {
        LLAMA_LOG_WARN("%s: failed to shrink MoE hot-cache before graph allocation\n", __func__);
    }
    g_rebuild_in_progress = false;
    if (!rebuilt || model.moe_hot_cache == nullptr) {
        return;
    }

    model.moe_hot_cache->rebuild.memory_pressure_shrunk = true;
    LLAMA_LOG_WARN("%s: MoE hot-cache graph preflight rebuilt cache: used = %.2f -> %.2f MiB, experts = %zu -> %zu, generation = %" PRIu64 "\n",
            __func__,
            old_used / 1024.0 / 1024.0,
            new_used / 1024.0 / 1024.0,
            old_experts,
            new_experts,
            model.moe_hot_cache->rebuild.generation);
}

void llama_moe_hot_cache_refill_after_update(llama_model & model) {
    std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
    if (model.moe_hot_cache == nullptr ||
        !model.moe_hot_cache->rebuild.valid ||
        !model.moe_hot_cache->rebuild.memory_pressure_shrunk ||
        g_rebuild_in_progress) {
        return;
    }

    auto state = model.moe_hot_cache->rebuild;
    if (state.shrink_low_water_mib == 0) {
        return;
    }

    if (state.current_lane_budgets.size() != state.original_lane_budgets.size() ||
        state.current_lane_budgets.size() != model.moe_hot_cache->devices.size()) {
        return;
    }

    const size_t refill_min_gain = mib_to_bytes_saturating(state.refill_min_gain_mib);
    std::vector<size_t> lane_budgets = state.current_lane_budgets;
    bool changed = false;
    for (size_t lane = 0; lane < lane_budgets.size(); ++lane) {
        if (lane_budgets[lane] >= state.original_lane_budgets[lane]) {
            continue;
        }

        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(model.moe_hot_cache->devices[lane], &free, &total);
        GGML_UNUSED(total);

        const size_t reserve_mib = lane < state.lane_reserve_mib.size() ? size_t(state.lane_reserve_mib[lane]) : 0;
        const size_t reserve = reserve_mib * LLAMA_MOE_HOT_CACHE_MIB;
        if (free <= reserve || free - reserve < refill_min_gain) {
            continue;
        }

        const size_t can_add = round_down_mib(free - reserve);
        const size_t target = std::min(
                state.original_lane_budgets[lane],
                add_saturating(lane_budgets[lane], can_add));
        if (target > lane_budgets[lane]) {
            LLAMA_LOG_WARN("%s: MoE hot-cache refill on %s: lane = %zu, free = %zu MiB, reserve = %zu MiB, budget = %zu -> %zu MiB\n",
                    __func__,
                    ggml_backend_dev_name(model.moe_hot_cache->devices[lane]),
                    lane,
                    free / LLAMA_MOE_HOT_CACHE_MIB,
                    reserve / LLAMA_MOE_HOT_CACHE_MIB,
                    lane_budgets[lane] / LLAMA_MOE_HOT_CACHE_MIB,
                    target / LLAMA_MOE_HOT_CACHE_MIB);
            lane_budgets[lane] = target;
            changed = true;
        }
    }

    if (!changed) {
        return;
    }

    size_t old_used = 0;
    size_t new_used = 0;
    size_t old_experts = 0;
    size_t new_experts = 0;
    g_rebuild_in_progress = true;
    bool rebuilt = false;
    try {
        rebuilt = rebuild_hot_cache_locked(
                model,
                lane_budgets,
                "memory pressure refill",
                old_used,
                new_used,
                old_experts,
                new_experts);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: failed to refill MoE hot-cache after memory pressure: %s\n", __func__, e.what());
    } catch (...) {
        LLAMA_LOG_WARN("%s: failed to refill MoE hot-cache after memory pressure\n", __func__);
    }
    g_rebuild_in_progress = false;
    if (!rebuilt || model.moe_hot_cache == nullptr) {
        return;
    }

    const bool fully_refilled = model.moe_hot_cache->rebuild.current_lane_budgets ==
        model.moe_hot_cache->rebuild.original_lane_budgets;
    model.moe_hot_cache->rebuild.memory_pressure_shrunk = !fully_refilled;

    LLAMA_LOG_WARN("%s: MoE hot-cache refill rebuilt cache: used = %.2f -> %.2f MiB, experts = %zu -> %zu\n",
            __func__,
            old_used / 1024.0 / 1024.0,
            new_used / 1024.0 / 1024.0,
            old_experts,
            new_experts);
}

llama_moe_hot_cache_graph_scope::llama_moe_hot_cache_graph_scope(
        llama_context & ctx,
        const llama_model & model_const,
        bool can_reuse_graph) {
    std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
    llama_model & model = const_cast<llama_model &>(model_const);

    const uint64_t previous_generation = g_graph_context_generations[&ctx];
    uint64_t current_generation = hot_cache_generation(model);
    const bool graph_stale = previous_generation != 0 && current_generation != previous_generation;
    if (graph_stale) {
        LLAMA_LOG_INFO("%s: rebuilding graph after MoE hot-cache generation changed (%" PRIu64 " -> %" PRIu64 ")\n",
                __func__,
                previous_generation,
                current_generation);
    }

    reuse_graph = can_reuse_graph && !graph_stale;
    if (!reuse_graph) {
        preflight_graph_allocation_locked(model);
        current_generation = hot_cache_generation(model);
        g_graph_context_generations[&ctx] = current_generation;
    }

    if (model.moe_hot_cache == nullptr || !model.moe_hot_cache->active()) {
        return;
    }

    if (g_memory_pressure_model == &model) {
        ++g_active_hot_cache_graphs;
        active = true;
    }
}

llama_moe_hot_cache_graph_scope::~llama_moe_hot_cache_graph_scope() {
    if (!active) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
    if (g_active_hot_cache_graphs > 0) {
        --g_active_hot_cache_graphs;
    }
}

void llama_moe_hot_cache_forget_graph_context(const llama_context & ctx) {
    std::lock_guard<std::mutex> lock(g_memory_pressure_mutex);
    g_graph_context_generations.erase(&ctx);
}
