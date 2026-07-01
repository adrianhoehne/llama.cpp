#pragma once

#include "llama-moe-hot-cache.h"

struct llama_context;
struct llama_model;

// Registers this model as the owner of CUDA memory-pressure callbacks.
void llama_moe_hot_cache_register_memory_pressure_handler(llama_model & model);

// Unregisters the model if it still owns the CUDA memory-pressure callback.
void llama_moe_hot_cache_unregister_memory_pressure_handler(const llama_model & model);

// Stores the latest scored observations so a later rebuild keeps using fresh expert rankings.
void llama_moe_hot_cache_remember_observations(
        llama_model & model,
        const std::vector<llama_moe_hot_cache_entry> & scored_observed);

// Refills a previously shrunken hot-cache when the lane has enough reserved free memory.
void llama_moe_hot_cache_refill_after_update(llama_model & model);

class llama_moe_hot_cache_graph_scope {
public:
    llama_moe_hot_cache_graph_scope(llama_context & ctx, const llama_model & model, bool can_reuse_graph);
    ~llama_moe_hot_cache_graph_scope();

    llama_moe_hot_cache_graph_scope(const llama_moe_hot_cache_graph_scope &) = delete;
    llama_moe_hot_cache_graph_scope & operator=(const llama_moe_hot_cache_graph_scope &) = delete;

    bool can_reuse_graph() const {
        return reuse_graph;
    }

private:
    bool active = false;
    bool reuse_graph = false;
};

void llama_moe_hot_cache_forget_graph_context(const llama_context & ctx);
