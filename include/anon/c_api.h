#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Model-Agnostic C ABI for Python (ctypes/PyArrow), Rust, Go, or Offline Batch Drivers
// ============================================================================

typedef struct AnonPool AnonPool;

typedef struct AnonMetricsC {
    int32_t num_workers;
    int64_t total_queued;
    int64_t total_active_slots;
    int64_t total_max_slots;
    int64_t total_completed;
    int64_t total_prefill_tokens;
    int64_t total_decode_tokens;
    double aggregate_prefill_tps;
    double aggregate_decode_tps;
} AnonMetricsC;

typedef void* (*AnonBackendCreateFn)(void* user_data);

int32_t anon_register_backend(
    const char* backend_name,
    AnonBackendCreateFn create_fn,
    void* user_data);

AnonPool* anon_pool_create(
    const char* backend_name,
    const char* runtime_config_json);

int32_t anon_pool_set_shared_prefix(AnonPool* pool, const char* prefix_text);

int32_t anon_pool_generate(
    AnonPool* pool,
    const char* prompt,
    int32_t max_new_tokens,
    char** out_text,
    int32_t* out_prompt_tokens,
    int32_t* out_completion_tokens);

// Batch synchronous generation (Arrow-compatible flat UTF-8 offsets + data buffers)
int32_t anon_pool_generate_batch_utf8(
    AnonPool* pool,
    int32_t num_rows,
    const int32_t* in_offsets,
    const uint8_t* in_data,
    int32_t max_new_tokens,
    int32_t** out_offsets,
    uint8_t** out_data,
    int64_t* out_data_bytes);

int32_t anon_pool_get_metrics(AnonPool* pool, AnonMetricsC* out_metrics);

void anon_free_string(char* s);
void anon_free_buffer(void* p);
void anon_pool_destroy(AnonPool* pool);

#ifdef __cplusplus
}
#endif
